// Compositor device tests (guest/render/compositor.mlir) against the
// virtio-gpu QEMU attaches (verify cases `splash`, `text`, `stack`,
// `gpu`, `devices`, `gpu-resize` and the GPU renderer cases); they skip
// without a GPU.  The compositor runs until poweroff: the first of these
// tests to run (they run in name order) starts it, the others find it
// running (compositor_start -> -EBUSY), and a frame is awaited by
// watching compositor_stats' present count.
//
// test_render_layers checks the layer API on four 16 x 16 producer
// surfaces: argument errors (-EINVAL for a zero size, a bad style, a bad
// curve or flags, a bad border role; -ENOENT for a layer not shown); an
// animation with COMP_ANIM_HIDE completes once with 1 and its layer is
// gone after it lands; a second animate supersedes the first (its
// completion 0, the second's 1, the layer at the second target); a swap
// keeps the running animation (the new surface animating, the old one
// gone, the completion naming the new surface, the target reached) and
// refuses another layer's surface; hiding an animating layer completes
// it with 0.  Failure codes name the step.
// test_render_image_layer checks image layers (compositor_image_layer_*)
// with two 16 x 16 ARGB images and a 16 x 16 planar 4:2:0 one: argument
// errors (-EINVAL for a null image, a pointer that is no handle, a swap
// naming a handle; -ENOENT for state and hide while not shown); the
// handle is shown, changes its image (words, then planar) and a frame
// presents; an animation with COMP_ANIM_HIDE completes once with 1
// naming the handle and leaves the layer hidden but alive (shown again
// at once); freeing a shown handle and an idle one makes both -ENOENT.
// test_render_meter (GPU and virtio-sound, as in the `devices` case;
// skips otherwise) plays 0.4 s of a 1 kHz tone at half scale through an
// open audio sink: the audio meter (render/meter.mlir) wakes and its
// refreshes present frames while the tone plays, audio_peak sees the
// tone's 16384, and after the stream closes the meter hides once and the
// display goes idle (no present for 0.3 s).
// test_render_pacing moves a 20 x 20 layer (render/surface.mlir, one
// committed scene) every 2 ms for 0.5 s and checks the 60 Hz pacing:
// 26..32 presents in that time, no back-to-back presents on 60 Hz ticks
// less than one interval (floor(50 ms / 3) ns) apart since the start (one
// present per tick, whatever each frame's render time), no failure; then
// it hides the layer, so the ground is shown unchanged again.
// test_render_latency measures how long a lone edit waits: 15 times, after
// 50 ms idle plus a phase stepping 1.1 ms through the 60 Hz interval, it
// moves a 20 x 20 layer and spins on compositor_stats until the present
// count moves, printing the median and largest delay ("render latency:
// idle edit to present median <us> us, max <us> us"); every edit must
// present within 1 s.  An idle loop serves the current interval's tick at
// once, so the delay is the frame's own render and flip, not a wait for
// the grid.
// test_render_resize (case gpu-resize only) registers a display listener,
// prints "DISPLAY RESIZE 800x600" for tools/vnc_resize.py, which asks
// QEMU's VNC server for that desktop size, then waits at most 30 s for a
// display generation (virtio/gpu.mlir) whose scanout 0 is 800x600, at
// most 5 s for the compositor to take that size, and checks that its
// frames still present without failure and that the listener was called
// with 800 x 600 at compositor_scale().  Before the resize it shows a
// COMP_STYLE_FILL layer at a 10 x 10 rect and animates it to that rect:
// the layer covers the display (layer state); the listener, called after
// the rebuild and before the frame at the new size, finds it at
// 0, 0, 800 x 600.  test_render_layers also refuses an unknown style flag.
// test_render_scene checks that a second start is -EBUSY, builds the
// showcase scene (test/render/showcase.mlir: shapes, multilingual text,
// shadow, clip, transform, effect groups) at the display's size into a
// producer surface, shows it as a display-size layer, asks for the
// "scene" report (compositor_report: "scene: presented WxH sha256
// <hex>"), prints "render: scene held" and holds the frame 3 s so
// tools/screendump_check.py can compare QEMU's screendump with that
// digest; then it hides the layer.
// test_render_stack sets a 320 x 200 gradient wallpaper (scaled to cover
// the display), then shows three layers: a frosted panel (TH_R_WINDOW
// corners, overlay shadow, a TH_BORDER TH_ACCENT border) of a
// transparent producer scene, opening with the window-open motion (92 %
// size, opacity 0, to its place over TH_MS_WINDOW_OPEN with ease-out-
// quint); an opaque window with the floating shadow whose TH_CONTROL
// border turns TH_ACCENT (compositor_layer_border); and a popover-
// shadowed layer drawn at 1.5 times its buffer's size (bilinear).  Once
// the animation completed (once, with 1) it asks for the "stack" report,
// prints "render: stack held" and holds the frame 3 s for the screendump
// check; then the window's producer commits a TH_ACCENT bar and the test
// asks for the "commit" report at once, prints "render: commit held" and
// holds that frame 3 s (the screendump checks find it holding the commit
// and its digest differing from the "stack" one: a report answered by a
// frame from before the commit, or a GPU read-back of stale pixels,
// would repeat it), then hides the layers and clears the wallpaper.
// test_render_view checks compositor_surface_size and the screen
// presenter's argument errors (render/screen.mlir screen_show_words),
// then shows a 96 x 64 test pattern (pixel (x, y) = R 2x, G 3y, B x xor
// y, opaque) over its black letterbox, waits for its frame (reported as
// "screen: presented WxH sha256 <hex>") and
// holds it 3 s; the splash case's screendump check compares the screen
// with that digest and with the expected frame (the pattern centered on
// black).  Failure codes name the step.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.mlir.global internal constant @msg_nogpu("render: no gpu, compositor test skipped\0A\00")
  llvm.mlir.global internal constant @msg_pace("render pacing: presents \00")
  llvm.mlir.global internal constant @msg_gaps(", gaps (us) \00")
  llvm.mlir.global internal constant @msg_dots("..\00")
  llvm.mlir.global internal constant @msg_lat("render latency: idle edit to present median \00")
  llvm.mlir.global internal constant @msg_lat_max(" us, max \00")
  llvm.mlir.global internal constant @msg_us(" us\0A\00")
  llvm.mlir.global internal constant @msg_nl("\0A\00")
  llvm.mlir.global internal constant @msg_resize("DISPLAY RESIZE 800x600\0A\00")
  llvm.mlir.global internal constant @tag_scene("scene\00")
  llvm.mlir.global internal constant @tag_stack("stack\00")
  llvm.mlir.global internal constant @tag_screen("screen\00")
  llvm.mlir.global internal constant @msg_scene_held("render: scene held\0A\00")
  llvm.mlir.global internal constant @msg_stack_held("render: stack held\0A\00")
  llvm.mlir.global internal constant @tag_commit("commit\00")
  llvm.mlir.global internal constant @msg_commit_held("render: commit held\0A\00")
  // Completion records {calls, completed, surf} of the layer tests, and
  // the display listener's {calls, w, h, scale}.
  llvm.mlir.global internal @done_recs(dense<0> : tensor<24xi64>) {alignment = 8 : i64} : !llvm.array<24 x i64>
  llvm.mlir.global internal @seen_display(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  // test_render_resize's fill layer as the display listener saw it: its
  // {x, y, w, h} after the rebuild, before the frame at the new size.
  llvm.mlir.global internal @seen_fill(dense<-1> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  func.func private @theme_color(i64) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @putu64(i64)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @gpu_display_gen() -> i64
  llvm.func @gpu_display(i64, !llvm.ptr) -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.func @gpu_available() -> i1
  llvm.func @compositor_start() -> i64
  llvm.func @compositor_surface_size(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @screen_show_words(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @compositor_layer_show(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @compositor_layer_hide(!llvm.ptr) -> i64
  llvm.func @compositor_layer_animate(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_layer_border(!llvm.ptr, i64) -> i64
  llvm.func @compositor_layer_swap(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_layer_state(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_image_layer_new(!llvm.ptr) -> !llvm.ptr
  llvm.func @compositor_image_layer_set(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_image_layer_free(!llvm.ptr)
  llvm.func @scene_ycbcr_new(i64, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @compositor_report(!llvm.ptr) -> i64
  llvm.func @compositor_wallpaper(!llvm.ptr) -> i64
  llvm.func @compositor_scale() -> i64
  llvm.func @compositor_display_listen(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @scene_image_new(!llvm.ptr, i64, i64) -> !llvm.ptr
  llvm.func @scene_image_release(!llvm.ptr)
  llvm.func @scene_add_rect(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_round_rect(!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @scene_add_circle(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @showcase_scene(!llvm.ptr) -> i64
  llvm.func @surf_new_scene(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @surf_commit_scene(!llvm.ptr) -> i64
  llvm.func @surf_release(!llvm.ptr)
  llvm.func @scene_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_free(!llvm.ptr)
  llvm.func @compositor_stats(!llvm.ptr) -> i64
  llvm.func @snd_available() -> i1
  llvm.func @au_sink_new(i64, i64, i64) -> !llvm.ptr
  llvm.func @au_sink_open(!llvm.ptr) -> i64
  llvm.func @au_sink_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @au_sink_close(!llvm.ptr) -> i64
  llvm.func @audio_peak(i64) -> i64
  llvm.mlir.global internal constant @msg_nosnd("render: no gpu or no virtio-sound, meter test skipped\0A\00")

  func.func private @skip() -> i1 {
    %avail = llvm.call @gpu_available() : () -> i1
    %true = arith.constant true
    %none = arith.xori %avail, %true : i1
    return %none : i1
  }

  // compositor_stats word k.
  func.func private @stat(%k: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %st = llvm.alloca %c1 x !llvm.array<6 x i64> : (i64) -> !llvm.ptr
    %r = llvm.call @compositor_stats(%st) : (!llvm.ptr) -> i64
    %p = llvm.getelementptr %st[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // Waits at most 5 s for more than `n` presents; whether they came.
  func.func private @presented(%n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %false = arith.constant false
    %true = arith.constant true
    %step = arith.constant 10000000 : i64
    %span = arith.constant 5000000000 : i64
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
      %p = func.call @stat(%c0) : (i64) -> i64
      %got = arith.cmpi sgt, %p, %n : i64
      %wait = arith.xori %got, %true : i1
      scf.if %wait {
        %sl = llvm.call @sleep_ns(%step) : (i64) -> i1
      }
      scf.yield %got : i1
    }
    return %done : i1
  }

  // Starts the compositor or finds it running, then waits for its first
  // present: 0, or 0x101 when it cannot start, 0x102 when nothing is
  // presented within 5 s (codes apart from the tests' own step numbers).
  func.func private @running() -> i64 {
    %c0 = arith.constant 0 : i64
    %nostart = arith.constant 257 : i64
    %nopresent = arith.constant 258 : i64
    %ebusy = arith.constant -16 : i64
    %r = llvm.call @compositor_start() : () -> i64
    %ok0 = arith.cmpi eq, %r, %c0 : i64
    %ok1 = arith.cmpi eq, %r, %ebusy : i64
    %ok = arith.ori %ok0, %ok1 : i1
    cf.cond_br %ok, ^wait, ^out(%nostart : i64)
  ^wait:
    %p = func.call @presented(%c0) : (i64) -> i1
    %e = arith.select %p, %c0, %nopresent : i64
    cf.br ^out(%e : i64)
  ^out(%x: i64):
    return %x : i64
  }

  // A 20 x 20 producer surface over scene sc (filled with its background
  // colour), committed once; null when it cannot be made.
  func.func private @rect_surface(%sc: !llvm.ptr) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %nosc = llvm.icmp "eq" %sc, %z : !llvm.ptr
    cf.cond_br %nosc, ^out(%z : !llvm.ptr), ^make
  ^make:
    %s = llvm.call @surf_new_scene(%sc, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %s, %z : !llvm.ptr
    scf.if %ok {
      %m = llvm.call @surf_commit_scene(%s) : (!llvm.ptr) -> i64
    }
    cf.br ^out(%s : !llvm.ptr)
  ^out(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func @test_render_pacing() -> i64 attributes {test.cases = "desktop,devices,gpu,gpu-gl,gpu-hostmem,gpu-resize,gpu-venus,gpu-wayland,iommu,iommu-fs,splash,stack,text,video,vinput,viommu", test.exclusive} {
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
    %c20 = arith.constant 20 : i64
    %c200 = arith.constant 200 : i64
    %none = func.call @skip() : () -> i1
    cf.cond_br %none, ^nogpu, ^start
  ^nogpu:
    %why = llvm.mlir.addressof @msg_nogpu : !llvm.ptr
    %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %skipped : i64
  ^start:
    %r = func.call @running() : () -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^run, ^out(%r : i64)
  ^run:
    %color = arith.constant 0xFFFFD166 : i64
    %full = arith.constant 255 : i64
    %c1s = arith.constant 1 : i64
    %psc = llvm.call @scene_new(%c20, %c20, %c1s, %color) : (i64, i64, i64, i64) -> !llvm.ptr
    %sf = func.call @rect_surface(%psc) : (!llvm.ptr) -> !llvm.ptr
    %nul = llvm.mlir.zero : !llvm.ptr
    %made = llvm.icmp "ne" %sf, %nul : !llvm.ptr
    %sh = scf.if %made -> (i64) {
      %ns0 = llvm.mlir.zero : !llvm.ptr
      %x = llvm.call @compositor_layer_show(%sf, %c10, %c10, %c20, %c20, %c0, %full, %ns0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      %enomem = arith.constant -12 : i64
      scf.yield %enomem : i64
    }
    %ok3 = arith.cmpi eq, %sh, %c0 : i64
    %e3 = func.call @t_expect(%c0, %ok3, %c3) : (i64, i1, i64) -> i64
    cf.cond_br %ok3, ^paced, ^drop
  ^drop:
    scf.if %made {
      llvm.call @surf_release(%sf) : (!llvm.ptr) -> ()
    }
    %hassc = llvm.icmp "ne" %psc, %nul : !llvm.ptr
    scf.if %hassc {
      llvm.call @scene_free(%psc) : (!llvm.ptr) -> ()
    }
    cf.br ^out(%e3 : i64)
  ^paced:
    // Let the add's frame go out, then count from here.
    %settle = arith.constant 100000000 : i64
    %s0 = llvm.call @sleep_ns(%settle) : (i64) -> i1
    %p0 = func.call @stat(%c0) : (i64) -> i64
    %f0 = func.call @stat(%c3) : (i64) -> i64
    // Continuous damage for 0.5 s: many edits per frame interval, merged.
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %span = arith.constant 500000000 : i64
    %step = arith.constant 2000000 : i64
    %end = arith.addi %t0, %span : i64
    %edits:2 = scf.while (%i = %c0, %bad = %c0) : (i64, i64) -> (i64, i64) {
      %now = llvm.call @monotonic_ns() : () -> i64
      %more = arith.cmpi slt, %now, %end : i64
      scf.condition(%more) %i, %bad : i64, i64
    } do {
    ^bb0(%i: i64, %bad: i64):
      %d = arith.muli %i, %c7 : i64
      %dx = arith.remui %d, %c200 : i64
      %x = arith.addi %c10, %dx : i64
      %ns1 = llvm.mlir.zero : !llvm.ptr
      %rs = llvm.call @compositor_layer_show(%sf, %x, %c10, %c20, %c20, %c0, %full, %ns1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
      %f = arith.cmpi ne, %rs, %c0 : i64
      %f64 = arith.extui %f : i1 to i64
      %nb = arith.addi %bad, %f64 : i64
      %sl = llvm.call @sleep_ns(%step) : (i64) -> i1
      %ni = arith.addi %i, %c1 : i64
      scf.yield %ni, %nb : i64, i64
    }
    %p1 = func.call @stat(%c0) : (i64) -> i64
    %mingap = func.call @stat(%c1) : (i64) -> i64
    %maxgap = func.call @stat(%c2) : (i64) -> i64
    %f1 = func.call @stat(%c3) : (i64) -> i64
    %last = func.call @stat(%c4) : (i64) -> i64
    %presents = arith.subi %p1, %p0 : i64
    %fails = arith.subi %f1, %f0 : i64
    %ok4 = arith.cmpi eq, %edits#1, %c0 : i64
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    %us = arith.constant 1000 : i64
    %mnu = arith.divui %mingap, %us : i64
    %mxu = arith.divui %maxgap, %us : i64
    %m0 = llvm.mlir.addressof @msg_pace : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%presents) : (i64) -> ()
    %m1 = llvm.mlir.addressof @msg_gaps : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%mnu) : (i64) -> ()
    %m2 = llvm.mlir.addressof @msg_dots : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%mxu) : (i64) -> ()
    %m3 = llvm.mlir.addressof @msg_nl : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    // 0.5 s at 60 Hz is 30 ticks.
    %lo = arith.constant 26 : i64
    %hi = arith.constant 32 : i64
    %q0 = arith.cmpi sge, %presents, %lo : i64
    %q1 = arith.cmpi sle, %presents, %hi : i64
    %ok5 = arith.andi %q0, %q1 : i1
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    %gap = arith.constant 16666666 : i64
    %ok6 = arith.cmpi sge, %mingap, %gap : i64
    %e6 = func.call @t_expect(%e5, %ok6, %c6) : (i64, i1, i64) -> i64
    %fz = arith.cmpi eq, %fails, %c0 : i64
    %lz = arith.cmpi eq, %last, %c0 : i64
    %ok7 = arith.andi %fz, %lz : i1
    %e7 = func.call @t_expect(%e6, %ok7, %c7) : (i64, i1, i64) -> i64
    // The layer goes; its frame shows the ground again.
    %p2 = func.call @stat(%c0) : (i64) -> i64
    %rz = llvm.call @compositor_layer_hide(%sf) : (!llvm.ptr) -> i64
    %gone = func.call @presented(%p2) : (i64) -> i1
    llvm.call @surf_release(%sf) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%psc) : (!llvm.ptr) -> ()
    %rzok = arith.cmpi eq, %rz, %c0 : i64
    %ok8 = arith.andi %rzok, %gone : i1
    %e8 = func.call @t_expect(%e7, %ok8, %c8) : (i64, i1, i64) -> i64
    cf.br ^out(%e8 : i64)
  ^out(%e: i64):
    return %e : i64
  }

  func.func @test_render_latency() -> i64 attributes {test.cases = "gpu,splash,stack", test.exclusive} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c15 = arith.constant 15 : i64
    %c20 = arith.constant 20 : i64
    %none = func.call @skip() : () -> i1
    cf.cond_br %none, ^nogpu, ^start
  ^nogpu:
    %why = llvm.mlir.addressof @msg_nogpu : !llvm.ptr
    %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %skipped : i64
  ^start:
    %r = func.call @running() : () -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^run, ^out(%r : i64)
  ^run:
    %color = arith.constant 0xFF66D1FF : i64
    %full = arith.constant 255 : i64
    %psc = llvm.call @scene_new(%c20, %c20, %c1, %color) : (i64, i64, i64, i64) -> !llvm.ptr
    %sf = func.call @rect_surface(%psc) : (!llvm.ptr) -> !llvm.ptr
    %nul = llvm.mlir.zero : !llvm.ptr
    %made = llvm.icmp "ne" %sf, %nul : !llvm.ptr
    %e2 = func.call @t_expect(%c0, %made, %c2) : (i64, i1, i64) -> i64
    cf.cond_br %made, ^measure, ^drop
  ^drop:
    %hassc = llvm.icmp "ne" %psc, %nul : !llvm.ptr
    scf.if %hassc {
      llvm.call @scene_free(%psc) : (!llvm.ptr) -> ()
    }
    cf.br ^out(%e2 : i64)
  ^measure:
    %lat = llvm.alloca %c15 x i64 : (i64) -> !llvm.ptr
    %idle = arith.constant 50000000 : i64
    %phase = arith.constant 1100000 : i64
    %limit = arith.constant 1000000000 : i64
    %bad = scf.for %i = %c0 to %c15 step %c1 iter_args(%nb = %c0) -> (i64) : i64 {
      %ph = arith.muli %i, %phase : i64
      %pause = arith.addi %idle, %ph : i64
      %sl = llvm.call @sleep_ns(%pause) : (i64) -> i1
      %p0 = func.call @stat(%c0) : (i64) -> i64
      %d = arith.muli %i, %c7 : i64
      %x = arith.addi %c10, %d : i64
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %rs = llvm.call @compositor_layer_show(%sf, %x, %c10, %c20, %c20, %c0, %full, %nul) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
      %t1 = scf.while (%t = %t0) : (i64) -> i64 {
        %p = func.call @stat(%c0) : (i64) -> i64
        %wait = arith.cmpi sle, %p, %p0 : i64
        %dt = arith.subi %t, %t0 : i64
        %young = arith.cmpi slt, %dt, %limit : i64
        %more = arith.andi %wait, %young : i1
        scf.condition(%more) %t : i64
      } do {
      ^bb0(%t: i64):
        %tn = llvm.call @monotonic_ns() : () -> i64
        scf.yield %tn : i64
      }
      %dt = arith.subi %t1, %t0 : i64
      %lp = llvm.getelementptr %lat[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %dt, %lp : i64, !llvm.ptr
      %late = arith.cmpi sge, %dt, %limit : i64
      %err = arith.cmpi ne, %rs, %c0 : i64
      %b = arith.ori %late, %err : i1
      %b64 = arith.extui %b : i1 to i64
      %nb1 = arith.addi %nb, %b64 : i64
      scf.yield %nb1 : i64
    }
    // Median and maximum (insertion sort of the 15).
    scf.for %i = %c1 to %c15 step %c1 : i64 {
      %pi = llvm.getelementptr %lat[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %pi : !llvm.ptr -> i64
      %j = scf.while (%j = %i) : (i64) -> i64 {
        %pos = arith.cmpi sgt, %j, %c0 : i64
        %go = scf.if %pos -> (i1) {
          %jm = arith.subi %j, %c1 : i64
          %pp = llvm.getelementptr %lat[%jm] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %u = llvm.load %pp : !llvm.ptr -> i64
          %gt = arith.cmpi sgt, %u, %v : i64
          scf.yield %gt : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%go) %j : i64
      } do {
      ^bb0(%j: i64):
        %jm = arith.subi %j, %c1 : i64
        %pp = llvm.getelementptr %lat[%jm] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %u = llvm.load %pp : !llvm.ptr -> i64
        %pj = llvm.getelementptr %lat[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %u, %pj : i64, !llvm.ptr
        scf.yield %jm : i64
      }
      %pj = llvm.getelementptr %lat[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %pj : i64, !llvm.ptr
    }
    %c14 = arith.constant 14 : i64
    %pm = llvm.getelementptr %lat[%c7] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %px = llvm.getelementptr %lat[%c14] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %med = llvm.load %pm : !llvm.ptr -> i64
    %mx = llvm.load %px : !llvm.ptr -> i64
    %us = arith.constant 1000 : i64
    %medu = arith.divui %med, %us : i64
    %mxu = arith.divui %mx, %us : i64
    %m0 = llvm.mlir.addressof @msg_lat : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%medu) : (i64) -> ()
    %m1 = llvm.mlir.addressof @msg_lat_max : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%mxu) : (i64) -> ()
    %m2 = llvm.mlir.addressof @msg_us : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    %allok = arith.cmpi eq, %bad, %c0 : i64
    %e3 = func.call @t_expect(%e2, %allok, %c3) : (i64, i1, i64) -> i64
    %p2 = func.call @stat(%c0) : (i64) -> i64
    %rz = llvm.call @compositor_layer_hide(%sf) : (!llvm.ptr) -> i64
    %gone = func.call @presented(%p2) : (i64) -> i1
    llvm.call @surf_release(%sf) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%psc) : (!llvm.ptr) -> ()
    %rzok = arith.cmpi eq, %rz, %c0 : i64
    %ok4 = arith.andi %rzok, %gone : i1
    %c4 = arith.constant 4 : i64
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    cf.br ^out(%e4 : i64)
  ^out(%e: i64):
    return %e : i64
  }

  // Whether scanout 0 is enabled at w x h in the GPU's display layout.
  func.func private @display_is(%w: i64, %h: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %rect = llvm.alloca %c1 x !llvm.array<4 x i32> {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %en = llvm.call @gpu_display(%c0, %rect) : (i64, !llvm.ptr) -> i64
    %w32 = layout.load %rect, @gpu_rect::@width : !llvm.ptr -> i32
    %h32 = layout.load %rect, @gpu_rect::@height : !llvm.ptr -> i32
    %dw = arith.extui %w32 : i32 to i64
    %dh = arith.extui %h32 : i32 to i64
    %on = arith.cmpi eq, %en, %c1 : i64
    %wok = arith.cmpi eq, %dw, %w : i64
    %hok = arith.cmpi eq, %dh, %h : i64
    %a = arith.andi %on, %wok : i1
    %r = arith.andi %a, %hok : i1
    return %r : i1
  }

  // Whether the compositor's surfaces are w x h.
  func.func private @compositor_is(%w: i64, %h: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %wp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @compositor_surface_size(%wp, %hp) : (!llvm.ptr, !llvm.ptr) -> i64
    %cw = llvm.load %wp : !llvm.ptr -> i64
    %ch = llvm.load %hp : !llvm.ptr -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %wok = arith.cmpi eq, %cw, %w : i64
    %hok = arith.cmpi eq, %ch, %h : i64
    %a = arith.andi %ok, %wok : i1
    %b = arith.andi %a, %hok : i1
    return %b : i1
  }

  func.func @test_render_resize() -> i64 attributes {test.cases = "gpu-resize", test.timeout_ms = 90000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %w = arith.constant 800 : i64
    %h = arith.constant 600 : i64
    %false = arith.constant false
    %true = arith.constant true
    %step = arith.constant 10000000 : i64
    %none = func.call @skip() : () -> i1
    cf.cond_br %none, ^nogpu, ^start
  ^nogpu:
    %why = llvm.mlir.addressof @msg_nogpu : !llvm.ptr
    %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %skipped : i64
  ^start:
    %r = func.call @running() : () -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^run, ^out(%r : i64)
  ^run:
    // A fill layer (COMP_STYLE_FILL) shown at a small rect covers the
    // display at once, keeps it through an animation, and covers the new
    // size when the listener runs (after the rebuild, before the frame at
    // the new size).
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %black = arith.constant 0xFF000000 : i64
    %fsc = llvm.call @scene_new(%c16, %c16, %c1, %black) : (i64, i64, i64, i64) -> !llvm.ptr
    %fsf = llvm.call @surf_new_scene(%fsc, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %fcm = llvm.call @surf_commit_scene(%fsf) : (!llvm.ptr) -> i64
    %ssz = layout.size @comp_style
    %fst = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %zb = arith.constant 0 : i8
    %ms = llvm.call @memset(%fst, %zb, %ssz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %fillf = layout.constant @COMP_STYLE_FILL
    layout.store %fillf, %fst, @comp_style::@flags : i64, !llvm.ptr
    %c5f = arith.constant 5 : i64
    %c10f = arith.constant 10 : i64
    %fs = llvm.call @compositor_layer_show(%fsf, %c5f, %c5f, %c10f, %c10f, %c0, %c255, %fst) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %lin = layout.constant @CURVE_LINEAR
    %znul = llvm.mlir.zero : !llvm.ptr
    %c100 = arith.constant 100 : i64
    %fa = llvm.call @compositor_layer_animate(%fsf, %c5f, %c5f, %c10f, %c10f, %c255, %c100, %lin, %c0, %znul, %znul) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %w0p = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %h0p = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %sz0 = llvm.call @compositor_surface_size(%w0p, %h0p) : (!llvm.ptr, !llvm.ptr) -> i64
    %w0 = llvm.load %w0p : !llvm.ptr -> i64
    %h0 = llvm.load %h0p : !llvm.ptr -> i64
    %fo = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %fr = llvm.call @compositor_layer_state(%fsf, %fo) : (!llvm.ptr, !llvm.ptr) -> i64
    %fx = llvm.load %fo : !llvm.ptr -> i64
    %fo1 = llvm.getelementptr %fo[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %fo2 = llvm.getelementptr %fo[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %fo3 = llvm.getelementptr %fo[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %fy = llvm.load %fo1 : !llvm.ptr -> i64
    %fw = llvm.load %fo2 : !llvm.ptr -> i64
    %fh = llvm.load %fo3 : !llvm.ptr -> i64
    %v0 = arith.ori %fs, %fa : i64
    %v1 = arith.ori %v0, %fr : i64
    %v2 = arith.ori %v1, %fx : i64
    %v3 = arith.ori %v2, %fy : i64
    %u0 = arith.cmpi eq, %v3, %c0 : i64
    %u1 = arith.cmpi eq, %fw, %w0 : i64
    %u2 = arith.cmpi eq, %fh, %h0 : i64
    %u01 = arith.andi %u0, %u1 : i1
    %ok1 = arith.andi %u01, %u2 : i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %lfn = work.fn_addr @display_seen
    %rl = llvm.call @compositor_display_listen(%lfn, %fsf) : (!llvm.ptr, !llvm.ptr) -> i64
    %e2 = arith.addi %e1, %c0 : i64
    // The generation is read before the request goes out, so the change
    // it causes is a later generation.
    %gen0 = llvm.call @gpu_display_gen() : () -> i64
    %m = llvm.mlir.addressof @msg_resize : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %span = arith.constant 30000000000 : i64
    %end = arith.addi %t0, %span : i64
    // Every new generation re-reads scanout 0 (QEMU may report other
    // changes first).
    %seen:2 = scf.while (%g = %gen0, %found = %false) : (i64, i1) -> (i64, i1) {
      %now = llvm.call @monotonic_ns() : () -> i64
      %early = arith.cmpi slt, %now, %end : i64
      %nf = arith.xori %found, %true : i1
      %more = arith.andi %early, %nf : i1
      scf.condition(%more) %g, %found : i64, i1
    } do {
    ^bb0(%g: i64, %found: i1):
      %sl = llvm.call @sleep_ns(%step) : (i64) -> i1
      %ng = llvm.call @gpu_display_gen() : () -> i64
      %new = arith.cmpi ne, %ng, %g : i64
      %f = scf.if %new -> (i1) {
        %is = func.call @display_is(%w, %h) : (i64, i64) -> i1
        scf.yield %is : i1
      } else {
        scf.yield %false : i1
      }
      scf.yield %ng, %f : i64, i1
    }
    %e3 = func.call @t_expect(%e2, %seen#1, %c3) : (i64, i1, i64) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %span2 = arith.constant 5000000000 : i64
    %end2 = arith.addi %t1, %span2 : i64
    %took = scf.while (%done = %false) : (i1) -> i1 {
      %now = llvm.call @monotonic_ns() : () -> i64
      %early = arith.cmpi slt, %now, %end2 : i64
      %nd = arith.xori %done, %true : i1
      %more = arith.andi %early, %nd : i1
      scf.condition(%more) %done : i1
    } do {
    ^bb0(%done: i1):
      %is = func.call @compositor_is(%w, %h) : (i64, i64) -> i1
      %wait = arith.xori %is, %true : i1
      scf.if %wait {
        %sl = llvm.call @sleep_ns(%step) : (i64) -> i1
      }
      scf.yield %is : i1
    }
    %e4 = func.call @t_expect(%e3, %took, %c4) : (i64, i1, i64) -> i64
    // The frame at the new size follows the rebuild in the same tick.
    %settle = arith.constant 200000000 : i64
    %sl2 = llvm.call @sleep_ns(%settle) : (i64) -> i1
    %stats = llvm.alloca %c1 x !llvm.array<6 x i64> : (i64) -> !llvm.ptr
    %rst = llvm.call @compositor_stats(%stats) : (!llvm.ptr) -> i64
    %flp = llvm.getelementptr %stats[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %lsp = llvm.getelementptr %stats[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %fails = llvm.load %flp : !llvm.ptr -> i64
    %last = llvm.load %lsp : !llvm.ptr -> i64
    %s0 = arith.cmpi eq, %rst, %c0 : i64
    %f0 = arith.cmpi eq, %fails, %c0 : i64
    %l0 = arith.cmpi eq, %last, %c0 : i64
    %s1 = arith.andi %s0, %f0 : i1
    %ok5 = arith.andi %s1, %l0 : i1
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    // The listener saw the rebuild at 800 x 600 and the scale.
    %sd = llvm.mlir.addressof @seen_display : !llvm.ptr
    %sd1 = llvm.getelementptr %sd[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %sd2 = llvm.getelementptr %sd[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %sd3 = llvm.getelementptr %sd[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %calls = llvm.load %sd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %lw = llvm.load %sd1 : !llvm.ptr -> i64
    %lh = llvm.load %sd2 : !llvm.ptr -> i64
    %ls = llvm.load %sd3 : !llvm.ptr -> i64
    %sc = llvm.call @compositor_scale() : () -> i64
    %q0 = arith.cmpi eq, %rl, %c0 : i64
    %q1 = arith.cmpi sgt, %calls, %c0 : i64
    %q2 = arith.cmpi eq, %lw, %w : i64
    %q3 = arith.cmpi eq, %lh, %h : i64
    %q4 = arith.cmpi eq, %ls, %sc : i64
    %q01 = arith.andi %q0, %q1 : i1
    %q23 = arith.andi %q2, %q3 : i1
    %q014 = arith.andi %q01, %q4 : i1
    %ok6 = arith.andi %q014, %q23 : i1
    %e6 = func.call @t_expect(%e5, %ok6, %c6) : (i64, i1, i64) -> i64
    // The fill layer covered 800 x 600 from the rebuild's own tick.
    %sfp = llvm.mlir.addressof @seen_fill : !llvm.ptr
    %sf1 = llvm.getelementptr %sfp[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %sf2 = llvm.getelementptr %sfp[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %sf3 = llvm.getelementptr %sfp[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %gx = llvm.load %sfp : !llvm.ptr -> i64
    %gy = llvm.load %sf1 : !llvm.ptr -> i64
    %gw = llvm.load %sf2 : !llvm.ptr -> i64
    %gh = llvm.load %sf3 : !llvm.ptr -> i64
    %gxy = arith.ori %gx, %gy : i64
    %k0 = arith.cmpi eq, %gxy, %c0 : i64
    %k1 = arith.cmpi eq, %gw, %w : i64
    %k2 = arith.cmpi eq, %gh, %h : i64
    %k01 = arith.andi %k0, %k1 : i1
    %ok7 = arith.andi %k01, %k2 : i1
    %c7 = arith.constant 7 : i64
    %e7 = func.call @t_expect(%e6, %ok7, %c7) : (i64, i1, i64) -> i64
    cf.br ^out(%e7 : i64)
  ^out(%e: i64):
    return %e : i64
  }

  func.func @test_render_view() -> i64 attributes {test.cases = "desktop,devices,gpu,gpu-gl,gpu-hostmem,gpu-resize,gpu-venus,gpu-wayland,iommu,iommu-fs,splash,stack,text,video,vinput,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %iw = arith.constant 96 : i64
    %ih = arith.constant 64 : i64
    %einval = arith.constant -22 : i64
    %opaque = arith.constant 0xFF000000 : i64
    %none = func.call @skip() : () -> i1
    cf.cond_br %none, ^nogpu, ^start
  ^nogpu:
    %why = llvm.mlir.addressof @msg_nogpu : !llvm.ptr
    %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %skipped : i64
  ^start:
    %r = func.call @running() : () -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^run, ^out(%r : i64)
  ^run:
    %wp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %rs = llvm.call @compositor_surface_size(%wp, %hp) : (!llvm.ptr, !llvm.ptr) -> i64
    %sw = llvm.load %wp : !llvm.ptr -> i64
    %sh = llvm.load %hp : !llvm.ptr -> i64
    %s0 = arith.cmpi eq, %rs, %c0 : i64
    %s1 = arith.cmpi sge, %sw, %iw : i64
    %s2 = arith.cmpi sge, %sh, %ih : i64
    %s01 = arith.andi %s0, %s1 : i1
    %ok3 = arith.andi %s01, %s2 : i1
    %e3 = func.call @t_expect(%c0, %ok3, %c3) : (i64, i1, i64) -> i64
    %n = arith.muli %iw, %ih : i64
    %bytes = arith.muli %n, %c4 : i64
    %px = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    scf.for %y = %c0 to %ih step %c1 : i64 {
      scf.for %x = %c0 to %iw step %c1 : i64 {
        %r8 = arith.muli %x, %c2 : i64
        %g8 = arith.muli %y, %c3 : i64
        %b8 = arith.xori %x, %y : i64
        %rr = arith.andi %r8, %c255 : i64
        %gg = arith.andi %g8, %c255 : i64
        %bb = arith.andi %b8, %c255 : i64
        %rs16 = arith.shli %rr, %c16 : i64
        %gs8 = arith.shli %gg, %c8 : i64
        %v0 = arith.ori %opaque, %rs16 : i64
        %v1 = arith.ori %v0, %gs8 : i64
        %v2 = arith.ori %v1, %bb : i64
        %v = arith.trunci %v2 : i64 to i32
        %row = arith.muli %y, %iw : i64
        %i = arith.addi %row, %x : i64
        %pp = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %v, %pp : i32, !llvm.ptr
      }
    }
    %nt = llvm.mlir.zero : !llvm.ptr
    %b0 = llvm.call @screen_show_words(%px, %c0, %ih, %nt) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %sw1 = arith.addi %sw, %c1 : i64
    %b1 = llvm.call @screen_show_words(%px, %sw1, %ih, %nt) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %q0 = arith.cmpi eq, %b0, %einval : i64
    %q1 = arith.cmpi eq, %b1, %einval : i64
    %ok4 = arith.andi %q0, %q1 : i1
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    %p0 = func.call @stat(%c0) : (i64) -> i64
    %tag = llvm.mlir.addressof @tag_screen : !llvm.ptr
    %rv = llvm.call @screen_show_words(%px, %iw, %ih, %tag) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    // The image was copied: the buffer may go at once.
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    %ok5 = arith.cmpi eq, %rv, %c0 : i64
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    %shown = func.call @presented(%p0) : (i64) -> i1
    %e6 = func.call @t_expect(%e5, %shown, %c6) : (i64, i1, i64) -> i64
    %hold = arith.constant 3000000000 : i64
    %slept = llvm.call @sleep_ns(%hold) : (i64) -> i1
    cf.br ^out(%e6 : i64)
  ^out(%e: i64):
    return %e : i64
  }

  func.func @test_render_meter() -> i64 attributes {test.cases = "devices,iommu,iommu-fs,video,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c20 = arith.constant 20 : i64
    %rate = arith.constant 48000 : i64
    %period = arith.constant 960 : i64
    %none = func.call @skip() : () -> i1
    %snd = llvm.call @snd_available() : () -> i1
    %true = arith.constant true
    %nosnd = arith.xori %snd, %true : i1
    %skip = arith.ori %none, %nosnd : i1
    cf.cond_br %skip, ^nodev, ^start
  ^nodev:
    %why = llvm.mlir.addressof @msg_nosnd : !llvm.ptr
    %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %skipped : i64
  ^start:
    %r = func.call @running() : () -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^sink, ^out(%r : i64)
  ^sink:
    %sink = llvm.call @au_sink_new(%rate, %c2, %period) : (i64, i64, i64) -> !llvm.ptr
    %ro = llvm.call @au_sink_open(%sink) : (!llvm.ptr) -> i64
    %ok3 = arith.cmpi eq, %ro, %c0 : i64
    cf.cond_br %ok3, ^play, ^out(%c3 : i64)
  ^play:
    // One period of 1 kHz at 0.5, stereo f32 (exactly 20 cycles, so the
    // same period repeats seamlessly).
    %n = arith.muli %period, %c2 : i64
    %c4b = arith.constant 4 : i64
    %bytes = arith.muli %n, %c4b : i64
    %buf = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %twopi = arith.constant 6.283185307179586 : f64
    %f = arith.constant 1000.0 : f64
    %ratef = arith.constant 48000.0 : f64
    %amp = arith.constant 0.5 : f64
    scf.for %i = %c0 to %period step %c1 : i64 {
      %if = arith.sitofp %i : i64 to f64
      %ph0 = arith.mulf %twopi, %f : f64
      %ph1 = arith.mulf %ph0, %if : f64
      %ph = arith.divf %ph1, %ratef : f64
      %sv = math.sin %ph : f64
      %v64 = arith.mulf %sv, %amp : f64
      %v = arith.truncf %v64 : f64 to f32
      %i2 = arith.muli %i, %c2 : i64
      %pl = llvm.getelementptr %buf[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %pr = llvm.getelementptr %pl[1] : (!llvm.ptr) -> !llvm.ptr, f32
      llvm.store %v, %pl : f32, !llvm.ptr
      llvm.store %v, %pr : f32, !llvm.ptr
    }
    %p0 = func.call @stat(%c0) : (i64) -> i64
    // 20 periods (0.4 s), paced by the device queue.
    %bad = scf.for %k = %c0 to %c20 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %w = llvm.call @au_sink_write(%sink, %buf, %period) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %short = arith.cmpi ne, %w, %period : i64
      %s64 = arith.extui %short : i1 to i64
      %b1 = arith.addi %b, %s64 : i64
      scf.yield %b1 : i64
    }
    %pk = llvm.call @audio_peak(%period) : (i64) -> i64
    %p1 = func.call @stat(%c0) : (i64) -> i64
    %rc = llvm.call @au_sink_close(%sink) : (!llvm.ptr) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %w0 = arith.cmpi eq, %bad, %c0 : i64
    %w1 = arith.cmpi eq, %rc, %c0 : i64
    %ok4 = arith.andi %w0, %w1 : i1
    %e4 = func.call @t_expect(%c0, %ok4, %c4) : (i64, i1, i64) -> i64
    // The tone's peak: 0.5 full scale (16383 or 16384 after rounding).
    %lo = arith.constant 16300 : i64
    %hi = arith.constant 16384 : i64
    %k0 = arith.cmpi sge, %pk, %lo : i64
    %k1 = arith.cmpi sle, %pk, %hi : i64
    %pkok = arith.andi %k0, %k1 : i1
    // The meter presented frames while the tone played.
    %drew = arith.cmpi sgt, %p1, %p0 : i64
    %ok5 = arith.andi %pkok, %drew : i1
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    // Silence: the hiding frame, then nothing for 0.3 s.
    %settle = arith.constant 300000000 : i64
    %s0 = llvm.call @sleep_ns(%settle) : (i64) -> i1
    %p2 = func.call @stat(%c0) : (i64) -> i64
    %s1 = llvm.call @sleep_ns(%settle) : (i64) -> i1
    %p3 = func.call @stat(%c0) : (i64) -> i64
    %ok6 = arith.cmpi eq, %p3, %p2 : i64
    %e6 = func.call @t_expect(%e5, %ok6, %c6) : (i64, i1, i64) -> i64
    cf.br ^out(%e6 : i64)
  ^out(%e: i64):
    return %e : i64
  }

  //===-- layers ----------------------------------------------------------===//

  // The display listener of test_render_resize: {calls, w, h, scale}.
  func.func private @display_seen(%ctx: !llvm.ptr, %w: i64, %h: i64, %scale: i64) {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @seen_display : !llvm.ptr
    %g1 = llvm.getelementptr %g[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %g2 = llvm.getelementptr %g[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %g3 = llvm.getelementptr %g[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %w, %g1 : i64, !llvm.ptr
    llvm.store %h, %g2 : i64, !llvm.ptr
    llvm.store %scale, %g3 : i64, !llvm.ptr
    // ctx: test_render_resize's fill layer (null: none).
    %z = llvm.mlir.zero : !llvm.ptr
    %hasf = llvm.icmp "ne" %ctx, %z : !llvm.ptr
    scf.if %hasf {
      %c0 = arith.constant 0 : i64
      %c4 = arith.constant 4 : i64
      %c6 = arith.constant 6 : i64
      %out = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
      %r = llvm.call @compositor_layer_state(%ctx, %out) : (!llvm.ptr, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %r, %c0 : i64
      scf.if %ok {
        %f = llvm.mlir.addressof @seen_fill : !llvm.ptr
        %b = arith.constant 32 : i64
        %cp = llvm.call @memcpy(%f, %out, %b) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
    }
    %o = llvm.atomicrmw add %g, %c1 acq_rel : !llvm.ptr, i64
    return
  }

  // Completion record k (3 words {calls, completed, surf} of @done_recs).
  func.func private @rec(%k: i64) -> !llvm.ptr {
    %c3 = arith.constant 3 : i64
    %g = llvm.mlir.addressof @done_recs : !llvm.ptr
    %o = arith.muli %k, %c3 : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  // A layer completion (the compositor's task): ctx is a record.
  func.func private @on_done(%ctx: !llvm.ptr, %sf: !llvm.ptr, %completed: i64) {
    %c1 = arith.constant 1 : i64
    %p1 = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %completed, %p1 : i64, !llvm.ptr
    %sv = llvm.ptrtoint %sf : !llvm.ptr to i64
    llvm.store %sv, %p2 : i64, !llvm.ptr
    %o = llvm.atomicrmw add %ctx, %c1 acq_rel : !llvm.ptr, i64
    return
  }
  // Waits at most 3 s for record r to count n calls; whether it did.
  func.func private @calls(%r: !llvm.ptr, %n: i64) -> i1 {
    %false = arith.constant false
    %true = arith.constant true
    %step = arith.constant 5000000 : i64
    %span = arith.constant 3000000000 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %end = arith.addi %t0, %span : i64
    %got = scf.while (%ok = %false) : (i1) -> i1 {
      %now = llvm.call @monotonic_ns() : () -> i64
      %early = arith.cmpi slt, %now, %end : i64
      %no = arith.xori %ok, %true : i1
      %more = arith.andi %early, %no : i1
      scf.condition(%more) %ok : i1
    } do {
    ^bb0(%ok: i1):
      %c = llvm.load %r atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %have = arith.cmpi sge, %c, %n : i64
      %wait = arith.xori %have, %true : i1
      scf.if %wait {
        %sl = llvm.call @sleep_ns(%step) : (i64) -> i1
      }
      scf.yield %have : i1
    }
    return %got : i1
  }
  // Record r's {calls, completed, surf}.
  func.func private @rec_read(%r: !llvm.ptr) -> (i64, i64, !llvm.ptr) {
    %n = llvm.load %r atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %p1 = llvm.getelementptr %r[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %r[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %c = llvm.load %p1 : !llvm.ptr -> i64
    %sv = llvm.load %p2 : !llvm.ptr -> i64
    %s = llvm.inttoptr %sv : i64 to !llvm.ptr
    return %n, %c, %s : i64, i64, !llvm.ptr
  }
  // compositor_layer_state word k of sf, or the error (k < 0 ignored).
  func.func private @lstate(%sf: !llvm.ptr, %k: i64) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %out = llvm.alloca %c1 x !llvm.array<6 x i64> : (i64) -> !llvm.ptr
    %r = llvm.call @compositor_layer_state(%sf, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %p = llvm.getelementptr %out[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %r, %v : i64, i64
  }

  func.func @test_render_layers() -> i64 attributes {test.cases = "desktop,devices,gpu,gpu-gl,gpu-hostmem,gpu-resize,gpu-venus,gpu-wayland,iommu,iommu-fs,splash,stack,video,viommu"} {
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
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c40 = arith.constant 40 : i64
    %c50 = arith.constant 50 : i64
    %c60 = arith.constant 60 : i64
    %c100 = arith.constant 100 : i64
    %c120 = arith.constant 120 : i64
    %c200 = arith.constant 200 : i64
    %c255 = arith.constant 255 : i64
    %c2000 = arith.constant 2000 : i64
    %einval = arith.constant -22 : i64
    %enoent = arith.constant -2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %none = func.call @skip() : () -> i1
    cf.cond_br %none, ^nogpu, ^start
  ^nogpu:
    %why = llvm.mlir.addressof @msg_nogpu : !llvm.ptr
    %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %skipped : i64
  ^start:
    %r = func.call @running() : () -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^run, ^out(%r : i64)
  ^run:
    %col = arith.constant 0xFF32D74B : i64
    %one = arith.constant 1 : i64
    %sc1 = llvm.call @scene_new(%c16, %c16, %one, %col) : (i64, i64, i64, i64) -> !llvm.ptr
    %sc2 = llvm.call @scene_new(%c16, %c16, %one, %col) : (i64, i64, i64, i64) -> !llvm.ptr
    %sc3 = llvm.call @scene_new(%c16, %c16, %one, %col) : (i64, i64, i64, i64) -> !llvm.ptr
    %sc4 = llvm.call @scene_new(%c16, %c16, %one, %col) : (i64, i64, i64, i64) -> !llvm.ptr
    %s1 = func.call @rect_surface(%sc1) : (!llvm.ptr) -> !llvm.ptr
    %s2 = func.call @rect_surface(%sc2) : (!llvm.ptr) -> !llvm.ptr
    %s3 = func.call @rect_surface(%sc3) : (!llvm.ptr) -> !llvm.ptr
    %s4 = func.call @rect_surface(%sc4) : (!llvm.ptr) -> !llvm.ptr
    %m1 = llvm.icmp "ne" %s1, %z : !llvm.ptr
    %m2 = llvm.icmp "ne" %s2, %z : !llvm.ptr
    %m3 = llvm.icmp "ne" %s3, %z : !llvm.ptr
    %m4 = llvm.icmp "ne" %s4, %z : !llvm.ptr
    %m12 = arith.andi %m1, %m2 : i1
    %m34 = arith.andi %m3, %m4 : i1
    %made = arith.andi %m12, %m34 : i1
    %e2 = func.call @t_expect(%c0, %made, %c2) : (i64, i1, i64) -> i64
    cf.cond_br %made, ^errors, ^out(%e2 : i64)
  ^errors:
    // Argument errors.
    %b0 = llvm.call @compositor_layer_show(%s1, %c0, %c0, %c0, %c16, %c0, %c255, %z) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %q3 = arith.cmpi eq, %b0, %einval : i64
    %e3 = func.call @t_expect(%e2, %q3, %c3) : (i64, i1, i64) -> i64
    %ssz = layout.size @comp_style
    %bad = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    layout.store %c0, %bad, @comp_style::@radius : i64, !llvm.ptr
    layout.store %c7, %bad, @comp_style::@material : i64, !llvm.ptr
    layout.store %c0, %bad, @comp_style::@shadow : i64, !llvm.ptr
    layout.store %c0, %bad, @comp_style::@border_w : i64, !llvm.ptr
    layout.store %c0, %bad, @comp_style::@border_color : i64, !llvm.ptr
    %sflags1 = arith.constant 0 : i64
    layout.store %sflags1, %bad, @comp_style::@flags : i64, !llvm.ptr
    %b1 = llvm.call @compositor_layer_show(%s1, %c0, %c0, %c16, %c16, %c0, %c255, %bad) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %q4a = arith.cmpi eq, %b1, %einval : i64
    // An unknown style flag is refused too.
    %c2f = arith.constant 2 : i64
    layout.store %c0, %bad, @comp_style::@material : i64, !llvm.ptr
    layout.store %c2f, %bad, @comp_style::@flags : i64, !llvm.ptr
    %b1f = llvm.call @compositor_layer_show(%s1, %c0, %c0, %c16, %c16, %c0, %c255, %bad) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %q4b = arith.cmpi eq, %b1f, %einval : i64
    %q4 = arith.andi %q4a, %q4b : i1
    %e4 = func.call @t_expect(%e3, %q4, %c4) : (i64, i1, i64) -> i64
    %b2 = llvm.call @compositor_layer_hide(%s1) : (!llvm.ptr) -> i64
    %q5 = arith.cmpi eq, %b2, %enoent : i64
    %e5 = func.call @t_expect(%e4, %q5, %c5) : (i64, i1, i64) -> i64
    %lin = layout.constant @CURVE_LINEAR
    %b3 = llvm.call @compositor_layer_animate(%s1, %c0, %c0, %c16, %c16, %c255, %c50, %lin, %c0, %z, %z) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %q6 = arith.cmpi eq, %b3, %enoent : i64
    %e6 = func.call @t_expect(%e5, %q6, %c6) : (i64, i1, i64) -> i64
    %b4 = llvm.call @compositor_layer_swap(%s1, %s2) : (!llvm.ptr, !llvm.ptr) -> i64
    %q7 = arith.cmpi eq, %b4, %enoent : i64
    %e7 = func.call @t_expect(%e6, %q7, %c7) : (i64, i1, i64) -> i64
    %b5, %b5v = func.call @lstate(%s1, %c0) : (!llvm.ptr, i64) -> (i64, i64)
    %q8 = arith.cmpi eq, %b5, %enoent : i64
    %e8 = func.call @t_expect(%e7, %q8, %c8) : (i64, i1, i64) -> i64
    // An animation with COMP_ANIM_HIDE: completes once with 1, the layer
    // gone after it lands.
    %hideflag = layout.constant @COMP_ANIM_HIDE
    %r1 = func.call @rec(%c0) : (i64) -> !llvm.ptr
    %r2a = func.call @rec(%c1) : (i64) -> !llvm.ptr
    %r2b = func.call @rec(%c2) : (i64) -> !llvm.ptr
    %r3 = func.call @rec(%c3) : (i64) -> !llvm.ptr
    %r4 = func.call @rec(%c4) : (i64) -> !llvm.ptr
    %done = work.fn_addr @on_done
    %a0 = llvm.call @compositor_layer_show(%s1, %c20, %c20, %c16, %c16, %c0, %c255, %z) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %a1 = llvm.call @compositor_layer_animate(%s1, %c60, %c20, %c16, %c16, %c0, %c50, %lin, %hideflag, %done, %r1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %w1 = func.call @calls(%r1, %c1) : (!llvm.ptr, i64) -> i1
    %n1, %d1, %f1 = func.call @rec_read(%r1) : (!llvm.ptr) -> (i64, i64, !llvm.ptr)
    %g1, %g1v = func.call @lstate(%s1, %c0) : (!llvm.ptr, i64) -> (i64, i64)
    %q9a = arith.cmpi eq, %a0, %c0 : i64
    %q9b = arith.cmpi eq, %a1, %c0 : i64
    %q9c = arith.cmpi eq, %n1, %c1 : i64
    %q9d = arith.cmpi eq, %d1, %c1 : i64
    %q9ab = arith.andi %q9a, %q9b : i1
    %q9cd = arith.andi %q9c, %q9d : i1
    %q9w = arith.andi %q9ab, %w1 : i1
    %q9 = arith.andi %q9w, %q9cd : i1
    %e9 = func.call @t_expect(%e8, %q9, %c9) : (i64, i1, i64) -> i64
    %q10 = arith.cmpi eq, %g1, %enoent : i64
    %c10 = arith.constant 10 : i64
    %e10 = func.call @t_expect(%e9, %q10, %c10) : (i64, i1, i64) -> i64
    // A second animate supersedes the first.
    %c40b = arith.constant 40 : i64
    %a2 = llvm.call @compositor_layer_show(%s2, %c20, %c40b, %c16, %c16, %c0, %c255, %z) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %a3 = llvm.call @compositor_layer_animate(%s2, %c200, %c40b, %c16, %c16, %c255, %c2000, %lin, %c0, %done, %r2a) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %quint = layout.constant @CURVE_EASE_OUT_QUINT
    %a4 = llvm.call @compositor_layer_animate(%s2, %c100, %c40b, %c16, %c16, %c255, %c50, %quint, %c0, %done, %r2b) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %w2 = func.call @calls(%r2b, %c1) : (!llvm.ptr, i64) -> i1
    %n2a, %d2a, %f2a = func.call @rec_read(%r2a) : (!llvm.ptr) -> (i64, i64, !llvm.ptr)
    %n2b, %d2b, %f2b = func.call @rec_read(%r2b) : (!llvm.ptr) -> (i64, i64, !llvm.ptr)
    %q11a = arith.cmpi eq, %n2a, %c1 : i64
    %q11b = arith.cmpi eq, %d2a, %c0 : i64
    %q11c = arith.cmpi eq, %d2b, %c1 : i64
    %q11d = arith.cmpi eq, %a4, %c0 : i64
    %q11ab = arith.andi %q11a, %q11b : i1
    %q11cd = arith.andi %q11c, %q11d : i1
    %q11w = arith.andi %q11ab, %w2 : i1
    %q11 = arith.andi %q11w, %q11cd : i1
    %c11 = arith.constant 11 : i64
    %e11 = func.call @t_expect(%e10, %q11, %c11) : (i64, i1, i64) -> i64
    %g2, %g2x = func.call @lstate(%s2, %c0) : (!llvm.ptr, i64) -> (i64, i64)
    %g2b, %g2an = func.call @lstate(%s2, %c5) : (!llvm.ptr, i64) -> (i64, i64)
    %q12a = arith.cmpi eq, %g2, %c0 : i64
    %q12b = arith.cmpi eq, %g2x, %c100 : i64
    %q12c = arith.cmpi eq, %g2an, %c0 : i64
    %q12ab = arith.andi %q12a, %q12b : i1
    %q12 = arith.andi %q12ab, %q12c : i1
    %c12 = arith.constant 12 : i64
    %e12 = func.call @t_expect(%e11, %q12, %c12) : (i64, i1, i64) -> i64
    %curve9 = arith.constant 9 : i64
    %b6 = llvm.call @compositor_layer_animate(%s2, %c0, %c0, %c16, %c16, %c255, %c50, %curve9, %c0, %z, %z) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %b7 = llvm.call @compositor_layer_animate(%s2, %c0, %c0, %c16, %c16, %c255, %c50, %lin, %c2, %z, %z) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %q13a = arith.cmpi eq, %b6, %einval : i64
    %q13b = arith.cmpi eq, %b7, %einval : i64
    %q13 = arith.andi %q13a, %q13b : i1
    %c13 = arith.constant 13 : i64
    %e13 = func.call @t_expect(%e12, %q13, %c13) : (i64, i1, i64) -> i64
    // A swap keeps the running animation.
    %a5 = llvm.call @compositor_layer_show(%s3, %c20, %c60, %c16, %c16, %c0, %c255, %z) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %a6 = llvm.call @compositor_layer_animate(%s3, %c120, %c60, %c16, %c16, %c255, %c200, %lin, %c0, %done, %r3) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %a7 = llvm.call @compositor_layer_swap(%s3, %s4) : (!llvm.ptr, !llvm.ptr) -> i64
    %q14 = arith.cmpi eq, %a7, %c0 : i64
    %c14 = arith.constant 14 : i64
    %e14 = func.call @t_expect(%e13, %q14, %c14) : (i64, i1, i64) -> i64
    %a8 = llvm.call @compositor_layer_swap(%s4, %s2) : (!llvm.ptr, !llvm.ptr) -> i64
    %q15 = arith.cmpi eq, %a8, %einval : i64
    %c15 = arith.constant 15 : i64
    %e15 = func.call @t_expect(%e14, %q15, %c15) : (i64, i1, i64) -> i64
    %g4, %g4an = func.call @lstate(%s4, %c5) : (!llvm.ptr, i64) -> (i64, i64)
    %q16a = arith.cmpi eq, %g4, %c0 : i64
    %q16b = arith.cmpi eq, %g4an, %c1 : i64
    %q16 = arith.andi %q16a, %q16b : i1
    %e16 = func.call @t_expect(%e15, %q16, %c16) : (i64, i1, i64) -> i64
    %g3, %g3v = func.call @lstate(%s3, %c0) : (!llvm.ptr, i64) -> (i64, i64)
    %q17 = arith.cmpi eq, %g3, %enoent : i64
    %c17 = arith.constant 17 : i64
    %e17 = func.call @t_expect(%e16, %q17, %c17) : (i64, i1, i64) -> i64
    %w3 = func.call @calls(%r3, %c1) : (!llvm.ptr, i64) -> i1
    %n3, %d3, %f3 = func.call @rec_read(%r3) : (!llvm.ptr) -> (i64, i64, !llvm.ptr)
    %q18a = arith.cmpi eq, %d3, %c1 : i64
    %q18b = llvm.icmp "eq" %f3, %s4 : !llvm.ptr
    %q18ab = arith.andi %q18a, %q18b : i1
    %q18 = arith.andi %q18ab, %w3 : i1
    %c18 = arith.constant 18 : i64
    %e18 = func.call @t_expect(%e17, %q18, %c18) : (i64, i1, i64) -> i64
    %g4b, %g4x = func.call @lstate(%s4, %c0) : (!llvm.ptr, i64) -> (i64, i64)
    %q19 = arith.cmpi eq, %g4x, %c120 : i64
    %c19 = arith.constant 19 : i64
    %e19 = func.call @t_expect(%e18, %q19, %c19) : (i64, i1, i64) -> i64
    // Hiding an animating layer completes it with 0.
    %a9 = llvm.call @compositor_layer_animate(%s4, %c20, %c60, %c16, %c16, %c255, %c2000, %lin, %c0, %done, %r4) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %a10 = llvm.call @compositor_layer_hide(%s4) : (!llvm.ptr) -> i64
    %w4 = func.call @calls(%r4, %c1) : (!llvm.ptr, i64) -> i1
    %n4, %d4, %f4 = func.call @rec_read(%r4) : (!llvm.ptr) -> (i64, i64, !llvm.ptr)
    %q20a = arith.cmpi eq, %a10, %c0 : i64
    %q20b = arith.cmpi eq, %d4, %c0 : i64
    %q20ab = arith.andi %q20a, %q20b : i1
    %q20 = arith.andi %q20ab, %w4 : i1
    %c20b = arith.constant 20 : i64
    %e20 = func.call @t_expect(%e19, %q20, %c20b) : (i64, i1, i64) -> i64
    // The border's colour role.
    %roles = layout.constant @TH_ROLES
    %accent = layout.constant @TH_ACCENT
    %b8 = llvm.call @compositor_layer_border(%s2, %roles) : (!llvm.ptr, i64) -> i64
    %b9 = llvm.call @compositor_layer_border(%s2, %accent) : (!llvm.ptr, i64) -> i64
    %q21a = arith.cmpi eq, %b8, %einval : i64
    %q21b = arith.cmpi eq, %b9, %c0 : i64
    %q21 = arith.andi %q21a, %q21b : i1
    %c21 = arith.constant 21 : i64
    %e21 = func.call @t_expect(%e20, %q21, %c21) : (i64, i1, i64) -> i64
    // Clean up: the last layer goes, then every surface.
    %p0 = func.call @stat(%c0) : (i64) -> i64
    %h2 = llvm.call @compositor_layer_hide(%s2) : (!llvm.ptr) -> i64
    %gone = func.call @presented(%p0) : (i64) -> i1
    %q22a = arith.cmpi eq, %h2, %c0 : i64
    %q22 = arith.andi %q22a, %gone : i1
    %c22 = arith.constant 22 : i64
    %e22 = func.call @t_expect(%e21, %q22, %c22) : (i64, i1, i64) -> i64
    llvm.call @surf_release(%s1) : (!llvm.ptr) -> ()
    llvm.call @surf_release(%s2) : (!llvm.ptr) -> ()
    llvm.call @surf_release(%s3) : (!llvm.ptr) -> ()
    llvm.call @surf_release(%s4) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%sc1) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%sc2) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%sc3) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%sc4) : (!llvm.ptr) -> ()
    cf.br ^out(%e22 : i64)
  ^out(%e: i64):
    return %e : i64
  }

  // A 16 x 16 ARGB scene image of colour col (one reference), or null.
  func.func private @solid_image(%col: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %n = arith.constant 256 : i64
    %bytes = arith.constant 1024 : i64
    %px = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %c32 = arith.trunci %col : i64 to i32
    scf.for %i = %c0 to %n step %c1 : i64 {
      %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %c32, %p : i32, !llvm.ptr
    }
    %img = llvm.call @scene_image_new(%px, %c16, %c16) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    return %img : !llvm.ptr
  }

  // A 16 x 16 planar 4:2:0 full-range image, mid grey, or null.
  func.func private @grey_planar() -> !llvm.ptr {
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %mid = arith.constant 128 : i8
    %full = layout.constant @YCBCR_FULL
    %fsz = layout.size @ycbcr
    %fr = llvm.alloca %fsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %img = llvm.call @scene_ycbcr_new(%c16, %c16, %c2, %c2, %full, %fr) : (i64, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %img, %z : !llvm.ptr
    scf.if %ok {
      %y = layout.load %fr, @ycbcr::@y : !llvm.ptr -> !llvm.ptr
      %cb = layout.load %fr, @ycbcr::@cb : !llvm.ptr -> !llvm.ptr
      %cr = layout.load %fr, @ycbcr::@cr : !llvm.ptr -> !llvm.ptr
      %ys = layout.load %fr, @ycbcr::@ys : !llvm.ptr -> i64
      %cs = layout.load %fr, @ycbcr::@cs : !llvm.ptr -> i64
      %yn = arith.muli %ys, %c16 : i64
      %cn = arith.muli %cs, %c8 : i64
      %a = llvm.call @memset(%y, %mid, %yn) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %b = llvm.call @memset(%cb, %mid, %cn) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %c = llvm.call @memset(%cr, %mid, %cn) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    }
    return %img : !llvm.ptr
  }

  func.func @test_render_image_layer() -> i64 attributes {test.cases = "desktop,devices,gpu,gpu-gl,gpu-hostmem,gpu-resize,gpu-venus,gpu-wayland,iommu,iommu-fs,splash,stack,video,viommu"} {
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
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c30 = arith.constant 30 : i64
    %c32 = arith.constant 32 : i64
    %c50 = arith.constant 50 : i64
    %c255 = arith.constant 255 : i64
    %einval = arith.constant -22 : i64
    %enoent = arith.constant -2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %none = func.call @skip() : () -> i1
    cf.cond_br %none, ^nogpu, ^start
  ^nogpu:
    %why = llvm.mlir.addressof @msg_nogpu : !llvm.ptr
    %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %skipped : i64
  ^start:
    %r = func.call @running() : () -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^run, ^out(%r : i64)
  ^run:
    %ca = arith.constant 0xFF3478F6 : i64
    %cb = arith.constant 0xFFFF9F0A : i64
    %img1 = func.call @solid_image(%ca) : (i64) -> !llvm.ptr
    %img2 = func.call @solid_image(%cb) : (i64) -> !llvm.ptr
    %img3 = func.call @grey_planar() : () -> !llvm.ptr
    %m1 = llvm.icmp "ne" %img1, %z : !llvm.ptr
    %m2 = llvm.icmp "ne" %img2, %z : !llvm.ptr
    %m3 = llvm.icmp "ne" %img3, %z : !llvm.ptr
    %m12 = arith.andi %m1, %m2 : i1
    %made = arith.andi %m12, %m3 : i1
    %e1 = func.call @t_expect(%c0, %made, %c1) : (i64, i1, i64) -> i64
    cf.cond_br %made, ^new, ^out(%e1 : i64)
  ^new:
    %h = llvm.call @compositor_image_layer_new(%img1) : (!llvm.ptr) -> !llvm.ptr
    %hn = llvm.call @compositor_image_layer_new(%z) : (!llvm.ptr) -> !llvm.ptr
    %q2a = llvm.icmp "ne" %h, %z : !llvm.ptr
    %q2b = llvm.icmp "eq" %hn, %z : !llvm.ptr
    %q2 = arith.andi %q2a, %q2b : i1
    %e2 = func.call @t_expect(%e1, %q2, %c2) : (i64, i1, i64) -> i64
    cf.cond_br %q2a, ^errors, ^out(%e2 : i64)
  ^errors:
    // Argument errors.
    %b0 = llvm.call @compositor_image_layer_set(%h, %z) : (!llvm.ptr, !llvm.ptr) -> i64
    %b1 = llvm.call @compositor_image_layer_set(%img1, %img2) : (!llvm.ptr, !llvm.ptr) -> i64
    %q3a = arith.cmpi eq, %b0, %einval : i64
    %q3b = arith.cmpi eq, %b1, %einval : i64
    %q3 = arith.andi %q3a, %q3b : i1
    %e3 = func.call @t_expect(%e2, %q3, %c3) : (i64, i1, i64) -> i64
    %b2 = llvm.call @compositor_layer_swap(%h, %img1) : (!llvm.ptr, !llvm.ptr) -> i64
    %q4 = arith.cmpi eq, %b2, %einval : i64
    %e4 = func.call @t_expect(%e3, %q4, %c4) : (i64, i1, i64) -> i64
    %b3, %b3v = func.call @lstate(%h, %c0) : (!llvm.ptr, i64) -> (i64, i64)
    %b4 = llvm.call @compositor_layer_hide(%h) : (!llvm.ptr) -> i64
    %q5a = arith.cmpi eq, %b3, %enoent : i64
    %q5b = arith.cmpi eq, %b4, %enoent : i64
    %q5 = arith.andi %q5a, %q5b : i1
    %e5 = func.call @t_expect(%e4, %q5, %c5) : (i64, i1, i64) -> i64
    // Shown, then its image changes (words, then planar) and a frame
    // presents.
    %a0 = llvm.call @compositor_layer_show(%h, %c30, %c30, %c32, %c32, %c0, %c255, %z) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %g0, %g0x = func.call @lstate(%h, %c0) : (!llvm.ptr, i64) -> (i64, i64)
    %g0b, %g0w = func.call @lstate(%h, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %q6a = arith.cmpi eq, %a0, %c0 : i64
    %q6b = arith.cmpi eq, %g0x, %c30 : i64
    %q6c = arith.cmpi eq, %g0w, %c32 : i64
    %q6ab = arith.andi %q6a, %q6b : i1
    %q6 = arith.andi %q6ab, %q6c : i1
    %e6 = func.call @t_expect(%e5, %q6, %c6) : (i64, i1, i64) -> i64
    %p0 = func.call @stat(%c0) : (i64) -> i64
    %a1 = llvm.call @compositor_image_layer_set(%h, %img2) : (!llvm.ptr, !llvm.ptr) -> i64
    %a2 = llvm.call @compositor_image_layer_set(%h, %img3) : (!llvm.ptr, !llvm.ptr) -> i64
    %shown = func.call @presented(%p0) : (i64) -> i1
    %q7a = arith.cmpi eq, %a1, %c0 : i64
    %q7b = arith.cmpi eq, %a2, %c0 : i64
    %q7ab = arith.andi %q7a, %q7b : i1
    %q7 = arith.andi %q7ab, %shown : i1
    %e7 = func.call @t_expect(%e6, %q7, %c7) : (i64, i1, i64) -> i64
    // An animation hiding it completes with 1, naming the handle; the
    // layer is hidden, and shows again.
    %hideflag = layout.constant @COMP_ANIM_HIDE
    %lin = layout.constant @CURVE_LINEAR
    %done = work.fn_addr @on_done
    %r5 = func.call @rec(%c5) : (i64) -> !llvm.ptr
    %a3 = llvm.call @compositor_layer_animate(%h, %c50, %c30, %c32, %c32, %c0, %c50, %lin, %hideflag, %done, %r5) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %w5 = func.call @calls(%r5, %c1) : (!llvm.ptr, i64) -> i1
    %n5, %d5, %f5 = func.call @rec_read(%r5) : (!llvm.ptr) -> (i64, i64, !llvm.ptr)
    %q8a = arith.cmpi eq, %a3, %c0 : i64
    %q8b = arith.cmpi eq, %n5, %c1 : i64
    %q8c = arith.cmpi eq, %d5, %c1 : i64
    %q8d = llvm.icmp "eq" %f5, %h : !llvm.ptr
    %q8ab = arith.andi %q8a, %q8b : i1
    %q8cd = arith.andi %q8c, %q8d : i1
    %q8w = arith.andi %q8ab, %w5 : i1
    %q8 = arith.andi %q8w, %q8cd : i1
    %e8 = func.call @t_expect(%e7, %q8, %c8) : (i64, i1, i64) -> i64
    %g1, %g1v = func.call @lstate(%h, %c0) : (!llvm.ptr, i64) -> (i64, i64)
    %q9 = arith.cmpi eq, %g1, %enoent : i64
    %e9 = func.call @t_expect(%e8, %q9, %c9) : (i64, i1, i64) -> i64
    %a4 = llvm.call @compositor_layer_show(%h, %c30, %c30, %c32, %c32, %c0, %c255, %z) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %g2, %g2v = func.call @lstate(%h, %c0) : (!llvm.ptr, i64) -> (i64, i64)
    %q10a = arith.cmpi eq, %a4, %c0 : i64
    %q10b = arith.cmpi eq, %g2, %c0 : i64
    %q10 = arith.andi %q10a, %q10b : i1
    %e10 = func.call @t_expect(%e9, %q10, %c10) : (i64, i1, i64) -> i64
    // Freed while shown: gone for every call, also after its frame.
    %p1 = func.call @stat(%c0) : (i64) -> i64
    llvm.call @compositor_image_layer_free(%h) : (!llvm.ptr) -> ()
    %f0 = llvm.call @compositor_image_layer_set(%h, %img1) : (!llvm.ptr, !llvm.ptr) -> i64
    %f1 = llvm.call @compositor_layer_show(%h, %c30, %c30, %c32, %c32, %c0, %c255, %z) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %q11a = arith.cmpi eq, %f0, %enoent : i64
    %q11b = arith.cmpi eq, %f1, %enoent : i64
    %q11 = arith.andi %q11a, %q11b : i1
    %e11 = func.call @t_expect(%e10, %q11, %c11) : (i64, i1, i64) -> i64
    %gone = func.call @presented(%p1) : (i64) -> i1
    %f2 = llvm.call @compositor_image_layer_set(%h, %img1) : (!llvm.ptr, !llvm.ptr) -> i64
    %f3 = llvm.call @compositor_layer_show(%h, %c30, %c30, %c32, %c32, %c0, %c255, %z) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %q12a = arith.cmpi eq, %f2, %enoent : i64
    %q12b = arith.cmpi eq, %f3, %enoent : i64
    %q12ab = arith.andi %q12a, %q12b : i1
    %q12 = arith.andi %q12ab, %gone : i1
    %e12 = func.call @t_expect(%e11, %q12, %c12) : (i64, i1, i64) -> i64
    // Freed while idle: at once.
    %h2 = llvm.call @compositor_image_layer_new(%img1) : (!llvm.ptr) -> !llvm.ptr
    llvm.call @compositor_image_layer_free(%h2) : (!llvm.ptr) -> ()
    %f4 = llvm.call @compositor_image_layer_set(%h2, %img2) : (!llvm.ptr, !llvm.ptr) -> i64
    %q13a = llvm.icmp "ne" %h2, %z : !llvm.ptr
    %q13b = arith.cmpi eq, %f4, %enoent : i64
    %q13 = arith.andi %q13a, %q13b : i1
    %e13 = func.call @t_expect(%e12, %q13, %c13) : (i64, i1, i64) -> i64
    llvm.call @scene_image_release(%img1) : (!llvm.ptr) -> ()
    llvm.call @scene_image_release(%img2) : (!llvm.ptr) -> ()
    llvm.call @scene_image_release(%img3) : (!llvm.ptr) -> ()
    cf.br ^out(%e13 : i64)
  ^out(%e: i64):
    return %e : i64
  }

  // Asks for report tag, waits for a frame, prints `held` and holds the
  // frame 3 s for the screendump check.  0, or the report's error.
  func.func private @report_hold(%tag: !llvm.ptr, %held: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %p0 = func.call @stat(%c0) : (i64) -> i64
    %r = llvm.call @compositor_report(%tag) : (!llvm.ptr) -> i64
    %settle = arith.constant 300000000 : i64
    %s0 = llvm.call @sleep_ns(%settle) : (i64) -> i1
    llvm.call @puts(%held) : (!llvm.ptr) -> ()
    %hold = arith.constant 3000000000 : i64
    %s1 = llvm.call @sleep_ns(%hold) : (i64) -> i1
    return %r : i64
  }

  func.func @test_render_scene() -> i64 attributes {test.cases = "desktop,devices,gpu,gpu-gl,gpu-hostmem,gpu-resize,gpu-venus,gpu-wayland,iommu,iommu-fs,splash,stack,text,video,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %c255 = arith.constant 255 : i64
    %ebusy = arith.constant -16 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %none = func.call @skip() : () -> i1
    cf.cond_br %none, ^nogpu, ^start
  ^nogpu:
    %why = llvm.mlir.addressof @msg_nogpu : !llvm.ptr
    %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %skipped : i64
  ^start:
    %r = func.call @running() : () -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^run, ^out(%r : i64)
  ^run:
    %again = llvm.call @compositor_start() : () -> i64
    %ok3 = arith.cmpi eq, %again, %ebusy : i64
    %e3 = func.call @t_expect(%c0, %ok3, %c3) : (i64, i1, i64) -> i64
    %wp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %rs = llvm.call @compositor_surface_size(%wp, %hp) : (!llvm.ptr, !llvm.ptr) -> i64
    %w = llvm.load %wp : !llvm.ptr -> i64
    %h = llvm.load %hp : !llvm.ptr -> i64
    %bg = arith.constant 0xFF0B132B : i64
    %sc = llvm.call @scene_new(%w, %h, %c64, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    %nosc = llvm.icmp "eq" %sc, %z : !llvm.ptr
    cf.cond_br %nosc, ^out(%c4 : i64), ^build
  ^build:
    %rb = llvm.call @showcase_scene(%sc) : (!llvm.ptr) -> i64
    %ok4 = arith.cmpi eq, %rb, %c0 : i64
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    %sf = llvm.call @surf_new_scene(%sc, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %nosf = llvm.icmp "eq" %sf, %z : !llvm.ptr
    cf.cond_br %nosf, ^drop(%c5 : i64), ^show
  ^drop(%de: i64):
    llvm.call @scene_free(%sc) : (!llvm.ptr) -> ()
    cf.br ^out(%de : i64)
  ^show:
    %cm = llvm.call @surf_commit_scene(%sf) : (!llvm.ptr) -> i64
    %ok5 = arith.cmpi eq, %cm, %c0 : i64
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    %sh = llvm.call @compositor_layer_show(%sf, %c0, %c0, %w, %h, %c0, %c255, %z) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %ok6 = arith.cmpi eq, %sh, %c0 : i64
    %e6 = func.call @t_expect(%e5, %ok6, %c6) : (i64, i1, i64) -> i64
    %tag = llvm.mlir.addressof @tag_scene : !llvm.ptr
    %held = llvm.mlir.addressof @msg_scene_held : !llvm.ptr
    %rr = func.call @report_hold(%tag, %held) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok7 = arith.cmpi eq, %rr, %c0 : i64
    %e7 = func.call @t_expect(%e6, %ok7, %c7) : (i64, i1, i64) -> i64
    %p0 = func.call @stat(%c0) : (i64) -> i64
    %hd = llvm.call @compositor_layer_hide(%sf) : (!llvm.ptr) -> i64
    %gone = func.call @presented(%p0) : (i64) -> i1
    %hok = arith.cmpi eq, %hd, %c0 : i64
    %ok8 = arith.andi %hok, %gone : i1
    %e8 = func.call @t_expect(%e7, %ok8, %c8) : (i64, i1, i64) -> i64
    llvm.call @surf_release(%sf) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%sc) : (!llvm.ptr) -> ()
    cf.br ^out(%e8 : i64)
  ^out(%e: i64):
    return %e : i64
  }

  // A producer surface of a w x h scene with background bg holding a
  // rounded rect and a disc, committed; scene and surface into out[0],
  // out[1] (null when they cannot be made).
  func.func private @panel(%w: i64, %h: i64, %bg: i64, %opaque: i64, %out: !llvm.ptr) {
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %fill = arith.constant 0xFF0064E0 : i64
    %ink = arith.constant 0xFFF5F5F7 : i64
    %sc = llvm.call @scene_new(%w, %h, %c8, %bg) : (i64, i64, i64, i64) -> !llvm.ptr
    %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %sc, %out : !llvm.ptr, !llvm.ptr
    llvm.store %z, %o1 : !llvm.ptr, !llvm.ptr
    %has = llvm.icmp "ne" %sc, %z : !llvm.ptr
    scf.if %has {
      %rw0 = arith.subi %w, %c24 : i64
      %rw = arith.subi %rw0, %c24 : i64
      %ry = arith.divsi %h, %c4 : i64
      %rh = arith.divsi %h, %c4 : i64
      %a = llvm.call @scene_add_round_rect(%sc, %c24, %ry, %rw, %rh, %c6, %fill) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %cy = arith.subi %h, %c24 : i64
      %b = llvm.call @scene_add_circle(%sc, %c24, %cy, %c12, %ink) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %sf = llvm.call @surf_new_scene(%sc, %opaque) : (!llvm.ptr, i64) -> !llvm.ptr
      %hs = llvm.icmp "ne" %sf, %z : !llvm.ptr
      scf.if %hs {
        %cm = llvm.call @surf_commit_scene(%sf) : (!llvm.ptr) -> i64
      }
      llvm.store %sf, %o1 : !llvm.ptr, !llvm.ptr
    }
    return
  }

  // Style {radius, material, shadow, border_w, border_color} into st.
  func.func private @style(%st: !llvm.ptr, %r: i64, %m: i64, %sh: i64, %bw: i64, %bc: i64) {
    layout.store %r, %st, @comp_style::@radius : i64, !llvm.ptr
    layout.store %m, %st, @comp_style::@material : i64, !llvm.ptr
    layout.store %sh, %st, @comp_style::@shadow : i64, !llvm.ptr
    layout.store %bw, %st, @comp_style::@border_w : i64, !llvm.ptr
    layout.store %bc, %st, @comp_style::@border_color : i64, !llvm.ptr
    %sflags2 = arith.constant 0 : i64
    layout.store %sflags2, %st, @comp_style::@flags : i64, !llvm.ptr
    return
  }

  func.func @test_render_stack() -> i64 attributes {test.cases = "desktop,devices,gpu,gpu-gl,gpu-hostmem,gpu-resize,gpu-venus,gpu-wayland,iommu,iommu-fs,splash,stack,video,viommu"} {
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
    %c16 = arith.constant 16 : i64
    %c40 = arith.constant 40 : i64
    %c255 = arith.constant 255 : i64
    %c1000 = arith.constant 1000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %none = func.call @skip() : () -> i1
    cf.cond_br %none, ^nogpu, ^start
  ^nogpu:
    %why = llvm.mlir.addressof @msg_nogpu : !llvm.ptr
    %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %skipped : i64
  ^start:
    %r = func.call @running() : () -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^run, ^out(%r : i64)
  ^run:
    %wp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %rs = llvm.call @compositor_surface_size(%wp, %hp) : (!llvm.ptr, !llvm.ptr) -> i64
    %dw = llvm.load %wp : !llvm.ptr -> i64
    %dh = llvm.load %hp : !llvm.ptr -> i64
    %s = llvm.call @compositor_scale() : () -> i64
    // A 320 x 200 gradient wallpaper (R across, G down, B 128).
    %iw = arith.constant 320 : i64
    %ih = arith.constant 200 : i64
    %n = arith.muli %iw, %ih : i64
    %bytes = arith.muli %n, %c4 : i64
    %px = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %c319 = arith.constant 319 : i64
    %c199 = arith.constant 199 : i64
    %opaque = arith.constant 0xFF000080 : i64
    scf.for %y = %c0 to %ih step %c1 : i64 {
      scf.for %x = %c0 to %iw step %c1 : i64 {
        %rx = arith.muli %x, %c255 : i64
        %rv = arith.divui %rx, %c319 : i64
        %gy = arith.muli %y, %c255 : i64
        %gv = arith.divui %gy, %c199 : i64
        %rsh = arith.shli %rv, %c16 : i64
        %gsh = arith.shli %gv, %c8 : i64
        %v0 = arith.ori %opaque, %rsh : i64
        %v1 = arith.ori %v0, %gsh : i64
        %v = arith.trunci %v1 : i64 to i32
        %row = arith.muli %y, %iw : i64
        %i = arith.addi %row, %x : i64
        %pp = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %v, %pp : i32, !llvm.ptr
      }
    }
    %img = llvm.call @scene_image_new(%px, %iw, %ih) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    %rw = llvm.call @compositor_wallpaper(%img) : (!llvm.ptr) -> i64
    llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    %ok3 = arith.cmpi eq, %rw, %c0 : i64
    %e3 = func.call @t_expect(%c0, %ok3, %c3) : (i64, i1, i64) -> i64
    // Three producer surfaces: a transparent panel, an opaque window, a
    // small popover.
    %wa0 = arith.constant 320 : i64
    %ha0 = arith.constant 200 : i64
    %wb0 = arith.constant 240 : i64
    %hb0 = arith.constant 160 : i64
    %wc0 = arith.constant 120 : i64
    %hc0 = arith.constant 60 : i64
    %wa = arith.muli %wa0, %s : i64
    %ha = arith.muli %ha0, %s : i64
    %wb = arith.muli %wb0, %s : i64
    %hb = arith.muli %hb0, %s : i64
    %wc = arith.muli %wc0, %s : i64
    %hc = arith.muli %hc0, %s : i64
    %pa = llvm.alloca %c2 x !llvm.ptr : (i64) -> !llvm.ptr
    %pb = llvm.alloca %c2 x !llvm.ptr : (i64) -> !llvm.ptr
    %pc = llvm.alloca %c2 x !llvm.ptr : (i64) -> !llvm.ptr
    %clear = arith.constant 0 : i64
    %winr = layout.constant @TH_WINDOW
    %raisr = layout.constant @TH_RAISED
    %winc = func.call @theme_color(%winr) : (i64) -> i64
    %raisc = func.call @theme_color(%raisr) : (i64) -> i64
    func.call @panel(%wa, %ha, %clear, %c0, %pa) : (i64, i64, i64, i64, !llvm.ptr) -> ()
    func.call @panel(%wb, %hb, %winc, %c1, %pb) : (i64, i64, i64, i64, !llvm.ptr) -> ()
    func.call @panel(%wc, %hc, %raisc, %c1, %pc) : (i64, i64, i64, i64, !llvm.ptr) -> ()
    %pa1 = llvm.getelementptr %pa[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %pb1 = llvm.getelementptr %pb[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %pc1 = llvm.getelementptr %pc[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %sa = llvm.load %pa1 : !llvm.ptr -> !llvm.ptr
    %sb = llvm.load %pb1 : !llvm.ptr -> !llvm.ptr
    %sc = llvm.load %pc1 : !llvm.ptr -> !llvm.ptr
    %ma = llvm.icmp "ne" %sa, %z : !llvm.ptr
    %mb = llvm.icmp "ne" %sb, %z : !llvm.ptr
    %mc = llvm.icmp "ne" %sc, %z : !llvm.ptr
    %mab = arith.andi %ma, %mb : i1
    %made = arith.andi %mab, %mc : i1
    %e4 = func.call @t_expect(%e3, %made, %c4) : (i64, i1, i64) -> i64
    cf.cond_br %made, ^layers, ^out(%e4 : i64)
  ^layers:
    // Placement: the panel left of centre, the window right of it, the
    // popover below the panel.
    %two = arith.constant 2 : i64
    %cx = arith.divsi %dw, %two : i64
    %cy = arith.divsi %dh, %two : i64
    %hwa = arith.divsi %wa, %two : i64
    %hha = arith.divsi %ha, %two : i64
    %gap = arith.muli %c40, %s : i64
    %xa0 = arith.subi %cx, %wa : i64
    %xa = arith.subi %xa0, %gap : i64
    %ya = arith.subi %cy, %hha : i64
    %xb = arith.addi %cx, %gap : i64
    %yb = arith.addi %ya, %gap : i64
    %yc0 = arith.addi %ya, %ha : i64
    %yc = arith.addi %yc0, %gap : i64
    %ssz = layout.size @comp_style
    %sta = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %stb = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %stc = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %rwin = layout.constant @TH_R_WINDOW
    %rad = arith.muli %rwin, %s : i64
    %bord = layout.constant @TH_BORDER
    %bw = arith.muli %bord, %s : i64
    %frost = layout.constant @MATERIAL_FROST
    %mnone = layout.constant @MATERIAL_NONE
    %over = layout.constant @SHADOW_OVERLAY
    %float = layout.constant @SHADOW_FLOATING
    %pop = layout.constant @SHADOW_POPOVER
    %accent = layout.constant @TH_ACCENT
    %control = layout.constant @TH_CONTROL
    func.call @style(%sta, %rad, %frost, %over, %bw, %accent) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    func.call @style(%stb, %rad, %mnone, %float, %bw, %control) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    func.call @style(%stc, %c0, %mnone, %pop, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    // The panel opens: from 92 % of its size about its centre, opacity
    // 0, to its place.
    %opm = layout.constant @TH_PM_OPEN_SCALE
    %wa1 = arith.muli %wa, %opm : i64
    %was = arith.divsi %wa1, %c1000 : i64
    %ha1 = arith.muli %ha, %opm : i64
    %has = arith.divsi %ha1, %c1000 : i64
    %dxa0 = arith.subi %wa, %was : i64
    %dxa = arith.divsi %dxa0, %two : i64
    %dya0 = arith.subi %ha, %has : i64
    %dya = arith.divsi %dya0, %two : i64
    %xas = arith.addi %xa, %dxa : i64
    %yas = arith.addi %ya, %dya : i64
    %l0 = llvm.call @compositor_layer_show(%sa, %xas, %yas, %was, %has, %c2, %c0, %sta) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %l1 = llvm.call @compositor_layer_show(%sb, %xb, %yb, %wb, %hb, %c1, %c255, %stb) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    // The popover drawn at 1.5 times its buffer (bilinear).
    %wc15 = arith.muli %wc, %c3 : i64
    %wcs = arith.divsi %wc15, %two : i64
    %hc15 = arith.muli %hc, %c3 : i64
    %hcs = arith.divsi %hc15, %two : i64
    %l2 = llvm.call @compositor_layer_show(%sc, %xa, %yc, %wcs, %hcs, %c3, %c255, %stc) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %l3 = llvm.call @compositor_layer_border(%sb, %accent) : (!llvm.ptr, i64) -> i64
    %rec = func.call @rec(%c5) : (i64) -> !llvm.ptr
    %done = work.fn_addr @on_done
    %ms = layout.constant @TH_MS_WINDOW_OPEN
    %quint = layout.constant @CURVE_EASE_OUT_QUINT
    %l4 = llvm.call @compositor_layer_animate(%sa, %xa, %ya, %wa, %ha, %c255, %ms, %quint, %c0, %done, %rec) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %m0 = arith.minsi %l0, %l1 : i64
    %m1 = arith.minsi %m0, %l2 : i64
    %m2 = arith.minsi %m1, %l3 : i64
    %m3 = arith.minsi %m2, %l4 : i64
    %ok5 = arith.cmpi eq, %m3, %c0 : i64
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    // The animation lands once, completed.
    %landed = func.call @calls(%rec, %c1) : (!llvm.ptr, i64) -> i1
    %nd, %dd, %fd = func.call @rec_read(%rec) : (!llvm.ptr) -> (i64, i64, !llvm.ptr)
    %q6a = arith.cmpi eq, %nd, %c1 : i64
    %q6b = arith.cmpi eq, %dd, %c1 : i64
    %q6ab = arith.andi %q6a, %q6b : i1
    %ok6 = arith.andi %q6ab, %landed : i1
    %e6 = func.call @t_expect(%e5, %ok6, %c6) : (i64, i1, i64) -> i64
    %tag = llvm.mlir.addressof @tag_stack : !llvm.ptr
    %held = llvm.mlir.addressof @msg_stack_held : !llvm.ptr
    %rr = func.call @report_hold(%tag, %held) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok7 = arith.cmpi eq, %rr, %c0 : i64
    %e7a = func.call @t_expect(%e6, %ok7, %c7) : (i64, i1, i64) -> i64
    // A commit to the window's producer: a TH_ACCENT bar across its top,
    // reported at once ("commit"); the reported frame must hold it.
    %scb0 = llvm.load %pb : !llvm.ptr -> !llvm.ptr
    %bar = func.call @theme_color(%accent) : (i64) -> i64
    %bx = arith.muli %c16, %s : i64
    %bw0 = arith.subi %wb, %bx : i64
    %bwid = arith.subi %bw0, %bx : i64
    %bh = arith.muli %c10, %s : i64
    %ab = llvm.call @scene_add_rect(%scb0, %bx, %bx, %bwid, %bh, %bar) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %cb = llvm.call @surf_commit_scene(%sb) : (!llvm.ptr) -> i64
    %ctag = llvm.mlir.addressof @tag_commit : !llvm.ptr
    %cheld = llvm.mlir.addressof @msg_commit_held : !llvm.ptr
    %rc = func.call @report_hold(%ctag, %cheld) : (!llvm.ptr, !llvm.ptr) -> i64
    %okab = arith.cmpi sge, %ab, %c0 : i64
    %okcb = arith.cmpi eq, %cb, %c0 : i64
    %okrc = arith.cmpi eq, %rc, %c0 : i64
    %ok9a = arith.andi %okab, %okcb : i1
    %ok9 = arith.andi %ok9a, %okrc : i1
    %e7 = func.call @t_expect(%e7a, %ok9, %c9) : (i64, i1, i64) -> i64
    // Clean up: layers and wallpaper go.
    %p0 = func.call @stat(%c0) : (i64) -> i64
    %h0 = llvm.call @compositor_layer_hide(%sa) : (!llvm.ptr) -> i64
    %h1 = llvm.call @compositor_layer_hide(%sb) : (!llvm.ptr) -> i64
    %h2 = llvm.call @compositor_layer_hide(%sc) : (!llvm.ptr) -> i64
    %h3 = llvm.call @compositor_wallpaper(%z) : (!llvm.ptr) -> i64
    %gone = func.call @presented(%p0) : (i64) -> i1
    %hm0 = arith.minsi %h0, %h1 : i64
    %hm1 = arith.minsi %hm0, %h2 : i64
    %hm2 = arith.minsi %hm1, %h3 : i64
    %hok = arith.cmpi eq, %hm2, %c0 : i64
    %ok8 = arith.andi %hok, %gone : i1
    %e8 = func.call @t_expect(%e7, %ok8, %c8) : (i64, i1, i64) -> i64
    llvm.call @surf_release(%sa) : (!llvm.ptr) -> ()
    llvm.call @surf_release(%sb) : (!llvm.ptr) -> ()
    llvm.call @surf_release(%sc) : (!llvm.ptr) -> ()
    %sca = llvm.load %pa : !llvm.ptr -> !llvm.ptr
    %scb = llvm.load %pb : !llvm.ptr -> !llvm.ptr
    %scc = llvm.load %pc : !llvm.ptr -> !llvm.ptr
    llvm.call @scene_free(%sca) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%scb) : (!llvm.ptr) -> ()
    llvm.call @scene_free(%scc) : (!llvm.ptr) -> ()
    cf.br ^out(%e8 : i64)
  ^out(%e: i64):
    return %e : i64
  }
}
