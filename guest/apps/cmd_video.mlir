// Video command over stored objects (media/player.mlir, media/r0mv.mlir).
//
//   video [--speed <percent>] [--from <ms>] [--fullscreen] <id>
//       opens the object as AVI (Motion JPEG, optional PCM audio), animated
//       GIF or r0mv through a store source (msrc_store, video_open: AVI and
//       r0mv read only headers and indexes, a GIF is walked once), prints
//         video: <fmt> WxH <n> frames <fps> fps
//       then plays it through the concurrent pipeline (video_play) fitted
//       to the display (scale_fit; decoders scale) in a desktop window
//       (media/videowin.mlir: without the desktop, centred on the
//       display), at percent / 100 of
//       real time (default 100, 1..10000) from media time ms (default 0),
//       with its audio on virtio-sound when there is a device (the audio
//       clock then leads); with --fullscreen the player holds the display
//       for the playback (compositor_fullscreen) and its frames go
//       straight into the presentation surface instead of the scene
//       (VP_FULLSCREEN, media/player.mlir), the last one's digest printed
//       as "fullscreen: presented WxH sha256 <hex>".  It prints
//         video: presented P dropped D late L
//       Fails with ENODEV without a display (after the first line), EINVAL
//       for an unknown or malformed object; bad options print the usage.
//       O(frames + decoding).
//   video remux <id>
//       writes the object's track as a new r0mv object in the same store
//       shard (r0mv_write) and prints
//         video: remuxed <fmt> <n> frames -> <new id>
//       O(frames + bytes).
module {
  llvm.mlir.global external constant @sh_usage_video() : !llvm.array<0 x i8>
  llvm.mlir.global internal constant @v_what("video\00")
  llvm.mlir.global internal constant @v_remux("remux\00")
  llvm.mlir.global internal constant @v_speed("--speed\00")
  llvm.mlir.global internal constant @v_from("--from\00")
  llvm.mlir.global internal constant @v_full("--fullscreen\00")
  llvm.mlir.global internal constant @v_prefix("video: \00")
  llvm.mlir.global internal constant @v_sp(" \00")
  llvm.mlir.global internal constant @v_x("x\00")
  llvm.mlir.global internal constant @v_frames(" frames \00")
  llvm.mlir.global internal constant @v_fps(" fps\00")
  llvm.mlir.global internal constant @v_presented("presented \00")
  llvm.mlir.global internal constant @v_dropped(" dropped \00")
  llvm.mlir.global internal constant @v_late(" late \00")
  llvm.mlir.global internal constant @v_remuxed("remuxed \00")
  llvm.mlir.global internal constant @v_frames_to(" frames -> \00")

  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.func @sh_putfrac(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_usage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @compositor_surface_size(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @scale_fit(i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @msrc_store(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @video_open(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @video_info(!llvm.ptr, !llvm.ptr)
  llvm.func @video_name(!llvm.ptr) -> !llvm.ptr
  llvm.func @video_track_free(!llvm.ptr)
  llvm.func @video_play(!llvm.ptr, !llvm.ptr, i64, i64, f64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_fullscreen(i64) -> i64
  llvm.func @r0mv_write(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64

  func.func private @sh_arg_u64(!llvm.ptr, i64) -> (i64, i64)
  func.func private @s(%ctx: !llvm.ptr, %g: !llvm.ptr) {
    %r = llvm.call @sh_puts(%ctx, %g) : (!llvm.ptr, !llvm.ptr) -> i64
    return
  }
  func.func private @u(%ctx: !llvm.ptr, %v: i64) {
    %r = llvm.call @sh_putu(%ctx, %v) : (!llvm.ptr, i64) -> i64
    return
  }
  func.func private @nl(%ctx: !llvm.ptr) {
    %c = arith.constant 10 : i8
    %r = llvm.call @sh_putc(%ctx, %c) : (!llvm.ptr, i8) -> i64
    return
  }
  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }


  // Opens object word i of the default store: (0, store, id, track) or an
  // errno.  src is @msrc storage.
  func.func private @open(%ctx: !llvm.ptr, %i: i64, %src: !llvm.ptr) -> (i64, !llvm.ptr, i64, !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %id, %e = func.call @sh_arg_u64(%ctx, %i) : (!llvm.ptr, i64) -> (i64, i64)
    %eok = arith.cmpi eq, %e, %c0 : i64
    cf.cond_br %eok, ^store, ^ret(%e, %null, %c0, %null : i64, !llvm.ptr, i64, !llvm.ptr)
  ^store:
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %nost, ^ret(%enodev, %null, %c0, %null : i64, !llvm.ptr, i64, !llvm.ptr), ^src
  ^src:
    %rs = llvm.call @msrc_store(%src, %st, %id) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %sok = arith.cmpi eq, %rs, %c0 : i64
    cf.cond_br %sok, ^track, ^ret(%rs, %null, %c0, %null : i64, !llvm.ptr, i64, !llvm.ptr)
  ^track:
    %tp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %rt = llvm.call @video_open(%src, %tp) : (!llvm.ptr, !llvm.ptr) -> i64
    %tok = arith.cmpi eq, %rt, %c0 : i64
    cf.cond_br %tok, ^ok, ^ret(%rt, %null, %c0, %null : i64, !llvm.ptr, i64, !llvm.ptr)
  ^ok:
    %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
    cf.br ^ret(%c0, %st, %id, %t : i64, !llvm.ptr, i64, !llvm.ptr)
  ^ret(%r: i64, %rst: !llvm.ptr, %rid: i64, %rt2: !llvm.ptr):
    return %r, %rst, %rid, %rt2 : i64, !llvm.ptr, i64, !llvm.ptr
  }

  func.func private @play(%ctx: !llvm.ptr, %i: i64, %pct: i64, %from: i64, %full: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c100 = arith.constant 100 : i64
    %c8 = arith.constant 8 : i64
    %scale100 = arith.constant 100000000000 : i64
    %what = llvm.mlir.addressof @v_what : !llvm.ptr
    %ssz = layout.size @msrc
    %src = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %e, %st, %id, %t = func.call @open(%ctx, %i, %src) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, !llvm.ptr, i64, !llvm.ptr)
    %eok = arith.cmpi eq, %e, %c0 : i64
    cf.cond_br %eok, ^head, ^fail(%e : i64)
  ^head:
    %info = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    llvm.call @video_info(%t, %info) : (!llvm.ptr, !llvm.ptr) -> ()
    %w = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
    %h = func.call @ld(%info, %c3) : (!llvm.ptr, i64) -> i64
    %n = func.call @ld(%info, %c4) : (!llvm.ptr, i64) -> i64
    %dur = func.call @ld(%info, %c5) : (!llvm.ptr, i64) -> i64
    %pre = llvm.mlir.addressof @v_prefix : !llvm.ptr
    func.call @s(%ctx, %pre) : (!llvm.ptr, !llvm.ptr) -> ()
    %name = llvm.call @video_name(%t) : (!llvm.ptr) -> !llvm.ptr
    func.call @s(%ctx, %name) : (!llvm.ptr, !llvm.ptr) -> ()
    %sp = llvm.mlir.addressof @v_sp : !llvm.ptr
    func.call @s(%ctx, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %w) : (!llvm.ptr, i64) -> ()
    %x = llvm.mlir.addressof @v_x : !llvm.ptr
    func.call @s(%ctx, %x) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %h) : (!llvm.ptr, i64) -> ()
    func.call @s(%ctx, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %n) : (!llvm.ptr, i64) -> ()
    %fr = llvm.mlir.addressof @v_frames : !llvm.ptr
    func.call @s(%ctx, %fr) : (!llvm.ptr, !llvm.ptr) -> ()
    // Frames per second in hundredths: n * 10^11 / duration ns.
    %dz = arith.cmpi sgt, %dur, %c0 : i64
    %d1 = arith.maxsi %dur, %c1 : i64
    %nf = arith.muli %n, %scale100 : i64
    %f0 = arith.divui %nf, %d1 : i64
    %fps = arith.select %dz, %f0, %c0 : i64
    %pf = llvm.call @sh_putfrac(%ctx, %fps, %c100, %c2) : (!llvm.ptr, i64, i64, i64) -> i64
    %fpsg = llvm.mlir.addressof @v_fps : !llvm.ptr
    func.call @s(%ctx, %fpsg) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    %size = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %hp = llvm.getelementptr %size[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %rs = llvm.call @compositor_surface_size(%size, %hp) : (!llvm.ptr, !llvm.ptr) -> i64
    %sok = arith.cmpi eq, %rs, %c0 : i64
    cf.cond_br %sok, ^fit, ^close(%rs : i64)
  ^fit:
    %sw = llvm.load %size : !llvm.ptr -> i64
    %sh = llvm.load %hp : !llvm.ptr -> i64
    %fit = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %fh = llvm.getelementptr %fit[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %rf = llvm.call @scale_fit(%w, %h, %sw, %sh, %fit) : (i64, i64, i64, i64, !llvm.ptr) -> i64
    %ow = llvm.load %fit : !llvm.ptr -> i64
    %oh = llvm.load %fh : !llvm.ptr -> i64
    %pctf = arith.uitofp %pct : i64 to f64
    %hundred = arith.constant 100.0 : f64
    %rate = arith.divf %pctf, %hundred : f64
    %c9 = arith.constant 9 : i64
    %stats = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    // Fullscreen: the display is the player's until the last frame was
    // shown (render/compositor.mlir compositor_fullscreen).
    %ra = scf.if %full -> (i64) {
      %acq = llvm.call @compositor_fullscreen(%c1) : (i64) -> i64
      scf.yield %acq : i64
    } else {
      scf.yield %c0 : i64
    }
    %aok = arith.cmpi eq, %ra, %c0 : i64
    cf.cond_br %aok, ^go, ^close(%ra : i64)
  ^go:
    %vpa = layout.constant @VP_AUDIO
    %vpf = layout.constant @VP_FULLSCREEN
    %fbits = arith.select %full, %vpf, %c0 : i64
    %flags = arith.ori %vpa, %fbits : i64
    %rp = llvm.call @video_play(%t, %src, %ow, %oh, %rate, %from, %flags, %null, %null, %stats) : (!llvm.ptr, !llvm.ptr, i64, i64, f64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    scf.if %full {
      %rl = llvm.call @compositor_fullscreen(%c0) : (i64) -> i64
    }
    %pok = arith.cmpi eq, %rp, %c0 : i64
    cf.cond_br %pok, ^report, ^close(%rp : i64)
  ^report:
    %pr = func.call @ld(%stats, %c0) : (!llvm.ptr, i64) -> i64
    %dr = func.call @ld(%stats, %c1) : (!llvm.ptr, i64) -> i64
    %lt = func.call @ld(%stats, %c2) : (!llvm.ptr, i64) -> i64
    func.call @s(%ctx, %pre) : (!llvm.ptr, !llvm.ptr) -> ()
    %mp = llvm.mlir.addressof @v_presented : !llvm.ptr
    func.call @s(%ctx, %mp) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %pr) : (!llvm.ptr, i64) -> ()
    %md = llvm.mlir.addressof @v_dropped : !llvm.ptr
    func.call @s(%ctx, %md) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %dr) : (!llvm.ptr, i64) -> ()
    %ml = llvm.mlir.addressof @v_late : !llvm.ptr
    func.call @s(%ctx, %ml) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @u(%ctx, %lt) : (!llvm.ptr, i64) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    cf.br ^close(%c0 : i64)
  ^close(%ce: i64):
    llvm.call @video_track_free(%t) : (!llvm.ptr) -> ()
    %cok = arith.cmpi eq, %ce, %c0 : i64
    cf.cond_br %cok, ^ret(%c0 : i64), ^fail(%ce : i64)
  ^fail(%fe: i64):
    %rr = llvm.call @sh_fail(%ctx, %what, %fe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%rr : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func private @remux(%ctx: !llvm.ptr, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c56 = arith.constant 56 : i64
    %what = llvm.mlir.addressof @v_what : !llvm.ptr
    %ssz = layout.size @msrc
    %src = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %e, %st, %id, %t = func.call @open(%ctx, %i, %src) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, !llvm.ptr, i64, !llvm.ptr)
    %eok = arith.cmpi eq, %e, %c0 : i64
    cf.cond_br %eok, ^write, ^fail(%e : i64)
  ^write:
    // The new object goes to the source's shard (ids are shard << 56 | seq).
    %shard = arith.shrui %id, %c56 : i64
    %nid = llvm.call @r0mv_write(%t, %src, %st, %shard) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %info = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    llvm.call @video_info(%t, %info) : (!llvm.ptr, !llvm.ptr) -> ()
    %n = func.call @ld(%info, %c4) : (!llvm.ptr, i64) -> i64
    %name = llvm.call @video_name(%t) : (!llvm.ptr) -> !llvm.ptr
    %ok = arith.cmpi sge, %nid, %c0 : i64
    scf.if %ok {
      %pre = llvm.mlir.addressof @v_prefix : !llvm.ptr
      func.call @s(%ctx, %pre) : (!llvm.ptr, !llvm.ptr) -> ()
      %mr = llvm.mlir.addressof @v_remuxed : !llvm.ptr
      func.call @s(%ctx, %mr) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @s(%ctx, %name) : (!llvm.ptr, !llvm.ptr) -> ()
      %sp = llvm.mlir.addressof @v_sp : !llvm.ptr
      func.call @s(%ctx, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @u(%ctx, %n) : (!llvm.ptr, i64) -> ()
      %ft = llvm.mlir.addressof @v_frames_to : !llvm.ptr
      func.call @s(%ctx, %ft) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @u(%ctx, %nid) : (!llvm.ptr, i64) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    llvm.call @video_track_free(%t) : (!llvm.ptr) -> ()
    %r = arith.select %ok, %c0, %nid : i64
    cf.cond_br %ok, ^ret(%c0 : i64), ^fail(%r : i64)
  ^fail(%fe: i64):
    %rr = llvm.call @sh_fail(%ctx, %what, %fe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%rr : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @sh_cmd_video(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c100 = arith.constant 100 : i64
    %cmax = arith.constant 10000 : i64
    %ms = arith.constant 1000000 : i64
    %t = arith.constant true
    %f = arith.constant false
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %rx = llvm.mlir.addressof @v_remux : !llvm.ptr
    %sp = llvm.mlir.addressof @v_speed : !llvm.ptr
    %fr = llvm.mlir.addressof @v_from : !llvm.ptr
    %fu = llvm.mlir.addressof @v_full : !llvm.ptr
    %isrx = llvm.call @sh_arg_is(%ctx, %c1, %rx) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %a3 = arith.cmpi eq, %argc, %c3 : i64
    %dorx = arith.andi %a3, %isrx : i1
    cf.cond_br %dorx, ^remux, ^options
  ^remux:
    %r1 = func.call @remux(%ctx, %c2) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%r1 : i64)
  ^options:
    // [--speed <percent>] [--from <ms>] [--fullscreen] in any order, then
    // the id.
    %last = arith.subi %argc, %c1 : i64
    %o:5 = scf.while (%i = %c1, %pct = %c100, %from = %c0, %bad = %f, %full = %f) : (i64, i64, i64, i1, i1) -> (i64, i64, i64, i1, i1) {
      %more = arith.cmpi slt, %i, %last : i64
      %ok = arith.xori %bad, %t : i1
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %i, %pct, %from, %bad, %full : i64, i64, i64, i1, i1
    } do {
    ^bb0(%i: i64, %pct: i64, %from: i64, %bad: i1, %full: i1):
      %iss = llvm.call @sh_arg_is(%ctx, %i, %sp) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %isf = llvm.call @sh_arg_is(%ctx, %i, %fr) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %isfu = llvm.call @sh_arg_is(%ctx, %i, %fu) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %i1 = arith.addi %i, %c1 : i64
      %hasv = arith.cmpi slt, %i1, %last : i64
      %v, %e = func.call @sh_arg_u64(%ctx, %i1) : (!llvm.ptr, i64) -> (i64, i64)
      %eok = arith.cmpi eq, %e, %c0 : i64
      %lo = arith.cmpi uge, %v, %c1 : i64
      %hi = arith.cmpi ule, %v, %cmax : i64
      %inr = arith.andi %lo, %hi : i1
      %sok0 = arith.andi %iss, %eok : i1
      %sok = arith.andi %sok0, %inr : i1
      // --from in ms: ms * 10^6 must fit in 63 bits.
      %maxms = arith.constant 9223372036854 : i64
      %fin = arith.cmpi ule, %v, %maxms : i64
      %fok0 = arith.andi %isf, %eok : i1
      %fok = arith.andi %fok0, %fin : i1
      %known = arith.ori %sok, %fok : i1
      %good0 = arith.andi %known, %hasv : i1
      %good = arith.ori %good0, %isfu : i1
      %npct = arith.select %sok, %v, %pct : i64
      %vns = arith.muli %v, %ms : i64
      %nfrom = arith.select %fok, %vns, %from : i64
      // --fullscreen takes no value.
      %step = arith.select %isfu, %c1, %c2 : i64
      %i2 = arith.addi %i, %step : i64
      %nbad = arith.xori %good, %t : i1
      %nfull = arith.ori %full, %isfu : i1
      scf.yield %i2, %npct, %nfrom, %nbad, %nfull : i64, i64, i64, i1, i1
    }
    %atid = arith.cmpi eq, %o#0, %last : i64
    %ok = arith.xori %o#3, %t : i1
    %hasid = arith.cmpi sge, %last, %c1 : i64
    %v0 = arith.andi %atid, %ok : i1
    %valid = arith.andi %v0, %hasid : i1
    cf.cond_br %valid, ^play, ^usage
  ^play:
    %r3 = func.call @play(%ctx, %last, %o#1, %o#2, %o#4) : (!llvm.ptr, i64, i64, i64, i1) -> i64
    cf.br ^ret(%r3 : i64)
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_video : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%ru : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
