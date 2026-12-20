// The timeline: the one conversion service between media time (a
// stream's presentation timestamps, ns) and guest monotonic time
// (monotonic_ns) for a playback (spec 18.4).  A running timeline maps
//   media(mono) = anchor_media + (mono - anchor_mono) * rate
//   deadline(media) = anchor_mono + (media - anchor_media) / rate
// and a paused one holds anchor_media.  start/pause/seek/set_rate re-anchor
// at the given monotonic time, so media time is continuous across rate
// changes and pauses.
//
// Master clock.  With master 0 (monotonic) the mapping above is the clock.
// With master 1 (audio) the audio device's position drives it, as audio is
// the stable reference and video presentation follows it (spec 18.4): the
// audio feeder reports observations {media time the device has played,
// monotonic time} (timeline_audio_observe) and the timeline fits
// media = a + b * mono by least squares over the last TL_OBS (32)
// observations, re-anchoring at the newest one with rate = b, clamped to
// nominal * [0.95, 1.05] against outliers.  This is the clock-slaving
// approach of GStreamer's audio clocks (gst_clock_add_observation: linear
// regression over a window of observations), which turns the device's
// period-granular, jittery completion reports (20 ms periods,
// virtio/snd.mlir) into a smooth offset and rate estimate; until the first
// observation the monotonic mapping holds.
//
// Stream timestamps.  timeline_ticks_ns(ticks, num, den) = floor(ticks *
// num / den s) exactly, for a time base of num / den seconds (AVI dwScale /
// dwRate per frame, MPEG-1 picture periods; GIF delays are 1/100 s ticks
// with timeline_gif_delay_ns), without 128-bit division: with q, r =
// divmod(ticks, den) and nq, nr = divmod(num * 10^9, den),
//   ticks * N / den = q N + r nq + floor(r nr / den),  r nr < den^2 <= 2^64
// so den must be below 2^32 and num * 10^9 below 2^63 (num < 9.2e9).
//
//   timeline_new(master) -> tl | null    paused at media 0, rate 1
//   timeline_free(tl)
//   timeline_start(tl, mono)     timeline_pause(tl, mono)
//   timeline_seek(tl, media, mono)       forgets audio observations
//   timeline_set_rate(tl, rate f64, mono) -> 0 | -EINVAL (rate <= 0)
//   timeline_media_at(tl, mono) -> media ns
//   timeline_deadline(tl, media) -> monotonic ns, INT64_MAX while paused
//   timeline_audio_observe(tl, media, mono) -> 0 | -EINVAL (not an audio
//       master or not running)
//   timeline_stat(tl, k) -> observations so far (0), rate in effect in
//       parts per million (1); -EINVAL for another k
//   timeline_ticks_ns(ticks, num, den) -> ns
//   timeline_gif_delay_ns(cs) -> ns: cs / 100 s, with 0 and 1 meaning
//       100 ms as browsers render them (GIF89a leaves 0 undefined; such
//       files rely on that)
// Every operation takes the timeline's spin lock (readers too: a few
// loads, no writer starvation concerns at frame rates); all O(1) except
// timeline_audio_observe, O(TL_OBS).  State: @timeline
// (guest/layout/player.mlir).
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)

  // Nearest integer (halves up); |x| < 2^53 here.
  func.func private @rnd(%x: f64) -> i64 {
    %h = arith.constant 0.5 : f64
    %y = arith.addf %x, %h : f64
    %f = math.floor %y : f64
    %i = arith.fptosi %f : f64 to i64
    return %i : i64
  }

  // floor(x * n / d) for x >= 0, 0 < d < 2^32 (header).
  func.func private @muldiv(%x: i64, %n: i64, %d: i64) -> i64 {
    %q = arith.divui %x, %d : i64
    %r = arith.remui %x, %d : i64
    %nq = arith.divui %n, %d : i64
    %nr = arith.remui %n, %d : i64
    %a = arith.muli %q, %n : i64
    %b = arith.muli %r, %nq : i64
    %c0 = arith.muli %r, %nr : i64
    %c = arith.divui %c0, %d : i64
    %ab = arith.addi %a, %b : i64
    %s = arith.addi %ab, %c : i64
    return %s : i64
  }

  func.func @timeline_ticks_ns(%ticks: i64, %num: i64, %den: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %g = arith.constant 1000000000 : i64
    %n = arith.muli %num, %g : i64
    %neg = arith.cmpi slt, %ticks, %c0 : i64
    %abs0 = arith.subi %c0, %ticks : i64
    %abs = arith.select %neg, %abs0, %ticks : i64
    %v = func.call @muldiv(%abs, %n, %den) : (i64, i64, i64) -> i64
    %nv = arith.subi %c0, %v : i64
    %r = arith.select %neg, %nv, %v : i64
    return %r : i64
  }

  func.func @timeline_gif_delay_ns(%cs: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %cs_ns = arith.constant 10000000 : i64
    %min = arith.constant 100000000 : i64
    %tiny = arith.cmpi sle, %cs, %c1 : i64
    %ns = arith.muli %cs, %cs_ns : i64
    %r = arith.select %tiny, %min, %ns : i64
    return %r : i64
  }

  func.func @timeline_new(%master: i64) -> !llvm.ptr {
    %one = arith.constant 1.0 : f64
    %sz = layout.size @timeline
    %t = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %t, %null : !llvm.ptr
    scf.if %ok {
      layout.store %master, %t, @timeline::@master : i64, !llvm.ptr
      layout.store %one, %t, @timeline::@nominal : f64, !llvm.ptr
      layout.store %one, %t, @timeline::@rate : f64, !llvm.ptr
    }
    return %t : !llvm.ptr
  }

  func.func @timeline_free(%t: !llvm.ptr) {
    llvm.call @free(%t) : (!llvm.ptr) -> ()
    return
  }

  func.func private @lock(%t: !llvm.ptr) {
    %l = layout.addr %t, @timeline::@lock : !llvm.ptr
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    return
  }

  func.func private @unlock(%t: !llvm.ptr) {
    %l = layout.addr %t, @timeline::@lock : !llvm.ptr
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    return
  }

  // Media time at mono (lock held).
  func.func private @media_locked(%t: !llvm.ptr, %mono: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %am = layout.load %t, @timeline::@anchor_media : !llvm.ptr -> i64
    %run = layout.load %t, @timeline::@running : !llvm.ptr -> i64
    %on = arith.cmpi ne, %run, %c0 : i64
    %r = scf.if %on -> (i64) {
      %ao = layout.load %t, @timeline::@anchor_mono : !llvm.ptr -> i64
      %rate = layout.load %t, @timeline::@rate : !llvm.ptr -> f64
      %d = arith.subi %mono, %ao : i64
      %df = arith.sitofp %d : i64 to f64
      %sf = arith.mulf %df, %rate : f64
      %s = func.call @rnd(%sf) : (f64) -> i64
      %v = arith.addi %am, %s : i64
      scf.yield %v : i64
    } else {
      scf.yield %am : i64
    }
    return %r : i64
  }

  // Re-anchors at mono (lock held).
  func.func private @reanchor(%t: !llvm.ptr, %mono: i64) {
    %m = func.call @media_locked(%t, %mono) : (!llvm.ptr, i64) -> i64
    layout.store %m, %t, @timeline::@anchor_media : i64, !llvm.ptr
    layout.store %mono, %t, @timeline::@anchor_mono : i64, !llvm.ptr
    return
  }

  func.func @timeline_start(%t: !llvm.ptr, %mono: i64) {
    %c1 = arith.constant 1 : i64
    func.call @lock(%t) : (!llvm.ptr) -> ()
    func.call @reanchor(%t, %mono) : (!llvm.ptr, i64) -> ()
    layout.store %c1, %t, @timeline::@running : i64, !llvm.ptr
    func.call @unlock(%t) : (!llvm.ptr) -> ()
    return
  }

  func.func @timeline_pause(%t: !llvm.ptr, %mono: i64) {
    %c0 = arith.constant 0 : i64
    func.call @lock(%t) : (!llvm.ptr) -> ()
    func.call @reanchor(%t, %mono) : (!llvm.ptr, i64) -> ()
    layout.store %c0, %t, @timeline::@running : i64, !llvm.ptr
    func.call @unlock(%t) : (!llvm.ptr) -> ()
    return
  }

  func.func @timeline_seek(%t: !llvm.ptr, %media: i64, %mono: i64) {
    %c0 = arith.constant 0 : i64
    func.call @lock(%t) : (!llvm.ptr) -> ()
    layout.store %media, %t, @timeline::@anchor_media : i64, !llvm.ptr
    layout.store %mono, %t, @timeline::@anchor_mono : i64, !llvm.ptr
    layout.store %c0, %t, @timeline::@obs_n : i64, !llvm.ptr
    %nom = layout.load %t, @timeline::@nominal : !llvm.ptr -> f64
    layout.store %nom, %t, @timeline::@rate : f64, !llvm.ptr
    func.call @unlock(%t) : (!llvm.ptr) -> ()
    return
  }

  func.func @timeline_set_rate(%t: !llvm.ptr, %rate: f64, %mono: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %z = arith.constant 0.0 : f64
    %pos = arith.cmpf ogt, %rate, %z : f64
    cf.cond_br %pos, ^set, ^bad
  ^set:
    func.call @lock(%t) : (!llvm.ptr) -> ()
    func.call @reanchor(%t, %mono) : (!llvm.ptr, i64) -> ()
    // The fitted audio rate keeps its measured ratio to the nominal one.
    %nom = layout.load %t, @timeline::@nominal : !llvm.ptr -> f64
    %cur = layout.load %t, @timeline::@rate : !llvm.ptr -> f64
    %ratio = arith.divf %cur, %nom : f64
    %nr = arith.mulf %ratio, %rate : f64
    layout.store %rate, %t, @timeline::@nominal : f64, !llvm.ptr
    layout.store %nr, %t, @timeline::@rate : f64, !llvm.ptr
    func.call @unlock(%t) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^bad:
    return %einval : i64
  }

  func.func @timeline_media_at(%t: !llvm.ptr, %mono: i64) -> i64 {
    func.call @lock(%t) : (!llvm.ptr) -> ()
    %m = func.call @media_locked(%t, %mono) : (!llvm.ptr, i64) -> i64
    func.call @unlock(%t) : (!llvm.ptr) -> ()
    return %m : i64
  }

  func.func @timeline_deadline(%t: !llvm.ptr, %media: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %never = arith.constant 9223372036854775807 : i64
    func.call @lock(%t) : (!llvm.ptr) -> ()
    %run = layout.load %t, @timeline::@running : !llvm.ptr -> i64
    %am = layout.load %t, @timeline::@anchor_media : !llvm.ptr -> i64
    %ao = layout.load %t, @timeline::@anchor_mono : !llvm.ptr -> i64
    %rate = layout.load %t, @timeline::@rate : !llvm.ptr -> f64
    func.call @unlock(%t) : (!llvm.ptr) -> ()
    %on = arith.cmpi ne, %run, %c0 : i64
    %d = arith.subi %media, %am : i64
    %df = arith.sitofp %d : i64 to f64
    %q = arith.divf %df, %rate : f64
    %qi = func.call @rnd(%q) : (f64) -> i64
    %dl = arith.addi %ao, %qi : i64
    %r = arith.select %on, %dl, %never : i64
    return %r : i64
  }

  // Least-squares fit of the observation ring (lock held, n >= 1):
  // re-anchors at the newest observation and sets the rate.
  func.func private @fit(%t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = arith.constant 0.0 : f64
    %lo = arith.constant 0.95 : f64
    %hi = arith.constant 1.05 : f64
    %cap = layout.constant @TL_OBS
    %n = layout.load %t, @timeline::@obs_n : !llvm.ptr -> i64
    %head = layout.load %t, @timeline::@obs_head : !llvm.ptr -> i64
    %h1 = arith.addi %head, %cap : i64
    %h2 = arith.subi %h1, %c1 : i64
    %newest = arith.remui %h2, %cap : i64
    %x0 = layout.load %t, @timeline::@obs_mono[%newest] : !llvm.ptr -> i64
    %y0 = layout.load %t, @timeline::@obs_media[%newest] : !llvm.ptr -> i64
    %nf = arith.uitofp %n : i64 to f64
    // Means of x = mono - x0 and y = media - y0 over the ring.
    %sums:2 = scf.for %i = %c0 to %n step %c1 iter_args(%sx = %z, %sy = %z) -> (f64, f64) : i64 {
      %x = layout.load %t, @timeline::@obs_mono[%i] : !llvm.ptr -> i64
      %y = layout.load %t, @timeline::@obs_media[%i] : !llvm.ptr -> i64
      %dx = arith.subi %x, %x0 : i64
      %dy = arith.subi %y, %y0 : i64
      %fx = arith.sitofp %dx : i64 to f64
      %fy = arith.sitofp %dy : i64 to f64
      %ax = arith.addf %sx, %fx : f64
      %ay = arith.addf %sy, %fy : f64
      scf.yield %ax, %ay : f64, f64
    }
    %mx = arith.divf %sums#0, %nf : f64
    %my = arith.divf %sums#1, %nf : f64
    %mom:2 = scf.for %i = %c0 to %n step %c1 iter_args(%sxx = %z, %sxy = %z) -> (f64, f64) : i64 {
      %x = layout.load %t, @timeline::@obs_mono[%i] : !llvm.ptr -> i64
      %y = layout.load %t, @timeline::@obs_media[%i] : !llvm.ptr -> i64
      %dx = arith.subi %x, %x0 : i64
      %dy = arith.subi %y, %y0 : i64
      %fx0 = arith.sitofp %dx : i64 to f64
      %fy0 = arith.sitofp %dy : i64 to f64
      %fx = arith.subf %fx0, %mx : f64
      %fy = arith.subf %fy0, %my : f64
      %xx = arith.mulf %fx, %fx : f64
      %xy = arith.mulf %fx, %fy : f64
      %axx = arith.addf %sxx, %xx : f64
      %axy = arith.addf %sxy, %xy : f64
      scf.yield %axx, %axy : f64, f64
    }
    %nom = layout.load %t, @timeline::@nominal : !llvm.ptr -> f64
    %spread = arith.cmpf ogt, %mom#0, %z : f64
    %b0 = arith.divf %mom#1, %mom#0 : f64
    %b1 = arith.select %spread, %b0, %nom : f64
    %blo = arith.mulf %nom, %lo : f64
    %bhi = arith.mulf %nom, %hi : f64
    %b2 = arith.maximumf %b1, %blo : f64
    %b = arith.minimumf %b2, %bhi : f64
    // Fitted media time at x = 0 (the newest observation's mono).
    %bmx = arith.mulf %b, %mx : f64
    %a = arith.subf %my, %bmx : f64
    %ai = func.call @rnd(%a) : (f64) -> i64
    %am = arith.addi %y0, %ai : i64
    layout.store %am, %t, @timeline::@anchor_media : i64, !llvm.ptr
    layout.store %x0, %t, @timeline::@anchor_mono : i64, !llvm.ptr
    layout.store %b, %t, @timeline::@rate : f64, !llvm.ptr
    return
  }

  func.func @timeline_audio_observe(%t: !llvm.ptr, %media: i64, %mono: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %cap = layout.constant @TL_OBS
    func.call @lock(%t) : (!llvm.ptr) -> ()
    %m = layout.load %t, @timeline::@master : !llvm.ptr -> i64
    %run = layout.load %t, @timeline::@running : !llvm.ptr -> i64
    %isa = arith.cmpi eq, %m, %c1 : i64
    %on = arith.cmpi ne, %run, %c0 : i64
    %ok = arith.andi %isa, %on : i1
    scf.if %ok {
      %head = layout.load %t, @timeline::@obs_head : !llvm.ptr -> i64
      layout.store %mono, %t, @timeline::@obs_mono[%head] : i64, !llvm.ptr
      layout.store %media, %t, @timeline::@obs_media[%head] : i64, !llvm.ptr
      %h1 = arith.addi %head, %c1 : i64
      %h2 = arith.remui %h1, %cap : i64
      layout.store %h2, %t, @timeline::@obs_head : i64, !llvm.ptr
      %n = layout.load %t, @timeline::@obs_n : !llvm.ptr -> i64
      %n1 = arith.addi %n, %c1 : i64
      %n2 = arith.minui %n1, %cap : i64
      layout.store %n2, %t, @timeline::@obs_n : i64, !llvm.ptr
      %tot = layout.load %t, @timeline::@obs_total : !llvm.ptr -> i64
      %tot1 = arith.addi %tot, %c1 : i64
      layout.store %tot1, %t, @timeline::@obs_total : i64, !llvm.ptr
      func.call @fit(%t) : (!llvm.ptr) -> ()
    }
    func.call @unlock(%t) : (!llvm.ptr) -> ()
    %r = arith.select %ok, %c0, %einval : i64
    return %r : i64
  }

  func.func @timeline_stat(%t: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %ppm = arith.constant 1000000.0 : f64
    func.call @lock(%t) : (!llvm.ptr) -> ()
    %tot = layout.load %t, @timeline::@obs_total : !llvm.ptr -> i64
    %rate = layout.load %t, @timeline::@rate : !llvm.ptr -> f64
    func.call @unlock(%t) : (!llvm.ptr) -> ()
    %rp = arith.mulf %rate, %ppm : f64
    %ri = func.call @rnd(%rp) : (f64) -> i64
    %is0 = arith.cmpi eq, %k, %c0 : i64
    %is1 = arith.cmpi eq, %k, %c1 : i64
    %v1 = arith.select %is1, %ri, %einval : i64
    %v = arith.select %is0, %tot, %v1 : i64
    return %v : i64
  }
}
