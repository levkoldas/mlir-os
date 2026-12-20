// Master volume: a software output gain and mute on the system audio
// output (QEMU's virtio-sound offers no controls, virtio/snd.mlir).
//
// Law.  The volume v = 0..100 maps to the linear gain (v / 100)^3, the
// cubic law of PulseAudio's software volume (src/pulse/volume.c
// pa_sw_volume_to_linear: "the volumes are cubic in nature") that
// PipeWire's pulse layer and wpctl keep: perceived loudness grows about
// evenly along the slider (60 dB of range down to v = 10, -18 dB at 50),
// unlike a linear gain whose upper half changes little.  Gains are Q30
// fixed point (AU_UNITY = 2^30 = 1.0), rounded to nearest; v = 100 is
// exactly AU_UNITY and v = 0 exactly 0.  Mute is a gain of 0 with the
// volume kept.
//
// Where.  The gain is applied while snd_play_write copies the samples
// into the device's period buffers (virtio/snd.mlir): every playback path
// (the SDF audio graph's fused kernels and media/sink.mlir, the video
// player's PCM) ends there, and that copy exists anyway, so the gain costs
// no extra pass over memory.  At unity with no ramp in progress the copy
// stays a memcpy: playback is bit-exact passthrough, as before.
//
// Ramp.  A change never jumps: the stream's gain moves linearly, per
// frame (every channel of a frame gets the same gain), from where it is to
// the new target over rate / AU_RAMP_DIV frames (10 ms), the last frame
// landing exactly on the target, so a change makes no click (a step in
// gain is a step in the waveform; 10 ms is the de-zippering time of
// common mixers, e.g. PipeWire's volume ramps and WebAudio's
// setTargetAtTime practice).  A change during a ramp starts a new one
// from the current gain.  The stream samples the target once per write.
//
// Samples.  Every format snd_play_open accepts: signed and unsigned
// integers of 8, 16, 18, 20, 24 and 32 bits in 1-, 2-, 3- and 4-byte
// little-endian containers (y = round(x * g / 2^30), half away from zero;
// |y| <= |x|, so nothing saturates; unsigned samples about their
// midpoint), FLOAT and FLOAT64 (x * g / 2^30 in f64, rounded once to the
// format), and G.711 mu-law and A-law (decoded to 16-bit linear, scaled,
// encoded again: the Sun Microsystems reference g711.c of ITU-T G.711).
//
// API:
//   audio_volume() -> 0..100          audio_muted() -> i1
//   audio_set_volume(v) -> 0 | -EINVAL (v outside 0..100)
//   audio_set_mute(on)
//       a change posts EV_VOLUME (a = volume, b = 1 muted) on the event
//       bus (core/evbus.mlir); setting the value already set posts nothing
//   au_gain_law(v) -> Q30 gain of volume v (0..100)
//   au_gain_target() -> Q30 gain the output should have now (0 muted)
//   au_gain_init(g, rate_hz)           a stream's ramp state (@au_gain,
//       guest/layout/volume.mlir) at the current target, no ramp
//   au_gain_apply(g, target, fmt, dst, src, frames, channels)
//       copies frames of VIRTIO_SND_PCM_FMT_* fmt from src to dst with the
//       ramped gain towards target (a new target starts a new ramp); a
//       memcpy at unity
//   au_gain_copy(g, fmt, dst, src, frames, channels)
//       au_gain_apply towards au_gain_target() (snd_play_write)
// The master state is one word (volume | muted << 8) changed by CAS; the
// ramp state belongs to the one task writing the stream.
// Cost: O(frames * channels), a memcpy at unity; setters O(1).
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @evbus_post(i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @snd_pcm_format(i64) -> i64

  // volume | muted << 8
  llvm.mlir.global internal @master(100 : i64) {alignment = 8 : i64} : i64

  //===-- master state ----------------------------------------------------===//

  func.func private @master_word() -> i64 {
    %g = llvm.mlir.addressof @master : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @audio_volume() -> i64 {
    %m = arith.constant 255 : i64
    %w = func.call @master_word() : () -> i64
    %v = arith.andi %w, %m : i64
    return %v : i64
  }

  func.func @audio_muted() -> i1 {
    %c0 = arith.constant 0 : i64
    %bit = arith.constant 256 : i64
    %w = func.call @master_word() : () -> i64
    %b = arith.andi %w, %bit : i64
    %r = arith.cmpi ne, %b, %c0 : i64
    return %r : i1
  }

  // Replaces the bits of `mask` with `bits`; posts EV_VOLUME on a change.
  func.func private @master_set(%mask: i64, %bits: i64) {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %m255 = arith.constant 255 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @master : !llvm.ptr
    %c511 = arith.constant 511 : i64
    %true = arith.constant true
    %keep = arith.xori %c511, %mask : i64
    %old0 = func.call @master_word() : () -> i64
    // CAS loop; yields the old and the new word.
    %res:2 = scf.while (%old = %old0) : (i64) -> (i64, i64) {
      %k = arith.andi %old, %keep : i64
      %new = arith.ori %k, %bits : i64
      %x = llvm.cmpxchg %g, %old, %new acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
      %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
      %seen = llvm.extractvalue %x[0] : !llvm.struct<(i64, i1)>
      %again = arith.xori %won, %true : i1
      scf.condition(%again) %seen, %new : i64, i64
    } do {
    ^bb0(%seen: i64, %new: i64):
      scf.yield %seen : i64
    }
    %changed = arith.cmpi ne, %res#0, %res#1 : i64
    scf.if %changed {
      %k = layout.constant @EV_VOLUME
      %vol = arith.andi %res#1, %m255 : i64
      %mu = arith.shrui %res#1, %c8 : i64
      %e = llvm.call @evbus_post(%k, %vol, %mu, %null, %c0) : (i64, i64, i64, !llvm.ptr, i64) -> i64
    }
    return
  }

  func.func @audio_set_volume(%v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c100 = arith.constant 100 : i64
    %m255 = arith.constant 255 : i64
    %einval = arith.constant -22 : i64
    %ok = arith.cmpi ule, %v, %c100 : i64
    %r = scf.if %ok -> (i64) {
      func.call @master_set(%m255, %v) : (i64, i64) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @audio_set_mute(%on: i1) {
    %bit = arith.constant 256 : i64
    %c0 = arith.constant 0 : i64
    %b = arith.select %on, %bit, %c0 : i64
    %m = arith.constant 256 : i64
    func.call @master_set(%m, %b) : (i64, i64) -> ()
    return
  }

  func.func @au_gain_law(%v: i64) -> i64 {
    %c100 = arith.constant 100 : i64
    %c30 = arith.constant 30 : i64
    %half = arith.constant 500000 : i64
    %mil = arith.constant 1000000 : i64
    %vc = arith.minui %v, %c100 : i64
    %v2 = arith.muli %vc, %vc : i64
    %v3 = arith.muli %v2, %vc : i64
    %s = arith.shli %v3, %c30 : i64
    %s1 = arith.addi %s, %half : i64
    %g = arith.divui %s1, %mil : i64
    return %g : i64
  }

  func.func @au_gain_target() -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %m255 = arith.constant 255 : i64
    %w = func.call @master_word() : () -> i64
    %v = arith.andi %w, %m255 : i64
    %mu = arith.shrui %w, %c8 : i64
    %muted = arith.cmpi ne, %mu, %c0 : i64
    %g = func.call @au_gain_law(%v) : (i64) -> i64
    %r = arith.select %muted, %c0, %g : i64
    return %r : i64
  }

  func.func @au_gain_init(%g: !llvm.ptr, %rate: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %div = layout.constant @AU_RAMP_DIV
    %t = func.call @au_gain_target() : () -> i64
    %r0 = arith.divui %rate, %div : i64
    %r = arith.maxui %r0, %c1 : i64
    layout.store %t, %g, @au_gain::@cur : i64, !llvm.ptr
    layout.store %t, %g, @au_gain::@target : i64, !llvm.ptr
    layout.store %c0, %g, @au_gain::@step : i64, !llvm.ptr
    layout.store %c0, %g, @au_gain::@left : i64, !llvm.ptr
    layout.store %r, %g, @au_gain::@ramp : i64, !llvm.ptr
    return
  }

  //===-- samples -----------------------------------------------------------===//

  // (container bytes, valid bits, kind) of a format, unpacked from
  // snd_pcm_format (virtio/snd.mlir, the one format table).
  func.func private @fmt_desc(%fmt: i64) -> (i64, i64, i64) {
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %d = llvm.call @snd_pcm_format(%fmt) : (i64) -> i64
    %by = arith.andi %d, %c255 : i64
    %b8 = arith.shrui %d, %c8 : i64
    %bits = arith.andi %b8, %c255 : i64
    %kind = arith.shrui %d, %c16 : i64
    return %by, %bits, %kind : i64, i64, i64
  }

  // Little-endian unsigned load / store of a 1-4 byte container.
  func.func private @ld_le(%p: !llvm.ptr, %n: i64) -> i64 {
    %c16 = arith.constant 16 : i64
    %ni = arith.index_cast %n : i64 to index
    %r = scf.index_switch %ni -> i64
    case 1 {
      %b = llvm.load %p : !llvm.ptr -> i8
      %v = arith.extui %b : i8 to i64
      scf.yield %v : i64
    }
    case 2 {
      %h = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> i16
      %v = arith.extui %h : i16 to i64
      scf.yield %v : i64
    }
    case 3 {
      %h = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> i16
      %q = llvm.getelementptr %p[2] : (!llvm.ptr) -> !llvm.ptr, i8
      %b = llvm.load %q : !llvm.ptr -> i8
      %lo = arith.extui %h : i16 to i64
      %hi0 = arith.extui %b : i8 to i64
      %hi = arith.shli %hi0, %c16 : i64
      %v = arith.ori %lo, %hi : i64
      scf.yield %v : i64
    }
    default {
      %w = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> i32
      %v = arith.extui %w : i32 to i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func private @st_le(%p: !llvm.ptr, %n: i64, %v: i64) {
    %c16 = arith.constant 16 : i64
    %ni = arith.index_cast %n : i64 to index
    scf.index_switch %ni
    case 1 {
      %b = arith.trunci %v : i64 to i8
      llvm.store %b, %p : i8, !llvm.ptr
      scf.yield
    }
    case 2 {
      %h = arith.trunci %v : i64 to i16
      llvm.store %h, %p {alignment = 1 : i64} : i16, !llvm.ptr
      scf.yield
    }
    case 3 {
      %h = arith.trunci %v : i64 to i16
      llvm.store %h, %p {alignment = 1 : i64} : i16, !llvm.ptr
      %s = arith.shrui %v, %c16 : i64
      %b = arith.trunci %s : i64 to i8
      %q = llvm.getelementptr %p[2] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %b, %q : i8, !llvm.ptr
      scf.yield
    }
    default {
      %w = arith.trunci %v : i64 to i32
      llvm.store %w, %p {alignment = 1 : i64} : i32, !llvm.ptr
      scf.yield
    }
    return
  }

  // round(x * g / 2^30), half away from zero.
  func.func private @scale(%x: i64, %g: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c30 = arith.constant 30 : i64
    %half = arith.constant 536870912 : i64
    %neg = arith.cmpi slt, %x, %c0 : i64
    %nx = arith.subi %c0, %x : i64
    %ax = arith.select %neg, %nx, %x : i64
    %p = arith.muli %ax, %g : i64
    %p1 = arith.addi %p, %half : i64
    %y = arith.shrui %p1, %c30 : i64
    %ny = arith.subi %c0, %y : i64
    %r = arith.select %neg, %ny, %y : i64
    return %r : i64
  }

  // G.711 (Sun g711.c): 16-bit linear <-> mu-law / A-law codes.
  func.func @au_ulaw_dec(%u: i64) -> i64 {
    %m255 = arith.constant 255 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %q = arith.constant 15 : i64
    %segm = arith.constant 112 : i64
    %sign = arith.constant 128 : i64
    %bias = arith.constant 132 : i64
    %c0 = arith.constant 0 : i64
    %n = arith.xori %u, %m255 : i64
    %qm = arith.andi %n, %q : i64
    %t0 = arith.shli %qm, %c3 : i64
    %t1 = arith.addi %t0, %bias : i64
    %sg0 = arith.andi %n, %segm : i64
    %sg = arith.shrui %sg0, %c4 : i64
    %t = arith.shli %t1, %sg : i64
    %sb = arith.andi %n, %sign : i64
    %neg = arith.cmpi ne, %sb, %c0 : i64
    %a = arith.subi %bias, %t : i64
    %b = arith.subi %t, %bias : i64
    %r = arith.select %neg, %a, %b : i64
    return %r : i64
  }

  // Segment of v: the first i with v <= (span << i) - 1 (g711.c's
  // seg_uend / seg_aend tables; 8 when none).
  func.func private @seg(%v: i64, %span: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %r = scf.for %i = %c0 to %c8 step %c1 iter_args(%s = %c8) -> (i64) : i64 {
      %e0 = arith.shli %span, %i : i64
      %e = arith.subi %e0, %c1 : i64
      %le = arith.cmpi sle, %v, %e : i64
      %none = arith.cmpi eq, %s, %c8 : i64
      %take = arith.andi %le, %none : i1
      %s1 = arith.select %take, %i, %s : i64
      scf.yield %s1 : i64
    }
    return %r : i64
  }

  func.func @au_ulaw_enc(%pcm: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %q = arith.constant 15 : i64
    %clip = arith.constant 8159 : i64
    %b2 = arith.constant 33 : i64
    %top = arith.constant 64 : i64
    %m7f = arith.constant 127 : i64
    %mff = arith.constant 255 : i64
    %v0 = arith.shrsi %pcm, %c2 : i64
    %neg = arith.cmpi slt, %v0, %c0 : i64
    %nv = arith.subi %c0, %v0 : i64
    %v1 = arith.select %neg, %nv, %v0 : i64
    %mask = arith.select %neg, %m7f, %mff : i64
    %v2 = arith.minsi %v1, %clip : i64
    %v = arith.addi %v2, %b2 : i64
    %s = func.call @seg(%v, %top) : (i64, i64) -> i64
    %over = arith.cmpi sge, %s, %c8 : i64
    %hi = arith.shli %s, %c4 : i64
    %sh = arith.addi %s, %c1 : i64
    %lo0 = arith.shrsi %v, %sh : i64
    %lo = arith.andi %lo0, %q : i64
    %u0 = arith.ori %hi, %lo : i64
    %u1 = arith.select %over, %m7f, %u0 : i64
    %r = arith.xori %u1, %mask : i64
    return %r : i64
  }

  func.func @au_alaw_dec(%a0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %q = arith.constant 15 : i64
    %segm = arith.constant 112 : i64
    %sign = arith.constant 128 : i64
    %x55 = arith.constant 85 : i64
    %x108 = arith.constant 264 : i64
    %a = arith.xori %a0, %x55 : i64
    %qm = arith.andi %a, %q : i64
    %t0 = arith.shli %qm, %c4 : i64
    %sg0 = arith.andi %a, %segm : i64
    %sg = arith.shrui %sg0, %c4 : i64
    %s0 = arith.cmpi eq, %sg, %c0 : i64
    %t8 = arith.addi %t0, %c8 : i64
    %t108 = arith.addi %t0, %x108 : i64
    %sm1 = arith.subi %sg, %c1 : i64
    %shift = arith.maxsi %sm1, %c0 : i64
    %tsh = arith.shli %t108, %shift : i64
    %t = arith.select %s0, %t8, %tsh : i64
    %sb = arith.andi %a, %sign : i64
    %pos = arith.cmpi ne, %sb, %c0 : i64
    %nt = arith.subi %c0, %t : i64
    %r = arith.select %pos, %t, %nt : i64
    return %r : i64
  }

  func.func @au_alaw_enc(%pcm: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %q = arith.constant 15 : i64
    %top = arith.constant 32 : i64
    %m7f = arith.constant 127 : i64
    %xd5 = arith.constant 213 : i64
    %x55 = arith.constant 85 : i64
    %v0 = arith.shrsi %pcm, %c3 : i64
    %pos = arith.cmpi sge, %v0, %c0 : i64
    %nv0 = arith.subi %c0, %v0 : i64
    %nv = arith.subi %nv0, %c1 : i64
    %v = arith.select %pos, %v0, %nv : i64
    %mask = arith.select %pos, %xd5, %x55 : i64
    %s = func.call @seg(%v, %top) : (i64, i64) -> i64
    %over = arith.cmpi sge, %s, %c8 : i64
    %hi = arith.shli %s, %c4 : i64
    %low = arith.cmpi slt, %s, %c2 : i64
    %sh = arith.select %low, %c1, %s : i64
    %lo0 = arith.shrsi %v, %sh : i64
    %lo = arith.andi %lo0, %q : i64
    %a0 = arith.ori %hi, %lo : i64
    %a1 = arith.select %over, %m7f, %a0 : i64
    %r = arith.xori %a1, %mask : i64
    return %r : i64
  }

  // One sample from src to dst at gain g (Q30; gf = g / 2^30).
  func.func private @sample(%dst: !llvm.ptr, %src: !llvm.ptr, %sb: i64, %vb: i64, %kind: i64, %g: i64, %gf: f64) {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %ki = arith.index_cast %kind : i64 to index
    scf.index_switch %ki
    case 0 {
      %u = func.call @ld_le(%src, %sb) : (!llvm.ptr, i64) -> i64
      %sh = arith.subi %c64, %vb : i64
      %l = arith.shli %u, %sh : i64
      %x = arith.shrsi %l, %sh : i64
      %y = func.call @scale(%x, %g) : (i64, i64) -> i64
      func.call @st_le(%dst, %sb, %y) : (!llvm.ptr, i64, i64) -> ()
      scf.yield
    }
    case 1 {
      %u0 = func.call @ld_le(%src, %sb) : (!llvm.ptr, i64) -> i64
      %one = arith.shli %c1, %vb : i64
      %m = arith.subi %one, %c1 : i64
      %u = arith.andi %u0, %m : i64
      %vb1 = arith.subi %vb, %c1 : i64
      %mid = arith.shli %c1, %vb1 : i64
      %x = arith.subi %u, %mid : i64
      %y = func.call @scale(%x, %g) : (i64, i64) -> i64
      %v = arith.addi %y, %mid : i64
      func.call @st_le(%dst, %sb, %v) : (!llvm.ptr, i64, i64) -> ()
      scf.yield
    }
    case 2 {
      %f = llvm.load %src {alignment = 1 : i64} : !llvm.ptr -> f32
      %d = arith.extf %f : f32 to f64
      %p = arith.mulf %d, %gf : f64
      %o = arith.truncf %p : f64 to f32
      llvm.store %o, %dst {alignment = 1 : i64} : f32, !llvm.ptr
      scf.yield
    }
    case 3 {
      %d = llvm.load %src {alignment = 1 : i64} : !llvm.ptr -> f64
      %p = arith.mulf %d, %gf : f64
      llvm.store %p, %dst {alignment = 1 : i64} : f64, !llvm.ptr
      scf.yield
    }
    case 4 {
      %b = llvm.load %src : !llvm.ptr -> i8
      %c = arith.extui %b : i8 to i64
      %x = func.call @au_ulaw_dec(%c) : (i64) -> i64
      %y = func.call @scale(%x, %g) : (i64, i64) -> i64
      %e = func.call @au_ulaw_enc(%y) : (i64) -> i64
      %o = arith.trunci %e : i64 to i8
      llvm.store %o, %dst : i8, !llvm.ptr
      scf.yield
    }
    default {
      %b = llvm.load %src : !llvm.ptr -> i8
      %c = arith.extui %b : i8 to i64
      %x = func.call @au_alaw_dec(%c) : (i64) -> i64
      %y = func.call @scale(%x, %g) : (i64, i64) -> i64
      %e = func.call @au_alaw_enc(%y) : (i64) -> i64
      %o = arith.trunci %e : i64 to i8
      llvm.store %o, %dst : i8, !llvm.ptr
      scf.yield
    }
    return
  }

  //===-- the gained copy ---------------------------------------------------===//

  func.func @au_gain_apply(%g: !llvm.ptr, %target: i64, %fmt: i64, %dst: !llvm.ptr, %src: !llvm.ptr, %frames: i64, %ch: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %unity = layout.constant @AU_UNITY
    %d:3 = func.call @fmt_desc(%fmt) : (i64) -> (i64, i64, i64)
    %fb = arith.muli %d#0, %ch : i64
    %old = layout.load %g, @au_gain::@target : !llvm.ptr -> i64
    %moved = arith.cmpi ne, %old, %target : i64
    scf.if %moved {
      %cur = layout.load %g, @au_gain::@cur : !llvm.ptr -> i64
      %r0 = layout.load %g, @au_gain::@ramp : !llvm.ptr -> i64
      %r = arith.maxsi %r0, %c1 : i64
      %span = arith.subi %target, %cur : i64
      %step = arith.divsi %span, %r : i64
      layout.store %target, %g, @au_gain::@target : i64, !llvm.ptr
      layout.store %step, %g, @au_gain::@step : i64, !llvm.ptr
      layout.store %r, %g, @au_gain::@left : i64, !llvm.ptr
    }
    %cur0 = layout.load %g, @au_gain::@cur : !llvm.ptr -> i64
    %left0 = layout.load %g, @au_gain::@left : !llvm.ptr -> i64
    %step0 = layout.load %g, @au_gain::@step : !llvm.ptr -> i64
    %still = arith.cmpi eq, %left0, %c0 : i64
    %at1 = arith.cmpi eq, %cur0, %unity : i64
    %pass = arith.andi %still, %at1 : i1
    scf.if %pass {
      %bytes = arith.muli %frames, %fb : i64
      %x = llvm.call @memcpy(%dst, %src, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    } else {
      %two30 = arith.constant 1073741824.0 : f64
      %end:2 = scf.for %i = %c0 to %frames step %c1 iter_args(%cur = %cur0, %left = %left0) -> (i64, i64) : i64 {
        %ramping = arith.cmpi sgt, %left, %c0 : i64
        %l1 = arith.subi %left, %c1 : i64
        %last = arith.cmpi eq, %l1, %c0 : i64
        %stepped = arith.addi %cur, %step0 : i64
        %nx = arith.select %last, %target, %stepped : i64
        %gn = arith.select %ramping, %nx, %cur : i64
        %ln = arith.select %ramping, %l1, %left : i64
        %gi = arith.sitofp %gn : i64 to f64
        %gf = arith.divf %gi, %two30 : f64
        %fo = arith.muli %i, %fb : i64
        scf.for %c = %c0 to %ch step %c1 : i64 {
          %so = arith.muli %c, %d#0 : i64
          %o = arith.addi %fo, %so : i64
          %sp = llvm.getelementptr %src[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %dp = llvm.getelementptr %dst[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          func.call @sample(%dp, %sp, %d#0, %d#1, %d#2, %gn, %gf) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f64) -> ()
        }
        scf.yield %gn, %ln : i64, i64
      }
      layout.store %end#0, %g, @au_gain::@cur : i64, !llvm.ptr
      layout.store %end#1, %g, @au_gain::@left : i64, !llvm.ptr
    }
    return
  }

  func.func @au_gain_copy(%g: !llvm.ptr, %fmt: i64, %dst: !llvm.ptr, %src: !llvm.ptr, %frames: i64, %ch: i64) {
    %t = func.call @au_gain_target() : () -> i64
    func.call @au_gain_apply(%g, %t, %fmt, %dst, %src, %frames, %ch) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    return
  }
}
