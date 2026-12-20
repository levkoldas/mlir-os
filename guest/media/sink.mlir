// Audio sink (spec 18.1): one output stream in a negotiated native PCM
// format, with the single f32 -> device-format conversion near
// submission, and the output tap the audio meter reads.
//
// Format negotiation.  au_sink_negotiate reads every virtio-sound output
// stream's VIRTIO_SND_R_PCM_INFO (virtio 1.2 §5.14.6.6.2: formats and
// rates bitmaps, channels_min/max; virtio/snd.mlir caches them at probe)
// and picks, per stream:
//   rate      the requested rate when supported, else the lowest supported
//             rate above it, else the highest supported one
//   channels  the requested count clamped to [channels_min, channels_max]
//   format    the requested format when the caller names one and the
//             stream supports it (a single source asking for its own
//             format: passthrough is then bit-exact), otherwise the
//             highest-fidelity sample format this sink converts to:
//             FLOAT (19) > S32 (17) > S24 (15) > S16 (5).  The internal
//             representation is f32 at full scale +-1.0: FLOAT carries it
//             unchanged; S32 represents every f32 sample in range exactly
//             (24-bit significand < 32 bits); S24 keeps 24 bits (the f32
//             significand at full scale, small values quantised at 2^-23);
//             S16 quantises at 2^-15 (about 96 dB).
// The stream scoring 4 (rate exact) + 2 (channels exact) + 1 (requested
// format) highest wins, the lowest stream id on ties.  O(streams * 14).
// QEMU's virtio-sound (hw/audio/virtio-snd.c) advertises S8, U8, S16,
// U16, S32, U32 and FLOAT, every rate 5512..384000 and 1..2 channels, so
// a negotiating sink (filtered `play`, `play --net`) runs it in FLOAT; the
// SDF system graph fixes S16 because its fused kernels (media/
// mediasched.mlir) write S16 directly; S24 is exercised by guest tests
// only.
//
// Conversion (n counts samples): 8 samples per step (vector<8xf32>; the
// last partial step uses masked transfers).  Integer formats round half
// away from zero and saturate, computed in f64 so the rounding is exact
// at 24 and 32 bits (NaN becomes 0, not counted); FLOAT saturates to
// [-1, 1].  Every saturated sample
// counts as clipped.  O(n).
//   au_to_s24(src, dst, n) -> clipped   round(x 2^23) in [-2^23, 2^23 - 1],
//       sign-extended in a 4-byte little-endian container (VIRTIO_SND_PCM_
//       FMT_S24, as ALSA S24_LE)
//   au_to_s32(src, dst, n) -> clipped   round(x 2^31) in [-2^31, 2^31 - 1]
//   au_to_float(src, dst, n) -> clipped  min(max(x, -1), 1)
//   au_sink_convert(fmt, src, dst, n) -> clipped|-EINVAL   S16 by au_to_s16
//       (media/audio.mlir), S24, S32, FLOAT
//   au_fmt_name(fmt) -> "s16" | "s24" | "s32" | "float" | "?"
//
// Sink (@au_sink, guest/layout/stream.mlir; the period buffer follows):
//   au_sink_new(rate_hz, channels, period_frames) -> node|null   format
//       S16 until opened; the buffer holds 4-byte samples; device queue
//       depth 4 periods
//   au_sink_negotiate(rate, channels, format|0, out) -> 0|-ENODEV|
//       -EOPNOTSUPP   out = {rate, channels, format} as above
//   au_sink_set_format(node, format) -> 0|-EINVAL|-EBUSY   makes
//       au_sink_open use exactly that format (passthrough); before open
//   au_sink_format(node) -> VIRTIO_SND_PCM_FMT_* of the period buffer
//   au_sink_set_depth(node, periods) -> 0|-EINVAL|-EBUSY   the device
//       queue depth au_sink_open asks snd_play_open for, 2 ..
//       SND_PLAY_MAX_PERIODS 20 ms periods; before open.  The default 4
//       (80 ms) is the interactive latency; playback whose latency does
//       not matter (the boot chime, media/mediasched.mlir) queues deeper,
//       so host stalls of the vCPUs or of the device's timer up to the
//       queue's length do not run it dry (the deep-buffer output of
//       Android's AudioFlinger; PulseAudio's glitch-free playback keeps
//       the largest buffer the client's latency allows, L. Poettering,
//       "Pulseaudio and glitch-free playback", 2008)
//   au_sink_open(node) -> 0|err      negotiates the format for the sink's
//       rate and channels (-EOPNOTSUPP unless both are supported exactly,
//       or the set format is not), opens snd_play_open in it at the
//       sink's depth and sizes the output tap's per-period buffer
//   au_sink_write(node, in, frames) -> frames|err   converts f32 once
//       (au_sink_convert) into the period buffer, then au_sink_submit;
//       -EINVAL when frames exceed the period
//   au_sink_submit(node, frames, clipped) -> frames|err   the period
//       buffer already holds frames in the sink's format (a fused kernel
//       wrote it): adds clipped to the count and, once open, feeds the
//       output tap and submits it with snd_play_write
//   au_sink_put(node, pcm|null, frames) -> frames|err   passthrough: pcm
//       already in the sink's format is fed to the tap and submitted
//       straight from pcm (no copy); null submits silence
//   au_sink_close(node) -> 0|err     snd_play_close when open
//   au_sink_pcm(node) -> the period buffer (the last write's samples)
//   au_sink_clipped(node) -> samples clipped so far
//
// Output tap: the history of what the open sink played (the device
// stream), read by the compositor's audio meter (render/meter.mlir).  One
// instance (@audio_tap, guest/layout/audiotap.mlir), allocated on first
// use: a ring of the last 8192 frames as mono S16 (the channel mean of
// the samples at S16 scale, truncated) and a segment tree of their
// per-frame peaks max_c |s| (0 .. 32768; lib/container/segmax.mlir) over
// the same ring positions.  A sink submission appends its frames (two
// segmax_assign ranges when the ring wraps: O(frames + log 8192)), then
// wakes the waiter.  The tap's spin lock orders the writer against the
// readers; nothing on the write path allocates (the per-period peak buffer
// is sized by au_sink_open).
//   audio_peak(window) -> the peak over the last min(window, 8192, frames
//       played) frames (0 before any), -EINVAL for window <= 0, -ENOMEM
//       when the tap cannot be allocated: O(log 8192)
//   audio_tap(out, n) -> frames played so far; out[0..n) = the latest n
//       mono samples, oldest first (zeros before the first frame);
//       -EINVAL unless 1 <= n <= 8192, -ENOMEM as above: O(n)
//   audio_tap_wait(seen) -> frames played so far, once that differs from
//       seen (blocks; one waiter at a time), -ENOMEM as above
module {
  llvm.mlir.global internal @tap_obj() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal constant @n_s16("s16\00")
  llvm.mlir.global internal constant @n_s24("s24\00")
  llvm.mlir.global internal constant @n_s32("s32\00")
  llvm.mlir.global internal constant @n_float("float\00")
  llvm.mlir.global internal constant @n_unknown("?\00")
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @segmax_assign(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @segmax_query(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @au_to_s16(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @snd_available() -> i1
  llvm.func @snd_config(i64) -> i64
  llvm.func @snd_pcm_info(i64, !llvm.ptr) -> i64
  llvm.func @snd_pcm_rate_hz(i64) -> i64
  llvm.func @snd_play_open(i64, i64, i64, i64) -> i64
  llvm.func @snd_play_write(!llvm.ptr, i64) -> i64
  llvm.func @snd_play_close() -> i64

  //===-- formats -------------------------------------------------------===//

  // Bytes per sample of a format the sink converts to; 0 for others.
  func.func private @fmt_bytes(%fmt: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %fi = arith.index_cast %fmt : i64 to index
    %r = scf.index_switch %fi -> i64
    case 5 { scf.yield %c2 : i64 }
    case 15 { scf.yield %c4 : i64 }
    case 17 { scf.yield %c4 : i64 }
    case 19 { scf.yield %c4 : i64 }
    default { scf.yield %c0 : i64 }
    return %r : i64
  }

  func.func @au_fmt_name(%fmt: i64) -> !llvm.ptr {
    %a = llvm.mlir.addressof @n_s16 : !llvm.ptr
    %b = llvm.mlir.addressof @n_s24 : !llvm.ptr
    %c = llvm.mlir.addressof @n_s32 : !llvm.ptr
    %d = llvm.mlir.addressof @n_float : !llvm.ptr
    %u = llvm.mlir.addressof @n_unknown : !llvm.ptr
    %fi = arith.index_cast %fmt : i64 to index
    %r = scf.index_switch %fi -> !llvm.ptr
    case 5 { scf.yield %a : !llvm.ptr }
    case 15 { scf.yield %b : !llvm.ptr }
    case 17 { scf.yield %c : !llvm.ptr }
    case 19 { scf.yield %d : !llvm.ptr }
    default { scf.yield %u : !llvm.ptr }
    return %r : !llvm.ptr
  }

  //===-- conversion ----------------------------------------------------===//

  // 8 samples to integers of full scale `scale` (round half away from
  // zero in f64: truncation of v + 0.5 sign(v), exact in f64 for |v| <
  // 2^51; saturate to [lo, hi]) and 1 in every lane that saturated.
  func.func private @q8(%x: vector<8xf32>, %scale: f64, %hi: f64, %lo: f64) -> (vector<8xi32>, vector<8xi32>) {
    %zero = arith.constant dense<0.0> : vector<8xf64>
    %half = arith.constant dense<0.5> : vector<8xf64>
    %nhalf = arith.constant dense<-0.5> : vector<8xf64>
    %vs = vector.broadcast %scale : f64 to vector<8xf64>
    %vh = vector.broadcast %hi : f64 to vector<8xf64>
    %vl = vector.broadcast %lo : f64 to vector<8xf64>
    %xd = arith.extf %x : vector<8xf32> to vector<8xf64>
    %v = arith.mulf %xd, %vs : vector<8xf64>
    %pos = arith.cmpf oge, %v, %zero : vector<8xf64>
    %rd = arith.select %pos, %half, %nhalf : vector<8xi1>, vector<8xf64>
    %vr = arith.addf %v, %rd : vector<8xf64>
    // trunc(vr) leaves [lo, hi] exactly when vr >= hi + 1 or vr <= lo - 1.
    %one = arith.constant dense<1.0> : vector<8xf64>
    %vh1 = arith.addf %vh, %one : vector<8xf64>
    %vl1 = arith.subf %vl, %one : vector<8xf64>
    %over = arith.cmpf oge, %vr, %vh1 : vector<8xf64>
    %under = arith.cmpf ole, %vr, %vl1 : vector<8xf64>
    %c1v = arith.select %over, %vh, %vr : vector<8xi1>, vector<8xf64>
    %c2v = arith.select %under, %vl, %c1v : vector<8xi1>, vector<8xf64>
    // NaN (neither over nor under) becomes 0: fptosi of NaN is poison.
    %nan = arith.cmpf uno, %vr, %vr : vector<8xf64>
    %c3v = arith.select %nan, %zero, %c2v : vector<8xi1>, vector<8xf64>
    %s = arith.fptosi %c3v : vector<8xf64> to vector<8xi32>
    %clip = arith.ori %over, %under : vector<8xi1>
    %inc = arith.extui %clip : vector<8xi1> to vector<8xi32>
    return %s, %inc : vector<8xi32>, vector<8xi32>
  }

  // n f32 samples to 4-byte integers through q8; returns the clipped count.
  func.func private @to_i32(%src: !llvm.ptr, %dst: !llvm.ptr, %n: i64, %scale: f64, %hi: f64, %lo: f64) -> i64 {
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %one = arith.constant 1 : i64
    %seven = arith.constant 7 : i64
    %zi = arith.constant 0 : i64
    %pad = arith.constant 0.0 : f32
    %z = arith.constant dense<0> : vector<8xi32>
    %vs = layout.view %src sizes(%n) strides(%one) : memref<?xf32>
    %vd = layout.view %dst sizes(%n) strides(%one) : memref<?xi32>
    %rem = arith.andi %n, %seven : i64
    %fl = arith.subi %n, %rem : i64
    %full = arith.index_cast %fl : i64 to index
    %partial = arith.cmpi ne, %rem, %zi : i64
    %acc = scf.for %i = %c0 to %full step %c8 iter_args(%a = %z) -> (vector<8xi32>) {
      %x = vector.transfer_read %vs[%i], %pad {in_bounds = [true]} : memref<?xf32>, vector<8xf32>
      %s, %inc = func.call @q8(%x, %scale, %hi, %lo) : (vector<8xf32>, f64, f64, f64) -> (vector<8xi32>, vector<8xi32>)
      vector.transfer_write %s, %vd[%i] {in_bounds = [true]} : vector<8xi32>, memref<?xi32>
      %a1 = arith.addi %a, %inc : vector<8xi32>
      scf.yield %a1 : vector<8xi32>
    }
    // Padding lanes read 0.0, which never clips.
    %all = scf.if %partial -> (vector<8xi32>) {
      %x = vector.transfer_read %vs[%full], %pad : memref<?xf32>, vector<8xf32>
      %s, %inc = func.call @q8(%x, %scale, %hi, %lo) : (vector<8xf32>, f64, f64, f64) -> (vector<8xi32>, vector<8xi32>)
      vector.transfer_write %s, %vd[%full] : vector<8xi32>, memref<?xi32>
      %a1 = arith.addi %acc, %inc : vector<8xi32>
      scf.yield %a1 : vector<8xi32>
    } else {
      scf.yield %acc : vector<8xi32>
    }
    %cl = vector.reduction <add>, %all : vector<8xi32> into i32
    %clipped = arith.extui %cl : i32 to i64
    return %clipped : i64
  }

  func.func @au_to_s24(%src: !llvm.ptr, %dst: !llvm.ptr, %n: i64) -> i64 {
    %scale = arith.constant 8388608.0 : f64
    %hi = arith.constant 8388607.0 : f64
    %lo = arith.constant -8388608.0 : f64
    %r = func.call @to_i32(%src, %dst, %n, %scale, %hi, %lo) : (!llvm.ptr, !llvm.ptr, i64, f64, f64, f64) -> i64
    return %r : i64
  }

  func.func @au_to_s32(%src: !llvm.ptr, %dst: !llvm.ptr, %n: i64) -> i64 {
    %scale = arith.constant 2147483648.0 : f64
    %hi = arith.constant 2147483647.0 : f64
    %lo = arith.constant -2147483648.0 : f64
    %r = func.call @to_i32(%src, %dst, %n, %scale, %hi, %lo) : (!llvm.ptr, !llvm.ptr, i64, f64, f64, f64) -> i64
    return %r : i64
  }

  // Saturates 8 samples to [-1, 1]; 1 in every lane that clipped.
  func.func private @f8(%x: vector<8xf32>) -> (vector<8xf32>, vector<8xi32>) {
    %hi = arith.constant dense<1.0> : vector<8xf32>
    %lo = arith.constant dense<-1.0> : vector<8xf32>
    %over = arith.cmpf ogt, %x, %hi : vector<8xf32>
    %under = arith.cmpf olt, %x, %lo : vector<8xf32>
    %a = arith.select %over, %hi, %x : vector<8xi1>, vector<8xf32>
    %b = arith.select %under, %lo, %a : vector<8xi1>, vector<8xf32>
    %clip = arith.ori %over, %under : vector<8xi1>
    %inc = arith.extui %clip : vector<8xi1> to vector<8xi32>
    return %b, %inc : vector<8xf32>, vector<8xi32>
  }

  func.func @au_to_float(%src: !llvm.ptr, %dst: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %one = arith.constant 1 : i64
    %seven = arith.constant 7 : i64
    %zi = arith.constant 0 : i64
    %pad = arith.constant 0.0 : f32
    %z = arith.constant dense<0> : vector<8xi32>
    %vs = layout.view %src sizes(%n) strides(%one) : memref<?xf32>
    %vd = layout.view %dst sizes(%n) strides(%one) : memref<?xf32>
    %rem = arith.andi %n, %seven : i64
    %fl = arith.subi %n, %rem : i64
    %full = arith.index_cast %fl : i64 to index
    %partial = arith.cmpi ne, %rem, %zi : i64
    %acc = scf.for %i = %c0 to %full step %c8 iter_args(%a = %z) -> (vector<8xi32>) {
      %x = vector.transfer_read %vs[%i], %pad {in_bounds = [true]} : memref<?xf32>, vector<8xf32>
      %y, %inc = func.call @f8(%x) : (vector<8xf32>) -> (vector<8xf32>, vector<8xi32>)
      vector.transfer_write %y, %vd[%i] {in_bounds = [true]} : vector<8xf32>, memref<?xf32>
      %a1 = arith.addi %a, %inc : vector<8xi32>
      scf.yield %a1 : vector<8xi32>
    }
    %all = scf.if %partial -> (vector<8xi32>) {
      %x = vector.transfer_read %vs[%full], %pad : memref<?xf32>, vector<8xf32>
      %y, %inc = func.call @f8(%x) : (vector<8xf32>) -> (vector<8xf32>, vector<8xi32>)
      vector.transfer_write %y, %vd[%full] : vector<8xf32>, memref<?xf32>
      %a1 = arith.addi %acc, %inc : vector<8xi32>
      scf.yield %a1 : vector<8xi32>
    } else {
      scf.yield %acc : vector<8xi32>
    }
    %cl = vector.reduction <add>, %all : vector<8xi32> into i32
    %clipped = arith.extui %cl : i32 to i64
    return %clipped : i64
  }

  func.func @au_sink_convert(%fmt: i64, %src: !llvm.ptr, %dst: !llvm.ptr, %n: i64) -> i64 {
    %einval = arith.constant -22 : i64
    %fi = arith.index_cast %fmt : i64 to index
    %r = scf.index_switch %fi -> i64
    case 5 {
      %x = llvm.call @au_to_s16(%src, %dst, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    case 15 {
      %x = func.call @au_to_s24(%src, %dst, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    case 17 {
      %x = func.call @au_to_s32(%src, %dst, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    case 19 {
      %x = func.call @au_to_float(%src, %dst, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    default { scf.yield %einval : i64 }
    return %r : i64
  }

  //===-- negotiation ---------------------------------------------------===//

  // Bit k of mask.
  func.func private @has(%mask: i64, %k: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %s = arith.shrui %mask, %k : i64
    %b = arith.andi %s, %c1 : i64
    %r = arith.cmpi ne, %b, %c0 : i64
    return %r : i1
  }

  // The format for a stream's formats bitmap: `want` when nonzero and
  // supported, else FLOAT > S32 > S24 > S16; 0 when none is supported.
  func.func private @pick_format(%formats: i64, %want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %s16 = arith.constant 5 : i64
    %s24 = arith.constant 15 : i64
    %s32 = arith.constant 17 : i64
    %flt = arith.constant 19 : i64
    %b = func.call @fmt_bytes(%want) : (i64) -> i64
    %known = arith.cmpi ne, %b, %c0 : i64
    %hw = func.call @has(%formats, %want) : (i64, i64) -> i1
    %usew = arith.andi %known, %hw : i1
    %h16 = func.call @has(%formats, %s16) : (i64, i64) -> i1
    %h24 = func.call @has(%formats, %s24) : (i64, i64) -> i1
    %h32 = func.call @has(%formats, %s32) : (i64, i64) -> i1
    %hf = func.call @has(%formats, %flt) : (i64, i64) -> i1
    %r0 = arith.select %h16, %s16, %c0 : i64
    %r1 = arith.select %h24, %s24, %r0 : i64
    %r2 = arith.select %h32, %s32, %r1 : i64
    %r3 = arith.select %hf, %flt, %r2 : i64
    %r = arith.select %usew, %want, %r3 : i64
    return %r : i64
  }

  // The rate for a stream's rates bitmap: `rate` when supported, else the
  // lowest supported rate above it, else the highest supported; 0 when the
  // bitmap names none.
  func.func private @pick_rate(%rates: i64, %rate: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c14 = arith.constant 14 : i64
    // (exact, lowest above, highest)
    %r:3 = scf.for %i = %c0 to %c14 step %c1 iter_args(%ex = %c0, %above = %c0, %top = %c0) -> (i64, i64, i64) : i64 {
      %on = func.call @has(%rates, %i) : (i64, i64) -> i1
      %hz = llvm.call @snd_pcm_rate_hz(%i) : (i64) -> i64
      %eq = arith.cmpi eq, %hz, %rate : i64
      %gt = arith.cmpi sgt, %hz, %rate : i64
      %none = arith.cmpi eq, %above, %c0 : i64
      %lower = arith.cmpi slt, %hz, %above : i64
      %better = arith.ori %none, %lower : i1
      %isex = arith.andi %on, %eq : i1
      %ab0 = arith.andi %on, %gt : i1
      %isab = arith.andi %ab0, %better : i1
      %ex1 = arith.select %isex, %hz, %ex : i64
      %ab1 = arith.select %isab, %hz, %above : i64
      %istop = arith.cmpi sgt, %hz, %top : i64
      %t0 = arith.andi %on, %istop : i1
      %top1 = arith.select %t0, %hz, %top : i64
      scf.yield %ex1, %ab1, %top1 : i64, i64, i64
    }
    %hasex = arith.cmpi ne, %r#0, %c0 : i64
    %hasab = arith.cmpi ne, %r#1, %c0 : i64
    %x = arith.select %hasab, %r#1, %r#2 : i64
    %y = arith.select %hasex, %r#0, %x : i64
    return %y : i64
  }

  func.func @au_sink_negotiate(%rate: i64, %ch: i64, %want: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %m1 = arith.constant -1 : i64
    %enodev = arith.constant -19 : i64
    %eopnotsupp = arith.constant -95 : i64
    %avail = llvm.call @snd_available() : () -> i1
    cf.cond_br %avail, ^scan, ^ret(%enodev : i64)
  ^scan:
    %n = llvm.call @snd_config(%c1) : (i64) -> i64
    %info = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    // (best score, rate, channels, format, output streams seen)
    %best:5 = scf.for %i = %c0 to %n step %c1 iter_args(%bs = %m1, %br = %c0, %bc = %c0, %bf = %c0, %outs = %c0) -> (i64, i64, i64, i64, i64) : i64 {
      %e = llvm.call @snd_pcm_info(%i, %info) : (i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      %res:5 = scf.if %ok -> (i64, i64, i64, i64, i64) {
        %d8 = layout.load %info, @snd_pcm_info::@direction : !llvm.ptr -> i8
        %formats = layout.load %info, @snd_pcm_info::@formats : !llvm.ptr -> i64
        %rates = layout.load %info, @snd_pcm_info::@rates : !llvm.ptr -> i64
        %lo8 = layout.load %info, @snd_pcm_info::@channels_min : !llvm.ptr -> i8
        %hi8 = layout.load %info, @snd_pcm_info::@channels_max : !llvm.ptr -> i8
        %d = arith.extui %d8 : i8 to i64
        %lo = arith.extui %lo8 : i8 to i64
        %hi = arith.extui %hi8 : i8 to i64
        %isout = arith.cmpi eq, %d, %c0 : i64
        %f = func.call @pick_format(%formats, %want) : (i64, i64) -> i64
        %r = func.call @pick_rate(%rates, %rate) : (i64, i64) -> i64
        %c0x = arith.maxui %ch, %lo : i64
        %cc = arith.minui %c0x, %hi : i64
        %fok = arith.cmpi ne, %f, %c0 : i64
        %rok = arith.cmpi ne, %r, %c0 : i64
        %cok = arith.cmpi ne, %cc, %c0 : i64
        %u0 = arith.andi %fok, %rok : i1
        %u1 = arith.andi %u0, %cok : i1
        %usable = arith.andi %u1, %isout : i1
        %rex = arith.cmpi eq, %r, %rate : i64
        %cex = arith.cmpi eq, %cc, %ch : i64
        %fex0 = arith.cmpi eq, %f, %want : i64
        %wnz = arith.cmpi ne, %want, %c0 : i64
        %fex = arith.andi %fex0, %wnz : i1
        %sr = arith.select %rex, %c4, %c0 : i64
        %sc = arith.select %cex, %c2, %c0 : i64
        %sf = arith.select %fex, %c1, %c0 : i64
        %s0 = arith.addi %sr, %sc : i64
        %score = arith.addi %s0, %sf : i64
        %gt = arith.cmpi sgt, %score, %bs : i64
        %take = arith.andi %usable, %gt : i1
        %nbs = arith.select %take, %score, %bs : i64
        %nbr = arith.select %take, %r, %br : i64
        %nbc = arith.select %take, %cc, %bc : i64
        %nbf = arith.select %take, %f, %bf : i64
        %oinc = arith.select %isout, %c1, %c0 : i64
        %nouts = arith.addi %outs, %oinc : i64
        scf.yield %nbs, %nbr, %nbc, %nbf, %nouts : i64, i64, i64, i64, i64
      } else {
        scf.yield %bs, %br, %bc, %bf, %outs : i64, i64, i64, i64, i64
      }
      scf.yield %res#0, %res#1, %res#2, %res#3, %res#4 : i64, i64, i64, i64, i64
    }
    %found = arith.cmpi sge, %best#0, %c0 : i64
    %anyout = arith.cmpi ne, %best#4, %c0 : i64
    %err = arith.select %anyout, %eopnotsupp, %enodev : i64
    cf.cond_br %found, ^store, ^ret(%err : i64)
  ^store:
    %p1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %best#1, %out : i64, !llvm.ptr
    llvm.store %best#2, %p1 : i64, !llvm.ptr
    llvm.store %best#3, %p2 : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  //===-- sink (@au_sink header, then the period buffer) ----------------===//

  func.func @au_sink_new(%rate: i64, %ch: i64, %period: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %s16 = arith.constant 5 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %b0 = arith.cmpi sle, %rate, %c0 : i64
    %b1 = arith.cmpi sle, %ch, %c0 : i64
    %b2 = arith.cmpi sle, %period, %c0 : i64
    %b01 = arith.ori %b0, %b1 : i1
    %bad = arith.ori %b01, %b2 : i1
    cf.cond_br %bad, ^ret(%null : !llvm.ptr), ^make
  ^make:
    %ns = arith.muli %period, %ch : i64
    %nb = arith.muli %ns, %c4 : i64
    %hdr = layout.size @au_sink
    %sz = arith.addi %nb, %hdr : i64
    %n = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %nn = llvm.icmp "eq" %n, %null : !llvm.ptr
    cf.cond_br %nn, ^ret(%null : !llvm.ptr), ^init
  ^init:
    layout.store %rate, %n, @au_sink::@rate : i64, !llvm.ptr
    layout.store %ch, %n, @au_sink::@channels : i64, !llvm.ptr
    layout.store %period, %n, @au_sink::@period : i64, !llvm.ptr
    layout.store %s16, %n, @au_sink::@format : i64, !llvm.ptr
    %depth = arith.constant 4 : i64
    layout.store %depth, %n, @au_sink::@depth : i64, !llvm.ptr
    cf.br ^ret(%n : !llvm.ptr)
  ^ret(%x: !llvm.ptr):
    return %x : !llvm.ptr
  }

  func.func @au_sink_pcm(%n: !llvm.ptr) -> !llvm.ptr {
    %p_off = layout.size @au_sink
    %p = llvm.getelementptr %n[%p_off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func @au_sink_clipped(%n: !llvm.ptr) -> i64 {
    %v = layout.load %n, @au_sink::@clipped : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @au_sink_format(%n: !llvm.ptr) -> i64 {
    %v = layout.load %n, @au_sink::@format : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @au_sink_set_format(%n: !llvm.ptr, %fmt: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %ebusy = arith.constant -16 : i64
    %b = func.call @fmt_bytes(%fmt) : (i64) -> i64
    %known = arith.cmpi ne, %b, %c0 : i64
    cf.cond_br %known, ^check, ^ret(%einval : i64)
  ^check:
    %open = layout.load %n, @au_sink::@open : !llvm.ptr -> i64
    %isopen = arith.cmpi ne, %open, %c0 : i64
    cf.cond_br %isopen, ^ret(%ebusy : i64), ^set
  ^set:
    layout.store %fmt, %n, @au_sink::@want : i64, !llvm.ptr
    layout.store %fmt, %n, @au_sink::@format : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @au_sink_set_depth(%n: !llvm.ptr, %periods: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %ebusy = arith.constant -16 : i64
    %max = layout.constant @SND_PLAY_MAX_PERIODS
    %lo = arith.cmpi slt, %periods, %c2 : i64
    %hi = arith.cmpi sgt, %periods, %max : i64
    %bad = arith.ori %lo, %hi : i1
    cf.cond_br %bad, ^ret(%einval : i64), ^check
  ^check:
    %open = layout.load %n, @au_sink::@open : !llvm.ptr -> i64
    %isopen = arith.cmpi ne, %open, %c0 : i64
    cf.cond_br %isopen, ^ret(%ebusy : i64), ^set
  ^set:
    layout.store %periods, %n, @au_sink::@depth : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @au_sink_open(%n: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %eopnotsupp = arith.constant -95 : i64
    %rate = layout.load %n, @au_sink::@rate : !llvm.ptr -> i64
    %ch = layout.load %n, @au_sink::@channels : !llvm.ptr -> i64
    %period = layout.load %n, @au_sink::@period : !llvm.ptr -> i64
    %want = layout.load %n, @au_sink::@want : !llvm.ptr -> i64
    %rt = func.call @tap_size(%period) : (i64) -> i64
    %tok = arith.cmpi eq, %rt, %c0 : i64
    cf.cond_br %tok, ^negotiate, ^ret(%rt : i64)
  ^negotiate:
    %out = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %ng = func.call @au_sink_negotiate(%rate, %ch, %want, %out) : (i64, i64, i64, !llvm.ptr) -> i64
    %nok = arith.cmpi eq, %ng, %c0 : i64
    cf.cond_br %nok, ^check, ^ret(%ng : i64)
  ^check:
    %p1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %gr = llvm.load %out : !llvm.ptr -> i64
    %gc = llvm.load %p1 : !llvm.ptr -> i64
    %gf = llvm.load %p2 : !llvm.ptr -> i64
    %rok = arith.cmpi eq, %gr, %rate : i64
    %cok = arith.cmpi eq, %gc, %ch : i64
    %wnone = arith.cmpi eq, %want, %c0 : i64
    %wsame = arith.cmpi eq, %gf, %want : i64
    %fok = arith.ori %wnone, %wsame : i1
    %a0 = arith.andi %rok, %cok : i1
    %all = arith.andi %a0, %fok : i1
    cf.cond_br %all, ^open, ^ret(%eopnotsupp : i64)
  ^open:
    %depth = layout.load %n, @au_sink::@depth : !llvm.ptr -> i64
    %r = llvm.call @snd_play_open(%rate, %ch, %gf, %depth) : (i64, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      layout.store %gf, %n, @au_sink::@format : i64, !llvm.ptr
      layout.store %c1, %n, @au_sink::@open : i64, !llvm.ptr
    }
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @au_sink_write(%n: !llvm.ptr, %in: !llvm.ptr, %frames: i64) -> i64 {
    %einval = arith.constant -22 : i64
    %c0 = arith.constant 0 : i64
    %period = layout.load %n, @au_sink::@period : !llvm.ptr -> i64
    %over = arith.cmpi ugt, %frames, %period : i64
    cf.cond_br %over, ^ret(%einval : i64), ^conv
  ^conv:
    %ch = layout.load %n, @au_sink::@channels : !llvm.ptr -> i64
    %fmt = layout.load %n, @au_sink::@format : !llvm.ptr -> i64
    %pcm = func.call @au_sink_pcm(%n) : (!llvm.ptr) -> !llvm.ptr
    %count = arith.muli %frames, %ch : i64
    %cl = func.call @au_sink_convert(%fmt, %in, %pcm, %count) : (i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %cl, %c0 : i64
    cf.cond_br %bad, ^ret(%cl : i64), ^submit
  ^submit:
    %w = func.call @au_sink_submit(%n, %frames, %cl) : (!llvm.ptr, i64, i64) -> i64
    cf.br ^ret(%w : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @au_sink_submit(%n: !llvm.ptr, %frames: i64, %clipped: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %period = layout.load %n, @au_sink::@period : !llvm.ptr -> i64
    %over = arith.cmpi ugt, %frames, %period : i64
    cf.cond_br %over, ^ret(%einval : i64), ^count
  ^count:
    %cl0 = layout.load %n, @au_sink::@clipped : !llvm.ptr -> i64
    %cl1 = arith.addi %cl0, %clipped : i64
    layout.store %cl1, %n, @au_sink::@clipped : i64, !llvm.ptr
    %pcm = func.call @au_sink_pcm(%n) : (!llvm.ptr) -> !llvm.ptr
    %r = func.call @emit(%n, %pcm, %frames) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // Once open: frames at pcm (sink format) to the tap and the device.
  func.func private @emit(%n: !llvm.ptr, %pcm: !llvm.ptr, %frames: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %open = layout.load %n, @au_sink::@open : !llvm.ptr -> i64
    %isopen = arith.cmpi ne, %open, %c0 : i64
    cf.cond_br %isopen, ^submit, ^ret(%frames : i64)
  ^submit:
    %ch = layout.load %n, @au_sink::@channels : !llvm.ptr -> i64
    %fmt = layout.load %n, @au_sink::@format : !llvm.ptr -> i64
    func.call @tap_push(%pcm, %frames, %ch, %fmt) : (!llvm.ptr, i64, i64, i64) -> ()
    %w = llvm.call @snd_play_write(%pcm, %frames) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%w : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @au_sink_put(%n: !llvm.ptr, %src: !llvm.ptr, %frames: i64) -> i64 {
    %einval = arith.constant -22 : i64
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %period = layout.load %n, @au_sink::@period : !llvm.ptr -> i64
    %over = arith.cmpi ugt, %frames, %period : i64
    cf.cond_br %over, ^ret(%einval : i64), ^data
  ^data:
    %silent = llvm.icmp "eq" %src, %null : !llvm.ptr
    %pcm = scf.if %silent -> (!llvm.ptr) {
      %ch = layout.load %n, @au_sink::@channels : !llvm.ptr -> i64
      %fmt = layout.load %n, @au_sink::@format : !llvm.ptr -> i64
      %b = func.call @fmt_bytes(%fmt) : (i64) -> i64
      %ns = arith.muli %frames, %ch : i64
      %nb = arith.muli %ns, %b : i64
      %own = func.call @au_sink_pcm(%n) : (!llvm.ptr) -> !llvm.ptr
      %m = llvm.call @memset(%own, %z8, %nb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      scf.yield %own : !llvm.ptr
    } else {
      scf.yield %src : !llvm.ptr
    }
    %r = func.call @emit(%n, %pcm, %frames) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @au_sink_close(%n: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %open = layout.load %n, @au_sink::@open : !llvm.ptr -> i64
    %isopen = arith.cmpi ne, %open, %c0 : i64
    cf.cond_br %isopen, ^close, ^ret(%c0 : i64)
  ^close:
    layout.store %c0, %n, @au_sink::@open : i64, !llvm.ptr
    %r = llvm.call @snd_play_close() : () -> i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  //===-- output tap (@audio_tap, guest/layout/audiotap.mlir) ------------===//

  // The tap, allocated on first use (null when that fails).  Racing first
  // users agree through a compare-and-swap; the loser frees its copy.
  func.func private @tap() -> !llvm.ptr {
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %frames = arith.constant 8192 : i64
    %g = llvm.mlir.addressof @tap_obj : !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %cur = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %have = llvm.icmp "ne" %cur, %z : !llvm.ptr
    cf.cond_br %have, ^ret(%cur : !llvm.ptr), ^make
  ^make:
    %hdr = layout.size @audio_tap
    %ring = arith.muli %frames, %c2 : i64
    %nodes = arith.muli %frames, %c2 : i64
    %tree = arith.muli %nodes, %c8 : i64
    %s0 = arith.addi %hdr, %ring : i64
    %sz = arith.addi %s0, %tree : i64
    %t = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %t, %z : !llvm.ptr
    cf.cond_br %none, ^ret(%z : !llvm.ptr), ^publish
  ^publish:
    %w = layout.addr %t, @audio_tap::@wait : !llvm.ptr
    llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
    %pair = llvm.cmpxchg %g, %z, %t acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %won = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
    %old = llvm.extractvalue %pair[0] : !llvm.struct<(ptr, i1)>
    cf.cond_br %won, ^ret(%t : !llvm.ptr), ^lost(%old : !llvm.ptr)
  ^lost(%o: !llvm.ptr):
    llvm.call @free(%t) : (!llvm.ptr) -> ()
    cf.br ^ret(%o : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  // The ring (8192 i16) and the segment tree (16384 i64) after the header.
  func.func private @tap_ring(%t: !llvm.ptr) -> !llvm.ptr {
    %hdr = layout.size @audio_tap
    %p = llvm.getelementptr %t[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @tap_tree(%t: !llvm.ptr) -> !llvm.ptr {
    %frames = arith.constant 8192 : i64
    %ring = func.call @tap_ring(%t) : (!llvm.ptr) -> !llvm.ptr
    %p = llvm.getelementptr %ring[%frames] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    return %p : !llvm.ptr
  }

  func.func private @tap_size(%period: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %frames = arith.constant 8192 : i64
    %need = arith.minui %period, %frames : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = func.call @tap() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %t, %z : !llvm.ptr
    cf.cond_br %none, ^ret(%enomem : i64), ^check
  ^check:
    %cap = layout.load %t, @audio_tap::@scratch_cap atomic acquire : !llvm.ptr -> i64
    %fits = arith.cmpi uge, %cap, %need : i64
    cf.cond_br %fits, ^ret(%c0 : i64), ^grow
  ^grow:
    %bytes = arith.muli %need, %c8 : i64
    %buf = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %nb = llvm.icmp "eq" %buf, %z : !llvm.ptr
    cf.cond_br %nb, ^ret(%enomem : i64), ^swap
  ^swap:
    %lk = layout.addr %t, @audio_tap::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %now = layout.load %t, @audio_tap::@scratch_cap atomic acquire : !llvm.ptr -> i64
    %grow = arith.cmpi ult, %now, %need : i64
    %drop = scf.if %grow -> (!llvm.ptr) {
      %old = layout.load %t, @audio_tap::@scratch : !llvm.ptr -> !llvm.ptr
      layout.store %buf, %t, @audio_tap::@scratch : !llvm.ptr, !llvm.ptr
      layout.store %need, %t, @audio_tap::@scratch_cap atomic release : i64, !llvm.ptr
      scf.yield %old : !llvm.ptr
    } else {
      scf.yield %buf : !llvm.ptr
    }
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    %had = llvm.icmp "ne" %drop, %z : !llvm.ptr
    scf.if %had {
      llvm.call @free(%drop) : (!llvm.ptr) -> ()
    }
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Sample i of a period buffer in format fmt at S16 scale: S24 and S32
  // shifted down (arithmetic), FLOAT saturated to [-1, 32767/32768] and
  // truncated.
  func.func private @tap_sample(%pcm: !llvm.ptr, %i: i64, %fmt: i64 {ring0.static}) -> i64 {
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %fi = arith.index_cast %fmt : i64 to index
    %r = scf.index_switch %fi -> i64
    case 15 {
      %p = llvm.getelementptr %pcm[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v = llvm.load %p : !llvm.ptr -> i32
      %w = arith.extsi %v : i32 to i64
      %s = arith.shrsi %w, %c8 : i64
      scf.yield %s : i64
    }
    case 17 {
      %p = llvm.getelementptr %pcm[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v = llvm.load %p : !llvm.ptr -> i32
      %w = arith.extsi %v : i32 to i64
      %s = arith.shrsi %w, %c16 : i64
      scf.yield %s : i64
    }
    case 19 {
      %hi = arith.constant 0.999969482421875 : f32
      %lo = arith.constant -1.0 : f32
      %full = arith.constant 32768.0 : f32
      %p = llvm.getelementptr %pcm[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %v = llvm.load %p : !llvm.ptr -> f32
      %zero = arith.constant 0.0 : f32
      %nan = arith.cmpf uno, %v, %v : f32
      %clean = arith.select %nan, %zero, %v : f32
      %a = arith.minimumf %clean, %hi : f32
      %b = arith.maximumf %a, %lo : f32
      %m = arith.mulf %b, %full : f32
      %s = arith.fptosi %m : f32 to i64
      scf.yield %s : i64
    }
    default {
      %p = llvm.getelementptr %pcm[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %v = llvm.load %p : !llvm.ptr -> i16
      %s = arith.extsi %v : i16 to i64
      scf.yield %s : i64
    }
    return %r : i64
  }

  func.func private @tap_chunk(%pcm: !llvm.ptr, %first: i64, %n: i64, %ch: i64, %fmt: i64 {ring0.static}, %mono: !llvm.ptr, %peaks: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %f = arith.addi %first, %i : i64
      %base = arith.muli %f, %ch : i64
      %v:2 = scf.for %c = %c0 to %ch step %c1 iter_args(%sum = %c0, %peak = %c0) -> (i64, i64) : i64 {
        %si = arith.addi %base, %c : i64
        %s = func.call @tap_sample(%pcm, %si, %fmt) : (!llvm.ptr, i64, i64) -> i64
        %neg = arith.subi %c0, %s : i64
        %a = arith.maxsi %s, %neg : i64
        %pk = arith.maxsi %peak, %a : i64
        %next = arith.addi %sum, %s : i64
        scf.yield %next, %pk : i64, i64
      }
      %mean = arith.divsi %v#0, %ch : i64
      %sample = arith.trunci %mean : i64 to i16
      %dp = llvm.getelementptr %mono[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %pp = llvm.getelementptr %peaks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %sample, %dp : i16, !llvm.ptr
      llvm.store %v#1, %pp : i64, !llvm.ptr
    }
    return
  }

  func.func private @tap_push(%pcm: !llvm.ptr, %frames: i64, %ch: i64, %fmt: i64) {
    %c0 = arith.constant 0 : i64
    %cap = arith.constant 8192 : i64
    %t = func.call @tap() : () -> !llvm.ptr
    %ring = func.call @tap_ring(%t) : (!llvm.ptr) -> !llvm.ptr
    %tree = func.call @tap_tree(%t) : (!llvm.ptr) -> !llvm.ptr
    %keep = arith.minui %frames, %cap : i64
    %skip = arith.subi %frames, %keep : i64
    %fi = arith.index_cast %fmt : i64 to index
    %lk = layout.addr %t, @audio_tap::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %peaks = layout.load %t, @audio_tap::@scratch : !llvm.ptr -> !llvm.ptr
    %pos0 = layout.load %t, @audio_tap::@pos : !llvm.ptr -> i64
    %done:2 = scf.while (%off = %c0, %pos = %pos0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %off, %keep : i64
      scf.condition(%more) %off, %pos : i64, i64
    } do {
    ^bb0(%off: i64, %pos: i64):
      %left = arith.subi %keep, %off : i64
      %room = arith.subi %cap, %pos : i64
      %n = arith.minui %left, %room : i64
      %first = arith.addi %skip, %off : i64
      %mono = llvm.getelementptr %ring[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      scf.index_switch %fi
      case 15 {
        %f = arith.constant 15 : i64
        func.call @tap_chunk(%pcm, %first, %n, %ch, %f, %mono, %peaks) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
        scf.yield
      }
      case 17 {
        %f = arith.constant 17 : i64
        func.call @tap_chunk(%pcm, %first, %n, %ch, %f, %mono, %peaks) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
        scf.yield
      }
      case 19 {
        %f = arith.constant 19 : i64
        func.call @tap_chunk(%pcm, %first, %n, %ch, %f, %mono, %peaks) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
        scf.yield
      }
      default {
        %f = arith.constant 5 : i64
        func.call @tap_chunk(%pcm, %first, %n, %ch, %f, %mono, %peaks) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
        scf.yield
      }
      %ra = llvm.call @segmax_assign(%tree, %cap, %pos, %peaks, %n) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %off1 = arith.addi %off, %n : i64
      %pe = arith.addi %pos, %n : i64
      %pos1 = arith.remui %pe, %cap : i64
      scf.yield %off1, %pos1 : i64, i64
    }
    layout.store %done#1, %t, @audio_tap::@pos : i64, !llvm.ptr
    %tot = layout.load %t, @audio_tap::@total : !llvm.ptr -> i64
    %tot1 = arith.addi %tot, %frames : i64
    layout.store %tot1, %t, @audio_tap::@total atomic release : i64, !llvm.ptr
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    %w = layout.addr %t, @audio_tap::@wait : !llvm.ptr
    work.wake %w, %tot1
    return
  }
  func.func @audio_peak(%window: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cap = arith.constant 8192 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %pos_w = arith.cmpi sgt, %window, %c0 : i64
    cf.cond_br %pos_w, ^tap, ^ret(%einval : i64)
  ^tap:
    %t = func.call @tap() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %t, %z : !llvm.ptr
    cf.cond_br %none, ^ret(%enomem : i64), ^query
  ^query:
    %tree = func.call @tap_tree(%t) : (!llvm.ptr) -> !llvm.ptr
    %lk = layout.addr %t, @audio_tap::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %pos = layout.load %t, @audio_tap::@pos : !llvm.ptr -> i64
    %tot = layout.load %t, @audio_tap::@total : !llvm.ptr -> i64
    %w0 = arith.minsi %window, %cap : i64
    %w = arith.minsi %w0, %tot : i64
    %some = arith.cmpi sgt, %w, %c0 : i64
    %pk = scf.if %some -> (i64) {
      // The window is ring positions [pos - w, pos) modulo the ring: one
      // range, or the ring's tail and head.
      %wraps = arith.cmpi sgt, %w, %pos : i64
      %m = scf.if %wraps -> (i64) {
        %back = arith.subi %w, %pos : i64
        %start = arith.subi %cap, %back : i64
        %last = arith.subi %cap, %c1 : i64
        %a = llvm.call @segmax_query(%tree, %cap, %start, %last) : (!llvm.ptr, i64, i64, i64) -> i64
        %head = arith.cmpi sgt, %pos, %c0 : i64
        %b = scf.if %head -> (i64) {
          %pl = arith.subi %pos, %c1 : i64
          %q = llvm.call @segmax_query(%tree, %cap, %c0, %pl) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %q : i64
        } else {
          scf.yield %c0 : i64
        }
        %ab = arith.maxsi %a, %b : i64
        scf.yield %ab : i64
      } else {
        %start = arith.subi %pos, %w : i64
        %pl = arith.subi %pos, %c1 : i64
        %q = llvm.call @segmax_query(%tree, %cap, %start, %pl) : (!llvm.ptr, i64, i64, i64) -> i64
        scf.yield %q : i64
      }
      scf.yield %m : i64
    } else {
      scf.yield %c0 : i64
    }
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    cf.br ^ret(%pk : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @audio_tap(%out: !llvm.ptr, %n: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cap = arith.constant 8192 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %lo = arith.cmpi sge, %n, %c1 : i64
    %hi = arith.cmpi sle, %n, %cap : i64
    %ok = arith.andi %lo, %hi : i1
    cf.cond_br %ok, ^tap, ^ret(%einval : i64)
  ^tap:
    %t = func.call @tap() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %t, %z : !llvm.ptr
    cf.cond_br %none, ^ret(%enomem : i64), ^copy
  ^copy:
    %ring = func.call @tap_ring(%t) : (!llvm.ptr) -> !llvm.ptr
    %lk = layout.addr %t, @audio_tap::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %pos = layout.load %t, @audio_tap::@pos : !llvm.ptr -> i64
    %tot = layout.load %t, @audio_tap::@total : !llvm.ptr -> i64
    // Positions [pos - n, pos) modulo the ring: the tail part (before the
    // wrap) first, then the head part [0, pos).
    %wraps = arith.cmpi sgt, %n, %pos : i64
    %tailn = arith.subi %n, %pos : i64
    %tn = arith.select %wraps, %tailn, %n : i64
    %start0 = arith.subi %pos, %n : i64
    %start1 = arith.subi %cap, %tailn : i64
    %start = arith.select %wraps, %start1, %start0 : i64
    %tsrc = llvm.getelementptr %ring[%start] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %tb = arith.muli %tn, %c2 : i64
    %r1 = llvm.call @memcpy(%out, %tsrc, %tb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    scf.if %wraps {
      %dst = llvm.getelementptr %out[%tn] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %hb = arith.muli %pos, %c2 : i64
      %r2 = llvm.call @memcpy(%dst, %ring, %hb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    cf.br ^ret(%tot : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @audio_tap_wait(%seen: i64) -> i64 {
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = func.call @tap() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %t, %z : !llvm.ptr
    cf.cond_br %none, ^ret(%enomem : i64), ^wait
  ^wait:
    %w = layout.addr %t, @audio_tap::@wait : !llvm.ptr
    // Re-armed before the count is read, so a write after the read still
    // ends the wait.
    %tot = scf.while : () -> i64 {
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %cur = layout.load %t, @audio_tap::@total atomic acquire : !llvm.ptr -> i64
      %same = arith.cmpi eq, %cur, %seen : i64
      scf.condition(%same) %cur : i64
    } do {
    ^bb0(%cur: i64):
      %v = work.wait %w
      scf.yield
    }
    cf.br ^ret(%tot : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
