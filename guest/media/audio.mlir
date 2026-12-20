// Audio graph nodes (spec 18.1, 18.2).  Every node is an instance object
// created at graph build time; running a node never allocates, so a period
// callback built from them only touches preallocated memory.  The internal
// sample representation is f32 at nominal full scale +-1.0, channels
// interleaved; conversion to the negotiated device format happens once, at
// the sink (media/sink.mlir).
// A node is one heap allocation (header plus its tables and buffers) and is
// released with free().
//
// Sources
//   au_sine_new(rate_hz, freq_hz f64, amp f64) -> node|null
//   au_sine_run(node, out, frames)    amp sin(2 pi freq t), phase kept in
//       f64 and wrapped at 2 pi, so long runs do not drift; the sine of
//       the f32-rounded phase is approx.sin within 4 ulp (an f32 sample
//       needs no more; the phase rounding alone is up to 2.4e-7).
//   au_pcm_new(frames, channels, rate_hz, loop i1) -> node|null   a zeroed
//       f32 clip of frames x channels samples (au_pcm_data fills it)
//   au_pcm_data(node) -> f32 sample array      au_pcm_rate(node) -> Hz
//   au_pcm_frames(node) -> frames              au_pcm_channels(node)
//   au_pcm_from_wav(buf, len, loop) -> node|null      RIFF/WAVE through
//       wav_parse (media/codec/wav.mlir): PCM by wav_decode_s16, G.711 and
//       IMA ADPCM by the two converters below; null when the file is
//       malformed or unsupported
//   au_pcm_from_adpcm(bytes, nbytes, align, channels, rate_hz, loop)
//       -> node|null      WAVE IMA ADPCM blocks of `align` bytes, each
//       decoded by au_ima_block (media/source.mlir), whole blocks only
//   au_pcm_from_g711(bytes, n, law, channels, rate_hz, loop) -> node|null
//       interleaved G.711 as stored, decoded by au_g711_s16
//       (media/source.mlir), law 0 mu-law, 1 A-law
//   au_pcm_pos(node) -> next frame      au_pcm_seek(node, frame)  sets
//       the next frame to frame mod frames (a mode transition carrying
//       the playback position onto a replacement clip)
//   au_pcm_run(node, out, frames) -> frames taken from the clip; a looping
//       clip wraps, a one-shot clip that has ended outputs silence (the
//       underflow behaviour of spec 18.1).
//   Decoders write S16 into the clip's own sample area, which is then
//   widened to f32 in place, so no temporary buffer is needed: the upper
//   half of the samples (whose f32 slots lie past every S16 sample) as one
//   work.parallel_for, then the lower half the same way, log2 n rounds,
//   the last 4096 sequentially from the last sample down.  IMA blocks
//   decode as one work.parallel_for over blocks (each has its own
//   predictor header), G.711 as one over 64 Ki-sample chunks.
//   Measured (test_audio_pcm_par, CPUS=1 vs 4) (KVM, vCPUs pinned to host E-cores 16-19 under SCHED_RR, mean of 2 boots):
//   G.711 4 Mi samples 23.9 / 14.5 ms (1.6x); IMA 2048 x 2 KiB blocks
//   106 / 45.4 ms (2.3x).
//
// Resampler: bandlimited interpolation (J. O. Smith and P. Gossett, "A
// flexible sampling-rate conversion method", ICASSP 1984; J. O. Smith,
// "Digital Audio Resampling Home Page", CCRMA 2002) with a quality/latency
// policy after SpeexDSP resample.c (J.-M. Valin).  One windowed-sinc table
// holds np + 1 phases per input sample: phase j has the T = 2 half taps
//   h(t) = fc sinc(fc t) w(t / half),   t = j/np + half - 1 - i,
// with the Kaiser window w(x) = I0(beta sqrt(1 - x^2)) / I0(beta) (J. F.
// Kaiser, ISCAS 1974), each phase normalised to unit DC gain, and the
// cutoff fc = cut min(1, out/in) of the input Nyquist rate fixed at
// creation.  An output at input position n + f (0 <= f < 1) linearly
// interpolates the two neighbouring phases, (1 - a) P_k + a P_k+1 with
// k + a = f np, so every real ratio is served by the same table and a
// ratio change needs no new coefficients.  Positions are exact integers in
// units of 1/den input frame, den = L 2^20 (L/M = out/in reduced by their
// gcd): the creation ratio's step M/L is exact, so a stream fed n frames
// per call yields exactly the ceil-differences of n L / M outputs (147
// frames at 22050 -> 48000 give 320 every call), and a ratio set later is
// resolved to 2^-20/L of a frame.
//   Quality q (taps per side zc, phases np, cutoff, Kaiser beta; half =
//   ceil(zc / fc) rounded up to a multiple of 4; latency half input frames):
//      0: 4, 16, 0.80, 4.5     4: 16, 64, 0.90, 7      8: 40, 256, 0.94, 11
//      1: 6, 32, 0.84, 5       5: 24, 128, 0.90, 8     9: 48, 512, 0.95, 12
//      2: 8, 32, 0.87, 5.5     6: 28, 128, 0.92, 9    10: 64, 512, 0.96, 13
//      3: 12, 64, 0.89, 6.5    7: 32, 256, 0.93, 10
//   np is chosen so the linear interpolation error (pi fc / np)^2 / 8 stays
//   at or below the window's sidelobes (5: about -84 dB against Kaiser 8's
//   -80 dB).  q = -1 is the low-cost linear-interpolation mode: T = 2, one
//   phase interval, triangle kernel (y = (1 - f) x[n] + f x[n + 1]), no
//   anti-aliasing beyond it.
// Layout and SIMD: the history is interleaved, each frame padded to `lanes`
// = channels rounded up to 1, 2, 4 or 8, and every table tap is repeated
// in each lane, so one vector<8xf32> step multiplies 8 / lanes taps of all
// channels at once against both phases (two accumulators); the blend
// (1 - a, a) is applied per lane and a halving tree reduces the lanes to
// one sum per channel.  Streaming keeps T - 1 frames of history: output k
// is taken at input time k in/out - T/2.  By Higham ("Accuracy and
// Stability of Numerical Algorithms", 2nd ed., section 4.2) the rounding
// error of a mono output is at most (T/8 + 5) u S, S = sum (|(1 - a) P_k| +
// |a P_k+1|) |x| (lane chains of T/8 products, the blend, a 3-level tree;
// test_audio_resampler_rounding checks it against an f64 reference).
// Cost O(T lanes) per output frame; table (np + 1) T lanes f32.
// The table's np + 1 phases are built as one work.parallel_for (each phase
// is independent: its taps and their DC normalisation); measured
// (test_audio_setup_par, quality 10, CPUS=1 vs 4) (KVM, vCPUs pinned to host E-cores 16-19 under SCHED_RR, mean of 2 boots) 39.7 /
// 13.7 ms (2.9x).
//   au_resampler_new(in_hz, out_hz, channels, max_in, quality) -> node|null
//       channels 1..8, rates 1..2^20 Hz, quality -1..10
//   au_resampler_run(node, in, n_in, out, max_out) -> frames produced
//       |-EINVAL   appends n_in frames (at most max_in beyond what an
//       earlier max_out left unconsumed) and writes up to max_out outputs;
//       a ratio set since the last run takes effect at the start of this
//       one (the block boundary), with the position kept (phase continuous)
//   au_resampler_need(node, n_out) -> input frames the next run needs for
//       n_out outputs at the ratio it will use (pull-mode callers)
//   au_resampler_set_ratio(node, ratio f64) -> 0|-EINVAL   new out/in
//       ratio, at most 2 x the creation ratio and at least the larger of
//       half of it and the table's cutoff fc (the creation ratio's,
//       relative to the input Nyquist rate: a ratio below fc puts the new
//       output Nyquist rate below the passband, which would alias; the
//       linear mode has no cutoff); NaN is -EINVAL
//   au_resampler_backlog(node) -> history frames held (the inputs the
//       next outputs still reach)
//   au_resampler_carry(dst, src, hist) -> 0|-EINVAL   state carried at a
//       mode transition (spec 42.2): dst takes src's position, fractional
//       phase and current and pending steps, and as history the
//       au_resampler_backlog(src) frames at hist (dst's channels,
//       interleaved), so dst continues src's output sample for sample on
//       the same material in another channel layout; -EINVAL unless both
//       were made for the same rates and quality and the backlog fits dst
//   au_resampler_taps(node) -> T     au_resampler_ratio(node) -> L << 32 | M
//
// Filters (recursive ones, Butterworth and Chebyshev of order 1..8, are
// media/iir.mlir)
//   au_fir_new(taps f32*, ntaps, channels) -> node|null   FIR, O(ntaps)
//       per sample in direct form below 256 taps; from 256 taps
//       (au_conv_block, measured in media/convolve.mlir) the first B taps
//       stay direct and the rest run as zero-latency partitioned FFT
//       convolution (au_conv_*), O(B + ntaps / B) per sample, in the same
//       allocation; the output matches the direct form within the float
//       tolerance documented there.  The history of the last ntaps - 1
//       (head) frames carries across calls.
//   au_fir_run(node, in, out, frames)          out must not alias in
//       Over the flat interleaved samples, y[s] = sum_k taps[k]
//       x[s - k channels].  The first (ntaps - 1) channels outputs read
//       the history (scalar loop); the rest is a linalg.contract of the taps
//       with a (ntaps x rest) view of the input whose row k starts k frames
//       back (row stride -channels), scheduled by
//       compiler/transforms/audio.mlir: register tiles of 32 outputs, each
//       a vector<32xf32> accumulator kept in registers across the taps.
//       Every output still adds its products one at a time in increasing
//       k (vectorised across outputs, never across taps), so the direct
//       form is bitwise the sequential sum whatever the call split; a
//       partitioned tail then adds its block-wise FFT result.
//
// Gain, mixing, channels, conversion (n counts samples, not frames).
// au_mix_sum, au_stereo_s16 and au_to_s16 run 8 samples per
// step (vector<8xf32>; the last partial step uses masked transfers) with
// the scalar formula in every lane, so their results are bitwise the
// scalar ones.  They are the graph's fused stages (one pass
// each instead of a pass per node; media/mediasched.mlir).
//   au_mix_sum(dst, a, b, n, g f32)   dst = a + g b (dst may equal a or b)
//   au_stereo_s16(dst16, in, frames) -> clipped    mono f32 to interleaved
//       stereo S16 (au_upmix 2 then au_to_s16)
//   au_downmix(in, out, frames, channels)   channel mean to mono
//   au_upmix(in, out, frames, channels)     mono copied to every channel
//   au_from_s16(src, dst, n)          s / 32768
//   au_to_s16(src, dst, n) -> clipped samples   round half away from zero,
//       saturating at -32768 / 32767; NaN is 0 (not counted)
//
// The sink (format negotiation, conversion to the device format, the
// output tap) is media/sink.mlir.
module attributes {ring0.schedule = "audio"} {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @wav_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @wav_decode_s16(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @au_ima_block(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @au_g711_s16(!llvm.ptr, i64, i64, !llvm.ptr)

  //===-- helpers -------------------------------------------------------===//

  // Element i of an f32 array.
  func.func private @fa(%b: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    return %p : !llvm.ptr
  }
  func.func private @ldf(%b: !llvm.ptr, %i: i64) -> f32 {
    %p = func.call @fa(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> f32
    return %v : f32
  }
  func.func private @stf(%b: !llvm.ptr, %i: i64, %v: f32) {
    %p = func.call @fa(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %v, %p : f32, !llvm.ptr
    return
  }
  // The n f32 at b as a 1-D memref (no allocation).
  func.func private @fview(%b: !llvm.ptr, %n: i64) -> memref<?xf32> {
    %c1 = arith.constant 1 : i64
    %v = layout.view %b sizes(%n) strides(%c1) : memref<?xf32>
    return %v : memref<?xf32>
  }
  llvm.func @gcd(i64, i64) -> i64
  llvm.func @au_conv_block(i64) -> i64
  llvm.func @au_sfir_count(!llvm.ptr, i64) -> i64
  llvm.func @au_sfir_bytes(i64, i64, i64) -> i64
  llvm.func @au_sfir_init(!llvm.ptr, !llvm.ptr, i64, i64)
  llvm.func @au_sfir_run(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
  llvm.func @au_conv_bytes(i64, i64, i64) -> i64
  llvm.func @au_conv_init(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @au_conv_run(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64)

  //===-- sine oscillator (@au_sine, guest/layout/audio.mlir) -------------===//

  func.func @au_sine_new(%rate: i64, %freq: f64, %amp: f64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bad = arith.cmpi sle, %rate, %c0 : i64
    cf.cond_br %bad, ^ret(%null : !llvm.ptr), ^make
  ^make:
    %hdr = layout.size @au_sine
    %n = llvm.call @alloc_zeroed(%hdr) : (i64) -> !llvm.ptr
    %nn_z = llvm.mlir.zero : !llvm.ptr
    %nn = llvm.icmp "eq" %n, %nn_z : !llvm.ptr
    cf.cond_br %nn, ^ret(%null : !llvm.ptr), ^init
  ^init:
    %twopi = arith.constant 6.283185307179586 : f64
    %rf = arith.sitofp %rate : i64 to f64
    %w = arith.mulf %twopi, %freq : f64
    %step0 = arith.divf %w, %rf : f64
    // The step modulo 2 pi (the same samples), so the phase stays in
    // [0, 2 pi] for approx.sin's bound whatever the frequency.
    %turns = arith.divf %step0, %twopi : f64
    %whole = math.floor %turns : f64
    %wrapped = arith.mulf %whole, %twopi : f64
    %step = arith.subf %step0, %wrapped : f64
    layout.store %step, %n, @au_sine::@step : f64, !llvm.ptr
    layout.store %amp, %n, @au_sine::@amp : f64, !llvm.ptr
    cf.br ^ret(%n : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func @au_sine_run(%n: !llvm.ptr, %out: !llvm.ptr, %frames: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %twopi = arith.constant 6.283185307179586 : f64
    %ph0 = layout.load %n, @au_sine::@phase : !llvm.ptr -> f64
    %step = layout.load %n, @au_sine::@step : !llvm.ptr -> f64
    %amp64 = layout.load %n, @au_sine::@amp : !llvm.ptr -> f64
    %amp = arith.truncf %amp64 : f64 to f32
    %ph = scf.for %i = %c0 to %frames step %c1 iter_args(%p = %ph0) -> (f64) : i64 {
      %p32 = arith.truncf %p : f64 to f32
      %s = approx.sin %p32 ulp 4 bound 6.28318548 : f32
      %v32 = arith.mulf %amp, %s : f32
      func.call @stf(%out, %i, %v32) : (!llvm.ptr, i64, f32) -> ()
      %p1 = arith.addf %p, %step : f64
      %wrap = arith.cmpf oge, %p1, %twopi : f64
      %p2 = arith.subf %p1, %twopi : f64
      %pn = arith.select %wrap, %p2, %p1 : f64
      scf.yield %pn : f64
    }
    layout.store %ph, %n, @au_sine::@phase : f64, !llvm.ptr
    return
  }

  //===-- PCM clip (@au_pcm header, then f32 samples) --------------------===//

  func.func @au_pcm_new(%frames: i64, %ch: i64, %rate: i64, %loop: i1) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %noch = arith.cmpi sle, %ch, %c0 : i64
    %nof = arith.cmpi slt, %frames, %c0 : i64
    %bad = arith.ori %noch, %nof : i1
    cf.cond_br %bad, ^ret(%null : !llvm.ptr), ^make
  ^make:
    %ns = arith.muli %frames, %ch : i64
    %nb = arith.muli %ns, %c4 : i64
    %hdr = layout.size @au_pcm
    %sz = arith.addi %nb, %hdr : i64
    %n = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %nn_z = llvm.mlir.zero : !llvm.ptr
    %nn = llvm.icmp "eq" %n, %nn_z : !llvm.ptr
    cf.cond_br %nn, ^ret(%null : !llvm.ptr), ^init
  ^init:
    layout.store %frames, %n, @au_pcm::@frames : i64, !llvm.ptr
    layout.store %ch, %n, @au_pcm::@channels : i64, !llvm.ptr
    layout.store %rate, %n, @au_pcm::@rate : i64, !llvm.ptr
    %l = arith.extui %loop : i1 to i64
    layout.store %l, %n, @au_pcm::@loop : i64, !llvm.ptr
    cf.br ^ret(%n : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func @au_pcm_data(%n: !llvm.ptr) -> !llvm.ptr {
    %c64 = arith.constant 64 : i64
    %p_off = layout.size @au_pcm
    %p = llvm.getelementptr %n[%p_off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func @au_pcm_frames(%n: !llvm.ptr) -> i64 {
    %v = layout.load %n, @au_pcm::@frames : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @au_pcm_channels(%n: !llvm.ptr) -> i64 {
    %c8 = arith.constant 8 : i64
    %v = layout.load %n, @au_pcm::@channels : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @au_pcm_rate(%n: !llvm.ptr) -> i64 {
    %c16 = arith.constant 16 : i64
    %v = layout.load %n, @au_pcm::@rate : !llvm.ptr -> i64
    return %v : i64
  }

  // Widens `count` S16 samples at the start of the clip's sample area to
  // f32 in place.  Sample i's f32 slot is bytes [4 i, 4 i + 4) and S16
  // sample j is [2 j, 2 j + 2): for i >= ceil(n / 2) the slot lies past
  // every S16 sample, so the upper half widens as one work.parallel_for,
  // then the lower ceil(n / 2) samples are the same problem (log2 n
  // rounds, O(n) work, O(n / P + log n grain) span); below 4096 samples
  // the rest widens sequentially from the last sample down (sample i's
  // slot only overlaps S16 samples >= i).
  func.func private @widen_in_place(%n: !llvm.ptr, %count: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cut = arith.constant 4096 : i64
    %scale = arith.constant 3.0517578125e-05 : f32
    %d = func.call @au_pcm_data(%n) : (!llvm.ptr) -> !llvm.ptr
    %low = scf.while (%m = %count) : (i64) -> i64 {
      %big = arith.cmpi ugt, %m, %cut : i64
      scf.condition(%big) %m : i64
    } do {
    ^bb0(%m: i64):
      %m1 = arith.addi %m, %c1 : i64
      %h = arith.shrui %m1, %c1 : i64
      work.parallel_for %h to %m {
      ^bb0(%i: i64):
        %sp = llvm.getelementptr %d[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %s = llvm.load %sp : !llvm.ptr -> i16
        %sf = arith.sitofp %s : i16 to f32
        %v = arith.mulf %sf, %scale : f32
        func.call @stf(%d, %i, %v) : (!llvm.ptr, i64, f32) -> ()
        work.parallel_yield
      }
      scf.yield %h : i64
    }
    scf.for %k = %c0 to %low step %c1 : i64 {
      %i0 = arith.subi %low, %k : i64
      %i = arith.subi %i0, %c1 : i64
      %sp = llvm.getelementptr %d[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %s = llvm.load %sp : !llvm.ptr -> i16
      %sf = arith.sitofp %s : i16 to f32
      %v = arith.mulf %sf, %scale : f32
      func.call @stf(%d, %i, %v) : (!llvm.ptr, i64, f32) -> ()
    }
    return
  }

  func.func @au_pcm_from_wav(%buf: !llvm.ptr, %len: i64, %loop: i1) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c17 = arith.constant 17 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %info = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @wav_parse(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^sizes, ^ret(%null : !llvm.ptr)
  ^sizes:
    %ptag = llvm.getelementptr %info[0] : (!llvm.ptr) -> !llvm.ptr, i64
    %pch = llvm.getelementptr %info[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %prate = llvm.getelementptr %info[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %pbits = llvm.getelementptr %info[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %poff = llvm.getelementptr %info[6] : (!llvm.ptr) -> !llvm.ptr, i64
    %plen = llvm.getelementptr %info[7] : (!llvm.ptr) -> !llvm.ptr, i64
    %palign = llvm.getelementptr %info[8] : (!llvm.ptr) -> !llvm.ptr, i64
    %tag = llvm.load %ptag : !llvm.ptr -> i64
    %ch = llvm.load %pch : !llvm.ptr -> i64
    %rate = llvm.load %prate : !llvm.ptr -> i64
    %bits = llvm.load %pbits : !llvm.ptr -> i64
    %off = llvm.load %poff : !llvm.ptr -> i64
    %dlen = llvm.load %plen : !llvm.ptr -> i64
    %align = llvm.load %palign : !llvm.ptr -> i64
    %data = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    cf.switch %tag : i64, [
      default: ^pcm,
      6: ^alaw,
      7: ^mulaw,
      17: ^ima
    ]
  ^alaw:
    %na = func.call @au_pcm_from_g711(%data, %dlen, %c1, %ch, %rate, %loop) : (!llvm.ptr, i64, i64, i64, i64, i1) -> !llvm.ptr
    cf.br ^ret(%na : !llvm.ptr)
  ^mulaw:
    %nm = func.call @au_pcm_from_g711(%data, %dlen, %c0, %ch, %rate, %loop) : (!llvm.ptr, i64, i64, i64, i64, i1) -> !llvm.ptr
    cf.br ^ret(%nm : !llvm.ptr)
  ^ima:
    %ni = func.call @au_pcm_from_adpcm(%data, %dlen, %align, %ch, %rate, %loop) : (!llvm.ptr, i64, i64, i64, i64, i1) -> !llvm.ptr
    cf.br ^ret(%ni : !llvm.ptr)
  ^pcm:
    %sb = arith.divui %bits, %c8 : i64
    %fb = arith.muli %sb, %ch : i64
    %frames = arith.divui %dlen, %fb : i64
    %n = func.call @au_pcm_new(%frames, %ch, %rate, %loop) : (i64, i64, i64, i1) -> !llvm.ptr
    %nn = llvm.icmp "eq" %n, %null : !llvm.ptr
    cf.cond_br %nn, ^ret(%null : !llvm.ptr), ^decode
  ^decode:
    %d = func.call @au_pcm_data(%n) : (!llvm.ptr) -> !llvm.ptr
    %count = arith.muli %frames, %ch : i64
    %got = llvm.call @wav_decode_s16(%buf, %info, %d, %count) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    func.call @widen_in_place(%n, %got) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%n : !llvm.ptr)
  ^ret(%x: !llvm.ptr):
    return %x : !llvm.ptr
  }

  func.func @au_pcm_from_adpcm(%bytes: !llvm.ptr, %nbytes: i64, %align: i64, %ch: i64, %rate: i64, %loop: i1) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %hdrs = arith.muli %ch, %c4 : i64
    %body = arith.subi %align, %hdrs : i64
    %b2 = arith.muli %body, %c2 : i64
    %per = arith.divui %b2, %ch : i64
    %spb = arith.addi %per, %c1 : i64
    %blocks = arith.divui %nbytes, %align : i64
    %frames = arith.muli %blocks, %spb : i64
    %n = func.call @au_pcm_new(%frames, %ch, %rate, %loop) : (i64, i64, i64, i1) -> !llvm.ptr
    %nn = llvm.icmp "eq" %n, %null : !llvm.ptr
    scf.if %nn {
    } else {
      %d = func.call @au_pcm_data(%n) : (!llvm.ptr) -> !llvm.ptr
      // Each block carries its own predictor and step index: one
      // work.parallel_for over the blocks.
      work.parallel_for %c0 to %blocks {
      ^bb0(%b: i64):
        %boff = arith.muli %b, %align : i64
        %blk = llvm.getelementptr %bytes[%boff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %f0 = arith.muli %b, %spb : i64
        %s0 = arith.muli %f0, %ch : i64
        %dst = llvm.getelementptr %d[%s0] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %k = llvm.call @au_ima_block(%blk, %align, %ch, %dst) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
        work.parallel_yield
      }
      %count = arith.muli %frames, %ch : i64
      func.call @widen_in_place(%n, %count) : (!llvm.ptr, i64) -> ()
    }
    return %n : !llvm.ptr
  }

  func.func @au_pcm_from_g711(%bytes: !llvm.ptr, %nbytes: i64, %law: i64, %ch: i64, %rate: i64, %loop: i1) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %known = arith.cmpi ule, %law, %c1 : i64
    %chok = arith.cmpi ugt, %ch, %c0 : i64
    %ok = arith.andi %known, %chok : i1
    cf.cond_br %ok, ^make, ^ret(%null : !llvm.ptr)
  ^make:
    %frames = arith.divui %nbytes, %ch : i64
    %count = arith.muli %frames, %ch : i64
    %n = func.call @au_pcm_new(%frames, %ch, %rate, %loop) : (i64, i64, i64, i1) -> !llvm.ptr
    %nn = llvm.icmp "eq" %n, %null : !llvm.ptr
    cf.cond_br %nn, ^ret(%null : !llvm.ptr), ^decode
  ^decode:
    %d = func.call @au_pcm_data(%n) : (!llvm.ptr) -> !llvm.ptr
    // Samples are independent: chunks of 64 Ki run as one
    // work.parallel_for.
    %chunk = arith.constant 65536 : i64
    %cm = arith.constant 65535 : i64
    %cnt1 = arith.addi %count, %cm : i64
    %nch = arith.divui %cnt1, %chunk : i64
    work.parallel_for %c0 to %nch {
    ^bb0(%q: i64):
      %lo = arith.muli %q, %chunk : i64
      %hi0 = arith.addi %lo, %chunk : i64
      %hi = arith.minui %hi0, %count : i64
      %len = arith.subi %hi, %lo : i64
      %src = llvm.getelementptr %bytes[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dst = llvm.getelementptr %d[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      llvm.call @au_g711_s16(%src, %len, %law, %dst) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
      work.parallel_yield
    }
    func.call @widen_in_place(%n, %count) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%n : !llvm.ptr)
  ^ret(%x: !llvm.ptr):
    return %x : !llvm.ptr
  }

  func.func @au_pcm_pos(%n: !llvm.ptr) -> i64 {
    %p = layout.load %n, @au_pcm::@pos : !llvm.ptr -> i64
    return %p : i64
  }

  func.func @au_pcm_seek(%n: !llvm.ptr, %pos: i64) {
    %c0 = arith.constant 0 : i64
    %total = layout.load %n, @au_pcm::@frames : !llvm.ptr -> i64
    %some = arith.cmpi sgt, %total, %c0 : i64
    scf.if %some {
      %r = arith.remsi %pos, %total : i64
      %neg = arith.cmpi slt, %r, %c0 : i64
      %r1 = arith.addi %r, %total : i64
      %p = arith.select %neg, %r1, %r : i64
      layout.store %p, %n, @au_pcm::@pos : i64, !llvm.ptr
    }
    return
  }

  func.func @au_pcm_run(%n: !llvm.ptr, %out: !llvm.ptr, %frames: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %z8 = arith.constant 0 : i8
    %total = layout.load %n, @au_pcm::@frames : !llvm.ptr -> i64
    %ch = layout.load %n, @au_pcm::@channels : !llvm.ptr -> i64
    %loopv = layout.load %n, @au_pcm::@loop : !llvm.ptr -> i64
    %loop = arith.cmpi ne, %loopv, %c0 : i64
    %fb = arith.muli %ch, %c4 : i64
    %d = func.call @au_pcm_data(%n) : (!llvm.ptr) -> !llvm.ptr
    %pos0 = layout.load %n, @au_pcm::@pos : !llvm.ptr -> i64
    // Copy runs of the clip; stop when the request is met or the clip is
    // exhausted without looping.
    %done:2 = scf.while (%w = %c0, %pos = %pos0) : (i64, i64) -> (i64, i64) {
      %want = arith.cmpi ult, %w, %frames : i64
      %avail = arith.cmpi ult, %pos, %total : i64
      %cont = arith.andi %want, %avail : i1
      scf.condition(%cont) %w, %pos : i64, i64
    } do {
    ^bb0(%w1: i64, %p1: i64):
      %left = arith.subi %frames, %w1 : i64
      %rest = arith.subi %total, %p1 : i64
      %run = arith.minui %left, %rest : i64
      %dst0 = arith.muli %w1, %fb : i64
      %src0 = arith.muli %p1, %fb : i64
      %dst = llvm.getelementptr %out[%dst0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %src = llvm.getelementptr %d[%src0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %bytes = arith.muli %run, %fb : i64
      %cp = llvm.call @memcpy(%dst, %src, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %w2 = arith.addi %w1, %run : i64
      %p2 = arith.addi %p1, %run : i64
      %end = arith.cmpi eq, %p2, %total : i64
      %wrap = arith.andi %end, %loop : i1
      %p3 = arith.select %wrap, %c0, %p2 : i64
      scf.yield %w2, %p3 : i64, i64
    }
    layout.store %done#1, %n, @au_pcm::@pos : i64, !llvm.ptr
    %short = arith.cmpi ult, %done#0, %frames : i64
    scf.if %short {
      %off = arith.muli %done#0, %fb : i64
      %p = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %miss = arith.subi %frames, %done#0 : i64
      %mb = arith.muli %miss, %fb : i64
      %ms = llvm.call @memset(%p, %z8, %mb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    }
    return %done#0 : i64
  }

  //===-- resampler (@au_resampler header, the phase table, then the
  //     interleaved history of cap frames x lanes) ----------------------===//

  // Quality levels 0..10: zero crossings per side, table phases per input
  // sample, cutoff (fraction of the lower Nyquist rate), Kaiser beta.
  llvm.mlir.global internal constant @rs_zc(dense<[4, 6, 8, 12, 16, 24, 28, 32, 40, 48, 64]> : tensor<11xi64>) {alignment = 8 : i64} : !llvm.array<11 x i64>
  llvm.mlir.global internal constant @rs_np(dense<[16, 32, 32, 64, 64, 128, 128, 256, 256, 512, 512]> : tensor<11xi64>) {alignment = 8 : i64} : !llvm.array<11 x i64>
  llvm.mlir.global internal constant @rs_cut(dense<[0.80, 0.84, 0.87, 0.89, 0.90, 0.90, 0.92, 0.93, 0.94, 0.95, 0.96]> : tensor<11xf64>) {alignment = 8 : i64} : !llvm.array<11 x f64>
  llvm.mlir.global internal constant @rs_beta(dense<[4.5, 5.0, 5.5, 6.5, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0]> : tensor<11xf64>) {alignment = 8 : i64} : !llvm.array<11 x f64>

  // Modified Bessel function of the first kind, order 0 (power series).
  func.func private @bessel_i0(%x: f64) -> f64 {
    %c1 = arith.constant 1 : i64
    %c40 = arith.constant 40 : i64
    %one = arith.constant 1.0 : f64
    %half = arith.constant 0.5 : f64
    %hx = arith.mulf %x, %half : f64
    %r:2 = scf.for %k = %c1 to %c40 step %c1 iter_args(%sum = %one, %term = %one) -> (f64, f64) : i64 {
      %kf = arith.sitofp %k : i64 to f64
      %q = arith.divf %hx, %kf : f64
      %t1 = arith.mulf %term, %q : f64
      %t2 = arith.mulf %t1, %t1 : f64
      %s1 = arith.addf %sum, %t2 : f64
      scf.yield %s1, %t1 : f64, f64
    }
    return %r#0 : f64
  }

  // Kernel value at distance t (input samples): the windowed sinc
  // fc sinc(fc t) I0(beta sqrt(1 - (t/half)^2)) / I0(beta), or for the
  // linear mode (beta = 0) the triangle max(0, 1 - |t|).
  func.func private @rs_kernel(%t: f64, %fc: f64, %halff: f64, %beta: f64, %i0b: f64) -> f64 {
    %zero = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %pi = arith.constant 3.141592653589793 : f64
    %lin = arith.cmpf oeq, %beta, %zero : f64
    %r = scf.if %lin -> (f64) {
      %at = math.absf %t : f64
      %d = arith.subf %one, %at : f64
      %v = arith.maximumf %d, %zero : f64
      scf.yield %v : f64
    } else {
      %x = arith.mulf %fc, %t : f64
      %px = arith.mulf %pi, %x : f64
      %sn = math.sin %px : f64
      %q = arith.divf %sn, %px : f64
      %at0 = arith.cmpf oeq, %px, %zero : f64
      %sinc = arith.select %at0, %one, %q : f64
      %u = arith.divf %t, %halff : f64
      %u2 = arith.mulf %u, %u : f64
      %w2 = arith.subf %one, %u2 : f64
      %w2c = arith.maximumf %w2, %zero : f64
      %ws = math.sqrt %w2c : f64
      %wa = arith.mulf %beta, %ws : f64
      %wi = func.call @bessel_i0(%wa) : (f64) -> f64
      %w = arith.divf %wi, %i0b : f64
      %h0 = arith.mulf %fc, %sinc : f64
      %h = arith.mulf %h0, %w : f64
      scf.yield %h : f64
    }
    return %r : f64
  }

  func.func @au_resampler_new(%in_hz: i64, %out_hz: i64, %ch: i64, %max_in: i64, %quality: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %cm1 = arith.constant -1 : i64
    %maxrate = arith.constant 1048576 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %b0 = arith.cmpi sle, %in_hz, %c0 : i64
    %b1 = arith.cmpi sle, %out_hz, %c0 : i64
    %b2 = arith.cmpi sle, %ch, %c0 : i64
    %b3 = arith.cmpi sle, %max_in, %c0 : i64
    %b4 = arith.cmpi sgt, %ch, %c8 : i64
    %b5 = arith.cmpi slt, %quality, %cm1 : i64
    %b6 = arith.cmpi sgt, %quality, %c10 : i64
    %b7 = arith.cmpi sgt, %in_hz, %maxrate : i64
    %b8 = arith.cmpi sgt, %out_hz, %maxrate : i64
    %b01 = arith.ori %b0, %b1 : i1
    %b23 = arith.ori %b2, %b3 : i1
    %b45 = arith.ori %b4, %b5 : i1
    %b67 = arith.ori %b6, %b7 : i1
    %b0123 = arith.ori %b01, %b23 : i1
    %b4567 = arith.ori %b45, %b67 : i1
    %b07 = arith.ori %b0123, %b4567 : i1
    %bad = arith.ori %b07, %b8 : i1
    cf.cond_br %bad, ^ret(%null : !llvm.ptr), ^size
  ^size:
    %g = llvm.call @gcd(%in_hz, %out_hz) : (i64, i64) -> i64
    %l = arith.divui %out_hz, %g : i64
    %m = arith.divui %in_hz, %g : i64
    // Lanes per history frame: channels rounded up to 1, 2, 4 or 8.
    %lm1 = arith.subi %ch, %c1 : i64
    %lz = math.ctlz %lm1 : i64
    %c64 = arith.constant 64 : i64
    %lg = arith.subi %c64, %lz : i64
    %lanes = arith.shli %c1, %lg : i64
    %lf = arith.sitofp %l : i64 to f64
    %mf = arith.sitofp %m : i64 to f64
    %one = arith.constant 1.0 : f64
    %zero = arith.constant 0.0 : f64
    %ratio = arith.divf %lf, %mf : f64
    %sigma = arith.minimumf %ratio, %one : f64
    %linear = arith.cmpi eq, %quality, %cm1 : i64
    %qi = arith.maxsi %quality, %c0 : i64
    %zcg = llvm.mlir.addressof @rs_zc : !llvm.ptr
    %npg = llvm.mlir.addressof @rs_np : !llvm.ptr
    %cutg = llvm.mlir.addressof @rs_cut : !llvm.ptr
    %betag = llvm.mlir.addressof @rs_beta : !llvm.ptr
    %zcp = llvm.getelementptr %zcg[%qi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %npp = llvm.getelementptr %npg[%qi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %cutp = llvm.getelementptr %cutg[%qi] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %betap = llvm.getelementptr %betag[%qi] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %zc = llvm.load %zcp : !llvm.ptr -> i64
    %np0 = llvm.load %npp : !llvm.ptr -> i64
    %cut = llvm.load %cutp : !llvm.ptr -> f64
    %beta0 = llvm.load %betap : !llvm.ptr -> f64
    %fc = arith.mulf %cut, %sigma : f64
    // half = ceil(zc / fc) rounded up to a multiple of 4, so T = 2 half is
    // a whole number of 8-lane vectors; the linear mode has T = 2, one
    // phase interval and a triangle kernel.
    %zcf = arith.sitofp %zc : i64 to f64
    %hx = arith.divf %zcf, %fc : f64
    %hxc = math.ceil %hx : f64
    %h0 = arith.fptosi %hxc : f64 to i64
    %h3 = arith.addi %h0, %c3 : i64
    %m4 = arith.constant -4 : i64
    %hs = arith.andi %h3, %m4 : i64
    %half = arith.select %linear, %c1, %hs : i64
    %np = arith.select %linear, %c1, %np0 : i64
    %beta = arith.select %linear, %zero, %beta0 : f64
    %taps = arith.muli %half, %c2 : i64
    %flat = arith.muli %taps, %lanes : i64
    %np1 = arith.addi %np, %c1 : i64
    %ncoef = arith.muli %np1, %flat : i64
    %cbytes = arith.muli %ncoef, %c4 : i64
    %cap = arith.addi %taps, %max_in : i64
    %hl = arith.muli %cap, %lanes : i64
    %hbytes = arith.muli %hl, %c4 : i64
    %hdr = layout.size @au_resampler
    %s0 = arith.addi %hdr, %cbytes : i64
    %sz = arith.addi %s0, %hbytes : i64
    %r = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %nr = llvm.icmp "eq" %r, %null : !llvm.ptr
    cf.cond_br %nr, ^ret(%null : !llvm.ptr), ^init
  ^init:
    // Position arithmetic in units of 1/den input sample, den = L 2^20:
    // the creation ratio's step M/L is exact.
    %den = arith.shli %l, %c20 : i64
    %si = arith.divui %m, %l : i64
    %mr = arith.remui %m, %l : i64
    %sf = arith.shli %mr, %c20 : i64
    %npf = arith.sitofp %np : i64 to f64
    %denf = arith.sitofp %den : i64 to f64
    %pscale = arith.divf %npf, %denf : f64
    layout.store %l, %r, @au_resampler::@l : i64, !llvm.ptr
    layout.store %m, %r, @au_resampler::@m : i64, !llvm.ptr
    layout.store %taps, %r, @au_resampler::@taps : i64, !llvm.ptr
    layout.store %half, %r, @au_resampler::@half : i64, !llvm.ptr
    layout.store %ch, %r, @au_resampler::@channels : i64, !llvm.ptr
    layout.store %lanes, %r, @au_resampler::@lanes : i64, !llvm.ptr
    layout.store %max_in, %r, @au_resampler::@max_in : i64, !llvm.ptr
    layout.store %cap, %r, @au_resampler::@cap : i64, !llvm.ptr
    layout.store %np, %r, @au_resampler::@np : i64, !llvm.ptr
    layout.store %quality, %r, @au_resampler::@quality : i64, !llvm.ptr
    layout.store %den, %r, @au_resampler::@den : i64, !llvm.ptr
    layout.store %si, %r, @au_resampler::@step_i : i64, !llvm.ptr
    layout.store %sf, %r, @au_resampler::@step_f : i64, !llvm.ptr
    layout.store %si, %r, @au_resampler::@next_i : i64, !llvm.ptr
    layout.store %sf, %r, @au_resampler::@next_f : i64, !llvm.ptr
    %hm1 = arith.subi %half, %c1 : i64
    layout.store %hm1, %r, @au_resampler::@n : i64, !llvm.ptr
    %tm1 = arith.subi %taps, %c1 : i64
    layout.store %tm1, %r, @au_resampler::@fill : i64, !llvm.ptr
    layout.store %pscale, %r, @au_resampler::@pscale : f64, !llvm.ptr
    layout.store %ratio, %r, @au_resampler::@ratio0 : f64, !llvm.ptr
    %cutoff = arith.select %linear, %zero, %fc : f64
    layout.store %cutoff, %r, @au_resampler::@cutoff : f64, !llvm.ptr
    %coef = llvm.getelementptr %r[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %i0b = func.call @bessel_i0(%beta) : (f64) -> f64
    %halff = arith.sitofp %half : i64 to f64
    %hm1f = arith.sitofp %hm1 : i64 to f64
    // Phase j (0..np) holds tap i at distance t = j/np + half - 1 - i,
    // normalised to unit DC gain, each tap repeated in every lane.  Phases
    // are independent: one work.parallel_for over them.
    work.parallel_for %c0 to %np1 {
    ^bb0(%j: i64):
      %jf = arith.sitofp %j : i64 to f64
      %fr = arith.divf %jf, %npf : f64
      %base = arith.muli %j, %flat : i64
      %sum = scf.for %i = %c0 to %taps step %c1 iter_args(%acc = %zero) -> (f64) : i64 {
        %if = arith.sitofp %i : i64 to f64
        %t0 = arith.addf %fr, %hm1f : f64
        %t = arith.subf %t0, %if : f64
        %h = func.call @rs_kernel(%t, %fc, %halff, %beta, %i0b) : (f64, f64, f64, f64, f64) -> f64
        %acc1 = arith.addf %acc, %h : f64
        scf.yield %acc1 : f64
      }
      %inv = arith.divf %one, %sum : f64
      scf.for %i = %c0 to %taps step %c1 : i64 {
        %if = arith.sitofp %i : i64 to f64
        %t0 = arith.addf %fr, %hm1f : f64
        %t = arith.subf %t0, %if : f64
        %h = func.call @rs_kernel(%t, %fc, %halff, %beta, %i0b) : (f64, f64, f64, f64, f64) -> f64
        %hn = arith.mulf %h, %inv : f64
        %h32 = arith.truncf %hn : f64 to f32
        %il = arith.muli %i, %lanes : i64
        %k0 = arith.addi %base, %il : i64
        scf.for %c = %c0 to %lanes step %c1 : i64 {
          %k = arith.addi %k0, %c : i64
          func.call @stf(%coef, %k, %h32) : (!llvm.ptr, i64, f32) -> ()
        }
      }
      work.parallel_yield
    }
    cf.br ^ret(%r : !llvm.ptr)
  ^ret(%x: !llvm.ptr):
    return %x : !llvm.ptr
  }

  func.func @au_resampler_backlog(%r: !llvm.ptr) -> i64 {
    %v = layout.load %r, @au_resampler::@fill : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @au_resampler_carry(%d: !llvm.ptr, %s: !llvm.ptr, %hist: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %zero = arith.constant 0.0 : f32
    %dl = layout.load %d, @au_resampler::@l : !llvm.ptr -> i64
    %sl = layout.load %s, @au_resampler::@l : !llvm.ptr -> i64
    %dm = layout.load %d, @au_resampler::@m : !llvm.ptr -> i64
    %sm = layout.load %s, @au_resampler::@m : !llvm.ptr -> i64
    %dq = layout.load %d, @au_resampler::@quality : !llvm.ptr -> i64
    %sq = layout.load %s, @au_resampler::@quality : !llvm.ptr -> i64
    %fill = layout.load %s, @au_resampler::@fill : !llvm.ptr -> i64
    %cap = layout.load %d, @au_resampler::@cap : !llvm.ptr -> i64
    %e0 = arith.cmpi eq, %dl, %sl : i64
    %e1 = arith.cmpi eq, %dm, %sm : i64
    %e2 = arith.cmpi eq, %dq, %sq : i64
    %e3 = arith.cmpi sle, %fill, %cap : i64
    %a0 = arith.andi %e0, %e1 : i1
    %a1 = arith.andi %e2, %e3 : i1
    %ok = arith.andi %a0, %a1 : i1
    cf.cond_br %ok, ^copy, ^ret(%einval : i64)
  ^copy:
    %n = layout.load %s, @au_resampler::@n : !llvm.ptr -> i64
    %frac = layout.load %s, @au_resampler::@frac : !llvm.ptr -> i64
    %si = layout.load %s, @au_resampler::@step_i : !llvm.ptr -> i64
    %sf = layout.load %s, @au_resampler::@step_f : !llvm.ptr -> i64
    %ni = layout.load %s, @au_resampler::@next_i : !llvm.ptr -> i64
    %nf = layout.load %s, @au_resampler::@next_f : !llvm.ptr -> i64
    layout.store %n, %d, @au_resampler::@n : i64, !llvm.ptr
    layout.store %frac, %d, @au_resampler::@frac : i64, !llvm.ptr
    layout.store %si, %d, @au_resampler::@step_i : i64, !llvm.ptr
    layout.store %sf, %d, @au_resampler::@step_f : i64, !llvm.ptr
    layout.store %ni, %d, @au_resampler::@next_i : i64, !llvm.ptr
    layout.store %nf, %d, @au_resampler::@next_f : i64, !llvm.ptr
    layout.store %fill, %d, @au_resampler::@fill : i64, !llvm.ptr
    // History: fill frames, each padded to the lanes.
    %taps = layout.load %d, @au_resampler::@taps : !llvm.ptr -> i64
    %lanes = layout.load %d, @au_resampler::@lanes : !llvm.ptr -> i64
    %ch = layout.load %d, @au_resampler::@channels : !llvm.ptr -> i64
    %np = layout.load %d, @au_resampler::@np : !llvm.ptr -> i64
    %hdr = layout.size @au_resampler
    %coef = llvm.getelementptr %d[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %flat = arith.muli %taps, %lanes : i64
    %np1 = arith.addi %np, %c1 : i64
    %ncoef = arith.muli %np1, %flat : i64
    %h = func.call @fa(%coef, %ncoef) : (!llvm.ptr, i64) -> !llvm.ptr
    scf.for %j = %c0 to %fill step %c1 : i64 {
      %sb = arith.muli %j, %ch : i64
      %db = arith.muli %j, %lanes : i64
      scf.for %c = %c0 to %lanes step %c1 : i64 {
        %real = arith.cmpi slt, %c, %ch : i64
        %v = scf.if %real -> (f32) {
          %si2 = arith.addi %sb, %c : i64
          %x = func.call @ldf(%hist, %si2) : (!llvm.ptr, i64) -> f32
          scf.yield %x : f32
        } else {
          scf.yield %zero : f32
        }
        %di = arith.addi %db, %c : i64
        func.call @stf(%h, %di, %v) : (!llvm.ptr, i64, f32) -> ()
      }
    }
    cf.br ^ret(%c0 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @au_resampler_taps(%r: !llvm.ptr) -> i64 {
    %v = layout.load %r, @au_resampler::@taps : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @au_resampler_ratio(%r: !llvm.ptr) -> i64 {
    %c32 = arith.constant 32 : i64
    %l = layout.load %r, @au_resampler::@l : !llvm.ptr -> i64
    %m = layout.load %r, @au_resampler::@m : !llvm.ptr -> i64
    %ls = arith.shli %l, %c32 : i64
    %v = arith.ori %ls, %m : i64
    return %v : i64
  }

  // New output/input ratio, used from the next au_resampler_run on: the
  // step becomes round(den / ratio) / den input samples per output (2^-20
  // L resolution); the position (n, frac) carries over, so the phase is
  // continuous, and the same table serves every ratio.
  func.func @au_resampler_set_ratio(%r: !llvm.ptr, %ratio: f64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %two = arith.constant 2.0 : f64
    %halfc = arith.constant 0.5 : f64
    %r0 = layout.load %r, @au_resampler::@ratio0 : !llvm.ptr -> f64
    %fc = layout.load %r, @au_resampler::@cutoff : !llvm.ptr -> f64
    %lo0 = arith.mulf %r0, %halfc : f64
    %lo = arith.maximumf %lo0, %fc : f64
    %hi = arith.mulf %r0, %two : f64
    // Ordered comparisons also reject NaN.
    %okl = arith.cmpf oge, %ratio, %lo : f64
    %okh = arith.cmpf ole, %ratio, %hi : f64
    %ok = arith.andi %okl, %okh : i1
    cf.cond_br %ok, ^set, ^ret(%einval : i64)
  ^set:
    %den = layout.load %r, @au_resampler::@den : !llvm.ptr -> i64
    %denf = arith.sitofp %den : i64 to f64
    %q = arith.divf %denf, %ratio : f64
    %qr = arith.addf %q, %halfc : f64
    %step = arith.fptosi %qr : f64 to i64
    %si = arith.divui %step, %den : i64
    %sf = arith.remui %step, %den : i64
    layout.store %si, %r, @au_resampler::@next_i : i64, !llvm.ptr
    layout.store %sf, %r, @au_resampler::@next_f : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // Input frames the next au_resampler_run needs to make n_out outputs
  // ready (at the ratio it will use).  O(1).
  func.func @au_resampler_need(%r: !llvm.ptr, %n_out: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %none = arith.cmpi sle, %n_out, %c0 : i64
    cf.cond_br %none, ^ret(%c0 : i64), ^calc
  ^calc:
    %si = layout.load %r, @au_resampler::@next_i : !llvm.ptr -> i64
    %sf = layout.load %r, @au_resampler::@next_f : !llvm.ptr -> i64
    %den = layout.load %r, @au_resampler::@den : !llvm.ptr -> i64
    %n = layout.load %r, @au_resampler::@n : !llvm.ptr -> i64
    %frac = layout.load %r, @au_resampler::@frac : !llvm.ptr -> i64
    %fill = layout.load %r, @au_resampler::@fill : !llvm.ptr -> i64
    %half = layout.load %r, @au_resampler::@half : !llvm.ptr -> i64
    // Position of output n_out - 1: n + k si + (frac + k sf) div den.
    %k = arith.subi %n_out, %c1 : i64
    %ki = arith.muli %k, %si : i64
    %kf = arith.muli %k, %sf : i64
    %f = arith.addi %frac, %kf : i64
    %carry = arith.divui %f, %den : i64
    %p0 = arith.addi %n, %ki : i64
    %p = arith.addi %p0, %carry : i64
    %last = arith.addi %p, %half : i64
    %want0 = arith.addi %last, %c1 : i64
    %want = arith.subi %want0, %fill : i64
    %w = arith.maxsi %want, %c0 : i64
    cf.br ^ret(%w : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // One output frame from history x (window of `flat` floats): lane sums of
  // (1 - a) P0 x + a P1 x, eight floats per step (masked tail).
  func.func private @rs_dot(%p0: memref<?xf32>, %o0: index, %p1: memref<?xf32>, %o1: index, %x: memref<?xf32>, %ox: index, %flat: index, %a: f32) -> vector<8xf32> {
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %pad = arith.constant 0.0 : f32
    %one = arith.constant 1.0 : f32
    %z = arith.constant dense<0.0> : vector<8xf32>
    %m8 = arith.constant -8 : index
    %full = arith.andi %flat, %m8 : index
    %partial = arith.cmpi ult, %full, %flat : index
    %acc:2 = scf.for %i = %c0 to %full step %c8 iter_args(%s0 = %z, %s1 = %z) -> (vector<8xf32>, vector<8xf32>) {
      %i0 = arith.addi %o0, %i : index
      %i1 = arith.addi %o1, %i : index
      %ix = arith.addi %ox, %i : index
      %h0 = vector.load %p0[%i0] : memref<?xf32>, vector<8xf32>
      %h1 = vector.load %p1[%i1] : memref<?xf32>, vector<8xf32>
      %xv = vector.load %x[%ix] : memref<?xf32>, vector<8xf32>
      %q0 = arith.mulf %h0, %xv : vector<8xf32>
      %q1 = arith.mulf %h1, %xv : vector<8xf32>
      %t0 = arith.addf %s0, %q0 : vector<8xf32>
      %t1 = arith.addf %s1, %q1 : vector<8xf32>
      scf.yield %t0, %t1 : vector<8xf32>, vector<8xf32>
    }
    %tail:2 = scf.if %partial -> (vector<8xf32>, vector<8xf32>) {
      %left = arith.subi %flat, %full : index
      %mask = vector.create_mask %left : vector<8xi1>
      %i0 = arith.addi %o0, %full : index
      %i1 = arith.addi %o1, %full : index
      %ix = arith.addi %ox, %full : index
      %h0 = vector.maskedload %p0[%i0], %mask, %z : memref<?xf32>, vector<8xi1>, vector<8xf32> into vector<8xf32>
      %h1 = vector.maskedload %p1[%i1], %mask, %z : memref<?xf32>, vector<8xi1>, vector<8xf32> into vector<8xf32>
      %xv = vector.maskedload %x[%ix], %mask, %z : memref<?xf32>, vector<8xi1>, vector<8xf32> into vector<8xf32>
      %q0 = arith.mulf %h0, %xv : vector<8xf32>
      %q1 = arith.mulf %h1, %xv : vector<8xf32>
      %t0 = arith.addf %acc#0, %q0 : vector<8xf32>
      %t1 = arith.addf %acc#1, %q1 : vector<8xf32>
      scf.yield %t0, %t1 : vector<8xf32>, vector<8xf32>
    } else {
      scf.yield %acc#0, %acc#1 : vector<8xf32>, vector<8xf32>
    }
    %b = arith.subf %one, %a : f32
    %av = vector.broadcast %a : f32 to vector<8xf32>
    %bv = vector.broadcast %b : f32 to vector<8xf32>
    %w0 = arith.mulf %tail#0, %bv : vector<8xf32>
    %w1 = arith.mulf %tail#1, %av : vector<8xf32>
    %s = arith.addf %w0, %w1 : vector<8xf32>
    return %s : vector<8xf32>
  }

  // Stores channel c < ch of the lane sums v (lane l belongs to channel
  // l mod lanes) at out[c]: halving tree (0-3 + 4-7), (0-1 + 2-3), 0 + 1
  // down to `lanes` values.
  func.func private @rs_put(%v: vector<8xf32>, %lanes: i64, %ch: i64, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %lo4 = vector.extract_strided_slice %v {offsets = [0], sizes = [4], strides = [1]} : vector<8xf32> to vector<4xf32>
    %hi4 = vector.extract_strided_slice %v {offsets = [4], sizes = [4], strides = [1]} : vector<8xf32> to vector<4xf32>
    %s4 = arith.addf %lo4, %hi4 : vector<4xf32>
    %lo2 = vector.extract_strided_slice %s4 {offsets = [0], sizes = [2], strides = [1]} : vector<4xf32> to vector<2xf32>
    %hi2 = vector.extract_strided_slice %s4 {offsets = [2], sizes = [2], strides = [1]} : vector<4xf32> to vector<2xf32>
    %s2 = arith.addf %lo2, %hi2 : vector<2xf32>
    %e0 = vector.extract %s2[0] : f32 from vector<2xf32>
    %e1 = vector.extract %s2[1] : f32 from vector<2xf32>
    %s1 = arith.addf %e0, %e1 : f32
    %li = arith.index_cast %lanes : i64 to index
    scf.index_switch %li
    case 1 {
      func.call @stf(%out, %c0, %s1) : (!llvm.ptr, i64, f32) -> ()
      scf.yield
    }
    case 2 {
      func.call @stf(%out, %c0, %e0) : (!llvm.ptr, i64, f32) -> ()
      func.call @stf(%out, %c1, %e1) : (!llvm.ptr, i64, f32) -> ()
      scf.yield
    }
    case 4 {
      scf.for %c = %c0 to %ch step %c1 : i64 {
        %ci = arith.index_cast %c : i64 to index
        %e = vector.extract %s4[%ci] : f32 from vector<4xf32>
        func.call @stf(%out, %c, %e) : (!llvm.ptr, i64, f32) -> ()
      }
      scf.yield
    }
    default {
      scf.for %c = %c0 to %ch step %c1 : i64 {
        %ci = arith.index_cast %c : i64 to index
        %e = vector.extract %v[%ci] : f32 from vector<8xf32>
        func.call @stf(%out, %c, %e) : (!llvm.ptr, i64, f32) -> ()
      }
      scf.yield
    }
    return
  }

  func.func @au_resampler_run(%r: !llvm.ptr, %in: !llvm.ptr, %nin: i64, %out: !llvm.ptr, %max_out: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %einval = arith.constant -22 : i64
    %zero = arith.constant 0.0 : f32
    %cap = layout.load %r, @au_resampler::@cap : !llvm.ptr -> i64
    %fill0 = layout.load %r, @au_resampler::@fill : !llvm.ptr -> i64
    %end = arith.addi %fill0, %nin : i64
    %over = arith.cmpi sgt, %end, %cap : i64
    %neg = arith.cmpi slt, %nin, %c0 : i64
    %bad = arith.ori %over, %neg : i1
    cf.cond_br %bad, ^ret(%einval : i64), ^run
  ^run:
    // Block boundary: the ratio set since the last run takes effect.
    %si = layout.load %r, @au_resampler::@next_i : !llvm.ptr -> i64
    %sf = layout.load %r, @au_resampler::@next_f : !llvm.ptr -> i64
    layout.store %si, %r, @au_resampler::@step_i : i64, !llvm.ptr
    layout.store %sf, %r, @au_resampler::@step_f : i64, !llvm.ptr
    %taps = layout.load %r, @au_resampler::@taps : !llvm.ptr -> i64
    %half = layout.load %r, @au_resampler::@half : !llvm.ptr -> i64
    %ch = layout.load %r, @au_resampler::@channels : !llvm.ptr -> i64
    %lanes = layout.load %r, @au_resampler::@lanes : !llvm.ptr -> i64
    %np = layout.load %r, @au_resampler::@np : !llvm.ptr -> i64
    %den = layout.load %r, @au_resampler::@den : !llvm.ptr -> i64
    %pscale = layout.load %r, @au_resampler::@pscale : !llvm.ptr -> f64
    %n0 = layout.load %r, @au_resampler::@n : !llvm.ptr -> i64
    %frac0 = layout.load %r, @au_resampler::@frac : !llvm.ptr -> i64
    %hdr = layout.size @au_resampler
    %coef = llvm.getelementptr %r[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %flat = arith.muli %taps, %lanes : i64
    %np1 = arith.addi %np, %c1 : i64
    %ncoef = arith.muli %np1, %flat : i64
    %hist = func.call @fa(%coef, %ncoef) : (!llvm.ptr, i64) -> !llvm.ptr
    %hfl = arith.muli %cap, %lanes : i64
    %pv = func.call @fview(%coef, %ncoef) : (!llvm.ptr, i64) -> memref<?xf32>
    %xv = func.call @fview(%hist, %hfl) : (!llvm.ptr, i64) -> memref<?xf32>
    // Append the new frames: copied as they are when lanes = channels,
    // else each frame padded with zero lanes.
    %dsto = arith.muli %fill0, %lanes : i64
    %dst = func.call @fa(%hist, %dsto) : (!llvm.ptr, i64) -> !llvm.ptr
    %dense = arith.cmpi eq, %lanes, %ch : i64
    scf.if %dense {
      %nb0 = arith.muli %nin, %ch : i64
      %nb = arith.muli %nb0, %c4 : i64
      %cp = llvm.call @memcpy(%dst, %in, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    } else {
      scf.for %j = %c0 to %nin step %c1 : i64 {
        %sb = arith.muli %j, %ch : i64
        %db = arith.muli %j, %lanes : i64
        scf.for %c = %c0 to %lanes step %c1 : i64 {
          %real = arith.cmpi slt, %c, %ch : i64
          %v = scf.if %real -> (f32) {
            %si2 = arith.addi %sb, %c : i64
            %x = func.call @ldf(%in, %si2) : (!llvm.ptr, i64) -> f32
            scf.yield %x : f32
          } else {
            scf.yield %zero : f32
          }
          %di = arith.addi %db, %c : i64
          func.call @stf(%dst, %di, %v) : (!llvm.ptr, i64, f32) -> ()
        }
      }
    }
    %fill = arith.addi %fill0, %nin : i64
    %hm1 = arith.subi %half, %c1 : i64
    %npm1 = arith.subi %np, %c1 : i64
    %flati = arith.index_cast %flat : i64 to index
    // Outputs whose newest tap (n + half) is present, at most max_out.
    %res:3 = scf.while (%k = %c0, %n = %n0, %fr = %frac0) : (i64, i64, i64) -> (i64, i64, i64) {
      %last = arith.addi %n, %half : i64
      %ready = arith.cmpi slt, %last, %fill : i64
      %room = arith.cmpi slt, %k, %max_out : i64
      %go = arith.andi %ready, %room : i1
      scf.condition(%go) %k, %n, %fr : i64, i64, i64
    } do {
    ^bb0(%k1: i64, %n1: i64, %f1: i64):
      // Table position frac np / den: phases kp, kp + 1, weight a.
      %ff = arith.sitofp %f1 : i64 to f64
      %phi = arith.mulf %ff, %pscale : f64
      %kp0 = arith.fptosi %phi : f64 to i64
      %kp = arith.minsi %kp0, %npm1 : i64
      %kpf = arith.sitofp %kp : i64 to f64
      %ad = arith.subf %phi, %kpf : f64
      %a = arith.truncf %ad : f64 to f32
      %o0 = arith.muli %kp, %flat : i64
      %o1 = arith.addi %o0, %flat : i64
      %first = arith.subi %n1, %hm1 : i64
      %ox = arith.muli %first, %lanes : i64
      %o0i = arith.index_cast %o0 : i64 to index
      %o1i = arith.index_cast %o1 : i64 to index
      %oxi = arith.index_cast %ox : i64 to index
      %v = func.call @rs_dot(%pv, %o0i, %pv, %o1i, %xv, %oxi, %flati, %a) : (memref<?xf32>, index, memref<?xf32>, index, memref<?xf32>, index, index, f32) -> vector<8xf32>
      %oo = arith.muli %k1, %ch : i64
      %op = func.call @fa(%out, %oo) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @rs_put(%v, %lanes, %ch, %op) : (vector<8xf32>, i64, i64, !llvm.ptr) -> ()
      %f2 = arith.addi %f1, %sf : i64
      %wrap = arith.cmpi uge, %f2, %den : i64
      %f3 = arith.subi %f2, %den : i64
      %f4 = arith.select %wrap, %f3, %f2 : i64
      %inc = arith.select %wrap, %c1, %c0 : i64
      %n2 = arith.addi %n1, %si : i64
      %n3 = arith.addi %n2, %inc : i64
      %k2 = arith.addi %k1, %c1 : i64
      scf.yield %k2, %n3, %f4 : i64, i64, i64
    }
    // Drop the frames no future output reaches: keep from n - half + 1.
    %drop0 = arith.subi %res#1, %hm1 : i64
    %drop1 = arith.maxsi %drop0, %c0 : i64
    %drop = arith.minsi %drop1, %fill : i64
    %keep = arith.subi %fill, %drop : i64
    %some = arith.cmpi sgt, %drop, %c0 : i64
    scf.if %some {
      %kl = arith.muli %keep, %lanes : i64
      %kb = arith.muli %kl, %c4 : i64
      %so = arith.muli %drop, %lanes : i64
      %src = func.call @fa(%hist, %so) : (!llvm.ptr, i64) -> !llvm.ptr
      %mv = llvm.call @memmove(%hist, %src, %kb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    %n4 = arith.subi %res#1, %drop : i64
    layout.store %n4, %r, @au_resampler::@n : i64, !llvm.ptr
    layout.store %res#2, %r, @au_resampler::@frac : i64, !llvm.ptr
    layout.store %keep, %r, @au_resampler::@fill : i64, !llvm.ptr
    cf.br ^ret(%res#0 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  //===-- FIR (@au_fir header, taps (f32), then the history of ntaps - 1
  //     frames, oldest first) -------------------------------------------===//

  func.func @au_fir_new(%taps: !llvm.ptr, %ntaps: i64, %ch: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %m8 = arith.constant -8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %b0 = arith.cmpi sle, %ntaps, %c0 : i64
    %b1 = arith.cmpi sle, %ch, %c0 : i64
    %bad = arith.ori %b0, %b1 : i1
    cf.cond_br %bad, ^ret(%null : !llvm.ptr), ^make
  ^make:
    // Per-sample cost in direct-form taps: ntaps direct, B + 4 ntaps / B
    // with a partitioned tail (au_conv_block's model), against the sparse
    // form's 2.30 nz + 10.19 (media/sparsefir.mlir), compared x100.  The
    // constants are test_fir_sparse_cost's medians over 4 boots (ktap
    // 2.05-2.39, kcopy 9.84-10.90 direct taps; i7-1370P under KVM, host
    // load average 38-73 on 20 CPUs).  The sparse form needs a span below
    // 2^20 samples.
    %blk = llvm.call @au_conv_block(%ntaps) : (i64) -> i64
    %part = arith.cmpi sgt, %blk, %c0 : i64
    %nz = llvm.call @au_sfir_count(%taps, %ntaps) : (!llvm.ptr, i64) -> i64
    %q4 = arith.muli %ntaps, %c4 : i64
    %bq = arith.maxsi %blk, %c1 : i64
    %q = arith.divui %q4, %bq : i64
    %pcost = arith.addi %blk, %q : i64
    %dense = arith.select %part, %pcost, %ntaps : i64
    %ktap = arith.constant 230 : i64
    %kcopy = arith.constant 1019 : i64
    %c100 = arith.constant 100 : i64
    %stap = arith.muli %nz, %ktap : i64
    %scost = arith.addi %stap, %kcopy : i64
    %dense100 = arith.muli %dense, %c100 : i64
    %cheaper = arith.cmpi slt, %scost, %dense100 : i64
    %hm0 = arith.subi %ntaps, %c1 : i64
    %span = arith.muli %hm0, %ch : i64
    %maxspan = arith.constant 1048576 : i64
    %fits = arith.cmpi slt, %span, %maxspan : i64
    %sparse = arith.andi %cheaper, %fits : i1
    cf.cond_br %sparse, ^sparse, ^dense
  ^sparse:
    %shdr = layout.size @au_fir
    %sb = llvm.call @au_sfir_bytes(%nz, %ntaps, %ch) : (i64, i64, i64) -> i64
    %ssz = arith.addi %shdr, %sb : i64
    %sn = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %snull = llvm.icmp "eq" %sn, %null : !llvm.ptr
    cf.cond_br %snull, ^ret(%null : !llvm.ptr), ^sinit
  ^sinit:
    layout.store %ch, %sn, @au_fir::@channels : i64, !llvm.ptr
    layout.store %shdr, %sn, @au_fir::@sparse : i64, !llvm.ptr
    %sp = llvm.getelementptr %sn[%shdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @au_sfir_init(%sp, %taps, %ntaps, %ch) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    cf.br ^ret(%sn : !llvm.ptr)
  ^dense:
    // Long filters: the first B taps here, the rest partitioned
    // (media/convolve.mlir) in the same allocation.
    %head = arith.select %part, %blk, %ntaps : i64
    %ntail = arith.subi %ntaps, %head : i64
    %tb = arith.muli %head, %c4 : i64
    %hm = arith.subi %head, %c1 : i64
    %hs = arith.muli %hm, %ch : i64
    %hb = arith.muli %hs, %c4 : i64
    %hdr = layout.size @au_fir
    %s0 = arith.addi %hdr, %tb : i64
    %s1 = arith.addi %s0, %hb : i64
    %s7 = arith.addi %s1, %c7 : i64
    %coff = arith.andi %s7, %m8 : i64
    %cb = scf.if %part -> (i64) {
      %v = llvm.call @au_conv_bytes(%ntail, %blk, %ch) : (i64, i64, i64) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    %sz = arith.addi %coff, %cb : i64
    %n = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %nn = llvm.icmp "eq" %n, %null : !llvm.ptr
    cf.cond_br %nn, ^ret(%null : !llvm.ptr), ^init
  ^init:
    layout.store %head, %n, @au_fir::@ntaps : i64, !llvm.ptr
    layout.store %ch, %n, @au_fir::@channels : i64, !llvm.ptr
    %tp_off = layout.size @au_fir
    %tp = llvm.getelementptr %n[%tp_off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cp = llvm.call @memcpy(%tp, %taps, %tb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    cf.cond_br %part, ^conv, ^ret(%n : !llvm.ptr)
  ^conv:
    layout.store %coff, %n, @au_fir::@conv : i64, !llvm.ptr
    %cv = llvm.getelementptr %n[%coff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %tail = func.call @fa(%taps, %head) : (!llvm.ptr, i64) -> !llvm.ptr
    %e = llvm.call @au_conv_init(%cv, %tail, %ntail, %blk, %ch) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    cf.cond_br %ok, ^ret(%n : !llvm.ptr), ^fail
  ^fail:
    llvm.call @free(%n) : (!llvm.ptr) -> ()
    cf.br ^ret(%null : !llvm.ptr)
  ^ret(%x: !llvm.ptr):
    return %x : !llvm.ptr
  }

  // y += taps^T a for the body of a FIR block: y[s] += sum_k taps[k]
  // a[k][s] with k increasing per output, the category op linalg.contract
  // (s parallel, k reduction: the dimension absent from y's map;
  // compiler/transforms/audio.mlir tiles and vectorises it across s).
  func.func private @fir_body(%taps: memref<?xf32>, %a: memref<?x?xf32, strided<[?, 1]>>, %y: memref<?xf32>) {
    linalg.contract
      indexing_maps = [affine_map<(s, k) -> (k)>, affine_map<(s, k) -> (k, s)>,
                       affine_map<(s, k) -> (s)>]
      ins(%taps, %a : memref<?xf32>, memref<?x?xf32, strided<[?, 1]>>) outs(%y : memref<?xf32>)
    return
  }

  func.func @au_fir_run(%f: !llvm.ptr, %in: !llvm.ptr, %out: !llvm.ptr, %frames: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %zero = arith.constant 0.0 : f32
    %z8 = arith.constant 0 : i8
    %ch = layout.load %f, @au_fir::@channels : !llvm.ptr -> i64
    %soff = layout.load %f, @au_fir::@sparse : !llvm.ptr -> i64
    %is_sparse = arith.cmpi ne, %soff, %c0 : i64
    cf.cond_br %is_sparse, ^sparse, ^dense
  ^sparse:
    %sp = llvm.getelementptr %f[%soff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ns = arith.muli %frames, %ch : i64
    llvm.call @au_sfir_run(%sp, %in, %out, %ns) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    return
  ^dense:
    %nt = layout.load %f, @au_fir::@ntaps : !llvm.ptr -> i64
    %taps_off = layout.size @au_fir
    %taps = llvm.getelementptr %f[%taps_off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %hist = func.call @fa(%taps, %nt) : (!llvm.ptr, i64) -> !llvm.ptr
    %h = arith.subi %nt, %c1 : i64
    // Flat samples: y[s] = sum_k taps[k] x[s - k ch]; x[s - k ch] with
    // s < k ch comes from the history (sample hs + s - k ch).
    %n = arith.muli %frames, %ch : i64
    %hs = arith.muli %h, %ch : i64
    %head = arith.minsi %n, %hs : i64
    scf.for %s = %c0 to %head step %c1 : i64 {
      %acc = scf.for %k = %c0 to %nt step %c1 iter_args(%a = %zero) -> (f32) : i64 {
        %t = func.call @ldf(%taps, %k) : (!llvm.ptr, i64) -> f32
        %kc = arith.muli %k, %ch : i64
        %src = arith.subi %s, %kc : i64
        %old = arith.cmpi slt, %src, %c0 : i64
        %x = scf.if %old -> (f32) {
          %hi = arith.addi %hs, %src : i64
          %v = func.call @ldf(%hist, %hi) : (!llvm.ptr, i64) -> f32
          scf.yield %v : f32
        } else {
          %v = func.call @ldf(%in, %src) : (!llvm.ptr, i64) -> f32
          scf.yield %v : f32
        }
        %tx = arith.mulf %t, %x : f32
        %a1 = arith.addf %a, %tx : f32
        scf.yield %a1 : f32
      }
      func.call @stf(%out, %s, %acc) : (!llvm.ptr, i64, f32) -> ()
    }
    // Body s = hs + j: a[k][j] = in[hs + j - k ch], a view at in + hs with
    // row stride -ch (every address stays inside in); y starts at zero.
    %body = arith.subi %n, %hs : i64
    %more = arith.cmpi sgt, %body, %c0 : i64
    scf.if %more {
      %yp = func.call @fa(%out, %hs) : (!llvm.ptr, i64) -> !llvm.ptr
      %yb = arith.muli %body, %c4 : i64
      %zs = llvm.call @memset(%yp, %z8, %yb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %ap = func.call @fa(%in, %hs) : (!llvm.ptr, i64) -> !llvm.ptr
      %nch = arith.subi %c0, %ch : i64
      %av = layout.view %ap sizes(%nt, %body) strides(%nch, %c1) : memref<?x?xf32, strided<[?, 1]>>
      %tv = func.call @fview(%taps, %nt) : (!llvm.ptr, i64) -> memref<?xf32>
      %yv = func.call @fview(%yp, %body) : (!llvm.ptr, i64) -> memref<?xf32>
      func.call @fir_body(%tv, %av, %yv) : (memref<?xf32>, memref<?x?xf32, strided<[?, 1]>>, memref<?xf32>) -> ()
    }
    // New history: the last h frames of history ++ input.
    %fb = arith.muli %ch, %c4 : i64
    %many = arith.cmpi uge, %frames, %h : i64
    scf.if %many {
      %s0 = arith.subi %frames, %h : i64
      %s1 = arith.muli %s0, %ch : i64
      %src = func.call @fa(%in, %s1) : (!llvm.ptr, i64) -> !llvm.ptr
      %hb = arith.muli %h, %fb : i64
      %cp = llvm.call @memcpy(%hist, %src, %hb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    } else {
      %keep = arith.subi %h, %frames : i64
      %so = arith.muli %frames, %ch : i64
      %src = func.call @fa(%hist, %so) : (!llvm.ptr, i64) -> !llvm.ptr
      %kb = arith.muli %keep, %fb : i64
      %mv = llvm.call @memmove(%hist, %src, %kb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %ko = arith.muli %keep, %ch : i64
      %dst = func.call @fa(%hist, %ko) : (!llvm.ptr, i64) -> !llvm.ptr
      %nb = arith.muli %frames, %fb : i64
      %cp = llvm.call @memcpy(%dst, %in, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    // The partitioned tail of a long filter.
    %coff = layout.load %f, @au_fir::@conv : !llvm.ptr -> i64
    %long = arith.cmpi ne, %coff, %c0 : i64
    scf.if %long {
      %cv = llvm.getelementptr %f[%coff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @au_conv_run(%cv, %in, %out, %frames) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }

  //===-- gain, mixing, channels, conversion ------------------------------===//

  // Whole 8-sample steps below `full`, then a partial step at `full` when
  // `partial` (n mod 8 samples; masked transfers).
  func.func private @steps(%n: i64) -> (index, i1) {
    %m8 = arith.constant -8 : index
    %ni = arith.index_cast %n : i64 to index
    %full = arith.andi %ni, %m8 : index
    %partial = arith.cmpi ult, %full, %ni : index
    return %full, %partial : index, i1
  }

  func.func @au_downmix(%in: !llvm.ptr, %out: !llvm.ptr, %frames: i64, %ch: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zero = arith.constant 0.0 : f32
    %chf = arith.sitofp %ch : i64 to f32
    scf.for %j = %c0 to %frames step %c1 : i64 {
      %base = arith.muli %j, %ch : i64
      %s = scf.for %c = %c0 to %ch step %c1 iter_args(%a = %zero) -> (f32) : i64 {
        %i = arith.addi %base, %c : i64
        %x = func.call @ldf(%in, %i) : (!llvm.ptr, i64) -> f32
        %a1 = arith.addf %a, %x : f32
        scf.yield %a1 : f32
      }
      %m = arith.divf %s, %chf : f32
      func.call @stf(%out, %j, %m) : (!llvm.ptr, i64, f32) -> ()
    }
    return
  }

  func.func @au_upmix(%in: !llvm.ptr, %out: !llvm.ptr, %frames: i64, %ch: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %j = %c0 to %frames step %c1 : i64 {
      %x = func.call @ldf(%in, %j) : (!llvm.ptr, i64) -> f32
      %base = arith.muli %j, %ch : i64
      scf.for %c = %c0 to %ch step %c1 : i64 {
        %i = arith.addi %base, %c : i64
        func.call @stf(%out, %i, %x) : (!llvm.ptr, i64, f32) -> ()
      }
    }
    return
  }

  func.func @au_from_s16(%src: !llvm.ptr, %dst: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %scale = arith.constant 3.0517578125e-05 : f32
    scf.for %i = %c0 to %n step %c1 : i64 {
      %sp = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %s = llvm.load %sp : !llvm.ptr -> i16
      %sf = arith.sitofp %s : i16 to f32
      %v = arith.mulf %sf, %scale : f32
      func.call @stf(%dst, %i, %v) : (!llvm.ptr, i64, f32) -> ()
    }
    return
  }

  // 8 samples to S16 (round half away from zero, saturate) and 1 in every
  // lane that clipped.
  func.func private @s16x8(%x: vector<8xf32>) -> (vector<8xi16>, vector<8xi32>) {
    %full = arith.constant dense<32768.0> : vector<8xf32>
    %hi = arith.constant dense<32767.0> : vector<8xf32>
    %lo = arith.constant dense<-32768.0> : vector<8xf32>
    %zero = arith.constant dense<0.0> : vector<8xf32>
    %half = arith.constant dense<0.5> : vector<8xf32>
    %nhalf = arith.constant dense<-0.5> : vector<8xf32>
    %v = arith.mulf %x, %full : vector<8xf32>
    %pos = arith.cmpf oge, %v, %zero : vector<8xf32>
    %rd = arith.select %pos, %half, %nhalf : vector<8xi1>, vector<8xf32>
    %vr = arith.addf %v, %rd : vector<8xf32>
    %over = arith.cmpf ogt, %vr, %hi : vector<8xf32>
    %under = arith.cmpf olt, %vr, %lo : vector<8xf32>
    %c1v = arith.select %over, %hi, %vr : vector<8xi1>, vector<8xf32>
    %c2v = arith.select %under, %lo, %c1v : vector<8xi1>, vector<8xf32>
    // NaN (neither over nor under) becomes 0: fptosi of NaN is poison.
    %nan = arith.cmpf uno, %vr, %vr : vector<8xf32>
    %c3v = arith.select %nan, %zero, %c2v : vector<8xi1>, vector<8xf32>
    %s = arith.fptosi %c3v : vector<8xf32> to vector<8xi16>
    %clip = arith.ori %over, %under : vector<8xi1>
    %inc = arith.extui %clip : vector<8xi1> to vector<8xi32>
    return %s, %inc : vector<8xi16>, vector<8xi32>
  }

  func.func @au_to_s16(%src: !llvm.ptr, %dst: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %one = arith.constant 1 : i64
    %pad = arith.constant 0.0 : f32
    %z = arith.constant dense<0> : vector<8xi32>
    %vs = func.call @fview(%src, %n) : (!llvm.ptr, i64) -> memref<?xf32>
    %vd = layout.view %dst sizes(%n) strides(%one) : memref<?xi16>
    %full, %partial = func.call @steps(%n) : (i64) -> (index, i1)
    %acc = scf.for %i = %c0 to %full step %c8 iter_args(%a = %z) -> (vector<8xi32>) {
      %x = vector.transfer_read %vs[%i], %pad {in_bounds = [true]} : memref<?xf32>, vector<8xf32>
      %s, %inc = func.call @s16x8(%x) : (vector<8xf32>) -> (vector<8xi16>, vector<8xi32>)
      vector.transfer_write %s, %vd[%i] {in_bounds = [true]} : vector<8xi16>, memref<?xi16>
      %a1 = arith.addi %a, %inc : vector<8xi32>
      scf.yield %a1 : vector<8xi32>
    }
    // Padding lanes read 0.0, which never clips.
    %all = scf.if %partial -> (vector<8xi32>) {
      %x = vector.transfer_read %vs[%full], %pad : memref<?xf32>, vector<8xf32>
      %s, %inc = func.call @s16x8(%x) : (vector<8xf32>) -> (vector<8xi16>, vector<8xi32>)
      vector.transfer_write %s, %vd[%full] : vector<8xi16>, memref<?xi16>
      %a1 = arith.addi %acc, %inc : vector<8xi32>
      scf.yield %a1 : vector<8xi32>
    } else {
      scf.yield %acc : vector<8xi32>
    }
    %cl = vector.reduction <add>, %all : vector<8xi32> into i32
    %clipped = arith.extui %cl : i32 to i64
    return %clipped : i64
  }

  // dst = a + g b: gain and mix in one pass.
  func.func @au_mix_sum(%dst: !llvm.ptr, %a: !llvm.ptr, %b: !llvm.ptr, %n: i64, %g: f32) {
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %pad = arith.constant 0.0 : f32
    %va = func.call @fview(%a, %n) : (!llvm.ptr, i64) -> memref<?xf32>
    %vb = func.call @fview(%b, %n) : (!llvm.ptr, i64) -> memref<?xf32>
    %vd = func.call @fview(%dst, %n) : (!llvm.ptr, i64) -> memref<?xf32>
    %full, %partial = func.call @steps(%n) : (i64) -> (index, i1)
    %gv = vector.broadcast %g : f32 to vector<8xf32>
    scf.for %i = %c0 to %full step %c8 {
      %x = vector.transfer_read %va[%i], %pad {in_bounds = [true]} : memref<?xf32>, vector<8xf32>
      %y = vector.transfer_read %vb[%i], %pad {in_bounds = [true]} : memref<?xf32>, vector<8xf32>
      %gy = arith.mulf %y, %gv : vector<8xf32>
      %s = arith.addf %x, %gy : vector<8xf32>
      vector.transfer_write %s, %vd[%i] {in_bounds = [true]} : vector<8xf32>, memref<?xf32>
    }
    scf.if %partial {
      %x = vector.transfer_read %va[%full], %pad : memref<?xf32>, vector<8xf32>
      %y = vector.transfer_read %vb[%full], %pad : memref<?xf32>, vector<8xf32>
      %gy = arith.mulf %y, %gv : vector<8xf32>
      %s = arith.addf %x, %gy : vector<8xf32>
      vector.transfer_write %s, %vd[%full] : vector<8xf32>, memref<?xf32>
    }
    return
  }

  // Mono f32 in -> interleaved stereo S16 dst (2 frames samples) ->
  // clipped samples: upmix and conversion in one pass, bitwise au_upmix(in,
  // t, frames, 2) then au_to_s16(t, dst, 2 frames).  Each 8 converted
  // samples are interleaved with themselves (a 16-lane shuffle).
  func.func @au_stereo_s16(%dst: !llvm.ptr, %in: !llvm.ptr, %frames: i64) -> i64 {
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %pad = arith.constant 0.0 : f32
    %z = arith.constant dense<0> : vector<8xi32>
    %n2 = arith.muli %frames, %two : i64
    %vi = func.call @fview(%in, %frames) : (!llvm.ptr, i64) -> memref<?xf32>
    %vd = layout.view %dst sizes(%n2) strides(%one) : memref<?xi16>
    %full, %partial = func.call @steps(%frames) : (i64) -> (index, i1)
    %acc = scf.for %i = %c0 to %full step %c8 iter_args(%ac = %z) -> (vector<8xi32>) {
      %x = vector.transfer_read %vi[%i], %pad {in_bounds = [true]} : memref<?xf32>, vector<8xf32>
      %s, %inc = func.call @s16x8(%x) : (vector<8xf32>) -> (vector<8xi16>, vector<8xi32>)
      %lr = vector.shuffle %s, %s [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15] : vector<8xi16>, vector<8xi16>
      %o = arith.addi %i, %i : index
      vector.transfer_write %lr, %vd[%o] {in_bounds = [true]} : vector<16xi16>, memref<?xi16>
      %a1 = arith.addi %ac, %inc : vector<8xi32>
      %a2 = arith.addi %a1, %inc : vector<8xi32>
      scf.yield %a2 : vector<8xi32>
    }
    %all = scf.if %partial -> (vector<8xi32>) {
      %x = vector.transfer_read %vi[%full], %pad : memref<?xf32>, vector<8xf32>
      %s, %inc = func.call @s16x8(%x) : (vector<8xf32>) -> (vector<8xi16>, vector<8xi32>)
      %lr = vector.shuffle %s, %s [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15] : vector<8xi16>, vector<8xi16>
      %o = arith.addi %full, %full : index
      vector.transfer_write %lr, %vd[%o] : vector<16xi16>, memref<?xi16>
      %a1 = arith.addi %acc, %inc : vector<8xi32>
      %a2 = arith.addi %a1, %inc : vector<8xi32>
      scf.yield %a2 : vector<8xi32>
    } else {
      scf.yield %acc : vector<8xi32>
    }
    %cl = vector.reduction <add>, %all : vector<8xi32> into i32
    %clipped = arith.extui %cl : i32 to i64
    return %clipped : i64
  }

}
