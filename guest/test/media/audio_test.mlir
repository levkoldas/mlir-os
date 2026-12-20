// Audio node tests (guest/media/audio.mlir); no device involved.  Failure
// codes name the failing step.
//   test_audio_mix_saturation  f32 mixing then S16 conversion saturates
//   test_audio_channels        stereo -> mono mean, mono -> stereo copy
//   test_audio_butterworth2    order 2 Butterworth low-pass (media/iir.mlir):
//                              the RBJ cookbook biquad's impulse response,
//                              -3 dB at the corner, unit DC gain
//   test_audio_fir             impulse response = taps; history across calls
//   test_audio_resampler_up    44.1 -> 48 kHz: 480 frames per 441, a 1 kHz
//                              sine keeps its amplitude within 1%
//   test_audio_resampler_down  48 -> 22.05 kHz: 1 kHz kept within 1%, a
//                              15 kHz tone (above the new Nyquist rate)
//                              attenuated by more than 60 dB
//   test_audio_resampler_ratio set_ratio bounds (twice the creation
//                              ratio, half of it, the cutoff); a stereo 1 kHz sine at
//                              22.05 -> 48 kHz whose ratio is stepped by
//                              +-1000 ppm every 50 blocks of 320 outputs
//                              (au_resampler_need inputs each): every
//                              need within 146..148, every run 320
//                              frames, no sample-to-sample step above the
//                              sine's own maximum 2 A sin(pi f' / fs) at
//                              the highest pitch f' (no click), channels
//                              exact negatives; the linear mode (quality
//                              -1, 2 taps) keeps 1 kHz within 1%; six
//                              channels (8 lanes) keep their 1:2:..:6
//                              scale
//   test_audio_sine            phase-exact oscillator samples
//   test_audio_pcm_sources     WAV PCM (looping and one-shot), IMA ADPCM
//                              (stereo block) and G.711 WAVs
//   test_audio_nan_convert     NaN converts to 0 (S16, S32), not clipped
//   test_audio_sink_convert    sink S16 period buffer, clipping, bounds,
//                              the queue depth's range
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @au_sine_new(i64, f64, f64) -> !llvm.ptr
  llvm.func @au_sine_run(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @au_pcm_data(!llvm.ptr) -> !llvm.ptr
  llvm.func @au_pcm_channels(!llvm.ptr) -> i64
  llvm.func @au_pcm_rate(!llvm.ptr) -> i64
  llvm.func @au_pcm_from_wav(!llvm.ptr, i64, i1) -> !llvm.ptr
  llvm.func @au_pcm_run(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @au_resampler_new(i64, i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @au_resampler_run(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @au_resampler_need(!llvm.ptr, i64) -> i64
  llvm.func @au_resampler_set_ratio(!llvm.ptr, f64) -> i64
  llvm.func @au_resampler_ratio(!llvm.ptr) -> i64
  llvm.func @au_resampler_taps(!llvm.ptr) -> i64
  llvm.func @au_iir_new(i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
  llvm.func @au_iir_run(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
  llvm.func @au_fir_new(!llvm.ptr, i64, i64) -> !llvm.ptr
  llvm.func @au_fir_run(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
  llvm.func @au_mix_sum(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, f32)
  llvm.func @au_downmix(!llvm.ptr, !llvm.ptr, i64, i64)
  llvm.func @au_upmix(!llvm.ptr, !llvm.ptr, i64, i64)
  llvm.func @au_from_s16(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @au_to_s16(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @au_to_s32(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @au_sink_new(i64, i64, i64) -> !llvm.ptr
  llvm.func @au_sink_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @au_sink_pcm(!llvm.ptr) -> !llvm.ptr
  llvm.func @au_sink_clipped(!llvm.ptr) -> i64
  llvm.func @au_sink_set_depth(!llvm.ptr, i64) -> i64
  llvm.func @g711_ulaw(i64) -> i64
  llvm.func @g711_alaw(i64) -> i64

  llvm.mlir.global internal constant @mix_a(dense<[1000, 30000, -30000, -1000]> : tensor<4xi16>) : !llvm.array<4 x i16>
  llvm.mlir.global internal constant @mix_b(dense<[500, 5000, -5000, -500]> : tensor<4xi16>) : !llvm.array<4 x i16>
  llvm.mlir.global internal constant @mix_want(dense<[1500, 32767, -32768, -1500]> : tensor<4xi16>) : !llvm.array<4 x i16>
  llvm.mlir.global internal constant @dm_in(dense<[1000, 2000, -1000, 1000, 30000, 30000]> : tensor<6xi16>) : !llvm.array<6 x i16>
  llvm.mlir.global internal constant @dm_want(dense<[1500, 0, 30000]> : tensor<3xi16>) : !llvm.array<3 x i16>
  llvm.mlir.global internal constant @fir_taps(dense<[0.0625, 0.125, 0.1875, 0.25, 0.25, 0.1875, 0.125, 0.0625]> : tensor<8xf32>) : !llvm.array<8 x f32>
  llvm.mlir.global internal constant @pcm_frames(dense<[100, -100, 200, -200, 300, -300, 400, -400]> : tensor<8xi16>) : !llvm.array<8 x i16>
  // IMA ADPCM block and its decoding (guest/test/media/codec/adpcm_test).
  // 4-frame stereo S16 WAV at 8 kHz holding @pcm_frames.
  llvm.mlir.global internal constant @pcm_wav("RIFF4\00\00\00WAVEfmt \10\00\00\00\01\00\02\00@\1F\00\00\00}\00\00\04\00\10\00data\10\00\00\00d\00\9C\FF\C8\008\FF,\01\D4\FE\90\01p\FE")
  // Stereo IMA ADPCM WAV, one 16-byte block: headers {0, 0} and {100, 0},
  // then the group 07 7F 55 2A for each channel (9 frames).
  llvm.mlir.global internal constant @ima_wav("RIFF8\00\00\00WAVEfmt \14\00\00\00\11\00\02\00@\1F\00\00\00\F4\01\00\10\00\04\00\02\00\09\00data\10\00\00\00\00\00\00\00d\00\00\00\07\7FU*\07\7FU*")
  // Interleaved samples of @ima_wav (a Python model of the IMA algorithm).
  llvm.mlir.global internal constant @ima_want(dense<[0, 100, 11, 111, 13, 113, -12, 88, 44, 144, 134, 234, 267, 367, 179, 279, 260, 360]> : tensor<18xi16>) : !llvm.array<18 x i16>
  // Mono mu-law (format 7) and A-law (format 6) WAVs of the six stored
  // bytes @g711_in.
  llvm.mlir.global internal constant @ulaw_wav("RIFF*\00\00\00WAVEfmt \10\00\00\00\07\00\01\00@\1F\00\00@\1F\00\00\01\00\08\00data\06\00\00\00\00\7F\80\FFU\D5")
  llvm.mlir.global internal constant @alaw_wav("RIFF*\00\00\00WAVEfmt \10\00\00\00\06\00\01\00@\1F\00\00@\1F\00\00\01\00\08\00data\06\00\00\00\00\7F\80\FFU\D5")
  llvm.mlir.global internal constant @g711_in("\00\7F\80\FF\55\D5")
  llvm.mlir.global internal constant @msg_res("audio: resampler 1 kHz amplitude x1e6 \00")
  llvm.mlir.global internal constant @msg_stop(" stopband x1e6 \00")

  //===-- helpers -------------------------------------------------------===//

  func.func private @ldf(%b: !llvm.ptr, %i: i64) -> f32 {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %v = llvm.load %p : !llvm.ptr -> f32
    return %v : f32
  }
  func.func private @stf(%b: !llvm.ptr, %i: i64, %v: f32) {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    llvm.store %v, %p : f32, !llvm.ptr
    return
  }
  func.func private @ld16(%b: !llvm.ptr, %i: i64) -> i16 {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %v = llvm.load %p : !llvm.ptr -> i16
    return %v : i16
  }
  // |a - b| <= tol.
  func.func private @near(%a: f64, %b: f64, %tol: f64) -> i1 {
    %d = arith.subf %a, %b : f64
    %ad = math.absf %d : f64
    %ok = arith.cmpf ole, %ad, %tol : f64
    return %ok : i1
  }
  func.func private @nearf(%a: f32, %b: f64, %tol: f64) -> i1 {
    %a64 = arith.extf %a : f32 to f64
    %ok = func.call @near(%a64, %b, %tol) : (f64, f64, f64) -> i1
    return %ok : i1
  }
  // Number of i16 elements where a and b differ.
  func.func private @diff16(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %x = func.call @ld16(%a, %i) : (!llvm.ptr, i64) -> i16
      %y = func.call @ld16(%b, %i) : (!llvm.ptr, i64) -> i16
      %ne = arith.cmpi ne, %x, %y : i16
      %inc = arith.extui %ne : i1 to i64
      %a1 = arith.addi %acc, %inc : i64
      scf.yield %a1 : i64
    }
    return %r : i64
  }
  // Peak amplitude of a sine from its RMS: sqrt(2 mean(x^2)) over n
  // samples from `start` (n spans whole cycles).
  func.func private @amplitude(%b: !llvm.ptr, %start: i64, %n: i64) -> f64 {
    %c1 = arith.constant 1 : i64
    %zero = arith.constant 0.0 : f64
    %two = arith.constant 2.0 : f64
    %end = arith.addi %start, %n : i64
    %s = scf.for %i = %start to %end step %c1 iter_args(%acc = %zero) -> (f64) : i64 {
      %x32 = func.call @ldf(%b, %i) : (!llvm.ptr, i64) -> f32
      %x = arith.extf %x32 : f32 to f64
      %xx = arith.mulf %x, %x : f64
      %a1 = arith.addf %acc, %xx : f64
      scf.yield %a1 : f64
    }
    %nf = arith.sitofp %n : i64 to f64
    %m = arith.divf %s, %nf : f64
    %m2 = arith.mulf %m, %two : f64
    %r = math.sqrt %m2 : f64
    return %r : f64
  }
  func.func private @put_scaled(%v: f64) {
    %mega = arith.constant 1.0e6 : f64
    %x = arith.mulf %v, %mega : f64
    %i = arith.fptosi %x : f64 to i64
    llvm.call @putu64(%i) : (i64) -> ()
    return
  }

  //===-- tests ---------------------------------------------------------===//

  func.func @test_audio_mix_saturation() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %one = arith.constant 1.0 : f32
    %a = llvm.alloca %c1 x !llvm.array<4 x f32> : (i64) -> !llvm.ptr
    %b = llvm.alloca %c1 x !llvm.array<4 x f32> : (i64) -> !llvm.ptr
    %o = llvm.alloca %c1 x !llvm.array<4 x i16> : (i64) -> !llvm.ptr
    %ga = llvm.mlir.addressof @mix_a : !llvm.ptr
    %gb = llvm.mlir.addressof @mix_b : !llvm.ptr
    %gw = llvm.mlir.addressof @mix_want : !llvm.ptr
    llvm.call @au_from_s16(%ga, %a, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @au_from_s16(%gb, %b, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @au_mix_sum(%a, %a, %b, %c4, %one) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, f32) -> ()
    %cl = llvm.call @au_to_s16(%a, %o, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %d = func.call @diff16(%o, %gw, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %same = arith.cmpi eq, %d, %c0 : i64
    %two = arith.cmpi eq, %cl, %c2 : i64
    %e0 = arith.select %two, %c0, %c2 : i64
    %r = arith.select %same, %e0, %c1 : i64
    return %r : i64
  }

  func.func @test_audio_channels() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %st = llvm.alloca %c1 x !llvm.array<6 x f32> : (i64) -> !llvm.ptr
    %mono = llvm.alloca %c1 x !llvm.array<3 x f32> : (i64) -> !llvm.ptr
    %up = llvm.alloca %c1 x !llvm.array<6 x f32> : (i64) -> !llvm.ptr
    %o = llvm.alloca %c1 x !llvm.array<3 x i16> : (i64) -> !llvm.ptr
    %o6 = llvm.alloca %c1 x !llvm.array<6 x i16> : (i64) -> !llvm.ptr
    %gi = llvm.mlir.addressof @dm_in : !llvm.ptr
    %gw = llvm.mlir.addressof @dm_want : !llvm.ptr
    llvm.call @au_from_s16(%gi, %st, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @au_downmix(%st, %mono, %c3, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %cl = llvm.call @au_to_s16(%mono, %o, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %d = func.call @diff16(%o, %gw, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok1 = arith.cmpi eq, %d, %c0 : i64
    cf.cond_br %ok1, ^up, ^ret(%c1 : i64)
  ^up:
    llvm.call @au_upmix(%mono, %up, %c3, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %cl2 = llvm.call @au_to_s16(%up, %o6, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %bad = scf.for %i = %c0 to %c6 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %m = arith.divui %i, %c2 : i64
      %x = func.call @ld16(%o6, %i) : (!llvm.ptr, i64) -> i16
      %y = func.call @ld16(%gw, %m) : (!llvm.ptr, i64) -> i16
      %ne = arith.cmpi ne, %x, %y : i16
      %inc = arith.extui %ne : i1 to i64
      %a1 = arith.addi %acc, %inc : i64
      scf.yield %a1 : i64
    }
    %ok2 = arith.cmpi eq, %bad, %c0 : i64
    %r = arith.select %ok2, %c0, %c2 : i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @test_audio_butterworth2() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %rate = arith.constant 48000 : i64
    %f12k = arith.constant 12000.0 : f64
    %f1k = arith.constant 1000.0 : f64
    %none = arith.constant 0.0 : f64
    %rule = arith.constant -1 : i64
    %maxf = arith.constant 9600 : i64
    %tol = arith.constant 1.0e-6 : f64
    %one = arith.constant 1.0 : f64
    %onef = arith.constant 1.0 : f32
    // fs/4 low-pass: w0 = pi/2, cos 0, alpha = 1/sqrt(2).
    %lp = llvm.call @au_iir_new(%c0, %c2, %rate, %f12k, %none, %c1, %rule, %maxf) : (i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
    %wb0 = arith.constant 0.2928932188134524 : f64
    %wb1 = arith.constant 0.5857864376269049 : f64
    // RBJ coefficients b0 = b2 = 0.29289, b1 = 0.58579, a1 = 0,
    // a2 = 0.17157 through the impulse response: y0 = b0, y1 = b1 - a1 y0,
    // y2 = b2 - a1 y1 - a2 y0, y3 = -a1 y2 - a2 y1.
    %imp = llvm.alloca %c1 x !llvm.array<4 x f32> : (i64) -> !llvm.ptr
    %zf = arith.constant 0.0 : f32
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      func.call @stf(%imp, %i, %zf) : (!llvm.ptr, i64, f32) -> ()
    }
    func.call @stf(%imp, %c0, %onef) : (!llvm.ptr, i64, f32) -> ()
    llvm.call @au_iir_run(%lp, %imp, %imp, %c4) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %y0 = func.call @ldf(%imp, %c0) : (!llvm.ptr, i64) -> f32
    %y1 = func.call @ldf(%imp, %c1) : (!llvm.ptr, i64) -> f32
    %y2 = func.call @ldf(%imp, %c2) : (!llvm.ptr, i64) -> f32
    %y3 = func.call @ldf(%imp, %c3) : (!llvm.ptr, i64) -> f32
    %wy2 = arith.constant 0.24264068711928521 : f64
    %wy3 = arith.constant -0.10050506338833465 : f64
    %i0 = func.call @nearf(%y0, %wb0, %tol) : (f32, f64, f64) -> i1
    %i1 = func.call @nearf(%y1, %wb1, %tol) : (f32, f64, f64) -> i1
    %i2 = func.call @nearf(%y2, %wy2, %tol) : (f32, f64, f64) -> i1
    %i3 = func.call @nearf(%y3, %wy3, %tol) : (f32, f64, f64) -> i1
    %i01 = arith.andi %i0, %i1 : i1
    %i23 = arith.andi %i2, %i3 : i1
    %iok = arith.andi %i01, %i23 : i1
    llvm.call @free(%lp) : (!llvm.ptr) -> ()
    cf.cond_br %iok, ^corner, ^ret(%c2 : i64)
  ^corner:
    // Butterworth low-pass at 1 kHz: a 1 kHz sine leaves at 1/sqrt(2).
    %n = arith.constant 9600 : i64
    %nb = arith.constant 38400 : i64
    %buf = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
    %sine = llvm.call @au_sine_new(%rate, %f1k, %one) : (i64, f64, f64) -> !llvm.ptr
    llvm.call @au_sine_run(%sine, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %lp1 = llvm.call @au_iir_new(%c0, %c2, %rate, %f1k, %none, %c1, %rule, %maxf) : (i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
    llvm.call @au_iir_run(%lp1, %buf, %buf, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %half = arith.constant 4800 : i64
    %amp = func.call @amplitude(%buf, %half, %half) : (!llvm.ptr, i64, i64) -> f64
    %want = arith.constant 0.7071067811865476 : f64
    %tol1 = arith.constant 0.007 : f64
    %cok = func.call @near(%amp, %want, %tol1) : (f64, f64, f64) -> i1
    // Unit DC gain: a step settles at 1.
    scf.for %i = %c0 to %n step %c1 : i64 {
      func.call @stf(%buf, %i, %onef) : (!llvm.ptr, i64, f32) -> ()
    }
    llvm.call @au_iir_run(%lp1, %buf, %buf, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %last = arith.subi %n, %c1 : i64
    %yl = func.call @ldf(%buf, %last) : (!llvm.ptr, i64) -> f32
    %tol4 = arith.constant 1.0e-4 : f64
    %dok = func.call @nearf(%yl, %one, %tol4) : (f32, f64, f64) -> i1
    // Invalid kind.
    %bad = llvm.call @au_iir_new(%c7, %c2, %rate, %f1k, %none, %c1, %rule, %maxf) : (i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
    %bi = llvm.ptrtoint %bad : !llvm.ptr to i64
    %rej = arith.cmpi eq, %bi, %c0 : i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%sine) : (!llvm.ptr) -> ()
    llvm.call @free(%lp1) : (!llvm.ptr) -> ()
    %r0 = arith.select %rej, %c0, %c5 : i64
    %r1 = arith.select %dok, %r0, %c4 : i64
    %r = arith.select %cok, %r1, %c3 : i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @test_audio_fir() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %zf = arith.constant 0.0 : f32
    %quarter = arith.constant 0.25 : f32
    %taps = llvm.mlir.addressof @fir_taps : !llvm.ptr
    %in = llvm.alloca %c1 x !llvm.array<12 x f32> : (i64) -> !llvm.ptr
    %out = llvm.alloca %c1 x !llvm.array<12 x f32> : (i64) -> !llvm.ptr
    %out2 = llvm.alloca %c1 x !llvm.array<12 x f32> : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c12 step %c1 : i64 {
      func.call @stf(%in, %i, %zf) : (!llvm.ptr, i64, f32) -> ()
    }
    func.call @stf(%in, %c0, %quarter) : (!llvm.ptr, i64, f32) -> ()
    // One call: the impulse response is the taps scaled by the impulse.
    %f = llvm.call @au_fir_new(%taps, %c8, %c1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    llvm.call @au_fir_run(%f, %in, %out, %c12) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %bad = scf.for %i = %c0 to %c12 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %y = func.call @ldf(%out, %i) : (!llvm.ptr, i64) -> f32
      %intap = arith.cmpi ult, %i, %c8 : i64
      %tp = scf.if %intap -> (f32) {
        %t = func.call @ldf(%taps, %i) : (!llvm.ptr, i64) -> f32
        %tq = arith.mulf %t, %quarter : f32
        scf.yield %tq : f32
      } else {
        scf.yield %zf : f32
      }
      %ne = arith.cmpf une, %y, %tp : f32
      %inc = arith.extui %ne : i1 to i64
      %a1 = arith.addi %acc, %inc : i64
      scf.yield %a1 : i64
    }
    %ok1 = arith.cmpi eq, %bad, %c0 : i64
    cf.cond_br %ok1, ^split, ^ret(%c1 : i64)
  ^split:
    // Three calls of 3, 5 and 4 frames give the same output.
    %g = llvm.call @au_fir_new(%taps, %c8, %c1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    llvm.call @au_fir_run(%g, %in, %out2, %c3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %in3 = llvm.getelementptr %in[3] : (!llvm.ptr) -> !llvm.ptr, f32
    %o3 = llvm.getelementptr %out2[3] : (!llvm.ptr) -> !llvm.ptr, f32
    llvm.call @au_fir_run(%g, %in3, %o3, %c5) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %in8 = llvm.getelementptr %in[8] : (!llvm.ptr) -> !llvm.ptr, f32
    %o8 = llvm.getelementptr %out2[8] : (!llvm.ptr) -> !llvm.ptr, f32
    %c4 = arith.constant 4 : i64
    llvm.call @au_fir_run(%g, %in8, %o8, %c4) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %bad2 = scf.for %i = %c0 to %c12 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %y = func.call @ldf(%out, %i) : (!llvm.ptr, i64) -> f32
      %z = func.call @ldf(%out2, %i) : (!llvm.ptr, i64) -> f32
      %ne = arith.cmpf une, %y, %z : f32
      %inc = arith.extui %ne : i1 to i64
      %a1 = arith.addi %acc, %inc : i64
      scf.yield %a1 : i64
    }
    llvm.call @free(%f) : (!llvm.ptr) -> ()
    llvm.call @free(%g) : (!llvm.ptr) -> ()
    %ok2 = arith.cmpi eq, %bad2, %c0 : i64
    %r = arith.select %ok2, %c0, %c2 : i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // Feeds `calls` blocks of `nin` frames of a sine (in_hz, freq, amp)
  // through a fresh resampler of the given quality; every call must
  // produce `nout` frames (room for one more is offered).
  // Returns (output buffer or null on a count mismatch, ratio word).
  func.func private @resample_sine(%in_hz: i64, %out_hz: i64, %freq: f64, %amp: f64, %nin: i64, %nout: i64, %calls: i64, %quality: i64) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rs = llvm.call @au_resampler_new(%in_hz, %out_hz, %c1, %nin, %quality) : (i64, i64, i64, i64, i64) -> !llvm.ptr
    %ratio = llvm.call @au_resampler_ratio(%rs) : (!llvm.ptr) -> i64
    %sine = llvm.call @au_sine_new(%in_hz, %freq, %amp) : (i64, f64, f64) -> !llvm.ptr
    %ib = arith.muli %nin, %c4 : i64
    %inb = llvm.call @alloc_zeroed(%ib) : (i64) -> !llvm.ptr
    %total0 = arith.muli %nout, %calls : i64
    %total = arith.addi %total0, %c1 : i64
    %ob = arith.muli %total, %c4 : i64
    %out = llvm.call @alloc_zeroed(%ob) : (i64) -> !llvm.ptr
    %bad = scf.for %k = %c0 to %calls step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      llvm.call @au_sine_run(%sine, %inb, %nin) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %o = arith.muli %k, %nout : i64
      %dst = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %room = arith.addi %nout, %c1 : i64
      %got = llvm.call @au_resampler_run(%rs, %inb, %nin, %dst, %room) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ne = arith.cmpi ne, %got, %nout : i64
      %inc = arith.extui %ne : i1 to i64
      %a1 = arith.addi %acc, %inc : i64
      scf.yield %a1 : i64
    }
    llvm.call @free(%rs) : (!llvm.ptr) -> ()
    llvm.call @free(%sine) : (!llvm.ptr) -> ()
    llvm.call @free(%inb) : (!llvm.ptr) -> ()
    %ok = arith.cmpi eq, %bad, %c0 : i64
    scf.if %ok {
    } else {
      llvm.call @free(%out) : (!llvm.ptr) -> ()
    }
    %r = arith.select %ok, %out, %null : !llvm.ptr
    return %r, %ratio : !llvm.ptr, i64
  }

  func.func @test_audio_resampler_up() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %in_hz = arith.constant 44100 : i64
    %out_hz = arith.constant 48000 : i64
    %nin = arith.constant 441 : i64
    %nout = arith.constant 480 : i64
    %calls = arith.constant 40 : i64
    %q5 = arith.constant 5 : i64
    %f1k = arith.constant 1000.0 : f64
    %amp = arith.constant 0.5 : f64
    %out, %ratio = func.call @resample_sine(%in_hz, %out_hz, %f1k, %amp, %nin, %nout, %calls, %q5) : (i64, i64, f64, f64, i64, i64, i64, i64) -> (!llvm.ptr, i64)
    %want_ratio = arith.constant 687194767507 : i64
    %rok = arith.cmpi eq, %ratio, %want_ratio : i64
    cf.cond_br %rok, ^count, ^ret(%c1 : i64)
  ^count:
    %oi = llvm.ptrtoint %out : !llvm.ptr to i64
    %none = arith.cmpi eq, %oi, %c0 : i64
    cf.cond_br %none, ^ret(%c2 : i64), ^amp
  ^amp:
    // 200 cycles of 1 kHz at 48 kHz after 0.1 s of settling.
    %start = arith.constant 4800 : i64
    %n = arith.constant 9600 : i64
    %a = func.call @amplitude(%out, %start, %n) : (!llvm.ptr, i64, i64) -> f64
    %tol = arith.constant 0.005 : f64
    %ok = func.call @near(%a, %amp, %tol) : (f64, f64, f64) -> i1
    %m = llvm.mlir.addressof @msg_res : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    func.call @put_scaled(%a) : (f64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    %r = arith.select %ok, %c0, %c3 : i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @test_audio_resampler_down() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %in_hz = arith.constant 48000 : i64
    %out_hz = arith.constant 22050 : i64
    %nin = arith.constant 960 : i64
    %nout = arith.constant 441 : i64
    %calls = arith.constant 25 : i64
    %q5 = arith.constant 5 : i64
    %f1k = arith.constant 1000.0 : f64
    %f15k = arith.constant 15000.0 : f64
    %amp = arith.constant 0.5 : f64
    // 1 kHz: passband, 100 cycles (2205 samples) after 0.1 s.
    %pass, %ratio = func.call @resample_sine(%in_hz, %out_hz, %f1k, %amp, %nin, %nout, %calls, %q5) : (i64, i64, f64, f64, i64, i64, i64, i64) -> (!llvm.ptr, i64)
    %pi = llvm.ptrtoint %pass : !llvm.ptr to i64
    %pnone = arith.cmpi eq, %pi, %c0 : i64
    cf.cond_br %pnone, ^ret(%c1 : i64), ^pamp
  ^pamp:
    %start = arith.constant 2205 : i64
    %n = arith.constant 6615 : i64
    %a = func.call @amplitude(%pass, %start, %n) : (!llvm.ptr, i64, i64) -> f64
    llvm.call @free(%pass) : (!llvm.ptr) -> ()
    %tol = arith.constant 0.005 : f64
    %pok = func.call @near(%a, %amp, %tol) : (f64, f64, f64) -> i1
    cf.cond_br %pok, ^stop, ^ret(%c2 : i64)
  ^stop:
    // 15 kHz is above the new Nyquist rate (11025 Hz): it must not alias
    // back (it would land at 7050 Hz); require more than 60 dB.
    %stop, %ratio2 = func.call @resample_sine(%in_hz, %out_hz, %f15k, %amp, %nin, %nout, %calls, %q5) : (i64, i64, f64, f64, i64, i64, i64, i64) -> (!llvm.ptr, i64)
    %si = llvm.ptrtoint %stop : !llvm.ptr to i64
    %snone = arith.cmpi eq, %si, %c0 : i64
    cf.cond_br %snone, ^ret(%c3 : i64), ^samp
  ^samp:
    %s = func.call @amplitude(%stop, %start, %n) : (!llvm.ptr, i64, i64) -> f64
    llvm.call @free(%stop) : (!llvm.ptr) -> ()
    %limit = arith.constant 5.0e-4 : f64
    %sok = arith.cmpf olt, %s, %limit : f64
    %m = llvm.mlir.addressof @msg_res : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    func.call @put_scaled(%a) : (f64) -> ()
    %m2 = llvm.mlir.addressof @msg_stop : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    func.call @put_scaled(%s) : (f64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    %r = arith.select %sok, %c0, %c4 : i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // Largest |x[i+1] - x[i]| over channel 0 of n stereo frames, and
  // whether channel 1 is exactly -channel 0.
  func.func private @steps_stereo(%b: !llvm.ptr, %n: i64, %prev: f32) -> (f64, i1, f32) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %zero = arith.constant 0.0 : f64
    %true = arith.constant true
    %r:3 = scf.for %i = %c0 to %n step %c1 iter_args(%m = %zero, %ok = %true, %p = %prev) -> (f64, i1, f32) : i64 {
      %i2 = arith.muli %i, %c2 : i64
      %i21 = arith.addi %i2, %c1 : i64
      %lp = llvm.getelementptr %b[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %rp = llvm.getelementptr %b[%i21] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %l = llvm.load %lp : !llvm.ptr -> f32
      %r = llvm.load %rp : !llvm.ptr -> f32
      %nl = arith.negf %l : f32
      %eq = arith.cmpf oeq, %r, %nl : f32
      %ok1 = arith.andi %ok, %eq : i1
      %d = arith.subf %l, %p : f32
      %dd = arith.extf %d : f32 to f64
      %ad = math.absf %dd : f64
      %m1 = arith.maximumf %m, %ad : f64
      scf.yield %m1, %ok1, %l : f64, i1, f32
    }
    return %r#0, %r#1, %r#2 : f64, i1, f32
  }

  func.func @test_audio_resampler_ratio() -> i64 attributes {test.pure} {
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
    %c50 = arith.constant 50 : i64
    %c146 = arith.constant 146 : i64
    %c148 = arith.constant 148 : i64
    %nout = arith.constant 320 : i64
    %blocks = arith.constant 400 : i64
    %in_hz = arith.constant 22050 : i64
    %out_hz = arith.constant 48000 : i64
    %q5 = arith.constant 5 : i64
    %einval = arith.constant -22 : i64
    %nominal = arith.constant 2.1768707482993195 : f64
    %up = arith.constant 1.001 : f64
    %down = arith.constant 0.999 : f64
    %amp = arith.constant 0.5 : f64
    %twopi = arith.constant 6.283185307179586 : f64
    %w = arith.constant 0.28495171882378223 : f64
    %zf = arith.constant 0.0 : f32
    %rs = llvm.call @au_resampler_new(%in_hz, %out_hz, %c2, %c148, %q5) : (i64, i64, i64, i64, i64) -> !llvm.ptr
    // Bounds: ratios outside [nominal / 2, 2 nominal] and NaN.
    %lo = arith.constant 1.0 : f64
    %hi = arith.constant 4.5 : f64
    %zero = arith.constant 0.0 : f64
    %nan = arith.divf %zero, %zero : f64
    %b1 = llvm.call @au_resampler_set_ratio(%rs, %lo) : (!llvm.ptr, f64) -> i64
    %b2 = llvm.call @au_resampler_set_ratio(%rs, %hi) : (!llvm.ptr, f64) -> i64
    %b3 = llvm.call @au_resampler_set_ratio(%rs, %nan) : (!llvm.ptr, f64) -> i64
    %v1 = arith.cmpi eq, %b1, %einval : i64
    %v2 = arith.cmpi eq, %b2, %einval : i64
    %v3 = arith.cmpi eq, %b3, %einval : i64
    %v12 = arith.andi %v1, %v2 : i1
    %v0 = arith.andi %v12, %v3 : i1
    // Below the cutoff: 48 -> 22.05 kHz at quality 5 has fc = 0.9 x
    // 0.459375 = 0.4134 (x the input Nyquist rate); 0.85 x the creation
    // ratio (0.3905, above half of it) would put the output Nyquist rate
    // inside the passband: -EINVAL; 0.999 x is accepted.  At 1:1 the
    // cutoff is 0.9: 0.8 is refused.
    %dn = llvm.call @au_resampler_new(%out_hz, %in_hz, %c2, %c148, %q5) : (i64, i64, i64, i64, i64) -> !llvm.ptr
    %below = arith.constant 0.3904687500 : f64
    %near = arith.constant 0.4589156250 : f64
    %d1 = llvm.call @au_resampler_set_ratio(%dn, %below) : (!llvm.ptr, f64) -> i64
    %d2 = llvm.call @au_resampler_set_ratio(%dn, %near) : (!llvm.ptr, f64) -> i64
    %unit = llvm.call @au_resampler_new(%out_hz, %out_hz, %c2, %c148, %q5) : (i64, i64, i64, i64, i64) -> !llvm.ptr
    %r08 = arith.constant 0.8 : f64
    %d3 = llvm.call @au_resampler_set_ratio(%unit, %r08) : (!llvm.ptr, f64) -> i64
    llvm.call @free(%dn) : (!llvm.ptr) -> ()
    llvm.call @free(%unit) : (!llvm.ptr) -> ()
    %w1 = arith.cmpi eq, %d1, %einval : i64
    %w2 = arith.cmpi eq, %d2, %c0 : i64
    %w3 = arith.cmpi eq, %d3, %einval : i64
    %w12 = arith.andi %w1, %w2 : i1
    %w123 = arith.andi %w12, %w3 : i1
    %v = arith.andi %v0, %w123 : i1
    %e1 = func.call @t_expect(%c0, %v, %c1) : (i64, i1, i64) -> i64
    %ib = arith.constant 1184 : i64
    %ob = arith.constant 2560 : i64
    %in = llvm.call @alloc_zeroed(%ib) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc_zeroed(%ob) : (i64) -> !llvm.ptr
    // Block b runs at nominal x (1 + 1e-3 s(b)), s = -1, +1, 0 for
    // b / 50 mod 3 = 0, 1, 2 (alternating between pitch steps).
    %res:6 = scf.for %b = %c0 to %blocks step %c1 iter_args(%ph = %zero, %prev = %zf, %mx = %zero, %bad = %c0, %same = %c0, %setbad = %c0) -> (f64, f32, f64, i64, i64, i64) : i64 {
      %phase = arith.divui %b, %c50 : i64
      %sel = arith.remui %phase, %c3 : i64
      %f0 = arith.cmpi eq, %sel, %c0 : i64
      %f1 = arith.cmpi eq, %sel, %c1 : i64
      %k0 = arith.select %f1, %up, %lo : f64
      %k = arith.select %f0, %down, %k0 : f64
      %ratio = arith.mulf %nominal, %k : f64
      %sr = llvm.call @au_resampler_set_ratio(%rs, %ratio) : (!llvm.ptr, f64) -> i64
      %srb = arith.cmpi ne, %sr, %c0 : i64
      %sri = arith.extui %srb : i1 to i64
      %setbad1 = arith.addi %setbad, %sri : i64
      %need = llvm.call @au_resampler_need(%rs, %nout) : (!llvm.ptr, i64) -> i64
      %nlo = arith.cmpi slt, %need, %c146 : i64
      %nhi = arith.cmpi sgt, %need, %c148 : i64
      %nb = arith.ori %nlo, %nhi : i1
      %n = arith.minsi %need, %c148 : i64
      // need frames of A sin(w t), right = -left; w = 2 pi 1000 / 22050.
      %ph1 = scf.for %i = %c0 to %n step %c1 iter_args(%p = %ph) -> (f64) : i64 {
        %s = math.sin %p : f64
        %a = arith.mulf %amp, %s : f64
        %a32 = arith.truncf %a : f64 to f32
        %na = arith.negf %a32 : f32
        %i2 = arith.muli %i, %c2 : i64
        %i21 = arith.addi %i2, %c1 : i64
        %lp = llvm.getelementptr %in[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %rp = llvm.getelementptr %in[%i21] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        llvm.store %a32, %lp : f32, !llvm.ptr
        llvm.store %na, %rp : f32, !llvm.ptr
        %p1 = arith.addf %p, %w : f64
        %wrap = arith.cmpf oge, %p1, %twopi : f64
        %p2 = arith.subf %p1, %twopi : f64
        %p3 = arith.select %wrap, %p2, %p1 : f64
        scf.yield %p3 : f64
      }
      %got = llvm.call @au_resampler_run(%rs, %in, %n, %out, %nout) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %short = arith.cmpi ne, %got, %nout : i64
      %cb = arith.ori %nb, %short : i1
      %cbi = arith.extui %cb : i1 to i64
      %bad1 = arith.addi %bad, %cbi : i64
      %m, %eq, %last = func.call @steps_stereo(%out, %nout, %prev) : (!llvm.ptr, i64, f32) -> (f64, i1, f32)
      // The first blocks hold the filter's warm-up from silence.
      %warm = arith.cmpi sge, %b, %c3 : i64
      %m1 = arith.maximumf %mx, %m : f64
      %mx1 = arith.select %warm, %m1, %mx : f64
      %true = arith.constant true
      %neq = arith.xori %eq, %true : i1
      %ni = arith.extui %neq : i1 to i64
      %same1 = arith.addi %same, %ni : i64
      scf.yield %ph1, %last, %mx1, %bad1, %same1, %setbad1 : f64, f32, f64, i64, i64, i64
    }
    %okc = arith.cmpi eq, %res#3, %c0 : i64
    %e2 = func.call @t_expect(%e1, %okc, %c2) : (i64, i1, i64) -> i64
    // 2 A sin(pi f' / fs) at f' = 1001 Hz: 0.06551; 1% margin.
    %bound = arith.constant 0.0662 : f64
    %oks = arith.cmpf ole, %res#2, %bound : f64
    %e3 = func.call @t_expect(%e2, %oks, %c3) : (i64, i1, i64) -> i64
    %okm = arith.cmpi eq, %res#4, %c0 : i64
    %oksr = arith.cmpi eq, %res#5, %c0 : i64
    %okms = arith.andi %okm, %oksr : i1
    %e4 = func.call @t_expect(%e3, %okms, %c4) : (i64, i1, i64) -> i64
    llvm.call @free(%rs) : (!llvm.ptr) -> ()
    llvm.call @free(%in) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    // Linear interpolation mode: 44.1 -> 48 kHz, 1 kHz within 1%.
    %qlin = arith.constant -1 : i64
    %i44 = arith.constant 44100 : i64
    %n441 = arith.constant 441 : i64
    %n480 = arith.constant 480 : i64
    %c40 = arith.constant 40 : i64
    %f1k = arith.constant 1000.0 : f64
    %lin, %lr = func.call @resample_sine(%i44, %out_hz, %f1k, %amp, %n441, %n480, %c40, %qlin) : (i64, i64, f64, f64, i64, i64, i64, i64) -> (!llvm.ptr, i64)
    %li = llvm.ptrtoint %lin : !llvm.ptr to i64
    %lnone = arith.cmpi eq, %li, %c0 : i64
    cf.cond_br %lnone, ^ret(%c5 : i64), ^linamp
  ^linamp:
    %start = arith.constant 4800 : i64
    %cnt = arith.constant 9600 : i64
    %la = func.call @amplitude(%lin, %start, %cnt) : (!llvm.ptr, i64, i64) -> f64
    llvm.call @free(%lin) : (!llvm.ptr) -> ()
    %tol = arith.constant 0.005 : f64
    %lok = func.call @near(%la, %amp, %tol) : (f64, f64, f64) -> i1
    %e5 = func.call @t_expect(%e4, %lok, %c6) : (i64, i1, i64) -> i64
    // Six channels in 8 lanes: channel c carries (c + 1) x channel 0.
    %r6 = llvm.call @au_resampler_new(%i44, %out_hz, %c6, %n441, %c4) : (i64, i64, i64, i64, i64) -> !llvm.ptr
    %i6b = arith.constant 10584 : i64
    %o6b = arith.constant 11544 : i64
    %i6 = llvm.call @alloc_zeroed(%i6b) : (i64) -> !llvm.ptr
    %o6 = llvm.call @alloc_zeroed(%o6b) : (i64) -> !llvm.ptr
    %w44 = arith.constant 0.14247585730565955 : f64
    %c10 = arith.constant 10 : i64
    %r6res:2 = scf.for %blk = %c0 to %c10 step %c1 iter_args(%p6 = %zero, %bad6 = %c0) -> (f64, i64) : i64 {
      %p7 = scf.for %i = %c0 to %n441 step %c1 iter_args(%p = %p6) -> (f64) : i64 {
        %s = math.sin %p : f64
        %base = arith.muli %i, %c6 : i64
        scf.for %ch = %c0 to %c6 step %c1 : i64 {
          %ch1 = arith.addi %ch, %c1 : i64
          %chf = arith.sitofp %ch1 : i64 to f64
          %sc = arith.constant 0.1 : f64
          %g = arith.mulf %chf, %sc : f64
          %v6 = arith.mulf %g, %s : f64
          %v32 = arith.truncf %v6 : f64 to f32
          %at = arith.addi %base, %ch : i64
          %q = llvm.getelementptr %i6[%at] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v32, %q : f32, !llvm.ptr
        }
        %pn = arith.addf %p, %w44 : f64
        scf.yield %pn : f64
      }
      %g6 = llvm.call @au_resampler_run(%r6, %i6, %n441, %o6, %n480) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %cnt_bad = arith.cmpi ne, %g6, %n480 : i64
      %scale_bad = scf.for %i = %c0 to %n480 step %c1 iter_args(%sb = %c0) -> (i64) : i64 {
        %base = arith.muli %i, %c6 : i64
        %q0 = llvm.getelementptr %o6[%base] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %y0 = llvm.load %q0 : !llvm.ptr -> f32
        %y0d = arith.extf %y0 : f32 to f64
        %sbn = scf.for %ch = %c1 to %c6 step %c1 iter_args(%sbc = %sb) -> (i64) : i64 {
          %at = arith.addi %base, %ch : i64
          %q = llvm.getelementptr %o6[%at] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %y = llvm.load %q : !llvm.ptr -> f32
          %yd = arith.extf %y : f32 to f64
          %ch1 = arith.addi %ch, %c1 : i64
          %chf = arith.sitofp %ch1 : i64 to f64
          %want = arith.mulf %y0d, %chf : f64
          %tol6 = arith.constant 1.0e-5 : f64
          %ok6 = func.call @near(%yd, %want, %tol6) : (f64, f64, f64) -> i1
          %inc = arith.select %ok6, %c0, %c1 : i64
          %sbc1 = arith.addi %sbc, %inc : i64
          scf.yield %sbc1 : i64
        }
        scf.yield %sbn : i64
      }
      %cbi = arith.extui %cnt_bad : i1 to i64
      %b6a = arith.addi %bad6, %cbi : i64
      %b6 = arith.addi %b6a, %scale_bad : i64
      scf.yield %p7, %b6 : f64, i64
    }
    %ok6 = arith.cmpi eq, %r6res#1, %c0 : i64
    %e6 = func.call @t_expect(%e5, %ok6, %c7) : (i64, i1, i64) -> i64
    llvm.call @free(%r6) : (!llvm.ptr) -> ()
    llvm.call @free(%i6) : (!llvm.ptr) -> ()
    llvm.call @free(%o6) : (!llvm.ptr) -> ()
    cf.br ^ret(%e6 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @test_audio_sine() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c12 = arith.constant 12 : i64
    %c24 = arith.constant 24 : i64
    %c48 = arith.constant 48 : i64
    %rate = arith.constant 48000 : i64
    %f1k = arith.constant 1000.0 : f64
    %amp = arith.constant 0.5 : f64
    %zero = arith.constant 0.0 : f64
    %tol = arith.constant 1.0e-6 : f64
    %tol5 = arith.constant 1.0e-5 : f64
    %buf = llvm.alloca %c1 x !llvm.array<48 x f32> : (i64) -> !llvm.ptr
    %s = llvm.call @au_sine_new(%rate, %f1k, %amp) : (i64, f64, f64) -> !llvm.ptr
    llvm.call @au_sine_run(%s, %buf, %c48) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %y0 = func.call @ldf(%buf, %c0) : (!llvm.ptr, i64) -> f32
    %y12 = func.call @ldf(%buf, %c12) : (!llvm.ptr, i64) -> f32
    %y24 = func.call @ldf(%buf, %c24) : (!llvm.ptr, i64) -> f32
    %k0 = func.call @nearf(%y0, %zero, %tol) : (f32, f64, f64) -> i1
    %k1 = func.call @nearf(%y12, %amp, %tol) : (f32, f64, f64) -> i1
    %k2 = func.call @nearf(%y24, %zero, %tol) : (f32, f64, f64) -> i1
    %k01 = arith.andi %k0, %k1 : i1
    %k = arith.andi %k01, %k2 : i1
    cf.cond_br %k, ^long, ^ret(%c1 : i64)
  ^long:
    // One second later the phase is still exact.
    %rounds = arith.constant 999 : i64
    scf.for %i = %c0 to %rounds step %c1 : i64 {
      llvm.call @au_sine_run(%s, %buf, %c48) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    llvm.call @au_sine_run(%s, %buf, %c48) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %z12 = func.call @ldf(%buf, %c12) : (!llvm.ptr, i64) -> f32
    %ok = func.call @nearf(%z12, %amp, %tol5) : (f32, f64, f64) -> i1
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    %r = arith.select %ok, %c0, %c2 : i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @test_audio_pcm_sources() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %rate = arith.constant 8000 : i64
    %true = arith.constant true
    %false = arith.constant false
    %scale = arith.constant 3.0517578125e-05 : f32
    %file = llvm.mlir.addressof @pcm_wav : !llvm.ptr
    %len = arith.constant 60 : i64
    %src = llvm.mlir.addressof @pcm_frames : !llvm.ptr
    %loop = llvm.call @au_pcm_from_wav(%file, %len, %true) : (!llvm.ptr, i64, i1) -> !llvm.ptr
    %li = llvm.ptrtoint %loop : !llvm.ptr to i64
    %lnull = arith.cmpi eq, %li, %c0 : i64
    cf.cond_br %lnull, ^ret(%c1 : i64), ^fmt
  ^fmt:
    %fr = layout.load %loop, @au_pcm::@frames : !llvm.ptr -> i64
    %ch = llvm.call @au_pcm_channels(%loop) : (!llvm.ptr) -> i64
    %rt = llvm.call @au_pcm_rate(%loop) : (!llvm.ptr) -> i64
    %f1 = arith.cmpi eq, %fr, %c4 : i64
    %f2 = arith.cmpi eq, %ch, %c2 : i64
    %f3 = arith.cmpi eq, %rt, %rate : i64
    %f12 = arith.andi %f1, %f2 : i1
    %fok = arith.andi %f12, %f3 : i1
    cf.cond_br %fok, ^loop, ^ret(%c2 : i64)
  ^loop:
    // 6 frames of a 4-frame looping clip: frames 0 1 2 3 0 1.
    %out = llvm.alloca %c1 x !llvm.array<12 x f32> : (i64) -> !llvm.ptr
    %got = llvm.call @au_pcm_run(%loop, %out, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %bad = scf.for %i = %c0 to %c12 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %j = arith.remui %i, %c8 : i64
      %s = func.call @ld16(%src, %j) : (!llvm.ptr, i64) -> i16
      %sf = arith.sitofp %s : i16 to f32
      %want = arith.mulf %sf, %scale : f32
      %y = func.call @ldf(%out, %i) : (!llvm.ptr, i64) -> f32
      %ne = arith.cmpf une, %y, %want : f32
      %inc = arith.extui %ne : i1 to i64
      %a1 = arith.addi %acc, %inc : i64
      scf.yield %a1 : i64
    }
    %g6 = arith.cmpi eq, %got, %c6 : i64
    %b0 = arith.cmpi eq, %bad, %c0 : i64
    %lok = arith.andi %g6, %b0 : i1
    llvm.call @free(%loop) : (!llvm.ptr) -> ()
    cf.cond_br %lok, ^once, ^ret(%c3 : i64)
  ^once:
    // One-shot: 4 frames, then silence.
    %one = llvm.call @au_pcm_from_wav(%file, %len, %false) : (!llvm.ptr, i64, i1) -> !llvm.ptr
    %got2 = llvm.call @au_pcm_run(%one, %out, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %t8 = func.call @ldf(%out, %c8) : (!llvm.ptr, i64) -> f32
    %idx11 = arith.constant 11 : i64
    %t11 = func.call @ldf(%out, %idx11) : (!llvm.ptr, i64) -> f32
    %zf = arith.constant 0.0 : f32
    %z8 = arith.cmpf oeq, %t8, %zf : f32
    %z11 = arith.cmpf oeq, %t11, %zf : f32
    %g4 = arith.cmpi eq, %got2, %c4 : i64
    %again = llvm.call @au_pcm_run(%one, %out, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %g0 = arith.cmpi eq, %again, %c0 : i64
    %o1 = arith.andi %z8, %z11 : i1
    %o2 = arith.andi %g4, %g0 : i1
    %ook = arith.andi %o1, %o2 : i1
    llvm.call @free(%one) : (!llvm.ptr) -> ()
    // A malformed file is rejected.
    %junk = llvm.call @au_pcm_from_wav(%src, %c16, %false) : (!llvm.ptr, i64, i1) -> !llvm.ptr
    %ji = llvm.ptrtoint %junk : !llvm.ptr to i64
    %jnull = arith.cmpi eq, %ji, %c0 : i64
    %ook2 = arith.andi %ook, %jnull : i1
    cf.cond_br %ook2, ^adpcm, ^ret(%c4 : i64)
  ^adpcm:
    %ain = llvm.mlir.addressof @ima_wav : !llvm.ptr
    %aw = llvm.mlir.addressof @ima_want : !llvm.ptr
    %alen = arith.constant 64 : i64
    %ad = llvm.call @au_pcm_from_wav(%ain, %alen, %false) : (!llvm.ptr, i64, i1) -> !llvm.ptr
    %afr = layout.load %ad, @au_pcm::@frames : !llvm.ptr -> i64
    %adata = llvm.call @au_pcm_data(%ad) : (!llvm.ptr) -> !llvm.ptr
    %c9 = arith.constant 9 : i64
    %c18 = arith.constant 18 : i64
    %abad = scf.for %i = %c0 to %c18 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %s = func.call @ld16(%aw, %i) : (!llvm.ptr, i64) -> i16
      %sf = arith.sitofp %s : i16 to f32
      %want = arith.mulf %sf, %scale : f32
      %y = func.call @ldf(%adata, %i) : (!llvm.ptr, i64) -> f32
      %ne = arith.cmpf une, %y, %want : f32
      %inc = arith.extui %ne : i1 to i64
      %a1 = arith.addi %acc, %inc : i64
      scf.yield %a1 : i64
    }
    %a8 = arith.cmpi eq, %afr, %c9 : i64
    %ab0 = arith.cmpi eq, %abad, %c0 : i64
    %aok = arith.andi %a8, %ab0 : i1
    llvm.call @free(%ad) : (!llvm.ptr) -> ()
    cf.cond_br %aok, ^g711, ^ret(%c5 : i64)
  ^g711:
    %gin = llvm.mlir.addressof @g711_in : !llvm.ptr
    %uw = llvm.mlir.addressof @ulaw_wav : !llvm.ptr
    %aww = llvm.mlir.addressof @alaw_wav : !llvm.ptr
    %glen = arith.constant 50 : i64
    %gbad = scf.for %law = %c0 to %c2 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %isa = arith.cmpi eq, %law, %c1 : i64
      %gf = arith.select %isa, %aww, %uw : !llvm.ptr
      %gn = llvm.call @au_pcm_from_wav(%gf, %glen, %false) : (!llvm.ptr, i64, i1) -> !llvm.ptr
      %gd = llvm.call @au_pcm_data(%gn) : (!llvm.ptr) -> !llvm.ptr
      // Stored bytes are line-inverted: mu-law XOR 0xFF, A-law XOR 0x55.
      %c85 = arith.constant 85 : i64
      %c255 = arith.constant 255 : i64
      %inv = arith.select %isa, %c85, %c255 : i64
      %e = scf.for %i = %c0 to %c6 step %c1 iter_args(%acc2 = %acc) -> (i64) : i64 {
        %bp = llvm.getelementptr %gin[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %bp : !llvm.ptr -> i8
        %bv0 = arith.extui %b : i8 to i64
        %bv = arith.xori %bv0, %inv : i64
        %s = scf.if %isa -> (i64) {
          %x = llvm.call @g711_alaw(%bv) : (i64) -> i64
          scf.yield %x : i64
        } else {
          %x = llvm.call @g711_ulaw(%bv) : (i64) -> i64
          scf.yield %x : i64
        }
        %sf = arith.sitofp %s : i64 to f32
        %want = arith.mulf %sf, %scale : f32
        %y = func.call @ldf(%gd, %i) : (!llvm.ptr, i64) -> f32
        %ne = arith.cmpf une, %y, %want : f32
        %inc = arith.extui %ne : i1 to i64
        %a1 = arith.addi %acc2, %inc : i64
        scf.yield %a1 : i64
      }
      llvm.call @free(%gn) : (!llvm.ptr) -> ()
      scf.yield %e : i64
    }
    %gok = arith.cmpi eq, %gbad, %c0 : i64
    %r = arith.select %gok, %c0, %c6 : i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @test_audio_sink_convert() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %rate = arith.constant 48000 : i64
    %in = llvm.alloca %c1 x !llvm.array<6 x f32> : (i64) -> !llvm.ptr
    %v0 = arith.constant 0.5 : f32
    %v1 = arith.constant -0.5 : f32
    %v2 = arith.constant 1.5 : f32
    %v3 = arith.constant -1.5 : f32
    %c4 = arith.constant 4 : i64
    func.call @stf(%in, %c0, %v0) : (!llvm.ptr, i64, f32) -> ()
    func.call @stf(%in, %c1, %v1) : (!llvm.ptr, i64, f32) -> ()
    func.call @stf(%in, %c2, %v2) : (!llvm.ptr, i64, f32) -> ()
    func.call @stf(%in, %c3, %v3) : (!llvm.ptr, i64, f32) -> ()
    %sink = llvm.call @au_sink_new(%rate, %c2, %c2) : (i64, i64, i64) -> !llvm.ptr
    %w = llvm.call @au_sink_write(%sink, %in, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %pcm = llvm.call @au_sink_pcm(%sink) : (!llvm.ptr) -> !llvm.ptr
    %s0 = func.call @ld16(%pcm, %c0) : (!llvm.ptr, i64) -> i16
    %s1 = func.call @ld16(%pcm, %c1) : (!llvm.ptr, i64) -> i16
    %s2 = func.call @ld16(%pcm, %c2) : (!llvm.ptr, i64) -> i16
    %s3 = func.call @ld16(%pcm, %c3) : (!llvm.ptr, i64) -> i16
    %w0 = arith.constant 16384 : i16
    %w1 = arith.constant -16384 : i16
    %w2 = arith.constant 32767 : i16
    %w3 = arith.constant -32768 : i16
    %k0 = arith.cmpi eq, %s0, %w0 : i16
    %k1 = arith.cmpi eq, %s1, %w1 : i16
    %k2 = arith.cmpi eq, %s2, %w2 : i16
    %k3 = arith.cmpi eq, %s3, %w3 : i16
    %kw = arith.cmpi eq, %w, %c2 : i64
    %cl = llvm.call @au_sink_clipped(%sink) : (!llvm.ptr) -> i64
    %kc = arith.cmpi eq, %cl, %c2 : i64
    %a0 = arith.andi %k0, %k1 : i1
    %a1 = arith.andi %k2, %k3 : i1
    %a2 = arith.andi %kw, %kc : i1
    %a3 = arith.andi %a0, %a1 : i1
    %ok = arith.andi %a3, %a2 : i1
    cf.cond_br %ok, ^bounds, ^ret(%c1 : i64)
  ^bounds:
    %big = llvm.call @au_sink_write(%sink, %in, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %einval = arith.constant -22 : i64
    %bok = arith.cmpi eq, %big, %einval : i64
    // Queue depth: 2 .. 16 periods before open.
    %c17 = arith.constant 17 : i64
    %c16 = arith.constant 16 : i64
    %d1 = llvm.call @au_sink_set_depth(%sink, %c1) : (!llvm.ptr, i64) -> i64
    %d17 = llvm.call @au_sink_set_depth(%sink, %c17) : (!llvm.ptr, i64) -> i64
    %d16 = llvm.call @au_sink_set_depth(%sink, %c16) : (!llvm.ptr, i64) -> i64
    %dk1 = arith.cmpi eq, %d1, %einval : i64
    %dk17 = arith.cmpi eq, %d17, %einval : i64
    %dk16 = arith.cmpi eq, %d16, %c0 : i64
    %dk0 = arith.andi %dk1, %dk17 : i1
    %dok = arith.andi %dk0, %dk16 : i1
    llvm.call @free(%sink) : (!llvm.ptr) -> ()
    %r0 = arith.select %dok, %c0, %c3 : i64
    %r = arith.select %bok, %r0, %c2 : i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @test_audio_nan_convert() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %in = llvm.alloca %c1 x !llvm.array<2 x f32> : (i64) -> !llvm.ptr
    %o16 = llvm.alloca %c1 x !llvm.array<2 x i16> : (i64) -> !llvm.ptr
    %o32 = llvm.alloca %c1 x !llvm.array<2 x i32> : (i64) -> !llvm.ptr
    %nanbits = arith.constant 2143289344 : i32
    %nan = arith.bitcast %nanbits : i32 to f32
    %half = arith.constant 0.5 : f32
    func.call @stf(%in, %c0, %nan) : (!llvm.ptr, i64, f32) -> ()
    func.call @stf(%in, %c1, %half) : (!llvm.ptr, i64, f32) -> ()
    %cl16 = llvm.call @au_to_s16(%in, %o16, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %cl32 = llvm.call @au_to_s32(%in, %o32, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a0 = func.call @ld16(%o16, %c0) : (!llvm.ptr, i64) -> i16
    %a1 = func.call @ld16(%o16, %c1) : (!llvm.ptr, i64) -> i16
    %b0 = llvm.load %o32 : !llvm.ptr -> i32
    %p1 = llvm.getelementptr %o32[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %b1 = llvm.load %p1 : !llvm.ptr -> i32
    %z16 = arith.constant 0 : i16
    %h16 = arith.constant 16384 : i16
    %z32 = arith.constant 0 : i32
    %h32 = arith.constant 1073741824 : i32
    %k0 = arith.cmpi eq, %a0, %z16 : i16
    %k1 = arith.cmpi eq, %a1, %h16 : i16
    %k2 = arith.cmpi eq, %cl16, %c0 : i64
    %k3 = arith.cmpi eq, %b0, %z32 : i32
    %k4 = arith.cmpi eq, %b1, %h32 : i32
    %k5 = arith.cmpi eq, %cl32, %c0 : i64
    %s0 = arith.andi %k0, %k1 : i1
    %s16 = arith.andi %s0, %k2 : i1
    %s1 = arith.andi %k3, %k4 : i1
    %s32 = arith.andi %s1, %k5 : i1
    %r0 = arith.select %s32, %c0, %c2 : i64
    %r = arith.select %s16, %r0, %c1 : i64
    return %r : i64
  }
}
