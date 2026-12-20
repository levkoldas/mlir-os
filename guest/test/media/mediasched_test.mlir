// Audio graph and player tests (guest/media/mediasched.mlir, audio.sdf).
//
// Every test uses the production boot chime graph (audio_chime_graph: the
// looping 440 Hz @chime_wav clip at gain 0.4, amplitude 0.2, mixed with a
// 1 kHz sine of amplitude 0.4), the graph media_boot plays in the
// production image.
//
// test_audio_graph_step (no device): the mono SDF schedule fires 11 actors
// per period (fused gain + mix, the high-pass, the limiter, fused upmix +
// sink), the
// generated scratch area
// has the size of audio.sdf's shared-buffer plan, both output channels are
// equal, and over 0.5 s the output holds 1 kHz at 0.4 and 440 Hz at 0.2
// (the clip after 22050 -> 48000 Hz resampling) and nothing else.
// test_audio_graph_modes (no device): fusion and the mode switch against
// the unfused node sequence.  A graph over a mono 440 Hz clip runs 20
// periods; before period 10 audio_graph_set_clip installs a stereo clip
// (a second call meanwhile gets -EBUSY, a null clip -EINVAL).  Every period
// fires 11 actors and its S16 output is byte-identical to a reference
// built from the unfused nodes (au_sine_run, au_pcm_run in 147-frame
// blocks, au_resampler_run, a scalar mix loop, au_iir_run on its own mono
// and stereo 8th-order 30 Hz high-passes, au_limiter_run on its own
// mono and stereo limiters, au_upmix, au_to_s16) that switches to a fresh stereo
// clip and resampler at period 10 while its tone runs on: so the fused
// kernels equal the unfused graph in both modes, the switch lands exactly
// on the period boundary and the tone stays continuous across it.  After
// the switch the graph is in mode 1 with the same scratch area, the
// replaced mono clip sits on the retired list (the step freed nothing),
// and the output channels differ (stereo content).
// test_audio_graph_carry (no device): a carry swap (spec 42.2).  Graph A
// plays a mono 440 Hz clip for 30 periods; graph B plays the same clip
// and before period 10 swaps in, with carry, the same note as stereo with
// a constant-sum pan (left 1.25 x, right 0.75 x, as the boot chime): the
// mean of B's two S16 channels equals A's output within 2 LSB in every
// frame, before, across and after the boundary (1), and the channels
// differ after it (2).
// test_audio_period_cost (no device, base; a measurement for the
// mediasched.mlir header, no timing assertion): after 10 warm-up periods,
// 200 audio_graph_step periods of the chime graph each timed alone, and
// 200 spawns and joins of an empty batch task, print "audio: period cost
// ns min M mean A, task spawn+join ns min S mean T"; fails only on a
// graph or step error (1).
// Device tests (without virtio-sound both skip; the `audio` verify case
// records them and tools/wav_check.py --mode mix checks the WAV):
// test_audio_mix_play plays the graph for 2 s through the deadline player;
// test_audio_deadline_saturated plays 1.5 s while 2 x cpu_count batch
// spinners saturate every CPU and requires no underrun, no device xrun
// event and bounded lateness.  Failure codes name the failing step.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global external constant @audio_sdf_scratch_bytes() : i64
  llvm.mlir.global internal @spin_until(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @skip_nosnd("audio: no virtio-sound device\00")
  llvm.mlir.global internal constant @msg_graph("audio: graph 1 kHz x1e6 \00")
  llvm.mlir.global internal constant @msg_440(" 440 Hz x1e6 \00")
  llvm.mlir.global internal constant @msg_rest(" residual x1e6 \00")
  llvm.mlir.global internal constant @msg_mix("audio: mix played \00")
  llvm.mlir.global internal constant @msg_sat("audio: saturated played \00")
  llvm.mlir.global internal constant @msg_periods(" periods, device completed \00")
  llvm.mlir.global internal constant @msg_under(", underruns \00")
  llvm.mlir.global internal constant @msg_wake(", wake lateness max us \00")
  llvm.mlir.global internal constant @msg_step(", step max us \00")
  llvm.mlir.global internal constant @msg_dev(", completion lateness max us \00")
  llvm.mlir.global internal constant @msg_cost("audio: period cost ns min \00")
  llvm.mlir.global internal constant @msg_mean(" mean \00")
  llvm.mlir.global internal constant @msg_spawn(", task spawn+join ns min \00")
  llvm.mlir.global internal constant @msg_spin(", spinner cpu ms \00")
  llvm.mlir.global internal constant @msg_host("audio: saturated host steal max us \00")
  llvm.mlir.global internal constant @msg_lost(", steal and interrupts ms \00")
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @monotonic_ns() -> i64
  llvm.func @sched_current() -> !llvm.ptr
  llvm.func @t_runtime_ns(!llvm.ptr) -> i64
  llvm.func @t_snap(!llvm.ptr, i1)
  llvm.func @t_since_sum(!llvm.ptr, i1) -> i64
  llvm.func @t_since_max(!llvm.ptr, i1) -> i64
  llvm.func @snd_available() -> i1
  llvm.func @snd_event_count(i64) -> i64
  llvm.func @au_from_s16(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @au_sink_pcm(!llvm.ptr) -> !llvm.ptr
  llvm.func @au_pcm_frames(!llvm.ptr) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @au_sine_new(i64, f64, f64) -> !llvm.ptr
  llvm.func @au_sine_run(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @au_pcm_new(i64, i64, i64, i1) -> !llvm.ptr
  llvm.func @au_pcm_data(!llvm.ptr) -> !llvm.ptr
  llvm.func @au_pcm_channels(!llvm.ptr) -> i64
  llvm.func @au_pcm_run(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @au_resampler_new(i64, i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @au_resampler_run(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @au_limiter_new(i64, i64, f64, f64) -> !llvm.ptr
  llvm.func @au_limiter_run(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
  llvm.func @au_iir_new(i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
  llvm.func @au_iir_run(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
  llvm.func @au_upmix(!llvm.ptr, !llvm.ptr, i64, i64)
  llvm.func @au_to_s16(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @audio_graph_new(!llvm.ptr, f64, f64, f64) -> !llvm.ptr
  llvm.func @audio_graph_set_clip(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @audio_chime_graph() -> !llvm.ptr
  llvm.func @audio_graph_free(!llvm.ptr)
  llvm.func @audio_graph_step(!llvm.ptr) -> i64
  llvm.func @audio_graph_sink(!llvm.ptr) -> !llvm.ptr
  llvm.func @audio_play_start(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @audio_play_join(!llvm.ptr) -> i64
  llvm.func @audio_play_stat(!llvm.ptr, i64) -> i64
  llvm.func @audio_play_free(!llvm.ptr)

  //===-- helpers -------------------------------------------------------===//

  func.func private @ldf(%b: !llvm.ptr, %i: i64) -> f32 {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %v = llvm.load %p : !llvm.ptr -> f32
    return %v : f32
  }
  func.func private @ld16(%b: !llvm.ptr, %i: i64) -> i16 {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %v = llvm.load %p : !llvm.ptr -> i16
    return %v : i16
  }
  func.func private @near(%a: f64, %b: f64, %tol: f64) -> i1 {
    %d = arith.subf %a, %b : f64
    %ad = math.absf %d : f64
    %ok = arith.cmpf ole, %ad, %tol : f64
    return %ok : i1
  }
  func.func private @put_scaled(%v: f64) {
    %mega = arith.constant 1.0e6 : f64
    %x = arith.mulf %v, %mega : f64
    %i = arith.fptosi %x : f64 to i64
    llvm.call @putu64(%i) : (i64) -> ()
    return
  }
  func.func private @put_str_u(%m: !llvm.ptr, %v: i64) {
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%v) : (i64) -> ()
    return
  }
  // Amplitude of the component at freq Hz in n samples at 48 kHz:
  // (2 / n) |sum x e^(-i w k)|.
  func.func private @component(%x: !llvm.ptr, %n: i64, %freq: f64) -> f64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zero = arith.constant 0.0 : f64
    %two = arith.constant 2.0 : f64
    %twopi = arith.constant 6.283185307179586 : f64
    %rate = arith.constant 48000.0 : f64
    %wf = arith.mulf %twopi, %freq : f64
    %w = arith.divf %wf, %rate : f64
    %r:2 = scf.for %k = %c0 to %n step %c1 iter_args(%re = %zero, %im = %zero) -> (f64, f64) : i64 {
      %v32 = func.call @ldf(%x, %k) : (!llvm.ptr, i64) -> f32
      %v = arith.extf %v32 : f32 to f64
      %kf = arith.sitofp %k : i64 to f64
      %ph = arith.mulf %w, %kf : f64
      %cs = math.cos %ph : f64
      %sn = math.sin %ph : f64
      %vc = arith.mulf %v, %cs : f64
      %vs = arith.mulf %v, %sn : f64
      %re1 = arith.addf %re, %vc : f64
      %im1 = arith.addf %im, %vs : f64
      scf.yield %re1, %im1 : f64, f64
    }
    %re2 = arith.mulf %r#0, %r#0 : f64
    %im2 = arith.mulf %r#1, %r#1 : f64
    %s = arith.addf %re2, %im2 : f64
    %m = math.sqrt %s : f64
    %nf = arith.sitofp %n : i64 to f64
    %m2 = arith.mulf %m, %two : f64
    %a = arith.divf %m2, %nf : f64
    return %a : f64
  }
  func.func private @mean_square(%x: !llvm.ptr, %n: i64) -> f64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zero = arith.constant 0.0 : f64
    %s = scf.for %k = %c0 to %n step %c1 iter_args(%acc = %zero) -> (f64) : i64 {
      %v32 = func.call @ldf(%x, %k) : (!llvm.ptr, i64) -> f32
      %v = arith.extf %v32 : f32 to f64
      %vv = arith.mulf %v, %v : f64
      %a1 = arith.addf %acc, %vv : f64
      scf.yield %a1 : f64
    }
    %nf = arith.sitofp %n : i64 to f64
    %m = arith.divf %s, %nf : f64
    return %m : f64
  }
  //===-- graph ---------------------------------------------------------===//

  func.func @test_audio_graph_step() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 11 : i64
    %g = llvm.call @audio_chime_graph() : () -> !llvm.ptr
    %gi = llvm.ptrtoint %g : !llvm.ptr to i64
    %none = arith.cmpi eq, %gi, %c0 : i64
    cf.cond_br %none, ^ret(%c1 : i64), ^layout
  ^layout:
    // The shared-buffer plan of audio.sdf (build/out/gen/audio_sdf.mlir).
    %sbg = llvm.mlir.addressof @audio_sdf_scratch_bytes : !llvm.ptr
    %sb = llvm.load %sbg : !llvm.ptr -> i64
    %wsb = arith.constant 23040 : i64
    %lok = arith.cmpi eq, %sb, %wsb : i64
    cf.cond_br %lok, ^run, ^fail(%c2 : i64)
  ^run:
    // Period 0 (resampler warm-up) is skipped; periods 1..25 = 0.5 s.
    %n = arith.constant 24000 : i64
    %nb = arith.constant 96000 : i64
    %period = arith.constant 960 : i64
    %periods = arith.constant 26 : i64
    %left = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
    %sink = llvm.call @audio_graph_sink(%g) : (!llvm.ptr) -> !llvm.ptr
    %pcm = llvm.call @au_sink_pcm(%sink) : (!llvm.ptr) -> !llvm.ptr
    %bad:2 = scf.for %s = %c0 to %periods step %c1 iter_args(%fb = %c0, %cb = %c0) -> (i64, i64) : i64 {
      %f = llvm.call @audio_graph_step(%g) : (!llvm.ptr) -> i64
      %fne = arith.cmpi ne, %f, %c9 : i64
      %finc = arith.extui %fne : i1 to i64
      %fb1 = arith.addi %fb, %finc : i64
      %keep = arith.cmpi sgt, %s, %c0 : i64
      %cb1 = scf.for %j = %c0 to %period step %c1 iter_args(%acc = %cb) -> (i64) : i64 {
        %j2 = arith.muli %j, %c2 : i64
        %j21 = arith.addi %j2, %c1 : i64
        %l = func.call @ld16(%pcm, %j2) : (!llvm.ptr, i64) -> i16
        %r = func.call @ld16(%pcm, %j21) : (!llvm.ptr, i64) -> i16
        scf.if %keep {
          %s1 = arith.subi %s, %c1 : i64
          %base = arith.muli %s1, %period : i64
          %at = arith.addi %base, %j : i64
          %dst = llvm.getelementptr %left[%at] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          %lp = llvm.getelementptr %pcm[%j2] : (!llvm.ptr, i64) -> !llvm.ptr, i16
          llvm.call @au_from_s16(%lp, %dst, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        }
        %ne = arith.cmpi ne, %l, %r : i16
        %inc = arith.extui %ne : i1 to i64
        %a1 = arith.addi %acc, %inc : i64
        scf.yield %a1 : i64
      }
      scf.yield %fb1, %cb1 : i64, i64
    }
    %fok = arith.cmpi eq, %bad#0, %c0 : i64
    %cok = arith.cmpi eq, %bad#1, %c0 : i64
    %rok = arith.andi %fok, %cok : i1
    cf.cond_br %rok, ^spectrum, ^fail2(%left, %c3 : !llvm.ptr, i64)
  ^spectrum:
    %f1k = arith.constant 1000.0 : f64
    %f440 = arith.constant 440.0 : f64
    %a1k = func.call @component(%left, %n, %f1k) : (!llvm.ptr, i64, f64) -> f64
    %a440 = func.call @component(%left, %n, %f440) : (!llvm.ptr, i64, f64) -> f64
    %ms = func.call @mean_square(%left, %n) : (!llvm.ptr, i64) -> f64
    // Energy outside the two tones: mean(x^2) - (A1^2 + A2^2) / 2.
    %p1 = arith.mulf %a1k, %a1k : f64
    %p2 = arith.mulf %a440, %a440 : f64
    %p12 = arith.addf %p1, %p2 : f64
    %half = arith.constant 0.5 : f64
    %ptone = arith.mulf %p12, %half : f64
    %rest0 = arith.subf %ms, %ptone : f64
    %rest = math.absf %rest0 : f64
    %m = llvm.mlir.addressof @msg_graph : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    func.call @put_scaled(%a1k) : (f64) -> ()
    %m2 = llvm.mlir.addressof @msg_440 : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    func.call @put_scaled(%a440) : (f64) -> ()
    %m3 = llvm.mlir.addressof @msg_rest : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    func.call @put_scaled(%rest) : (f64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    %w1 = arith.constant 0.4 : f64
    %w2 = arith.constant 0.2 : f64
    %t1 = arith.constant 0.004 : f64
    %t2 = arith.constant 0.004 : f64
    %ok1 = func.call @near(%a1k, %w1, %t1) : (f64, f64, f64) -> i1
    %ok2 = func.call @near(%a440, %w2, %t2) : (f64, f64, f64) -> i1
    // Other content below 1% of the signal power (0.1).
    %lim = arith.constant 1.0e-3 : f64
    %ok3 = arith.cmpf olt, %rest, %lim : f64
    %ok12 = arith.andi %ok1, %ok2 : i1
    %r0 = arith.select %ok3, %c0, %c6 : i64
    %r1 = arith.select %ok12, %r0, %c4 : i64
    cf.br ^fail2(%left, %r1 : !llvm.ptr, i64)
  ^fail2(%buf: !llvm.ptr, %code: i64):
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    cf.br ^fail(%code : i64)
  ^fail(%fc: i64):
    llvm.call @audio_graph_free(%g) : (!llvm.ptr) -> ()
    cf.br ^ret(%fc : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  //===-- fusion and modes ----------------------------------------------===//

  // A looping 22050 Hz clip of 2205 frames (44 cycles of 440 Hz at
  // amplitude 0.5) with ch channels, channel 1 at half amplitude; null
  // without memory.
  func.func private @sine_clip(%ch: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %frames = arith.constant 2205 : i64
    %bytes = arith.constant 8820 : i64
    %rate = arith.constant 22050 : i64
    %f = arith.constant 440.0 : f64
    %amp = arith.constant 0.5 : f64
    %half = arith.constant 0.5 : f32
    %null = llvm.mlir.zero : !llvm.ptr
    %clip = llvm.call @au_pcm_new(%frames, %ch, %rate, %true) : (i64, i64, i64, i1) -> !llvm.ptr
    %osc = llvm.call @au_sine_new(%rate, %f, %amp) : (i64, f64, f64) -> !llvm.ptr
    %tmp = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %n0 = llvm.icmp "eq" %clip, %null : !llvm.ptr
    %n1 = llvm.icmp "eq" %osc, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %tmp, %null : !llvm.ptr
    %n01 = arith.ori %n0, %n1 : i1
    %none = arith.ori %n01, %n2 : i1
    %r = scf.if %none -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      llvm.call @au_sine_run(%osc, %tmp, %frames) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %d = llvm.call @au_pcm_data(%clip) : (!llvm.ptr) -> !llvm.ptr
      scf.for %i = %c0 to %frames step %c1 : i64 {
        %x = func.call @ldf(%tmp, %i) : (!llvm.ptr, i64) -> f32
        %y = arith.mulf %x, %half : f32
        %base = arith.muli %i, %ch : i64
        scf.for %c = %c0 to %ch step %c1 : i64 {
          %first = arith.cmpi eq, %c, %c0 : i64
          %v = arith.select %first, %x, %y : f32
          %k = arith.addi %base, %c : i64
          %p = llvm.getelementptr %d[%k] : (!llvm.ptr, i64) -> !llvm.ptr, f32
          llvm.store %v, %p : f32, !llvm.ptr
        }
      }
      scf.yield %clip : !llvm.ptr
    }
    func.call @freep(%osc) : (!llvm.ptr) -> ()
    func.call @freep(%tmp) : (!llvm.ptr) -> ()
    scf.if %none {
      func.call @freep(%clip) : (!llvm.ptr) -> ()
    }
    return %r : !llvm.ptr
  }

  func.func private @freep(%p: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %p, %null : !llvm.ptr
    scf.if %has {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }

  // dst = a + g b, one sample at a time: the unfused mix node.
  func.func private @ref_mix(%dst: !llvm.ptr, %a: !llvm.ptr, %b: !llvm.ptr, %n: i64, %g: f32) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %x = func.call @ldf(%a, %i) : (!llvm.ptr, i64) -> f32
      %y = func.call @ldf(%b, %i) : (!llvm.ptr, i64) -> f32
      %gy = arith.mulf %y, %g : f32
      %s = arith.addf %x, %gy : f32
      %p = llvm.getelementptr %dst[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      llvm.store %s, %p : f32, !llvm.ptr
    }
    return
  }

  // One period of the unfused graph into ref16 (1920 S16): the node
  // sequence the fused kernels replace, for a clip of ch channels.  w is a
  // work area of 5 x 1920 f32.
  func.func private @ref_period(%tone: !llvm.ptr, %clip: !llvm.ptr, %rs: !llvm.ptr, %ch: i64, %w: !llvm.ptr, %ref16: !llvm.ptr, %lim: !llvm.ptr, %lim2: !llvm.ptr, %hp: !llvm.ptr, %hp2: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %n = arith.constant 960 : i64
    %n2 = arith.constant 1920 : i64
    %n4 = arith.constant 3840 : i64
    %n6 = arith.constant 5760 : i64
    %n8 = arith.constant 7680 : i64
    %blk = arith.constant 147 : i64
    %out = arith.constant 320 : i64
    %gain = arith.constant 0.5 : f32
    %tb = llvm.getelementptr %w[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %cb = llvm.getelementptr %w[%n2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %rb = llvm.getelementptr %w[%n4] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %mb = llvm.getelementptr %w[%n6] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %sb = llvm.getelementptr %w[%n8] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    llvm.call @au_sine_run(%tone, %tb, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    scf.for %k = %c0 to %c3 step %c1 : i64 {
      %got = llvm.call @au_pcm_run(%clip, %cb, %blk) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %o0 = arith.muli %k, %out : i64
      %o = arith.muli %o0, %ch : i64
      %dst = llvm.getelementptr %rb[%o] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %made = llvm.call @au_resampler_run(%rs, %cb, %blk, %dst, %out) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    }
    %mono = arith.cmpi eq, %ch, %c1 : i64
    scf.if %mono {
      func.call @ref_mix(%mb, %tb, %rb, %n, %gain) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, f32) -> ()
      llvm.call @au_iir_run(%hp, %mb, %mb, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      llvm.call @au_limiter_run(%lim, %mb, %mb, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      llvm.call @au_upmix(%mb, %sb, %n, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %cl = llvm.call @au_to_s16(%sb, %ref16, %n2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    } else {
      llvm.call @au_upmix(%tb, %sb, %n, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      func.call @ref_mix(%mb, %sb, %rb, %n2, %gain) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, f32) -> ()
      llvm.call @au_iir_run(%hp2, %mb, %mb, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      llvm.call @au_limiter_run(%lim2, %mb, %mb, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      %cl = llvm.call @au_to_s16(%mb, %ref16, %n2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    }
    return
  }

  func.func @test_audio_graph_modes() -> i64 attributes {test.pure} {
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
    %c20 = arith.constant 20 : i64
    %q5 = arith.constant 5 : i64
    %look = arith.constant 96 : i64
    %ceil = arith.constant 0.89125093813374556 : f64
    %rel = arith.constant 2400.0 : f64
    %c960 = arith.constant 960 : i64
    %ebusy = arith.constant -16 : i64
    %einval = arith.constant -22 : i64
    %rate = arith.constant 48000 : i64
    %clip_rate = arith.constant 22050 : i64
    %blk = arith.constant 147 : i64
    %pcm_bytes = arith.constant 3840 : i64
    %w_bytes = arith.constant 38400 : i64
    %tone_hz = arith.constant 1000.0 : f64
    %amp = arith.constant 0.4 : f64
    %gain = arith.constant 0.5 : f64
    %null = llvm.mlir.zero : !llvm.ptr
    %a = func.call @sine_clip(%c1) : (i64) -> !llvm.ptr
    %g = llvm.call @audio_graph_new(%a, %tone_hz, %amp, %gain) : (!llvm.ptr, f64, f64, f64) -> !llvm.ptr
    %gnone = llvm.icmp "eq" %g, %null : !llvm.ptr
    cf.cond_br %gnone, ^nograph(%a : !llvm.ptr), ^run
  ^nograph(%orphan: !llvm.ptr):
    func.call @freep(%orphan) : (!llvm.ptr) -> ()
    return %c1 : i64
  ^run:
    %tone = llvm.call @au_sine_new(%rate, %tone_hz, %amp) : (i64, f64, f64) -> !llvm.ptr
    %clip0 = func.call @sine_clip(%c1) : (i64) -> !llvm.ptr
    %rs0 = llvm.call @au_resampler_new(%clip_rate, %rate, %c1, %blk, %q5) : (i64, i64, i64, i64, i64) -> !llvm.ptr
    %lim = llvm.call @au_limiter_new(%c1, %look, %ceil, %rel) : (i64, i64, f64, f64) -> !llvm.ptr
    %lim2 = llvm.call @au_limiter_new(%c2, %look, %ceil, %rel) : (i64, i64, f64, f64) -> !llvm.ptr
    // The graph's subsonic high-passes: 8th-order Butterworth at 30 Hz.
    %hp_f0 = arith.constant 30.0 : f64
    %hp_blk = arith.constant 40 : i64
    %hp_ripple = arith.constant 0.0 : f64
    %hp = llvm.call @au_iir_new(%c1, %c8, %rate, %hp_f0, %hp_ripple, %c1, %hp_blk, %c960) : (i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
    %hp2 = llvm.call @au_iir_new(%c1, %c8, %rate, %hp_f0, %hp_ripple, %c2, %hp_blk, %c960) : (i64, i64, i64, f64, f64, i64, i64, i64) -> !llvm.ptr
    %firings = arith.constant 11 : i64
    %w = llvm.call @alloc_zeroed(%w_bytes) : (i64) -> !llvm.ptr
    %ref16 = llvm.call @alloc_zeroed(%pcm_bytes) : (i64) -> !llvm.ptr
    %sink = llvm.call @audio_graph_sink(%g) : (!llvm.ptr) -> !llvm.ptr
    %pcm = llvm.call @au_sink_pcm(%sink) : (!llvm.ptr) -> !llvm.ptr
    %scratch0 = layout.load %g, @audio_graph::@scratch : !llvm.ptr -> !llvm.ptr
    %res:4 = scf.for %p = %c0 to %c20 step %c1 iter_args(%acc = %c0, %clip = %clip0, %rs = %rs0, %ch = %c1) -> (i64, !llvm.ptr, !llvm.ptr, i64) : i64 {
      %swap = arith.cmpi eq, %p, %c10 : i64
      %st:4 = scf.if %swap -> (i64, !llvm.ptr, !llvm.ptr, i64) {
        %b = func.call @sine_clip(%c2) : (i64) -> !llvm.ptr
        %r1 = llvm.call @audio_graph_set_clip(%g, %b, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %a1 = llvm.call @t_expect_eq(%acc, %r1, %c0, %c2) : (i64, i64, i64, i64) -> i64
        %b2 = func.call @sine_clip(%c2) : (i64) -> !llvm.ptr
        %r2 = llvm.call @audio_graph_set_clip(%g, %b2, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %a2 = llvm.call @t_expect_eq(%a1, %r2, %ebusy, %c3) : (i64, i64, i64, i64) -> i64
        func.call @freep(%b2) : (!llvm.ptr) -> ()
        %r3 = llvm.call @audio_graph_set_clip(%g, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %a3 = llvm.call @t_expect_eq(%a2, %r3, %einval, %c4) : (i64, i64, i64, i64) -> i64
        func.call @freep(%clip) : (!llvm.ptr) -> ()
        func.call @freep(%rs) : (!llvm.ptr) -> ()
        %nclip = func.call @sine_clip(%c2) : (i64) -> !llvm.ptr
        %nrs = llvm.call @au_resampler_new(%clip_rate, %rate, %c2, %blk, %q5) : (i64, i64, i64, i64, i64) -> !llvm.ptr
        scf.yield %a3, %nclip, %nrs, %c2 : i64, !llvm.ptr, !llvm.ptr, i64
      } else {
        scf.yield %acc, %clip, %rs, %ch : i64, !llvm.ptr, !llvm.ptr, i64
      }
      %f = llvm.call @audio_graph_step(%g) : (!llvm.ptr) -> i64
      %a4 = llvm.call @t_expect_eq(%st#0, %f, %firings, %c5) : (i64, i64, i64, i64) -> i64
      func.call @ref_period(%tone, %st#1, %st#2, %st#3, %w, %ref16, %lim, %lim2, %hp, %hp2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %same = llvm.call @t_memeq(%pcm, %ref16, %pcm_bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %a5 = llvm.call @t_expect(%a4, %same, %c6) : (i64, i1, i64) -> i64
      scf.yield %a5, %st#1, %st#2, %st#3 : i64, !llvm.ptr, !llvm.ptr, i64
    }
    %mode = layout.load %g, @audio_graph::@mode : !llvm.ptr -> i64
    %a6 = llvm.call @t_expect_eq(%res#0, %mode, %c1, %c7) : (i64, i64, i64, i64) -> i64
    %scratch1 = layout.load %g, @audio_graph::@scratch : !llvm.ptr -> !llvm.ptr
    %ss = llvm.icmp "eq" %scratch1, %scratch0 : !llvm.ptr
    %nowclip = layout.load %g, @audio_graph::@clip : !llvm.ptr -> !llvm.ptr
    %nch = llvm.call @au_pcm_channels(%nowclip) : (!llvm.ptr) -> i64
    %st2 = arith.cmpi eq, %nch, %c2 : i64
    %ok8 = arith.andi %ss, %st2 : i1
    %a7 = llvm.call @t_expect(%a6, %ok8, %c8) : (i64, i1, i64) -> i64
    %ret = layout.load %g, @audio_graph::@retired : !llvm.ptr -> !llvm.ptr
    %rnone = llvm.icmp "eq" %ret, %null : !llvm.ptr
    %rclip = scf.if %rnone -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      %x = layout.load %ret, @audio_swap::@clip : !llvm.ptr -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    }
    %kept = llvm.icmp "eq" %rclip, %a : !llvm.ptr
    %a8 = llvm.call @t_expect(%a7, %kept, %c9) : (i64, i1, i64) -> i64
    // The last period is stereo: some frame has left != right.
    %diff = scf.for %j = %c0 to %c960 step %c1 iter_args(%d = %c0) -> (i64) : i64 {
      %l2 = arith.muli %j, %c2 : i64
      %r2 = arith.addi %l2, %c1 : i64
      %l = func.call @ld16(%pcm, %l2) : (!llvm.ptr, i64) -> i16
      %r = func.call @ld16(%pcm, %r2) : (!llvm.ptr, i64) -> i16
      %ne = arith.cmpi ne, %l, %r : i16
      %inc = arith.extui %ne : i1 to i64
      %d1 = arith.addi %d, %inc : i64
      scf.yield %d1 : i64
    }
    %stereo = arith.cmpi sgt, %diff, %c0 : i64
    %a9 = llvm.call @t_expect(%a8, %stereo, %c11) : (i64, i1, i64) -> i64
    func.call @freep(%tone) : (!llvm.ptr) -> ()
    func.call @freep(%lim) : (!llvm.ptr) -> ()
    func.call @freep(%lim2) : (!llvm.ptr) -> ()
    func.call @freep(%hp) : (!llvm.ptr) -> ()
    func.call @freep(%hp2) : (!llvm.ptr) -> ()
    func.call @freep(%res#1) : (!llvm.ptr) -> ()
    func.call @freep(%res#2) : (!llvm.ptr) -> ()
    func.call @freep(%w) : (!llvm.ptr) -> ()
    func.call @freep(%ref16) : (!llvm.ptr) -> ()
    llvm.call @audio_graph_free(%g) : (!llvm.ptr) -> ()
    return %a9 : i64
  }

  //===-- device --------------------------------------------------------===//

  // Prints a player's statistics after `msg`.
  func.func private @report(%msg: !llvm.ptr, %p: !llvm.ptr, %spin_ms: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %k = arith.constant 1000 : i64
    %s0 = llvm.call @audio_play_stat(%p, %c0) : (!llvm.ptr, i64) -> i64
    %s1 = llvm.call @audio_play_stat(%p, %c1) : (!llvm.ptr, i64) -> i64
    %s2 = llvm.call @audio_play_stat(%p, %c2) : (!llvm.ptr, i64) -> i64
    %s3 = llvm.call @audio_play_stat(%p, %c3) : (!llvm.ptr, i64) -> i64
    %s4 = llvm.call @audio_play_stat(%p, %c4) : (!llvm.ptr, i64) -> i64
    %s5 = llvm.call @audio_play_stat(%p, %c5) : (!llvm.ptr, i64) -> i64
    func.call @put_str_u(%msg, %s0) : (!llvm.ptr, i64) -> ()
    %m1 = llvm.mlir.addressof @msg_periods : !llvm.ptr
    func.call @put_str_u(%m1, %s3) : (!llvm.ptr, i64) -> ()
    %m2 = llvm.mlir.addressof @msg_under : !llvm.ptr
    func.call @put_str_u(%m2, %s4) : (!llvm.ptr, i64) -> ()
    %m3 = llvm.mlir.addressof @msg_wake : !llvm.ptr
    %u1 = arith.divui %s1, %k : i64
    func.call @put_str_u(%m3, %u1) : (!llvm.ptr, i64) -> ()
    %m4 = llvm.mlir.addressof @msg_step : !llvm.ptr
    %u2 = arith.divui %s2, %k : i64
    func.call @put_str_u(%m4, %u2) : (!llvm.ptr, i64) -> ()
    %m5 = llvm.mlir.addressof @msg_dev : !llvm.ptr
    %u5 = arith.divui %s5, %k : i64
    func.call @put_str_u(%m5, %u5) : (!llvm.ptr, i64) -> ()
    %spun = arith.cmpi ne, %spin_ms, %c0 : i64
    scf.if %spun {
      %m6 = llvm.mlir.addressof @msg_spin : !llvm.ptr
      func.call @put_str_u(%m6, %spin_ms) : (!llvm.ptr, i64) -> ()
    }
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  // Plays the test graph for `periods` 20 ms periods (5 ms budget each).
  // Returns (0|failure code, player or null).
  func.func private @play(%g: !llvm.ptr, %periods: i64) -> (i64, !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %budget = arith.constant 5000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %s = llvm.call @audio_play_start(%g, %periods, %budget, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %sok = arith.cmpi eq, %s, %c0 : i64
    cf.cond_br %sok, ^join, ^ret(%c1, %null : i64, !llvm.ptr)
  ^join:
    %p = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %j = llvm.call @audio_play_join(%p) : (!llvm.ptr) -> i64
    %jok = arith.cmpi eq, %j, %c0 : i64
    %rendered = llvm.call @audio_play_stat(%p, %c0) : (!llvm.ptr, i64) -> i64
    %done = llvm.call @audio_play_stat(%p, %c3) : (!llvm.ptr, i64) -> i64
    %rok = arith.cmpi eq, %rendered, %periods : i64
    %dok = arith.cmpi eq, %done, %periods : i64
    %e0 = arith.select %dok, %c0, %c4 : i64
    %e1 = arith.select %rok, %e0, %c3 : i64
    %e = arith.select %jok, %e1, %c2 : i64
    cf.br ^ret(%e, %p : i64, !llvm.ptr)
  ^ret(%r: i64, %pp: !llvm.ptr):
    return %r, %pp : i64, !llvm.ptr
  }

  func.func @test_audio_mix_play() -> i64 attributes {test.cases = "audio,audio-net,devices,iommu,iommu-fs,snd,snd-ctls,video,viommu"} {
    %c0 = arith.constant 0 : i64
    %c10 = arith.constant 10 : i64
    %avail = llvm.call @snd_available() : () -> i1
    cf.cond_br %avail, ^build, ^nosnd
  ^nosnd:
    %why = llvm.mlir.addressof @skip_nosnd : !llvm.ptr
    %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %skipped : i64
  ^build:
    %g = llvm.call @audio_chime_graph() : () -> !llvm.ptr
    %gi = llvm.ptrtoint %g : !llvm.ptr to i64
    %none = arith.cmpi eq, %gi, %c0 : i64
    cf.cond_br %none, ^ret(%c10 : i64), ^play
  ^play:
    %periods = arith.constant 100 : i64
    %e, %p = func.call @play(%g, %periods) : (!llvm.ptr, i64) -> (i64, !llvm.ptr)
    %pi = llvm.ptrtoint %p : !llvm.ptr to i64
    %has = arith.cmpi ne, %pi, %c0 : i64
    scf.if %has {
      %m = llvm.mlir.addressof @msg_mix : !llvm.ptr
      func.call @report(%m, %p, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      llvm.call @audio_play_free(%p) : (!llvm.ptr) -> ()
    }
    llvm.call @audio_graph_free(%g) : (!llvm.ptr) -> ()
    cf.br ^ret(%e : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // Spins until @spin_until; returns its own CPU time.
  func.func private @spinner(%unused: !llvm.ptr) -> i64 {
    %g = llvm.mlir.addressof @spin_until : !llvm.ptr
    %end = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    scf.while : () -> () {
      %now = llvm.call @monotonic_ns() : () -> i64
      %more = arith.cmpi slt, %now, %end : i64
      scf.condition(%more)
    } do {
      native.pause
      scf.yield
    }
    %me = llvm.call @sched_current() : () -> !llvm.ptr
    %rt = llvm.call @t_runtime_ns(%me) : (!llvm.ptr) -> i64
    return %rt : i64
  }

  func.func @test_audio_deadline_saturated() -> i64 attributes {test.exclusive, test.cases = "audio,audio-net,devices,iommu,iommu-fs,snd,snd-ctls,video,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %avail = llvm.call @snd_available() : () -> i1
    cf.cond_br %avail, ^build, ^nosnd
  ^nosnd:
    %why = llvm.mlir.addressof @skip_nosnd : !llvm.ptr
    %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %skipped : i64
  ^build:
    %g = llvm.call @audio_chime_graph() : () -> !llvm.ptr
    %gi = llvm.ptrtoint %g : !llvm.ptr to i64
    %none = arith.cmpi eq, %gi, %c0 : i64
    cf.cond_br %none, ^ret(%c10 : i64), ^spin
  ^spin:
    %xr0 = llvm.call @snd_event_count(%c3) : (i64) -> i64
    %cc = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %cpus = llvm.load %cc : !llvm.ptr -> i64
    %k = arith.muli %cpus, %c2 : i64
    %tb = arith.muli %k, %c8 : i64
    %tasks = llvm.call @alloc_zeroed(%tb) : (i64) -> !llvm.ptr
    // Host steal and interrupt time (lost), and steal alone, of every CPU
    // from here (test/sched/hoststeal.mlir).
    %maxc = layout.constant @MAX_CPUS
    %lost0 = llvm.alloca %maxc x i64 : (i64) -> !llvm.ptr
    %steal0 = llvm.alloca %maxc x i64 : (i64) -> !llvm.ptr
    %true = arith.constant true
    %false = arith.constant false
    llvm.call @t_snap(%lost0, %true) : (!llvm.ptr, i1) -> ()
    llvm.call @t_snap(%steal0, %false) : (!llvm.ptr, i1) -> ()
    %su = llvm.mlir.addressof @spin_until : !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    %dur = arith.constant 1700000000 : i64
    %end = arith.addi %now, %dur : i64
    llvm.store %end, %su atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    scf.for %i = %c0 to %k step %c1 : i64 {
      %t = work.spawn @spinner(%z) batch
      %s = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %s : !llvm.ptr, !llvm.ptr
    }
    // 1.5 s of audio while the spinners own every CPU.
    %periods = arith.constant 75 : i64
    %e, %p = func.call @play(%g, %periods) : (!llvm.ptr, i64) -> (i64, !llvm.ptr)
    %spun = scf.for %i = %c0 to %k step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %s = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %s : !llvm.ptr -> !llvm.ptr
      %r = work.join %t
      %a1 = arith.addi %acc, %r : i64
      scf.yield %a1 : i64
    }
    llvm.call @free(%tasks) : (!llvm.ptr) -> ()
    %xr1 = llvm.call @snd_event_count(%c3) : (i64) -> i64
    %million = arith.constant 1000000 : i64
    %spin_ms = arith.divui %spun, %million : i64
    // The spinners ran on every CPU to the end: their steal is current.
    %lost = llvm.call @t_since_sum(%lost0, %true) : (!llvm.ptr, i1) -> i64
    %smax = llvm.call @t_since_max(%steal0, %false) : (!llvm.ptr, i1) -> i64
    %lost_ms = arith.divui %lost, %million : i64
    %pi = llvm.ptrtoint %p : !llvm.ptr to i64
    %has = arith.cmpi ne, %pi, %c0 : i64
    cf.cond_br %has, ^check, ^done(%e : i64)
  ^check:
    %m = llvm.mlir.addressof @msg_sat : !llvm.ptr
    func.call @report(%m, %p, %spin_ms) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %mh = llvm.mlir.addressof @msg_host : !llvm.ptr
    %k1000 = arith.constant 1000 : i64
    %smax_us = arith.divui %smax, %k1000 : i64
    func.call @put_str_u(%mh, %smax_us) : (!llvm.ptr, i64) -> ()
    %ml = llvm.mlir.addressof @msg_lost : !llvm.ptr
    func.call @put_str_u(%ml, %lost_ms) : (!llvm.ptr, i64) -> ()
    %nlh = arith.constant 10 : i8
    llvm.call @putc(%nlh) : (i8) -> ()
    %under = llvm.call @audio_play_stat(%p, %c4) : (!llvm.ptr, i64) -> i64
    %wake = llvm.call @audio_play_stat(%p, %c1) : (!llvm.ptr, i64) -> i64
    %dev = llvm.call @audio_play_stat(%p, %c5) : (!llvm.ptr, i64) -> i64
    llvm.call @audio_play_free(%p) : (!llvm.ptr) -> ()
    // The spinners really saturated the machine: at least 80% of
    // cpu_count x 1.7 s of CPU time.
    %cap_ms = arith.constant 1360 : i64
    %want_ms = arith.muli %cpus, %cap_ms : i64
    %sat = arith.cmpi uge, %spin_ms, %want_ms : i64
    %u0 = arith.cmpi eq, %under, %c0 : i64
    %x0 = arith.cmpi eq, %xr1, %xr0 : i64
    // Wake-up within 5 ms of the period time; no gap between device
    // completions longer than three periods (lateness <= 40 ms: QEMU's
    // audio timer may hand over two periods at once; the 80 ms queue
    // absorbs that).
    %wlim = arith.constant 5000000 : i64
    %dlim = arith.constant 40000000 : i64
    %wok = arith.cmpi sle, %wake, %wlim : i64
    %dok = arith.cmpi sle, %dev, %dlim : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c11 = arith.constant 11 : i64
    %r0 = arith.select %sat, %c0, %c11 : i64
    %r1 = arith.select %dok, %r0, %c9 : i64
    %r2 = arith.select %wok, %r1, %c8 : i64
    %r3 = arith.select %x0, %r2, %c7 : i64
    %r4 = arith.select %u0, %r3, %c6 : i64
    %ok0 = arith.cmpi eq, %e, %c0 : i64
    %r = arith.select %ok0, %r4, %e : i64
    cf.br ^done(%r : i64)
  ^done(%dr: i64):
    llvm.call @audio_graph_free(%g) : (!llvm.ptr) -> ()
    cf.br ^ret(%dr : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // The 440 Hz test clip as stereo with a constant-sum pan: 1.25 x, 0.75 x.
  func.func private @panned_clip() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %true = arith.constant true
    %rate = arith.constant 22050 : i64
    %gl = arith.constant 1.25 : f32
    %gr = arith.constant 0.75 : f32
    %mono = func.call @sine_clip(%c1) : (i64) -> !llvm.ptr
    %frames = llvm.call @au_pcm_frames(%mono) : (!llvm.ptr) -> i64
    %st = llvm.call @au_pcm_new(%frames, %c2, %rate, %true) : (i64, i64, i64, i1) -> !llvm.ptr
    %src = llvm.call @au_pcm_data(%mono) : (!llvm.ptr) -> !llvm.ptr
    %dst = llvm.call @au_pcm_data(%st) : (!llvm.ptr) -> !llvm.ptr
    scf.for %i = %c0 to %frames step %c1 : i64 {
      %x = func.call @ldf(%src, %i) : (!llvm.ptr, i64) -> f32
      %l = arith.mulf %x, %gl : f32
      %r = arith.mulf %x, %gr : f32
      %li = arith.muli %i, %c2 : i64
      %ri = arith.addi %li, %c1 : i64
      %lp = llvm.getelementptr %dst[%li] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %rp = llvm.getelementptr %dst[%ri] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      llvm.store %l, %lp : f32, !llvm.ptr
      llvm.store %r, %rp : f32, !llvm.ptr
    }
    func.call @freep(%mono) : (!llvm.ptr) -> ()
    return %st : !llvm.ptr
  }

  func.func @test_audio_graph_carry() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %c30 = arith.constant 30 : i64
    %period = arith.constant 960 : i64
    %tone_hz = arith.constant 1000.0 : f64
    %amp = arith.constant 0.4 : f64
    %gain = arith.constant 0.4 : f64
    %ca = func.call @sine_clip(%c1) : (i64) -> !llvm.ptr
    %cb = func.call @sine_clip(%c1) : (i64) -> !llvm.ptr
    %ga = llvm.call @audio_graph_new(%ca, %tone_hz, %amp, %gain) : (!llvm.ptr, f64, f64, f64) -> !llvm.ptr
    %gb = llvm.call @audio_graph_new(%cb, %tone_hz, %amp, %gain) : (!llvm.ptr, f64, f64, f64) -> !llvm.ptr
    %ka = llvm.call @audio_graph_sink(%ga) : (!llvm.ptr) -> !llvm.ptr
    %kb = llvm.call @audio_graph_sink(%gb) : (!llvm.ptr) -> !llvm.ptr
    %pa = llvm.call @au_sink_pcm(%ka) : (!llvm.ptr) -> !llvm.ptr
    %pb = llvm.call @au_sink_pcm(%kb) : (!llvm.ptr) -> !llvm.ptr
    %res:3 = scf.for %p = %c0 to %c30 step %c1 iter_args(%worst = %c0, %diff = %c0, %err = %c0) -> (i64, i64, i64) : i64 {
      %swap = arith.cmpi eq, %p, %c10 : i64
      %e0 = scf.if %swap -> (i64) {
        %st = func.call @panned_clip() : () -> !llvm.ptr
        %r = llvm.call @audio_graph_set_clip(%gb, %st, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %r : i64
      } else {
        scf.yield %c0 : i64
      }
      %fa = llvm.call @audio_graph_step(%ga) : (!llvm.ptr) -> i64
      %fb = llvm.call @audio_graph_step(%gb) : (!llvm.ptr) -> i64
      %ba = arith.cmpi slt, %fa, %c0 : i64
      %bb = arith.cmpi slt, %fb, %c0 : i64
      %b0 = arith.cmpi ne, %e0, %c0 : i64
      %bab = arith.ori %ba, %bb : i1
      %bany = arith.ori %bab, %b0 : i1
      %einc = arith.extui %bany : i1 to i64
      %err1 = arith.addi %err, %einc : i64
      %s:2 = scf.for %j = %c0 to %period step %c1 iter_args(%w = %worst, %d = %diff) -> (i64, i64) : i64 {
        %l = arith.muli %j, %c2 : i64
        %r = arith.addi %l, %c1 : i64
        %al = func.call @ld16(%pa, %l) : (!llvm.ptr, i64) -> i16
        %bl = func.call @ld16(%pb, %l) : (!llvm.ptr, i64) -> i16
        %br = func.call @ld16(%pb, %r) : (!llvm.ptr, i64) -> i16
        %a64 = arith.extsi %al : i16 to i64
        %l64 = arith.extsi %bl : i16 to i64
        %r64 = arith.extsi %br : i16 to i64
        // |(l + r) - 2 a| <= 4: the mean within 2 LSB.
        %sum = arith.addi %l64, %r64 : i64
        %a2 = arith.muli %a64, %c2 : i64
        %dd = arith.subi %sum, %a2 : i64
        %nd = arith.subi %c0, %dd : i64
        %ad = arith.maxsi %dd, %nd : i64
        %w1 = arith.maxsi %w, %ad : i64
        %ne = arith.cmpi ne, %l64, %r64 : i64
        %ni = arith.extui %ne : i1 to i64
        %d1 = arith.addi %d, %ni : i64
        scf.yield %w1, %d1 : i64, i64
      }
      scf.yield %s#0, %s#1, %err1 : i64, i64, i64
    }
    %c4 = arith.constant 4 : i64
    %okw = arith.cmpi sle, %res#0, %c4 : i64
    %oke = arith.cmpi eq, %res#2, %c0 : i64
    %ok1 = arith.andi %okw, %oke : i1
    %e1 = llvm.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %ok2 = arith.cmpi sgt, %res#1, %c0 : i64
    %e2 = llvm.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    llvm.call @audio_graph_free(%ga) : (!llvm.ptr) -> ()
    llvm.call @audio_graph_free(%gb) : (!llvm.ptr) -> ()
    return %e2 : i64
  }

  func.func private @empty_task(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    return %c0 : i64
  }

  func.func @test_audio_period_cost() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %n = arith.constant 200 : i64
    %big = arith.constant 9223372036854775807 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %g = llvm.call @audio_chime_graph() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %g, %z : !llvm.ptr
    cf.cond_br %none, ^ret(%c1 : i64), ^warm
  ^warm:
    %wbad = scf.for %i = %c0 to %c10 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %f = llvm.call @audio_graph_step(%g) : (!llvm.ptr) -> i64
      %neg = arith.cmpi slt, %f, %c0 : i64
      %b1 = arith.select %neg, %c1, %b : i64
      scf.yield %b1 : i64
    }
    %st:3 = scf.for %i = %c0 to %n step %c1 iter_args(%mn = %big, %sum = %c0, %b = %wbad) -> (i64, i64, i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %f = llvm.call @audio_graph_step(%g) : (!llvm.ptr) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %d = arith.subi %t1, %t0 : i64
      %mn1 = arith.minsi %mn, %d : i64
      %s1 = arith.addi %sum, %d : i64
      %neg = arith.cmpi slt, %f, %c0 : i64
      %b1 = arith.select %neg, %c1, %b : i64
      scf.yield %mn1, %s1, %b1 : i64, i64, i64
    }
    llvm.call @audio_graph_free(%g) : (!llvm.ptr) -> ()
    %sp:2 = scf.for %i = %c0 to %n step %c1 iter_args(%mn = %big, %sum = %c0) -> (i64, i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %t = work.spawn @empty_task(%z) batch
      %r = work.join %t
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %d = arith.subi %t1, %t0 : i64
      %mn1 = arith.minsi %mn, %d : i64
      %s1 = arith.addi %sum, %d : i64
      scf.yield %mn1, %s1 : i64, i64
    }
    %mean = arith.divui %st#1, %n : i64
    %smean = arith.divui %sp#1, %n : i64
    %m0 = llvm.mlir.addressof @msg_cost : !llvm.ptr
    %m1 = llvm.mlir.addressof @msg_mean : !llvm.ptr
    %m2 = llvm.mlir.addressof @msg_spawn : !llvm.ptr
    func.call @put_str_u(%m0, %st#0) : (!llvm.ptr, i64) -> ()
    func.call @put_str_u(%m1, %mean) : (!llvm.ptr, i64) -> ()
    func.call @put_str_u(%m2, %sp#0) : (!llvm.ptr, i64) -> ()
    func.call @put_str_u(%m1, %smean) : (!llvm.ptr, i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    cf.br ^ret(%st#2 : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
