// Output tap tests (guest/media/sink.mlir audio_peak / audio_tap), run
// after the device tests of mediasched_test.mlir (tests run in name
// order: test_audio_deadline_saturated and test_audio_mix_play play the
// chime graph, 1 kHz at 0.4 plus 440 Hz at 0.2, through the open sink).
// Without virtio-sound nothing was played and the test skips.
//   test_audio_tap  the tap saw at least the 2 s of test_audio_mix_play;
//       the peak over its last 20 ms lies between the 1 kHz tone's 0.4
//       and the mix's 0.6 of full scale; the latest 512 samples, Hann-
//       windowed through fft_r32 (exactly the meter's spectrum), peak in
//       bin 10 or 11 (1 kHz at 48000 / 512 = 93.75 Hz per bin); bad
//       arguments are -EINVAL.
// Returns 0 or the number of the first failed check.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @snd_available() -> i1
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @audio_peak(i64) -> i64
  llvm.func @audio_tap(!llvm.ptr, i64) -> i64
  llvm.func @fft_r32(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.mlir.global internal constant @skip_nosnd("audio: no virtio-sound device\00")
  llvm.mlir.global internal constant @m_tbench("audio tap: put cycles \00")
  llvm.mlir.global internal constant @m_tnl("\0A\00")
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @au_sink_new(i64, i64, i64) -> !llvm.ptr
  llvm.func @au_sink_pcm(!llvm.ptr) -> !llvm.ptr
  llvm.func @au_sink_set_format(!llvm.ptr, i64) -> i64
  llvm.func @au_sink_set_depth(!llvm.ptr, i64) -> i64
  llvm.func @au_sink_open(!llvm.ptr) -> i64
  llvm.func @au_sink_put(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @au_sink_close(!llvm.ptr) -> i64

  func.func @test_audio_tap() -> i64 attributes {test.cases = "audio,audio-net,devices,iommu,iommu-fs,snd,snd-ctls,video,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %n = arith.constant 512 : i64
    %half = arith.constant 256 : i64
    %einval = arith.constant -22 : i64
    %avail = llvm.call @snd_available() : () -> i1
    cf.cond_br %avail, ^run, ^skip
  ^skip:
    %why = llvm.mlir.addressof @skip_nosnd : !llvm.ptr
    %s = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %s : i64
  ^run:
    %nb = arith.muli %n, %c2 : i64
    %buf2 = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
    // n f32 samples, then fft_r32's work area (n/2 complex).
    %c8b = arith.constant 8 : i64
    %cb = arith.muli %n, %c8b : i64
    %cx = llvm.call @alloc_zeroed(%cb) : (i64) -> !llvm.ptr
    %tot = llvm.call @audio_tap(%buf2, %n) : (!llvm.ptr, i64) -> i64
    %played = arith.constant 96000 : i64
    %ok1 = arith.cmpi sge, %tot, %played : i64
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %w = arith.constant 960 : i64
    %pk = llvm.call @audio_peak(%w) : (i64) -> i64
    %lo = arith.constant 12800 : i64
    %hi = arith.constant 19900 : i64
    %p0 = arith.cmpi sge, %pk, %lo : i64
    %p1 = arith.cmpi sle, %pk, %hi : i64
    %ok2 = arith.andi %p0, %p1 : i1
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    // Hann window w[i] = 0.5 - 0.5 cos(2 pi i / n) on the samples.
    %twopi = arith.constant 6.283185307179586 : f64
    %nf = arith.sitofp %n : i64 to f64
    %h05 = arith.constant 0.5 : f64
    %zf = arith.constant 0.0 : f64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %sp = llvm.getelementptr %buf2[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %s16 = llvm.load %sp : !llvm.ptr -> i16
      %sf = arith.sitofp %s16 : i16 to f64
      %if = arith.sitofp %i : i64 to f64
      %ang0 = arith.mulf %twopi, %if : f64
      %ang = arith.divf %ang0, %nf : f64
      %co = math.cos %ang : f64
      %hc = arith.mulf %h05, %co : f64
      %win = arith.subf %h05, %hc : f64
      %v = arith.mulf %sf, %win : f64
      %v32 = arith.truncf %v : f64 to f32
      %re = llvm.getelementptr %cx[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      llvm.store %v32, %re : f32, !llvm.ptr
    }
    %work = llvm.getelementptr %cx[%n] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %rf = llvm.call @fft_r32(%cx, %work, %n, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %ok3 = arith.cmpi eq, %rf, %c0 : i64
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    %best:2 = scf.for %k = %c1 to %half step %c1 iter_args(%bk = %c0, %bp = %zf) -> (i64, f64) : i64 {
      %k2 = arith.muli %k, %c2 : i64
      %re = llvm.getelementptr %cx[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %im = llvm.getelementptr %re[1] : (!llvm.ptr) -> !llvm.ptr, f32
      %a32 = llvm.load %re : !llvm.ptr -> f32
      %b32 = llvm.load %im : !llvm.ptr -> f32
      %a = arith.extf %a32 : f32 to f64
      %b = arith.extf %b32 : f32 to f64
      %aa = arith.mulf %a, %a : f64
      %bb = arith.mulf %b, %b : f64
      %p = arith.addf %aa, %bb : f64
      %more = arith.cmpf ogt, %p, %bp : f64
      %nk = arith.select %more, %k, %bk : i64
      %np = arith.select %more, %p, %bp : f64
      scf.yield %nk, %np : i64, f64
    }
    %b0 = arith.cmpi eq, %best#0, %c10 : i64
    %b1 = arith.cmpi eq, %best#0, %c11 : i64
    %ok4 = arith.ori %b0, %b1 : i1
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    %r5 = llvm.call @audio_peak(%c0) : (i64) -> i64
    %ok5 = arith.cmpi eq, %r5, %einval : i64
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    %big = arith.constant 8193 : i64
    %r6 = llvm.call @audio_tap(%buf2, %big) : (!llvm.ptr, i64) -> i64
    %ok6 = arith.cmpi eq, %r6, %einval : i64
    %e6 = func.call @t_expect(%e5, %ok6, %c6) : (i64, i1, i64) -> i64
    llvm.call @free(%buf2) : (!llvm.ptr) -> ()
    llvm.call @free(%cx) : (!llvm.ptr) -> ()
    return %e6 : i64
  }

  func.func @test_audio_tap_bench() -> i64 attributes {test.cases = "audio"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %flt = arith.constant 19 : i64
    %rate = arith.constant 48000 : i64
    %period = arith.constant 960 : i64
    %avail = llvm.call @snd_available() : () -> i1
    cf.cond_br %avail, ^run, ^skip
  ^skip:
    %why = llvm.mlir.addressof @skip_nosnd : !llvm.ptr
    %s = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %s : i64
  ^run:
    %sink = llvm.call @au_sink_new(%rate, %c2, %period) : (i64, i64, i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %sink, %null : !llvm.ptr
    cf.cond_br %none, ^failed, ^configure
  ^failed:
    return %c1 : i64
  ^configure:
    %f = llvm.call @au_sink_set_format(%sink, %flt) : (!llvm.ptr, i64) -> i64
    %d = llvm.call @au_sink_set_depth(%sink, %c16) : (!llvm.ptr, i64) -> i64
    %cfg = arith.ori %f, %d : i64
    %configured = arith.cmpi eq, %cfg, %c0 : i64
    cf.cond_br %configured, ^open, ^free(%c1 : i64)
  ^open:
    %o = llvm.call @au_sink_open(%sink) : (!llvm.ptr) -> i64
    %ok = arith.cmpi eq, %o, %c0 : i64
    cf.cond_br %ok, ^play, ^free(%c1 : i64)
  ^play:
    %pcm = llvm.call @au_sink_pcm(%sink) : (!llvm.ptr) -> !llvm.ptr
    %half = arith.constant 0.5 : f32
    %quarter = arith.constant -0.25 : f32
    scf.for %i = %c0 to %period step %c1 : i64 {
      %j = arith.muli %i, %c2 : i64
      %l = llvm.getelementptr %pcm[%j] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %r = llvm.getelementptr %l[1] : (!llvm.ptr) -> !llvm.ptr, f32
      llvm.store %half, %l : f32, !llvm.ptr
      llvm.store %quarter, %r : f32, !llvm.ptr
    }
    %sample = llvm.alloca %c1 x i16 : (i64) -> !llvm.ptr
    %before = llvm.call @audio_tap(%sample, %c1) : (!llvm.ptr, i64) -> i64
    %big = arith.constant 9223372036854775807 : i64
    %best:2 = scf.for %k = %c0 to %c15 step %c1 iter_args(%b = %big, %e = %c0) -> (i64, i64) : i64 {
      %t0 = native.rdtsc
      %pw = llvm.call @au_sink_put(%sink, %pcm, %period) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %t1 = native.rdtsc
      %dt = arith.subi %t1, %t0 : i64
      %b1 = arith.minui %b, %dt : i64
      %pok = arith.cmpi eq, %pw, %period : i64
      %e2 = func.call @t_expect(%e, %pok, %c2) : (i64, i1, i64) -> i64
      scf.yield %b1, %e2 : i64, i64
    }
    %m = llvm.mlir.addressof @m_tbench : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%best#0) : (i64) -> ()
    %nl = llvm.mlir.addressof @m_tnl : !llvm.ptr
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    %after = llvm.call @audio_tap(%sample, %c1) : (!llvm.ptr, i64) -> i64
    %delta = arith.subi %after, %before : i64
    %expected = arith.muli %period, %c15 : i64
    %advanced = arith.cmpi eq, %delta, %expected : i64
    %v = llvm.load %sample : !llvm.ptr -> i16
    %mean = arith.constant 4096 : i16
    %mono = arith.cmpi eq, %v, %mean : i16
    %pk = llvm.call @audio_peak(%period) : (i64) -> i64
    %want = arith.constant 16384 : i64
    %peak = arith.cmpi eq, %pk, %want : i64
    %values = arith.andi %mono, %peak : i1
    %tapok = arith.andi %values, %advanced : i1
    %c4 = arith.constant 4 : i64
    %e4 = func.call @t_expect(%best#1, %tapok, %c4) : (i64, i1, i64) -> i64
    %cl = llvm.call @au_sink_close(%sink) : (!llvm.ptr) -> i64
    %clok = arith.cmpi eq, %cl, %c0 : i64
    %e3 = func.call @t_expect(%e4, %clok, %c3) : (i64, i1, i64) -> i64
    cf.br ^free(%e3 : i64)
  ^free(%result: i64):
    llvm.call @free(%sink) : (!llvm.ptr) -> ()
    return %result : i64
  }
}
