// Parallel encoders == serial encoders, byte for byte.  The digests in
// @want are FNV-1a 64 (>> 1) of the files the serial encoders produced
// before they were parallelised (jpegenc C-a15/C-a16, gifenc C-a17/C-a18,
// flacenc C-a19, wav IMA / G.711 C-a20); the parallel encoders must
// reproduce them for any CPU count.  Cases 10..12 hold the digests of the
// segmented LZW (gifenc: 32 Ki-index segments, each ending with a Clear),
// which changed the files of images over 32768 pixels.  A mismatch prints
// "encpar digest <case> <got>" and fails with code 100 + case.
//
// Cases:
//   0..7   jpeg_encode 640x480 t_img_synth kind 0, quality 75, flags
//          f = case / 2 (4:4:4 / 4:2:0, Annex K / optimal tables), restart
//          0 (even case) or 7 MCUs (odd case)
//   8, 9   jpeg_encode 97x61 kind 7: flags 3 restart 0; flags 1 restart 1
//   10, 11 gif_encode 640x480 kind 0 (quantised): plain map, dithered
//   12     gif_encode 640x480 kind 4 (exact palette)
//   13     gif_encode_anim six 200x150 frames of kinds 0..5, delays 10 i,
//          loop 0
//   14..16 flac_encode 44100 stereo frames at levels 0, 5, 8
//   17     flac_encode 20000 mono frames at level 5 (short last block)
//   18     wav_encode_ima 44100 stereo frames, default block align
//   19     wav_encode_ima 30000 mono frames, block align 1024
//   20, 21 wav_encode_g711 44100 stereo frames, mu-law and A-law
//
// test_encpar_pcm: wav_decode_s16 of a 24-bit WAV and aiff_decode_s16 of a
// 16-bit AIFF (10 s stereo, decoded in parallel chunks) must give exactly
// the S16 source; prints "bench: wav_decode_s16 10s 24-bit" and "bench:
// aiff_decode_s16 10s" (median of 3).  wav_encode_s16 at 8, 16, 24 and 32
// bits (typed stores) equals a per-sample scalar reference byte for
// byte; prints "bench wav_encode_s16 n <samples> serial_us .. par_us .."
// (24-bit, preemption disabled against enabled; best of 3).
// test_encpar_bench prints "bench: <encoder> <us> us" (median of 3) for
// jpeg_encode 1024x768 (flags 0 / 3, restart 0 / 8), gif_encode 640x480,
// gif_encode_anim 8 x 320x240, flac_encode level 5 / 8 (4 s stereo),
// wav_encode_ima and wav_encode_g711 (10 s stereo).
// test_gif_wu_bench prints "gif: encode 96x64 quantised (Wu), best of 9
// us" (Wu's quantiser dominates; its five moment cumulations are a fork).
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @fnv1a64(!llvm.ptr, i64) -> i64
  llvm.func @jpeg_encode(!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @gif_encode(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @gif_encode_anim(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @flac_encode(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @wav_encode_ima(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @wav_encode_g711(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @wav_encode_s16(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  func.func private @t_best3_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_best3_serial_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_bench_line(!llvm.ptr, i64, i64, i64)
  llvm.mlir.global internal constant @b_wenc("wav_encode_s16\00")
  llvm.func @wav_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @wav_decode_s16(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @aiff_decode_s16(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_img_synth(!llvm.ptr, i64, i64, i64)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_bench3(!llvm.ptr, i64, i64, i64)

  llvm.mlir.global internal constant @want(dense<[9132358427788238403, 692558602431866537, 2398994705906385548, 7751878097471549310, 3308401053600360719, 9190553755181436655, 5290711712350700560, 6072373137715971371, 82991147056946925, 929120001118992066, 8253740119528246102, 8619041437420981633, 5594234423749736381, 5037874878902982126, 6665886868885418781, 8936687591679870695, 3362237050028259239, 660858983668852146, 4434779472243676668, 5448628712284472932, 2476402261022678590, 1210326743022506868]> : tensor<22xi64>) : !llvm.array<22 x i64>
  llvm.mlir.global internal constant @m_dig("encpar digest \00")
  llvm.mlir.global internal constant @m_sp(" \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")
  llvm.mlir.global internal constant @b_j0("jpeg_encode 1024x768 444 std\00")
  llvm.mlir.global internal constant @b_j3("jpeg_encode 1024x768 420 opt\00")
  llvm.mlir.global internal constant @b_j8("jpeg_encode 1024x768 420 std restart 8\00")
  llvm.mlir.global internal constant @b_g("gif_encode 640x480 quantised\00")
  llvm.mlir.global internal constant @b_ga("gif_encode_anim 8x320x240\00")
  llvm.mlir.global internal constant @b_f5("flac_encode 4s stereo level 5\00")
  llvm.mlir.global internal constant @b_f8("flac_encode 4s stereo level 8\00")
  llvm.mlir.global internal constant @b_ima("wav_encode_ima 10s stereo\00")
  llvm.mlir.global internal constant @b_wdec("wav_decode_s16 10s 24-bit\00")
  llvm.mlir.global internal constant @b_adec("aiff_decode_s16 10s\00")
  // FORM <len> AIFF COMM 18: 2 channels, 441000 frames, 16 bits, 44100 Hz
  // (80-bit 0x400E AC44...); SSND <len> offset 0 block 0.
  llvm.mlir.global internal constant @aiff_hdr(dense<[70, 79, 82, 77, 0, 26, 234, 206, 65, 73, 70, 70, 67, 79, 77, 77, 0, 0, 0, 18, 0, 2, 0, 6, 186, 168, 0, 16, 64, 14, 172, 68, 0, 0, 0, 0, 0, 0, 83, 83, 78, 68, 0, 26, 234, 168, 0, 0, 0, 0, 0, 0, 0, 0]> : tensor<54xi8>) : !llvm.array<54 x i8>
  llvm.mlir.global internal constant @b_law("wav_encode_g711 10s stereo\00")
  llvm.mlir.global internal constant @m_wu("gif: encode 96x64 quantised (Wu), best of 9 us \00")

  // Compares the digest of p[0, n) with want[k] (n must be positive).
  func.func private @check(%acc: i64, %k: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c100 = arith.constant 100 : i64
    %pos = arith.cmpi sgt, %n, %c0 : i64
    %n1 = arith.select %pos, %n, %c0 : i64
    %h = llvm.call @fnv1a64(%p, %n1) : (!llvm.ptr, i64) -> i64
    %h1 = arith.shrui %h, %c1 : i64
    %got = arith.select %pos, %h1, %n : i64
    %wp = llvm.mlir.addressof @want : !llvm.ptr
    %wa = llvm.getelementptr %wp[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %w = llvm.load %wa : !llvm.ptr -> i64
    %ok = arith.cmpi eq, %got, %w : i64
    %bad = arith.cmpi ne, %got, %w : i64
    scf.if %bad {
      %m = llvm.mlir.addressof @m_dig : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @putu64(%k) : (i64) -> ()
      %sp = llvm.mlir.addressof @m_sp : !llvm.ptr
      llvm.call @puts(%sp) : (!llvm.ptr) -> ()
      llvm.call @putu64(%got) : (i64) -> ()
      %nl = llvm.mlir.addressof @m_nl : !llvm.ptr
      llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    }
    %code = arith.addi %c100, %k : i64
    %r = func.call @t_expect(%acc, %ok, %code) : (i64, i1, i64) -> i64
    return %r : i64
  }

  // frames x ch interleaved S16: a chirp-like integer waveform per channel
  // plus xorshift noise, so every predictor order and stereo mode is used.
  func.func private @audio(%buf: !llvm.ptr, %frames: i64, %ch: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c13 = arith.constant 13 : i64
    %c17 = arith.constant 17 : i64
    %c255 = arith.constant 255 : i64
    %c128 = arith.constant 128 : i64
    %c4001 = arith.constant 4001 : i64
    %c2000 = arith.constant 2000 : i64
    %c6 = arith.constant 6 : i64
    %seed = arith.constant 88172645463325252 : i64
    %s = scf.for %i = %c0 to %frames step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %sq = arith.muli %i, %i : i64
      %q = arith.shrui %sq, %c9 : i64
      %m = arith.remui %q, %c4001 : i64
      %tri = arith.subi %m, %c2000 : i64
      %base = arith.muli %i, %ch : i64
      %xn = scf.for %c = %c0 to %ch step %c1 iter_args(%y = %x) -> (i64) : i64 {
        %y1 = arith.shli %y, %c13 : i64
        %y2 = arith.xori %y, %y1 : i64
        %y3 = arith.shrui %y2, %c7 : i64
        %y4 = arith.xori %y2, %y3 : i64
        %y5 = arith.shli %y4, %c17 : i64
        %y6 = arith.xori %y4, %y5 : i64
        %nz0 = arith.andi %y6, %c255 : i64
        %nz = arith.subi %nz0, %c128 : i64
        %cs = arith.addi %c, %c1 : i64
        %amp = arith.muli %tri, %cs : i64
        %ampx = arith.muli %amp, %c6 : i64
        %v = arith.addi %ampx, %nz : i64
        %t = arith.trunci %v : i64 to i16
        %idx = arith.addi %base, %c : i64
        %p = llvm.getelementptr %buf[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        llvm.store %t, %p : i16, !llvm.ptr
        scf.yield %y6 : i64
      }
      scf.yield %xn : i64
    }
    return
  }

  func.func private @jpeg_case(%acc: i64, %k: i64, %px: !llvm.ptr, %w: i64, %h: i64, %flags: i64, %ri: i64,
                               %out: !llvm.ptr, %cap: i64) -> i64 {
    %q = arith.constant 75 : i64
    %n = llvm.call @jpeg_encode(%px, %w, %h, %q, %flags, %ri, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %r = func.call @check(%acc, %k, %out, %n) : (i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @test_encpar_jpeg() -> i64 attributes {test.cases = "base", test.timeout_ms = 600000 : i64, test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %w = arith.constant 640 : i64
    %h = arith.constant 480 : i64
    %sw = arith.constant 97 : i64
    %sh = arith.constant 61 : i64
    %n = arith.muli %w, %h : i64
    %nb = arith.muli %n, %c4 : i64
    %cap = arith.muli %nb, %c2 : i64
    %px = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    func.call @t_img_synth(%px, %w, %h, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    %a = scf.for %k = %c0 to %c8 step %c1 iter_args(%a0 = %c0) -> (i64) : i64 {
      %f = arith.divui %k, %c2 : i64
      %odd = arith.andi %k, %c1 : i64
      %ri = arith.muli %odd, %c7 : i64
      %a1 = func.call @jpeg_case(%a0, %k, %px, %w, %h, %f, %ri, %out, %cap) : (i64, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %a1 : i64
    }
    func.call @t_img_synth(%px, %sw, %sh, %c7) : (!llvm.ptr, i64, i64, i64) -> ()
    %b = func.call @jpeg_case(%a, %c8, %px, %sw, %sh, %c3, %c0, %out, %cap) : (i64, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %c = func.call @jpeg_case(%b, %c9, %px, %sw, %sh, %c1, %c1, %out, %cap) : (i64, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %c : i64
  }

  func.func @test_encpar_gif() -> i64 attributes {test.cases = "base", test.timeout_ms = 600000 : i64, test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %w = arith.constant 640 : i64
    %h = arith.constant 480 : i64
    %n = arith.muli %w, %h : i64
    %nb = arith.muli %n, %c4 : i64
    %cap = arith.muli %nb, %c4 : i64
    %px = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    func.call @t_img_synth(%px, %w, %h, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    %r0 = llvm.call @gif_encode(%px, %w, %h, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %a0 = func.call @check(%c0, %c10, %out, %r0) : (i64, i64, !llvm.ptr, i64) -> i64
    %r1 = llvm.call @gif_encode(%px, %w, %h, %c1, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %a1 = func.call @check(%a0, %c11, %out, %r1) : (i64, i64, !llvm.ptr, i64) -> i64
    func.call @t_img_synth(%px, %w, %h, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    %r2 = llvm.call @gif_encode(%px, %w, %h, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %a2 = func.call @check(%a1, %c12, %out, %r2) : (i64, i64, !llvm.ptr, i64) -> i64
    // Six 200x150 frames.
    %fw = arith.constant 200 : i64
    %fh = arith.constant 150 : i64
    %fn = arith.muli %fw, %fh : i64
    %fb = arith.muli %fn, %c4 : i64
    %c48 = arith.constant 48 : i64
    %frames = llvm.call @alloc(%c48) : (i64) -> !llvm.ptr
    %delays = llvm.call @alloc(%c48) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c6 step %c1 : i64 {
      %f = llvm.call @alloc(%fb) : (i64) -> !llvm.ptr
      func.call @t_img_synth(%f, %fw, %fh, %i) : (!llvm.ptr, i64, i64, i64) -> ()
      %fp = llvm.getelementptr %frames[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %f, %fp : !llvm.ptr, !llvm.ptr
      %d = arith.muli %i, %c10 : i64
      %dp = llvm.getelementptr %delays[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %d, %dp : i64, !llvm.ptr
    }
    %r3 = llvm.call @gif_encode_anim(%frames, %c6, %fw, %fh, %delays, %c0, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %a3 = func.call @check(%a2, %c13, %out, %r3) : (i64, i64, !llvm.ptr, i64) -> i64
    scf.for %i = %c0 to %c6 step %c1 : i64 {
      %fp = llvm.getelementptr %frames[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %f = llvm.load %fp : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%f) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%frames) : (!llvm.ptr) -> ()
    llvm.call @free(%delays) : (!llvm.ptr) -> ()
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %a3 : i64
  }

  func.func @test_encpar_audio() -> i64 attributes {test.cases = "base", test.timeout_ms = 900000 : i64, test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %c20 = arith.constant 20 : i64
    %c21 = arith.constant 21 : i64
    %c1024 = arith.constant 1024 : i64
    %rate = arith.constant 44100 : i64
    %mono = arith.constant 20000 : i64
    %mono2 = arith.constant 30000 : i64
    %frames = arith.constant 44100 : i64
    %ns = arith.muli %frames, %c2 : i64
    %sb = arith.muli %ns, %c2 : i64
    %cap0 = arith.muli %sb, %c2 : i64
    %cap = arith.addi %cap0, %c1024 : i64
    %src = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    func.call @audio(%src, %frames, %c2) : (!llvm.ptr, i64, i64) -> ()
    %f0 = llvm.call @flac_encode(%src, %frames, %c2, %rate, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %a0 = func.call @check(%c0, %c14, %out, %f0) : (i64, i64, !llvm.ptr, i64) -> i64
    %f5 = llvm.call @flac_encode(%src, %frames, %c2, %rate, %c5, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %a1 = func.call @check(%a0, %c15, %out, %f5) : (i64, i64, !llvm.ptr, i64) -> i64
    %f8 = llvm.call @flac_encode(%src, %frames, %c2, %rate, %c8, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %a2 = func.call @check(%a1, %c16, %out, %f8) : (i64, i64, !llvm.ptr, i64) -> i64
    %i0 = llvm.call @wav_encode_ima(%src, %frames, %c2, %rate, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %a3 = func.call @check(%a2, %c18, %out, %i0) : (i64, i64, !llvm.ptr, i64) -> i64
    %g0 = llvm.call @wav_encode_g711(%src, %frames, %c2, %rate, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %a4 = func.call @check(%a3, %c20, %out, %g0) : (i64, i64, !llvm.ptr, i64) -> i64
    %g1 = llvm.call @wav_encode_g711(%src, %frames, %c2, %rate, %c1, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %a5 = func.call @check(%a4, %c21, %out, %g1) : (i64, i64, !llvm.ptr, i64) -> i64
    func.call @audio(%src, %mono2, %c1) : (!llvm.ptr, i64, i64) -> ()
    %fm = llvm.call @flac_encode(%src, %mono, %c1, %rate, %c5, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %a6 = func.call @check(%a5, %c17, %out, %fm) : (i64, i64, !llvm.ptr, i64) -> i64
    %i1 = llvm.call @wav_encode_ima(%src, %mono2, %c1, %rate, %c1024, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %a7 = func.call @check(%a6, %c19, %out, %i1) : (i64, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %a7 : i64
  }

  // ---- benchmarks ---------------------------------------------------------

  func.func private @t_jpeg(%px: !llvm.ptr, %w: i64, %h: i64, %flags: i64, %ri: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %q = arith.constant 75 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %n = llvm.call @jpeg_encode(%px, %w, %h, %q, %flags, %ri, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %d = arith.subi %t1, %t0 : i64
    return %d : i64
  }
  func.func private @b_jpeg(%name: !llvm.ptr, %px: !llvm.ptr, %w: i64, %h: i64, %flags: i64, %ri: i64, %out: !llvm.ptr, %cap: i64) {
    %a = func.call @t_jpeg(%px, %w, %h, %flags, %ri, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %b = func.call @t_jpeg(%px, %w, %h, %flags, %ri, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %c = func.call @t_jpeg(%px, %w, %h, %flags, %ri, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    func.call @t_bench3(%name, %a, %b, %c) : (!llvm.ptr, i64, i64, i64) -> ()
    return
  }
  func.func private @t_gif(%px: !llvm.ptr, %w: i64, %h: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %n = llvm.call @gif_encode(%px, %w, %h, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %d = arith.subi %t1, %t0 : i64
    return %d : i64
  }
  func.func private @t_anim(%frames: !llvm.ptr, %n: i64, %w: i64, %h: i64, %delays: !llvm.ptr, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %r = llvm.call @gif_encode_anim(%frames, %n, %w, %h, %delays, %c0, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %d = arith.subi %t1, %t0 : i64
    return %d : i64
  }
  // kind 0 flac level, 1 ima, 2 g711 mu-law.
  func.func private @t_aud(%kind: i64, %src: !llvm.ptr, %frames: i64, %level: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %rate = arith.constant 44100 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %is0 = arith.cmpi eq, %kind, %c0 : i64
    %is1 = arith.cmpi eq, %kind, %c1 : i64
    scf.if %is0 {
      %r = llvm.call @flac_encode(%src, %frames, %c2, %rate, %level, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    } else {
      scf.if %is1 {
        %r = llvm.call @wav_encode_ima(%src, %frames, %c2, %rate, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      } else {
        %r = llvm.call @wav_encode_g711(%src, %frames, %c2, %rate, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      }
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %d = arith.subi %t1, %t0 : i64
    return %d : i64
  }
  func.func private @b_aud(%name: !llvm.ptr, %kind: i64, %src: !llvm.ptr, %frames: i64, %level: i64, %out: !llvm.ptr, %cap: i64) {
    %a = func.call @t_aud(%kind, %src, %frames, %level, %out, %cap) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %b = func.call @t_aud(%kind, %src, %frames, %level, %out, %cap) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %c = func.call @t_aud(%kind, %src, %frames, %level, %out, %cap) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    func.call @t_bench3(%name, %a, %b, %c) : (!llvm.ptr, i64, i64, i64) -> ()
    return
  }

  func.func @test_encpar_bench() -> i64 attributes {test.cases = "base", test.timeout_ms = 1800000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c1024 = arith.constant 1024 : i64
    %w = arith.constant 1024 : i64
    %h = arith.constant 768 : i64
    %n = arith.muli %w, %h : i64
    %nb = arith.muli %n, %c4 : i64
    %cap = arith.muli %nb, %c2 : i64
    %px = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    func.call @t_img_synth(%px, %w, %h, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    %j0 = llvm.mlir.addressof @b_j0 : !llvm.ptr
    func.call @b_jpeg(%j0, %px, %w, %h, %c0, %c0, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
    %j3 = llvm.mlir.addressof @b_j3 : !llvm.ptr
    func.call @b_jpeg(%j3, %px, %w, %h, %c3, %c0, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
    %j8 = llvm.mlir.addressof @b_j8 : !llvm.ptr
    func.call @b_jpeg(%j8, %px, %w, %h, %c1, %c8, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
    // GIF: 640x480 quantised, then eight 320x240 frames.
    %gw = arith.constant 640 : i64
    %gh = arith.constant 480 : i64
    func.call @t_img_synth(%px, %gw, %gh, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    %g0 = func.call @t_gif(%px, %gw, %gh, %out, %cap) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %g1 = func.call @t_gif(%px, %gw, %gh, %out, %cap) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %g2 = func.call @t_gif(%px, %gw, %gh, %out, %cap) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %bg = llvm.mlir.addressof @b_g : !llvm.ptr
    func.call @t_bench3(%bg, %g0, %g1, %g2) : (!llvm.ptr, i64, i64, i64) -> ()
    %fw = arith.constant 320 : i64
    %fh = arith.constant 240 : i64
    %fpx = arith.muli %fw, %fh : i64
    %fb = arith.muli %fpx, %c4 : i64
    %c64 = arith.constant 64 : i64
    %c6 = arith.constant 6 : i64
    %frames = llvm.call @alloc(%c64) : (i64) -> !llvm.ptr
    %delays = llvm.call @alloc(%c64) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %f = llvm.call @alloc(%fb) : (i64) -> !llvm.ptr
      %kind = arith.remui %i, %c6 : i64
      func.call @t_img_synth(%f, %fw, %fh, %kind) : (!llvm.ptr, i64, i64, i64) -> ()
      %fp = llvm.getelementptr %frames[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %f, %fp : !llvm.ptr, !llvm.ptr
      %dp = llvm.getelementptr %delays[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c5, %dp : i64, !llvm.ptr
    }
    %ga0 = func.call @t_anim(%frames, %c8, %fw, %fh, %delays, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %ga1 = func.call @t_anim(%frames, %c8, %fw, %fh, %delays, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %ga2 = func.call @t_anim(%frames, %c8, %fw, %fh, %delays, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %bga = llvm.mlir.addressof @b_ga : !llvm.ptr
    func.call @t_bench3(%bga, %ga0, %ga1, %ga2) : (!llvm.ptr, i64, i64, i64) -> ()
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %fp = llvm.getelementptr %frames[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %f = llvm.load %fp : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%f) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%frames) : (!llvm.ptr) -> ()
    llvm.call @free(%delays) : (!llvm.ptr) -> ()
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    // Audio: 4 s (FLAC) and 10 s (IMA, G.711) of stereo at 44.1 kHz.
    %af = arith.constant 441000 : i64
    %f4 = arith.constant 176400 : i64
    %as = arith.muli %af, %c4 : i64
    %acap0 = arith.muli %as, %c2 : i64
    %acap = arith.addi %acap0, %c1024 : i64
    %src = llvm.call @alloc(%as) : (i64) -> !llvm.ptr
    %aout = llvm.call @alloc(%acap) : (i64) -> !llvm.ptr
    func.call @audio(%src, %af, %c2) : (!llvm.ptr, i64, i64) -> ()
    %bf5 = llvm.mlir.addressof @b_f5 : !llvm.ptr
    func.call @b_aud(%bf5, %c0, %src, %f4, %c5, %aout, %acap) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> ()
    %bf8 = llvm.mlir.addressof @b_f8 : !llvm.ptr
    func.call @b_aud(%bf8, %c0, %src, %f4, %c8, %aout, %acap) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> ()
    %bima = llvm.mlir.addressof @b_ima : !llvm.ptr
    func.call @b_aud(%bima, %c1, %src, %af, %c0, %aout, %acap) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> ()
    %blaw = llvm.mlir.addressof @b_law : !llvm.ptr
    func.call @b_aud(%blaw, %c2, %src, %af, %c0, %aout, %acap) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> ()
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%aout) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  // test_gif_wu_bench: gif_encode of a 96x64 t_img_synth kind 0 image
  // (more than 256 colours: Wu's quantiser, whose five moment cumulations
  // are one fork, is most of the work at this size); prints the best of 9.
  func.func @test_gif_wu_bench() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %c1000 = arith.constant 1000 : i64
    %max = arith.constant 9223372036854775807 : i64
    %w = arith.constant 96 : i64
    %h = arith.constant 64 : i64
    %cap = arith.constant 65536 : i64
    %n = arith.muli %w, %h : i64
    %nb = arith.muli %n, %c4 : i64
    %px = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    func.call @t_img_synth(%px, %w, %h, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    %best = scf.for %k = %c0 to %c9 step %c1 iter_args(%b = %max) -> (i64) : i64 {
      %d = func.call @t_gif(%px, %w, %h, %out, %cap) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %b1 = arith.minui %b, %d : i64
      scf.yield %b1 : i64
    }
    // The file is complete: it ends with the trailer 0x3B.
    %len = llvm.call @gif_encode(%px, %w, %h, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %ok0 = arith.cmpi sgt, %len, %c0 : i64
    %lenp = arith.select %ok0, %len, %c1 : i64
    %li = arith.subi %lenp, %c1 : i64
    %tp = llvm.getelementptr %out[%li] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %tb = llvm.load %tp : !llvm.ptr -> i8
    %semi = arith.constant 59 : i8
    %ok1 = arith.cmpi eq, %tb, %semi : i8
    %ok = arith.andi %ok0, %ok1 : i1
    %r = func.call @t_expect(%c0, %ok, %c1) : (i64, i1, i64) -> i64
    %m = llvm.mlir.addressof @m_wu : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %us = arith.divui %best, %c1000 : i64
    llvm.call @putu64(%us) : (i64) -> ()
    %nl = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%nl) : (!llvm.ptr) -> ()
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func private @t_wdec(%buf: !llvm.ptr, %info: !llvm.ptr, %out: !llvm.ptr, %n: i64) -> (i64, i64) {
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %r = llvm.call @wav_decode_s16(%buf, %info, %out, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %d = arith.subi %t1, %t0 : i64
    return %r, %d : i64, i64
  }
  func.func private @t_adec(%buf: !llvm.ptr, %len: i64, %fmt: !llvm.ptr, %outp: !llvm.ptr) -> (i64, i64) {
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %r = llvm.call @aiff_decode_s16(%buf, %len, %fmt, %outp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %d = arith.subi %t1, %t0 : i64
    return %r, %d : i64, i64
  }

  // Scalar reference of wav_encode_s16's samples: n samples of src at
  // `bits` into dst + 44, byte by byte.
  func.func private @wenc_ref(%dst: !llvm.ptr, %src: !llvm.ptr, %n: i64, %bits: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c44 = arith.constant 44 : i64
    %c128 = arith.constant 128 : i64
    %bps = arith.divui %bits, %c8 : i64
    %is8 = arith.cmpi eq, %bits, %c8 : i64
    %up = arith.cmpi ugt, %bits, %c16 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %sp = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %s16 = llvm.load %sp : !llvm.ptr -> i16
      %s = arith.extsi %s16 : i16 to i64
      %d = arith.subi %bits, %c16 : i64
      %su = arith.shli %s, %d : i64
      %sd0 = arith.shrsi %s, %c8 : i64
      %sd = arith.addi %sd0, %c128 : i64
      %v0 = arith.select %up, %su, %s : i64
      %v = arith.select %is8, %sd, %v0 : i64
      %o0 = arith.muli %i, %bps : i64
      %o = arith.addi %o0, %c44 : i64
      scf.for %j = %c0 to %bps step %c1 : i64 {
        %sh = arith.muli %j, %c8 : i64
        %b = arith.shrui %v, %sh : i64
        %t = arith.trunci %b : i64 to i8
        %oj = arith.addi %o, %j : i64
        %p = llvm.getelementptr %dst[%oj] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %t, %p : i8, !llvm.ptr
      }
    }
    return
  }
  // Bench body: ctx = {dst, cap, src, n}, 24-bit stereo.
  func.func private @wenc_run(%ctx: !llvm.ptr) {
    %c2 = arith.constant 2 : i64
    %c24 = arith.constant 24 : i64
    %rate = arith.constant 44100 : i64
    %dst = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %p1 = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %cap = llvm.load %p1 : !llvm.ptr -> i64
    %p2 = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %src = llvm.load %p2 : !llvm.ptr -> !llvm.ptr
    %p3 = llvm.getelementptr %ctx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %p3 : !llvm.ptr -> i64
    %r = llvm.call @wav_encode_s16(%dst, %cap, %c2, %rate, %c24, %src, %n) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    return
  }
  // wav_encode_s16 at 8, 16, 24 and 32 bits against wenc_ref; then the
  // 24-bit bench.  0 | 10 + bits / 8 for the first mismatch.
  func.func private @wenc_check(%src: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c44 = arith.constant 44 : i64
    %rate = arith.constant 44100 : i64
    %cap0 = arith.muli %n, %c4 : i64
    %cap = arith.addi %cap0, %c44 : i64
    %a = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %e = scf.for %k = %c1 to %c4 step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %k1 = arith.addi %k, %c1 : i64
      %bits = arith.muli %k1, %c8 : i64
      %len = llvm.call @wav_encode_s16(%a, %cap, %c2, %rate, %bits, %src, %n) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      %db = arith.muli %n, %k1 : i64
      func.call @wenc_ref(%b, %src, %n, %bits) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %pa = llvm.getelementptr %a[44] : (!llvm.ptr) -> !llvm.ptr, i8
      %pb = llvm.getelementptr %b[44] : (!llvm.ptr) -> !llvm.ptr, i8
      %same = func.call @t_memeq(%pa, %pb, %db) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %want = arith.addi %db, %c44 : i64
      %lok = arith.cmpi eq, %len, %want : i64
      %ok = arith.andi %same, %lok : i1
      %code = arith.addi %c10, %k1 : i64
      %e2 = func.call @t_expect(%err, %ok, %code) : (i64, i1, i64) -> i64
      scf.yield %e2 : i64
    }
    // The loop covered 16, 24 and 32 bits; 8 bits here.
    %len8 = llvm.call @wav_encode_s16(%a, %cap, %c2, %rate, %c8, %src, %n) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    func.call @wenc_ref(%b, %src, %n, %c8) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %pa = llvm.getelementptr %a[44] : (!llvm.ptr) -> !llvm.ptr, i8
    %pb = llvm.getelementptr %b[44] : (!llvm.ptr) -> !llvm.ptr, i8
    %same8 = func.call @t_memeq(%pa, %pb, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %c11 = arith.constant 11 : i64
    %e8 = func.call @t_expect(%e, %same8, %c11) : (i64, i1, i64) -> i64
    %ctx = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %a, %ctx : !llvm.ptr, !llvm.ptr
    %q1 = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cap, %q1 : i64, !llvm.ptr
    %q2 = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %src, %q2 : !llvm.ptr, !llvm.ptr
    %q3 = llvm.getelementptr %ctx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %n, %q3 : i64, !llvm.ptr
    %f = work.fn_addr @wenc_run
    %ts = func.call @t_best3_serial_ns(%f, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
    %tp = func.call @t_best3_ns(%f, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
    %nm = llvm.mlir.addressof @b_wenc : !llvm.ptr
    func.call @t_bench_line(%nm, %n, %ts, %tp) : (!llvm.ptr, i64, i64, i64) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    return %e8 : i64
  }

  func.func @test_encpar_pcm() -> i64 attributes {test.cases = "base", test.timeout_ms = 900000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c24 = arith.constant 24 : i64
    %c54 = arith.constant 54 : i64
    %c1024 = arith.constant 1024 : i64
    %frames = arith.constant 441000 : i64
    %rate = arith.constant 44100 : i64
    %n = arith.muli %frames, %c2 : i64
    %nb = arith.muli %n, %c2 : i64
    %src = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    func.call @audio(%src, %frames, %c2) : (!llvm.ptr, i64, i64) -> ()
    // 24-bit WAV.
    %wcap0 = arith.muli %n, %c3 : i64
    %wcap = arith.addi %wcap0, %c1024 : i64
    %wav = llvm.call @alloc(%wcap) : (i64) -> !llvm.ptr
    %wl = llvm.call @wav_encode_s16(%wav, %wcap, %c2, %rate, %c24, %src, %n) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %info = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %pr = llvm.call @wav_parse(%wav, %wl, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a0 = func.call @t_expect_eq(%c0, %pr, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %d0:2 = func.call @t_wdec(%wav, %info, %out, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %d1:2 = func.call @t_wdec(%wav, %info, %out, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %d2:2 = func.call @t_wdec(%wav, %info, %out, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %a1 = func.call @t_expect_eq(%a0, %d2#0, %n, %c2) : (i64, i64, i64, i64) -> i64
    %same = func.call @t_memeq(%src, %out, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a2 = func.call @t_expect(%a1, %same, %c3) : (i64, i1, i64) -> i64
    %bw = llvm.mlir.addressof @b_wdec : !llvm.ptr
    func.call @t_bench3(%bw, %d0#1, %d1#1, %d2#1) : (!llvm.ptr, i64, i64, i64) -> ()
    %we = func.call @wenc_check(%src, %n) : (!llvm.ptr, i64) -> i64
    %a2w = arith.cmpi eq, %a2, %c0 : i64
    %a2x = arith.select %a2w, %we, %a2 : i64
    // 16-bit AIFF: the header, then the samples big-endian.
    %alen = arith.addi %nb, %c54 : i64
    %aiff = llvm.call @alloc(%alen) : (i64) -> !llvm.ptr
    %hdr = llvm.mlir.addressof @aiff_hdr : !llvm.ptr
    "llvm.intr.memcpy"(%aiff, %hdr, %c54) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %body = llvm.getelementptr %aiff[%c54] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    scf.for %i = %c0 to %n step %c1 : i64 {
      %sp = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %v = llvm.load %sp : !llvm.ptr -> i16
      %sw = llvm.intr.bswap(%v) : (i16) -> i16
      %dp = llvm.getelementptr %body[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      llvm.store %sw, %dp {alignment = 1 : i64} : i16, !llvm.ptr
    }
    %fmt = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %outp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %ts = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %acc = scf.for %k = %c0 to %c3 step %c1 iter_args(%a = %a2x) -> (i64) : i64 {
      llvm.store %null, %outp : !llvm.ptr, !llvm.ptr
      %r:2 = func.call @t_adec(%aiff, %alen, %fmt, %outp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
      %tp = llvm.getelementptr %ts[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %r#1, %tp : i64, !llvm.ptr
      %b1 = func.call @t_expect_eq(%a, %r#0, %c0, %c4) : (i64, i64, i64, i64) -> i64
      %o = llvm.load %outp : !llvm.ptr -> !llvm.ptr
      %have = llvm.icmp "ne" %o, %null : !llvm.ptr
      %eq = scf.if %have -> (i1) {
        %m = func.call @t_memeq(%src, %o, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        llvm.call @free(%o) : (!llvm.ptr) -> ()
        scf.yield %m : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %b2 = func.call @t_expect(%b1, %eq, %c5) : (i64, i1, i64) -> i64
      scf.yield %b2 : i64
    }
    %t0 = llvm.load %ts : !llvm.ptr -> i64
    %t1p = llvm.getelementptr %ts[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %t1 = llvm.load %t1p : !llvm.ptr -> i64
    %t2p = llvm.getelementptr %ts[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %t2 = llvm.load %t2p : !llvm.ptr -> i64
    %ba = llvm.mlir.addressof @b_adec : !llvm.ptr
    func.call @t_bench3(%ba, %t0, %t1, %t2) : (!llvm.ptr, i64, i64, i64) -> ()
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%wav) : (!llvm.ptr) -> ()
    llvm.call @free(%aiff) : (!llvm.ptr) -> ()
    return %acc : i64
  }
}
