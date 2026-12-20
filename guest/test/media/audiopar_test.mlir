// Parallel audio set-up paths (media/audio.mlir, media/convolve.mlir)
// against serial references, each printing "bench: <item> <us> us" (run
// with CPUS=1 and the default 4 for the speedups in the module headers).
//   test_audio_pcm_par  a 4 Mi-sample mu-law clip (au_pcm_from_g711:
//       parallel chunks, then the parallel in-place widening) and a
//       2048-block stereo IMA ADPCM clip (au_pcm_from_adpcm: parallel
//       blocks) equal, bit for bit, au_g711_s16 / au_ima_block run
//       sequentially by the test and widened by a scalar loop (1, 2).
//   test_audio_setup_par  au_resampler_new at quality 10 (513 phases of
//       the Kaiser table in parallel) and au_fir_new with 65536 taps
//       (au_conv_init's partition FFTs in parallel) succeed (3, 4); the
//       tables' accuracy is test_audio_resampler_* and test_convolve_*.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @au_pcm_from_g711(!llvm.ptr, i64, i64, i64, i64, i1) -> !llvm.ptr
  llvm.func @au_pcm_from_adpcm(!llvm.ptr, i64, i64, i64, i64, i1) -> !llvm.ptr
  llvm.func @au_pcm_data(!llvm.ptr) -> !llvm.ptr
  llvm.func @au_pcm_frames(!llvm.ptr) -> i64
  llvm.func @au_g711_s16(!llvm.ptr, i64, i64, !llvm.ptr)
  llvm.func @au_ima_block(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @au_resampler_new(i64, i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @au_fir_new(!llvm.ptr, i64, i64) -> !llvm.ptr
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  llvm.mlir.global internal constant @m_bench("bench: \00")
  llvm.mlir.global internal constant @m_us(" us\0A\00")
  llvm.mlir.global internal constant @n_g711("au_pcm_from_g711 4Mi samples \00")
  llvm.mlir.global internal constant @n_ima("au_pcm_from_adpcm 2048 blocks of 2048 bytes \00")
  llvm.mlir.global internal constant @n_rs("au_resampler_new q10 44100->48000 \00")
  llvm.mlir.global internal constant @n_fir("au_fir_new 65536 taps \00")

  func.func private @bench(%name: !llvm.ptr, %t0: i64) {
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %d = arith.subi %t1, %t0 : i64
    %k = arith.constant 1000 : i64
    %us = arith.divui %d, %k : i64
    %b = llvm.mlir.addressof @m_bench : !llvm.ptr
    %u = llvm.mlir.addressof @m_us : !llvm.ptr
    llvm.call @puts(%b) : (!llvm.ptr) -> ()
    llvm.call @puts(%name) : (!llvm.ptr) -> ()
    llvm.call @putu64(%us) : (i64) -> ()
    llvm.call @puts(%u) : (!llvm.ptr) -> ()
    return
  }

  func.func private @fill(%p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m = arith.constant 6364136223846793005 : i64
    %a = arith.constant 1442695040888963407 : i64
    %c56 = arith.constant 56 : i64
    %s = scf.for %i = %c0 to %n step %c1 iter_args(%x = %c1) -> (i64) : i64 {
      %x1 = arith.muli %x, %m : i64
      %x2 = arith.addi %x1, %a : i64
      %t = arith.shrui %x2, %c56 : i64
      %b = arith.trunci %t : i64 to i8
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %q : i8, !llvm.ptr
      scf.yield %x2 : i64
    }
    return
  }

  // Number of samples where f32 got[i] != s16[i] / 32768 (bitwise).
  func.func private @widen_mismatch(%s16: !llvm.ptr, %got: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %scale = arith.constant 3.0517578125e-05 : f32
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %sp = llvm.getelementptr %s16[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %s = llvm.load %sp : !llvm.ptr -> i16
      %sf = arith.sitofp %s : i16 to f32
      %v = arith.mulf %sf, %scale : f32
      %want = arith.bitcast %v : f32 to i32
      %gp = llvm.getelementptr %got[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %g = llvm.load %gp : !llvm.ptr -> i32
      %ne = arith.cmpi ne, %g, %want : i32
      %d = arith.extui %ne : i1 to i64
      %e1 = arith.addi %e, %d : i64
      scf.yield %e1 : i64
    }
    return %bad : i64
  }

  func.func @test_audio_pcm_par() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %false = arith.constant false
    %rate = arith.constant 8000 : i64
    // mu-law, mono.
    %n = arith.constant 4194304 : i64
    %src = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    func.call @fill(%src, %n) : (!llvm.ptr, i64) -> ()
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %node = llvm.call @au_pcm_from_g711(%src, %n, %c0, %c1, %rate, %false) : (!llvm.ptr, i64, i64, i64, i64, i1) -> !llvm.ptr
    %nm = llvm.mlir.addressof @n_g711 : !llvm.ptr
    func.call @bench(%nm, %t0) : (!llvm.ptr, i64) -> ()
    %n2 = arith.muli %n, %c2 : i64
    %ref = llvm.call @alloc(%n2) : (i64) -> !llvm.ptr
    llvm.call @au_g711_s16(%src, %n, %c0, %ref) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
    %d = llvm.call @au_pcm_data(%node) : (!llvm.ptr) -> !llvm.ptr
    %bad = func.call @widen_mismatch(%ref, %d, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e1 = func.call @t_expect_eq(%c0, %bad, %c0, %c1) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%node) : (!llvm.ptr) -> ()
    llvm.call @free(%ref) : (!llvm.ptr) -> ()
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    // IMA ADPCM, stereo, 2048-byte blocks: 1 + 2 (2048 - 8) / 2 = 2041
    // frames each.
    %align = arith.constant 2048 : i64
    %blocks = arith.constant 2048 : i64
    %spb = arith.constant 2041 : i64
    %nb = arith.muli %align, %blocks : i64
    %ib = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    func.call @fill(%ib, %nb) : (!llvm.ptr, i64) -> ()
    // Valid step indices (byte 2 of each channel header <= 88).
    %c4 = arith.constant 4 : i64
    %z8 = arith.constant 0 : i8
    scf.for %b = %c0 to %blocks step %c1 : i64 {
      %o = arith.muli %b, %align : i64
      %o2 = arith.addi %o, %c2 : i64
      %o6 = arith.addi %o2, %c4 : i64
      %p2 = llvm.getelementptr %ib[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %p6 = llvm.getelementptr %ib[%o6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v40 = arith.constant 40 : i8
      llvm.store %v40, %p2 : i8, !llvm.ptr
      llvm.store %v40, %p6 : i8, !llvm.ptr
      %p3 = llvm.getelementptr %p2[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %p7 = llvm.getelementptr %p6[1] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %z8, %p3 : i8, !llvm.ptr
      llvm.store %z8, %p7 : i8, !llvm.ptr
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %in = llvm.call @au_pcm_from_adpcm(%ib, %nb, %align, %c2, %rate, %false) : (!llvm.ptr, i64, i64, i64, i64, i1) -> !llvm.ptr
    %ni = llvm.mlir.addressof @n_ima : !llvm.ptr
    func.call @bench(%ni, %t1) : (!llvm.ptr, i64) -> ()
    %frames = arith.muli %blocks, %spb : i64
    %got_frames = llvm.call @au_pcm_frames(%in) : (!llvm.ptr) -> i64
    %c3 = arith.constant 3 : i64
    %e2 = func.call @t_expect_eq(%e1, %got_frames, %frames, %c3) : (i64, i64, i64, i64) -> i64
    %ns = arith.muli %frames, %c2 : i64
    %rb = arith.muli %ns, %c2 : i64
    %r2 = llvm.call @alloc(%rb) : (i64) -> !llvm.ptr
    %per = arith.muli %spb, %c2 : i64
    scf.for %b = %c0 to %blocks step %c1 : i64 {
      %o = arith.muli %b, %align : i64
      %blk = llvm.getelementptr %ib[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %so = arith.muli %b, %per : i64
      %dst = llvm.getelementptr %r2[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %k = llvm.call @au_ima_block(%blk, %align, %c2, %dst) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    }
    %di = llvm.call @au_pcm_data(%in) : (!llvm.ptr) -> !llvm.ptr
    %bad2 = func.call @widen_mismatch(%r2, %di, %ns) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %bad2, %c0, %c2) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%in) : (!llvm.ptr) -> ()
    llvm.call @free(%r2) : (!llvm.ptr) -> ()
    llvm.call @free(%ib) : (!llvm.ptr) -> ()
    return %e3 : i64
  }

  func.func @test_audio_setup_par() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %in_hz = arith.constant 44100 : i64
    %out_hz = arith.constant 48000 : i64
    %max_in = arith.constant 4096 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %r = llvm.call @au_resampler_new(%in_hz, %out_hz, %c2, %max_in, %c10) : (i64, i64, i64, i64, i64) -> !llvm.ptr
    %nr = llvm.mlir.addressof @n_rs : !llvm.ptr
    func.call @bench(%nr, %t0) : (!llvm.ptr, i64) -> ()
    %rok = llvm.icmp "ne" %r, %null : !llvm.ptr
    %c3 = arith.constant 3 : i64
    %e1 = func.call @t_expect(%c0, %rok, %c3) : (i64, i1, i64) -> i64
    llvm.call @free(%r) : (!llvm.ptr) -> ()
    // 65536 decaying pseudo-random taps.
    %nt = arith.constant 65536 : i64
    %tb = arith.muli %nt, %c4 : i64
    %taps = llvm.call @alloc(%tb) : (i64) -> !llvm.ptr
    %decay = arith.constant 0.9999 : f32
    %one = arith.constant 1.0 : f32
    %m = arith.constant 6364136223846793005 : i64
    %a = arith.constant 1442695040888963407 : i64
    %c40 = arith.constant 40 : i64
    %k24 = arith.constant 5.9604644775390625e-08 : f32
    %half = arith.constant 0.5 : f32
    %st:2 = scf.for %i = %c0 to %nt step %c1 iter_args(%x = %c1, %g = %one) -> (i64, f32) : i64 {
      %x1 = arith.muli %x, %m : i64
      %x2 = arith.addi %x1, %a : i64
      %t = arith.shrui %x2, %c40 : i64
      %tf = arith.uitofp %t : i64 to f32
      %u = arith.mulf %tf, %k24 : f32
      %v0 = arith.subf %u, %half : f32
      %v = arith.mulf %v0, %g : f32
      %q = llvm.getelementptr %taps[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      llvm.store %v, %q : f32, !llvm.ptr
      %g1 = arith.mulf %g, %decay : f32
      scf.yield %x2, %g1 : i64, f32
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %f = llvm.call @au_fir_new(%taps, %nt, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %nf = llvm.mlir.addressof @n_fir : !llvm.ptr
    func.call @bench(%nf, %t1) : (!llvm.ptr, i64) -> ()
    %fok = llvm.icmp "ne" %f, %null : !llvm.ptr
    %e2 = func.call @t_expect(%e1, %fok, %c4) : (i64, i1, i64) -> i64
    llvm.call @free(%f) : (!llvm.ptr) -> ()
    llvm.call @free(%taps) : (!llvm.ptr) -> ()
    return %e2 : i64
  }
}
