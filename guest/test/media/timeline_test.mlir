// media/timeline: exact time-base conversion (values from Python's exact
// integer arithmetic: t * num * 10**9 // den), GIF delays, the monotonic
// master through start / rate / pause / seek, and the audio master's
// least-squares clock fit with its rate clamp.  Each test returns 0 or the
// number of the first failed check.
module {
  llvm.func @timeline_new(i64) -> !llvm.ptr
  llvm.func @timeline_free(!llvm.ptr)
  llvm.func @timeline_start(!llvm.ptr, i64)
  llvm.func @timeline_pause(!llvm.ptr, i64)
  llvm.func @timeline_seek(!llvm.ptr, i64, i64)
  llvm.func @timeline_set_rate(!llvm.ptr, f64, i64) -> i64
  llvm.func @timeline_media_at(!llvm.ptr, i64) -> i64
  llvm.func @timeline_deadline(!llvm.ptr, i64) -> i64
  llvm.func @timeline_audio_observe(!llvm.ptr, i64, i64) -> i64
  llvm.func @timeline_stat(!llvm.ptr, i64) -> i64
  llvm.func @timeline_ticks_ns(i64, i64, i64) -> i64
  llvm.func @timeline_gif_delay_ns(i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  func.func private @ticks(%acc: i64, %t: i64, %n: i64, %d: i64, %want: i64, %code: i64) -> i64 {
    %v = llvm.call @timeline_ticks_ns(%t, %n, %d) : (i64, i64, i64) -> i64
    %r = func.call @t_expect_eq(%acc, %v, %want, %code) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func @test_timeline_ticks() -> i64 attributes {test.pure} {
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
    %c50 = arith.constant 50 : i64
    %c1001 = arith.constant 1001 : i64
    %c30000 = arith.constant 30000 : i64
    %cm3 = arith.constant -3 : i64
    %ms100 = arith.constant 100000000 : i64
    %msm300 = arith.constant -300000000 : i64
    %ms300 = arith.constant 300000000 : i64
    %ms20 = arith.constant 20000000 : i64
    %ms500 = arith.constant 500000000 : i64
    %g = arith.constant 1000000000 : i64
    %big = arith.constant 123456789 : i64
    %w1 = arith.constant 33366666666666666 : i64
    %w2 = arith.constant 33400033333 : i64
    %w3 = arith.constant 288065841000000000 : i64
    %a1 = func.call @ticks(%c0, %c3, %c1, %c10, %ms300, %c1) : (i64, i64, i64, i64, i64, i64) -> i64
    %a2 = func.call @ticks(%a1, %cm3, %c1, %c10, %msm300, %c2) : (i64, i64, i64, i64, i64, i64) -> i64
    // NTSC 30000/1001 time base: 10^9 frames, and 1001 frames.
    %a3 = func.call @ticks(%a2, %g, %c1001, %c30000, %w1, %c3) : (i64, i64, i64, i64, i64, i64) -> i64
    %a4 = func.call @ticks(%a3, %c1001, %c1001, %c30000, %w2, %c4) : (i64, i64, i64, i64, i64, i64) -> i64
    %a5 = func.call @ticks(%a4, %big, %c7, %c3, %w3, %c5) : (i64, i64, i64, i64, i64, i64) -> i64
    %d0 = llvm.call @timeline_gif_delay_ns(%c0) : (i64) -> i64
    %d1 = llvm.call @timeline_gif_delay_ns(%c1) : (i64) -> i64
    %d2 = llvm.call @timeline_gif_delay_ns(%c2) : (i64) -> i64
    %d50 = llvm.call @timeline_gif_delay_ns(%c50) : (i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %d0, %ms100, %c6) : (i64, i64, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %d1, %ms100, %c7) : (i64, i64, i64, i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %d2, %ms20, %c8) : (i64, i64, i64, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %d50, %ms500, %c9) : (i64, i64, i64, i64) -> i64
    return %a9 : i64
  }

  func.func private @media(%acc: i64, %t: !llvm.ptr, %mono: i64, %want: i64, %code: i64) -> i64 {
    %v = llvm.call @timeline_media_at(%t, %mono) : (!llvm.ptr, i64) -> i64
    %r = func.call @t_expect_eq(%acc, %v, %want, %code) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func private @deadline(%acc: i64, %t: !llvm.ptr, %media: i64, %want: i64, %code: i64) -> i64 {
    %v = llvm.call @timeline_deadline(%t, %media) : (!llvm.ptr, i64) -> i64
    %r = func.call @t_expect_eq(%acc, %v, %want, %code) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func @test_timeline_monotonic() -> i64 attributes {test.pure} {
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
    %c12 = arith.constant 12 : i64
    %never = arith.constant 9223372036854775807 : i64
    %einval = arith.constant -22 : i64
    %m05 = arith.constant 500000 : i64
    %m1 = arith.constant 1000000 : i64
    %m15 = arith.constant 1500000 : i64
    %m2 = arith.constant 2000000 : i64
    %m3 = arith.constant 3000000 : i64
    %m4 = arith.constant 4000000 : i64
    %m5 = arith.constant 5000000 : i64
    %m9 = arith.constant 9000000 : i64
    %m95 = arith.constant 9500000 : i64
    %m10 = arith.constant 10000000 : i64
    %m12 = arith.constant 12000000 : i64
    %m20 = arith.constant 20000000 : i64
    %m21 = arith.constant 21000000 : i64
    %two = arith.constant 2.0 : f64
    %zero = arith.constant 0.0 : f64
    %t = llvm.call @timeline_new(%c0) : (i64) -> !llvm.ptr
    // Paused at 0 until started.
    %a1 = func.call @deadline(%c0, %t, %c0, %never, %c1) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %a2 = func.call @media(%a1, %t, %m1, %c0, %c2) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    llvm.call @timeline_start(%t, %m1) : (!llvm.ptr, i64) -> ()
    %a3 = func.call @media(%a2, %t, %m15, %m05, %c3) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %a4 = func.call @deadline(%a3, %t, %m2, %m3, %c4) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    // Rate 2 from mono 2 ms (media 1 ms).
    %rr = llvm.call @timeline_set_rate(%t, %two, %m2) : (!llvm.ptr, f64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %rr, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %a6 = func.call @media(%a5, %t, %m3, %m3, %c6) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %a7 = func.call @deadline(%a6, %t, %m5, %m4, %c7) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    // Pause at mono 4 ms (media 5 ms) holds media time.
    llvm.call @timeline_pause(%t, %m4) : (!llvm.ptr, i64) -> ()
    %a8 = func.call @media(%a7, %t, %m9, %m5, %c8) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %a9 = func.call @deadline(%a8, %t, %m10, %never, %c9) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    // Seek to 10 ms, resume at 20 ms: 12 ms one ms later at rate 2.
    llvm.call @timeline_seek(%t, %m10, %m9) : (!llvm.ptr, i64, i64) -> ()
    %a10 = func.call @media(%a9, %t, %m95, %m10, %c10) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    llvm.call @timeline_start(%t, %m20) : (!llvm.ptr, i64) -> ()
    %a11 = func.call @media(%a10, %t, %m21, %m12, %c11) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %rz = llvm.call @timeline_set_rate(%t, %zero, %m21) : (!llvm.ptr, f64, i64) -> i64
    %ro = llvm.call @timeline_audio_observe(%t, %c0, %m21) : (!llvm.ptr, i64, i64) -> i64
    %a12 = func.call @t_expect_eq(%a11, %rz, %einval, %c12) : (i64, i64, i64, i64) -> i64
    %a13 = func.call @t_expect_eq(%a12, %ro, %einval, %c12) : (i64, i64, i64, i64) -> i64
    llvm.call @timeline_free(%t) : (!llvm.ptr) -> ()
    return %a13 : i64
  }

  // Feeds k = 1..n observations {media = slope_ppm * 20k ms / 10^6 - 5 ms,
  // mono = 20k ms}.
  func.func private @feed(%t: !llvm.ptr, %n: i64, %slope_ppm: i64) {
    %c1 = arith.constant 1 : i64
    %ms20 = arith.constant 20000000 : i64
    %ms5 = arith.constant 5000000 : i64
    %ppm = arith.constant 1000000 : i64
    %n1 = arith.addi %n, %c1 : i64
    scf.for %k = %c1 to %n1 step %c1 : i64 {
      %mono = arith.muli %k, %ms20 : i64
      %p = arith.muli %mono, %slope_ppm : i64
      %m0 = arith.divsi %p, %ppm : i64
      %media = arith.subi %m0, %ms5 : i64
      %r = llvm.call @timeline_audio_observe(%t, %media, %mono) : (!llvm.ptr, i64, i64) -> i64
    }
    return
  }

  func.func @test_timeline_audio_fit() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c40 = arith.constant 40 : i64
    %s098 = arith.constant 980000 : i64
    %s2 = arith.constant 2000000 : i64
    %s105 = arith.constant 1050000 : i64
    %ms300 = arith.constant 300000000 : i64
    %ms289 = arith.constant 289000000 : i64
    %t = llvm.call @timeline_new(%c1) : (i64) -> !llvm.ptr
    llvm.call @timeline_start(%t, %c0) : (!llvm.ptr, i64) -> ()
    // A device clock 2 % slow and 5 ms behind: the fit recovers both.
    func.call @feed(%t, %c10, %s098) : (!llvm.ptr, i64, i64) -> ()
    %obs = llvm.call @timeline_stat(%t, %c0) : (!llvm.ptr, i64) -> i64
    %rate = llvm.call @timeline_stat(%t, %c1) : (!llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %obs, %c10, %c1) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %rate, %s098, %c2) : (i64, i64, i64, i64) -> i64
    %m = llvm.call @timeline_media_at(%t, %ms300) : (!llvm.ptr, i64) -> i64
    %d = arith.subi %m, %ms289 : i64
    %abs0 = arith.subi %c0, %d : i64
    %abs = arith.maxsi %d, %abs0 : i64
    %close = arith.cmpi sle, %abs, %c2 : i64
    %a3 = func.call @t_expect(%a2, %close, %c3) : (i64, i1, i64) -> i64
    llvm.call @timeline_free(%t) : (!llvm.ptr) -> ()
    // A wild slope is clamped to nominal * 1.05; the ring keeps 32.
    %u = llvm.call @timeline_new(%c1) : (i64) -> !llvm.ptr
    llvm.call @timeline_start(%u, %c0) : (!llvm.ptr, i64) -> ()
    func.call @feed(%u, %c40, %s2) : (!llvm.ptr, i64, i64) -> ()
    %r2 = llvm.call @timeline_stat(%u, %c1) : (!llvm.ptr, i64) -> i64
    %o2 = llvm.call @timeline_stat(%u, %c0) : (!llvm.ptr, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %r2, %s105, %c4) : (i64, i64, i64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %o2, %c40, %c5) : (i64, i64, i64, i64) -> i64
    llvm.call @timeline_free(%u) : (!llvm.ptr) -> ()
    return %a5 : i64
  }
}
