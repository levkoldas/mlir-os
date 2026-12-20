// RTP network source tests (guest/media/netsrc.mlir) on synthetic packet
// and arrival traces, no network.  Packets are L16/48000/2, 240 frames
// (5 ms) each, timestamp = sequence number x 240, arriving at sequence
// number x 5 ms (constant transit, so J = 0 and the playout target is
// read 960 + packet 240 = 1200 frames) unless stated; packet s carries
// left = (s mod 256 + 1) x 64 and right = left + 1 in every frame.
//   test_jb_trace    in order (playback starts at the 1200-frame target),
//                    reordered (played in order, counted), duplicate and
//                    late (dropped, counted), one loss (concealed by
//                    repeating the previous packet), two consecutive
//                    losses (repeat, then silence), underrun (silence,
//                    counted, rebuffering), overflow (128 ahead) and
//                    malformed / foreign-SSRC packets (-EINVAL, bad)
//   test_jb_wrap     sequence numbers 65530 .. 5 and timestamps across
//                    2^32 play in order (reads after 6 and 10 packets); arrivals alternating 0 / +1 ms
//                    late give the RFC 3550 jitter J -> 48 frames and the
//                    target 960 + 240 + 4 J
//   test_rtp_rate    the sender clock estimate (least-transit point per
//                    500 ms window, their lower envelope) on
//                    60 s of 5 ms packets with uniform 0..4 ms arrival
//                    jitter (LCG) for -500 and +500 ppm senders, the
//                    latter with every tenth pair of arrivals swapped:
//                    within 5 ppm; 1.0 before two windows
//   test_rtp_rate_stall  8 s of 5 ms packets with 0..3 ms jitter from
//                    +300 and -300 ppm senders, every arrival in
//                    [2 s, 3 s) and [6 s, 6.7 s) held to the stall's end
//                    (the host descheduled the receiver): within 10 ppm
//                    (a least-squares fit over the window minima reads
//                    +340 and -244 ppm on the same trace)
//   test_jb_clock    jb_put feeds the estimator: a +300 ppm sender over
//                    10 s with 0..2 ms jitter reads within 20 ppm
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @jb_new(i64, i64) -> !llvm.ptr
  llvm.func @jb_free(!llvm.ptr)
  llvm.func @jb_put(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @jb_read(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @jb_stat(!llvm.ptr, i64) -> i64
  llvm.func @jb_ratio(!llvm.ptr) -> f64
  llvm.func @jb_clock(!llvm.ptr) -> f64
  llvm.func @rtp_rate_init(!llvm.ptr, f64)
  llvm.func @rtp_rate_update(!llvm.ptr, i64, i64)
  llvm.func @rtp_rate_ratio(!llvm.ptr) -> f64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  func.func private @st8(%p: !llvm.ptr, %i: i64, %v: i64) {
    %b = arith.trunci %v : i64 to i8
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %b, %q : i8, !llvm.ptr
    return
  }
  func.func private @be(%p: !llvm.ptr, %at: i64, %v: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    scf.for %k = %c0 to %n step %c1 : i64 {
      %k1 = arith.addi %k, %c1 : i64
      %left = arith.subi %n, %k1 : i64
      %sh = arith.muli %left, %c8 : i64
      %b = arith.shrui %v, %sh : i64
      %o = arith.addi %at, %k : i64
      func.call @st8(%p, %o, %b) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // Packet seq (timestamp ts) into buf; its length.
  func.func private @mkpkt(%buf: !llvm.ptr, %seq: i64, %ts: i64, %ssrc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c64 = arith.constant 64 : i64
    %c255 = arith.constant 255 : i64
    %v128 = arith.constant 128 : i64
    %pt = arith.constant 96 : i64
    %frames = arith.constant 240 : i64
    func.call @st8(%buf, %c0, %v128) : (!llvm.ptr, i64, i64) -> ()
    func.call @st8(%buf, %c1, %pt) : (!llvm.ptr, i64, i64) -> ()
    func.call @be(%buf, %c2, %seq, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @be(%buf, %c4, %ts, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @be(%buf, %c8, %ssrc, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    %lo = arith.andi %seq, %c255 : i64
    %l1 = arith.addi %lo, %c1 : i64
    %left = arith.muli %l1, %c64 : i64
    %right = arith.addi %left, %c1 : i64
    scf.for %f = %c0 to %frames step %c1 : i64 {
      %o0 = arith.muli %f, %c4 : i64
      %o = arith.addi %o0, %c12 : i64
      %o2 = arith.addi %o, %c2 : i64
      func.call @be(%buf, %o, %left, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @be(%buf, %o2, %right, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    %pb = arith.muli %frames, %c4 : i64
    %len = arith.addi %pb, %c12 : i64
    return %len : i64
  }

  // Puts packet seq (ts = seq x 240, arrival seq x 5 ms + dt ns).
  func.func private @put(%jb: !llvm.ptr, %buf: !llvm.ptr, %seq: i64, %dt: i64) -> i64 {
    %c240 = arith.constant 240 : i64
    %ms5 = arith.constant 5000000 : i64
    %ssrc = arith.constant 305419896 : i64
    %ts = arith.muli %seq, %c240 : i64
    %len = func.call @mkpkt(%buf, %seq, %ts, %ssrc) : (!llvm.ptr, i64, i64, i64) -> i64
    %t0 = arith.muli %seq, %ms5 : i64
    %t = arith.addi %t0, %dt : i64
    %r = llvm.call @jb_put(%jb, %buf, %len, %t) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  // Packet id of output frame f: left sample / 64 - 1 (mod 256), -1 for
  // silence; -2 when right != left + 1.
  func.func private @id_at(%out: !llvm.ptr, %f: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %c0 = arith.constant 0 : i64
    %full = arith.constant 32768.0 : f32
    %i = arith.muli %f, %c2 : i64
    %i1 = arith.addi %i, %c1 : i64
    %pl = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %pr = llvm.getelementptr %out[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %l = llvm.load %pl : !llvm.ptr -> f32
    %r = llvm.load %pr : !llvm.ptr -> f32
    %lf = arith.mulf %l, %full : f32
    %rf = arith.mulf %r, %full : f32
    %li = arith.fptosi %lf : f32 to i64
    %ri = arith.fptosi %rf : f32 to i64
    %sil0 = arith.cmpi eq, %li, %c0 : i64
    %sil1 = arith.cmpi eq, %ri, %c0 : i64
    %sil = arith.andi %sil0, %sil1 : i1
    %l1 = arith.addi %li, %c1 : i64
    %pair = arith.cmpi eq, %ri, %l1 : i64
    %q = arith.shrsi %li, %c6 : i64
    %id = arith.subi %q, %c1 : i64
    %a = arith.select %pair, %id, %m2 : i64
    %b = arith.select %sil, %m1, %a : i64
    return %b : i64
  }

  // The ids of the four 240-frame quarters of a 960-frame read equal
  // a..d (the first and last frame of each quarter).
  func.func private @quarters(%acc: i64, %out: !llvm.ptr, %a: i64, %b: i64, %c: i64, %d: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c239 = arith.constant 239 : i64
    %c240 = arith.constant 240 : i64
    %c479 = arith.constant 479 : i64
    %c480 = arith.constant 480 : i64
    %c719 = arith.constant 719 : i64
    %c720 = arith.constant 720 : i64
    %c959 = arith.constant 959 : i64
    %i0 = func.call @id_at(%out, %c0) : (!llvm.ptr, i64) -> i64
    %i1 = func.call @id_at(%out, %c239) : (!llvm.ptr, i64) -> i64
    %i2 = func.call @id_at(%out, %c240) : (!llvm.ptr, i64) -> i64
    %i3 = func.call @id_at(%out, %c479) : (!llvm.ptr, i64) -> i64
    %i4 = func.call @id_at(%out, %c480) : (!llvm.ptr, i64) -> i64
    %i5 = func.call @id_at(%out, %c719) : (!llvm.ptr, i64) -> i64
    %i6 = func.call @id_at(%out, %c720) : (!llvm.ptr, i64) -> i64
    %i7 = func.call @id_at(%out, %c959) : (!llvm.ptr, i64) -> i64
    %e0 = arith.cmpi eq, %i0, %a : i64
    %e1 = arith.cmpi eq, %i1, %a : i64
    %e2 = arith.cmpi eq, %i2, %b : i64
    %e3 = arith.cmpi eq, %i3, %b : i64
    %e4 = arith.cmpi eq, %i4, %c : i64
    %e5 = arith.cmpi eq, %i5, %c : i64
    %e6 = arith.cmpi eq, %i6, %d : i64
    %e7 = arith.cmpi eq, %i7, %d : i64
    %x0 = arith.andi %e0, %e1 : i1
    %x1 = arith.andi %e2, %e3 : i1
    %x2 = arith.andi %e4, %e5 : i1
    %x3 = arith.andi %e6, %e7 : i1
    %y0 = arith.andi %x0, %x1 : i1
    %y1 = arith.andi %x2, %x3 : i1
    %all = arith.andi %y0, %y1 : i1
    %r = func.call @t_expect(%acc, %all, %code) : (i64, i1, i64) -> i64
    return %r : i64
  }

  // Puts packets lo .. hi (inclusive, in order); the number not accepted.
  func.func private @put_range(%jb: !llvm.ptr, %buf: !llvm.ptr, %lo: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %end = arith.addi %hi, %c1 : i64
    %bad = scf.for %s = %lo to %end step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %r = func.call @put(%jb, %buf, %s, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %ne = arith.cmpi ne, %r, %c0 : i64
      %inc = arith.extui %ne : i1 to i64
      %b1 = arith.addi %b, %inc : i64
      scf.yield %b1 : i64
    }
    return %bad : i64
  }

  func.func @test_jb_trace() -> i64 attributes {test.cases = "base", test.pure} {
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
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c19 = arith.constant 19 : i64
    %c20 = arith.constant 20 : i64
    %c21 = arith.constant 21 : i64
    %c22 = arith.constant 22 : i64
    %m1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %rate = arith.constant 48000 : i64
    %n = arith.constant 960 : i64
    %c240 = arith.constant 240 : i64
    %c480 = arith.constant 480 : i64
    %c720 = arith.constant 720 : i64
    %c1200 = arith.constant 1200 : i64
    %c1440 = arith.constant 1440 : i64
    %c2048 = arith.constant 2048 : i64
    %c7680 = arith.constant 7680 : i64
    %jb = llvm.call @jb_new(%rate, %c2) : (i64, i64) -> !llvm.ptr
    %buf = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc_zeroed(%c7680) : (i64) -> !llvm.ptr
    // Nothing yet: silence, not an underrun.
    %r0 = llvm.call @jb_read(%jb, %out, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %r0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    // 1..4 (960 frames) stay below the 1200-frame target; 5 and 6 reach it.
    %b1 = func.call @put_range(%jb, %buf, %c1, %c4) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %r1 = llvm.call @jb_read(%jb, %out, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %r1, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %b2 = func.call @put_range(%jb, %buf, %c5, %c6) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %r2 = llvm.call @jb_read(%jb, %out, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %r2, %n, %c3) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @quarters(%a2, %out, %c1, %c2, %c3, %c4, %c3) : (i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %t = llvm.call @jb_stat(%jb, %c11) : (!llvm.ptr, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %t, %c1200, %c4) : (i64, i64, i64, i64) -> i64
    // 7..10, then 12 before 11, 13, 14: in order, one reordered.
    %b3 = func.call @put_range(%jb, %buf, %c7, %c10) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %r3 = llvm.call @jb_read(%jb, %out, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a5 = func.call @quarters(%a4, %out, %c5, %c6, %c7, %c8, %c5) : (i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %p12 = func.call @put(%jb, %buf, %c12, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %p11 = func.call @put(%jb, %buf, %c11, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %b4 = func.call @put_range(%jb, %buf, %c13, %c14) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %r4 = llvm.call @jb_read(%jb, %out, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a6 = func.call @quarters(%a5, %out, %c9, %c10, %c11, %c12, %c6) : (i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %ro = llvm.call @jb_stat(%jb, %c4) : (!llvm.ptr, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %ro, %c1, %c7) : (i64, i64, i64, i64) -> i64
    // Duplicate 13, late 9.
    %d = func.call @put(%jb, %buf, %c13, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %l = func.call @put(%jb, %buf, %c9, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %d, %c1, %c8) : (i64, i64, i64, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %l, %c2, %c8) : (i64, i64, i64, i64) -> i64
    %sd = llvm.call @jb_stat(%jb, %c3) : (!llvm.ptr, i64) -> i64
    %sl = llvm.call @jb_stat(%jb, %c2) : (!llvm.ptr, i64) -> i64
    %a10 = func.call @t_expect_eq(%a9, %sd, %c1, %c9) : (i64, i64, i64, i64) -> i64
    %a11 = func.call @t_expect_eq(%a10, %sl, %c1, %c9) : (i64, i64, i64, i64) -> i64
    // 15 lost: 13, 14, 14 again (repetition), 16.
    %b5 = func.call @put_range(%jb, %buf, %c16, %c17) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %r5 = llvm.call @jb_read(%jb, %out, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a12 = func.call @quarters(%a11, %out, %c13, %c14, %c14, %c16, %c10) : (i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %lost1 = llvm.call @jb_stat(%jb, %c1) : (!llvm.ptr, i64) -> i64
    %a13 = func.call @t_expect_eq(%a12, %lost1, %c1, %c11) : (i64, i64, i64, i64) -> i64
    // 18 and 19 lost: 17, 17 (repetition), silence, 20.
    %b6 = func.call @put_range(%jb, %buf, %c20, %c22) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %r6 = llvm.call @jb_read(%jb, %out, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a14 = func.call @quarters(%a13, %out, %c17, %c17, %m1, %c20, %c12) : (i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %lost3 = llvm.call @jb_stat(%jb, %c1) : (!llvm.ptr, i64) -> i64
    %conc = llvm.call @jb_stat(%jb, %c7) : (!llvm.ptr, i64) -> i64
    %a15 = func.call @t_expect_eq(%a14, %lost3, %c3, %c13) : (i64, i64, i64, i64) -> i64
    %a16 = func.call @t_expect_eq(%a15, %conc, %c720, %c13) : (i64, i64, i64, i64) -> i64
    // Underrun: 21, 22, then 480 frames of silence; then all silence.
    %r7 = llvm.call @jb_read(%jb, %out, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a17 = func.call @t_expect_eq(%a16, %r7, %c480, %c14) : (i64, i64, i64, i64) -> i64
    %a18 = func.call @quarters(%a17, %out, %c21, %c22, %m1, %m1, %c14) : (i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %r8 = llvm.call @jb_read(%jb, %out, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a19 = func.call @t_expect_eq(%a18, %r8, %c0, %c14) : (i64, i64, i64, i64) -> i64
    %und = llvm.call @jb_stat(%jb, %c8) : (!llvm.ptr, i64) -> i64
    %a20 = func.call @t_expect_eq(%a19, %und, %c1440, %c14) : (i64, i64, i64, i64) -> i64
    // Overflow (128 ahead), malformed (version 1, a 3-byte payload) and a
    // foreign SSRC.
    %c200 = arith.constant 200 : i64
    %ov = func.call @put(%jb, %buf, %c200, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %c15 = arith.constant 15 : i64
    %a21 = func.call @t_expect_eq(%a20, %ov, %c3, %c15) : (i64, i64, i64, i64) -> i64
    %ssrc = arith.constant 305419896 : i64
    %c23 = arith.constant 23 : i64
    %ts23 = arith.muli %c23, %c240 : i64
    %len = func.call @mkpkt(%buf, %c23, %ts23, %ssrc) : (!llvm.ptr, i64, i64, i64) -> i64
    %v1 = arith.constant 64 : i64
    func.call @st8(%buf, %c0, %v1) : (!llvm.ptr, i64, i64) -> ()
    %bad1 = llvm.call @jb_put(%jb, %buf, %len, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %v2 = arith.constant 128 : i64
    func.call @st8(%buf, %c0, %v2) : (!llvm.ptr, i64, i64) -> ()
    %c15b = arith.constant 15 : i64
    %bad2 = llvm.call @jb_put(%jb, %buf, %c15b, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %other = arith.constant 1 : i64
    %len3 = func.call @mkpkt(%buf, %c23, %ts23, %other) : (!llvm.ptr, i64, i64, i64) -> i64
    %bad3 = llvm.call @jb_put(%jb, %buf, %len3, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %c16b = arith.constant 16 : i64
    %a22 = func.call @t_expect_eq(%a21, %bad1, %einval, %c16b) : (i64, i64, i64, i64) -> i64
    %a23 = func.call @t_expect_eq(%a22, %bad2, %einval, %c16b) : (i64, i64, i64, i64) -> i64
    %a24 = func.call @t_expect_eq(%a23, %bad3, %einval, %c16b) : (i64, i64, i64, i64) -> i64
    %sb = llvm.call @jb_stat(%jb, %c6) : (!llvm.ptr, i64) -> i64
    %so = llvm.call @jb_stat(%jb, %c5) : (!llvm.ptr, i64) -> i64
    %sr = llvm.call @jb_stat(%jb, %c0) : (!llvm.ptr, i64) -> i64
    %c17b = arith.constant 17 : i64
    %a25 = func.call @t_expect_eq(%a24, %sb, %c3, %c17b) : (i64, i64, i64, i64) -> i64
    %a26 = func.call @t_expect_eq(%a25, %so, %c1, %c17b) : (i64, i64, i64, i64) -> i64
    %a27 = func.call @t_expect_eq(%a26, %sr, %c19, %c17b) : (i64, i64, i64, i64) -> i64
    // Every in-order put was accepted.
    %b12 = arith.addi %b1, %b2 : i64
    %b34 = arith.addi %b3, %b4 : i64
    %b56 = arith.addi %b5, %b6 : i64
    %bx = arith.addi %b12, %b34 : i64
    %bs = arith.addi %bx, %b56 : i64
    %p1112 = arith.addi %p11, %p12 : i64
    %ball = arith.addi %bs, %p1112 : i64
    %c18 = arith.constant 18 : i64
    %a28 = func.call @t_expect_eq(%a27, %ball, %c0, %c18) : (i64, i64, i64, i64) -> i64
    llvm.call @jb_free(%jb) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %a28 : i64
  }

  func.func @test_jb_wrap() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c240 = arith.constant 240 : i64
    %rate = arith.constant 48000 : i64
    %n = arith.constant 960 : i64
    %c2048 = arith.constant 2048 : i64
    %c7680 = arith.constant 7680 : i64
    %mask16 = arith.constant 65535 : i64
    %mask32 = arith.constant 4294967295 : i64
    %ssrc = arith.constant 7 : i64
    %buf = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc_zeroed(%c7680) : (i64) -> !llvm.ptr
    // Packet k = 0..11: seq 65530 + k (mod 2^16), ts 2^32 - 1440 + 240 k
    // (mod 2^32), arriving at k x 5 ms.
    %jb = llvm.call @jb_new(%rate, %c2) : (i64, i64) -> !llvm.ptr
    %s0 = arith.constant 65530 : i64
    %t0 = arith.constant 4294965856 : i64
    %ms5 = arith.constant 5000000 : i64
    %c12 = arith.constant 12 : i64
    %c6 = arith.constant 6 : i64
    %acc = scf.for %k = %c0 to %c12 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %sq0 = arith.addi %s0, %k : i64
      %sq = arith.andi %sq0, %mask16 : i64
      %tk = arith.muli %k, %c240 : i64
      %ts0 = arith.addi %t0, %tk : i64
      %ts = arith.andi %ts0, %mask32 : i64
      %len = func.call @mkpkt(%buf, %sq, %ts, %ssrc) : (!llvm.ptr, i64, i64, i64) -> i64
      %at = arith.muli %k, %ms5 : i64
      %r = llvm.call @jb_put(%jb, %buf, %len, %at) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %a1 = func.call @t_expect_eq(%a, %r, %c0, %c1) : (i64, i64, i64, i64) -> i64
      // After 6 and 10 packets (1440 frames buffered each time), read 4.
      %k1 = arith.addi %k, %c1 : i64
      %is6 = arith.cmpi eq, %k1, %c6 : i64
      %is10 = arith.cmpi eq, %k1, %c10 : i64
      %at6 = arith.ori %is6, %is10 : i1
      %a2 = scf.if %at6 -> (i64) {
        %g = llvm.call @jb_read(%jb, %out, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %x = func.call @t_expect_eq(%a1, %g, %n, %c2) : (i64, i64, i64, i64) -> i64
        // ids (seq mod 256): 250..253, then 254, 255, 0, 1.
        %first = arith.cmpi eq, %k1, %c6 : i64
        %w0 = arith.constant 250 : i64
        %w4 = arith.constant 254 : i64
        %base = arith.select %first, %w0, %w4 : i64
        %c255 = arith.constant 255 : i64
        %i1 = arith.addi %base, %c1 : i64
        %i2 = arith.addi %base, %c2 : i64
        %i3 = arith.addi %base, %c3 : i64
        %j1 = arith.andi %i1, %c255 : i64
        %j2 = arith.andi %i2, %c255 : i64
        %j3 = arith.andi %i3, %c255 : i64
        %y = func.call @quarters(%x, %out, %base, %j1, %j2, %j3, %c3) : (i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %a1 : i64
      }
      scf.yield %a2 : i64
    }
    %lost = llvm.call @jb_stat(%jb, %c1) : (!llvm.ptr, i64) -> i64
    %late = llvm.call @jb_stat(%jb, %c2) : (!llvm.ptr, i64) -> i64
    %b0 = func.call @t_expect_eq(%acc, %lost, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %b1 = func.call @t_expect_eq(%b0, %late, %c0, %c4) : (i64, i64, i64, i64) -> i64
    llvm.call @jb_free(%jb) : (!llvm.ptr) -> ()
    // Jitter: packet s arrives at s x 5 ms, plus 1 ms for odd s: |D| = 48
    // frames every packet, so J -> 48 (RFC 3550 A.8 rounding: 47 or 48).
    %jb2 = llvm.call @jb_new(%rate, %c2) : (i64, i64) -> !llvm.ptr
    %c400 = arith.constant 400 : i64
    %ms1 = arith.constant 1000000 : i64
    scf.for %s = %c1 to %c400 step %c1 : i64 {
      %odd = arith.andi %s, %c1 : i64
      %dt = arith.muli %odd, %ms1 : i64
      %r = func.call @put(%jb2, %buf, %s, %dt) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %m4 = arith.remui %s, %c4 : i64
      %rd = arith.cmpi eq, %m4, %c0 : i64
      scf.if %rd {
        %g = llvm.call @jb_read(%jb2, %out, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      }
    }
    %j = llvm.call @jb_stat(%jb2, %c10) : (!llvm.ptr, i64) -> i64
    %c47 = arith.constant 47 : i64
    %c48 = arith.constant 48 : i64
    %jlo = arith.cmpi sge, %j, %c47 : i64
    %jhi = arith.cmpi sle, %j, %c48 : i64
    %jok = arith.andi %jlo, %jhi : i1
    %b2 = func.call @t_expect(%b1, %jok, %c5) : (i64, i1, i64) -> i64
    %t = llvm.call @jb_stat(%jb2, %c11) : (!llvm.ptr, i64) -> i64
    %j4 = arith.muli %j, %c4 : i64
    %t0w = arith.addi %n, %c240 : i64
    %tw = arith.addi %t0w, %j4 : i64
    %c6b = arith.constant 6 : i64
    %b3 = func.call @t_expect_eq(%b2, %t, %tw, %c6b) : (i64, i64, i64, i64) -> i64
    llvm.call @jb_free(%jb2) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %b3 : i64
  }

  // Uniform jitter in [0, span) ns from an LCG state: (jitter, next state).
  func.func private @lcg(%x: i64, %span: i64) -> (i64, i64) {
    %a = arith.constant 6364136223846793005 : i64
    %c = arith.constant 1442695040888963407 : i64
    %c33 = arith.constant 33 : i64
    %m = arith.muli %x, %a : i64
    %n = arith.addi %m, %c : i64
    %h = arith.shrui %n, %c33 : i64
    %j = arith.remui %h, %span : i64
    return %j, %n : i64, i64
  }

  // Arrival (ns) of packet i from a sender at (1 + ppm 1e-6) x 48000 Hz.
  func.func private @arrival(%i: i64, %ppm: f64) -> i64 {
    %c240 = arith.constant 240.0 : f64
    %rate = arith.constant 48000.0 : f64
    %one = arith.constant 1.0 : f64
    %micro = arith.constant 1.0e-6 : f64
    %sec = arith.constant 1.0e9 : f64
    %fi = arith.sitofp %i : i64 to f64
    %ts = arith.mulf %fi, %c240 : f64
    %d = arith.mulf %ppm, %micro : f64
    %f = arith.addf %one, %d : f64
    %r = arith.mulf %rate, %f : f64
    %s = arith.divf %ts, %r : f64
    %ns = arith.mulf %s, %sec : f64
    %t = arith.fptosi %ns : f64 to i64
    return %t : i64
  }

  // Estimated sender clock offset in ppm for 60 s of packets (12000).
  func.func private @estimate(%ppm: f64, %swap: i1) -> f64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c240 = arith.constant 240 : i64
    %n = arith.constant 12000 : i64
    %span = arith.constant 4000000 : i64
    %base = arith.constant 1000000 : i64
    %t0 = arith.constant 5000000000 : i64
    %nominal = arith.constant 48000.0 : f64
    %one = arith.constant 1.0 : f64
    %mega = arith.constant 1.0e6 : f64
    %esz = layout.size @rtp_rate
    %e = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @rtp_rate_init(%e, %nominal) : (!llvm.ptr, f64) -> ()
    %seed = arith.constant 88172645463325252 : i64
    // Pairs (2k, 2k + 1); with swap, every tenth pair arrives reversed.
    %pairs = arith.divui %n, %c2 : i64
    %fin = scf.for %k = %c0 to %pairs step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %i0 = arith.muli %k, %c2 : i64
      %i1 = arith.addi %i0, %c1 : i64
      %j0, %x1 = func.call @lcg(%x, %span) : (i64, i64) -> (i64, i64)
      %j1, %x2 = func.call @lcg(%x1, %span) : (i64, i64) -> (i64, i64)
      %a0 = func.call @arrival(%i0, %ppm) : (i64, f64) -> i64
      %a1 = func.call @arrival(%i1, %ppm) : (i64, f64) -> i64
      %t0a = arith.addi %a0, %j0 : i64
      %t1a = arith.addi %a1, %j1 : i64
      %r0 = arith.addi %t0a, %t0 : i64
      %r1 = arith.addi %t1a, %t0 : i64
      %ts0a = arith.muli %i0, %c240 : i64
      %ts1a = arith.muli %i1, %c240 : i64
      %ts0 = arith.addi %ts0a, %base : i64
      %ts1 = arith.addi %ts1a, %base : i64
      %m = arith.remui %k, %c10 : i64
      %tenth = arith.cmpi eq, %m, %c0 : i64
      %rev = arith.andi %tenth, %swap : i1
      scf.if %rev {
        llvm.call @rtp_rate_update(%e, %r1, %ts1) : (!llvm.ptr, i64, i64) -> ()
        llvm.call @rtp_rate_update(%e, %r0, %ts0) : (!llvm.ptr, i64, i64) -> ()
      } else {
        llvm.call @rtp_rate_update(%e, %r0, %ts0) : (!llvm.ptr, i64, i64) -> ()
        llvm.call @rtp_rate_update(%e, %r1, %ts1) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.yield %x2 : i64
    }
    %ratio = llvm.call @rtp_rate_ratio(%e) : (!llvm.ptr) -> f64
    %d = arith.subf %ratio, %one : f64
    %p = arith.mulf %d, %mega : f64
    return %p : f64
  }

  func.func private @within(%acc: i64, %got: f64, %want: f64, %tol: f64, %code: i64) -> i64 {
    %d = arith.subf %got, %want : f64
    %a = math.absf %d : f64
    %ok = arith.cmpf olt, %a, %tol : f64
    %r = func.call @t_expect(%acc, %ok, %code) : (i64, i1, i64) -> i64
    return %r : i64
  }

  func.func @test_rtp_rate() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %true = arith.constant true
    %false = arith.constant false
    %tol = arith.constant 5.0 : f64
    %p500 = arith.constant 500.0 : f64
    %m500 = arith.constant -500.0 : f64
    %one = arith.constant 1.0 : f64
    %nominal = arith.constant 48000.0 : f64
    %esz = layout.size @rtp_rate
    %e = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @rtp_rate_init(%e, %nominal) : (!llvm.ptr, f64) -> ()
    %t = arith.constant 123 : i64
    llvm.call @rtp_rate_update(%e, %t, %t) : (!llvm.ptr, i64, i64) -> ()
    %r1 = llvm.call @rtp_rate_ratio(%e) : (!llvm.ptr) -> f64
    %eq = arith.cmpf oeq, %r1, %one : f64
    %a1 = func.call @t_expect(%c0, %eq, %c1) : (i64, i1, i64) -> i64
    %up = func.call @estimate(%p500, %true) : (f64, i1) -> f64
    %a2 = func.call @within(%a1, %up, %p500, %tol, %c2) : (i64, f64, f64, f64, i64) -> i64
    %down = func.call @estimate(%m500, %false) : (f64, i1) -> f64
    %a3 = func.call @within(%a2, %down, %m500, %tol, %c3) : (i64, f64, f64, f64, i64) -> i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %half = arith.constant 500000000 : i64
    %sec = arith.constant 1000000000 : i64
    %late = arith.constant 1500000000 : i64
    %ticks = arith.constant 48000 : i64
    %older = arith.constant 24000 : i64
    llvm.call @rtp_rate_init(%e, %nominal) : (!llvm.ptr, f64) -> ()
    llvm.call @rtp_rate_update(%e, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @rtp_rate_update(%e, %half, %c0) : (!llvm.ptr, i64, i64) -> ()
    %repeat = llvm.call @rtp_rate_ratio(%e) : (!llvm.ptr) -> f64
    %unchanged = arith.cmpf oeq, %repeat, %one : f64
    %a4 = func.call @t_expect(%a3, %unchanged, %c4) : (i64, i1, i64) -> i64
    llvm.call @rtp_rate_update(%e, %sec, %ticks) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @rtp_rate_update(%e, %late, %older) : (!llvm.ptr, i64, i64) -> ()
    %recover = llvm.call @rtp_rate_ratio(%e) : (!llvm.ptr) -> f64
    %eps = arith.constant 1.0e-12 : f64
    %a5 = func.call @within(%a4, %recover, %one, %eps, %c5) : (i64, f64, f64, f64, i64) -> i64
    return %a5 : i64
  }

  // Estimated sender clock offset in ppm for 8 s of packets (1600), the
  // arrivals in the two stalls held to the stall's end (1/1000 of their
  // offset into it apart).
  func.func private @estimate_stalled(%ppm: f64) -> f64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c240 = arith.constant 240 : i64
    %c1000 = arith.constant 1000 : i64
    %n = arith.constant 1600 : i64
    %span = arith.constant 3000000 : i64
    %base = arith.constant 1000000 : i64
    %t0 = arith.constant 5000000000 : i64
    %s1 = arith.constant 2000000000 : i64
    %e1 = arith.constant 3000000000 : i64
    %s2 = arith.constant 6000000000 : i64
    %e2 = arith.constant 6700000000 : i64
    %nominal = arith.constant 48000.0 : f64
    %one = arith.constant 1.0 : f64
    %mega = arith.constant 1.0e6 : f64
    %esz = layout.size @rtp_rate
    %e = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @rtp_rate_init(%e, %nominal) : (!llvm.ptr, f64) -> ()
    %seed = arith.constant 88172645463325252 : i64
    %fin = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %j, %x1 = func.call @lcg(%x, %span) : (i64, i64) -> (i64, i64)
      %a0 = func.call @arrival(%i, %ppm) : (i64, f64) -> i64
      %a = arith.addi %a0, %j : i64
      %a1 = func.call @hold(%a, %s1, %e1) : (i64, i64, i64) -> i64
      %a2 = func.call @hold(%a1, %s2, %e2) : (i64, i64, i64) -> i64
      %r = arith.addi %a2, %t0 : i64
      %tsa = arith.muli %i, %c240 : i64
      %ts = arith.addi %tsa, %base : i64
      llvm.call @rtp_rate_update(%e, %r, %ts) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %x1 : i64
    }
    %ratio = llvm.call @rtp_rate_ratio(%e) : (!llvm.ptr) -> f64
    %d = arith.subf %ratio, %one : f64
    %p = arith.mulf %d, %mega : f64
    return %p : f64
  }

  // An arrival a inside the stall [s, e) is delivered at e + (a - s) /
  // 1000.
  func.func private @hold(%a: i64, %s: i64, %e: i64) -> i64 {
    %c1000 = arith.constant 1000 : i64
    %in0 = arith.cmpi sge, %a, %s : i64
    %in1 = arith.cmpi slt, %a, %e : i64
    %in = arith.andi %in0, %in1 : i1
    %o = arith.subi %a, %s : i64
    %q = arith.divui %o, %c1000 : i64
    %late = arith.addi %e, %q : i64
    %r = arith.select %in, %late, %a : i64
    return %r : i64
  }

  func.func @test_rtp_rate_stall() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %tol = arith.constant 10.0 : f64
    %p300 = arith.constant 300.0 : f64
    %m300 = arith.constant -300.0 : f64
    %up = func.call @estimate_stalled(%p300) : (f64) -> f64
    %a1 = func.call @within(%c0, %up, %p300, %tol, %c1) : (i64, f64, f64, f64, i64) -> i64
    %down = func.call @estimate_stalled(%m300) : (f64) -> f64
    %a2 = func.call @within(%a1, %down, %m300, %tol, %c2) : (i64, f64, f64, f64, i64) -> i64
    return %a2 : i64
  }

  func.func @test_jb_clock() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c240 = arith.constant 240 : i64
    %rate = arith.constant 48000 : i64
    %n = arith.constant 960 : i64
    %packets = arith.constant 2000 : i64
    %span = arith.constant 2000000 : i64
    %ssrc = arith.constant 99 : i64
    %c2048 = arith.constant 2048 : i64
    %c7680 = arith.constant 7680 : i64
    %ppm = arith.constant 300.0 : f64
    %buf = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc_zeroed(%c7680) : (i64) -> !llvm.ptr
    %jb = llvm.call @jb_new(%rate, %c2) : (i64, i64) -> !llvm.ptr
    %seed = arith.constant 42 : i64
    %acc:2 = scf.for %i = %c0 to %packets step %c1 iter_args(%x = %seed, %bad = %c0) -> (i64, i64) : i64 {
      %j, %x1 = func.call @lcg(%x, %span) : (i64, i64) -> (i64, i64)
      %a = func.call @arrival(%i, %ppm) : (i64, f64) -> i64
      %t = arith.addi %a, %j : i64
      %ts = arith.muli %i, %c240 : i64
      %len = func.call @mkpkt(%buf, %i, %ts, %ssrc) : (!llvm.ptr, i64, i64, i64) -> i64
      %r = llvm.call @jb_put(%jb, %buf, %len, %t) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %ne = arith.cmpi ne, %r, %c0 : i64
      %inc = arith.extui %ne : i1 to i64
      %bad1 = arith.addi %bad, %inc : i64
      %i1 = arith.addi %i, %c1 : i64
      %m4 = arith.remui %i1, %c4 : i64
      %rd = arith.cmpi eq, %m4, %c0 : i64
      scf.if %rd {
        %g = llvm.call @jb_read(%jb, %out, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      }
      scf.yield %x1, %bad1 : i64, i64
    }
    %a1 = func.call @t_expect_eq(%c0, %acc#1, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %ratio = llvm.call @jb_ratio(%jb) : (!llvm.ptr) -> f64
    %one = arith.constant 1.0 : f64
    %mega = arith.constant 1.0e6 : f64
    %d = arith.subf %ratio, %one : f64
    %p = arith.mulf %d, %mega : f64
    %tol = arith.constant 20.0 : f64
    %a2 = func.call @within(%a1, %p, %ppm, %tol, %c2) : (i64, f64, f64, f64, i64) -> i64
    llvm.call @jb_free(%jb) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %a2 : i64
  }
  func.func @test_jb_buffer_control() -> i64 attributes {test.cases = "base", test.pure} {
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %unit = arith.constant 1.0 : f64
    %one_packet = arith.constant 1.0005 : f64
    %seven_packets = arith.constant 1.0035 : f64
    %edge = func.call @buffer_gain(%c9, %unit) : (i64, f64) -> i64
    %over = func.call @buffer_gain(%c10, %one_packet) : (i64, f64) -> i64
    %deep = func.call @buffer_gain(%c16, %seven_packets) : (i64, f64) -> i64
    %a = arith.ori %edge, %over : i64
    %r = arith.ori %a, %deep : i64
    return %r : i64
  }

  func.func private @buffer_gain(%packets: i64, %gain: f64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %last = arith.subi %packets, %c1 : i64
    %c60 = arith.constant 60 : i64
    %rate = arith.constant 48000 : i64
    %n = arith.constant 960 : i64
    %c2048 = arith.constant 2048 : i64
    %c7680 = arith.constant 7680 : i64
    %buf = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc_zeroed(%c7680) : (i64) -> !llvm.ptr
    %jb = llvm.call @jb_new(%rate, %c2) : (i64, i64) -> !llvm.ptr
    %b0 = func.call @put_range(%jb, %buf, %c0, %last) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %b0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %res:3 = scf.for %k = %c0 to %c60 step %c1 iter_args(%bad = %c0, %early = %c0, %ec = %c0) -> (i64, i64, i64) : i64 {
      %g = llvm.call @jb_read(%jb, %out, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %k4 = arith.muli %k, %c4 : i64
      %lo = arith.addi %k4, %packets : i64
      %hi = arith.addi %lo, %c3 : i64
      %b = func.call @put_range(%jb, %buf, %lo, %hi) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %bad1 = arith.addi %bad, %b : i64
      %at10 = arith.cmpi eq, %k, %c10 : i64
      %cl = llvm.call @jb_clock(%jb) : (!llvm.ptr) -> f64
      %ra = llvm.call @jb_ratio(%jb) : (!llvm.ptr) -> f64
      %same = arith.cmpf oeq, %cl, %ra : f64
      %one = arith.constant 1.0 : f64
      %unit = arith.cmpf oeq, %ra, %one : f64
      %ok = arith.andi %same, %unit : i1
      %okv = arith.extui %ok : i1 to i64
      %e1 = arith.select %at10, %c1, %early : i64
      %ec1 = arith.select %at10, %okv, %ec : i64
      scf.yield %bad1, %e1, %ec1 : i64, i64, i64
    }
    %a2 = func.call @t_expect_eq(%a1, %res#0, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %res#2, %c1, %c3) : (i64, i64, i64, i64) -> i64
    %clock = llvm.call @jb_clock(%jb) : (!llvm.ptr) -> f64
    %ratio = llvm.call @jb_ratio(%jb) : (!llvm.ptr) -> f64
    %want = arith.mulf %ratio, %gain : f64
    %tol = arith.constant 1.0e-9 : f64
    %d0 = arith.subf %clock, %want : f64
    %d = math.absf %d0 : f64
    %close = arith.cmpf ole, %d, %tol : f64
    %a4 = func.call @t_expect(%a3, %close, %c4) : (i64, i1, i64) -> i64
    %sk = llvm.call @jb_stat(%jb, %c9) : (!llvm.ptr, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %sk, %c0, %c9) : (i64, i64, i64, i64) -> i64
    llvm.call @jb_free(%jb) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %a5 : i64
  }
}
