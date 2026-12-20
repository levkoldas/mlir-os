// Congestion control and RTT estimation: CUBIC behind the controller
// interface of net/cc.mlir (net/cc_cubic.mlir) and TCP's RTT estimator
// (net/tcp_cc.mlir).
//
// test_tcp_cc_icbrt      exact floor cube roots: 0, 1, 7, 8, 26, 27, 63, 64,
//                        10^9 - 1, 10^9, 2^63 - 1, 2^63, 2^64 - 1.
// test_tcp_cc_init       RFC 6928 initial windows for mss 1460, 536, 9000,
//                        0 (taken as 1); ssthresh 2^62.
// test_tcp_cc_k          W_max = 100 segments: congestion event at cwnd
//                        100000 (mss 1000) -> cwnd = ssthresh = 70000,
//                        K = cbrt(75) s = 4.217163 s +-1 ms; W_max = 1000
//                        segments of 1460 -> K = cbrt(750) = 9.085603 s;
//                        recovery start time recorded.
// test_tcp_cc_slowstart  cwnd doubles per RTT of per-segment ACKs; a
//                        stretch ACK grows by 2 mss only (ABC L = 2);
//                        no growth when not cwnd-limited or acked = 0.
// test_tcp_cc_avoid      CA after the 100-segment event with RTT 100 ms:
//                        concave approach (t = 2 s: W_cubic(2 s) = 95.6
//                        segments), W_max reached at t ~ K, convex growth
//                        beyond (t = 6 s: W_cubic = 102.3 segments).
// test_tcp_cc_reno       W_max = 20 segments and RTT 1 ms: after 50 RTTs
//                        cwnd follows the Reno estimate (about one segment
//                        per RTT), far above W_cubic (< 15 segments).
// test_tcp_cc_fastconv   a second event below W_max: W_max = 0.85 cwnd
//                        (59500), ssthresh 49000, K = cbrt(26.25) s; the
//                        2 mss ssthresh floor.
// test_tcp_cc_rto        RTO: cwnd = 1 mss, ssthresh 0.7 flight, slow start
//                        stops at ssthresh, the epoch starts with K for
//                        W_max = 100 segments; a second RTO.
// test_tcp_cc_rtt        RFC 6298: first sample 100 ms -> SRTT 100,
//                        RTTVAR 50, RTO 300 ms; later samples; min and
//                        latest; backoff doubling up to 60 s and reset by
//                        a sample; 200 ms and 60 s clamps; 1 s before any
//                        sample.
// test_tcp_cc_undo       cc_save / cc_undo (RFC 4015 step 9): undoing the
//                        first reduction restores ssthresh 2^62 and W_max 0
//                        (slow start goes on); undoing a fast-convergence
//                        reduction restores W_max 100000, so the next epoch
//                        has K = cbrt(50) s for cwnd 80000.
// test_tcp_cc_eifel      rtt_eifel (RFC 4015 step 11): SRTT = max(SRTT_prev,
//                        R), RTTVAR = max(RTTVAR_prev, R/2), RTO bounds,
//                        min and latest RTT.
module {
  llvm.func @cc_icbrt(i64) -> i64
  llvm.func @cc_init(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64)
  llvm.func @cc_ack_begin(!llvm.ptr, i64)
  llvm.func @cc_on_ack(!llvm.ptr, !llvm.ptr)
  llvm.func @cc_on_congestion(!llvm.ptr, i64, i64)
  llvm.func @cc_on_rto(!llvm.ptr, i64)
  llvm.func @cc_cwnd(!llvm.ptr) -> i64
  llvm.func @cc_ssthresh(!llvm.ptr) -> i64
  llvm.func @cc_detail(!llvm.ptr, i64) -> i64
  llvm.func @cc_recovery_start_ns(!llvm.ptr) -> i64
  llvm.func @rtt_init(!llvm.ptr)
  llvm.func @rtt_sample(!llvm.ptr, i64)
  llvm.func @rtt_backoff(!llvm.ptr)
  llvm.func @rtt_rto_ns(!llvm.ptr) -> i64
  llvm.func @rtt_srtt_ns(!llvm.ptr) -> i64
  llvm.func @rtt_rttvar_ns(!llvm.ptr) -> i64
  llvm.func @rtt_min_ns(!llvm.ptr) -> i64
  llvm.func @rtt_latest_ns(!llvm.ptr) -> i64
  llvm.func @rtt_has_sample(!llvm.ptr) -> i1
  llvm.func @cc_save(!llvm.ptr)
  llvm.func @cc_undo(!llvm.ptr, i64, i64)
  llvm.func @rtt_eifel(!llvm.ptr, i64, i64, i64)
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @m_step("tcp_cc: BAD step \00")
  llvm.mlir.global internal constant @m_got(" got \00")


  // A CUBIC controller record with its private block (cc_init by cinit).
  func.func private @new_cc() -> !llvm.ptr {
    %sz = layout.size @cc
    %cc = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %pb = layout.constant @CC_PRIV_BYTES
    %p = llvm.call @alloc_zeroed(%pb) : (i64) -> !llvm.ptr
    layout.store %p, %cc, @cc::@priv : !llvm.ptr, !llvm.ptr
    return %cc : !llvm.ptr
  }
  func.func private @free_cc(%cc: !llvm.ptr) {
    %p = layout.load %cc, @cc::@priv : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%p) : (!llvm.ptr) -> ()
    llvm.call @free(%cc) : (!llvm.ptr) -> ()
    return
  }
  func.func private @cinit(%cc: !llvm.ptr, %mss: i64) {
    %c0 = arith.constant 0 : i64
    %id = layout.constant @CC_CUBIC
    %fl = layout.constant @CC_TCP
    %p = layout.load %cc, @cc::@priv : !llvm.ptr -> !llvm.ptr
    llvm.call @cc_init(%cc, %p, %id, %mss, %fl, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    return
  }
  // One ACK of `acked` bytes at `now` with SRTT `rtt`.
  func.func private @cack(%cc: !llvm.ptr, %acked: i64, %now: i64, %rtt: i64, %lim: i1) {
    %sz = layout.size @cc_ack
    %ev = llvm.alloca %sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @cc_ack_begin(%ev, %now) : (!llvm.ptr, i64) -> ()
    layout.store %acked, %ev, @cc_ack::@acked : i64, !llvm.ptr
    layout.store %rtt, %ev, @cc_ack::@srtt : i64, !llvm.ptr
    %li = arith.extui %lim : i1 to i64
    layout.store %li, %ev, @cc_ack::@cwnd_limited : i64, !llvm.ptr
    llvm.call @cc_on_ack(%cc, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }
  func.func private @wmax(%cc: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %v = llvm.call @cc_detail(%cc, %c0) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }
  func.func private @kns(%cc: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %v = llvm.call @cc_detail(%cc, %c1) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }

  func.func private @within(%acc: i64, %step: i64, %got: i64, %lo: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %clean = arith.cmpi eq, %acc, %c0 : i64
    %ge = arith.cmpi sge, %got, %lo : i64
    %le = arith.cmpi sle, %got, %hi : i64
    %ok = arith.andi %ge, %le : i1
    %t = arith.constant true
    %bad = arith.xori %ok, %t : i1
    %report = arith.andi %bad, %clean : i1
    %r = scf.if %report -> (i64) {
      %m = llvm.mlir.addressof @m_step : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @putu64(%step) : (i64) -> ()
      %g = llvm.mlir.addressof @m_got : !llvm.ptr
      llvm.call @puts(%g) : (!llvm.ptr) -> ()
      llvm.call @putu64(%got) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
      scf.yield %step : i64
    } else {
      scf.yield %acc : i64
    }
    return %r : i64
  }

  // %n ACKs of %acked bytes each at time %now (cwnd-limited).
  func.func private @acks(%cc: !llvm.ptr, %n: i64, %acked: i64, %now: i64, %rtt: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    scf.for %i = %c0 to %n step %c1 : i64 {
      func.call @cack(%cc, %acked, %now, %rtt, %true) : (!llvm.ptr, i64, i64, i64, i1) -> ()
    }
    return
  }

  // Rounds of one RTT from %t0 until %tend: each round ACKs cwnd/mss
  // segments one at a time, spread evenly over the RTT.  Returns the end
  // time.
  func.func private @run(%cc: !llvm.ptr, %mss: i64, %t0: i64, %tend: i64, %rtt: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %t = scf.while (%tc = %t0) : (i64) -> i64 {
      %more = arith.cmpi slt, %tc, %tend : i64
      scf.condition(%more) %tc : i64
    } do {
    ^bb0(%tr: i64):
      %cw = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
      %n = arith.divsi %cw, %mss : i64
      %step = arith.divsi %rtt, %n : i64
      scf.for %i = %c0 to %n step %c1 : i64 {
        %d = arith.muli %i, %step : i64
        %now = arith.addi %tr, %d : i64
        func.call @cack(%cc, %mss, %now, %rtt, %true) : (!llvm.ptr, i64, i64, i64, i1) -> ()
      }
      %tn = arith.addi %tr, %rtt : i64
      scf.yield %tn : i64
    }
    return %t : i64
  }

  // mss 1000, slow start from 10 to 100 segments, then a congestion event
  // with the whole window in flight at %now.
  func.func private @at_100(%cc: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c90 = arith.constant 90 : i64
    %mss = arith.constant 1000 : i64
    %rtt = arith.constant 100000000 : i64
    %cw = arith.constant 100000 : i64
    func.call @cinit(%cc, %mss) : (!llvm.ptr, i64) -> ()
    func.call @acks(%cc, %c90, %mss, %c0, %rtt) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    llvm.call @cc_on_congestion(%cc, %now, %cw) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func @test_tcp_cc_icbrt() -> i64 attributes {test.pure} {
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
    %c26 = arith.constant 26 : i64
    %c27 = arith.constant 27 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %c999 = arith.constant 999 : i64
    %c1000 = arith.constant 1000 : i64
    %e9m1 = arith.constant 999999999 : i64
    %e9 = arith.constant 1000000000 : i64
    %max63 = arith.constant 9223372036854775807 : i64
    %p63 = arith.constant -9223372036854775808 : i64
    %max64 = arith.constant -1 : i64
    %r63m = arith.constant 2097151 : i64
    %r63 = arith.constant 2097152 : i64
    %r64 = arith.constant 2642245 : i64
    %v1 = llvm.call @cc_icbrt(%c0) : (i64) -> i64
    %a1 = func.call @within(%c0, %c1, %v1, %c0, %c0) : (i64, i64, i64, i64, i64) -> i64
    %v2 = llvm.call @cc_icbrt(%c1) : (i64) -> i64
    %a2 = func.call @within(%a1, %c2, %v2, %c1, %c1) : (i64, i64, i64, i64, i64) -> i64
    %v3 = llvm.call @cc_icbrt(%c7) : (i64) -> i64
    %a3 = func.call @within(%a2, %c3, %v3, %c1, %c1) : (i64, i64, i64, i64, i64) -> i64
    %v4 = llvm.call @cc_icbrt(%c8) : (i64) -> i64
    %a4 = func.call @within(%a3, %c4, %v4, %c2, %c2) : (i64, i64, i64, i64, i64) -> i64
    %v5 = llvm.call @cc_icbrt(%c26) : (i64) -> i64
    %a5 = func.call @within(%a4, %c5, %v5, %c2, %c2) : (i64, i64, i64, i64, i64) -> i64
    %v6 = llvm.call @cc_icbrt(%c27) : (i64) -> i64
    %a6 = func.call @within(%a5, %c6, %v6, %c3, %c3) : (i64, i64, i64, i64, i64) -> i64
    %v7 = llvm.call @cc_icbrt(%c63) : (i64) -> i64
    %a7 = func.call @within(%a6, %c7, %v7, %c3, %c3) : (i64, i64, i64, i64, i64) -> i64
    %v8 = llvm.call @cc_icbrt(%c64) : (i64) -> i64
    %a8 = func.call @within(%a7, %c8, %v8, %c4, %c4) : (i64, i64, i64, i64, i64) -> i64
    %v9 = llvm.call @cc_icbrt(%e9m1) : (i64) -> i64
    %a9 = func.call @within(%a8, %c9, %v9, %c999, %c999) : (i64, i64, i64, i64, i64) -> i64
    %v10 = llvm.call @cc_icbrt(%e9) : (i64) -> i64
    %a10 = func.call @within(%a9, %c10, %v10, %c1000, %c1000) : (i64, i64, i64, i64, i64) -> i64
    %v11 = llvm.call @cc_icbrt(%max63) : (i64) -> i64
    %a11 = func.call @within(%a10, %c11, %v11, %r63m, %r63m) : (i64, i64, i64, i64, i64) -> i64
    %v12 = llvm.call @cc_icbrt(%p63) : (i64) -> i64
    %a12 = func.call @within(%a11, %c12, %v12, %r63, %r63) : (i64, i64, i64, i64, i64) -> i64
    %v13 = llvm.call @cc_icbrt(%max64) : (i64) -> i64
    %a13 = func.call @within(%a12, %c13, %v13, %r64, %r64) : (i64, i64, i64, i64, i64) -> i64
    return %a13 : i64
  }

  func.func @test_tcp_cc_init() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %m1460 = arith.constant 1460 : i64
    %m536 = arith.constant 536 : i64
    %m9000 = arith.constant 9000 : i64
    %w1460 = arith.constant 14600 : i64
    %w536 = arith.constant 5360 : i64
    %w9000 = arith.constant 18000 : i64
    %inf = arith.constant 4611686018427387904 : i64
    %cc = func.call @new_cc() : () -> !llvm.ptr
    func.call @cinit(%cc, %m1460) : (!llvm.ptr, i64) -> ()
    %v1 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %a1 = func.call @within(%c0, %c1, %v1, %w1460, %w1460) : (i64, i64, i64, i64, i64) -> i64
    %v2 = llvm.call @cc_ssthresh(%cc) : (!llvm.ptr) -> i64
    %a2 = func.call @within(%a1, %c2, %v2, %inf, %inf) : (i64, i64, i64, i64, i64) -> i64
    %v3 = func.call @wmax(%cc) : (!llvm.ptr) -> i64
    %a3 = func.call @within(%a2, %c3, %v3, %c0, %c0) : (i64, i64, i64, i64, i64) -> i64
    func.call @cinit(%cc, %m536) : (!llvm.ptr, i64) -> ()
    %v4 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %a4 = func.call @within(%a3, %c4, %v4, %w536, %w536) : (i64, i64, i64, i64, i64) -> i64
    func.call @cinit(%cc, %m9000) : (!llvm.ptr, i64) -> ()
    %v5 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %a5 = func.call @within(%a4, %c5, %v5, %w9000, %w9000) : (i64, i64, i64, i64, i64) -> i64
    func.call @cinit(%cc, %c0) : (!llvm.ptr, i64) -> ()
    %v6 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %a6 = func.call @within(%a5, %c6, %v6, %c10, %c10) : (i64, i64, i64, i64, i64) -> i64
    func.call @free_cc(%cc) : (!llvm.ptr) -> ()
    return %a6 : i64
  }

  func.func @test_tcp_cc_k() -> i64 attributes {test.pure} {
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
    %c495 = arith.constant 495 : i64
    %now = arith.constant 123456789 : i64
    %w70 = arith.constant 70000 : i64
    %w100 = arith.constant 100000 : i64
    %klo = arith.constant 4216163327 : i64
    %khi = arith.constant 4218163327 : i64
    %mss = arith.constant 1460 : i64
    %abc = arith.constant 2920 : i64
    %rtt = arith.constant 100000000 : i64
    %w1000 = arith.constant 1460000 : i64
    %ss1000 = arith.constant 1022000 : i64
    %k2lo = arith.constant 9084602964 : i64
    %k2hi = arith.constant 9086602964 : i64
    %cc = func.call @new_cc() : () -> !llvm.ptr
    func.call @at_100(%cc, %now) : (!llvm.ptr, i64) -> ()
    %v1 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %a1 = func.call @within(%c0, %c1, %v1, %w70, %w70) : (i64, i64, i64, i64, i64) -> i64
    %v2 = llvm.call @cc_ssthresh(%cc) : (!llvm.ptr) -> i64
    %a2 = func.call @within(%a1, %c2, %v2, %w70, %w70) : (i64, i64, i64, i64, i64) -> i64
    %v3 = func.call @wmax(%cc) : (!llvm.ptr) -> i64
    %a3 = func.call @within(%a2, %c3, %v3, %w100, %w100) : (i64, i64, i64, i64, i64) -> i64
    %v4 = func.call @kns(%cc) : (!llvm.ptr) -> i64
    %a4 = func.call @within(%a3, %c4, %v4, %klo, %khi) : (i64, i64, i64, i64, i64) -> i64
    %v5 = llvm.call @cc_recovery_start_ns(%cc) : (!llvm.ptr) -> i64
    %a5 = func.call @within(%a4, %c5, %v5, %now, %now) : (i64, i64, i64, i64, i64) -> i64
    // 1000 segments of 1460: slow start by stretch ACKs of 2 mss.
    func.call @cinit(%cc, %mss) : (!llvm.ptr, i64) -> ()
    func.call @acks(%cc, %c495, %abc, %c0, %rtt) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %v6 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %a6 = func.call @within(%a5, %c6, %v6, %w1000, %w1000) : (i64, i64, i64, i64, i64) -> i64
    llvm.call @cc_on_congestion(%cc, %c0, %w1000) : (!llvm.ptr, i64, i64) -> ()
    %v7 = llvm.call @cc_ssthresh(%cc) : (!llvm.ptr) -> i64
    %a7 = func.call @within(%a6, %c7, %v7, %ss1000, %ss1000) : (i64, i64, i64, i64, i64) -> i64
    %v8 = func.call @wmax(%cc) : (!llvm.ptr) -> i64
    %a8 = func.call @within(%a7, %c8, %v8, %w1000, %w1000) : (i64, i64, i64, i64, i64) -> i64
    %v9 = func.call @kns(%cc) : (!llvm.ptr) -> i64
    %a9 = func.call @within(%a8, %c9, %v9, %k2lo, %k2hi) : (i64, i64, i64, i64, i64) -> i64
    func.call @free_cc(%cc) : (!llvm.ptr) -> ()
    return %a9 : i64
  }

  func.func @test_tcp_cc_slowstart() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %false = arith.constant false
    %mss = arith.constant 1000 : i64
    %rtt = arith.constant 100000000 : i64
    %w20 = arith.constant 20000 : i64
    %w40 = arith.constant 40000 : i64
    %w42 = arith.constant 42000 : i64
    %stretch = arith.constant 5000 : i64
    %inf = arith.constant 4611686018427387904 : i64
    %cc = func.call @new_cc() : () -> !llvm.ptr
    func.call @cinit(%cc, %mss) : (!llvm.ptr, i64) -> ()
    func.call @acks(%cc, %c10, %mss, %c0, %rtt) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %v1 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %a1 = func.call @within(%c0, %c1, %v1, %w20, %w20) : (i64, i64, i64, i64, i64) -> i64
    func.call @acks(%cc, %c20, %mss, %rtt, %rtt) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %v2 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %a2 = func.call @within(%a1, %c2, %v2, %w40, %w40) : (i64, i64, i64, i64, i64) -> i64
    func.call @acks(%cc, %c1, %stretch, %rtt, %rtt) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %v3 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %a3 = func.call @within(%a2, %c3, %v3, %w42, %w42) : (i64, i64, i64, i64, i64) -> i64
    func.call @cack(%cc, %mss, %rtt, %rtt, %false) : (!llvm.ptr, i64, i64, i64, i1) -> ()
    func.call @acks(%cc, %c1, %c0, %rtt, %rtt) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %v4 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %a4 = func.call @within(%a3, %c4, %v4, %w42, %w42) : (i64, i64, i64, i64, i64) -> i64
    %v5 = llvm.call @cc_ssthresh(%cc) : (!llvm.ptr) -> i64
    %a5 = func.call @within(%a4, %c5, %v5, %inf, %inf) : (i64, i64, i64, i64, i64) -> i64
    func.call @free_cc(%cc) : (!llvm.ptr) -> ()
    return %a5 : i64
  }

  func.func @test_tcp_cc_avoid() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %mss = arith.constant 1000 : i64
    %rtt = arith.constant 100000000 : i64
    %t2 = arith.constant 2000000000 : i64
    %tk = arith.constant 4200000000 : i64
    %t6 = arith.constant 6000000000 : i64
    %lo2 = arith.constant 93000 : i64
    %hi2 = arith.constant 97000 : i64
    %lok = arith.constant 97000 : i64
    %hik = arith.constant 103000 : i64
    %lo6 = arith.constant 100001 : i64
    %hi6 = arith.constant 106000 : i64
    %cc = func.call @new_cc() : () -> !llvm.ptr
    func.call @at_100(%cc, %c0) : (!llvm.ptr, i64) -> ()
    %e1 = func.call @run(%cc, %mss, %c0, %t2, %rtt) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %v1 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %a1 = func.call @within(%c0, %c1, %v1, %lo2, %hi2) : (i64, i64, i64, i64, i64) -> i64
    %e2 = func.call @run(%cc, %mss, %e1, %tk, %rtt) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %v2 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %a2 = func.call @within(%a1, %c2, %v2, %lok, %hik) : (i64, i64, i64, i64, i64) -> i64
    %e3 = func.call @run(%cc, %mss, %e2, %t6, %rtt) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %v3 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %a3 = func.call @within(%a2, %c3, %v3, %lo6, %hi6) : (i64, i64, i64, i64, i64) -> i64
    func.call @free_cc(%cc) : (!llvm.ptr) -> ()
    return %a3 : i64
  }

  func.func @test_tcp_cc_reno() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %mss = arith.constant 1000 : i64
    %rtt = arith.constant 1000000 : i64
    %w20 = arith.constant 20000 : i64
    %w14 = arith.constant 14000 : i64
    %t50 = arith.constant 50000000 : i64
    %lo = arith.constant 50000 : i64
    %hi = arith.constant 64000 : i64
    %cc = func.call @new_cc() : () -> !llvm.ptr
    func.call @cinit(%cc, %mss) : (!llvm.ptr, i64) -> ()
    func.call @acks(%cc, %c10, %mss, %c0, %rtt) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    llvm.call @cc_on_congestion(%cc, %c0, %w20) : (!llvm.ptr, i64, i64) -> ()
    %v1 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %a1 = func.call @within(%c0, %c1, %v1, %w14, %w14) : (i64, i64, i64, i64, i64) -> i64
    %e = func.call @run(%cc, %mss, %c0, %t50, %rtt) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %v2 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %a2 = func.call @within(%a1, %c2, %v2, %lo, %hi) : (i64, i64, i64, i64, i64) -> i64
    %a3 = func.call @within(%a2, %c3, %e, %t50, %t50) : (i64, i64, i64, i64, i64) -> i64
    func.call @free_cc(%cc) : (!llvm.ptr) -> ()
    return %a3 : i64
  }

  func.func @test_tcp_cc_fastconv() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %w70 = arith.constant 70000 : i64
    %w595 = arith.constant 59500 : i64
    %w49 = arith.constant 49000 : i64
    %w2 = arith.constant 2000 : i64
    %mss = arith.constant 1000 : i64
    %klo = arith.constant 2970960976 : i64
    %khi = arith.constant 2972960976 : i64
    %cc = func.call @new_cc() : () -> !llvm.ptr
    func.call @at_100(%cc, %c0) : (!llvm.ptr, i64) -> ()
    llvm.call @cc_on_congestion(%cc, %c0, %w70) : (!llvm.ptr, i64, i64) -> ()
    %v1 = func.call @wmax(%cc) : (!llvm.ptr) -> i64
    %a1 = func.call @within(%c0, %c1, %v1, %w595, %w595) : (i64, i64, i64, i64, i64) -> i64
    %v2 = llvm.call @cc_ssthresh(%cc) : (!llvm.ptr) -> i64
    %a2 = func.call @within(%a1, %c2, %v2, %w49, %w49) : (i64, i64, i64, i64, i64) -> i64
    %v3 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %a3 = func.call @within(%a2, %c3, %v3, %w49, %w49) : (i64, i64, i64, i64, i64) -> i64
    %v4 = func.call @kns(%cc) : (!llvm.ptr) -> i64
    %a4 = func.call @within(%a3, %c4, %v4, %klo, %khi) : (i64, i64, i64, i64, i64) -> i64
    // Little in flight: ssthresh and cwnd stop at 2 mss.
    llvm.call @cc_on_congestion(%cc, %c0, %mss) : (!llvm.ptr, i64, i64) -> ()
    %v5 = llvm.call @cc_ssthresh(%cc) : (!llvm.ptr) -> i64
    %a5 = func.call @within(%a4, %c5, %v5, %w2, %w2) : (i64, i64, i64, i64, i64) -> i64
    %v6 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %a6 = func.call @within(%a5, %c6, %v6, %w2, %w2) : (i64, i64, i64, i64, i64) -> i64
    func.call @free_cc(%cc) : (!llvm.ptr) -> ()
    return %a6 : i64
  }

  func.func @test_tcp_cc_rto() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c69 = arith.constant 69 : i64
    %mss = arith.constant 1000 : i64
    %rtt = arith.constant 100000000 : i64
    %t7 = arith.constant 7000000000 : i64
    %w70 = arith.constant 70000 : i64
    %w701 = arith.constant 70100 : i64
    %w100 = arith.constant 100000 : i64
    %klo = arith.constant 4216163327 : i64
    %khi = arith.constant 4218163327 : i64
    %cc = func.call @new_cc() : () -> !llvm.ptr
    // Slow start to 100 segments, then the timeout with all of it in flight.
    func.call @cinit(%cc, %mss) : (!llvm.ptr, i64) -> ()
    %c90 = arith.constant 90 : i64
    func.call @acks(%cc, %c90, %mss, %c0, %rtt) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    llvm.call @cc_on_rto(%cc, %w100) : (!llvm.ptr, i64) -> ()
    %v1 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %a1 = func.call @within(%c0, %c1, %v1, %mss, %mss) : (i64, i64, i64, i64, i64) -> i64
    %v2 = llvm.call @cc_ssthresh(%cc) : (!llvm.ptr) -> i64
    %a2 = func.call @within(%a1, %c2, %v2, %w70, %w70) : (i64, i64, i64, i64, i64) -> i64
    %v3 = func.call @wmax(%cc) : (!llvm.ptr) -> i64
    %a3 = func.call @within(%a2, %c3, %v3, %w100, %w100) : (i64, i64, i64, i64, i64) -> i64
    func.call @acks(%cc, %c69, %mss, %c0, %rtt) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %v4 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %a4 = func.call @within(%a3, %c4, %v4, %w70, %w70) : (i64, i64, i64, i64, i64) -> i64
    func.call @acks(%cc, %c1, %mss, %t7, %rtt) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %v5 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %a5 = func.call @within(%a4, %c5, %v5, %w70, %w701) : (i64, i64, i64, i64, i64) -> i64
    %v6 = func.call @kns(%cc) : (!llvm.ptr) -> i64
    %a6 = func.call @within(%a5, %c6, %v6, %klo, %khi) : (i64, i64, i64, i64, i64) -> i64
    llvm.call @cc_on_rto(%cc, %w100) : (!llvm.ptr, i64) -> ()
    %v7 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %a7 = func.call @within(%a6, %c7, %v7, %mss, %mss) : (i64, i64, i64, i64, i64) -> i64
    %v8 = llvm.call @cc_ssthresh(%cc) : (!llvm.ptr) -> i64
    %a8 = func.call @within(%a7, %c8, %v8, %w70, %w70) : (i64, i64, i64, i64, i64) -> i64
    func.call @free_cc(%cc) : (!llvm.ptr) -> ()
    return %a8 : i64
  }

  func.func @test_tcp_cc_rtt() -> i64 attributes {test.pure} {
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
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %c20 = arith.constant 20 : i64
    %c21 = arith.constant 21 : i64
    %s1 = arith.constant 1000000000 : i64
    %ms10 = arith.constant 10000000 : i64
    %ms50 = arith.constant 50000000 : i64
    %ms100 = arith.constant 100000000 : i64
    %ms200 = arith.constant 200000000 : i64
    %ms300 = arith.constant 300000000 : i64
    %v625 = arith.constant 62500000 : i64
    %s1125 = arith.constant 112500000 : i64
    %r3625 = arith.constant 362500000 : i64
    %s3 = arith.constant 104687500 : i64
    %r3 = arith.constant 354687500 : i64
    %r3b = arith.constant 709375000 : i64
    %s60 = arith.constant 60000000000 : i64
    %s30 = arith.constant 30000000000 : i64
    %v4 = arith.constant 48046875 : i64
    %s4 = arith.constant 104101562 : i64
    %r4 = arith.constant 296289062 : i64
    %rsz = layout.size @tcp_rtt
    %r = llvm.call @alloc_zeroed(%rsz) : (i64) -> !llvm.ptr
    llvm.call @rtt_init(%r) : (!llvm.ptr) -> ()
    %g1 = llvm.call @rtt_rto_ns(%r) : (!llvm.ptr) -> i64
    %a1 = func.call @within(%c0, %c1, %g1, %s1, %s1) : (i64, i64, i64, i64, i64) -> i64
    %h0 = llvm.call @rtt_has_sample(%r) : (!llvm.ptr) -> i1
    %h0i = arith.extui %h0 : i1 to i64
    %a2 = func.call @within(%a1, %c2, %h0i, %c0, %c0) : (i64, i64, i64, i64, i64) -> i64
    // First sample 100 ms.
    llvm.call @rtt_sample(%r, %ms100) : (!llvm.ptr, i64) -> ()
    %g3 = llvm.call @rtt_srtt_ns(%r) : (!llvm.ptr) -> i64
    %a3 = func.call @within(%a2, %c3, %g3, %ms100, %ms100) : (i64, i64, i64, i64, i64) -> i64
    %g4 = llvm.call @rtt_rttvar_ns(%r) : (!llvm.ptr) -> i64
    %a4 = func.call @within(%a3, %c4, %g4, %ms50, %ms50) : (i64, i64, i64, i64, i64) -> i64
    %g5 = llvm.call @rtt_rto_ns(%r) : (!llvm.ptr) -> i64
    %a5 = func.call @within(%a4, %c5, %g5, %ms300, %ms300) : (i64, i64, i64, i64, i64) -> i64
    %h1 = llvm.call @rtt_has_sample(%r) : (!llvm.ptr) -> i1
    %h1i = arith.extui %h1 : i1 to i64
    %a6 = func.call @within(%a5, %c6, %h1i, %c1, %c1) : (i64, i64, i64, i64, i64) -> i64
    // Second sample 200 ms: RTTVAR 62.5, SRTT 112.5, RTO 362.5 ms.
    llvm.call @rtt_sample(%r, %ms200) : (!llvm.ptr, i64) -> ()
    %g7 = llvm.call @rtt_rttvar_ns(%r) : (!llvm.ptr) -> i64
    %a7 = func.call @within(%a6, %c7, %g7, %v625, %v625) : (i64, i64, i64, i64, i64) -> i64
    %g8 = llvm.call @rtt_srtt_ns(%r) : (!llvm.ptr) -> i64
    %a8 = func.call @within(%a7, %c8, %g8, %s1125, %s1125) : (i64, i64, i64, i64, i64) -> i64
    %g9 = llvm.call @rtt_rto_ns(%r) : (!llvm.ptr) -> i64
    %a9 = func.call @within(%a8, %c9, %g9, %r3625, %r3625) : (i64, i64, i64, i64, i64) -> i64
    %g10 = llvm.call @rtt_latest_ns(%r) : (!llvm.ptr) -> i64
    %a10 = func.call @within(%a9, %c10, %g10, %ms200, %ms200) : (i64, i64, i64, i64, i64) -> i64
    // Third sample 50 ms: SRTT 104.6875, RTO 354.6875 ms, min 50 ms.
    llvm.call @rtt_sample(%r, %ms50) : (!llvm.ptr, i64) -> ()
    %g11 = llvm.call @rtt_srtt_ns(%r) : (!llvm.ptr) -> i64
    %a11 = func.call @within(%a10, %c11, %g11, %s3, %s3) : (i64, i64, i64, i64, i64) -> i64
    %g12 = llvm.call @rtt_rto_ns(%r) : (!llvm.ptr) -> i64
    %a12 = func.call @within(%a11, %c12, %g12, %r3, %r3) : (i64, i64, i64, i64, i64) -> i64
    %g13 = llvm.call @rtt_min_ns(%r) : (!llvm.ptr) -> i64
    %a13 = func.call @within(%a12, %c13, %g13, %ms50, %ms50) : (i64, i64, i64, i64, i64) -> i64
    // Backoff doubles; the eighth reaches the 60 s cap, the ninth stays.
    llvm.call @rtt_backoff(%r) : (!llvm.ptr) -> ()
    %g14 = llvm.call @rtt_rto_ns(%r) : (!llvm.ptr) -> i64
    %a14 = func.call @within(%a13, %c14, %g14, %r3b, %r3b) : (i64, i64, i64, i64, i64) -> i64
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      llvm.call @rtt_backoff(%r) : (!llvm.ptr) -> ()
    }
    %g15 = llvm.call @rtt_rto_ns(%r) : (!llvm.ptr) -> i64
    %a15 = func.call @within(%a14, %c15, %g15, %s60, %s60) : (i64, i64, i64, i64, i64) -> i64
    // A sample drops the backoff.
    llvm.call @rtt_sample(%r, %ms100) : (!llvm.ptr, i64) -> ()
    %g16 = llvm.call @rtt_rttvar_ns(%r) : (!llvm.ptr) -> i64
    %a16 = func.call @within(%a15, %c16, %g16, %v4, %v4) : (i64, i64, i64, i64, i64) -> i64
    %g17 = llvm.call @rtt_srtt_ns(%r) : (!llvm.ptr) -> i64
    %a17 = func.call @within(%a16, %c17, %g17, %s4, %s4) : (i64, i64, i64, i64, i64) -> i64
    %g18 = llvm.call @rtt_rto_ns(%r) : (!llvm.ptr) -> i64
    %a18 = func.call @within(%a17, %c18, %g18, %r4, %r4) : (i64, i64, i64, i64, i64) -> i64
    // 200 ms floor (10 ms path: 30 ms computed), 0 ms sample (G = 1 ms).
    llvm.call @rtt_init(%r) : (!llvm.ptr) -> ()
    llvm.call @rtt_sample(%r, %ms10) : (!llvm.ptr, i64) -> ()
    %g19 = llvm.call @rtt_rto_ns(%r) : (!llvm.ptr) -> i64
    %a19 = func.call @within(%a18, %c19, %g19, %ms200, %ms200) : (i64, i64, i64, i64, i64) -> i64
    llvm.call @rtt_init(%r) : (!llvm.ptr) -> ()
    llvm.call @rtt_sample(%r, %c0) : (!llvm.ptr, i64) -> ()
    %g20 = llvm.call @rtt_rto_ns(%r) : (!llvm.ptr) -> i64
    %a20 = func.call @within(%a19, %c20, %g20, %ms200, %ms200) : (i64, i64, i64, i64, i64) -> i64
    // 60 s ceiling: 30 s sample -> 90 s computed.
    llvm.call @rtt_init(%r) : (!llvm.ptr) -> ()
    llvm.call @rtt_sample(%r, %s30) : (!llvm.ptr, i64) -> ()
    %g21 = llvm.call @rtt_rto_ns(%r) : (!llvm.ptr) -> i64
    %a21 = func.call @within(%a20, %c21, %g21, %s60, %s60) : (i64, i64, i64, i64, i64) -> i64
    llvm.call @free(%r) : (!llvm.ptr) -> ()
    return %a21 : i64
  }

  func.func @test_tcp_cc_undo() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c90 = arith.constant 90 : i64
    %mss = arith.constant 1000 : i64
    %rtt = arith.constant 100000000 : i64
    %sec = arith.constant 1000000000 : i64
    %inf = arith.constant 4611686018427387904 : i64
    %w59 = arith.constant 59500 : i64
    %w70 = arith.constant 70000 : i64
    %w80 = arith.constant 80000 : i64
    %w100 = arith.constant 100000 : i64
    %w120 = arith.constant 120000 : i64
    %w121 = arith.constant 121000 : i64
    %klo = arith.constant 3683031498 : i64
    %khi = arith.constant 3685031498 : i64
    %cc = func.call @new_cc() : () -> !llvm.ptr
    func.call @cinit(%cc, %mss) : (!llvm.ptr, i64) -> ()
    func.call @acks(%cc, %c90, %mss, %c0, %rtt) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    // The first reduction, undone: still slow start, no W_max.
    llvm.call @cc_save(%cc) : (!llvm.ptr) -> ()
    llvm.call @cc_on_congestion(%cc, %c0, %w100) : (!llvm.ptr, i64, i64) -> ()
    %v1 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %a1 = func.call @within(%c0, %c1, %v1, %w70, %w70) : (i64, i64, i64, i64, i64) -> i64
    llvm.call @cc_undo(%cc, %w120, %inf) : (!llvm.ptr, i64, i64) -> ()
    %v2 = llvm.call @cc_ssthresh(%cc) : (!llvm.ptr) -> i64
    %a2 = func.call @within(%a1, %c2, %v2, %inf, %inf) : (i64, i64, i64, i64, i64) -> i64
    %v3 = func.call @wmax(%cc) : (!llvm.ptr) -> i64
    %a3 = func.call @within(%a2, %c3, %v3, %c0, %c0) : (i64, i64, i64, i64, i64) -> i64
    func.call @acks(%cc, %c1, %mss, %c0, %rtt) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %v4 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %a4 = func.call @within(%a3, %c4, %v4, %w121, %w121) : (i64, i64, i64, i64, i64) -> i64
    // From the state after the first reduction (W_max 100000), a
    // fast-convergence reduction (W_max -> 59500) is undone.
    func.call @at_100(%cc, %c0) : (!llvm.ptr, i64) -> ()
    llvm.call @cc_save(%cc) : (!llvm.ptr) -> ()
    llvm.call @cc_on_congestion(%cc, %c0, %w70) : (!llvm.ptr, i64, i64) -> ()
    %v5 = func.call @wmax(%cc) : (!llvm.ptr) -> i64
    %a5 = func.call @within(%a4, %c5, %v5, %w59, %w59) : (i64, i64, i64, i64, i64) -> i64
    llvm.call @cc_undo(%cc, %w80, %w70) : (!llvm.ptr, i64, i64) -> ()
    %v6 = func.call @wmax(%cc) : (!llvm.ptr) -> i64
    %a6 = func.call @within(%a5, %c6, %v6, %w100, %w100) : (i64, i64, i64, i64, i64) -> i64
    func.call @acks(%cc, %c1, %mss, %sec, %rtt) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %v7 = func.call @kns(%cc) : (!llvm.ptr) -> i64
    %a7 = func.call @within(%a6, %c7, %v7, %klo, %khi) : (i64, i64, i64, i64, i64) -> i64
    %v8 = llvm.call @cc_ssthresh(%cc) : (!llvm.ptr) -> i64
    %a8 = func.call @within(%a7, %c8, %v8, %w70, %w70) : (i64, i64, i64, i64, i64) -> i64
    func.call @free_cc(%cc) : (!llvm.ptr) -> ()
    return %a8 : i64
  }

  func.func @test_tcp_cc_eifel() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %ms10 = arith.constant 10000000 : i64
    %ms30 = arith.constant 30000000 : i64
    %ms40 = arith.constant 40000000 : i64
    %ms50 = arith.constant 50000000 : i64
    %ms80 = arith.constant 80000000 : i64
    %ms100 = arith.constant 100000000 : i64
    %ms150 = arith.constant 150000000 : i64
    %ms200 = arith.constant 200000000 : i64
    %ms300 = arith.constant 300000000 : i64
    %ms900 = arith.constant 900000000 : i64
    %rsz = layout.size @tcp_rtt
    %r = llvm.call @alloc_zeroed(%rsz) : (i64) -> !llvm.ptr
    llvm.call @rtt_init(%r) : (!llvm.ptr) -> ()
    llvm.call @rtt_sample(%r, %ms100) : (!llvm.ptr, i64) -> ()
    // SRTT_prev 80 ms, RTTVAR_prev 30 ms, sample 40 ms: RTO 80 + 120 ms
    // = 200 ms (also the floor).
    llvm.call @rtt_eifel(%r, %ms80, %ms30, %ms40) : (!llvm.ptr, i64, i64, i64) -> ()
    %v1 = llvm.call @rtt_srtt_ns(%r) : (!llvm.ptr) -> i64
    %a1 = func.call @within(%c0, %c1, %v1, %ms80, %ms80) : (i64, i64, i64, i64, i64) -> i64
    %v2 = llvm.call @rtt_rttvar_ns(%r) : (!llvm.ptr) -> i64
    %a2 = func.call @within(%a1, %c2, %v2, %ms30, %ms30) : (i64, i64, i64, i64, i64) -> i64
    %v3 = llvm.call @rtt_rto_ns(%r) : (!llvm.ptr) -> i64
    %a3 = func.call @within(%a2, %c3, %v3, %ms200, %ms200) : (i64, i64, i64, i64, i64) -> i64
    // Sample 300 ms above both: SRTT 300, RTTVAR 150, RTO 900 ms.
    llvm.call @rtt_eifel(%r, %ms50, %ms10, %ms300) : (!llvm.ptr, i64, i64, i64) -> ()
    %v4 = llvm.call @rtt_srtt_ns(%r) : (!llvm.ptr) -> i64
    %a4 = func.call @within(%a3, %c4, %v4, %ms300, %ms300) : (i64, i64, i64, i64, i64) -> i64
    %v5 = llvm.call @rtt_rttvar_ns(%r) : (!llvm.ptr) -> i64
    %a5 = func.call @within(%a4, %c5, %v5, %ms150, %ms150) : (i64, i64, i64, i64, i64) -> i64
    %v6 = llvm.call @rtt_rto_ns(%r) : (!llvm.ptr) -> i64
    %a6 = func.call @within(%a5, %c6, %v6, %ms900, %ms900) : (i64, i64, i64, i64, i64) -> i64
    %v7 = llvm.call @rtt_min_ns(%r) : (!llvm.ptr) -> i64
    %a7 = func.call @within(%a6, %c7, %v7, %ms40, %ms40) : (i64, i64, i64, i64, i64) -> i64
    llvm.call @free(%r) : (!llvm.ptr) -> ()
    return %a7 : i64
  }
}
