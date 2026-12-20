// The congestion-control interface of net/cc.mlir and its controllers.
//
// test_cc_registry   names and ids (cubic, newreno, bbr, vegas, ledbat;
//                    unknown names -EINVAL), the default and cc_set (cwnd
//                    and ssthresh kept, out-of-range ids refused), every
//                    controller's private state within CC_PRIV_BYTES.
// test_cc_rate       delivery-rate sampling (draft-cheng-iccrg-delivery-
//                    rate-estimation): four 1000-byte packets sent 1 ms
//                    apart, acknowledged 10 ms later one per ms: samples
//                    1000 B / 10 ms, then 2000 B / 11 ms (ack_elapsed
//                    wins); a sample shorter than min_rtt gives no rate;
//                    the application-limited mark reaches the next
//                    snapshot and clears once delivered passes it; the
//                    snapshot's bytes in flight and the lost count.
// test_cc_reno       NewReno (RFC 5681 / 6582): slow start by acked bytes
//                    with ABC L = 2 mss, congestion avoidance one mss per
//                    cwnd of acknowledged bytes, halving to max(flight / 2,
//                    2 mss), RTO to 1 mss, QUIC persistent congestion to 2
//                    mss, no growth while the window is held.
// test_cc_bbr        BBR on a simulated 12.5 MB/s, 20 ms path with a deep
//                    FIFO (net/cc's sampler, BBR's pacing and cwnd): after
//                    4 s max_bw is within 10% of the bottleneck, the flow
//                    is in ProbeBW, delivered at least 85% of the capacity
//                    in the last 2 s and kept the queuing delay under one
//                    RTT (CUBIC fills the unbounded buffer instead).
// test_cc_bbr_rto    an RTO leaves cwnd at one packet; the first ACK after
//                    recovery restores the saved window.
// test_cc_vegas      Vegas on the same path: cwnd settles between BaseRTT
//                    x bandwidth and that plus 4 segments, the queuing
//                    delay stays under 4 packets' transmission time.
// test_cc_ledbat     LEDBAT++ on the same path: the base delay is the
//                    20 ms propagation delay and the queuing delay of the
//                    last 2 s stays below 1.25 x the 60 ms target while
//                    delivering at least 60% of the capacity.
module {
  llvm.func @cc_muldiv(i64, i64, i64) -> i64
  llvm.func @cc_init(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64)
  llvm.func @cc_set(!llvm.ptr, i64, i64) -> i64
  llvm.func @cc_id(!llvm.ptr) -> i64
  llvm.func @cc_default() -> i64
  llvm.func @cc_set_default(i64) -> i64
  llvm.func @cc_by_name(!llvm.ptr, i64) -> i64
  llvm.func @cc_name(i64) -> !llvm.ptr
  llvm.func @cc_ack_begin(!llvm.ptr, i64)
  llvm.func @cc_on_ack(!llvm.ptr, !llvm.ptr)
  llvm.func @cc_on_congestion(!llvm.ptr, i64, i64)
  llvm.func @cc_on_rto(!llvm.ptr, i64)
  llvm.func @cc_on_persistent(!llvm.ptr, i64)
  llvm.func @cc_on_lost(!llvm.ptr, !llvm.ptr, i64, i1)
  llvm.func @cc_cwnd(!llvm.ptr) -> i64
  llvm.func @cc_ssthresh(!llvm.ptr) -> i64
  llvm.func @cc_pacing_rate(!llvm.ptr) -> i64
  llvm.func @cc_detail(!llvm.ptr, i64) -> i64
  llvm.func @cc_rate_sent(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
  llvm.func @cc_rate_delivered(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i1)
  llvm.func @cc_rate_app_limited(!llvm.ptr, i64)
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global internal constant @s_bbr("bbr")
  llvm.mlir.global internal constant @s_ledbat("ledbat")
  llvm.mlir.global internal constant @s_bad("bbrx")

  //===-- helpers --------------------------------------------------------===//

  // A controller record `id` (mss 1000, TCP with SACK) and its private
  // block.
  func.func private @new_cc(%id: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %mss = arith.constant 1000 : i64
    %sz = layout.size @cc
    %cc = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %pb = layout.constant @CC_PRIV_BYTES
    %p = llvm.call @alloc_zeroed(%pb) : (i64) -> !llvm.ptr
    %t = layout.constant @CC_TCP
    %s = layout.constant @CC_SACK
    %fl = arith.ori %t, %s : i64
    llvm.call @cc_init(%cc, %p, %id, %mss, %fl, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    return %cc : !llvm.ptr
  }
  func.func private @free_cc(%cc: !llvm.ptr) {
    %p = layout.load %cc, @cc::@priv : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%p) : (!llvm.ptr) -> ()
    llvm.call @free(%cc) : (!llvm.ptr) -> ()
    return
  }
  // One ACK of `acked` bytes (cwnd-limited) without a rate sample.
  func.func private @ack(%cc: !llvm.ptr, %acked: i64, %now: i64, %hold: i64, %rec: i64) {
    %c1 = arith.constant 1 : i64
    %ms = arith.constant 10000000 : i64
    %sz = layout.size @cc_ack
    %ev = llvm.alloca %sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @cc_ack_begin(%ev, %now) : (!llvm.ptr, i64) -> ()
    layout.store %acked, %ev, @cc_ack::@acked : i64, !llvm.ptr
    layout.store %ms, %ev, @cc_ack::@srtt : i64, !llvm.ptr
    layout.store %c1, %ev, @cc_ack::@cwnd_limited : i64, !llvm.ptr
    layout.store %hold, %ev, @cc_ack::@hold : i64, !llvm.ptr
    layout.store %rec, %ev, @cc_ack::@in_recovery : i64, !llvm.ptr
    llvm.call @cc_on_ack(%cc, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // Ring record of the path simulation (64 bytes): 0 send time, 8 ACK
  // time, 16 snapshot (@cc_snap), 48 application-limited.
  func.func private @slot(%ring: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %c64 = arith.constant 64 : i64
    %m = arith.constant 8191 : i64
    %j = arith.andi %i, %m : i64
    %o = arith.muli %j, %c64 : i64
    %p = llvm.getelementptr %ring[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Event-driven path: an always-backlogged sender of 1000-byte packets
  // limited by cwnd and the controller's pacing rate (none: as cwnd
  // allows), a FIFO bottleneck of `bps` bytes/s with an unbounded buffer
  // and a fixed two-way propagation delay `prop`; every packet is
  // acknowledged one at a time.  Runs until `tend` ns.  out[6]: 0 bytes
  // delivered, 1 bytes delivered at tend / 2, 2 / 3 largest / smallest RTT
  // seen after tend / 2, 4 packets sent, 5 the sum of RTTs after tend / 2
  // divided by their count.
  func.func private @sim(%cc: !llvm.ptr, %bps: i64, %prop: i64, %tend: i64, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c48 = arith.constant 48 : i64
    %nring = arith.constant 8192 : i64
    %ringb = arith.constant 524288 : i64
    %mss = arith.constant 1000 : i64
    %e9 = arith.constant 1000000000 : i64
    %inf = arith.constant 9223372036854775807 : i64
    %true = arith.constant true
    %ring = llvm.call @alloc_zeroed(%ringb) : (i64) -> !llvm.ptr
    %evsz = layout.size @cc_ack
    %ev = llvm.alloca %evsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // Transmission time of one packet at the bottleneck.
    %mse9 = arith.muli %mss, %e9 : i64
    %tx = arith.divui %mse9, %bps : i64
    %half = arith.shrui %tend, %c1 : i64
    %t0 = arith.constant 1000000000 : i64
    %stop = arith.addi %t0, %tend : i64
    %mid = arith.addi %t0, %half : i64
    // (now, head, tail, inflight, pace_next, last_departure, srtt,
    //  delivered at mid, max rtt, min rtt, rtt sum, rtt count)
    %st:12 = scf.while (%now = %t0, %h = %c0, %tl = %c0, %fl = %c0, %pn = %t0, %ld = %t0, %srtt = %c0, %dmid = %c0, %rmax = %c0, %rmin = %inf, %rsum = %c0, %rcnt = %c0) : (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) {
      %go = arith.cmpi slt, %now, %stop : i64
      scf.condition(%go) %now, %h, %tl, %fl, %pn, %ld, %srtt, %dmid, %rmax, %rmin, %rsum, %rcnt : i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64
    } do {
    ^bb0(%now: i64, %h: i64, %tl: i64, %fl: i64, %pn: i64, %ld: i64, %srtt: i64, %dmid: i64, %rmax: i64, %rmin: i64, %rsum: i64, %rcnt: i64):
      %cwnd = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
      %fl1 = arith.addi %fl, %mss : i64
      %roomw = arith.cmpi sle, %fl1, %cwnd : i64
      %used = arith.subi %tl, %h : i64
      %roomr = arith.cmpi slt, %used, %nring : i64
      %can = arith.andi %roomw, %roomr : i1
      %ts0 = arith.maxsi %now, %pn : i64
      %tsend = arith.select %can, %ts0, %inf : i64
      %any = arith.cmpi slt, %h, %tl : i64
      %hp = func.call @slot(%ring, %h) : (!llvm.ptr, i64) -> !llvm.ptr
      %hap = llvm.getelementptr %hp[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %hack = llvm.load %hap : !llvm.ptr -> i64
      %tack = arith.select %any, %hack, %inf : i64
      %isack = arith.cmpi sle, %tack, %tsend : i64
      %res:12 = scf.if %isack -> (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) {
        %sent = llvm.load %hp : !llvm.ptr -> i64
        %snap = llvm.getelementptr %hp[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ap = llvm.getelementptr %hp[%c48] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %av = llvm.load %ap : !llvm.ptr -> i64
        %app = arith.cmpi ne, %av, %c0 : i64
        llvm.call @cc_ack_begin(%ev, %tack) : (!llvm.ptr, i64) -> ()
        llvm.call @cc_rate_delivered(%cc, %ev, %snap, %sent, %h, %mss, %app) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i1) -> ()
        %rtt = arith.subi %tack, %sent : i64
        %first = arith.cmpi eq, %srtt, %c0 : i64
        %s7 = arith.muli %srtt, %c7 : i64
        %s8 = arith.addi %s7, %rtt : i64
        %sn = arith.shrui %s8, %c3 : i64
        %srtt2 = arith.select %first, %rtt, %sn : i64
        %fl2 = arith.subi %fl, %mss : i64
        layout.store %mss, %ev, @cc_ack::@acked : i64, !llvm.ptr
        layout.store %rtt, %ev, @cc_ack::@rtt : i64, !llvm.ptr
        layout.store %srtt2, %ev, @cc_ack::@srtt : i64, !llvm.ptr
        layout.store %prop, %ev, @cc_ack::@min_rtt : i64, !llvm.ptr
        layout.store %fl2, %ev, @cc_ack::@inflight : i64, !llvm.ptr
        layout.store %c1, %ev, @cc_ack::@cwnd_limited : i64, !llvm.ptr
        llvm.call @cc_on_ack(%cc, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
        %h2 = arith.addi %h, %c1 : i64
        %late = arith.cmpi sge, %tack, %mid : i64
        %wasearly = arith.cmpi eq, %dmid, %c0 : i64
        %mark = arith.andi %late, %wasearly : i1
        %del = layout.load %cc, @cc::@delivered : !llvm.ptr -> i64
        %dmid2 = arith.select %mark, %del, %dmid : i64
        %rmx = arith.maxsi %rmax, %rtt : i64
        %rmn = arith.minsi %rmin, %rtt : i64
        %rmax2 = arith.select %late, %rmx, %rmax : i64
        %rmin2 = arith.select %late, %rmn, %rmin : i64
        %rs = arith.addi %rsum, %rtt : i64
        %rc = arith.addi %rcnt, %c1 : i64
        %rsum2 = arith.select %late, %rs, %rsum : i64
        %rcnt2 = arith.select %late, %rc, %rcnt : i64
        scf.yield %tack, %h2, %tl, %fl2, %pn, %ld, %srtt2, %dmid2, %rmax2, %rmin2, %rsum2, %rcnt2 : i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64
      } else {
        %p = func.call @slot(%ring, %tl) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.store %tsend, %p : i64, !llvm.ptr
        %snap = llvm.getelementptr %p[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %app = llvm.call @cc_rate_sent(%cc, %snap, %tsend, %fl, %mss) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
        %ai = arith.extui %app : i1 to i64
        %ap = llvm.getelementptr %p[%c48] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %ai, %ap : i64, !llvm.ptr
        %start = arith.maxsi %tsend, %ld : i64
        %dep = arith.addi %start, %tx : i64
        %ackt = arith.addi %dep, %prop : i64
        %acp = llvm.getelementptr %p[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %ackt, %acp : i64, !llvm.ptr
        %rate = llvm.call @cc_pacing_rate(%cc) : (!llvm.ptr) -> i64
        %paced = arith.cmpi sgt, %rate, %c0 : i64
        %r1 = arith.maxsi %rate, %c1 : i64
        %gap = arith.divui %mse9, %r1 : i64
        %pg = arith.addi %tsend, %gap : i64
        %pn2 = arith.select %paced, %pg, %tsend : i64
        %fl2 = arith.addi %fl, %mss : i64
        %tl2 = arith.addi %tl, %c1 : i64
        scf.yield %tsend, %h, %tl2, %fl2, %pn2, %dep, %srtt, %dmid, %rmax, %rmin, %rsum, %rcnt : i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64
      }
      scf.yield %res#0, %res#1, %res#2, %res#3, %res#4, %res#5, %res#6, %res#7, %res#8, %res#9, %res#10, %res#11 : i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64
    }
    %del = layout.load %cc, @cc::@delivered : !llvm.ptr -> i64
    llvm.store %del, %out : i64, !llvm.ptr
    %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %st#7, %o1 : i64, !llvm.ptr
    %o2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %st#8, %o2 : i64, !llvm.ptr
    %o3 = llvm.getelementptr %out[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %st#9, %o3 : i64, !llvm.ptr
    %o4 = llvm.getelementptr %out[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %st#2, %o4 : i64, !llvm.ptr
    %cnt = arith.maxsi %st#11, %c1 : i64
    %avg = arith.divui %st#10, %cnt : i64
    %o5 = llvm.getelementptr %out[5] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %avg, %o5 : i64, !llvm.ptr
    llvm.call @free(%ring) : (!llvm.ptr) -> ()
    return
  }

  func.func private @at(%out: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  //===-- tests ----------------------------------------------------------===//

  func.func @test_cc_registry() -> i64 {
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
    %m22 = arith.constant -22 : i64
    %sb = llvm.mlir.addressof @s_bbr : !llvm.ptr
    %sl = llvm.mlir.addressof @s_ledbat : !llvm.ptr
    %sx = llvm.mlir.addressof @s_bad : !llvm.ptr
    %i1 = llvm.call @cc_by_name(%sb, %c3) : (!llvm.ptr, i64) -> i64
    %e1 = func.call @t_expect_eq(%c0, %i1, %c2, %c1) : (i64, i64, i64, i64) -> i64
    %i2 = llvm.call @cc_by_name(%sl, %c6) : (!llvm.ptr, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %i2, %c4, %c2) : (i64, i64, i64, i64) -> i64
    %i3 = llvm.call @cc_by_name(%sx, %c4) : (!llvm.ptr, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %i3, %m22, %c3) : (i64, i64, i64, i64) -> i64
    %i4 = llvm.call @cc_by_name(%sb, %c2) : (!llvm.ptr, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %i4, %m22, %c4) : (i64, i64, i64, i64) -> i64
    // Every name maps back to its id.
    %n = layout.constant @CC_COUNT
    %e5 = scf.for %i = %c0 to %n step %c1 iter_args(%e = %e4) -> (i64) : i64 {
      %p = llvm.call @cc_name(%i) : (i64) -> !llvm.ptr
      %l = llvm.call @strlen(%p) : (!llvm.ptr) -> i64
      %j = llvm.call @cc_by_name(%p, %l) : (!llvm.ptr, i64) -> i64
      %x = func.call @t_expect_eq(%e, %j, %i, %c5) : (i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    // The default follows cc_set_default; bad ids are refused.
    %d0 = llvm.call @cc_default() : () -> i64
    %r1 = llvm.call @cc_set_default(%c3) : (i64) -> i64
    %d1 = llvm.call @cc_default() : () -> i64
    %e6 = func.call @t_expect_eq(%e5, %d1, %c3, %c6) : (i64, i64, i64, i64) -> i64
    %r2 = llvm.call @cc_set_default(%n) : (i64) -> i64
    %e7 = func.call @t_expect_eq(%e6, %r2, %m22, %c7) : (i64, i64, i64, i64) -> i64
    %r3 = llvm.call @cc_set_default(%d0) : (i64) -> i64
    // Switching keeps the window.
    %cc = func.call @new_cc(%c0) : (i64) -> !llvm.ptr
    %w0 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %s = llvm.call @cc_set(%cc, %c2, %c0) : (!llvm.ptr, i64, i64) -> i64
    %e8 = func.call @t_expect_eq(%e7, %s, %c0, %c8) : (i64, i64, i64, i64) -> i64
    %id = llvm.call @cc_id(%cc) : (!llvm.ptr) -> i64
    %e9 = func.call @t_expect_eq(%e8, %id, %c2, %c9) : (i64, i64, i64, i64) -> i64
    %w1 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %e10 = func.call @t_expect_eq(%e9, %w1, %w0, %c10) : (i64, i64, i64, i64) -> i64
    %bad = llvm.call @cc_set(%cc, %n, %c0) : (!llvm.ptr, i64, i64) -> i64
    %e11 = func.call @t_expect_eq(%e10, %bad, %m22, %c11) : (i64, i64, i64, i64) -> i64
    func.call @free_cc(%cc) : (!llvm.ptr) -> ()
    // Private state sizes.
    %pb = layout.constant @CC_PRIV_BYTES
    %z1 = layout.size @cc_cubic
    %z2 = layout.size @cc_reno
    %z3 = layout.size @cc_bbr
    %z4 = layout.size @cc_vegas
    %z5 = layout.size @cc_ledbat
    %m1 = arith.maxsi %z1, %z2 : i64
    %m2 = arith.maxsi %m1, %z3 : i64
    %m3 = arith.maxsi %m2, %z4 : i64
    %m4 = arith.maxsi %m3, %z5 : i64
    %fits = arith.cmpi sle, %m4, %pb : i64
    %e12 = func.call @t_expect(%e11, %fits, %c12) : (i64, i1, i64) -> i64
    return %e12 : i64
  }

  func.func @test_cc_rate() -> i64 attributes {test.pure} {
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
    %c32 = arith.constant 32 : i64
    %mss = arith.constant 1000 : i64
    %ms = arith.constant 1000000 : i64
    %ms10 = arith.constant 10000000 : i64
    %ms12 = arith.constant 12000000 : i64
    %t0 = arith.constant 1000000000 : i64
    %r1 = arith.constant 100000 : i64
    %r2 = arith.constant 181818 : i64
    %true = arith.constant true
    %false = arith.constant false
    %cc = func.call @new_cc(%c0) : (i64) -> !llvm.ptr
    %snaps = arith.constant 160 : i64
    %sn = llvm.call @alloc_zeroed(%snaps) : (i64) -> !llvm.ptr
    // Four packets 1 ms apart.
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      %o = arith.muli %i, %c32 : i64
      %p = llvm.getelementptr %sn[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %d = arith.muli %i, %ms : i64
      %t = arith.addi %t0, %d : i64
      %fl = arith.muli %i, %mss : i64
      %a = llvm.call @cc_rate_sent(%cc, %p, %t, %fl, %mss) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
    }
    %p3 = llvm.getelementptr %sn[96] : (!llvm.ptr) -> !llvm.ptr, i8
    %tx3 = layout.load %p3, @cc_snap::@tx_in_flight : !llvm.ptr -> i32
    %tx3e = arith.extui %tx3 : i32 to i64
    %w4 = arith.constant 4000 : i64
    %e1 = func.call @t_expect_eq(%c0, %tx3e, %w4, %c1) : (i64, i64, i64, i64) -> i64
    %evsz = layout.size @cc_ack
    %ev = llvm.alloca %evsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // ACK of packet 0 at +10 ms: 1000 B over ack_elapsed 10 ms.
    %ta0 = arith.addi %t0, %ms10 : i64
    llvm.call @cc_ack_begin(%ev, %ta0) : (!llvm.ptr, i64) -> ()
    layout.store %ms10, %ev, @cc_ack::@min_rtt : i64, !llvm.ptr
    llvm.call @cc_rate_delivered(%cc, %ev, %sn, %t0, %c0, %mss, %false) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i1) -> ()
    llvm.call @cc_on_ack(%cc, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
    %rate0 = layout.load %ev, @cc_ack::@rate : !llvm.ptr -> i64
    %e2 = func.call @t_expect_eq(%e1, %rate0, %r1, %c2) : (i64, i64, i64, i64) -> i64
    // ACK of packet 1 at +11 ms: 2000 B over max(1 ms, 11 ms).
    %ms11 = arith.constant 11000000 : i64
    %ta1 = arith.addi %t0, %ms11 : i64
    %tp1 = arith.addi %t0, %ms : i64
    %p1 = llvm.getelementptr %sn[32] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @cc_ack_begin(%ev, %ta1) : (!llvm.ptr, i64) -> ()
    layout.store %ms10, %ev, @cc_ack::@min_rtt : i64, !llvm.ptr
    llvm.call @cc_rate_delivered(%cc, %ev, %p1, %tp1, %c1, %mss, %false) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i1) -> ()
    llvm.call @cc_on_ack(%cc, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
    %rate1 = layout.load %ev, @cc_ack::@rate : !llvm.ptr -> i64
    %e3 = func.call @t_expect_eq(%e2, %rate1, %r2, %c3) : (i64, i64, i64, i64) -> i64
    %del1 = layout.load %ev, @cc_ack::@delivered : !llvm.ptr -> i64
    %w2 = arith.constant 2000 : i64
    %e4 = func.call @t_expect_eq(%e3, %del1, %w2, %c4) : (i64, i64, i64, i64) -> i64
    // With min_rtt above the interval there is no rate.
    %tp2 = arith.addi %tp1, %ms : i64
    %ta2 = arith.addi %ta1, %ms : i64
    %p2 = llvm.getelementptr %sn[64] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @cc_ack_begin(%ev, %ta2) : (!llvm.ptr, i64) -> ()
    %s1 = arith.constant 1000000000 : i64
    layout.store %s1, %ev, @cc_ack::@min_rtt : i64, !llvm.ptr
    llvm.call @cc_rate_delivered(%cc, %ev, %p2, %tp2, %c2, %mss, %false) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i1) -> ()
    llvm.call @cc_on_ack(%cc, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
    %rate2 = layout.load %ev, @cc_ack::@rate : !llvm.ptr -> i64
    %e5 = func.call @t_expect_eq(%e4, %rate2, %c0, %c5) : (i64, i64, i64, i64) -> i64
    // Application-limited: marked with 1000 bytes in flight, the next
    // snapshot carries it, and it clears once delivered passes 4000.
    llvm.call @cc_rate_app_limited(%cc, %mss) : (!llvm.ptr, i64) -> ()
    %p4 = llvm.getelementptr %sn[128] : (!llvm.ptr) -> !llvm.ptr, i8
    %t5 = arith.addi %t0, %ms12 : i64
    %app = llvm.call @cc_rate_sent(%cc, %p4, %t5, %mss, %mss) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
    %e6 = func.call @t_expect(%e5, %app, %c6) : (i64, i1, i64) -> i64
    %al = layout.load %cc, @cc::@app_limited : !llvm.ptr -> i64
    %e7 = func.call @t_expect_eq(%e6, %al, %w4, %c7) : (i64, i64, i64, i64) -> i64
    %ta3 = arith.addi %ta2, %ms : i64
    %tp3 = arith.addi %tp2, %ms : i64
    llvm.call @cc_ack_begin(%ev, %ta3) : (!llvm.ptr, i64) -> ()
    llvm.call @cc_rate_delivered(%cc, %ev, %p3, %tp3, %c3, %mss, %false) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i1) -> ()
    llvm.call @cc_on_ack(%cc, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
    %ta4 = arith.addi %ta3, %ms : i64
    llvm.call @cc_ack_begin(%ev, %ta4) : (!llvm.ptr, i64) -> ()
    llvm.call @cc_rate_delivered(%cc, %ev, %p4, %t5, %c4, %mss, %true) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i1) -> ()
    llvm.call @cc_on_ack(%cc, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
    %al2 = layout.load %cc, @cc::@app_limited : !llvm.ptr -> i64
    %e8 = func.call @t_expect_eq(%e7, %al2, %c0, %c8) : (i64, i64, i64, i64) -> i64
    %rsapp = layout.load %ev, @cc_ack::@app : !llvm.ptr -> i64
    %e9 = func.call @t_expect_eq(%e8, %rsapp, %c1, %c9) : (i64, i64, i64, i64) -> i64
    // A loss is counted for later snapshots.
    llvm.call @cc_on_lost(%cc, %p4, %mss, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    %lost = layout.load %cc, @cc::@lost : !llvm.ptr -> i64
    %c10 = arith.constant 10 : i64
    %e10 = func.call @t_expect_eq(%e9, %lost, %mss, %c10) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%sn) : (!llvm.ptr) -> ()
    func.call @free_cc(%cc) : (!llvm.ptr) -> ()
    return %e10 : i64
  }

  func.func @test_cc_reno() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %mss = arith.constant 1000 : i64
    %t = arith.constant 1000000000 : i64
    %cc = func.call @new_cc(%c1) : (i64) -> !llvm.ptr
    // Initial window 10 mss, slow start by acked bytes, a 5000-byte ACK
    // grows by 2 mss (ABC L = 2).
    %w0 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %w10 = arith.constant 10000 : i64
    %e1 = func.call @t_expect_eq(%c0, %w0, %w10, %c1) : (i64, i64, i64, i64) -> i64
    scf.for %i = %c0 to %c10 step %c1 : i64 {
      func.call @ack(%cc, %mss, %t, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    }
    %b5 = arith.constant 5000 : i64
    func.call @ack(%cc, %b5, %t, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %w1 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %w22 = arith.constant 22000 : i64
    %e2 = func.call @t_expect_eq(%e1, %w1, %w22, %c2) : (i64, i64, i64, i64) -> i64
    // Loss with 22000 in flight: ssthresh = cwnd = 11000.
    %f22 = arith.constant 22000 : i64
    llvm.call @cc_on_congestion(%cc, %t, %f22) : (!llvm.ptr, i64, i64) -> ()
    %w2 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %w11 = arith.constant 11000 : i64
    %e3 = func.call @t_expect_eq(%e2, %w2, %w11, %c3) : (i64, i64, i64, i64) -> i64
    // Held during recovery.
    func.call @ack(%cc, %b5, %t, %c1, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %w3 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %e4 = func.call @t_expect_eq(%e3, %w3, %w11, %c4) : (i64, i64, i64, i64) -> i64
    // Congestion avoidance: 11 ACKs of 1000 (one cwnd) add one mss.
    %c11 = arith.constant 11 : i64
    scf.for %i = %c0 to %c11 step %c1 : i64 {
      func.call @ack(%cc, %mss, %t, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    }
    %w4 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %w12 = arith.constant 12000 : i64
    %e5 = func.call @t_expect_eq(%e4, %w4, %w12, %c5) : (i64, i64, i64, i64) -> i64
    // RTO: 1 mss, ssthresh = flight / 2; persistent congestion: 2 mss;
    // the 2 mss ssthresh floor.
    llvm.call @cc_on_rto(%cc, %w12) : (!llvm.ptr, i64) -> ()
    %w5 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %e6 = func.call @t_expect_eq(%e5, %w5, %mss, %c6) : (i64, i64, i64, i64) -> i64
    %s5 = llvm.call @cc_ssthresh(%cc) : (!llvm.ptr) -> i64
    %w6k = arith.constant 6000 : i64
    %e7 = func.call @t_expect_eq(%e6, %s5, %w6k, %c7) : (i64, i64, i64, i64) -> i64
    llvm.call @cc_on_persistent(%cc, %mss) : (!llvm.ptr, i64) -> ()
    %w6 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %s6 = llvm.call @cc_ssthresh(%cc) : (!llvm.ptr) -> i64
    %w2k = arith.constant 2000 : i64
    %ok1 = arith.cmpi eq, %w6, %w2k : i64
    %ok2 = arith.cmpi eq, %s6, %w2k : i64
    %ok = arith.andi %ok1, %ok2 : i1
    %e8 = func.call @t_expect(%e7, %ok, %c8) : (i64, i1, i64) -> i64
    func.call @free_cc(%cc) : (!llvm.ptr) -> ()
    return %e8 : i64
  }

  // 12.5 MB/s (100 Mbit/s), 20 ms: BDP 250000 bytes.
  func.func @test_cc_bbr() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c9 = arith.constant 9 : i64
    %c17 = arith.constant 17 : i64
    %c20 = arith.constant 20 : i64
    %bps = arith.constant 12500000 : i64
    %prop = arith.constant 20000000 : i64
    %tend = arith.constant 4000000000 : i64
    %cc = func.call @new_cc(%c2) : (i64) -> !llvm.ptr
    %out = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    func.call @sim(%cc, %bps, %prop, %tend, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
    %mb = llvm.call @cc_detail(%cc, %c0) : (!llvm.ptr, i64) -> i64
    %mb10 = arith.muli %mb, %c10 : i64
    %b9 = arith.muli %bps, %c9 : i64
    %b11 = arith.muli %bps, %c11 : i64
    %lo = arith.cmpi sge, %mb10, %b9 : i64
    %hi = arith.cmpi sle, %mb10, %b11 : i64
    %bwok = arith.andi %lo, %hi : i1
    %e1 = func.call @t_expect(%c0, %bwok, %c1) : (i64, i1, i64) -> i64
    %state = llvm.call @cc_detail(%cc, %c2) : (!llvm.ptr, i64) -> i64
    %s1 = arith.cmpi sge, %state, %c2 : i64
    %s2 = arith.cmpi sle, %state, %c5 : i64
    %sok = arith.andi %s1, %s2 : i1
    %e2 = func.call @t_expect(%e1, %sok, %c2) : (i64, i1, i64) -> i64
    // At least 85% of 2 s x 12.5 MB/s in the second half.
    %del = func.call @at(%out, %c0) : (!llvm.ptr, i64) -> i64
    %dmid = func.call @at(%out, %c1) : (!llvm.ptr, i64) -> i64
    %got = arith.subi %del, %dmid : i64
    %got20 = arith.muli %got, %c20 : i64
    %cap = arith.constant 25000000 : i64
    %cap17 = arith.muli %cap, %c17 : i64
    %thr = arith.cmpi sge, %got20, %cap17 : i64
    %e3 = func.call @t_expect(%e2, %thr, %c3) : (i64, i1, i64) -> i64
    // Queuing delay under one propagation RTT.
    %rmax = func.call @at(%out, %c2) : (!llvm.ptr, i64) -> i64
    %two = arith.muli %prop, %c2 : i64
    %qok = arith.cmpi slt, %rmax, %two : i64
    %e4 = func.call @t_expect(%e3, %qok, %c4) : (i64, i1, i64) -> i64
    %mr = llvm.call @cc_detail(%cc, %c1) : (!llvm.ptr, i64) -> i64
    %mrok0 = arith.cmpi sge, %mr, %prop : i64
    %ms1 = arith.constant 1000000 : i64
    %pp = arith.addi %prop, %ms1 : i64
    %mrok1 = arith.cmpi sle, %mr, %pp : i64
    %mrok = arith.andi %mrok0, %mrok1 : i1
    %e5 = func.call @t_expect(%e4, %mrok, %c5) : (i64, i1, i64) -> i64
    func.call @free_cc(%cc) : (!llvm.ptr) -> ()
    return %e5 : i64
  }

  func.func @test_cc_bbr_rto() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %mss = arith.constant 1000 : i64
    %t = arith.constant 1000000000 : i64
    %cc = func.call @new_cc(%c2) : (i64) -> !llvm.ptr
    %w0 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    llvm.call @cc_on_rto(%cc, %w0) : (!llvm.ptr, i64) -> ()
    %w1 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %e1 = func.call @t_expect_eq(%c0, %w1, %mss, %c1) : (i64, i64, i64, i64) -> i64
    // Still recovering: unchanged; recovered: the saved window is back.
    func.call @ack(%cc, %c0, %t, %c0, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %w2 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %e2 = func.call @t_expect_eq(%e1, %w2, %mss, %c2) : (i64, i64, i64, i64) -> i64
    func.call @ack(%cc, %c0, %t, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %w3 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %e3 = func.call @t_expect_eq(%e2, %w3, %w0, %c3) : (i64, i64, i64, i64) -> i64
    func.call @free_cc(%cc) : (!llvm.ptr) -> ()
    return %e3 : i64
  }

  func.func @test_cc_vegas() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %bps = arith.constant 12500000 : i64
    %prop = arith.constant 20000000 : i64
    %tend = arith.constant 4000000000 : i64
    %bdp = arith.constant 250000 : i64
    %mss = arith.constant 1000 : i64
    %cc = func.call @new_cc(%c3) : (i64) -> !llvm.ptr
    %out = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    func.call @sim(%cc, %bps, %prop, %tend, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
    %cw = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %m4 = arith.muli %mss, %c4 : i64
    %hi = arith.addi %bdp, %m4 : i64
    %ok1 = arith.cmpi sge, %cw, %bdp : i64
    %ok2 = arith.cmpi sle, %cw, %hi : i64
    %ok = arith.andi %ok1, %ok2 : i1
    %e1 = func.call @t_expect(%c0, %ok, %c1) : (i64, i1, i64) -> i64
    // 4 packets take 320 us at the bottleneck.
    %rmax = func.call @at(%out, %c2) : (!llvm.ptr, i64) -> i64
    %q = arith.subi %rmax, %prop : i64
    %qmax = arith.constant 400000 : i64
    %qok = arith.cmpi sle, %q, %qmax : i64
    %e2 = func.call @t_expect(%e1, %qok, %c2) : (i64, i1, i64) -> i64
    %base = llvm.call @cc_detail(%cc, %c0) : (!llvm.ptr, i64) -> i64
    %ms1 = arith.constant 1000000 : i64
    %pp = arith.addi %prop, %ms1 : i64
    %b1 = arith.cmpi sge, %base, %prop : i64
    %b2 = arith.cmpi sle, %base, %pp : i64
    %bok = arith.andi %b1, %b2 : i1
    %e3 = func.call @t_expect(%e2, %bok, %c3) : (i64, i1, i64) -> i64
    func.call @free_cc(%cc) : (!llvm.ptr) -> ()
    return %e3 : i64
  }

  func.func @test_cc_ledbat() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %bps = arith.constant 12500000 : i64
    %prop = arith.constant 20000000 : i64
    %tend = arith.constant 6000000000 : i64
    %cc = func.call @new_cc(%c4) : (i64) -> !llvm.ptr
    // LEDBAT++ starts from 2 packets.
    %w0 = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %w2k = arith.constant 2000 : i64
    %e0 = func.call @t_expect_eq(%c0, %w0, %w2k, %c5) : (i64, i64, i64, i64) -> i64
    %out = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    func.call @sim(%cc, %bps, %prop, %tend, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
    %base = llvm.call @cc_detail(%cc, %c0) : (!llvm.ptr, i64) -> i64
    %ms1 = arith.constant 1000000 : i64
    %pp = arith.addi %prop, %ms1 : i64
    %b1 = arith.cmpi sge, %base, %prop : i64
    %b2 = arith.cmpi sle, %base, %pp : i64
    %bok = arith.andi %b1, %b2 : i1
    %e1 = func.call @t_expect(%e0, %bok, %c1) : (i64, i1, i64) -> i64
    // Queuing delay of the last 3 s below 75 ms (1.25 x TARGET).
    %rmax = func.call @at(%out, %c2) : (!llvm.ptr, i64) -> i64
    %q = arith.subi %rmax, %prop : i64
    %qmax = arith.constant 75000000 : i64
    %qok = arith.cmpi sle, %q, %qmax : i64
    %e2 = func.call @t_expect(%e1, %qok, %c2) : (i64, i1, i64) -> i64
    // At least 60% of 3 s x 12.5 MB/s.
    %del = func.call @at(%out, %c0) : (!llvm.ptr, i64) -> i64
    %dmid = func.call @at(%out, %c1) : (!llvm.ptr, i64) -> i64
    %got = arith.subi %del, %dmid : i64
    %got10 = arith.muli %got, %c10 : i64
    %cap6 = arith.constant 225000000 : i64
    %thr = arith.cmpi sge, %got10, %cap6 : i64
    %e3 = func.call @t_expect(%e2, %thr, %c3) : (i64, i1, i64) -> i64
    // ... and it does build a queue (a delay-based, not a rate-capped flow).
    %avg = func.call @at(%out, %c5) : (!llvm.ptr, i64) -> i64
    %qa = arith.subi %avg, %prop : i64
    %qmin = arith.constant 5000000 : i64
    %qaok = arith.cmpi sge, %qa, %qmin : i64
    %e4 = func.call @t_expect(%e3, %qaok, %c4) : (i64, i1, i64) -> i64
    func.call @free_cc(%cc) : (!llvm.ptr) -> ()
    return %e4 : i64
  }

  // cc_muldiv: a * b / c in 128 bits, quotient truncated to 64 bits (a zero
  // divisor counts as 1).  Products past 64 bits take native.udiv128 after
  // the high word's division; 0 or the index of the first wrong case.
  func.func @test_cc_muldiv() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %e40 = arith.constant 1099511627776 : i64
    %three = arith.constant 3 : i64
    %r1 = llvm.call @cc_muldiv(%e40, %e40, %three) : (i64, i64, i64) -> i64
    %w1 = arith.constant 6148914691236517205 : i64
    %m = arith.constant -1 : i64
    %r2 = llvm.call @cc_muldiv(%m, %m, %m) : (i64, i64, i64) -> i64
    %a3 = arith.constant 12345678901234567 : i64
    %b3 = arith.constant 98765432109876543 : i64
    %c3 = arith.constant 1000000007 : i64
    %r3 = llvm.call @cc_muldiv(%a3, %b3, %c3) : (i64, i64, i64) -> i64
    %w3 = arith.constant -3480437267619918500 : i64
    %seven = arith.constant 7 : i64
    %r4 = llvm.call @cc_muldiv(%seven, %three, %c0) : (i64, i64, i64) -> i64
    %w4 = arith.constant 21 : i64
    %ok1 = arith.cmpi eq, %r1, %w1 : i64
    %ok2 = arith.cmpi eq, %r2, %m : i64
    %ok3 = arith.cmpi eq, %r3, %w3 : i64
    %ok4 = arith.cmpi eq, %r4, %w4 : i64
    %e1 = arith.constant 1 : i64
    %e2 = arith.constant 2 : i64
    %e3 = arith.constant 3 : i64
    %e4 = arith.constant 4 : i64
    %v4 = arith.select %ok4, %c0, %e4 : i64
    %v3 = arith.select %ok3, %v4, %e3 : i64
    %v2 = arith.select %ok2, %v3, %e2 : i64
    %v1 = arith.select %ok1, %v2, %e1 : i64
    return %v1 : i64
  }
}
