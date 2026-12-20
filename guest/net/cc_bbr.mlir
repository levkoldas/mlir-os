// BBR congestion control, draft-ietf-ccwg-bbr-07 (November 2026; BBRv3),
// behind the interface of net/cc.mlir.  BBR builds a model of the path
// from the delivery-rate samples of net/cc.mlir (max_bw: windowed maximum
// over two ProbeBW cycles; min_rtt: 10 s minimum refreshed by ProbeRTT;
// extra_acked: ACK aggregation over 10 rounds; the long-term and
// short-term loss bounds inflight_longterm / bw_shortterm /
// inflight_shortterm) and sets both control parameters: the pacing rate
// (@cc::@pacing_rate, bytes/s) and cwnd.
//
// State machine (§5.3), gains in 1/1000 (pacing / cwnd):
//   Startup        2773 / 2000   until the bandwidth plateaus (3 rounds
//                  under 25% growth, §5.3.1.2) or loss: in recovery for a
//                  round with > 2% loss and >= 6 loss events (any loss
//                  without SACK), §5.3.1.3
//   Drain           500 / 2000   until inflight <= BDP or 3 rounds
//   ProbeBW_DOWN    900 / 2000   until inflight fits the headroom and the BDP
//   ProbeBW_CRUISE 1000 / 2000   until 2-3 s (random) pass or the
//                  Reno-coexistence round bound min(BDP / mss, 63)
//   ProbeBW_REFILL 1000 / 2000   one round, short-term model reset
//   ProbeBW_UP     1250 / 2250   inflight_longterm grows with a doubling
//                  slope until the bandwidth plateaus or losses exceed 2%
//                  (BBR.LossThresh) of the data in flight
//   ProbeRTT       1000 /  500   when min_rtt is 10 s old: cwnd 0.5 BDP for
//                  200 ms and a round, then back
// Loss: per lost packet (HandleLostPacket, §5.5.10.2) while probing, the
// loss rate since its transmission against its tx_in_flight (the
// threshold point inside an offload burst, InflightAtLoss) caps
// inflight_longterm at max(inflight at loss, 0.7 target inflight); once per
// round with losses outside probing, bw_shortterm and inflight_shortterm
// shrink to max(latest delivery, 0.7 x previous) (§5.5.10.3).  Fast
// recovery and RTO save cwnd and the model (§5.6.4.4; RTO leaves cwnd =
// one packet above the remaining flight); leaving recovery restores it;
// cc_undo restores the model after a spurious recovery (§5.5.11).  ECN:
// §3.7 requires CE marks to count as congestion, so an ECN event is a loss
// event of the round and, while probing, an inflight-too-high signal at
// the current flight.  cwnd (§5.6.4): BDP x cwnd_gain + extra_acked, at
// least the offload budget (3 send quanta for TCP, 1 for QUIC) and 4 mss,
// grown by at most the newly delivered bytes per ACK, then bounded by the
// state's volume cap.  Pacing (§5.6.2): pacing_gain x bw x 99%, raised
// only until the pipe is full; the initial rate is 2.77 x initial window /
// SRTT (1 ms before a sample).  Send quantum: 1 ms of pacing in [2 mss,
// 64 KiB].
//
// Private state: @cc_bbr (guest/layout/cc.mlir).  The windowed max filters
// reuse the Nichols filter of lib/algo/slidmax.mlir on negated values.
// INF = 2^62.  Every call is O(1).
module {
  llvm.func @wmin_reset(!llvm.ptr, i64, i64)
  llvm.func @wmin_update(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @rng_u64() -> i64
  func.func private @cc_muldiv(i64, i64, i64) -> i64
  func.func private @cc_rate_app_limited(!llvm.ptr, i64)

  //===-- helpers --------------------------------------------------------===//

  func.func private @priv(%cc: !llvm.ptr) -> !llvm.ptr {
    %p = layout.load %cc, @cc::@priv : !llvm.ptr -> !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @minpipe(%cc: !llvm.ptr) -> i64 {
    %c4 = arith.constant 4 : i64
    %mss = layout.load %cc, @cc::@mss : !llvm.ptr -> i64
    %r = arith.muli %mss, %c4 : i64
    return %r : i64
  }

  // State in [ProbeBW_DOWN, ProbeBW_UP].
  func.func private @in_probe_bw(%b: !llvm.ptr) -> i1 {
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %s = layout.load %b, @cc_bbr::@state : !llvm.ptr -> i64
    %lo = arith.cmpi sge, %s, %c2 : i64
    %hi = arith.cmpi sle, %s, %c5 : i64
    %r = arith.andi %lo, %hi : i1
    return %r : i1
  }

  func.func private @set_gains(%b: !llvm.ptr, %state: i64, %pg: i64, %cg: i64) {
    layout.store %state, %b, @cc_bbr::@state : i64, !llvm.ptr
    layout.store %pg, %b, @cc_bbr::@pacing_gain : i64, !llvm.ptr
    layout.store %cg, %b, @cc_bbr::@cwnd_gain : i64, !llvm.ptr
    return
  }

  // BDPMultiple(gain) with the given bandwidth; records BBR.bdp when bw is
  // BBR.bw.
  func.func private @bdp_mult_bw(%cc: !llvm.ptr, %b: !llvm.ptr, %bw: i64, %gain: i64) -> i64 {
    %e9 = arith.constant 1000000000 : i64
    %k = arith.constant 1000 : i64
    %inf = arith.constant 4611686018427387904 : i64
    %mr = layout.load %b, @cc_bbr::@min_rtt : !llvm.ptr -> i64
    %none = arith.cmpi sge, %mr, %inf : i64
    %r = scf.if %none -> (i64) {
      %iw = layout.load %cc, @cc::@init_cwnd : !llvm.ptr -> i64
      scf.yield %iw : i64
    } else {
      %bdp = func.call @cc_muldiv(%bw, %mr, %e9) : (i64, i64, i64) -> i64
      %v = func.call @cc_muldiv(%bdp, %gain, %k) : (i64, i64, i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func private @bdp_mult(%cc: !llvm.ptr, %b: !llvm.ptr, %gain: i64) -> i64 {
    %e9 = arith.constant 1000000000 : i64
    %inf = arith.constant 4611686018427387904 : i64
    %bw = layout.load %b, @cc_bbr::@bw : !llvm.ptr -> i64
    %mr = layout.load %b, @cc_bbr::@min_rtt : !llvm.ptr -> i64
    %some = arith.cmpi slt, %mr, %inf : i64
    scf.if %some {
      %bdp = func.call @cc_muldiv(%bw, %mr, %e9) : (i64, i64, i64) -> i64
      layout.store %bdp, %b, @cc_bbr::@bdp : i64, !llvm.ptr
    }
    %r = func.call @bdp_mult_bw(%cc, %b, %bw, %gain) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  // QuantizationBudget (§5.6.4.2): the offload budget (3 send quanta for
  // TCP, 1 for QUIC, §5.5.8), 4 mss, + 2 mss in ProbeBW_UP.
  func.func private @quantize(%cc: !llvm.ptr, %b: !llvm.ptr, %cap: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %q = layout.load %b, @cc_bbr::@send_quantum : !llvm.ptr -> i64
    %fl = layout.load %cc, @cc::@flags : !llvm.ptr -> i64
    %tcpb = arith.andi %fl, %c1 : i64
    %tcp = arith.cmpi eq, %tcpb, %c1 : i64
    %q3 = arith.muli %q, %c3 : i64
    %off = arith.select %tcp, %q3, %q : i64
    %a = arith.maxsi %cap, %off : i64
    %mp = func.call @minpipe(%cc) : (!llvm.ptr) -> i64
    %a2 = arith.maxsi %a, %mp : i64
    %s = layout.load %b, @cc_bbr::@state : !llvm.ptr -> i64
    %up = arith.cmpi eq, %s, %c5 : i64
    %mss = layout.load %cc, @cc::@mss : !llvm.ptr -> i64
    %two = arith.shli %mss, %c1 : i64
    %a3 = arith.addi %a2, %two : i64
    %r = arith.select %up, %a3, %a2 : i64
    return %r : i64
  }

  func.func private @inflight_gain(%cc: !llvm.ptr, %b: !llvm.ptr, %gain: i64) -> i64 {
    %x = func.call @bdp_mult(%cc, %b, %gain) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %r = func.call @quantize(%cc, %b, %x) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func private @headroom_inflight(%cc: !llvm.ptr, %b: !llvm.ptr) -> i64 {
    %c15 = arith.constant 15 : i64
    %c100 = arith.constant 100 : i64
    %inf = arith.constant 4611686018427387904 : i64
    %lt = layout.load %b, @cc_bbr::@inflight_longterm : !llvm.ptr -> i64
    %isinf = arith.cmpi sge, %lt, %inf : i64
    %r = scf.if %isinf -> (i64) {
      scf.yield %inf : i64
    } else {
      %mss = layout.load %cc, @cc::@mss : !llvm.ptr -> i64
      %h0 = arith.muli %lt, %c15 : i64
      %h1 = arith.divsi %h0, %c100 : i64
      %h = arith.maxsi %h1, %mss : i64
      %v = arith.subi %lt, %h : i64
      %mp = func.call @minpipe(%cc) : (!llvm.ptr) -> i64
      %w = arith.maxsi %v, %mp : i64
      scf.yield %w : i64
    }
    return %r : i64
  }

  func.func private @target_inflight(%cc: !llvm.ptr, %b: !llvm.ptr) -> i64 {
    %bdp = layout.load %b, @cc_bbr::@bdp : !llvm.ptr -> i64
    %cw = layout.load %cc, @cc::@cwnd : !llvm.ptr -> i64
    %r = arith.minsi %bdp, %cw : i64
    return %r : i64
  }

  func.func private @start_round(%cc: !llvm.ptr, %b: !llvm.ptr) {
    %d = layout.load %cc, @cc::@delivered : !llvm.ptr -> i64
    layout.store %d, %b, @cc_bbr::@next_round_delivered : i64, !llvm.ptr
    return
  }

  func.func private @reset_full_bw(%b: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    layout.store %c0, %b, @cc_bbr::@full_bw : i64, !llvm.ptr
    layout.store %c0, %b, @cc_bbr::@full_bw_count : i64, !llvm.ptr
    layout.store %c0, %b, @cc_bbr::@full_bw_now : i64, !llvm.ptr
    return
  }

  func.func private @reset_signals(%b: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    layout.store %c0, %b, @cc_bbr::@loss_in_round : i64, !llvm.ptr
    layout.store %c0, %b, @cc_bbr::@loss_events : i64, !llvm.ptr
    layout.store %c0, %b, @cc_bbr::@bw_latest : i64, !llvm.ptr
    layout.store %c0, %b, @cc_bbr::@inflight_latest : i64, !llvm.ptr
    return
  }

  func.func private @reset_short_term(%b: !llvm.ptr) {
    %inf = arith.constant 4611686018427387904 : i64
    layout.store %inf, %b, @cc_bbr::@bw_shortterm : i64, !llvm.ptr
    layout.store %inf, %b, @cc_bbr::@inflight_shortterm : i64, !llvm.ptr
    return
  }

  //===-- states ---------------------------------------------------------===//

  func.func private @enter_startup(%b: !llvm.ptr) {
    %s = arith.constant 0 : i64
    %pg = arith.constant 2773 : i64
    %cg = arith.constant 2000 : i64
    func.call @set_gains(%b, %s, %pg, %cg) : (!llvm.ptr, i64, i64, i64) -> ()
    return
  }

  func.func private @pick_probe_wait(%b: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %two = arith.constant 2000000000 : i64
    %e9 = arith.constant 1000000000 : i64
    %r = llvm.call @rng_u64() : () -> i64
    %rounds = arith.andi %r, %c1 : i64
    layout.store %rounds, %b, @cc_bbr::@rounds_since_probe_up : i64, !llvm.ptr
    %r1 = arith.shrui %r, %c1 : i64
    %frac = arith.remui %r1, %e9 : i64
    %w = arith.addi %two, %frac : i64
    layout.store %w, %b, @cc_bbr::@probe_wait : i64, !llvm.ptr
    return
  }

  func.func private @start_down(%cc: !llvm.ptr, %b: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %inf = arith.constant 4611686018427387904 : i64
    %s = arith.constant 2 : i64
    %pg = arith.constant 900 : i64
    %cg = arith.constant 2000 : i64
    func.call @reset_signals(%b) : (!llvm.ptr) -> ()
    layout.store %inf, %b, @cc_bbr::@probe_up_per_inc : i64, !llvm.ptr
    func.call @pick_probe_wait(%b) : (!llvm.ptr) -> ()
    %now = layout.load %b, @cc_bbr::@now : !llvm.ptr -> i64
    layout.store %now, %b, @cc_bbr::@cycle_stamp : i64, !llvm.ptr
    layout.store %c1, %b, @cc_bbr::@probe_stopping : i64, !llvm.ptr
    func.call @start_round(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @set_gains(%b, %s, %pg, %cg) : (!llvm.ptr, i64, i64, i64) -> ()
    return
  }

  func.func private @start_cruise(%b: !llvm.ptr) {
    %s = arith.constant 3 : i64
    %pg = arith.constant 1000 : i64
    %cg = arith.constant 2000 : i64
    func.call @set_gains(%b, %s, %pg, %cg) : (!llvm.ptr, i64, i64, i64) -> ()
    return
  }

  func.func private @start_refill(%cc: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %s = arith.constant 4 : i64
    %pg = arith.constant 1000 : i64
    %cg = arith.constant 2000 : i64
    func.call @reset_short_term(%b) : (!llvm.ptr) -> ()
    layout.store %c0, %b, @cc_bbr::@probe_up_rounds : i64, !llvm.ptr
    layout.store %c0, %b, @cc_bbr::@probe_up_acked : i64, !llvm.ptr
    layout.store %c0, %b, @cc_bbr::@prev_probe_precautionary : i64, !llvm.ptr
    layout.store %c0, %b, @cc_bbr::@probe_stopping : i64, !llvm.ptr
    func.call @start_round(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @set_gains(%b, %s, %pg, %cg) : (!llvm.ptr, i64, i64, i64) -> ()
    return
  }

  // RaiseInflightLongtermSlope (§5.3.3.9).
  func.func private @raise_slope(%cc: !llvm.ptr, %b: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c30 = arith.constant 30 : i64
    %r = layout.load %b, @cc_bbr::@probe_up_rounds : !llvm.ptr -> i64
    %growth = arith.shli %c1, %r : i64
    %r1 = arith.addi %r, %c1 : i64
    %r2 = arith.minsi %r1, %c30 : i64
    layout.store %r2, %b, @cc_bbr::@probe_up_rounds : i64, !llvm.ptr
    %cw = layout.load %cc, @cc::@cwnd : !llvm.ptr -> i64
    %mss = layout.load %cc, @cc::@mss : !llvm.ptr -> i64
    %per = arith.divsi %cw, %growth : i64
    %per2 = arith.maxsi %per, %mss : i64
    layout.store %per2, %b, @cc_bbr::@probe_up_per_inc : i64, !llvm.ptr
    return
  }

  func.func private @start_up(%cc: !llvm.ptr, %b: !llvm.ptr, %rate: i64) {
    %s = arith.constant 5 : i64
    %pg = arith.constant 1250 : i64
    %cg = arith.constant 2250 : i64
    func.call @start_round(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @reset_full_bw(%b) : (!llvm.ptr) -> ()
    layout.store %rate, %b, @cc_bbr::@full_bw : i64, !llvm.ptr
    func.call @set_gains(%b, %s, %pg, %cg) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @raise_slope(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  //===-- cwnd save / restore --------------------------------------------===//

  // SaveCwnd (§5.6.4.4): the last cwnd unmodulated by recovery or ProbeRTT.
  func.func private @save_cwnd(%cc: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c6 = arith.constant 6 : i64
    %cw = layout.load %cc, @cc::@cwnd : !llvm.ptr -> i64
    %rec = layout.load %b, @cc_bbr::@was_recovery : !llvm.ptr -> i64
    %s = layout.load %b, @cc_bbr::@state : !llvm.ptr -> i64
    %inrec = arith.cmpi ne, %rec, %c0 : i64
    %prt = arith.cmpi eq, %s, %c6 : i64
    %mod = arith.ori %inrec, %prt : i1
    %pc = layout.load %b, @cc_bbr::@prior_cwnd : !llvm.ptr -> i64
    %mx = arith.maxsi %pc, %cw : i64
    %v = arith.select %mod, %mx, %cw : i64
    layout.store %v, %b, @cc_bbr::@prior_cwnd : i64, !llvm.ptr
    return
  }

  func.func private @restore_cwnd(%cc: !llvm.ptr, %b: !llvm.ptr) {
    %cw = layout.load %cc, @cc::@cwnd : !llvm.ptr -> i64
    %pc = layout.load %b, @cc_bbr::@prior_cwnd : !llvm.ptr -> i64
    %v = arith.maxsi %cw, %pc : i64
    layout.store %v, %cc, @cc::@cwnd : i64, !llvm.ptr
    return
  }

  // SaveStateUponLoss (§5.5.11.1).
  func.func private @save_state(%cc: !llvm.ptr, %b: !llvm.ptr) {
    %m1 = arith.constant -1 : i64
    func.call @save_cwnd(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    layout.store %m1, %b, @cc_bbr::@undo_state : i64, !llvm.ptr
    %bs = layout.load %b, @cc_bbr::@bw_shortterm : !llvm.ptr -> i64
    %is = layout.load %b, @cc_bbr::@inflight_shortterm : !llvm.ptr -> i64
    %il = layout.load %b, @cc_bbr::@inflight_longterm : !llvm.ptr -> i64
    layout.store %bs, %b, @cc_bbr::@undo_bw_shortterm : i64, !llvm.ptr
    layout.store %is, %b, @cc_bbr::@undo_inflight_shortterm : i64, !llvm.ptr
    layout.store %il, %b, @cc_bbr::@undo_inflight_longterm : i64, !llvm.ptr
    return
  }

  //===-- loss -----------------------------------------------------------===//

  // IsInflightTooHigh (§5.5.10.2): lost > 2% of tx_in_flight, or any loss
  // without SACK.
  func.func private @too_high(%cc: !llvm.ptr, %lost: i64, %tx: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c100 = arith.constant 100 : i64
    %l100 = arith.muli %lost, %c100 : i64
    %t2 = arith.muli %tx, %c2 : i64
    %over = arith.cmpi sgt, %l100, %t2 : i64
    %fl = layout.load %cc, @cc::@flags : !llvm.ptr -> i64
    %sb = arith.andi %fl, %c2 : i64
    %nosack = arith.cmpi eq, %sb, %c0 : i64
    %any = arith.cmpi sgt, %lost, %c0 : i64
    %a2 = arith.andi %any, %nosack : i1
    %r = arith.ori %over, %a2 : i1
    return %r : i1
  }

  // HandleInflightTooHigh (§5.5.10.2).
  func.func private @inflight_too_high(%cc: !llvm.ptr, %b: !llvm.ptr, %tx: i64, %app: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    layout.store %c1, %b, @cc_bbr::@prev_probe_too_high : i64, !llvm.ptr
    layout.store %c0, %b, @cc_bbr::@check_probe_loss : i64, !llvm.ptr
    %true = arith.constant true
    %napp = arith.xori %app, %true : i1
    scf.if %napp {
      %ti = func.call @target_inflight(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> i64
      %t7 = arith.muli %ti, %c7 : i64
      %tb = arith.divsi %t7, %c10 : i64
      %v = arith.maxsi %tx, %tb : i64
      layout.store %v, %b, @cc_bbr::@inflight_longterm : i64, !llvm.ptr
    }
    %s = layout.load %b, @cc_bbr::@state : !llvm.ptr -> i64
    %up = arith.cmpi eq, %s, %c5 : i64
    scf.if %up {
      layout.store %c5, %b, @cc_bbr::@undo_state : i64, !llvm.ptr
      func.call @start_down(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // NoteLoss (§5.5.10.2).
  func.func private @note_loss(%cc: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %li = layout.load %b, @cc_bbr::@loss_in_round : !llvm.ptr -> i64
    %first = arith.cmpi eq, %li, %c0 : i64
    scf.if %first {
      %d = layout.load %cc, @cc::@delivered : !llvm.ptr -> i64
      layout.store %d, %b, @cc_bbr::@loss_round_delivered : i64, !llvm.ptr
      func.call @save_state(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    layout.store %c1, %b, @cc_bbr::@loss_in_round : i64, !llvm.ptr
    %n = layout.load %b, @cc_bbr::@loss_events : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %b, @cc_bbr::@loss_events : i64, !llvm.ptr
    return
  }

  func.func @bbr_on_lost(%cc: !llvm.ptr, %snap: !llvm.ptr, %size: i64, %app: i1) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c98 = arith.constant 98 : i64
    %c100 = arith.constant 100 : i64
    %mask = arith.constant 4294967295 : i64
    %b = func.call @priv(%cc) : (!llvm.ptr) -> !llvm.ptr
    func.call @note_loss(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    %chk = layout.load %b, @cc_bbr::@check_probe_loss : !llvm.ptr -> i64
    %on = arith.cmpi ne, %chk, %c0 : i64
    scf.if %on {
      %tx32 = layout.load %snap, @cc_snap::@tx_in_flight : !llvm.ptr -> i32
      %tx = arith.extui %tx32 : i32 to i64
      %pl32 = layout.load %snap, @cc_snap::@lost : !llvm.ptr -> i32
      %pl = arith.extui %pl32 : i32 to i64
      %cl = layout.load %cc, @cc::@lost : !llvm.ptr -> i64
      %d0 = arith.subi %cl, %pl : i64
      %lost = arith.andi %d0, %mask : i64
      %hi = func.call @too_high(%cc, %lost, %tx) : (!llvm.ptr, i64, i64) -> i1
      scf.if %hi {
        // InflightAtLoss: where inside P the loss rate crossed 2%.
        %ip = arith.subi %tx, %size : i64
        %lp = arith.subi %lost, %size : i64
        %a = arith.muli %ip, %c2 : i64
        %bb = arith.muli %lp, %c100 : i64
        %num = arith.subi %a, %bb : i64
        %pre = arith.divsi %num, %c98 : i64
        %at0 = arith.addi %ip, %pre : i64
        %at = arith.maxsi %at0, %c0 : i64
        func.call @inflight_too_high(%cc, %b, %at, %app) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
      }
    }
    return
  }

  //===-- per-ACK model updates ---------------------------------------------===//

  func.func private @update_round(%cc: !llvm.ptr, %b: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pd = layout.load %ev, @cc_ack::@prior_delivered : !llvm.ptr -> i64
    %nr = layout.load %b, @cc_bbr::@next_round_delivered : !llvm.ptr -> i64
    %has = layout.load %ev, @cc_ack::@has : !llvm.ptr -> i64
    %h = arith.cmpi ne, %has, %c0 : i64
    %past = arith.cmpi sge, %pd, %nr : i64
    %start = arith.andi %h, %past : i1
    scf.if %start {
      func.call @start_round(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
      %rc = layout.load %b, @cc_bbr::@round_count : !llvm.ptr -> i64
      %rc1 = arith.addi %rc, %c1 : i64
      layout.store %rc1, %b, @cc_bbr::@round_count : i64, !llvm.ptr
      %rs = layout.load %b, @cc_bbr::@rounds_since_probe_up : !llvm.ptr -> i64
      %rs1 = arith.addi %rs, %c1 : i64
      layout.store %rs1, %b, @cc_bbr::@rounds_since_probe_up : i64, !llvm.ptr
    }
    %si = arith.extui %start : i1 to i64
    layout.store %si, %b, @cc_bbr::@round_start : i64, !llvm.ptr
    return
  }

  // UpdateMaxBw (§5.5.5): app-limited samples only when they raise max_bw.
  func.func private @update_max_bw(%cc: !llvm.ptr, %b: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    func.call @update_round(%cc, %b, %ev) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %rate = layout.load %ev, @cc_ack::@rate : !llvm.ptr -> i64
    %app = layout.load %ev, @cc_ack::@app : !llvm.ptr -> i64
    %mb = layout.load %b, @cc_bbr::@max_bw : !llvm.ptr -> i64
    %pos = arith.cmpi sgt, %rate, %c0 : i64
    %ge = arith.cmpi sge, %rate, %mb : i64
    %napp = arith.cmpi eq, %app, %c0 : i64
    %ok = arith.ori %ge, %napp : i1
    %go = arith.andi %pos, %ok : i1
    scf.if %go {
      %f = layout.addr %b, @cc_bbr::@max_bw_f : !llvm.ptr
      %cyc = layout.load %b, @cc_bbr::@cycle_count : !llvm.ptr -> i64
      %neg = arith.subi %c0, %rate : i64
      %m = llvm.call @wmin_update(%f, %c2, %cyc, %neg) : (!llvm.ptr, i64, i64, i64) -> i64
      %v = arith.subi %c0, %m : i64
      layout.store %v, %b, @cc_bbr::@max_bw : i64, !llvm.ptr
    }
    return
  }

  func.func private @update_latest_signals(%cc: !llvm.ptr, %b: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    layout.store %c0, %b, @cc_bbr::@loss_round_start : i64, !llvm.ptr
    %rate = layout.load %ev, @cc_ack::@rate : !llvm.ptr -> i64
    %del = layout.load %ev, @cc_ack::@delivered : !llvm.ptr -> i64
    %bl = layout.load %b, @cc_bbr::@bw_latest : !llvm.ptr -> i64
    %il = layout.load %b, @cc_bbr::@inflight_latest : !llvm.ptr -> i64
    %bl2 = arith.maxsi %bl, %rate : i64
    %il2 = arith.maxsi %il, %del : i64
    layout.store %bl2, %b, @cc_bbr::@bw_latest : i64, !llvm.ptr
    layout.store %il2, %b, @cc_bbr::@inflight_latest : i64, !llvm.ptr
    %pd = layout.load %ev, @cc_ack::@prior_delivered : !llvm.ptr -> i64
    %lrd = layout.load %b, @cc_bbr::@loss_round_delivered : !llvm.ptr -> i64
    %has = layout.load %ev, @cc_ack::@has : !llvm.ptr -> i64
    %h = arith.cmpi ne, %has, %c0 : i64
    %past = arith.cmpi sge, %pd, %lrd : i64
    %st = arith.andi %h, %past : i1
    scf.if %st {
      %d = layout.load %cc, @cc::@delivered : !llvm.ptr -> i64
      layout.store %d, %b, @cc_bbr::@loss_round_delivered : i64, !llvm.ptr
      layout.store %c1, %b, @cc_bbr::@loss_round_start : i64, !llvm.ptr
    }
    return
  }

  func.func private @update_congestion_signals(%cc: !llvm.ptr, %b: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %inf = arith.constant 4611686018427387904 : i64
    func.call @update_max_bw(%cc, %b, %ev) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %lrs = layout.load %b, @cc_bbr::@loss_round_start : !llvm.ptr -> i64
    %go = arith.cmpi ne, %lrs, %c0 : i64
    scf.if %go {
      // AdaptLowerBoundsFromCongestion: not while probing (Startup,
      // REFILL, UP).
      %s = layout.load %b, @cc_bbr::@state : !llvm.ptr -> i64
      %su = arith.cmpi eq, %s, %c0 : i64
      %rf = arith.cmpi eq, %s, %c4 : i64
      %up = arith.cmpi eq, %s, %c5 : i64
      %p1 = arith.ori %su, %rf : i1
      %probing = arith.ori %p1, %up : i1
      %li = layout.load %b, @cc_bbr::@loss_in_round : !llvm.ptr -> i64
      %loss = arith.cmpi ne, %li, %c0 : i64
      %true = arith.constant true
      %np = arith.xori %probing, %true : i1
      %adapt = arith.andi %np, %loss : i1
      scf.if %adapt {
        %bs0 = layout.load %b, @cc_bbr::@bw_shortterm : !llvm.ptr -> i64
        %mb = layout.load %b, @cc_bbr::@max_bw : !llvm.ptr -> i64
        %bsinf = arith.cmpi sge, %bs0, %inf : i64
        %bs = arith.select %bsinf, %mb, %bs0 : i64
        %is0 = layout.load %b, @cc_bbr::@inflight_shortterm : !llvm.ptr -> i64
        %cw = layout.load %cc, @cc::@cwnd : !llvm.ptr -> i64
        %isinf = arith.cmpi sge, %is0, %inf : i64
        %is = arith.select %isinf, %cw, %is0 : i64
        %bl = layout.load %b, @cc_bbr::@bw_latest : !llvm.ptr -> i64
        %il = layout.load %b, @cc_bbr::@inflight_latest : !llvm.ptr -> i64
        %bs7 = func.call @cc_muldiv(%bs, %c7, %c10) : (i64, i64, i64) -> i64
        %is7 = func.call @cc_muldiv(%is, %c7, %c10) : (i64, i64, i64) -> i64
        %nbs = arith.maxsi %bl, %bs7 : i64
        %nis = arith.maxsi %il, %is7 : i64
        layout.store %nbs, %b, @cc_bbr::@bw_shortterm : i64, !llvm.ptr
        layout.store %nis, %b, @cc_bbr::@inflight_shortterm : i64, !llvm.ptr
      }
      layout.store %c0, %b, @cc_bbr::@loss_in_round : i64, !llvm.ptr
    }
    return
  }

  // UpdateACKAggregation (§5.5.9).
  func.func private @update_aggregation(%cc: !llvm.ptr, %b: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %e9 = arith.constant 1000000000 : i64
    %now = layout.load %ev, @cc_ack::@now : !llvm.ptr -> i64
    %start = layout.load %b, @cc_bbr::@extra_start : !llvm.ptr -> i64
    %bw = layout.load %b, @cc_bbr::@bw : !llvm.ptr -> i64
    %iv0 = arith.subi %now, %start : i64
    %iv = arith.maxsi %iv0, %c0 : i64
    %exp0 = func.call @cc_muldiv(%bw, %iv, %e9) : (i64, i64, i64) -> i64
    %ed0 = layout.load %b, @cc_bbr::@extra_delivered : !llvm.ptr -> i64
    %reset = arith.cmpi sle, %ed0, %exp0 : i64
    scf.if %reset {
      layout.store %now, %b, @cc_bbr::@extra_start : i64, !llvm.ptr
    }
    %ed1 = arith.select %reset, %c0, %ed0 : i64
    %exp = arith.select %reset, %c0, %exp0 : i64
    %nw = layout.load %ev, @cc_ack::@newly : !llvm.ptr -> i64
    %ed = arith.addi %ed1, %nw : i64
    layout.store %ed, %b, @cc_bbr::@extra_delivered : i64, !llvm.ptr
    %ex0 = arith.subi %ed, %exp : i64
    %cw = layout.load %cc, @cc::@cwnd : !llvm.ptr -> i64
    %ex = arith.minsi %ex0, %cw : i64
    %full = layout.load %b, @cc_bbr::@full_bw_reached : !llvm.ptr -> i64
    %isfull = arith.cmpi ne, %full, %c0 : i64
    %len = arith.select %isfull, %c10, %c1 : i64
    %f = layout.addr %b, @cc_bbr::@extra_f : !llvm.ptr
    %rc = layout.load %b, @cc_bbr::@round_count : !llvm.ptr -> i64
    %neg = arith.subi %c0, %ex : i64
    %m = llvm.call @wmin_update(%f, %len, %rc, %neg) : (!llvm.ptr, i64, i64, i64) -> i64
    %v = arith.subi %c0, %m : i64
    layout.store %v, %b, @cc_bbr::@extra_acked : i64, !llvm.ptr
    return
  }

  // CheckFullBWReached (§5.3.1.2).
  func.func private @check_full_bw(%b: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %now_f = layout.load %b, @cc_bbr::@full_bw_now : !llvm.ptr -> i64
    %rs = layout.load %b, @cc_bbr::@round_start : !llvm.ptr -> i64
    %app = layout.load %ev, @cc_ack::@app : !llvm.ptr -> i64
    %a = arith.cmpi eq, %now_f, %c0 : i64
    %bb = arith.cmpi ne, %rs, %c0 : i64
    %cc0 = arith.cmpi eq, %app, %c0 : i64
    %ab = arith.andi %a, %bb : i1
    %go = arith.andi %ab, %cc0 : i1
    scf.if %go {
      %rate = layout.load %ev, @cc_ack::@rate : !llvm.ptr -> i64
      %fb = layout.load %b, @cc_bbr::@full_bw : !llvm.ptr -> i64
      %r4 = arith.muli %rate, %c4 : i64
      %f5 = arith.muli %fb, %c5 : i64
      %grew = arith.cmpi sge, %r4, %f5 : i64
      scf.if %grew {
        func.call @reset_full_bw(%b) : (!llvm.ptr) -> ()
        layout.store %rate, %b, @cc_bbr::@full_bw : i64, !llvm.ptr
      } else {
        %n = layout.load %b, @cc_bbr::@full_bw_count : !llvm.ptr -> i64
        %n1 = arith.addi %n, %c1 : i64
        layout.store %n1, %b, @cc_bbr::@full_bw_count : i64, !llvm.ptr
        %full = arith.cmpi sge, %n1, %c3 : i64
        scf.if %full {
          layout.store %c1, %b, @cc_bbr::@full_bw_now : i64, !llvm.ptr
          layout.store %c1, %b, @cc_bbr::@full_bw_reached : i64, !llvm.ptr
        }
      }
    }
    return
  }

  // CheckStartupHighLoss and CheckStartupDone (§5.3.1).
  func.func private @check_startup_done(%cc: !llvm.ptr, %b: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %full = layout.load %b, @cc_bbr::@full_bw_reached : !llvm.ptr -> i64
    %lrs = layout.load %b, @cc_bbr::@loss_round_start : !llvm.ptr -> i64
    %rec = layout.load %ev, @cc_ack::@in_recovery : !llvm.ptr -> i64
    %a = arith.cmpi eq, %full, %c0 : i64
    %bb = arith.cmpi ne, %lrs, %c0 : i64
    %cr = arith.cmpi ne, %rec, %c0 : i64
    %ab = arith.andi %a, %bb : i1
    %cand = arith.andi %ab, %cr : i1
    scf.if %cand {
      %ne = layout.load %b, @cc_bbr::@loss_events : !llvm.ptr -> i64
      %fl = layout.load %cc, @cc::@flags : !llvm.ptr -> i64
      %sb = arith.andi %fl, %c2 : i64
      %sack = arith.cmpi ne, %sb, %c0 : i64
      %few = arith.cmpi slt, %ne, %c6 : i64
      %skip = arith.andi %few, %sack : i1
      %true = arith.constant true
      %enough = arith.xori %skip, %true : i1
      %lost = layout.load %ev, @cc_ack::@rs_lost : !llvm.ptr -> i64
      %tx = layout.load %ev, @cc_ack::@tx_in_flight : !llvm.ptr -> i64
      %hi = func.call @too_high(%cc, %lost, %tx) : (!llvm.ptr, i64, i64) -> i1
      %exit = arith.andi %enough, %hi : i1
      scf.if %exit {
        layout.store %c0, %b, @cc_bbr::@undo_state : i64, !llvm.ptr
        layout.store %c1, %b, @cc_bbr::@full_bw_reached : i64, !llvm.ptr
        %bdp = layout.load %b, @cc_bbr::@bdp : !llvm.ptr -> i64
        %il = layout.load %b, @cc_bbr::@inflight_latest : !llvm.ptr -> i64
        %v = arith.maxsi %bdp, %il : i64
        layout.store %v, %b, @cc_bbr::@inflight_longterm : i64, !llvm.ptr
      }
    }
    %s = layout.load %b, @cc_bbr::@state : !llvm.ptr -> i64
    %su = arith.cmpi eq, %s, %c0 : i64
    %full2 = layout.load %b, @cc_bbr::@full_bw_reached : !llvm.ptr -> i64
    %f2 = arith.cmpi ne, %full2, %c0 : i64
    %drain = arith.andi %su, %f2 : i1
    scf.if %drain {
      %st = arith.constant 1 : i64
      %pg = arith.constant 500 : i64
      %cg = arith.constant 2000 : i64
      func.call @set_gains(%b, %st, %pg, %cg) : (!llvm.ptr, i64, i64, i64) -> ()
      %rc = layout.load %b, @cc_bbr::@round_count : !llvm.ptr -> i64
      layout.store %rc, %b, @cc_bbr::@drain_start_round : i64, !llvm.ptr
    }
    return
  }

  // CheckDrainDone (§5.3.2).
  func.func private @check_drain_done(%cc: !llvm.ptr, %b: !llvm.ptr, %ev: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %k = arith.constant 1000 : i64
    %s = layout.load %b, @cc_bbr::@state : !llvm.ptr -> i64
    %dr = arith.cmpi eq, %s, %c1 : i64
    scf.if %dr {
      %fl = layout.load %ev, @cc_ack::@inflight : !llvm.ptr -> i64
      %tgt = func.call @inflight_gain(%cc, %b, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %low = arith.cmpi sle, %fl, %tgt : i64
      %rc = layout.load %b, @cc_bbr::@round_count : !llvm.ptr -> i64
      %ds = layout.load %b, @cc_bbr::@drain_start_round : !llvm.ptr -> i64
      %ds3 = arith.addi %ds, %c3 : i64
      %long = arith.cmpi sgt, %rc, %ds3 : i64
      %done = arith.ori %low, %long : i1
      scf.if %done {
        func.call @start_down(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
      }
    }
    return
  }

  // ProbeInflightLongtermUpward (§5.3.3.9).
  func.func private @probe_upward(%cc: !llvm.ptr, %b: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %lim = layout.load %ev, @cc_ack::@cwnd_limited : !llvm.ptr -> i64
    %cw = layout.load %cc, @cc::@cwnd : !llvm.ptr -> i64
    %lt = layout.load %b, @cc_bbr::@inflight_longterm : !llvm.ptr -> i64
    %l = arith.cmpi ne, %lim, %c0 : i64
    %full = arith.cmpi sge, %cw, %lt : i64
    %go = arith.andi %l, %full : i1
    scf.if %go {
      %nw = layout.load %ev, @cc_ack::@newly : !llvm.ptr -> i64
      %a0 = layout.load %b, @cc_bbr::@probe_up_acked : !llvm.ptr -> i64
      %a = arith.addi %a0, %nw : i64
      %per = layout.load %b, @cc_bbr::@probe_up_per_inc : !llvm.ptr -> i64
      %enough = arith.cmpi sge, %a, %per : i64
      %rest = scf.if %enough -> (i64) {
        %d = arith.divsi %a, %per : i64
        %used = arith.muli %d, %per : i64
        %r = arith.subi %a, %used : i64
        %mss = layout.load %cc, @cc::@mss : !llvm.ptr -> i64
        %inc = arith.muli %d, %mss : i64
        %nl = arith.addi %lt, %inc : i64
        layout.store %nl, %b, @cc_bbr::@inflight_longterm : i64, !llvm.ptr
        scf.yield %r : i64
      } else {
        scf.yield %a : i64
      }
      layout.store %rest, %b, @cc_bbr::@probe_up_acked : i64, !llvm.ptr
      %rs = layout.load %b, @cc_bbr::@round_start : !llvm.ptr -> i64
      %rsb = arith.cmpi ne, %rs, %c0 : i64
      scf.if %rsb {
        func.call @raise_slope(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
      }
    }
    return
  }

  // AdaptLongTermModel (§5.3.3.9): true when it decided a transition.
  func.func private @adapt_long_term(%cc: !llvm.ptr, %b: !llvm.ptr, %ev: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %inf = arith.constant 4611686018427387904 : i64
    %false = arith.constant false
    %true = arith.constant true
    %stop = layout.load %b, @cc_bbr::@probe_stopping : !llvm.ptr -> i64
    %rs = layout.load %b, @cc_bbr::@round_start : !llvm.ptr -> i64
    %s1 = arith.cmpi ne, %stop, %c0 : i64
    %s2 = arith.cmpi ne, %rs, %c0 : i64
    %ended = arith.andi %s1, %s2 : i1
    %decided = scf.if %ended -> (i1) {
      layout.store %c0, %b, @cc_bbr::@check_probe_loss : i64, !llvm.ptr
      layout.store %c0, %b, @cc_bbr::@probe_stopping : i64, !llvm.ptr
      %pbw = func.call @in_probe_bw(%b) : (!llvm.ptr) -> i1
      %app = layout.load %ev, @cc_ack::@app : !llvm.ptr -> i64
      %napp = arith.cmpi eq, %app, %c0 : i64
      %adv = arith.andi %pbw, %napp : i1
      scf.if %adv {
        %cyc = layout.load %b, @cc_bbr::@cycle_count : !llvm.ptr -> i64
        %cyc1 = arith.addi %cyc, %c1 : i64
        layout.store %cyc1, %b, @cc_bbr::@cycle_count : i64, !llvm.ptr
      }
      %pp = layout.load %b, @cc_bbr::@prev_probe_precautionary : !llvm.ptr -> i64
      %th = layout.load %b, @cc_bbr::@prev_probe_too_high : !llvm.ptr -> i64
      %ppb = arith.cmpi ne, %pp, %c0 : i64
      %nth = arith.cmpi eq, %th, %c0 : i64
      %acc0 = arith.andi %pbw, %ppb : i1
      %acc = arith.andi %acc0, %nth : i1
      scf.if %acc {
        func.call @start_refill(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      scf.yield %acc : i1
    } else {
      scf.yield %false : i1
    }
    %r = scf.if %decided -> (i1) {
      scf.yield %true : i1
    } else {
      %lost = layout.load %ev, @cc_ack::@rs_lost : !llvm.ptr -> i64
      %tx = layout.load %ev, @cc_ack::@tx_in_flight : !llvm.ptr -> i64
      %hi = func.call @too_high(%cc, %lost, %tx) : (!llvm.ptr, i64, i64) -> i1
      %ok = arith.xori %hi, %true : i1
      scf.if %ok {
        %lt = layout.load %b, @cc_bbr::@inflight_longterm : !llvm.ptr -> i64
        %fin = arith.cmpi slt, %lt, %inf : i64
        scf.if %fin {
          %more = arith.cmpi sgt, %tx, %lt : i64
          scf.if %more {
            layout.store %tx, %b, @cc_bbr::@inflight_longterm : i64, !llvm.ptr
          }
          %s = layout.load %b, @cc_bbr::@state : !llvm.ptr -> i64
          %up = arith.cmpi eq, %s, %c5 : i64
          scf.if %up {
            func.call @probe_upward(%cc, %b, %ev) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
          }
        }
      }
      scf.yield %false : i1
    }
    return %r : i1
  }

  // IsTimeToProbeBW (§5.3.3.8.3): starts REFILL when due.
  func.func private @time_to_probe(%cc: !llvm.ptr, %b: !llvm.ptr) -> i1 {
    %c63 = arith.constant 63 : i64
    %now = layout.load %b, @cc_bbr::@now : !llvm.ptr -> i64
    %cs = layout.load %b, @cc_bbr::@cycle_stamp : !llvm.ptr -> i64
    %w = layout.load %b, @cc_bbr::@probe_wait : !llvm.ptr -> i64
    %due = arith.addi %cs, %w : i64
    %late = arith.cmpi sgt, %now, %due : i64
    %ti = func.call @target_inflight(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> i64
    %mss = layout.load %cc, @cc::@mss : !llvm.ptr -> i64
    %reno = arith.divsi %ti, %mss : i64
    %rounds = arith.minsi %reno, %c63 : i64
    %rsp = layout.load %b, @cc_bbr::@rounds_since_probe_up : !llvm.ptr -> i64
    %coex = arith.cmpi sge, %rsp, %rounds : i64
    %go = arith.ori %late, %coex : i1
    scf.if %go {
      func.call @start_refill(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return %go : i1
  }

  // UpdateProbeBWCyclePhase (§5.3.3.9).
  func.func private @update_cycle_phase(%cc: !llvm.ptr, %b: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %k = arith.constant 1000 : i64
    %full = layout.load %b, @cc_bbr::@full_bw_reached : !llvm.ptr -> i64
    %f = arith.cmpi ne, %full, %c0 : i64
    scf.if %f {
      %dec = func.call @adapt_long_term(%cc, %b, %ev) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
      %true = arith.constant true
      %nd = arith.xori %dec, %true : i1
      scf.if %nd {
        %s = layout.load %b, @cc_bbr::@state : !llvm.ptr -> i64
        %si = arith.index_cast %s : i64 to index
        scf.index_switch %si
        case 2 {
          %p = func.call @time_to_probe(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> i1
          %np = arith.xori %p, %true : i1
          scf.if %np {
            // IsTimeToCruise.
            %fl = layout.load %ev, @cc_ack::@inflight : !llvm.ptr -> i64
            %hr = func.call @headroom_inflight(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> i64
            %mb = layout.load %b, @cc_bbr::@max_bw : !llvm.ptr -> i64
            %bd = func.call @bdp_mult_bw(%cc, %b, %mb, %k) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
            %bq = func.call @quantize(%cc, %b, %bd) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            %a = arith.cmpi sle, %fl, %hr : i64
            %bb = arith.cmpi sle, %fl, %bq : i64
            %cruise = arith.andi %a, %bb : i1
            scf.if %cruise {
              func.call @start_cruise(%b) : (!llvm.ptr) -> ()
            }
          }
          scf.yield
        }
        case 3 {
          %p = func.call @time_to_probe(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> i1
          scf.yield
        }
        case 4 {
          %rs = layout.load %b, @cc_bbr::@round_start : !llvm.ptr -> i64
          %r = arith.cmpi ne, %rs, %c0 : i64
          scf.if %r {
            layout.store %c1, %b, @cc_bbr::@check_probe_loss : i64, !llvm.ptr
            %rate = layout.load %ev, @cc_ack::@rate : !llvm.ptr -> i64
            func.call @start_up(%cc, %b, %rate) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          }
          scf.yield
        }
        case 5 {
          // IsTimeToGoDown.
          %th = layout.load %b, @cc_bbr::@prev_probe_too_high : !llvm.ptr -> i64
          %fl = layout.load %ev, @cc_ack::@inflight : !llvm.ptr -> i64
          %lt = layout.load %b, @cc_bbr::@inflight_longterm : !llvm.ptr -> i64
          %thb = arith.cmpi ne, %th, %c0 : i64
          %at = arith.cmpi sge, %fl, %lt : i64
          %prec = arith.andi %thb, %at : i1
          %down = scf.if %prec -> (i1) {
            layout.store %c1, %b, @cc_bbr::@prev_probe_precautionary : i64, !llvm.ptr
            scf.yield %true : i1
          } else {
            %lim = layout.load %ev, @cc_ack::@cwnd_limited : !llvm.ptr -> i64
            %cw = layout.load %cc, @cc::@cwnd : !llvm.ptr -> i64
            %l = arith.cmpi ne, %lim, %c0 : i64
            %capd = arith.cmpi sge, %cw, %lt : i64
            %bound = arith.andi %l, %capd : i1
            %d = scf.if %bound -> (i1) {
              func.call @reset_full_bw(%b) : (!llvm.ptr) -> ()
              %rate = layout.load %ev, @cc_ack::@rate : !llvm.ptr -> i64
              layout.store %rate, %b, @cc_bbr::@full_bw : i64, !llvm.ptr
              %false = arith.constant false
              scf.yield %false : i1
            } else {
              %fn = layout.load %b, @cc_bbr::@full_bw_now : !llvm.ptr -> i64
              %fnb = arith.cmpi ne, %fn, %c0 : i64
              scf.yield %fnb : i1
            }
            scf.yield %d : i1
          }
          scf.if %down {
            layout.store %c0, %b, @cc_bbr::@prev_probe_too_high : i64, !llvm.ptr
            func.call @start_down(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
          }
          scf.yield
        }
        default {
          scf.yield
        }
      }
    }
    return
  }

  func.func private @probe_rtt_cwnd(%cc: !llvm.ptr, %b: !llvm.ptr) -> i64 {
    %g = arith.constant 500 : i64
    %x = func.call @bdp_mult(%cc, %b, %g) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %p = layout.load %b, @cc_bbr::@probe_rtt_cwnd : !llvm.ptr -> i64
    %m = arith.minsi %x, %p : i64
    %mp = func.call @minpipe(%cc) : (!llvm.ptr) -> i64
    %r = arith.maxsi %m, %mp : i64
    return %r : i64
  }

  // CheckProbeRTTDone (§5.3.4.3) and ExitProbeRTT (§5.3.4.4).
  func.func private @probe_rtt_done(%cc: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %d = layout.load %b, @cc_bbr::@probe_rtt_done : !llvm.ptr -> i64
    %now = layout.load %b, @cc_bbr::@now : !llvm.ptr -> i64
    %set = arith.cmpi ne, %d, %c0 : i64
    %past = arith.cmpi sgt, %now, %d : i64
    %go = arith.andi %set, %past : i1
    scf.if %go {
      layout.store %now, %b, @cc_bbr::@min_rtt_stamp : i64, !llvm.ptr
      func.call @restore_cwnd(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @reset_short_term(%b) : (!llvm.ptr) -> ()
      %full = layout.load %b, @cc_bbr::@full_bw_reached : !llvm.ptr -> i64
      %f = arith.cmpi ne, %full, %c0 : i64
      scf.if %f {
        func.call @start_down(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @start_cruise(%b) : (!llvm.ptr) -> ()
      } else {
        func.call @enter_startup(%b) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  // UpdateMinRTT and CheckProbeRTT (§5.3.4.3).
  func.func private @update_min_rtt(%cc: !llvm.ptr, %b: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %win = arith.constant 10000000000 : i64
    %dur = arith.constant 200000000 : i64
    %g = arith.constant 500 : i64
    %pg = arith.constant 1000 : i64
    %now = layout.load %ev, @cc_ack::@now : !llvm.ptr -> i64
    %stamp = layout.load %b, @cc_bbr::@min_rtt_stamp : !llvm.ptr -> i64
    %end = arith.addi %stamp, %win : i64
    %expired = arith.cmpi sgt, %now, %end : i64
    %ei = arith.extui %expired : i1 to i64
    layout.store %ei, %b, @cc_bbr::@min_rtt_expired : i64, !llvm.ptr
    scf.if %expired {
      %pc = func.call @bdp_mult(%cc, %b, %g) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      layout.store %pc, %b, @cc_bbr::@probe_rtt_cwnd : i64, !llvm.ptr
    }
    %rtt = layout.load %ev, @cc_ack::@rtt : !llvm.ptr -> i64
    %mr = layout.load %b, @cc_bbr::@min_rtt : !llvm.ptr -> i64
    %has = arith.cmpi sgt, %rtt, %c0 : i64
    %lower = arith.cmpi slt, %rtt, %mr : i64
    %u0 = arith.ori %lower, %expired : i1
    %upd = arith.andi %has, %u0 : i1
    scf.if %upd {
      layout.store %rtt, %b, @cc_bbr::@min_rtt : i64, !llvm.ptr
      layout.store %now, %b, @cc_bbr::@min_rtt_stamp : i64, !llvm.ptr
    }
    // CheckProbeRTT.
    %s = layout.load %b, @cc_bbr::@state : !llvm.ptr -> i64
    %notprt = arith.cmpi ne, %s, %c6 : i64
    %idle = layout.load %b, @cc_bbr::@idle_restart : !llvm.ptr -> i64
    %noidle = arith.cmpi eq, %idle, %c0 : i64
    %e0 = arith.andi %notprt, %expired : i1
    %enter = arith.andi %e0, %noidle : i1
    scf.if %enter {
      func.call @save_cwnd(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
      %cg = arith.constant 500 : i64
      func.call @set_gains(%b, %c6, %pg, %cg) : (!llvm.ptr, i64, i64, i64) -> ()
      layout.store %c0, %b, @cc_bbr::@probe_rtt_done : i64, !llvm.ptr
      layout.store %c1, %b, @cc_bbr::@probe_stopping : i64, !llvm.ptr
      func.call @start_round(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    %s2 = layout.load %b, @cc_bbr::@state : !llvm.ptr -> i64
    %inprt = arith.cmpi eq, %s2, %c6 : i64
    scf.if %inprt {
      // HandleProbeRTT: low-rate samples here are application-limited.
      %fl = layout.load %ev, @cc_ack::@inflight : !llvm.ptr -> i64
      func.call @cc_rate_app_limited(%cc, %fl) : (!llvm.ptr, i64) -> ()
      %d = layout.load %b, @cc_bbr::@probe_rtt_done : !llvm.ptr -> i64
      %unset = arith.cmpi eq, %d, %c0 : i64
      %pc = func.call @probe_rtt_cwnd(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> i64
      %low = arith.cmpi sle, %fl, %pc : i64
      %arm = arith.andi %unset, %low : i1
      scf.if %arm {
        %t = arith.addi %now, %dur : i64
        layout.store %t, %b, @cc_bbr::@probe_rtt_done : i64, !llvm.ptr
        layout.store %c0, %b, @cc_bbr::@probe_rtt_round_done : i64, !llvm.ptr
        func.call @start_round(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
      } else {
        %set = arith.cmpi ne, %d, %c0 : i64
        scf.if %set {
          %rs = layout.load %b, @cc_bbr::@round_start : !llvm.ptr -> i64
          %rsb = arith.cmpi ne, %rs, %c0 : i64
          scf.if %rsb {
            layout.store %c1, %b, @cc_bbr::@probe_rtt_round_done : i64, !llvm.ptr
          }
          %rd = layout.load %b, @cc_bbr::@probe_rtt_round_done : !llvm.ptr -> i64
          %rdb = arith.cmpi ne, %rd, %c0 : i64
          scf.if %rdb {
            func.call @probe_rtt_done(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
          }
        }
      }
    }
    %del = layout.load %ev, @cc_ack::@delivered : !llvm.ptr -> i64
    %some = arith.cmpi sgt, %del, %c0 : i64
    scf.if %some {
      layout.store %c0, %b, @cc_bbr::@idle_restart : i64, !llvm.ptr
    }
    return
  }

  //===-- control parameters ------------------------------------------------===//

  func.func private @set_pacing_with_gain(%cc: !llvm.ptr, %b: !llvm.ptr, %gain: i64) {
    %c0 = arith.constant 0 : i64
    %c99 = arith.constant 99 : i64
    %k = arith.constant 100000 : i64
    %bw = layout.load %b, @cc_bbr::@bw : !llvm.ptr -> i64
    %g99 = arith.muli %gain, %c99 : i64
    %rate = func.call @cc_muldiv(%bw, %g99, %k) : (i64, i64, i64) -> i64
    %full = layout.load %b, @cc_bbr::@full_bw_reached : !llvm.ptr -> i64
    %cur = layout.load %cc, @cc::@pacing_rate : !llvm.ptr -> i64
    %f = arith.cmpi ne, %full, %c0 : i64
    %more = arith.cmpi sgt, %rate, %cur : i64
    %go0 = arith.ori %f, %more : i1
    %pos = arith.cmpi sgt, %rate, %c0 : i64
    %go = arith.andi %go0, %pos : i1
    scf.if %go {
      layout.store %rate, %cc, @cc::@pacing_rate : i64, !llvm.ptr
    }
    return
  }

  // InitPacingRate (§5.6.2): 2.77 x InitialCwnd / SRTT (1 ms without one)
  // in bytes/s: 2.773e9 x bytes / ns.
  func.func private @init_pacing(%cc: !llvm.ptr, %srtt: i64) {
    %ms = arith.constant 1000000 : i64
    %c0 = arith.constant 0 : i64
    %g = arith.constant 2773000000 : i64
    %iw = layout.load %cc, @cc::@init_cwnd : !llvm.ptr -> i64
    %has = arith.cmpi sgt, %srtt, %c0 : i64
    %rt = arith.select %has, %srtt, %ms : i64
    %r = func.call @cc_muldiv(%iw, %g, %rt) : (i64, i64, i64) -> i64
    layout.store %r, %cc, @cc::@pacing_rate : i64, !llvm.ptr
    return
  }

  func.func private @set_cwnd(%cc: !llvm.ptr, %b: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %inf = arith.constant 4611686018427387904 : i64
    %cmax = arith.constant 2147483648 : i64
    // UpdateMaxInflight.
    %cg = layout.load %b, @cc_bbr::@cwnd_gain : !llvm.ptr -> i64
    %x = func.call @bdp_mult(%cc, %b, %cg) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ea = layout.load %b, @cc_bbr::@extra_acked : !llvm.ptr -> i64
    %x2 = arith.addi %x, %ea : i64
    %mi = func.call @quantize(%cc, %b, %x2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    layout.store %mi, %b, @cc_bbr::@max_inflight : i64, !llvm.ptr
    %cw = layout.load %cc, @cc::@cwnd : !llvm.ptr -> i64
    %nw = layout.load %ev, @cc_ack::@newly : !llvm.ptr -> i64
    %grown = arith.addi %cw, %nw : i64
    %full = layout.load %b, @cc_bbr::@full_bw_reached : !llvm.ptr -> i64
    %f = arith.cmpi ne, %full, %c0 : i64
    %cw1 = scf.if %f -> (i64) {
      %v = arith.minsi %grown, %mi : i64
      scf.yield %v : i64
    } else {
      %below = arith.cmpi slt, %cw, %mi : i64
      %d = layout.load %cc, @cc::@delivered : !llvm.ptr -> i64
      %iw = layout.load %cc, @cc::@init_cwnd : !llvm.ptr -> i64
      %early = arith.cmpi slt, %d, %iw : i64
      %g = arith.ori %below, %early : i1
      %v = arith.select %g, %grown, %cw : i64
      scf.yield %v : i64
    }
    %mp = func.call @minpipe(%cc) : (!llvm.ptr) -> i64
    %cw2 = arith.maxsi %cw1, %mp : i64
    %s = layout.load %b, @cc_bbr::@state : !llvm.ptr -> i64
    %prt = arith.cmpi eq, %s, %c6 : i64
    %cw3 = scf.if %prt -> (i64) {
      %pc = func.call @probe_rtt_cwnd(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> i64
      %v = arith.minsi %cw2, %pc : i64
      scf.yield %v : i64
    } else {
      scf.yield %cw2 : i64
    }
    // BoundCwndForModel (§5.6.4.7).
    %pbw = func.call @in_probe_bw(%b) : (!llvm.ptr) -> i1
    %cruise = arith.cmpi eq, %s, %c3 : i64
    %true = arith.constant true
    %ncr = arith.xori %cruise, %true : i1
    %useLT = arith.andi %pbw, %ncr : i1
    %useHR = arith.ori %prt, %cruise : i1
    %lt = layout.load %b, @cc_bbr::@inflight_longterm : !llvm.ptr -> i64
    %hr = func.call @headroom_inflight(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> i64
    %cap0 = arith.select %useHR, %hr, %inf : i64
    %cap1 = arith.select %useLT, %lt, %cap0 : i64
    %ist = layout.load %b, @cc_bbr::@inflight_shortterm : !llvm.ptr -> i64
    %cap2 = arith.minsi %cap1, %ist : i64
    %cap = arith.maxsi %cap2, %mp : i64
    %cw4 = arith.minsi %cw3, %cap : i64
    %cw5 = arith.minsi %cw4, %cmax : i64
    layout.store %cw5, %cc, @cc::@cwnd : i64, !llvm.ptr
    return
  }

  //===-- interface -------------------------------------------------------===//

  func.func @bbr_init(%cc: !llvm.ptr, %now: i64, %fresh: i1) {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %c1 = arith.constant 1 : i64
    %inf = arith.constant 4611686018427387904 : i64
    %b = func.call @priv(%cc) : (!llvm.ptr) -> !llvm.ptr
    layout.store %now, %b, @cc_bbr::@now : i64, !llvm.ptr
    %f1 = layout.addr %b, @cc_bbr::@max_bw_f : !llvm.ptr
    llvm.call @wmin_reset(%f1, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
    %f2 = layout.addr %b, @cc_bbr::@extra_f : !llvm.ptr
    llvm.call @wmin_reset(%f2, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
    layout.store %inf, %b, @cc_bbr::@min_rtt : i64, !llvm.ptr
    layout.store %now, %b, @cc_bbr::@min_rtt_stamp : i64, !llvm.ptr
    layout.store %inf, %b, @cc_bbr::@probe_rtt_cwnd : i64, !llvm.ptr
    layout.store %m1, %b, @cc_bbr::@undo_state : i64, !llvm.ptr
    layout.store %now, %b, @cc_bbr::@extra_start : i64, !llvm.ptr
    layout.store %inf, %b, @cc_bbr::@inflight_longterm : i64, !llvm.ptr
    layout.store %inf, %b, @cc_bbr::@probe_up_per_inc : i64, !llvm.ptr
    func.call @reset_signals(%b) : (!llvm.ptr) -> ()
    func.call @reset_short_term(%b) : (!llvm.ptr) -> ()
    func.call @reset_full_bw(%b) : (!llvm.ptr) -> ()
    %d = layout.load %cc, @cc::@delivered : !llvm.ptr -> i64
    layout.store %d, %b, @cc_bbr::@next_round_delivered : i64, !llvm.ptr
    func.call @init_pacing(%cc, %c0) : (!llvm.ptr, i64) -> ()
    %mss = layout.load %cc, @cc::@mss : !llvm.ptr -> i64
    %q = arith.shli %mss, %c1 : i64
    layout.store %q, %b, @cc_bbr::@send_quantum : i64, !llvm.ptr
    func.call @enter_startup(%b) : (!llvm.ptr) -> ()
    return
  }

  // UpdateOnACK (§5.2.3).
  func.func @bbr_on_ack(%cc: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ms = arith.constant 1000 : i64
    %q64 = arith.constant 65536 : i64
    %b = func.call @priv(%cc) : (!llvm.ptr) -> !llvm.ptr
    %now = layout.load %ev, @cc_ack::@now : !llvm.ptr -> i64
    layout.store %now, %b, @cc_bbr::@now : i64, !llvm.ptr
    // Leaving loss recovery restores the last known good cwnd (§5.6.4.4).
    %was = layout.load %b, @cc_bbr::@was_recovery : !llvm.ptr -> i64
    %rec = layout.load %ev, @cc_ack::@in_recovery : !llvm.ptr -> i64
    %w = arith.cmpi ne, %was, %c0 : i64
    %nr = arith.cmpi eq, %rec, %c0 : i64
    %left = arith.andi %w, %nr : i1
    scf.if %left {
      func.call @restore_cwnd(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    layout.store %rec, %b, @cc_bbr::@was_recovery : i64, !llvm.ptr
    // The first RTT sample re-bases the initial pacing rate.
    %pi = layout.load %b, @cc_bbr::@pace_inited : !llvm.ptr -> i64
    %srtt = layout.load %ev, @cc_ack::@srtt : !llvm.ptr -> i64
    %rtt = layout.load %ev, @cc_ack::@rtt : !llvm.ptr -> i64
    %np = arith.cmpi eq, %pi, %c0 : i64
    %hr = arith.cmpi sgt, %rtt, %c0 : i64
    %hs = arith.cmpi sgt, %srtt, %c0 : i64
    %ip0 = arith.andi %np, %hr : i1
    %ip = arith.andi %ip0, %hs : i1
    scf.if %ip {
      layout.store %c1, %b, @cc_bbr::@pace_inited : i64, !llvm.ptr
      %full = layout.load %b, @cc_bbr::@full_bw_reached : !llvm.ptr -> i64
      %nf = arith.cmpi eq, %full, %c0 : i64
      scf.if %nf {
        func.call @init_pacing(%cc, %srtt) : (!llvm.ptr, i64) -> ()
      }
    }
    %has = layout.load %ev, @cc_ack::@has : !llvm.ptr -> i64
    %go = arith.cmpi ne, %has, %c0 : i64
    scf.if %go {
      func.call @update_latest_signals(%cc, %b, %ev) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      func.call @update_congestion_signals(%cc, %b, %ev) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      func.call @update_aggregation(%cc, %b, %ev) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      func.call @check_full_bw(%b, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @check_startup_done(%cc, %b, %ev) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      func.call @check_drain_done(%cc, %b, %ev) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      func.call @update_cycle_phase(%cc, %b, %ev) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      func.call @update_min_rtt(%cc, %b, %ev) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      // AdvanceLatestDeliverySignals.
      %lrs = layout.load %b, @cc_bbr::@loss_round_start : !llvm.ptr -> i64
      %lrsb = arith.cmpi ne, %lrs, %c0 : i64
      scf.if %lrsb {
        %rate = layout.load %ev, @cc_ack::@rate : !llvm.ptr -> i64
        %del = layout.load %ev, @cc_ack::@delivered : !llvm.ptr -> i64
        layout.store %rate, %b, @cc_bbr::@bw_latest : i64, !llvm.ptr
        layout.store %del, %b, @cc_bbr::@inflight_latest : i64, !llvm.ptr
        layout.store %c0, %b, @cc_bbr::@loss_events : i64, !llvm.ptr
      }
      // BoundBWForModel.
      %mb = layout.load %b, @cc_bbr::@max_bw : !llvm.ptr -> i64
      %bs = layout.load %b, @cc_bbr::@bw_shortterm : !llvm.ptr -> i64
      %bw = arith.minsi %mb, %bs : i64
      layout.store %bw, %b, @cc_bbr::@bw : i64, !llvm.ptr
      // SetPacingRate, SetSendQuantum, SetCwnd.
      %pg = layout.load %b, @cc_bbr::@pacing_gain : !llvm.ptr -> i64
      func.call @set_pacing_with_gain(%cc, %b, %pg) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %pr = layout.load %cc, @cc::@pacing_rate : !llvm.ptr -> i64
      %q0 = arith.divui %pr, %ms : i64
      %q1 = arith.minsi %q0, %q64 : i64
      %mss = layout.load %cc, @cc::@mss : !llvm.ptr -> i64
      %two = arith.shli %mss, %c1 : i64
      %q = arith.maxsi %q1, %two : i64
      layout.store %q, %b, @cc_bbr::@send_quantum : i64, !llvm.ptr
      func.call @set_cwnd(%cc, %b, %ev) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // OnEnterFastRecovery (§5.6.4.4).
  func.func @bbr_on_congestion(%cc: !llvm.ptr, %now: i64, %inflight: i64) {
    %c1 = arith.constant 1 : i64
    %b = func.call @priv(%cc) : (!llvm.ptr) -> !llvm.ptr
    layout.store %now, %b, @cc_bbr::@now : i64, !llvm.ptr
    func.call @save_state(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    layout.store %c1, %b, @cc_bbr::@was_recovery : i64, !llvm.ptr
    return
  }

  // CE marks count as congestion (§3.7): a loss event of the round and,
  // while probing, inflight too high at the current flight.
  func.func @bbr_on_ecn(%cc: !llvm.ptr, %now: i64, %inflight: i64) {
    %c0 = arith.constant 0 : i64
    %b = func.call @priv(%cc) : (!llvm.ptr) -> !llvm.ptr
    layout.store %now, %b, @cc_bbr::@now : i64, !llvm.ptr
    func.call @note_loss(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    %chk = layout.load %b, @cc_bbr::@check_probe_loss : !llvm.ptr -> i64
    %on = arith.cmpi ne, %chk, %c0 : i64
    scf.if %on {
      %f = arith.constant false
      func.call @inflight_too_high(%cc, %b, %inflight, %f) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    }
    return
  }

  // OnEnterRTO (§5.6.4.4): every unacknowledged packet is lost, so the
  // flight that remains is empty and cwnd allows one packet.
  func.func @bbr_on_rto(%cc: !llvm.ptr, %inflight: i64) {
    %c1 = arith.constant 1 : i64
    %b = func.call @priv(%cc) : (!llvm.ptr) -> !llvm.ptr
    func.call @save_cwnd(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @save_state(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    layout.store %c1, %b, @cc_bbr::@was_recovery : i64, !llvm.ptr
    %mss = layout.load %cc, @cc::@mss : !llvm.ptr -> i64
    layout.store %mss, %cc, @cc::@cwnd : i64, !llvm.ptr
    return
  }

  // HandleRestartFromIdle (§5.4.1).
  func.func @bbr_on_restart(%cc: !llvm.ptr, %now: i64) {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %g = arith.constant 1000 : i64
    %b = func.call @priv(%cc) : (!llvm.ptr) -> !llvm.ptr
    layout.store %now, %b, @cc_bbr::@now : i64, !llvm.ptr
    layout.store %c1, %b, @cc_bbr::@idle_restart : i64, !llvm.ptr
    layout.store %now, %b, @cc_bbr::@extra_start : i64, !llvm.ptr
    %pbw = func.call @in_probe_bw(%b) : (!llvm.ptr) -> i1
    scf.if %pbw {
      func.call @set_pacing_with_gain(%cc, %b, %g) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    } else {
      %s = layout.load %b, @cc_bbr::@state : !llvm.ptr -> i64
      %prt = arith.cmpi eq, %s, %c6 : i64
      scf.if %prt {
        func.call @probe_rtt_done(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
      }
    }
    return
  }

  // HandleSpuriousLossDetection (§5.5.11.2).
  func.func @bbr_undo(%cc: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %m1 = arith.constant -1 : i64
    %b = func.call @priv(%cc) : (!llvm.ptr) -> !llvm.ptr
    func.call @restore_cwnd(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    layout.store %c0, %b, @cc_bbr::@loss_in_round : i64, !llvm.ptr
    layout.store %c0, %b, @cc_bbr::@loss_events : i64, !llvm.ptr
    layout.store %c0, %b, @cc_bbr::@was_recovery : i64, !llvm.ptr
    func.call @reset_full_bw(%b) : (!llvm.ptr) -> ()
    %bs = layout.load %b, @cc_bbr::@bw_shortterm : !llvm.ptr -> i64
    %ubs = layout.load %b, @cc_bbr::@undo_bw_shortterm : !llvm.ptr -> i64
    %v1 = arith.maxsi %bs, %ubs : i64
    layout.store %v1, %b, @cc_bbr::@bw_shortterm : i64, !llvm.ptr
    %is = layout.load %b, @cc_bbr::@inflight_shortterm : !llvm.ptr -> i64
    %uis = layout.load %b, @cc_bbr::@undo_inflight_shortterm : !llvm.ptr -> i64
    %v2 = arith.maxsi %is, %uis : i64
    layout.store %v2, %b, @cc_bbr::@inflight_shortterm : i64, !llvm.ptr
    %il = layout.load %b, @cc_bbr::@inflight_longterm : !llvm.ptr -> i64
    %uil = layout.load %b, @cc_bbr::@undo_inflight_longterm : !llvm.ptr -> i64
    %v3 = arith.maxsi %il, %uil : i64
    layout.store %v3, %b, @cc_bbr::@inflight_longterm : i64, !llvm.ptr
    %us = layout.load %b, @cc_bbr::@undo_state : !llvm.ptr -> i64
    %s = layout.load %b, @cc_bbr::@state : !llvm.ptr -> i64
    %notprt = arith.cmpi ne, %s, %c6 : i64
    %u_su = arith.cmpi eq, %us, %c0 : i64
    %s_su = arith.cmpi eq, %s, %c0 : i64
    %true = arith.constant true
    %ns_su = arith.xori %s_su, %true : i1
    %back_su = arith.andi %u_su, %ns_su : i1
    scf.if %back_su {
      layout.store %c0, %b, @cc_bbr::@full_bw_reached : i64, !llvm.ptr
      scf.if %notprt {
        func.call @enter_startup(%b) : (!llvm.ptr) -> ()
      }
    } else {
      %u_up = arith.cmpi eq, %us, %c5 : i64
      %s_up = arith.cmpi eq, %s, %c5 : i64
      %ns_up = arith.xori %s_up, %true : i1
      %b0 = arith.andi %u_up, %ns_up : i1
      %back_up = arith.andi %b0, %notprt : i1
      scf.if %back_up {
        func.call @start_refill(%cc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
      }
    }
    layout.store %m1, %b, @cc_bbr::@undo_state : i64, !llvm.ptr
    return
  }

  // 0: max_bw (bytes/s), 1: min_rtt (ns, 0 before a sample), 2: state.
  func.func @bbr_detail(%cc: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %inf = arith.constant 4611686018427387904 : i64
    %b = func.call @priv(%cc) : (!llvm.ptr) -> !llvm.ptr
    %mb = layout.load %b, @cc_bbr::@max_bw : !llvm.ptr -> i64
    %mr0 = layout.load %b, @cc_bbr::@min_rtt : !llvm.ptr -> i64
    %none = arith.cmpi sge, %mr0, %inf : i64
    %mr = arith.select %none, %c0, %mr0 : i64
    %s = layout.load %b, @cc_bbr::@state : !llvm.ptr -> i64
    %is0 = arith.cmpi eq, %k, %c0 : i64
    %is1 = arith.cmpi eq, %k, %c1 : i64
    %a = arith.select %is1, %mr, %s : i64
    %r = arith.select %is0, %mb, %a : i64
    return %r : i64
  }
}
