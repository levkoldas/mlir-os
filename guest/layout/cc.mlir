// Congestion-control records shared by TCP and QUIC (guest/net/cc.mlir
// and the controllers guest/net/cc_{cubic,reno,bbr,vegas,ledbat}.mlir).
// Field meanings are documented in guest/net/cc.mlir.
module {
  // Controller ids (cc_by_name / cc_name; the order of the dispatch
  // switches in net/cc.mlir).
  layout.const @CC_CUBIC = 0
  layout.const @CC_RENO = 1
  layout.const @CC_BBR = 2
  layout.const @CC_VEGAS = 3
  layout.const @CC_LEDBAT = 4
  layout.const @CC_COUNT = 5
  // cc_init flags.
  layout.const @CC_TCP = 1
  layout.const @CC_SACK = 2
  // Private state block of every controller (@cc::@priv): the largest of
  // @cc_cubic, @cc_reno, @cc_bbr, @cc_vegas and @cc_ledbat
  // (test_cc_priv_fits checks it).
  layout.const @CC_PRIV_BYTES = 528

  // Per-connection controller state, two cache lines: the control outputs
  // and the delivery-rate sampler's connection state (C.* of
  // draft-cheng-iccrg-delivery-rate-estimation).
  layout.struct @cc expect_size 128 {
    layout.field @id : i64
    layout.field @cwnd : i64            // bytes
    layout.field @ssthresh : i64        // bytes
    layout.field @mss : i64
    layout.field @pacing_rate : i64     // bytes/s set by the controller, 0 none
    layout.field @recovery_start : i64  // ns
    layout.field @abc : i64             // slow-start increase limit per ACK (0 none)
    layout.field @priv : !llvm.ptr      // CC_PRIV_BYTES of controller state
    layout.field @delivered : i64       // C.delivered
    layout.field @delivered_time : i64  // C.delivered_time
    layout.field @first_sent_time : i64 // C.first_send_time
    layout.field @app_limited : i64     // C.app_limited (0 none)
    layout.field @lost : i64            // C.lost (bytes ever marked lost)
    layout.field @init_cwnd : i64       // C.InitialCwnd
    layout.field @flags : i64           // CC_TCP, CC_SACK
    layout.field @rsv : i64
  }

  // Per-packet snapshot taken at transmission (P.*); the app-limited bit
  // lives in the transport's record flags.
  layout.struct @cc_snap expect_size 32 {
    layout.field @delivered : i64       // P.delivered
    layout.field @delivered_time : i64  // P.delivered_time
    layout.field @first_sent_time : i64 // P.first_send_time
    layout.field @tx_in_flight : i32    // P.tx_in_flight (bytes, includes P)
    layout.field @lost : i32            // P.lost (low 32 bits of C.lost)
  }

  // One acknowledgement as the controllers see it (built on the caller's
  // stack by cc_ack_begin, the transport and the rate sampler).
  layout.struct @cc_ack expect_size 192 {
    layout.field @now : i64
    layout.field @acked : i64           // bytes for window growth
    layout.field @newly : i64           // bytes newly delivered (cumulative or selective)
    layout.field @rtt : i64             // RTT sample of this ACK (ns, 0 none)
    layout.field @srtt : i64
    layout.field @min_rtt : i64
    layout.field @inflight : i64        // bytes in flight after the ACK
    layout.field @cwnd_limited : i64
    layout.field @hold : i64            // fast recovery holds the window
    layout.field @in_recovery : i64     // any loss recovery
    // Rate sample (RS.*).
    layout.field @has : i64
    layout.field @prior_delivered : i64
    layout.field @prior_time : i64
    layout.field @send_elapsed : i64
    layout.field @ack_elapsed : i64
    layout.field @app : i64             // RS.is_app_limited
    layout.field @newest_sent : i64     // send time of the newest delivered packet
    layout.field @newest_id : i64
    layout.field @tx_in_flight : i64
    layout.field @rs_lost : i64         // C.lost - P.lost of the newest packet
    layout.field @delivered : i64       // RS.delivered
    layout.field @interval : i64        // RS.interval (ns)
    layout.field @rate : i64            // RS.delivery_rate (bytes/s, 0 none)
    layout.field @rsv : i64
  }

  // CUBIC (RFC 9438), net/cc_cubic.mlir; `saved` holds the state taken
  // before a reduction that may prove spurious (RFC 4015).
  layout.struct @cc_cubic_state expect_size 72 {
    layout.field @w_max : i64
    layout.field @k_ns : i64
    layout.field @epoch : i64           // epoch start ns, -1 none
    layout.field @cwnd_epoch : i64
    layout.field @origin : i64          // W_cubic at t = K
    layout.field @w_est : i64
    layout.field @w_est_rem : i64
    layout.field @grow_rem : i64
    layout.field @cwnd_prior : i64
  }
  layout.struct @cc_cubic expect_size 144 {
    layout.field @s : @cc_cubic_state
    layout.field @saved : @cc_cubic_state
  }

  // NewReno (RFC 5681, RFC 6582), net/cc_reno.mlir.
  layout.struct @cc_reno expect_size 8 {
    layout.field @ca_acked : i64        // RFC 3465 §2.1 bytes_acked
  }

  // BBR (draft-ietf-ccwg-bbr-07), net/cc_bbr.mlir; gains in 1/1000,
  // INF = 2^62.
  layout.struct @cc_bbr expect_size 528 {
    layout.field @state : i64
    layout.field @pacing_gain : i64
    layout.field @cwnd_gain : i64
    layout.field @round_count : i64
    layout.field @round_start : i64
    layout.field @next_round_delivered : i64
    layout.field @idle_restart : i64
    layout.field @drain_start_round : i64
    layout.field @max_bw_f : @winmin    // -bw by cycle_count
    layout.field @cycle_count : i64
    layout.field @max_bw : i64
    layout.field @bw : i64
    layout.field @bw_shortterm : i64
    layout.field @bw_latest : i64
    layout.field @inflight_latest : i64
    layout.field @inflight_shortterm : i64
    layout.field @inflight_longterm : i64
    layout.field @max_inflight : i64
    layout.field @bdp : i64
    layout.field @extra_f : @winmin     // -extra_acked by round_count
    layout.field @extra_acked : i64
    layout.field @extra_start : i64
    layout.field @extra_delivered : i64
    layout.field @full_bw_reached : i64
    layout.field @full_bw_now : i64
    layout.field @full_bw : i64
    layout.field @full_bw_count : i64
    layout.field @loss_round_delivered : i64
    layout.field @loss_round_start : i64
    layout.field @loss_in_round : i64
    layout.field @loss_events : i64
    layout.field @min_rtt : i64
    layout.field @min_rtt_stamp : i64
    layout.field @min_rtt_expired : i64
    layout.field @probe_rtt_done : i64
    layout.field @probe_rtt_round_done : i64
    layout.field @probe_rtt_cwnd : i64
    layout.field @prior_cwnd : i64
    layout.field @undo_state : i64
    layout.field @undo_bw_shortterm : i64
    layout.field @undo_inflight_shortterm : i64
    layout.field @undo_inflight_longterm : i64
    layout.field @check_probe_loss : i64
    layout.field @prev_probe_too_high : i64
    layout.field @prev_probe_precautionary : i64
    layout.field @probe_stopping : i64
    layout.field @probe_up_acked : i64
    layout.field @probe_up_per_inc : i64
    layout.field @probe_up_rounds : i64
    layout.field @rounds_since_probe_up : i64
    layout.field @probe_wait : i64
    layout.field @cycle_stamp : i64
    layout.field @send_quantum : i64
    layout.field @was_recovery : i64
    layout.field @now : i64             // time of the latest event
    layout.field @pace_inited : i64     // initial pacing rate re-based on SRTT
  }

  // Vegas (Brakmo & Peterson 1995), net/cc_vegas.mlir.
  layout.struct @cc_vegas expect_size 64 {
    layout.field @base_rtt : i64        // minimum RTT of the connection (0 none)
    layout.field @round_min : i64       // minimum RTT of the current round
    layout.field @samples : i64         // RTT samples in the round
    layout.field @next_round : i64      // C.delivered that ends the round
    layout.field @ss_grow : i64         // slow start: this round grows
    layout.field @ca_acked : i64
    layout.field @round_count : i64
    layout.field @diff : i64            // the last Diff (bytes)
  }

  // LEDBAT++ (RFC 6817, draft-irtf-iccrg-ledbat-plus-plus), net/cc_ledbat.mlir.
  layout.struct @cc_ledbat expect_size 168 {
    layout.field @base_f : @winmin      // base delay: 10-minute minimum RTT
    layout.field @cur : i64 count 4     // last 4 RTT samples (current delay filter)
    layout.field @ncur : i64
    layout.field @initial_ss : i64      // still in the initial slow start
    layout.field @phase : i64           // 0 normal, 1 slowdown frozen, 2 slowdown ramp, 3 initial slowdown pending
    layout.field @phase_round : i64     // round count when the frozen phase ends
    layout.field @slowdown_start : i64  // ns
    layout.field @next_slowdown : i64   // ns, 0 none scheduled
    layout.field @round_count : i64
    layout.field @next_round : i64
    layout.field @grow_rem : i64        // carried increase numerator
    layout.field @base : i64            // base delay (ns), INF none
    layout.field @queue : i64           // queuing delay (ns)
  }
}
