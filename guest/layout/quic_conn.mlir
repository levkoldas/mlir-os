// QUIC connection records (net/quic/conn.mlir, recv.mlir, send.mlir,
// recovery.mlir, api.mlir).
module {
  // One of our connection IDs (RFC 9000 §5.1).
  layout.struct @quic_our_cid expect_size 32 {
    layout.field @seq : i64  // -1 free
    layout.field @id : i8 count 8
    layout.field @reset_token : i8 count 16
  }

  // One of the peer's connection IDs with its stateless reset token.
  layout.struct @quic_peer_cid expect_size 64 {
    layout.field @seq : i64  // -1 free
    layout.field @len : i64
    layout.field @id : i8 count 20
    layout.field @reset_token : i8 count 16
    layout.field @token_known : i64
  }

  // Packet number space (RFC 9000 §12.3; RFC 9002 §A.2).
  layout.struct @quic_pn_space expect_size 152 {
    layout.field @next_pn : i64
    layout.field @largest_acked : i64  // -1 none
    layout.field @largest_rcvd : i64  // -1 none
    layout.field @largest_rcvd_time : i64
    layout.field @unacked_eliciting : i64  // ack-eliciting packets not yet acknowledged
    layout.field @ack_deadline : i64  // 0 none
    layout.field @last_eliciting_sent : i64
    layout.field @loss_time : i64  // 0 none
    layout.field @ring : !llvm.ptr  // sent-packet ring (net/quic/recovery.mlir)
    layout.field @ring_slots : i64
    layout.field @lowest_tracked : i64
    layout.field @crypto : !llvm.ptr  // CRYPTO stream
    layout.field @eliciting_in_flight : i64
    layout.field @keys_discarded : i64
    layout.field @rkeys : !llvm.ptr  // QUIC_KEYS_BYTES, null none
    layout.field @wkeys : !llvm.ptr
    layout.field @pto_probes : i64
    layout.field @rcvd : !llvm.ptr  // received packet numbers: rangetree, 64 ranges, RT_DROP
    layout.field @rcvd_floor : i64  // packet numbers below it count as received (dropped ranges)
  }

  // ECN feedback per packet number space (RFC 9000 §13.4.2).
  layout.struct @quic_ecn_counts expect_size 32 {
    layout.field @peer_ect0 : i64
    layout.field @peer_ect1 : i64
    layout.field @peer_ce : i64
    layout.field @ect0_sent : i64
  }

  // DATAGRAM queues (RFC 9221) of a connection: received payloads waiting
  // for quic_conn_datagram_recv and payloads waiting for a 1-RTT packet;
  // rings of 8 heap copies each, the oldest received one dropped when full.
  layout.struct @quic_dgq expect_size 288 {
    layout.field @rx_head : i64
    layout.field @rx_count : i64
    layout.field @rx : !llvm.ptr count 8
    layout.field @rx_len : i64 count 8
    layout.field @tx_head : i64
    layout.field @tx_count : i64
    layout.field @tx : !llvm.ptr count 8
    layout.field @tx_len : i64 count 8
  }

  // QUIC connection (net/quic/conn.mlir; i64 unless noted).
  layout.struct @quic_conn expect_size 3952 {
    layout.field @ep : !llvm.ptr
    layout.field @is_server : i64
    layout.field @state : i64  // 0 handshake, 1 complete, 2 confirmed, 3 closing, 4 draining, 5 closed
    layout.field @tls : !llvm.ptr  // TLS handshake
    layout.field @tls_cfg : !llvm.ptr  // the endpoint's TLS snapshot, one reference (quic_ep_tls_cfg)
    layout.field @app : !llvm.ptr
    layout.field @peer_addr : i8 count 16
    layout.field @peer_port : i64
    layout.field @next : !llvm.ptr  // the shard's connection list link
    layout.field @now : i64
    layout.field @shard : !llvm.ptr  // owning @quic_shard (net/quic/endpoint.mlir)
    layout.field @cid_map : !llvm.ptr  // the shard's ID map once linked (net/quic/conn_paths.mlir), else null
    layout.field @our_cids : @quic_our_cid count 4
    layout.field @next_seq : i64
    layout.field @ncid_pending : i64  // NEW_CONNECTION_ID to send (slot bits)
    layout.field @peer_cids : @quic_peer_cid count 4
    layout.field @peer_slot : i64
    layout.field @retire_seqs : i64 count 8  // RETIRE_CONNECTION_ID to send
    layout.field @retire_count : i64
    layout.field @odcid_len : i64
    layout.field @odcid : i8 count 20
    layout.field @peer_iscid_len : i64
    layout.field @peer_iscid : i8 count 20
    layout.field @retire_prior_to : i64
    layout.field @peer_retired : i64 count 8  // peer ID sequence numbers we retired (ring, -1 none)
    layout.field @peer_retired_n : i64
    layout.field @spaces : @quic_pn_space count 3
    layout.field @rphase : i64  // read key phase
    layout.field @wphase : i64
    layout.field @next_rkeys : !llvm.ptr
    layout.field @prev_rkeys : !llvm.ptr
    layout.field @prev_expiry : i64
    layout.field @wphase_first_pn : i64
    layout.field @rphase_first_pn : i64  // -1 none
    layout.field @key_updates : i64
    layout.field @rtt_latest : i64
    layout.field @rtt_smoothed : i64
    layout.field @rttvar : i64
    layout.field @rtt_min : i64
    layout.field @rtt_has_sample : i64
    layout.field @rtt_first_time : i64
    layout.field @cc : @cc  // congestion controller (net/cc.mlir)
    layout.field @in_flight : i64
    layout.field @pto_count : i64
    layout.field @loss_timer : i64  // 0 none
    layout.field @loss_timer_space : i64
    layout.field @pkts_sent : i64
    layout.field @pkts_lost : i64
    layout.field @ptos : i64
    layout.field @cong_events : i64
    layout.field @pkts_rcvd : i64
    layout.field @blocked_sent : i64
    layout.field @stream_bytes_sent : i64
    layout.field @dgrams_sent : i64
    layout.field @persistent_cong : i64
    layout.field @undecryptable : i64
    layout.field @auth_failures : i64  // packets that failed AEAD authentication (RFC 9001 §6.6)
    layout.field @dgram_local : i64  // our max_datagram_frame_size (RFC 9221 §3; 0: DATAGRAM not accepted)
    layout.field @peer_dgram : i64  // the peer's max_datagram_frame_size (0: it accepts none)
    layout.field @dgq : !llvm.ptr  // @quic_dgq | null (allocated on first use)
    layout.field @dgrams_rcvd : i64
    layout.field @dgram_frames_sent : i64
    layout.field @dgrams_dropped : i64  // received datagrams dropped from a full queue
    layout.field @peer_max_data : i64
    layout.field @stream_sent : i64
    layout.field @max_data : i64
    layout.field @rcvd_highest : i64  // sum of the streams' highest received offsets
    layout.field @bytes_read : i64
    layout.field @max_data_pending : i64
    layout.field @conn_window : i64
    layout.field @stream_window : i64
    layout.field @peer_msd_bidi_local : i64
    layout.field @peer_msd_bidi_remote : i64
    layout.field @peer_msd_uni : i64
    layout.field @peer_max_bidi : i64
    layout.field @peer_max_uni : i64
    layout.field @local_bidi_opened : i64
    layout.field @local_uni_opened : i64
    layout.field @max_bidi : i64
    layout.field @max_uni : i64
    layout.field @peer_bidi_opened : i64
    layout.field @peer_uni_opened : i64
    layout.field @max_streams_pending : i64  // bit 0 bidi, bit 1 uni
    layout.field @data_blocked_at : i64  // -1 none
    layout.field @streams : @tinymap  // stream id -> quic_stream
    layout.field @rr_cursor : i64
    layout.field @peer_idle_ms : i64
    layout.field @peer_max_udp : i64
    layout.field @peer_ack_delay_exp : i64
    layout.field @peer_cid_limit : i64
    layout.field @peer_max_ack_delay : i64
    layout.field @peer_params_rcvd : i64
    layout.field @tp_len : i64  // our transport parameters (tp)
    layout.field @idle_ms : i64
    layout.field @last_activity : i64
    layout.field @close_deadline : i64
    layout.field @close_pending : i64
    layout.field @close_code : i64
    layout.field @close_app : i64
    layout.field @close_frame : i64
    layout.field @reason_len : i64
    layout.field @reason : i8 count 64
    layout.field @hs_done_pending : i64
    layout.field @confirmed : i64
    layout.field @validated : i64
    layout.field @bytes_rcvd : i64
    layout.field @bytes_sent : i64
    layout.field @resp_pending : i64  // PATH_RESPONSE to send
    layout.field @resp_data : i8 count 8
    layout.field @established_done : i64
    layout.field @closed_done : i64
    layout.field @closed_code : i64
    layout.field @closed_app : i64
    layout.field @server_seen : i64
    layout.field @eliciting_since_rx : i64
    layout.field @max_dgram : i64  // the path's validated datagram size (PLPMTU): 1200, raised by DPLPMTUD
    layout.field @pmtu_state : i64  // 0 not started, 1 searching, 2 search done (net/quic/conn_paths.mlir)
    layout.field @pmtu_lo : i64  // largest size acknowledged on this path
    layout.field @pmtu_hi : i64  // smallest size known to fail (ceiling + 1 at first)
    layout.field @pmtu_size : i64  // the size probed next / in flight
    layout.field @pmtu_out : i64  // 1 while a probe is in flight
    layout.field @pmtu_fails : i64  // probes of pmtu_size lost in a row
    layout.field @pmtu_next : i64  // search done: when to search again (PMTU_RAISE_TIMER)
    layout.field @pmtu_big_lost : i64  // packets above 1200 bytes lost since one was acknowledged
    layout.field @pmtu_black_holes : i64  // black holes detected (back to 1200 bytes)
    layout.field @sock_slot : i64
    layout.field @alt : i64  // 0 none, 1 candidate we probe, 2 previous path
    layout.field @alt_slot : i64
    layout.field @alt_addr : i8 count 16
    layout.field @alt_port : i64
    layout.field @alt_peer_slot : i64  // -1 the current one
    layout.field @chal_hist : i8 count 64  // the last 8 PATH_CHALLENGE payloads (net/quic/conn_paths.mlir)
    layout.field @chal_n : i64  // payloads drawn for the current validation
    layout.field @chal_target : i64  // 0 none, 1 current path, 2 alternative
    layout.field @chal_pending : i64
    layout.field @chal_deadline : i64
    layout.field @chal_next : i64
    layout.field @oresp_pending : i64  // PATH_RESPONSE for another path
    layout.field @oresp_slot : i64
    layout.field @oresp_addr : i8 count 16
    layout.field @oresp_port : i64
    layout.field @oresp_data : i8 count 8
    layout.field @ecn_state : i64  // 0 testing, 1 unknown, 2 capable, 3 failed
    layout.field @ecn_test_sent : i64
    layout.field @ecn : @quic_ecn_counts count 3
    layout.field @ecn_rcvd : @quic_ecn_cnt count 3
    layout.field @ce_events : i64
    layout.field @pace_tokens : i64
    layout.field @pace_time : i64
    layout.field @pace_release : i64  // 0 none
    layout.field @pace_delays : i64
    layout.field @retry : i64
    layout.field @retry_scid_len : i64
    layout.field @retry_scid : i8 count 20
    layout.field @token_len : i64
    layout.field @token : !llvm.ptr
    layout.field @sodcid_len : i64  // server: original_destination_connection_id
    layout.field @sodcid : i8 count 20
    layout.field @new_token_pending : i64
    layout.field @zrtt : i64  // 0 none, 1 offered, 2 accepted, 3 rejected
    layout.field @zrtt_keys : !llvm.ptr
    layout.field @zrtt_packets : i64
    layout.field @zrtt_discard : i64
    layout.field @reset_rcvd : i64
    layout.field @peer_no_migration : i64
    layout.field @pref_present : i64
    layout.field @pref_addr : i8 count 16
    layout.field @pref_port : i64
    layout.field @sb_bidi_at : i64  // peer MAX_STREAMS at the last STREAMS_BLOCKED (-1 none)
    layout.field @sb_uni_at : i64
    layout.field @path_switches : i64
    layout.field @paths_validated : i64
    layout.field @validation_failures : i64
    layout.field @peer_moves : i64
    layout.field @peer_move_port_only : i64
    layout.field @streams_blocked_sent : i64
    layout.field @zrtt_limits : i64 count 7
    layout.field @alt_rcvd : i64
    layout.field @alt_sent : i64
    layout.field @alt_validated : i64
    layout.field @oresp_dgram_len : i64  // datagram length of the other path's challenge
    layout.field @chal_unexpanded : i64  // the latest current-path PATH_CHALLENGE left in a datagram below 1200 bytes
    layout.field @peer_used_seq : i64
    layout.field @ect0_lost : i64
    layout.field @ect0_acked : i64
    layout.field @owned_slots : i64  // bit mask
    layout.field @slots_to_close : i64
    layout.field @rx_path : i64  // 0 current, 1 alternative, 2 new
    layout.field @rxi : !llvm.ptr  // QUIC_RXI_BYTES
    layout.field @rx_zrtt : i64
    layout.field @pad_1200 : i64  // this datagram carries bit 0 PATH_CHALLENGE, bit 1 PATH_RESPONSE: expand it
    layout.field @sb_wanted : i64  // bit 0 bidi, bit 1 uni
    layout.field @zrtt_rewound : i64
    layout.field @ect0_newly_acked : i64
    layout.field @tp : i8 count 256
    layout.field @cc_priv : i8 count @CC_PRIV_BYTES  // the controller's private state
  }
}
