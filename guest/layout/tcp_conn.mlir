// TCP records (guest/net/tcp_{conn,in,timer}.mlir own the connection, a
// hot @tcp_conn plus its cold @tcp_cold block; guest/net/tcp_out.mlir
// the send scoreboard; guest/net/tcp_rbuf.mlir the receive buffer;
// guest/net/tcp_cc.mlir the RTT estimator; the congestion controller
// records are guest/layout/cc.mlir).  Field meanings
// are documented in those modules' header comments.
module {
  // rto_due .. reorder_due: the consecutive i64 deadline words of @tcp_conn.
  layout.const @TCP_DEADLINES = 7
  // Receive buffer (net/tcp_in.mlir): initial size, the dynamic right-sizing
  // ceiling and our window scale (RFC 7323 §2.3: 65535 << 7 covers the
  // ceiling).
  layout.const @TCP_RCVBUF_INIT = 262144
  layout.const @TCP_RCVBUF_MAX = 6291456
  layout.const @TCP_RCV_SHIFT = 7
  // i64 words of tcp_info (net/tcp_conn.mlir).
  layout.const @TCP_INFO_WORDS = 35
  // RTT estimator (RFC 6298), net/tcp_cc.mlir; caller-owned.
  layout.struct @tcp_rtt expect_size 88 {
    layout.field @srtt : i64
    layout.field @rttvar : i64
    layout.field @rto : i64             // with backoff
    layout.field @min_rtt : @winmin     // windowed minimum (lib/algo/slidmax)
    layout.field @latest : i64
    layout.field @samples : i64
  }

  // A SACK block [start, end) remembered for reporting (RFC 2018 §4).
  layout.struct @tcp_sack_blk expect_size 16 {
    layout.field @start : i64
    layout.field @end : i64
  }

  // Receive reassembly buffer, net/tcp_rbuf.mlir.  The out-of-order
  // intervals live in a rangetree of at most
  // max(TCP_RBUF_IV_MIN, cap >> TCP_RBUF_IV_SHIFT) ranges.
  layout.const @TCP_SACK_RECENT = 4
  layout.const @TCP_RBUF_IV_SHIFT = 6
  layout.const @TCP_RBUF_IV_MIN = 16
  layout.struct @tcp_rbuf expect_size 120 {
    layout.field @data : !llvm.ptr      // ring, cap bytes
    layout.field @cap : i64
    layout.field @lim : i64             // buffer size (<= cap)
    layout.field @head : i64
    layout.field @nxt : i64
    layout.field @ooo : !llvm.ptr       // rangetree (RT_FAIL) of intervals above nxt
    layout.field @nrecent : i64         // blocks in recent
    layout.field @recent : @tcp_sack_blk count @TCP_SACK_RECENT  // most recent first
  }

  // Send scoreboard record, net/tcp_out.mlir (a ring of TCP_SB_RECS).
  layout.const @TCP_SB_RECS = 1024
  layout.struct @tcp_sbrec expect_size 64 {
    layout.field @start : i64
    layout.field @end : i64
    layout.field @xmit_ts : i64         // last transmission time (ns)
    layout.field @flags : i64
    layout.field @snap : @cc_snap       // delivery-rate snapshot (net/cc.mlir)
  }

  // Wait object embedded in the TCB (sched wait queue, 32 bytes).
  layout.struct @tcp_wait expect_size 32 {
    layout.field @words : i64 count 4
  }

  // Interrupt-safe queue {lock, head, tail} (@tcp_worker_q's event and
  // loopback queues, net/tcp_conn.mlir, net/tcp_timer.mlir).
  layout.struct @tcp_queue expect_size 24 {
    layout.field @lock : i32
    layout.field @pad0 : i32
    layout.field @head : !llvm.ptr
    layout.field @tail : !llvm.ptr
  }

  // One TCP worker's queues (net/tcp_timer.mlir): TCBs whose timers fired
  // on its CPUs, segments looped back to flows hashed to it, and the wait
  // object it sleeps on.  One cache-line pair per worker.
  layout.const @TCP_WORKER_Q_BYTES = 128
  // One accept sub-queue of a listener (net/tcp_conn.mlir): children that
  // completed their handshake on CPUs mapping to it.
  layout.struct @tcp_acceptq align 64 expect_size 64 {
    layout.field @lock : i32
    layout.field @pad0 : i32
    layout.field @head : !llvm.ptr
    layout.field @tail : !llvm.ptr
    layout.field @wait : @tcp_wait      // woken when a child joins here
  }

  // Connection-table bucket lock stripes (net/tcp_conn.mlir @tab_locks:
  // TCP_TAB_STRIPES x 64 bytes).
  layout.const @TCP_TAB_STRIPES = 256
  layout.struct @tcp_worker_q align 64 expect_size 128 {
    layout.field @evq : @tcp_queue
    layout.field @lpq : @tcp_queue
    layout.field @wq : @tcp_wait
  }

  // Loopback queue node: a segment to one of our own addresses.
  layout.struct @tcp_lpnode expect_size 48 {
    layout.field @next : !llvm.ptr
    layout.field @pkt : !llvm.ptr
    layout.field @src : i8 count 16
    layout.field @dst : i8 count 16
  }

  // Parsed segment, net/tcp_in.mlir (SEG_BYTES).
  layout.struct @tcp_seg expect_size 192 {
    layout.field @seq : i64
    layout.field @ack : i64
    layout.field @flags : i64
    layout.field @window : i64
    layout.field @data : !llvm.ptr
    layout.field @data_len : i64
    // A segment in a fragment chain (net/netdrv.mlir): head_len of its
    // data_len bytes follow @data in the head buffer, the rest are the
    // pieces from @frag on; linear: head_len = data_len, frag null.
    layout.field @head_len : i64
    layout.field @frag : !llvm.ptr
    layout.field @mss : i64             // MSS option
    layout.field @wshift : i64          // -1 none
    layout.field @sack_ok : i64
    layout.field @ts_ok : i64
    layout.field @tsval : i64
    layout.field @tsecr : i64
    layout.field @nblocks : i64         // SACK blocks
    layout.field @blocks : !llvm.ptr
    layout.field @src : i8 count 16
    layout.field @dst : i8 count 16
    layout.field @sport : i64
    layout.field @dport : i64
    layout.field @urp : i64             // urgent pointer field
    layout.field @ecn : i64             // ECN field of the IP header
  }

  // Transmission control block, net/tcp_conn.mlir: the hot part, every
  // field the per-segment paths (lookup, input, ACK processing, output,
  // timers, socket reads and writes) touch, in 64-byte cache lines grouped
  // by the path that uses them together (spec §11.4: compact connection
  // state with cold protocol options separated).  Rare options live in the
  // separately allocated @tcp_cold block (@cold).
  layout.struct @tcp_conn expect_size 1024 {
    // Line 0: lock and lookup.
    layout.field @lock : i32
    layout.field @owner : i32           // receive pair of the latest segment + 1
                                        // (0: none yet), the transmit queue's
                                        // flow owner (net/netdrv.mlir tx_owner)
    layout.field @hash_next : i64       // bucket chain (TCB address)
    layout.field @refs : i64
    layout.field @state : i64
    layout.field @flags : i64
    layout.field @lport : i64
    layout.field @rport : i64
    layout.field @iss : i64
    // Line 1: addresses and the send sequence space.
    layout.field @laddr : i8 count 16
    layout.field @raddr : i8 count 16
    layout.field @irs : i64
    layout.field @una : i64
    layout.field @nxt : i64
    layout.field @wr : i64
    // Line 2: windows and segment sizes.
    layout.field @snd_wnd : i64
    layout.field @snd_wl1 : i64
    layout.field @snd_wl2 : i64
    layout.field @max_snd_wnd : i64
    layout.field @snd_shift : i64
    layout.field @rcv_shift : i64
    layout.field @snd_mss : i64
    layout.field @rcv_mss : i64
    // Line 3: timestamps, receive-side acknowledgement state.
    layout.field @ts_recent : i64
    layout.field @ts_recent_time : i64
    layout.field @ts_off : i64
    layout.field @adv_edge : i64        // advertised right edge (offset)
    layout.field @last_ack_sent : i64
    layout.field @unacked_segs : i64
    layout.field @last_rx : i64
    layout.field @nd_confirm : i64      // last IPv6 neighbor confirmation (ns)
    // Line 4: buffers and the scoreboard ring.
    layout.field @rbuf : !llvm.ptr
    layout.field @sbuf : !llvm.ptr      // send ring
    layout.field @sbuf_cap : i64
    layout.field @sb : !llvm.ptr        // scoreboard
    layout.field @sb_head : i64
    layout.field @sb_count : i64
    layout.field @sb_hist : i64         // scoreboard history count
    layout.field @out_head : !llvm.ptr
    // Line 5: output list, pipe and recovery.
    layout.field @out_tail : !llvm.ptr
    layout.field @sacked_bytes : i64
    layout.field @lost_bytes : i64
    layout.field @cwnd_limited : i64
    layout.field @pace_next : i64       // pacing: earliest departure of the next new segment (ns)
    layout.field @force_rexmit : i64
    layout.field @recovery_point : i64
    layout.field @dupacks : i64
    // Line 6: RACK-TLP.
    layout.field @rack_xmit_ts : i64
    layout.field @rack_end : i64
    layout.field @rack_rtt : i64
    layout.field @rack_fack : i64
    layout.field @reord_seen : i64
    layout.field @reo_wnd_mult : i64
    layout.field @dsack_round : i64     // -1 none
    layout.field @tlp_end : i64
    // Line 7: deadlines (ns, 0 none); timer_update scans them as one array.
    layout.field @rto_due : i64
    layout.field @delack_due : i64
    layout.field @ka_due : i64
    layout.field @persist_due : i64
    layout.field @tw_due : i64          // TIME-WAIT / FIN-WAIT-2
    layout.field @tlp_due : i64
    layout.field @reorder_due : i64
    layout.field @rack_retx_hi : i64    // highest end of a retransmitted record (net/tcp_out.mlir rack_detect)
    // Line 8: the timing-wheel timer.
    layout.field @node : i8 count 48
    layout.field @armed : i64
    layout.field @armed_due : i64
    // Line 9: task queue link, wakes, FIN offsets, the cold block.
    layout.field @ev_next : !llvm.ptr   // TCP task event queue link
    layout.field @queued : i64
    layout.field @wakes : i64           // pending wakes: 1 rx, 2 tx, 4 state
    layout.field @rto_count : i64       // consecutive RTOs
    layout.field @fin_off : i64
    layout.field @peer_fin_off : i64    // -1 none
    layout.field @snd_up : i64
    layout.field @cold : !llvm.ptr      // @tcp_cold
    // Lines 10-11: the congestion controller and the delivery-rate
    // sampler (net/cc.mlir); its private block is @cc::@priv.
    layout.field @cc : @cc
    // Lines 12-13: RTT estimator, urgent and D-SACK receive state.
    layout.field @rtt : @tcp_rtt
    layout.field @urg_state : i64
    layout.field @urg_off : i64
    layout.field @dsack_start : i64
    layout.field @dsack_end : i64
    layout.field @segs_out : i64
    // Line 14: counters and receiver RTT.
    layout.field @segs_in : i64
    layout.field @retrans : i64
    layout.field @bytes_acked : i64
    layout.field @bytes_rcvd : i64
    layout.field @rcv_rtt : i64         // receiver RTT estimate (ns, 0 none)
    layout.field @rcv_rtt_off : i64     // rcv.nxt goal of the RTT measurement
    layout.field @rcv_rtt_time : i64
    layout.field @rcvq_time : i64       // dynamic right-sizing measurement start
    // Line 15: wait objects of readers and writers.
    layout.field @rx_wait : @tcp_wait
    layout.field @tx_wait : @tcp_wait
  }

  // The cold part of a TCB (net/tcp_conn.mlir allocates it with the TCB):
  // listener and handshake state, keepalive, the connection-state wait,
  // Eifel / spurious-recovery undo saves, urgent-byte delivery, ECN
  // feedback details, rarely changing counters and the PRR state.
  layout.struct @tcp_cold expect_size 376 {
    layout.field @listener : !llvm.ptr  // of a child
    layout.field @accept_next : !llvm.ptr
    layout.field @acceptq : !llvm.ptr   // listener: @accept_nq @tcp_acceptq
    layout.field @accept_nq : i64
    layout.field @accept_count : i64    // established children queued
    layout.field @synq : i64            // half-open children
    layout.field @backlog : i64
    layout.field @prr_reno : i64        // PRR without SACK: bytes credited to duplicate ACKs
    layout.field @accept_closed : i64
    layout.field @in_synq : i64
    layout.field @state_wait : @tcp_wait
    layout.field @bucket : i64          // -1 unhashed
    layout.field @error : i64
    layout.field @syn_time : i64
    layout.field @ka_probes : i64
    layout.field @ka_idle_ms : i64
    layout.field @io_timeout : i64      // TLS transport timeout
    layout.field @persist_backoff : i64
    layout.field @urg_byte : i64
    layout.field @urg_rcvd : i64
    // Spurious-recovery detection and the Eifel response (RFC 3708, 4015).
    layout.field @reo_wnd_persist : i64
    layout.field @undo_episode : i64
    layout.field @undo_retrans : i64
    layout.field @pipe_prev : i64
    layout.field @srtt_prev : i64
    layout.field @rttvar_prev : i64
    layout.field @episode_rto_time : i64
    layout.field @eifel_rto_time : i64
    layout.field @dsacks_rcvd : i64
    layout.field @dsacks_sent : i64
    layout.field @undone : i64          // spurious recoveries undone
    layout.field @reo_growth : i64
    layout.field @rtos : i64
    layout.field @recoveries : i64
    // ECN (RFC 3168).
    layout.field @ecn_high : i64        // nxt at the last ECE reduction
    layout.field @ce_rcvd : i64         // CE-marked segments received
    layout.field @ecn_cuts : i64        // cwnd reductions for ECE
    // Last ICMP soft error (-errno, 0 none; net/tcp_in.mlir tcp_icmp_error):
    // reported instead of -ETIMEDOUT when the connection times out.
    layout.field @soft_err : i64
    // Dynamic right-sizing: bytes read per RTT (largest seen), read
    // offset at the measurement start.
    layout.field @rcvq_space : i64
    layout.field @rcvq_head : i64
    // Proportional Rate Reduction (RFC 9937) of the current fast recovery.
    layout.field @prr_recover_fs : i64
    layout.field @prr_delivered : i64
    layout.field @prr_out : i64
    layout.field @prr_cwnd : i64        // inflight + SndCnt of the latest ACK
  }
}
