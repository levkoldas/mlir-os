// TCP sender side (RFC 9293 §3.8-3.10, spec §11.2): the send buffer and
// its scoreboard, segment construction with options, the output engine,
// acknowledgement processing, SACK scoreboarding (RFC 2018), D-SACK use
// (RFC 2883, RFC 3708), RACK-TLP loss detection (RFC 8985), the Eifel
// response to spurious recoveries (RFC 4015), NewReno recovery for peers
// without SACK (RFC 6582) and the retransmission timeout (RFC 6298).
// Every function here runs with the connection's lock held; segments are
// appended to the TCB's output list and transmitted by the caller after
// it drops the lock (net/tcp_conn.mlir).  The TCB layout is documented in
// net/tcp_conn.mlir.
//
// Sequence space.  Data bytes are addressed by 64-bit stream offsets: the
// byte at offset o has sequence number ISS + 1 + o (mod 2^32).  una is the
// first unacknowledged offset, nxt the first never-sent offset (snd.max)
// and wr the end of the data written by the user.  Our SYN occupies ISS
// (acknowledged when flag SYN_ACKED is set) and our FIN occupies
// ISS + 1 + fin_off once queued.  An acknowledgement number maps to the
// offset una + (ack - seq(una)) as a signed 32-bit difference.
//
// Send buffer.  A power-of-two byte ring indexed by offset (the bytes in
// [una, wr) are live), allocated as a transmit payload ring
// (net/pktring.mlir, @tcp_conn::@sbuf).  Segments to the network device
// do not copy their data: tcpo_build writes the header into a small
// packet and attaches the ring bytes by reference (pkt_attach), which the
// driver hands to the device as further descriptors (spec §10.3; Linux
// MSG_ZEROCOPY's design with the send buffer as the pinned memory).  A
// ring byte is reused only when it is acknowledged and no packet the
// device has not completed references it (tcpo_space via
// pkt_ring_free_from; a completion that releases pinned space wakes a
// sender blocked on it).  Segments to a local address or through the
// output hook copy their data (the receiving side reads one buffer), as
// do segments a path must fragment (pkt_linearize).  Scoreboard: a ring of TCP_SB_RECS = 1024 records
// (@tcp_sbrec, guest/layout/tcp_conn.mlir, 64 bytes), one per transmitted
// segment in first-transmission order:
//   0 start offset  8 end offset  16 last transmission time (ns)
//   24 flags: 1 SACKED, 2 LOST, 4 RETRANSMITTED, 8 RETRANSMITTED AGAIN,
//   16 DSACKED, 32 RETRANSMITTED IN THE CURRENT UNDO EPISODE, 64 SENT
//   APPLICATION-LIMITED
//   32 the delivery-rate snapshot of its latest transmission (@cc_snap,
//   net/cc.mlir: delivered, delivered time, first send time, bytes in
//   flight, bytes lost so far).
// The live records [head, head + count) follow up to 1024 - count
// released ones kept as history, so D-SACKs for acknowledged data still
// find their retransmission state (RFC 3708 §3: "a slightly longer
// history of retransmissions"); a new record evicts the oldest.  The TCB
// keeps sacked_bytes and lost_bytes, so the RFC 6675 pipe is
// (nxt - una) - sacked - lost (a retransmitted lost segment counts in
// flight again).  A full scoreboard stops new transmissions.  Entering
// recovery grants one retransmission beyond cwnd (fast retransmit).
//
// Output engine (tcpo_output).  First retransmits LOST segments while the
// pipe leaves room in cwnd, then sends new data limited by min(cwnd - pipe,
// snd.una + snd.wnd - nxt) in segments of at most the effective MSS (MSS
// minus the 12-byte timestamp option).  With TCP segmentation offload
// (virtio-net HOST_TSO4/6 for the connection's family, segments going to
// the device rather than the loopback queue or the test hook, no urgent
// data ahead) a full segment grows into a burst of whole segments, at most
// 65455 bytes, that leaves as one GSO packet (pkt +120 = MSS | gso_type
// << 32, NEEDS_CSUM) for the device to cut; the scoreboard still gets one
// record per segment, so SACK, RACK and retransmission work per MSS.
// Once an RTT sample exists new data is paced at tcp_pacing_rate
// (net/tcp_cc.mlir: the controller's rate) by Earliest Departure Time: each segment carries its
// departure time (pace_next) and the TX scheduler (net/txsched.mlir)
// releases it with an exact timer.  Segments carry a TX service class
// (TXC_TCP_INTERACTIVE / TXC_TCP_BULK, see build_seg).  Nagle (RFC 9293
// §3.7.4, RFC 896): a
// segment shorter than the MSS that is the tail of the queued data goes out
// only when nothing is in flight, TCP_NODELAY is set or a FIN follows;
// sender SWS avoidance (§3.8.6.2.1): a window-limited short segment needs
// at least half the largest window the peer offered.  The FIN goes out once
// all data has been sent.  RTO restarts when it is not running and
// something is outstanding; with SACK the tail-loss probe timer is armed
// (PTO = 2 SRTT, + 200 ms with one segment in flight, at most the RTO, at
// least 10 ms; RFC 8985 §7.2).  A zero window with queued data and nothing
// outstanding arms the persist timer (§3.8.6.1).
//
// Segments.  20-byte header plus options.  SYN and SYN-ACK carry MSS
// (RFC 9293 §3.7.1; the path MTU minus 40 / 60 bytes), and, offered on an
// active open or echoed when the peer sent them, SACK-permitted, timestamps
// (RFC 7323 §3) and window scale (RFC 7323 §2), laid out by one of the 8
// generated templates (`r0-gen tables` @TCP_SYN_OPT_T) with the values
// stored into it.  Other segments carry the
// timestamp option when negotiated (TSval = ms clock + per-connection
// offset, TSecr = TS.Recent) and pure ACKs up to 4 (3 with timestamps) SACK
// blocks: a pending D-SACK block first (RFC 2883 §4), then the receive
// buffer's intervals, most recent first (RFC 2018 §4).  A segment whose
// SEG.SEQ is below SND.UP carries URG with the urgent pointer SND.UP -
// SEG.SEQ, at most 65535 (RFC 9293 §3.8.5).  The window field is the
// receive buffer's free space beyond rcv.nxt (scaled by our shift, unscaled
// and at most 65535 on SYNs); the advertised right edge only moves when it
// grows by at least min(buffer / 2, MSS) (receiver SWS avoidance,
// §3.8.6.2.2) and never shrinks.
//
// Acknowledgements (tcpo_ack).  SACK blocks mark records they fully cover;
// a cumulative ACK releases records and buffer space, takes an RTT sample
// from the newest newly acknowledged never-retransmitted record (Karn),
// restarts or stops the RTO and ends urgent mode once una passes SND.UP.
// Every newly SACKed or cumulatively acknowledged record feeds the
// delivery-rate sampler, lost records the controller's loss input, and
// after loss detection one cc_on_ack per ACK that delivered data hands the
// connection's congestion controller (net/cc.mlir) the acknowledged bytes,
// the RTT sample, the pipe and the rate sample (fast recovery holds the
// window of the loss-based controllers; BBR runs on every ACK).
// Proportional Rate Reduction (RFC 9937, which obsoletes RFC 6937; Linux
// tcp_cwnd_reduction) sets the window used during a fast recovery under
// every controller but BBR: entering recovery stores RecoverFS = SND.NXT
// - SND.UNA - SACKed + what the triggering ACK delivered and allows the
// fast retransmit; each ACK adds its DeliveredData (change in SND.UNA
// plus change in SACKed bytes; without SACK one SMSS per duplicate ACK,
// the total capped at RecoverFS) to prr_delivered and sets the window to
// pipe + SndCnt, SndCnt = ceil(prr_delivered * ssthresh / RecoverFS) -
// prr_out while inflight exceeds ssthresh, else min(ssthresh - inflight,
// max(prr_delivered - prr_out, DeliveredData) + SMSS on a SafeACK
// (SND.UNA advanced, no new loss)), and SMSS when nothing was sent yet
// and SndCnt is 0; every segment sent in recovery adds to prr_out.  The
// reduction thus spreads over the recovery round instead of pausing
// until the pipe falls below ssthresh (RFC 6675) and bursting after
// heavy losses; when recovery ends the controller's window (ssthresh)
// applies again (§6.4).  Output
// that finds nothing unsent, room in cwnd and nothing lost marks the
// connection application-limited.  The send window is updated per §3.10.7.4 (SND.WL1/WL2).
// RACK (RFC 8985 §6.2): every newly delivered record updates
// RACK.xmit_ts / end_seq / rtt (a retransmitted record whose RTT is below
// min_RTT is ignored), a never-retransmitted delivery below the highest
// SACKed end marks reordering (step 3), reo_wnd = min(reo_wnd_mult *
// min_RTT / 4, SRTT) (0 without seen reordering once in recovery or with
// 3+ SACKed segments; step 4), and an un-SACKed record sent before
// RACK.xmit_ts is lost once xmit_ts + RACK.rtt + reo_wnd has passed; the
// earliest pending deadline arms the reorder timer.  ECN (RFC 3168
// §6.1.2): an ACK with ECE on an ECN connection reduces cwnd
// (cc_on_ecn with the pipe before the ACK) once per window:
// not while una has not passed nxt of the previous reduction (ACKs for
// data sent before it) nor during loss recovery; it queues CWR
// for the next new data segment; entering loss recovery queues CWR too.
// Detected losses
// start recovery (cc_on_congestion once per episode, recovery point =
// nxt) which ends when una reaches the recovery point.  Without SACK: 3
// duplicate ACKs mark the first record lost and a partial ACK during
// recovery marks the next one (RFC 6582).
//
// D-SACK (RFC 2883 §5): the first SACK block is a D-SACK when it lies
// below the cumulative ACK of its own segment or inside the second block.
// Each D-SACK (1) grows reo_wnd_mult by one per round trip that sees one
// (RACK.dsack_round = nxt), keeping it for 16 recoveries without one
// (RFC 8985 §6.2 step 4); (2) feeds spurious-retransmission detection
// (RFC 3708 §3) over the retained records: every reduction (fast recovery
// or the first RTO of a series; an RTO inside fast recovery keeps that
// episode) opens an undo episode storing pipe_prev, SRTT_prev,
// RTTVAR_prev and the controller state (cc_save; RFC 4015 §3.1 step 0); a record's
// first retransmission in the episode counts in undo_retrans, a third
// transmission (A.3) or a D-SACK at snd.una with an empty scoreboard
// (A.1) makes the episode final, a D-SACK of a never-retransmitted record
// (A.4, network duplication) disables undo for the connection, a D-SACK
// of a once-retransmitted one (A.2) counts it off; when undo_retrans
// reaches 0 with nothing marked lost, every retransmission was spurious
// (B.1) and the Eifel response for late detection reverses the reduction
// (step 9: cwnd = FlightSize + min(bytes_acked, IW), ssthresh =
// pipe_prev, never lowering either; step 11 after an RTO: SRTT/RTTVAR
// from SRTT_prev/RTTVAR_prev and the first sample of data sent after the
// timeout) and ends recovery; (3) settles the TLP episode.
//
// TLP (RFC 8985 §7.3): the probe sends one new segment if allowed, else
// retransmits the last one; TLP_process_ack (§7.4.2) ends the episode
// without a congestion response when the probe was new data, a D-SACK
// matches TLP.end_seq or a duplicate ACK carries no SACK option, and with
// one when the ACK passes TLP.end_seq.  RTO (RFC 6298 §5, RFC 8985 §6.3):
// the RTO doubles, on the first expiry of a series the controller reacts
// (cc_on_rto), every un-SACKed record is marked lost and recovery
// restarts at nxt with the window regrowing by slow start (fast recovery
// holds it); SYNs and FINs are retransmitted by the same timer.
//
// Costs: segment building O(header) plus O(chunks) pin updates for the
// device path (O(data) copy otherwise); tcpo_space O(64); a SACK block
// O(log records + records it covers) (binary search: the live records
// tile [una, nxt) in offset order); RACK loss detection O(records up to
// the first one at or above rack_retx_hi, the highest end of a
// retransmitted record, that was not sent before RACK.xmit_ts: those
// records are in transmission-time order, so the scan stops there, as
// Linux's walk of its time-sorted queue); the output's lost-segment pass
// O(records up to the last LOST one) and none without losses; each D-SACK
// O(retained records <= 1024); opening an undo episode O(retained
// records); everything else O(1).
//
// API (lock held, t = TCB):
//   tcpo_init_send(t, cap) -> 0|-ENOMEM     buffer and scoreboard
//   tcpo_free(t)
//   tcpo_space(t) -> free bytes in the send buffer
//   tcpo_write(t, buf, len) -> bytes copied
//   tcpo_output(t, now)
//   tcpo_build(t, tcp_flags, seq, data_off, data_len)  one segment
//   tcpo_send_ack(t), tcpo_send_rst(t), tcpo_send_syn(t),
//   tcpo_send_probe(t, seq)                 zero-length ACK at seq
//   tcpo_ack(t, seg, now) -> bits: 1 data acked, 2 FIN acked
//   tcpo_on_rto(t, now) -> retries so far, tcpo_on_tlp(t, now),
//   tcpo_on_reorder(t, now)
//   tcpo_una_seq(t), tcpo_nxt_seq(t), tcpo_rcv_nxt_seq(t) -> 32-bit seqs
//   tcpo_ack_off(t, ack) -> 64-bit offset of an acknowledgement number
//   tcpo_pipe(t), tcpo_rto(t) -> ns, tcpo_rwin(t) -> raw window field
//   tcpo_mss_eff(t) -> data bytes per full segment
//   tcpo_mtu_reduced(t, mss, now)          path MTU decrease (below)
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  // SYN option templates (`r0-gen tables`): 8 x 20 bytes and lengths.
  llvm.mlir.global external constant @TCP_SYN_OPT_T() : !llvm.array<160 x i8>
  llvm.mlir.global external constant @TCP_SYN_OPT_LEN() : !llvm.array<8 x i8>
  llvm.func @pkt_alloc_cap(i64) -> !llvm.ptr
  llvm.func @pkt_put(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @pkt_ring_new(i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @pkt_ring_put(!llvm.ptr)
  llvm.func @pkt_ring_free_from(!llvm.ptr, i64, i64) -> i64
  llvm.func @pkt_attach(!llvm.ptr, !llvm.ptr, i64, i64)
  llvm.func @tcpi_wait(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @be16_st(!llvm.ptr, i64)
  llvm.func @be32_st(!llvm.ptr, i64)
  llvm.func @be32_ld(!llvm.ptr) -> i64
  llvm.func @rbuf_nxt(!llvm.ptr) -> i64
  llvm.func @rbuf_window(!llvm.ptr) -> i64
  llvm.func @rbuf_avail(!llvm.ptr) -> i64
  llvm.func @rbuf_ooo(!llvm.ptr) -> i64
  llvm.func @rbuf_sack(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @cc_ack_begin(!llvm.ptr, i64)
  llvm.func @cc_on_ack(!llvm.ptr, !llvm.ptr)
  llvm.func @cc_on_congestion(!llvm.ptr, i64, i64)
  llvm.func @cc_on_ecn(!llvm.ptr, i64, i64)
  llvm.func @cc_on_rto(!llvm.ptr, i64)
  llvm.func @cc_on_lost(!llvm.ptr, !llvm.ptr, i64, i1)
  llvm.func @cc_cwnd(!llvm.ptr) -> i64
  llvm.func @cc_ssthresh(!llvm.ptr) -> i64
  llvm.func @cc_save(!llvm.ptr)
  llvm.func @cc_undo(!llvm.ptr, i64, i64)
  llvm.func @cc_rate_sent(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
  llvm.func @cc_rate_delivered(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i1)
  llvm.func @cc_rate_app_limited(!llvm.ptr, i64)
  llvm.func @tcp_pacing_rate(!llvm.ptr) -> i64
  llvm.func @rtt_rttvar_ns(!llvm.ptr) -> i64
  llvm.func @rtt_eifel(!llvm.ptr, i64, i64, i64)
  llvm.func @rtt_sample(!llvm.ptr, i64)
  llvm.func @rtt_backoff(!llvm.ptr)
  llvm.func @rtt_rto_ns(!llvm.ptr) -> i64
  llvm.func @rtt_srtt_ns(!llvm.ptr) -> i64
  llvm.func @rtt_min_ns(!llvm.ptr) -> i64
  llvm.func @rtt_has_sample(!llvm.ptr) -> i1
  llvm.func @tcp_count(i64)
  llvm.func @net_features() -> i64
  llvm.func @ipa_is4(!llvm.ptr) -> i1
  llvm.func @tcp_device_path(!llvm.ptr) -> i1
  llvm.func @monotonic_ns() -> i64

  //===-- field access ----------------------------------------------------===//

  func.func private @has(%t: !llvm.ptr, %bit: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %f = layout.load %t, @tcp_conn::@flags : !llvm.ptr -> i64
    %b = arith.andi %f, %bit : i64
    %r = arith.cmpi ne, %b, %c0 : i64
    return %r : i1
  }
  func.func private @fset(%t: !llvm.ptr, %bit: i64) {
    %f = layout.load %t, @tcp_conn::@flags : !llvm.ptr -> i64
    %n = arith.ori %f, %bit : i64
    layout.store %n, %t, @tcp_conn::@flags : i64, !llvm.ptr
    return
  }
  func.func private @fclr(%t: !llvm.ptr, %bit: i64) {
    %all = arith.constant -1 : i64
    %f = layout.load %t, @tcp_conn::@flags : !llvm.ptr -> i64
    %nb = arith.xori %bit, %all : i64
    %n = arith.andi %f, %nb : i64
    layout.store %n, %t, @tcp_conn::@flags : i64, !llvm.ptr
    return
  }
  func.func private @st8(%p: !llvm.ptr, %off: i64, %v: i64) {
    %a = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = arith.trunci %v : i64 to i8
    llvm.store %b, %a : i8, !llvm.ptr
    return
  }
  func.func private @be32at(%p: !llvm.ptr, %off: i64, %v: i64) {
    %a = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be32_st(%a, %v) : (!llvm.ptr, i64) -> ()
    return
  }

  // Signed 32-bit difference a - b of two sequence numbers.
  func.func private @sdiff(%a: i64, %b: i64) -> i64 {
    %c32 = arith.constant 32 : i64
    %d = arith.subi %a, %b : i64
    %s = arith.shli %d, %c32 : i64
    %r = arith.shrsi %s, %c32 : i64
    return %r : i64
  }
  func.func private @seqof(%t: !llvm.ptr, %off: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %mask = arith.constant 4294967295 : i64
    %iss = layout.load %t, @tcp_conn::@iss : !llvm.ptr -> i64
    %a = arith.addi %iss, %c1 : i64
    %b = arith.addi %a, %off : i64
    %r = arith.andi %b, %mask : i64
    return %r : i64
  }

  //===-- sequence numbers ------------------------------------------------===//

  func.func @tcpo_una_seq(%t: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %synacked = arith.constant 65536 : i64
    %finacked = arith.constant 256 : i64
    %mask = arith.constant 4294967295 : i64
    %sa = func.call @has(%t, %synacked) : (!llvm.ptr, i64) -> i1
    %r = scf.if %sa -> (i64) {
      %fa = func.call @has(%t, %finacked) : (!llvm.ptr, i64) -> i1
      %v = scf.if %fa -> (i64) {
        %fo = layout.load %t, @tcp_conn::@fin_off : !llvm.ptr -> i64
        %s = func.call @seqof(%t, %fo) : (!llvm.ptr, i64) -> i64
        %s1 = arith.addi %s, %c1 : i64
        %m = arith.andi %s1, %mask : i64
        scf.yield %m : i64
      } else {
        %u = layout.load %t, @tcp_conn::@una : !llvm.ptr -> i64
        %s = func.call @seqof(%t, %u) : (!llvm.ptr, i64) -> i64
        scf.yield %s : i64
      }
      scf.yield %v : i64
    } else {
      %iss = layout.load %t, @tcp_conn::@iss : !llvm.ptr -> i64
      scf.yield %iss : i64
    }
    return %r : i64
  }

  func.func @tcpo_nxt_seq(%t: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %synacked = arith.constant 65536 : i64
    %finsent = arith.constant 128 : i64
    %mask = arith.constant 4294967295 : i64
    %sa = func.call @has(%t, %synacked) : (!llvm.ptr, i64) -> i1
    %r = scf.if %sa -> (i64) {
      %n = layout.load %t, @tcp_conn::@nxt : !llvm.ptr -> i64
      %s = func.call @seqof(%t, %n) : (!llvm.ptr, i64) -> i64
      %fs = func.call @has(%t, %finsent) : (!llvm.ptr, i64) -> i1
      %e = arith.select %fs, %c1, %c0 : i64
      %s1 = arith.addi %s, %e : i64
      %m = arith.andi %s1, %mask : i64
      scf.yield %m : i64
    } else {
      %iss = layout.load %t, @tcp_conn::@iss : !llvm.ptr -> i64
      %s1 = arith.addi %iss, %c1 : i64
      %m = arith.andi %s1, %mask : i64
      scf.yield %m : i64
    }
    return %r : i64
  }

  func.func @tcpo_rcv_nxt_seq(%t: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %finrcvd = arith.constant 32 : i64
    %mask = arith.constant 4294967295 : i64
    %irs = layout.load %t, @tcp_conn::@irs : !llvm.ptr -> i64
    %rb = layout.load %t, @tcp_conn::@rbuf : !llvm.ptr -> !llvm.ptr
    %n = llvm.call @rbuf_nxt(%rb) : (!llvm.ptr) -> i64
    %fr = func.call @has(%t, %finrcvd) : (!llvm.ptr, i64) -> i1
    %e = arith.select %fr, %c1, %c0 : i64
    %a = arith.addi %irs, %c1 : i64
    %b = arith.addi %a, %n : i64
    %c = arith.addi %b, %e : i64
    %r = arith.andi %c, %mask : i64
    return %r : i64
  }

  // Offset of acknowledgement number `ack` (relative to una; the caller
  // validated the range).
  func.func @tcpo_ack_off(%t: !llvm.ptr, %ack: i64) -> i64 {
    %u = layout.load %t, @tcp_conn::@una : !llvm.ptr -> i64
    %us = func.call @seqof(%t, %u) : (!llvm.ptr, i64) -> i64
    %d = func.call @sdiff(%ack, %us) : (i64, i64) -> i64
    %r = arith.addi %u, %d : i64
    return %r : i64
  }

  func.func @tcpo_rto(%t: !llvm.ptr) -> i64 {
    %r = layout.addr %t, @tcp_conn::@rtt : !llvm.ptr
    %v = llvm.call @rtt_rto_ns(%r) : (!llvm.ptr) -> i64
    return %v : i64
  }

  func.func @tcpo_mss_eff(%t: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c12 = arith.constant 12 : i64
    %ts = arith.constant 8 : i64
    %m = layout.load %t, @tcp_conn::@snd_mss : !llvm.ptr -> i64
    %hts = func.call @has(%t, %ts) : (!llvm.ptr, i64) -> i1
    %o = arith.select %hts, %c12, %c0 : i64
    %r = arith.subi %m, %o : i64
    return %r : i64
  }

  func.func @tcpo_pipe(%t: !llvm.ptr) -> i64 {
    %u = layout.load %t, @tcp_conn::@una : !llvm.ptr -> i64
    %n = layout.load %t, @tcp_conn::@nxt : !llvm.ptr -> i64
    %s = layout.load %t, @tcp_conn::@sacked_bytes : !llvm.ptr -> i64
    %l = layout.load %t, @tcp_conn::@lost_bytes : !llvm.ptr -> i64
    %f = arith.subi %n, %u : i64
    %a = arith.subi %f, %s : i64
    %b = arith.subi %a, %l : i64
    return %b : i64
  }

  //===-- send buffer and scoreboard --------------------------------------===//

  func.func @tcpo_init_send(%t: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %recs = layout.constant @TCP_SB_RECS
    %recsz = layout.size @tcp_sbrec
    %sbbytes = arith.muli %recs, %recsz : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    // The send buffer is a payload ring (net/pktring.mlir): segments
    // reference its bytes; a release of pinned bytes wakes the sender.
    %c1w = arith.constant 1 : i64
    %txw = llvm.call @tcpi_wait(%t, %c1w) : (!llvm.ptr, i64) -> !llvm.ptr
    %b = llvm.call @pkt_ring_new(%cap, %txw) : (i64, !llvm.ptr) -> !llvm.ptr
    %s = llvm.call @alloc(%sbbytes) : (i64) -> !llvm.ptr
    %bok = llvm.icmp "ne" %b, %null : !llvm.ptr
    %sok = llvm.icmp "ne" %s, %null : !llvm.ptr
    %ok = arith.andi %bok, %sok : i1
    %r = scf.if %ok -> (i64) {
      layout.store %b, %t, @tcp_conn::@sbuf : !llvm.ptr, !llvm.ptr
      layout.store %cap, %t, @tcp_conn::@sbuf_cap : i64, !llvm.ptr
      layout.store %s, %t, @tcp_conn::@sb : !llvm.ptr, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      scf.if %bok {
        llvm.call @pkt_ring_put(%b) : (!llvm.ptr) -> ()
      }
      scf.if %sok {
        llvm.call @free(%s) : (!llvm.ptr) -> ()
      }
      scf.yield %enomem : i64
    }
    return %r : i64
  }

  func.func @tcpo_free(%t: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %b = layout.load %t, @tcp_conn::@sbuf : !llvm.ptr -> !llvm.ptr
    %s = layout.load %t, @tcp_conn::@sb : !llvm.ptr -> !llvm.ptr
    %bok = llvm.icmp "ne" %b, %null : !llvm.ptr
    scf.if %bok {
      // Segments still in a device queue keep the ring until they finish.
      llvm.call @pkt_ring_put(%b) : (!llvm.ptr) -> ()
    }
    %sok = llvm.icmp "ne" %s, %null : !llvm.ptr
    scf.if %sok {
      llvm.call @free(%s) : (!llvm.ptr) -> ()
    }
    layout.store %null, %t, @tcp_conn::@sbuf : !llvm.ptr, !llvm.ptr
    layout.store %null, %t, @tcp_conn::@sb : !llvm.ptr, !llvm.ptr
    return
  }

  // Writable bytes: the ring position of stream offset q >= wr held
  // q - cap, so it is free once q - cap is acknowledged (below una) and no
  // segment the device has not completed references it
  // (pkt_ring_free_from over [wr - cap, una)).
  func.func @tcpo_space(%t: !llvm.ptr) -> i64 {
    %u = layout.load %t, @tcp_conn::@una : !llvm.ptr -> i64
    %w = layout.load %t, @tcp_conn::@wr : !llvm.ptr -> i64
    %cap = layout.load %t, @tcp_conn::@sbuf_cap : !llvm.ptr -> i64
    %rg = layout.load %t, @tcp_conn::@sbuf : !llvm.ptr -> !llvm.ptr
    %lo = arith.subi %w, %cap : i64
    %f = llvm.call @pkt_ring_free_from(%rg, %lo, %u) : (!llvm.ptr, i64, i64) -> i64
    %end = arith.addi %f, %cap : i64
    %r = arith.subi %end, %w : i64
    return %r : i64
  }

  // Copies len bytes between the ring at stream offset `off` and `p`
  // (to_ring: p -> ring, else ring -> p), splitting at the ring's end.
  func.func private @ring_copy(%t: !llvm.ptr, %off: i64, %p: !llvm.ptr, %len: i64, %to_ring: i1) {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %rg = layout.load %t, @tcp_conn::@sbuf : !llvm.ptr -> !llvm.ptr
    %buf = layout.load %rg, @pkt_ring::@base : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %t, @tcp_conn::@sbuf_cap : !llvm.ptr -> i64
    %m = arith.subi %cap, %c1 : i64
    %pos = arith.andi %off, %m : i64
    %room = arith.subi %cap, %pos : i64
    %first = arith.minui %len, %room : i64
    %rest = arith.subi %len, %first : i64
    %rp = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %pp = llvm.getelementptr %p[%first] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %more = arith.cmpi ugt, %rest, %c0 : i64
    scf.if %to_ring {
      %x = llvm.call @memcpy(%rp, %p, %first) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.if %more {
        %y = llvm.call @memcpy(%buf, %pp, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
    } else {
      %x = llvm.call @memcpy(%p, %rp, %first) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.if %more {
        %y = llvm.call @memcpy(%pp, %buf, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
    }
    return
  }

  func.func @tcpo_write(%t: !llvm.ptr, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %sp = func.call @tcpo_space(%t) : (!llvm.ptr) -> i64
    %n = arith.minui %len, %sp : i64
    %some = arith.cmpi ugt, %n, %c0 : i64
    scf.if %some {
      %w = layout.load %t, @tcp_conn::@wr : !llvm.ptr -> i64
      %true = arith.constant true
      func.call @ring_copy(%t, %w, %buf, %n, %true) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> ()
      %w1 = arith.addi %w, %n : i64
      layout.store %w1, %t, @tcp_conn::@wr : i64, !llvm.ptr
    }
    return %n : i64
  }

  // Scoreboard slot k (ring index, any integer) of the scoreboard.
  func.func private @slot(%t: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %recs = layout.constant @TCP_SB_RECS
    %m = arith.subi %recs, %c1 : i64
    %sb = layout.load %t, @tcp_conn::@sb : !llvm.ptr -> !llvm.ptr
    %j = arith.andi %k, %m : i64
    %recsz = layout.size @tcp_sbrec
    %o = arith.muli %j, %recsz : i64
    %p = llvm.getelementptr %sb[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Live record i (0 = oldest unacknowledged) of the scoreboard.
  func.func private @rec(%t: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %h = layout.load %t, @tcp_conn::@sb_head : !llvm.ptr -> i64
    %j = arith.addi %h, %i : i64
    %p = func.call @slot(%t, %j) : (!llvm.ptr, i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }

  // Retained record j (0 = oldest released record kept as history; the
  // live records follow the history).
  func.func private @hrec(%t: !llvm.ptr, %j: i64) -> !llvm.ptr {
    %h = layout.load %t, @tcp_conn::@sb_head : !llvm.ptr -> i64
    %hist = layout.load %t, @tcp_conn::@sb_hist : !llvm.ptr -> i64
    %b = arith.subi %h, %hist : i64
    %k = arith.addi %b, %j : i64
    %p = func.call @slot(%t, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }

  // Number of retained records (history + live).
  func.func private @retained(%t: !llvm.ptr) -> i64 {
    %n = layout.load %t, @tcp_conn::@sb_count : !llvm.ptr -> i64
    %hist = layout.load %t, @tcp_conn::@sb_hist : !llvm.ptr -> i64
    %r = arith.addi %n, %hist : i64
    return %r : i64
  }

  // Appends a live record; the oldest history record gives way when the
  // ring is full (callers keep live records below 1024).
  func.func private @rec_push(%t: !llvm.ptr, %start: i64, %end: i64, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ring = layout.constant @TCP_SB_RECS
    %tot = func.call @retained(%t) : (!llvm.ptr) -> i64
    %full = arith.cmpi sge, %tot, %ring : i64
    scf.if %full {
      %m1 = arith.constant -1 : i64
      %sb_hist = layout.load %t, @tcp_conn::@sb_hist : !llvm.ptr -> i64
      %sb_hist_inc = arith.addi %sb_hist, %m1 : i64
      layout.store %sb_hist_inc, %t, @tcp_conn::@sb_hist : i64, !llvm.ptr
    }
    %n = layout.load %t, @tcp_conn::@sb_count : !llvm.ptr -> i64
    // rack_detect relies on the records at or above rack_retx_hi being
    // in transmission-time order; a record sent "earlier" than the one
    // before it (a departure stamp that went backwards) moves the bound
    // past itself.
    %hasprev = arith.cmpi ugt, %n, %c0 : i64
    scf.if %hasprev {
      %nm1 = arith.subi %n, %c1 : i64
      %pr = func.call @rec(%t, %nm1) : (!llvm.ptr, i64) -> !llvm.ptr
      %ps = layout.load %pr, @tcp_sbrec::@start : !llvm.ptr -> i64
      %px = layout.load %pr, @tcp_sbrec::@xmit_ts : !llvm.ptr -> i64
      %hi = layout.load %t, @tcp_conn::@rack_retx_hi : !llvm.ptr -> i64
      %ordered = arith.cmpi sge, %ps, %hi : i64
      %back = arith.cmpi slt, %now, %px : i64
      %bump = arith.andi %ordered, %back : i1
      scf.if %bump {
        layout.store %end, %t, @tcp_conn::@rack_retx_hi : i64, !llvm.ptr
      }
    }
    %r = func.call @rec(%t, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %start, %r, @tcp_sbrec::@start : i64, !llvm.ptr
    layout.store %end, %r, @tcp_sbrec::@end : i64, !llvm.ptr
    layout.store %now, %r, @tcp_sbrec::@xmit_ts : i64, !llvm.ptr
    // Delivery-rate snapshot; the data before `start` that is not yet in
    // nxt (earlier segments of the same burst) is in flight too.
    %cc = layout.addr %t, @tcp_conn::@cc : !llvm.ptr
    %pipe = func.call @tcpo_pipe(%t) : (!llvm.ptr) -> i64
    %nxo = layout.load %t, @tcp_conn::@nxt : !llvm.ptr -> i64
    %ahead = arith.subi %start, %nxo : i64
    %before = arith.addi %pipe, %ahead : i64
    %len = arith.subi %end, %start : i64
    %snap = layout.addr %r, @tcp_sbrec::@snap : !llvm.ptr
    %app = llvm.call @cc_rate_sent(%cc, %snap, %now, %before, %len) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
    %c64 = arith.constant 64 : i64
    %fl = arith.select %app, %c64, %c0 : i64
    layout.store %fl, %r, @tcp_sbrec::@flags : i64, !llvm.ptr
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %t, @tcp_conn::@sb_count : i64, !llvm.ptr
    return
  }

  // Sets flag bits of record r, keeping sacked_bytes / lost_bytes right.
  func.func private @rec_mark(%t: !llvm.ptr, %r: !llvm.ptr, %bits: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %s = layout.load %r, @tcp_sbrec::@start : !llvm.ptr -> i64
    %e = layout.load %r, @tcp_sbrec::@end : !llvm.ptr -> i64
    %len = arith.subi %e, %s : i64
    %f = layout.load %r, @tcp_sbrec::@flags : !llvm.ptr -> i64
    %was_s = arith.andi %f, %c1 : i64
    %was_l = arith.andi %f, %c2 : i64
    %new_s = arith.andi %bits, %c1 : i64
    %new_l = arith.andi %bits, %c2 : i64
    %sacking = arith.cmpi ne, %new_s, %c0 : i64
    %wsz = arith.cmpi eq, %was_s, %c0 : i64
    %add_s = arith.andi %sacking, %wsz : i1
    scf.if %add_s {
      %sacked_bytes = layout.load %t, @tcp_conn::@sacked_bytes : !llvm.ptr -> i64
      %sacked_bytes_inc = arith.addi %sacked_bytes, %len : i64
      layout.store %sacked_bytes_inc, %t, @tcp_conn::@sacked_bytes : i64, !llvm.ptr
      // A SACKed record is no longer lost.
      %wl = arith.cmpi ne, %was_l, %c0 : i64
      scf.if %wl {
        %neg = arith.subi %c0, %len : i64
        %lost_bytes = layout.load %t, @tcp_conn::@lost_bytes : !llvm.ptr -> i64
        %lost_bytes_inc = arith.addi %lost_bytes, %neg : i64
        layout.store %lost_bytes_inc, %t, @tcp_conn::@lost_bytes : i64, !llvm.ptr
      }
      %m3 = arith.constant -3 : i64
      %f1 = arith.andi %f, %m3 : i64
      %f2 = arith.ori %f1, %c1 : i64
      layout.store %f2, %r, @tcp_sbrec::@flags : i64, !llvm.ptr
    }
    %losing = arith.cmpi ne, %new_l, %c0 : i64
    %wlz = arith.cmpi eq, %was_l, %c0 : i64
    %nots = arith.cmpi eq, %was_s, %c0 : i64
    %a1 = arith.andi %losing, %wlz : i1
    %add_l = arith.andi %a1, %nots : i1
    scf.if %add_l {
      %lost_bytes2 = layout.load %t, @tcp_conn::@lost_bytes : !llvm.ptr -> i64
      %lost_bytes2_inc = arith.addi %lost_bytes2, %len : i64
      layout.store %lost_bytes2_inc, %t, @tcp_conn::@lost_bytes : i64, !llvm.ptr
      %f2 = arith.ori %f, %c2 : i64
      layout.store %f2, %r, @tcp_sbrec::@flags : i64, !llvm.ptr
      %cc = layout.addr %t, @tcp_conn::@cc : !llvm.ptr
      %snap = layout.addr %r, @tcp_sbrec::@snap : !llvm.ptr
      %c64 = arith.constant 64 : i64
      %ab = arith.andi %f, %c64 : i64
      %app = arith.cmpi ne, %ab, %c0 : i64
      llvm.call @cc_on_lost(%cc, %snap, %len, %app) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    }
    return
  }

  //===-- segment construction --------------------------------------------===//

  // Our receive window: the raw 16-bit field value (unscaled on SYNs).
  func.func @tcpo_rwin(%t: !llvm.ptr, %syn: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = arith.constant 65535 : i64
    %ws = arith.constant 16 : i64
    %rb = layout.load %t, @tcp_conn::@rbuf : !llvm.ptr -> !llvm.ptr
    %nxt = llvm.call @rbuf_nxt(%rb) : (!llvm.ptr) -> i64
    %w = llvm.call @rbuf_window(%rb) : (!llvm.ptr) -> i64
    %avail = llvm.call @rbuf_avail(%rb) : (!llvm.ptr) -> i64
    %cap = arith.addi %w, %avail : i64
    %edge = arith.addi %nxt, %w : i64
    %adv = layout.load %t, @tcp_conn::@adv_edge : !llvm.ptr -> i64
    %half = arith.shrui %cap, %c1 : i64
    %mss = layout.load %t, @tcp_conn::@rcv_mss : !llvm.ptr -> i64
    %thr = arith.minui %half, %mss : i64
    %grow = arith.subi %edge, %adv : i64
    %big = arith.cmpi sge, %grow, %thr : i64
    %stale = arith.cmpi slt, %adv, %nxt : i64
    %upd = arith.ori %big, %stale : i1
    %nadv = arith.select %upd, %edge, %adv : i64
    layout.store %nadv, %t, @tcp_conn::@adv_edge : i64, !llvm.ptr
    %win = arith.subi %nadv, %nxt : i64
    %r = scf.if %syn -> (i64) {
      %m = arith.minui %win, %max : i64
      scf.yield %m : i64
    } else {
      %hws = func.call @has(%t, %ws) : (!llvm.ptr, i64) -> i1
      %sh0 = layout.load %t, @tcp_conn::@rcv_shift : !llvm.ptr -> i64
      %sh = arith.select %hws, %sh0, %c0 : i64
      %s = arith.shrui %win, %sh : i64
      %m = arith.minui %s, %max : i64
      scf.yield %m : i64
    }
    return %r : i64
  }

  func.func private @ts_now(%t: !llvm.ptr, %now: i64) -> i64 {
    %ms = arith.constant 1000000 : i64
    %mask = arith.constant 4294967295 : i64
    %off = layout.load %t, @tcp_conn::@ts_off : !llvm.ptr -> i64
    %m = arith.divui %now, %ms : i64
    %v = arith.addi %m, %off : i64
    %r = arith.andi %v, %mask : i64
    return %r : i64
  }

  // Appends pkt to the TCB's output list.
  func.func private @out_append(%t: !llvm.ptr, %pkt: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    layout.store %null, %pkt, @pkt::@next : !llvm.ptr, !llvm.ptr
    %tail = layout.load %t, @tcp_conn::@out_tail : !llvm.ptr -> !llvm.ptr
    %empty = llvm.icmp "eq" %tail, %null : !llvm.ptr
    scf.if %empty {
      layout.store %pkt, %t, @tcp_conn::@out_head : !llvm.ptr, !llvm.ptr
    } else {
      layout.store %pkt, %tail, @pkt::@next : !llvm.ptr, !llvm.ptr
    }
    layout.store %pkt, %t, @tcp_conn::@out_tail : !llvm.ptr, !llvm.ptr
    return
  }

  // Builds one segment departing now (tcpo_output's paced data uses
  // build_seg with its departure time).
  func.func @tcpo_build(%t: !llvm.ptr, %tf: i64, %seqv: i64, %doff: i64, %dlen: i64) {
    %c0 = arith.constant 0 : i64
    func.call @build_seg(%t, %tf, %seqv, %doff, %dlen, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    return
  }

  // Builds one segment: flags `tf`, sequence `seqv`, `dlen` bytes from the
  // send buffer at offset `doff`, earliest departure `dep` (@pkt::@tstamp,
  // 0 = now; net/txsched.mlir releases it then).  Segments carrying data
  // or FIN get the connection's TX class (TXC_TCP_INTERACTIVE with
  // TCP_NODELAY, else TXC_TCP_BULK), so one connection's sequence space
  // never spans two classes; pure ACK / SYN / RST segments get
  // TXC_TCP_INTERACTIVE.  An allocation failure loses the segment (counted
  // as tcp_stat 10); the retransmission machinery recovers it.
  func.func private @build_seg(%t: !llvm.ptr, %tf: i64, %seqv: i64, %doff: i64, %dlen: i64, %dep: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c20 = arith.constant 20 : i64
    %ack = arith.constant 16 : i64
    %syn = arith.constant 2 : i64
    %rst = arith.constant 4 : i64
    %f_sack = arith.constant 4 : i64
    %f_ts = arith.constant 8 : i64
    %f_ws = arith.constant 16 : i64
    %f_acknow = arith.constant 4096 : i64
    %mask = arith.constant 4294967295 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    %state = layout.load %t, @tcp_conn::@state : !llvm.ptr -> i64
    %sb = arith.andi %tf, %syn : i64
    %is_syn = arith.cmpi ne, %sb, %c0 : i64
    %ab = arith.andi %tf, %ack : i64
    %is_ack = arith.cmpi ne, %ab, %c0 : i64
    %rb_ = arith.andi %tf, %rst : i64
    %is_rst = arith.cmpi ne, %rb_, %c0 : i64
    %active = arith.cmpi eq, %state, %c2 : i64
    %hs = func.call @has(%t, %f_sack) : (!llvm.ptr, i64) -> i1
    %ht = func.call @has(%t, %f_ts) : (!llvm.ptr, i64) -> i1
    %hw = func.call @has(%t, %f_ws) : (!llvm.ptr, i64) -> i1
    %o_sack = arith.ori %active, %hs : i1
    %o_ts0 = arith.ori %active, %ht : i1
    %o_ws = arith.ori %active, %hw : i1
    // RSTs carry no options.
    %true = arith.constant true
    %nrst = arith.xori %is_rst, %true : i1
    %o_ts = arith.andi %o_ts0, %nrst : i1
    // SACK blocks on pure ACKs only (data segments stay within the MSS).
    %rbp = layout.load %t, @tcp_conn::@rbuf : !llvm.ptr -> !llvm.ptr
    %nodata = arith.cmpi eq, %dlen, %c0 : i64
    %pa0 = arith.andi %is_ack, %nodata : i1
    %nsyn = arith.xori %is_syn, %true : i1
    %pa1 = arith.andi %pa0, %nsyn : i1
    %pa2 = arith.andi %pa1, %nrst : i1
    %pa = arith.andi %pa2, %hs : i1
    %blocks = llvm.alloca %c4 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    // A pending D-SACK block goes first (RFC 2883 §4) and is reported
    // once (rule 2); RFC 2018 blocks follow, most recent first (which puts
    // the interval holding an above-rcv.nxt duplicate second, rule 4).
    %dss = layout.load %t, @tcp_conn::@dsack_start : !llvm.ptr -> i64
    %dse = layout.load %t, @tcp_conn::@dsack_end : !llvm.ptr -> i64
    %hasds = arith.cmpi slt, %dss, %dse : i64
    %nb = scf.if %pa -> (i64) {
      %maxb = arith.select %ht, %c3, %c4 : i64
      %n = scf.if %hasds -> (i64) {
        llvm.store %dss, %blocks : i64, !llvm.ptr
        %dse_p = llvm.getelementptr %blocks[1] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %dse, %dse_p : i64, !llvm.ptr
        layout.store %dss, %t, @tcp_conn::@dsack_end : i64, !llvm.ptr
        %cold82 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        %dsacks_sent = layout.load %cold82, @tcp_cold::@dsacks_sent : !llvm.ptr -> i64
        %dsacks_sent_inc = arith.addi %dsacks_sent, %c1 : i64
        %cold83 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        layout.store %dsacks_sent_inc, %cold83, @tcp_cold::@dsacks_sent : i64, !llvm.ptr
        %b1 = llvm.getelementptr %blocks[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %mb = arith.subi %maxb, %c1 : i64
        %k = llvm.call @rbuf_sack(%rbp, %b1, %mb) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %k1 : i64
      } else {
        %k = llvm.call @rbuf_sack(%rbp, %blocks, %maxb) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %k : i64
      }
      scf.yield %n : i64
    } else {
      scf.yield %c0 : i64
    }
    // URG (RFC 9293 §3.8.5, MUST-62): every segment with SEG.SEQ before
    // SND.UP carries the urgent pointer SND.UP - SEG.SEQ (at most 65535;
    // a later segment carries the rest); SYNs and RSTs never do.
    %up = layout.load %t, @tcp_conn::@snd_up : !llvm.ptr -> i64
    %upset = arith.cmpi sgt, %up, %c0 : i64
    %ctl = arith.ori %is_syn, %is_rst : i1
    %nctl = arith.xori %ctl, %true : i1
    %u1 = arith.andi %upset, %nctl : i1
    %ups = func.call @seqof(%t, %up) : (!llvm.ptr, i64) -> i64
    %ud = func.call @sdiff(%ups, %seqv) : (i64, i64) -> i64
    %ahead = arith.cmpi sgt, %ud, %c0 : i64
    %urg = arith.andi %u1, %ahead : i1
    %umax = arith.constant 65535 : i64
    %uptr0 = arith.minsi %ud, %umax : i64
    %uptr = arith.select %urg, %uptr0, %c0 : i64
    %urgf = arith.constant 32 : i64
    %tfu = arith.ori %tf, %urgf : i64
    %tf1 = arith.select %urg, %tfu, %tf : i64
    // ECN (RFC 3168 §6.1): an active open's SYN offers ECN with ECE|CWR
    // unless it is a retransmission (§6.1.1.1); the SYN-ACK answers with
    // ECE when negotiated; on a negotiated connection every ACK carries
    // ECE while a CE mark is being echoed, and the first new data segment
    // after a window reduction carries CWR.  New data travels as ECT(0);
    // retransmissions, pure ACKs and control segments as Not-ECT
    // (§6.1.5, §6.1.4).
    %f_ecn = arith.constant 4194304 : i64
    %f_ecep = arith.constant 8388608 : i64
    %f_cwrp = arith.constant 16777216 : i64
    %f_synretx = arith.constant 1048576 : i64
    %c64f = arith.constant 64 : i64
    %c128f = arith.constant 128 : i64
    %c192f = arith.constant 192 : i64
    %ecnon = func.call @has(%t, %f_ecn) : (!llvm.ptr, i64) -> i1
    %sretx = func.call @has(%t, %f_synretx) : (!llvm.ptr, i64) -> i1
    %nsretx = arith.xori %sretx, %true : i1
    %syn_a0 = arith.andi %is_syn, %active : i1
    %syn_a = arith.andi %syn_a0, %nsretx : i1
    %nactive = arith.xori %active, %true : i1
    %syn_p0 = arith.andi %is_syn, %nactive : i1
    %syn_p = arith.andi %syn_p0, %ecnon : i1
    %ecep = func.call @has(%t, %f_ecep) : (!llvm.ptr, i64) -> i1
    %e0 = arith.andi %ecnon, %ecep : i1
    %e1 = arith.andi %e0, %is_ack : i1
    %e2 = arith.andi %e1, %nsyn : i1
    %ece_ack = arith.andi %e2, %nrst : i1
    %nxt_now = layout.load %t, @tcp_conn::@nxt : !llvm.ptr -> i64
    %fresh = arith.cmpi sge, %doff, %nxt_now : i64
    %hasdl = arith.cmpi sgt, %dlen, %c0 : i64
    %nd0 = arith.andi %hasdl, %fresh : i1
    %nd1 = arith.andi %nd0, %nsyn : i1
    %newdata = arith.andi %nd1, %nrst : i1
    %ect = arith.andi %newdata, %ecnon : i1
    %cwrp = func.call @has(%t, %f_cwrp) : (!llvm.ptr, i64) -> i1
    %cwr_now = arith.andi %ect, %cwrp : i1
    scf.if %cwr_now {
      func.call @fclr(%t, %f_cwrp) : (!llvm.ptr, i64) -> ()
    }
    %ef0 = arith.select %syn_a, %c192f, %c0 : i64
    %ef1 = arith.select %syn_p, %c64f, %c0 : i64
    %ef2 = arith.select %ece_ack, %c64f, %c0 : i64
    %ef3 = arith.select %cwr_now, %c128f, %c0 : i64
    %ef01 = arith.ori %ef0, %ef1 : i64
    %ef23 = arith.ori %ef2, %ef3 : i64
    %efl = arith.ori %ef01, %ef23 : i64
    %tf2 = arith.ori %tf1, %efl : i64
    // SYN options: template sack | ts << 1 | ws << 2 of @TCP_SYN_OPT_T.
    %ks = arith.extui %o_sack : i1 to i64
    %kt0 = arith.extui %o_ts : i1 to i64
    %kw0 = arith.extui %o_ws : i1 to i64
    %kt = arith.shli %kt0, %c1 : i64
    %kw = arith.shli %kw0, %c2 : i64
    %k01 = arith.ori %ks, %kt : i64
    %synk = arith.ori %k01, %kw : i64
    %optlen = scf.if %is_syn -> (i64) {
      %lt = llvm.mlir.addressof @TCP_SYN_OPT_LEN : !llvm.ptr
      %lp = llvm.getelementptr %lt[%synk] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %l8 = llvm.load %lp : !llvm.ptr -> i8
      %r = arith.extui %l8 : i8 to i64
      scf.yield %r : i64
    } else {
      %tl = arith.select %o_ts, %c12, %c0 : i64
      %hasb = arith.cmpi ugt, %nb, %c0 : i64
      %bl0 = arith.shli %nb, %c3 : i64
      %bl1 = arith.addi %bl0, %c4 : i64
      %bl = arith.select %hasb, %bl1, %c0 : i64
      %r = arith.addi %tl, %bl : i64
      scf.yield %r : i64
    }
    %hdr = arith.addi %optlen, %c20 : i64
    %total = arith.addi %hdr, %dlen : i64
    // Data for the device references the send ring (net/pktring.mlir:
    // header-only packet, payload by descriptor); a GSO burst's buffer
    // holds just the header, a single segment's keeps room for the
    // payload in case a path needs it linear (fragmentation, a hook or
    // local address appearing before it leaves).  Other paths copy.
    %mse = func.call @tcpo_mss_eff(%t) : (!llvm.ptr) -> i64
    %gso = arith.cmpi ugt, %dlen, %mse : i64
    %hasd = arith.cmpi ugt, %dlen, %c0 : i64
    %ra0 = layout.addr %t, @tcp_conn::@raddr : !llvm.ptr
    %devp = llvm.call @tcp_device_path(%ra0) : (!llvm.ptr) -> i1
    %zc = arith.andi %hasd, %devp : i1
    %zcgso = arith.andi %zc, %gso : i1
    %bufsz = arith.select %zcgso, %hdr, %total : i64
    %linlen = arith.select %zc, %hdr, %total : i64
    %pkt = llvm.call @pkt_alloc_cap(%bufsz) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %pkt, %null : !llvm.ptr
    scf.if %ok {
      %h = llvm.call @pkt_put(%pkt, %linlen) : (!llvm.ptr, i64) -> !llvm.ptr
      // pkt flags (net/netdrv.mlir): bit 10 don't fragment, TCP sizes its
      // segments by the path MTU (RFC 1191 §3, RFC 8201 §5.2); bits 8-9
      // ECT(0) (codepoint 2) on ECN data segments.
      %pf = layout.load %pkt, @pkt::@flags : !llvm.ptr -> i64
      %dfb = arith.constant 1024 : i64
      %ect0 = arith.constant 512 : i64
      %ectb = arith.select %ect, %ect0, %c0 : i64
      %pf1 = arith.ori %pf, %dfb : i64
      %pf2 = arith.ori %pf1, %ectb : i64
      layout.store %pf2, %pkt, @pkt::@flags : i64, !llvm.ptr
      layout.store %dep, %pkt, @pkt::@tstamp : i64, !llvm.ptr
      %finb = arith.constant 1 : i64
      %tfin = arith.andi %tf, %finb : i64
      %isfin = arith.cmpi ne, %tfin, %c0 : i64
      %seqsp = arith.ori %isfin, %hasdl : i1
      %ndl = arith.constant 1 : i64
      %nd = func.call @has(%t, %ndl) : (!llvm.ptr, i64) -> i1
      %cint = layout.constant @TXC_TCP_INTERACTIVE
      %cbulk = layout.constant @TXC_TCP_BULK
      %ccon = arith.select %nd, %cint, %cbulk : i64
      %cseg = arith.select %seqsp, %ccon, %cint : i64
      layout.store %cseg, %pkt, @pkt::@class : i64, !llvm.ptr
      // The connection's flow owner: the pair its segments arrive on
      // (tcp_input), so the driver transmits on that pair's queue.
      %own = layout.load %t, @tcp_conn::@owner : !llvm.ptr -> i32
      %own64 = arith.extui %own : i32 to i64
      %known = arith.cmpi ne, %own64, %c0 : i64
      scf.if %known {
        %c1o = arith.constant 1 : i64
        %pair = arith.subi %own64, %c1o : i64
        %c48o = arith.constant 48 : i64
        %ps = arith.shli %pair, %c48o : i64
        %valid = arith.constant -9223372036854775808 : i64
        %hint = arith.ori %ps, %valid : i64
        layout.store %hint, %pkt, @pkt::@rx_hash : i64, !llvm.ptr
      }
      %lport = layout.load %t, @tcp_conn::@lport : !llvm.ptr -> i64
      %rport = layout.load %t, @tcp_conn::@rport : !llvm.ptr -> i64
      llvm.call @be16_st(%h, %lport) : (!llvm.ptr, i64) -> ()
      %h2 = llvm.getelementptr %h[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be16_st(%h2, %rport) : (!llvm.ptr, i64) -> ()
      func.call @be32at(%h, %c4, %seqv) : (!llvm.ptr, i64, i64) -> ()
      %ackv = scf.if %is_ack -> (i64) {
        %a = func.call @tcpo_rcv_nxt_seq(%t) : (!llvm.ptr) -> i64
        layout.store %a, %t, @tcp_conn::@last_ack_sent : i64, !llvm.ptr
        func.call @fclr(%t, %f_acknow) : (!llvm.ptr, i64) -> ()
        layout.store %c0, %t, @tcp_conn::@delack_due : i64, !llvm.ptr
        layout.store %c0, %t, @tcp_conn::@unacked_segs : i64, !llvm.ptr
        scf.yield %a : i64
      } else {
        scf.yield %c0 : i64
      }
      func.call @be32at(%h, %c8, %ackv) : (!llvm.ptr, i64, i64) -> ()
      %dw = arith.shrui %hdr, %c2 : i64
      %doffb = arith.shli %dw, %c4 : i64
      func.call @st8(%h, %c12, %doffb) : (!llvm.ptr, i64, i64) -> ()
      func.call @st8(%h, %c13, %tf2) : (!llvm.ptr, i64, i64) -> ()
      %win = scf.if %is_rst -> (i64) {
        scf.yield %c0 : i64
      } else {
        %w = func.call @tcpo_rwin(%t, %is_syn) : (!llvm.ptr, i1) -> i64
        scf.yield %w : i64
      }
      %h14 = llvm.getelementptr %h[%c14] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be16_st(%h14, %win) : (!llvm.ptr, i64) -> ()
      %h16 = llvm.getelementptr %h[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be16_st(%h16, %c0) : (!llvm.ptr, i64) -> ()
      %h18 = llvm.getelementptr %h[%c18] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be16_st(%h18, %uptr) : (!llvm.ptr, i64) -> ()
      %tsval = func.call @ts_now(%t, %now) : (!llvm.ptr, i64) -> i64
      %tsr = layout.load %t, @tcp_conn::@ts_recent : !llvm.ptr -> i64
      %tsecr = arith.select %is_ack, %tsr, %c0 : i64
      // Options, 32-bit words from offset 20.
      %o1 = scf.if %is_syn -> (i64) {
        // The template, then MSS at 2, TSval / TSecr at 8 / 12 and the
        // window shift in the last byte.
        %tt = llvm.mlir.addressof @TCP_SYN_OPT_T : !llvm.ptr
        %toff = arith.muli %synk, %c20 : i64
        %tsrc = llvm.getelementptr %tt[%toff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %odst = llvm.getelementptr %h[%c20] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %cpy = llvm.call @memcpy(%odst, %tsrc, %optlen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %mssv = layout.load %t, @tcp_conn::@rcv_mss : !llvm.ptr -> i64
        %h22 = llvm.getelementptr %h[22] : (!llvm.ptr) -> !llvm.ptr, i8
        llvm.call @be16_st(%h22, %mssv) : (!llvm.ptr, i64) -> ()
        scf.if %o_ts {
          %q1 = arith.constant 28 : i64
          func.call @be32at(%h, %q1, %tsval) : (!llvm.ptr, i64, i64) -> ()
          %q2 = arith.constant 32 : i64
          func.call @be32at(%h, %q2, %tsecr) : (!llvm.ptr, i64, i64) -> ()
        }
        scf.if %o_ws {
          %sh = layout.load %t, @tcp_conn::@rcv_shift : !llvm.ptr -> i64
          %wo = arith.subi %hdr, %c1 : i64
          func.call @st8(%h, %wo, %sh) : (!llvm.ptr, i64, i64) -> ()
        }
        scf.yield %c0 : i64
      } else {
        %p1 = scf.if %o_ts -> (i64) {
          %w_nts = arith.constant 16844810 : i64
          func.call @be32at(%h, %c20, %w_nts) : (!llvm.ptr, i64, i64) -> ()
          %q1 = arith.constant 24 : i64
          func.call @be32at(%h, %q1, %tsval) : (!llvm.ptr, i64, i64) -> ()
          %q2 = arith.constant 28 : i64
          func.call @be32at(%h, %q2, %tsecr) : (!llvm.ptr, i64, i64) -> ()
          %q3 = arith.constant 32 : i64
          scf.yield %q3 : i64
        } else {
          scf.yield %c20 : i64
        }
        %hasb = arith.cmpi ugt, %nb, %c0 : i64
        scf.if %hasb {
          %w_sk = arith.constant 16844032 : i64
          %bl0 = arith.shli %nb, %c3 : i64
          %bl = arith.addi %bl0, %c2 : i64
          %wv = arith.ori %w_sk, %bl : i64
          func.call @be32at(%h, %p1, %wv) : (!llvm.ptr, i64, i64) -> ()
          %irs = layout.load %t, @tcp_conn::@irs : !llvm.ptr -> i64
          %base = arith.addi %irs, %c1 : i64
          %q0 = arith.addi %p1, %c4 : i64
          scf.for %i = %c0 to %nb step %c1 : i64 {
            %bo = arith.shli %i, %c4 : i64
            %bp = llvm.getelementptr %blocks[%bo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %bs = llvm.load %bp : !llvm.ptr -> i64
            %be_p = llvm.getelementptr %bp[1] : (!llvm.ptr) -> !llvm.ptr, i64
            %be = llvm.load %be_p : !llvm.ptr -> i64
            %ss0 = arith.addi %base, %bs : i64
            %ss = arith.andi %ss0, %mask : i64
            %es0 = arith.addi %base, %be : i64
            %es = arith.andi %es0, %mask : i64
            %wo = arith.shli %i, %c3 : i64
            %po = arith.addi %q0, %wo : i64
            func.call @be32at(%h, %po, %ss) : (!llvm.ptr, i64, i64) -> ()
            %po4 = arith.addi %po, %c4 : i64
            func.call @be32at(%h, %po4, %es) : (!llvm.ptr, i64, i64) -> ()
          }
        }
        scf.yield %c0 : i64
      }
      scf.if %zc {
        %rg = layout.load %t, @tcp_conn::@sbuf : !llvm.ptr -> !llvm.ptr
        llvm.call @pkt_attach(%pkt, %rg, %doff, %dlen) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      } else {
        scf.if %hasd {
          %dp = llvm.getelementptr %h[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %false = arith.constant false
          func.call @ring_copy(%t, %doff, %dp, %dlen, %false) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> ()
        }
      }
      // More data than one segment (tcpo_output's TSO bursts): a GSO
      // request, pkt +120 = MSS | gso_type << 32 (TCPV4 1, TCPV6 4).
      scf.if %gso {
        %c32g = arith.constant 32 : i64
        %ra = layout.addr %t, @tcp_conn::@raddr : !llvm.ptr
        %v4 = llvm.call @ipa_is4(%ra) : (!llvm.ptr) -> i1
        %ty = arith.select %v4, %c1, %c4 : i64
        %tys = arith.shli %ty, %c32g : i64
        %gv = arith.ori %mse, %tys : i64
        layout.store %gv, %pkt, @pkt::@gso : i64, !llvm.ptr
      }
      func.call @out_append(%t, %pkt) : (!llvm.ptr, !llvm.ptr) -> ()
      %segs_out = layout.load %t, @tcp_conn::@segs_out : !llvm.ptr -> i64
      %segs_out_inc = arith.addi %segs_out, %c1 : i64
      layout.store %segs_out_inc, %t, @tcp_conn::@segs_out : i64, !llvm.ptr
      llvm.call @tcp_count(%c1) : (i64) -> ()
    } else {
      %c10 = arith.constant 10 : i64
      llvm.call @tcp_count(%c10) : (i64) -> ()
    }
    return
  }

  func.func @tcpo_send_ack(%t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %ack = arith.constant 16 : i64
    %s = func.call @tcpo_nxt_seq(%t) : (!llvm.ptr) -> i64
    func.call @tcpo_build(%t, %ack, %s, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    return
  }

  func.func @tcpo_send_probe(%t: !llvm.ptr, %seqv: i64) {
    %c0 = arith.constant 0 : i64
    %ack = arith.constant 16 : i64
    func.call @tcpo_build(%t, %ack, %seqv, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    return
  }

  func.func @tcpo_send_rst(%t: !llvm.ptr) attributes {llvm.passthrough = ["noinline", "cold"]} {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %rst = arith.constant 4 : i64
    %synack = arith.constant 65536 : i64
    %s = func.call @tcpo_nxt_seq(%t) : (!llvm.ptr) -> i64
    llvm.call @tcp_count(%c7) : (i64) -> ()
    // RST+ACK once the peer's sequence space is known.
    %state = layout.load %t, @tcp_conn::@state : !llvm.ptr -> i64
    %c2 = arith.constant 2 : i64
    %sent = arith.cmpi ne, %state, %c2 : i64
    %ackf = arith.constant 20 : i64
    %f = arith.select %sent, %ackf, %rst : i64
    func.call @tcpo_build(%t, %f, %s, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    return
  }

  // SYN (SYN-SENT) or SYN-ACK (SYN-RECEIVED) at ISS; starts the RTO.
  func.func @tcpo_send_syn(%t: !llvm.ptr) attributes {llvm.passthrough = ["noinline", "cold"]} {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %synf = arith.constant 2 : i64
    %synack = arith.constant 18 : i64
    %state = layout.load %t, @tcp_conn::@state : !llvm.ptr -> i64
    %active = arith.cmpi eq, %state, %c2 : i64
    %f = arith.select %active, %synf, %synack : i64
    %iss = layout.load %t, @tcp_conn::@iss : !llvm.ptr -> i64
    func.call @tcpo_build(%t, %f, %iss, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %due = layout.load %t, @tcp_conn::@rto_due : !llvm.ptr -> i64
    %idle = arith.cmpi eq, %due, %c0 : i64
    scf.if %idle {
      %now = llvm.call @monotonic_ns() : () -> i64
      %rto = func.call @tcpo_rto(%t) : (!llvm.ptr) -> i64
      %d = arith.addi %now, %rto : i64
      layout.store %d, %t, @tcp_conn::@rto_due : i64, !llvm.ptr
    }
    return
  }

  //===-- output engine ---------------------------------------------------===//

  // Retransmits record r now.  Inside an undo episode a first
  // retransmission counts towards undo_retrans; a record sent a third
  // time makes the episode irreversible (RFC 3708 §3 (A.3): its D-SACK
  // could not prove the retransmissions spurious).
  func.func private @retransmit(%t: !llvm.ptr, %r: !llvm.ptr, %now: i64) {
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %ackpsh = arith.constant 24 : i64
    %s = layout.load %r, @tcp_sbrec::@start : !llvm.ptr -> i64
    %e = layout.load %r, @tcp_sbrec::@end : !llvm.ptr -> i64
    %len = arith.subi %e, %s : i64
    %pipe0 = func.call @tcpo_pipe(%t) : (!llvm.ptr) -> i64
    // A record longer than the effective MSS (sent before a path MTU
    // decrease, tcpo_mtu_reduced) leaves as one GSO packet with TSO, else
    // in pieces of the current MSS.
    %mse = func.call @tcpo_mss_eff(%t) : (!llvm.ptr) -> i64
    %tso = func.call @tso_ok(%t) : (!llvm.ptr) -> i1
    %big = arith.cmpi sgt, %len, %mse : i64
    %true0 = arith.constant true
    %ntso = arith.xori %tso, %true0 : i1
    %split = arith.andi %big, %ntso : i1
    %step0 = arith.select %split, %mse, %len : i64
    %step = arith.maxsi %step0, %c1 : i64
    %stm1 = arith.subi %step, %c1 : i64
    %lr = arith.addi %len, %stm1 : i64
    %pieces = arith.divsi %lr, %step : i64
    scf.for %j = %c0 to %pieces step %c1 : i64 {
      %jo = arith.muli %j, %step : i64
      %po = arith.addi %s, %jo : i64
      %rest = arith.subi %e, %po : i64
      %pl = arith.minsi %rest, %step : i64
      %seqv = func.call @seqof(%t, %po) : (!llvm.ptr, i64) -> i64
      func.call @tcpo_build(%t, %ackpsh, %seqv, %po, %pl) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    }
    %f = layout.load %r, @tcp_sbrec::@flags : !llvm.ptr -> i64
    %lb = arith.constant 2 : i64
    %wl = arith.andi %f, %lb : i64
    %waslost = arith.cmpi ne, %wl, %c0 : i64
    // A new transmission takes a new delivery-rate snapshot; a lost record
    // was out of the pipe, a probed one still counts in it.
    %cc = layout.addr %t, @tcp_conn::@cc : !llvm.ptr
    %pl = arith.subi %pipe0, %len : i64
    %before = arith.select %waslost, %pipe0, %pl : i64
    %snap = layout.addr %r, @tcp_sbrec::@snap : !llvm.ptr
    %app = llvm.call @cc_rate_sent(%cc, %snap, %now, %before, %len) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
    scf.if %waslost {
      %neg = arith.subi %c0, %len : i64
      %lost_bytes = layout.load %t, @tcp_conn::@lost_bytes : !llvm.ptr -> i64
      %lost_bytes_inc = arith.addi %lost_bytes, %neg : i64
      layout.store %lost_bytes_inc, %t, @tcp_conn::@lost_bytes : i64, !llvm.ptr
    }
    %rb = arith.andi %f, %c4 : i64
    %again = arith.cmpi ne, %rb, %c0 : i64
    %cold84 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %kind = layout.load %cold84, @tcp_cold::@undo_episode : !llvm.ptr -> i64
    %ep = arith.cmpi ne, %kind, %c0 : i64
    scf.if %ep {
      scf.if %again {
        %cold85 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        layout.store %c0, %cold85, @tcp_cold::@undo_episode : i64, !llvm.ptr
      } else {
        %cold86 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        %undo_retrans = layout.load %cold86, @tcp_cold::@undo_retrans : !llvm.ptr -> i64
        %undo_retrans_inc = arith.addi %undo_retrans, %c1 : i64
        %cold87 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        layout.store %undo_retrans_inc, %cold87, @tcp_cold::@undo_retrans : i64, !llvm.ptr
      }
    }
    %true = arith.constant true
    %first = arith.xori %again, %true : i1
    %epfirst = arith.andi %ep, %first : i1
    %m = arith.constant -3 : i64
    %f1 = arith.andi %f, %m : i64
    %f2 = arith.ori %f1, %c4 : i64
    %multi = arith.select %again, %c8, %c0 : i64
    %f3 = arith.ori %f2, %multi : i64
    %inep = arith.select %epfirst, %c32, %c0 : i64
    %f4a = arith.ori %f3, %inep : i64
    %c64 = arith.constant 64 : i64
    %nm64 = arith.constant -65 : i64
    %f4b = arith.andi %f4a, %nm64 : i64
    %appb = arith.select %app, %c64, %c0 : i64
    %f4 = arith.ori %f4b, %appb : i64
    layout.store %f4, %r, @tcp_sbrec::@flags : i64, !llvm.ptr
    layout.store %now, %r, @tcp_sbrec::@xmit_ts : i64, !llvm.ptr
    // The record leaves transmission-time order (rack_detect).
    %hi = layout.load %t, @tcp_conn::@rack_retx_hi : !llvm.ptr -> i64
    %hi1 = arith.maxsi %hi, %e : i64
    layout.store %hi1, %t, @tcp_conn::@rack_retx_hi : i64, !llvm.ptr
    func.call @prr_sent(%t, %len) : (!llvm.ptr, i64) -> ()
    %retrans = layout.load %t, @tcp_conn::@retrans : !llvm.ptr -> i64
    %retrans_inc = arith.addi %retrans, %c1 : i64
    layout.store %retrans_inc, %t, @tcp_conn::@retrans : i64, !llvm.ptr
    %c4s = arith.constant 4 : i64
    llvm.call @tcp_count(%c4s) : (i64) -> ()
    return
  }

  // Path MTU decrease (RFC 1191 §6.4, RFC 8201 §5.4; Linux
  // tcp_simple_retransmit): the send MSS drops to mss, every outstanding
  // record longer than the new effective MSS is marked lost, and the output
  // engine resends them at once in segments of the new size.  A Packet Too
  // Big signals no congestion, so cwnd and ssthresh stay.  O(records).
  func.func @tcpo_mtu_reduced(%t: !llvm.ptr, %mss: i64, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    layout.store %mss, %t, @tcp_conn::@snd_mss : i64, !llvm.ptr
    %mse = func.call @tcpo_mss_eff(%t) : (!llvm.ptr) -> i64
    %n = layout.load %t, @tcp_conn::@sb_count : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %r = func.call @rec(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %s = layout.load %r, @tcp_sbrec::@start : !llvm.ptr -> i64
      %e = layout.load %r, @tcp_sbrec::@end : !llvm.ptr -> i64
      %len = arith.subi %e, %s : i64
      %over = arith.cmpi sgt, %len, %mse : i64
      scf.if %over {
        func.call @rec_mark(%t, %r, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      }
    }
    func.call @tcpo_output(%t, %now) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @sending_state(%t: !llvm.ptr) -> i1 {
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %s = layout.load %t, @tcp_conn::@state : !llvm.ptr -> i64
    %a = arith.cmpi eq, %s, %c4 : i64
    %b = arith.cmpi eq, %s, %c5 : i64
    %c = arith.cmpi eq, %s, %c7 : i64
    %d = arith.cmpi eq, %s, %c8 : i64
    %e = arith.cmpi eq, %s, %c9 : i64
    %ab = arith.ori %a, %b : i1
    %cd = arith.ori %c, %d : i1
    %abcd = arith.ori %ab, %cd : i1
    %r = arith.ori %abcd, %e : i1
    return %r : i1
  }

  // Something occupies sequence space beyond snd.una (data or our FIN).
  func.func private @outstanding(%t: !llvm.ptr) -> i1 {
    %finsent = arith.constant 128 : i64
    %finacked = arith.constant 256 : i64
    %u = layout.load %t, @tcp_conn::@una : !llvm.ptr -> i64
    %n = layout.load %t, @tcp_conn::@nxt : !llvm.ptr -> i64
    %d = arith.cmpi ugt, %n, %u : i64
    %fs = func.call @has(%t, %finsent) : (!llvm.ptr, i64) -> i1
    %fa = func.call @has(%t, %finacked) : (!llvm.ptr, i64) -> i1
    %true = arith.constant true
    %nfa = arith.xori %fa, %true : i1
    %f = arith.andi %fs, %nfa : i1
    %r = arith.ori %d, %f : i1
    return %r : i1
  }

  func.func private @pto(%t: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c184 = arith.constant 184 : i64
    %wcdel = arith.constant 200000000 : i64
    %floor = arith.constant 10000000 : i64
    %r = layout.addr %t, @tcp_conn::@rtt : !llvm.ptr
    %srtt = llvm.call @rtt_srtt_ns(%r) : (!llvm.ptr) -> i64
    %has = llvm.call @rtt_has_sample(%r) : (!llvm.ptr) -> i1
    %rto = llvm.call @rtt_rto_ns(%r) : (!llvm.ptr) -> i64
    %two = arith.shli %srtt, %c1 : i64
    %pipe = func.call @tcpo_pipe(%t) : (!llvm.ptr) -> i64
    %mss = func.call @tcpo_mss_eff(%t) : (!llvm.ptr) -> i64
    %one = arith.cmpi sle, %pipe, %mss : i64
    %plus = arith.addi %two, %wcdel : i64
    %p0 = arith.select %one, %plus, %two : i64
    %sec = arith.constant 1000000000 : i64
    %p1 = arith.select %has, %p0, %sec : i64
    %p2 = arith.minui %p1, %rto : i64
    %p3 = arith.maxui %p2, %floor : i64
    return %p3 : i64
  }

  // Sends what the windows allow; arms RTO / TLP / persist deadlines.
  // TCP segmentation offload (virtio-net HOST_TSO4 / HOST_TSO6 for the
  // connection's family) may carry new data when the segments reach the
  // device (tcp_device_path) and no urgent data lies ahead of snd.nxt
  // (every segment the device cuts would repeat URG).
  func.func private @tso_ok(%t: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %tso4 = arith.constant 2048 : i64
    %tso6 = arith.constant 4096 : i64
    %feat = llvm.call @net_features() : () -> i64
    %ra = layout.addr %t, @tcp_conn::@raddr : !llvm.ptr
    %v4 = llvm.call @ipa_is4(%ra) : (!llvm.ptr) -> i1
    %bit = arith.select %v4, %tso4, %tso6 : i64
    %fb = arith.andi %feat, %bit : i64
    %hasf = arith.cmpi ne, %fb, %c0 : i64
    %dev = llvm.call @tcp_device_path(%ra) : (!llvm.ptr) -> i1
    %has = arith.andi %hasf, %dev : i1
    %up = layout.load %t, @tcp_conn::@snd_up : !llvm.ptr -> i64
    %nx = layout.load %t, @tcp_conn::@nxt : !llvm.ptr -> i64
    %ahead = arith.cmpi sgt, %up, %nx : i64
    %true = arith.constant true
    %clear = arith.xori %ahead, %true : i1
    %r = arith.andi %has, %clear : i1
    return %r : i1
  }

  func.func @tcpo_output(%t: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sbmax = layout.constant @TCP_SB_RECS
    %f_nodelay = arith.constant 1 : i64
    %f_sack = arith.constant 4 : i64
    %f_finq = arith.constant 64 : i64
    %f_finsent = arith.constant 128 : i64
    %f_rec = arith.constant 8192 : i64
    %ackf = arith.constant 16 : i64
    %ackpsh = arith.constant 24 : i64
    %finack = arith.constant 17 : i64
    %true = arith.constant true
    %go = func.call @sending_state(%t) : (!llvm.ptr) -> i1
    scf.if %go {
      %cc = layout.addr %t, @tcp_conn::@cc : !llvm.ptr
      // In fast recovery PRR's window (inflight + SndCnt of the latest
      // ACK) replaces the controller's.
      %prr = func.call @prr_on(%t) : (!llvm.ptr) -> i1
      %cwnd = scf.if %prr -> (i64) {
        %cold = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        %pc = layout.load %cold, @tcp_cold::@prr_cwnd : !llvm.ptr -> i64
        scf.yield %pc : i64
      } else {
        %cw = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
        scf.yield %cw : i64
      }
      // 1. Lost segments, oldest first; the scan ends after the last one
      // (lost_bytes counts the LOST, un-SACKed records).
      %n = layout.load %t, @tcp_conn::@sb_count : !llvm.ptr -> i64
      %lost0 = layout.load %t, @tcp_conn::@lost_bytes : !llvm.ptr -> i64
      %scan:2 = scf.while (%i = %c0, %left = %lost0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi slt, %i, %n : i64
        %owed = arith.cmpi sgt, %left, %c0 : i64
        %scango = arith.andi %more, %owed : i1
        scf.condition(%scango) %i, %left : i64, i64
      } do {
      ^bb0(%i: i64, %left: i64):
        %r = func.call @rec(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %f = layout.load %r, @tcp_sbrec::@flags : !llvm.ptr -> i64
        %lb = arith.constant 3 : i64
        %fl = arith.andi %f, %lb : i64
        %c2 = arith.constant 2 : i64
        %lost = arith.cmpi eq, %fl, %c2 : i64
        %s = layout.load %r, @tcp_sbrec::@start : !llvm.ptr -> i64
        %e = layout.load %r, @tcp_sbrec::@end : !llvm.ptr -> i64
        %len = arith.subi %e, %s : i64
        %left1 = arith.subi %left, %len : i64
        %left2 = arith.select %lost, %left1, %left : i64
        scf.if %lost {
          %pipe = func.call @tcpo_pipe(%t) : (!llvm.ptr) -> i64
          %pl = arith.addi %pipe, %len : i64
          %fits = arith.cmpi sle, %pl, %cwnd : i64
          %empty = arith.cmpi sle, %pipe, %c0 : i64
          %force = layout.load %t, @tcp_conn::@force_rexmit : !llvm.ptr -> i64
          %forced = arith.cmpi ne, %force, %c0 : i64
          %can0 = arith.ori %fits, %empty : i1
          %can = arith.ori %can0, %forced : i1
          scf.if %can {
            func.call @retransmit(%t, %r, %now) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            layout.store %c0, %t, @tcp_conn::@force_rexmit : i64, !llvm.ptr
          }
        }
        %i1 = arith.addi %i, %c1 : i64
        scf.yield %i1, %left2 : i64, i64
      }
      // 2. New data, every segment the windows allow.  With a pacing rate
      // (tcp_pacing_rate, net/tcp_cc.mlir: the controller's rate in
      // bytes/s; 0 = unpaced) each segment departs at
      // dep = max(pace_next, now) and moves pace_next to dep + len / rate:
      // Earliest-Departure-Time pacing (Linux tcp_wstamp_ns with sch_fq).
      // The segment carries dep in @pkt::@tstamp and the TX scheduler
      // (net/txsched.mlir) releases it on time with an exact timer, so
      // TCP itself never holds data back for pacing.  The scoreboard
      // record's transmission time is the departure, as RACK expects.
      %mss = func.call @tcpo_mss_eff(%t) : (!llvm.ptr) -> i64
      %nodelay = func.call @has(%t, %f_nodelay) : (!llvm.ptr, i64) -> i1
      %finq = func.call @has(%t, %f_finq) : (!llvm.ptr, i64) -> i1
      %rate = llvm.call @tcp_pacing_rate(%t) : (!llvm.ptr) -> i64
      %pace = arith.cmpi sgt, %rate, %c0 : i64
      %f_cwrp = arith.constant 16777216 : i64
      %limited = scf.while (%lim = %c0) : (i64) -> i64 {
        %u = layout.load %t, @tcp_conn::@una : !llvm.ptr -> i64
        %nx = layout.load %t, @tcp_conn::@nxt : !llvm.ptr -> i64
        %wr = layout.load %t, @tcp_conn::@wr : !llvm.ptr -> i64
        %wnd = layout.load %t, @tcp_conn::@snd_wnd : !llvm.ptr -> i64
        %avail = arith.subi %wr, %nx : i64
        %wend = arith.addi %u, %wnd : i64
        %wroom = arith.subi %wend, %nx : i64
        %pipe = func.call @tcpo_pipe(%t) : (!llvm.ptr) -> i64
        %croom = arith.subi %cwnd, %pipe : i64
        %cnt = layout.load %t, @tcp_conn::@sb_count : !llvm.ptr -> i64
        %sbok = arith.cmpi ult, %cnt, %sbmax : i64
        %l1 = arith.minsi %avail, %mss : i64
        %l2 = arith.minsi %l1, %wroom : i64
        %len = arith.minsi %l2, %croom : i64
        %pos = arith.cmpi sgt, %len, %c0 : i64
        %full = arith.cmpi eq, %len, %mss : i64
        %tail = arith.cmpi eq, %len, %avail : i64
        %idle = arith.cmpi eq, %nx, %u : i64
        %ok1 = arith.ori %idle, %nodelay : i1
        %ok2 = arith.ori %ok1, %finq : i1
        %tailok = arith.andi %tail, %ok2 : i1
        %maxw = layout.load %t, @tcp_conn::@max_snd_wnd : !llvm.ptr -> i64
        %halfw = arith.shrui %maxw, %c1 : i64
        %wlim = arith.cmpi slt, %len, %avail : i64
        %bigw = arith.cmpi sge, %len, %halfw : i64
        %wok = arith.andi %wlim, %bigw : i1
        %s1 = arith.ori %full, %tailok : i1
        %s2 = arith.ori %s1, %wok : i1
        %s3 = arith.andi %s2, %pos : i1
        %send = arith.andi %s3, %sbok : i1
        // cwnd-limited: data waiting and the congestion window is the bound.
        %hasdata = arith.cmpi sgt, %avail, %c0 : i64
        %cl = arith.cmpi sle, %croom, %mss : i64
        %cwl = arith.andi %hasdata, %cl : i1
        %cwli = arith.extui %cwl : i1 to i64
        %lim2 = arith.ori %lim, %cwli : i64
        scf.condition(%send) %lim2 : i64
      } do {
      ^bb0(%lim: i64):
        %u = layout.load %t, @tcp_conn::@una : !llvm.ptr -> i64
        %nx = layout.load %t, @tcp_conn::@nxt : !llvm.ptr -> i64
        %wr = layout.load %t, @tcp_conn::@wr : !llvm.ptr -> i64
        %wnd = layout.load %t, @tcp_conn::@snd_wnd : !llvm.ptr -> i64
        %avail = arith.subi %wr, %nx : i64
        %wend = arith.addi %u, %wnd : i64
        %wroom = arith.subi %wend, %nx : i64
        %pipe = func.call @tcpo_pipe(%t) : (!llvm.ptr) -> i64
        %croom = arith.subi %cwnd, %pipe : i64
        %l1 = arith.minsi %avail, %mss : i64
        %l2 = arith.minsi %l1, %wroom : i64
        %len1 = arith.minsi %l2, %croom : i64
        // TSO: a full segment grows to as many full segments as the data,
        // the windows, a 64 KiB IP packet and the free scoreboard records
        // allow; the device cuts it into MSS-sized segments, and each one
        // keeps its own scoreboard record.
        %fullseg = arith.cmpi eq, %len1, %mss : i64
        %tso = func.call @tso_ok(%t) : (!llvm.ptr) -> i1
        // A pending CWR goes on one segment only (no GSO ECN request).
        %cwrq = func.call @has(%t, %f_cwrp) : (!llvm.ptr, i64) -> i1
        %ncwr = arith.xori %cwrq, %true : i1
        %burst0 = arith.andi %fullseg, %tso : i1
        %burst = arith.andi %burst0, %ncwr : i1
        %len = scf.if %burst -> (i64) {
          %r0 = arith.minsi %avail, %wroom : i64
          %r1 = arith.minsi %r0, %croom : i64
          %gmax = arith.constant 65455 : i64
          %r2 = arith.minsi %r1, %gmax : i64
          %k0 = arith.divsi %r2, %mss : i64
          %cntb = layout.load %t, @tcp_conn::@sb_count : !llvm.ptr -> i64
          %recroom = arith.subi %sbmax, %cntb : i64
          %k1 = arith.minsi %k0, %recroom : i64
          %k = arith.maxsi %k1, %c1 : i64
          %bl = arith.muli %k, %mss : i64
          scf.yield %bl : i64
        } else {
          scf.yield %len1 : i64
        }
        %pn0 = layout.load %t, @tcp_conn::@pace_next : !llvm.ptr -> i64
        %dep0 = arith.maxsi %pn0, %now : i64
        %dep = arith.select %pace, %dep0, %c0 : i64
        %xt = arith.maxsi %dep, %now : i64
        %tail = arith.cmpi eq, %len, %avail : i64
        %fl = arith.select %tail, %ackpsh, %ackf : i64
        %seqv = func.call @seqof(%t, %nx) : (!llvm.ptr, i64) -> i64
        func.call @build_seg(%t, %fl, %seqv, %nx, %len, %dep) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
        %end = arith.addi %nx, %len : i64
        %mssm1 = arith.subi %mss, %c1 : i64
        %lr = arith.addi %len, %mssm1 : i64
        %nsegs = arith.divsi %lr, %mss : i64
        scf.for %j = %c0 to %nsegs step %c1 : i64 {
          %jo = arith.muli %j, %mss : i64
          %rs = arith.addi %nx, %jo : i64
          %re0 = arith.addi %rs, %mss : i64
          %re = arith.minsi %re0, %end : i64
          func.call @rec_push(%t, %rs, %re, %xt) : (!llvm.ptr, i64, i64, i64) -> ()
        }
        layout.store %end, %t, @tcp_conn::@nxt : i64, !llvm.ptr
        func.call @prr_sent(%t, %len) : (!llvm.ptr, i64) -> ()
        scf.if %pace {
          %giga = arith.constant 1000000000 : i64
          %num = arith.muli %len, %giga : i64
          %gap = arith.divui %num, %rate : i64
          %pn1 = arith.addi %dep, %gap : i64
          layout.store %pn1, %t, @tcp_conn::@pace_next : i64, !llvm.ptr
        }
        // TLP after new data (RFC 8985 §7.2), outside recovery.
        %sk = func.call @has(%t, %f_sack) : (!llvm.ptr, i64) -> i1
        %rec = func.call @has(%t, %f_rec) : (!llvm.ptr, i64) -> i1
        %nrec = arith.xori %rec, %true : i1
        %arm = arith.andi %sk, %nrec : i1
        scf.if %arm {
          %p = func.call @pto(%t) : (!llvm.ptr) -> i64
          %d = arith.addi %xt, %p : i64
          layout.store %d, %t, @tcp_conn::@tlp_due : i64, !llvm.ptr
        }
        scf.yield %lim : i64
      }
      layout.store %limited, %t, @tcp_conn::@cwnd_limited : i64, !llvm.ptr
      // Application-limited (draft-ietf-ccwg-bbr-07 §4.1.2.4): nothing
      // unsent, room in cwnd and no lost data waiting.
      %nxa = layout.load %t, @tcp_conn::@nxt : !llvm.ptr -> i64
      %wra = layout.load %t, @tcp_conn::@wr : !llvm.ptr -> i64
      %pipea = func.call @tcpo_pipe(%t) : (!llvm.ptr) -> i64
      %lostb = layout.load %t, @tcp_conn::@lost_bytes : !llvm.ptr -> i64
      %unsent0 = arith.cmpi eq, %nxa, %wra : i64
      %room = arith.cmpi slt, %pipea, %cwnd : i64
      %nolost = arith.cmpi eq, %lostb, %c0 : i64
      %al0 = arith.andi %unsent0, %room : i1
      %applim = arith.andi %al0, %nolost : i1
      scf.if %applim {
        llvm.call @cc_rate_app_limited(%cc, %pipea) : (!llvm.ptr, i64) -> ()
      }
      // 3. FIN after the last data byte.
      %nx = layout.load %t, @tcp_conn::@nxt : !llvm.ptr -> i64
      %wr = layout.load %t, @tcp_conn::@wr : !llvm.ptr -> i64
      %alls = arith.cmpi eq, %nx, %wr : i64
      %fsent = func.call @has(%t, %f_finsent) : (!llvm.ptr, i64) -> i1
      %nfs = arith.xori %fsent, %true : i1
      %f1 = arith.andi %finq, %nfs : i1
      %sendfin = arith.andi %f1, %alls : i1
      scf.if %sendfin {
        layout.store %wr, %t, @tcp_conn::@fin_off : i64, !llvm.ptr
        %seqv = func.call @seqof(%t, %wr) : (!llvm.ptr, i64) -> i64
        func.call @tcpo_build(%t, %finack, %seqv, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        func.call @fset(%t, %f_finsent) : (!llvm.ptr, i64) -> ()
      }
      // 4. Timers.
      %out = func.call @outstanding(%t) : (!llvm.ptr) -> i1
      %rto_d = layout.load %t, @tcp_conn::@rto_due : !llvm.ptr -> i64
      %norto = arith.cmpi eq, %rto_d, %c0 : i64
      %armrto = arith.andi %out, %norto : i1
      scf.if %armrto {
        %rto = func.call @tcpo_rto(%t) : (!llvm.ptr) -> i64
        %d = arith.addi %now, %rto : i64
        layout.store %d, %t, @tcp_conn::@rto_due : i64, !llvm.ptr
      }
      %nout = arith.xori %out, %true : i1
      scf.if %nout {
        layout.store %c0, %t, @tcp_conn::@rto_due : i64, !llvm.ptr
        layout.store %c0, %t, @tcp_conn::@tlp_due : i64, !llvm.ptr
      }
      %wnd = layout.load %t, @tcp_conn::@snd_wnd : !llvm.ptr -> i64
      %u = layout.load %t, @tcp_conn::@una : !llvm.ptr -> i64
      %wend = arith.addi %u, %wnd : i64
      %blocked = arith.cmpi sle, %wend, %nx : i64
      %queued = arith.cmpi ugt, %wr, %nx : i64
      %p1 = arith.andi %blocked, %queued : i1
      %persist = arith.andi %p1, %nout : i1
      %pd = layout.load %t, @tcp_conn::@persist_due : !llvm.ptr -> i64
      scf.if %persist {
        %none = arith.cmpi eq, %pd, %c0 : i64
        scf.if %none {
          %rto = func.call @tcpo_rto(%t) : (!llvm.ptr) -> i64
          %d = arith.addi %now, %rto : i64
          layout.store %d, %t, @tcp_conn::@persist_due : i64, !llvm.ptr
        }
      } else {
        // The backoff (cold) is non-zero only while persist runs.
        %wasp = arith.cmpi ne, %pd, %c0 : i64
        scf.if %wasp {
          layout.store %c0, %t, @tcp_conn::@persist_due : i64, !llvm.ptr
          %cold88 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
          layout.store %c0, %cold88, @tcp_cold::@persist_backoff : i64, !llvm.ptr
        }
      }
    }
    return
  }

  //===-- acknowledgement processing --------------------------------------===//

  // RACK: record r (end `e`, sent at `xt`) was just delivered.
  func.func private @rack_update(%t: !llvm.ptr, %r: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %e = layout.load %r, @tcp_sbrec::@end : !llvm.ptr -> i64
    %xt = layout.load %r, @tcp_sbrec::@xmit_ts : !llvm.ptr -> i64
    %f = layout.load %r, @tcp_sbrec::@flags : !llvm.ptr -> i64
    %rt = arith.andi %f, %c4 : i64
    %retx = arith.cmpi ne, %rt, %c0 : i64
    %rtt = arith.subi %now, %xt : i64
    %rs = layout.addr %t, @tcp_conn::@rtt : !llvm.ptr
    %minrtt = llvm.call @rtt_min_ns(%rs) : (!llvm.ptr) -> i64
    %hasmin = llvm.call @rtt_has_sample(%rs) : (!llvm.ptr) -> i1
    %short = arith.cmpi slt, %rtt, %minrtt : i64
    %sh = arith.andi %short, %hasmin : i1
    %skip = arith.andi %retx, %sh : i1
    %true = arith.constant true
    %use = arith.xori %skip, %true : i1
    scf.if %use {
      %rx = layout.load %t, @tcp_conn::@rack_xmit_ts : !llvm.ptr -> i64
      %re = layout.load %t, @tcp_conn::@rack_end : !llvm.ptr -> i64
      %later = arith.cmpi sgt, %xt, %rx : i64
      %same = arith.cmpi eq, %xt, %rx : i64
      %beyond = arith.cmpi sgt, %e, %re : i64
      %tie = arith.andi %same, %beyond : i1
      %newer = arith.ori %later, %tie : i1
      scf.if %newer {
        layout.store %xt, %t, @tcp_conn::@rack_xmit_ts : i64, !llvm.ptr
        layout.store %e, %t, @tcp_conn::@rack_end : i64, !llvm.ptr
        layout.store %rtt, %t, @tcp_conn::@rack_rtt : i64, !llvm.ptr
      }
    }
    // Reordering (step 3): a never-retransmitted segment delivered below
    // the highest end already delivered.
    %fack = layout.load %t, @tcp_conn::@rack_fack : !llvm.ptr -> i64
    %below0 = arith.cmpi slt, %e, %fack : i64
    %orig = arith.xori %retx, %true : i1
    %below = arith.andi %below0, %orig : i1
    scf.if %below {
      layout.store %c1, %t, @tcp_conn::@reord_seen : i64, !llvm.ptr
    }
    %nf = arith.maxsi %fack, %e : i64
    layout.store %nf, %t, @tcp_conn::@rack_fack : i64, !llvm.ptr
    return
  }

  // RACK loss detection (RFC 8985 §6.2 step 5): marks lost records and
  // returns the time until the next record would be lost (0 = none).
  func.func private @rack_detect(%t: !llvm.ptr, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %f_rec = arith.constant 8192 : i64
    %rs = layout.addr %t, @tcp_conn::@rtt : !llvm.ptr
    %minrtt = llvm.call @rtt_min_ns(%rs) : (!llvm.ptr) -> i64
    %srtt = llvm.call @rtt_srtt_ns(%rs) : (!llvm.ptr) -> i64
    // reo_wnd = min(reo_wnd_mult * min_RTT / 4, SRTT) (step 4).
    %mult = layout.load %t, @tcp_conn::@reo_wnd_mult : !llvm.ptr -> i64
    %q = arith.shrui %minrtt, %c2 : i64
    %qm = arith.muli %q, %mult : i64
    %reo0 = arith.minui %qm, %srtt : i64
    %seen = layout.load %t, @tcp_conn::@reord_seen : !llvm.ptr -> i64
    %noseen = arith.cmpi eq, %seen, %c0 : i64
    %inrec = func.call @has(%t, %f_rec) : (!llvm.ptr, i64) -> i1
    %sacked = layout.load %t, @tcp_conn::@sacked_bytes : !llvm.ptr -> i64
    %mss = layout.load %t, @tcp_conn::@snd_mss : !llvm.ptr -> i64
    %thr = arith.muli %mss, %c3 : i64
    %many = arith.cmpi sge, %sacked, %thr : i64
    %z0 = arith.ori %inrec, %many : i1
    %zero = arith.andi %noseen, %z0 : i1
    %reo = arith.select %zero, %c0, %reo0 : i64
    %rx = layout.load %t, @tcp_conn::@rack_xmit_ts : !llvm.ptr -> i64
    %re = layout.load %t, @tcp_conn::@rack_end : !llvm.ptr -> i64
    %rrtt = layout.load %t, @tcp_conn::@rack_rtt : !llvm.ptr -> i64
    %n = layout.load %t, @tcp_conn::@sb_count : !llvm.ptr -> i64
    // The records from rack_retx_hi on are in transmission-time order
    // (never retransmitted, departures non-decreasing: rec_push), so the
    // first of them not sent before RACK.xmit_ts ends the scan: every
    // later one is not either (Linux walks its time-sorted
    // tsorted_sent_queue the same way).
    %hi = layout.load %t, @tcp_conn::@rack_retx_hi : !llvm.ptr -> i64
    %true = arith.constant true
    %scan:2 = scf.while (%i = %c0, %w = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %i, %n : i64
      scf.condition(%more) %i, %w : i64, i64
    } do {
    ^bb0(%i: i64, %w: i64):
      %r = func.call @rec(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %f = layout.load %r, @tcp_sbrec::@flags : !llvm.ptr -> i64
      %sl = arith.andi %f, %c3 : i64
      %live = arith.cmpi eq, %sl, %c0 : i64
      %xt = layout.load %r, @tcp_sbrec::@xmit_ts : !llvm.ptr -> i64
      %e = layout.load %r, @tcp_sbrec::@end : !llvm.ptr -> i64
      %s = layout.load %r, @tcp_sbrec::@start : !llvm.ptr -> i64
      %older = arith.cmpi slt, %xt, %rx : i64
      %same = arith.cmpi eq, %xt, %rx : i64
      %lower = arith.cmpi slt, %e, %re : i64
      %tie = arith.andi %same, %lower : i1
      %before = arith.ori %older, %tie : i1
      %ordered = arith.cmpi sge, %s, %hi : i64
      %after = arith.xori %before, %true : i1
      %stop = arith.andi %ordered, %after : i1
      %cand = arith.andi %live, %before : i1
      %nw = scf.if %cand -> (i64) {
        %a = arith.addi %xt, %rrtt : i64
        %b = arith.addi %a, %reo : i64
        %rem = arith.subi %b, %now : i64
        %due = arith.cmpi sle, %rem, %c0 : i64
        %x = scf.if %due -> (i64) {
          func.call @rec_mark(%t, %r, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          scf.yield %w : i64
        } else {
          %m = arith.maxsi %w, %rem : i64
          scf.yield %m : i64
        }
        scf.yield %x : i64
      } else {
        scf.yield %w : i64
      }
      %i1 = arith.addi %i, %c1 : i64
      %inext = arith.select %stop, %n, %i1 : i64
      scf.yield %inext, %nw : i64, i64
    }
    return %scan#1 : i64
  }

  // Opens an undo episode before a congestion-window reduction (kind 1
  // fast recovery, 2 RTO): RFC 4015 §3.1 step (0) stores pipe_prev =
  // max(FlightSize, ssthresh), SRTT_prev = SRTT + 2G, RTTVAR_prev and the
  // controller state (cc_save); undo_retrans restarts and the retained records forget
  // the previous episode's retransmissions.  Nothing when D-SACK showed
  // network duplication (RFC 3708 §3 (A.4)).
  func.func private @undo_begin(%t: !llvm.ptr, %kind: i64, %now: i64) attributes {llvm.passthrough = ["noinline", "cold"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %g2 = arith.constant 2000000 : i64
    %f_noundo = arith.constant 32768 : i64
    %off = func.call @has(%t, %f_noundo) : (!llvm.ptr, i64) -> i1
    %true = arith.constant true
    %on = arith.xori %off, %true : i1
    scf.if %on {
      %cc = layout.addr %t, @tcp_conn::@cc : !llvm.ptr
      %rs = layout.addr %t, @tcp_conn::@rtt : !llvm.ptr
      %u = layout.load %t, @tcp_conn::@una : !llvm.ptr -> i64
      %nx = layout.load %t, @tcp_conn::@nxt : !llvm.ptr -> i64
      %flight = arith.subi %nx, %u : i64
      %ss = llvm.call @cc_ssthresh(%cc) : (!llvm.ptr) -> i64
      %pp = arith.maxsi %flight, %ss : i64
      %cold89 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      layout.store %pp, %cold89, @tcp_cold::@pipe_prev : i64, !llvm.ptr
      %srtt = llvm.call @rtt_srtt_ns(%rs) : (!llvm.ptr) -> i64
      %sp = arith.addi %srtt, %g2 : i64
      %cold90 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      layout.store %sp, %cold90, @tcp_cold::@srtt_prev : i64, !llvm.ptr
      %var = llvm.call @rtt_rttvar_ns(%rs) : (!llvm.ptr) -> i64
      %cold91 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      layout.store %var, %cold91, @tcp_cold::@rttvar_prev : i64, !llvm.ptr
      llvm.call @cc_save(%cc) : (!llvm.ptr) -> ()
      %cold93 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      layout.store %kind, %cold93, @tcp_cold::@undo_episode : i64, !llvm.ptr
      %cold94 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      layout.store %c0, %cold94, @tcp_cold::@undo_retrans : i64, !llvm.ptr
      %cold95 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      layout.store %now, %cold95, @tcp_cold::@episode_rto_time : i64, !llvm.ptr
      %tot = func.call @retained(%t) : (!llvm.ptr) -> i64
      %m = arith.constant -33 : i64
      scf.for %j = %c0 to %tot step %c1 : i64 {
        %r = func.call @hrec(%t, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %f = layout.load %r, @tcp_sbrec::@flags : !llvm.ptr -> i64
        %f1 = arith.andi %f, %m : i64
        layout.store %f1, %r, @tcp_sbrec::@flags : i64, !llvm.ptr
      }
    }
    return
  }

  //===-- Proportional Rate Reduction (RFC 9937) ---------------------------===//

  // PRR runs in fast recovery (not after an RTO, which regrows by slow
  // start) under the controllers that reduce to a fixed ssthresh; BBR
  // bounds inflight by its own model.
  func.func private @prr_on(%t: !llvm.ptr) -> i1 {
    %f_rec = arith.constant 8192 : i64
    %f_rtorec = arith.constant 2097152 : i64
    %f = layout.load %t, @tcp_conn::@flags : !llvm.ptr -> i64
    %m = arith.ori %f_rec, %f_rtorec : i64
    %fr = arith.andi %f, %m : i64
    %fast = arith.cmpi eq, %fr, %f_rec : i64
    %r = scf.if %fast -> (i1) {
      %cc = layout.addr %t, @tcp_conn::@cc : !llvm.ptr
      %id = layout.load %cc, @cc::@id : !llvm.ptr -> i64
      %bbr = layout.constant @CC_BBR
      %nb = arith.cmpi ne, %id, %bbr : i64
      scf.yield %nb : i1
    } else {
      %false = arith.constant false
      scf.yield %false : i1
    }
    return %r : i1
  }

  // Per-transmit step (§6.3): prr_out += bytes sent in recovery.
  func.func private @prr_sent(%t: !llvm.ptr, %len: i64) {
    %f_rec = arith.constant 8192 : i64
    %inrec = func.call @has(%t, %f_rec) : (!llvm.ptr, i64) -> i1
    scf.if %inrec {
      %cold = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %o = layout.load %cold, @tcp_cold::@prr_out : !llvm.ptr -> i64
      %o1 = arith.addi %o, %len : i64
      layout.store %o1, %cold, @tcp_cold::@prr_out : i64, !llvm.ptr
    }
    return
  }

  // Initialisation (§6.1) as recovery starts: RecoverFS = SND.NXT -
  // SND.UNA - SACKed (tcpo_ack adds what the triggering ACK delivered);
  // the window allows the fast retransmit (prr_out = 0, SndCnt = SMSS).
  func.func private @prr_init(%t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %u = layout.load %t, @tcp_conn::@una : !llvm.ptr -> i64
    %nx = layout.load %t, @tcp_conn::@nxt : !llvm.ptr -> i64
    %sk = layout.load %t, @tcp_conn::@sacked_bytes : !llvm.ptr -> i64
    %fl = arith.subi %nx, %u : i64
    %rfs = arith.subi %fl, %sk : i64
    %cold = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    layout.store %rfs, %cold, @tcp_cold::@prr_recover_fs : i64, !llvm.ptr
    layout.store %c0, %cold, @tcp_cold::@prr_delivered : i64, !llvm.ptr
    layout.store %c0, %cold, @tcp_cold::@prr_out : i64, !llvm.ptr
    layout.store %c0, %cold, @tcp_cold::@prr_reno : i64, !llvm.ptr
    %pipe = func.call @tcpo_pipe(%t) : (!llvm.ptr) -> i64
    %mss = func.call @tcpo_mss_eff(%t) : (!llvm.ptr) -> i64
    %w = arith.addi %pipe, %mss : i64
    layout.store %w, %cold, @tcp_cold::@prr_cwnd : i64, !llvm.ptr
    return
  }

  // Per-ACK step (§6.2) of an ACK that cumulatively acknowledged `acked`
  // bytes and changed the SACKed bytes by `sdelta`: DeliveredData is
  // acked + sdelta with SACK; without it a duplicate ACK counts one SMSS
  // and a cumulative ACK what exceeds the duplicates' credit, the episode
  // total capped at RecoverFS, and the credit (at most RecoverFS) leaves
  // inflight.  SafeACK: SND.UNA advanced and no loss was newly marked.
  // `started`: this ACK began the recovery, so its delivery joins
  // RecoverFS.  Sets prr_cwnd = pipe + SndCnt.
  func.func private @prr_ack(%t: !llvm.ptr, %acked: i64, %sdelta: i64, %dup: i1, %newloss: i1, %started: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %f_sack = arith.constant 4 : i64
    %true = arith.constant true
    %on = func.call @prr_on(%t) : (!llvm.ptr) -> i1
    scf.if %on {
      %cold = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %sackok = func.call @has(%t, %f_sack) : (!llvm.ptr, i64) -> i1
      %mss = func.call @tcpo_mss_eff(%t) : (!llvm.ptr) -> i64
      %rfs0 = layout.load %cold, @tcp_cold::@prr_recover_fs : !llvm.ptr -> i64
      %pd0 = layout.load %cold, @tcp_cold::@prr_delivered : !llvm.ptr -> i64
      %reno0 = layout.load %cold, @tcp_cold::@prr_reno : !llvm.ptr -> i64
      // SACK: the exact delivery.
      %sd = arith.addi %acked, %sdelta : i64
      %dsack = arith.maxsi %sd, %c0 : i64
      // No SACK: duplicate ACKs earn credit that cumulative ACKs use up.
      %over = arith.subi %acked, %reno0 : i64
      %fresh = arith.maxsi %over, %c0 : i64
      %dreno = arith.select %dup, %mss, %fresh : i64
      %left = arith.subi %reno0, %acked : i64
      %spent = arith.maxsi %left, %c0 : i64
      %credit0 = arith.addi %reno0, %mss : i64
      %reno1 = arith.select %dup, %credit0, %spent : i64
      %d0 = arith.select %sackok, %dsack, %dreno : i64
      %grow = arith.select %sackok, %d0, %acked : i64
      %rfsg = arith.addi %rfs0, %grow : i64
      %rfs = arith.select %started, %rfsg, %rfs0 : i64
      layout.store %rfs, %cold, @tcp_cold::@prr_recover_fs : i64, !llvm.ptr
      %room0 = arith.subi %rfs, %pd0 : i64
      %room = arith.maxsi %room0, %c0 : i64
      %dcap = arith.minsi %d0, %room : i64
      %d = arith.select %sackok, %d0, %dcap : i64
      %nsk = arith.xori %sackok, %true : i1
      scf.if %nsk {
        layout.store %reno1, %cold, @tcp_cold::@prr_reno : i64, !llvm.ptr
      }
      %some = arith.cmpi sgt, %d, %c0 : i64
      scf.if %some {
        %pd = arith.addi %pd0, %d : i64
        layout.store %pd, %cold, @tcp_cold::@prr_delivered : i64, !llvm.ptr
        %po = layout.load %cold, @tcp_cold::@prr_out : !llvm.ptr -> i64
        %pipe = func.call @tcpo_pipe(%t) : (!llvm.ptr) -> i64
        %rc = arith.minsi %reno1, %rfs : i64
        %credit = arith.select %sackok, %c0, %rc : i64
        %inflight = arith.subi %pipe, %credit : i64
        %cc = layout.addr %t, @tcp_conn::@cc : !llvm.ptr
        %ss = llvm.call @cc_ssthresh(%cc) : (!llvm.ptr) -> i64
        %above = arith.cmpi sgt, %inflight, %ss : i64
        // Proportional: ceil(prr_delivered * ssthresh / RecoverFS) -
        // prr_out (both factors below 2^32: no overflow).
        %fs = arith.maxsi %rfs, %c1 : i64
        %prod = arith.muli %pd, %ss : i64
        %fsm1 = arith.subi %fs, %c1 : i64
        %num = arith.addi %prod, %fsm1 : i64
        %out = arith.divui %num, %fs : i64
        %prop = arith.subi %out, %po : i64
        // Reduction bound: PRR-CRB, PRR-SSRB on a SafeACK.
        %behind = arith.subi %pd, %po : i64
        %crb = arith.maxsi %behind, %d : i64
        %adv = arith.cmpi sgt, %acked, %c0 : i64
        %calm = arith.xori %newloss, %true : i1
        %safe = arith.andi %adv, %calm : i1
        %crbm = arith.addi %crb, %mss : i64
        %ssrb = arith.select %safe, %crbm, %crb : i64
        %gap = arith.subi %ss, %inflight : i64
        %bound = arith.minsi %gap, %ssrb : i64
        %snd0 = arith.select %above, %prop, %bound : i64
        %snd1 = arith.maxsi %snd0, %c0 : i64
        %nout = arith.cmpi eq, %po, %c0 : i64
        %nsnd = arith.cmpi eq, %snd1, %c0 : i64
        %force = arith.andi %nout, %nsnd : i1
        %snd = arith.select %force, %mss, %snd1 : i64
        // Whole segments: a positive SndCnt lets the next segment go
        // (sender SWS avoidance would hold a fragment back); prr_out
        // counts the excess, so later ACKs send that much less.
        %mssm1 = arith.subi %mss, %c1 : i64
        %sr0 = arith.addi %snd, %mssm1 : i64
        %segs = arith.divui %sr0, %mss : i64
        %sndr = arith.muli %segs, %mss : i64
        %w = arith.addi %pipe, %sndr : i64
        layout.store %w, %cold, @tcp_cold::@prr_cwnd : i64, !llvm.ptr
      }
    }
    return
  }

  // Starts a recovery episode when losses are marked and none is running.
  func.func private @maybe_recover(%t: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %f_rec = arith.constant 8192 : i64
    %lost = layout.load %t, @tcp_conn::@lost_bytes : !llvm.ptr -> i64
    %any = arith.cmpi sgt, %lost, %c0 : i64
    %inrec = func.call @has(%t, %f_rec) : (!llvm.ptr, i64) -> i1
    %true = arith.constant true
    %nrec = arith.xori %inrec, %true : i1
    %start = arith.andi %any, %nrec : i1
    scf.if %start {
      %cc = layout.addr %t, @tcp_conn::@cc : !llvm.ptr
      %pipe = func.call @tcpo_pipe(%t) : (!llvm.ptr) -> i64
      %fl = arith.addi %pipe, %lost : i64
      func.call @undo_begin(%t, %c1, %now) : (!llvm.ptr, i64, i64) -> ()
      llvm.call @cc_on_congestion(%cc, %now, %fl) : (!llvm.ptr, i64, i64) -> ()
      %nx = layout.load %t, @tcp_conn::@nxt : !llvm.ptr -> i64
      layout.store %nx, %t, @tcp_conn::@recovery_point : i64, !llvm.ptr
      func.call @fset(%t, %f_rec) : (!llvm.ptr, i64) -> ()
      func.call @prr_init(%t) : (!llvm.ptr) -> ()
      // The loss response is this window's reduction: an ECN peer learns
      // it from CWR and later ECEs of the window cause no further one.
      %f_ecn = arith.constant 4194304 : i64
      %ecnon = func.call @has(%t, %f_ecn) : (!llvm.ptr, i64) -> i1
      scf.if %ecnon {
        %f_cwrp = arith.constant 16777216 : i64
        func.call @fset(%t, %f_cwrp) : (!llvm.ptr, i64) -> ()
        %cold96 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        layout.store %nx, %cold96, @tcp_cold::@ecn_high : i64, !llvm.ptr
      }
      %cold97 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %recoveries = layout.load %cold97, @tcp_cold::@recoveries : !llvm.ptr -> i64
      %recoveries_inc = arith.addi %recoveries, %c1 : i64
      %cold98 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      layout.store %recoveries_inc, %cold98, @tcp_cold::@recoveries : i64, !llvm.ptr
      layout.store %c0, %t, @tcp_conn::@tlp_due : i64, !llvm.ptr
      // The first lost segment goes out at once (RFC 5681 §3.2 step 4,
      // RFC 6675 §5 step 4) whatever the reduced window says.
      layout.store %c1, %t, @tcp_conn::@force_rexmit : i64, !llvm.ptr
    }
    return
  }

  // Marks the oldest un-SACKed record lost (NewReno / partial ACK).
  func.func private @mark_head_lost(%t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %n = layout.load %t, @tcp_conn::@sb_count : !llvm.ptr -> i64
    %some = arith.cmpi ugt, %n, %c0 : i64
    scf.if %some {
      %r = func.call @rec(%t, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @rec_mark(%t, %r, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }

  // Bytes [s, e) of record r were delivered: the rate sampler of net/cc.mlir
  // (the record's end offset orders records sent at the same time).
  func.func private @delivered(%t: !llvm.ptr, %ev: !llvm.ptr, %r: !llvm.ptr, %s: i64, %e: i64) {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %cc = layout.addr %t, @tcp_conn::@cc : !llvm.ptr
    %snap = layout.addr %r, @tcp_sbrec::@snap : !llvm.ptr
    %xt = layout.load %r, @tcp_sbrec::@xmit_ts : !llvm.ptr -> i64
    %f = layout.load %r, @tcp_sbrec::@flags : !llvm.ptr -> i64
    %ab = arith.andi %f, %c64 : i64
    %app = arith.cmpi ne, %ab, %c0 : i64
    %len = arith.subi %e, %s : i64
    llvm.call @cc_rate_delivered(%cc, %ev, %snap, %xt, %e, %len, %app) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i1) -> ()
    return
  }

  // Marks records covered by the SACK blocks of `seg` (RFC 2018 §3).
  func.func private @sack_process(%t: !llvm.ptr, %seg: !llvm.ptr, %now: i64, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %nb = layout.load %seg, @tcp_seg::@nblocks : !llvm.ptr -> i64
    %bp = layout.load %seg, @tcp_seg::@blocks : !llvm.ptr -> !llvm.ptr
    %u = layout.load %t, @tcp_conn::@una : !llvm.ptr -> i64
    %nx = layout.load %t, @tcp_conn::@nxt : !llvm.ptr -> i64
    %useq = func.call @seqof(%t, %u) : (!llvm.ptr, i64) -> i64
    scf.for %i = %c0 to %nb step %c1 : i64 {
      %o = arith.shli %i, %c3 : i64
      %p = llvm.getelementptr %bp[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ls = llvm.call @be32_ld(%p) : (!llvm.ptr) -> i64
      %p4 = llvm.getelementptr %p[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rs = llvm.call @be32_ld(%p4) : (!llvm.ptr) -> i64
      %d1 = func.call @sdiff(%ls, %useq) : (i64, i64) -> i64
      %d2 = func.call @sdiff(%rs, %useq) : (i64, i64) -> i64
      %s = arith.addi %u, %d1 : i64
      %e = arith.addi %u, %d2 : i64
      // Valid: una <= s < e <= nxt (D-SACK blocks below una are ignored).
      %v1 = arith.cmpi sge, %d1, %c0 : i64
      %v2 = arith.cmpi slt, %s, %e : i64
      %v3 = arith.cmpi sle, %e, %nx : i64
      %v12 = arith.andi %v1, %v2 : i1
      %valid = arith.andi %v12, %v3 : i1
      scf.if %valid {
        // The live records tile [una, nxt) in offset order: binary search
        // for the first one ending above s, then walk the block's records.
        %n = layout.load %t, @tcp_conn::@sb_count : !llvm.ptr -> i64
        %lb:2 = scf.while (%lo = %c0, %hi = %n) : (i64, i64) -> (i64, i64) {
          %open = arith.cmpi ult, %lo, %hi : i64
          scf.condition(%open) %lo, %hi : i64, i64
        } do {
        ^bb0(%lo: i64, %hi: i64):
          %sum = arith.addi %lo, %hi : i64
          %mid = arith.shrui %sum, %c1 : i64
          %rm = func.call @rec(%t, %mid) : (!llvm.ptr, i64) -> !llvm.ptr
          %me = layout.load %rm, @tcp_sbrec::@end : !llvm.ptr -> i64
          %below = arith.cmpi sle, %me, %s : i64
          %mid1 = arith.addi %mid, %c1 : i64
          %lo1 = arith.select %below, %mid1, %lo : i64
          %hi1 = arith.select %below, %hi, %mid : i64
          scf.yield %lo1, %hi1 : i64, i64
        }
        %walk = scf.while (%j = %lb#0) : (i64) -> i64 {
          %inr = arith.cmpi slt, %j, %n : i64
          %more = scf.if %inr -> (i1) {
            %r = func.call @rec(%t, %j) : (!llvm.ptr, i64) -> !llvm.ptr
            %rs0 = layout.load %r, @tcp_sbrec::@start : !llvm.ptr -> i64
            %inside = arith.cmpi slt, %rs0, %e : i64
            scf.yield %inside : i1
          } else {
            %false = arith.constant false
            scf.yield %false : i1
          }
          scf.condition(%more) %j : i64
        } do {
        ^bb0(%j: i64):
          %r = func.call @rec(%t, %j) : (!llvm.ptr, i64) -> !llvm.ptr
          %rs0 = layout.load %r, @tcp_sbrec::@start : !llvm.ptr -> i64
          %re0 = layout.load %r, @tcp_sbrec::@end : !llvm.ptr -> i64
          %f = layout.load %r, @tcp_sbrec::@flags : !llvm.ptr -> i64
          %sk = arith.andi %f, %c1 : i64
          %nsk = arith.cmpi eq, %sk, %c0 : i64
          %in1 = arith.cmpi sge, %rs0, %s : i64
          %in2 = arith.cmpi sle, %re0, %e : i64
          %in = arith.andi %in1, %in2 : i1
          %mark = arith.andi %in, %nsk : i1
          scf.if %mark {
            func.call @rack_update(%t, %r, %now) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            func.call @rec_mark(%t, %r, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            func.call @delivered(%t, %ev, %r, %rs0, %re0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
          }
          %j1 = arith.addi %j, %c1 : i64
          scf.yield %j1 : i64
        }
      }
    }
    return
  }

  // Releases records below `ackoff`; returns the newest send time among
  // newly acknowledged never-retransmitted records (0 = no RTT sample).
  func.func private @release(%t: !llvm.ptr, %ackoff: i64, %now: i64, %ev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %recs = layout.constant @TCP_SB_RECS
    %m = arith.subi %recs, %c1 : i64
    %res = scf.while (%best = %c0) : (i64) -> i64 {
      %n = layout.load %t, @tcp_conn::@sb_count : !llvm.ptr -> i64
      %some = arith.cmpi ugt, %n, %c0 : i64
      %go = scf.if %some -> (i1) {
        %r = func.call @rec(%t, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
        %s = layout.load %r, @tcp_sbrec::@start : !llvm.ptr -> i64
        %below = arith.cmpi slt, %s, %ackoff : i64
        scf.yield %below : i1
      } else {
        %false = arith.constant false
        scf.yield %false : i1
      }
      scf.condition(%go) %best : i64
    } do {
    ^bb0(%best: i64):
      %r = func.call @rec(%t, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
      %s = layout.load %r, @tcp_sbrec::@start : !llvm.ptr -> i64
      %e = layout.load %r, @tcp_sbrec::@end : !llvm.ptr -> i64
      %f = layout.load %r, @tcp_sbrec::@flags : !llvm.ptr -> i64
      %xt = layout.load %r, @tcp_sbrec::@xmit_ts : !llvm.ptr -> i64
      %sk = arith.andi %f, %c1 : i64
      %wasS = arith.cmpi ne, %sk, %c0 : i64
      %lb = arith.constant 2 : i64
      %ls = arith.andi %f, %lb : i64
      %wasL = arith.cmpi ne, %ls, %c0 : i64
      %rt = arith.andi %f, %c4 : i64
      %fresh = arith.cmpi eq, %rt, %c0 : i64
      %whole = arith.cmpi sle, %e, %ackoff : i64
      %nb = scf.if %whole -> (i64) {
        %len = arith.subi %e, %s : i64
        %neg = arith.subi %c0, %len : i64
        scf.if %wasS {
          %sacked_bytes = layout.load %t, @tcp_conn::@sacked_bytes : !llvm.ptr -> i64
          %sacked_bytes_inc = arith.addi %sacked_bytes, %neg : i64
          layout.store %sacked_bytes_inc, %t, @tcp_conn::@sacked_bytes : i64, !llvm.ptr
        } else {
          func.call @rack_update(%t, %r, %now) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          func.call @delivered(%t, %ev, %r, %s, %e) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
        }
        scf.if %wasL {
          %lost_bytes = layout.load %t, @tcp_conn::@lost_bytes : !llvm.ptr -> i64
          %lost_bytes_inc = arith.addi %lost_bytes, %neg : i64
          layout.store %lost_bytes_inc, %t, @tcp_conn::@lost_bytes : i64, !llvm.ptr
        }
        %h = layout.load %t, @tcp_conn::@sb_head : !llvm.ptr -> i64
        %h1 = arith.addi %h, %c1 : i64
        %h2 = arith.andi %h1, %m : i64
        layout.store %h2, %t, @tcp_conn::@sb_head : i64, !llvm.ptr
        %n = layout.load %t, @tcp_conn::@sb_count : !llvm.ptr -> i64
        %n1 = arith.subi %n, %c1 : i64
        layout.store %n1, %t, @tcp_conn::@sb_count : i64, !llvm.ptr
        // The released record stays as history for D-SACK matching.
        %sb_hist = layout.load %t, @tcp_conn::@sb_hist : !llvm.ptr -> i64
        %sb_hist_inc = arith.addi %sb_hist, %c1 : i64
        layout.store %sb_hist_inc, %t, @tcp_conn::@sb_hist : i64, !llvm.ptr
        %true = arith.constant true
        %nwas = arith.xori %wasS, %true : i1
        %cand = arith.andi %fresh, %nwas : i1
        %bigger = arith.cmpi sgt, %xt, %best : i64
        %take = arith.andi %cand, %bigger : i1
        %b = arith.select %take, %xt, %best : i64
        scf.yield %b : i64
      } else {
        // Partially acknowledged: trim the record's start.
        %cut = arith.subi %ackoff, %s : i64
        %neg = arith.subi %c0, %cut : i64
        scf.if %wasS {
          %sacked_bytes2 = layout.load %t, @tcp_conn::@sacked_bytes : !llvm.ptr -> i64
          %sacked_bytes2_inc = arith.addi %sacked_bytes2, %neg : i64
          layout.store %sacked_bytes2_inc, %t, @tcp_conn::@sacked_bytes : i64, !llvm.ptr
        } else {
          func.call @delivered(%t, %ev, %r, %s, %ackoff) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
        }
        scf.if %wasL {
          %lost_bytes2 = layout.load %t, @tcp_conn::@lost_bytes : !llvm.ptr -> i64
          %lost_bytes2_inc = arith.addi %lost_bytes2, %neg : i64
          layout.store %lost_bytes2_inc, %t, @tcp_conn::@lost_bytes : i64, !llvm.ptr
        }
        layout.store %ackoff, %r, @tcp_sbrec::@start : i64, !llvm.ptr
        scf.yield %best : i64
      }
      scf.yield %nb : i64
    }
    return %res : i64
  }

  // The first SACK block of `seg` when it is a D-SACK (RFC 2883 §5): it
  // lies below the cumulative ACK of the same segment, or is a subset of
  // the second block.  Returns (found, start offset, end offset); a range
  // outside [snd.una - max window, snd.nxt] is ignored.
  func.func private @dsack_block(%t: !llvm.ptr, %seg: !llvm.ptr, %u0: i64, %nx: i64) -> (i1, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %nb = layout.load %seg, @tcp_seg::@nblocks : !llvm.ptr -> i64
    %any = arith.cmpi sge, %nb, %c1 : i64
    %r:3 = scf.if %any -> (i1, i64, i64) {
      %bp = layout.load %seg, @tcp_seg::@blocks : !llvm.ptr -> !llvm.ptr
      %s1 = llvm.call @be32_ld(%bp) : (!llvm.ptr) -> i64
      %p4 = llvm.getelementptr %bp[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %e1 = llvm.call @be32_ld(%p4) : (!llvm.ptr) -> i64
      %ack = layout.load %seg, @tcp_seg::@ack : !llvm.ptr -> i64
      %da = func.call @sdiff(%s1, %ack) : (i64, i64) -> i64
      %below = arith.cmpi slt, %da, %c0 : i64
      %two = arith.cmpi sge, %nb, %c2 : i64
      %sub = scf.if %two -> (i1) {
        %p8 = llvm.getelementptr %bp[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %s2 = llvm.call @be32_ld(%p8) : (!llvm.ptr) -> i64
        %p12 = llvm.getelementptr %bp[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %e2 = llvm.call @be32_ld(%p12) : (!llvm.ptr) -> i64
        %x1 = func.call @sdiff(%s1, %s2) : (i64, i64) -> i64
        %x2 = func.call @sdiff(%e1, %e2) : (i64, i64) -> i64
        %y1 = arith.cmpi sge, %x1, %c0 : i64
        %y2 = arith.cmpi sle, %x2, %c0 : i64
        %y = arith.andi %y1, %y2 : i1
        scf.yield %y : i1
      } else {
        %false = arith.constant false
        scf.yield %false : i1
      }
      %isd = arith.ori %below, %sub : i1
      %useq = func.call @seqof(%t, %u0) : (!llvm.ptr, i64) -> i64
      %ds = func.call @sdiff(%s1, %useq) : (i64, i64) -> i64
      %de = func.call @sdiff(%e1, %useq) : (i64, i64) -> i64
      %so = arith.addi %u0, %ds : i64
      %eo = arith.addi %u0, %de : i64
      %maxw = layout.load %t, @tcp_conn::@max_snd_wnd : !llvm.ptr -> i64
      %lo = arith.subi %u0, %maxw : i64
      %v1 = arith.cmpi slt, %so, %eo : i64
      %v2 = arith.cmpi sle, %eo, %nx : i64
      %v3 = arith.cmpi sge, %so, %lo : i64
      %v4 = arith.cmpi sge, %so, %c0 : i64
      %v12 = arith.andi %v1, %v2 : i1
      %v34 = arith.andi %v3, %v4 : i1
      %v = arith.andi %v12, %v34 : i1
      %ok = arith.andi %v, %isd : i1
      scf.yield %ok, %so, %eo : i1, i64, i64
    } else {
      %false = arith.constant false
      scf.yield %false, %c0, %c0 : i1, i64, i64
    }
    return %r#0, %r#1, %r#2 : i1, i64, i64
  }

  // Spurious-retransmission detection from a D-SACK of [so, eo) (RFC 3708
  // §3, on the retained scoreboard records).  (A.1) an empty scoreboard
  // and a left edge at snd.una (u0, before this ACK) end the episode's
  // chance of undo; of the overlapping records, one sent three or more
  // times (A.3) ends it too, one retransmitted once (A.2) is marked
  // DSACKED (and counted off undo_retrans when it was retransmitted in the
  // current episode), one never retransmitted (A.4) shows network
  // duplication and turns undo off for the connection.  Records older than
  // the retained history are not judged.  Returns true when undo_retrans
  // was decremented.
  func.func private @dsack_process(%t: !llvm.ptr, %so: i64, %eo: i64, %u0: i64, %sacked0: i64) -> i1 attributes {llvm.passthrough = ["noinline", "cold"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %m1 = arith.constant -1 : i64
    %f_noundo = arith.constant 32768 : i64
    %true = arith.constant true
    %false = arith.constant false
    %cold99 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %dsacks_rcvd = layout.load %cold99, @tcp_cold::@dsacks_rcvd : !llvm.ptr -> i64
    %dsacks_rcvd_inc = arith.addi %dsacks_rcvd, %c1 : i64
    %cold100 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    layout.store %dsacks_rcvd_inc, %cold100, @tcp_cold::@dsacks_rcvd : i64, !llvm.ptr
    %empty = arith.cmpi eq, %sacked0, %c0 : i64
    %atuna = arith.cmpi eq, %so, %u0 : i64
    %a1 = arith.andi %empty, %atuna : i1
    scf.if %a1 {
      %cold101 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      layout.store %c0, %cold101, @tcp_cold::@undo_episode : i64, !llvm.ptr
    }
    %go = arith.xori %a1, %true : i1
    %dec = scf.if %go -> (i1) {
      %tot = func.call @retained(%t) : (!llvm.ptr) -> i64
      %d = scf.for %j = %c0 to %tot step %c1 iter_args(%acc = %false) -> (i1) : i64 {
        %r = func.call @hrec(%t, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %rs = layout.load %r, @tcp_sbrec::@start : !llvm.ptr -> i64
        %re = layout.load %r, @tcp_sbrec::@end : !llvm.ptr -> i64
        %f = layout.load %r, @tcp_sbrec::@flags : !llvm.ptr -> i64
        %o1 = arith.cmpi slt, %rs, %eo : i64
        %o2 = arith.cmpi sgt, %re, %so : i64
        %ov = arith.andi %o1, %o2 : i1
        %res = scf.if %ov -> (i1) {
          %mb = arith.andi %f, %c8 : i64
          %multi = arith.cmpi ne, %mb, %c0 : i64
          %x = scf.if %multi -> (i1) {
            %cold102 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
            layout.store %c0, %cold102, @tcp_cold::@undo_episode : i64, !llvm.ptr
            scf.yield %false : i1
          } else {
            %rb = arith.andi %f, %c4 : i64
            %retx = arith.cmpi ne, %rb, %c0 : i64
            %y = scf.if %retx -> (i1) {
              %db = arith.andi %f, %c16 : i64
              %fresh = arith.cmpi eq, %db, %c0 : i64
              %z = scf.if %fresh -> (i1) {
                %f2 = arith.ori %f, %c16 : i64
                layout.store %f2, %r, @tcp_sbrec::@flags : i64, !llvm.ptr
                %eb = arith.andi %f, %c32 : i64
                %inep = arith.cmpi ne, %eb, %c0 : i64
                %cold103 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
                %k = layout.load %cold103, @tcp_cold::@undo_episode : !llvm.ptr -> i64
                %ep = arith.cmpi ne, %k, %c0 : i64
                %dd = arith.andi %inep, %ep : i1
                scf.if %dd {
                  %cold104 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
                  %undo_retrans = layout.load %cold104, @tcp_cold::@undo_retrans : !llvm.ptr -> i64
                  %undo_retrans_inc = arith.addi %undo_retrans, %m1 : i64
                  %cold105 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
                  layout.store %undo_retrans_inc, %cold105, @tcp_cold::@undo_retrans : i64, !llvm.ptr
                }
                scf.yield %dd : i1
              } else {
                scf.yield %false : i1
              }
              scf.yield %z : i1
            } else {
              func.call @fset(%t, %f_noundo) : (!llvm.ptr, i64) -> ()
              %cold106 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
              layout.store %c0, %cold106, @tcp_cold::@undo_episode : i64, !llvm.ptr
              scf.yield %false : i1
            }
            scf.yield %y : i1
          }
          scf.yield %x : i1
        } else {
          scf.yield %false : i1
        }
        %acc2 = arith.ori %acc, %res : i1
        scf.yield %acc2 : i1
      }
      scf.yield %d : i1
    } else {
      scf.yield %false : i1
    }
    return %dec : i1
  }

  // RFC 3708 §3 (B.1): once every retransmission of the episode has been
  // D-SACKed (and nothing marked lost still waits for one) no loss
  // occurred.  The Eifel response to a late detection (RFC 4015 §3.1 step
  // 9, SpuriousRecovery = LATE_SPUR_TO) reverses the reduction: cwnd =
  // FlightSize + min(bytes_acked, IW) and ssthresh = pipe_prev (neither
  // below its current value) over the controller's restored state (cc_undo);
  // after a spurious timeout step 11 adapts the RTO with the first sample
  // from data sent after it.  Recovery ends.  Returns true when recovery
  // was running.
  func.func private @undo_check(%t: !llvm.ptr, %acked: i64, %now: i64) -> i1 attributes {llvm.passthrough = ["noinline", "cold"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %iwmin = arith.constant 14600 : i64
    %f_rec = arith.constant 8192 : i64
    %f_rtorec = arith.constant 2097152 : i64
    %cold107 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %kind = layout.load %cold107, @tcp_cold::@undo_episode : !llvm.ptr -> i64
    %cold108 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %ur = layout.load %cold108, @tcp_cold::@undo_retrans : !llvm.ptr -> i64
    %lost = layout.load %t, @tcp_conn::@lost_bytes : !llvm.ptr -> i64
    %g1 = arith.cmpi ne, %kind, %c0 : i64
    %g2 = arith.cmpi sle, %ur, %c0 : i64
    %g3 = arith.cmpi eq, %lost, %c0 : i64
    %g12 = arith.andi %g1, %g2 : i1
    %go = arith.andi %g12, %g3 : i1
    %r = scf.if %go -> (i1) {
      %cc = layout.addr %t, @tcp_conn::@cc : !llvm.ptr
      %u = layout.load %t, @tcp_conn::@una : !llvm.ptr -> i64
      %nx = layout.load %t, @tcp_conn::@nxt : !llvm.ptr -> i64
      %flight = arith.subi %nx, %u : i64
      %mss = func.call @tcpo_mss_eff(%t) : (!llvm.ptr) -> i64
      %ten = arith.muli %mss, %c10 : i64
      %two = arith.muli %mss, %c2 : i64
      %lo = arith.maxsi %two, %iwmin : i64
      %iw = arith.minsi %ten, %lo : i64
      %a0 = arith.maxsi %acked, %c0 : i64
      %a = arith.minsi %a0, %iw : i64
      %cw0 = arith.addi %flight, %a : i64
      %cur = llvm.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
      %cw = arith.maxsi %cur, %cw0 : i64
      %ss0 = llvm.call @cc_ssthresh(%cc) : (!llvm.ptr) -> i64
      %cold109 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %pp = layout.load %cold109, @tcp_cold::@pipe_prev : !llvm.ptr -> i64
      %ss = arith.maxsi %ss0, %pp : i64
      llvm.call @cc_undo(%cc, %cw, %ss) : (!llvm.ptr, i64, i64) -> ()
      %rto = arith.cmpi eq, %kind, %c2 : i64
      scf.if %rto {
        %cold111 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        %tt = layout.load %cold111, @tcp_cold::@episode_rto_time : !llvm.ptr -> i64
        %cold112 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        layout.store %tt, %cold112, @tcp_cold::@eifel_rto_time : i64, !llvm.ptr
      }
      %cold113 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      layout.store %c0, %cold113, @tcp_cold::@undo_episode : i64, !llvm.ptr
      %cold114 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %undone = layout.load %cold114, @tcp_cold::@undone : !llvm.ptr -> i64
      %undone_inc = arith.addi %undone, %c1 : i64
      %cold115 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      layout.store %undone_inc, %cold115, @tcp_cold::@undone : i64, !llvm.ptr
      %inrec = func.call @has(%t, %f_rec) : (!llvm.ptr, i64) -> i1
      func.call @fclr(%t, %f_rec) : (!llvm.ptr, i64) -> ()
      func.call @fclr(%t, %f_rtorec) : (!llvm.ptr, i64) -> ()
      scf.yield %inrec : i1
    } else {
      %false = arith.constant false
      scf.yield %false : i1
    }
    return %r : i1
  }

  // RACK_update_reo_wnd's adaptation (RFC 8985 §6.2 step 4): one more
  // min_RTT/4 per round trip that sees a D-SACK, kept for 16 recoveries
  // without one.
  func.func private @rack_reo_update(%t: !llvm.ptr, %dsack: i1, %exited: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %dr = layout.load %t, @tcp_conn::@dsack_round : !llvm.ptr -> i64
    %u = layout.load %t, @tcp_conn::@una : !llvm.ptr -> i64
    %set = arith.cmpi sge, %dr, %c0 : i64
    %done = arith.cmpi sge, %u, %dr : i64
    %past = arith.andi %set, %done : i1
    scf.if %past {
      layout.store %m1, %t, @tcp_conn::@dsack_round : i64, !llvm.ptr
    }
    %dr2 = arith.select %past, %m1, %dr : i64
    %none = arith.cmpi slt, %dr2, %c0 : i64
    %start = arith.andi %none, %dsack : i1
    scf.if %start {
      %nx = layout.load %t, @tcp_conn::@nxt : !llvm.ptr -> i64
      layout.store %nx, %t, @tcp_conn::@dsack_round : i64, !llvm.ptr
      %reo_wnd_mult = layout.load %t, @tcp_conn::@reo_wnd_mult : !llvm.ptr -> i64
      %reo_wnd_mult_inc = arith.addi %reo_wnd_mult, %c1 : i64
      layout.store %reo_wnd_mult_inc, %t, @tcp_conn::@reo_wnd_mult : i64, !llvm.ptr
      %cold116 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      layout.store %c16, %cold116, @tcp_cold::@reo_wnd_persist : i64, !llvm.ptr
      %cold117 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %reo_growth = layout.load %cold117, @tcp_cold::@reo_growth : !llvm.ptr -> i64
      %reo_growth_inc = arith.addi %reo_growth, %c1 : i64
      %cold118 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      layout.store %reo_growth_inc, %cold118, @tcp_cold::@reo_growth : i64, !llvm.ptr
    } else {
      scf.if %exited {
        %cold119 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        %p = layout.load %cold119, @tcp_cold::@reo_wnd_persist : !llvm.ptr -> i64
        %p1 = arith.subi %p, %c1 : i64
        %cold120 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        layout.store %p1, %cold120, @tcp_cold::@reo_wnd_persist : i64, !llvm.ptr
        %reset = arith.cmpi sle, %p1, %c0 : i64
        scf.if %reset {
          layout.store %c1, %t, @tcp_conn::@reo_wnd_mult : i64, !llvm.ptr
        }
      }
    }
    return
  }

  // TLP_process_ack (RFC 8985 §7.4.2) once the ACK reaches TLP.end_seq: a
  // probe of new data ends the episode; a retransmitted probe ends it
  // without a congestion response when a D-SACK matches TLP.end_seq (case
  // 1) or a duplicate ACK carries no SACK option (case 2), and with one
  // (as for fast recovery) when the ACK passes TLP.end_seq.
  func.func private @tlp_process(%t: !llvm.ptr, %ackoff: i64, %dsack: i1, %dse: i64, %nb: i64, %dup: i1, %pipe0: i64, %now: i64) {
    %c0 = arith.constant 0 : i64
    %f_rec = arith.constant 8192 : i64
    %f_tlpr = arith.constant 131072 : i64
    %true = arith.constant true
    %tend = layout.load %t, @tcp_conn::@tlp_end : !llvm.ptr -> i64
    %tset = arith.cmpi sgt, %tend, %c0 : i64
    %reached = arith.cmpi sge, %ackoff, %tend : i64
    %go = arith.andi %tset, %reached : i1
    scf.if %go {
      %tr = func.call @has(%t, %f_tlpr) : (!llvm.ptr, i64) -> i1
      %ntr = arith.xori %tr, %true : i1
      %same = arith.cmpi eq, %dse, %tend : i64
      %match = arith.andi %dsack, %same : i1
      %beyond = arith.cmpi sgt, %ackoff, %tend : i64
      %nosack = arith.cmpi eq, %nb, %c0 : i64
      %case2 = arith.andi %dup, %nosack : i1
      %c01 = arith.ori %ntr, %match : i1
      %c23 = arith.ori %beyond, %case2 : i1
      %clear = arith.ori %c01, %c23 : i1
      %nmatch = arith.xori %match, %true : i1
      %r0 = arith.andi %tr, %nmatch : i1
      %react = arith.andi %r0, %beyond : i1
      scf.if %react {
        %inrec = func.call @has(%t, %f_rec) : (!llvm.ptr, i64) -> i1
        %nrec = arith.xori %inrec, %true : i1
        scf.if %nrec {
          %cc = layout.addr %t, @tcp_conn::@cc : !llvm.ptr
          llvm.call @cc_on_congestion(%cc, %now, %pipe0) : (!llvm.ptr, i64, i64) -> ()
        }
      }
      scf.if %clear {
        layout.store %c0, %t, @tcp_conn::@tlp_end : i64, !llvm.ptr
        func.call @fclr(%t, %f_tlpr) : (!llvm.ptr, i64) -> ()
      }
    }
    return
  }

  // Processes the acknowledgement fields of an acceptable segment (RFC
  // 9293 §3.10.7.4 fifth check, ESTABLISHED part): returns bit 0 when new
  // data was acknowledged, bit 1 when our FIN was.
  func.func @tcpo_ack(%t: !llvm.ptr, %seg: !llvm.ptr, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %f_sack = arith.constant 4 : i64
    %f_finsent = arith.constant 128 : i64
    %f_finacked = arith.constant 256 : i64
    %f_rec = arith.constant 8192 : i64
    %f_rtorec = arith.constant 2097152 : i64
    %true = arith.constant true
    %false = arith.constant false
    %seqv = layout.load %seg, @tcp_seg::@seq : !llvm.ptr -> i64
    %ack = layout.load %seg, @tcp_seg::@ack : !llvm.ptr -> i64
    %wraw = layout.load %seg, @tcp_seg::@window : !llvm.ptr -> i64
    %dlen = layout.load %seg, @tcp_seg::@data_len : !llvm.ptr -> i64
    %tfl = layout.load %seg, @tcp_seg::@flags : !llvm.ptr -> i64
    %nb = layout.load %seg, @tcp_seg::@nblocks : !llvm.ptr -> i64
    %sackok = func.call @has(%t, %f_sack) : (!llvm.ptr, i64) -> i1
    %u0 = layout.load %t, @tcp_conn::@una : !llvm.ptr -> i64
    %nx = layout.load %t, @tcp_conn::@nxt : !llvm.ptr -> i64
    %pipe0 = func.call @tcpo_pipe(%t) : (!llvm.ptr) -> i64
    %sacked0 = layout.load %t, @tcp_conn::@sacked_bytes : !llvm.ptr -> i64
    %ccl = layout.addr %t, @tcp_conn::@cc : !llvm.ptr
    %lostc0 = layout.load %ccl, @cc::@lost : !llvm.ptr -> i64
    // The controller's view of this ACK (net/cc.mlir); fast recovery holds
    // the window (RFC 9438 §4.6, RFC 6582), after an RTO it regrows by slow
    // start (RFC 5681 §3.1).
    %evsz = layout.size @cc_ack
    %ev = llvm.alloca %evsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @cc_ack_begin(%ev, %now) : (!llvm.ptr, i64) -> ()
    %inrec0 = func.call @has(%t, %f_rec) : (!llvm.ptr, i64) -> i1
    %rtorec0 = func.call @has(%t, %f_rtorec) : (!llvm.ptr, i64) -> i1
    %nrto0 = arith.xori %rtorec0, %true : i1
    %hold0 = arith.andi %inrec0, %nrto0 : i1
    %ds:3 = scf.if %sackok -> (i1, i64, i64) {
      %x:3 = func.call @dsack_block(%t, %seg, %u0, %nx) : (!llvm.ptr, !llvm.ptr, i64, i64) -> (i1, i64, i64)
      scf.yield %x#0, %x#1, %x#2 : i1, i64, i64
    } else {
      scf.yield %false, %c0, %c0 : i1, i64, i64
    }
    scf.if %sackok {
      func.call @sack_process(%t, %seg, %now, %ev) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    }
    %dec = scf.if %ds#0 -> (i1) {
      %d = func.call @dsack_process(%t, %ds#1, %ds#2, %u0, %sacked0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      scf.yield %d : i1
    } else {
      scf.yield %false : i1
    }
    %ackoff0 = func.call @tcpo_ack_off(%t, %ack) : (!llvm.ptr, i64) -> i64
    // Our FIN is acknowledged by ack = seq(fin_off) + 1.
    %fsent = func.call @has(%t, %f_finsent) : (!llvm.ptr, i64) -> i1
    %fo = layout.load %t, @tcp_conn::@fin_off : !llvm.ptr -> i64
    %past = arith.cmpi sgt, %ackoff0, %fo : i64
    %finack = arith.andi %fsent, %past : i1
    %fa0 = func.call @has(%t, %f_finacked) : (!llvm.ptr, i64) -> i1
    %nfa0 = arith.xori %fa0, %true : i1
    %newfin = arith.andi %finack, %nfa0 : i1
    %ackoff1 = arith.minsi %ackoff0, %nx : i64
    %ackoff = arith.maxsi %ackoff1, %u0 : i64
    %acked = arith.subi %ackoff, %u0 : i64
    %adv = arith.cmpi sgt, %acked, %c0 : i64
    %progress = arith.ori %adv, %newfin : i1
    scf.if %newfin {
      func.call @fset(%t, %f_finacked) : (!llvm.ptr, i64) -> ()
    }
    %rs = layout.addr %t, @tcp_conn::@rtt : !llvm.ptr
    %cc = layout.addr %t, @tcp_conn::@cc : !llvm.ptr
    %exit1 = scf.if %adv -> (i1) {
      %xt = func.call @release(%t, %ackoff, %now, %ev) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %got = arith.cmpi sgt, %xt, %c0 : i64
      scf.if %got {
        %rtt = arith.subi %now, %xt : i64
        layout.store %rtt, %ev, @cc_ack::@rtt : i64, !llvm.ptr
        // RFC 4015 step 11: the first sample from data sent after a
        // spurious timeout.
        %cold121 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        %arm = layout.load %cold121, @tcp_cold::@eifel_rto_time : !llvm.ptr -> i64
        %armed = arith.cmpi sgt, %arm, %c0 : i64
        %after = arith.cmpi sgt, %xt, %arm : i64
        %eif = arith.andi %armed, %after : i1
        scf.if %eif {
          %cold122 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
          %sp = layout.load %cold122, @tcp_cold::@srtt_prev : !llvm.ptr -> i64
          %cold123 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
          %vp = layout.load %cold123, @tcp_cold::@rttvar_prev : !llvm.ptr -> i64
          llvm.call @rtt_eifel(%rs, %sp, %vp, %rtt) : (!llvm.ptr, i64, i64, i64) -> ()
          %cold124 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
          layout.store %c0, %cold124, @tcp_cold::@eifel_rto_time : i64, !llvm.ptr
        } else {
          llvm.call @rtt_sample(%rs, %rtt) : (!llvm.ptr, i64) -> ()
        }
      }
      layout.store %ackoff, %t, @tcp_conn::@una : i64, !llvm.ptr
      %bytes_acked = layout.load %t, @tcp_conn::@bytes_acked : !llvm.ptr -> i64
      %bytes_acked_inc = arith.addi %bytes_acked, %acked : i64
      layout.store %bytes_acked_inc, %t, @tcp_conn::@bytes_acked : i64, !llvm.ptr
      layout.store %acked, %ev, @cc_ack::@acked : i64, !llvm.ptr
      %inrec = func.call @has(%t, %f_rec) : (!llvm.ptr, i64) -> i1
      %ex = scf.if %inrec -> (i1) {
        %rp = layout.load %t, @tcp_conn::@recovery_point : !llvm.ptr -> i64
        %done = arith.cmpi sge, %ackoff, %rp : i64
        scf.if %done {
          func.call @fclr(%t, %f_rec) : (!llvm.ptr, i64) -> ()
          func.call @fclr(%t, %f_rtorec) : (!llvm.ptr, i64) -> ()
        } else {
          // NewReno partial ACK (RFC 6582 §3.2 step 3).
          %nsk = arith.xori %sackok, %true : i1
          scf.if %nsk {
            func.call @mark_head_lost(%t) : (!llvm.ptr) -> ()
          }
        }
        scf.yield %done : i1
      } else {
        scf.yield %false : i1
      }
      layout.store %c0, %t, @tcp_conn::@dupacks : i64, !llvm.ptr
      // Urgent mode ends once snd.una passes SND.UP.
      %up = layout.load %t, @tcp_conn::@snd_up : !llvm.ptr -> i64
      %upset = arith.cmpi sgt, %up, %c0 : i64
      %upacked = arith.cmpi sge, %ackoff, %up : i64
      %upend = arith.andi %upset, %upacked : i1
      scf.if %upend {
        layout.store %c0, %t, @tcp_conn::@snd_up : i64, !llvm.ptr
      }
      scf.yield %ex : i1
    } else {
      scf.yield %false : i1
    }
    scf.if %progress {
      layout.store %c0, %t, @tcp_conn::@rto_count : i64, !llvm.ptr
      %pdp = layout.load %t, @tcp_conn::@persist_due : !llvm.ptr -> i64
      %inpersist = arith.cmpi ne, %pdp, %c0 : i64
      scf.if %inpersist {
        %cold125 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        layout.store %c0, %cold125, @tcp_cold::@persist_backoff : i64, !llvm.ptr
      }
      layout.store %c0, %t, @tcp_conn::@tlp_due : i64, !llvm.ptr
      // RFC 6298 §5.2/5.3: stop or restart the RTO.
      %out = func.call @outstanding(%t) : (!llvm.ptr) -> i1
      %d = scf.if %out -> (i64) {
        %rto = func.call @tcpo_rto(%t) : (!llvm.ptr) -> i64
        %x = arith.addi %now, %rto : i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      layout.store %d, %t, @tcp_conn::@rto_due : i64, !llvm.ptr
    }
    // Window update (SND.WL1 / SND.WL2 rule).
    %wl1 = layout.load %t, @tcp_conn::@snd_wl1 : !llvm.ptr -> i64
    %wl2 = layout.load %t, @tcp_conn::@snd_wl2 : !llvm.ptr -> i64
    %d1 = func.call @sdiff(%wl1, %seqv) : (i64, i64) -> i64
    %newer = arith.cmpi slt, %d1, %c0 : i64
    %samei = arith.cmpi eq, %d1, %c0 : i64
    %d2 = func.call @sdiff(%wl2, %ack) : (i64, i64) -> i64
    %le = arith.cmpi sle, %d2, %c0 : i64
    %s2 = arith.andi %samei, %le : i1
    %upd = arith.ori %newer, %s2 : i1
    %oldw = layout.load %t, @tcp_conn::@snd_wnd : !llvm.ptr -> i64
    %sh = layout.load %t, @tcp_conn::@snd_shift : !llvm.ptr -> i64
    %wnd = arith.shli %wraw, %sh : i64
    scf.if %upd {
      layout.store %wnd, %t, @tcp_conn::@snd_wnd : i64, !llvm.ptr
      layout.store %seqv, %t, @tcp_conn::@snd_wl1 : i64, !llvm.ptr
      layout.store %ack, %t, @tcp_conn::@snd_wl2 : i64, !llvm.ptr
      %mw = layout.load %t, @tcp_conn::@max_snd_wnd : !llvm.ptr -> i64
      %nm = arith.maxui %mw, %wnd : i64
      layout.store %nm, %t, @tcp_conn::@max_snd_wnd : i64, !llvm.ptr
    }
    // ECN-Echo (RFC 3168 §6.1.2): at most one reduction per window of
    // data (until una passes nxt at the previous reduction), none while
    // a loss recovery already reduced it; CWR goes on the next new data.
    %f_ecn = arith.constant 4194304 : i64
    %f_cwrp = arith.constant 16777216 : i64
    %c66 = arith.constant 66 : i64
    %c64e = arith.constant 64 : i64
    %ecnon = func.call @has(%t, %f_ecn) : (!llvm.ptr, i64) -> i1
    %ecesyn = arith.andi %tfl, %c66 : i64
    %ece = arith.cmpi eq, %ecesyn, %c64e : i64
    %react0 = arith.andi %ecnon, %ece : i1
    scf.if %react0 {
      %cold126 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
      %hi = layout.load %cold126, @tcp_cold::@ecn_high : !llvm.ptr -> i64
      %una1 = layout.load %t, @tcp_conn::@una : !llvm.ptr -> i64
      %epast = arith.cmpi sgt, %una1, %hi : i64
      %inrec = func.call @has(%t, %f_rec) : (!llvm.ptr, i64) -> i1
      %nrec = arith.xori %inrec, %true : i1
      %cut = arith.andi %epast, %nrec : i1
      scf.if %cut {
        llvm.call @cc_on_ecn(%cc, %now, %pipe0) : (!llvm.ptr, i64, i64) -> ()
        func.call @fset(%t, %f_cwrp) : (!llvm.ptr, i64) -> ()
        %nx1 = layout.load %t, @tcp_conn::@nxt : !llvm.ptr -> i64
        %cold127 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        layout.store %nx1, %cold127, @tcp_cold::@ecn_high : i64, !llvm.ptr
        %cold128 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        %n = layout.load %cold128, @tcp_cold::@ecn_cuts : !llvm.ptr -> i64
        %n1 = arith.addi %n, %c1 : i64
        %cold129 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        layout.store %n1, %cold129, @tcp_cold::@ecn_cuts : i64, !llvm.ptr
      }
    }
    // Duplicate ACK (RFC 5681 §2): no data, no SYN/FIN, window unchanged,
    // data outstanding, ack = snd.una.
    %nodata = arith.cmpi eq, %dlen, %c0 : i64
    %sf = arith.andi %tfl, %c3 : i64
    %nosf = arith.cmpi eq, %sf, %c0 : i64
    %samew = arith.cmpi eq, %wnd, %oldw : i64
    %outs = arith.cmpi sgt, %nx, %u0 : i64
    %nadv = arith.xori %adv, %true : i1
    %d_a = arith.andi %nodata, %nosf : i1
    %d_b = arith.andi %d_a, %samew : i1
    %d_c = arith.andi %d_b, %outs : i1
    %dup = arith.andi %d_c, %nadv : i1
    scf.if %dup {
      %dupacks = layout.load %t, @tcp_conn::@dupacks : !llvm.ptr -> i64
      %dupacks_inc = arith.addi %dupacks, %c1 : i64
      layout.store %dupacks_inc, %t, @tcp_conn::@dupacks : i64, !llvm.ptr
      %nsk = arith.xori %sackok, %true : i1
      %da = layout.load %t, @tcp_conn::@dupacks : !llvm.ptr -> i64
      %three = arith.cmpi eq, %da, %c3 : i64
      %inrec = func.call @has(%t, %f_rec) : (!llvm.ptr, i64) -> i1
      %nrec = arith.xori %inrec, %true : i1
      %fr0 = arith.andi %nsk, %three : i1
      %fr = arith.andi %fr0, %nrec : i1
      scf.if %fr {
        func.call @mark_head_lost(%t) : (!llvm.ptr) -> ()
      }
    }
    func.call @tlp_process(%t, %ackoff, %ds#0, %ds#2, %nb, %dup, %pipe0, %now) : (!llvm.ptr, i64, i1, i64, i64, i1, i64, i64) -> ()
    %exit2 = scf.if %dec -> (i1) {
      %x = func.call @undo_check(%t, %acked, %now) : (!llvm.ptr, i64, i64) -> i1
      scf.yield %x : i1
    } else {
      scf.yield %false : i1
    }
    %exited = arith.ori %exit1, %exit2 : i1
    // RACK with SACK: reordering window adaptation, then loss detection.
    scf.if %sackok {
      func.call @rack_reo_update(%t, %ds#0, %exited) : (!llvm.ptr, i1, i1) -> ()
      %w = func.call @rack_detect(%t, %now) : (!llvm.ptr, i64) -> i64
      %some = arith.cmpi sgt, %w, %c0 : i64
      %d = arith.addi %now, %w : i64
      %rd = arith.select %some, %d, %c0 : i64
      layout.store %rd, %t, @tcp_conn::@reorder_due : i64, !llvm.ptr
    }
    %recb = func.call @has(%t, %f_rec) : (!llvm.ptr, i64) -> i1
    func.call @maybe_recover(%t, %now) : (!llvm.ptr, i64) -> ()
    %reca = func.call @has(%t, %f_rec) : (!llvm.ptr, i64) -> i1
    %nrecb = arith.xori %recb, %true : i1
    %started = arith.andi %nrecb, %reca : i1
    %sacked1 = layout.load %t, @tcp_conn::@sacked_bytes : !llvm.ptr -> i64
    %sdelta = arith.subi %sacked1, %sacked0 : i64
    %lostc1 = layout.load %ccl, @cc::@lost : !llvm.ptr -> i64
    %newloss = arith.cmpi ne, %lostc1, %lostc0 : i64
    func.call @prr_ack(%t, %acked, %sdelta, %dup, %newloss, %started) : (!llvm.ptr, i64, i64, i1, i1, i1) -> ()
    // The controller runs once per ACK that delivered data, after loss
    // detection (a recovery that starts here holds the window).
    %newly = layout.load %ev, @cc_ack::@newly : !llvm.ptr -> i64
    %dlv0 = arith.cmpi sgt, %newly, %c0 : i64
    %dlv = arith.ori %dlv0, %adv : i1
    scf.if %dlv {
      %srtt = llvm.call @rtt_srtt_ns(%rs) : (!llvm.ptr) -> i64
      layout.store %srtt, %ev, @cc_ack::@srtt : i64, !llvm.ptr
      %mrtt = llvm.call @rtt_min_ns(%rs) : (!llvm.ptr) -> i64
      layout.store %mrtt, %ev, @cc_ack::@min_rtt : i64, !llvm.ptr
      %pipe1 = func.call @tcpo_pipe(%t) : (!llvm.ptr) -> i64
      layout.store %pipe1, %ev, @cc_ack::@inflight : i64, !llvm.ptr
      %lim = layout.load %t, @tcp_conn::@cwnd_limited : !llvm.ptr -> i64
      layout.store %lim, %ev, @cc_ack::@cwnd_limited : i64, !llvm.ptr
      %inrec1 = func.call @has(%t, %f_rec) : (!llvm.ptr, i64) -> i1
      %rtorec1 = func.call @has(%t, %f_rtorec) : (!llvm.ptr, i64) -> i1
      %nrto1 = arith.xori %rtorec1, %true : i1
      %hold1 = arith.andi %inrec1, %nrto1 : i1
      %hold = arith.ori %hold0, %hold1 : i1
      %holdi = arith.extui %hold : i1 to i64
      layout.store %holdi, %ev, @cc_ack::@hold : i64, !llvm.ptr
      %reci = arith.extui %inrec1 : i1 to i64
      layout.store %reci, %ev, @cc_ack::@in_recovery : i64, !llvm.ptr
      llvm.call @cc_on_ack(%cc, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    %b0 = arith.extui %adv : i1 to i64
    %b1e = arith.extui %newfin : i1 to i64
    %b1 = arith.shli %b1e, %c1 : i64
    %r = arith.ori %b0, %b1 : i64
    return %r : i64
  }

  //===-- timers ----------------------------------------------------------===//

  // Retransmission timeout.  Returns the number of consecutive timeouts.
  func.func @tcpo_on_rto(%t: !llvm.ptr, %now: i64) -> i64 attributes {llvm.passthrough = ["noinline", "cold"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %f_finsent = arith.constant 128 : i64
    %f_synretx = arith.constant 1048576 : i64
    %f_rec = arith.constant 8192 : i64
    %rs = layout.addr %t, @tcp_conn::@rtt : !llvm.ptr
    %cc = layout.addr %t, @tcp_conn::@cc : !llvm.ptr
    %state = layout.load %t, @tcp_conn::@state : !llvm.ptr -> i64
    %count = layout.load %t, @tcp_conn::@rto_count : !llvm.ptr -> i64
    %count1 = arith.addi %count, %c1 : i64
    layout.store %count1, %t, @tcp_conn::@rto_count : i64, !llvm.ptr
    %cold130 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %rtos = layout.load %cold130, @tcp_cold::@rtos : !llvm.ptr -> i64
    %rtos_inc = arith.addi %rtos, %c1 : i64
    %cold131 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    layout.store %rtos_inc, %cold131, @tcp_cold::@rtos : i64, !llvm.ptr
    llvm.call @rtt_backoff(%rs) : (!llvm.ptr) -> ()
    layout.store %c0, %t, @tcp_conn::@rto_due : i64, !llvm.ptr
    layout.store %c0, %t, @tcp_conn::@tlp_due : i64, !llvm.ptr
    layout.store %c0, %t, @tcp_conn::@reorder_due : i64, !llvm.ptr
    %synst0 = arith.cmpi eq, %state, %c2 : i64
    %synst1 = arith.cmpi eq, %state, %c3 : i64
    %synst = arith.ori %synst0, %synst1 : i1
    scf.if %synst {
      func.call @fset(%t, %f_synretx) : (!llvm.ptr, i64) -> ()
      func.call @tcpo_send_syn(%t) : (!llvm.ptr) -> ()
    } else {
      %out = func.call @outstanding(%t) : (!llvm.ptr) -> i1
      scf.if %out {
        %first = arith.cmpi eq, %count, %c0 : i64
        scf.if %first {
          // RFC 4015 §3.1: the Eifel state is taken on the first timeout
          // of a series only; a timeout during fast recovery keeps that
          // episode's pre-reduction state and makes it a timeout episode.
          %cold132 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
          %kind = layout.load %cold132, @tcp_cold::@undo_episode : !llvm.ptr -> i64
          %fast = arith.cmpi eq, %kind, %c1 : i64
          %inrec = func.call @has(%t, %f_rec) : (!llvm.ptr, i64) -> i1
          %keep = arith.andi %fast, %inrec : i1
          scf.if %keep {
            %cold133 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
            layout.store %c2, %cold133, @tcp_cold::@undo_episode : i64, !llvm.ptr
            %cold134 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
            layout.store %now, %cold134, @tcp_cold::@episode_rto_time : i64, !llvm.ptr
          } else {
            func.call @undo_begin(%t, %c2, %now) : (!llvm.ptr, i64, i64) -> ()
          }
          %pipe = func.call @tcpo_pipe(%t) : (!llvm.ptr) -> i64
          llvm.call @cc_on_rto(%cc, %pipe) : (!llvm.ptr, i64) -> ()
        }
        // RFC 8985 §6.3: every un-SACKed segment is lost.
        %n = layout.load %t, @tcp_conn::@sb_count : !llvm.ptr -> i64
        scf.for %i = %c0 to %n step %c1 : i64 {
          %r = func.call @rec(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          func.call @rec_mark(%t, %r, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        }
        %nx = layout.load %t, @tcp_conn::@nxt : !llvm.ptr -> i64
        layout.store %nx, %t, @tcp_conn::@recovery_point : i64, !llvm.ptr
        func.call @fset(%t, %f_rec) : (!llvm.ptr, i64) -> ()
        %f_rtorec = arith.constant 2097152 : i64
        func.call @fset(%t, %f_rtorec) : (!llvm.ptr, i64) -> ()
        layout.store %c0, %t, @tcp_conn::@rack_xmit_ts : i64, !llvm.ptr
        // A FIN with every data byte acknowledged is resent directly.
        %fs = func.call @has(%t, %f_finsent) : (!llvm.ptr, i64) -> i1
        %nodata = arith.cmpi eq, %n, %c0 : i64
        %refin = arith.andi %fs, %nodata : i1
        scf.if %refin {
          func.call @fclr(%t, %f_finsent) : (!llvm.ptr, i64) -> ()
        }
      }
      func.call @tcpo_output(%t, %now) : (!llvm.ptr, i64) -> ()
      // The backed-off RTO runs again for anything still outstanding.
      %out2 = func.call @outstanding(%t) : (!llvm.ptr) -> i1
      scf.if %out2 {
        %rto = func.call @tcpo_rto(%t) : (!llvm.ptr) -> i64
        %d = arith.addi %now, %rto : i64
        layout.store %d, %t, @tcp_conn::@rto_due : i64, !llvm.ptr
      }
    }
    return %count1 : i64
  }

  // Tail loss probe (RFC 8985 §7.3).
  func.func @tcpo_on_tlp(%t: !llvm.ptr, %now: i64) attributes {llvm.passthrough = ["noinline", "cold"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %f_tlpr = arith.constant 131072 : i64
    %ackpsh = arith.constant 24 : i64
    layout.store %c0, %t, @tcp_conn::@tlp_due : i64, !llvm.ptr
    %out = func.call @outstanding(%t) : (!llvm.ptr) -> i1
    %n = layout.load %t, @tcp_conn::@sb_count : !llvm.ptr -> i64
    %has = arith.cmpi ugt, %n, %c0 : i64
    %go = arith.andi %out, %has : i1
    scf.if %go {
      %u = layout.load %t, @tcp_conn::@una : !llvm.ptr -> i64
      %nx = layout.load %t, @tcp_conn::@nxt : !llvm.ptr -> i64
      %wr = layout.load %t, @tcp_conn::@wr : !llvm.ptr -> i64
      %wnd = layout.load %t, @tcp_conn::@snd_wnd : !llvm.ptr -> i64
      %mss = func.call @tcpo_mss_eff(%t) : (!llvm.ptr) -> i64
      %avail = arith.subi %wr, %nx : i64
      %wend = arith.addi %u, %wnd : i64
      %wroom = arith.subi %wend, %nx : i64
      %l1 = arith.minsi %avail, %mss : i64
      %len = arith.minsi %l1, %wroom : i64
      %cnt = layout.load %t, @tcp_conn::@sb_count : !llvm.ptr -> i64
      %room = layout.constant @TCP_SB_RECS
      %sbok = arith.cmpi ult, %cnt, %room : i64
      %pos = arith.cmpi sgt, %len, %c0 : i64
      %newdata = arith.andi %pos, %sbok : i1
      scf.if %newdata {
        %seqv = func.call @seqof(%t, %nx) : (!llvm.ptr, i64) -> i64
        func.call @tcpo_build(%t, %ackpsh, %seqv, %nx, %len) : (!llvm.ptr, i64, i64, i64, i64) -> ()
        %end = arith.addi %nx, %len : i64
        func.call @rec_push(%t, %nx, %end, %now) : (!llvm.ptr, i64, i64, i64) -> ()
        layout.store %end, %t, @tcp_conn::@nxt : i64, !llvm.ptr
        func.call @fclr(%t, %f_tlpr) : (!llvm.ptr, i64) -> ()
      } else {
        %last = arith.subi %n, %c1 : i64
        %r = func.call @rec(%t, %last) : (!llvm.ptr, i64) -> !llvm.ptr
        func.call @retransmit(%t, %r, %now) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @fset(%t, %f_tlpr) : (!llvm.ptr, i64) -> ()
      }
      %nx2 = layout.load %t, @tcp_conn::@nxt : !llvm.ptr -> i64
      layout.store %nx2, %t, @tcp_conn::@tlp_end : i64, !llvm.ptr
      %rto = func.call @tcpo_rto(%t) : (!llvm.ptr) -> i64
      %d = arith.addi %now, %rto : i64
      layout.store %d, %t, @tcp_conn::@rto_due : i64, !llvm.ptr
    }
    return
  }

  // RACK reorder timer (RFC 8985 §6.2 step 5 timer).
  func.func @tcpo_on_reorder(%t: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %w = func.call @rack_detect(%t, %now) : (!llvm.ptr, i64) -> i64
    %some = arith.cmpi sgt, %w, %c0 : i64
    %d = arith.addi %now, %w : i64
    %rd = arith.select %some, %d, %c0 : i64
    layout.store %rd, %t, @tcp_conn::@reorder_due : i64, !llvm.ptr
    func.call @maybe_recover(%t, %now) : (!llvm.ptr, i64) -> ()
    func.call @tcpo_output(%t, %now) : (!llvm.ptr, i64) -> ()
    return
  }
}
