// QUIC loss detection and congestion control (RFC 9002) over the
// connection layout of net/quic/conn.mlir.
//
// RTT (§5): latest_rtt from the largest newly acknowledged packet when it
// is ack-eliciting; min_rtt is the minimum over the connection; the first
// sample sets smoothed_rtt = latest, rttvar = latest / 2; later samples
// subtract the peer's ack delay (capped at max_ack_delay once the
// handshake is confirmed; only in the application space) unless that
// would go below min_rtt, then rttvar = 3/4 rttvar + 1/4 |smoothed -
// adjusted|, smoothed = 7/8 smoothed + 1/8 adjusted.  Before any sample
// smoothed_rtt = 333 ms (kInitialRtt), rttvar = 166.5 ms.
// PTO (§6.2.1) = smoothed + max(4 rttvar, kGranularity = 1 ms) +
// max_ack_delay (application space), times 2^pto_count.
//
// Sent packets (§A.1): ack-eliciting and in-flight packets are recorded
// in one ring per packet number space, slot pn mod slots (a power of two,
// 64 at first; when the slot of the next number is still in use the
// application space's ring doubles, re-placing its records, up to 1024
// slots, so an idle or short connection holds 3 x 64 records rather than
// 1024 more; a space cannot send an ack-eliciting packet while the slot
// of its next number is in use at the maximum, and a record never
// replaces a used slot).  ACK-only packets are
// not recorded: nothing acknowledges them on their own, so a receiver
// sending only ACKs would otherwise fill the ring and could no longer send
// MAX_DATA.  Records are @quic_sent with up to 8 @quic_frame_rec (kinds in
// net/quic/conn.mlir), guest/layout/quic_packet.mlir.
//
// Acknowledgements (§A.7): every newly acknowledged packet leaves the
// flight; its frames are reported acknowledged (qc_frame_acked); ACK
// ranges are walked only over packet numbers still tracked.
// Loss (§6.1, §A.10): a packet is lost when a packet sent kPacketThreshold
// = 3 later is acknowledged, or when it was sent more than the time
// threshold max(9/8 max(smoothed, latest), 1 ms) before now; otherwise its
// space's loss time is armed.  Lost frames are handed back to the
// connection (qc_frame_lost) for retransmission in new packets.  A lost
// PMTU probe (sent with flag bit 4) only leaves the flight: no congestion
// signal (RFC 9000 §14.4); other lost or acknowledged ack-eliciting
// packets above 1200 bytes feed black-hole detection (qc_pmtu_big).
// Timer (§6.2.2, §A.8): the earliest loss time, else the PTO of the space
// with ack-eliciting packets in flight (application data only once the
// handshake is confirmed; none while a server is blocked by the
// anti-amplification limit); a client that has not yet seen the peer
// validate its address keeps a PTO armed even with nothing in flight
// (anti-deadlock, §6.2.2.1).  On PTO expiry the oldest ack-eliciting
// packets' frames are queued again and up to two probe packets are
// requested (PING when there is nothing to resend); pto_count doubles the
// next timeout and is reset by an acknowledgement (except at a client not
// yet sure the server validated its address).
//
// Congestion control (§7) is the connection's controller of net/cc.mlir
// (its endpoint's, quic_ep_set_cc, else the system default cc_default,
// when the connection starts; a new path keeps it:
// CUBIC, NewReno, BBR, Vegas or LEDBAT++) with a 1200-byte maximum
// datagram.  Every in-flight packet carries a delivery-rate snapshot
// (@quic_sent::@snap, flag bit 3 application-limited); each acknowledged
// one feeds the sampler and each lost one the controller's loss input.
// After loss and ECN processing one cc_on_ack per ACK hands over the bytes
// of acknowledged in-flight packets sent after the start of the current
// recovery period (none when this ACK starts one; application-limited
// when less than half the window was in flight), the RTT sample and the
// rate sample; a loss of a packet sent after the recovery start begins a
// new period (cc_on_congestion with the current window); persistent
// congestion (§7.6: at least two lost ack-eliciting packets, every packet
// between them lost, sent further apart than 3 x (smoothed + max(4
// rttvar, 1 ms) + max_ack_delay) and after the first RTT sample)
// collapses the window to 2 datagrams (cc_on_persistent).  The sender
// marks the connection application-limited when it has nothing to send
// with room in the window (qr_app_limited).
// ECN (§7.1, RFC 9000 §13.4.2): ACK_ECN counts validate our ECT(0) marks
// and a CE increase is a congestion event (cc_on_ecn).
// Pacing (§7.7): a token bucket refilled at quic_pacing_rate (BBR's rate,
// else 1.25 cwnd / smoothed_rtt) and capped at the initial window
// releases in-flight packets (qr_pace_release); the connection arms a
// timer for the next release.
//
//   qr_init(conn)
//   qr_pto_ns(conn) -> base PTO including max_ack_delay (no backoff)
//   qr_record(conn, space) -> record of the next packet number, frames
//       cleared, or null when its slot is still in use
//   qr_add_frame(rec, kind, a, b, c) -> i1 (false: 8 frames already)
//   qr_on_sent(conn, space, size, eliciting, in_flight, now, flags)
//       pn = next pn; flags: ECN codepoint (bits 0-1), 0-RTT (bit 2)
//   qr_on_ack(conn, space, ranges, n, ack_delay_ns, now, ecn) -> 0 | 0x0a
//       ranges: n pairs {smallest, largest}, largest first; ecn: the
//       ACK_ECN counts {ECT(0), ECT(1), CE} or null for a plain ACK
//   qr_pace_release(conn, now, size) -> 0 send now | release time
//   qr_requeue(conn, space, zrtt_only)   Retry / 0-RTT rejection resend
//   qr_reset_path(conn)                  new path: RTT, window, pacer
//   qr_on_timeout(conn, now); qr_set_timer(conn, now)
//   qr_discard_space(conn, space)       keys dropped, flight forgotten
//   qr_cwnd_room(conn) -> cwnd - bytes in flight (may be negative)
//   qr_app_limited(conn)                 nothing to send, window open
//   quic_pacing_rate(conn) -> bytes/s
module {
  llvm.func @free(!llvm.ptr)
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  func.func private @quic_keys_clear(!llvm.ptr)
  func.func private @cc_init(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64)
  func.func private @cc_restart(!llvm.ptr, i64)
  func.func private @cc_default() -> i64
  func.func private @cc_ack_begin(!llvm.ptr, i64)
  func.func private @cc_on_ack(!llvm.ptr, !llvm.ptr)
  func.func private @cc_on_congestion(!llvm.ptr, i64, i64)
  func.func private @cc_on_ecn(!llvm.ptr, i64, i64)
  func.func private @cc_on_persistent(!llvm.ptr, i64)
  func.func private @cc_on_lost(!llvm.ptr, !llvm.ptr, i64, i1)
  func.func private @cc_cwnd(!llvm.ptr) -> i64
  func.func private @cc_pacing_rate(!llvm.ptr) -> i64
  func.func private @cc_recovery_start_ns(!llvm.ptr) -> i64
  func.func private @cc_rate_sent(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
  func.func private @cc_rate_delivered(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i1)
  func.func private @cc_rate_app_limited(!llvm.ptr, i64)
  func.func private @cc_muldiv(i64, i64, i64) -> i64
  func.func private @qc_frame_acked(!llvm.ptr, i64, i64, i64, i64, i64)
  func.func private @qc_frame_lost(!llvm.ptr, i64, i64, i64, i64, i64)
  func.func private @qc_pmtu_big(!llvm.ptr, i1)
  func.func private @qc_pmtu_reset(!llvm.ptr)

  func.func private @space(%c: !llvm.ptr, %s: i64) -> !llvm.ptr {
    %p = layout.addr %c, @quic_conn::@spaces[%s] : !llvm.ptr
    return %p : !llvm.ptr
  }
  // Slot of pn: ring_slots is a power of two (64 to 1024), so pn mod slots
  // is a mask rather than a 64-bit division on every ACK-walk, loss-scan
  // and advance step.
  func.func private @slot(%sp: !llvm.ptr, %pn: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %rsz = layout.size @quic_sent
    %ring = layout.load %sp, @quic_pn_space::@ring : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %sp, @quic_pn_space::@ring_slots : !llvm.ptr -> i64
    %mask = arith.subi %cap, %c1 : i64
    %i = arith.andi %pn, %mask : i64
    %o = arith.muli %i, %rsz : i64
    %p = llvm.getelementptr %ring[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // The record of pn when it is still tracked, else null.
  func.func private @tracked(%sp: !llvm.ptr, %pn: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %r = func.call @slot(%sp, %pn) : (!llvm.ptr, i64) -> !llvm.ptr
    %used = layout.load %r, @quic_sent::@used : !llvm.ptr -> i64
    %rpn = layout.load %r, @quic_sent::@pn : !llvm.ptr -> i64
    %u = arith.cmpi ne, %used, %c0 : i64
    %same = arith.cmpi eq, %rpn, %pn : i64
    %hit = arith.andi %u, %same : i1
    %res = llvm.select %hit, %r, %null : i1, !llvm.ptr
    return %res : !llvm.ptr
  }

  //===-- RTT --------------------------------------------------------------===//

  // The endpoint's controller (quic_ep_set_cc), else the system default.
  func.func @qr_init(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ep = layout.load %c, @quic_conn::@ep : !llvm.ptr -> !llvm.ptr
    %hasep = llvm.icmp "ne" %ep, %null : !llvm.ptr
    %sel = scf.if %hasep -> (i64) {
      %v = layout.load %ep, @quic_endpoint::@cc_id : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %m1 : i64
    }
    %own = arith.cmpi sge, %sel, %c0 : i64
    %id = scf.if %own -> (i64) {
      scf.yield %sel : i64
    } else {
      %d = func.call @cc_default() : () -> i64
      scf.yield %d : i64
    }
    %cc = layout.addr %c, @quic_conn::@cc : !llvm.ptr
    %priv = layout.addr %c, @quic_conn::@cc_priv : !llvm.ptr
    %mss = arith.constant 1200 : i64
    %sack = layout.constant @CC_SACK
    %now = layout.load %c, @quic_conn::@now : !llvm.ptr -> i64
    func.call @cc_init(%cc, %priv, %id, %mss, %sack, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
    func.call @path_init(%c) : (!llvm.ptr) -> ()
    return
  }

  // RTT (RFC 9002 §6.2.2 initial values) and pacer from scratch; the
  // controller is cc_init's (a connection, RFC 9002 §7.2 initial window
  // for 1200-byte datagrams; QUIC acknowledges selectively) or
  // cc_restart's (a new path).
  func.func private @path_init(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %init = arith.constant 333000000 : i64
    %var = arith.constant 166500000 : i64
    layout.store %c0, %c, @quic_conn::@rtt_latest : i64, !llvm.ptr
    layout.store %init, %c, @quic_conn::@rtt_smoothed : i64, !llvm.ptr
    layout.store %var, %c, @quic_conn::@rttvar : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@rtt_min : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@rtt_has_sample : i64, !llvm.ptr
    %now = layout.load %c, @quic_conn::@now : !llvm.ptr -> i64
    %burst = arith.constant 12000 : i64
    layout.store %burst, %c, @quic_conn::@pace_tokens : i64, !llvm.ptr
    layout.store %now, %c, @quic_conn::@pace_time : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@pace_release : i64, !llvm.ptr
    return
  }

  // A new path (RFC 9000 §9.4): RTT estimate, congestion controller and
  // pacer start over; packets in flight stay tracked, and so do the
  // delivery-rate sampler's counters their snapshots refer to.
  func.func @qr_reset_path(%c: !llvm.ptr) {
    %cc = layout.addr %c, @quic_conn::@cc : !llvm.ptr
    %now = layout.load %c, @quic_conn::@now : !llvm.ptr -> i64
    func.call @cc_restart(%cc, %now) : (!llvm.ptr, i64) -> ()
    func.call @path_init(%c) : (!llvm.ptr) -> ()
    func.call @qc_pmtu_reset(%c) : (!llvm.ptr) -> ()
    return
  }

  //===-- pacing (§7.7) -----------------------------------------------------===//

  // The pacing rate (bytes/s): the controller's own (BBR), else N = 1.25
  // times cwnd / smoothed_rtt (§7.7), rounded up so that the per-RTT
  // amount qr_pace_release derives from it is exact.  The one function
  // the pacing mechanism asks for the rate.
  func.func @quic_pacing_rate(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %e9 = arith.constant 1000000000 : i64
    %cc = layout.addr %c, @quic_conn::@cc : !llvm.ptr
    %own = func.call @cc_pacing_rate(%cc) : (!llvm.ptr) -> i64
    %set = arith.cmpi sgt, %own, %c0 : i64
    %r = scf.if %set -> (i64) {
      scf.yield %own : i64
    } else {
      %cwnd = func.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
      %srtt0 = layout.load %c, @quic_conn::@rtt_smoothed : !llvm.ptr -> i64
      %srtt = arith.maxsi %srtt0, %c1 : i64
      %cw5 = arith.muli %cwnd, %c5 : i64
      %n = arith.divsi %cw5, %c4 : i64
      %num = arith.muli %n, %e9 : i64
      %sm1 = arith.subi %srtt, %c1 : i64
      %num1 = arith.addi %num, %sm1 : i64
      %v = arith.divui %num1, %srtt : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // Token bucket filled at quic_pacing_rate, capped at min(cwnd, 10
  // datagrams) but at least 2 datagrams (the initial window may go out as
  // a burst).  Returns 0 when size bytes may
  // be sent now, else the time they may.  O(1), no division wider than
  // 64 bits: rate fractions use a 2^20 fixed-point ratio elapsed/srtt.
  func.func @qr_pace_release(%c: !llvm.ptr, %now: i64, %size: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c20 = arith.constant 20 : i64
    %mds = arith.constant 1200 : i64
    %ten = arith.constant 12000 : i64
    %e9 = arith.constant 1000000000 : i64
    %cc = layout.addr %c, @quic_conn::@cc : !llvm.ptr
    %cwnd = func.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %srtt0 = layout.load %c, @quic_conn::@rtt_smoothed : !llvm.ptr -> i64
    %srtt = arith.maxsi %srtt0, %c1 : i64
    // The rate as bytes per smoothed RTT.
    %bps = func.call @quic_pacing_rate(%c) : (!llvm.ptr) -> i64
    %rate = func.call @cc_muldiv(%bps, %srtt, %e9) : (i64, i64, i64) -> i64
    %rate1 = arith.maxsi %rate, %c1 : i64
    %two = arith.muli %mds, %c2 : i64
    %cap0 = arith.minsi %cwnd, %ten : i64
    %cap = arith.maxsi %cap0, %two : i64
    %tok = layout.load %c, @quic_conn::@pace_tokens : !llvm.ptr -> i64
    %last = layout.load %c, @quic_conn::@pace_time : !llvm.ptr -> i64
    %el0 = arith.subi %now, %last : i64
    %el1 = arith.maxsi %el0, %c0 : i64
    %el = arith.minsi %el1, %srtt : i64
    %elf = arith.shli %el, %c20 : i64
    %frac = arith.divsi %elf, %srtt : i64
    %addf = arith.muli %rate1, %frac : i64
    %add = arith.shrsi %addf, %c20 : i64
    %t1 = arith.addi %tok, %add : i64
    %t2 = arith.minsi %t1, %cap : i64
    layout.store %t2, %c, @quic_conn::@pace_tokens : i64, !llvm.ptr
    layout.store %now, %c, @quic_conn::@pace_time : i64, !llvm.ptr
    %ok = arith.cmpi sge, %t2, %size : i64
    %r = scf.if %ok -> (i64) {
      scf.yield %c0 : i64
    } else {
      %def = arith.subi %size, %t2 : i64
      %w0 = arith.muli %def, %srtt : i64
      %w = arith.divsi %w0, %rate1 : i64
      %w1 = arith.maxsi %w, %c1 : i64
      %at = arith.addi %now, %w1 : i64
      scf.yield %at : i64
    }
    return %r : i64
  }

  func.func private @max_ack_delay_ns(%c: !llvm.ptr) -> i64 {
    %ms = arith.constant 1000000 : i64
    %v = layout.load %c, @quic_conn::@peer_max_ack_delay : !llvm.ptr -> i64
    %ns = arith.muli %v, %ms : i64
    return %ns : i64
  }

  // smoothed + max(4 rttvar, 1 ms)
  func.func private @pto_base(%c: !llvm.ptr) -> i64 {
    %c2 = arith.constant 2 : i64
    %gran = arith.constant 1000000 : i64
    %s = layout.load %c, @quic_conn::@rtt_smoothed : !llvm.ptr -> i64
    %v = layout.load %c, @quic_conn::@rttvar : !llvm.ptr -> i64
    %v4 = arith.shli %v, %c2 : i64
    %m = arith.maxsi %v4, %gran : i64
    %r = arith.addi %s, %m : i64
    return %r : i64
  }

  func.func @qr_pto_ns(%c: !llvm.ptr) -> i64 {
    %b = func.call @pto_base(%c) : (!llvm.ptr) -> i64
    %d = func.call @max_ack_delay_ns(%c) : (!llvm.ptr) -> i64
    %r = arith.addi %b, %d : i64
    return %r : i64
  }

  func.func private @rtt_update(%c: !llvm.ptr, %latest: i64, %delay0: i64, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %lat = arith.maxsi %latest, %c0 : i64
    layout.store %lat, %c, @quic_conn::@rtt_latest : i64, !llvm.ptr
    %has = layout.load %c, @quic_conn::@rtt_has_sample : !llvm.ptr -> i64
    %first = arith.cmpi eq, %has, %c0 : i64
    scf.if %first {
      layout.store %lat, %c, @quic_conn::@rtt_min : i64, !llvm.ptr
      layout.store %lat, %c, @quic_conn::@rtt_smoothed : i64, !llvm.ptr
      %h = arith.shrui %lat, %c1 : i64
      layout.store %h, %c, @quic_conn::@rttvar : i64, !llvm.ptr
      layout.store %c1, %c, @quic_conn::@rtt_has_sample : i64, !llvm.ptr
      layout.store %now, %c, @quic_conn::@rtt_first_time : i64, !llvm.ptr
    } else {
      %mn0 = layout.load %c, @quic_conn::@rtt_min : !llvm.ptr -> i64
      %mn = arith.minsi %mn0, %lat : i64
      layout.store %mn, %c, @quic_conn::@rtt_min : i64, !llvm.ptr
      %conf = layout.load %c, @quic_conn::@confirmed : !llvm.ptr -> i64
      %isconf = arith.cmpi ne, %conf, %c0 : i64
      %mad = func.call @max_ack_delay_ns(%c) : (!llvm.ptr) -> i64
      %capd = arith.minsi %delay0, %mad : i64
      %delay = arith.select %isconf, %capd, %delay0 : i64
      %lim = arith.addi %mn, %delay : i64
      %sub = arith.cmpi sge, %lat, %lim : i64
      %adj0 = arith.subi %lat, %delay : i64
      %adj = arith.select %sub, %adj0, %lat : i64
      %sm = layout.load %c, @quic_conn::@rtt_smoothed : !llvm.ptr -> i64
      %var = layout.load %c, @quic_conn::@rttvar : !llvm.ptr -> i64
      %d0 = arith.subi %sm, %adj : i64
      %neg = arith.subi %c0, %d0 : i64
      %dabs = arith.maxsi %d0, %neg : i64
      %v3 = arith.muli %var, %c3 : i64
      %v4 = arith.addi %v3, %dabs : i64
      %nv = arith.shrui %v4, %c2 : i64
      %s7 = arith.muli %sm, %c7 : i64
      %s8 = arith.addi %s7, %adj : i64
      %ns = arith.shrui %s8, %c3 : i64
      layout.store %nv, %c, @quic_conn::@rttvar : i64, !llvm.ptr
      layout.store %ns, %c, @quic_conn::@rtt_smoothed : i64, !llvm.ptr
    }
    return
  }

  //===-- sent packets -----------------------------------------------------===//

  // Doubles the sent-packet ring of space sp, up to its maximum (1024
  // slots for the application space, 64 otherwise): every tracked record
  // moves to pn mod the new size.  Records of one ring have distinct pn
  // mod the old size, hence distinct mod twice it: re-placing never
  // collides.  False at the maximum or without memory.  O(slots).
  func.func private @grow_ring(%sp: !llvm.ptr, %s: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %f = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %rsz = layout.size @quic_sent
    %cap = layout.load %sp, @quic_pn_space::@ring_slots : !llvm.ptr -> i64
    %app = arith.cmpi eq, %s, %c2 : i64
    %k1024 = arith.constant 1024 : i64
    %k64 = arith.constant 64 : i64
    %max = arith.select %app, %k1024, %k64 : i64
    %room = arith.cmpi slt, %cap, %max : i64
    %r = scf.if %room -> (i1) {
      %ncap = arith.shli %cap, %c1 : i64
      %nb = arith.muli %ncap, %rsz : i64
      %nr = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
      %ok = llvm.icmp "ne" %nr, %null : !llvm.ptr
      scf.if %ok {
        %old = layout.load %sp, @quic_pn_space::@ring : !llvm.ptr -> !llvm.ptr
        %nmask = arith.subi %ncap, %c1 : i64
        scf.for %i = %c0 to %cap step %c1 : i64 {
          %o = arith.muli %i, %rsz : i64
          %rec = llvm.getelementptr %old[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %used = layout.load %rec, @quic_sent::@used : !llvm.ptr -> i64
          %live = arith.cmpi ne, %used, %c0 : i64
          scf.if %live {
            %pn = layout.load %rec, @quic_sent::@pn : !llvm.ptr -> i64
            %j = arith.andi %pn, %nmask : i64
            %no = arith.muli %j, %rsz : i64
            %dst = llvm.getelementptr %nr[%no] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            "llvm.intr.memcpy"(%dst, %rec, %rsz) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
          }
        }
        llvm.call @free(%old) : (!llvm.ptr) -> ()
        layout.store %nr, %sp, @quic_pn_space::@ring : !llvm.ptr, !llvm.ptr
        layout.store %ncap, %sp, @quic_pn_space::@ring_slots : i64, !llvm.ptr
      }
      scf.yield %ok : i1
    } else {
      scf.yield %f : i1
    }
    return %r : i1
  }

  // The record of the next packet number, frames cleared; a busy slot
  // grows the ring (grow_ring) before giving up (null).
  func.func @qr_record(%c: !llvm.ptr, %s: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sp = func.call @space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %pn = layout.load %sp, @quic_pn_space::@next_pn : !llvm.ptr -> i64
    %r0 = func.call @slot(%sp, %pn) : (!llvm.ptr, i64) -> !llvm.ptr
    %used0 = layout.load %r0, @quic_sent::@used : !llvm.ptr -> i64
    %busy0 = arith.cmpi ne, %used0, %c0 : i64
    %r = scf.if %busy0 -> (!llvm.ptr) {
      %g = func.call @grow_ring(%sp, %s) : (!llvm.ptr, i64) -> i1
      %r1 = func.call @slot(%sp, %pn) : (!llvm.ptr, i64) -> !llvm.ptr
      scf.yield %r1 : !llvm.ptr
    } else {
      scf.yield %r0 : !llvm.ptr
    }
    %used = layout.load %r, @quic_sent::@used : !llvm.ptr -> i64
    %busy = arith.cmpi ne, %used, %c0 : i64
    %res = scf.if %busy -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      layout.store %c0, %r, @quic_sent::@nframes : i64, !llvm.ptr
      scf.yield %r : !llvm.ptr
    }
    return %res : !llvm.ptr
  }

  func.func @qr_add_frame(%r: !llvm.ptr, %kind: i64, %a: i64, %b: i64, %x: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %o64 = arith.constant 64 : i64
    %n = layout.load %r, @quic_sent::@nframes : !llvm.ptr -> i64
    %room = arith.cmpi slt, %n, %c8 : i64
    scf.if %room {
      %o = arith.shli %n, %c5 : i64
      %o2 = arith.addi %o, %o64 : i64
      %f = llvm.getelementptr %r[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %kind, %f, @quic_frame_rec::@kind : i64, !llvm.ptr
      layout.store %a, %f, @quic_frame_rec::@a : i64, !llvm.ptr
      layout.store %b, %f, @quic_frame_rec::@b : i64, !llvm.ptr
      layout.store %x, %f, @quic_frame_rec::@c : i64, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %r, @quic_sent::@nframes : i64, !llvm.ptr
    }
    return %room : i1
  }

  // Reports every frame of record r acknowledged (lost = false) or lost.
  func.func private @frames(%c: !llvm.ptr, %s: i64, %r: !llvm.ptr, %lost: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %o64 = arith.constant 64 : i64
    %n = layout.load %r, @quic_sent::@nframes : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %o = arith.shli %i, %c5 : i64
      %o2 = arith.addi %o, %o64 : i64
      %f = llvm.getelementptr %r[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %k = layout.load %f, @quic_frame_rec::@kind : !llvm.ptr -> i64
      %a = layout.load %f, @quic_frame_rec::@a : !llvm.ptr -> i64
      %b = layout.load %f, @quic_frame_rec::@b : !llvm.ptr -> i64
      %x = layout.load %f, @quic_frame_rec::@c : !llvm.ptr -> i64
      scf.if %lost {
        func.call @qc_frame_lost(%c, %s, %k, %a, %b, %x) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      } else {
        func.call @qc_frame_acked(%c, %s, %k, %a, %b, %x) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
      }
    }
    return
  }

  // Takes record r out of the flight (slot freed).
  func.func private @retire(%c: !llvm.ptr, %sp: !llvm.ptr, %r: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %inf = layout.load %r, @quic_sent::@in_flight : !llvm.ptr -> i64
    %isinf = arith.cmpi ne, %inf, %c0 : i64
    scf.if %isinf {
      %size = layout.load %r, @quic_sent::@size : !llvm.ptr -> i64
      %neg = arith.subi %c0, %size : i64
      %ly1 = layout.load %c, @quic_conn::@in_flight : !llvm.ptr -> i64
      %ly2 = arith.addi %ly1, %neg : i64
      layout.store %ly2, %c, @quic_conn::@in_flight : i64, !llvm.ptr
    }
    %el = layout.load %r, @quic_sent::@eliciting : !llvm.ptr -> i64
    %isel = arith.cmpi ne, %el, %c0 : i64
    scf.if %isel {
      %m1 = arith.constant -1 : i64
      %ly3 = layout.load %sp, @quic_pn_space::@eliciting_in_flight : !llvm.ptr -> i64
      %ly4 = arith.addi %ly3, %m1 : i64
      layout.store %ly4, %sp, @quic_pn_space::@eliciting_in_flight : i64, !llvm.ptr
    }
    layout.store %c0, %r, @quic_sent::@used : i64, !llvm.ptr
    return
  }

  // Advances the lowest tracked packet number past freed slots.
  func.func private @advance_low(%sp: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %next = layout.load %sp, @quic_pn_space::@next_pn : !llvm.ptr -> i64
    %low0 = layout.load %sp, @quic_pn_space::@lowest_tracked : !llvm.ptr -> i64
    %low = scf.while (%l = %low0) : (i64) -> i64 {
      %below = arith.cmpi slt, %l, %next : i64
      %go = scf.if %below -> (i1) {
        %r = func.call @tracked(%sp, %l) : (!llvm.ptr, i64) -> !llvm.ptr
        %gone_z = llvm.mlir.zero : !llvm.ptr
        %gone = llvm.icmp "eq" %r, %gone_z : !llvm.ptr
        scf.yield %gone : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %l : i64
    } do {
    ^bb0(%l: i64):
      %l1 = arith.addi %l, %c1 : i64
      scf.yield %l1 : i64
    }
    layout.store %low, %sp, @quic_pn_space::@lowest_tracked : i64, !llvm.ptr
    return
  }

  // Only ack-eliciting or in-flight packets are recorded (RFC 9002 §A.1's
  // use of them; ngtcp2 keeps no other packets either): an ACK-only packet
  // is never acknowledged on its own, so its record would hold the slot
  // until a later ACK happened to cover it.  A recorded packet never
  // replaces a used slot: an ack-eliciting packet got its slot from
  // qr_record, and an in-flight padded one whose slot is still in use goes
  // untracked (one datagram less counted in flight, never a lost record).
  func.func @qr_on_sent(%c: !llvm.ptr, %s: i64, %size: i64, %el: i64, %inflight: i64, %now: i64, %flags: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sp = func.call @space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %pn = layout.load %sp, @quic_pn_space::@next_pn : !llvm.ptr -> i64
    %pn1 = arith.addi %pn, %c1 : i64
    layout.store %pn1, %sp, @quic_pn_space::@next_pn : i64, !llvm.ptr
    %isinf = arith.cmpi ne, %inflight, %c0 : i64
    %isel0 = arith.cmpi ne, %el, %c0 : i64
    %wanted = arith.ori %isinf, %isel0 : i1
    %r = func.call @slot(%sp, %pn) : (!llvm.ptr, i64) -> !llvm.ptr
    %used = layout.load %r, @quic_sent::@used : !llvm.ptr -> i64
    %free = arith.cmpi eq, %used, %c0 : i64
    %track = arith.andi %wanted, %free : i1
    scf.if %track {
      layout.store %pn, %r, @quic_sent::@pn : i64, !llvm.ptr
      layout.store %now, %r, @quic_sent::@time : i64, !llvm.ptr
      layout.store %size, %r, @quic_sent::@size : i64, !llvm.ptr
      layout.store %el, %r, @quic_sent::@eliciting : i64, !llvm.ptr
      layout.store %inflight, %r, @quic_sent::@in_flight : i64, !llvm.ptr
      layout.store %c1, %r, @quic_sent::@used : i64, !llvm.ptr
      // In-flight packets take a delivery-rate snapshot (net/cc.mlir);
      // bit 3 of the flags records an application-limited send.
      %c8 = arith.constant 8 : i64
      %appf = scf.if %isinf -> (i64) {
        %cc = layout.addr %c, @quic_conn::@cc : !llvm.ptr
        %snap = layout.addr %r, @quic_sent::@snap : !llvm.ptr
        %fl0 = layout.load %c, @quic_conn::@in_flight : !llvm.ptr -> i64
        %app = func.call @cc_rate_sent(%cc, %snap, %now, %fl0, %size) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
        %a = arith.select %app, %c8, %c0 : i64
        scf.yield %a : i64
      } else {
        scf.yield %c0 : i64
      }
      %flags2 = arith.ori %flags, %appf : i64
      layout.store %flags2, %r, @quic_sent::@flags : i64, !llvm.ptr
      scf.if %isinf {
        %ly5 = layout.load %c, @quic_conn::@in_flight : !llvm.ptr -> i64
        %ly6 = arith.addi %ly5, %size : i64
        layout.store %ly6, %c, @quic_conn::@in_flight : i64, !llvm.ptr
      }
      scf.if %isel0 {
        %ly9 = layout.load %sp, @quic_pn_space::@eliciting_in_flight : !llvm.ptr -> i64
        %ly10 = arith.addi %ly9, %c1 : i64
        layout.store %ly10, %sp, @quic_pn_space::@eliciting_in_flight : i64, !llvm.ptr
      }
    }
    // The pacer's tokens pay for in-flight packets, tracked or not.
    scf.if %isinf {
      %neg = arith.subi %c0, %size : i64
      %ly7 = layout.load %c, @quic_conn::@pace_tokens : !llvm.ptr -> i64
      %ly8 = arith.addi %ly7, %neg : i64
      layout.store %ly8, %c, @quic_conn::@pace_tokens : i64, !llvm.ptr
    }
    // ECT(0)-marked packets per space (ECN validation, RFC 9000 §13.4.2).
    %c3e = arith.constant 3 : i64
    %c2e = arith.constant 2 : i64
    %cp = arith.andi %flags, %c3e : i64
    %ect = arith.cmpi eq, %cp, %c2e : i64
    scf.if %ect {
      %ec = layout.addr %c, @quic_conn::@ecn[%s] : !llvm.ptr
      %n0 = layout.load %ec, @quic_ecn_counts::@ect0_sent : !llvm.ptr -> i64
      %n1 = arith.addi %n0, %c1 : i64
      layout.store %n1, %ec, @quic_ecn_counts::@ect0_sent : i64, !llvm.ptr
    }
    scf.if %isel0 {
      layout.store %now, %sp, @quic_pn_space::@last_eliciting_sent : i64, !llvm.ptr
    }
    %ly12 = layout.load %c, @quic_conn::@pkts_sent : !llvm.ptr -> i64
    %ly13 = arith.addi %ly12, %c1 : i64
    layout.store %ly13, %c, @quic_conn::@pkts_sent : i64, !llvm.ptr
    func.call @qr_set_timer(%c, %now) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @qr_app_limited(%c: !llvm.ptr) {
    %cc = layout.addr %c, @quic_conn::@cc : !llvm.ptr
    %f = layout.load %c, @quic_conn::@in_flight : !llvm.ptr -> i64
    func.call @cc_rate_app_limited(%cc, %f) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @qr_cwnd_room(%c: !llvm.ptr) -> i64 {
    %cc = layout.addr %c, @quic_conn::@cc : !llvm.ptr
    %w = func.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %f = layout.load %c, @quic_conn::@in_flight : !llvm.ptr -> i64
    %r = arith.subi %w, %f : i64
    return %r : i64
  }

  //===-- loss detection ---------------------------------------------------===//

  func.func private @loss_delay(%c: !llvm.ptr) -> i64 {
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    %gran = arith.constant 1000000 : i64
    %l = layout.load %c, @quic_conn::@rtt_latest : !llvm.ptr -> i64
    %s = layout.load %c, @quic_conn::@rtt_smoothed : !llvm.ptr -> i64
    %m = arith.maxsi %l, %s : i64
    %m9 = arith.muli %m, %c9 : i64
    %d = arith.shrui %m9, %c3 : i64
    %r = arith.maxsi %d, %gran : i64
    return %r : i64
  }

  // An in-flight record was lost: the controller's loss input.
  func.func private @lost_rec(%c: !llvm.ptr, %rec: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %cc = layout.addr %c, @quic_conn::@cc : !llvm.ptr
    %snap = layout.addr %rec, @quic_sent::@snap : !llvm.ptr
    %size = layout.load %rec, @quic_sent::@size : !llvm.ptr -> i64
    %f = layout.load %rec, @quic_sent::@flags : !llvm.ptr -> i64
    %ab = arith.andi %f, %c8 : i64
    %app = arith.cmpi ne, %ab, %c0 : i64
    func.call @cc_on_lost(%cc, %snap, %size, %app) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    return
  }

  func.func private @detect_lost(%c: !llvm.ptr, %s: i64, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %max = arith.constant 9223372036854775807 : i64
    %m1 = arith.constant -1 : i64
    %t = arith.constant true
    %sp = func.call @space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %la = layout.load %sp, @quic_pn_space::@largest_acked : !llvm.ptr -> i64
    %delay = func.call @loss_delay(%c) : (!llvm.ptr) -> i64
    %cut = arith.subi %now, %delay : i64
    %low = layout.load %sp, @quic_pn_space::@lowest_tracked : !llvm.ptr -> i64
    %end = arith.addi %la, %c1 : i64
    // (loss time, any in flight lost, largest lost send time, first lost
    //  eliciting pn, its time, last lost eliciting pn, its time, count)
    %r:8 = scf.for %pn = %low to %end step %c1 iter_args(%lt = %max, %anyl = %c0, %lsend = %c0, %fpn = %m1, %ft = %c0, %lpn = %m1, %ltm = %c0, %cnt = %c0) -> (i64, i64, i64, i64, i64, i64, i64, i64) : i64 {
      %rec = func.call @tracked(%sp, %pn) : (!llvm.ptr, i64) -> !llvm.ptr
      %none_z = llvm.mlir.zero : !llvm.ptr
      %none = llvm.icmp "eq" %rec, %none_z : !llvm.ptr
      %out:8 = scf.if %none -> (i64, i64, i64, i64, i64, i64, i64, i64) {
        scf.yield %lt, %anyl, %lsend, %fpn, %ft, %lpn, %ltm, %cnt : i64, i64, i64, i64, i64, i64, i64, i64
      } else {
        %ts = layout.load %rec, @quic_sent::@time : !llvm.ptr -> i64
        %old = arith.cmpi sle, %ts, %cut : i64
        %pn3 = arith.addi %pn, %c3 : i64
        %reord = arith.cmpi sge, %la, %pn3 : i64
        %lost = arith.ori %old, %reord : i1
        %res:8 = scf.if %lost -> (i64, i64, i64, i64, i64, i64, i64, i64) {
          %inf0 = layout.load %rec, @quic_sent::@in_flight : !llvm.ptr -> i64
          %el0 = layout.load %rec, @quic_sent::@eliciting : !llvm.ptr -> i64
          // A lost PMTU probe (flag bit 4) is no congestion signal (RFC
          // 9000 §14.4): it only leaves the flight (retire).  Any other
          // lost ack-eliciting packet above 1200 bytes feeds black-hole
          // detection.
          %rfl = layout.load %rec, @quic_sent::@flags : !llvm.ptr -> i64
          %c16 = arith.constant 16 : i64
          %pb = arith.andi %rfl, %c16 : i64
          %probe = arith.cmpi ne, %pb, %c0 : i64
          %inf = arith.select %probe, %c0, %inf0 : i64
          %el = arith.select %probe, %c0, %el0 : i64
          %lostinf = arith.cmpi ne, %inf, %c0 : i64
          scf.if %lostinf {
            func.call @lost_rec(%c, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
          }
          %rsz = layout.load %rec, @quic_sent::@size : !llvm.ptr -> i64
          %base = arith.constant 1200 : i64
          %bigl = arith.cmpi sgt, %rsz, %base : i64
          %elb = arith.cmpi ne, %el, %c0 : i64
          %bh = arith.andi %bigl, %elb : i1
          scf.if %bh {
            func.call @qc_pmtu_big(%c, %t) : (!llvm.ptr, i1) -> ()
          }
          %ecnm = func.call @ect_marked(%rec) : (!llvm.ptr) -> i1
          scf.if %ecnm {
            %ly14 = layout.load %c, @quic_conn::@ect0_lost : !llvm.ptr -> i64
            %ly15 = arith.addi %ly14, %c1 : i64
            layout.store %ly15, %c, @quic_conn::@ect0_lost : i64, !llvm.ptr
          }
          func.call @frames(%c, %s, %rec, %t) : (!llvm.ptr, i64, !llvm.ptr, i1) -> ()
          func.call @retire(%c, %sp, %rec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
          %ly17 = layout.load %c, @quic_conn::@pkts_lost : !llvm.ptr -> i64
          %ly18 = arith.addi %ly17, %c1 : i64
          layout.store %ly18, %c, @quic_conn::@pkts_lost : i64, !llvm.ptr
          %isinf = arith.cmpi ne, %inf, %c0 : i64
          %anyl2 = arith.select %isinf, %c1, %anyl : i64
          %ls2 = arith.maxsi %lsend, %ts : i64
          %lsend2 = arith.select %isinf, %ls2, %lsend : i64
          %isel = arith.cmpi ne, %el, %c0 : i64
          %nofirst = arith.cmpi slt, %fpn, %c0 : i64
          %setf = arith.andi %isel, %nofirst : i1
          %fpn2 = arith.select %setf, %pn, %fpn : i64
          %ft2 = arith.select %setf, %ts, %ft : i64
          %lpn2 = arith.select %isel, %pn, %lpn : i64
          %ltm2 = arith.select %isel, %ts, %ltm : i64
          %ci = arith.extui %isel : i1 to i64
          %cnt2 = arith.addi %cnt, %ci : i64
          scf.yield %lt, %anyl2, %lsend2, %fpn2, %ft2, %lpn2, %ltm2, %cnt2 : i64, i64, i64, i64, i64, i64, i64, i64
        } else {
          %when = arith.addi %ts, %delay : i64
          %lt2 = arith.minsi %lt, %when : i64
          scf.yield %lt2, %anyl, %lsend, %fpn, %ft, %lpn, %ltm, %cnt : i64, i64, i64, i64, i64, i64, i64, i64
        }
        scf.yield %res#0, %res#1, %res#2, %res#3, %res#4, %res#5, %res#6, %res#7 : i64, i64, i64, i64, i64, i64, i64, i64
      }
      scf.yield %out#0, %out#1, %out#2, %out#3, %out#4, %out#5, %out#6, %out#7 : i64, i64, i64, i64, i64, i64, i64, i64
    }
    %nolt = arith.cmpi eq, %r#0, %max : i64
    %ltv = arith.select %nolt, %c0, %r#0 : i64
    layout.store %ltv, %sp, @quic_pn_space::@loss_time : i64, !llvm.ptr
    func.call @advance_low(%sp) : (!llvm.ptr) -> ()
    func.call @ecn_all_lost(%c) : (!llvm.ptr) -> ()
    %anylost = arith.cmpi ne, %r#1, %c0 : i64
    scf.if %anylost {
      %cc = layout.addr %c, @quic_conn::@cc : !llvm.ptr
      %rs = func.call @cc_recovery_start_ns(%cc) : (!llvm.ptr) -> i64
      %after = arith.cmpi sgt, %r#2, %rs : i64
      scf.if %after {
        %w = func.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
        func.call @cc_on_congestion(%cc, %now, %w) : (!llvm.ptr, i64, i64) -> ()
        %ly20 = layout.load %c, @quic_conn::@cong_events : !llvm.ptr -> i64
        %ly21 = arith.addi %ly20, %c1 : i64
        layout.store %ly21, %c, @quic_conn::@cong_events : i64, !llvm.ptr
      }
      // Persistent congestion (§7.6).
      %has = layout.load %c, @quic_conn::@rtt_has_sample : !llvm.ptr -> i64
      %first_s = layout.load %c, @quic_conn::@rtt_first_time : !llvm.ptr -> i64
      %hs = arith.cmpi ne, %has, %c0 : i64
      %two = arith.cmpi sge, %r#7, %c2 : i64
      %span = arith.subi %r#5, %r#3 : i64
      %span1 = arith.addi %span, %c1 : i64
      %contig = arith.cmpi eq, %span1, %r#7 : i64
      %pto = func.call @qr_pto_ns(%c) : (!llvm.ptr) -> i64
      %dur = arith.muli %pto, %c3 : i64
      %gap = arith.subi %r#6, %r#4 : i64
      %long = arith.cmpi sgt, %gap, %dur : i64
      %aftersample = arith.cmpi sgt, %r#4, %first_s : i64
      %p1 = arith.andi %hs, %two : i1
      %p2 = arith.andi %p1, %contig : i1
      %p3 = arith.andi %p2, %long : i1
      %pc = arith.andi %p3, %aftersample : i1
      scf.if %pc {
        %w2 = func.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
        func.call @cc_on_persistent(%cc, %w2) : (!llvm.ptr, i64) -> ()
        %ly23 = layout.load %c, @quic_conn::@persistent_cong : !llvm.ptr -> i64
        %ly24 = arith.addi %ly23, %c1 : i64
        layout.store %ly24, %c, @quic_conn::@persistent_cong : i64, !llvm.ptr
      }
    }
    return
  }

  func.func @qr_on_ack(%c: !llvm.ptr, %s: i64, %ranges: !llvm.ptr, %n: i64, %delay: i64, %now: i64, %ecnp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %m1 = arith.constant -1 : i64
    %f = arith.constant false
    %sp = func.call @space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %r0 = layout.addr %ranges, @quic_ack_ranges::@r[%c0] : !llvm.ptr
    %largest = layout.load %r0, @quic_ack_range::@largest : !llvm.ptr -> i64
    %next = layout.load %sp, @quic_pn_space::@next_pn : !llvm.ptr -> i64
    %bad = arith.cmpi sge, %largest, %next : i64
    cf.cond_br %bad, ^viol, ^go
  ^viol:
    return %c10 : i64
  ^go:
    layout.store %c0, %c, @quic_conn::@ect0_newly_acked : i64, !llvm.ptr
    %la = layout.load %sp, @quic_pn_space::@largest_acked : !llvm.ptr -> i64
    %nla = arith.maxsi %la, %largest : i64
    layout.store %nla, %sp, @quic_pn_space::@largest_acked : i64, !llvm.ptr
    %cc = layout.addr %c, @quic_conn::@cc : !llvm.ptr
    %w0 = func.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %fl0 = layout.load %c, @quic_conn::@in_flight : !llvm.ptr -> i64
    %fl2 = arith.shli %fl0, %c1 : i64
    %limited = arith.cmpi sge, %fl2, %w0 : i64
    %rstart = func.call @cc_recovery_start_ns(%cc) : (!llvm.ptr) -> i64
    %low = layout.load %sp, @quic_pn_space::@lowest_tracked : !llvm.ptr -> i64
    // The controller's view of this ACK (net/cc.mlir).
    %evsz = layout.size @cc_ack
    %ev = llvm.alloca %evsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @cc_ack_begin(%ev, %now) : (!llvm.ptr, i64) -> ()
    // (newly acked any, largest newly acked pn, its send time, its
    //  ack-eliciting flag, any ack-eliciting newly acked, in-flight bytes
    //  sent after the recovery start)
    %res:6 = scf.for %i = %c0 to %n step %c1 iter_args(%any = %c0, %lpn = %m1, %lts = %c0, %lel = %c0, %anyel = %c0, %gsum = %c0) -> (i64, i64, i64, i64, i64, i64) : i64 {
      %ri = layout.addr %ranges, @quic_ack_ranges::@r[%i] : !llvm.ptr
      %lo0 = layout.load %ri, @quic_ack_range::@smallest : !llvm.ptr -> i64
      %hi0 = layout.load %ri, @quic_ack_range::@largest : !llvm.ptr -> i64
      %lo = arith.maxsi %lo0, %low : i64
      %hi1 = arith.subi %next, %c1 : i64
      %hi = arith.minsi %hi0, %hi1 : i64
      %e = arith.addi %hi, %c1 : i64
      %lo2 = arith.minsi %lo, %e : i64
      %inner:6 = scf.for %pn = %lo2 to %e step %c1 iter_args(%a = %any, %p = %lpn, %ts = %lts, %el = %lel, %ae = %anyel, %g = %gsum) -> (i64, i64, i64, i64, i64, i64) : i64 {
        %rec = func.call @tracked(%sp, %pn) : (!llvm.ptr, i64) -> !llvm.ptr
        %none_z = llvm.mlir.zero : !llvm.ptr
        %none = llvm.icmp "eq" %rec, %none_z : !llvm.ptr
        %r:6 = scf.if %none -> (i64, i64, i64, i64, i64, i64) {
          scf.yield %a, %p, %ts, %el, %ae, %g : i64, i64, i64, i64, i64, i64
        } else {
          %t = layout.load %rec, @quic_sent::@time : !llvm.ptr -> i64
          %size = layout.load %rec, @quic_sent::@size : !llvm.ptr -> i64
          %iel = layout.load %rec, @quic_sent::@eliciting : !llvm.ptr -> i64
          %inf = layout.load %rec, @quic_sent::@in_flight : !llvm.ptr -> i64
          // A packet above 1200 bytes arrived: no black hole.
          %bigsz = arith.constant 1200 : i64
          %bigack = arith.cmpi sgt, %size, %bigsz : i64
          scf.if %bigack {
            %fb = arith.constant false
            func.call @qc_pmtu_big(%c, %fb) : (!llvm.ptr, i1) -> ()
          }
          %ecnm = func.call @ect_marked(%rec) : (!llvm.ptr) -> i1
          scf.if %ecnm {
            %ly25 = layout.load %c, @quic_conn::@ect0_newly_acked : !llvm.ptr -> i64
            %ly26 = arith.addi %ly25, %c1 : i64
            layout.store %ly26, %c, @quic_conn::@ect0_newly_acked : i64, !llvm.ptr
            %ly27 = layout.load %c, @quic_conn::@ect0_acked : !llvm.ptr -> i64
            %ly28 = arith.addi %ly27, %c1 : i64
            layout.store %ly28, %c, @quic_conn::@ect0_acked : i64, !llvm.ptr
          }
          func.call @frames(%c, %s, %rec, %f) : (!llvm.ptr, i64, !llvm.ptr, i1) -> ()
          %isinf = arith.cmpi ne, %inf, %c0 : i64
          scf.if %isinf {
            %snap = layout.addr %rec, @quic_sent::@snap : !llvm.ptr
            %rfl = layout.load %rec, @quic_sent::@flags : !llvm.ptr -> i64
            %c8 = arith.constant 8 : i64
            %ab = arith.andi %rfl, %c8 : i64
            %app = arith.cmpi ne, %ab, %c0 : i64
            func.call @cc_rate_delivered(%cc, %ev, %snap, %t, %pn, %size, %app) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i1) -> ()
          }
          func.call @retire(%c, %sp, %rec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
          %afterrec = arith.cmpi sgt, %t, %rstart : i64
          %grow = arith.andi %isinf, %afterrec : i1
          %gadd = arith.select %grow, %size, %c0 : i64
          %g2 = arith.addi %g, %gadd : i64
          %higher = arith.cmpi sgt, %pn, %p : i64
          %p2 = arith.select %higher, %pn, %p : i64
          %ts2 = arith.select %higher, %t, %ts : i64
          %el2 = arith.select %higher, %iel, %el : i64
          %ae2 = arith.ori %ae, %iel : i64
          scf.yield %c1, %p2, %ts2, %el2, %ae2, %g2 : i64, i64, i64, i64, i64, i64
        }
        scf.yield %r#0, %r#1, %r#2, %r#3, %r#4, %r#5 : i64, i64, i64, i64, i64, i64
      }
      scf.yield %inner#0, %inner#1, %inner#2, %inner#3, %inner#4, %inner#5 : i64, i64, i64, i64, i64, i64
    }
    %newly = arith.cmpi ne, %res#0, %c0 : i64
    cf.cond_br %newly, ^update, ^done
  ^update:
    %necn = layout.load %c, @quic_conn::@ect0_newly_acked : !llvm.ptr -> i64
    func.call @ecn_on_ack(%c, %s, %ecnp, %necn, %res#2, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> ()
    // RTT sample from the largest acknowledged packet (§5.1).
    %islargest = arith.cmpi eq, %res#1, %largest : i64
    %anyel = arith.cmpi ne, %res#4, %c0 : i64
    %sample = arith.andi %islargest, %anyel : i1
    scf.if %sample {
      %lat = arith.subi %now, %res#2 : i64
      %isapp = arith.cmpi eq, %s, %c2 : i64
      %d = arith.select %isapp, %delay, %c0 : i64
      func.call @rtt_update(%c, %lat, %d, %now) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    func.call @detect_lost(%c, %s, %now) : (!llvm.ptr, i64, i64) -> ()
    // OnPacketsAcked after loss and ECN processing (RFC 9002 §A.7): only
    // bytes sent after the recovery start grow the window, so none when
    // this ACK started a new recovery period; recovery lasts until a
    // packet sent after its start is acknowledged.
    %rs2 = func.call @cc_recovery_start_ns(%cc) : (!llvm.ptr) -> i64
    %samerec = arith.cmpi eq, %rs2, %rstart : i64
    %gacked = arith.select %samerec, %res#5, %c0 : i64
    layout.store %gacked, %ev, @cc_ack::@acked : i64, !llvm.ptr
    scf.if %sample {
      %lat2 = layout.load %c, @quic_conn::@rtt_latest : !llvm.ptr -> i64
      layout.store %lat2, %ev, @cc_ack::@rtt : i64, !llvm.ptr
    }
    %srtt2 = layout.load %c, @quic_conn::@rtt_smoothed : !llvm.ptr -> i64
    layout.store %srtt2, %ev, @cc_ack::@srtt : i64, !llvm.ptr
    %mrtt = layout.load %c, @quic_conn::@rtt_min : !llvm.ptr -> i64
    layout.store %mrtt, %ev, @cc_ack::@min_rtt : i64, !llvm.ptr
    %fl1 = layout.load %c, @quic_conn::@in_flight : !llvm.ptr -> i64
    layout.store %fl1, %ev, @cc_ack::@inflight : i64, !llvm.ptr
    %limi = arith.extui %limited : i1 to i64
    layout.store %limi, %ev, @cc_ack::@cwnd_limited : i64, !llvm.ptr
    %inrec = arith.cmpi sle, %res#2, %rs2 : i64
    %inreci = arith.extui %inrec : i1 to i64
    layout.store %inreci, %ev, @cc_ack::@in_recovery : i64, !llvm.ptr
    func.call @cc_on_ack(%cc, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
    // PTO backoff reset, except at a client still unsure the server
    // validated its address (§6.2.1).
    %val = func.call @peer_validated(%c) : (!llvm.ptr) -> i1
    scf.if %val {
      layout.store %c0, %c, @quic_conn::@pto_count : i64, !llvm.ptr
    }
    func.call @advance_low(%sp) : (!llvm.ptr) -> ()
    func.call @qr_set_timer(%c, %now) : (!llvm.ptr, i64) -> ()
    cf.br ^done
  ^done:
    return %c0 : i64
  }

  // Server: always; client: once the handshake is confirmed or one of its
  // Handshake packets was acknowledged (§6.2.2.1, PeerCompletedAddressValidation).
  func.func private @peer_validated(%c: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %srv = layout.load %c, @quic_conn::@is_server : !llvm.ptr -> i64
    %conf = layout.load %c, @quic_conn::@confirmed : !llvm.ptr -> i64
    %sp1 = func.call @space(%c, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %la = layout.load %sp1, @quic_pn_space::@largest_acked : !llvm.ptr -> i64
    %a = arith.cmpi ne, %srv, %c0 : i64
    %b = arith.cmpi ne, %conf, %c0 : i64
    %d = arith.cmpi sge, %la, %c0 : i64
    %ab = arith.ori %a, %b : i1
    %r = arith.ori %ab, %d : i1
    return %r : i1
  }

  // Server blocked by the anti-amplification limit (§8.1).
  func.func private @amp_blocked(%c: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %srv = layout.load %c, @quic_conn::@is_server : !llvm.ptr -> i64
    %v = layout.load %c, @quic_conn::@validated : !llvm.ptr -> i64
    %rx = layout.load %c, @quic_conn::@bytes_rcvd : !llvm.ptr -> i64
    %tx = layout.load %c, @quic_conn::@bytes_sent : !llvm.ptr -> i64
    %lim = arith.muli %rx, %c3 : i64
    %full = arith.cmpi sge, %tx, %lim : i64
    %issrv = arith.cmpi ne, %srv, %c0 : i64
    %notv = arith.cmpi eq, %v, %c0 : i64
    %a = arith.andi %issrv, %notv : i1
    %r = arith.andi %a, %full : i1
    return %r : i1
  }

  // Earliest loss time over the spaces: (time, space), time 0 = none.
  func.func private @earliest_loss(%c: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %r:2 = scf.for %s = %c0 to %c3 step %c1 iter_args(%t = %c0, %sp = %c0) -> (i64, i64) : i64 {
      %p = func.call @space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %lt = layout.load %p, @quic_pn_space::@loss_time : !llvm.ptr -> i64
      %set = arith.cmpi sgt, %lt, %c0 : i64
      %none = arith.cmpi eq, %t, %c0 : i64
      %earlier = arith.cmpi slt, %lt, %t : i64
      %better0 = arith.ori %none, %earlier : i1
      %better = arith.andi %set, %better0 : i1
      %t2 = arith.select %better, %lt, %t : i64
      %s2 = arith.select %better, %s, %sp : i64
      scf.yield %t2, %s2 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // PTO deadline and space (§A.8 GetPtoTimeAndSpace); time 0 = none.
  func.func private @pto_time(%c: !llvm.ptr, %now: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %cnt = layout.load %c, @quic_conn::@pto_count : !llvm.ptr -> i64
    %base = func.call @pto_base(%c) : (!llvm.ptr) -> i64
    %dur = arith.shli %base, %cnt : i64
    %inflight = scf.for %s = %c0 to %c3 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %p = func.call @space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %n = layout.load %p, @quic_pn_space::@eliciting_in_flight : !llvm.ptr -> i64
      %a2 = arith.addi %a, %n : i64
      scf.yield %a2 : i64
    }
    %nothing = arith.cmpi eq, %inflight, %c0 : i64
    cf.cond_br %nothing, ^deadlock, ^spaces
  ^deadlock:
    // Client anti-deadlock: probe with Handshake keys if we have them.
    %p1 = func.call @space(%c, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %hk = layout.load %p1, @quic_pn_space::@wkeys : !llvm.ptr -> !llvm.ptr
    %hn_z = llvm.mlir.zero : !llvm.ptr
    %hn = llvm.icmp "eq" %hk, %hn_z : !llvm.ptr
    %sp = arith.select %hn, %c0, %c1 : i64
    %tdl = arith.addi %now, %dur : i64
    return %tdl, %sp : i64, i64
  ^spaces:
    %conf = layout.load %c, @quic_conn::@confirmed : !llvm.ptr -> i64
    %isconf = arith.cmpi ne, %conf, %c0 : i64
    %mad = func.call @max_ack_delay_ns(%c) : (!llvm.ptr) -> i64
    %madb = arith.shli %mad, %cnt : i64
    %r:2 = scf.for %s = %c0 to %c3 step %c1 iter_args(%t = %c0, %bs = %c0) -> (i64, i64) : i64 {
      %p = func.call @space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %n = layout.load %p, @quic_pn_space::@eliciting_in_flight : !llvm.ptr -> i64
      %disc = layout.load %p, @quic_pn_space::@keys_discarded : !llvm.ptr -> i64
      %has = arith.cmpi sgt, %n, %c0 : i64
      %live = arith.cmpi eq, %disc, %c0 : i64
      %isapp = arith.cmpi eq, %s, %c2 : i64
      %true = arith.constant true
      %notapp = arith.xori %isapp, %true : i1
      %appok = arith.ori %notapp, %isconf : i1
      %ok0 = arith.andi %has, %live : i1
      %ok = arith.andi %ok0, %appok : i1
      %last = layout.load %p, @quic_pn_space::@last_eliciting_sent : !llvm.ptr -> i64
      %d2 = arith.addi %dur, %madb : i64
      %d = arith.select %isapp, %d2, %dur : i64
      %when = arith.addi %last, %d : i64
      %none = arith.cmpi eq, %t, %c0 : i64
      %earlier = arith.cmpi slt, %when, %t : i64
      %b0 = arith.ori %none, %earlier : i1
      %better = arith.andi %ok, %b0 : i1
      %t2 = arith.select %better, %when, %t : i64
      %s2 = arith.select %better, %s, %bs : i64
      scf.yield %t2, %s2 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  func.func @qr_set_timer(%c: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %lt:2 = func.call @earliest_loss(%c) : (!llvm.ptr) -> (i64, i64)
    %haslt = arith.cmpi sgt, %lt#0, %c0 : i64
    cf.cond_br %haslt, ^loss, ^pto
  ^loss:
    layout.store %lt#0, %c, @quic_conn::@loss_timer : i64, !llvm.ptr
    layout.store %lt#1, %c, @quic_conn::@loss_timer_space : i64, !llvm.ptr
    return
  ^pto:
    %blocked = func.call @amp_blocked(%c) : (!llvm.ptr) -> i1
    %inflight = scf.for %s = %c0 to %c3 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %p = func.call @space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %n = layout.load %p, @quic_pn_space::@eliciting_in_flight : !llvm.ptr -> i64
      %a2 = arith.addi %a, %n : i64
      scf.yield %a2 : i64
    }
    %nothing = arith.cmpi eq, %inflight, %c0 : i64
    %val = func.call @peer_validated(%c) : (!llvm.ptr) -> i1
    %idle = arith.andi %nothing, %val : i1
    %off = arith.ori %blocked, %idle : i1
    cf.cond_br %off, ^cancel, ^arm
  ^cancel:
    layout.store %c0, %c, @quic_conn::@loss_timer : i64, !llvm.ptr
    return
  ^arm:
    %pt:2 = func.call @pto_time(%c, %now) : (!llvm.ptr, i64) -> (i64, i64)
    layout.store %pt#0, %c, @quic_conn::@loss_timer : i64, !llvm.ptr
    layout.store %pt#1, %c, @quic_conn::@loss_timer_space : i64, !llvm.ptr
    return
  }

  // PTO: the frames of the oldest (up to two) ack-eliciting packets in
  // flight are queued for retransmission; returns how many were found.
  func.func private @requeue(%c: !llvm.ptr, %s: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %t = arith.constant true
    %sp = func.call @space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %low = layout.load %sp, @quic_pn_space::@lowest_tracked : !llvm.ptr -> i64
    %next = layout.load %sp, @quic_pn_space::@next_pn : !llvm.ptr -> i64
    %r:2 = scf.while (%pn = %low, %n = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %pn, %next : i64
      %few = arith.cmpi slt, %n, %c2 : i64
      %go = arith.andi %more, %few : i1
      scf.condition(%go) %pn, %n : i64, i64
    } do {
    ^bb0(%pn: i64, %n: i64):
      %rec = func.call @tracked(%sp, %pn) : (!llvm.ptr, i64) -> !llvm.ptr
      %none_z = llvm.mlir.zero : !llvm.ptr
      %none = llvm.icmp "eq" %rec, %none_z : !llvm.ptr
      %n2 = scf.if %none -> (i64) {
        scf.yield %n : i64
      } else {
        %el = layout.load %rec, @quic_sent::@eliciting : !llvm.ptr -> i64
        %isel = arith.cmpi ne, %el, %c0 : i64
        %k = scf.if %isel -> (i64) {
          func.call @frames(%c, %s, %rec, %t) : (!llvm.ptr, i64, !llvm.ptr, i1) -> ()
          %n1 = arith.addi %n, %c1 : i64
          scf.yield %n1 : i64
        } else {
          scf.yield %n : i64
        }
        scf.yield %k : i64
      }
      %pn1 = arith.addi %pn, %c1 : i64
      scf.yield %pn1, %n2 : i64, i64
    }
    return %r#1 : i64
  }

  //===-- ECN (RFC 9000 §13.4, RFC 9002 §7.1) --------------------------------===//

  func.func private @ect_marked(%rec: !llvm.ptr) -> i1 {
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %f = layout.load %rec, @quic_sent::@flags : !llvm.ptr -> i64
    %cp = arith.andi %f, %c3 : i64
    %r = arith.cmpi eq, %cp, %c2 : i64
    return %r : i1
  }

  // Validation (§13.4.2.1, A.4) on an ACK that newly acknowledged
  // `newly` ECT(0)-marked packets: a plain ACK of marked packets, a
  // decreasing count, an ECT(0)+CE increase short of `newly`, or counts
  // above what we marked fail it (we stop marking); success with marked
  // packets makes the path ECN-capable.  A CE increase is a congestion
  // event when the largest acknowledged packet was sent after the current
  // recovery period started (RFC 9002 §7.1, B.7).
  func.func private @ecn_on_ack(%c: !llvm.ptr, %s: i64, %ecnp: !llvm.ptr, %newly: i64, %lsent: i64, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %state = layout.load %c, @quic_conn::@ecn_state : !llvm.ptr -> i64
    %failed = arith.cmpi eq, %state, %c3 : i64
    cf.cond_br %failed, ^out, ^check
  ^check:
    %blk = layout.addr %c, @quic_conn::@ecn[%s] : !llvm.ptr
    %plain_z = llvm.mlir.zero : !llvm.ptr
    %plain = llvm.icmp "eq" %ecnp, %plain_z : !llvm.ptr
    cf.cond_br %plain, ^plain, ^counts
  ^plain:
    %marked = arith.cmpi sgt, %newly, %c0 : i64
    scf.if %marked {
      layout.store %c3, %c, @quic_conn::@ecn_state : i64, !llvm.ptr
    }
    cf.br ^out
  ^counts:
    %e0 = layout.load %ecnp, @quic_ecn_cnt::@ect0 : !llvm.ptr -> i64
    %e1 = layout.load %ecnp, @quic_ecn_cnt::@ect1 : !llvm.ptr -> i64
    %ce = layout.load %ecnp, @quic_ecn_cnt::@ce : !llvm.ptr -> i64
    %p0 = layout.load %blk, @quic_ecn_counts::@peer_ect0 : !llvm.ptr -> i64
    %p1 = layout.load %blk, @quic_ecn_counts::@peer_ect1 : !llvm.ptr -> i64
    %pce = layout.load %blk, @quic_ecn_counts::@peer_ce : !llvm.ptr -> i64
    %sent = layout.load %blk, @quic_ecn_counts::@ect0_sent : !llvm.ptr -> i64
    %d0 = arith.cmpi slt, %e0, %p0 : i64
    %d1 = arith.cmpi slt, %e1, %p1 : i64
    %d2 = arith.cmpi slt, %ce, %pce : i64
    %inc0 = arith.subi %e0, %p0 : i64
    %incce = arith.subi %ce, %pce : i64
    %incs = arith.addi %inc0, %incce : i64
    %short = arith.cmpi slt, %incs, %newly : i64
    %tot = arith.addi %e0, %ce : i64
    %over = arith.cmpi sgt, %tot, %sent : i64
    %x1 = arith.ori %d0, %d1 : i1
    %x2 = arith.ori %d2, %short : i1
    %x3 = arith.ori %x1, %x2 : i1
    %bad = arith.ori %x3, %over : i1
    cf.cond_br %bad, ^fail, ^good
  ^fail:
    layout.store %c3, %c, @quic_conn::@ecn_state : i64, !llvm.ptr
    cf.br ^out
  ^good:
    layout.store %e0, %blk, @quic_ecn_counts::@peer_ect0 : i64, !llvm.ptr
    layout.store %e1, %blk, @quic_ecn_counts::@peer_ect1 : i64, !llvm.ptr
    layout.store %ce, %blk, @quic_ecn_counts::@peer_ce : i64, !llvm.ptr
    %some = arith.cmpi sgt, %newly, %c0 : i64
    %testing = arith.cmpi slt, %state, %c2 : i64
    %capable = arith.andi %some, %testing : i1
    scf.if %capable {
      layout.store %c2, %c, @quic_conn::@ecn_state : i64, !llvm.ptr
    }
    %cemark = arith.cmpi sgt, %incce, %c0 : i64
    scf.if %cemark {
      %cc = layout.addr %c, @quic_conn::@cc : !llvm.ptr
      %rs = func.call @cc_recovery_start_ns(%cc) : (!llvm.ptr) -> i64
      %after = arith.cmpi sgt, %lsent, %rs : i64
      scf.if %after {
        %w = func.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
        func.call @cc_on_ecn(%cc, %now, %w) : (!llvm.ptr, i64, i64) -> ()
        %ly29 = layout.load %c, @quic_conn::@ce_events : !llvm.ptr -> i64
        %ly30 = arith.addi %ly29, %c1 : i64
        layout.store %ly30, %c, @quic_conn::@ce_events : i64, !llvm.ptr
        %ly32 = layout.load %c, @quic_conn::@cong_events : !llvm.ptr -> i64
        %ly33 = arith.addi %ly32, %c1 : i64
        layout.store %ly33, %c, @quic_conn::@cong_events : i64, !llvm.ptr
      }
    }
    cf.br ^out
  ^out:
    return
  }

  // Testing (A.4): when every marked packet of the testing period was lost
  // and none acknowledged, the path drops ECN marks.
  func.func private @ecn_all_lost(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %state = layout.load %c, @quic_conn::@ecn_state : !llvm.ptr -> i64
    %marked = layout.load %c, @quic_conn::@ecn_test_sent : !llvm.ptr -> i64
    %lost = layout.load %c, @quic_conn::@ect0_lost : !llvm.ptr -> i64
    %acked = layout.load %c, @quic_conn::@ect0_acked : !llvm.ptr -> i64
    %testing = arith.cmpi sle, %state, %c1 : i64
    %some = arith.cmpi sgt, %marked, %c0 : i64
    %all = arith.cmpi sge, %lost, %marked : i64
    %none = arith.cmpi eq, %acked, %c0 : i64
    %a = arith.andi %testing, %some : i1
    %b = arith.andi %all, %none : i1
    %f = arith.andi %a, %b : i1
    scf.if %f {
      layout.store %c3, %c, @quic_conn::@ecn_state : i64, !llvm.ptr
    }
    return
  }

  // Retry (RFC 9002 §6.3) or rejected 0-RTT (RFC 9001 §4.6.2): every
  // tracked packet of space s (only 0-RTT ones when zrtt) has its frames
  // queued again and leaves the flight without counting as lost.
  func.func @qr_requeue(%c: !llvm.ptr, %s: i64, %zrtt: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %t = arith.constant true
    %sp = func.call @space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %low = layout.load %sp, @quic_pn_space::@lowest_tracked : !llvm.ptr -> i64
    %next = layout.load %sp, @quic_pn_space::@next_pn : !llvm.ptr -> i64
    scf.for %pn = %low to %next step %c1 : i64 {
      %rec = func.call @tracked(%sp, %pn) : (!llvm.ptr, i64) -> !llvm.ptr
      %none_z = llvm.mlir.zero : !llvm.ptr
      %none = llvm.icmp "eq" %rec, %none_z : !llvm.ptr
      %have = arith.xori %none, %t : i1
      scf.if %have {
        %fl = layout.load %rec, @quic_sent::@flags : !llvm.ptr -> i64
        %zb = arith.andi %fl, %c4 : i64
        %isz = arith.cmpi ne, %zb, %c0 : i64
        %notz = arith.xori %zrtt, %t : i1
        %take = arith.ori %notz, %isz : i1
        scf.if %take {
          func.call @frames(%c, %s, %rec, %t) : (!llvm.ptr, i64, !llvm.ptr, i1) -> ()
          func.call @retire(%c, %sp, %rec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        }
      }
    }
    func.call @advance_low(%sp) : (!llvm.ptr) -> ()
    layout.store %c0, %c, @quic_conn::@pto_count : i64, !llvm.ptr
    %now = layout.load %c, @quic_conn::@now : !llvm.ptr -> i64
    func.call @qr_set_timer(%c, %now) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @qr_on_timeout(%c: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %lt:2 = func.call @earliest_loss(%c) : (!llvm.ptr) -> (i64, i64)
    %haslt = arith.cmpi sgt, %lt#0, %c0 : i64
    cf.cond_br %haslt, ^loss, ^pto
  ^loss:
    func.call @detect_lost(%c, %lt#1, %now) : (!llvm.ptr, i64, i64) -> ()
    func.call @qr_set_timer(%c, %now) : (!llvm.ptr, i64) -> ()
    return
  ^pto:
    %s = layout.load %c, @quic_conn::@loss_timer_space : !llvm.ptr -> i64
    %found = func.call @requeue(%c, %s) : (!llvm.ptr, i64) -> i64
    %sp = func.call @space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %none = arith.cmpi eq, %found, %c0 : i64
    %probes = arith.select %none, %c1, %c2 : i64
    layout.store %probes, %sp, @quic_pn_space::@pto_probes : i64, !llvm.ptr
    %ly34 = layout.load %c, @quic_conn::@pto_count : !llvm.ptr -> i64
    %ly35 = arith.addi %ly34, %c1 : i64
    layout.store %ly35, %c, @quic_conn::@pto_count : i64, !llvm.ptr
    %ly37 = layout.load %c, @quic_conn::@ptos : !llvm.ptr -> i64
    %ly38 = arith.addi %ly37, %c1 : i64
    layout.store %ly38, %c, @quic_conn::@ptos : i64, !llvm.ptr
    func.call @qr_set_timer(%c, %now) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @qr_discard_space(%c: !llvm.ptr, %s: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sp = func.call @space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %disc = layout.load %sp, @quic_pn_space::@keys_discarded : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %disc, %c0 : i64
    scf.if %fresh {
      %low = layout.load %sp, @quic_pn_space::@lowest_tracked : !llvm.ptr -> i64
      %next = layout.load %sp, @quic_pn_space::@next_pn : !llvm.ptr -> i64
      scf.for %pn = %low to %next step %c1 : i64 {
        %rec = func.call @tracked(%sp, %pn) : (!llvm.ptr, i64) -> !llvm.ptr
        %none_z = llvm.mlir.zero : !llvm.ptr
        %none = llvm.icmp "eq" %rec, %none_z : !llvm.ptr
        %t = arith.constant true
        %have = arith.xori %none, %t : i1
        scf.if %have {
          func.call @retire(%c, %sp, %rec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        }
      }
      layout.store %next, %sp, @quic_pn_space::@lowest_tracked : i64, !llvm.ptr
      layout.store %c0, %sp, @quic_pn_space::@eliciting_in_flight : i64, !llvm.ptr
      layout.store %c0, %sp, @quic_pn_space::@loss_time : i64, !llvm.ptr
      layout.store %c0, %sp, @quic_pn_space::@unacked_eliciting : i64, !llvm.ptr
      layout.store %c0, %sp, @quic_pn_space::@ack_deadline : i64, !llvm.ptr
      layout.store %c0, %sp, @quic_pn_space::@pto_probes : i64, !llvm.ptr
      %rk = layout.load %sp, @quic_pn_space::@rkeys : !llvm.ptr -> !llvm.ptr
      %wk = layout.load %sp, @quic_pn_space::@wkeys : !llvm.ptr -> !llvm.ptr
      func.call @drop(%rk) : (!llvm.ptr) -> ()
      func.call @drop(%wk) : (!llvm.ptr) -> ()
      layout.store %null, %sp, @quic_pn_space::@rkeys : !llvm.ptr, !llvm.ptr
      layout.store %null, %sp, @quic_pn_space::@wkeys : !llvm.ptr, !llvm.ptr
      layout.store %c1, %sp, @quic_pn_space::@keys_discarded : i64, !llvm.ptr
      layout.store %c0, %c, @quic_conn::@pto_count : i64, !llvm.ptr
      %now = layout.load %c, @quic_conn::@now : !llvm.ptr -> i64
      func.call @qr_set_timer(%c, %now) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func private @drop(%k: !llvm.ptr) {
    %n_z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %k, %n_z : !llvm.ptr
    %t = arith.constant true
    %ok = arith.xori %n, %t : i1
    scf.if %ok {
      func.call @quic_keys_clear(%k) : (!llvm.ptr) -> ()
      llvm.call @free(%k) : (!llvm.ptr) -> ()
    }
    return
  }
}
