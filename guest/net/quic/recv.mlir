// QUIC packet reception (RFC 9000 §12-13, §17, §19; RFC 9001 §5-6) over
// the connection layout of net/quic/conn.mlir.
//
// A packet (already split from its datagram by the endpoint, header parsed
// by quic_parse_header) maps to its packet number space (Initial 0,
// Handshake 1, 0-RTT and 1-RTT 2).  A Retry goes to the client's Retry
// handling (net/quic/conn.mlir); 0-RTT packets are read only by a server
// holding the 0-RTT key and checked against the 0-RTT frame rules (§12.4).
// Without read keys for the space a packet is dropped (the peer
// retransmits).  Header protection
// is removed, the packet number recovered against the largest received,
// and the payload authenticated; failures drop the packet silently
// (§12.2).  Non-zero reserved bits after decryption are a
// PROTOCOL_VIOLATION (§17.2, §17.3.1).
//
// Key update (RFC 9001 §6.3): a short-header packet whose key phase
// differs from ours is opened with the precomputed next-phase keys when
// its number is above the first packet of the current phase, else with
// the previous keys (kept for three PTOs after an update).  Success with
// the next keys rotates the read keys (and the write keys too unless we
// initiated the update), so an update by the peer is answered at once.
//
// Duplicates (already in the received set) are dropped before their
// frames are processed (§12.3).  Frames are checked against the packet
// type (§12.4: Initial and Handshake carry only PADDING, PING, ACK,
// CRYPTO and CONNECTION_CLOSE 0x1c); malformed frames are
// FRAME_ENCODING_ERROR.  DATAGRAM frames (RFC 9221) go to the connection's
// receive queue (net/quic/conn_frames.mlir).  ACK-eliciting packets schedule an ACK: at once in
// the Initial and Handshake spaces or for every second packet, otherwise
// within our max_ack_delay of 25 ms (§13.2.1-13.2.2).  A server treats a
// Handshake packet as address validation and drops the Initial keys; a
// client adopts the server's Source Connection ID from its first Initial
// (§7.2).
//
// Paths (§9): handshake and 0-RTT packets count only on the connection's
// current path; a server moves to another path on a non-probing packet
// with the highest packet number once the handshake is confirmed
// (qc_peer_moved), a client accepts 1-RTT packets from the path it probes.
// ECN (§13.4.1): every processed packet counts its datagram's codepoint
// in its space; CE on an ack-eliciting packet asks for an immediate ACK.
//
// Batches (RFC 9001 §5; the receive side of the shared AEAD batch, as
// in Linux kTLS RX and WireGuard's parallel decryption): the packets of a
// batch go through three phases.  Phase 1, serial in order: kind, keys,
// header protection removal and packet number decoding (cheap, and the
// decoding needs no earlier packet of the batch: RFC 9000 A.2/A.3 against
// the largest number received when the batch started), the read keys
// chosen by key phase.  Phase 2: every run of consecutive packets under
// the same keys is opened as one crypto/offload.mlir aead_open_batch
// (inline multi-buffer AES-GCM, parallel tasks or, never for these
// in-place opens, the device, by its cost model), each packet verified on
// its own.  Phase 3, serial in order: what the earlier packets changed is
// honoured (closing, discarded keys, a key rotation that already made
// the next keys current), then the frames.
//
//   qc_recv_batch(conn, n, pkts, lens, hdrs, rxis, now, res)   n packets
//       of conn (pkts[i] / lens[i]: one packet, hdrs[i]: its @quic_hdr
//       from quic_parse_header, rxis[i]: its datagram's path @quic_rxi);
//       res[i] = 0 processed | -1 dropped | -2 undecryptable (no keys,
//       header protection or AEAD failure: a stateless reset candidate).
//       A single packet is the n = 1 batch.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  func.func private @quic_varint_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @quic_varint_len(i64) -> i64
  func.func private @quic_hp_remove(!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @quic_open_job(!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @aead_open_batch(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @quic_keys_next(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @quic_keys_clear(!llvm.ptr)
  func.func private @rt_add(!llvm.ptr, i64, i64) -> i64
  func.func private @rt_contains(!llvm.ptr, i64) -> i1
  func.func private @rt_covers(!llvm.ptr, i64, i64) -> i1
  func.func private @rt_count(!llvm.ptr) -> i64
  func.func private @rt_lo(!llvm.ptr, i64) -> i64
  func.func private @rt_hi(!llvm.ptr, i64) -> i64
  func.func private @quic_st_recv(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  func.func private @quic_st_on_reset(!llvm.ptr, i64, i64) -> i64
  func.func private @quic_st_send_done(!llvm.ptr) -> i1
  func.func private @qc_fail(!llvm.ptr, i64, i64)
  func.func private @qc_drain(!llvm.ptr, i64, i64)
  func.func private @qc_abort(!llvm.ptr)
  func.func private @qc_closing(!llvm.ptr) -> i1
  func.func private @qc_confirm(!llvm.ptr)
  func.func private @qc_crypto_input(!llvm.ptr, i64)
  func.func private @qc_stream_peer(!llvm.ptr, i64, i1, i64) -> !llvm.ptr
  func.func private @qc_stream_consumed(!llvm.ptr, !llvm.ptr)
  func.func private @qc_new_cid(!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @quic_ep_count(!llvm.ptr, i64)
  func.func private @qc_retire_cid(!llvm.ptr, i64) -> i64
  func.func private @qc_set_peer_cid0(!llvm.ptr, !llvm.ptr, i64)
  func.func private @qr_on_ack(!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @qr_pto_ns(!llvm.ptr) -> i64
  func.func private @qr_discard_space(!llvm.ptr, i64)
  func.func private @qr_requeue(!llvm.ptr, i64, i1)
  func.func private @qc_path_challenge(!llvm.ptr, !llvm.ptr)
  func.func private @qc_path_response(!llvm.ptr, !llvm.ptr)
  func.func private @qc_new_token_rx(!llvm.ptr, !llvm.ptr, i64)
  func.func private @qc_peer_moved(!llvm.ptr, !llvm.ptr, i64, i64)
  func.func private @qc_cid_seq(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @qc_rx_path(!llvm.ptr) -> i64
  func.func private @qc_set_token(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @qc_first_1rtt(!llvm.ptr, i64)
  func.func private @qc_dgram_rx(!llvm.ptr, !llvm.ptr, i64)
  func.func private @quic_retry_verify(!llvm.ptr, i64, !llvm.ptr, i64) -> i1
  func.func private @quic_initial_keys(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64

  func.func private @ld8(%p: !llvm.ptr, %off: i64) -> i64 {
    %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    %v = arith.extui %b : i8 to i64
    return %v : i64
  }
  func.func private @space(%c: !llvm.ptr, %s: i64) -> !llvm.ptr {
    %p = layout.addr %c, @quic_conn::@spaces[%s] : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @drop_keys(%k: !llvm.ptr) {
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

  //===-- frame reader -----------------------------------------------------===//

  // Varint at *posp (advanced); a failure sets *posp = -1 and returns 0.
  func.func private @getv(%p: !llvm.ptr, %n: i64, %posp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %pos = llvm.load %posp : !llvm.ptr -> i64
    %bad = arith.cmpi slt, %pos, %c0 : i64
    cf.cond_br %bad, ^fail, ^read
  ^read:
    %left = arith.subi %n, %pos : i64
    %q = llvm.getelementptr %p[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %k = func.call @quic_varint_get(%q, %left, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %kbad = arith.cmpi slt, %k, %c0 : i64
    cf.cond_br %kbad, ^trunc, ^ok
  ^trunc:
    llvm.store %m1, %posp : i64, !llvm.ptr
    cf.br ^fail
  ^ok:
    %np = arith.addi %pos, %k : i64
    llvm.store %np, %posp : i64, !llvm.ptr
    %v = llvm.load %out : !llvm.ptr -> i64
    return %v : i64
  ^fail:
    return %c0 : i64
  }

  // len bytes at *posp (advanced); a failure sets *posp = -1.
  func.func private @getb(%p: !llvm.ptr, %n: i64, %posp: !llvm.ptr, %len: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %pos = llvm.load %posp : !llvm.ptr -> i64
    %q = llvm.getelementptr %p[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %end = arith.addi %pos, %len : i64
    %b0 = arith.cmpi slt, %pos, %c0 : i64
    %b1 = arith.cmpi slt, %len, %c0 : i64
    %b2 = arith.cmpi sgt, %end, %n : i64
    %b01 = arith.ori %b0, %b1 : i1
    %bad = arith.ori %b01, %b2 : i1
    %np = arith.select %bad, %m1, %end : i64
    llvm.store %np, %posp : i64, !llvm.ptr
    return %q : !llvm.ptr
  }

  func.func private @failed(%posp: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %pos = llvm.load %posp : !llvm.ptr -> i64
    %b = arith.cmpi slt, %pos, %c0 : i64
    return %b : i1
  }

  //===-- received packet numbers (§12.3, §13.2.3) -------------------------===//

  // True when pn of space sp was received before: in the received set, or
  // below the floor the bounded set leaves when it drops its lowest range
  // (RT_DROP keeps the 64 newest ranges for ACK frames): everything below
  // the floor counts as received, as in ngtcp2's drop_first_gap, so a
  // replayed old packet is never processed twice.  O(log ranges).
  func.func @quic_pn_seen(%sp: !llvm.ptr, %pn: i64) -> i1 {
    %floor = layout.load %sp, @quic_pn_space::@rcvd_floor : !llvm.ptr -> i64
    %below = arith.cmpi slt, %pn, %floor : i64
    %rs = layout.load %sp, @quic_pn_space::@rcvd : !llvm.ptr -> !llvm.ptr
    %in = func.call @rt_contains(%rs, %pn) : (!llvm.ptr, i64) -> i1
    %r = arith.ori %below, %in : i1
    return %r : i1
  }

  // Records pn as received.  When the insertion dropped the set's lowest
  // range [lo, hi) the floor rises to hi; an insertion that failed (no
  // entry and none to drop) raises it past pn, so duplicates stay
  // detected either way.  O(log ranges) plus the set's memmove.
  func.func @quic_pn_record(%sp: !llvm.ptr, %pn: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t = arith.constant true
    %rs = layout.load %sp, @quic_pn_space::@rcvd : !llvm.ptr -> !llvm.ptr
    %n0 = func.call @rt_count(%rs) : (!llvm.ptr) -> i64
    %some = arith.cmpi sgt, %n0, %c0 : i64
    %b:2 = scf.if %some -> (i64, i64) {
      %lo = func.call @rt_lo(%rs, %c0) : (!llvm.ptr, i64) -> i64
      %hi = func.call @rt_hi(%rs, %c0) : (!llvm.ptr, i64) -> i64
      scf.yield %lo, %hi : i64, i64
    } else {
      scf.yield %c0, %c0 : i64, i64
    }
    %pn1 = arith.addi %pn, %c1 : i64
    %ar = func.call @rt_add(%rs, %pn, %pn1) : (!llvm.ptr, i64, i64) -> i64
    %kept = func.call @rt_covers(%rs, %b#0, %b#1) : (!llvm.ptr, i64, i64) -> i1
    %lost = arith.xori %kept, %t : i1
    %dropped = arith.andi %some, %lost : i1
    %failed = arith.cmpi slt, %ar, %c0 : i64
    %floor = layout.load %sp, @quic_pn_space::@rcvd_floor : !llvm.ptr -> i64
    %f1 = arith.select %dropped, %b#1, %floor : i64
    %f2 = arith.select %failed, %pn1, %f1 : i64
    %nf = arith.maxsi %floor, %f2 : i64
    layout.store %nf, %sp, @quic_pn_space::@rcvd_floor : i64, !llvm.ptr
    return
  }

  // Connection flow control on received stream data (§4.1).
  func.func private @conn_received(%c: !llvm.ptr, %grow: i64, %ftype: i64) {
    %c3 = arith.constant 3 : i64
    %ly1 = layout.load %c, @quic_conn::@rcvd_highest : !llvm.ptr -> i64
    %ly2 = arith.addi %ly1, %grow : i64
    layout.store %ly2, %c, @quic_conn::@rcvd_highest : i64, !llvm.ptr
    %rx = layout.load %c, @quic_conn::@rcvd_highest : !llvm.ptr -> i64
    %mx = layout.load %c, @quic_conn::@max_data : !llvm.ptr -> i64
    %over = arith.cmpi sgt, %rx, %mx : i64
    scf.if %over {
      func.call @qc_fail(%c, %c3, %ftype) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // Maps a stream-module error to its transport error (§4, §19.8).
  func.func private @stream_err(%c: !llvm.ptr, %r: i64, %ftype: i64) {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c13 = arith.constant 13 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %m3 = arith.constant -3 : i64
    %e1 = arith.cmpi eq, %r, %m1 : i64
    %e2 = arith.cmpi eq, %r, %m2 : i64
    %e3 = arith.cmpi eq, %r, %m3 : i64
    %a = arith.select %e3, %c13, %c1 : i64
    %b = arith.select %e2, %c6, %a : i64
    %code = arith.select %e1, %c3, %b : i64
    func.call @qc_fail(%c, %code, %ftype) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  //===-- frames -----------------------------------------------------------===//
  // Each handler returns 0 (not ack-eliciting), 1 (ack-eliciting), 3
  // (ack-eliciting CRYPTO), -1 (the connection was failed) or -2
  // (FRAME_ENCODING_ERROR).

  // ACK frame fields after the type (§19.3): Largest Acknowledged, ACK
  // Delay (into *delayp), ACK Range Count, First ACK Range and the ranges,
  // decoded into buf (@quic_ack_ranges, largest first; the first 64 are
  // kept, older ones only checked).  Returns the number of ranges kept or
  // -2 (FRAME_ENCODING_ERROR): truncated, a range below packet number 0,
  // or a range count the bytes left cannot hold.  Every Gap / ACK Range
  // Length pair takes at least two bytes, so the count is checked against
  // (n - pos) / 2 before the walk, which stops at the first bad range: the
  // cost is O(n - pos) whatever the count field says.
  func.func @quic_ack_parse(%p: !llvm.ptr, %n: i64, %posp: !llvm.ptr, %buf: !llvm.ptr, %delayp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c64 = arith.constant 64 : i64
    %m2 = arith.constant -2 : i64
    %t = arith.constant true
    %largest = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %delay = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %count = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %first = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.store %delay, %delayp : i64, !llvm.ptr
    %f0 = func.call @failed(%posp) : (!llvm.ptr) -> i1
    %fbad = arith.cmpi sgt, %first, %largest : i64
    %pos = llvm.load %posp : !llvm.ptr -> i64
    %left = arith.subi %n, %pos : i64
    %fit = arith.shrui %left, %c1 : i64
    %toomany = arith.cmpi ugt, %count, %fit : i64
    %bad0 = arith.ori %f0, %fbad : i1
    %bad1 = arith.ori %bad0, %toomany : i1
    cf.cond_br %bad1, ^enc, ^ranges
  ^enc:
    return %m2 : i64
  ^ranges:
    %small = arith.subi %largest, %first : i64
    %r0 = layout.addr %buf, @quic_ack_ranges::@r[%c0] : !llvm.ptr
    layout.store %small, %r0, @quic_ack_range::@smallest : i64, !llvm.ptr
    layout.store %largest, %r0, @quic_ack_range::@largest : i64, !llvm.ptr
    // (ranges walked, smallest so far, ranges kept, ok)
    %r:4 = scf.while (%i = %c0, %cur = %small, %k = %c1, %ok = %t) : (i64, i64, i64, i1) -> (i64, i64, i64, i1) {
      %more = arith.cmpi ult, %i, %count : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %i, %cur, %k, %ok : i64, i64, i64, i1
    } do {
    ^bb0(%i: i64, %cur: i64, %k: i64, %ok: i1):
      %gap = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %len = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %g2 = arith.addi %gap, %c2 : i64
      %hi = arith.subi %cur, %g2 : i64
      %lo = arith.subi %hi, %len : i64
      %hneg = arith.cmpi slt, %hi, %c0 : i64
      %lneg = arith.cmpi slt, %lo, %c0 : i64
      %ff = func.call @failed(%posp) : (!llvm.ptr) -> i1
      %b1 = arith.ori %hneg, %lneg : i1
      %b2 = arith.ori %b1, %ff : i1
      %ok2 = arith.xori %b2, %t : i1
      %room = arith.cmpi slt, %k, %c64 : i64
      %store = arith.andi %room, %ok2 : i1
      scf.if %store {
        %rk = layout.addr %buf, @quic_ack_ranges::@r[%k] : !llvm.ptr
        layout.store %lo, %rk, @quic_ack_range::@smallest : i64, !llvm.ptr
        layout.store %hi, %rk, @quic_ack_range::@largest : i64, !llvm.ptr
      }
      %ki = arith.extui %store : i1 to i64
      %k2 = arith.addi %k, %ki : i64
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1, %lo, %k2, %ok2 : i64, i64, i64, i1
    }
    cf.cond_br %r#3, ^done, ^enc
  ^done:
    return %r#2 : i64
  }

  func.func private @f_ack(%c: !llvm.ptr, %s: i64, %p: !llvm.ptr, %n: i64, %posp: !llvm.ptr, %type: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %bytes = layout.size @quic_ack_ranges
    %buf = llvm.alloca %bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %delayp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ecnb = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %kept = func.call @quic_ack_parse(%p, %n, %posp, %buf, %delayp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %delay = llvm.load %delayp : !llvm.ptr -> i64
    %pbad = arith.cmpi slt, %kept, %c0 : i64
    cf.cond_br %pbad, ^enc, ^ecn
  ^enc:
    return %m2 : i64
  ^ecn:
    // ACK_ECN (§19.3.2): ECT(0), ECT(1) and CE counts.
    %isecn = arith.cmpi eq, %type, %c3 : i64
    scf.if %isecn {
      %e0 = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %e1 = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %e2 = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      layout.store %e0, %ecnb, @quic_ecn_cnt::@ect0 : i64, !llvm.ptr
      layout.store %e1, %ecnb, @quic_ecn_cnt::@ect1 : i64, !llvm.ptr
      layout.store %e2, %ecnb, @quic_ecn_cnt::@ce : i64, !llvm.ptr
    }
    %nul = llvm.mlir.zero : !llvm.ptr
    %ecnp = llvm.select %isecn, %ecnb, %nul : i1, !llvm.ptr
    %f1 = func.call @failed(%posp) : (!llvm.ptr) -> i1
    cf.cond_br %f1, ^enc, ^apply
  ^apply:
    %exp = layout.load %c, @quic_conn::@peer_ack_delay_exp : !llvm.ptr -> i64
    %cap = arith.constant 1073741824 : i64
    %d0 = arith.minsi %delay, %cap : i64
    %dus = arith.shli %d0, %exp : i64
    %k1000 = arith.constant 1000 : i64
    %dns = arith.muli %dus, %k1000 : i64
    %now = layout.load %c, @quic_conn::@now : !llvm.ptr -> i64
    %e = func.call @qr_on_ack(%c, %s, %buf, %kept, %dns, %now, %ecnp) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %bad, ^viol, ^done
  ^viol:
    func.call @qc_fail(%c, %e, %type) : (!llvm.ptr, i64, i64) -> ()
    return %m1 : i64
  ^done:
    return %c0 : i64
  }

  func.func private @f_crypto(%c: !llvm.ptr, %s: i64, %p: !llvm.ptr, %n: i64, %posp: !llvm.ptr, %type: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %lim = arith.constant 4611686018427387903 : i64
    %off = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %len = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %data = func.call @getb(%p, %n, %posp, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> !llvm.ptr
    %f = func.call @failed(%posp) : (!llvm.ptr) -> i1
    %end = arith.addi %off, %len : i64
    %big = arith.cmpi sgt, %end, %lim : i64
    %bad = arith.ori %f, %big : i1
    cf.cond_br %bad, ^enc, ^go
  ^enc:
    return %m2 : i64
  ^go:
    %sp = func.call @space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %cs = layout.load %sp, @quic_pn_space::@crypto : !llvm.ptr -> !llvm.ptr
    %r = func.call @quic_st_recv(%cs, %off, %data, %len, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %err = arith.cmpi slt, %r, %c0 : i64
    cf.cond_br %err, ^serr, ^ok
  ^serr:
    func.call @stream_err(%c, %r, %type) : (!llvm.ptr, i64, i64) -> ()
    return %m1 : i64
  ^ok:
    return %c3 : i64
  }

  func.func private @f_stream(%c: !llvm.ptr, %s: i64, %p: !llvm.ptr, %n: i64, %posp: !llvm.ptr, %type: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %lim = arith.constant 4611686018427387903 : i64
    %f = arith.constant false
    %sid = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ob = arith.andi %type, %c4 : i64
    %hasoff = arith.cmpi ne, %ob, %c0 : i64
    %off = scf.if %hasoff -> (i64) {
      %v = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    %lb = arith.andi %type, %c2 : i64
    %haslen = arith.cmpi ne, %lb, %c0 : i64
    %len = scf.if %haslen -> (i64) {
      %v = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %v : i64
    } else {
      %pos = llvm.load %posp : !llvm.ptr -> i64
      %rest = arith.subi %n, %pos : i64
      scf.yield %rest : i64
    }
    %fin = arith.andi %type, %c1 : i64
    %data = func.call @getb(%p, %n, %posp, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> !llvm.ptr
    %bad = func.call @failed(%posp) : (!llvm.ptr) -> i1
    cf.cond_br %bad, ^enc, ^limit
  ^enc:
    return %m2 : i64
  ^limit:
    %end = arith.addi %off, %len : i64
    %big = arith.cmpi sgt, %end, %lim : i64
    cf.cond_br %big, ^flow, ^find
  ^flow:
    func.call @qc_fail(%c, %c3, %type) : (!llvm.ptr, i64, i64) -> ()
    return %m1 : i64
  ^find:
    %st = func.call @qc_stream_peer(%c, %sid, %f, %type) : (!llvm.ptr, i64, i1, i64) -> !llvm.ptr
    %closing = func.call @qc_closing(%c) : (!llvm.ptr) -> i1
    cf.cond_br %closing, ^dead, ^have
  ^dead:
    return %m1 : i64
  ^have:
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %st, %none_z : !llvm.ptr
    cf.cond_br %none, ^ok, ^recv
  ^recv:
    // Data carried by 0-RTT packets marks the stream early (RFC 8470).
    %z = layout.load %c, @quic_conn::@rx_zrtt : !llvm.ptr -> i64
    %isz = arith.cmpi ne, %z, %c0 : i64
    scf.if %isz {
      %c8e = arith.constant 8 : i64
      %fl = layout.load %st, @quic_stream::@flags : !llvm.ptr -> i64
      %fl2 = arith.ori %fl, %c8e : i64
      layout.store %fl2, %st, @quic_stream::@flags : i64, !llvm.ptr
    }
    %r = func.call @quic_st_recv(%st, %off, %data, %len, %fin) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %err = arith.cmpi slt, %r, %c0 : i64
    cf.cond_br %err, ^serr, ^count
  ^serr:
    func.call @stream_err(%c, %r, %type) : (!llvm.ptr, i64, i64) -> ()
    return %m1 : i64
  ^count:
    func.call @conn_received(%c, %r, %type) : (!llvm.ptr, i64, i64) -> ()
    // Data after our STOP_SENDING is discarded: consumed at once.
    func.call @qc_stream_consumed(%c, %st) : (!llvm.ptr, !llvm.ptr) -> ()
    cf.br ^ok
  ^ok:
    return %c1 : i64
  }

  func.func private @f_reset(%c: !llvm.ptr, %s: i64, %p: !llvm.ptr, %n: i64, %posp: !llvm.ptr, %type: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %f = arith.constant false
    %sid = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %code = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %final = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %bad = func.call @failed(%posp) : (!llvm.ptr) -> i1
    cf.cond_br %bad, ^enc, ^find
  ^enc:
    return %m2 : i64
  ^find:
    %st = func.call @qc_stream_peer(%c, %sid, %f, %type) : (!llvm.ptr, i64, i1, i64) -> !llvm.ptr
    %closing = func.call @qc_closing(%c) : (!llvm.ptr) -> i1
    cf.cond_br %closing, ^dead, ^have
  ^dead:
    return %m1 : i64
  ^have:
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %st, %none_z : !llvm.ptr
    cf.cond_br %none, ^ok, ^reset
  ^reset:
    %r = func.call @quic_st_on_reset(%st, %code, %final) : (!llvm.ptr, i64, i64) -> i64
    %err = arith.cmpi slt, %r, %c0 : i64
    cf.cond_br %err, ^serr, ^count
  ^serr:
    func.call @stream_err(%c, %r, %type) : (!llvm.ptr, i64, i64) -> ()
    return %m1 : i64
  ^count:
    func.call @conn_received(%c, %r, %type) : (!llvm.ptr, i64, i64) -> ()
    // Everything up to the final size is discarded: consumed (§4.5).
    func.call @qc_stream_consumed(%c, %st) : (!llvm.ptr, !llvm.ptr) -> ()
    cf.br ^ok
  ^ok:
    return %c1 : i64
  }

  // STOP_SENDING (0x05), MAX_STREAM_DATA (0x11), STREAM_DATA_BLOCKED (0x15).
  func.func private @f_stream_ctl(%c: !llvm.ptr, %s: i64, %p: !llvm.ptr, %n: i64, %posp: !llvm.ptr, %type: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c17 = arith.constant 17 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %t = arith.constant true
    %sid = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %bad = func.call @failed(%posp) : (!llvm.ptr) -> i1
    cf.cond_br %bad, ^enc, ^find
  ^enc:
    return %m2 : i64
  ^find:
    %is5 = arith.cmpi eq, %type, %c5 : i64
    %is17 = arith.cmpi eq, %type, %c17 : i64
    %sending = arith.ori %is5, %is17 : i1
    %st = func.call @qc_stream_peer(%c, %sid, %sending, %type) : (!llvm.ptr, i64, i1, i64) -> !llvm.ptr
    %closing = func.call @qc_closing(%c) : (!llvm.ptr) -> i1
    cf.cond_br %closing, ^dead, ^have
  ^dead:
    return %m1 : i64
  ^have:
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %st, %none_z : !llvm.ptr
    %live = arith.xori %none, %t : i1
    scf.if %live {
      scf.if %is17 {
        %old = layout.load %st, @quic_stream::@s_max : !llvm.ptr -> i64
        %nm = arith.maxsi %old, %v : i64
        layout.store %nm, %st, @quic_stream::@s_max : i64, !llvm.ptr
      }
      scf.if %is5 {
        %stop = layout.load %st, @quic_stream::@stop_rcvd : !llvm.ptr -> i64
        %first = arith.cmpi eq, %stop, %c0 : i64
        scf.if %first {
          %v1 = arith.addi %v, %c1 : i64
          layout.store %v1, %st, @quic_stream::@stop_rcvd : i64, !llvm.ptr
          // Answer with RESET_STREAM unless everything is already acknowledged (§3.5).
          %done = func.call @quic_st_send_done(%st) : (!llvm.ptr) -> i1
          %rst = layout.load %st, @quic_stream::@reset_state : !llvm.ptr -> i64
          %norst = arith.cmpi eq, %rst, %c0 : i64
          %open = arith.xori %done, %t : i1
          %go = arith.andi %open, %norst : i1
          scf.if %go {
            layout.store %c1, %st, @quic_stream::@reset_state : i64, !llvm.ptr
            layout.store %v, %st, @quic_stream::@reset_code : i64, !llvm.ptr
          }
          %ev = layout.load %st, @quic_stream::@events : !llvm.ptr -> i64
          %ev2 = arith.ori %ev, %c2 : i64
          layout.store %ev2, %st, @quic_stream::@events : i64, !llvm.ptr
        }
      }
    }
    return %c1 : i64
  }

  func.func private @f_new_cid(%c: !llvm.ptr, %s: i64, %p: !llvm.ptr, %n: i64, %posp: !llvm.ptr, %type: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %seq = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %rpt = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %lp = func.call @getb(%p, %n, %posp, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> !llvm.ptr
    %f0 = func.call @failed(%posp) : (!llvm.ptr) -> i1
    cf.cond_br %f0, ^enc, ^id
  ^enc:
    return %m2 : i64
  ^id:
    %lb = llvm.load %lp : !llvm.ptr -> i8
    %len = arith.extui %lb : i8 to i64
    %cid = func.call @getb(%p, %n, %posp, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> !llvm.ptr
    %tok = func.call @getb(%p, %n, %posp, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64) -> !llvm.ptr
    %f1 = func.call @failed(%posp) : (!llvm.ptr) -> i1
    cf.cond_br %f1, ^enc, ^store
  ^store:
    %e = func.call @qc_new_cid(%c, %seq, %rpt, %cid, %len, %tok) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %bad, ^err, ^ok
  ^err:
    func.call @qc_fail(%c, %e, %type) : (!llvm.ptr, i64, i64) -> ()
    return %m1 : i64
  ^ok:
    return %c1 : i64
  }

  func.func private @f_close(%c: !llvm.ptr, %s: i64, %p: !llvm.ptr, %n: i64, %posp: !llvm.ptr, %type: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c28 = arith.constant 28 : i64
    %m2 = arith.constant -2 : i64
    %code = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %is1c = arith.cmpi eq, %type, %c28 : i64
    scf.if %is1c {
      %ft = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    }
    %rl = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %reason = func.call @getb(%p, %n, %posp, %rl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> !llvm.ptr
    %bad = func.call @failed(%posp) : (!llvm.ptr) -> i1
    cf.cond_br %bad, ^enc, ^drain
  ^enc:
    return %m2 : i64
  ^drain:
    %t = arith.constant true
    %app = arith.xori %is1c, %t : i1
    %appv = arith.extui %app : i1 to i64
    func.call @qc_drain(%c, %code, %appv) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  }

  // Remaining frame types: PING, NEW_TOKEN, MAX_DATA, MAX_STREAMS,
  // DATA_BLOCKED, STREAMS_BLOCKED, RETIRE_CONNECTION_ID, PATH_CHALLENGE,
  // PATH_RESPONSE, HANDSHAKE_DONE; -2 for unknown types.
  func.func private @f_misc(%c: !llvm.ptr, %s: i64, %p: !llvm.ptr, %n: i64, %posp: !llvm.ptr, %type: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %s60 = arith.constant 1152921504606846976 : i64
    %t01 = arith.constant 1 : i64
    %t07 = arith.constant 7 : i64
    %t10 = arith.constant 16 : i64
    %t12 = arith.constant 18 : i64
    %t13 = arith.constant 19 : i64
    %t14 = arith.constant 20 : i64
    %t16 = arith.constant 22 : i64
    %t17 = arith.constant 23 : i64
    %t19 = arith.constant 25 : i64
    %t1a = arith.constant 26 : i64
    %t1b = arith.constant 27 : i64
    %t1e = arith.constant 30 : i64
    %srv = layout.load %c, @quic_conn::@is_server : !llvm.ptr -> i64
    %issrv = arith.cmpi ne, %srv, %c0 : i64
    %isping = arith.cmpi eq, %type, %t01 : i64
    cf.cond_br %isping, ^elicit, ^token
  ^elicit:
    return %c1 : i64
  ^enc:
    return %m2 : i64
  ^viol:
    func.call @qc_fail(%c, %c10, %type) : (!llvm.ptr, i64, i64) -> ()
    return %m1 : i64
  ^token:
    %istok = arith.cmpi eq, %type, %t07 : i64
    cf.cond_br %istok, ^newtoken, ^maxdata
  ^newtoken:
    cf.cond_br %issrv, ^viol, ^tokread
  ^tokread:
    %tl = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %tb = func.call @getb(%p, %n, %posp, %tl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> !llvm.ptr
    %tf = func.call @failed(%posp) : (!llvm.ptr) -> i1
    %tz = arith.cmpi eq, %tl, %c0 : i64
    %tbad = arith.ori %tf, %tz : i1
    cf.cond_br %tbad, ^enc, ^tokstore
  ^tokstore:
    func.call @qc_new_token_rx(%c, %tb, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    cf.br ^elicit
  ^maxdata:
    %ismd = arith.cmpi eq, %type, %t10 : i64
    cf.cond_br %ismd, ^md, ^maxstreams
  ^md:
    %v = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %mf = func.call @failed(%posp) : (!llvm.ptr) -> i1
    cf.cond_br %mf, ^enc, ^mdset
  ^mdset:
    %old = layout.load %c, @quic_conn::@peer_max_data : !llvm.ptr -> i64
    %nm = arith.maxsi %old, %v : i64
    layout.store %nm, %c, @quic_conn::@peer_max_data : i64, !llvm.ptr
    cf.br ^elicit
  ^maxstreams:
    %isb = arith.cmpi eq, %type, %t12 : i64
    %isu = arith.cmpi eq, %type, %t13 : i64
    %isms = arith.ori %isb, %isu : i1
    cf.cond_br %isms, ^ms, ^blocked
  ^ms:
    %mv = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %msf = func.call @failed(%posp) : (!llvm.ptr) -> i1
    %mbig = arith.cmpi ugt, %mv, %s60 : i64
    %msbad = arith.ori %msf, %mbig : i1
    cf.cond_br %msbad, ^enc, ^msset
  ^msset:
    %ly18 = layout.addr %c, @quic_conn::@peer_max_uni : !llvm.ptr
    %ly19 = layout.addr %c, @quic_conn::@peer_max_bidi : !llvm.ptr
    %ly20 = arith.select %isu, %ly18, %ly19 : !llvm.ptr
    %mold = llvm.load %ly20 : !llvm.ptr -> i64
    %mn = arith.maxsi %mold, %mv : i64
    %ly21 = layout.addr %c, @quic_conn::@peer_max_uni : !llvm.ptr
    %ly22 = layout.addr %c, @quic_conn::@peer_max_bidi : !llvm.ptr
    %ly23 = arith.select %isu, %ly21, %ly22 : !llvm.ptr
    llvm.store %mn, %ly23 : i64, !llvm.ptr
    cf.br ^elicit
  ^blocked:
    %isdb = arith.cmpi eq, %type, %t14 : i64
    %issb = arith.cmpi eq, %type, %t16 : i64
    %issu = arith.cmpi eq, %type, %t17 : i64
    %sbl = arith.ori %issb, %issu : i1
    %anyb = arith.ori %isdb, %sbl : i1
    cf.cond_br %anyb, ^bl, ^retire
  ^bl:
    %bv = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %bf = func.call @failed(%posp) : (!llvm.ptr) -> i1
    %bbig = arith.cmpi ugt, %bv, %s60 : i64
    %sbig = arith.andi %sbl, %bbig : i1
    %bbad = arith.ori %bf, %sbig : i1
    cf.cond_br %bbad, ^enc, ^elicit
  ^retire:
    %isrt = arith.cmpi eq, %type, %t19 : i64
    cf.cond_br %isrt, ^rt, ^challenge
  ^rt:
    %seq = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %rf = func.call @failed(%posp) : (!llvm.ptr) -> i1
    cf.cond_br %rf, ^enc, ^rtdo
  ^rtdo:
    %e = func.call @qc_retire_cid(%c, %seq) : (!llvm.ptr, i64) -> i64
    %ebad = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %ebad, ^viol, ^elicit
  ^challenge:
    %isch = arith.cmpi eq, %type, %t1a : i64
    %isre = arith.cmpi eq, %type, %t1b : i64
    %path = arith.ori %isch, %isre : i1
    cf.cond_br %path, ^pc, ^hsdone
  ^pc:
    %data = func.call @getb(%p, %n, %posp, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> !llvm.ptr
    %pf = func.call @failed(%posp) : (!llvm.ptr) -> i1
    cf.cond_br %pf, ^enc, ^pcdo
  ^pcdo:
    scf.if %isch {
      func.call @qc_path_challenge(%c, %data) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      func.call @qc_path_response(%c, %data) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    cf.br ^elicit
  ^hsdone:
    %ishd = arith.cmpi eq, %type, %t1e : i64
    cf.cond_br %ishd, ^hd, ^enc
  ^hd:
    cf.cond_br %issrv, ^viol, ^confirm
  ^confirm:
    func.call @qc_confirm(%c) : (!llvm.ptr) -> ()
    cf.br ^elicit
  }

  // DATAGRAM (RFC 9221 §4): 0x30 runs to the end of the packet, 0x31
  // carries a length.  Without our max_datagram_frame_size, or when the
  // whole frame (type, length, data) exceeds it, PROTOCOL_VIOLATION (§3);
  // the payload goes to the connection's receive queue.  Ack-eliciting.
  func.func private @f_datagram(%c: !llvm.ptr, %p: !llvm.ptr, %n: i64, %posp: !llvm.ptr, %type: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c49 = arith.constant 49 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %local = layout.load %c, @quic_conn::@dgram_local : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %none = arith.cmpi eq, %local, %c0 : i64
    cf.cond_br %none, ^viol, ^read
  ^read:
    // The type varint precedes *posp: one byte for 0x30/0x31, the shortest
    // encoding `frames` insists on.
    %pos0 = llvm.load %posp : !llvm.ptr -> i64
    %start = arith.subi %pos0, %c1 : i64
    %haslen = arith.cmpi eq, %type, %c49 : i64
    %len = scf.if %haslen -> (i64) {
      %l = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %l : i64
    } else {
      %rest = arith.subi %n, %pos0 : i64
      scf.yield %rest : i64
    }
    %data = func.call @getb(%p, %n, %posp, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> !llvm.ptr
    %bad = func.call @failed(%posp) : (!llvm.ptr) -> i1
    cf.cond_br %bad, ^enc, ^size
  ^enc:
    return %m2 : i64
  ^size:
    %end = llvm.load %posp : !llvm.ptr -> i64
    %fsize = arith.subi %end, %start : i64
    %big = arith.cmpi sgt, %fsize, %local : i64
    cf.cond_br %big, ^viol, ^queue
  ^queue:
    func.call @qc_dgram_rx(%c, %data, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return %c1 : i64
  ^viol:
    func.call @qc_fail(%c, %c10, %type) : (!llvm.ptr, i64, i64) -> ()
    return %m1 : i64
  }

  // One frame at *posp of type `type`; see the handler return values.
  func.func private @frame(%c: !llvm.ptr, %s: i64, %p: !llvm.ptr, %n: i64, %posp: !llvm.ptr, %type: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c17 = arith.constant 17 : i64
    %c21 = arith.constant 21 : i64
    %c24 = arith.constant 24 : i64
    %c28 = arith.constant 28 : i64
    %c29 = arith.constant 29 : i64
    %ispad = arith.cmpi eq, %type, %c0 : i64
    cf.cond_br %ispad, ^pad, ^perm
  ^pad:
    %pos0 = llvm.load %posp : !llvm.ptr -> i64
    %end = scf.while (%q = %pos0) : (i64) -> i64 {
      %in = arith.cmpi slt, %q, %n : i64
      %z = scf.if %in -> (i1) {
        %b = func.call @ld8(%p, %q) : (!llvm.ptr, i64) -> i64
        %zz = arith.cmpi eq, %b, %c0 : i64
        scf.yield %zz : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%z) %q : i64
    } do {
    ^bb0(%q: i64):
      %q1 = arith.addi %q, %c1 : i64
      scf.yield %q1 : i64
    }
    llvm.store %end, %posp : i64, !llvm.ptr
    return %c0 : i64
  ^perm:
    // Initial/Handshake: PING, ACK, CRYPTO, CONNECTION_CLOSE 0x1c only.
    %app = arith.cmpi eq, %s, %c2 : i64
    %k1 = arith.cmpi eq, %type, %c1 : i64
    %k2 = arith.cmpi eq, %type, %c2 : i64
    %k3 = arith.cmpi eq, %type, %c3 : i64
    %k6 = arith.cmpi eq, %type, %c6 : i64
    %k28 = arith.cmpi eq, %type, %c28 : i64
    %a1 = arith.ori %k1, %k2 : i1
    %a2 = arith.ori %a1, %k3 : i1
    %a3 = arith.ori %a2, %k6 : i1
    %a4 = arith.ori %a3, %k28 : i1
    %allowed0 = arith.ori %app, %a4 : i1
    // 0-RTT: no ACK, CRYPTO, NEW_TOKEN, HANDSHAKE_DONE, PATH_RESPONSE or
    // RETIRE_CONNECTION_ID (§12.4, Table 3).
    %zv = layout.load %c, @quic_conn::@rx_zrtt : !llvm.ptr -> i64
    %isz = arith.cmpi ne, %zv, %c0 : i64
    %c7z = arith.constant 7 : i64
    %c25z = arith.constant 25 : i64
    %c27z = arith.constant 27 : i64
    %c30z = arith.constant 30 : i64
    %k7 = arith.cmpi eq, %type, %c7z : i64
    %k25 = arith.cmpi eq, %type, %c25z : i64
    %k27 = arith.cmpi eq, %type, %c27z : i64
    %k30 = arith.cmpi eq, %type, %c30z : i64
    %z1 = arith.ori %k2, %k3 : i1
    %z2 = arith.ori %z1, %k6 : i1
    %z3 = arith.ori %z2, %k7 : i1
    %z4 = arith.ori %z3, %k25 : i1
    %z5 = arith.ori %z4, %k27 : i1
    %z6 = arith.ori %z5, %k30 : i1
    %zbad = arith.andi %isz, %z6 : i1
    %tz = arith.constant true
    %zok = arith.xori %zbad, %tz : i1
    %allowed = arith.andi %allowed0, %zok : i1
    cf.cond_br %allowed, ^dispatch, ^viol
  ^viol:
    %c10 = arith.constant 10 : i64
    %m1 = arith.constant -1 : i64
    func.call @qc_fail(%c, %c10, %type) : (!llvm.ptr, i64, i64) -> ()
    return %m1 : i64
  ^dispatch:
    %isack = arith.ori %k2, %k3 : i1
    cf.cond_br %isack, ^ack, ^d1
  ^ack:
    %r1 = func.call @f_ack(%c, %s, %p, %n, %posp, %type) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r1 : i64
  ^d1:
    cf.cond_br %k6, ^crypto, ^d2
  ^crypto:
    %r2 = func.call @f_crypto(%c, %s, %p, %n, %posp, %type) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r2 : i64
  ^d2:
    %ge8 = arith.cmpi sge, %type, %c8 : i64
    %le15 = arith.cmpi sle, %type, %c15 : i64
    %isstream = arith.andi %ge8, %le15 : i1
    cf.cond_br %isstream, ^stream, ^d3
  ^stream:
    %r3 = func.call @f_stream(%c, %s, %p, %n, %posp, %type) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r3 : i64
  ^d3:
    %k4 = arith.cmpi eq, %type, %c4 : i64
    cf.cond_br %k4, ^reset, ^d4
  ^reset:
    %r4 = func.call @f_reset(%c, %s, %p, %n, %posp, %type) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r4 : i64
  ^d4:
    %k5 = arith.cmpi eq, %type, %c5 : i64
    %k17 = arith.cmpi eq, %type, %c17 : i64
    %k21 = arith.cmpi eq, %type, %c21 : i64
    %b1 = arith.ori %k5, %k17 : i1
    %sctl = arith.ori %b1, %k21 : i1
    cf.cond_br %sctl, ^sc, ^d5
  ^sc:
    %r5 = func.call @f_stream_ctl(%c, %s, %p, %n, %posp, %type) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r5 : i64
  ^d5:
    %k24 = arith.cmpi eq, %type, %c24 : i64
    cf.cond_br %k24, ^ncid, ^d6
  ^ncid:
    %r6 = func.call @f_new_cid(%c, %s, %p, %n, %posp, %type) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r6 : i64
  ^d6:
    %k29 = arith.cmpi eq, %type, %c29 : i64
    %isclose = arith.ori %k28, %k29 : i1
    cf.cond_br %isclose, ^close, ^d7
  ^close:
    %r7 = func.call @f_close(%c, %s, %p, %n, %posp, %type) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r7 : i64
  ^d7:
    %c48 = arith.constant 48 : i64
    %c49 = arith.constant 49 : i64
    %k48 = arith.cmpi eq, %type, %c48 : i64
    %k49 = arith.cmpi eq, %type, %c49 : i64
    %isdg = arith.ori %k48, %k49 : i1
    cf.cond_br %isdg, ^dgram, ^misc
  ^dgram:
    %r9 = func.call @f_datagram(%c, %p, %n, %posp, %type) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r9 : i64
  ^misc:
    %r8 = func.call @f_misc(%c, %s, %p, %n, %posp, %type) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r8 : i64
  }

  // All frames of a payload: -1 when the connection failed, else bit 0
  // ack-eliciting, bit 1 CRYPTO data, bit 2 a non-probing frame (§9.1).  An empty payload is a
  // PROTOCOL_VIOLATION (§12.4).
  func.func private @frames(%c: !llvm.ptr, %s: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %empty = arith.cmpi eq, %n, %c0 : i64
    cf.cond_br %empty, ^viol, ^go
  ^viol:
    func.call @qc_fail(%c, %c10, %c0) : (!llvm.ptr, i64, i64) -> ()
    return %m1 : i64
  ^go:
    %posp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %posp : i64, !llvm.ptr
    %r:2 = scf.while (%flags = %c0, %ok = %c1) : (i64, i64) -> (i64, i64) {
      %pos = llvm.load %posp : !llvm.ptr -> i64
      %more = arith.cmpi slt, %pos, %n : i64
      %good = arith.cmpi ne, %ok, %c0 : i64
      %live0 = func.call @qc_closing(%c) : (!llvm.ptr) -> i1
      %t = arith.constant true
      %live = arith.xori %live0, %t : i1
      %g1 = arith.andi %more, %good : i1
      %go = arith.andi %g1, %live : i1
      scf.condition(%go) %flags, %ok : i64, i64
    } do {
    ^bb0(%flags: i64, %ok: i64):
      %tpos = llvm.load %posp : !llvm.ptr -> i64
      %type = func.call @getv(%p, %n, %posp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %tf = func.call @failed(%posp) : (!llvm.ptr) -> i1
      %res = scf.if %tf -> (i64) {
        scf.yield %m2 : i64
      } else {
        // The frame type must use its shortest encoding (§12.4; every
        // type we know takes one byte): a longer one is a
        // PROTOCOL_VIOLATION.
        %tend = llvm.load %posp : !llvm.ptr -> i64
        %tlen = arith.subi %tend, %tpos : i64
        %tmin = func.call @quic_varint_len(%type) : (i64) -> i64
        %padded = arith.cmpi ne, %tlen, %tmin : i64
        %v = scf.if %padded -> (i64) {
          func.call @qc_fail(%c, %c10, %type) : (!llvm.ptr, i64, i64) -> ()
          scf.yield %m1 : i64
        } else {
          %v0 = func.call @frame(%c, %s, %p, %n, %posp, %type) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
          scf.yield %v0 : i64
        }
        scf.yield %v : i64
      }
      %isenc = arith.cmpi eq, %res, %m2 : i64
      scf.if %isenc {
        func.call @qc_fail(%c, %c7, %type) : (!llvm.ptr, i64, i64) -> ()
      }
      %bad = arith.cmpi slt, %res, %c0 : i64
      // Probing frames (§9.1): PADDING, NEW_CONNECTION_ID, PATH_CHALLENGE,
      // PATH_RESPONSE; anything else makes the packet non-probing (bit 2).
      %c24p = arith.constant 24 : i64
      %c26p = arith.constant 26 : i64
      %c27p = arith.constant 27 : i64
      %p0 = arith.cmpi eq, %type, %c0 : i64
      %p1 = arith.cmpi eq, %type, %c24p : i64
      %p2 = arith.cmpi eq, %type, %c26p : i64
      %p3 = arith.cmpi eq, %type, %c27p : i64
      %pa = arith.ori %p0, %p1 : i1
      %pb = arith.ori %p2, %p3 : i1
      %probing = arith.ori %pa, %pb : i1
      %c4p = arith.constant 4 : i64
      %npb = arith.select %probing, %c0, %c4p : i64
      %res2 = arith.ori %res, %npb : i64
      %nf0 = arith.ori %flags, %res2 : i64
      %nf = arith.select %bad, %flags, %nf0 : i64
      %nok = arith.select %bad, %c0, %ok : i64
      scf.yield %nf, %nok : i64, i64
    }
    %failed = arith.cmpi eq, %r#1, %c0 : i64
    %closing = func.call @qc_closing(%c) : (!llvm.ptr) -> i1
    %stop = arith.ori %failed, %closing : i1
    %out = arith.select %stop, %m1, %r#0 : i64
    // A CONNECTION_CLOSE leaves the connection draining with frames
    // processed: still a valid packet.
    %c4 = arith.constant 4 : i64
    %st = layout.load %c, @quic_conn::@state : !llvm.ptr -> i64
    %draining = arith.cmpi eq, %st, %c4 : i64
    %ok2 = arith.cmpi ne, %r#1, %c0 : i64
    %drained = arith.andi %draining, %ok2 : i1
    %res2 = arith.select %drained, %r#0, %out : i64
    return %res2 : i64
  }

  //===-- packets ----------------------------------------------------------===//

  // Rotates the 1-RTT read keys after a packet opened with the next keys
  // (RFC 9001 §6.3) and answers with our own update when needed.
  func.func private @key_rotate(%c: !llvm.ptr, %pn: i64, %now: i64) {
    %c0k = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %ksz = layout.size @quic_keys
    %sp = func.call @space(%c, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %cur = layout.load %sp, @quic_pn_space::@rkeys : !llvm.ptr -> !llvm.ptr
    %next = layout.load %c, @quic_conn::@next_rkeys : !llvm.ptr -> !llvm.ptr
    %prev = layout.load %c, @quic_conn::@prev_rkeys : !llvm.ptr -> !llvm.ptr
    func.call @drop_keys(%prev) : (!llvm.ptr) -> ()
    layout.store %cur, %c, @quic_conn::@prev_rkeys : !llvm.ptr, !llvm.ptr
    layout.store %next, %sp, @quic_pn_space::@rkeys : !llvm.ptr, !llvm.ptr
    %nk = llvm.call @alloc_zeroed(%ksz) : (i64) -> !llvm.ptr
    %nn_z = llvm.mlir.zero : !llvm.ptr
    %nn = llvm.icmp "eq" %nk, %nn_z : !llvm.ptr
    scf.if %nn {
      %c1i = arith.constant 1 : i64
      %c0i = arith.constant 0 : i64
      func.call @qc_fail(%c, %c1i, %c0i) : (!llvm.ptr, i64, i64) -> ()
    } else {
      %r = func.call @quic_keys_next(%nk, %next) : (!llvm.ptr, !llvm.ptr) -> i64
      %rbad = arith.cmpi ne, %r, %c0k : i64
      scf.if %rbad {
        %c1i = arith.constant 1 : i64
        func.call @qc_fail(%c, %c1i, %c0k) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    layout.store %nk, %c, @quic_conn::@next_rkeys : !llvm.ptr, !llvm.ptr
    %rp = layout.load %c, @quic_conn::@rphase : !llvm.ptr -> i64
    %nrp = arith.xori %rp, %c1 : i64
    layout.store %nrp, %c, @quic_conn::@rphase : i64, !llvm.ptr
    layout.store %pn, %c, @quic_conn::@rphase_first_pn : i64, !llvm.ptr
    %pto = func.call @qr_pto_ns(%c) : (!llvm.ptr) -> i64
    %p3 = arith.muli %pto, %c3 : i64
    %exp = arith.addi %now, %p3 : i64
    layout.store %exp, %c, @quic_conn::@prev_expiry : i64, !llvm.ptr
    %ly3 = layout.load %c, @quic_conn::@key_updates : !llvm.ptr -> i64
    %ly4 = arith.addi %ly3, %c1 : i64
    layout.store %ly4, %c, @quic_conn::@key_updates : i64, !llvm.ptr
    %wp = layout.load %c, @quic_conn::@wphase : !llvm.ptr -> i64
    %behind = arith.cmpi ne, %wp, %nrp : i64
    %tr = arith.constant true
    %have_next = arith.xori %nn, %tr : i1
    %go = arith.andi %behind, %have_next : i1
    scf.if %go {
      %wk = layout.load %sp, @quic_pn_space::@wkeys : !llvm.ptr -> !llvm.ptr
      %nw = llvm.call @alloc_zeroed(%ksz) : (i64) -> !llvm.ptr
      %wn_z = llvm.mlir.zero : !llvm.ptr
      %wn = llvm.icmp "eq" %nw, %wn_z : !llvm.ptr
      scf.if %wn {
        %c1i = arith.constant 1 : i64
        %c0i = arith.constant 0 : i64
        func.call @qc_fail(%c, %c1i, %c0i) : (!llvm.ptr, i64, i64) -> ()
      } else {
        %r2 = func.call @quic_keys_next(%nw, %wk) : (!llvm.ptr, !llvm.ptr) -> i64
        %r2bad = arith.cmpi ne, %r2, %c0k : i64
        scf.if %r2bad {
          func.call @drop_keys(%nw) : (!llvm.ptr) -> ()
          %c1i = arith.constant 1 : i64
          func.call @qc_fail(%c, %c1i, %c0k) : (!llvm.ptr, i64, i64) -> ()
        } else {
          func.call @drop_keys(%wk) : (!llvm.ptr) -> ()
          layout.store %nw, %sp, @quic_pn_space::@wkeys : !llvm.ptr, !llvm.ptr
          layout.store %nrp, %c, @quic_conn::@wphase : i64, !llvm.ptr
          %npn = layout.load %sp, @quic_pn_space::@next_pn : !llvm.ptr -> i64
          layout.store %npn, %c, @quic_conn::@wphase_first_pn : i64, !llvm.ptr
        }
      }
    }
    return
  }

  // Client: a Retry (§17.2.5.2) moves the handshake to the Retry's
  // connection ID with new Initial keys and the token; only one, only
  // before any other server packet, only with a valid integrity tag
  // (RFC 9001 §5.8) and a non-empty token.  0 accepted | -1 dropped.
  func.func private @handle_retry(%c: !llvm.ptr, %pkt: !llvm.ptr, %len: i64, %hdr: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m1 = arith.constant -1 : i64
    %t = arith.constant true
    %f = arith.constant false
    %srv = layout.load %c, @quic_conn::@is_server : !llvm.ptr -> i64
    %retried = layout.load %c, @quic_conn::@retry : !llvm.ptr -> i64
    %seen = layout.load %c, @quic_conn::@server_seen : !llvm.ptr -> i64
    %tl = layout.load %hdr, @quic_hdr::@token_len : !llvm.ptr -> i64
    %a = arith.cmpi ne, %srv, %c0 : i64
    %b = arith.cmpi ne, %retried, %c0 : i64
    %d = arith.cmpi ne, %seen, %c0 : i64
    %e = arith.cmpi eq, %tl, %c0 : i64
    %x1 = arith.ori %a, %b : i1
    %x2 = arith.ori %d, %e : i1
    %no = arith.ori %x1, %x2 : i1
    cf.cond_br %no, ^drop, ^verify
  ^drop:
    return %m1 : i64
  ^verify:
    %odl = layout.load %c, @quic_conn::@odcid_len : !llvm.ptr -> i64
    %od = layout.addr %c, @quic_conn::@odcid : !llvm.ptr
    %ok = func.call @quic_retry_verify(%pkt, %len, %od, %odl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    cf.cond_br %ok, ^accept, ^drop
  ^accept:
    %scid = layout.load %hdr, @quic_hdr::@scid : !llvm.ptr -> !llvm.ptr
    %sl = layout.load %hdr, @quic_hdr::@scid_len : !llvm.ptr -> i64
    %tok = layout.load %hdr, @quic_hdr::@token : !llvm.ptr -> !llvm.ptr
    %r = func.call @qc_set_token(%c, %tok, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %rbad = arith.cmpi ne, %r, %c0 : i64
    cf.cond_br %rbad, ^drop, ^adopt
  ^adopt:
    layout.store %c1, %c, @quic_conn::@retry : i64, !llvm.ptr
    %rs = layout.addr %c, @quic_conn::@retry_scid : !llvm.ptr
    %m = llvm.call @memcpy(%rs, %scid, %sl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %sl, %c, @quic_conn::@retry_scid_len : i64, !llvm.ptr
    // Our packets now go to the Retry's Source Connection ID; the server's
    // Initial still names its initial_source_connection_id (§7.2).
    %slot0 = layout.addr %c, @quic_conn::@peer_cids : !llvm.ptr
    layout.store %sl, %slot0, @quic_peer_cid::@len : i64, !llvm.ptr
    %sid = layout.addr %slot0, @quic_peer_cid::@id : !llvm.ptr
    %m2 = llvm.call @memcpy(%sid, %scid, %sl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // Initial keys from the new Destination Connection ID (RFC 9001 §5.2).
    %sp0 = func.call @space(%c, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %rk = layout.load %sp0, @quic_pn_space::@rkeys : !llvm.ptr -> !llvm.ptr
    %wk = layout.load %sp0, @quic_pn_space::@wkeys : !llvm.ptr -> !llvm.ptr
    %ik = func.call @quic_initial_keys(%scid, %sl, %wk, %rk) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %ikbad = arith.cmpi ne, %ik, %c0 : i64
    cf.cond_br %ikbad, ^nokeys, ^resend
  ^nokeys:
    // Without Initial keys nothing can be sent: the attempt ends here.
    func.call @qc_abort(%c) : (!llvm.ptr) -> ()
    return %m1 : i64
  ^resend:
    // The Initial (and 0-RTT) packets sent so far are resent, without
    // counting as lost for congestion control (RFC 9002 §6.3).
    func.call @qr_requeue(%c, %c0, %f) : (!llvm.ptr, i64, i1) -> ()
    func.call @qr_requeue(%c, %c2, %t) : (!llvm.ptr, i64, i1) -> ()
    return %c0 : i64
  }

  // ECN codepoint of the packet's datagram counted per space (§13.4.1);
  // a CE mark asks for an immediate ACK.
  func.func private @count_ecn(%c: !llvm.ptr, %s: i64, %rxi: !llvm.ptr, %sp: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %ecn = layout.load %rxi, @quic_rxi::@ecn : !llvm.ptr -> i64
    %marked = arith.cmpi ne, %ecn, %c0 : i64
    scf.if %marked {
      %er = layout.addr %c, @quic_conn::@ecn_rcvd[%s] : !llvm.ptr
      %is0 = arith.cmpi eq, %ecn, %c2 : i64
      %is1 = arith.cmpi eq, %ecn, %c1 : i64
      %p0 = layout.addr %er, @quic_ecn_cnt::@ect0 : !llvm.ptr
      %p1 = layout.addr %er, @quic_ecn_cnt::@ect1 : !llvm.ptr
      %pce = layout.addr %er, @quic_ecn_cnt::@ce : !llvm.ptr
      %q1 = arith.select %is1, %p1, %pce : !llvm.ptr
      %q = arith.select %is0, %p0, %q1 : !llvm.ptr
      %n0 = llvm.load %q : !llvm.ptr -> i64
      %n1 = arith.addi %n0, %c1 : i64
      llvm.store %n1, %q : i64, !llvm.ptr
      %ce = arith.cmpi eq, %ecn, %c3 : i64
      %owed = layout.load %sp, @quic_pn_space::@unacked_eliciting : !llvm.ptr -> i64
      %ow = arith.cmpi sgt, %owed, %c0 : i64
      %imm = arith.andi %ce, %ow : i1
      scf.if %imm {
        layout.store %now, %sp, @quic_pn_space::@ack_deadline : i64, !llvm.ptr
      }
    }
    return
  }

  // Phase 1 of a packet (serial, in batch order): kind, space and keys,
  // header protection removed and the packet number decoded against the
  // largest number received when the batch started (RFC 9000 A.3; the
  // sender's A.2 encoding covers twice its unacknowledged range, which
  // ends at or below that largest), the read keys chosen by key phase, the
  // AEAD job prepared.  Returns 1 (open it) or the packet's final result
  // (0 a Retry handled, -1 dropped, -2 undecryptable).
  func.func private @rx_prep(%c: !llvm.ptr, %pkt: !llvm.ptr, %len: i64, %hdr: !llvm.ptr, %now: i64, %rec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %t = arith.constant true
    %f = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    layout.store %now, %c, @quic_conn::@now : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@rx_zrtt : i64, !llvm.ptr
    %long = layout.load %hdr, @quic_hdr::@long : !llvm.ptr -> i64
    %type = layout.load %hdr, @quic_hdr::@type : !llvm.ptr -> i64
    %islong = arith.cmpi ne, %long, %c0 : i64
    %isretry0 = arith.cmpi eq, %type, %c3 : i64
    %isretry = arith.andi %islong, %isretry0 : i1
    cf.cond_br %isretry, ^retry, ^kinds
  ^retry:
    %rr = func.call @handle_retry(%c, %pkt, %len, %hdr) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    return %rr : i64
  ^kinds:
    %isinit = arith.cmpi eq, %type, %c0 : i64
    %ishs = arith.cmpi eq, %type, %c2 : i64
    %iszt = arith.cmpi eq, %type, %c1 : i64
    %iszrtt = arith.andi %islong, %iszt : i1
    // 0-RTT packets are read only by a server holding the 0-RTT key.
    %zk = layout.load %c, @quic_conn::@zrtt_keys : !llvm.ptr -> !llvm.ptr
    %zkn_z = llvm.mlir.zero : !llvm.ptr
    %zkn = llvm.icmp "eq" %zk, %zkn_z : !llvm.ptr
    %srv0 = layout.load %c, @quic_conn::@is_server : !llvm.ptr -> i64
    %cli0 = arith.cmpi eq, %srv0, %c0 : i64
    %zno = arith.ori %zkn, %cli0 : i1
    %zdrop = arith.andi %iszrtt, %zno : i1
    %s1 = arith.select %ishs, %c1, %m1 : i64
    %s1z = arith.select %iszt, %c2, %s1 : i64
    %s0 = arith.select %isinit, %c0, %s1z : i64
    %s = arith.select %islong, %s0, %c2 : i64
    %nospace0 = arith.cmpi slt, %s, %c0 : i64
    %nospace = arith.ori %nospace0, %zdrop : i1
    %st = layout.load %c, @quic_conn::@state : !llvm.ptr -> i64
    %closing = arith.cmpi sge, %st, %c3 : i64
    %skip = arith.ori %nospace, %closing : i1
    cf.cond_br %skip, ^drop_closing, ^keys
  ^drop_closing:
    // A closing endpoint repeats its CONNECTION_CLOSE in answer (§10.2.1).
    %isclosing = arith.cmpi eq, %st, %c3 : i64
    scf.if %isclosing {
      layout.store %c1, %c, @quic_conn::@close_pending : i64, !llvm.ptr
    }
    return %m1 : i64
  ^drop:
    %ly6 = layout.load %c, @quic_conn::@undecryptable : !llvm.ptr -> i64
    %ly7 = arith.addi %ly6, %c1 : i64
    layout.store %ly7, %c, @quic_conn::@undecryptable : i64, !llvm.ptr
    return %m2 : i64
  ^keys:
    %sp = func.call @space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %rk0 = layout.load %sp, @quic_pn_space::@rkeys : !llvm.ptr -> !llvm.ptr
    %rk = llvm.select %iszrtt, %zk, %rk0 : i1, !llvm.ptr
    %nok_z = llvm.mlir.zero : !llvm.ptr
    %nok = llvm.icmp "eq" %rk, %nok_z : !llvm.ptr
    cf.cond_br %nok, ^drop, ^hp
  ^hp:
    %pnoff = layout.load %hdr, @quic_hdr::@pn_off : !llvm.ptr -> i64
    %largest = layout.load %sp, @quic_pn_space::@largest_rcvd : !llvm.ptr -> i64
    %pnp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hl = func.call @quic_hp_remove(%rk, %pkt, %len, %pnoff, %largest, %pnp) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %hbad = arith.cmpi slt, %hl, %c0 : i64
    cf.cond_br %hbad, ^drop, ^choose
  ^choose:
    %pn = llvm.load %pnp : !llvm.ptr -> i64
    %first = func.call @ld8(%pkt, %c0) : (!llvm.ptr, i64) -> i64
    %kp0 = arith.shrui %first, %c2 : i64
    %kp = arith.andi %kp0, %c1 : i64
    %rp = layout.load %c, @quic_conn::@rphase : !llvm.ptr -> i64
    %prev = layout.load %c, @quic_conn::@prev_rkeys : !llvm.ptr -> !llvm.ptr
    %next = layout.load %c, @quic_conn::@next_rkeys : !llvm.ptr -> !llvm.ptr
    %firstcur = layout.load %c, @quic_conn::@rphase_first_pn : !llvm.ptr -> i64
    %samephase = arith.cmpi eq, %kp, %rp : i64
    %cur = arith.ori %islong, %samephase : i1
    %hasprev0_z = llvm.mlir.zero : !llvm.ptr
    %hasprev0 = llvm.icmp "eq" %prev, %hasprev0_z : !llvm.ptr
    %hasprev = arith.xori %hasprev0, %t : i1
    %older = arith.cmpi slt, %pn, %firstcur : i64
    %useprev = arith.andi %hasprev, %older : i1
    // which: 0 current, 1 previous, 2 next
    %w1 = arith.select %useprev, %c1, %c2 : i64
    %which = arith.select %cur, %c0, %w1 : i64
    %kprev = llvm.select %useprev, %prev, %next : i1, !llvm.ptr
    %k = llvm.select %cur, %rk, %kprev : i1, !llvm.ptr
    %kn_z = llvm.mlir.zero : !llvm.ptr
    %kn = llvm.icmp "eq" %k, %kn_z : !llvm.ptr
    cf.cond_br %kn, ^drop, ^job
  ^job:
    %job = layout.addr %rec, @quic_rxp::@job : !llvm.ptr
    %jr = func.call @quic_open_job(%k, %pkt, %hl, %len, %pn, %job) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %jbad = arith.cmpi slt, %jr, %c0 : i64
    cf.cond_br %jbad, ^drop, ^queued
  ^queued:
    layout.store %k, %rec, @quic_rxp::@keys : !llvm.ptr, !llvm.ptr
    layout.store %pn, %rec, @quic_rxp::@pn : i64, !llvm.ptr
    layout.store %hl, %rec, @quic_rxp::@hl : i64, !llvm.ptr
    return %c1 : i64
  }

  // Phase 2 of an opened packet (serial, in batch order), with the state
  // the packets before it left: a connection that started closing, or a
  // space whose keys were dropped meanwhile, drops it as phase 1 would
  // have; a packet opened with the next read keys rotates them unless an
  // earlier packet of the batch already did (its keys are then current).
  // Then reserved bits, duplicates, path checks and the frames.
  func.func private @rx_finish(%c: !llvm.ptr, %pkt: !llvm.ptr, %len: i64, %hdr: !llvm.ptr, %now: i64, %rxi: !llvm.ptr, %rec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %t = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    layout.store %now, %c, @quic_conn::@now : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@rx_zrtt : i64, !llvm.ptr
    %long = layout.load %hdr, @quic_hdr::@long : !llvm.ptr -> i64
    %type = layout.load %hdr, @quic_hdr::@type : !llvm.ptr -> i64
    %islong = arith.cmpi ne, %long, %c0 : i64
    %isinit = arith.cmpi eq, %type, %c0 : i64
    %ishs = arith.cmpi eq, %type, %c2 : i64
    %iszt = arith.cmpi eq, %type, %c1 : i64
    %iszrtt = arith.andi %islong, %iszt : i1
    %s1 = arith.select %ishs, %c1, %m1 : i64
    %s1z = arith.select %iszt, %c2, %s1 : i64
    %s0 = arith.select %isinit, %c0, %s1z : i64
    %s = arith.select %islong, %s0, %c2 : i64
    %sp = func.call @space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %k = layout.load %rec, @quic_rxp::@keys : !llvm.ptr -> !llvm.ptr
    %pn = layout.load %rec, @quic_rxp::@pn : !llvm.ptr -> i64
    %hl = layout.load %rec, @quic_rxp::@hl : !llvm.ptr -> i64
    %clen = arith.subi %len, %hl : i64
    %plen = arith.subi %clen, %c16 : i64
    %first = func.call @ld8(%pkt, %c0) : (!llvm.ptr, i64) -> i64
    %largest = layout.load %sp, @quic_pn_space::@largest_rcvd : !llvm.ptr -> i64
    %firstcur = layout.load %c, @quic_conn::@rphase_first_pn : !llvm.ptr -> i64
    %st = layout.load %c, @quic_conn::@state : !llvm.ptr -> i64
    %closing = arith.cmpi sge, %st, %c3 : i64
    %rk0 = layout.load %sp, @quic_pn_space::@rkeys : !llvm.ptr -> !llvm.ptr
    %zk = layout.load %c, @quic_conn::@zrtt_keys : !llvm.ptr -> !llvm.ptr
    %rk = llvm.select %iszrtt, %zk, %rk0 : i1, !llvm.ptr
    %gone = llvm.icmp "eq" %rk, %null : !llvm.ptr
    cf.cond_br %closing, ^drop_closing, ^keysleft
  ^drop_closing:
    %isclosing = arith.cmpi eq, %st, %c3 : i64
    scf.if %isclosing {
      layout.store %c1, %c, @quic_conn::@close_pending : i64, !llvm.ptr
    }
    return %m1 : i64
  ^keysleft:
    cf.cond_br %gone, ^dupdrop, ^reserved
  ^reserved:
    %c12 = arith.constant 12 : i64
    %c24 = arith.constant 24 : i64
    %rmask = arith.select %islong, %c12, %c24 : i64
    %rbits = arith.andi %first, %rmask : i64
    %rbad = arith.cmpi ne, %rbits, %c0 : i64
    cf.cond_br %rbad, ^viol, ^phase
  ^viol:
    func.call @qc_fail(%c, %c10, %c0) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  ^phase:
    %next = layout.load %c, @quic_conn::@next_rkeys : !llvm.ptr -> !llvm.ptr
    %isnext = llvm.icmp "eq" %k, %next : !llvm.ptr
    scf.if %isnext {
      func.call @key_rotate(%c, %pn, %now) : (!llvm.ptr, i64, i64) -> ()
    }
    %app = arith.cmpi eq, %s, %c2 : i64
    %short = arith.xori %islong, %t : i1
    %unset = arith.cmpi slt, %firstcur, %c0 : i64
    %setfirst0 = arith.andi %app, %unset : i1
    %setfirst = arith.andi %setfirst0, %short : i1
    scf.if %setfirst {
      layout.store %pn, %c, @quic_conn::@rphase_first_pn : i64, !llvm.ptr
    }
    %dup = func.call @quic_pn_seen(%sp, %pn) : (!llvm.ptr, i64) -> i1
    cf.cond_br %dup, ^dupdrop, ^path
  ^dupdrop:
    return %m1 : i64
  ^path:
    // Path checks (§9): handshake and 0-RTT packets only on the current
    // path; a client takes 1-RTT packets from the path it probes too; a
    // server takes another path only once the handshake is confirmed.
    %srv = layout.load %c, @quic_conn::@is_server : !llvm.ptr -> i64
    %issrv = arith.cmpi ne, %srv, %c0 : i64
    %cls = func.call @qc_rx_path(%c) : (!llvm.ptr) -> i64
    %oncur = arith.cmpi eq, %cls, %c0 : i64
    %onnew = arith.cmpi eq, %cls, %c2 : i64
    %conf = layout.load %c, @quic_conn::@confirmed : !llvm.ptr -> i64
    %unconf = arith.cmpi eq, %conf, %c0 : i64
    %iscli = arith.xori %issrv, %t : i1
    %off = arith.xori %oncur, %t : i1
    %b1 = arith.andi %off, %islong : i1
    %b2 = arith.andi %iscli, %onnew : i1
    %b3a = arith.andi %issrv, %off : i1
    %b3 = arith.andi %b3a, %unconf : i1
    %b12 = arith.ori %b1, %b2 : i1
    %pbad = arith.ori %b12, %b3 : i1
    cf.cond_br %pbad, ^dupdrop, ^accept
  ^accept:
    %hsrv = arith.andi %issrv, %ishs : i1
    %hsrv2 = arith.andi %hsrv, %islong : i1
    scf.if %hsrv2 {
      layout.store %c1, %c, @quic_conn::@validated : i64, !llvm.ptr
      func.call @qr_discard_space(%c, %c0) : (!llvm.ptr, i64) -> ()
    }
    %seen = layout.load %c, @quic_conn::@server_seen : !llvm.ptr -> i64
    %notseen = arith.cmpi eq, %seen, %c0 : i64
    %iniths = arith.ori %isinit, %ishs : i1
    %cinit = arith.andi %iscli, %iniths : i1
    %cinit2 = arith.andi %cinit, %islong : i1
    %adopt = arith.andi %cinit2, %notseen : i1
    scf.if %adopt {
      %scid = layout.load %hdr, @quic_hdr::@scid : !llvm.ptr -> !llvm.ptr
      %sl = layout.load %hdr, @quic_hdr::@scid_len : !llvm.ptr -> i64
      func.call @qc_set_peer_cid0(%c, %scid, %sl) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    // Any authenticated server packet ends the chance of a Retry.
    scf.if %iscli {
      layout.store %c1, %c, @quic_conn::@server_seen : i64, !llvm.ptr
    }
    %zflag = arith.extui %iszrtt : i1 to i64
    layout.store %zflag, %c, @quic_conn::@rx_zrtt : i64, !llvm.ptr
    scf.if %iszrtt {
      %ly8 = layout.load %c, @quic_conn::@zrtt_packets : !llvm.ptr -> i64
      %ly9 = arith.addi %ly8, %c1 : i64
      layout.store %ly9, %c, @quic_conn::@zrtt_packets : i64, !llvm.ptr
      %epz = layout.load %c, @quic_conn::@ep : !llvm.ptr -> !llvm.ptr
      %k15 = arith.constant 15 : i64
      func.call @quic_ep_count(%epz, %k15) : (!llvm.ptr, i64) -> ()
    }
    %payload = llvm.getelementptr %pkt[%hl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %fl = func.call @frames(%c, %s, %payload, %plen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    layout.store %c0, %c, @quic_conn::@rx_zrtt : i64, !llvm.ptr
    %fbad = arith.cmpi slt, %fl, %c0 : i64
    cf.cond_br %fbad, ^failed, ^record
  ^failed:
    return %c0 : i64
  ^record:
    func.call @quic_pn_record(%sp, %pn) : (!llvm.ptr, i64) -> ()
    %higher = arith.cmpi sgt, %pn, %largest : i64
    scf.if %higher {
      layout.store %pn, %sp, @quic_pn_space::@largest_rcvd : i64, !llvm.ptr
      layout.store %now, %sp, @quic_pn_space::@largest_rcvd_time : i64, !llvm.ptr
    }
    // Server, 1-RTT: the 0-RTT key's lifetime, and migration (§9.3) on
    // the highest-numbered non-probing packet from another path.
    %srv1 = arith.andi %issrv, %short : i1
    scf.if %srv1 {
      func.call @qc_first_1rtt(%c, %now) : (!llvm.ptr, i64) -> ()
      %dcid = layout.load %hdr, @quic_hdr::@dcid : !llvm.ptr -> !llvm.ptr
      %dl = layout.load %hdr, @quic_hdr::@dcid_len : !llvm.ptr -> i64
      %seq = func.call @qc_cid_seq(%c, %dcid, %dl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %np0 = arith.andi %fl, %c4 : i64
      %nonprobe = arith.cmpi ne, %np0, %c0 : i64
      %mv0 = arith.andi %off, %nonprobe : i1
      %mv = arith.andi %mv0, %higher : i1
      scf.if %mv {
        func.call @qc_peer_moved(%c, %rxi, %seq, %now) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      } else {
        %hc = arith.andi %oncur, %higher : i1
        scf.if %hc {
          layout.store %seq, %c, @quic_conn::@peer_used_seq : i64, !llvm.ptr
        }
      }
    }
    %ly14 = layout.load %c, @quic_conn::@pkts_rcvd : !llvm.ptr -> i64
    %ly15 = arith.addi %ly14, %c1 : i64
    layout.store %ly15, %c, @quic_conn::@pkts_rcvd : i64, !llvm.ptr
    layout.store %now, %c, @quic_conn::@last_activity : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@eliciting_since_rx : i64, !llvm.ptr
    %elb = arith.andi %fl, %c1 : i64
    %el = arith.cmpi ne, %elb, %c0 : i64
    scf.if %el {
      %ly16 = layout.load %sp, @quic_pn_space::@unacked_eliciting : !llvm.ptr -> i64
      %ly17 = arith.addi %ly16, %c1 : i64
      layout.store %ly17, %sp, @quic_pn_space::@unacked_eliciting : i64, !llvm.ptr
      %cnt = layout.load %sp, @quic_pn_space::@unacked_eliciting : !llvm.ptr -> i64
      %two = arith.cmpi sge, %cnt, %c2 : i64
      %notapp = arith.xori %app, %t : i1
      %now_ack = arith.ori %two, %notapp : i1
      %dl = layout.load %sp, @quic_pn_space::@ack_deadline : !llvm.ptr -> i64
      %unarmed = arith.cmpi eq, %dl, %c0 : i64
      %delay = arith.constant 25000000 : i64
      %later = arith.addi %now, %delay : i64
      %d1 = arith.select %unarmed, %later, %dl : i64
      %d2 = arith.select %now_ack, %now, %d1 : i64
      layout.store %d2, %sp, @quic_pn_space::@ack_deadline : i64, !llvm.ptr
    }
    func.call @count_ecn(%c, %s, %rxi, %sp, %now) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> ()
    %cb = arith.andi %fl, %c2 : i64
    %hascrypto = arith.cmpi ne, %cb, %c0 : i64
    scf.if %hascrypto {
      func.call @qc_crypto_input(%c, %s) : (!llvm.ptr, i64) -> ()
    }
    return %c0 : i64
  }

  func.func @qc_recv_batch(%c: !llvm.ptr, %n: i64, %pkts: !llvm.ptr, %lens: !llvm.ptr, %hdrs: !llvm.ptr, %rxis: !llvm.ptr, %now: i64, %res: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rsz = layout.size @quic_rxp
    %jsz = layout.size @aead_job
    %bmax = layout.constant @QUIC_RX_BATCH
    // The per-packet records and the AEAD job array are stack arrays of
    // QUIC_RX_BATCH entries (the endpoint batches at most that many; a
    // longer batch is processed in parts): no heap allocation per batch.
    %rall = arith.muli %bmax, %rsz : i64
    %jall = arith.muli %bmax, %jsz : i64
    %recs = llvm.alloca %rall x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %jobs = llvm.alloca %jall x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %split = arith.cmpi sgt, %n, %bmax : i64
    scf.if %split {
      %rest = arith.subi %n, %bmax : i64
      func.call @qc_recv_batch(%c, %bmax, %pkts, %lens, %hdrs, %rxis, %now, %res) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
      %pk2 = llvm.getelementptr %pkts[%bmax] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %ln2 = llvm.getelementptr %lens[%bmax] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %hd2 = llvm.getelementptr %hdrs[%bmax] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %rx2 = llvm.getelementptr %rxis[%bmax] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %rs2 = llvm.getelementptr %res[%bmax] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      func.call @qc_recv_batch(%c, %rest, %pk2, %ln2, %hd2, %rx2, %now, %rs2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    } else {
      %all = arith.muli %n, %rsz : i64
      %z8 = arith.constant 0 : i8
      "llvm.intr.memset"(%recs, %z8, %all) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      // Phase 1 in order.
      scf.for %i = %c0 to %n step %c1 : i64 {
        %pp = llvm.getelementptr %pkts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %pkt = llvm.load %pp : !llvm.ptr -> !llvm.ptr
        %lp = llvm.getelementptr %lens[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %len = llvm.load %lp : !llvm.ptr -> i64
        %hp = llvm.getelementptr %hdrs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %hdr = llvm.load %hp : !llvm.ptr -> !llvm.ptr
        %ro = arith.muli %i, %rsz : i64
        %rec = llvm.getelementptr %recs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %r = func.call @rx_prep(%c, %pkt, %len, %hdr, %now, %rec) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        %rp = llvm.getelementptr %res[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %r, %rp : i64, !llvm.ptr
      }
      // The payloads: every run of consecutive packets to open under the
      // same keys is one AEAD batch.
      %e:2 = scf.while (%lo = %c0, %x = %c0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi slt, %lo, %n : i64
        scf.condition(%more) %lo, %x : i64, i64
      } do {
      ^bb0(%lo: i64, %x: i64):
        %ro = arith.muli %lo, %rsz : i64
        %rec = llvm.getelementptr %recs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %k = layout.load %rec, @quic_rxp::@keys : !llvm.ptr -> !llvm.ptr
        %rp = llvm.getelementptr %res[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %r0 = llvm.load %rp : !llvm.ptr -> i64
        %want = arith.cmpi eq, %r0, %c1 : i64
        // Gather the run [lo, hi) of packets to open under k.
        %hi:2 = scf.while (%j = %lo, %m = %c0) : (i64, i64) -> (i64, i64) {
          %in = arith.cmpi slt, %j, %n : i64
          %take = scf.if %in -> (i1) {
            %rj = llvm.getelementptr %res[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %v = llvm.load %rj : !llvm.ptr -> i64
            %roj = arith.muli %j, %rsz : i64
            %recj = llvm.getelementptr %recs[%roj] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %kj = layout.load %recj, @quic_rxp::@keys : !llvm.ptr -> !llvm.ptr
            %o = arith.cmpi eq, %v, %c1 : i64
            %same = llvm.icmp "eq" %kj, %k : !llvm.ptr
            %both = arith.andi %o, %same : i1
            %w = arith.andi %both, %want : i1
            scf.yield %w : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          scf.if %take {
            %roj = arith.muli %j, %rsz : i64
            %recj = llvm.getelementptr %recs[%roj] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %src = layout.addr %recj, @quic_rxp::@job : !llvm.ptr
            %mo = arith.muli %m, %jsz : i64
            %dst = llvm.getelementptr %jobs[%mo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            "llvm.intr.memcpy"(%dst, %src, %jsz) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
          }
          %j1 = arith.addi %j, %c1 : i64
          %m1 = arith.addi %m, %c1 : i64
          scf.condition(%take) %j1, %m1 : i64, i64
        } do {
        ^bb0(%j: i64, %m: i64):
          scf.yield %j, %m : i64, i64
        }
        // hi - 1: the first packet not taken (or lo when lo is not opened).
        %end0 = arith.subi %hi#0, %c1 : i64
        %cnt = arith.subi %end0, %lo : i64
        %some = arith.cmpi sgt, %cnt, %c0 : i64
        scf.if %some {
          %ctx = layout.load %k, @quic_keys::@aead : !llvm.ptr -> !llvm.ptr
          %b = func.call @aead_open_batch(%ctx, %jobs, %cnt, %null) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
          scf.for %q = %c0 to %cnt step %c1 : i64 {
            %qo = arith.muli %q, %jsz : i64
            %jq = llvm.getelementptr %jobs[%qo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %stq = layout.load %jq, @aead_job::@status : !llvm.ptr -> i64
            %bad = arith.cmpi ne, %stq, %c0 : i64
            scf.if %bad {
              // Undecryptable (a stateless reset candidate).
              %m2 = arith.constant -2 : i64
              %idx = arith.addi %lo, %q : i64
              %rq = llvm.getelementptr %res[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              llvm.store %m2, %rq : i64, !llvm.ptr
              %ly6 = layout.load %c, @quic_conn::@undecryptable : !llvm.ptr -> i64
              %ly7 = arith.addi %ly6, %c1 : i64
              layout.store %ly7, %c, @quic_conn::@undecryptable : i64, !llvm.ptr
              // Integrity limit (RFC 9001 §6.6, over all keys of the
              // connection): 2^36 forgeries for ChaCha20-Poly1305, 2^52
              // for AES-GCM, then AEAD_LIMIT_REACHED.
              %af0 = layout.load %c, @quic_conn::@auth_failures : !llvm.ptr -> i64
              %af1 = arith.addi %af0, %c1 : i64
              layout.store %af1, %c, @quic_conn::@auth_failures : i64, !llvm.ptr
              %su = layout.load %k, @quic_keys::@suite : !llvm.ptr -> i64
              %chacha = arith.constant 4867 : i64
              %isch = arith.cmpi eq, %su, %chacha : i64
              %lch = arith.constant 68719476736 : i64
              %lgcm = arith.constant 4503599627370496 : i64
              %lim = arith.select %isch, %lch, %lgcm : i64
              %over = arith.cmpi sge, %af1, %lim : i64
              scf.if %over {
                %e15 = arith.constant 15 : i64
                func.call @qc_fail(%c, %e15, %c0) : (!llvm.ptr, i64, i64) -> ()
              }
            }
          }
        }
        %step = arith.select %some, %end0, %lo : i64
        %nxt0 = arith.addi %lo, %c1 : i64
        %nxt = arith.maxsi %step, %nxt0 : i64
        scf.yield %nxt, %x : i64, i64
      }
      // Phase 2 in order: the frames.
      scf.for %i = %c0 to %n step %c1 : i64 {
        %rp = llvm.getelementptr %res[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %r0 = llvm.load %rp : !llvm.ptr -> i64
        %open = arith.cmpi eq, %r0, %c1 : i64
        scf.if %open {
          %pp = llvm.getelementptr %pkts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %pkt = llvm.load %pp : !llvm.ptr -> !llvm.ptr
          %lp = llvm.getelementptr %lens[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %len = llvm.load %lp : !llvm.ptr -> i64
          %hp = llvm.getelementptr %hdrs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %hdr = llvm.load %hp : !llvm.ptr -> !llvm.ptr
          %xp = llvm.getelementptr %rxis[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %rxi = llvm.load %xp : !llvm.ptr -> !llvm.ptr
          %ro = arith.muli %i, %rsz : i64
          %rec = llvm.getelementptr %recs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %r = func.call @rx_finish(%c, %pkt, %len, %hdr, %now, %rxi, %rec) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
          llvm.store %r, %rp : i64, !llvm.ptr
        }
      }
    }
    return
  }
}
