// QUIC packet assembly (RFC 9000 §12.2, §13, §14, §17, §19; RFC 9001
// §5) over the connection layout of net/quic/conn.mlir.
//
// A datagram coalesces at most one packet per space in the order Initial,
// Handshake, 1-RTT (§12.2) and is at most min(1200, the peer's
// max_udp_payload_size) bytes; a server whose client address is not yet
// validated keeps every byte it sends within three times what it received
// (§8.1, §9.3.1).  None is sent below 1200 bytes, except on a path the
// client moved to after the handshake, where the limit may allow less:
// such a datagram still carries the PATH_CHALLENGE (§8.2.1) and, room
// permitting, an ACK.  A datagram holding a client Initial, or a server's
// ack-eliciting Initial, is padded to 1200 bytes inside its last packet
// (§14.1).  The packet number length follows §17.1 from the largest
// acknowledged number.
//
// Packet contents.  Ack-eliciting frames are only added when the
// congestion window has room for a full datagram, or when a PTO probe is
// due (RFC 9002 §7), and while the sent-packet ring has a free record for
// the packet; each such packet records up to 8 frames for retransmission.
// Order: HANDSHAKE_DONE, CRYPTO (retransmissions first), then in 1-RTT
// packets PATH_RESPONSE, PATH_CHALLENGE (current path), NEW_CONNECTION_ID,
// RETIRE_CONNECTION_ID, MAX_DATA, MAX_STREAMS, NEW_TOKEN, queued DATAGRAM
// frames (RFC 9221, 1-RTT only, never recorded), and per stream
// (round robin from a cursor that moves one stream per packet; local
// streams beyond the peer's MAX_STREAMS wait) RESET_STREAM, STOP_SENDING,
// MAX_STREAM_DATA,
// STREAM_DATA_BLOCKED (once per limit) and STREAM data (retransmissions
// first, new data within MAX_STREAM_DATA and the connection's MAX_DATA;
// DATA_BLOCKED once per limit); a probe with nothing to resend carries a
// PING.  An ACK frame (up to 32 ranges, ack delay in units of 2^3 us in the
// 1-RTT space and 0 elsewhere, §19.3) is appended when the space owes one
// and either its deadline has passed or the packet is sent anyway.
// While closing only CONNECTION_CLOSE is sent, once per trigger, in every
// space with keys; an application close in an Initial or Handshake packet
// becomes a transport close with APPLICATION_ERROR (§10.2.3).
//
// Packets are sealed in place (AEAD, then header protection; 1-RTT
// packets through the caller's seal queue as one batch per flush) and
// recorded in recovery (qr_on_sent) when built.  A client drops its
// Initial keys once it sends a Handshake packet (RFC 9001 §4.9.1).
//
// Path probes (§8.2): PATH_RESPONSE for a challenge from another path and
// PATH_CHALLENGE for the alternative path go in 1-RTT datagrams of their
// own to that path, padded to 1200 bytes (a response within 3x of the
// challenge's datagram); a challenge or response of the current path
// rides in the normal flow and pads its datagram to 1200 bytes, or as far
// as the anti-amplification limit permits (§8.2.1-8.2.2; a challenge
// sent shorter validates the address only, net/quic/conn_paths.mlir).
// 0-RTT (RFC 9001 §4.6): a client
// with the 0-RTT key and no 1-RTT key yet sends application data in 0-RTT
// long-header packets (no ACK, CRYPTO, PATH_RESPONSE or
// RETIRE_CONNECTION_ID).  A client's Initial packets carry its token
// (Retry or NEW_TOKEN, §17.2.2); a server sends NEW_TOKEN once the
// handshake is confirmed.  ECN (§13.4.2, A.4): datagrams are marked ECT(0)
// for the first 10 while testing and again once validated, never after a
// failed validation; ACK frames become ACK_ECN once a codepoint was
// counted.  Pacing (RFC 9002 §7.7): new ack-eliciting packets wait for
// the pacer, whose release time becomes a connection timer.
//
//   qc_build_datagram(conn, out, cap, now, txd, q) -> length (0: nothing
//       to send) | -11 (q holds packets and a key update is due: seal and
//       send them, then call again); txd (@quic_txd) receives the path and
//       ECN codepoint.  q (null: seal at once): a seal queue
//       (@quic_sealq) receiving the datagram's 1-RTT packet unsealed, so
//       the caller builds several datagrams, seals their packets as one
//       batch (quic_sealq_flush) and sends them in order (A8: building
//       with packet numbers and recording stays serial, the AEAD work is
//       batched); long-header packets (handshake, rare) are sealed at
//       once, so keys a datagram drops (a client's Initial keys) are never
//       queued
//   quic_conn_key_update(conn) -> 0 | -11   initiate a 1-RTT key update
//       (RFC 9001 §6.1): only once the handshake is confirmed and a packet
//       of the current phase has been acknowledged.  qc_build_datagram
//       calls it once 2^22 packets went out under the current key (half
//       the AEAD_AES_128_GCM confidentiality limit, §6.6)
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @tm_len(!llvm.ptr) -> i64
  llvm.func @tm_val(!llvm.ptr, i64) -> i64
  func.func private @quic_varint_put(!llvm.ptr, i64) -> i64
  func.func private @quic_varint_put_n(!llvm.ptr, i64, i64) -> i64
  func.func private @quic_varint_len(i64) -> i64
  func.func private @quic_pn_len(i64, i64) -> i64
  func.func private @quic_write_long(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
  func.func private @quic_write_short(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  func.func private @quic_seal_packet(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  func.func private @quic_sealq_add(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  func.func private @quic_keys_next(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @quic_keys_clear(!llvm.ptr)
  func.func private @rt_count(!llvm.ptr) -> i64
  func.func private @rt_lo(!llvm.ptr, i64) -> i64
  func.func private @rt_hi(!llvm.ptr, i64) -> i64
  func.func private @quic_st_take(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @quic_st_copy(!llvm.ptr, i64, i64, !llvm.ptr)
  func.func private @quic_st_blocked(!llvm.ptr) -> i1
  func.func private @qc_peer_cid(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @qc_chal_data(!llvm.ptr) -> !llvm.ptr
  func.func private @qr_record(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @qr_add_frame(!llvm.ptr, i64, i64, i64, i64) -> i1
  func.func private @qr_on_sent(!llvm.ptr, i64, i64, i64, i64, i64, i64)
  func.func private @qr_pace_release(!llvm.ptr, i64, i64) -> i64
  func.func private @quic_ep_new_token(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @qr_cwnd_room(!llvm.ptr) -> i64
  func.func private @qc_pmtu_due(!llvm.ptr, i64) -> i64
  func.func private @qc_pmtu_sent(!llvm.ptr)
  func.func private @qr_app_limited(!llvm.ptr)
  func.func private @qr_discard_space(!llvm.ptr, i64)

  func.func private @space(%c: !llvm.ptr, %s: i64) -> !llvm.ptr {
    %p = layout.addr %c, @quic_conn::@spaces[%s] : !llvm.ptr
    return %p : !llvm.ptr
  }

  //===-- writer (cursor in *wp) -------------------------------------------===//

  func.func private @left(%wp: !llvm.ptr, %cap: i64) -> i64 {
    %pos = llvm.load %wp : !llvm.ptr -> i64
    %l = arith.subi %cap, %pos : i64
    return %l : i64
  }
  func.func private @w8(%buf: !llvm.ptr, %wp: !llvm.ptr, %v: i64) {
    %c1 = arith.constant 1 : i64
    %pos = llvm.load %wp : !llvm.ptr -> i64
    %q = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = arith.trunci %v : i64 to i8
    llvm.store %b, %q : i8, !llvm.ptr
    %np = arith.addi %pos, %c1 : i64
    llvm.store %np, %wp : i64, !llvm.ptr
    return
  }
  func.func private @wv(%buf: !llvm.ptr, %wp: !llvm.ptr, %v: i64) {
    %pos = llvm.load %wp : !llvm.ptr -> i64
    %q = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n = func.call @quic_varint_put(%q, %v) : (!llvm.ptr, i64) -> i64
    %np = arith.addi %pos, %n : i64
    llvm.store %np, %wp : i64, !llvm.ptr
    return
  }
  func.func private @wv2(%buf: !llvm.ptr, %wp: !llvm.ptr, %v: i64) {
    %c2 = arith.constant 2 : i64
    %pos = llvm.load %wp : !llvm.ptr -> i64
    %q = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n = func.call @quic_varint_put_n(%q, %v, %c2) : (!llvm.ptr, i64, i64) -> i64
    %np = arith.addi %pos, %c2 : i64
    llvm.store %np, %wp : i64, !llvm.ptr
    return
  }
  func.func private @wbytes(%buf: !llvm.ptr, %wp: !llvm.ptr, %src: !llvm.ptr, %n: i64) {
    %pos = llvm.load %wp : !llvm.ptr -> i64
    %q = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m = llvm.call @memcpy(%q, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %np = arith.addi %pos, %n : i64
    llvm.store %np, %wp : i64, !llvm.ptr
    return
  }
  func.func private @vlen(%v: i64) -> i64 {
    %n = func.call @quic_varint_len(%v) : (i64) -> i64
    return %n : i64
  }
  // Space for one more recorded frame in rec.
  func.func private @rec_room(%rec: !llvm.ptr) -> i1 {
    %c8 = arith.constant 8 : i64
    %n = layout.load %rec, @quic_sent::@nframes : !llvm.ptr -> i64
    %r = arith.cmpi slt, %n, %c8 : i64
    return %r : i1
  }

  //===-- frames -----------------------------------------------------------===//

  // ACK frame for space s into buf (cap bytes); returns its length.
  func.func private @ack_frame(%c: !llvm.ptr, %s: i64, %buf: !llvm.ptr, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c32 = arith.constant 32 : i64
    %k1000 = arith.constant 1000 : i64
    %sp = func.call @space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %rs = layout.load %sp, @quic_pn_space::@rcvd : !llvm.ptr -> !llvm.ptr
    %n = func.call @rt_count(%rs) : (!llvm.ptr) -> i64
    %last = arith.subi %n, %c1 : i64
    %hiL = func.call @rt_hi(%rs, %last) : (!llvm.ptr, i64) -> i64
    %loL = func.call @rt_lo(%rs, %last) : (!llvm.ptr, i64) -> i64
    %largest = arith.subi %hiL, %c1 : i64
    %rt = layout.load %sp, @quic_pn_space::@largest_rcvd_time : !llvm.ptr -> i64
    %el = arith.subi %now, %rt : i64
    %elus = arith.divsi %el, %k1000 : i64
    %d0 = arith.shrui %elus, %c3 : i64
    %isapp = arith.cmpi eq, %s, %c2 : i64
    %delay = arith.select %isapp, %d0, %c0 : i64
    %k = arith.minsi %n, %c32 : i64
    %count = arith.subi %k, %c1 : i64
    %wp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %wp : i64, !llvm.ptr
    // ACK_ECN (0x03, §19.3.2) once any ECN codepoint was counted here.
    %er = layout.addr %c, @quic_conn::@ecn_rcvd[%s] : !llvm.ptr
    %e0 = layout.load %er, @quic_ecn_cnt::@ect0 : !llvm.ptr -> i64
    %e1 = layout.load %er, @quic_ecn_cnt::@ect1 : !llvm.ptr -> i64
    %e2 = layout.load %er, @quic_ecn_cnt::@ce : !llvm.ptr -> i64
    %ea = arith.ori %e0, %e1 : i64
    %eany = arith.ori %ea, %e2 : i64
    %withecn = arith.cmpi ne, %eany, %c0 : i64
    %ftype = arith.select %withecn, %c3, %c2 : i64
    func.call @w8(%buf, %wp, %ftype) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @wv(%buf, %wp, %largest) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @wv(%buf, %wp, %delay) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @wv(%buf, %wp, %count) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %first = arith.subi %largest, %loL : i64
    func.call @wv(%buf, %wp, %first) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    scf.for %j = %c1 to %k step %c1 : i64 {
      %i = arith.subi %last, %j : i64
      %i1 = arith.addi %i, %c1 : i64
      %nextlo = func.call @rt_lo(%rs, %i1) : (!llvm.ptr, i64) -> i64
      %hi = func.call @rt_hi(%rs, %i) : (!llvm.ptr, i64) -> i64
      %lo = func.call @rt_lo(%rs, %i) : (!llvm.ptr, i64) -> i64
      %g0 = arith.subi %nextlo, %hi : i64
      %gap = arith.subi %g0, %c1 : i64
      %l0 = arith.subi %hi, %c1 : i64
      %len = arith.subi %l0, %lo : i64
      func.call @wv(%buf, %wp, %gap) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @wv(%buf, %wp, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    scf.if %withecn {
      func.call @wv(%buf, %wp, %e0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @wv(%buf, %wp, %e1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @wv(%buf, %wp, %e2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    %r = llvm.load %wp : !llvm.ptr -> i64
    return %r : i64
  }

  // CRYPTO frames from the space's stream; returns true when any was added.
  func.func private @crypto_frames(%c: !llvm.ptr, %s: i64, %buf: !llvm.ptr, %wp: !llvm.ptr, %cap: i64, %rec: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c11 = arith.constant 11 : i64
    %inf = arith.constant 4611686018427387903 : i64
    %f = arith.constant false
    %t = arith.constant true
    %sp = func.call @space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %cs = layout.load %sp, @quic_pn_space::@crypto : !llvm.ptr -> !llvm.ptr
    %offp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %finp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %any = scf.while (%a = %f, %go = %t) : (i1, i1) -> i1 {
      scf.condition(%go) %a : i1
    } do {
    ^bb0(%a: i1):
      %l = func.call @left(%wp, %cap) : (!llvm.ptr, i64) -> i64
      %max = arith.subi %l, %c11 : i64
      %roomr = func.call @rec_room(%rec) : (!llvm.ptr) -> i1
      %pos = arith.cmpi sgt, %max, %c0 : i64
      %can = arith.andi %roomr, %pos : i1
      %k = scf.if %can -> (i64) {
        %v = func.call @quic_st_take(%cs, %max, %inf, %offp, %lenp, %finp) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      %got = arith.cmpi ne, %k, %c0 : i64
      scf.if %got {
        %off = llvm.load %offp : !llvm.ptr -> i64
        %len = llvm.load %lenp : !llvm.ptr -> i64
        func.call @w8(%buf, %wp, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @wv(%buf, %wp, %off) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @wv2(%buf, %wp, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %pos2 = llvm.load %wp : !llvm.ptr -> i64
        %dst = llvm.getelementptr %buf[%pos2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @quic_st_copy(%cs, %off, %len, %dst) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
        %np = arith.addi %pos2, %len : i64
        llvm.store %np, %wp : i64, !llvm.ptr
        %r = func.call @qr_add_frame(%rec, %c1, %off, %len, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      }
      %a2 = arith.ori %a, %got : i1
      scf.yield %a2, %got : i1, i1
    }
    return %any : i1
  }

  // Frames of one stream (control frames, then data); true when any.
  func.func private @stream_frames(%c: !llvm.ptr, %s: !llvm.ptr, %buf: !llvm.ptr, %wp: !llvm.ptr, %cap: i64, %rec: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c17 = arith.constant 17 : i64
    %c21 = arith.constant 21 : i64
    %c62 = arith.constant 62 : i64
    %c30 = arith.constant 30 : i64
    %t = arith.constant true
    %f = arith.constant false
    %sid = layout.load %s, @quic_stream::@id : !llvm.ptr -> i64
    // RESET_STREAM
    %rst = layout.load %s, @quic_stream::@reset_state : !llvm.ptr -> i64
    %rstdue = arith.cmpi eq, %rst, %c1 : i64
    %l1 = func.call @left(%wp, %cap) : (!llvm.ptr, i64) -> i64
    %fit1 = arith.cmpi sge, %l1, %c30 : i64
    %rr1 = func.call @rec_room(%rec) : (!llvm.ptr) -> i1
    %g1a = arith.andi %rstdue, %fit1 : i1
    %g1 = arith.andi %g1a, %rr1 : i1
    scf.if %g1 {
      %code = layout.load %s, @quic_stream::@reset_code : !llvm.ptr -> i64
      %final = layout.load %s, @quic_stream::@s_next : !llvm.ptr -> i64
      func.call @w8(%buf, %wp, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @wv(%buf, %wp, %sid) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @wv(%buf, %wp, %code) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @wv(%buf, %wp, %final) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      layout.store %c2, %s, @quic_stream::@reset_state : i64, !llvm.ptr
      %r = func.call @qr_add_frame(%rec, %c9, %sid, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    }
    // STOP_SENDING
    %stp = layout.load %s, @quic_stream::@stop_state : !llvm.ptr -> i64
    %stpdue = arith.cmpi eq, %stp, %c1 : i64
    %l2 = func.call @left(%wp, %cap) : (!llvm.ptr, i64) -> i64
    %fit2 = arith.cmpi sge, %l2, %c30 : i64
    %rr2 = func.call @rec_room(%rec) : (!llvm.ptr) -> i1
    %g2a = arith.andi %stpdue, %fit2 : i1
    %g2 = arith.andi %g2a, %rr2 : i1
    scf.if %g2 {
      %code = layout.load %s, @quic_stream::@stop_code : !llvm.ptr -> i64
      func.call @w8(%buf, %wp, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @wv(%buf, %wp, %sid) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @wv(%buf, %wp, %code) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      layout.store %c2, %s, @quic_stream::@stop_state : i64, !llvm.ptr
      %r = func.call @qr_add_frame(%rec, %c10, %sid, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    }
    // MAX_STREAM_DATA
    %msd = layout.load %s, @quic_stream::@msd_pending : !llvm.ptr -> i64
    %msddue = arith.cmpi eq, %msd, %c1 : i64
    %l3 = func.call @left(%wp, %cap) : (!llvm.ptr, i64) -> i64
    %fit3 = arith.cmpi sge, %l3, %c30 : i64
    %rr3 = func.call @rec_room(%rec) : (!llvm.ptr) -> i1
    %g3a = arith.andi %msddue, %fit3 : i1
    %g3 = arith.andi %g3a, %rr3 : i1
    scf.if %g3 {
      %mx = layout.load %s, @quic_stream::@r_max : !llvm.ptr -> i64
      func.call @w8(%buf, %wp, %c17) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @wv(%buf, %wp, %sid) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @wv(%buf, %wp, %mx) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      layout.store %c0, %s, @quic_stream::@msd_pending : i64, !llvm.ptr
      %r = func.call @qr_add_frame(%rec, %c4, %sid, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    }
    // STREAM_DATA_BLOCKED, once per limit.
    %blk = func.call @quic_st_blocked(%s) : (!llvm.ptr) -> i1
    %smax = layout.load %s, @quic_stream::@s_max : !llvm.ptr -> i64
    %sent_at = layout.load %s, @quic_stream::@blocked_at : !llvm.ptr -> i64
    %newlim = arith.cmpi ne, %sent_at, %smax : i64
    %l4 = func.call @left(%wp, %cap) : (!llvm.ptr, i64) -> i64
    %fit4 = arith.cmpi sge, %l4, %c30 : i64
    %rr4 = func.call @rec_room(%rec) : (!llvm.ptr) -> i1
    %norst = arith.cmpi eq, %rst, %c0 : i64
    %g4a = arith.andi %blk, %newlim : i1
    %g4b = arith.andi %g4a, %fit4 : i1
    %g4c = arith.andi %g4b, %rr4 : i1
    %g4 = arith.andi %g4c, %norst : i1
    scf.if %g4 {
      func.call @w8(%buf, %wp, %c21) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @wv(%buf, %wp, %sid) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @wv(%buf, %wp, %smax) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      layout.store %smax, %s, @quic_stream::@blocked_at : i64, !llvm.ptr
      %ly2 = layout.load %c, @quic_conn::@blocked_sent : !llvm.ptr -> i64
      %ly3 = arith.addi %ly2, %c1 : i64
      layout.store %ly3, %c, @quic_conn::@blocked_sent : i64, !llvm.ptr
      %r = func.call @qr_add_frame(%rec, %c12, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    }
    %ctl0 = arith.ori %g1, %g2 : i1
    %ctl1 = arith.ori %ctl0, %g3 : i1
    %ctl = arith.ori %ctl1, %g4 : i1
    // STREAM data while not reset: retransmissions, then new data.
    %offp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %finp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hdr0 = func.call @vlen(%sid) : (i64) -> i64
    %c11 = arith.constant 11 : i64
    %hdr = arith.addi %hdr0, %c11 : i64
    %data = scf.while (%a = %f, %go = %norst) : (i1, i1) -> i1 {
      scf.condition(%go) %a : i1
    } do {
    ^bb0(%a: i1):
      %l = func.call @left(%wp, %cap) : (!llvm.ptr, i64) -> i64
      %max = arith.subi %l, %hdr : i64
      %roomr = func.call @rec_room(%rec) : (!llvm.ptr) -> i1
      %pos = arith.cmpi sge, %max, %c0 : i64
      %can = arith.andi %roomr, %pos : i1
      %pm = layout.load %c, @quic_conn::@peer_max_data : !llvm.ptr -> i64
      %ds = layout.load %c, @quic_conn::@stream_sent : !llvm.ptr -> i64
      %credit = arith.subi %pm, %ds : i64
      %k = scf.if %can -> (i64) {
        %v = func.call @quic_st_take(%s, %max, %credit, %offp, %lenp, %finp) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      %got = arith.cmpi ne, %k, %c0 : i64
      scf.if %got {
        %off = llvm.load %offp : !llvm.ptr -> i64
        %len = llvm.load %lenp : !llvm.ptr -> i64
        %fin = llvm.load %finp : !llvm.ptr -> i64
        %hasoff = arith.cmpi ne, %off, %c0 : i64
        %ob = arith.select %hasoff, %c4, %c0 : i64
        %t0 = arith.ori %c8, %ob : i64
        %t1 = arith.ori %t0, %c2 : i64
        %type = arith.ori %t1, %fin : i64
        func.call @w8(%buf, %wp, %type) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @wv(%buf, %wp, %sid) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        scf.if %hasoff {
          func.call @wv(%buf, %wp, %off) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        }
        func.call @wv2(%buf, %wp, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %pos2 = llvm.load %wp : !llvm.ptr -> i64
        %dst = llvm.getelementptr %buf[%pos2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @quic_st_copy(%s, %off, %len, %dst) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
        %np = arith.addi %pos2, %len : i64
        llvm.store %np, %wp : i64, !llvm.ptr
        %isnew = arith.cmpi eq, %k, %c2 : i64
        scf.if %isnew {
          %ly4 = layout.load %c, @quic_conn::@stream_sent : !llvm.ptr -> i64
          %ly5 = arith.addi %ly4, %len : i64
          layout.store %ly5, %c, @quic_conn::@stream_sent : i64, !llvm.ptr
        }
        %ly7 = layout.load %c, @quic_conn::@stream_bytes_sent : !llvm.ptr -> i64
        %ly8 = arith.addi %ly7, %len : i64
        layout.store %ly8, %c, @quic_conn::@stream_bytes_sent : i64, !llvm.ptr
        %fs = arith.shli %fin, %c62 : i64
        %x = arith.ori %len, %fs : i64
        %r = func.call @qr_add_frame(%rec, %c2, %sid, %off, %x) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      }
      %a2 = arith.ori %a, %got : i1
      scf.yield %a2, %got : i1, i1
    }
    // DATA_BLOCKED (§19.12) when the connection credit stops new data.
    %pm2 = layout.load %c, @quic_conn::@peer_max_data : !llvm.ptr -> i64
    %ds2 = layout.load %c, @quic_conn::@stream_sent : !llvm.ptr -> i64
    %nocredit = arith.cmpi sge, %ds2, %pm2 : i64
    %end = layout.load %s, @quic_stream::@s_end : !llvm.ptr -> i64
    %nxt = layout.load %s, @quic_stream::@s_next : !llvm.ptr -> i64
    %waiting = arith.cmpi slt, %nxt, %end : i64
    %dbat = layout.load %c, @quic_conn::@data_blocked_at : !llvm.ptr -> i64
    %dbnew = arith.cmpi ne, %dbat, %pm2 : i64
    %l5 = func.call @left(%wp, %cap) : (!llvm.ptr, i64) -> i64
    %fit5 = arith.cmpi sge, %l5, %c10 : i64
    %rr5 = func.call @rec_room(%rec) : (!llvm.ptr) -> i1
    %d1 = arith.andi %nocredit, %waiting : i1
    %d2 = arith.andi %d1, %dbnew : i1
    %d3 = arith.andi %d2, %fit5 : i1
    %d4 = arith.andi %d3, %rr5 : i1
    %db = arith.andi %d4, %norst : i1
    scf.if %db {
      %c20 = arith.constant 20 : i64
      func.call @w8(%buf, %wp, %c20) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @wv(%buf, %wp, %pm2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      layout.store %pm2, %c, @quic_conn::@data_blocked_at : i64, !llvm.ptr
      %ly10 = layout.load %c, @quic_conn::@blocked_sent : !llvm.ptr -> i64
      %ly11 = arith.addi %ly10, %c1 : i64
      layout.store %ly11, %c, @quic_conn::@blocked_sent : i64, !llvm.ptr
      %r = func.call @qr_add_frame(%rec, %c12, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    }
    %any0 = arith.ori %ctl, %data : i1
    %any = arith.ori %any0, %db : i1
    return %any : i1
  }

  // STREAMS_BLOCKED (§19.14, type 0x16 bidi / 0x17 uni) carrying the peer's
  // current limit, once per limit value; true when written.
  func.func private @streams_blocked(%c: !llvm.ptr, %buf: !llvm.ptr, %wp: !llvm.ptr, %cap: i64, %rec: !llvm.ptr, %u: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c22 = arith.constant 22 : i64
    %isuni = arith.cmpi ne, %u, %c0 : i64
    %limb = layout.addr %c, @quic_conn::@peer_max_bidi : !llvm.ptr
    %limu = layout.addr %c, @quic_conn::@peer_max_uni : !llvm.ptr
    %limp = arith.select %isuni, %limu, %limb : !llvm.ptr
    %lastb = layout.addr %c, @quic_conn::@sb_bidi_at : !llvm.ptr
    %lastu = layout.addr %c, @quic_conn::@sb_uni_at : !llvm.ptr
    %lastp = arith.select %isuni, %lastu, %lastb : !llvm.ptr
    %lim = llvm.load %limp : !llvm.ptr -> i64
    %last = llvm.load %lastp : !llvm.ptr -> i64
    %new = arith.cmpi ne, %last, %lim : i64
    %l = func.call @left(%wp, %cap) : (!llvm.ptr, i64) -> i64
    %fit = arith.cmpi sge, %l, %c10 : i64
    %rr = func.call @rec_room(%rec) : (!llvm.ptr) -> i1
    %g0 = arith.andi %new, %fit : i1
    %g = arith.andi %g0, %rr : i1
    scf.if %g {
      %type = arith.addi %c22, %u : i64
      func.call @w8(%buf, %wp, %type) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @wv(%buf, %wp, %lim) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      llvm.store %lim, %lastp : i64, !llvm.ptr
      %ly13 = layout.load %c, @quic_conn::@blocked_sent : !llvm.ptr -> i64
      %ly14 = arith.addi %ly13, %c1 : i64
      layout.store %ly14, %c, @quic_conn::@blocked_sent : i64, !llvm.ptr
      %ly15 = layout.load %c, @quic_conn::@streams_blocked_sent : !llvm.ptr -> i64
      %ly16 = arith.addi %ly15, %c1 : i64
      layout.store %ly16, %c, @quic_conn::@streams_blocked_sent : i64, !llvm.ptr
      %r = func.call @qr_add_frame(%rec, %c12, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    }
    return %g : i1
  }

  // Connection-level control frames of the 1-RTT space; true when any.
  func.func private @control_frames(%c: !llvm.ptr, %buf: !llvm.ptr, %wp: !llvm.ptr, %cap: i64, %rec: !llvm.ptr, %zrtt: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %c24 = arith.constant 24 : i64
    %c25 = arith.constant 25 : i64
    %c27 = arith.constant 27 : i64
    %c40 = arith.constant 40 : i64
    %m1 = arith.constant -1 : i64
    %f = arith.constant false
    // PATH_RESPONSE
    %tz = arith.constant true
    %notz = arith.xori %zrtt, %tz : i1
    %pr = layout.load %c, @quic_conn::@resp_pending : !llvm.ptr -> i64
    %prd0 = arith.cmpi ne, %pr, %c0 : i64
    %prd = arith.andi %prd0, %notz : i1
    %l0 = func.call @left(%wp, %cap) : (!llvm.ptr, i64) -> i64
    %fit0 = arith.cmpi sge, %l0, %c16 : i64
    %rr0 = func.call @rec_room(%rec) : (!llvm.ptr) -> i1
    %g0a = arith.andi %prd, %fit0 : i1
    %g0 = arith.andi %g0a, %rr0 : i1
    scf.if %g0 {
      func.call @w8(%buf, %wp, %c27) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %data = layout.addr %c, @quic_conn::@resp_data : !llvm.ptr
      func.call @wbytes(%buf, %wp, %data, %c8) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      layout.store %c0, %c, @quic_conn::@resp_pending : i64, !llvm.ptr
      %r = func.call @qr_add_frame(%rec, %c12, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %pd = layout.load %c, @quic_conn::@pad_1200 : !llvm.ptr -> i64
      %pd2 = arith.ori %pd, %c2 : i64
      layout.store %pd2, %c, @quic_conn::@pad_1200 : i64, !llvm.ptr
    }
    // PATH_CHALLENGE validating the current path (§8.2.1), right behind
    // the response: on a path limited by anti-amplification it must fit
    // the few bytes the limit allows.  Its datagram is padded to 1200
    // bytes, or as far as that limit permits (bit 0 of pad_1200).
    %tg = layout.load %c, @quic_conn::@chal_target : !llvm.ptr -> i64
    %due = layout.load %c, @quic_conn::@chal_pending : !llvm.ptr -> i64
    %iscur = arith.cmpi eq, %tg, %c1 : i64
    %dd = arith.cmpi ne, %due, %c0 : i64
    %l4 = func.call @left(%wp, %cap) : (!llvm.ptr, i64) -> i64
    %fit4 = arith.cmpi sge, %l4, %c16 : i64
    %rr4 = func.call @rec_room(%rec) : (!llvm.ptr) -> i1
    %g4a = arith.andi %iscur, %dd : i1
    %g4b = arith.andi %g4a, %fit4 : i1
    %g4c = arith.andi %g4b, %rr4 : i1
    %g4 = arith.andi %g4c, %notz : i1
    scf.if %g4 {
      %c26 = arith.constant 26 : i64
      func.call @w8(%buf, %wp, %c26) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %data = func.call @qc_chal_data(%c) : (!llvm.ptr) -> !llvm.ptr
      func.call @wbytes(%buf, %wp, %data, %c8) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      layout.store %c0, %c, @quic_conn::@chal_pending : i64, !llvm.ptr
      %r = func.call @qr_add_frame(%rec, %c12, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %pd = layout.load %c, @quic_conn::@pad_1200 : !llvm.ptr -> i64
      %pd1 = arith.ori %pd, %c1 : i64
      layout.store %pd1, %c, @quic_conn::@pad_1200 : i64, !llvm.ptr
    }
    // NEW_CONNECTION_ID for every flagged slot.
    %ncid = scf.for %i = %c0 to %c4 step %c1 iter_args(%a = %f) -> (i1) : i64 {
      %bits = layout.load %c, @quic_conn::@ncid_pending : !llvm.ptr -> i64
      %b = arith.shli %c1, %i : i64
      %hit0 = arith.andi %bits, %b : i64
      %hit = arith.cmpi ne, %hit0, %c0 : i64
      %l = func.call @left(%wp, %cap) : (!llvm.ptr, i64) -> i64
      %fit = arith.cmpi sge, %l, %c40 : i64
      %rr = func.call @rec_room(%rec) : (!llvm.ptr) -> i1
      %ga = arith.andi %hit, %fit : i1
      %g = arith.andi %ga, %rr : i1
      scf.if %g {
        %sl = layout.addr %c, @quic_conn::@our_cids[%i] : !llvm.ptr
        %seq = layout.load %sl, @quic_our_cid::@seq : !llvm.ptr -> i64
        func.call @w8(%buf, %wp, %c24) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @wv(%buf, %wp, %seq) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @wv(%buf, %wp, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @w8(%buf, %wp, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %id = layout.addr %sl, @quic_our_cid::@id : !llvm.ptr
        func.call @wbytes(%buf, %wp, %id, %c8) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
        %tk = layout.addr %sl, @quic_our_cid::@reset_token : !llvm.ptr
        func.call @wbytes(%buf, %wp, %tk, %c16) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
        %nb0 = arith.xori %b, %m1 : i64
        %nb = arith.andi %bits, %nb0 : i64
        layout.store %nb, %c, @quic_conn::@ncid_pending : i64, !llvm.ptr
        %r = func.call @qr_add_frame(%rec, %c7, %i, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      }
      %a2 = arith.ori %a, %g : i1
      scf.yield %a2 : i1
    }
    // RETIRE_CONNECTION_ID: as many queued ones as the packet and its
    // record hold (9 bytes and one frame record each); the rest wait.
    %nr = layout.load %c, @quic_conn::@retire_count : !llvm.ptr -> i64
    %l1 = func.call @left(%wp, %cap) : (!llvm.ptr, i64) -> i64
    %c9r = arith.constant 9 : i64
    %byb = arith.divsi %l1, %c9r : i64
    %nfr = layout.load %rec, @quic_sent::@nframes : !llvm.ptr -> i64
    %free = arith.subi %c8, %nfr : i64
    %k0 = arith.minsi %nr, %free : i64
    %k1 = arith.minsi %k0, %byb : i64
    %knz = arith.cmpi sgt, %k1, %c0 : i64
    %g1 = arith.andi %knz, %notz : i1
    scf.if %g1 {
      scf.for %i = %c0 to %k1 step %c1 : i64 {
        %seq = layout.load %c, @quic_conn::@retire_seqs[%i] : !llvm.ptr -> i64
        func.call @w8(%buf, %wp, %c25) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @wv(%buf, %wp, %seq) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %r = func.call @qr_add_frame(%rec, %c8, %seq, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      }
      %rest = arith.subi %nr, %k1 : i64
      scf.for %j = %c0 to %rest step %c1 : i64 {
        %from = arith.addi %j, %k1 : i64
        %v = layout.load %c, @quic_conn::@retire_seqs[%from] : !llvm.ptr -> i64
        layout.store %v, %c, @quic_conn::@retire_seqs[%j] : i64, !llvm.ptr
      }
      layout.store %rest, %c, @quic_conn::@retire_count : i64, !llvm.ptr
    }
    // MAX_DATA
    %md = layout.load %c, @quic_conn::@max_data_pending : !llvm.ptr -> i64
    %mdd = arith.cmpi ne, %md, %c0 : i64
    %l2 = func.call @left(%wp, %cap) : (!llvm.ptr, i64) -> i64
    %fit2 = arith.cmpi sge, %l2, %c16 : i64
    %rr2 = func.call @rec_room(%rec) : (!llvm.ptr) -> i1
    %g2a = arith.andi %mdd, %fit2 : i1
    %g2 = arith.andi %g2a, %rr2 : i1
    scf.if %g2 {
      %v = layout.load %c, @quic_conn::@max_data : !llvm.ptr -> i64
      func.call @w8(%buf, %wp, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @wv(%buf, %wp, %v) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      layout.store %c0, %c, @quic_conn::@max_data_pending : i64, !llvm.ptr
      %r = func.call @qr_add_frame(%rec, %c3, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    }
    // MAX_STREAMS bidi / uni
    %ms = scf.for %u = %c0 to %c2 step %c1 iter_args(%a = %f) -> (i1) : i64 {
      %bits = layout.load %c, @quic_conn::@max_streams_pending : !llvm.ptr -> i64
      %b = arith.shli %c1, %u : i64
      %hit0 = arith.andi %bits, %b : i64
      %hit = arith.cmpi ne, %hit0, %c0 : i64
      %l = func.call @left(%wp, %cap) : (!llvm.ptr, i64) -> i64
      %fit = arith.cmpi sge, %l, %c16 : i64
      %rr = func.call @rec_room(%rec) : (!llvm.ptr) -> i1
      %ga = arith.andi %hit, %fit : i1
      %g = arith.andi %ga, %rr : i1
      scf.if %g {
        %isu = arith.cmpi ne, %u, %c0 : i64
        %type = arith.select %isu, %c19, %c18 : i64
        %ly34 = layout.addr %c, @quic_conn::@max_uni : !llvm.ptr
        %ly35 = layout.addr %c, @quic_conn::@max_bidi : !llvm.ptr
        %ly36 = arith.select %isu, %ly34, %ly35 : !llvm.ptr
        %v = llvm.load %ly36 : !llvm.ptr -> i64
        func.call @w8(%buf, %wp, %type) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @wv(%buf, %wp, %v) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %nb0 = arith.xori %b, %m1 : i64
        %nb = arith.andi %bits, %nb0 : i64
        layout.store %nb, %c, @quic_conn::@max_streams_pending : i64, !llvm.ptr
        %r = func.call @qr_add_frame(%rec, %c5, %u, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      }
      %a2 = arith.ori %a, %g : i1
      scf.yield %a2 : i1
    }
    // NEW_TOKEN (server, §19.7): a fresh token for this client address.
    %nt = layout.load %c, @quic_conn::@new_token_pending : !llvm.ptr -> i64
    %ntd = arith.cmpi ne, %nt, %c0 : i64
    %l3 = func.call @left(%wp, %cap) : (!llvm.ptr, i64) -> i64
    %c140 = arith.constant 140 : i64
    %fit3 = arith.cmpi sge, %l3, %c140 : i64
    %rr3 = func.call @rec_room(%rec) : (!llvm.ptr) -> i1
    %g3a = arith.andi %ntd, %fit3 : i1
    %g3 = arith.andi %g3a, %rr3 : i1
    scf.if %g3 {
      %ep = layout.load %c, @quic_conn::@ep : !llvm.ptr -> !llvm.ptr
      %tcap = arith.constant 128 : i64
      %tb = llvm.alloca %tcap x i8 : (i64) -> !llvm.ptr
      %pa = layout.addr %c, @quic_conn::@peer_addr : !llvm.ptr
      %tl = func.call @quic_ep_new_token(%ep, %pa, %tb, %tcap) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      %tok = arith.cmpi sgt, %tl, %c0 : i64
      scf.if %tok {
        func.call @w8(%buf, %wp, %c7) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @wv(%buf, %wp, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @wbytes(%buf, %wp, %tb, %tl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
        %c13 = arith.constant 13 : i64
        %r = func.call @qr_add_frame(%rec, %c13, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      }
      layout.store %c0, %c, @quic_conn::@new_token_pending : i64, !llvm.ptr
    }
    // STREAMS_BLOCKED the application asked for (quic_stream_open at the
    // peer's limit); not in 0-RTT packets, where the limit is remembered.
    %sbw = scf.for %u = %c0 to %c2 step %c1 iter_args(%a = %f) -> (i1) : i64 {
      %bits = layout.load %c, @quic_conn::@sb_wanted : !llvm.ptr -> i64
      %b = arith.shli %c1, %u : i64
      %hit0 = arith.andi %bits, %b : i64
      %hit1 = arith.cmpi ne, %hit0, %c0 : i64
      %hit = arith.andi %hit1, %notz : i1
      %w = scf.if %hit -> (i1) {
        %nb0 = arith.xori %b, %m1 : i64
        %nb = arith.andi %bits, %nb0 : i64
        layout.store %nb, %c, @quic_conn::@sb_wanted : i64, !llvm.ptr
        %x = func.call @streams_blocked(%c, %buf, %wp, %cap, %rec, %u) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i1
        scf.yield %x : i1
      } else {
        scf.yield %f : i1
      }
      %a2 = arith.ori %a, %w : i1
      scf.yield %a2 : i1
    }
    %x0 = arith.ori %g0, %ncid : i1
    %x1 = arith.ori %x0, %g1 : i1
    %x2 = arith.ori %x1, %g2 : i1
    %x3 = arith.ori %x2, %ms : i1
    %x4 = arith.ori %x3, %g3 : i1
    %x5 = arith.ori %x4, %g4 : i1
    %x6 = arith.ori %x5, %sbw : i1
    return %x6 : i1
  }

  // Queued DATAGRAM payloads (RFC 9221 §4) as 0x31 frames, oldest first,
  // while they fit; true when any was written.  They are not recorded:
  // DATAGRAM frames are never retransmitted (§5.2).
  func.func private @datagram_frames(%c: !llvm.ptr, %buf: !llvm.ptr, %wp: !llvm.ptr, %cap: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c49 = arith.constant 49 : i64
    %f = arith.constant false
    %t = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %q = layout.load %c, @quic_conn::@dgq : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %q, %null : !llvm.ptr
    cf.cond_br %none, ^ret(%f : i1), ^loop(%f : i1)
  ^loop(%any: i1):
    %cnt = layout.load %q, @quic_dgq::@tx_count : !llvm.ptr -> i64
    %empty = arith.cmpi eq, %cnt, %c0 : i64
    cf.cond_br %empty, ^ret(%any : i1), ^fit
  ^fit:
    %head = layout.load %q, @quic_dgq::@tx_head : !llvm.ptr -> i64
    %d = layout.load %q, @quic_dgq::@tx[%head] : !llvm.ptr -> !llvm.ptr
    %len = layout.load %q, @quic_dgq::@tx_len[%head] : !llvm.ptr -> i64
    %vl = func.call @vlen(%len) : (i64) -> i64
    %need0 = arith.addi %vl, %len : i64
    %need = arith.addi %need0, %c1 : i64
    %l = func.call @left(%wp, %cap) : (!llvm.ptr, i64) -> i64
    %fits = arith.cmpi sle, %need, %l : i64
    cf.cond_br %fits, ^write, ^ret(%any : i1)
  ^write:
    func.call @w8(%buf, %wp, %c49) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @wv(%buf, %wp, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @wbytes(%buf, %wp, %d, %len) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    layout.store %null, %q, @quic_dgq::@tx[%head] : !llvm.ptr, !llvm.ptr
    %h1 = arith.addi %head, %c1 : i64
    %h2 = arith.andi %h1, %c7 : i64
    layout.store %h2, %q, @quic_dgq::@tx_head : i64, !llvm.ptr
    %cnt1 = arith.subi %cnt, %c1 : i64
    layout.store %cnt1, %q, @quic_dgq::@tx_count : i64, !llvm.ptr
    %s0 = layout.load %c, @quic_conn::@dgram_frames_sent : !llvm.ptr -> i64
    %s1 = arith.addi %s0, %c1 : i64
    layout.store %s1, %c, @quic_conn::@dgram_frames_sent : i64, !llvm.ptr
    cf.br ^loop(%t : i1)
  ^ret(%r: i1):
    return %r : i1
  }

  // Ack-eliciting frames of space s; true when any was written.
  func.func private @eliciting(%c: !llvm.ptr, %s: i64, %buf: !llvm.ptr, %wp: !llvm.ptr, %cap: i64, %rec: !llvm.ptr, %zrtt: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c30 = arith.constant 30 : i64
    %f = arith.constant false
    %app = arith.cmpi eq, %s, %c2 : i64
    // HANDSHAKE_DONE
    %hd = layout.load %c, @quic_conn::@hs_done_pending : !llvm.ptr -> i64
    %hdd = arith.cmpi ne, %hd, %c0 : i64
    %l0 = func.call @left(%wp, %cap) : (!llvm.ptr, i64) -> i64
    %fit0 = arith.cmpi sge, %l0, %c1 : i64
    %rr0 = func.call @rec_room(%rec) : (!llvm.ptr) -> i1
    %g0a = arith.andi %app, %hdd : i1
    %g0b = arith.andi %g0a, %fit0 : i1
    %g0 = arith.andi %g0b, %rr0 : i1
    scf.if %g0 {
      func.call @w8(%buf, %wp, %c30) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      layout.store %c0, %c, @quic_conn::@hs_done_pending : i64, !llvm.ptr
      %r = func.call @qr_add_frame(%rec, %c6, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    }
    %cr = scf.if %zrtt -> (i1) {
      scf.yield %f : i1
    } else {
      %x = func.call @crypto_frames(%c, %s, %buf, %wp, %cap, %rec) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
      scf.yield %x : i1
    }
    %a0 = arith.ori %g0, %cr : i1
    %res = scf.if %app -> (i1) {
      %ctl0 = func.call @control_frames(%c, %buf, %wp, %cap, %rec, %zrtt) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i1) -> i1
      %dg = scf.if %zrtt -> (i1) {
        scf.yield %f : i1
      } else {
        %x = func.call @datagram_frames(%c, %buf, %wp, %cap) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i1
        scf.yield %x : i1
      }
      %ctl = arith.ori %ctl0, %dg : i1
      %sm = layout.addr %c, @quic_conn::@streams : !llvm.ptr
      %n = llvm.call @tm_len(%sm) : (!llvm.ptr) -> i64
      %cur = layout.load %c, @quic_conn::@rr_cursor : !llvm.ptr -> i64
      %some = arith.cmpi sgt, %n, %c0 : i64
      %sf = scf.if %some -> (i1) {
        %start = arith.remui %cur, %n : i64
        %any = scf.for %j = %c0 to %n step %c1 iter_args(%a = %f) -> (i1) : i64 {
          %k0 = arith.addi %start, %j : i64
          %k = arith.remui %k0, %n : i64
          %sv = llvm.call @tm_val(%sm, %k) : (!llvm.ptr, i64) -> i64
          %st = llvm.inttoptr %sv : i64 to !llvm.ptr
          // Local streams beyond the peer's MAX_STREAMS wait (after a
          // rejected 0-RTT lowered the limits) and STREAMS_BLOCKED tells
          // the peer when they have something to send.
          %sid = layout.load %st, @quic_stream::@id : !llvm.ptr -> i64
          %srv = layout.load %c, @quic_conn::@is_server : !llvm.ptr -> i64
          %init = arith.andi %sid, %c1 : i64
          %local = arith.cmpi eq, %init, %srv : i64
          %ub = arith.andi %sid, %c2 : i64
          %uni = arith.cmpi ne, %ub, %c0 : i64
          %ly37 = layout.addr %c, @quic_conn::@peer_max_uni : !llvm.ptr
          %ly38 = layout.addr %c, @quic_conn::@peer_max_bidi : !llvm.ptr
          %ly39 = arith.select %uni, %ly37, %ly38 : !llvm.ptr
          %lim = llvm.load %ly39 : !llvm.ptr -> i64
          %c2s = arith.constant 2 : i64
          %idx = arith.shrui %sid, %c2s : i64
          %over0 = arith.cmpi sge, %idx, %lim : i64
          %over = arith.andi %local, %over0 : i1
          %w = scf.if %over -> (i1) {
            %se = layout.load %st, @quic_stream::@s_end : !llvm.ptr -> i64
            %sn = layout.load %st, @quic_stream::@s_next : !llvm.ptr -> i64
            %sfin = layout.load %st, @quic_stream::@s_finished : !llvm.ptr -> i64
            %sfs = layout.load %st, @quic_stream::@fin_state : !llvm.ptr -> i64
            %dpend = arith.cmpi slt, %sn, %se : i64
            %fon = arith.cmpi ne, %sfin, %c0 : i64
            %fun = arith.cmpi eq, %sfs, %c0 : i64
            %fpend = arith.andi %fon, %fun : i1
            %pend = arith.ori %dpend, %fpend : i1
            %ui = arith.extui %uni : i1 to i64
            %sbx = scf.if %pend -> (i1) {
              %y = func.call @streams_blocked(%c, %buf, %wp, %cap, %rec, %ui) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i1
              scf.yield %y : i1
            } else {
              scf.yield %f : i1
            }
            scf.yield %sbx : i1
          } else {
            %x = func.call @stream_frames(%c, %st, %buf, %wp, %cap, %rec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
            scf.yield %x : i1
          }
          %a2 = arith.ori %a, %w : i1
          scf.yield %a2 : i1
        }
        %nc = arith.addi %start, %c1 : i64
        layout.store %nc, %c, @quic_conn::@rr_cursor : i64, !llvm.ptr
        scf.yield %any : i1
      } else {
        scf.yield %f : i1
      }
      %r = arith.ori %ctl, %sf : i1
      scf.yield %r : i1
    } else {
      scf.yield %f : i1
    }
    %all = arith.ori %a0, %res : i1
    return %all : i1
  }

  // Payload of one packet of space s into buf (cap bytes): (length,
  // ack-eliciting).  Ack-eliciting frames need a free sent-packet record
  // and either a PTO probe or room in the congestion window and a pacer
  // release (RFC 9002 §7.7; a paced-out sender arms the release time).
  // zrtt: a 0-RTT packet (no ACK, CRYPTO, PATH_RESPONSE or RETIRE).
  func.func private @payload(%c: !llvm.ptr, %s: i64, %buf: !llvm.ptr, %cap: i64, %maxd: i64, %now: i64, %zrtt: i1) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t = arith.constant true
    %f = arith.constant false
    %sp = func.call @space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %wp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %wp : i64, !llvm.ptr
    // The ACK frame is prepared first so its size is reserved.
    %acnt = layout.load %sp, @quic_pn_space::@unacked_eliciting : !llvm.ptr -> i64
    %lr = layout.load %sp, @quic_pn_space::@largest_rcvd : !llvm.ptr -> i64
    %owe0 = arith.cmpi sgt, %acnt, %c0 : i64
    %hasr = arith.cmpi sge, %lr, %c0 : i64
    %owe1 = arith.andi %owe0, %hasr : i1
    %nz = arith.xori %zrtt, %t : i1
    %owe = arith.andi %owe1, %nz : i1
    %abuf_n = arith.constant 640 : i64
    %abuf = llvm.alloca %abuf_n x i8 : (i64) -> !llvm.ptr
    %alen = scf.if %owe -> (i64) {
      %n = func.call @ack_frame(%c, %s, %abuf, %now) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %n : i64
    } else {
      scf.yield %c0 : i64
    }
    // Below 1200 bytes (anti-amplification) the ACK frame may not fit:
    // it waits for a larger datagram.
    %afits = arith.cmpi sle, %alen, %cap : i64
    %alenr = arith.select %afits, %alen, %c0 : i64
    %dl = layout.load %sp, @quic_pn_space::@ack_deadline : !llvm.ptr -> i64
    %due0 = arith.cmpi sge, %now, %dl : i64
    %due1 = arith.andi %owe, %due0 : i1
    %due = arith.andi %due1, %afits : i1
    %ecap = arith.subi %cap, %alenr : i64
    %rec = func.call @qr_record(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %norec_z = llvm.mlir.zero : !llvm.ptr
    %norec = llvm.icmp "eq" %rec, %norec_z : !llvm.ptr
    %probes = layout.load %sp, @quic_pn_space::@pto_probes : !llvm.ptr -> i64
    %probe = arith.cmpi sgt, %probes, %c0 : i64
    %room = func.call @qr_cwnd_room(%c) : (!llvm.ptr) -> i64
    %cwok = arith.cmpi sge, %room, %maxd : i64
    %rel = scf.if %cwok -> (i64) {
      %x = func.call @qr_pace_release(%c, %now, %maxd) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %paced = arith.cmpi sgt, %rel, %c0 : i64
    %blockp = arith.andi %paced, %cwok : i1
    %np = arith.xori %probe, %t : i1
    %blocked = arith.andi %blockp, %np : i1
    scf.if %blocked {
      %prev = layout.load %c, @quic_conn::@pace_release : !llvm.ptr -> i64
      %unset = arith.cmpi eq, %prev, %c0 : i64
      scf.if %unset {
        %ly17 = layout.load %c, @quic_conn::@pace_delays : !llvm.ptr -> i64
        %ly18 = arith.addi %ly17, %c1 : i64
        layout.store %ly18, %c, @quic_conn::@pace_delays : i64, !llvm.ptr
      }
      layout.store %rel, %c, @quic_conn::@pace_release : i64, !llvm.ptr
    }
    %npaced = arith.xori %paced, %t : i1
    %go = arith.andi %cwok, %npaced : i1
    %allow0 = arith.ori %probe, %go : i1
    %hasrec = arith.xori %norec, %t : i1
    %allow = arith.andi %allow0, %hasrec : i1
    %el = scf.if %allow -> (i1) {
      %e = func.call @eliciting(%c, %s, %buf, %wp, %ecap, %rec, %zrtt) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i1) -> i1
      %ping = arith.xori %e, %t : i1
      // Window and pacer allowed application data but there was none: the
      // delivery-rate sampler's application-limited mark (net/cc.mlir).
      %c2a = arith.constant 2 : i64
      %appsp = arith.cmpi eq, %s, %c2a : i64
      %idle0 = arith.andi %ping, %appsp : i1
      %idle = arith.andi %idle0, %go : i1
      scf.if %idle {
        func.call @qr_app_limited(%c) : (!llvm.ptr) -> ()
      }
      %pp = arith.andi %ping, %probe : i1
      scf.if %pp {
        func.call @w8(%buf, %wp, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %c12 = arith.constant 12 : i64
        %r = func.call @qr_add_frame(%rec, %c12, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      }
      %e2 = arith.ori %e, %pp : i1
      scf.yield %e2 : i1
    } else {
      scf.yield %f : i1
    }
    scf.if %el {
      %np2 = arith.subi %probes, %c1 : i64
      %np3 = arith.maxsi %np2, %c0 : i64
      layout.store %np3, %sp, @quic_pn_space::@pto_probes : i64, !llvm.ptr
    }
    %withack0 = arith.ori %due, %el : i1
    %withack1 = arith.andi %withack0, %owe : i1
    %withack = arith.andi %withack1, %afits : i1
    scf.if %withack {
      func.call @wbytes(%buf, %wp, %abuf, %alen) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      layout.store %c0, %sp, @quic_pn_space::@unacked_eliciting : i64, !llvm.ptr
      layout.store %c0, %sp, @quic_pn_space::@ack_deadline : i64, !llvm.ptr
    }
    %len = llvm.load %wp : !llvm.ptr -> i64
    %eli = arith.extui %el : i1 to i64
    return %len, %eli : i64, i64
  }

  // CONNECTION_CLOSE payload for space s (§19.19).
  func.func private @close_payload(%c: !llvm.ptr, %s: i64, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c12 = arith.constant 12 : i64
    %c28 = arith.constant 28 : i64
    %c29 = arith.constant 29 : i64
    %wp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %wp : i64, !llvm.ptr
    %code = layout.load %c, @quic_conn::@close_code : !llvm.ptr -> i64
    %app = layout.load %c, @quic_conn::@close_app : !llvm.ptr -> i64
    %ft = layout.load %c, @quic_conn::@close_frame : !llvm.ptr -> i64
    %rl = layout.load %c, @quic_conn::@reason_len : !llvm.ptr -> i64
    %isapp = arith.cmpi ne, %app, %c0 : i64
    %onertt = arith.cmpi eq, %s, %c2 : i64
    %asapp = arith.andi %isapp, %onertt : i1
    %conv = arith.andi %isapp, %onertt : i1
    %t = arith.constant true
    %hide = arith.xori %onertt, %t : i1
    %hideapp = arith.andi %isapp, %hide : i1
    scf.if %asapp {
      func.call @w8(%buf, %wp, %c29) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @wv(%buf, %wp, %code) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @wv(%buf, %wp, %rl) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %r = layout.addr %c, @quic_conn::@reason : !llvm.ptr
      func.call @wbytes(%buf, %wp, %r, %rl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    } else {
      %tc = arith.select %hideapp, %c12, %code : i64
      %tf = arith.select %hideapp, %c0, %ft : i64
      func.call @w8(%buf, %wp, %c28) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @wv(%buf, %wp, %tc) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @wv(%buf, %wp, %tf) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @wv(%buf, %wp, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    %n = llvm.load %wp : !llvm.ptr -> i64
    return %n : i64
  }

  // Header length of the next packet of space s with pnlen-byte numbers
  // (zrtt: a 0-RTT long header in the application space).
  func.func private @hdr_len(%c: !llvm.ptr, %s: i64, %pnlen: i64, %dl: i64, %zrtt: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %long0 = arith.constant 17 : i64
    %is0 = arith.cmpi eq, %s, %c0 : i64
    // Initial: token length varint + token (§17.2.2).
    %tl = layout.load %c, @quic_conn::@token_len : !llvm.ptr -> i64
    %tvl = func.call @vlen(%tl) : (i64) -> i64
    %tall = arith.addi %tvl, %tl : i64
    %tok = arith.select %is0, %tall, %c0 : i64
    // 1 + 4 + 1 + dl + 1 + 8 + token + 2 + pnlen
    %l1 = arith.addi %long0, %dl : i64
    %l2 = arith.addi %l1, %tok : i64
    %long = arith.addi %l2, %pnlen : i64
    %s1 = arith.addi %c1, %dl : i64
    %short = arith.addi %s1, %pnlen : i64
    %isapp = arith.cmpi eq, %s, %c2 : i64
    %t = arith.constant true
    %nz = arith.xori %zrtt, %t : i1
    %sh = arith.andi %isapp, %nz : i1
    %r = arith.select %sh, %short, %long : i64
    return %r : i64
  }

  // Writes the header of a planned packet and seals it, or with a seal
  // queue q (not null) queues a 1-RTT packet for the caller's batch
  // (quic_sealq_add); returns the packet's length.
  func.func private @seal(%c: !llvm.ptr, %s: i64, %pkt: !llvm.ptr, %pnlen: i64, %pn: i64, %plen: i64, %dcid: !llvm.ptr, %dl: i64, %zrtt: i1, %q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sp = func.call @space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %wk0 = layout.load %sp, @quic_pn_space::@wkeys : !llvm.ptr -> !llvm.ptr
    %zk = layout.load %c, @quic_conn::@zrtt_keys : !llvm.ptr -> !llvm.ptr
    %wk = llvm.select %zrtt, %zk, %wk0 : i1, !llvm.ptr
    %isapp0 = arith.cmpi eq, %s, %c2 : i64
    %t = arith.constant true
    %nz = arith.xori %zrtt, %t : i1
    %isapp = arith.andi %isapp0, %nz : i1
    %hl = scf.if %isapp -> (i64) {
      %kp = layout.load %c, @quic_conn::@wphase : !llvm.ptr -> i64
      %h = func.call @quic_write_short(%pkt, %dcid, %dl, %kp, %pnlen, %pn) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      scf.yield %h : i64
    } else {
      %is0 = arith.cmpi eq, %s, %c0 : i64
      %t2 = arith.select %zrtt, %c1, %c2 : i64
      %type = arith.select %is0, %c0, %t2 : i64
      %ly20 = arith.constant 0 : i64
      %ly19 = layout.addr %c, @quic_conn::@our_cids[%ly20] : !llvm.ptr
      %scid = layout.addr %ly19, @quic_our_cid::@id : !llvm.ptr
      %tl0 = layout.load %c, @quic_conn::@token_len : !llvm.ptr -> i64
      %tk0 = layout.load %c, @quic_conn::@token : !llvm.ptr -> !llvm.ptr
      %tl = arith.select %is0, %tl0, %c0 : i64
      %tk = llvm.select %is0, %tk0, %null : i1, !llvm.ptr
      %h = func.call @quic_write_long(%pkt, %type, %dcid, %dl, %scid, %c8, %tk, %tl, %pnlen, %pn, %plen) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
      scf.yield %h : i64
    }
    %hasq = llvm.icmp "ne" %q, %null : !llvm.ptr
    %defer = arith.andi %hasq, %isapp : i1
    %n = scf.if %defer -> (i64) {
      %x = func.call @quic_sealq_add(%q, %wk, %pkt, %hl, %pnlen, %pn, %plen) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      %x = func.call @quic_seal_packet(%wk, %pkt, %hl, %pnlen, %pn, %plen) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %n : i64
  }

  // A path-probing datagram (§8.2) when one is due: PATH_RESPONSE on the
  // path a challenge came from (another than the current one), or the
  // PATH_CHALLENGE probing the alternative path, in a 1-RTT packet of its
  // own padded to 1200 bytes (the response within 3x the challenge's
  // datagram, §8.2.2).  Fills txd with the probed path; 0 when none.
  func.func private @probe_datagram(%c: !llvm.ptr, %out: !llvm.ptr, %maxd: i64, %now: i64, %txd: !llvm.ptr, %q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c26 = arith.constant 26 : i64
    %c27 = arith.constant 27 : i64
    %c1200 = arith.constant 1200 : i64
    %f = arith.constant false
    %t = arith.constant true
    %sp = func.call @space(%c, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %wk = layout.load %sp, @quic_pn_space::@wkeys : !llvm.ptr -> !llvm.ptr
    %nok_z = llvm.mlir.zero : !llvm.ptr
    %nok = llvm.icmp "eq" %wk, %nok_z : !llvm.ptr
    cf.cond_br %nok, ^none, ^which
  ^none:
    return %c0 : i64
  ^which:
    %resp = layout.load %c, @quic_conn::@oresp_pending : !llvm.ptr -> i64
    %hasresp = arith.cmpi ne, %resp, %c0 : i64
    %tg = layout.load %c, @quic_conn::@chal_target : !llvm.ptr -> i64
    %due = layout.load %c, @quic_conn::@chal_pending : !llvm.ptr -> i64
    %isalt = arith.cmpi eq, %tg, %c2 : i64
    %isdue = arith.cmpi ne, %due, %c0 : i64
    %chal = arith.andi %isalt, %isdue : i1
    %any = arith.ori %hasresp, %chal : i1
    cf.cond_br %any, ^rec, ^none
  ^rec:
    %rec = func.call @qr_record(%c, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %norec_z = llvm.mlir.zero : !llvm.ptr
    %norec = llvm.icmp "eq" %rec, %norec_z : !llvm.ptr
    cf.cond_br %norec, ^none, ^build
  ^build:
    // Destination and connection ID: the response path with an unused
    // peer ID when there is one (§9.5), else the probed alternative path
    // with the ID reserved for it.
    %tpa = layout.addr %txd, @quic_txd::@addr : !llvm.ptr
    %cur = layout.load %c, @quic_conn::@peer_slot : !llvm.ptr -> i64
    %spare = func.call @spare_slot(%c) : (!llvm.ptr) -> i64
    %hasspare = arith.cmpi sge, %spare, %c0 : i64
    %rslot = arith.select %hasspare, %spare, %cur : i64
    %aslot0 = layout.load %c, @quic_conn::@alt_peer_slot : !llvm.ptr -> i64
    %aset = arith.cmpi sge, %aslot0, %c0 : i64
    %aslot = arith.select %aset, %aslot0, %cur : i64
    %slot = arith.select %hasresp, %rslot, %aslot : i64
    %sl = func.call @peer_slot_at(%c, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %dl = layout.load %sl, @quic_peer_cid::@len : !llvm.ptr -> i64
    %dcid = layout.addr %sl, @quic_peer_cid::@id : !llvm.ptr
    %pn = layout.load %sp, @quic_pn_space::@next_pn : !llvm.ptr -> i64
    %la = layout.load %sp, @quic_pn_space::@largest_acked : !llvm.ptr -> i64
    %pnlen = func.call @quic_pn_len(%pn, %la) : (i64, i64) -> i64
    %hl = func.call @hdr_len(%c, %c2, %pnlen, %dl, %f) : (!llvm.ptr, i64, i64, i64, i1) -> i64
    // The datagram limit (a response: at most 3x the challenge's datagram)
    // must hold the 9-byte frame; padded to it, up to 1200 bytes.
    %trig = layout.load %c, @quic_conn::@oresp_dgram_len : !llvm.ptr -> i64
    %t3 = arith.muli %trig, %c3 : i64
    %rlim = arith.minsi %c1200, %t3 : i64
    %lim0 = arith.select %hasresp, %rlim, %c1200 : i64
    %lim = arith.minsi %lim0, %maxd : i64
    %room0 = arith.subi %lim, %hl : i64
    %room = arith.subi %room0, %c16 : i64
    %c9 = arith.constant 9 : i64
    %fits = arith.cmpi sge, %room, %c9 : i64
    cf.cond_br %fits, ^write, ^none
  ^write:
    scf.if %hasresp {
      %s = layout.load %c, @quic_conn::@oresp_slot : !llvm.ptr -> i64
      %p = layout.load %c, @quic_conn::@oresp_port : !llvm.ptr -> i64
      %a = layout.addr %c, @quic_conn::@oresp_addr : !llvm.ptr
      layout.store %s, %txd, @quic_txd::@slot : i64, !llvm.ptr
      %m = llvm.call @memcpy(%tpa, %a, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      layout.store %p, %txd, @quic_txd::@port : i64, !llvm.ptr
    } else {
      %s = layout.load %c, @quic_conn::@alt_slot : !llvm.ptr -> i64
      %p = layout.load %c, @quic_conn::@alt_port : !llvm.ptr -> i64
      %a = layout.addr %c, @quic_conn::@alt_addr : !llvm.ptr
      layout.store %s, %txd, @quic_txd::@slot : i64, !llvm.ptr
      %m = llvm.call @memcpy(%tpa, %a, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      layout.store %p, %txd, @quic_txd::@port : i64, !llvm.ptr
    }
    layout.store %c0, %txd, @quic_txd::@ecn : i64, !llvm.ptr
    %pl = llvm.getelementptr %out[%hl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %wp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %wp : i64, !llvm.ptr
    scf.if %hasresp {
      func.call @w8(%pl, %wp, %c27) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %rd = layout.addr %c, @quic_conn::@oresp_data : !llvm.ptr
      func.call @wbytes(%pl, %wp, %rd, %c8) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      layout.store %c0, %c, @quic_conn::@oresp_pending : i64, !llvm.ptr
    } else {
      func.call @w8(%pl, %wp, %c26) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %cd = func.call @qc_chal_data(%c) : (!llvm.ptr) -> !llvm.ptr
      func.call @wbytes(%pl, %wp, %cd, %c8) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      layout.store %c0, %c, @quic_conn::@chal_pending : i64, !llvm.ptr
    }
    %r = func.call @qr_add_frame(%rec, %c12, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %body = llvm.load %wp : !llvm.ptr -> i64
    %plen = arith.maxsi %room, %body : i64
    %padn = arith.subi %plen, %body : i64
    %padp = llvm.getelementptr %pl[%body] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %z8 = arith.constant 0 : i8
    %mz = llvm.call @memset(%padp, %z8, %padn) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %len = func.call @seal(%c, %c2, %out, %pnlen, %pn, %plen, %dcid, %dl, %f, %q) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i1, !llvm.ptr) -> i64
    func.call @qr_on_sent(%c, %c2, %len, %c1, %c1, %now, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    %onalt = arith.xori %hasresp, %t : i1
    scf.if %onalt {
      %ly21 = layout.load %c, @quic_conn::@alt_sent : !llvm.ptr -> i64
      %ly22 = arith.addi %ly21, %len : i64
      layout.store %ly22, %c, @quic_conn::@alt_sent : i64, !llvm.ptr
    }
    return %len : i64
  }

  // A DPLPMTUD probe (RFC 9000 §14.3-14.4, RFC 8899 §4.1) when one is due
  // (qc_pmtu_due): a 1-RTT packet of PING and PADDING filling a datagram
  // of the probed size on the current path (validated, within the
  // congestion window), recorded as frame kind 14 (the size) and sent
  // with flag bit 4, so its loss is no congestion signal; Not-ECT like
  // path probes (its ECN mark would not be in the record that ECN
  // validation counts); 0 when none.
  func.func private @pmtu_datagram(%c: !llvm.ptr, %out: !llvm.ptr, %cap: i64, %now: i64, %txd: !llvm.ptr, %q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %f = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %sp = func.call @space(%c, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %wk = layout.load %sp, @quic_pn_space::@wkeys : !llvm.ptr -> !llvm.ptr
    %haswk = llvm.icmp "ne" %wk, %null : !llvm.ptr
    %val = layout.load %c, @quic_conn::@validated : !llvm.ptr -> i64
    %isval = arith.cmpi ne, %val, %c0 : i64
    %ok0 = arith.andi %haswk, %isval : i1
    cf.cond_br %ok0, ^due, ^none
  ^due:
    %size = func.call @qc_pmtu_due(%c, %now) : (!llvm.ptr, i64) -> i64
    %some = arith.cmpi sgt, %size, %c0 : i64
    %fits = arith.cmpi sle, %size, %cap : i64
    %room = func.call @qr_cwnd_room(%c) : (!llvm.ptr) -> i64
    %cw = arith.cmpi sge, %room, %size : i64
    %g0 = arith.andi %some, %fits : i1
    %go = arith.andi %g0, %cw : i1
    cf.cond_br %go, ^rec, ^none
  ^rec:
    %rec = func.call @qr_record(%c, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %norec = llvm.icmp "eq" %rec, %null : !llvm.ptr
    cf.cond_br %norec, ^none, ^build
  ^build:
    %dlp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %dcid = func.call @qc_peer_cid(%c, %dlp) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %dl = llvm.load %dlp : !llvm.ptr -> i64
    %pn = layout.load %sp, @quic_pn_space::@next_pn : !llvm.ptr -> i64
    %la = layout.load %sp, @quic_pn_space::@largest_acked : !llvm.ptr -> i64
    %pnlen = func.call @quic_pn_len(%pn, %la) : (i64, i64) -> i64
    %hl = func.call @hdr_len(%c, %c2, %pnlen, %dl, %f) : (!llvm.ptr, i64, i64, i64, i1) -> i64
    %p0 = arith.subi %size, %hl : i64
    %plen = arith.subi %p0, %c16 : i64
    %pl = llvm.getelementptr %out[%hl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %z8 = arith.constant 0 : i8
    %mz = llvm.call @memset(%pl, %z8, %plen) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %ping = arith.constant 1 : i8
    llvm.store %ping, %pl : i8, !llvm.ptr
    layout.store %c0, %txd, @quic_txd::@ecn : i64, !llvm.ptr
    %r = func.call @qr_add_frame(%rec, %c14, %size, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %len = func.call @seal(%c, %c2, %out, %pnlen, %pn, %plen, %dcid, %dl, %f, %q) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i1, !llvm.ptr) -> i64
    func.call @qr_on_sent(%c, %c2, %len, %c1, %c1, %now, %c16) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    func.call @qc_pmtu_sent(%c) : (!llvm.ptr) -> ()
    return %len : i64
  ^none:
    return %c0 : i64
  }

  // An unused peer connection ID slot (seq >= 0, not the current one), or
  // -1.
  func.func private @spare_slot(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %m1 = arith.constant -1 : i64
    %cur = layout.load %c, @quic_conn::@peer_slot : !llvm.ptr -> i64
    %res = layout.load %c, @quic_conn::@alt_peer_slot : !llvm.ptr -> i64
    %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %sl = func.call @peer_slot_at(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %seq = layout.load %sl, @quic_peer_cid::@seq : !llvm.ptr -> i64
      %used = arith.cmpi sge, %seq, %c0 : i64
      %notcur = arith.cmpi ne, %i, %cur : i64
      %notres = arith.cmpi ne, %i, %res : i64
      %none = arith.cmpi slt, %f, %c0 : i64
      %a = arith.andi %used, %notcur : i1
      %b = arith.andi %a, %notres : i1
      %take = arith.andi %b, %none : i1
      %f2 = arith.select %take, %i, %f : i64
      scf.yield %f2 : i64
    }
    return %r : i64
  }
  func.func private @peer_slot_at(%c: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = layout.addr %c, @quic_conn::@peer_cids[%i] : !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func @qc_build_datagram(%c: !llvm.ptr, %out: !llvm.ptr, %cap: i64, %now: i64, %txd: !llvm.ptr, %q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c1200 = arith.constant 1200 : i64
    %t = arith.constant true
    %f = arith.constant false
    layout.store %now, %c, @quic_conn::@now : i64, !llvm.ptr
    // Confidentiality limit (RFC 9001 §6.6, AEAD_AES_128_GCM: 2^23
    // packets per key): from 2^22 packets under the current 1-RTT key on,
    // every datagram tries a key update until one can start.
    %kus = func.call @space(%c, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %kun = layout.load %kus, @quic_pn_space::@next_pn : !llvm.ptr -> i64
    %kuf = layout.load %c, @quic_conn::@wphase_first_pn : !llvm.ptr -> i64
    %kuused = arith.subi %kun, %kuf : i64
    %kulim = arith.constant 4194304 : i64
    %kudue = arith.cmpi sge, %kuused, %kulim : i64
    // The update frees the current write keys: packets queued under them
    // are sealed first (-EAGAIN to the caller, who flushes q and calls
    // again).
    %qnull = llvm.mlir.zero : !llvm.ptr
    %hasq = llvm.icmp "ne" %q, %qnull : !llvm.ptr
    %qn = scf.if %hasq -> (i64) {
      %x = layout.load %q, @quic_sealq::@n : !llvm.ptr -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %pending = arith.cmpi ne, %qn, %c0 : i64
    %kuwait = arith.andi %kudue, %pending : i1
    cf.cond_br %kuwait, ^sealfirst, ^kuchk
  ^sealfirst:
    %eagain = arith.constant -11 : i64
    return %eagain : i64
  ^kuchk:
    scf.if %kudue {
      %ku = func.call @quic_conn_key_update(%c) : (!llvm.ptr) -> i64
    }
    // Destination: the current path; ECT(0) while ECN is being tested or
    // validated (RFC 9000 §13.4.2, A.4).
    %sock = layout.load %c, @quic_conn::@sock_slot : !llvm.ptr -> i64
    layout.store %sock, %txd, @quic_txd::@slot : i64, !llvm.ptr
    %tpa = layout.addr %txd, @quic_txd::@addr : !llvm.ptr
    %cpa = layout.addr %c, @quic_conn::@peer_addr : !llvm.ptr
    %mcp = llvm.call @memcpy(%tpa, %cpa, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %cport = layout.load %c, @quic_conn::@peer_port : !llvm.ptr -> i64
    layout.store %cport, %txd, @quic_txd::@port : i64, !llvm.ptr
    %ecnst = layout.load %c, @quic_conn::@ecn_state : !llvm.ptr -> i64
    %testing = arith.cmpi eq, %ecnst, %c0 : i64
    %capable = arith.cmpi eq, %ecnst, %c2 : i64
    %mark = arith.ori %testing, %capable : i1
    %ecn = arith.select %mark, %c2, %c0 : i64
    layout.store %ecn, %txd, @quic_txd::@ecn : i64, !llvm.ptr
    %st = layout.load %c, @quic_conn::@state : !llvm.ptr -> i64
    %srv = layout.load %c, @quic_conn::@is_server : !llvm.ptr -> i64
    %issrv = arith.cmpi ne, %srv, %c0 : i64
    // Datagram limit.
    %ours = layout.load %c, @quic_conn::@max_dgram : !llvm.ptr -> i64
    %peer = layout.load %c, @quic_conn::@peer_max_udp : !llvm.ptr -> i64
    %pz = arith.cmpi eq, %peer, %c0 : i64
    %pm = arith.minsi %ours, %peer : i64
    %m0 = arith.select %pz, %ours, %pm : i64
    %m1 = arith.minsi %m0, %cap : i64
    %val = layout.load %c, @quic_conn::@validated : !llvm.ptr -> i64
    %rx = layout.load %c, @quic_conn::@bytes_rcvd : !llvm.ptr -> i64
    %tx = layout.load %c, @quic_conn::@bytes_sent : !llvm.ptr -> i64
    %lim3 = arith.muli %rx, %c3 : i64
    %allow = arith.subi %lim3, %tx : i64
    %unval = arith.cmpi eq, %val, %c0 : i64
    %amp = arith.andi %issrv, %unval : i1
    %ma = arith.minsi %m1, %allow : i64
    %maxd = arith.select %amp, %ma, %m1 : i64
    // Datagrams are at least 1200 bytes, except on a path the peer moved
    // to (handshake confirmed, address not yet validated) whose
    // anti-amplification limit allows less: its PATH_CHALLENGE still goes
    // out (§8.2.1), else nothing ever would unless the peer happened to
    // send 400 bytes there unprompted.
    %mvunder = arith.cmpi slt, %maxd, %c1200 : i64
    %mvcf = layout.load %c, @quic_conn::@confirmed : !llvm.ptr -> i64
    %mvconf = arith.cmpi ne, %mvcf, %c0 : i64
    %moved = arith.andi %amp, %mvconf : i1
    %mvsome = arith.cmpi sgt, %maxd, %c0 : i64
    %below_ok = arith.andi %moved, %mvsome : i1
    %nbo = arith.xori %below_ok, %t : i1
    %small = arith.andi %mvunder, %nbo : i1
    %dead = arith.cmpi sge, %st, %c4 : i64
    %stop = arith.ori %small, %dead : i1
    cf.cond_br %stop, ^none, ^go
  ^none:
    return %c0 : i64
  ^go:
    %dlp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %dcid = func.call @qc_peer_cid(%c, %dlp) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %dl = llvm.load %dlp : !llvm.ptr -> i64
    %closing = arith.cmpi eq, %st, %c3 : i64
    cf.cond_br %closing, ^close, ^probe_q
  ^probe_q:
    // Path probes go out in datagrams of their own (§8.2).
    %plen0 = func.call @probe_datagram(%c, %out, %maxd, %now, %txd, %q) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %probed = arith.cmpi sgt, %plen0, %c0 : i64
    cf.cond_br %probed, ^probe_out, ^pmtu_q
  ^probe_out:
    return %plen0 : i64
  ^pmtu_q:
    // A PMTU probe goes out in a datagram of its own (RFC 9000 §14.4).
    %mlen = func.call @pmtu_datagram(%c, %out, %cap, %now, %txd, %q) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %pmtud = arith.cmpi sgt, %mlen, %c0 : i64
    cf.cond_br %pmtud, ^pmtu_out, ^plan
  ^pmtu_out:
    return %mlen : i64
  ^close:
    %pend = layout.load %c, @quic_conn::@close_pending : !llvm.ptr -> i64
    %nopend = arith.cmpi eq, %pend, %c0 : i64
    cf.cond_br %nopend, ^none, ^closes
  ^closes:
    layout.store %c0, %c, @quic_conn::@close_pending : i64, !llvm.ptr
    // Pass 1: sizes of the CONNECTION_CLOSE packets (one per space with
    // keys); a client pads its last packet to 1200 bytes while it still
    // has Initial keys (§14.1).
    %tmpn = arith.constant 128 : i64
    %tmp = llvm.alloca %tmpn x i8 : (i64) -> !llvm.ptr
    %sizes:2 = scf.for %s = %c0 to %c3 step %c1 iter_args(%tot = %c0, %last = %c0) -> (i64, i64) : i64 {
      %sp = func.call @space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %wk = layout.load %sp, @quic_pn_space::@wkeys : !llvm.ptr -> !llvm.ptr
      %nk_z = llvm.mlir.zero : !llvm.ptr
      %nk = llvm.icmp "eq" %wk, %nk_z : !llvm.ptr
      %r2:2 = scf.if %nk -> (i64, i64) {
        scf.yield %tot, %last : i64, i64
      } else {
        %pn = layout.load %sp, @quic_pn_space::@next_pn : !llvm.ptr -> i64
        %la = layout.load %sp, @quic_pn_space::@largest_acked : !llvm.ptr -> i64
        %pnlen = func.call @quic_pn_len(%pn, %la) : (i64, i64) -> i64
        %hl = func.call @hdr_len(%c, %s, %pnlen, %dl, %f) : (!llvm.ptr, i64, i64, i64, i1) -> i64
        %n0 = func.call @close_payload(%c, %s, %tmp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %short = arith.subi %c4, %pnlen : i64
        %n = arith.maxsi %n0, %short : i64
        %sz0 = arith.addi %hl, %n : i64
        %sz = arith.addi %sz0, %c16 : i64
        %t2 = arith.addi %tot, %sz : i64
        scf.yield %t2, %s : i64, i64
      }
      scf.yield %r2#0, %r2#1 : i64, i64
    }
    %iscli_c = arith.xori %issrv, %t : i1
    %sp0c_c = func.call @space(%c, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %wk0_c = layout.load %sp0c_c, @quic_pn_space::@wkeys : !llvm.ptr -> !llvm.ptr
    %hasinit0_c_z = llvm.mlir.zero : !llvm.ptr
    %hasinit0_c = llvm.icmp "eq" %wk0_c, %hasinit0_c_z : !llvm.ptr
    %hasinit_c = arith.xori %hasinit0_c, %t : i1
    %cpad_c = arith.andi %iscli_c, %hasinit_c : i1
    %underc = arith.cmpi slt, %sizes#0, %c1200 : i64
    %dopadc = arith.andi %cpad_c, %underc : i1
    %extra0_c = arith.subi %c1200, %sizes#0 : i64
    %extrac = arith.select %dopadc, %extra0_c, %c0 : i64
    // Pass 2: write and seal.
    %total_c = scf.for %s = %c0 to %c3 step %c1 iter_args(%pos = %c0) -> (i64) : i64 {
      %sp = func.call @space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %wk = layout.load %sp, @quic_pn_space::@wkeys : !llvm.ptr -> !llvm.ptr
      %nk_z = llvm.mlir.zero : !llvm.ptr
      %nk = llvm.icmp "eq" %wk, %nk_z : !llvm.ptr
      %np = scf.if %nk -> (i64) {
        scf.yield %pos : i64
      } else {
        %pn = layout.load %sp, @quic_pn_space::@next_pn : !llvm.ptr -> i64
        %la = layout.load %sp, @quic_pn_space::@largest_acked : !llvm.ptr -> i64
        %pnlen = func.call @quic_pn_len(%pn, %la) : (i64, i64) -> i64
        %hl = func.call @hdr_len(%c, %s, %pnlen, %dl, %f) : (!llvm.ptr, i64, i64, i64, i1) -> i64
        %ps = arith.addi %pos, %hl : i64
        %pl = llvm.getelementptr %out[%ps] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %n0 = func.call @close_payload(%c, %s, %pl) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %short = arith.subi %c4, %pnlen : i64
        %n1 = arith.maxsi %n0, %short : i64
        %islast = arith.cmpi eq, %s, %sizes#1 : i64
        %more = arith.select %islast, %extrac, %c0 : i64
        %n = arith.addi %n1, %more : i64
        %pad = arith.subi %n, %n0 : i64
        %padp = llvm.getelementptr %pl[%n0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %z8 = arith.constant 0 : i8
        %mz = llvm.call @memset(%padp, %z8, %pad) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        %pkt = llvm.getelementptr %out[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %nq = llvm.mlir.zero : !llvm.ptr
        %len = func.call @seal(%c, %s, %pkt, %pnlen, %pn, %n, %dcid, %dl, %f, %nq) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i1, !llvm.ptr) -> i64
        %pn1 = arith.addi %pn, %c1 : i64
        layout.store %pn1, %sp, @quic_pn_space::@next_pn : i64, !llvm.ptr
        %p2 = arith.addi %pos, %len : i64
        scf.yield %p2 : i64
      }
      scf.yield %np : i64
    }
    %ly23 = layout.load %c, @quic_conn::@bytes_sent : !llvm.ptr -> i64
    %ly24 = arith.addi %ly23, %total_c : i64
    layout.store %ly24, %c, @quic_conn::@bytes_sent : i64, !llvm.ptr
    return %total_c : i64
  ^plan:
    // Plan: up to 3 packets (quic_plan).
    %planb = layout.size @quic_plans
    %plan = llvm.alloca %planb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %r:3 = scf.for %s = %c0 to %c3 step %c1 iter_args(%pos = %c0, %k = %c0, %initel = %c0) -> (i64, i64, i64) : i64 {
      %sp = func.call @space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %wk = layout.load %sp, @quic_pn_space::@wkeys : !llvm.ptr -> !llvm.ptr
      %nk0_z = llvm.mlir.zero : !llvm.ptr
      %nk0 = llvm.icmp "eq" %wk, %nk0_z : !llvm.ptr
      // Client application data before the 1-RTT keys: 0-RTT packets.
      %zk = layout.load %c, @quic_conn::@zrtt_keys : !llvm.ptr -> !llvm.ptr
      %zkn_z = llvm.mlir.zero : !llvm.ptr
      %zkn = llvm.icmp "eq" %zk, %zkn_z : !llvm.ptr
      %zst = layout.load %c, @quic_conn::@zrtt : !llvm.ptr -> i64
      %zoff = arith.cmpi eq, %zst, %c1 : i64
      %isapps = arith.cmpi eq, %s, %c2 : i64
      %zhave = arith.xori %zkn, %t : i1
      %cl = arith.xori %issrv, %t : i1
      %z0 = arith.andi %nk0, %zhave : i1
      %z1 = arith.andi %z0, %zoff : i1
      %z2 = arith.andi %z1, %isapps : i1
      %zrtt = arith.andi %z2, %cl : i1
      %nzr = arith.xori %zrtt, %t : i1
      %nk = arith.andi %nk0, %nzr : i1
      %pn = layout.load %sp, @quic_pn_space::@next_pn : !llvm.ptr -> i64
      %la = layout.load %sp, @quic_pn_space::@largest_acked : !llvm.ptr -> i64
      %pnlen = func.call @quic_pn_len(%pn, %la) : (i64, i64) -> i64
      %hl = func.call @hdr_len(%c, %s, %pnlen, %dl, %zrtt) : (!llvm.ptr, i64, i64, i64, i1) -> i64
      %used = arith.addi %pos, %hl : i64
      %used2 = arith.addi %used, %c16 : i64
      %room = arith.subi %maxd, %used2 : i64
      %fits = arith.cmpi sgt, %room, %c32 : i64
      %nok = arith.xori %nk, %t : i1
      %try = arith.andi %nok, %fits : i1
      %res:3 = scf.if %try -> (i64, i64, i64) {
        %pl = llvm.getelementptr %out[%used] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %pr:2 = func.call @payload(%c, %s, %pl, %room, %maxd, %now, %zrtt) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i1) -> (i64, i64)
        %some = arith.cmpi sgt, %pr#0, %c0 : i64
        %rr:3 = scf.if %some -> (i64, i64, i64) {
          // pnlen + plen >= 4 for the header protection sample.
          %short = arith.subi %c4, %pnlen : i64
          %plen = arith.maxsi %pr#0, %short : i64
          %pad = arith.subi %plen, %pr#0 : i64
          %padp = llvm.getelementptr %pl[%pr#0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %z8 = arith.constant 0 : i8
          %mz = llvm.call @memset(%padp, %z8, %pad) : (!llvm.ptr, i8, i64) -> !llvm.ptr
          %pk = layout.addr %plan, @quic_plans::@plan[%k] : !llvm.ptr
          layout.store %s, %pk, @quic_plan::@space : i64, !llvm.ptr
          layout.store %pos, %pk, @quic_plan::@pos : i64, !llvm.ptr
          layout.store %pnlen, %pk, @quic_plan::@pnlen : i64, !llvm.ptr
          layout.store %pn, %pk, @quic_plan::@pn : i64, !llvm.ptr
          layout.store %plen, %pk, @quic_plan::@plen : i64, !llvm.ptr
          layout.store %pr#1, %pk, @quic_plan::@eliciting : i64, !llvm.ptr
          layout.store %hl, %pk, @quic_plan::@hl : i64, !llvm.ptr
          %zv = arith.extui %zrtt : i1 to i64
          layout.store %zv, %pk, @quic_plan::@zrtt : i64, !llvm.ptr
          %np0 = arith.addi %used2, %plen : i64
          %k1 = arith.addi %k, %c1 : i64
          %is0 = arith.cmpi eq, %s, %c0 : i64
          %iel = arith.select %is0, %c1, %c0 : i64
          %ie2 = arith.ori %initel, %iel : i64
          %srvel = arith.andi %iel, %pr#1 : i64
          %iscl = arith.xori %issrv, %t : i1
          %clv = arith.extui %iscl : i1 to i64
          %clin = arith.andi %clv, %iel : i64
          %need = arith.ori %srvel, %clin : i64
          %ie3 = arith.ori %initel, %need : i64
          scf.yield %np0, %k1, %ie3 : i64, i64, i64
        } else {
          scf.yield %pos, %k, %initel : i64, i64, i64
        }
        scf.yield %rr#0, %rr#1, %rr#2 : i64, i64, i64
      } else {
        scf.yield %pos, %k, %initel : i64, i64, i64
      }
      scf.yield %res#0, %res#1, %res#2 : i64, i64, i64
    }
    %nonep = arith.cmpi eq, %r#1, %c0 : i64
    cf.cond_br %nonep, ^none, ^pad
  ^pad:
    // Pad the last packet to a 1200-byte datagram (§14.1, §8.2.1-8.2.2),
    // or as far as the anti-amplification limit permits.
    %chpad = layout.load %c, @quic_conn::@pad_1200 : !llvm.ptr -> i64
    layout.store %c0, %c, @quic_conn::@pad_1200 : i64, !llvm.ptr
    %padreq = arith.ori %r#2, %chpad : i64
    %needpad = arith.cmpi ne, %padreq, %c0 : i64
    %under = arith.cmpi slt, %r#0, %c1200 : i64
    %dopad = arith.andi %needpad, %under : i1
    %padto = arith.minsi %c1200, %maxd : i64
    %extra1 = arith.subi %padto, %r#0 : i64
    %extra0 = arith.maxsi %extra1, %c0 : i64
    %extra = arith.select %dopad, %extra0, %c0 : i64
    %lastk = arith.subi %r#1, %c1 : i64
    %lastp = layout.addr %plan, @quic_plans::@plan[%lastk] : !llvm.ptr
    %oldpl = layout.load %lastp, @quic_plan::@plen : !llvm.ptr -> i64
    %newpl = arith.addi %oldpl, %extra : i64
    layout.store %newpl, %lastp, @quic_plan::@plen : i64, !llvm.ptr
    // The padding follows the last payload, before its AEAD tag.
    %ptail = arith.subi %r#0, %c16 : i64
    %padp = llvm.getelementptr %out[%ptail] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %z8 = arith.constant 0 : i8
    %mz = llvm.call @memset(%padp, %z8, %extra) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %total = arith.addi %r#0, %extra : i64
    // A PATH_CHALLENGE in a datagram below 1200 bytes validates the
    // address but not the path MTU (§8.2.1, §8.2.3).
    %chb = arith.andi %chpad, %c1 : i64
    %chal = arith.cmpi ne, %chb, %c0 : i64
    scf.if %chal {
      %chshort = arith.cmpi slt, %total, %c1200 : i64
      %sv = arith.extui %chshort : i1 to i64
      layout.store %sv, %c, @quic_conn::@chal_unexpanded : i64, !llvm.ptr
    }
    // Seal and record every planned packet.
    %sentel:2 = scf.for %i = %c0 to %r#1 step %c1 iter_args(%anyel = %c0, %hs = %c0) -> (i64, i64) : i64 {
      %pi = layout.addr %plan, @quic_plans::@plan[%i] : !llvm.ptr
      %s = layout.load %pi, @quic_plan::@space : !llvm.ptr -> i64
      %pos = layout.load %pi, @quic_plan::@pos : !llvm.ptr -> i64
      %pnlen = layout.load %pi, @quic_plan::@pnlen : !llvm.ptr -> i64
      %pn = layout.load %pi, @quic_plan::@pn : !llvm.ptr -> i64
      %plen = layout.load %pi, @quic_plan::@plen : !llvm.ptr -> i64
      %el = layout.load %pi, @quic_plan::@eliciting : !llvm.ptr -> i64
      %zv = layout.load %pi, @quic_plan::@zrtt : !llvm.ptr -> i64
      %zrtt = arith.cmpi ne, %zv, %c0 : i64
      %pkt = llvm.getelementptr %out[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %len = func.call @seal(%c, %s, %pkt, %pnlen, %pn, %plen, %dcid, %dl, %zrtt, %q) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i1, !llvm.ptr) -> i64
      %islast = arith.cmpi eq, %i, %lastk : i64
      %padded = arith.andi %islast, %dopad : i1
      %pv = arith.extui %padded : i1 to i64
      %inf = arith.ori %el, %pv : i64
      %c4z = arith.constant 4 : i64
      %zf = arith.muli %zv, %c4z : i64
      %fl = arith.ori %ecn, %zf : i64
      func.call @qr_on_sent(%c, %s, %len, %el, %inf, %now, %fl) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
      scf.if %zrtt {
        %ly25 = layout.load %c, @quic_conn::@zrtt_packets : !llvm.ptr -> i64
        %ly26 = arith.addi %ly25, %c1 : i64
        layout.store %ly26, %c, @quic_conn::@zrtt_packets : i64, !llvm.ptr
      }
      %ae = arith.ori %anyel, %el : i64
      %ish = arith.cmpi eq, %s, %c1 : i64
      %hv = arith.extui %ish : i1 to i64
      %hs2 = arith.ori %hs, %hv : i64
      scf.yield %ae, %hs2 : i64, i64
    }
    %clientside = arith.xori %issrv, %t : i1
    %senths = arith.cmpi ne, %sentel#1, %c0 : i64
    %dropinit = arith.andi %clientside, %senths : i1
    scf.if %dropinit {
      func.call @qr_discard_space(%c, %c0) : (!llvm.ptr, i64) -> ()
    }
    %ly27 = layout.load %c, @quic_conn::@bytes_sent : !llvm.ptr -> i64
    %ly28 = arith.addi %ly27, %total : i64
    layout.store %ly28, %c, @quic_conn::@bytes_sent : i64, !llvm.ptr
    // ECN testing (A.4): the first 10 marked datagrams, then unmarked until
    // the marks are validated.
    scf.if %testing {
      %ly29 = layout.load %c, @quic_conn::@ecn_test_sent : !llvm.ptr -> i64
      %ly30 = arith.addi %ly29, %c1 : i64
      layout.store %ly30, %c, @quic_conn::@ecn_test_sent : i64, !llvm.ptr
      %nm = layout.load %c, @quic_conn::@ecn_test_sent : !llvm.ptr -> i64
      %c10t = arith.constant 10 : i64
      %enough = arith.cmpi sge, %nm, %c10t : i64
      scf.if %enough {
        layout.store %c1, %c, @quic_conn::@ecn_state : i64, !llvm.ptr
      }
    }
    %ly32 = layout.load %c, @quic_conn::@dgrams_sent : !llvm.ptr -> i64
    %ly33 = arith.addi %ly32, %c1 : i64
    layout.store %ly33, %c, @quic_conn::@dgrams_sent : i64, !llvm.ptr
    // Idle timer restart on the first ack-eliciting packet after a receipt.
    %anyel = arith.cmpi ne, %sentel#0, %c0 : i64
    %flag = layout.load %c, @quic_conn::@eliciting_since_rx : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %flag, %c0 : i64
    %restart = arith.andi %anyel, %fresh : i1
    scf.if %restart {
      layout.store %now, %c, @quic_conn::@last_activity : i64, !llvm.ptr
      layout.store %c1, %c, @quic_conn::@eliciting_since_rx : i64, !llvm.ptr
    }
    return %total : i64
  }

  func.func @quic_conn_key_update(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %eagain = arith.constant -11 : i64
    %enomem = arith.constant -12 : i64
    %ksz = layout.size @quic_keys
    %sp = func.call @space(%c, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %conf = layout.load %c, @quic_conn::@confirmed : !llvm.ptr -> i64
    %la = layout.load %sp, @quic_pn_space::@largest_acked : !llvm.ptr -> i64
    %first = layout.load %c, @quic_conn::@wphase_first_pn : !llvm.ptr -> i64
    %rp = layout.load %c, @quic_conn::@rphase : !llvm.ptr -> i64
    %wp = layout.load %c, @quic_conn::@wphase : !llvm.ptr -> i64
    %isconf = arith.cmpi ne, %conf, %c0 : i64
    %acked = arith.cmpi sge, %la, %first : i64
    %insync = arith.cmpi eq, %rp, %wp : i64
    %ok0 = arith.andi %isconf, %acked : i1
    %ok = arith.andi %ok0, %insync : i1
    cf.cond_br %ok, ^go, ^busy
  ^busy:
    return %eagain : i64
  ^go:
    %nw = llvm.call @alloc_zeroed(%ksz) : (i64) -> !llvm.ptr
    %nn_z = llvm.mlir.zero : !llvm.ptr
    %nn = llvm.icmp "eq" %nw, %nn_z : !llvm.ptr
    cf.cond_br %nn, ^oom, ^derive
  ^oom:
    return %enomem : i64
  ^derive:
    %wk = layout.load %sp, @quic_pn_space::@wkeys : !llvm.ptr -> !llvm.ptr
    %r = func.call @quic_keys_next(%nw, %wk) : (!llvm.ptr, !llvm.ptr) -> i64
    %rbad = arith.cmpi ne, %r, %c0 : i64
    cf.cond_br %rbad, ^nokeys, ^swap
  ^nokeys:
    // The current keys stay; the update can be tried again.
    func.call @quic_keys_clear(%nw) : (!llvm.ptr) -> ()
    llvm.call @free(%nw) : (!llvm.ptr) -> ()
    return %r : i64
  ^swap:
    func.call @quic_keys_clear(%wk) : (!llvm.ptr) -> ()
    llvm.call @free(%wk) : (!llvm.ptr) -> ()
    layout.store %nw, %sp, @quic_pn_space::@wkeys : !llvm.ptr, !llvm.ptr
    %nwp = arith.xori %wp, %c1 : i64
    layout.store %nwp, %c, @quic_conn::@wphase : i64, !llvm.ptr
    %npn = layout.load %sp, @quic_pn_space::@next_pn : !llvm.ptr -> i64
    layout.store %npn, %c, @quic_conn::@wphase_first_pn : i64, !llvm.ptr
    return %r : i64
  }
}
