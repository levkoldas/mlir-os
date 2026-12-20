// QUIC application interface (RFC 9000 §2-4, §10.2) over the connection
// layout of net/quic/conn.mlir.  Called from the connection's shard task
// only (net/quic/endpoint.mlir): inside the application callbacks, in a
// quic_ep_post call, or between quic_ep_poll calls of an endpoint the
// caller drives itself.
//
//   quic_stream_open(conn, bidi) -> sid | -11 (peer's MAX_STREAMS reached;
//       STREAMS_BLOCKED tells the peer)
//       | -12 | -22 (connection closing)
//   quic_stream_send(conn, sid, data, len, fin) -> bytes accepted (0..len)
//       | -22 (unknown sid, receive-only, finished or reset) | -104 (peer
//       sent STOP_SENDING) | -12.  Up to the free space of the stream's
//       256 KiB send buffer is accepted; when less than len is, the
//       application gets on_writable once space frees up.  fin = 1 ends the
//       stream after the accepted bytes when all of len was accepted.
//   quic_stream_send_span(conn, sid, ptr_out) -> n | -22 | -104 | -12:
//       zero-copy form of quic_stream_send: n contiguous free bytes of the
//       stream's send buffer start at *ptr_out (0: full, on_writable
//       follows; a wrapping buffer offers its rest on the next call)
//   quic_stream_send_commit(conn, sid, k, fin) -> k | -22: the first k
//       (<= n) bytes written at the span join the stream; fin = 1 ends it
//       after them
//   quic_stream_recv(conn, sid, buf, cap, fin_out) -> bytes | -22 | -104
//       (reset by the peer, reported once); *fin_out = 1 once the FIN is
//       consumed.  Reading returns flow-control credit (MAX_STREAM_DATA and
//       MAX_DATA once less than half of a window is left).
//   quic_stream_reset(conn, sid, code)          RESET_STREAM (§19.4)
//   quic_stream_stop_sending(conn, sid, code)   STOP_SENDING (§19.5);
//       further data on the stream is discarded
//   quic_stream_reset_code(conn, sid) -> the application error code of
//       the peer's RESET_STREAM | -1 (none received) | -22 (unknown sid)
//   quic_conn_close(conn, code, reason, len)    application close (0x1d)
//   quic_conn_set_app(conn, ptr); quic_conn_app(conn) -> ptr
//   quic_conn_alpn(conn, out_ptrptr) -> length of the negotiated ALPN
//   quic_conn_stat(conn, k) -> value | -22:
//       0 congestion window  1 bytes in flight  2 smoothed RTT ns
//       3 packets lost  4 packets sent  5 PTO expirations  6 key updates
//       (read-phase changes)  7 flow-control blocked frames sent
//       8 congestion events  9 persistent congestion  10 packets received
//       11 min RTT ns  12 stream bytes sent  13 state  14 datagrams sent
//       15 undecryptable packets dropped  16 ECN state (0 testing,
//       1 unknown, 2 capable, 3 failed)  17 ECT(0) packets received (1-RTT
//       space)  18 CE packets received (1-RTT)  19 CE congestion events
//       20 pacer delays  21 path switches (client migrations)  22 paths
//       validated  23 path validations failed  24 peer address changes
//       (server)  25 0-RTT (0 none, 1 offered, 2 accepted, 3 rejected)
//       26 0-RTT packets sent (client) / received (server)  27 stateless
//       reset received  28 Retry used  29 ECT(0)-marked packets
//       acknowledged  30 current path's socket slot  31 0-RTT stream bytes
//       sent again after a rejection (client)  32 STREAMS_BLOCKED frames
//       sent  33 DATAGRAM payloads received  34 DATAGRAM frames sent
//       35 received datagrams dropped (queue full)  36 the peer's
//       max_datagram_frame_size (0: it accepts no DATAGRAM frames)
//       37 congestion controller id (net/cc.mlir cc_name)
//       38 index of the endpoint shard that owns the connection
//       39 validated datagram size of the path (DPLPMTUD: 1200 until a
//       probe of more is acknowledged)  40 PMTU black holes detected
//   quic_conn_early(conn) -> 0-RTT state (as stat 25)
//   quic_conn_session(conn, out) -> 0 | -2   client: the last session
//       ticket as a TLS session record (@tls_session, net/tls) for
//       tls_config_set_session: resumption and 0-RTT; it carries the
//       server's transport parameters (RFC 9000 §7.4.1)
//   quic_conn_abort(conn)   the connection ends at once without telling the
//       peer (on_closed reports -ECANCELED); later packets from the peer
//       get stateless resets (RFC 9000 §10.3)
//   quic_stream_early(conn, sid) -> i1   data of the stream arrived in
//       0-RTT packets (server; RFC 8470 replay-safety decisions)
//   quic_stream_unacked(conn, sid) -> bytes written to the stream and not
//       yet acknowledged | -22 (unknown sid or no send half); while some
//       are, on_writable(sid) follows the next acknowledgment progress
//       (graceful shutdowns wait for their last frames, RFC 9114 §5.2)
//   quic_conn_datagram_send(conn, data, len) -> 0 | -22 (closing, or the
//       peer advertised no max_datagram_frame_size) | -90 (the DATAGRAM
//       frame would exceed the peer's max_datagram_frame_size, or len >
//       1100, what a 1200-byte 1-RTT packet holds beside a small ACK) |
//       -11 (8 datagrams already wait) | -12.  RFC 9221: the payload is
//       copied and goes out in the next 1-RTT packets, unreliably.
//   quic_conn_datagram_recv(conn, buf, cap) -> length | -11 (none queued)
//       | -90 (longer than cap: that datagram is discarded); the oldest
//       received DATAGRAM payload
module {
  func.func private @quic_st_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @quic_st_finish(!llvm.ptr)
  func.func private @quic_st_write_span(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @quic_st_commit(!llvm.ptr, i64)
  func.func private @quic_st_read(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @quic_st_send_done(!llvm.ptr) -> i1
  func.func private @quic_st_recv_done(!llvm.ptr) -> i1
  func.func private @qc_stream_find(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @qc_stream_consumed(!llvm.ptr, !llvm.ptr)
  func.func private @qc_stream_create(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @qc_closing(!llvm.ptr) -> i1
  func.func private @qc_close_local(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64)
  func.func private @tls_hs_alpn(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @tls_hs_session(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @qc_abort(!llvm.ptr)
  func.func private @cc_cwnd(!llvm.ptr) -> i64
  func.func private @cc_id(!llvm.ptr) -> i64
  func.func private @quic_varint_len(i64) -> i64
  func.func private @qc_dgq(!llvm.ptr) -> !llvm.ptr
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr

  // Stream sid when it exists and has the half named by `bit` (1 send,
  // 2 receive), else null.
  func.func private @half(%c: !llvm.ptr, %sid: i64, %bit: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %closing = func.call @qc_closing(%c) : (!llvm.ptr) -> i1
    %r = scf.if %closing -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      %s = func.call @qc_stream_find(%c, %sid) : (!llvm.ptr, i64) -> !llvm.ptr
      %n_z = llvm.mlir.zero : !llvm.ptr
      %n = llvm.icmp "eq" %s, %n_z : !llvm.ptr
      %r2 = scf.if %n -> (!llvm.ptr) {
        scf.yield %null : !llvm.ptr
      } else {
        %fl = layout.load %s, @quic_stream::@flags : !llvm.ptr -> i64
        %b = arith.andi %fl, %bit : i64
        %has = arith.cmpi ne, %b, %c0 : i64
        %r3 = llvm.select %has, %s, %null : i1, !llvm.ptr
        scf.yield %r3 : !llvm.ptr
      }
      scf.yield %r2 : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @quic_stream_open(%c: !llvm.ptr, %bidi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %eagain = arith.constant -11 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %closing = func.call @qc_closing(%c) : (!llvm.ptr) -> i1
    cf.cond_br %closing, ^inval, ^go
  ^inval:
    return %einval : i64
  ^go:
    %uni = arith.cmpi eq, %bidi, %c0 : i64
    %ly1 = layout.addr %c, @quic_conn::@local_uni_opened : !llvm.ptr
    %ly2 = layout.addr %c, @quic_conn::@local_bidi_opened : !llvm.ptr
    %ly3 = arith.select %uni, %ly1, %ly2 : !llvm.ptr
    %opened = llvm.load %ly3 : !llvm.ptr -> i64
    %ly4 = layout.addr %c, @quic_conn::@peer_max_uni : !llvm.ptr
    %ly5 = layout.addr %c, @quic_conn::@peer_max_bidi : !llvm.ptr
    %ly6 = arith.select %uni, %ly4, %ly5 : !llvm.ptr
    %limit = llvm.load %ly6 : !llvm.ptr -> i64
    %full = arith.cmpi sge, %opened, %limit : i64
    cf.cond_br %full, ^again, ^make
  ^again:
    // STREAMS_BLOCKED (RFC 9000 §4.6) tells the peer we wait for credit.
    %wb = layout.load %c, @quic_conn::@sb_wanted : !llvm.ptr -> i64
    %ubit = arith.select %uni, %c2, %c1 : i64
    %nwb = arith.ori %wb, %ubit : i64
    layout.store %nwb, %c, @quic_conn::@sb_wanted : i64, !llvm.ptr
    return %eagain : i64
  ^make:
    %srv = layout.load %c, @quic_conn::@is_server : !llvm.ptr -> i64
    %ub = arith.select %uni, %c2, %c0 : i64
    %base = arith.shli %opened, %c2 : i64
    %b1 = arith.ori %base, %srv : i64
    %sid = arith.ori %b1, %ub : i64
    %s = func.call @qc_stream_create(%c, %sid) : (!llvm.ptr, i64) -> !llvm.ptr
    %n_z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %s, %n_z : !llvm.ptr
    cf.cond_br %n, ^oom, ^ok
  ^oom:
    return %enomem : i64
  ^ok:
    %o1 = arith.addi %opened, %c1 : i64
    %ly7 = layout.addr %c, @quic_conn::@local_uni_opened : !llvm.ptr
    %ly8 = layout.addr %c, @quic_conn::@local_bidi_opened : !llvm.ptr
    %ly9 = arith.select %uni, %ly7, %ly8 : !llvm.ptr
    llvm.store %o1, %ly9 : i64, !llvm.ptr
    return %sid : i64
  }

  // The send half of sid when the application may still write to it:
  // (stream, 0) or (null, -22 unknown, receive-only, finished or reset |
  // -104 the peer sent STOP_SENDING).
  func.func private @writable(%c: !llvm.ptr, %sid: i64) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %ereset = arith.constant -104 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s = func.call @half(%c, %sid, %c1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %n = llvm.icmp "eq" %s, %null : !llvm.ptr
    cf.cond_br %n, ^ret(%null, %einval : !llvm.ptr, i64), ^state
  ^state:
    %stop = layout.load %s, @quic_stream::@stop_rcvd : !llvm.ptr -> i64
    %stopped = arith.cmpi ne, %stop, %c0 : i64
    cf.cond_br %stopped, ^ret(%null, %ereset : !llvm.ptr, i64), ^open
  ^open:
    %finished = layout.load %s, @quic_stream::@s_finished : !llvm.ptr -> i64
    %rst = layout.load %s, @quic_stream::@reset_state : !llvm.ptr -> i64
    %f1 = arith.cmpi ne, %finished, %c0 : i64
    %r1 = arith.cmpi ne, %rst, %c0 : i64
    %closed = arith.ori %f1, %r1 : i1
    cf.cond_br %closed, ^ret(%null, %einval : !llvm.ptr, i64), ^ret(%s, %c0 : !llvm.ptr, i64)
  ^ret(%rs: !llvm.ptr, %re: i64):
    return %rs, %re : !llvm.ptr, i64
  }

  func.func @quic_stream_send(%c: !llvm.ptr, %sid: i64, %data: !llvm.ptr, %len: i64, %fin: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %s, %e = func.call @writable(%c, %sid) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %bad = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %bad, ^out(%e : i64), ^write
  ^write:
    %w = func.call @quic_st_write(%s, %data, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %err = arith.cmpi slt, %w, %c0 : i64
    cf.cond_br %err, ^out(%w : i64), ^check
  ^check:
    %short = arith.cmpi slt, %w, %len : i64
    scf.if %short {
      layout.store %c1, %s, @quic_stream::@want_writable : i64, !llvm.ptr
    }
    %all = arith.cmpi eq, %w, %len : i64
    %wantfin = arith.cmpi ne, %fin, %c0 : i64
    %dofin = arith.andi %all, %wantfin : i1
    scf.if %dofin {
      func.call @quic_st_finish(%s) : (!llvm.ptr) -> ()
    }
    cf.br ^out(%w : i64)
  ^out(%r: i64):
    return %r : i64
  }

  func.func @quic_stream_send_span(%c: !llvm.ptr, %sid: i64, %ptrp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %s, %e = func.call @writable(%c, %sid) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %bad = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %bad, ^out(%e : i64), ^span
  ^span:
    %n = func.call @quic_st_write_span(%s, %ptrp) : (!llvm.ptr, !llvm.ptr) -> i64
    %full = arith.cmpi eq, %n, %c0 : i64
    scf.if %full {
      layout.store %c1, %s, @quic_stream::@want_writable : i64, !llvm.ptr
    }
    cf.br ^out(%n : i64)
  ^out(%r: i64):
    return %r : i64
  }

  func.func @quic_stream_send_commit(%c: !llvm.ptr, %sid: i64, %k: i64, %fin: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %s, %e = func.call @writable(%c, %sid) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %bad = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %bad, ^out(%e : i64), ^commit
  ^commit:
    func.call @quic_st_commit(%s, %k) : (!llvm.ptr, i64) -> ()
    %wantfin = arith.cmpi ne, %fin, %c0 : i64
    scf.if %wantfin {
      func.call @quic_st_finish(%s) : (!llvm.ptr) -> ()
    }
    cf.br ^out(%k : i64)
  ^out(%r: i64):
    return %r : i64
  }

  func.func @quic_stream_recv(%c: !llvm.ptr, %sid: i64, %buf: !llvm.ptr, %cap: i64, %finp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    llvm.store %c0, %finp : i64, !llvm.ptr
    %s = func.call @half(%c, %sid, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %n_z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %s, %n_z : !llvm.ptr
    cf.cond_br %n, ^inval, ^read
  ^inval:
    return %einval : i64
  ^read:
    %r = func.call @quic_st_read(%s, %buf, %cap, %finp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    func.call @qc_stream_consumed(%c, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    return %r : i64
  }

  func.func @quic_stream_reset(%c: !llvm.ptr, %sid: i64, %code: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t = arith.constant true
    %s = func.call @half(%c, %sid, %c1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %n_z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %s, %n_z : !llvm.ptr
    %have = arith.xori %n, %t : i1
    scf.if %have {
      %rst = layout.load %s, @quic_stream::@reset_state : !llvm.ptr -> i64
      %none = arith.cmpi eq, %rst, %c0 : i64
      %done = func.call @quic_st_send_done(%s) : (!llvm.ptr) -> i1
      %open = arith.xori %done, %t : i1
      %go = arith.andi %none, %open : i1
      scf.if %go {
        layout.store %c1, %s, @quic_stream::@reset_state : i64, !llvm.ptr
        layout.store %code, %s, @quic_stream::@reset_code : i64, !llvm.ptr
      }
    }
    return
  }

  func.func @quic_stream_stop_sending(%c: !llvm.ptr, %sid: i64, %code: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %t = arith.constant true
    %s = func.call @half(%c, %sid, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %n_z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %s, %n_z : !llvm.ptr
    %have = arith.xori %n, %t : i1
    scf.if %have {
      %stp = layout.load %s, @quic_stream::@stop_state : !llvm.ptr -> i64
      %none = arith.cmpi eq, %stp, %c0 : i64
      %done = func.call @quic_st_recv_done(%s) : (!llvm.ptr) -> i1
      %open = arith.xori %done, %t : i1
      %go = arith.andi %none, %open : i1
      scf.if %go {
        layout.store %code, %s, @quic_stream::@stop_code : i64, !llvm.ptr
        layout.store %c1, %s, @quic_stream::@stop_state : i64, !llvm.ptr
        // What arrived but was not read is discarded: consumed.
        func.call @qc_stream_consumed(%c, %s) : (!llvm.ptr, !llvm.ptr) -> ()
      }
    }
    return
  }

  func.func @quic_conn_close(%c: !llvm.ptr, %code: i64, %reason: !llvm.ptr, %rlen: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    func.call @qc_close_local(%c, %code, %c0, %c1, %reason, %rlen) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
    return
  }

  func.func @quic_conn_set_app(%c: !llvm.ptr, %p: !llvm.ptr) {
    %q = layout.addr %c, @quic_conn::@app : !llvm.ptr
    llvm.store %p, %q : !llvm.ptr, !llvm.ptr
    return
  }

  func.func @quic_conn_app(%c: !llvm.ptr) -> !llvm.ptr {
    %p = layout.load %c, @quic_conn::@app : !llvm.ptr -> !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func @quic_conn_alpn(%c: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %hs = layout.load %c, @quic_conn::@tls : !llvm.ptr -> !llvm.ptr
    %n = func.call @tls_hs_alpn(%hs, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    return %n : i64
  }

  // Statistic k (see quic_conn_stat above) or -22.
  func.func @quic_conn_stat(%c: !llvm.ptr, %k: i64) -> i64 {
    %einval = arith.constant -22 : i64
    %ki = arith.index_cast %k : i64 to index
    %v = scf.index_switch %ki -> i64
    case 0 {
      %cc = layout.addr %c, @quic_conn::@cc : !llvm.ptr
      %w = func.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
      scf.yield %w : i64
    }
    case 1 {
      %x = layout.load %c, @quic_conn::@in_flight : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 2 {
      %x = layout.load %c, @quic_conn::@rtt_smoothed : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 3 {
      %x = layout.load %c, @quic_conn::@pkts_lost : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 4 {
      %x = layout.load %c, @quic_conn::@pkts_sent : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 5 {
      %x = layout.load %c, @quic_conn::@ptos : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 6 {
      %x = layout.load %c, @quic_conn::@key_updates : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 7 {
      %x = layout.load %c, @quic_conn::@blocked_sent : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 8 {
      %x = layout.load %c, @quic_conn::@cong_events : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 9 {
      %x = layout.load %c, @quic_conn::@persistent_cong : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 10 {
      %x = layout.load %c, @quic_conn::@pkts_rcvd : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 11 {
      %x = layout.load %c, @quic_conn::@rtt_min : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 12 {
      %x = layout.load %c, @quic_conn::@stream_bytes_sent : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 13 {
      %x = layout.load %c, @quic_conn::@state : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 14 {
      %x = layout.load %c, @quic_conn::@dgrams_sent : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 15 {
      %x = layout.load %c, @quic_conn::@undecryptable : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 16 {
      %x = layout.load %c, @quic_conn::@ecn_state : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 17 {
      %two = arith.constant 2 : i64
      %e = layout.addr %c, @quic_conn::@ecn_rcvd[%two] : !llvm.ptr
      %x = layout.load %e, @quic_ecn_cnt::@ect0 : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 18 {
      %two = arith.constant 2 : i64
      %e = layout.addr %c, @quic_conn::@ecn_rcvd[%two] : !llvm.ptr
      %x = layout.load %e, @quic_ecn_cnt::@ce : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 19 {
      %x = layout.load %c, @quic_conn::@ce_events : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 20 {
      %x = layout.load %c, @quic_conn::@pace_delays : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 21 {
      %x = layout.load %c, @quic_conn::@path_switches : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 22 {
      %x = layout.load %c, @quic_conn::@paths_validated : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 23 {
      %x = layout.load %c, @quic_conn::@validation_failures : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 24 {
      %x = layout.load %c, @quic_conn::@peer_moves : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 25 {
      %x = layout.load %c, @quic_conn::@zrtt : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 26 {
      %x = layout.load %c, @quic_conn::@zrtt_packets : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 27 {
      %x = layout.load %c, @quic_conn::@reset_rcvd : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 28 {
      %x = layout.load %c, @quic_conn::@retry : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 29 {
      %x = layout.load %c, @quic_conn::@ect0_acked : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 30 {
      %x = layout.load %c, @quic_conn::@sock_slot : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 31 {
      %x = layout.load %c, @quic_conn::@zrtt_rewound : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 32 {
      %x = layout.load %c, @quic_conn::@streams_blocked_sent : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 33 {
      %x = layout.load %c, @quic_conn::@dgrams_rcvd : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 34 {
      %x = layout.load %c, @quic_conn::@dgram_frames_sent : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 35 {
      %x = layout.load %c, @quic_conn::@dgrams_dropped : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 36 {
      %x = layout.load %c, @quic_conn::@peer_dgram : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 37 {
      %cc = layout.addr %c, @quic_conn::@cc : !llvm.ptr
      %x = func.call @cc_id(%cc) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 38 {
      %sh = layout.load %c, @quic_conn::@shard : !llvm.ptr -> !llvm.ptr
      %x = layout.load %sh, @quic_shard::@index : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 39 {
      %x = layout.load %c, @quic_conn::@max_dgram : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    case 40 {
      %x = layout.load %c, @quic_conn::@pmtu_black_holes : !llvm.ptr -> i64
      scf.yield %x : i64
    }
    default {
      scf.yield %einval : i64
    }
    return %v : i64
  }

  func.func @quic_conn_session(%c: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %hs = layout.load %c, @quic_conn::@tls : !llvm.ptr -> !llvm.ptr
    %r = func.call @tls_hs_session(%hs, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @quic_conn_abort(%c: !llvm.ptr) {
    func.call @qc_abort(%c) : (!llvm.ptr) -> ()
    return
  }

  func.func @quic_conn_early(%c: !llvm.ptr) -> i64 {
    %v = layout.load %c, @quic_conn::@zrtt : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @quic_stream_early(%c: !llvm.ptr, %sid: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %s = func.call @qc_stream_find(%c, %sid) : (!llvm.ptr, i64) -> !llvm.ptr
    %n_z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %s, %n_z : !llvm.ptr
    %r = scf.if %n -> (i1) {
      %f = arith.constant false
      scf.yield %f : i1
    } else {
      %fl = layout.load %s, @quic_stream::@flags : !llvm.ptr -> i64
      %b = arith.andi %fl, %c8 : i64
      %e = arith.cmpi ne, %b, %c0 : i64
      scf.yield %e : i1
    }
    return %r : i1
  }

  func.func @quic_stream_unacked(%c: !llvm.ptr, %sid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %s = func.call @half(%c, %sid, %c1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %n_z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %s, %n_z : !llvm.ptr
    cf.cond_br %n, ^inval, ^count
  ^inval:
    return %einval : i64
  ^count:
    %base = layout.load %s, @quic_stream::@s_base : !llvm.ptr -> i64
    %end = layout.load %s, @quic_stream::@s_end : !llvm.ptr -> i64
    %left = arith.subi %end, %base : i64
    %some = arith.cmpi sgt, %left, %c0 : i64
    scf.if %some {
      layout.store %c1, %s, @quic_stream::@want_writable : i64, !llvm.ptr
    }
    return %left : i64
  }

  //===-- DATAGRAM (RFC 9221) -------------------------------------------===//
  // Rings of @quic_dgq (net/quic/conn_frames.mlir); O(len) copies.

  func.func @quic_conn_datagram_send(%c: !llvm.ptr, %data: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %maxlen = arith.constant 1100 : i64
    %eagain = arith.constant -11 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %emsgsize = arith.constant -90 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %closing = func.call @qc_closing(%c) : (!llvm.ptr) -> i1
    %peer = layout.load %c, @quic_conn::@peer_dgram : !llvm.ptr -> i64
    %nopeer = arith.cmpi eq, %peer, %c0 : i64
    %neg = arith.cmpi slt, %len, %c0 : i64
    %b0 = arith.ori %closing, %nopeer : i1
    %bad = arith.ori %b0, %neg : i1
    cf.cond_br %bad, ^ret(%einval : i64), ^size
  ^size:
    %vl = func.call @quic_varint_len(%len) : (i64) -> i64
    %f0 = arith.addi %vl, %len : i64
    %fsize = arith.addi %f0, %c1 : i64
    %over = arith.cmpi sgt, %fsize, %peer : i64
    %long = arith.cmpi sgt, %len, %maxlen : i64
    %big = arith.ori %over, %long : i1
    cf.cond_br %big, ^ret(%emsgsize : i64), ^queue
  ^queue:
    %q = func.call @qc_dgq(%c) : (!llvm.ptr) -> !llvm.ptr
    %qn = llvm.icmp "eq" %q, %null : !llvm.ptr
    cf.cond_br %qn, ^ret(%enomem : i64), ^room
  ^room:
    %cnt = layout.load %q, @quic_dgq::@tx_count : !llvm.ptr -> i64
    %full = arith.cmpi sge, %cnt, %c8 : i64
    cf.cond_br %full, ^ret(%eagain : i64), ^copy
  ^copy:
    %sz = arith.maxsi %len, %c1 : i64
    %d = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
    %dn = llvm.icmp "eq" %d, %null : !llvm.ptr
    cf.cond_br %dn, ^ret(%enomem : i64), ^store
  ^store:
    %m = llvm.call @memcpy(%d, %data, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %head = layout.load %q, @quic_dgq::@tx_head : !llvm.ptr -> i64
    %at0 = arith.addi %head, %cnt : i64
    %at = arith.andi %at0, %c7 : i64
    layout.store %d, %q, @quic_dgq::@tx[%at] : !llvm.ptr, !llvm.ptr
    layout.store %len, %q, @quic_dgq::@tx_len[%at] : i64, !llvm.ptr
    %cnt1 = arith.addi %cnt, %c1 : i64
    layout.store %cnt1, %q, @quic_dgq::@tx_count : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @quic_conn_datagram_recv(%c: !llvm.ptr, %buf: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %eagain = arith.constant -11 : i64
    %emsgsize = arith.constant -90 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %q = layout.load %c, @quic_conn::@dgq : !llvm.ptr -> !llvm.ptr
    %qn = llvm.icmp "eq" %q, %null : !llvm.ptr
    cf.cond_br %qn, ^ret(%eagain : i64), ^count
  ^count:
    %cnt = layout.load %q, @quic_dgq::@rx_count : !llvm.ptr -> i64
    %empty = arith.cmpi eq, %cnt, %c0 : i64
    cf.cond_br %empty, ^ret(%eagain : i64), ^take
  ^take:
    %head = layout.load %q, @quic_dgq::@rx_head : !llvm.ptr -> i64
    %d = layout.load %q, @quic_dgq::@rx[%head] : !llvm.ptr -> !llvm.ptr
    %len = layout.load %q, @quic_dgq::@rx_len[%head] : !llvm.ptr -> i64
    %fits = arith.cmpi sle, %len, %cap : i64
    scf.if %fits {
      %m = llvm.call @memcpy(%buf, %d, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    layout.store %null, %q, @quic_dgq::@rx[%head] : !llvm.ptr, !llvm.ptr
    %h1 = arith.addi %head, %c1 : i64
    %h2 = arith.andi %h1, %c7 : i64
    layout.store %h2, %q, @quic_dgq::@rx_head : i64, !llvm.ptr
    %cnt1 = arith.subi %cnt, %c1 : i64
    layout.store %cnt1, %q, @quic_dgq::@rx_count : i64, !llvm.ptr
    %r = arith.select %fits, %len, %emsgsize : i64
    cf.br ^ret(%r : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  func.func @quic_stream_reset_code(%c: !llvm.ptr, %sid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %s = func.call @qc_stream_find(%c, %sid) : (!llvm.ptr, i64) -> !llvm.ptr
    %n_z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %s, %n_z : !llvm.ptr
    cf.cond_br %n, ^ret(%einval : i64), ^code
  ^code:
    %rr = layout.load %s, @quic_stream::@reset_rcvd : !llvm.ptr -> i64
    %code = layout.load %s, @quic_stream::@reset_rcvd_code : !llvm.ptr -> i64
    %got = arith.cmpi ne, %rr, %c0 : i64
    %v = arith.select %got, %code, %cm1 : i64
    cf.br ^ret(%v : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
