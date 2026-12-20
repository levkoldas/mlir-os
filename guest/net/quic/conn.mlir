// QUIC v1 connection (RFC 9000, RFC 9001): lifecycle, TLS 1.3 handshake
// glue, transport parameters, connection IDs, stream table, timers and
// application events.  The packet receive path is net/quic/recv.mlir,
// packet assembly net/quic/send.mlir, loss detection and congestion
// control net/quic/recovery.mlir, the UDP endpoint net/quic/endpoint.mlir;
// they share the connection layout below.  A connection belongs to one
// shard of one endpoint and is only touched from that shard's task, so
// nothing here locks; endpoint-wide state goes through the endpoint's
// synchronised helpers (quic_ep_count, quic_ep_cfg_lock, the token cache).
// Every connection ID it issues comes from quic_ep_conn_cid (QUIC-LB
// plaintext encoding of the shard, net/quic/endpoint.mlir).
//
// Handshake (RFC 9001 §4).  The TLS state machine (net/tls/hs_*.mlir)
// runs in QUIC mode: its handshake bytes go into the CRYPTO stream of the
// packet number space of their encryption level (Initial 0, Handshake 2,
// 1-RTT 3 -> spaces 0, 1, 2) and the traffic secrets it installs become
// packet protection keys (net/quic/packet.mlir).  Initial keys come from
// the client's first Destination Connection ID (§5.2).  The handshake is
// complete when TLS has verified both Finished messages; the server then
// confirms it at once and sends HANDSHAKE_DONE, the client confirms it on
// HANDSHAKE_DONE (§4.1.2).  Initial keys are dropped when the client first
// sends, and the server first receives, a Handshake packet; Handshake
// keys when the handshake is confirmed (§4.9).  TLS errors close the
// connection with CRYPTO_ERROR 0x100 + alert (§4.8).  Each connection uses
// a reference to the endpoint's TLS configuration snapshot
// (quic_ep_tls_cfg); its handshake carries the transport parameters
// (tls_hs_set_quic).
//
// Transport parameters (RFC 9000 §18): we send max_idle_timeout,
// max_udp_payload_size 1472, initial_max_data, the three
// initial_max_stream_data values (the stream window), initial_max_streams
// bidi/uni, active_connection_id_limit 4, initial_source_connection_id
// and, as server, original_destination_connection_id, stateless_reset_token
// for our first ID, retry_source_connection_id after a Retry and
// preferred_address when the endpoint offers one, and
// max_datagram_frame_size (RFC 9221 §3) when the endpoint accepts DATAGRAM
// frames (quic_ep_set_datagram); ack_delay_exponent and
// max_ack_delay keep their defaults (3, 25 ms).  The peer's are checked
// (§7.3 connection ID authentication including retry_source_connection_id,
// §18.2 value ranges, duplicates, server-only parameters) and fail the
// handshake with TRANSPORT_PARAMETER_ERROR.
//
// Address validation (§8): a server connection created from a valid Retry
// or NEW_TOKEN token starts validated; otherwise the 3x anti-amplification
// limit holds until a Handshake packet arrives.  A client accepts one
// Retry before any other server packet (integrity tag, RFC 9001 §5.8, and a
// non-empty token): it moves to the Retry's connection ID, derives new
// Initial keys, resends its Initial data (and 0-RTT data) with the token,
// without treating the discarded packets as lost for congestion control
// (RFC 9002 §6.3).  A server sends one NEW_TOKEN once the handshake is
// confirmed; a client stores received tokens with the endpoint.
//
// 0-RTT (RFC 9001 §4.6, RFC 9000 §7.4.1).  A client whose TLS session
// allows early data gets the 0-RTT write key from TLS right after its
// ClientHello and applies the remembered transport parameters of the
// server (flow-control and stream limits, idle timeout, datagram size,
// connection ID limit; never ack_delay_exponent, max_ack_delay, connection
// IDs, preferred_address or the reset token).  Application data sent
// before the 1-RTT keys go into 0-RTT packets (application packet number
// space).  When the server accepts, it must not have lowered the
// remembered limits (else PROTOCOL_VIOLATION); when it rejects, every
// 0-RTT packet is treated as lost without congestion response, the data
// goes out again in 1-RTT packets and stream limits follow the new
// parameters: the send side of every local stream is rewound, so the
// 0-RTT data counts again against the new stream and connection
// flow-control limits, and streams beyond the new MAX_STREAMS wait (with
// STREAMS_BLOCKED, §19.14) until the server raises it.  A server that accepts
// early data reads 0-RTT packets with the 0-RTT key (frames ACK, CRYPTO,
// NEW_TOKEN, HANDSHAKE_DONE, PATH_RESPONSE and RETIRE_CONNECTION_ID are a
// PROTOCOL_VIOLATION there, §12.4), marks the streams they carry as early
// (quic_stream_early, for RFC 8470 handling) and drops the key three PTOs
// after its first 1-RTT packet (RFC 9001 §4.9.3).
//
// Closing (§10): an application or transport error sends CONNECTION_CLOSE
// and enters the closing state, a received CONNECTION_CLOSE the draining
// state; both last three PTOs before the connection is freed.  The idle
// timeout (§10.1) is min(ours, peer's), at least three PTOs, and closes
// silently.
//
// Application events (@quic_app, see quic_ep_new): after every
// receive or timer event the endpoint calls qc_dispatch, which reports
// on_established once, on_readable / on_writable for streams whose events
// fired, and on_closed once when the connection starts closing or
// draining (the application must not use the connection afterwards).
//
// Connection layout: @quic_conn (guest/layout/quic_conn.mlir).
//
// Exported to the other QUIC modules:
//   qc_new(shard, is_server, rxi, dcid, dl, scid, sl, token_info) -> conn |
//       null   the owning @quic_shard (its endpoint and connection IDs);
//       rxi: the path (@quic_rxi);
//       server: dcid/scid of the client's Initial and the opened token
//       (@quic_token_info, null without a valid one); client: ignored
//   qc_set_token(conn, token, len) -> 0 | -12     client Initial token
//   qc_on_datagram(conn, rxi)           per-path byte accounting
//   qc_reset_check(conn, dgram, len) -> i1   stateless reset detection
//   qc_migrate(conn, slot) -> 0 | err   client migration onto a socket
//   qc_release_sockets(conn) / qc_owned_sockets(conn) -> slot mask
//   qc_path_challenge(conn, data8) / qc_path_response(conn, data8)
//   qc_rx_path(conn) -> 0 current | 1 alternative | 2 new
//   qc_peer_moved(conn, rxi, dcid_seq, now)   server: non-probing packet
//       from another path
//   qc_cid_seq(conn, cid, len) -> sequence number of our ID (-1 original)
//   qc_new_token_rx(conn, token, len)   client: NEW_TOKEN received
//   qc_free(conn)
//   qc_crypto_input(conn, space)        CRYPTO bytes -> TLS
//   qc_fail(conn, code, frame_type)     transport error: close
//   qc_drain(conn, code, app)           peer's CONNECTION_CLOSE
//   qc_abort(conn)                      endpoint shutdown (closed at once)
//   qc_close_local(conn, code, ftype, app, reason, len)
//   qc_closing(conn) -> i1              state >= closing
//   qc_stream_find(conn, sid) -> s | null
//   qc_stream_peer(conn, sid, sending: i1) -> s | null (null: closed
//       stream, or a stream error was raised -- see qc_closing)
//   qc_new_cid(conn, seq, rpt, cid, len, token) / qc_retire_cid(conn, seq)
//   qc_peer_cid(conn, len_out) -> ptr   destination ID to send to
//   qc_match_odcid(conn, cid, len) -> i1  the client's original DCID
//   qc_cids_link(conn, map) -> 0 | -12 / qc_cids_unlink(conn)  our IDs
//       enter / leave the shard's ID map (u64 hashmap -> conn)
//   qc_frame_acked / qc_frame_lost(conn, space, kind, a, b, c)
//   qc_confirm(conn)                    handshake confirmed
//   qc_next_timeout(conn) -> ns | max;  qc_on_timeout(conn, now)
//   qc_dispatch(conn)                   application events, stream GC
//   qc_state(conn) -> state
//   qc_dgq(conn) -> @quic_dgq | null     DATAGRAM queues (allocated once)
//   qc_dgram_rx(conn, data, len)         a received DATAGRAM payload
// Sent-frame kinds (qc_frame_*): 1 CRYPTO (off, len)  2 STREAM (sid, off,
// len | fin << 62)  3 MAX_DATA  4 MAX_STREAM_DATA (sid)  5 MAX_STREAMS (0
// bidi, 1 uni)  6 HANDSHAKE_DONE  7 NEW_CONNECTION_ID (slot)
// 8 RETIRE_CONNECTION_ID (seq)  9 RESET_STREAM (sid)  10 STOP_SENDING (sid)
// 12 frames that are never repeated (PING, *_BLOCKED, PATH_CHALLENGE,
// PATH_RESPONSE)  13 NEW_TOKEN  14 a PMTU probe (its size).
//
// This part (net/quic/conn.mlir): helpers, transport parameters, TLS
// glue, lifecycle, handshake progress, closing, timers and application
// events.  Connection IDs, paths and migration are
// net/quic/conn_paths.mlir; DATAGRAM queues, the stream table and sent
// frames acknowledged or lost net/quic/conn_frames.mlir.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @tm_len(!llvm.ptr) -> i64
  llvm.func @tm_val(!llvm.ptr, i64) -> i64
  llvm.func @tm_del_at(!llvm.ptr, i64)
  llvm.func @tm_clear(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @rng_bytes(!llvm.ptr, i64)
  llvm.func @ct_wipe(!llvm.ptr, i64)
  llvm.func @monotonic_ns() -> i64
  func.func private @quic_ep_tls_cfg(!llvm.ptr) -> !llvm.ptr
  func.func private @quic_st_rewind(!llvm.ptr, i64) -> i64
  func.func private @tls_config_free(!llvm.ptr)
  func.func private @tls_hs_set_quic(!llvm.ptr, !llvm.ptr, i64)
  func.func private @tls_hs_new(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @tls_hs_free(!llvm.ptr)
  func.func private @tls_hs_start(!llvm.ptr) -> i64
  func.func private @tls_hs_input(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @tls_hs_done(!llvm.ptr) -> i64
  func.func private @tls_hs_peer_tp(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @tls_err_alert(i64) -> i64
  func.func private @quic_keys_init(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @quic_keys_next(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @quic_keys_clear(!llvm.ptr)
  func.func private @quic_initial_keys(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @quic_varint_put(!llvm.ptr, i64) -> i64
  func.func private @quic_varint_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @quic_varint_len(i64) -> i64
  func.func private @rt_new(i64, i64) -> !llvm.ptr
  func.func private @rt_free(!llvm.ptr)
  func.func private @quic_st_new(i64, i64, i64, i64, i64, i64) -> !llvm.ptr
  func.func private @quic_st_free(!llvm.ptr)
  func.func private @quic_st_read(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @quic_st_send_done(!llvm.ptr) -> i1
  func.func private @quic_st_recv_done(!llvm.ptr) -> i1
  func.func private @qr_init(!llvm.ptr)
  func.func private @qr_pto_ns(!llvm.ptr) -> i64
  func.func private @qc_chal_new(!llvm.ptr) -> !llvm.ptr
  func.func private @qr_discard_space(!llvm.ptr, i64)
  func.func private @qr_on_timeout(!llvm.ptr, i64)
  func.func private @qr_requeue(!llvm.ptr, i64, i1)
  func.func private @quic_ep_reset_token(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr)
  func.func private @quic_ep_conn_cid(!llvm.ptr, !llvm.ptr)
  func.func private @quic_ep_count(!llvm.ptr, i64)
  func.func private @quic_ep_cfg_lock(!llvm.ptr)
  func.func private @quic_ep_cfg_unlock(!llvm.ptr)
  func.func private @tls_hs_early(!llvm.ptr) -> i64
  func.func private @tls_hs_early_tp(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @net_addr4() -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  func.func private @quic_st_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @qc_our_slot(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @qc_peer_slot(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @qc_issue_cids(!llvm.ptr)
  func.func private @qc_new_cid(!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @qc_path_failed(!llvm.ptr)
  func.func private @qc_probe_preferred(!llvm.ptr, i64)

  //===-- helpers ----------------------------------------------------------===//

  func.func @qc_free_if(%p: !llvm.ptr) {
    %n_z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %p, %n_z : !llvm.ptr
    %t = arith.constant true
    %ok = arith.xori %n, %t : i1
    scf.if %ok {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }
  func.func @qc_space(%c: !llvm.ptr, %s: i64) -> !llvm.ptr {
    %p = layout.addr %c, @quic_conn::@spaces[%s] : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func @qc_same(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %z = arith.cmpi eq, %n, %c0 : i64
    %r = scf.if %z -> (i1) {
      %t = arith.constant true
      scf.yield %t : i1
    } else {
      %m = llvm.call @memcmp(%a, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z32 = arith.constant 0 : i32
      %e = arith.cmpi eq, %m, %z32 : i32
      scf.yield %e : i1
    }
    return %r : i1
  }
  // Wipes and frees a keys object (null allowed).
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

  func.func @qc_state(%c: !llvm.ptr) -> i64 {
    %v = layout.load %c, @quic_conn::@state : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @qc_closing(%c: !llvm.ptr) -> i1 {
    %c3 = arith.constant 3 : i64
    %s = func.call @qc_state(%c) : (!llvm.ptr) -> i64
    %r = arith.cmpi sge, %s, %c3 : i64
    return %r : i1
  }

  //===-- transport parameters ---------------------------------------------===//

  func.func private @tp_int(%p: !llvm.ptr, %id: i64, %v: i64) -> i64 {
    %a = func.call @quic_varint_put(%p, %id) : (!llvm.ptr, i64) -> i64
    %l = func.call @quic_varint_len(%v) : (i64) -> i64
    %p1 = llvm.getelementptr %p[%a] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = func.call @quic_varint_put(%p1, %l) : (!llvm.ptr, i64) -> i64
    %ab = arith.addi %a, %b : i64
    %p2 = llvm.getelementptr %p[%ab] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %d = func.call @quic_varint_put(%p2, %v) : (!llvm.ptr, i64) -> i64
    %t = arith.addi %ab, %d : i64
    return %t : i64
  }
  func.func private @tp_bytes(%p: !llvm.ptr, %id: i64, %src: !llvm.ptr, %n: i64) -> i64 {
    %a = func.call @quic_varint_put(%p, %id) : (!llvm.ptr, i64) -> i64
    %p1 = llvm.getelementptr %p[%a] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = func.call @quic_varint_put(%p1, %n) : (!llvm.ptr, i64) -> i64
    %ab = arith.addi %a, %b : i64
    %p2 = llvm.getelementptr %p[%ab] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m = llvm.call @memcpy(%p2, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %t = arith.addi %ab, %n : i64
    return %t : i64
  }

  // Our transport parameters into @quic_conn::@tp (length in @tp_len).
  func.func private @build_tp(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %tp = layout.addr %c, @quic_conn::@tp : !llvm.ptr
    %srv = layout.load %c, @quic_conn::@is_server : !llvm.ptr -> i64
    %issrv = arith.cmpi ne, %srv, %c0 : i64
    // Server: original_destination_connection_id, stateless_reset_token of
    // our first ID and, after a Retry, retry_source_connection_id.
    %n0 = scf.if %issrv -> (i64) {
      %od = layout.addr %c, @quic_conn::@sodcid : !llvm.ptr
      %odl = layout.load %c, @quic_conn::@sodcid_len : !llvm.ptr -> i64
      %a = func.call @tp_bytes(%tp, %c0, %od, %odl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %p1 = llvm.getelementptr %tp[%a] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ly2 = arith.constant 0 : i64
      %ly1 = layout.addr %c, @quic_conn::@our_cids[%ly2] : !llvm.ptr
      %tok = layout.addr %ly1, @quic_our_cid::@reset_token : !llvm.ptr
      %b = func.call @tp_bytes(%p1, %c2, %tok, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ab = arith.addi %a, %b : i64
      %retried = layout.load %c, @quic_conn::@retry : !llvm.ptr -> i64
      %isr = arith.cmpi ne, %retried, %c0 : i64
      %n = scf.if %isr -> (i64) {
        %p2 = llvm.getelementptr %tp[%ab] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %rs = layout.addr %c, @quic_conn::@retry_scid : !llvm.ptr
        %rl = layout.load %c, @quic_conn::@retry_scid_len : !llvm.ptr -> i64
        %id16 = arith.constant 16 : i64
        %x = func.call @tp_bytes(%p2, %id16, %rs, %rl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %t = arith.addi %ab, %x : i64
        scf.yield %t : i64
      } else {
        scf.yield %ab : i64
      }
      scf.yield %n : i64
    } else {
      scf.yield %c0 : i64
    }
    %idle = layout.load %c, @quic_conn::@idle_ms : !llvm.ptr -> i64
    %win = layout.load %c, @quic_conn::@max_data : !llvm.ptr -> i64
    %swin = layout.load %c, @quic_conn::@stream_window : !llvm.ptr -> i64
    %mb = layout.load %c, @quic_conn::@max_bidi : !llvm.ptr -> i64
    %mu = layout.load %c, @quic_conn::@max_uni : !llvm.ptr -> i64
    %id1 = arith.constant 1 : i64
    %id3 = arith.constant 3 : i64
    %id4 = arith.constant 4 : i64
    %id5 = arith.constant 5 : i64
    %id6 = arith.constant 6 : i64
    %id7 = arith.constant 7 : i64
    %id8 = arith.constant 8 : i64
    %id9 = arith.constant 9 : i64
    %id14 = arith.constant 14 : i64
    %id15 = arith.constant 15 : i64
    %v1472 = arith.constant 1472 : i64
    %v4 = arith.constant 4 : i64
    %p1 = llvm.getelementptr %tp[%n0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a1 = func.call @tp_int(%p1, %id1, %idle) : (!llvm.ptr, i64, i64) -> i64
    %n1 = arith.addi %n0, %a1 : i64
    %p2 = llvm.getelementptr %tp[%n1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a2 = func.call @tp_int(%p2, %id3, %v1472) : (!llvm.ptr, i64, i64) -> i64
    %n2 = arith.addi %n1, %a2 : i64
    %p3 = llvm.getelementptr %tp[%n2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a3 = func.call @tp_int(%p3, %id4, %win) : (!llvm.ptr, i64, i64) -> i64
    %n3 = arith.addi %n2, %a3 : i64
    %p4 = llvm.getelementptr %tp[%n3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a4 = func.call @tp_int(%p4, %id5, %swin) : (!llvm.ptr, i64, i64) -> i64
    %n4 = arith.addi %n3, %a4 : i64
    %p5 = llvm.getelementptr %tp[%n4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a5 = func.call @tp_int(%p5, %id6, %swin) : (!llvm.ptr, i64, i64) -> i64
    %n5 = arith.addi %n4, %a5 : i64
    %p6 = llvm.getelementptr %tp[%n5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a6 = func.call @tp_int(%p6, %id7, %swin) : (!llvm.ptr, i64, i64) -> i64
    %n6 = arith.addi %n5, %a6 : i64
    %p7 = llvm.getelementptr %tp[%n6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a7 = func.call @tp_int(%p7, %id8, %mb) : (!llvm.ptr, i64, i64) -> i64
    %n7 = arith.addi %n6, %a7 : i64
    %p8 = llvm.getelementptr %tp[%n7] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a8 = func.call @tp_int(%p8, %id9, %mu) : (!llvm.ptr, i64, i64) -> i64
    %n8 = arith.addi %n7, %a8 : i64
    %p9 = llvm.getelementptr %tp[%n8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a9 = func.call @tp_int(%p9, %id14, %v4) : (!llvm.ptr, i64, i64) -> i64
    %n9 = arith.addi %n8, %a9 : i64
    %p11 = llvm.getelementptr %tp[%n9] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ly4 = arith.constant 0 : i64
    %ly3 = layout.addr %c, @quic_conn::@our_cids[%ly4] : !llvm.ptr
    %cid = layout.addr %ly3, @quic_our_cid::@id : !llvm.ptr
    %a11 = func.call @tp_bytes(%p11, %id15, %cid, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %n10 = arith.addi %n9, %a11 : i64
    // max_datagram_frame_size (RFC 9221 §3) when the endpoint accepts
    // DATAGRAM frames.
    %dgl = layout.load %c, @quic_conn::@dgram_local : !llvm.ptr -> i64
    %hasdg = arith.cmpi sgt, %dgl, %c0 : i64
    %n11 = scf.if %hasdg -> (i64) {
      %pdg = llvm.getelementptr %tp[%n10] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %id32 = arith.constant 32 : i64
      %adg = func.call @tp_int(%pdg, %id32, %dgl) : (!llvm.ptr, i64, i64) -> i64
      %t = arith.addi %n10, %adg : i64
      scf.yield %t : i64
    } else {
      scf.yield %n10 : i64
    }
    // preferred_address (§18.2): our IPv4 address and the endpoint's
    // second port, no IPv6 address, our ID of sequence 1 with its token.
    %ep = layout.load %c, @quic_conn::@ep : !llvm.ptr -> !llvm.ptr
    %pslot = layout.load %ep, @quic_endpoint::@pref_slot : !llvm.ptr -> i64
    %haspref0 = arith.cmpi sge, %pslot, %c0 : i64
    %haspref = arith.andi %haspref0, %issrv : i1
    %n12 = scf.if %haspref -> (i64) {
      %v = llvm.alloca %c1 x !llvm.array<49 x i8> : (i64) -> !llvm.ptr
      %z8 = arith.constant 0 : i8
      %c49 = arith.constant 49 : i64
      %m = llvm.call @memset(%v, %z8, %c49) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %a4v = llvm.call @net_addr4() : () -> i64
      func.call @put_be(%v, %c0, %a4v, %v4) : (!llvm.ptr, i64, i64, i64) -> ()
      %pp = layout.load %ep, @quic_endpoint::@pref_port : !llvm.ptr -> i64
      func.call @put_be(%v, %v4, %pp, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
      %c24 = arith.constant 24 : i64
      func.call @put_be(%v, %c24, %c8, %c1) : (!llvm.ptr, i64, i64, i64) -> ()
      %vc = llvm.getelementptr %v[25] : (!llvm.ptr) -> !llvm.ptr, i8
      %ly6 = arith.constant 1 : i64
      %ly5 = layout.addr %c, @quic_conn::@our_cids[%ly6] : !llvm.ptr
      %s1id = layout.addr %ly5, @quic_our_cid::@id : !llvm.ptr
      %m2 = llvm.call @memcpy(%vc, %s1id, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %vt = llvm.getelementptr %v[33] : (!llvm.ptr) -> !llvm.ptr, i8
      %ly8 = arith.constant 1 : i64
      %ly7 = layout.addr %c, @quic_conn::@our_cids[%ly8] : !llvm.ptr
      %s1tk = layout.addr %ly7, @quic_our_cid::@reset_token : !llvm.ptr
      %m3 = llvm.call @memcpy(%vt, %s1tk, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %p12 = llvm.getelementptr %tp[%n11] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %id13 = arith.constant 13 : i64
      %x = func.call @tp_bytes(%p12, %id13, %v, %c49) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %t = arith.addi %n11, %x : i64
      scf.yield %t : i64
    } else {
      scf.yield %n11 : i64
    }
    layout.store %n12, %c, @quic_conn::@tp_len : i64, !llvm.ptr
    return
  }

  // Big-endian n-byte value at p + off.
  func.func private @put_be(%p: !llvm.ptr, %off: i64, %v: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %k0 = arith.subi %n, %i : i64
      %k = arith.subi %k0, %c1 : i64
      %sh = arith.muli %k, %c8 : i64
      %b = arith.shrui %v, %sh : i64
      %b8 = arith.trunci %b : i64 to i8
      %o = arith.addi %off, %i : i64
      %q = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b8, %q : i8, !llvm.ptr
    }
    return
  }
  func.func private @get_be(%p: !llvm.ptr, %off: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%v = %c0) -> (i64) : i64 {
      %o = arith.addi %off, %i : i64
      %q = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %q : !llvm.ptr -> i8
      %bv = arith.extui %b : i8 to i64
      %s = arith.shli %v, %c8 : i64
      %v2 = arith.ori %s, %bv : i64
      scf.yield %v2 : i64
    }
    return %r : i64
  }

  // Integer parameter value: a varint filling exactly len bytes, else -1.
  func.func private @tp_val(%p: !llvm.ptr, %len: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %v = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %n = func.call @quic_varint_get(%p, %len, %v) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %exact = arith.cmpi eq, %n, %len : i64
    %x = llvm.load %v : !llvm.ptr -> i64
    %r = arith.select %exact, %x, %m1 : i64
    return %r : i64
  }

  // One peer transport parameter; returns false when it is invalid.  got
  // collects bit 0 original_destination_connection_id, bit 1
  // initial_source_connection_id, bit 2 retry_source_connection_id.  rem:
  // remembered parameters of a resumed session (RFC 9000 §7.4.1): only the
  // ones a 0-RTT client may apply are stored, the rest are skipped.
  func.func private @tp_one(%c: !llvm.ptr, %id: i64, %v: !llvm.ptr, %len: i64, %got: !llvm.ptr, %rem: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %t = arith.constant true
    %f = arith.constant false
    %srv = layout.load %c, @quic_conn::@is_server : !llvm.ptr -> i64
    %issrv = arith.cmpi ne, %srv, %c0 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %isint0 = arith.cmpi eq, %id, %c1 : i64
    %c3 = arith.constant 3 : i64
    %ge3 = arith.cmpi sge, %id, %c3 : i64
    %le11 = arith.cmpi sle, %id, %c11 : i64
    %is14 = arith.cmpi eq, %id, %c14 : i64
    %c32 = arith.constant 32 : i64
    %is32 = arith.cmpi eq, %id, %c32 : i64
    %range = arith.andi %ge3, %le11 : i1
    %int1 = arith.ori %isint0, %range : i1
    %int2 = arith.ori %int1, %is14 : i1
    %isint = arith.ori %int2, %is32 : i1
    cf.cond_br %isint, ^int, ^bytes
  ^int:
    %x = func.call @tp_val(%v, %len) : (!llvm.ptr, i64) -> i64
    %neg = arith.cmpi slt, %x, %c0 : i64
    cf.cond_br %neg, ^bad, ^intok
  ^intok:
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c20 = arith.constant 20 : i64
    %c1200 = arith.constant 1200 : i64
    %c16384 = arith.constant 16384 : i64
    %s60 = arith.constant 1152921504606846976 : i64
    %e1 = arith.cmpi eq, %id, %c1 : i64
    %e3 = arith.cmpi eq, %id, %c3 : i64
    %e4 = arith.cmpi eq, %id, %c4 : i64
    %e5 = arith.cmpi eq, %id, %c5 : i64
    %e6 = arith.cmpi eq, %id, %c6 : i64
    %e7 = arith.cmpi eq, %id, %c7 : i64
    %e8 = arith.cmpi eq, %id, %c8 : i64
    %e9 = arith.cmpi eq, %id, %c9 : i64
    %e10 = arith.cmpi eq, %id, %c10 : i64
    %e11 = arith.cmpi eq, %id, %c11 : i64
    scf.if %e1 {
      layout.store %x, %c, @quic_conn::@peer_idle_ms : i64, !llvm.ptr
    }
    scf.if %e3 {
      layout.store %x, %c, @quic_conn::@peer_max_udp : i64, !llvm.ptr
    }
    scf.if %e4 {
      layout.store %x, %c, @quic_conn::@peer_max_data : i64, !llvm.ptr
    }
    scf.if %e5 {
      layout.store %x, %c, @quic_conn::@peer_msd_bidi_local : i64, !llvm.ptr
    }
    scf.if %e6 {
      layout.store %x, %c, @quic_conn::@peer_msd_bidi_remote : i64, !llvm.ptr
    }
    scf.if %e7 {
      layout.store %x, %c, @quic_conn::@peer_msd_uni : i64, !llvm.ptr
    }
    scf.if %e8 {
      layout.store %x, %c, @quic_conn::@peer_max_bidi : i64, !llvm.ptr
    }
    scf.if %e9 {
      layout.store %x, %c, @quic_conn::@peer_max_uni : i64, !llvm.ptr
    }
    // ack_delay_exponent and max_ack_delay are never remembered.
    %live = arith.xori %rem, %t : i1
    %s10 = arith.andi %e10, %live : i1
    %s11 = arith.andi %e11, %live : i1
    scf.if %s10 {
      layout.store %x, %c, @quic_conn::@peer_ack_delay_exp : i64, !llvm.ptr
    }
    scf.if %s11 {
      layout.store %x, %c, @quic_conn::@peer_max_ack_delay : i64, !llvm.ptr
    }
    scf.if %is14 {
      layout.store %x, %c, @quic_conn::@peer_cid_limit : i64, !llvm.ptr
    }
    scf.if %is32 {
      layout.store %x, %c, @quic_conn::@peer_dgram : i64, !llvm.ptr
    }
    %b3 = arith.cmpi slt, %x, %c1200 : i64
    %bad3 = arith.andi %e3, %b3 : i1
    %b8 = arith.cmpi ugt, %x, %s60 : i64
    %e89 = arith.ori %e8, %e9 : i1
    %bad8 = arith.andi %e89, %b8 : i1
    %b10 = arith.cmpi sgt, %x, %c20 : i64
    %bad10 = arith.andi %e10, %b10 : i1
    %b11 = arith.cmpi sge, %x, %c16384 : i64
    %bad11 = arith.andi %e11, %b11 : i1
    %b14 = arith.cmpi slt, %x, %c2 : i64
    %bad14 = arith.andi %is14, %b14 : i1
    %x1 = arith.ori %bad3, %bad8 : i1
    %x2 = arith.ori %x1, %bad10 : i1
    %x3 = arith.ori %x2, %bad11 : i1
    %x4 = arith.ori %x3, %bad14 : i1
    %ok = arith.xori %x4, %t : i1
    return %ok : i1
  ^bytes:
    %i0 = arith.cmpi eq, %id, %c0 : i64
    %i2 = arith.cmpi eq, %id, %c2 : i64
    %i12 = arith.cmpi eq, %id, %c12 : i64
    %i13 = arith.cmpi eq, %id, %c13 : i64
    %i15 = arith.cmpi eq, %id, %c15 : i64
    %i16 = arith.cmpi eq, %id, %c16 : i64
    // disable_active_migration (empty) is remembered too.
    cf.cond_br %i12, ^dam, ^remq
  ^dam:
    %ne0 = arith.cmpi ne, %len, %c0 : i64
    cf.cond_br %ne0, ^bad, ^damset
  ^damset:
    layout.store %c1, %c, @quic_conn::@peer_no_migration : i64, !llvm.ptr
    return %t : i1
  ^remq:
    cf.cond_br %rem, ^other, ^srvonly_q
  ^srvonly_q:
    // Server-only parameters sent by a client (§18.2).
    %so0 = arith.ori %i0, %i2 : i1
    %so1 = arith.ori %so0, %i13 : i1
    %so2 = arith.ori %so1, %i16 : i1
    %srvonly = arith.andi %so2, %issrv : i1
    cf.cond_br %srvonly, ^bad, ^b2
  ^b2:
    %ne16 = arith.cmpi ne, %len, %c16 : i64
    %bad2 = arith.andi %i2, %ne16 : i1
    cf.cond_br %bad2, ^bad, ^b3
  ^b3:
    cf.cond_br %i0, ^odcid, ^b4
  ^odcid:
    %odl = layout.load %c, @quic_conn::@odcid_len : !llvm.ptr -> i64
    %od = layout.addr %c, @quic_conn::@odcid : !llvm.ptr
    %le = arith.cmpi eq, %odl, %len : i64
    cf.cond_br %le, ^odcmp, ^bad
  ^odcmp:
    %sm = func.call @qc_same(%od, %v, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    cf.cond_br %sm, ^odok, ^bad
  ^odok:
    func.call @got_bit(%got, %c1) : (!llvm.ptr, i64) -> ()
    return %t : i1
  ^b4:
    cf.cond_br %i15, ^iscid, ^b5
  ^iscid:
    %pl = layout.load %c, @quic_conn::@peer_iscid_len : !llvm.ptr -> i64
    %ps = layout.addr %c, @quic_conn::@peer_iscid : !llvm.ptr
    %le2 = arith.cmpi eq, %pl, %len : i64
    cf.cond_br %le2, ^iscmp, ^bad
  ^iscmp:
    %sm2 = func.call @qc_same(%ps, %v, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    cf.cond_br %sm2, ^isok, ^bad
  ^isok:
    func.call @got_bit(%got, %c2) : (!llvm.ptr, i64) -> ()
    return %t : i1
  ^b5:
    cf.cond_br %i16, ^rscid, ^b6
  ^rscid:
    // retry_source_connection_id must match the Retry we accepted (§7.3).
    %retried = layout.load %c, @quic_conn::@retry : !llvm.ptr -> i64
    %rl = layout.load %c, @quic_conn::@retry_scid_len : !llvm.ptr -> i64
    %isr = arith.cmpi ne, %retried, %c0 : i64
    %rlm = arith.cmpi eq, %rl, %len : i64
    %rok0 = arith.andi %isr, %rlm : i1
    cf.cond_br %rok0, ^rscmp, ^bad
  ^rscmp:
    %rs = layout.addr %c, @quic_conn::@retry_scid : !llvm.ptr
    %sm3 = func.call @qc_same(%rs, %v, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    cf.cond_br %sm3, ^rsok, ^bad
  ^rsok:
    func.call @got_bit(%got, %c4) : (!llvm.ptr, i64) -> ()
    return %t : i1
  ^b6:
    cf.cond_br %i2, ^token, ^b7
  ^token:
    // stateless_reset_token of the server's first ID (sequence 0).
    %sl0 = func.call @qc_peer_slot(%c, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %tk = layout.addr %sl0, @quic_peer_cid::@reset_token : !llvm.ptr
    %m = llvm.call @memcpy(%tk, %v, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %c1, %sl0, @quic_peer_cid::@token_known : i64, !llvm.ptr
    return %t : i1
  ^b7:
    cf.cond_br %i13, ^pref, ^other
  ^pref:
    %r = func.call @tp_preferred(%c, %v, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    return %r : i1
  ^other:
    return %t : i1
  ^bad:
    return %f : i1
  }

  func.func private @got_bit(%got: !llvm.ptr, %b: i64) {
    %g0 = llvm.load %got : !llvm.ptr -> i64
    %g1 = arith.ori %g0, %b : i64
    llvm.store %g1, %got : i64, !llvm.ptr
    return
  }

  // preferred_address (§18.2, §9.6): IPv4 address/port, IPv6 address/port,
  // connection ID (1-20 bytes, sequence 1) and its reset token.  The IPv4
  // address is used when present, else the IPv6 one.
  func.func private @tp_preferred(%c: !llvm.ptr, %v: !llvm.ptr, %len: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c22 = arith.constant 22 : i64
    %c24 = arith.constant 24 : i64
    %c41 = arith.constant 41 : i64
    %t = arith.constant true
    %f = arith.constant false
    %short = arith.cmpi slt, %len, %c41 : i64
    cf.cond_br %short, ^bad, ^cid
  ^cid:
    %cl = func.call @get_be(%v, %c24, %c1) : (!llvm.ptr, i64, i64) -> i64
    %clz = arith.cmpi slt, %cl, %c1 : i64
    %clb = arith.cmpi sgt, %cl, %c20 : i64
    %want = arith.addi %c41, %cl : i64
    %lenb = arith.cmpi ne, %len, %want : i64
    %b1 = arith.ori %clz, %clb : i1
    %b2 = arith.ori %b1, %lenb : i1
    cf.cond_br %b2, ^bad, ^addr
  ^addr:
    %a4 = func.call @get_be(%v, %c0, %c4) : (!llvm.ptr, i64, i64) -> i64
    %p4 = func.call @get_be(%v, %c4, %c2) : (!llvm.ptr, i64, i64) -> i64
    %p6 = func.call @get_be(%v, %c22, %c2) : (!llvm.ptr, i64, i64) -> i64
    %v6 = llvm.getelementptr %v[6] : (!llvm.ptr) -> !llvm.ptr, i8
    %dst = layout.addr %c, @quic_conn::@pref_addr : !llvm.ptr
    %has4a = arith.cmpi ne, %a4, %c0 : i64
    %has4p = arith.cmpi ne, %p4, %c0 : i64
    %has4 = arith.andi %has4a, %has4p : i1
    %has6 = arith.cmpi ne, %p6, %c0 : i64
    %any = arith.ori %has4, %has6 : i1
    scf.if %has4 {
      llvm.call @ipa_set4(%dst, %a4) : (!llvm.ptr, i64) -> ()
    } else {
      %m = llvm.call @memcpy(%dst, %v6, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    %port = arith.select %has4, %p4, %p6 : i64
    layout.store %port, %c, @quic_conn::@pref_port : i64, !llvm.ptr
    %cid = llvm.getelementptr %v[25] : (!llvm.ptr) -> !llvm.ptr, i8
    %to = arith.addi %c24, %c1 : i64
    %to2 = arith.addi %to, %cl : i64
    %tok = llvm.getelementptr %v[%to2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %e = func.call @qc_new_cid(%c, %c1, %c0, %cid, %cl, %tok) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %eok = arith.cmpi eq, %e, %c0 : i64
    %good = arith.andi %eok, %any : i1
    scf.if %good {
      layout.store %c1, %c, @quic_conn::@pref_present : i64, !llvm.ptr
    }
    return %good : i1
  ^bad:
    return %f : i1
  }

  // Parses and checks transport parameters p[0..n); false = invalid.
  // rem: the remembered parameters of a resumed session (no connection
  // ID checks, see tp_one).
  // Integer parameters whose default is 0: max_idle_timeout, initial_max_data,
  // initial_max_stream_data_{bidi_local,bidi_remote,uni},
  // initial_max_streams_{bidi,uni}.
  func.func private @parse_tp(%c: !llvm.ptr, %p: !llvm.ptr, %n: i64, %rem: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c25 = arith.constant 25 : i64
    %c63 = arith.constant 63 : i64
    %t = arith.constant true
    %f = arith.constant false
    %maxudp = arith.constant 65527 : i64
    // Defaults for absent parameters (§18.2); they also replace the
    // remembered values a 0-RTT attempt used (§7.4.1).
    layout.store %c0, %c, @quic_conn::@peer_idle_ms : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@peer_max_data : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@peer_msd_bidi_local : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@peer_msd_bidi_remote : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@peer_msd_uni : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@peer_max_bidi : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@peer_max_uni : i64, !llvm.ptr
    layout.store %maxudp, %c, @quic_conn::@peer_max_udp : i64, !llvm.ptr
    layout.store %c3, %c, @quic_conn::@peer_ack_delay_exp : i64, !llvm.ptr
    layout.store %c2, %c, @quic_conn::@peer_cid_limit : i64, !llvm.ptr
    layout.store %c25, %c, @quic_conn::@peer_max_ack_delay : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@peer_dgram : i64, !llvm.ptr
    %got = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %tmp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %got : i64, !llvm.ptr
    // (pos, seen, ok)
    %res:3 = scf.while (%pos = %c0, %seen = %c0, %ok = %t) : (i64, i64, i1) -> (i64, i64, i1) {
      %more = arith.cmpi slt, %pos, %n : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %pos, %seen, %ok : i64, i64, i1
    } do {
    ^bb0(%pos: i64, %seen: i64, %ok: i1):
      %left = arith.subi %n, %pos : i64
      %q = llvm.getelementptr %p[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %a = func.call @quic_varint_get(%q, %left, %tmp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %id = llvm.load %tmp : !llvm.ptr -> i64
      %pos1 = arith.addi %pos, %a : i64
      %left1 = arith.subi %n, %pos1 : i64
      %q1 = llvm.getelementptr %p[%pos1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = func.call @quic_varint_get(%q1, %left1, %tmp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %len = llvm.load %tmp : !llvm.ptr -> i64
      %pos2 = arith.addi %pos1, %b : i64
      %end = arith.addi %pos2, %len : i64
      %abad = arith.cmpi slt, %a, %c0 : i64
      %bbad = arith.cmpi slt, %b, %c0 : i64
      %ebad = arith.cmpi sgt, %end, %n : i64
      %ab = arith.ori %abad, %bbad : i1
      %hdrbad = arith.ori %ab, %ebad : i1
      %r:2 = scf.if %hdrbad -> (i64, i1) {
        scf.yield %seen, %f : i64, i1
      } else {
        %small = arith.cmpi ult, %id, %c63 : i64
        %sh = arith.select %small, %id, %c63 : i64
        %bit0 = arith.shli %c1, %sh : i64
        %bit = arith.select %small, %bit0, %c0 : i64
        %dupb = arith.andi %seen, %bit : i64
        %dup = arith.cmpi ne, %dupb, %c0 : i64
        %nseen = arith.ori %seen, %bit : i64
        %v = llvm.getelementptr %p[%pos2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %one = scf.if %dup -> (i1) {
          scf.yield %f : i1
        } else {
          %o = func.call @tp_one(%c, %id, %v, %len, %got, %rem) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i1) -> i1
          scf.yield %o : i1
        }
        scf.yield %nseen, %one : i64, i1
      }
      scf.yield %end, %r#0, %r#1 : i64, i64, i1
    }
    %g = llvm.load %got : !llvm.ptr -> i64
    %srv = layout.load %c, @quic_conn::@is_server : !llvm.ptr -> i64
    %issrv = arith.cmpi ne, %srv, %c0 : i64
    %retried = layout.load %c, @quic_conn::@retry : !llvm.ptr -> i64
    %isr = arith.cmpi ne, %retried, %c0 : i64
    %rbit = arith.select %isr, %c4, %c0 : i64
    %cneed = arith.ori %c3, %rbit : i64
    %need = arith.select %issrv, %c2, %cneed : i64
    %have = arith.andi %g, %c4 : i64
    %extra = arith.cmpi ne, %have, %rbit : i64
    %hn = arith.andi %g, %need : i64
    %all0 = arith.cmpi eq, %hn, %need : i64
    %cl = arith.xori %issrv, %t : i1
    %xbad = arith.andi %cl, %extra : i1
    %nxbad = arith.xori %xbad, %t : i1
    %all = arith.andi %all0, %nxbad : i1
    %all_or_rem = arith.ori %all, %rem : i1
    %valid = arith.andi %res#2, %all_or_rem : i1
    return %valid : i1
  }

  // The peer's parameters from TLS; false = invalid.
  func.func private @parse_peer_tp(%c: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %f = arith.constant false
    %hs = layout.load %c, @quic_conn::@tls : !llvm.ptr -> !llvm.ptr
    %pp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %n = func.call @tls_hs_peer_tp(%hs, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %p = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %v = func.call @parse_tp(%c, %p, %n, %f) : (!llvm.ptr, !llvm.ptr, i64, i1) -> i1
    layout.store %c1, %c, @quic_conn::@peer_params_rcvd : i64, !llvm.ptr
    return %v : i1
  }

  //===-- TLS glue ---------------------------------------------------------===//

  // TLS encryption level -> packet number space (-1 for 0-RTT/unknown).
  func.func private @level_space(%level: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %m1 = arith.constant -1 : i64
    %l0 = arith.cmpi eq, %level, %c0 : i64
    %l2 = arith.cmpi eq, %level, %c2 : i64
    %l3 = arith.cmpi eq, %level, %c3 : i64
    %a = arith.select %l3, %c2, %m1 : i64
    %b = arith.select %l2, %c1, %a : i64
    %r = arith.select %l0, %c0, %b : i64
    return %r : i64
  }

  // 0-RTT key (TLS level 1): a client's write key right after its
  // ClientHello offered early data, a server's read key when it accepts.
  func.func private @zrtt_secret(%c: !llvm.ptr, %dir: i64, %suite: i64, %secret: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %size = layout.size @quic_keys
    %enomem = arith.constant -12 : i64
    %k = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %kn_z = llvm.mlir.zero : !llvm.ptr
    %kn = llvm.icmp "eq" %k, %kn_z : !llvm.ptr
    cf.cond_br %kn, ^oom, ^init
  ^oom:
    return %enomem : i64
  ^init:
    %r = func.call @quic_keys_init(%k, %suite, %secret) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %rb = arith.cmpi ne, %r, %c0 : i64
    cf.cond_br %rb, ^kfail, ^store
  ^kfail:
    func.call @drop_keys(%k) : (!llvm.ptr) -> ()
    return %r : i64
  ^store:
    %old = layout.load %c, @quic_conn::@zrtt_keys : !llvm.ptr -> !llvm.ptr
    func.call @drop_keys(%old) : (!llvm.ptr) -> ()
    layout.store %k, %c, @quic_conn::@zrtt_keys : !llvm.ptr, !llvm.ptr
    %srv = layout.load %c, @quic_conn::@is_server : !llvm.ptr -> i64
    %issrv = arith.cmpi ne, %srv, %c0 : i64
    %st = arith.select %issrv, %c2, %c1 : i64
    layout.store %st, %c, @quic_conn::@zrtt : i64, !llvm.ptr
    scf.if %issrv {
      %ep = layout.load %c, @quic_conn::@ep : !llvm.ptr -> !llvm.ptr
      %k11 = arith.constant 11 : i64
      func.call @quic_ep_count(%ep, %k11) : (!llvm.ptr, i64) -> ()
    }
    return %c0 : i64
  }

  func.func private @conn_secret(%c: !llvm.ptr, %level: i64, %dir: i64, %suite: i64, %secret: !llvm.ptr, %hl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1l = arith.constant 1 : i64
    %iszrtt = arith.cmpi eq, %level, %c1l : i64
    cf.cond_br %iszrtt, ^zrtt, ^levels
  ^zrtt:
    %zr = func.call @zrtt_secret(%c, %dir, %suite, %secret) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    return %zr : i64
  ^levels:
    %c2 = arith.constant 2 : i64
    %size = layout.size @quic_keys
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %s = func.call @level_space(%level) : (i64) -> i64
    %bad = arith.cmpi slt, %s, %c0 : i64
    cf.cond_br %bad, ^inval, ^alloc
  ^inval:
    return %einval : i64
  ^alloc:
    %k = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %kn_z = llvm.mlir.zero : !llvm.ptr
    %kn = llvm.icmp "eq" %k, %kn_z : !llvm.ptr
    cf.cond_br %kn, ^oom, ^init
  ^oom:
    return %enomem : i64
  ^init:
    %r = func.call @quic_keys_init(%k, %suite, %secret) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %rb = arith.cmpi ne, %r, %c0 : i64
    cf.cond_br %rb, ^kfail, ^store
  ^kfail:
    func.call @drop_keys(%k) : (!llvm.ptr) -> ()
    return %r : i64
  ^store:
    %sp = func.call @qc_space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %isread = arith.cmpi eq, %dir, %c0 : i64
    %rk = layout.addr %sp, @quic_pn_space::@rkeys : !llvm.ptr
    %wk = layout.addr %sp, @quic_pn_space::@wkeys : !llvm.ptr
    %slotp = arith.select %isread, %rk, %wk : !llvm.ptr
    %old = llvm.load %slotp : !llvm.ptr -> !llvm.ptr
    func.call @drop_keys(%old) : (!llvm.ptr) -> ()
    llvm.store %k, %slotp : !llvm.ptr, !llvm.ptr
    %app = arith.cmpi eq, %s, %c2 : i64
    // The client's 0-RTT key is done once 1-RTT keys exist (RFC 9001
    // §4.9.3).
    %t1 = arith.constant true
    %iswrite = arith.xori %isread, %t1 : i1
    %appwrite0 = arith.andi %app, %iswrite : i1
    %srvw = layout.load %c, @quic_conn::@is_server : !llvm.ptr -> i64
    %cliw = arith.cmpi eq, %srvw, %c0 : i64
    %appwrite = arith.andi %appwrite0, %cliw : i1
    scf.if %appwrite {
      %zk = layout.load %c, @quic_conn::@zrtt_keys : !llvm.ptr -> !llvm.ptr
      func.call @drop_keys(%zk) : (!llvm.ptr) -> ()
      %nul = llvm.mlir.zero : !llvm.ptr
      layout.store %nul, %c, @quic_conn::@zrtt_keys : !llvm.ptr, !llvm.ptr
    }
    %appread = arith.andi %app, %isread : i1
    cf.cond_br %appread, ^next, ^done
  ^next:
    // Next-phase read keys for a peer-initiated key update (RFC 9001 §6).
    %nk = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %nn_z = llvm.mlir.zero : !llvm.ptr
    %nn = llvm.icmp "eq" %nk, %nn_z : !llvm.ptr
    cf.cond_br %nn, ^oom, ^derive
  ^derive:
    %r2 = func.call @quic_keys_next(%nk, %k) : (!llvm.ptr, !llvm.ptr) -> i64
    %r2bad = arith.cmpi ne, %r2, %c0 : i64
    cf.cond_br %r2bad, ^nextfail, ^nextok
  ^nextfail:
    func.call @drop_keys(%nk) : (!llvm.ptr) -> ()
    return %r2 : i64
  ^nextok:
    %oldn = layout.load %c, @quic_conn::@next_rkeys : !llvm.ptr -> !llvm.ptr
    func.call @drop_keys(%oldn) : (!llvm.ptr) -> ()
    layout.store %nk, %c, @quic_conn::@next_rkeys : !llvm.ptr, !llvm.ptr
    return %c0 : i64
  ^done:
    return %c0 : i64
  }

  func.func private @conn_emit(%c: !llvm.ptr, %level: i64, %data: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %s = func.call @level_space(%level) : (i64) -> i64
    %bad = arith.cmpi slt, %s, %c0 : i64
    cf.cond_br %bad, ^inval, ^write
  ^inval:
    return %einval : i64
  ^write:
    %sp = func.call @qc_space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %st = layout.load %sp, @quic_pn_space::@crypto : !llvm.ptr -> !llvm.ptr
    %n = func.call @quic_st_write(%st, %data, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %n, %len : i64
    %r = arith.select %ok, %c0, %enomem : i64
    return %r : i64
  }

  //===-- lifecycle --------------------------------------------------------===//

  func.func @qc_new(%sh: !llvm.ptr, %srv: i64, %rxi: !llvm.ptr, %dcid: !llvm.ptr, %dl: i64, %scid: !llvm.ptr, %sl: i64, %tinfo: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %m1 = arith.constant -1 : i64
    %ssz = layout.size @quic_sent
    %true0 = arith.constant true
    %size = layout.size @quic_conn
    %null = llvm.mlir.zero : !llvm.ptr
    %c = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %cn_z = llvm.mlir.zero : !llvm.ptr
    %cn = llvm.icmp "eq" %c, %cn_z : !llvm.ptr
    cf.cond_br %cn, ^none, ^init
  ^none:
    return %null : !llvm.ptr
  ^init:
    %ep = layout.load %sh, @quic_shard::@ep : !llvm.ptr -> !llvm.ptr
    layout.store %ep, %c, @quic_conn::@ep : !llvm.ptr, !llvm.ptr
    layout.store %sh, %c, @quic_conn::@shard : !llvm.ptr, !llvm.ptr
    layout.store %srv, %c, @quic_conn::@is_server : i64, !llvm.ptr
    %pa = layout.addr %c, @quic_conn::@peer_addr : !llvm.ptr
    %peer = layout.addr %rxi, @quic_rxi::@addr : !llvm.ptr
    %m0 = llvm.call @memcpy(%pa, %peer, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %port = layout.load %rxi, @quic_rxi::@port : !llvm.ptr -> i64
    layout.store %port, %c, @quic_conn::@peer_port : i64, !llvm.ptr
    %sock = layout.load %rxi, @quic_rxi::@slot : !llvm.ptr -> i64
    layout.store %sock, %c, @quic_conn::@sock_slot : i64, !llvm.ptr
    layout.store %m1, %c, @quic_conn::@alt_peer_slot : i64, !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    layout.store %now, %c, @quic_conn::@now : i64, !llvm.ptr
    layout.store %now, %c, @quic_conn::@last_activity : i64, !llvm.ptr
    // Connection IDs: our slot 0 (seq 0) and the peer's slot 0.
    %c4 = arith.constant 4 : i64
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      layout.store %m1, %c, @quic_conn::@peer_retired[%i] : i64, !llvm.ptr
    }
    scf.for %i = %c1 to %c4 step %c1 : i64 {
      %ours = layout.addr %c, @quic_conn::@our_cids[%i] : !llvm.ptr
      layout.store %m1, %ours, @quic_our_cid::@seq : i64, !llvm.ptr
      %theirs = layout.addr %c, @quic_conn::@peer_cids[%i] : !llvm.ptr
      layout.store %m1, %theirs, @quic_peer_cid::@seq : i64, !llvm.ptr
    }
    %ly13 = arith.constant 0 : i64
    %ly12 = layout.addr %c, @quic_conn::@our_cids[%ly13] : !llvm.ptr
    %ourid = layout.addr %ly12, @quic_our_cid::@id : !llvm.ptr
    func.call @quic_ep_conn_cid(%c, %ourid) : (!llvm.ptr, !llvm.ptr) -> ()
    %ly15 = arith.constant 0 : i64
    %ly14 = layout.addr %c, @quic_conn::@our_cids[%ly15] : !llvm.ptr
    %tok = layout.addr %ly14, @quic_our_cid::@reset_token : !llvm.ptr
    func.call @quic_ep_reset_token(%ep, %ourid, %c8, %tok) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    layout.store %c1, %c, @quic_conn::@next_seq : i64, !llvm.ptr
    %od = layout.addr %c, @quic_conn::@odcid : !llvm.ptr
    %ly17 = arith.constant 0 : i64
    %ly16 = layout.addr %c, @quic_conn::@peer_cids[%ly17] : !llvm.ptr
    %pcid = layout.addr %ly16, @quic_peer_cid::@id : !llvm.ptr
    %issrv = arith.cmpi ne, %srv, %c0 : i64
    scf.if %issrv {
      %m1a = llvm.call @memcpy(%od, %dcid, %dl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      layout.store %dl, %c, @quic_conn::@odcid_len : i64, !llvm.ptr
      %m1b = llvm.call @memcpy(%pcid, %scid, %sl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %ly19 = arith.constant 0 : i64
      %ly18 = layout.addr %c, @quic_conn::@peer_cids[%ly19] : !llvm.ptr
      layout.store %sl, %ly18, @quic_peer_cid::@len : i64, !llvm.ptr
      %ps = layout.addr %c, @quic_conn::@peer_iscid : !llvm.ptr
      %m1c = llvm.call @memcpy(%ps, %scid, %sl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      layout.store %sl, %c, @quic_conn::@peer_iscid_len : i64, !llvm.ptr
      // original_destination_connection_id: the client's first DCID, which
      // a Retry token carries (§7.3).
      %todc = layout.addr %c, @quic_conn::@sodcid : !llvm.ptr
      %hast_z = llvm.mlir.zero : !llvm.ptr
      %hast = llvm.icmp "eq" %tinfo, %hast_z : !llvm.ptr
      %valid = arith.xori %hast, %true0 : i1
      %kind = scf.if %valid -> (i64) {
        %k = layout.load %tinfo, @quic_token_info::@kind : !llvm.ptr -> i64
        scf.yield %k : i64
      } else {
        scf.yield %m1 : i64
      }
      %isretry = arith.cmpi eq, %kind, %c0 : i64
      scf.if %isretry {
        %tol = layout.load %tinfo, @quic_token_info::@odl : !llvm.ptr -> i64
        %tod = layout.addr %tinfo, @quic_token_info::@odcid : !llvm.ptr
        %mx = llvm.call @memcpy(%todc, %tod, %tol) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        layout.store %tol, %c, @quic_conn::@sodcid_len : i64, !llvm.ptr
        layout.store %c1, %c, @quic_conn::@retry : i64, !llvm.ptr
        %trl = layout.load %tinfo, @quic_token_info::@rl : !llvm.ptr -> i64
        %trs = layout.addr %tinfo, @quic_token_info::@rscid : !llvm.ptr
        %rsd = layout.addr %c, @quic_conn::@retry_scid : !llvm.ptr
        %my = llvm.call @memcpy(%rsd, %trs, %trl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        layout.store %trl, %c, @quic_conn::@retry_scid_len : i64, !llvm.ptr
      } else {
        %mz = llvm.call @memcpy(%todc, %dcid, %dl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        layout.store %dl, %c, @quic_conn::@sodcid_len : i64, !llvm.ptr
      }
      // A valid token validated the client's address (§8.1).
      scf.if %valid {
        layout.store %c1, %c, @quic_conn::@validated : i64, !llvm.ptr
      }
      // preferred_address: our ID of sequence 1 travels in the transport
      // parameters, not in NEW_CONNECTION_ID (§5.1.1).
      %pslot = layout.load %ep, @quic_endpoint::@pref_slot : !llvm.ptr -> i64
      %haspref = arith.cmpi sge, %pslot, %c0 : i64
      scf.if %haspref {
        %s1 = func.call @qc_our_slot(%c, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
        layout.store %c1, %s1, @quic_our_cid::@seq : i64, !llvm.ptr
        %s1id = layout.addr %s1, @quic_our_cid::@id : !llvm.ptr
        func.call @quic_ep_conn_cid(%c, %s1id) : (!llvm.ptr, !llvm.ptr) -> ()
        %s1tk = layout.addr %s1, @quic_our_cid::@reset_token : !llvm.ptr
        func.call @quic_ep_reset_token(%ep, %s1id, %c8, %s1tk) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
        layout.store %c2, %c, @quic_conn::@next_seq : i64, !llvm.ptr
      }
    } else {
      llvm.call @rng_bytes(%od, %c8) : (!llvm.ptr, i64) -> ()
      layout.store %c8, %c, @quic_conn::@odcid_len : i64, !llvm.ptr
      %m1d = llvm.call @memcpy(%pcid, %od, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %ly21 = arith.constant 0 : i64
      %ly20 = layout.addr %c, @quic_conn::@peer_cids[%ly21] : !llvm.ptr
      layout.store %c8, %ly20, @quic_peer_cid::@len : i64, !llvm.ptr
      layout.store %c1, %c, @quic_conn::@validated : i64, !llvm.ptr
    }
    // Packet number spaces.
    %ok:1 = scf.for %s = %c0 to %c3 step %c1 iter_args(%good = %true0) -> (i1) : i64 {
      %sp = func.call @qc_space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %m1, %sp, @quic_pn_space::@largest_acked : i64, !llvm.ptr
      layout.store %m1, %sp, @quic_pn_space::@largest_rcvd : i64, !llvm.ptr
      // 64 sent-packet slots; the application space's ring grows on
      // demand (net/quic/recovery.mlir).
      %rb = arith.muli %c64, %ssz : i64
      %ring = llvm.call @alloc_zeroed(%rb) : (i64) -> !llvm.ptr
      layout.store %ring, %sp, @quic_pn_space::@ring : !llvm.ptr, !llvm.ptr
      layout.store %c64, %sp, @quic_pn_space::@ring_slots : i64, !llvm.ptr
      %flags = arith.constant 7 : i64
      %cbuf = arith.constant 32768 : i64
      %inf = arith.constant 4611686018427387903 : i64
      %cs = func.call @quic_st_new(%m1, %flags, %cbuf, %cbuf, %inf, %inf) : (i64, i64, i64, i64, i64, i64) -> !llvm.ptr
      layout.store %cs, %sp, @quic_pn_space::@crypto : !llvm.ptr, !llvm.ptr
      %drop = layout.constant @RT_DROP
      %rs = func.call @rt_new(%c64, %drop) : (i64, i64) -> !llvm.ptr
      layout.store %rs, %sp, @quic_pn_space::@rcvd : !llvm.ptr, !llvm.ptr
      %n1_z = llvm.mlir.zero : !llvm.ptr
      %n1 = llvm.icmp "eq" %ring, %n1_z : !llvm.ptr
      %n2 = llvm.icmp "eq" %cs, %n1_z : !llvm.ptr
      %n3 = llvm.icmp "eq" %rs, %n1_z : !llvm.ptr
      %nn0 = arith.ori %n1, %n2 : i1
      %nn = arith.ori %nn0, %n3 : i1
      %t = arith.constant true
      %okk = arith.xori %nn, %t : i1
      %g2 = arith.andi %good, %okk : i1
      scf.yield %g2 : i1
    }
    cf.cond_br %ok#0, ^keys, ^fail
  ^keys:
    %ksz = layout.size @quic_keys
    %ck = llvm.call @alloc_zeroed(%ksz) : (i64) -> !llvm.ptr
    %sk = llvm.call @alloc_zeroed(%ksz) : (i64) -> !llvm.ptr
    %sp0 = func.call @qc_space(%c, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %rk = arith.select %issrv, %ck, %sk : !llvm.ptr
    %wk = arith.select %issrv, %sk, %ck : !llvm.ptr
    layout.store %rk, %sp0, @quic_pn_space::@rkeys : !llvm.ptr, !llvm.ptr
    layout.store %wk, %sp0, @quic_pn_space::@wkeys : !llvm.ptr, !llvm.ptr
    %kn1_z = llvm.mlir.zero : !llvm.ptr
    %kn1 = llvm.icmp "eq" %ck, %kn1_z : !llvm.ptr
    %kn2_z = llvm.mlir.zero : !llvm.ptr
    %kn2 = llvm.icmp "eq" %sk, %kn2_z : !llvm.ptr
    %kn = arith.ori %kn1, %kn2 : i1
    cf.cond_br %kn, ^fail, ^derive
  ^derive:
    %odl = layout.load %c, @quic_conn::@odcid_len : !llvm.ptr -> i64
    %ik = func.call @quic_initial_keys(%od, %odl, %ck, %sk) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %ikbad = arith.cmpi ne, %ik, %c0 : i64
    cf.cond_br %ikbad, ^fail, ^limits
  ^limits:
    layout.store %m1, %c, @quic_conn::@rphase_first_pn : i64, !llvm.ptr
    func.call @qr_init(%c) : (!llvm.ptr) -> ()
    %c1200 = arith.constant 1200 : i64
    layout.store %c1200, %c, @quic_conn::@max_dgram : i64, !llvm.ptr
    // Limits from the endpoint (layout in net/quic/endpoint.mlir).
    func.call @quic_ep_cfg_lock(%ep) : (!llvm.ptr) -> ()
    %win = layout.load %ep, @quic_endpoint::@conn_window : !llvm.ptr -> i64
    %swin = layout.load %ep, @quic_endpoint::@stream_window : !llvm.ptr -> i64
    %mb = layout.load %ep, @quic_endpoint::@max_bidi : !llvm.ptr -> i64
    %mu = layout.load %ep, @quic_endpoint::@max_uni : !llvm.ptr -> i64
    %idle = layout.load %ep, @quic_endpoint::@idle_ms : !llvm.ptr -> i64
    %dgm = layout.load %ep, @quic_endpoint::@dgram_max : !llvm.ptr -> i64
    func.call @quic_ep_cfg_unlock(%ep) : (!llvm.ptr) -> ()
    layout.store %dgm, %c, @quic_conn::@dgram_local : i64, !llvm.ptr
    layout.store %win, %c, @quic_conn::@max_data : i64, !llvm.ptr
    layout.store %win, %c, @quic_conn::@conn_window : i64, !llvm.ptr
    layout.store %swin, %c, @quic_conn::@stream_window : i64, !llvm.ptr
    layout.store %mb, %c, @quic_conn::@max_bidi : i64, !llvm.ptr
    layout.store %mu, %c, @quic_conn::@max_uni : i64, !llvm.ptr
    layout.store %m1, %c, @quic_conn::@data_blocked_at : i64, !llvm.ptr
    layout.store %m1, %c, @quic_conn::@sb_bidi_at : i64, !llvm.ptr
    layout.store %m1, %c, @quic_conn::@sb_uni_at : i64, !llvm.ptr
    layout.store %idle, %c, @quic_conn::@idle_ms : i64, !llvm.ptr
    cf.br ^tls
  ^tls:
    func.call @build_tp(%c) : (!llvm.ptr) -> ()
    // One reference to the endpoint's snapshot of its TLS template (no
    // per-connection copy); the transport parameters go on the handshake.
    %cfg = func.call @quic_ep_tls_cfg(%ep) : (!llvm.ptr) -> !llvm.ptr
    layout.store %cfg, %c, @quic_conn::@tls_cfg : !llvm.ptr, !llvm.ptr
    %cfn_z = llvm.mlir.zero : !llvm.ptr
    %cfn = llvm.icmp "eq" %cfg, %cfn_z : !llvm.ptr
    cf.cond_br %cfn, ^fail, ^hs
  ^hs:
    %tp = layout.addr %c, @quic_conn::@tp : !llvm.ptr
    %tpl = layout.load %c, @quic_conn::@tp_len : !llvm.ptr -> i64
    %sfp = work.fn_addr @conn_secret
    %efp = work.fn_addr @conn_emit
    %hs = func.call @tls_hs_new(%cfg, %c, %sfp, %efp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    layout.store %hs, %c, @quic_conn::@tls : !llvm.ptr, !llvm.ptr
    %hn_z = llvm.mlir.zero : !llvm.ptr
    %hn = llvm.icmp "eq" %hs, %hn_z : !llvm.ptr
    cf.cond_br %hn, ^fail, ^start
  ^start:
    func.call @tls_hs_set_quic(%hs, %tp, %tpl) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    // Client: emits the ClientHello (and gets the 0-RTT key when it
    // offers early data); server: waits for it.
    %r = func.call @tls_hs_start(%hs) : (!llvm.ptr) -> i64
    %rb = arith.cmpi slt, %r, %c0 : i64
    cf.cond_br %rb, ^fail, ^early
  ^early:
    %zs = layout.load %c, @quic_conn::@zrtt : !llvm.ptr -> i64
    %offered = arith.cmpi eq, %zs, %c1 : i64
    %iscl = arith.xori %issrv, %true0 : i1
    %apply = arith.andi %offered, %iscl : i1
    cf.cond_br %apply, ^remember, ^done
  ^remember:
    %ok2 = func.call @apply_remembered(%c) : (!llvm.ptr) -> i1
    cf.cond_br %ok2, ^done, ^fail
  ^done:
    return %c : !llvm.ptr
  ^fail:
    func.call @qc_free(%c) : (!llvm.ptr) -> ()
    return %null : !llvm.ptr
  }

  // Client offering 0-RTT: the server's remembered transport parameters
  // (RFC 9000 §7.4.1) become the peer's until its new ones arrive; the
  // limits 0-RTT data relies on are kept for the comparison after an
  // acceptance.
  func.func private @apply_remembered(%c: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %t = arith.constant true
    %hs = layout.load %c, @quic_conn::@tls : !llvm.ptr -> !llvm.ptr
    %pp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %n = func.call @tls_hs_early_tp(%hs, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %p = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %ok = func.call @parse_tp(%c, %p, %n, %t) : (!llvm.ptr, !llvm.ptr, i64, i1) -> i1
    func.call @save_limits(%c) : (!llvm.ptr) -> ()
    return %ok : i1
  }

  // The 0-RTT-relevant peer limits into @quic_conn::@zrtt_limits (the
  // remembered values RFC 9000 §7.4.1 checks).
  func.func private @save_limits(%c: !llvm.ptr) {
    %v0 = layout.addr %c, @quic_conn::@peer_max_data : !llvm.ptr
    %x0 = llvm.load %v0 : !llvm.ptr -> i64
    %v1 = layout.addr %c, @quic_conn::@peer_msd_bidi_local : !llvm.ptr
    %x1 = llvm.load %v1 : !llvm.ptr -> i64
    %v2 = layout.addr %c, @quic_conn::@peer_msd_bidi_remote : !llvm.ptr
    %x2 = llvm.load %v2 : !llvm.ptr -> i64
    %v3 = layout.addr %c, @quic_conn::@peer_msd_uni : !llvm.ptr
    %x3 = llvm.load %v3 : !llvm.ptr -> i64
    %v4 = layout.addr %c, @quic_conn::@peer_max_bidi : !llvm.ptr
    %x4 = llvm.load %v4 : !llvm.ptr -> i64
    %v5 = layout.addr %c, @quic_conn::@peer_max_uni : !llvm.ptr
    %x5 = llvm.load %v5 : !llvm.ptr -> i64
    %v6 = layout.addr %c, @quic_conn::@peer_cid_limit : !llvm.ptr
    %x6 = llvm.load %v6 : !llvm.ptr -> i64
    %d0 = layout.addr %c, @quic_conn::@zrtt_limits : !llvm.ptr
    llvm.store %x0, %d0 : i64, !llvm.ptr
    %ly22 = arith.constant 1 : i64
    %d1 = layout.addr %c, @quic_conn::@zrtt_limits[%ly22] : !llvm.ptr
    llvm.store %x1, %d1 : i64, !llvm.ptr
    %ly23 = arith.constant 2 : i64
    %d2 = layout.addr %c, @quic_conn::@zrtt_limits[%ly23] : !llvm.ptr
    llvm.store %x2, %d2 : i64, !llvm.ptr
    %ly24 = arith.constant 3 : i64
    %d3 = layout.addr %c, @quic_conn::@zrtt_limits[%ly24] : !llvm.ptr
    llvm.store %x3, %d3 : i64, !llvm.ptr
    %ly25 = arith.constant 4 : i64
    %d4 = layout.addr %c, @quic_conn::@zrtt_limits[%ly25] : !llvm.ptr
    llvm.store %x4, %d4 : i64, !llvm.ptr
    %ly26 = arith.constant 5 : i64
    %d5 = layout.addr %c, @quic_conn::@zrtt_limits[%ly26] : !llvm.ptr
    llvm.store %x5, %d5 : i64, !llvm.ptr
    %ly27 = arith.constant 6 : i64
    %d6 = layout.addr %c, @quic_conn::@zrtt_limits[%ly27] : !llvm.ptr
    llvm.store %x6, %d6 : i64, !llvm.ptr
    return
  }

  // After an accepted 0-RTT: no remembered limit may have shrunk (RFC
  // 9000 §7.4.1); true when they all held.
  func.func private @limits_kept(%c: !llvm.ptr) -> i1 {
    %t = arith.constant true
    %i0 = arith.constant 0 : i64
    %now0 = layout.load %c, @quic_conn::@peer_max_data : !llvm.ptr -> i64
    %was0 = layout.load %c, @quic_conn::@zrtt_limits[%i0] : !llvm.ptr -> i64
    %ge0 = arith.cmpi sge, %now0, %was0 : i64
    %ok0 = arith.andi %t, %ge0 : i1
    %i1 = arith.constant 1 : i64
    %now1 = layout.load %c, @quic_conn::@peer_msd_bidi_local : !llvm.ptr -> i64
    %was1 = layout.load %c, @quic_conn::@zrtt_limits[%i1] : !llvm.ptr -> i64
    %ge1 = arith.cmpi sge, %now1, %was1 : i64
    %ok1 = arith.andi %ok0, %ge1 : i1
    %i2 = arith.constant 2 : i64
    %now2 = layout.load %c, @quic_conn::@peer_msd_bidi_remote : !llvm.ptr -> i64
    %was2 = layout.load %c, @quic_conn::@zrtt_limits[%i2] : !llvm.ptr -> i64
    %ge2 = arith.cmpi sge, %now2, %was2 : i64
    %ok2 = arith.andi %ok1, %ge2 : i1
    %i3 = arith.constant 3 : i64
    %now3 = layout.load %c, @quic_conn::@peer_msd_uni : !llvm.ptr -> i64
    %was3 = layout.load %c, @quic_conn::@zrtt_limits[%i3] : !llvm.ptr -> i64
    %ge3 = arith.cmpi sge, %now3, %was3 : i64
    %ok3 = arith.andi %ok2, %ge3 : i1
    %i4 = arith.constant 4 : i64
    %now4 = layout.load %c, @quic_conn::@peer_max_bidi : !llvm.ptr -> i64
    %was4 = layout.load %c, @quic_conn::@zrtt_limits[%i4] : !llvm.ptr -> i64
    %ge4 = arith.cmpi sge, %now4, %was4 : i64
    %ok4 = arith.andi %ok3, %ge4 : i1
    %i5 = arith.constant 5 : i64
    %now5 = layout.load %c, @quic_conn::@peer_max_uni : !llvm.ptr -> i64
    %was5 = layout.load %c, @quic_conn::@zrtt_limits[%i5] : !llvm.ptr -> i64
    %ge5 = arith.cmpi sge, %now5, %was5 : i64
    %ok5 = arith.andi %ok4, %ge5 : i1
    %i6 = arith.constant 6 : i64
    %now6 = layout.load %c, @quic_conn::@peer_cid_limit : !llvm.ptr -> i64
    %was6 = layout.load %c, @quic_conn::@zrtt_limits[%i6] : !llvm.ptr -> i64
    %ge6 = arith.cmpi sge, %now6, %was6 : i64
    %ok6 = arith.andi %ok5, %ge6 : i1
    return %ok6 : i1
  }
  func.func @qc_free(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %size = layout.size @quic_conn
    %t = arith.constant true
    %hs = layout.load %c, @quic_conn::@tls : !llvm.ptr -> !llvm.ptr
    %hn_z = llvm.mlir.zero : !llvm.ptr
    %hn = llvm.icmp "eq" %hs, %hn_z : !llvm.ptr
    %hok = arith.xori %hn, %t : i1
    scf.if %hok {
      func.call @tls_hs_free(%hs) : (!llvm.ptr) -> ()
    }
    %cfg = layout.load %c, @quic_conn::@tls_cfg : !llvm.ptr -> !llvm.ptr
    %cn_z = llvm.mlir.zero : !llvm.ptr
    %cn = llvm.icmp "eq" %cfg, %cn_z : !llvm.ptr
    %cok = arith.xori %cn, %t : i1
    scf.if %cok {
      func.call @tls_config_free(%cfg) : (!llvm.ptr) -> ()
    }
    scf.for %s = %c0 to %c3 step %c1 : i64 {
      %sp = func.call @qc_space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %rk = layout.load %sp, @quic_pn_space::@rkeys : !llvm.ptr -> !llvm.ptr
      %wk = layout.load %sp, @quic_pn_space::@wkeys : !llvm.ptr -> !llvm.ptr
      func.call @drop_keys(%rk) : (!llvm.ptr) -> ()
      func.call @drop_keys(%wk) : (!llvm.ptr) -> ()
      %ring = layout.load %sp, @quic_pn_space::@ring : !llvm.ptr -> !llvm.ptr
      func.call @qc_free_if(%ring) : (!llvm.ptr) -> ()
      %rcvd = layout.load %sp, @quic_pn_space::@rcvd : !llvm.ptr -> !llvm.ptr
      func.call @rt_free(%rcvd) : (!llvm.ptr) -> ()
      %cs = layout.load %sp, @quic_pn_space::@crypto : !llvm.ptr -> !llvm.ptr
      %csn_z = llvm.mlir.zero : !llvm.ptr
      %csn = llvm.icmp "eq" %cs, %csn_z : !llvm.ptr
      %csok = arith.xori %csn, %t : i1
      scf.if %csok {
        func.call @quic_st_free(%cs) : (!llvm.ptr) -> ()
      }
    }
    %nk = layout.load %c, @quic_conn::@next_rkeys : !llvm.ptr -> !llvm.ptr
    %pk = layout.load %c, @quic_conn::@prev_rkeys : !llvm.ptr -> !llvm.ptr
    func.call @drop_keys(%nk) : (!llvm.ptr) -> ()
    func.call @drop_keys(%pk) : (!llvm.ptr) -> ()
    %sm = layout.addr %c, @quic_conn::@streams : !llvm.ptr
    %ns = llvm.call @tm_len(%sm) : (!llvm.ptr) -> i64
    scf.for %i = %c0 to %ns step %c1 : i64 {
      %sv = llvm.call @tm_val(%sm, %i) : (!llvm.ptr, i64) -> i64
      %s = llvm.inttoptr %sv : i64 to !llvm.ptr
      func.call @quic_st_free(%s) : (!llvm.ptr) -> ()
    }
    llvm.call @tm_clear(%sm) : (!llvm.ptr) -> ()
    %tk = layout.load %c, @quic_conn::@token : !llvm.ptr -> !llvm.ptr
    func.call @qc_free_if(%tk) : (!llvm.ptr) -> ()
    %zk = layout.load %c, @quic_conn::@zrtt_keys : !llvm.ptr -> !llvm.ptr
    func.call @drop_keys(%zk) : (!llvm.ptr) -> ()
    %dq = layout.load %c, @quic_conn::@dgq : !llvm.ptr -> !llvm.ptr
    %dqn_z = llvm.mlir.zero : !llvm.ptr
    %dqn = llvm.icmp "eq" %dq, %dqn_z : !llvm.ptr
    %dqok = arith.xori %dqn, %t : i1
    scf.if %dqok {
      %c8q = arith.constant 8 : i64
      scf.for %i = %c0 to %c8q step %c1 : i64 {
        %rp = layout.load %dq, @quic_dgq::@rx[%i] : !llvm.ptr -> !llvm.ptr
        func.call @qc_free_if(%rp) : (!llvm.ptr) -> ()
        %tp = layout.load %dq, @quic_dgq::@tx[%i] : !llvm.ptr -> !llvm.ptr
        func.call @qc_free_if(%tp) : (!llvm.ptr) -> ()
      }
      llvm.call @free(%dq) : (!llvm.ptr) -> ()
    }
    llvm.call @ct_wipe(%c, %size) : (!llvm.ptr, i64) -> ()
    llvm.call @free(%c) : (!llvm.ptr) -> ()
    return
  }

  //===-- handshake progress -----------------------------------------------===//

  func.func @qc_confirm(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %done = layout.load %c, @quic_conn::@confirmed : !llvm.ptr -> i64
    %first = arith.cmpi eq, %done, %c0 : i64
    scf.if %first {
      layout.store %c1, %c, @quic_conn::@confirmed : i64, !llvm.ptr
      %st = layout.load %c, @quic_conn::@state : !llvm.ptr -> i64
      %open = arith.cmpi slt, %st, %c3 : i64
      scf.if %open {
        layout.store %c2, %c, @quic_conn::@state : i64, !llvm.ptr
      }
      func.call @qr_discard_space(%c, %c0) : (!llvm.ptr, i64) -> ()
      func.call @qr_discard_space(%c, %c1) : (!llvm.ptr, i64) -> ()
      // Server: a NEW_TOKEN for the client's next connection (§8.1.3);
      // client: move to the server's preferred address (§9.6).
      %srv = layout.load %c, @quic_conn::@is_server : !llvm.ptr -> i64
      %issrv = arith.cmpi ne, %srv, %c0 : i64
      scf.if %issrv {
        layout.store %c1, %c, @quic_conn::@new_token_pending : i64, !llvm.ptr
      } else {
        %now = layout.load %c, @quic_conn::@now : !llvm.ptr -> i64
        func.call @qc_probe_preferred(%c, %now) : (!llvm.ptr, i64) -> ()
      }
    }
    return
  }

  // Client: what the server did with our 0-RTT data (RFC 9001 §4.6.2,
  // RFC 9000 §7.4.1); false = it accepted but lowered a remembered limit.
  func.func private @zrtt_outcome(%c: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %t = arith.constant true
    %zs = layout.load %c, @quic_conn::@zrtt : !llvm.ptr -> i64
    %offered = arith.cmpi eq, %zs, %c1 : i64
    cf.cond_br %offered, ^ask, ^fine
  ^fine:
    return %t : i1
  ^ask:
    %hs = layout.load %c, @quic_conn::@tls : !llvm.ptr -> !llvm.ptr
    %e = func.call @tls_hs_early(%hs) : (!llvm.ptr) -> i64
    %ep = layout.load %c, @quic_conn::@ep : !llvm.ptr -> !llvm.ptr
    %acc = arith.cmpi eq, %e, %c2 : i64
    cf.cond_br %acc, ^accepted, ^rejected
  ^accepted:
    layout.store %c2, %c, @quic_conn::@zrtt : i64, !llvm.ptr
    %k11 = arith.constant 11 : i64
    func.call @quic_ep_count(%ep, %k11) : (!llvm.ptr, i64) -> ()
    %kept = func.call @limits_kept(%c) : (!llvm.ptr) -> i1
    return %kept : i1
  ^rejected:
    layout.store %c3, %c, @quic_conn::@zrtt : i64, !llvm.ptr
    %k12 = arith.constant 12 : i64
    func.call @quic_ep_count(%ep, %k12) : (!llvm.ptr, i64) -> ()
    func.call @zrtt_rejected(%c) : (!llvm.ptr) -> ()
    return %t : i1
  }

  // 0-RTT rejected (RFC 9001 §4.6.2, RFC 9000 §7.4.1): every 0-RTT packet
  // counts as lost without congestion response (its control frames are
  // queued again), and every local stream's send side is rewound so that
  // the data sent in 0-RTT is new data again: it goes out in 1-RTT packets
  // under the server's new parameters -- the stream's new initial
  // MAX_STREAM_DATA, the new MAX_DATA (the connection's sent-data count
  // restarts from the acknowledged bytes, none) and the new MAX_STREAMS
  // (streams beyond it wait in the send loop and STREAMS_BLOCKED is sent).
  // O(streams + 0-RTT packets).
  func.func private @zrtt_rejected(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %t = arith.constant true
    func.call @qr_requeue(%c, %c2, %t) : (!llvm.ptr, i64, i1) -> ()
    %zk = layout.load %c, @quic_conn::@zrtt_keys : !llvm.ptr -> !llvm.ptr
    func.call @drop_keys(%zk) : (!llvm.ptr) -> ()
    %nul = llvm.mlir.zero : !llvm.ptr
    layout.store %nul, %c, @quic_conn::@zrtt_keys : !llvm.ptr, !llvm.ptr
    %srv = layout.load %c, @quic_conn::@is_server : !llvm.ptr -> i64
    %sm = layout.addr %c, @quic_conn::@streams : !llvm.ptr
    %n = llvm.call @tm_len(%sm) : (!llvm.ptr) -> i64
    %pbr = layout.load %c, @quic_conn::@peer_msd_bidi_remote : !llvm.ptr -> i64
    %pu = layout.load %c, @quic_conn::@peer_msd_uni : !llvm.ptr -> i64
    %sums:2 = scf.for %i = %c0 to %n step %c1 iter_args(%acked = %c0, %back = %c0) -> (i64, i64) : i64 {
      %sv = llvm.call @tm_val(%sm, %i) : (!llvm.ptr, i64) -> i64
      %s = llvm.inttoptr %sv : i64 to !llvm.ptr
      %id = layout.load %s, @quic_stream::@id : !llvm.ptr -> i64
      %init = arith.andi %id, %c1 : i64
      %local = arith.cmpi eq, %init, %srv : i64
      %ub = arith.andi %id, %c2 : i64
      %uni = arith.cmpi ne, %ub, %c0 : i64
      %lim = arith.select %uni, %pu, %pbr : i64
      %r:2 = scf.if %local -> (i64, i64) {
        %b = func.call @quic_st_rewind(%s, %lim) : (!llvm.ptr, i64) -> i64
        %base = layout.load %s, @quic_stream::@s_base : !llvm.ptr -> i64
        scf.yield %base, %b : i64, i64
      } else {
        scf.yield %c0, %c0 : i64, i64
      }
      %a2 = arith.addi %acked, %r#0 : i64
      %b2 = arith.addi %back, %r#1 : i64
      scf.yield %a2, %b2 : i64, i64
    }
    layout.store %sums#0, %c, @quic_conn::@stream_sent : i64, !llvm.ptr
    %ly34 = layout.load %c, @quic_conn::@zrtt_rewound : !llvm.ptr -> i64
    %ly35 = arith.addi %ly34, %sums#1 : i64
    layout.store %ly35, %c, @quic_conn::@zrtt_rewound : i64, !llvm.ptr
    return
  }

  // Peer parameters once TLS has them; handshake completion.
  func.func private @hs_progress(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %hs = layout.load %c, @quic_conn::@tls : !llvm.ptr -> !llvm.ptr
    %parsed = layout.load %c, @quic_conn::@peer_params_rcvd : !llvm.ptr -> i64
    %need = arith.cmpi eq, %parsed, %c0 : i64
    %ok = scf.if %need -> (i1) {
      %pp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %n = func.call @tls_hs_peer_tp(%hs, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
      %have = arith.cmpi sgt, %n, %c0 : i64
      %v = scf.if %have -> (i1) {
        %good = func.call @parse_peer_tp(%c) : (!llvm.ptr) -> i1
        scf.yield %good : i1
      } else {
        %t = arith.constant true
        scf.yield %t : i1
      }
      scf.yield %v : i1
    } else {
      %t = arith.constant true
      scf.yield %t : i1
    }
    cf.cond_br %ok, ^done_check, ^tperr
  ^tperr:
    func.call @qc_fail(%c, %c8, %c6) : (!llvm.ptr, i64, i64) -> ()
    return
  ^done_check:
    %st = layout.load %c, @quic_conn::@state : !llvm.ptr -> i64
    %hsing = arith.cmpi eq, %st, %c0 : i64
    %d = func.call @tls_hs_done(%hs) : (!llvm.ptr) -> i64
    %fin = arith.cmpi eq, %d, %c1 : i64
    %now_done = arith.andi %hsing, %fin : i1
    cf.cond_br %now_done, ^complete, ^out
  ^complete:
    %p2 = layout.load %c, @quic_conn::@peer_params_rcvd : !llvm.ptr -> i64
    %notp = arith.cmpi eq, %p2, %c0 : i64
    cf.cond_br %notp, ^tperr, ^est
  ^est:
    %srv = layout.load %c, @quic_conn::@is_server : !llvm.ptr -> i64
    %issrv = arith.cmpi ne, %srv, %c0 : i64
    %zok = func.call @zrtt_outcome(%c) : (!llvm.ptr) -> i1
    cf.cond_br %zok, ^est2, ^zviol
  ^zviol:
    %c10v = arith.constant 10 : i64
    %c0v = arith.constant 0 : i64
    func.call @qc_fail(%c, %c10v, %c0v) : (!llvm.ptr, i64, i64) -> ()
    return
  ^est2:
    layout.store %c1, %c, @quic_conn::@state : i64, !llvm.ptr
    // Server: a client's early data we declined (RFC 9001 §4.6.2).
    scf.if %issrv {
      %ev = func.call @tls_hs_early(%hs) : (!llvm.ptr) -> i64
      %c3r = arith.constant 3 : i64
      %rej = arith.cmpi eq, %ev, %c3r : i64
      scf.if %rej {
        %epr = layout.load %c, @quic_conn::@ep : !llvm.ptr -> !llvm.ptr
        %k12 = arith.constant 12 : i64
        func.call @quic_ep_count(%epr, %k12) : (!llvm.ptr, i64) -> ()
        layout.store %c3r, %c, @quic_conn::@zrtt : i64, !llvm.ptr
      }
    }
    scf.if %issrv {
      layout.store %c1, %c, @quic_conn::@hs_done_pending : i64, !llvm.ptr
      func.call @qc_confirm(%c) : (!llvm.ptr) -> ()
    }
    func.call @qc_issue_cids(%c) : (!llvm.ptr) -> ()
    cf.br ^out
  ^out:
    return
  }

  func.func @qc_crypto_input(%c: !llvm.ptr, %s: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c256 = arith.constant 256 : i64
    %cap = arith.constant 2048 : i64
    %t = arith.constant true
    %f = arith.constant false
    %closing = func.call @qc_closing(%c) : (!llvm.ptr) -> i1
    cf.cond_br %closing, ^out, ^go
  ^go:
    %sp = func.call @qc_space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %cs = layout.load %sp, @quic_pn_space::@crypto : !llvm.ptr -> !llvm.ptr
    %hs = layout.load %c, @quic_conn::@tls : !llvm.ptr -> !llvm.ptr
    %is0 = arith.cmpi eq, %s, %c0 : i64
    %is1 = arith.cmpi eq, %s, %c1 : i64
    %l1 = arith.select %is1, %c2, %c3 : i64
    %level = arith.select %is0, %c0, %l1 : i64
    %buf = llvm.alloca %cap x i8 : (i64) -> !llvm.ptr
    %finp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %okall = scf.while (%go = %t) : (i1) -> i1 {
      scf.condition(%go) %go : i1
    } do {
    ^bb0(%g: i1):
      %n = func.call @quic_st_read(%cs, %buf, %cap, %finp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %some = arith.cmpi sgt, %n, %c0 : i64
      %cont = scf.if %some -> (i1) {
        %r = func.call @tls_hs_input(%hs, %level, %buf, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %good = arith.cmpi sge, %r, %c0 : i64
        %bad = arith.xori %good, %t : i1
        scf.if %bad {
          %alert = func.call @tls_err_alert(%r) : (i64) -> i64
          %code = arith.addi %alert, %c256 : i64
          func.call @qc_fail(%c, %code, %c6) : (!llvm.ptr, i64, i64) -> ()
        }
        scf.yield %good : i1
      } else {
        scf.yield %f : i1
      }
      scf.yield %cont : i1
    }
    func.call @hs_progress(%c) : (!llvm.ptr) -> ()
    cf.br ^out
  ^out:
    return
  }

  //===-- closing ----------------------------------------------------------===//

  // Enters `state` (3 closing / 4 draining) with the code reported to the
  // application; the deadline is three PTOs away (§10.2).
  func.func @qc_close_enter(%c: !llvm.ptr, %state: i64, %code: i64, %app: i64) {
    %c3 = arith.constant 3 : i64
    layout.store %state, %c, @quic_conn::@state : i64, !llvm.ptr
    %now = layout.load %c, @quic_conn::@now : !llvm.ptr -> i64
    %pto = func.call @qr_pto_ns(%c) : (!llvm.ptr) -> i64
    %p3 = arith.muli %pto, %c3 : i64
    %dl = arith.addi %now, %p3 : i64
    layout.store %dl, %c, @quic_conn::@close_deadline : i64, !llvm.ptr
    layout.store %code, %c, @quic_conn::@closed_code : i64, !llvm.ptr
    layout.store %app, %c, @quic_conn::@closed_app : i64, !llvm.ptr
    return
  }

  // Local close: CONNECTION_CLOSE with (code, frame type, application flag,
  // reason) and the closing state.  No effect once closing or draining.
  func.func @qc_close_local(%c: !llvm.ptr, %code: i64, %ftype: i64, %app: i64, %reason: !llvm.ptr, %rlen: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c64 = arith.constant 64 : i64
    %closing = func.call @qc_closing(%c) : (!llvm.ptr) -> i1
    %t = arith.constant true
    %open = arith.xori %closing, %t : i1
    scf.if %open {
      layout.store %c1, %c, @quic_conn::@close_pending : i64, !llvm.ptr
      layout.store %code, %c, @quic_conn::@close_code : i64, !llvm.ptr
      layout.store %app, %c, @quic_conn::@close_app : i64, !llvm.ptr
      layout.store %ftype, %c, @quic_conn::@close_frame : i64, !llvm.ptr
      %rl0 = arith.minsi %rlen, %c64 : i64
      %rl = arith.maxsi %rl0, %c0 : i64
      layout.store %rl, %c, @quic_conn::@reason_len : i64, !llvm.ptr
      %some = arith.cmpi sgt, %rl, %c0 : i64
      scf.if %some {
        %rd = layout.addr %c, @quic_conn::@reason : !llvm.ptr
        %m = llvm.call @memcpy(%rd, %reason, %rl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      func.call @qc_close_enter(%c, %c3, %code, %app) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    return
  }

  func.func @qc_fail(%c: !llvm.ptr, %code: i64, %ftype: i64) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @qc_close_local(%c, %code, %ftype, %c0, %null, %c0) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
    return
  }

  // Endpoint shutdown: the connection ends now, reported as -ECANCELED.
  func.func @qc_abort(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %ecanceled = arith.constant -125 : i64
    %st = layout.load %c, @quic_conn::@state : !llvm.ptr -> i64
    %open = arith.cmpi slt, %st, %c3 : i64
    scf.if %open {
      layout.store %ecanceled, %c, @quic_conn::@closed_code : i64, !llvm.ptr
      layout.store %c0, %c, @quic_conn::@closed_app : i64, !llvm.ptr
    }
    layout.store %c5, %c, @quic_conn::@state : i64, !llvm.ptr
    return
  }

  func.func @qc_drain(%c: !llvm.ptr, %code: i64, %app: i64) {
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c0 = arith.constant 0 : i64
    %st = layout.load %c, @quic_conn::@state : !llvm.ptr -> i64
    %open = arith.cmpi slt, %st, %c3 : i64
    %closing = arith.cmpi eq, %st, %c3 : i64
    layout.store %c0, %c, @quic_conn::@close_pending : i64, !llvm.ptr
    scf.if %open {
      func.call @qc_close_enter(%c, %c4, %code, %app) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    scf.if %closing {
      // Closing -> draining keeps the deadline (§10.2.2).
      layout.store %c4, %c, @quic_conn::@state : i64, !llvm.ptr
    }
    return
  }

  //===-- timers -----------------------------------------------------------===//

  // Effective idle timeout in ns (0 = none): min of both sides' non-zero
  // values (§10.1).
  func.func private @idle_ns(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %ms = arith.constant 1000000 : i64
    %a = layout.load %c, @quic_conn::@idle_ms : !llvm.ptr -> i64
    %b = layout.load %c, @quic_conn::@peer_idle_ms : !llvm.ptr -> i64
    %az = arith.cmpi eq, %a, %c0 : i64
    %bz = arith.cmpi eq, %b, %c0 : i64
    %m = arith.minsi %a, %b : i64
    %x = arith.select %bz, %a, %m : i64
    %y = arith.select %az, %b, %x : i64
    %ns = arith.muli %y, %ms : i64
    return %ns : i64
  }

  // Idle deadline (0 = none): last activity + max(idle, 3 PTO).
  func.func private @idle_deadline(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %idle = func.call @idle_ns(%c) : (!llvm.ptr) -> i64
    %none = arith.cmpi eq, %idle, %c0 : i64
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %pto = func.call @qr_pto_ns(%c) : (!llvm.ptr) -> i64
      %p3 = arith.muli %pto, %c3 : i64
      %d = arith.maxsi %idle, %p3 : i64
      %last = layout.load %c, @quic_conn::@last_activity : !llvm.ptr -> i64
      %dl = arith.addi %last, %d : i64
      scf.yield %dl : i64
    }
    return %r : i64
  }

  func.func private @min_set(%t: i64, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %set = arith.cmpi sgt, %v, %c0 : i64
    %m = arith.minsi %t, %v : i64
    %r = arith.select %set, %m, %t : i64
    return %r : i64
  }

  func.func @qc_next_timeout(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %max = arith.constant 9223372036854775807 : i64
    %st = layout.load %c, @quic_conn::@state : !llvm.ptr -> i64
    %dead = arith.cmpi eq, %st, %c5 : i64
    cf.cond_br %dead, ^now, ^closing_q
  ^now:
    return %c1 : i64
  ^closing_q:
    %cl = arith.cmpi sge, %st, %c3 : i64
    cf.cond_br %cl, ^close, ^open
  ^close:
    %dl = layout.load %c, @quic_conn::@close_deadline : !llvm.ptr -> i64
    return %dl : i64
  ^open:
    %lt = layout.load %c, @quic_conn::@loss_timer : !llvm.ptr -> i64
    %t1 = func.call @min_set(%max, %lt) : (i64, i64) -> i64
    %id = func.call @idle_deadline(%c) : (!llvm.ptr) -> i64
    %t2 = func.call @min_set(%t1, %id) : (i64, i64) -> i64
    %t3 = scf.for %s = %c0 to %c3 step %c1 iter_args(%t = %t2) -> (i64) : i64 {
      %sp = func.call @qc_space(%c, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %wk = layout.load %sp, @quic_pn_space::@wkeys : !llvm.ptr -> !llvm.ptr
      %nk_z = llvm.mlir.zero : !llvm.ptr
      %nk = llvm.icmp "eq" %wk, %nk_z : !llvm.ptr
      %ad = layout.load %sp, @quic_pn_space::@ack_deadline : !llvm.ptr -> i64
      %tn = func.call @min_set(%t, %ad) : (i64, i64) -> i64
      %r = arith.select %nk, %t, %tn : i64
      scf.yield %r : i64
    }
    %pk = layout.load %c, @quic_conn::@prev_rkeys : !llvm.ptr -> !llvm.ptr
    %pn_z = llvm.mlir.zero : !llvm.ptr
    %pn = llvm.icmp "eq" %pk, %pn_z : !llvm.ptr
    %pe = layout.load %c, @quic_conn::@prev_expiry : !llvm.ptr -> i64
    %t4 = func.call @min_set(%t3, %pe) : (i64, i64) -> i64
    %t5 = arith.select %pn, %t3, %t4 : i64
    // Path validation (resend / give up), the pacer's release time and
    // the server's 0-RTT key discard.
    %tg = layout.load %c, @quic_conn::@chal_target : !llvm.ptr -> i64
    %val = arith.cmpi ne, %tg, %c0 : i64
    %vd = layout.load %c, @quic_conn::@chal_deadline : !llvm.ptr -> i64
    %vr = layout.load %c, @quic_conn::@chal_next : !llvm.ptr -> i64
    %vm = arith.minsi %vd, %vr : i64
    %t6a = func.call @min_set(%t5, %vm) : (i64, i64) -> i64
    %t6 = arith.select %val, %t6a, %t5 : i64
    %pr = layout.load %c, @quic_conn::@pace_release : !llvm.ptr -> i64
    %t7 = func.call @min_set(%t6, %pr) : (i64, i64) -> i64
    %zd = layout.load %c, @quic_conn::@zrtt_discard : !llvm.ptr -> i64
    %t8 = func.call @min_set(%t7, %zd) : (i64, i64) -> i64
    return %t8 : i64
  }

  // Path validation, pacer and 0-RTT key timers (see qc_next_timeout).
  func.func private @misc_timers(%c: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %tg = layout.load %c, @quic_conn::@chal_target : !llvm.ptr -> i64
    %val = arith.cmpi ne, %tg, %c0 : i64
    scf.if %val {
      %dl = layout.load %c, @quic_conn::@chal_deadline : !llvm.ptr -> i64
      %gone = arith.cmpi sge, %now, %dl : i64
      scf.if %gone {
        func.call @qc_path_failed(%c) : (!llvm.ptr) -> ()
      } else {
        %rs = layout.load %c, @quic_conn::@chal_next : !llvm.ptr -> i64
        %again = arith.cmpi sge, %now, %rs : i64
        scf.if %again {
          // A new payload, the earlier ones still accepted
          // (conn_paths.mlir qc_chal_match); the k-th resend waits
          // PTO x 2^k, like an Initial retransmission (RFC 9000 §8.2.1).
          %d = func.call @qc_chal_new(%c) : (!llvm.ptr) -> !llvm.ptr
          layout.store %c1, %c, @quic_conn::@chal_pending : i64, !llvm.ptr
          %pto = func.call @qr_pto_ns(%c) : (!llvm.ptr) -> i64
          %sent = layout.load %c, @quic_conn::@chal_n : !llvm.ptr -> i64
          %k0 = arith.subi %sent, %c1 : i64
          %kmax = arith.constant 16 : i64
          %k = arith.minsi %k0, %kmax : i64
          %wait = arith.shli %pto, %k : i64
          %nx = arith.addi %now, %wait : i64
          layout.store %nx, %c, @quic_conn::@chal_next : i64, !llvm.ptr
        }
      }
    }
    %pr = layout.load %c, @quic_conn::@pace_release : !llvm.ptr -> i64
    %pset = arith.cmpi sgt, %pr, %c0 : i64
    %pdue = arith.cmpi sge, %now, %pr : i64
    %pgo = arith.andi %pset, %pdue : i1
    scf.if %pgo {
      layout.store %c0, %c, @quic_conn::@pace_release : i64, !llvm.ptr
    }
    %zd = layout.load %c, @quic_conn::@zrtt_discard : !llvm.ptr -> i64
    %zset = arith.cmpi sgt, %zd, %c0 : i64
    %zdue = arith.cmpi sge, %now, %zd : i64
    %zgo = arith.andi %zset, %zdue : i1
    scf.if %zgo {
      %k = layout.load %c, @quic_conn::@zrtt_keys : !llvm.ptr -> !llvm.ptr
      func.call @drop_keys(%k) : (!llvm.ptr) -> ()
      %nul = llvm.mlir.zero : !llvm.ptr
      layout.store %nul, %c, @quic_conn::@zrtt_keys : !llvm.ptr, !llvm.ptr
      layout.store %c0, %c, @quic_conn::@zrtt_discard : i64, !llvm.ptr
    }
    return
  }

  func.func @qc_on_timeout(%c: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %etimedout = arith.constant -110 : i64
    layout.store %now, %c, @quic_conn::@now : i64, !llvm.ptr
    %st = layout.load %c, @quic_conn::@state : !llvm.ptr -> i64
    %dead = arith.cmpi eq, %st, %c5 : i64
    cf.cond_br %dead, ^out, ^closing_q
  ^closing_q:
    %cl = arith.cmpi sge, %st, %c3 : i64
    cf.cond_br %cl, ^close, ^idle
  ^close:
    %dl = layout.load %c, @quic_conn::@close_deadline : !llvm.ptr -> i64
    %due = arith.cmpi sge, %now, %dl : i64
    scf.if %due {
      layout.store %c5, %c, @quic_conn::@state : i64, !llvm.ptr
    }
    cf.br ^out
  ^idle:
    %id = func.call @idle_deadline(%c) : (!llvm.ptr) -> i64
    %has = arith.cmpi sgt, %id, %c0 : i64
    %late = arith.cmpi sge, %now, %id : i64
    %expired = arith.andi %has, %late : i1
    cf.cond_br %expired, ^silent, ^loss
  ^silent:
    // Idle timeout: closed silently (§10.1), reported as -ETIMEDOUT.
    layout.store %c5, %c, @quic_conn::@state : i64, !llvm.ptr
    layout.store %etimedout, %c, @quic_conn::@closed_code : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@closed_app : i64, !llvm.ptr
    cf.br ^out
  ^loss:
    %lt = layout.load %c, @quic_conn::@loss_timer : !llvm.ptr -> i64
    %lset = arith.cmpi sgt, %lt, %c0 : i64
    %ldue = arith.cmpi sge, %now, %lt : i64
    %fire = arith.andi %lset, %ldue : i1
    scf.if %fire {
      func.call @qr_on_timeout(%c, %now) : (!llvm.ptr, i64) -> ()
    }
    %pk = layout.load %c, @quic_conn::@prev_rkeys : !llvm.ptr -> !llvm.ptr
    %pn_z = llvm.mlir.zero : !llvm.ptr
    %pn = llvm.icmp "eq" %pk, %pn_z : !llvm.ptr
    %t = arith.constant true
    %have = arith.xori %pn, %t : i1
    scf.if %have {
      %pe = layout.load %c, @quic_conn::@prev_expiry : !llvm.ptr -> i64
      %old = arith.cmpi sge, %now, %pe : i64
      scf.if %old {
        func.call @drop_keys(%pk) : (!llvm.ptr) -> ()
        %null = llvm.mlir.zero : !llvm.ptr
        layout.store %null, %c, @quic_conn::@prev_rkeys : !llvm.ptr, !llvm.ptr
      }
    }
    func.call @misc_timers(%c, %now) : (!llvm.ptr, i64) -> ()
    cf.br ^out
  ^out:
    return
  }

  //===-- application events -----------------------------------------------===//

  // Frees streams whose both halves are over; each finished peer stream
  // raises our MAX_STREAMS by one (§4.6).
  func.func private @gc_streams(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %t = arith.constant true
    %sm = layout.addr %c, @quic_conn::@streams : !llvm.ptr
    %srv = layout.load %c, @quic_conn::@is_server : !llvm.ptr -> i64
    %n0 = llvm.call @tm_len(%sm) : (!llvm.ptr) -> i64
    %fin:2 = scf.while (%i = %c0, %n = %n0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %i, %n : i64
      scf.condition(%more) %i, %n : i64, i64
    } do {
    ^bb0(%i: i64, %n: i64):
      %sv = llvm.call @tm_val(%sm, %i) : (!llvm.ptr, i64) -> i64
      %s = llvm.inttoptr %sv : i64 to !llvm.ptr
      %sd = func.call @quic_st_send_done(%s) : (!llvm.ptr) -> i1
      %rd = func.call @quic_st_recv_done(%s) : (!llvm.ptr) -> i1
      %ev = layout.load %s, @quic_stream::@events : !llvm.ptr -> i64
      %quiet = arith.cmpi eq, %ev, %c0 : i64
      %stp = layout.load %s, @quic_stream::@stop_state : !llvm.ptr -> i64
      %stopsent = arith.cmpi ne, %stp, %c1 : i64
      %both = arith.andi %sd, %rd : i1
      %done0 = arith.andi %both, %quiet : i1
      %done = arith.andi %done0, %stopsent : i1
      %next:2 = scf.if %done -> (i64, i64) {
        %id = layout.load %s, @quic_stream::@id : !llvm.ptr -> i64
        %init = arith.andi %id, %c1 : i64
        %peer = arith.cmpi ne, %init, %srv : i64
        scf.if %peer {
          %ub = arith.andi %id, %c2 : i64
          %uni = arith.cmpi ne, %ub, %c0 : i64
          %ly69 = layout.addr %c, @quic_conn::@max_uni : !llvm.ptr
          %ly70 = layout.addr %c, @quic_conn::@max_bidi : !llvm.ptr
          %ly71 = arith.select %uni, %ly69, %ly70 : !llvm.ptr
          %lim = llvm.load %ly71 : !llvm.ptr -> i64
          %l1 = arith.addi %lim, %c1 : i64
          %ly72 = layout.addr %c, @quic_conn::@max_uni : !llvm.ptr
          %ly73 = layout.addr %c, @quic_conn::@max_bidi : !llvm.ptr
          %ly74 = arith.select %uni, %ly72, %ly73 : !llvm.ptr
          llvm.store %l1, %ly74 : i64, !llvm.ptr
          %bits = layout.load %c, @quic_conn::@max_streams_pending : !llvm.ptr -> i64
          %bit = arith.select %uni, %c2, %c1 : i64
          %nb = arith.ori %bits, %bit : i64
          layout.store %nb, %c, @quic_conn::@max_streams_pending : i64, !llvm.ptr
        }
        func.call @quic_st_free(%s) : (!llvm.ptr) -> ()
        // The last stream moves to position i, which is visited next.
        llvm.call @tm_del_at(%sm, %i) : (!llvm.ptr, i64) -> ()
        %n1 = arith.subi %n, %c1 : i64
        scf.yield %i, %n1 : i64, i64
      } else {
        %i1 = arith.addi %i, %c1 : i64
        scf.yield %i1, %n : i64, i64
      }
      scf.yield %next#0, %next#1 : i64, i64
    }
    return
  }

  func.func @qc_dispatch(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %t = arith.constant true
    %ep = layout.load %c, @quic_conn::@ep : !llvm.ptr -> !llvm.ptr
    %app = layout.load %ep, @quic_endpoint::@app : !llvm.ptr -> !llvm.ptr
    %ctx = layout.load %app, @quic_app::@ctx : !llvm.ptr -> !llvm.ptr
    %st = layout.load %c, @quic_conn::@state : !llvm.ptr -> i64
    %ge1 = arith.cmpi sge, %st, %c1 : i64
    %lt3 = arith.cmpi slt, %st, %c3 : i64
    %up = arith.andi %ge1, %lt3 : i1
    %ed = layout.load %c, @quic_conn::@established_done : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %ed, %c0 : i64
    %est = arith.andi %up, %fresh : i1
    scf.if %est {
      layout.store %c1, %c, @quic_conn::@established_done : i64, !llvm.ptr
      %fn = layout.load %app, @quic_app::@on_established : !llvm.ptr -> !llvm.ptr
      %fnn_z = llvm.mlir.zero : !llvm.ptr
      %fnn = llvm.icmp "eq" %fn, %fnn_z : !llvm.ptr
      %call = arith.xori %fnn, %t : i1
      scf.if %call {
        llvm.call %fn(%ctx, %c) : !llvm.ptr, (!llvm.ptr, !llvm.ptr) -> ()
      }
    }
    %sm = layout.addr %c, @quic_conn::@streams : !llvm.ptr
    %n = llvm.call @tm_len(%sm) : (!llvm.ptr) -> i64
    %on_r = layout.load %app, @quic_app::@on_readable : !llvm.ptr -> !llvm.ptr
    %on_w = layout.load %app, @quic_app::@on_writable : !llvm.ptr -> !llvm.ptr
    %rn_z = llvm.mlir.zero : !llvm.ptr
    %rn = llvm.icmp "eq" %on_r, %rn_z : !llvm.ptr
    %wn_z = llvm.mlir.zero : !llvm.ptr
    %wn = llvm.icmp "eq" %on_w, %wn_z : !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %sv = llvm.call @tm_val(%sm, %i) : (!llvm.ptr, i64) -> i64
      %s = llvm.inttoptr %sv : i64 to !llvm.ptr
      %ev = layout.load %s, @quic_stream::@events : !llvm.ptr -> i64
      %any = arith.cmpi ne, %ev, %c0 : i64
      %closing = func.call @qc_closing(%c) : (!llvm.ptr) -> i1
      %live = arith.xori %closing, %t : i1
      %go = arith.andi %any, %live : i1
      scf.if %go {
        layout.store %c0, %s, @quic_stream::@events : i64, !llvm.ptr
        %id = layout.load %s, @quic_stream::@id : !llvm.ptr -> i64
        %rb = arith.andi %ev, %c1 : i64
        %wb = arith.andi %ev, %c2 : i64
        %r0 = arith.cmpi ne, %rb, %c0 : i64
        %w0 = arith.cmpi ne, %wb, %c0 : i64
        %rh = arith.xori %rn, %t : i1
        %wh = arith.xori %wn, %t : i1
        %r = arith.andi %r0, %rh : i1
        %w = arith.andi %w0, %wh : i1
        scf.if %r {
          llvm.call %on_r(%ctx, %c, %id) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64) -> ()
        }
        scf.if %w {
          llvm.call %on_w(%ctx, %c, %id) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64) -> ()
        }
      }
    }
    %closing2 = func.call @qc_closing(%c) : (!llvm.ptr) -> i1
    %live2 = arith.xori %closing2, %t : i1
    scf.if %live2 {
      func.call @gc_streams(%c) : (!llvm.ptr) -> ()
    }
    %cd = layout.load %c, @quic_conn::@closed_done : !llvm.ptr -> i64
    %notyet = arith.cmpi eq, %cd, %c0 : i64
    %report = arith.andi %closing2, %notyet : i1
    scf.if %report {
      layout.store %c1, %c, @quic_conn::@closed_done : i64, !llvm.ptr
      %fn = layout.load %app, @quic_app::@on_closed : !llvm.ptr -> !llvm.ptr
      %fnn_z = llvm.mlir.zero : !llvm.ptr
      %fnn = llvm.icmp "eq" %fn, %fnn_z : !llvm.ptr
      %call = arith.xori %fnn, %t : i1
      scf.if %call {
        %code = layout.load %c, @quic_conn::@closed_code : !llvm.ptr -> i64
        %isapp = layout.load %c, @quic_conn::@closed_app : !llvm.ptr -> i64
        llvm.call %fn(%ctx, %c, %code, %isapp) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }
}
