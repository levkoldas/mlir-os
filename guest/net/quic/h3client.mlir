// HTTP/3 client (RFC 9114) with a connection pool, GOAWAY handling and
// HTTP Datagrams (RFC 9297 over RFC 9221), over the QUIC endpoint API
// (net/quic/endpoint.mlir, net/quic/api.mlir) with the QPACK encoder and
// decoder of net/quic/qpack.mlir and the frame, SETTINGS and stream
// helpers of net/quic/h3.mlir.
//
//   h3_request(url, ulen, req, body, cap) -> final status (100..599) |
//       -errno
//     url: "https://" authority [path]; authority = host [":" port], host a
//     DNS name, a dotted IPv4 address or "[" IPv6 "]"; port 1..65535,
//     default 443; path defaults to "/" (sent verbatim, query included).
//     DNS names are resolved with dns_resolve (A, then AAAA) within the
//     timeout.  req is a caller-zeroed @h3_req record (guest/layout/h3_client.mlir):
//       in  @tls: TLS client configuration template | null.  With null
//             h3_request builds one: ALPN "h3" (§3.1), the host as the
//             certificate's reference identity (DNS name, also the SNI, or
//             IP address), server certificate verified against the
//             compiled-in trust store unless flag bit 0 is set, and
//             @session offered for resumption.  A template is used as is
//             (it must carry ALPN "h3"; set its trust anchors, server name
//             and session yourself); QUIC shares a snapshot of it
//             (tls_config_dup, taken again when it changes) among its
//             connections.
//             Connections made with a template are not pooled.
//           @flags: bit 0 = do not verify the server certificate (only for
//             a configuration h3_request builds; self-signed test servers);
//             bit 1 = send the request in 0-RTT data even when its method
//             is not safe (the caller vouches for replay safety; a server
//             may answer 425 Too Early, RFC 8470 §5.2); bit 2 = open a new
//             connection instead of reusing a pooled one (to resume
//             @session, with 0-RTT; the new one is pooled afterwards)
//           @timeout: ns for resolution, handshake and response (0: 10 s)
//           @session: TLS session record to offer (tls_config_set_session)
//             | null
//           @session_out: null or an @tls_session buffer that receives the
//             newest NewSessionTicket of this connection
//             (quic_conn_session) once the response is complete; pass it
//             as @session of a later call to resume
//      out  @session_stored: 1 when a session was stored, else 0
//           @body_len: body bytes received
//           @qp_inserts_rcvd: QPACK inserts received on the server's
//             encoder stream (per connection, counted since it opened)
//           @qp_refs_dec: dynamic-table references decoded in the response
//           @qp_inserts_sent / @qp_refs_enc: inserts sent on our encoder
//             stream, references encoded in the request sections
//           @qp_acks: Section Acknowledgments received for our sections
//           @err: error code of a failed connection (ours or the peer's)
//           @zrtt: 0-RTT outcome (quic_conn_early: 0 none, 2 accepted,
//             3 rejected)
//       in  @method / @method_len: method bytes (e.g. "POST") | null for GET
//           @content / @content_len: request content | null (sent in one
//             DATA frame with content-length, RFC 9114 §4.1)
//      out  @retried: requests repeated after 425 Too Early (0 or 1)
//           @reused: 1 when the request was served on a pooled connection
//     body receives the response content (DATA frames) up to cap bytes.
//     Errors: -22 malformed URL; dns_resolve errors (-2, -110, ...);
//     -12 out of memory; -110 (ETIMEDOUT) no complete response in time;
//     -90 (EMSGSIZE) body longer than cap (the request stream is
//     cancelled with H3_REQUEST_CANCELLED, the connection stays usable) or
//     response header section over 16448 bytes; -104 (ECONNRESET) the
//     connection or the request stream was closed or reset by the peer
//     (code in @err); -11 (EAGAIN) the server did not process the request
//     on the new connection either; -71 (EPROTO) HTTP/3 or QPACK protocol
//     error (our close code in @err); -74 (EBADMSG) malformed response
//     (missing or bad :status).
//
//   h3_request_open(url, ulen, req, body, cap, hout) -> final status | -errno
//     Like h3_request, but the request stream stays open after the request
//     (no FIN; content, if any, is sent without it) and the call returns
//     once the final response HEADERS arrived: *hout = the open request
//     (null on failure).  Response content keeps going to body.  Datagrams
//     of the request (RFC 9297 §2.1) are kept for h3_datagram_recv.
//   h3_datagram_send(h, data, len) -> 0 | -104 (the request or connection
//     ended) | -95 (the server did not send SETTINGS_H3_DATAGRAM = 1) |
//     -22 | quic_conn_datagram_send errors (-90 too large for the server's
//     max_datagram_frame_size or 1100 bytes with the Quarter Stream ID,
//     -11 eight datagrams wait): one HTTP Datagram, Quarter Stream ID (the
//     request stream id / 4) || data, in a QUIC DATAGRAM frame.
//   h3_datagram_recv(h, buf, cap, timeout_ns) -> payload length | -110
//     (none in time) | -104 (the request or connection ended) | -90 (a
//     datagram longer than cap, discarded) | -71 (the connection failed
//     with H3_DATAGRAM_ERROR): the next HTTP Datagram payload of the
//     request, polling the connection meanwhile.
//   h3_request_close(h) -> final status | -errno   ends the request stream
//     (FIN), waits up to the request's timeout for the response to end,
//     fills the request record's out fields as h3_request does and
//     releases the connection (to the pool when it can serve another
//     request); h is invalid afterwards.
//
//   h3_pool_stat(k) -> value | -22: 0 connections opened, 1 requests sent
//     on a pooled connection, 2 connections in the pool now, 3 requests
//     sent again on a new connection because the server had not
//     processed them
//   h3_pool_close_all() -> connections closed: every pooled connection
//     sends GOAWAY and closes with H3_NO_ERROR (below)
//   h3_pool_migrate() -> connections moved: every pooled connection
//     migrates to a new local UDP port (quic_conn_migrate, RFC 9000 §9.2)
//     and is pooled again once the new path is in use (at most 2 s each)
//
// Connections and the pool.  Each connection has its own client endpoint
// on an ephemeral UDP port (DATAGRAM frames up to 65535 bytes accepted,
// quic_ep_set_datagram), polled by the task that uses the connection
// (quic_ep_poll in 20 ms slices until done or the deadline), so every
// callback runs inside the calling h3_* function; the endpoint persists
// with the pooled connection.  The pool holds up to H3C_POOL = 8 idle
// connections keyed by the URL's authority (as written) plus the resolved
// address and port.  h3_request takes the most recently used entry for
// its key out of the pool (unless flag bit 2 or a template); one poll
// without waiting runs its expired timers and pending input, and an entry
// that closed (idle timeout, peer close) or drains (GOAWAY) is ended and
// the next one tried; without an entry a new connection is opened.  The
// request goes out on a new bidirectional stream.  Afterwards the
// connection returns to the pool when it is open, not draining and the
// request stream ended cleanly (complete, or cancelled by us after -90);
// a full pool evicts its least recently used entry.  Ending a connection
// (eviction, h3_pool_close_all, a failed or draining one): GOAWAY with id
// 0 on our control stream (§5.2: the push ID; we never send MAX_PUSH_ID),
// up to 1 s of polling until it is acknowledged, then CONNECTION_CLOSE
// with H3_NO_ERROR and quic_ep_stop.  A pooled connection belongs to no
// task, a taken one to the task using it; the pool itself takes no lock
// (slots claimed by CAS, see the pool section).
//
// GOAWAY from the server (§5.2, §7.2.6) on its control stream: the id must
// be a client-initiated bidirectional stream id and never grow (else
// H3_ID_ERROR); the connection drains: it takes no new request and is not
// pooled.  A request on a stream at or above the id was not processed:
// it is abandoned (STOP_SENDING and RESET_STREAM H3_REQUEST_CANCELLED)
// and sent once more on a new connection, as is a request the server
// reset with H3_REQUEST_REJECTED or that was unanswered when the server
// closed with H3_NO_ERROR (h3_pool_stat 3 counts them).
//
// Requests.  On on_established the client opens its control stream
// (SETTINGS QPACK_MAX_TABLE_CAPACITY 4096, QPACK_BLOCKED_STREAMS 16,
// MAX_FIELD_SECTION_SIZE 16384, SETTINGS_H3_DATAGRAM 1) and QPACK
// encoder/decoder streams (h3_open_uni_streams).  The first request waits
// for the server's SETTINGS (§6.2.1: the first frame of its control
// stream) so the encoder can use the dynamic table the server allows:
// :method (GET unless given), :scheme https, :authority (as in the URL),
// :path, user-agent "ring0-h3" and content-length with content, encoded
// with qpack_enc_section (inserts and post-Base references when allowed),
// one HEADERS frame on a new bidirectional stream (FIN without content,
// else a DATA frame with the content follows, resumed from on_writable,
// FIN with its last byte; an open request sends no FIN), encoder-stream
// bytes sent first.  The response: HEADERS sections are decoded with the
// dynamic table; 1xx sections are skipped, the first final one sets the
// status, later ones (trailers) are decoded and ignored; DATA after the
// final HEADERS is copied to body; unknown frame types are skipped; DATA
// before HEADERS, SETTINGS, GOAWAY, MAX_PUSH_ID, CANCEL_PUSH and HTTP/2
// types are H3_FRAME_UNEXPECTED, PUSH_PROMISE H3_ID_ERROR (we never send
// MAX_PUSH_ID), a stream ending inside a frame H3_FRAME_ERROR.  A blocked
// response section (RFC 9204 §2.1.2) stops reading the request stream (the
// rest stays in its flow-control window, one 4 KiB chunk is held) until
// the encoder stream unblocks it.  Server unidirectional streams: control
// (0x00, SETTINGS first, else H3_MISSING_SETTINGS; then GOAWAY above),
// QPACK encoder (0x02, errors QPACK_ENCODER_STREAM_ERROR) and decoder
// (0x03, errors QPACK_DECODER_STREAM_ERROR), each at most once (else
// H3_STREAM_CREATION_ERROR); push (0x01) is H3_ID_ERROR; other types are
// read-aborted with STOP_SENDING(H3_STREAM_CREATION_ERROR).  Closing a
// critical stream is H3_CLOSED_CRITICAL_STREAM.  At most 8 server
// unidirectional streams are tracked (more: H3_EXCESSIVE_LOAD).
//
// HTTP Datagrams (RFC 9297 §2.1): SETTINGS_H3_DATAGRAM = 1 from the server
// enables h3_datagram_send (it needs the server's QUIC
// max_datagram_frame_size too, else H3_SETTINGS_ERROR).  Received QUIC
// DATAGRAM payloads are parsed when taken: without the server's
// SETTINGS_H3_DATAGRAM = 1, with a truncated Quarter Stream ID or one
// above 2^60 - 1 the connection fails with H3_DATAGRAM_ERROR (0x33);
// datagrams of the open request go to h3_datagram_recv, others (closed
// streams, §2.1) are dropped; while no request is open they are
// validated and dropped after every poll.
//
// 0-RTT and session reuse: a caller resumes by passing the session stored
// in @session_out back as @session (or on its template), which makes the TLS handshake of
// a new connection offer the PSK.  With a configuration h3_request builds,
// the client also offers early data (RFC 9001 §4.6; a caller's template
// must enable it with tls_config_set_early_data itself): when the session
// allows it, the control and QPACK streams go out in 0-RTT right after the
// ClientHello (queued before the connection's first poll, so they share
// its first flight, quic_ep_connect), and so does the request when its
// method is safe (GET, HEAD, OPTIONS, TRACE; RFC 9110 §9.2.1, RFC 8470 §4)
// or flag bit 1 asks for it,
// encoded with the static table only (the server's SETTINGS are not known
// yet; the defaults of RFC 9114 §7.2.4.2 apply); other requests wait for
// the handshake and SETTINGS.  A rejection is handled by QUIC, which sends
// the same stream data again in 1-RTT packets.  A 425 (Too Early) final
// response to a request that went out in 0-RTT is not returned: its
// stream is abandoned (STOP_SENDING H3_REQUEST_CANCELLED) and the request
// is sent once more on a new stream after the handshake (RFC 8470 §5.2);
// out 144 counts that.
//
// Layouts: connection state @h3c and stream records @h3c_stream (records
// 0-7 the server unidirectional streams, 8 the request stream), the
// caller's request @h3_req (guest/layout/h3_client.mlir).
// Costs: O(bytes received) plus QPACK costs, O(8) per pool operation;
// memory per connection: the state, a 4 KiB receive and a 4 KiB hold
// buffer, its endpoint (one UDP socket), one HEADERS (<= 16448 B) or
// SETTINGS (<= 4 KiB) payload at a time and up to 8 queued datagrams each
// way.
module {
  // Pool slots: 0 empty, 1 reserved by a put, else a pooled @h3c; per slot
  // {key hash, last use} in @hc_pool_meta.
  llvm.mlir.global internal @hc_pool(dense<0> : tensor<8xi64>) {alignment = 64 : i64} : !llvm.array<8 x i64>
  llvm.mlir.global internal @hc_pool_meta(dense<0> : tensor<16xi64>) {alignment = 64 : i64} : !llvm.array<16 x i64>
  // The h3_pool_stat counters 0, 1, 3, per CPU (core/pcpuctr.mlir): requests
  // on every CPU count without sharing a cache line.
  llvm.mlir.global internal @hc_stats() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  func.func private @pcpu_ctr_once(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @pcpu_ctr_add(!llvm.ptr, i64, i64)
  func.func private @pcpu_ctr_sum(!llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @hc_https("https://")
  llvm.mlir.global internal constant @hc_alpn("\02h3")
  llvm.mlir.global internal constant @hc_slash("/")
  llvm.mlir.global internal constant @hc_n_method(":method")
  llvm.mlir.global internal constant @hc_v_get("GET")
  llvm.mlir.global internal constant @hc_v_head("HEAD")
  llvm.mlir.global internal constant @hc_v_options("OPTIONS")
  llvm.mlir.global internal constant @hc_v_trace("TRACE")
  llvm.mlir.global internal constant @hc_n_clen("content-length")
  llvm.mlir.global internal constant @hc_n_scheme(":scheme")
  llvm.mlir.global internal constant @hc_v_https("https")
  llvm.mlir.global internal constant @hc_n_authority(":authority")
  llvm.mlir.global internal constant @hc_n_path(":path")
  llvm.mlir.global internal constant @hc_n_ua("user-agent")
  llvm.mlir.global internal constant @hc_v_ua("ring0-h3")
  llvm.mlir.global internal constant @hc_n_status(":status")

  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @monotonic_ns() -> i64
  llvm.func @tls_config_new(i64) -> !llvm.ptr
  llvm.func @tls_config_free(!llvm.ptr)
  llvm.func @tls_config_set_alpn(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @tls_config_set_verify(!llvm.ptr, i64)
  llvm.func @tls_config_set_server_name(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @tls_config_set_session(!llvm.ptr, !llvm.ptr)
  llvm.func @dns_resolve(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  func.func private @ipa_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @quic_varint_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @quic_ep_new(i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @quic_ep_connect(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  func.func private @quic_ep_poll(!llvm.ptr, i64)
  func.func private @quic_ep_stop(!llvm.ptr)
  func.func private @quic_stream_open(!llvm.ptr, i64) -> i64
  func.func private @quic_stream_send(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  func.func private @quic_stream_recv(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @quic_stream_stop_sending(!llvm.ptr, i64, i64)
  func.func private @quic_conn_close(!llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @quic_conn_session(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @quic_conn_early(!llvm.ptr) -> i64
  func.func private @quic_ep_set_early_data(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @quic_ep_set_datagram(!llvm.ptr, i64) -> i64
  func.func private @quic_stream_reset(!llvm.ptr, i64, i64)
  func.func private @quic_stream_reset_code(!llvm.ptr, i64) -> i64
  func.func private @quic_stream_unacked(!llvm.ptr, i64) -> i64
  func.func private @quic_conn_stat(!llvm.ptr, i64) -> i64
  func.func private @quic_conn_alpn(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @quic_conn_abort(!llvm.ptr)
  func.func private @quic_conn_migrate(!llvm.ptr) -> i64
  func.func private @quic_conn_datagram_send(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @quic_conn_datagram_recv(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @quic_varint_put(!llvm.ptr, i64) -> i64
  func.func private @quic_varint_len(i64) -> i64
  func.func private @h3_goaway_send(!llvm.ptr, i64, i64) -> i64
  func.func private @h3_goaway_parse(!llvm.ptr, i64) -> i64
  llvm.func @fnv1a64(!llvm.ptr, i64) -> i64
  func.func private @h3_frame_put(!llvm.ptr, i64, i64) -> i64
  func.func private @h3_frame_parse(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @h3_settings_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @h3_open_uni_streams(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @h3_qpack_flush(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
  func.func private @qpack_dec_new(i64, i64) -> !llvm.ptr
  func.func private @qpack_dec_free(!llvm.ptr)
  func.func private @qpack_dec_encoder_input(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @qpack_dec_section(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @qpack_dec_unblocked(!llvm.ptr) -> i64
  func.func private @qpack_dec_stat(!llvm.ptr, i64) -> i64
  func.func private @qpack_enc_new(i64) -> !llvm.ptr
  func.func private @qpack_enc_free(!llvm.ptr)
  func.func private @qpack_enc_settings(!llvm.ptr, i64, i64) -> i64
  func.func private @qpack_enc_decoder_input(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @qpack_enc_section(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @qpack_enc_stat(!llvm.ptr, i64) -> i64

  //===-- helpers -------------------------------------------------------===//

  func.func private @ld8(%p: !llvm.ptr, %off: i64) -> i64 {
    %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    %v = arith.extui %b : i8 to i64
    return %v : i64
  }
  func.func private @minu(%a: i64, %b: i64) -> i64 {
    %r = arith.minui %a, %b : i64
    return %r : i64
  }
  func.func private @same(%s: !llvm.ptr, %n: i64, %lit: !llvm.ptr, %ln: i64) -> i1 {
    %z = arith.constant 0 : i32
    %eq = arith.cmpi eq, %n, %ln : i64
    %r = scf.if %eq -> (i1) {
      %d = llvm.call @memcmp(%s, %lit, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %m = arith.cmpi eq, %d, %z : i32
      scf.yield %m : i1
    } else {
      scf.yield %eq : i1
    }
    return %r : i1
  }
  // Index of the first byte c in s[from..n), or n.
  func.func private @find_byte(%s: !llvm.ptr, %from: i64, %n: i64, %c: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    cf.br ^loop(%from : i64)
  ^loop(%i: i64):
    %end = arith.cmpi uge, %i, %n : i64
    cf.cond_br %end, ^ret(%n : i64), ^check
  ^check:
    %b = func.call @ld8(%s, %i) : (!llvm.ptr, i64) -> i64
    %hit = arith.cmpi eq, %b, %c : i64
    %i1 = arith.addi %i, %c1 : i64
    cf.cond_br %hit, ^ret(%i : i64), ^loop(%i1 : i64)
  ^ret(%r: i64):
    return %r : i64
  }
  // Decimal digits s[0..n) as a value <= max, or -1.
  func.func private @decimal(%s: !llvm.ptr, %n: i64, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    %cm1 = arith.constant -1 : i64
    %empty = arith.cmpi eq, %n, %c0 : i64
    cf.cond_br %empty, ^ret(%cm1 : i64), ^loop(%c0, %c0 : i64, i64)
  ^loop(%i: i64, %v: i64):
    %end = arith.cmpi uge, %i, %n : i64
    cf.cond_br %end, ^ret(%v : i64), ^digit
  ^digit:
    %b = func.call @ld8(%s, %i) : (!llvm.ptr, i64) -> i64
    %d = arith.subi %b, %c48 : i64
    %isd = arith.cmpi ult, %d, %c10 : i64
    %v10 = arith.muli %v, %c10 : i64
    %vn = arith.addi %v10, %d : i64
    %inr = arith.cmpi ule, %vn, %max : i64
    %ok = arith.andi %isd, %inr : i1
    %i1 = arith.addi %i, %c1 : i64
    cf.cond_br %ok, ^loop(%i1, %vn : i64, i64), ^ret(%cm1 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  //===-- URL (RFC 9110 §4.2.2 https URIs) ------------------------------===//

  // Splits url: (0 | -22, host offset, host length, port, authority
  // offset, authority length, path offset, path length); path length 0
  // means "/".
  func.func private @hc_url(%u: !llvm.ptr, %n: i64) -> (i64, i64, i64, i64, i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c47 = arith.constant 47 : i64
    %c58 = arith.constant 58 : i64
    %c63 = arith.constant 63 : i64
    %c91 = arith.constant 91 : i64
    %c93 = arith.constant 93 : i64
    %c443 = arith.constant 443 : i64
    %maxport = arith.constant 65535 : i64
    %einval = arith.constant -22 : i64
    %short = arith.cmpi ule, %n, %c8 : i64
    cf.cond_br %short, ^bad, ^scheme
  ^scheme:
    %pre = llvm.mlir.addressof @hc_https : !llvm.ptr
    %d = llvm.call @memcmp(%u, %pre, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z = arith.constant 0 : i32
    %ok = arith.cmpi eq, %d, %z : i32
    cf.cond_br %ok, ^auth, ^bad
  ^auth:
    %slash = func.call @find_byte(%u, %c8, %n, %c47) : (!llvm.ptr, i64, i64, i64) -> i64
    %q = func.call @find_byte(%u, %c8, %slash, %c63) : (!llvm.ptr, i64, i64, i64) -> i64
    %aend = arith.minui %slash, %q : i64
    %alen = arith.subi %aend, %c8 : i64
    %plen = arith.subi %n, %aend : i64
    %noauth = arith.cmpi eq, %alen, %c0 : i64
    cf.cond_br %noauth, ^bad, ^host
  ^host:
    %first = func.call @ld8(%u, %c8) : (!llvm.ptr, i64) -> i64
    %v6 = arith.cmpi eq, %first, %c91 : i64
    cf.cond_br %v6, ^bracket, ^name
  ^bracket:
    %c9 = arith.constant 9 : i64
    %close = func.call @find_byte(%u, %c9, %aend, %c93) : (!llvm.ptr, i64, i64, i64) -> i64
    %unclosed = arith.cmpi uge, %close, %aend : i64
    %hl6 = arith.subi %close, %c9 : i64
    %after = arith.addi %close, %c1 : i64
    cf.cond_br %unclosed, ^bad, ^portsep(%c9, %hl6, %after : i64, i64, i64)
  ^name:
    %colon = func.call @find_byte(%u, %c8, %aend, %c58) : (!llvm.ptr, i64, i64, i64) -> i64
    %hl4 = arith.subi %colon, %c8 : i64
    cf.br ^portsep(%c8, %hl4, %colon : i64, i64, i64)
  ^portsep(%ho: i64, %hl: i64, %rest: i64):
    %nohost = arith.cmpi eq, %hl, %c0 : i64
    cf.cond_br %nohost, ^bad, ^p2
  ^p2:
    %noport = arith.cmpi uge, %rest, %aend : i64
    cf.cond_br %noport, ^done(%ho, %hl, %c443 : i64, i64, i64), ^p3
  ^p3:
    %ch = func.call @ld8(%u, %rest) : (!llvm.ptr, i64) -> i64
    %iscolon = arith.cmpi eq, %ch, %c58 : i64
    cf.cond_br %iscolon, ^p4, ^bad
  ^p4:
    %ps = arith.addi %rest, %c1 : i64
    %pp = llvm.getelementptr %u[%ps] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %pl = arith.subi %aend, %ps : i64
    %port = func.call @decimal(%pp, %pl, %maxport) : (!llvm.ptr, i64, i64) -> i64
    %pbad = arith.cmpi slt, %port, %c1 : i64
    cf.cond_br %pbad, ^bad, ^done(%ho, %hl, %port : i64, i64, i64)
  ^done(%fho: i64, %fhl: i64, %fport: i64):
    return %c0, %fho, %fhl, %fport, %c8, %alen, %aend, %plen : i64, i64, i64, i64, i64, i64, i64, i64
  ^bad:
    return %einval, %c0, %c0, %c0, %c0, %c0, %c0, %c0 : i64, i64, i64, i64, i64, i64, i64, i64
  }

  //===-- connection state ----------------------------------------------===//

  // Ends the exchange with result r (first result wins).
  func.func private @hc_finish(%st: !llvm.ptr, %r: i64) {
    %c0 = arith.constant 0 : i64
    %old = layout.load %st, @h3c::@result : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %old, %c0 : i64
    scf.if %fresh {
      layout.store %r, %st, @h3c::@result : i64, !llvm.ptr
    }
    return
  }

  // Connection error: CONNECTION_CLOSE with an HTTP/3 code, result -71.
  func.func private @hc_fail(%st: !llvm.ptr, %code: i64) {
    %c0 = arith.constant 0 : i64
    %eproto = arith.constant -71 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %conn = layout.load %st, @h3c::@conn : !llvm.ptr -> !llvm.ptr
    layout.store %code, %st, @h3c::@err : i64, !llvm.ptr
    func.call @quic_conn_close(%conn, %code, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @hc_finish(%st, %eproto) : (!llvm.ptr, i64) -> ()
    return
  }

  // Sends pending QPACK instructions: 0 | 1 (connection failed).
  func.func private @hc_flush(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %e_critical = arith.constant 260 : i64
    %conn = layout.load %st, @h3c::@conn : !llvm.ptr -> !llvm.ptr
    %dec = layout.load %st, @h3c::@dec : !llvm.ptr -> !llvm.ptr
    %enc = layout.load %st, @h3c::@enc : !llvm.ptr -> !llvm.ptr
    %esid = layout.load %st, @h3c::@enc_sid : !llvm.ptr -> i64
    %dsid = layout.load %st, @h3c::@dec_sid : !llvm.ptr -> i64
    %r = func.call @h3_qpack_flush(%conn, %dec, %enc, %dsid, %esid) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %bad = arith.cmpi slt, %r, %c0 : i64
    cf.cond_br %bad, ^fail, ^ret(%c0 : i64)
  ^fail:
    func.call @hc_fail(%st, %e_critical) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c1 : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // Record for stream sid: the request stream's, a tracked server
  // unidirectional one, a new one (kind 1) for an unseen server
  // unidirectional stream, or null (no room: the connection failed; or not
  // a stream we read).
  func.func private @hc_record(%st: !llvm.ptr, %sid: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %e_load = arith.constant 263 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rq = layout.load %st, @h3c::@req_sid : !llvm.ptr -> i64
    %isreq = arith.cmpi eq, %rq, %sid : i64
    cf.cond_br %isreq, ^req, ^uni
  ^req:
    %rr_i = arith.constant 8 : i64
    %rr = layout.addr %st, @h3c::@recs[%rr_i] : !llvm.ptr
    cf.br ^ret(%rr : !llvm.ptr)
  ^uni:
    %low = arith.andi %sid, %c3 : i64
    %srvuni = arith.cmpi eq, %low, %c3 : i64
    cf.cond_br %srvuni, ^scan(%c0, %null : i64, !llvm.ptr), ^ret(%null : !llvm.ptr)
  ^scan(%i: i64, %free: !llvm.ptr):
    %end = arith.cmpi uge, %i, %c8 : i64
    cf.cond_br %end, ^new(%free : !llvm.ptr), ^check
  ^check:
    %r = layout.addr %st, @h3c::@recs[%i] : !llvm.ptr
    %rid = layout.load %r, @h3c_stream::@id : !llvm.ptr -> i64
    %hit = arith.cmpi eq, %rid, %sid : i64
    %isfree = arith.cmpi eq, %rid, %cm1 : i64
    %nofree_z = llvm.mlir.zero : !llvm.ptr
    %nofree = llvm.icmp "eq" %free, %nofree_z : !llvm.ptr
    %take = arith.andi %isfree, %nofree : i1
    %free1 = llvm.select %take, %r, %free : i1, !llvm.ptr
    %i1 = arith.addi %i, %c1 : i64
    cf.cond_br %hit, ^ret(%r : !llvm.ptr), ^scan(%i1, %free1 : i64, !llvm.ptr)
  ^new(%slot: !llvm.ptr):
    %full_z = llvm.mlir.zero : !llvm.ptr
    %full = llvm.icmp "eq" %slot, %full_z : !llvm.ptr
    cf.cond_br %full, ^overload, ^init
  ^overload:
    func.call @hc_fail(%st, %e_load) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%null : !llvm.ptr)
  ^init:
    layout.store %sid, %slot, @h3c_stream::@id : i64, !llvm.ptr
    layout.store %c1, %slot, @h3c_stream::@kind : i64, !llvm.ptr
    cf.br ^ret(%slot : !llvm.ptr)
  ^ret(%res: !llvm.ptr):
    return %res : !llvm.ptr
  }

  //===-- request -------------------------------------------------------===//

  func.func private @hc_field(%f: !llvm.ptr, %i: i64, %n: !llvm.ptr, %nl: i64, %v: !llvm.ptr, %vl: i64) {
    %fsz = layout.size @qpack_field
    %o = arith.muli %i, %fsz : i64
    %r = llvm.getelementptr %f[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %n, %r, @qpack_field::@name : !llvm.ptr, !llvm.ptr
    layout.store %nl, %r, @qpack_field::@nlen : i64, !llvm.ptr
    layout.store %v, %r, @qpack_field::@value : !llvm.ptr, !llvm.ptr
    layout.store %vl, %r, @qpack_field::@vlen : i64, !llvm.ptr
    return
  }

  // Decimal digits of v >= 0 at out (at most 20); their count.
  func.func private @hc_decimal(%out: !llvm.ptr, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    %c20 = arith.constant 20 : i64
    %tmp = llvm.alloca %c1 x !llvm.array<24 x i8> : (i64) -> !llvm.ptr
    %r:2 = scf.while (%x = %v, %i = %c0) : (i64, i64) -> (i64, i64) {
      %first = arith.cmpi eq, %i, %c0 : i64
      %nz = arith.cmpi ne, %x, %c0 : i64
      %room = arith.cmpi slt, %i, %c20 : i64
      %go0 = arith.ori %first, %nz : i1
      %go = arith.andi %go0, %room : i1
      scf.condition(%go) %x, %i : i64, i64
    } do {
    ^bb0(%x: i64, %i: i64):
      %d = arith.remui %x, %c10 : i64
      %ch = arith.addi %d, %c48 : i64
      %b = arith.trunci %ch : i64 to i8
      %q = llvm.getelementptr %tmp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %q : i8, !llvm.ptr
      %x1 = arith.divui %x, %c10 : i64
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %x1, %i1 : i64, i64
    }
    %n = arith.addi %r#1, %c0 : i64
    scf.for %j = %c0 to %n step %c1 : i64 {
      %src0 = arith.subi %n, %j : i64
      %src = arith.subi %src0, %c1 : i64
      %qs = llvm.getelementptr %tmp[%src] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %qs : !llvm.ptr -> i8
      %qd = llvm.getelementptr %out[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %qd : i8, !llvm.ptr
    }
    return %n : i64
  }

  // Request content (the DATA frame's payload) as far as the stream takes
  // it; FIN with the last byte unless the request is kept open.  The rest
  // goes out from on_writable.
  func.func private @hc_send_content(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %e_internal = arith.constant 258 : i64
    %ko = layout.load %st, @h3c::@keep_open : !llvm.ptr -> i64
    %kopen = arith.cmpi ne, %ko, %c0 : i64
    %cfin = arith.constant 1 : i64
    %fin = arith.select %kopen, %c0, %cfin : i64
    %conn = layout.load %st, @h3c::@conn : !llvm.ptr -> !llvm.ptr
    %sid = layout.load %st, @h3c::@req_sid : !llvm.ptr -> i64
    %cp = layout.load %st, @h3c::@content : !llvm.ptr -> !llvm.ptr
    %cl = layout.load %st, @h3c::@content_len : !llvm.ptr -> i64
    %q = layout.load %st, @h3c::@content_queued : !llvm.ptr -> i64
    %left = arith.subi %cl, %q : i64
    %some = arith.cmpi sgt, %left, %c0 : i64
    %live = arith.cmpi sge, %sid, %c0 : i64
    %go = arith.andi %some, %live : i1
    scf.if %go {
      %src = llvm.getelementptr %cp[%q] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w = func.call @quic_stream_send(%conn, %sid, %src, %left, %fin) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %bad = arith.cmpi slt, %w, %c0 : i64
      scf.if %bad {
        func.call @hc_fail(%st, %e_internal) : (!llvm.ptr, i64) -> ()
      } else {
        %q2 = arith.addi %q, %w : i64
        layout.store %q2, %st, @h3c::@content_queued : i64, !llvm.ptr
      }
    }
    return
  }

  // 425 Too Early for a request sent in 0-RTT (RFC 8470 §5.2): the
  // response is discarded (STOP_SENDING H3_REQUEST_CANCELLED on its
  // stream) and the request goes out again, now in 1-RTT packets, on a new
  // stream once the server's SETTINGS are known.  Only once.
  func.func private @hc_retry(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %e_cancelled = arith.constant 268 : i64
    %conn = layout.load %st, @h3c::@conn : !llvm.ptr -> !llvm.ptr
    %old = layout.load %st, @h3c::@req_sid : !llvm.ptr -> i64
    func.call @quic_stream_stop_sending(%conn, %old, %e_cancelled) : (!llvm.ptr, i64, i64) -> ()
    %rec_i = arith.constant 8 : i64
    %rec = layout.addr %st, @h3c::@recs[%rec_i] : !llvm.ptr
    %pay = layout.load %rec, @h3c_stream::@buf : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%pay) : (!llvm.ptr) -> ()
    %rsz = layout.size @h3c_stream
    %z8 = arith.constant 0 : i8
    %zr = llvm.call @memset(%rec, %z8, %rsz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    layout.store %cm1, %rec, @h3c_stream::@id : i64, !llvm.ptr
    layout.store %cm1, %st, @h3c::@req_sid : i64, !llvm.ptr
    layout.store %c0, %st, @h3c::@phase : i64, !llvm.ptr
    layout.store %c0, %st, @h3c::@status : i64, !llvm.ptr
    layout.store %c0, %st, @h3c::@body_len : i64, !llvm.ptr
    layout.store %c0, %st, @h3c::@held_len : i64, !llvm.ptr
    layout.store %c0, %st, @h3c::@held_fin : i64, !llvm.ptr
    layout.store %c0, %st, @h3c::@content_queued : i64, !llvm.ptr
    layout.store %c0, %st, @h3c::@zrtt_sent : i64, !llvm.ptr
    %n = layout.load %st, @h3c::@retried : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %st, @h3c::@retried : i64, !llvm.ptr
    %settings = layout.load %st, @h3c::@settings_rcvd : !llvm.ptr -> i64
    %ready = arith.cmpi ne, %settings, %c0 : i64
    scf.if %ready {
      func.call @hc_send_request(%st) : (!llvm.ptr) -> ()
    }
    return
  }

  // Encodes and sends the request (the server's SETTINGS arrived, or in
  // 0-RTT right after the ClientHello).  After the server's GOAWAY the
  // request is not sent: the result asks for a new connection (-11).
  func.func private @hc_send_request(%st: !llvm.ptr) {
    %dr = layout.load %st, @h3c::@draining : !llvm.ptr -> i64
    %c0g = arith.constant 0 : i64
    %drn = arith.cmpi ne, %dr, %c0g : i64
    cf.cond_br %drn, ^unsent, ^go
  ^unsent:
    %eagain = arith.constant -11 : i64
    func.call @hc_finish(%st, %eagain) : (!llvm.ptr, i64) -> ()
    return
  ^go:
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %slack = arith.constant 300 : i64
    %e_internal = arith.constant 258 : i64
    %enomem = arith.constant -12 : i64
    %conn = layout.load %st, @h3c::@conn : !llvm.ptr -> !llvm.ptr
    %mp0 = layout.load %st, @h3c::@method : !llvm.ptr -> !llvm.ptr
    %ml0 = layout.load %st, @h3c::@method_len : !llvm.ptr -> i64
    %clen = layout.load %st, @h3c::@content_len : !llvm.ptr -> i64
    %hasc = arith.cmpi sgt, %clen, %c0 : i64
    %nometh = arith.cmpi eq, %ml0, %c0 : i64
    %vget = llvm.mlir.addressof @hc_v_get : !llvm.ptr
    %mp = llvm.select %nometh, %vget, %mp0 : i1, !llvm.ptr
    %ml = arith.select %nometh, %c3, %ml0 : i64
    %enc = layout.load %st, @h3c::@enc : !llvm.ptr -> !llvm.ptr
    %ap = layout.load %st, @h3c::@authority : !llvm.ptr -> !llvm.ptr
    %al = layout.load %st, @h3c::@auth_len : !llvm.ptr -> i64
    %pp0 = layout.load %st, @h3c::@path : !llvm.ptr -> !llvm.ptr
    %pl0 = layout.load %st, @h3c::@path_len : !llvm.ptr -> i64
    %nopath = arith.cmpi eq, %pl0, %c0 : i64
    %root = llvm.mlir.addressof @hc_slash : !llvm.ptr
    %pp = llvm.select %nopath, %root, %pp0 : i1, !llvm.ptr
    %pl = arith.select %nopath, %c1, %pl0 : i64
    %sid = func.call @quic_stream_open(%conn, %c1) : (!llvm.ptr, i64) -> i64
    %sbad = arith.cmpi slt, %sid, %c0 : i64
    cf.cond_br %sbad, ^fail, ^fields
  ^fields:
    layout.store %sid, %st, @h3c::@req_sid : i64, !llvm.ptr
    %rec_i = arith.constant 8 : i64
    %rec = layout.addr %st, @h3c::@recs[%rec_i] : !llvm.ptr
    layout.store %sid, %rec, @h3c_stream::@id : i64, !llvm.ptr
    // Six @qpack_field entries: method, scheme, authority, path,
    // user-agent and an optional content-length.
    %fsz = layout.size @qpack_field
    %c6f = arith.constant 6 : i64
    %fall = arith.muli %fsz, %c6f : i64
    %f = llvm.alloca %fall x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %nm = llvm.mlir.addressof @hc_n_method : !llvm.ptr
    %ns = llvm.mlir.addressof @hc_n_scheme : !llvm.ptr
    %vs = llvm.mlir.addressof @hc_v_https : !llvm.ptr
    %na = llvm.mlir.addressof @hc_n_authority : !llvm.ptr
    %np = llvm.mlir.addressof @hc_n_path : !llvm.ptr
    %nu = llvm.mlir.addressof @hc_n_ua : !llvm.ptr
    %vu = llvm.mlir.addressof @hc_v_ua : !llvm.ptr
    func.call @hc_field(%f, %c0, %nm, %c7, %mp, %ml) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @hc_field(%f, %c1, %ns, %c7, %vs, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @hc_field(%f, %c2, %na, %c10, %ap, %al) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %c5n = arith.constant 5 : i64
    func.call @hc_field(%f, %c3, %np, %c5n, %pp, %pl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @hc_field(%f, %c4, %nu, %c10, %vu, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    // content-length for a request with content (RFC 9114 §4.1.2).
    %digits = llvm.alloca %c1 x !llvm.array<24 x i8> : (i64) -> !llvm.ptr
    %dl = func.call @hc_decimal(%digits, %clen) : (!llvm.ptr, i64) -> i64
    %ncl = llvm.mlir.addressof @hc_n_clen : !llvm.ptr
    %c14 = arith.constant 14 : i64
    func.call @hc_field(%f, %c5, %ncl, %c14, %digits, %dl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %nfields = arith.select %hasc, %c6f, %c5 : i64
    %t00 = arith.addi %al, %pl : i64
    %t0 = arith.addi %t00, %ml : i64
    %cap = arith.addi %t0, %slack : i64
    %fcap0 = arith.addi %cap, %c16 : i64
    %fcap = arith.addi %fcap0, %c16 : i64
    %buf = llvm.call @alloc(%fcap) : (i64) -> !llvm.ptr
    %bnull_z = llvm.mlir.zero : !llvm.ptr
    %bnull = llvm.icmp "eq" %buf, %bnull_z : !llvm.ptr
    cf.cond_br %bnull, ^nomem, ^encode
  ^nomem:
    func.call @hc_finish(%st, %enomem) : (!llvm.ptr, i64) -> ()
    func.call @hc_fail(%st, %e_internal) : (!llvm.ptr, i64) -> ()
    cf.br ^ret
  ^encode:
    %sec = llvm.getelementptr %buf[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n = func.call @qpack_enc_section(%enc, %sid, %f, %nfields, %sec, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %nbad = arith.cmpi slt, %n, %c0 : i64
    cf.cond_br %nbad, ^encfail, ^frame
  ^encfail:
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    cf.br ^fail
  ^frame:
    // Encoder-stream inserts first, then HEADERS (with FIN unless content
    // follows in a DATA frame).
    %fl = func.call @hc_flush(%st) : (!llvm.ptr) -> i64
    %flbad = arith.cmpi ne, %fl, %c0 : i64
    cf.cond_br %flbad, ^drop, ^send
  ^drop:
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    cf.br ^ret
  ^send:
    %hdr = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %h = func.call @h3_frame_put(%hdr, %c1, %n) : (!llvm.ptr, i64, i64) -> i64
    %start = arith.subi %c16, %h : i64
    %fp = llvm.getelementptr %buf[%start] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x = llvm.call @memcpy(%fp, %hdr, %h) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %tot0 = arith.addi %h, %n : i64
    // The DATA frame header goes right after the section.
    %dh = llvm.getelementptr %fp[%tot0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %c0d = arith.constant 0 : i64
    %dhl0 = func.call @h3_frame_put(%dh, %c0d, %clen) : (!llvm.ptr, i64, i64) -> i64
    %dhl = arith.select %hasc, %dhl0, %c0 : i64
    %tot = arith.addi %tot0, %dhl : i64
    %ko = layout.load %st, @h3c::@keep_open : !llvm.ptr -> i64
    %kopen = arith.cmpi ne, %ko, %c0 : i64
    %nofin = arith.ori %hasc, %kopen : i1
    %hfin = arith.select %nofin, %c0, %c1 : i64
    // Sent in 0-RTT packets while the 0-RTT outcome is open.
    %zs = func.call @quic_conn_early(%conn) : (!llvm.ptr) -> i64
    %inz = arith.cmpi eq, %zs, %c1 : i64
    %inzi = arith.extui %inz : i1 to i64
    layout.store %inzi, %st, @h3c::@zrtt_sent : i64, !llvm.ptr
    %r = func.call @quic_stream_send(%conn, %sid, %fp, %tot, %hfin) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %all = arith.cmpi eq, %r, %tot : i64
    cf.cond_br %all, ^content, ^fail
  ^content:
    layout.store %c0, %st, @h3c::@content_queued : i64, !llvm.ptr
    scf.if %hasc {
      func.call @hc_send_content(%st) : (!llvm.ptr) -> ()
    }
    cf.br ^ret
  ^fail:
    func.call @hc_fail(%st, %e_internal) : (!llvm.ptr, i64) -> ()
    cf.br ^ret
  ^ret:
    return
  }

  //===-- response ------------------------------------------------------===//

  // qpack_dec_section callback (ctx = state): records :status; other
  // pseudo-header fields are malformed (§4.3.2).
  func.func private @hc_on_field(%st: !llvm.ptr, %n: !llvm.ptr, %nl: i64, %v: !llvm.ptr, %vl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c58 = arith.constant 58 : i64
    %c100 = arith.constant 100 : i64
    %c599 = arith.constant 599 : i64
    %cm1 = arith.constant -1 : i64
    %ebadmsg = arith.constant -74 : i64
    %empty = arith.cmpi eq, %nl, %c0 : i64
    cf.cond_br %empty, ^ret(%ebadmsg : i64), ^first
  ^first:
    %b = func.call @ld8(%n, %c0) : (!llvm.ptr, i64) -> i64
    %pseudo = arith.cmpi eq, %b, %c58 : i64
    cf.cond_br %pseudo, ^status, ^ret(%c0 : i64)
  ^status:
    %ns = llvm.mlir.addressof @hc_n_status : !llvm.ptr
    %iss = func.call @same(%n, %nl, %ns, %c7) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %prev = layout.load %st, @h3c::@cur_status : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %prev, %cm1 : i64
    %three = arith.cmpi eq, %vl, %c3 : i64
    %a = arith.andi %iss, %fresh : i1
    %ok = arith.andi %a, %three : i1
    cf.cond_br %ok, ^value, ^ret(%ebadmsg : i64)
  ^value:
    %code = func.call @decimal(%v, %vl, %c599) : (!llvm.ptr, i64, i64) -> i64
    %lo = arith.cmpi slt, %code, %c100 : i64
    cf.cond_br %lo, ^ret(%ebadmsg : i64), ^store
  ^store:
    layout.store %code, %st, @h3c::@cur_status : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // The collected HEADERS payload of the request stream: decode it.
  // 0 continue | 1 blocked | 2 stop (finished or failed).
  func.func private @hc_headers(%st: !llvm.ptr, %rec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c200 = arith.constant 200 : i64
    %cm1 = arith.constant -1 : i64
    %eproto = arith.constant -71 : i64
    %ebadmsg = arith.constant -74 : i64
    %e_qpack = arith.constant 512 : i64
    %e_message = arith.constant 270 : i64
    %e_internal = arith.constant 258 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %dec = layout.load %st, @h3c::@dec : !llvm.ptr -> !llvm.ptr
    %sid = layout.load %st, @h3c::@req_sid : !llvm.ptr -> i64
    %buf = layout.load %rec, @h3c_stream::@buf : !llvm.ptr -> !llvm.ptr
    %fill = layout.load %rec, @h3c_stream::@buf_len : !llvm.ptr -> i64
    layout.store %cm1, %st, @h3c::@cur_status : i64, !llvm.ptr
    %fp = work.fn_addr @hc_on_field
    %r = func.call @qpack_dec_section(%dec, %sid, %buf, %fill, %fp, %st) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %blocked = arith.cmpi eq, %r, %c1 : i64
    cf.cond_br %blocked, ^block, ^decoded
  ^block:
    layout.store %c2, %st, @h3c::@phase : i64, !llvm.ptr
    cf.br ^ret(%c1 : i64)
  ^decoded:
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    layout.store %null, %rec, @h3c_stream::@buf : !llvm.ptr, !llvm.ptr
    %isq = arith.cmpi eq, %r, %eproto : i64
    cf.cond_br %isq, ^qfail, ^d2
  ^qfail:
    func.call @hc_fail(%st, %e_qpack) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c2 : i64)
  ^d2:
    %ismsg = arith.cmpi eq, %r, %ebadmsg : i64
    cf.cond_br %ismsg, ^malformed, ^d3
  ^d3:
    %other = arith.cmpi ne, %r, %c0 : i64
    cf.cond_br %other, ^internal, ^acked
  ^internal:
    func.call @hc_finish(%st, %r) : (!llvm.ptr, i64) -> ()
    func.call @hc_fail(%st, %e_internal) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c2 : i64)
  ^acked:
    %fl = func.call @hc_flush(%st) : (!llvm.ptr) -> i64
    %flbad = arith.cmpi ne, %fl, %c0 : i64
    cf.cond_br %flbad, ^ret(%c2 : i64), ^phase
  ^phase:
    %ph = layout.load %st, @h3c::@phase : !llvm.ptr -> i64
    %final = arith.cmpi eq, %ph, %c1 : i64
    cf.cond_br %final, ^ret(%c0 : i64), ^status
  ^status:
    // A final response needs :status; 1xx responses are skipped.
    %code = layout.load %st, @h3c::@cur_status : !llvm.ptr -> i64
    %none = arith.cmpi slt, %code, %c0 : i64
    cf.cond_br %none, ^malformed, ^s2
  ^s2:
    %interim = arith.cmpi slt, %code, %c200 : i64
    cf.cond_br %interim, ^back, ^set
  ^back:
    layout.store %c0, %st, @h3c::@phase : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^set:
    %c425 = arith.constant 425 : i64
    %is425 = arith.cmpi eq, %code, %c425 : i64
    %wasz = layout.load %st, @h3c::@zrtt_sent : !llvm.ptr -> i64
    %tries = layout.load %st, @h3c::@retried : !llvm.ptr -> i64
    %wz = arith.cmpi ne, %wasz, %c0 : i64
    %first = arith.cmpi eq, %tries, %c0 : i64
    %r0 = arith.andi %is425, %wz : i1
    %retry = arith.andi %r0, %first : i1
    cf.cond_br %retry, ^again, ^final
  ^again:
    func.call @hc_retry(%st) : (!llvm.ptr) -> ()
    cf.br ^ret(%c2 : i64)
  ^final:
    layout.store %code, %st, @h3c::@status : i64, !llvm.ptr
    layout.store %c1, %st, @h3c::@phase : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^malformed:
    func.call @hc_finish(%st, %ebadmsg) : (!llvm.ptr, i64) -> ()
    func.call @hc_fail(%st, %e_message) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c2 : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // DATA payload bytes: copied to the body. 0 | 2 (body too long: the
  // request stream is cancelled, a stream error that keeps the
  // connection, §4.1.1).
  func.func private @hc_data(%st: !llvm.ptr, %src: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %emsgsize = arith.constant -90 : i64
    %e_cancelled = arith.constant 268 : i64
    %body = layout.load %st, @h3c::@body : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %st, @h3c::@cap : !llvm.ptr -> i64
    %len = layout.load %st, @h3c::@body_len : !llvm.ptr -> i64
    %end = arith.addi %len, %n : i64
    %over = arith.cmpi ugt, %end, %cap : i64
    cf.cond_br %over, ^big, ^copy
  ^big:
    func.call @hc_finish(%st, %emsgsize) : (!llvm.ptr, i64) -> ()
    %conn = layout.load %st, @h3c::@conn : !llvm.ptr -> !llvm.ptr
    %sid = layout.load %st, @h3c::@req_sid : !llvm.ptr -> i64
    func.call @quic_stream_stop_sending(%conn, %sid, %e_cancelled) : (!llvm.ptr, i64, i64) -> ()
    func.call @quic_stream_reset(%conn, %sid, %e_cancelled) : (!llvm.ptr, i64, i64) -> ()
    cf.br ^ret(%c2 : i64)
  ^copy:
    %d = llvm.getelementptr %body[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x = llvm.call @memcpy(%d, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %end, %st, @h3c::@body_len : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // HTTP/2 frame types reserved in HTTP/3 (§7.2.8).
  func.func private @hc_h2_type(%t: i64) -> i1 {
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %a = arith.cmpi eq, %t, %c2 : i64
    %b = arith.cmpi eq, %t, %c6 : i64
    %c = arith.cmpi eq, %t, %c8 : i64
    %d = arith.cmpi eq, %t, %c9 : i64
    %ab = arith.ori %a, %b : i1
    %cd = arith.ori %c, %d : i1
    %r = arith.ori %ab, %cd : i1
    return %r : i1
  }

  // A frame header on the request (kind 0) or control (kind 2) stream:
  // 0 | 2 (connection failed).  Collected payloads go to rec+56.
  func.func private @hc_frame_start(%st: !llvm.ptr, %rec: !llvm.ptr, %t: i64, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %hcap = arith.constant 16448 : i64
    %scap = arith.constant 4096 : i64
    %emsgsize = arith.constant -90 : i64
    %enomem = arith.constant -12 : i64
    %e_internal = arith.constant 258 : i64
    %e_unexpected = arith.constant 261 : i64
    %e_load = arith.constant 263 : i64
    %e_id = arith.constant 264 : i64
    %e_missing = arith.constant 266 : i64
    %e_cancelled = arith.constant 268 : i64
    layout.store %t, %rec, @h3c_stream::@ftype : i64, !llvm.ptr
    layout.store %len, %rec, @h3c_stream::@fleft : i64, !llvm.ptr
    %kind = layout.load %rec, @h3c_stream::@kind : !llvm.ptr -> i64
    %h2 = func.call @hc_h2_type(%t) : (i64) -> i1
    %isdata = arith.cmpi eq, %t, %c0 : i64
    %isheaders = arith.cmpi eq, %t, %c1 : i64
    %iscancel = arith.cmpi eq, %t, %c3 : i64
    %issettings = arith.cmpi eq, %t, %c4 : i64
    %ispush = arith.cmpi eq, %t, %c5 : i64
    %isgoaway = arith.cmpi eq, %t, %c7 : i64
    %ismaxpush = arith.cmpi eq, %t, %c13 : i64
    %ctrl = arith.cmpi eq, %kind, %c2 : i64
    cf.cond_br %ctrl, ^control, ^req
  ^control:
    %seen = layout.load %rec, @h3c_stream::@first_seen : !llvm.ptr -> i64
    %first = arith.cmpi eq, %seen, %c0 : i64
    layout.store %c1, %rec, @h3c_stream::@first_seen : i64, !llvm.ptr
    cf.cond_br %first, ^cfirst, ^cnext
  ^cfirst:
    %sbig = arith.cmpi ugt, %len, %scap : i64
    cf.cond_br %issettings, ^csize, ^fail(%e_missing : i64)
  ^csize:
    cf.cond_br %sbig, ^fail(%e_load : i64), ^collect
  ^cnext:
    %x0 = arith.ori %issettings, %isdata : i1
    %x1 = arith.ori %x0, %isheaders : i1
    %x2 = arith.ori %x1, %ispush : i1
    %cbad = arith.ori %x2, %h2 : i1
    cf.cond_br %cbad, ^fail(%e_unexpected : i64), ^cgoaway
  ^cgoaway:
    // GOAWAY (§7.2.6): one varint, collected for hc_frame_end.
    cf.cond_br %isgoaway, ^gsize, ^ret(%c0 : i64)
  ^gsize:
    %c8g = arith.constant 8 : i64
    %e_frame = arith.constant 262 : i64
    %gbig = arith.cmpi ugt, %len, %c8g : i64
    cf.cond_br %gbig, ^fail(%e_frame : i64), ^collect
  ^req:
    cf.cond_br %ispush, ^fail(%e_id : i64), ^r2
  ^r2:
    %ph = layout.load %st, @h3c::@phase : !llvm.ptr -> i64
    %nofinal = arith.cmpi ne, %ph, %c1 : i64
    %early = arith.andi %isdata, %nofinal : i1
    %y0 = arith.ori %iscancel, %issettings : i1
    %y1 = arith.ori %y0, %isgoaway : i1
    %y2 = arith.ori %y1, %ismaxpush : i1
    %y3 = arith.ori %y2, %h2 : i1
    %rbad = arith.ori %y3, %early : i1
    cf.cond_br %rbad, ^fail(%e_unexpected : i64), ^r3
  ^r3:
    cf.cond_br %isheaders, ^hsize, ^ret(%c0 : i64)
  ^hsize:
    %hbig = arith.cmpi ugt, %len, %hcap : i64
    cf.cond_br %hbig, ^toobig, ^collect
  ^toobig:
    func.call @hc_finish(%st, %emsgsize) : (!llvm.ptr, i64) -> ()
    cf.br ^fail(%e_cancelled : i64)
  ^collect:
    %sz = arith.maxui %len, %c1 : i64
    %buf = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
    %bnull_z = llvm.mlir.zero : !llvm.ptr
    %bnull = llvm.icmp "eq" %buf, %bnull_z : !llvm.ptr
    cf.cond_br %bnull, ^nomem, ^cset
  ^nomem:
    func.call @hc_finish(%st, %enomem) : (!llvm.ptr, i64) -> ()
    cf.br ^fail(%e_internal : i64)
  ^cset:
    layout.store %buf, %rec, @h3c_stream::@buf : !llvm.ptr, !llvm.ptr
    layout.store %c0, %rec, @h3c_stream::@buf_len : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^fail(%code: i64):
    func.call @hc_fail(%st, %code) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c2 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // A collected payload is complete: 0 | 1 (blocked) | 2 (stop).
  func.func private @hc_frame_end(%st: !llvm.ptr, %rec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %e_internal = arith.constant 258 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = layout.load %rec, @h3c_stream::@buf : !llvm.ptr -> !llvm.ptr
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %buf, %none_z : !llvm.ptr
    cf.cond_br %none, ^ret(%c0 : i64), ^which
  ^which:
    %kind = layout.load %rec, @h3c_stream::@kind : !llvm.ptr -> i64
    %ctrl = arith.cmpi eq, %kind, %c2 : i64
    cf.cond_br %ctrl, ^control, ^headers
  ^headers:
    %h = func.call @hc_headers(%st, %rec) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%h : i64)
  ^control:
    %ft = layout.load %rec, @h3c_stream::@ftype : !llvm.ptr -> i64
    %c7 = arith.constant 7 : i64
    %isgo = arith.cmpi eq, %ft, %c7 : i64
    cf.cond_br %isgo, ^goaway, ^settings
  ^goaway:
    %g = func.call @hc_goaway(%st, %rec) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%g : i64)
  ^settings:
    %osz = layout.size @h3_settings
    %out = llvm.alloca %osz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %fill = layout.load %rec, @h3c_stream::@buf_len : !llvm.ptr -> i64
    %code = func.call @h3_settings_parse(%buf, %fill, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    layout.store %null, %rec, @h3c_stream::@buf : !llvm.ptr, !llvm.ptr
    %bad = arith.cmpi ne, %code, %c0 : i64
    cf.cond_br %bad, ^fail(%code : i64), ^dgram
  ^dgram:
    // SETTINGS_H3_DATAGRAM = 1 needs the QUIC max_datagram_frame_size
    // (RFC 9297 §2.1.1, RFC 9221 §3), else H3_SETTINGS_ERROR.
    %dg = layout.load %out, @h3_settings::@h3_datagram : !llvm.ptr -> i64
    %conn = layout.load %st, @h3c::@conn : !llvm.ptr -> !llvm.ptr
    %c36 = arith.constant 36 : i64
    %qdg = func.call @quic_conn_stat(%conn, %c36) : (!llvm.ptr, i64) -> i64
    %wants = arith.cmpi ne, %dg, %c0 : i64
    %noq = arith.cmpi sle, %qdg, %c0 : i64
    %dgbad = arith.andi %wants, %noq : i1
    %e_settings = arith.constant 265 : i64
    layout.store %dg, %st, @h3c::@peer_dgram : i64, !llvm.ptr
    cf.cond_br %dgbad, ^fail(%e_settings : i64), ^apply
  ^apply:
    %enc = layout.load %st, @h3c::@enc : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %out, @h3_settings::@qpack_cap : !llvm.ptr -> i64
    %blk = layout.load %out, @h3_settings::@qpack_blocked : !llvm.ptr -> i64
    %r = func.call @qpack_enc_settings(%enc, %cap, %blk) : (!llvm.ptr, i64, i64) -> i64
    %rbad = arith.cmpi ne, %r, %c0 : i64
    cf.cond_br %rbad, ^fail(%e_internal : i64), ^request
  ^request:
    layout.store %c1, %st, @h3c::@settings_rcvd : i64, !llvm.ptr
    // Unless it already went out in 0-RTT.
    %rsid = layout.load %st, @h3c::@req_sid : !llvm.ptr -> i64
    %unsent = arith.cmpi slt, %rsid, %c0 : i64
    scf.if %unsent {
      func.call @hc_send_request(%st) : (!llvm.ptr) -> ()
    }
    cf.br ^ret(%c0 : i64)
  ^fail(%fc: i64):
    func.call @hc_fail(%st, %fc) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c2 : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // The server's GOAWAY (§5.2, §7.2.6): a client-initiated bidirectional
  // stream id (else H3_ID_ERROR), never larger than an earlier one (else
  // H3_ID_ERROR), exactly one varint (else H3_FRAME_ERROR).  The
  // connection drains: no new requests (the pool drops it), and a request
  // at or above the id was not processed: it is abandoned
  // (H3_REQUEST_CANCELLED) and ends with -11, which sends it to a new
  // connection.  0 | 2.
  func.func private @hc_goaway(%st: !llvm.ptr, %rec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %e_frame = arith.constant 262 : i64
    %e_id = arith.constant 264 : i64
    %e_cancelled = arith.constant 268 : i64
    %eagain = arith.constant -11 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = layout.load %rec, @h3c_stream::@buf : !llvm.ptr -> !llvm.ptr
    %fill = layout.load %rec, @h3c_stream::@buf_len : !llvm.ptr -> i64
    %id = func.call @h3_goaway_parse(%buf, %fill) : (!llvm.ptr, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    layout.store %null, %rec, @h3c_stream::@buf : !llvm.ptr, !llvm.ptr
    %bad = arith.cmpi slt, %id, %c0 : i64
    cf.cond_br %bad, ^fail(%e_frame : i64), ^check
  ^check:
    %low = arith.andi %id, %c3 : i64
    %notbidi = arith.cmpi ne, %low, %c0 : i64
    %dr = layout.load %st, @h3c::@draining : !llvm.ptr -> i64
    %prev = layout.load %st, @h3c::@goaway_id : !llvm.ptr -> i64
    %seen = arith.cmpi ne, %dr, %c0 : i64
    %up = arith.cmpi sgt, %id, %prev : i64
    %grew = arith.andi %seen, %up : i1
    %idbad = arith.ori %notbidi, %grew : i1
    cf.cond_br %idbad, ^fail(%e_id : i64), ^drain
  ^drain:
    layout.store %c1, %st, @h3c::@draining : i64, !llvm.ptr
    layout.store %id, %st, @h3c::@goaway_id : i64, !llvm.ptr
    %res = layout.load %st, @h3c::@result : !llvm.ptr -> i64
    %sid = layout.load %st, @h3c::@req_sid : !llvm.ptr -> i64
    %running = arith.cmpi eq, %res, %c0 : i64
    %sent = arith.cmpi sge, %sid, %c0 : i64
    %above = arith.cmpi sge, %sid, %id : i64
    %a0 = arith.andi %running, %sent : i1
    %lost = arith.andi %a0, %above : i1
    cf.cond_br %lost, ^abandon, ^ret(%c0 : i64)
  ^abandon:
    %conn = layout.load %st, @h3c::@conn : !llvm.ptr -> !llvm.ptr
    func.call @quic_stream_stop_sending(%conn, %sid, %e_cancelled) : (!llvm.ptr, i64, i64) -> ()
    func.call @quic_stream_reset(%conn, %sid, %e_cancelled) : (!llvm.ptr, i64, i64) -> ()
    func.call @hc_finish(%st, %eagain) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^fail(%code: i64):
    func.call @hc_fail(%st, %code) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c2 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Server unidirectional stream type t (§6.2): 0 | 2 (stop).
  func.func private @hc_uni_type(%st: !llvm.ptr, %rec: !llvm.ptr, %t: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %e_creation = arith.constant 259 : i64
    %e_id = arith.constant 264 : i64
    %ispush = arith.cmpi eq, %t, %c1 : i64
    cf.cond_br %ispush, ^fail(%e_id : i64), ^known
  ^known:
    %isctl = arith.cmpi eq, %t, %c0 : i64
    %isenc = arith.cmpi eq, %t, %c2 : i64
    %isdec = arith.cmpi eq, %t, %c3 : i64
    %b0 = arith.select %isdec, %c4, %c0 : i64
    %b1 = arith.select %isenc, %c2, %b0 : i64
    %bit = arith.select %isctl, %c1, %b1 : i64
    %unknown = arith.cmpi eq, %bit, %c0 : i64
    cf.cond_br %unknown, ^ignore, ^critical
  ^ignore:
    %conn = layout.load %st, @h3c::@conn : !llvm.ptr -> !llvm.ptr
    %sid = layout.load %rec, @h3c_stream::@id : !llvm.ptr -> i64
    func.call @quic_stream_stop_sending(%conn, %sid, %e_creation) : (!llvm.ptr, i64, i64) -> ()
    layout.store %c4, %rec, @h3c_stream::@kind : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^critical:
    %seen = layout.load %st, @h3c::@crit_seen : !llvm.ptr -> i64
    %dup = arith.andi %seen, %bit : i64
    %again = arith.cmpi ne, %dup, %c0 : i64
    cf.cond_br %again, ^fail(%e_creation : i64), ^accept
  ^accept:
    %ns = arith.ori %seen, %bit : i64
    layout.store %ns, %st, @h3c::@crit_seen : i64, !llvm.ptr
    %kq = arith.select %isenc, %c3, %c5 : i64
    %k = arith.select %isctl, %c2, %kq : i64
    layout.store %k, %rec, @h3c_stream::@kind : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^fail(%code: i64):
    func.call @hc_fail(%st, %code) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c2 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // QPACK stream bytes (kind 3 encoder, 5 decoder): 0 | 2.  Encoder-stream
  // input may unblock the response section.
  func.func private @hc_qpack(%st: !llvm.ptr, %kind: i64, %data: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %eproto = arith.constant -71 : i64
    %e_internal = arith.constant 258 : i64
    %e_encstream = arith.constant 513 : i64
    %e_decstream = arith.constant 514 : i64
    %isenc = arith.cmpi eq, %kind, %c3 : i64
    %isdec = arith.cmpi eq, %kind, %c5 : i64
    cf.cond_br %isenc, ^enc, ^k2
  ^k2:
    cf.cond_br %isdec, ^dec, ^ret(%c0 : i64)
  ^enc:
    %dobj = layout.load %st, @h3c::@dec : !llvm.ptr -> !llvm.ptr
    %r = func.call @qpack_dec_encoder_input(%dobj, %data, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %rbad = arith.cmpi slt, %r, %c0 : i64
    %rproto = arith.cmpi eq, %r, %eproto : i64
    %rcode = arith.select %rproto, %e_encstream, %e_internal : i64
    cf.cond_br %rbad, ^fail(%rcode : i64), ^unblock
  ^unblock:
    %u = func.call @qpack_dec_unblocked(%dobj) : (!llvm.ptr) -> i64
    %any = arith.cmpi sge, %u, %c0 : i64
    cf.cond_br %any, ^resume, ^flush
  ^resume:
    %rr = func.call @hc_resume(%st) : (!llvm.ptr) -> i64
    cf.br ^ret(%rr : i64)
  ^flush:
    %f = func.call @hc_flush(%st) : (!llvm.ptr) -> i64
    %fbad = arith.cmpi ne, %f, %c0 : i64
    %fr = arith.select %fbad, %c2, %c0 : i64
    cf.br ^ret(%fr : i64)
  ^dec:
    %eobj = layout.load %st, @h3c::@enc : !llvm.ptr -> !llvm.ptr
    %d = func.call @qpack_enc_decoder_input(%eobj, %data, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %dbad = arith.cmpi slt, %d, %c0 : i64
    %dproto = arith.cmpi eq, %d, %eproto : i64
    %dcode = arith.select %dproto, %e_decstream, %e_internal : i64
    cf.cond_br %dbad, ^fail(%dcode : i64), ^ret(%c0 : i64)
  ^fail(%code: i64):
    func.call @hc_fail(%st, %code) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c2 : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // Parses n bytes of the stream of rec: (status, bytes consumed); status
  // 0 all consumed | 1 response section blocked (the rest is not consumed)
  // | 2 stop.
  func.func private @hc_feed(%st: !llvm.ptr, %rec: !llvm.ptr, %data: !llvm.ptr, %n: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %true = arith.constant true
    %tslot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %lslot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hdr = layout.addr %rec, @h3c_stream::@hdr : !llvm.ptr
    cf.br ^loop(%c0 : i64)
  ^loop(%pos: i64):
    %done = arith.cmpi sge, %pos, %n : i64
    cf.cond_br %done, ^ret(%c0, %n : i64, i64), ^dispatch
  ^dispatch:
    %kind = layout.load %rec, @h3c_stream::@kind : !llvm.ptr -> i64
    %left = arith.subi %n, %pos : i64
    %src = llvm.getelementptr %data[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %hl = layout.load %rec, @h3c_stream::@hdr_len : !llvm.ptr -> i64
    %hdst = llvm.getelementptr %hdr[%hl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %isuni = arith.cmpi eq, %kind, %c1 : i64
    %qp = arith.cmpi uge, %kind, %c3 : i64
    cf.cond_br %isuni, ^uni, ^d2
  ^d2:
    cf.cond_br %qp, ^qpack, ^d3
  ^qpack:
    %qr = func.call @hc_qpack(%st, %kind, %src, %left) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^ret(%qr, %n : i64, i64)
  ^d3:
    %rem = layout.load %rec, @h3c_stream::@fleft : !llvm.ptr -> i64
    %inpay = arith.cmpi ugt, %rem, %c0 : i64
    cf.cond_br %inpay, ^payload, ^header
  ^uni:
    %uroom = arith.subi %c8, %hl : i64
    %utake = func.call @minu(%uroom, %left) : (i64, i64) -> i64
    %ux = llvm.call @memcpy(%hdst, %src, %utake) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %utot = arith.addi %hl, %utake : i64
    %ur = func.call @quic_varint_get(%hdr, %utot, %tslot) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %uinc = arith.cmpi slt, %ur, %c0 : i64
    cf.cond_br %uinc, ^umore, ^utype
  ^umore:
    layout.store %utot, %rec, @h3c_stream::@hdr_len : i64, !llvm.ptr
    %upos = arith.addi %pos, %utake : i64
    cf.br ^loop(%upos : i64)
  ^utype:
    layout.store %c0, %rec, @h3c_stream::@hdr_len : i64, !llvm.ptr
    %ut = llvm.load %tslot : !llvm.ptr -> i64
    %uused = arith.subi %ur, %hl : i64
    %upos2 = arith.addi %pos, %uused : i64
    %urc = func.call @hc_uni_type(%st, %rec, %ut) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ustop = arith.cmpi ne, %urc, %c0 : i64
    cf.cond_br %ustop, ^ret(%c2, %n : i64, i64), ^loop(%upos2 : i64)
  ^payload:
    %k = func.call @minu(%rem, %left) : (i64, i64) -> i64
    %buf = layout.load %rec, @h3c_stream::@buf : !llvm.ptr -> !llvm.ptr
    %nobuf_z = llvm.mlir.zero : !llvm.ptr
    %nobuf = llvm.icmp "eq" %buf, %nobuf_z : !llvm.ptr
    %ft = layout.load %rec, @h3c_stream::@ftype : !llvm.ptr -> i64
    %isdata = arith.cmpi eq, %ft, %c0 : i64
    %isreq = arith.cmpi eq, %kind, %c0 : i64
    %body = arith.andi %isdata, %isreq : i1
    cf.cond_br %nobuf, ^pdata, ^pcollect
  ^pcollect:
    %fill = layout.load %rec, @h3c_stream::@buf_len : !llvm.ptr -> i64
    %hp = llvm.getelementptr %buf[%fill] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cx = llvm.call @memcpy(%hp, %src, %k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %fill1 = arith.addi %fill, %k : i64
    layout.store %fill1, %rec, @h3c_stream::@buf_len : i64, !llvm.ptr
    cf.br ^padv
  ^pdata:
    cf.cond_br %body, ^pbody, ^padv
  ^pbody:
    %dr = func.call @hc_data(%st, %src, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %dstop = arith.cmpi ne, %dr, %c0 : i64
    cf.cond_br %dstop, ^ret(%c2, %n : i64, i64), ^padv
  ^padv:
    %rem1 = arith.subi %rem, %k : i64
    layout.store %rem1, %rec, @h3c_stream::@fleft : i64, !llvm.ptr
    %ppos = arith.addi %pos, %k : i64
    %pend = arith.cmpi eq, %rem1, %c0 : i64
    cf.cond_br %pend, ^fend(%ppos : i64), ^loop(%ppos : i64)
  ^header:
    %hroom = arith.subi %c16, %hl : i64
    %htake = func.call @minu(%hroom, %left) : (i64, i64) -> i64
    %hx = llvm.call @memcpy(%hdst, %src, %htake) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %htot = arith.addi %hl, %htake : i64
    %hr = func.call @h3_frame_parse(%hdr, %htot, %tslot, %lslot) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %hinc = arith.cmpi slt, %hr, %c0 : i64
    cf.cond_br %hinc, ^hmore, ^hframe
  ^hmore:
    layout.store %htot, %rec, @h3c_stream::@hdr_len : i64, !llvm.ptr
    %hpos = arith.addi %pos, %htake : i64
    cf.br ^loop(%hpos : i64)
  ^hframe:
    layout.store %c0, %rec, @h3c_stream::@hdr_len : i64, !llvm.ptr
    %ftype = llvm.load %tslot : !llvm.ptr -> i64
    %flen = llvm.load %lslot : !llvm.ptr -> i64
    %hused = arith.subi %hr, %hl : i64
    %hpos2 = arith.addi %pos, %hused : i64
    %frc = func.call @hc_frame_start(%st, %rec, %ftype, %flen) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %fstop = arith.cmpi ne, %frc, %c0 : i64
    cf.cond_br %fstop, ^ret(%c2, %n : i64, i64), ^hempty
  ^hempty:
    %empty = arith.cmpi eq, %flen, %c0 : i64
    cf.cond_br %empty, ^fend(%hpos2 : i64), ^loop(%hpos2 : i64)
  ^fend(%epos: i64):
    %erc = func.call @hc_frame_end(%st, %rec) : (!llvm.ptr, !llvm.ptr) -> i64
    %eblock = arith.cmpi eq, %erc, %c1 : i64
    %estop = arith.cmpi eq, %erc, %c2 : i64
    cf.cond_br %eblock, ^ret(%c1, %epos : i64, i64), ^fe2
  ^fe2:
    cf.cond_br %estop, ^ret(%c2, %n : i64, i64), ^loop(%epos : i64)
  ^ret(%r: i64, %used: i64):
    return %r, %used : i64, i64
  }

  // The stream of rec ended (FIN consumed).
  func.func private @hc_end(%st: !llvm.ptr, %rec: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %e_critical = arith.constant 260 : i64
    %e_frame = arith.constant 262 : i64
    %e_message = arith.constant 270 : i64
    %ebadmsg = arith.constant -74 : i64
    %kind = layout.load %rec, @h3c_stream::@kind : !llvm.ptr -> i64
    %isreq = arith.cmpi eq, %kind, %c0 : i64
    %c4 = arith.constant 4 : i64
    %ignored = arith.cmpi eq, %kind, %c4 : i64
    %c1k = arith.cmpi eq, %kind, %c1 : i64
    %quiet = arith.ori %ignored, %c1k : i1
    cf.cond_br %isreq, ^req, ^uni
  ^uni:
    cf.cond_br %quiet, ^ret, ^critical
  ^critical:
    func.call @hc_fail(%st, %e_critical) : (!llvm.ptr, i64) -> ()
    cf.br ^ret
  ^req:
    %hl = layout.load %rec, @h3c_stream::@hdr_len : !llvm.ptr -> i64
    %rem = layout.load %rec, @h3c_stream::@fleft : !llvm.ptr -> i64
    %partial = arith.ori %hl, %rem : i64
    %inframe = arith.cmpi ne, %partial, %c0 : i64
    cf.cond_br %inframe, ^frame, ^phase
  ^frame:
    func.call @hc_fail(%st, %e_frame) : (!llvm.ptr, i64) -> ()
    cf.br ^ret
  ^phase:
    %ph = layout.load %st, @h3c::@phase : !llvm.ptr -> i64
    %final = arith.cmpi eq, %ph, %c1 : i64
    cf.cond_br %final, ^done, ^incomplete
  ^done:
    func.call @hc_finish(%st, %c1) : (!llvm.ptr, i64) -> ()
    cf.br ^ret
  ^incomplete:
    func.call @hc_finish(%st, %ebadmsg) : (!llvm.ptr, i64) -> ()
    func.call @hc_fail(%st, %e_message) : (!llvm.ptr, i64) -> ()
    cf.br ^ret
  ^ret:
    return
  }

  // Reads stream sid until it has no data, its section blocks or the
  // exchange ends.
  func.func private @hc_pull(%st: !llvm.ptr, %sid: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %rxcap = arith.constant 4096 : i64
    %econnreset = arith.constant -104 : i64
    %e_critical = arith.constant 260 : i64
    %finslot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %conn = layout.load %st, @h3c::@conn : !llvm.ptr -> !llvm.ptr
    %rx = layout.load %st, @h3c::@rxbuf : !llvm.ptr -> !llvm.ptr
    cf.br ^loop
  ^loop:
    %res = layout.load %st, @h3c::@result : !llvm.ptr -> i64
    %over = arith.cmpi ne, %res, %c0 : i64
    %ph = layout.load %st, @h3c::@phase : !llvm.ptr -> i64
    %rq = layout.load %st, @h3c::@req_sid : !llvm.ptr -> i64
    %isreq = arith.cmpi eq, %rq, %sid : i64
    %blocked = arith.cmpi eq, %ph, %c2 : i64
    %hold = arith.andi %isreq, %blocked : i1
    %stop = arith.ori %over, %hold : i1
    cf.cond_br %stop, ^ret, ^recv
  ^recv:
    %ly1 = arith.constant 0 : i64
    %ly2 = llvm.getelementptr %finslot[%ly1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %c0, %ly2 : i64, !llvm.ptr
    %r = func.call @quic_stream_recv(%conn, %sid, %rx, %rxcap, %finslot) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %ly3 = arith.constant 0 : i64
    %ly4 = llvm.getelementptr %finslot[%ly3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %fin = llvm.load %ly4 : !llvm.ptr -> i64
    %hasfin = arith.cmpi ne, %fin, %c0 : i64
    %isreset = arith.cmpi eq, %r, %econnreset : i64
    %err = arith.cmpi slt, %r, %c0 : i64
    cf.cond_br %isreset, ^reset, ^r2
  ^r2:
    cf.cond_br %err, ^ret, ^r3
  ^r3:
    %nodata = arith.cmpi eq, %r, %c0 : i64
    %idle = arith.cmpi eq, %fin, %c0 : i64
    %nothing = arith.andi %nodata, %idle : i1
    cf.cond_br %nothing, ^ret, ^rec
  ^rec:
    scf.if %isreq {
      layout.store %c1, %st, @h3c::@got_response : i64, !llvm.ptr
    }
    %rec = func.call @hc_record(%st, %sid) : (!llvm.ptr, i64) -> !llvm.ptr
    %norec_z = llvm.mlir.zero : !llvm.ptr
    %norec = llvm.icmp "eq" %rec, %norec_z : !llvm.ptr
    cf.cond_br %norec, ^ret, ^feed
  ^feed:
    %fr:2 = func.call @hc_feed(%st, %rec, %rx, %r) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %isblock = arith.cmpi eq, %fr#0, %c1 : i64
    %isstop = arith.cmpi eq, %fr#0, %c2 : i64
    cf.cond_br %isblock, ^hold, ^f2
  ^hold:
    // Keep the unread rest of this chunk (and the FIN) for hc_resume.
    %held = layout.load %st, @h3c::@held : !llvm.ptr -> !llvm.ptr
    %rest = arith.subi %r, %fr#1 : i64
    %rsrc = llvm.getelementptr %rx[%fr#1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %hx = llvm.call @memcpy(%held, %rsrc, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %rest, %st, @h3c::@held_len : i64, !llvm.ptr
    layout.store %fin, %st, @h3c::@held_fin : i64, !llvm.ptr
    cf.br ^ret
  ^f2:
    cf.cond_br %isstop, ^ret, ^f3
  ^f3:
    cf.cond_br %hasfin, ^end(%rec : !llvm.ptr), ^loop
  ^end(%er: !llvm.ptr):
    func.call @hc_end(%st, %er) : (!llvm.ptr, !llvm.ptr) -> ()
    cf.br ^ret
  ^reset:
    cf.cond_br %isreq, ^reqreset, ^unireset
  ^reqreset:
    // H3_REQUEST_REJECTED: the server did not process the request, which
    // may go to a new connection (§4.1.1, §8.1).
    %rcode = func.call @quic_stream_reset_code(%conn, %sid) : (!llvm.ptr, i64) -> i64
    %e_rejected = arith.constant 267 : i64
    %rejected = arith.cmpi eq, %rcode, %e_rejected : i64
    %eagain = arith.constant -11 : i64
    %rres = arith.select %rejected, %eagain, %econnreset : i64
    func.call @hc_finish(%st, %rres) : (!llvm.ptr, i64) -> ()
    cf.br ^ret
  ^unireset:
    %urec = func.call @hc_record(%st, %sid) : (!llvm.ptr, i64) -> !llvm.ptr
    %unull_z = llvm.mlir.zero : !llvm.ptr
    %unull = llvm.icmp "eq" %urec, %unull_z : !llvm.ptr
    cf.cond_br %unull, ^ret, ^ukind
  ^ukind:
    %uk = layout.load %urec, @h3c_stream::@kind : !llvm.ptr -> i64
    %two = arith.cmpi eq, %uk, %c2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %three = arith.cmpi eq, %uk, %c3 : i64
    %five = arith.cmpi eq, %uk, %c5 : i64
    %a = arith.ori %two, %three : i1
    %crit = arith.ori %a, %five : i1
    cf.cond_br %crit, ^critfail, ^ret
  ^critfail:
    func.call @hc_fail(%st, %e_critical) : (!llvm.ptr, i64) -> ()
    cf.br ^ret
  ^ret:
    return
  }

  // The blocked response section can be decoded: decode it, feed the held
  // bytes, honour a held FIN, then keep reading.  0 | 2.
  func.func private @hc_resume(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %rec_i = arith.constant 8 : i64
    %rec = layout.addr %st, @h3c::@recs[%rec_i] : !llvm.ptr
    layout.store %c0, %st, @h3c::@phase : i64, !llvm.ptr
    %h = func.call @hc_headers(%st, %rec) : (!llvm.ptr, !llvm.ptr) -> i64
    %hstop = arith.cmpi ne, %h, %c0 : i64
    cf.cond_br %hstop, ^ret(%c2 : i64), ^held
  ^held:
    %hb = layout.load %st, @h3c::@held : !llvm.ptr -> !llvm.ptr
    %hn = layout.load %st, @h3c::@held_len : !llvm.ptr -> i64
    layout.store %c0, %st, @h3c::@held_len : i64, !llvm.ptr
    %fr:2 = func.call @hc_feed(%st, %rec, %hb, %hn) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %again = arith.cmpi eq, %fr#0, %c1 : i64
    cf.cond_br %again, ^rehold, ^fed
  ^rehold:
    // A later section blocked as well: keep the unconsumed rest.
    %rest = arith.subi %hn, %fr#1 : i64
    %src = llvm.getelementptr %hb[%fr#1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x = llvm.call @memmove(%hb, %src, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %rest, %st, @h3c::@held_len : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^fed:
    %stop = arith.cmpi eq, %fr#0, %c2 : i64
    cf.cond_br %stop, ^ret(%c2 : i64), ^fin
  ^fin:
    %fin = layout.load %st, @h3c::@held_fin : !llvm.ptr -> i64
    %hasfin = arith.cmpi ne, %fin, %c0 : i64
    cf.cond_br %hasfin, ^end, ^more
  ^end:
    func.call @hc_end(%st, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
    cf.br ^ret(%c0 : i64)
  ^more:
    %sid = layout.load %st, @h3c::@req_sid : !llvm.ptr -> i64
    func.call @hc_pull(%st, %sid) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  //===-- QUIC callbacks (ctx = state) ----------------------------------===//

  // Control (SETTINGS with H3_DATAGRAM = 1) and QPACK streams, once: they
  // may have gone out in 0-RTT.
  func.func private @hc_uni_streams(%st: !llvm.ptr, %conn: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %e_internal = arith.constant 258 : i64
    %esid = layout.load %st, @h3c::@enc_sid : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %esid, %c0 : i64
    scf.if %fresh {
      %sids = layout.addr %st, @h3c::@ctrl_sid : !llvm.ptr
      %r = func.call @h3_open_uni_streams(%conn, %sids, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %bad = arith.cmpi ne, %r, %c0 : i64
      scf.if %bad {
        func.call @hc_fail(%st, %e_internal) : (!llvm.ptr, i64) -> ()
      }
    }
    return
  }

  // The negotiated ALPN must be "h3" (RFC 9114 §3.1; a template
  // configuration may offer more): otherwise the connection is not HTTP/3
  // and ends at once (quic_conn_abort; the request fails with on_closed).
  func.func private @hc_on_established(%st: !llvm.ptr, %conn: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %pp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %n = func.call @quic_conn_alpn(%conn, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %two = arith.cmpi eq, %n, %c2 : i64
    %h3 = scf.if %two -> (i1) {
      %p = llvm.load %pp : !llvm.ptr -> !llvm.ptr
      %want = llvm.mlir.addressof @hc_alpn : !llvm.ptr
      %w1 = llvm.getelementptr %want[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %d = llvm.call @memcmp(%p, %w1, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z = arith.constant 0 : i32
      %eq = arith.cmpi eq, %d, %z : i32
      scf.yield %eq : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    scf.if %h3 {
      func.call @hc_uni_streams(%st, %conn) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      func.call @quic_conn_abort(%conn) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func private @hc_on_readable(%st: !llvm.ptr, %conn: !llvm.ptr, %sid: i64) {
    func.call @hc_pull(%st, %sid) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @hc_on_writable(%st: !llvm.ptr, %conn: !llvm.ptr, %sid: i64) {
    %rq = layout.load %st, @h3c::@req_sid : !llvm.ptr -> i64
    %mine = arith.cmpi eq, %rq, %sid : i64
    scf.if %mine {
      func.call @hc_send_content(%st) : (!llvm.ptr) -> ()
    }
    return
  }

  // A running request ends with -104, or with -11 (not processed: retried
  // on a new connection) when the server's GOAWAY covered it or the server
  // closed gracefully (H3_NO_ERROR, §5.2) before any of its response.
  func.func private @hc_on_closed(%st: !llvm.ptr, %conn: !llvm.ptr, %code: i64, %app: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %h3_no_error = arith.constant 256 : i64
    %econnreset = arith.constant -104 : i64
    %eagain = arith.constant -11 : i64
    layout.store %c1, %st, @h3c::@closed : i64, !llvm.ptr
    %res = layout.load %st, @h3c::@result : !llvm.ptr -> i64
    %running = arith.cmpi eq, %res, %c0 : i64
    scf.if %running {
      layout.store %code, %st, @h3c::@err : i64, !llvm.ptr
      %dr = layout.load %st, @h3c::@draining : !llvm.ptr -> i64
      %gid = layout.load %st, @h3c::@goaway_id : !llvm.ptr -> i64
      %sid = layout.load %st, @h3c::@req_sid : !llvm.ptr -> i64
      %got = layout.load %st, @h3c::@got_response : !llvm.ptr -> i64
      %drn = arith.cmpi ne, %dr, %c0 : i64
      %above = arith.cmpi sge, %sid, %gid : i64
      %covered = arith.andi %drn, %above : i1
      %isapp = arith.cmpi ne, %app, %c0 : i64
      %noerr = arith.cmpi eq, %code, %h3_no_error : i64
      %none = arith.cmpi eq, %got, %c0 : i64
      %g0 = arith.andi %isapp, %noerr : i1
      %graceful = arith.andi %g0, %none : i1
      %retry = arith.ori %covered, %graceful : i1
      %r = arith.select %retry, %eagain, %econnreset : i64
      layout.store %r, %st, @h3c::@result : i64, !llvm.ptr
    }
    return
  }

  //===-- HTTP/3 datagrams (RFC 9297 §2.1) ------------------------------===//

  // The next QUIC DATAGRAM payload for the open request into buf: its HTTP
  // datagram payload length | -11 (none queued) | -90 (a datagram longer
  // than cap, discarded) | -71 (H3_DATAGRAM_ERROR closed the connection: a
  // datagram although the server did not send SETTINGS_H3_DATAGRAM = 1, a
  // truncated Quarter Stream ID or one above 2^60 - 1).  Datagrams of
  // other streams (closed requests) are dropped, as are all of them while
  // no request is open.  O(len).
  func.func private @hc_dgram_take(%st: !llvm.ptr, %buf: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %eagain = arith.constant -11 : i64
    %eproto = arith.constant -71 : i64
    %e_dgram = arith.constant 51 : i64
    %qmax = arith.constant 1152921504606846975 : i64
    %conn = layout.load %st, @h3c::@conn : !llvm.ptr -> !llvm.ptr
    %qp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    cf.br ^loop
  ^loop:
    %n = func.call @quic_conn_datagram_recv(%conn, %buf, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %some = arith.cmpi sge, %n, %c0 : i64
    cf.cond_br %some, ^check, ^ret(%n : i64)
  ^check:
    %pd = layout.load %st, @h3c::@peer_dgram : !llvm.ptr -> i64
    %allowed = arith.cmpi ne, %pd, %c0 : i64
    %k = func.call @quic_varint_get(%buf, %n, %qp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %q = llvm.load %qp : !llvm.ptr -> i64
    %trunc = arith.cmpi slt, %k, %c0 : i64
    %big = arith.cmpi ugt, %q, %qmax : i64
    %malformed = arith.ori %trunc, %big : i1
    %t = arith.constant true
    %denied = arith.xori %allowed, %t : i1
    %bad = arith.ori %denied, %malformed : i1
    cf.cond_br %bad, ^fail, ^route
  ^fail:
    func.call @hc_fail(%st, %e_dgram) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%eproto : i64)
  ^route:
    %sid = arith.shli %q, %c2 : i64
    %rq = layout.load %st, @h3c::@req_sid : !llvm.ptr -> i64
    %mode = layout.load %st, @h3c::@dgram_mode : !llvm.ptr -> i64
    %res = layout.load %st, @h3c::@result : !llvm.ptr -> i64
    %ours = arith.cmpi eq, %sid, %rq : i64
    %open = arith.cmpi ne, %mode, %c0 : i64
    %running = arith.cmpi eq, %res, %c0 : i64
    %a = arith.andi %ours, %open : i1
    %take = arith.andi %a, %running : i1
    cf.cond_br %take, ^deliver, ^loop
  ^deliver:
    %len = arith.subi %n, %k : i64
    %src = llvm.getelementptr %buf[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m = llvm.call @memmove(%buf, %src, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    cf.br ^ret(%len : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Without an open request: received datagrams are validated and dropped.
  func.func private @hc_dgram_drain(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %cap = arith.constant 4096 : i64
    %eproto = arith.constant -71 : i64
    %eagain = arith.constant -11 : i64
    %rx = layout.load %st, @h3c::@rxbuf : !llvm.ptr -> !llvm.ptr
    cf.br ^loop
  ^loop:
    %r = func.call @hc_dgram_take(%st, %rx, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %none = arith.cmpi eq, %r, %eagain : i64
    %failed = arith.cmpi eq, %r, %eproto : i64
    %stop = arith.ori %none, %failed : i1
    cf.cond_br %stop, ^ret, ^loop
  ^ret:
    return
  }

  //===-- one exchange (RFC 9114 §4.1) -----------------------------------===//
  // Polling, reporting and per-request reset of a connection; O(1) per
  // poll slice.

  // Polls the connection's endpoint in 20 ms slices until the request
  // ends (mode 0) or its final response HEADERS arrived (mode 1), or the
  // deadline passes (-110, the request is abandoned).  Returns the result
  // (0 running, 1 done, < 0 error).
  func.func private @hc_run(%st: !llvm.ptr, %deadline: i64, %mode: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %slice = arith.constant 20000000 : i64
    %etimedout = arith.constant -110 : i64
    %ep = layout.load %st, @h3c::@ep : !llvm.ptr -> !llvm.ptr
    %hdrmode = arith.cmpi eq, %mode, %c1 : i64
    cf.br ^poll
  ^poll:
    %res = layout.load %st, @h3c::@result : !llvm.ptr -> i64
    %over = arith.cmpi ne, %res, %c0 : i64
    %status = layout.load %st, @h3c::@status : !llvm.ptr -> i64
    %final = arith.cmpi sgt, %status, %c0 : i64
    %headed = arith.andi %hdrmode, %final : i1
    %stop = arith.ori %over, %headed : i1
    %now = llvm.call @monotonic_ns() : () -> i64
    %late = arith.cmpi sge, %now, %deadline : i64
    cf.cond_br %stop, ^done, ^p2
  ^p2:
    cf.cond_br %late, ^timeout, ^wait
  ^wait:
    %left = arith.subi %deadline, %now : i64
    %w = arith.minsi %left, %slice : i64
    func.call @quic_ep_poll(%ep, %w) : (!llvm.ptr, i64) -> ()
    %dm = layout.load %st, @h3c::@dgram_mode : !llvm.ptr -> i64
    %plain = arith.cmpi eq, %dm, %c0 : i64
    scf.if %plain {
      func.call @hc_dgram_drain(%st) : (!llvm.ptr) -> ()
    }
    cf.br ^poll
  ^timeout:
    func.call @hc_finish(%st, %etimedout) : (!llvm.ptr, i64) -> ()
    cf.br ^done
  ^done:
    %r = layout.load %st, @h3c::@result : !llvm.ptr -> i64
    return %r : i64
  }

  // Statistics, the 0-RTT outcome, the session (after a complete
  // response) and the reuse flag into the caller's request record.
  func.func private @hc_report(%st: !llvm.ptr, %req: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %conn = layout.load %st, @h3c::@conn : !llvm.ptr -> !llvm.ptr
    %dec = layout.load %st, @h3c::@dec : !llvm.ptr -> !llvm.ptr
    %enc = layout.load %st, @h3c::@enc : !llvm.ptr -> !llvm.ptr
    %d0 = func.call @qpack_dec_stat(%dec, %c0) : (!llvm.ptr, i64) -> i64
    %d1 = func.call @qpack_dec_stat(%dec, %c1) : (!llvm.ptr, i64) -> i64
    %e0 = func.call @qpack_enc_stat(%enc, %c0) : (!llvm.ptr, i64) -> i64
    %e1 = func.call @qpack_enc_stat(%enc, %c1) : (!llvm.ptr, i64) -> i64
    %e4 = func.call @qpack_enc_stat(%enc, %c4) : (!llvm.ptr, i64) -> i64
    %blen = layout.load %st, @h3c::@body_len : !llvm.ptr -> i64
    %code = layout.load %st, @h3c::@err : !llvm.ptr -> i64
    layout.store %blen, %req, @h3_req::@body_len : i64, !llvm.ptr
    layout.store %d0, %req, @h3_req::@qp_inserts_rcvd : i64, !llvm.ptr
    layout.store %d1, %req, @h3_req::@qp_refs_dec : i64, !llvm.ptr
    layout.store %e0, %req, @h3_req::@qp_inserts_sent : i64, !llvm.ptr
    layout.store %e1, %req, @h3_req::@qp_refs_enc : i64, !llvm.ptr
    layout.store %e4, %req, @h3_req::@qp_acks : i64, !llvm.ptr
    layout.store %code, %req, @h3_req::@err : i64, !llvm.ptr
    %zo = func.call @quic_conn_early(%conn) : (!llvm.ptr) -> i64
    layout.store %zo, %req, @h3_req::@zrtt : i64, !llvm.ptr
    %tries = layout.load %st, @h3c::@retried : !llvm.ptr -> i64
    layout.store %tries, %req, @h3_req::@retried : i64, !llvm.ptr
    %ru = layout.load %st, @h3c::@reused : !llvm.ptr -> i64
    layout.store %ru, %req, @h3_req::@reused : i64, !llvm.ptr
    %result = layout.load %st, @h3c::@result : !llvm.ptr -> i64
    %ok = arith.cmpi eq, %result, %c1 : i64
    %out = layout.load %req, @h3_req::@session_out : !llvm.ptr -> !llvm.ptr
    %hasout = llvm.icmp "ne" %out, %null : !llvm.ptr
    %copy = arith.andi %ok, %hasout : i1
    scf.if %copy {
      %sr = func.call @quic_conn_session(%conn, %out) : (!llvm.ptr, !llvm.ptr) -> i64
      %stored = arith.cmpi eq, %sr, %c0 : i64
      %sflag = arith.extui %stored : i1 to i64
      layout.store %sflag, %req, @h3_req::@session_stored : i64, !llvm.ptr
    }
    return
  }

  // Resets the per-request part of the state for a new request on the
  // connection: url's authority (ap, al) and path (pp, pl), method and
  // content from req, the response body buffer; mode 1 keeps the request
  // open (h3_request_open).
  func.func private @hc_begin(%st: !llvm.ptr, %req: !llvm.ptr, %ap: !llvm.ptr, %al: i64, %pp: !llvm.ptr, %pl: i64, %body: !llvm.ptr, %cap: i64, %mode: i64, %timeout: i64) {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %rec_i = arith.constant 8 : i64
    %rec = layout.addr %st, @h3c::@recs[%rec_i] : !llvm.ptr
    %pay = layout.load %rec, @h3c_stream::@buf : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%pay) : (!llvm.ptr) -> ()
    %rsz = layout.size @h3c_stream
    %z8 = arith.constant 0 : i8
    %zr = llvm.call @memset(%rec, %z8, %rsz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    layout.store %cm1, %rec, @h3c_stream::@id : i64, !llvm.ptr
    layout.store %c0, %st, @h3c::@result : i64, !llvm.ptr
    layout.store %c0, %st, @h3c::@status : i64, !llvm.ptr
    layout.store %body, %st, @h3c::@body : !llvm.ptr, !llvm.ptr
    layout.store %cap, %st, @h3c::@cap : i64, !llvm.ptr
    layout.store %c0, %st, @h3c::@body_len : i64, !llvm.ptr
    layout.store %c0, %st, @h3c::@phase : i64, !llvm.ptr
    layout.store %c0, %st, @h3c::@err : i64, !llvm.ptr
    layout.store %cm1, %st, @h3c::@req_sid : i64, !llvm.ptr
    layout.store %c0, %st, @h3c::@held_len : i64, !llvm.ptr
    layout.store %c0, %st, @h3c::@held_fin : i64, !llvm.ptr
    layout.store %c0, %st, @h3c::@content_queued : i64, !llvm.ptr
    layout.store %c0, %st, @h3c::@zrtt_sent : i64, !llvm.ptr
    layout.store %c0, %st, @h3c::@retried : i64, !llvm.ptr
    layout.store %c0, %st, @h3c::@got_response : i64, !llvm.ptr
    layout.store %ap, %st, @h3c::@authority : !llvm.ptr, !llvm.ptr
    layout.store %al, %st, @h3c::@auth_len : i64, !llvm.ptr
    layout.store %pp, %st, @h3c::@path : !llvm.ptr, !llvm.ptr
    layout.store %pl, %st, @h3c::@path_len : i64, !llvm.ptr
    %mpr = layout.load %req, @h3_req::@method : !llvm.ptr -> !llvm.ptr
    %mlr = layout.load %req, @h3_req::@method_len : !llvm.ptr -> i64
    %cpr = layout.load %req, @h3_req::@content : !llvm.ptr -> !llvm.ptr
    %clr = layout.load %req, @h3_req::@content_len : !llvm.ptr -> i64
    layout.store %mpr, %st, @h3c::@method : !llvm.ptr, !llvm.ptr
    layout.store %mlr, %st, @h3c::@method_len : i64, !llvm.ptr
    layout.store %cpr, %st, @h3c::@content : !llvm.ptr, !llvm.ptr
    layout.store %clr, %st, @h3c::@content_len : i64, !llvm.ptr
    layout.store %mode, %st, @h3c::@dgram_mode : i64, !llvm.ptr
    layout.store %mode, %st, @h3c::@keep_open : i64, !llvm.ptr
    layout.store %req, %st, @h3c::@req : !llvm.ptr, !llvm.ptr
    layout.store %timeout, %st, @h3c::@timeout : i64, !llvm.ptr
    return
  }

  //===-- resolution and TLS --------------------------------------------===//

  // Resolves host into addr16: 0 | error.
  func.func private @hc_resolve(%host: !llvm.ptr, %hl: i64, %addr: !llvm.ptr, %timeout: i64) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c28 = arith.constant 28 : i64
    %true = arith.constant true
    %false = arith.constant false
    %lit = func.call @ipa_parse(%host, %hl, %addr) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %isip = arith.cmpi eq, %lit, %c0 : i64
    cf.cond_br %isip, ^ret(%c0, %true : i64, i1), ^dns
  ^dns:
    %a = llvm.call @dns_resolve(%host, %hl, %c1, %addr, %timeout) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %aok = arith.cmpi eq, %a, %c0 : i64
    cf.cond_br %aok, ^ret(%c0, %false : i64, i1), ^aaaa
  ^aaaa:
    %b = llvm.call @dns_resolve(%host, %hl, %c28, %addr, %timeout) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %bok = arith.cmpi eq, %b, %c0 : i64
    cf.cond_br %bok, ^ret(%c0, %false : i64, i1), ^ret(%a, %false : i64, i1)
  ^ret(%r: i64, %literal: i1):
    return %r, %literal : i64, i1
  }

  // Client TLS configuration for host: config | null; *err set on failure.
  func.func private @hc_config(%req: !llvm.ptr, %host: !llvm.ptr, %hl: i64, %literal: i1) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cfg = llvm.call @tls_config_new(%c0) : (i64) -> !llvm.ptr
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %cfg, %none_z : !llvm.ptr
    cf.cond_br %none, ^ret(%null : !llvm.ptr), ^alpn
  ^alpn:
    %alpn = llvm.mlir.addressof @hc_alpn : !llvm.ptr
    %ra = llvm.call @tls_config_set_alpn(%cfg, %alpn, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %flags = layout.load %req, @h3_req::@flags : !llvm.ptr -> i64
    %insecure = arith.andi %flags, %c1 : i64
    %verify = arith.xori %insecure, %c1 : i64
    llvm.call @tls_config_set_verify(%cfg, %verify) : (!llvm.ptr, i64) -> ()
    %sess = layout.load %req, @h3_req::@session : !llvm.ptr -> !llvm.ptr
    llvm.call @tls_config_set_session(%cfg, %sess) : (!llvm.ptr, !llvm.ptr) -> ()
    // The host is the reference identity: a DNS name (also sent as SNI)
    // or an IP literal (iPAddress SAN; RFC 9525 §6.2, never SNI).
    %rn = llvm.call @tls_config_set_server_name(%cfg, %host, %hl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %bad0 = arith.cmpi ne, %ra, %c0 : i64
    %bad1 = arith.cmpi ne, %rn, %c0 : i64
    %bad = arith.ori %bad0, %bad1 : i1
    cf.cond_br %bad, ^fail, ^ret(%cfg : !llvm.ptr)
  ^fail:
    llvm.call @tls_config_free(%cfg) : (!llvm.ptr) -> ()
    cf.br ^ret(%null : !llvm.ptr)
  ^ret(%res: !llvm.ptr):
    return %res : !llvm.ptr
  }

  // The request method is safe (RFC 9110 §9.2.1): GET (also the default),
  // HEAD, OPTIONS or TRACE.
  func.func private @hc_safe(%st: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %mp = layout.load %st, @h3c::@method : !llvm.ptr -> !llvm.ptr
    %ml = layout.load %st, @h3c::@method_len : !llvm.ptr -> i64
    %none = arith.cmpi eq, %ml, %c0 : i64
    %g = llvm.mlir.addressof @hc_v_get : !llvm.ptr
    %h = llvm.mlir.addressof @hc_v_head : !llvm.ptr
    %o = llvm.mlir.addressof @hc_v_options : !llvm.ptr
    %t = llvm.mlir.addressof @hc_v_trace : !llvm.ptr
    %ig = func.call @same(%mp, %ml, %g, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %ih = func.call @same(%mp, %ml, %h, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %io = func.call @same(%mp, %ml, %o, %c7) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %it = func.call @same(%mp, %ml, %t, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %a = arith.ori %ig, %ih : i1
    %b = arith.ori %io, %it : i1
    %c = arith.ori %a, %b : i1
    %r = arith.ori %c, %none : i1
    return %r : i1
  }

  //===-- connections (RFC 9114 §3.1, §5.2) ------------------------------===//
  // Opening one (endpoint, TLS, QPACK state) and ending one gracefully;
  // O(1) besides the polling while the GOAWAY is acknowledged.

  // A new connection to addr:port on its own client endpoint (ephemeral
  // UDP port, DATAGRAM frames up to 65535 bytes accepted): (state | null,
  // error).  cfg is the caller's template (tmpl != null, not owned) or one
  // built for host; 0-RTT is enabled on a built one when req offers a
  // session.  The state keeps a copy of the pool key (authority ap/al and
  // the address).
  func.func private @hc_connect(%req: !llvm.ptr, %host: !llvm.ptr, %hl: i64, %literal: i1, %addr: !llvm.ptr, %port: i64, %ap: !llvm.ptr, %al: i64) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c40 = arith.constant 40 : i64
    %c4096 = arith.constant 4096 : i64
    %maxcap = arith.constant 4096 : i64
    %maxblk = arith.constant 16 : i64
    %dgmax = arith.constant 65535 : i64
    %cm1 = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %size = layout.size @h3c
    %tmpl = layout.load %req, @h3_req::@tls : !llvm.ptr -> !llvm.ptr
    %own = llvm.icmp "eq" %tmpl, %null : !llvm.ptr
    %cfg = scf.if %own -> (!llvm.ptr) {
      %b = func.call @hc_config(%req, %host, %hl, %literal) : (!llvm.ptr, !llvm.ptr, i64, i1) -> !llvm.ptr
      scf.yield %b : !llvm.ptr
    } else {
      scf.yield %tmpl : !llvm.ptr
    }
    %nocfg = llvm.icmp "eq" %cfg, %null : !llvm.ptr
    cf.cond_br %nocfg, ^ret(%null, %enomem : !llvm.ptr, i64), ^state
  ^state:
    %st = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %rx = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %held = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %app = llvm.call @alloc_zeroed(%c40) : (i64) -> !llvm.ptr
    %ksz = arith.maxsi %al, %c1 : i64
    %key = llvm.call @alloc(%ksz) : (i64) -> !llvm.ptr
    %dec = func.call @qpack_dec_new(%maxcap, %maxblk) : (i64, i64) -> !llvm.ptr
    %enc = func.call @qpack_enc_new(%c0) : (i64) -> !llvm.ptr
    %n0 = llvm.icmp "eq" %st, %null : !llvm.ptr
    %n1 = llvm.icmp "eq" %rx, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %held, %null : !llvm.ptr
    %n3 = llvm.icmp "eq" %app, %null : !llvm.ptr
    %n4 = llvm.icmp "eq" %dec, %null : !llvm.ptr
    %n5 = llvm.icmp "eq" %enc, %null : !llvm.ptr
    %n6 = llvm.icmp "eq" %key, %null : !llvm.ptr
    %m0 = arith.ori %n0, %n1 : i1
    %m1 = arith.ori %m0, %n2 : i1
    %m2 = arith.ori %m1, %n3 : i1
    %m3 = arith.ori %m2, %n4 : i1
    %m4 = arith.ori %m3, %n5 : i1
    %m5 = arith.ori %m4, %n6 : i1
    cf.cond_br %m5, ^nomem, ^init
  ^nomem:
    func.call @qpack_dec_free(%dec) : (!llvm.ptr) -> ()
    func.call @qpack_enc_free(%enc) : (!llvm.ptr) -> ()
    llvm.call @free(%key) : (!llvm.ptr) -> ()
    llvm.call @free(%app) : (!llvm.ptr) -> ()
    llvm.call @free(%held) : (!llvm.ptr) -> ()
    llvm.call @free(%rx) : (!llvm.ptr) -> ()
    llvm.call @free(%st) : (!llvm.ptr) -> ()
    scf.if %own {
      llvm.call @tls_config_free(%cfg) : (!llvm.ptr) -> ()
    }
    cf.br ^ret(%null, %enomem : !llvm.ptr, i64)
  ^init:
    %ownedcfg = llvm.select %own, %cfg, %null : i1, !llvm.ptr
    layout.store %ownedcfg, %st, @h3c::@cfg : !llvm.ptr, !llvm.ptr
    layout.store %dec, %st, @h3c::@dec : !llvm.ptr, !llvm.ptr
    layout.store %enc, %st, @h3c::@enc : !llvm.ptr, !llvm.ptr
    layout.store %rx, %st, @h3c::@rxbuf : !llvm.ptr, !llvm.ptr
    layout.store %held, %st, @h3c::@held : !llvm.ptr, !llvm.ptr
    layout.store %app, %st, @h3c::@app : !llvm.ptr, !llvm.ptr
    layout.store %cm1, %st, @h3c::@req_sid : i64, !llvm.ptr
    %km = llvm.call @memcpy(%key, %ap, %al) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %key, %st, @h3c::@key : !llvm.ptr, !llvm.ptr
    layout.store %al, %st, @h3c::@key_len : i64, !llvm.ptr
    %sa = layout.addr %st, @h3c::@addr : !llvm.ptr
    %am = llvm.call @memcpy(%sa, %addr, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %port, %st, @h3c::@port : i64, !llvm.ptr
    %c9 = arith.constant 9 : i64
    scf.for %i = %c0 to %c9 step %c1 : i64 {
      %ri = layout.addr %st, @h3c::@recs[%i] : !llvm.ptr
      layout.store %cm1, %ri, @h3c_stream::@id : i64, !llvm.ptr
    }
    %p0 = work.fn_addr @hc_on_established
    %p1 = work.fn_addr @hc_on_readable
    %p2 = work.fn_addr @hc_on_writable
    %p3 = work.fn_addr @hc_on_closed
    layout.store %p0, %app, @quic_app::@on_established : !llvm.ptr, !llvm.ptr
    layout.store %p1, %app, @quic_app::@on_readable : !llvm.ptr, !llvm.ptr
    layout.store %p2, %app, @quic_app::@on_writable : !llvm.ptr, !llvm.ptr
    layout.store %p3, %app, @quic_app::@on_closed : !llvm.ptr, !llvm.ptr
    layout.store %st, %app, @quic_app::@ctx : !llvm.ptr, !llvm.ptr
    %ep = func.call @quic_ep_new(%c0, %c0, %cfg, %app) : (i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %noep = llvm.icmp "eq" %ep, %null : !llvm.ptr
    cf.cond_br %noep, ^undo(%enomem : i64), ^dgram
  ^dgram:
    layout.store %ep, %st, @h3c::@ep : !llvm.ptr, !llvm.ptr
    %rd = func.call @quic_ep_set_datagram(%ep, %dgmax) : (!llvm.ptr, i64) -> i64
    // Our own configuration offers 0-RTT with a session that allows it.
    %sin = layout.load %req, @h3_req::@session : !llvm.ptr -> !llvm.ptr
    %hassin = llvm.icmp "ne" %sin, %null : !llvm.ptr
    %offer = arith.andi %own, %hassin : i1
    %er = scf.if %offer -> (i64) {
      %x = func.call @quic_ep_set_early_data(%ep, %c1, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %erbad = arith.cmpi ne, %er, %c0 : i64
    cf.cond_br %erbad, ^undo(%er : i64), ^connect
  ^connect:
    %conn = func.call @quic_ep_connect(%ep, %addr, %port) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %noconn = llvm.icmp "eq" %conn, %null : !llvm.ptr
    cf.cond_br %noconn, ^undo(%enomem : i64), ^ok
  ^ok:
    layout.store %conn, %st, @h3c::@conn : !llvm.ptr, !llvm.ptr
    cf.br ^ret(%st, %c0 : !llvm.ptr, i64)
  ^undo(%e: i64):
    layout.store %c1, %st, @h3c::@closed : i64, !llvm.ptr
    func.call @hc_destroy(%st) : (!llvm.ptr) -> ()
    cf.br ^ret(%null, %e : !llvm.ptr, i64)
  ^ret(%rs: !llvm.ptr, %re: i64):
    return %rs, %re : !llvm.ptr, i64
  }

  // Ends the connection and frees it: a live one first sends GOAWAY (push
  // id 0: we never allowed pushes, §5.2) and waits up to 1 s for its
  // acknowledgment, then closes with H3_NO_ERROR; then the endpoint stops.
  func.func private @hc_destroy(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %slice = arith.constant 20000000 : i64
    %wait = arith.constant 1000000000 : i64
    %h3_no_error = arith.constant 256 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ep = layout.load %st, @h3c::@ep : !llvm.ptr -> !llvm.ptr
    %conn = layout.load %st, @h3c::@conn : !llvm.ptr -> !llvm.ptr
    %closed = layout.load %st, @h3c::@closed : !llvm.ptr -> i64
    %open = arith.cmpi eq, %closed, %c0 : i64
    %hasconn = llvm.icmp "ne" %conn, %null : !llvm.ptr
    %live = arith.andi %open, %hasconn : i1
    scf.if %live {
      %esid = layout.load %st, @h3c::@enc_sid : !llvm.ptr -> i64
      %streams = arith.cmpi ne, %esid, %c0 : i64
      scf.if %streams {
        %ctrl = layout.load %st, @h3c::@ctrl_sid : !llvm.ptr -> i64
        %g = func.call @h3_goaway_send(%conn, %ctrl, %c0) : (!llvm.ptr, i64, i64) -> i64
        %now0 = llvm.call @monotonic_ns() : () -> i64
        %dl = arith.addi %now0, %wait : i64
        %x = scf.while (%go = %c0) : (i64) -> i64 {
          %cl = layout.load %st, @h3c::@closed : !llvm.ptr -> i64
          %up = arith.cmpi eq, %cl, %c0 : i64
          %left = scf.if %up -> (i64) {
            %u = func.call @quic_stream_unacked(%conn, %ctrl) : (!llvm.ptr, i64) -> i64
            scf.yield %u : i64
          } else {
            scf.yield %c0 : i64
          }
          %now = llvm.call @monotonic_ns() : () -> i64
          %intime = arith.cmpi slt, %now, %dl : i64
          %pending = arith.cmpi sgt, %left, %c0 : i64
          %more = arith.andi %pending, %intime : i1
          scf.condition(%more) %go : i64
        } do {
        ^bb0(%go: i64):
          func.call @quic_ep_poll(%ep, %slice) : (!llvm.ptr, i64) -> ()
          scf.yield %go : i64
        }
      }
      %cl2 = layout.load %st, @h3c::@closed : !llvm.ptr -> i64
      %still = arith.cmpi eq, %cl2, %c0 : i64
      scf.if %still {
        func.call @quic_conn_close(%conn, %h3_no_error, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        func.call @quic_ep_poll(%ep, %c0) : (!llvm.ptr, i64) -> ()
      }
    }
    %hasep = llvm.icmp "ne" %ep, %null : !llvm.ptr
    scf.if %hasep {
      func.call @quic_ep_stop(%ep) : (!llvm.ptr) -> ()
    }
    %cfg = layout.load %st, @h3c::@cfg : !llvm.ptr -> !llvm.ptr
    %owncfg = llvm.icmp "ne" %cfg, %null : !llvm.ptr
    scf.if %owncfg {
      llvm.call @tls_config_free(%cfg) : (!llvm.ptr) -> ()
    }
    func.call @hc_free_records(%st) : (!llvm.ptr) -> ()
    %dec = layout.load %st, @h3c::@dec : !llvm.ptr -> !llvm.ptr
    %enc = layout.load %st, @h3c::@enc : !llvm.ptr -> !llvm.ptr
    func.call @qpack_dec_free(%dec) : (!llvm.ptr) -> ()
    func.call @qpack_enc_free(%enc) : (!llvm.ptr) -> ()
    %app = layout.load %st, @h3c::@app : !llvm.ptr -> !llvm.ptr
    %held = layout.load %st, @h3c::@held : !llvm.ptr -> !llvm.ptr
    %rx = layout.load %st, @h3c::@rxbuf : !llvm.ptr -> !llvm.ptr
    %key = layout.load %st, @h3c::@key : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%app) : (!llvm.ptr) -> ()
    llvm.call @free(%held) : (!llvm.ptr) -> ()
    llvm.call @free(%rx) : (!llvm.ptr) -> ()
    llvm.call @free(%key) : (!llvm.ptr) -> ()
    llvm.call @free(%st) : (!llvm.ptr) -> ()
    return
  }

  // Frees collected payloads still held by stream records.
  func.func private @hc_free_records(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    scf.for %i = %c0 to %c9 step %c1 : i64 {
      %r = layout.addr %st, @h3c::@recs[%i] : !llvm.ptr
      %b = layout.load %r, @h3c_stream::@buf : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%b) : (!llvm.ptr) -> ()
    }
    return
  }

  //===-- connection pool (RFC 9114 §3.3 connection reuse) ---------------===//
  // H3C_POOL = 8 idle connections keyed by (authority, address, port),
  // without a lock: a slot word is 0 (empty), 1 (reserved by a put) or the
  // pooled connection.  A put claims an empty slot, or the least recently
  // used one's connection (evicting it), with a CAS to 1, writes the
  // slot's {key hash, last use} hint and then publishes the connection
  // (release); a take scans the hints for the most recently used entry of
  // its key hash and claims it with a CAS to 0, so it only dereferences a
  // connection it owns, and checks the full key there (a hash collision
  // goes back into the pool; at most 8 claims per take, then a new
  // connection is opened).  A connection in use belongs to one task, which
  // polls it.  Lookup and eviction scan the 8 slots: O(8).

  func.func private @hc_stats_ctr() -> !llvm.ptr {
    %g = llvm.mlir.addressof @hc_stats : !llvm.ptr
    %n = arith.constant 4 : i64
    %c = func.call @pcpu_ctr_once(%g, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    return %c : !llvm.ptr
  }
  func.func private @hc_stat_add(%k: i64, %v: i64) {
    %c = func.call @hc_stats_ctr() : () -> !llvm.ptr
    func.call @pcpu_ctr_add(%c, %k, %v) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func private @hc_slot(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @hc_pool : !llvm.ptr
    %p = llvm.getelementptr %g[0, %i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x i64>
    return %p : !llvm.ptr
  }
  // Slot i's hint word k: 0 key hash, 1 last use.
  func.func private @hc_meta(%i: i64, %k: i64) -> !llvm.ptr {
    %c2 = arith.constant 2 : i64
    %g = llvm.mlir.addressof @hc_pool_meta : !llvm.ptr
    %i2 = arith.muli %i, %c2 : i64
    %j = arith.addi %i2, %k : i64
    %p = llvm.getelementptr %g[0, %j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<16 x i64>
    return %p : !llvm.ptr
  }
  // Hash of a pool key (authority, address, port).
  func.func private @hc_key(%key: !llvm.ptr, %kl: i64, %addr: !llvm.ptr, %port: i64) -> i64 {
    %c16 = arith.constant 16 : i64
    %k = llvm.mlir.constant(-7046029254386353131 : i64) : i64
    %h1 = llvm.call @fnv1a64(%key, %kl) : (!llvm.ptr, i64) -> i64
    %h2 = llvm.call @fnv1a64(%addr, %c16) : (!llvm.ptr, i64) -> i64
    %m = arith.muli %h2, %k : i64
    %x = arith.xori %h1, %m : i64
    %h = arith.xori %x, %port : i64
    return %h : i64
  }

  // Pool entry e serves (key, addr, port).
  func.func private @hc_match(%e: !llvm.ptr, %key: !llvm.ptr, %kl: i64, %addr: !llvm.ptr, %port: i64) -> i1 {
    %c16 = arith.constant 16 : i64
    %z = arith.constant 0 : i32
    %ek = layout.load %e, @h3c::@key : !llvm.ptr -> !llvm.ptr
    %el = layout.load %e, @h3c::@key_len : !llvm.ptr -> i64
    %ep = layout.load %e, @h3c::@port : !llvm.ptr -> i64
    %ea = layout.addr %e, @h3c::@addr : !llvm.ptr
    %samek = func.call @same(%ek, %el, %key, %kl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %d = llvm.call @memcmp(%ea, %addr, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %samea = arith.cmpi eq, %d, %z : i32
    %samep = arith.cmpi eq, %ep, %port : i64
    %a = arith.andi %samek, %samea : i1
    %r = arith.andi %a, %samep : i1
    return %r : i1
  }

  // Takes the most recently used pooled connection for the key out of the
  // pool: state | null.
  func.func private @hc_pool_take(%key: !llvm.ptr, %kl: i64, %addr: !llvm.ptr, %port: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %h = func.call @hc_key(%key, %kl, %addr, %port) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    // (claims tried, result, done)
    %r:3 = scf.while (%n = %c0, %res = %null, %done = %c0) : (i64, !llvm.ptr, i64) -> (i64, !llvm.ptr, i64) {
      %more = arith.cmpi slt, %n, %c8 : i64
      %open = arith.cmpi eq, %done, %c0 : i64
      %go = arith.andi %more, %open : i1
      scf.condition(%go) %n, %res, %done : i64, !llvm.ptr, i64
    } do {
    ^bb0(%n0: i64, %res0: !llvm.ptr, %d0: i64):
      %best:3 = scf.for %i = %c0 to %c8 step %c1 iter_args(%bi = %cm1, %bt = %cm1, %bv = %c0) -> (i64, i64, i64) : i64 {
        %q = func.call @hc_slot(%i) : (i64) -> !llvm.ptr
        %v = llvm.load %q atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %has = arith.cmpi ugt, %v, %c1 : i64
        %hp = func.call @hc_meta(%i, %c0) : (i64, i64) -> !llvm.ptr
        %tp = func.call @hc_meta(%i, %c1) : (i64, i64) -> !llvm.ptr
        %kh = llvm.load %hp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %t = llvm.load %tp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %same = arith.cmpi eq, %kh, %h : i64
        %newer = arith.cmpi sgt, %t, %bt : i64
        %a = arith.andi %has, %same : i1
        %take = arith.andi %a, %newer : i1
        %ni = arith.select %take, %i, %bi : i64
        %nt = arith.select %take, %t, %bt : i64
        %nv = arith.select %take, %v, %bv : i64
        scf.yield %ni, %nt, %nv : i64, i64, i64
      }
      %n1 = arith.addi %n0, %c1 : i64
      %none = arith.cmpi slt, %best#0, %c0 : i64
      %o:3 = scf.if %none -> (i64, !llvm.ptr, i64) {
        scf.yield %n1, %null, %c1 : i64, !llvm.ptr, i64
      } else {
        %q = func.call @hc_slot(%best#0) : (i64) -> !llvm.ptr
        %x = llvm.cmpxchg %q, %best#2, %c0 acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
        %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
        %p:3 = scf.if %won -> (i64, !llvm.ptr, i64) {
          %e = llvm.inttoptr %best#2 : i64 to !llvm.ptr
          %m = func.call @hc_match(%e, %key, %kl, %addr, %port) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i1
          %s:3 = scf.if %m -> (i64, !llvm.ptr, i64) {
            scf.yield %n1, %e, %c1 : i64, !llvm.ptr, i64
          } else {
            // Another key with the same hash: back into the pool.
            %ev = func.call @hc_pool_put(%e) : (!llvm.ptr) -> !llvm.ptr
            %evicted = llvm.icmp "ne" %ev, %null : !llvm.ptr
            scf.if %evicted {
              func.call @hc_destroy(%ev) : (!llvm.ptr) -> ()
            }
            scf.yield %n1, %null, %c0 : i64, !llvm.ptr, i64
          }
          scf.yield %s#0, %s#1, %s#2 : i64, !llvm.ptr, i64
        } else {
          scf.yield %n1, %null, %c0 : i64, !llvm.ptr, i64
        }
        scf.yield %p#0, %p#1, %p#2 : i64, !llvm.ptr, i64
      }
      scf.yield %o#0, %o#1, %o#2 : i64, !llvm.ptr, i64
    }
    return %r#1 : !llvm.ptr
  }

  // Puts st into the pool, in a free slot or the least recently used one's:
  // the evicted connection | null (the caller ends it).
  func.func private @hc_pool_put(%st: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %max = arith.constant 9223372036854775807 : i64
    %key = layout.load %st, @h3c::@key : !llvm.ptr -> !llvm.ptr
    %kl = layout.load %st, @h3c::@key_len : !llvm.ptr -> i64
    %port = layout.load %st, @h3c::@port : !llvm.ptr -> i64
    %addr = layout.addr %st, @h3c::@addr : !llvm.ptr
    %stamp = layout.load %st, @h3c::@last_used : !llvm.ptr -> i64
    %h = func.call @hc_key(%key, %kl, %addr, %port) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    // (slot claimed, its previous word); slot -1 until a CAS wins.
    %r:2 = scf.while (%slot = %cm1, %old = %c0) : (i64, i64) -> (i64, i64) {
      %open = arith.cmpi slt, %slot, %c0 : i64
      scf.condition(%open) %slot, %old : i64, i64
    } do {
    ^bb0(%s0: i64, %o0: i64):
      %pick:4 = scf.for %i = %c0 to %c8 step %c1 iter_args(%free = %cm1, %li = %cm1, %lt = %max, %lv = %c0) -> (i64, i64, i64, i64) : i64 {
        %q = func.call @hc_slot(%i) : (i64) -> !llvm.ptr
        %v = llvm.load %q atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %empty = arith.cmpi eq, %v, %c0 : i64
        %nofree = arith.cmpi slt, %free, %c0 : i64
        %takefree = arith.andi %empty, %nofree : i1
        %nf = arith.select %takefree, %i, %free : i64
        %has = arith.cmpi ugt, %v, %c1 : i64
        %tp = func.call @hc_meta(%i, %c1) : (i64, i64) -> !llvm.ptr
        %t = llvm.load %tp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %older = arith.cmpi slt, %t, %lt : i64
        %lru = arith.andi %has, %older : i1
        %ni = arith.select %lru, %i, %li : i64
        %nt = arith.select %lru, %t, %lt : i64
        %nv = arith.select %lru, %v, %lv : i64
        scf.yield %nf, %ni, %nt, %nv : i64, i64, i64, i64
      }
      %hasfree = arith.cmpi sge, %pick#0, %c0 : i64
      %target = arith.select %hasfree, %pick#0, %pick#1 : i64
      %expect = arith.select %hasfree, %c0, %pick#3 : i64
      %any = arith.cmpi sge, %target, %c0 : i64
      %got:2 = scf.if %any -> (i64, i64) {
        %q = func.call @hc_slot(%target) : (i64) -> !llvm.ptr
        %x = llvm.cmpxchg %q, %expect, %c1 acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
        %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
        %sl = arith.select %won, %target, %cm1 : i64
        scf.yield %sl, %expect : i64, i64
      } else {
        // Every slot reserved by a put in progress.
        native.pause
        scf.yield %cm1, %c0 : i64, i64
      }
      scf.yield %got#0, %got#1 : i64, i64
    }
    %hp = func.call @hc_meta(%r#0, %c0) : (i64, i64) -> !llvm.ptr
    %tp = func.call @hc_meta(%r#0, %c1) : (i64, i64) -> !llvm.ptr
    llvm.store %h, %hp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.store %stamp, %tp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    %q = func.call @hc_slot(%r#0) : (i64) -> !llvm.ptr
    %sv = llvm.ptrtoint %st : !llvm.ptr to i64
    llvm.store %sv, %q atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %ev = llvm.inttoptr %r#1 : i64 to !llvm.ptr
    return %ev : !llvm.ptr
  }

  // Takes every pooled connection out of the pool into taken[0, 8) (0 for
  // a slot without one): a CAS per slot, so a put in progress keeps its
  // slot.
  func.func private @hc_pool_drain(%taken: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %q = func.call @hc_slot(%i) : (i64) -> !llvm.ptr
      %v = scf.while (%k = %c0) : (i64) -> i64 {
        %cur = llvm.load %q atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %has = arith.cmpi ugt, %cur, %c1 : i64
        %got = scf.if %has -> (i64) {
          %x = llvm.cmpxchg %q, %cur, %c0 acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
          %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
          %cm1 = arith.constant -1 : i64
          %g = arith.select %won, %cur, %cm1 : i64
          scf.yield %g : i64
        } else {
          scf.yield %c0 : i64
        }
        %retry = arith.cmpi slt, %got, %c0 : i64
        scf.condition(%retry) %got : i64
      } do {
      ^bb0(%g0: i64):
        scf.yield %c0 : i64
      }
      %d = llvm.getelementptr %taken[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %d : i64, !llvm.ptr
    }
    return
  }

  // A pooled connection taken for a request is still usable: one poll
  // without waiting runs its expired timers (the idle timeout closes it)
  // and pending input (a GOAWAY, a CONNECTION_CLOSE).
  func.func private @hc_usable(%st: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %ep = layout.load %st, @h3c::@ep : !llvm.ptr -> !llvm.ptr
    func.call @quic_ep_poll(%ep, %c0) : (!llvm.ptr, i64) -> ()
    func.call @hc_dgram_drain(%st) : (!llvm.ptr) -> ()
    %cl = layout.load %st, @h3c::@closed : !llvm.ptr -> i64
    %dr = layout.load %st, @h3c::@draining : !llvm.ptr -> i64
    %bad = arith.ori %cl, %dr : i64
    %ok = arith.cmpi eq, %bad, %c0 : i64
    return %ok : i1
  }

  // A usable pooled connection for the key | null; unusable ones are ended.
  func.func private @hc_acquire(%key: !llvm.ptr, %kl: i64, %addr: !llvm.ptr, %port: i64) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    cf.br ^loop
  ^loop:
    %st = func.call @hc_pool_take(%key, %kl, %addr, %port) : (!llvm.ptr, i64, !llvm.ptr, i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %none, ^ret(%null : !llvm.ptr), ^check
  ^check:
    %ok = func.call @hc_usable(%st) : (!llvm.ptr) -> i1
    cf.cond_br %ok, ^ret(%st : !llvm.ptr), ^drop
  ^drop:
    func.call @hc_destroy(%st) : (!llvm.ptr) -> ()
    cf.br ^loop
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  // After a request: the connection goes back to the pool when it can
  // serve another request (our own TLS configuration, open, not draining,
  // the request stream complete or cancelled by us for a too long body),
  // else it ends.
  func.func private @hc_release(%st: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %emsgsize = arith.constant -90 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cfg = layout.load %st, @h3c::@cfg : !llvm.ptr -> !llvm.ptr
    %cl = layout.load %st, @h3c::@closed : !llvm.ptr -> i64
    %dr = layout.load %st, @h3c::@draining : !llvm.ptr -> i64
    %res = layout.load %st, @h3c::@result : !llvm.ptr -> i64
    %own = llvm.icmp "ne" %cfg, %null : !llvm.ptr
    %gone = arith.ori %cl, %dr : i64
    %live = arith.cmpi eq, %gone, %c0 : i64
    %done = arith.cmpi eq, %res, %c1 : i64
    %big = arith.cmpi eq, %res, %emsgsize : i64
    %clean = arith.ori %done, %big : i1
    %a = arith.andi %own, %live : i1
    %keep = arith.andi %a, %clean : i1
    cf.cond_br %keep, ^pool, ^end
  ^pool:
    %now = llvm.call @monotonic_ns() : () -> i64
    layout.store %now, %st, @h3c::@last_used : i64, !llvm.ptr
    layout.store %c0, %st, @h3c::@dgram_mode : i64, !llvm.ptr
    layout.store %c0, %st, @h3c::@keep_open : i64, !llvm.ptr
    layout.store %null, %st, @h3c::@req : !llvm.ptr, !llvm.ptr
    layout.store %null, %st, @h3c::@authority : !llvm.ptr, !llvm.ptr
    layout.store %null, %st, @h3c::@path : !llvm.ptr, !llvm.ptr
    layout.store %null, %st, @h3c::@method : !llvm.ptr, !llvm.ptr
    layout.store %null, %st, @h3c::@content : !llvm.ptr, !llvm.ptr
    layout.store %null, %st, @h3c::@body : !llvm.ptr, !llvm.ptr
    %ev = func.call @hc_pool_put(%st) : (!llvm.ptr) -> !llvm.ptr
    %evicted = llvm.icmp "ne" %ev, %null : !llvm.ptr
    scf.if %evicted {
      func.call @hc_destroy(%ev) : (!llvm.ptr) -> ()
    }
    cf.br ^ret
  ^end:
    func.call @hc_destroy(%st) : (!llvm.ptr) -> ()
    cf.br ^ret
  ^ret:
    return
  }

  func.func @h3_pool_close_all() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %taken = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    func.call @hc_pool_drain(%taken) : (!llvm.ptr) -> ()
    %n = scf.for %i = %c0 to %c8 step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %d = llvm.getelementptr %taken[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %d : !llvm.ptr -> i64
      %has = arith.cmpi ne, %v, %c0 : i64
      scf.if %has {
        %e = llvm.inttoptr %v : i64 to !llvm.ptr
        func.call @hc_destroy(%e) : (!llvm.ptr) -> ()
      }
      %one = arith.extui %has : i1 to i64
      %k1 = arith.addi %k, %one : i64
      scf.yield %k1 : i64
    }
    return %n : i64
  }

  // Moves every pooled connection to a new local port (quic_conn_migrate,
  // RFC 9000 §9.2): each is taken out of the pool, migrated, polled in
  // 20 ms slices for up to 2 s until the new path is in use (path
  // switches, quic_conn_stat 21, grew) or its validation failed (stat 23
  // grew), and put back; connections that closed meanwhile are ended.
  // Returns the number of connections now on a new path.
  func.func @h3_pool_migrate() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c21 = arith.constant 21 : i64
    %c23 = arith.constant 23 : i64
    %slice = arith.constant 20000000 : i64
    %limit = arith.constant 2000000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %taken = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    func.call @hc_pool_drain(%taken) : (!llvm.ptr) -> ()
    %n = scf.for %i = %c0 to %c8 step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %d = llvm.getelementptr %taken[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %d : !llvm.ptr -> i64
      %has = arith.cmpi ne, %v, %c0 : i64
      %got = scf.if %has -> (i64) {
        %st = llvm.inttoptr %v : i64 to !llvm.ptr
        %ok = func.call @hc_usable(%st) : (!llvm.ptr) -> i1
        %moved = scf.if %ok -> (i64) {
          %conn = layout.load %st, @h3c::@conn : !llvm.ptr -> !llvm.ptr
          %ep = layout.load %st, @h3c::@ep : !llvm.ptr -> !llvm.ptr
          %sw0 = func.call @quic_conn_stat(%conn, %c21) : (!llvm.ptr, i64) -> i64
          %fa0 = func.call @quic_conn_stat(%conn, %c23) : (!llvm.ptr, i64) -> i64
          %e = func.call @quic_conn_migrate(%conn) : (!llvm.ptr) -> i64
          %started = arith.cmpi eq, %e, %c0 : i64
          %res = scf.if %started -> (i64) {
            %start = llvm.call @monotonic_ns() : () -> i64
            %deadline = arith.addi %start, %limit : i64
            %done = scf.while (%w = %c0) : (i64) -> i64 {
              %now = llvm.call @monotonic_ns() : () -> i64
              %early = arith.cmpi slt, %now, %deadline : i64
              %pending = arith.cmpi eq, %w, %c0 : i64
              %go = arith.andi %early, %pending : i1
              scf.condition(%go) %w : i64
            } do {
            ^bb0(%w: i64):
              func.call @quic_ep_poll(%ep, %slice) : (!llvm.ptr, i64) -> ()
              %sw = func.call @quic_conn_stat(%conn, %c21) : (!llvm.ptr, i64) -> i64
              %fa = func.call @quic_conn_stat(%conn, %c23) : (!llvm.ptr, i64) -> i64
              %cl = layout.load %st, @h3c::@closed : !llvm.ptr -> i64
              %switched = arith.cmpi sgt, %sw, %sw0 : i64
              %failed = arith.cmpi sgt, %fa, %fa0 : i64
              %closed = arith.cmpi ne, %cl, %c0 : i64
              %m1 = arith.constant -1 : i64
              %stop = arith.ori %failed, %closed : i1
              %w1 = arith.select %stop, %m1, %c0 : i64
              %w2 = arith.select %switched, %c1, %w1 : i64
              scf.yield %w2 : i64
            }
            %yes = arith.cmpi eq, %done, %c1 : i64
            %one = arith.extui %yes : i1 to i64
            scf.yield %one : i64
          } else {
            scf.yield %c0 : i64
          }
          %cl = layout.load %st, @h3c::@closed : !llvm.ptr -> i64
          %alive = arith.cmpi eq, %cl, %c0 : i64
          scf.if %alive {
            %ev = func.call @hc_pool_put(%st) : (!llvm.ptr) -> !llvm.ptr
            %evicted = llvm.icmp "ne" %ev, %null : !llvm.ptr
            scf.if %evicted {
              func.call @hc_destroy(%ev) : (!llvm.ptr) -> ()
            }
          } else {
            func.call @hc_destroy(%st) : (!llvm.ptr) -> ()
          }
          scf.yield %res : i64
        } else {
          func.call @hc_destroy(%st) : (!llvm.ptr) -> ()
          scf.yield %c0 : i64
        }
        scf.yield %moved : i64
      } else {
        scf.yield %c0 : i64
      }
      %k1 = arith.addi %k, %got : i64
      scf.yield %k1 : i64
    }
    return %n : i64
  }

  func.func @h3_pool_stat(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %einval = arith.constant -22 : i64
    %inrange = arith.cmpi ult, %k, %c4 : i64
    %pooled = arith.cmpi eq, %k, %c2 : i64
    cf.cond_br %inrange, ^which, ^ret(%einval : i64)
  ^which:
    cf.cond_br %pooled, ^count, ^stat
  ^stat:
    %sc = func.call @hc_stats_ctr() : () -> !llvm.ptr
    %v = func.call @pcpu_ctr_sum(%sc, %k) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%v : i64)
  ^count:
    %n = scf.for %i = %c0 to %c8 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %q = func.call @hc_slot(%i) : (i64) -> !llvm.ptr
      %sv = llvm.load %q atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %has = arith.cmpi ugt, %sv, %c1 : i64
      %one = arith.extui %has : i1 to i64
      %a1 = arith.addi %a, %one : i64
      scf.yield %a1 : i64
    }
    cf.br ^ret(%n : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  //===-- requests (RFC 9114 §4.1, §5.2; RFC 9297 §2.1) ------------------===//
  // The public request, open-request and datagram calls; O(pool) to find
  // a connection plus the exchange.

  // One request (mode 0: to its end; mode 1: until the final response
  // HEADERS, the stream kept open): parses and resolves url, takes a
  // pooled connection for its authority or opens one, sends the request and
  // polls.  A request the server did not process (-11: GOAWAY, rejection,
  // graceful close) is sent once more on a new connection.  mode 0, or a
  // failure: the result (status | -errno), the connection released; mode 1
  // with a final status: the status, *hout = the connection.
  func.func private @hc_exchange(%url: !llvm.ptr, %ulen: i64, %req: !llvm.ptr, %body: !llvm.ptr, %cap: i64, %mode: i64, %hout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %deftime = arith.constant 10000000000 : i64
    %eagain = arith.constant -11 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t = arith.constant true
    %f = arith.constant false
    layout.store %c0, %req, @h3_req::@session_stored : i64, !llvm.ptr
    layout.store %c0, %req, @h3_req::@reused : i64, !llvm.ptr
    %u:8 = func.call @hc_url(%url, %ulen) : (!llvm.ptr, i64) -> (i64, i64, i64, i64, i64, i64, i64, i64)
    %ubad = arith.cmpi ne, %u#0, %c0 : i64
    cf.cond_br %ubad, ^ret(%u#0 : i64), ^time
  ^time:
    %t0 = layout.load %req, @h3_req::@timeout : !llvm.ptr -> i64
    %tdef = arith.cmpi eq, %t0, %c0 : i64
    %timeout = arith.select %tdef, %deftime, %t0 : i64
    %start = llvm.call @monotonic_ns() : () -> i64
    %deadline = arith.addi %start, %timeout : i64
    %host = llvm.getelementptr %url[%u#1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %addr = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %rs:2 = func.call @hc_resolve(%host, %u#2, %addr, %timeout) : (!llvm.ptr, i64, !llvm.ptr, i64) -> (i64, i1)
    %rbad = arith.cmpi ne, %rs#0, %c0 : i64
    cf.cond_br %rbad, ^ret(%rs#0 : i64), ^setup
  ^setup:
    %ap = llvm.getelementptr %url[%u#4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %pp = llvm.getelementptr %url[%u#6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %tmpl = layout.load %req, @h3_req::@tls : !llvm.ptr -> !llvm.ptr
    %own = llvm.icmp "eq" %tmpl, %null : !llvm.ptr
    %fl = layout.load %req, @h3_req::@flags : !llvm.ptr -> i64
    %fb = arith.andi %fl, %c4 : i64
    %forcenew = arith.cmpi ne, %fb, %c0 : i64
    %nf = arith.xori %forcenew, %t : i1
    %pool0 = arith.andi %own, %nf : i1
    cf.br ^attempt(%c0, %pool0 : i64, i1)
  ^attempt(%tries: i64, %usepool: i1):
    %st0 = scf.if %usepool -> (!llvm.ptr) {
      %a = func.call @hc_acquire(%ap, %u#5, %addr, %u#3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %a : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    %reused = llvm.icmp "ne" %st0, %null : !llvm.ptr
    cf.cond_br %reused, ^go(%st0, %t : !llvm.ptr, i1), ^open
  ^open:
    %nc:2 = func.call @hc_connect(%req, %host, %u#2, %rs#1, %addr, %u#3, %ap, %u#5) : (!llvm.ptr, !llvm.ptr, i64, i1, !llvm.ptr, i64, !llvm.ptr, i64) -> (!llvm.ptr, i64)
    %nonc = llvm.icmp "eq" %nc#0, %null : !llvm.ptr
    cf.cond_br %nonc, ^ret(%nc#1 : i64), ^opened
  ^opened:
    func.call @hc_stat_add(%c0, %c1) : (i64, i64) -> ()
    cf.br ^go(%nc#0, %f : !llvm.ptr, i1)
  ^go(%st: !llvm.ptr, %isre: i1):
    func.call @hc_begin(%st, %req, %ap, %u#5, %pp, %u#7, %body, %cap, %mode, %timeout) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> ()
    %rei = arith.extui %isre : i1 to i64
    layout.store %rei, %st, @h3c::@reused : i64, !llvm.ptr
    cf.cond_br %isre, ^reuse(%st : !llvm.ptr), ^fresh(%st : !llvm.ptr)
  ^reuse(%rst: !llvm.ptr):
    func.call @hc_stat_add(%c1, %c1) : (i64, i64) -> ()
    // The server's SETTINGS normally arrived during an earlier request;
    // otherwise hc_frame_end sends the request once they do.
    %sr = layout.load %rst, @h3c::@settings_rcvd : !llvm.ptr -> i64
    %ready = arith.cmpi ne, %sr, %c0 : i64
    scf.if %ready {
      func.call @hc_send_request(%rst) : (!llvm.ptr) -> ()
    }
    cf.br ^run(%rst : !llvm.ptr)
  ^fresh(%fst: !llvm.ptr):
    %conn = layout.load %fst, @h3c::@conn : !llvm.ptr -> !llvm.ptr
    %ep = layout.load %fst, @h3c::@ep : !llvm.ptr -> !llvm.ptr
    %z = func.call @quic_conn_early(%conn) : (!llvm.ptr) -> i64
    %zoffered = arith.cmpi eq, %z, %c1 : i64
    // Early data carries the request when its method is safe (RFC 9110
    // §9.2.1, RFC 8470 §4) or the caller asked for it (flag bit 1).
    %safe = func.call @hc_safe(%fst) : (!llvm.ptr) -> i1
    %c2f = arith.constant 2 : i64
    %fb1 = arith.andi %fl, %c2f : i64
    %forced = arith.cmpi ne, %fb1, %c0 : i64
    %may = arith.ori %safe, %forced : i1
    %zreq = arith.andi %zoffered, %may : i1
    scf.if %zoffered {
      func.call @hc_uni_streams(%fst, %conn) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    scf.if %zreq {
      func.call @hc_send_request(%fst) : (!llvm.ptr) -> ()
    }
    scf.if %zoffered {
      func.call @quic_ep_poll(%ep, %c0) : (!llvm.ptr, i64) -> ()
    }
    cf.br ^run(%fst : !llvm.ptr)
  ^run(%xst: !llvm.ptr):
    %r = func.call @hc_run(%xst, %deadline, %mode) : (!llvm.ptr, i64, i64) -> i64
    %unproc = arith.cmpi eq, %r, %eagain : i64
    %first = arith.cmpi eq, %tries, %c0 : i64
    %again = arith.andi %unproc, %first : i1
    cf.cond_br %again, ^retry(%xst : !llvm.ptr), ^outcome(%xst, %r : !llvm.ptr, i64)
  ^retry(%ost: !llvm.ptr):
    func.call @hc_destroy(%ost) : (!llvm.ptr) -> ()
    func.call @hc_stat_add(%c3, %c1) : (i64, i64) -> ()
    cf.br ^attempt(%c1, %f : i64, i1)
  ^outcome(%dst: !llvm.ptr, %res: i64):
    %status = layout.load %dst, @h3c::@status : !llvm.ptr -> i64
    %ismode1 = arith.cmpi eq, %mode, %c1 : i64
    %final = arith.cmpi sgt, %status, %c0 : i64
    %notfail = arith.cmpi sge, %res, %c0 : i64
    %o0 = arith.andi %ismode1, %final : i1
    %opened = arith.andi %o0, %notfail : i1
    cf.cond_br %opened, ^handle(%dst, %status : !llvm.ptr, i64), ^finish(%dst, %res, %status : !llvm.ptr, i64, i64)
  ^handle(%hst: !llvm.ptr, %hs: i64):
    // The URL's authority and path are the caller's: not kept.
    layout.store %null, %hst, @h3c::@authority : !llvm.ptr, !llvm.ptr
    layout.store %null, %hst, @h3c::@path : !llvm.ptr, !llvm.ptr
    llvm.store %hst, %hout : !llvm.ptr, !llvm.ptr
    cf.br ^ret(%hs : i64)
  ^finish(%est: !llvm.ptr, %eres: i64, %es: i64):
    func.call @hc_report(%est, %req) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @hc_release(%est) : (!llvm.ptr) -> ()
    %ok = arith.cmpi eq, %eres, %c1 : i64
    %out = arith.select %ok, %es, %eres : i64
    cf.br ^ret(%out : i64)
  ^ret(%rv: i64):
    return %rv : i64
  }

  func.func @h3_request(%url: !llvm.ptr, %ulen: i64, %req: !llvm.ptr, %body: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %r = func.call @hc_exchange(%url, %ulen, %req, %body, %cap, %c0, %null) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @h3_request_open(%url: !llvm.ptr, %ulen: i64, %req: !llvm.ptr, %body: !llvm.ptr, %cap: i64, %hout: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    llvm.store %null, %hout : !llvm.ptr, !llvm.ptr
    %r = func.call @hc_exchange(%url, %ulen, %req, %body, %cap, %c1, %hout) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @h3_request_close(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %req = layout.load %st, @h3c::@req : !llvm.ptr -> !llvm.ptr
    layout.store %c0, %st, @h3c::@keep_open : i64, !llvm.ptr
    %res0 = layout.load %st, @h3c::@result : !llvm.ptr -> i64
    %running = arith.cmpi eq, %res0, %c0 : i64
    scf.if %running {
      // FIN now, or with the last content byte still queued (on_writable).
      %q = layout.load %st, @h3c::@content_queued : !llvm.ptr -> i64
      %cl = layout.load %st, @h3c::@content_len : !llvm.ptr -> i64
      %all = arith.cmpi sge, %q, %cl : i64
      scf.if %all {
        %conn = layout.load %st, @h3c::@conn : !llvm.ptr -> !llvm.ptr
        %sid = layout.load %st, @h3c::@req_sid : !llvm.ptr -> i64
        %rx = layout.load %st, @h3c::@rxbuf : !llvm.ptr -> !llvm.ptr
        %w = func.call @quic_stream_send(%conn, %sid, %rx, %c0, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      }
      %to = layout.load %st, @h3c::@timeout : !llvm.ptr -> i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %dl = arith.addi %now, %to : i64
      %r = func.call @hc_run(%st, %dl, %c0) : (!llvm.ptr, i64, i64) -> i64
    }
    %res = layout.load %st, @h3c::@result : !llvm.ptr -> i64
    %status = layout.load %st, @h3c::@status : !llvm.ptr -> i64
    func.call @hc_report(%st, %req) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @hc_release(%st) : (!llvm.ptr) -> ()
    %ok = arith.cmpi eq, %res, %c1 : i64
    %out = arith.select %ok, %status, %res : i64
    return %out : i64
  }

  func.func @h3_datagram_send(%st: !llvm.ptr, %data: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %econnreset = arith.constant -104 : i64
    %eopnotsupp = arith.constant -95 : i64
    %einval = arith.constant -22 : i64
    %emsgsize = arith.constant -90 : i64
    // A DATAGRAM payload holds at most 1100 bytes (quic_conn_datagram_send):
    // the Quarter Stream ID and the payload are built on the stack.
    %maxd = arith.constant 1100 : i64
    %buf = llvm.alloca %maxd x i8 : (i64) -> !llvm.ptr
    %res = layout.load %st, @h3c::@result : !llvm.ptr -> i64
    %ended = arith.cmpi ne, %res, %c0 : i64
    cf.cond_br %ended, ^ret(%econnreset : i64), ^neg
  ^neg:
    %bad = arith.cmpi slt, %len, %c0 : i64
    cf.cond_br %bad, ^ret(%einval : i64), ^peer
  ^peer:
    %pd = layout.load %st, @h3c::@peer_dgram : !llvm.ptr -> i64
    %no = arith.cmpi eq, %pd, %c0 : i64
    cf.cond_br %no, ^ret(%eopnotsupp : i64), ^build
  ^build:
    %sid = layout.load %st, @h3c::@req_sid : !llvm.ptr -> i64
    %q = arith.shrui %sid, %c2 : i64
    %vl = func.call @quic_varint_len(%q) : (i64) -> i64
    %n = arith.addi %vl, %len : i64
    %big = arith.cmpi sgt, %n, %maxd : i64
    cf.cond_br %big, ^ret(%emsgsize : i64), ^send
  ^send:
    %k = func.call @quic_varint_put(%buf, %q) : (!llvm.ptr, i64) -> i64
    %dst = llvm.getelementptr %buf[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m = llvm.call @memcpy(%dst, %data, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %conn = layout.load %st, @h3c::@conn : !llvm.ptr -> !llvm.ptr
    %r = func.call @quic_conn_datagram_send(%conn, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %sent = arith.cmpi eq, %r, %c0 : i64
    scf.if %sent {
      %ep = layout.load %st, @h3c::@ep : !llvm.ptr -> !llvm.ptr
      func.call @quic_ep_poll(%ep, %c0) : (!llvm.ptr, i64) -> ()
    }
    cf.br ^ret(%r : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  func.func @h3_datagram_recv(%st: !llvm.ptr, %buf: !llvm.ptr, %cap: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %slice = arith.constant 20000000 : i64
    %eagain = arith.constant -11 : i64
    %econnreset = arith.constant -104 : i64
    %etimedout = arith.constant -110 : i64
    %ep = layout.load %st, @h3c::@ep : !llvm.ptr -> !llvm.ptr
    %start = llvm.call @monotonic_ns() : () -> i64
    %deadline = arith.addi %start, %timeout : i64
    cf.br ^loop
  ^loop:
    %r = func.call @hc_dgram_take(%st, %buf, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %none = arith.cmpi eq, %r, %eagain : i64
    cf.cond_br %none, ^state, ^ret(%r : i64)
  ^state:
    %res = layout.load %st, @h3c::@result : !llvm.ptr -> i64
    %ended = arith.cmpi ne, %res, %c0 : i64
    cf.cond_br %ended, ^ret(%econnreset : i64), ^time
  ^time:
    %now = llvm.call @monotonic_ns() : () -> i64
    %late = arith.cmpi sge, %now, %deadline : i64
    cf.cond_br %late, ^ret(%etimedout : i64), ^wait
  ^wait:
    %left = arith.subi %deadline, %now : i64
    %w = arith.minsi %left, %slice : i64
    func.call @quic_ep_poll(%ep, %w) : (!llvm.ptr, i64) -> ()
    cf.br ^loop
  ^ret(%v: i64):
    return %v : i64
  }
}
