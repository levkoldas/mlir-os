// HTTP/3 server (RFC 9114) over the QUIC connection API
// (net/quic/endpoint.mlir, net/quic/conn.mlir) with QPACK (RFC 9204,
// dynamic table) from net/quic/qpack.mlir; also the frame, SETTINGS and
// stream helpers the client (net/quic/h3client.mlir) shares.
//
// Endpoint.  h3_start(port, cfg) registers the production routes
// (http_routes_init), sets ALPN "h3" (RFC 9114 §3.1) on the server TLS
// configuration, creates a QUIC endpoint on the UDP port with the
// callback table @h3_app and starts its I/O task.  cfg null uses the
// persistent identity (net/tls/identity.mlir, ECDSA P-256, key type 2):
// a detached I/O task waits for it (retried every second while it is not
// available yet) and then starts the endpoint, so h3_start returns at
// once; a given cfg (the caller's certificate, e.g. a test's) starts the
// endpoint synchronously.  The endpoint owns cfg.  The callbacks run on
// the endpoint's shard tasks (one per CPU, net/quic/endpoint.mlir), each
// connection's always on its own shard, so per-connection state needs no
// locking; the statistics are atomic and the early-data context is
// replaced under the endpoint's configuration lock.
//
// Connection setup (on_established, or the first on_readable of a request
// sent in 0-RTT data, §6.2): a QPACK decoder (maximum
// capacity 4096, 16 blocked streams) and encoder per connection, and three
// server unidirectional streams (h3_open_uni_streams): the control stream
// (type 0x00) carrying SETTINGS (§7.2.4) QPACK_MAX_TABLE_CAPACITY (0x01) =
// 4096, QPACK_BLOCKED_STREAMS (0x07) = 16, MAX_FIELD_SECTION_SIZE (0x06) =
// 16384, i.e. the 13 bytes
//   00 04 0a 01 50 00 07 10 06 80 00 40 00
// and the QPACK encoder (0x02) and decoder (0x03) streams.
//
// Peer unidirectional streams (§6.2): the type varint selects control
// (0x00), QPACK encoder (0x02: bytes go to qpack_dec_encoder_input, errors
// are QPACK_ENCODER_STREAM_ERROR; requests it unblocks are decoded at
// once), QPACK decoder (0x03: qpack_enc_decoder_input, errors
// QPACK_DECODER_STREAM_ERROR) or push (0x01: client push streams are
// H3_STREAM_CREATION_ERROR).  A second stream of the same critical type is
// H3_STREAM_CREATION_ERROR; unknown and reserved types are read-aborted
// with STOP_SENDING(H3_STREAM_CREATION_ERROR) (§6.2.3, §9).  Closing or
// resetting a critical stream is H3_CLOSED_CRITICAL_STREAM (§6.2.1, RFC
// 9204 §4.2), as is a refused send on our QPACK streams.
//
// Frames (§7.1, §7.2): type varint, length varint, payload.  Unknown and
// reserved types (0x1f * N + 0x21) are skipped.  The control stream must
// start with SETTINGS (else H3_MISSING_SETTINGS; payload over 4096 bytes:
// H3_EXCESSIVE_LOAD); its payload is checked by h3_settings_parse and the
// peer's QPACK_MAX_TABLE_CAPACITY / QPACK_BLOCKED_STREAMS go to
// qpack_enc_settings (Set Dynamic Table Capacity on our encoder stream);
// before that our responses use the static table only.  A second
// SETTINGS, DATA, HEADERS or PUSH_PROMISE there is H3_FRAME_UNEXPECTED;
// a GOAWAY's push ID must be one varint (else H3_FRAME_ERROR) and never
// grow (else H3_ID_ERROR, §5.2); MAX_PUSH_ID and CANCEL_PUSH are skipped.  On a request stream
// CANCEL_PUSH, SETTINGS, PUSH_PROMISE, GOAWAY, MAX_PUSH_ID, DATA before
// HEADERS and the HTTP/2-only types 0x02/0x06/0x08/0x09 (§7.2.8) are
// H3_FRAME_UNEXPECTED.  A stream that ends inside a frame is
// H3_FRAME_ERROR.  Connection errors call quic_conn_close with the code;
// later callbacks of that connection are ignored.
//
// Requests (§4.1): the first HEADERS frame of a client bidirectional stream
// is collected (payload <= 16448 bytes, the advertised field section limit
// plus slack for the prefix; larger frames are rejected with
// H3_REQUEST_REJECTED) and decoded with qpack_dec_section; a QPACK error is
// the connection error QPACK_DECOMPRESSION_FAILED (0x200).  A section
// whose Required Insert Count is not yet reached blocks (RFC 9204 §2.1.2,
// §2.2.1): the frame stays buffered (phase 3) and the request stream is
// no longer read, so its DATA frames wait in the QUIC flow-control
// window; only the rest of the 4 KiB chunk read with the frame (and a FIN
// read with it or right after it) is held.  When the encoder stream
// unblocks it the request is decoded, the held bytes are fed, a held FIN
// ends the stream, and reading resumes.  A blocked stream still notices a
// peer reset (zero-byte reads).  Decoded
// sections with dynamic references are acknowledged on our decoder stream;
// a request stream reset by the peer or aborted by a stream error gets a
// Stream Cancellation.  The request must carry :method, :scheme and :path
// once each, pseudo-header fields before regular ones, no other
// pseudo-header and no uppercase field name (§4.3.1, §4.2); otherwise the
// stream is reset with H3_MESSAGE_ERROR.  Request DATA and trailer HEADERS
// are drained.  A stream that ends before its HEADERS frame is reset with
// H3_REQUEST_INCOMPLETE; a peer reset of an unfinished request is answered
// with H3_REQUEST_CANCELLED.
// Routing: the request goes through the shared route table
// (net/httproute.mlir: http_dispatch with the method code and :path up to
// '?'; production routes GET|HEAD / and GET /ws, the latter 501 here),
// with one HTTP/3 rule first: any method but GET and HEAD in a request
// that arrived in 0-RTT data gets 425 (RFC 8470 §5.2: only the safe GET
// and HEAD are served from early data; the client may repeat it after the
// handshake).  GET and HEAD are dispatched once HEADERS is decoded (DATA
// is drained); other methods collect their content (DATA frames, phase 4,
// at most HTTP_BODY_MAX bytes, more is 413) and are dispatched when the
// request stream ends.
// Response (§4.1): one HEADERS frame with the handler's :status,
// content-type, content-length and server: ring0, encoded by the connection's QPACK
// encoder (h3_response_head; with the peer's table it inserts
// content-type and server values once and references them, see
// net/quic/qpack.mlir; encoder-stream bytes are sent before the response),
// then, unless HEAD, for a non-empty body one DATA frame header with the
// whole body length and the body, written by http_resp_body straight into
// the stream's send buffer (quic_stream_send_span / _commit, one copy) as
// far as it has room and resumed from on_writable; the last piece carries
// FIN.
// HEAD sends only the HEADERS frame and FIN.  A failed send (peer
// STOP_SENDING) abandons the response and sends
// STOP_SENDING(H3_REQUEST_CANCELLED).
//
// Graceful shutdown (§5.2): h3_shutdown has every shard task send GOAWAY
// on each of its established connections' control streams, carrying the client
// bidirectional stream id after the highest request accepted so far.
// Later request streams at or above it are refused with STOP_SENDING and
// RESET_STREAM H3_REQUEST_REJECTED (the client may retry them elsewhere);
// once no request stream is left and the GOAWAY was acknowledged
// (quic_stream_unacked; on_writable of the control stream reports the
// progress) the connection closes with H3_NO_ERROR.  New connections are
// still accepted (and served normally).
//
// Memory bounds: per connection one @h3_conn block and its QPACK
// state (net/quic/qpack.mlir); per peer stream one @h3_stream block
// (the number of streams is bounded by the QUIC stream limits), a HEADERS
// buffer of at most 16448 bytes while it is collected or blocked (at most
// 16 blocked, each holding up to 4 KiB of the bytes behind it), up to
// HTTP_BODY_MAX bytes of request content (with the
// request's path copied behind it) and the handler's response body while
// it is sent.  Decoding a request's header section is scoped in the
// task's scratch arena (mm/arena.mlir via sched_scratch): the decoded path
// lives there until the request has been dispatched, and only a request
// whose content is still to come keeps a heap copy (behind its content
// buffer).  A stream's
// state is freed when both its response is finished (or abandoned) and
// its receive side ended (FIN consumed or reset), and all of a
// connection's state in on_closed.
//
// The server sends no SETTINGS_H3_DATAGRAM and advertises no QUIC
// max_datagram_frame_size, so clients send it no HTTP Datagrams.
//
// Layouts: @h3_conn (guest/layout/h3_conn.mlir, with the request info
// @h3_req_info and QPACK field records @qpack_field) and @h3_stream
// (guest/layout/h3_stream.mlir).
//
// API:
//   h3_start(port, cfg | null) -> 0 (started, starting with the identity,
//       or already running on this port; a given cfg is then freed) | -16
//       (running on another port) | -12 | TLS config / endpoint start
//       error
//   h3_stat(k) -> count | -22: 0 connections established, 1 requests
//       served, 2 stream/connection errors, 3 response bytes of finished
//       responses (frame headers, field sections and bodies); QPACK over
//       all connections: 4 inserts received on peers' encoder streams,
//       5 dynamic references decoded in requests, 6 request sections
//       blocked, 7 inserts sent, 8 dynamic references encoded in
//       responses, 9 Section Acknowledgments received, 10 425 Too Early
//       responses, 11 GOAWAY frames sent, 12 requests refused after GOAWAY
//   h3_shutdown() -> 0 | -2 (not started) | -16 (an earlier call is still
//       pending): graceful shutdown of the current connections (above);
//       returns at once, the shard tasks send the GOAWAY frames
//   h3_endpoint() -> the server's QUIC endpoint (net/quic/endpoint.mlir;
//       null before h3_start): Retry policy and statistics; configure it
//       before clients connect
//   h3_early(policy) -> 0 | -22 | -2 (not started) | err   0-RTT: 0 off,
//       1 on (default: tickets allow early data bound to our SETTINGS,
//       RFC 9114 §7.2.4.2), 2 tickets allow early data but the context
//       changes with every connection so attempts are rejected
//   h3_frame_put(out, type, len) -> header bytes (at most 16)
//   h3_frame_parse(p, avail, type_out, len_out) -> header bytes | -1
//       (incomplete); *type_out, *len_out (i64)
//   h3_settings_parse(p, len, out) -> 0 | H3_FRAME_ERROR (truncated) |
//       H3_SETTINGS_ERROR (HTTP/2 identifier, repeated QPACK, field
//       section or H3_DATAGRAM setting, H3_DATAGRAM not 0 or 1);
//       out = @h3_settings {QPACK_MAX_TABLE_CAPACITY,
//       QPACK_BLOCKED_STREAMS, SETTINGS_H3_DATAGRAM}, 0 when absent
//   h3_open_uni_streams(conn, sids, dgram) -> 0 | -1: control + SETTINGS
//       (with SETTINGS_H3_DATAGRAM = 1, 0x33, when dgram != 0; RFC 9297
//       §2.1.1), QPACK encoder and decoder streams; sids = @h3_uni_sids
//       {control, encoder, decoder sid}
//   h3_goaway_send(conn, ctrl_sid, id) -> 0 | -1   GOAWAY frame (§7.2.6)
//   h3_goaway_parse(p, len) -> id | -1   a GOAWAY payload
//   h3_qpack_flush(conn, dec, enc, dec_sid, enc_sid) -> 0 | send error |
//       -12: pending QPACK decoder / encoder instructions onto their streams
//   h3_request_parse(dec, sid, block, len, info) -> 0 | 1 (blocked) | -71
//       (QPACK) | -74 (malformed request, EBADMSG) | -12; fills the
//       @h3_req_info (method code, a copy of the path in the calling task's
//       scratch arena, sched_scratch: valid until the caller releases a
//       mark it took before the call)
//   h3_response_head(enc, sid, out, status, ctype, clen, data) -> bytes |
//       -12 | -105: HEADERS frame (ctype HTTP_CT_*: 0 text/html, 1
//       application/octet-stream, 2 text/plain) and, when data = 1 and
//       clen > 0, the DATA frame header; at most 288 bytes
// Costs: O(bytes) per stream plus the QPACK costs of net/quic/qpack.mlir;
// a body byte is copied once on its way to the stream (the former 16 KiB
// per-connection transmit buffer and its copy are gone).
module {
  llvm.mlir.global internal @h3_started(0 : i64) {alignment = 8 : i64} : i64
  // The 13 h3_stat counters, per CPU (core/pcpuctr.mlir): every shard
  // counts requests and frames without sharing a cache line.
  llvm.mlir.global internal @h3_stats() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  func.func private @pcpu_ctr_once(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @pcpu_ctr_add(!llvm.ptr, i64, i64)
  func.func private @pcpu_ctr_sum(!llvm.ptr, i64) -> i64
  llvm.mlir.global internal @h3_ep(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @h3_early_mode(1 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @h3_early_gen(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @h3_app(dense<0> : tensor<5xi64>) {alignment = 8 : i64} : !llvm.array<5 x i64>
  llvm.mlir.global internal constant @alpn_h3("\02h3")
  llvm.mlir.global internal constant @m_idwait("h3: waits for the TLS identity (store, clock, address)\0A\00")
  llvm.mlir.global internal constant @m_idfail("h3: no TLS identity, HTTP/3 off, error -\00")
  llvm.mlir.global internal constant @ctrl_preface("\00\04\0A\01\50\00\07\10\06\80\00\40\00")
  llvm.mlir.global internal constant @ctrl_preface_dg("\00\04\0C\01\50\00\07\10\06\80\00\40\00\33\01")
  llvm.mlir.global internal constant @qpack_enc_type("\02")
  llvm.mlir.global internal constant @qpack_dec_type("\03")
  llvm.mlir.global internal constant @ct_octet("application/octet-stream")
  llvm.mlir.global internal constant @ct_html("text/html; charset=utf-8")
  llvm.mlir.global internal constant @ct_plain("text/plain")
  llvm.mlir.global internal constant @n_status(":status")
  llvm.mlir.global internal constant @n_ctype("content-type")
  llvm.mlir.global internal constant @n_clen("content-length")
  llvm.mlir.global internal constant @n_server("server")
  llvm.mlir.global internal constant @v_server("ring0")
  llvm.mlir.global internal constant @n_method(":method")
  llvm.mlir.global internal constant @n_scheme(":scheme")
  llvm.mlir.global internal constant @n_path(":path")
  llvm.mlir.global internal constant @n_authority(":authority")
  // Connection-specific fields a request must not carry (RFC 9114 §4.2).
  llvm.mlir.global internal constant @n_connection("connection")
  llvm.mlir.global internal constant @n_keep_alive("keep-alive")
  llvm.mlir.global internal constant @n_proxy_conn("proxy-connection")
  llvm.mlir.global internal constant @n_transfer_enc("transfer-encoding")
  llvm.mlir.global internal constant @n_upgrade("upgrade")
  llvm.mlir.global internal constant @n_te("te")
  llvm.mlir.global internal constant @v_trailers("trailers")

  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @tm_len(!llvm.ptr) -> i64
  llvm.func @tm_val(!llvm.ptr, i64) -> i64
  llvm.func @tm_get(!llvm.ptr, i64, i64) -> i64
  llvm.func @tm_put(!llvm.ptr, i64, i64) -> i64
  llvm.func @tm_del(!llvm.ptr, i64) -> i64
  llvm.func @tm_clear(!llvm.ptr)
  llvm.func @sched_scratch() -> !llvm.ptr
  llvm.func @arena_mark(!llvm.ptr) -> i64
  llvm.func @arena_alloc(!llvm.ptr, i64, i64) -> !llvm.ptr
  llvm.func @arena_release(!llvm.ptr, i64)
  llvm.func @tls_config_new(i64) -> !llvm.ptr
  llvm.func @tls_config_free(!llvm.ptr)
  llvm.func @tls_config_set_cert(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @tls_config_set_alpn(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @tls_identity_get(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @sched_detach(!llvm.ptr)
  func.func private @http_method_code(!llvm.ptr, i64) -> i64
  func.func private @http_path_len(!llvm.ptr, i64) -> i64
  func.func private @http_routes_init()
  func.func private @http_dispatch(!llvm.ptr, !llvm.ptr)
  func.func private @http_resp_init(!llvm.ptr)
  func.func private @http_resp_status(!llvm.ptr, i64)
  func.func private @http_resp_body(!llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @http_resp_release(!llvm.ptr)
  func.func private @quic_varint_put(!llvm.ptr, i64) -> i64
  func.func private @quic_varint_len(i64) -> i64
  func.func private @quic_stream_unacked(!llvm.ptr, i64) -> i64
  func.func private @quic_ep_post(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @quic_ep_each(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  func.func private @quic_varint_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @qpack_dec_new(i64, i64) -> !llvm.ptr
  func.func private @qpack_dec_free(!llvm.ptr)
  func.func private @qpack_dec_encoder_input(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @qpack_dec_section(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @qpack_dec_unblocked(!llvm.ptr) -> i64
  func.func private @qpack_dec_cancel(!llvm.ptr, i64) -> i64
  func.func private @qpack_dec_out(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @qpack_dec_stat(!llvm.ptr, i64) -> i64
  func.func private @qpack_enc_new(i64) -> !llvm.ptr
  func.func private @qpack_enc_free(!llvm.ptr)
  func.func private @qpack_enc_settings(!llvm.ptr, i64, i64) -> i64
  func.func private @qpack_enc_decoder_input(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @qpack_enc_section(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @qpack_enc_out(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @qpack_enc_stat(!llvm.ptr, i64) -> i64
  func.func private @qpack_out_consume(!llvm.ptr, i64)
  func.func private @quic_ep_new(i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @quic_ep_start(!llvm.ptr) -> i64
  func.func private @quic_ep_stop(!llvm.ptr)
  func.func private @quic_stream_open(!llvm.ptr, i64) -> i64
  func.func private @quic_stream_send(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  func.func private @quic_stream_send_span(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @quic_stream_send_commit(!llvm.ptr, i64, i64, i64) -> i64
  func.func private @quic_stream_recv(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @quic_stream_reset(!llvm.ptr, i64, i64)
  func.func private @quic_stream_stop_sending(!llvm.ptr, i64, i64)
  func.func private @quic_conn_close(!llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @quic_conn_set_app(!llvm.ptr, !llvm.ptr)
  func.func private @quic_conn_app(!llvm.ptr) -> !llvm.ptr
  func.func private @quic_stream_early(!llvm.ptr, i64) -> i1
  func.func private @quic_ep_set_early_data(!llvm.ptr, i64, !llvm.ptr, i64) -> i64

  //===-- helpers -------------------------------------------------------===//

  func.func private @ld8(%p: !llvm.ptr, %off: i64) -> i64 {
    %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    %v = arith.extui %b : i8 to i64
    return %v : i64
  }
  func.func private @st8(%p: !llvm.ptr, %off: i64, %v: i64) {
    %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i8
    llvm.store %t, %q : i8, !llvm.ptr
    return
  }
  func.func private @minu(%a: i64, %b: i64) -> i64 {
    %lt = arith.cmpi ult, %a, %b : i64
    %r = arith.select %lt, %a, %b : i64
    return %r : i64
  }
  // s[0..n) == lit[0..ln).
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
  func.func private @stats_ctr() -> !llvm.ptr {
    %g = llvm.mlir.addressof @h3_stats : !llvm.ptr
    %n = arith.constant 13 : i64
    %c = func.call @pcpu_ctr_once(%g, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    return %c : !llvm.ptr
  }
  func.func private @stat_add(%k: i64, %v: i64) {
    %c = func.call @stats_ctr() : () -> !llvm.ptr
    func.call @pcpu_ctr_add(%c, %k, %v) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  func.func private @count(%k: i64) {
    %c1 = arith.constant 1 : i64
    func.call @stat_add(%k, %c1) : (i64, i64) -> ()
    return
  }

  func.func @h3_stat(%k: i64) -> i64 {
    %c10 = arith.constant 13 : i64
    %einval = arith.constant -22 : i64
    %ok = arith.cmpi ult, %k, %c10 : i64
    %r = scf.if %ok -> (i64) {
      %c = func.call @stats_ctr() : () -> !llvm.ptr
      %v = func.call @pcpu_ctr_sum(%c, %k) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  //===-- frames (§7.1) -------------------------------------------------===//

  func.func @h3_frame_put(%out: !llvm.ptr, %type: i64, %len: i64) -> i64 {
    %a = func.call @quic_varint_put(%out, %type) : (!llvm.ptr, i64) -> i64
    %p = llvm.getelementptr %out[%a] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = func.call @quic_varint_put(%p, %len) : (!llvm.ptr, i64) -> i64
    %n = arith.addi %a, %b : i64
    return %n : i64
  }

  func.func @h3_frame_parse(%p: !llvm.ptr, %avail: i64, %type_out: !llvm.ptr, %len_out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %a = func.call @quic_varint_get(%p, %avail, %type_out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %abad = arith.cmpi slt, %a, %c0 : i64
    cf.cond_br %abad, ^ret(%cm1 : i64), ^len
  ^len:
    %q = llvm.getelementptr %p[%a] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %rest = arith.subi %avail, %a : i64
    %b = func.call @quic_varint_get(%q, %rest, %len_out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %bbad = arith.cmpi slt, %b, %c0 : i64
    %n = arith.addi %a, %b : i64
    cf.cond_br %bbad, ^ret(%cm1 : i64), ^ret(%n : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  //===-- requests (§4.1, §4.3.1) ---------------------------------------===//

  // qpack_decode callback; ctx = request info.
  func.func private @h3_field(%info: !llvm.ptr, %name: !llvm.ptr, %nlen: i64, %value: !llvm.ptr, %vlen: i64) -> i64 {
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
    %c26 = arith.constant 26 : i64
    %c58 = arith.constant 58 : i64
    %c65 = arith.constant 65 : i64
    %ebadmsg = arith.constant -74 : i64
    %flags = layout.load %info, @h3_req_info::@pseudo : !llvm.ptr -> i64
    %empty = arith.cmpi eq, %nlen, %c0 : i64
    cf.cond_br %empty, ^ret(%ebadmsg : i64), ^first
  ^first:
    %ch0 = func.call @ld8(%name, %c0) : (!llvm.ptr, i64) -> i64
    %pseudo = arith.cmpi eq, %ch0, %c58 : i64
    cf.cond_br %pseudo, ^pseudo, ^regular
  ^pseudo:
    %reg = arith.andi %flags, %c16 : i64
    %late = arith.cmpi ne, %reg, %c0 : i64
    cf.cond_br %late, ^ret(%ebadmsg : i64), ^which
  ^which:
    %nm = llvm.mlir.addressof @n_method : !llvm.ptr
    %ns = llvm.mlir.addressof @n_scheme : !llvm.ptr
    %np = llvm.mlir.addressof @n_path : !llvm.ptr
    %na = llvm.mlir.addressof @n_authority : !llvm.ptr
    %ism = func.call @same(%name, %nlen, %nm, %c7) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %iss = func.call @same(%name, %nlen, %ns, %c7) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %isp = func.call @same(%name, %nlen, %np, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %isa = func.call @same(%name, %nlen, %na, %c10) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %b0 = arith.select %isa, %c8, %c0 : i64
    %b1 = arith.select %isp, %c4, %b0 : i64
    %b2 = arith.select %iss, %c2, %b1 : i64
    %bit = arith.select %ism, %c1, %b2 : i64
    %known = arith.cmpi ne, %bit, %c0 : i64
    %dupb = arith.andi %flags, %bit : i64
    %fresh = arith.cmpi eq, %dupb, %c0 : i64
    %okp = arith.andi %known, %fresh : i1
    cf.cond_br %okp, ^setp, ^ret(%ebadmsg : i64)
  ^setp:
    %nf = arith.ori %flags, %bit : i64
    layout.store %nf, %info, @h3_req_info::@pseudo : i64, !llvm.ptr
    cf.cond_br %ism, ^method, ^p2
  ^p2:
    cf.cond_br %isp, ^path, ^ret(%c0 : i64)
  ^method:
    %mc = func.call @http_method_code(%value, %vlen) : (!llvm.ptr, i64) -> i64
    layout.store %mc, %info, @h3_req_info::@method : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^path:
    %pempty = arith.cmpi eq, %vlen, %c0 : i64
    cf.cond_br %pempty, ^ret(%ebadmsg : i64), ^copy
  ^copy:
    // The decoded value lives only during this callback: keep the path
    // in the task's scratch arena (the caller's mark scopes it).
    %plen = func.call @http_path_len(%value, %vlen) : (!llvm.ptr, i64) -> i64
    %pcz = llvm.mlir.zero : !llvm.ptr
    %scr = llvm.call @sched_scratch() : () -> !llvm.ptr
    %noscr = llvm.icmp "eq" %scr, %pcz : !llvm.ptr
    %pc = scf.if %noscr -> (!llvm.ptr) {
      scf.yield %pcz : !llvm.ptr
    } else {
      %c1a = arith.constant 1 : i64
      %q = llvm.call @arena_alloc(%scr, %plen, %c1a) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      scf.yield %q : !llvm.ptr
    }
    %nopc = llvm.icmp "eq" %pc, %pcz : !llvm.ptr
    %enomem = arith.constant -12 : i64
    cf.cond_br %nopc, ^ret(%enomem : i64), ^keep
  ^keep:
    %pcx = llvm.call @memcpy(%pc, %value, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %pc, %info, @h3_req_info::@path : !llvm.ptr, !llvm.ptr
    layout.store %plen, %info, @h3_req_info::@path_len : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^regular:
    %rf = arith.ori %flags, %c16 : i64
    layout.store %rf, %info, @h3_req_info::@pseudo : i64, !llvm.ptr
    cf.br ^up(%c0 : i64)
  ^up(%i: i64):
    %uend = arith.cmpi uge, %i, %nlen : i64
    cf.cond_br %uend, ^conn, ^uc
  ^conn:
    // Connection-specific fields make the request malformed (RFC 9114
    // §4.2), TE included unless its value is exactly "trailers".
    %g1 = llvm.mlir.addressof @n_connection : !llvm.ptr
    %g2 = llvm.mlir.addressof @n_keep_alive : !llvm.ptr
    %g3 = llvm.mlir.addressof @n_proxy_conn : !llvm.ptr
    %g4 = llvm.mlir.addressof @n_transfer_enc : !llvm.ptr
    %g5 = llvm.mlir.addressof @n_upgrade : !llvm.ptr
    %g6 = llvm.mlir.addressof @n_te : !llvm.ptr
    %gv = llvm.mlir.addressof @v_trailers : !llvm.ptr
    %k17 = arith.constant 17 : i64
    %h1 = func.call @same(%name, %nlen, %g1, %c10) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %h2 = func.call @same(%name, %nlen, %g2, %c10) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %h3 = func.call @same(%name, %nlen, %g3, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %h4 = func.call @same(%name, %nlen, %g4, %k17) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %h5 = func.call @same(%name, %nlen, %g5, %c7) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %h6 = func.call @same(%name, %nlen, %g6, %c2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %tr = func.call @same(%value, %vlen, %gv, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %tt = arith.constant true
    %ntr = arith.xori %tr, %tt : i1
    %badte = arith.andi %h6, %ntr : i1
    %x1 = arith.ori %h1, %h2 : i1
    %x2 = arith.ori %h3, %h4 : i1
    %x3 = arith.ori %h5, %badte : i1
    %x12 = arith.ori %x1, %x2 : i1
    %cs = arith.ori %x12, %x3 : i1
    cf.cond_br %cs, ^ret(%ebadmsg : i64), ^ret(%c0 : i64)
  ^uc:
    %ch = func.call @ld8(%name, %i) : (!llvm.ptr, i64) -> i64
    %rel = arith.subi %ch, %c65 : i64
    %upper = arith.cmpi ult, %rel, %c26 : i64
    %i1 = arith.addi %i, %c1 : i64
    cf.cond_br %upper, ^ret(%ebadmsg : i64), ^up(%i1 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @h3_request_parse(%dec: !llvm.ptr, %sid: i64, %block: !llvm.ptr, %len: i64, %info: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %ebadmsg = arith.constant -74 : i64
    layout.store %c0, %info, @h3_req_info::@pseudo : i64, !llvm.ptr
    layout.store %c0, %info, @h3_req_info::@method : i64, !llvm.ptr
    %nopath = llvm.mlir.zero : !llvm.ptr
    layout.store %nopath, %info, @h3_req_info::@path : !llvm.ptr, !llvm.ptr
    layout.store %c0, %info, @h3_req_info::@path_len : i64, !llvm.ptr
    %fp = work.fn_addr @h3_field
    %r = func.call @qpack_dec_section(%dec, %sid, %block, %len, %fp, %info) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %flags = layout.load %info, @h3_req_info::@pseudo : !llvm.ptr -> i64
    %req = arith.andi %flags, %c7 : i64
    %complete = arith.cmpi eq, %req, %c7 : i64
    %failed = arith.cmpi ne, %r, %c0 : i64
    %v = arith.select %complete, %c0, %ebadmsg : i64
    %res = arith.select %failed, %r, %v : i64
    return %res : i64
  }

  //===-- responses (§4.1) ----------------------------------------------===//

  // Decimal v (>= 0) at out: digits written.
  func.func private @put_dec(%out: !llvm.ptr, %v: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    cf.br ^count(%v, %c1 : i64, i64)
  ^count(%t: i64, %nd: i64):
    %more = arith.cmpi uge, %t, %c10 : i64
    %t1 = arith.divui %t, %c10 : i64
    %nd1 = arith.addi %nd, %c1 : i64
    cf.cond_br %more, ^count(%t1, %nd1 : i64, i64), ^write(%nd, %v : i64, i64)
  ^write(%i: i64, %x: i64):
    %i1 = arith.subi %i, %c1 : i64
    %dg = arith.remui %x, %c10 : i64
    %ch = arith.addi %dg, %c48 : i64
    func.call @st8(%out, %i1, %ch) : (!llvm.ptr, i64, i64) -> ()
    %x1 = arith.divui %x, %c10 : i64
    %c0 = arith.constant 0 : i64
    %fin = arith.cmpi eq, %i1, %c0 : i64
    cf.cond_br %fin, ^ret, ^write(%i1, %x1 : i64, i64)
  ^ret:
    return %nd : i64
  }

  // Field record i of a {name, nlen, value, vlen} array (32 B each).
  func.func private @set_field(%f: !llvm.ptr, %i: i64, %n: !llvm.ptr, %nl: i64, %v: !llvm.ptr, %vl: i64) {
    %r = layout.addr %f, @qpack_fields::@f[%i] : !llvm.ptr
    layout.store %n, %r, @qpack_field::@name : !llvm.ptr, !llvm.ptr
    layout.store %nl, %r, @qpack_field::@nlen : i64, !llvm.ptr
    layout.store %v, %r, @qpack_field::@value : !llvm.ptr, !llvm.ptr
    layout.store %vl, %r, @qpack_field::@vlen : i64, !llvm.ptr
    return
  }

  func.func @h3_response_head(%enc: !llvm.ptr, %sid: i64, %out: !llvm.ptr, %status: i64, %ctype: i64, %clen: i64, %data: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %c24 = arith.constant 24 : i64
    %cap = arith.constant 256 : i64
    %fs = llvm.alloca %c1 x !llvm.array<256 x i8> : (i64) -> !llvm.ptr
    %sd = llvm.alloca %c1 x !llvm.array<24 x i8> : (i64) -> !llvm.ptr
    %ld = llvm.alloca %c1 x !llvm.array<24 x i8> : (i64) -> !llvm.ptr
    %fb = layout.size @qpack_fields
    %f = llvm.alloca %fb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sn = func.call @put_dec(%sd, %status) : (!llvm.ptr, i64) -> i64
    %ln = func.call @put_dec(%ld, %clen) : (!llvm.ptr, i64) -> i64
    %isoct = arith.cmpi eq, %ctype, %c1 : i64
    %ishtml = arith.cmpi eq, %ctype, %c0 : i64
    %poct = llvm.mlir.addressof @ct_octet : !llvm.ptr
    %phtml = llvm.mlir.addressof @ct_html : !llvm.ptr
    %pplain = llvm.mlir.addressof @ct_plain : !llvm.ptr
    %p0 = llvm.select %ishtml, %phtml, %pplain : i1, !llvm.ptr
    %ctp = llvm.select %isoct, %poct, %p0 : i1, !llvm.ptr
    %l0 = arith.select %ishtml, %c24, %c10 : i64
    %ctl = arith.select %isoct, %c24, %l0 : i64
    %nst = llvm.mlir.addressof @n_status : !llvm.ptr
    %nct = llvm.mlir.addressof @n_ctype : !llvm.ptr
    %ncl = llvm.mlir.addressof @n_clen : !llvm.ptr
    %nsv = llvm.mlir.addressof @n_server : !llvm.ptr
    %vsv = llvm.mlir.addressof @v_server : !llvm.ptr
    func.call @set_field(%f, %c0, %nst, %c7, %sd, %sn) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @set_field(%f, %c1, %nct, %c12, %ctp, %ctl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @set_field(%f, %c2, %ncl, %c14, %ld, %ln) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @set_field(%f, %c3, %nsv, %c6, %vsv, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %fl = func.call @qpack_enc_section(%enc, %sid, %f, %c4, %fs, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %fl, %c0 : i64
    cf.cond_br %bad, ^ret(%fl : i64), ^frame
  ^frame:
    %h = func.call @h3_frame_put(%out, %c1, %fl) : (!llvm.ptr, i64, i64) -> i64
    %ph = llvm.getelementptr %out[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x = llvm.call @memcpy(%ph, %fs, %fl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %end = arith.addi %h, %fl : i64
    %wd = arith.cmpi ne, %data, %c0 : i64
    %nz = arith.cmpi ugt, %clen, %c0 : i64
    %withdata = arith.andi %wd, %nz : i1
    cf.cond_br %withdata, ^dataframe, ^ret(%end : i64)
  ^dataframe:
    %pd = llvm.getelementptr %out[%end] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %dh = func.call @h3_frame_put(%pd, %c0, %clen) : (!llvm.ptr, i64, i64) -> i64
    %tot = arith.addi %end, %dh : i64
    cf.br ^ret(%tot : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // SETTINGS payload (§7.2.4): 0 | H3_FRAME_ERROR (truncated) |
  // H3_SETTINGS_ERROR (HTTP/2 identifiers 2-5, §7.2.4.1, a repeated
  // QPACK / field-section / H3_DATAGRAM setting, or H3_DATAGRAM other than
  // 0 or 1, RFC 9297 §2.1.1); @h3_settings: QPACK_MAX_TABLE_CAPACITY,
  // QPACK_BLOCKED_STREAMS, SETTINGS_H3_DATAGRAM (default 0).
  func.func @h3_settings_parse(%p: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %e_frame = arith.constant 262 : i64
    %e_settings = arith.constant 265 : i64
    %idp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %vp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    layout.store %c0, %out, @h3_settings::@qpack_cap : i64, !llvm.ptr
    layout.store %c0, %out, @h3_settings::@qpack_blocked : i64, !llvm.ptr
    layout.store %c0, %out, @h3_settings::@h3_datagram : i64, !llvm.ptr
    cf.br ^loop(%c0, %c0 : i64, i64)
  ^loop(%pos: i64, %seen: i64):
    %end = arith.cmpi sge, %pos, %len : i64
    cf.cond_br %end, ^ret(%c0 : i64), ^id
  ^id:
    %ip = llvm.getelementptr %p[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %left = arith.subi %len, %pos : i64
    %a = func.call @quic_varint_get(%ip, %left, %idp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %abad = arith.cmpi slt, %a, %c0 : i64
    cf.cond_br %abad, ^ret(%e_frame : i64), ^val
  ^val:
    %vpos = arith.addi %pos, %a : i64
    %vq = llvm.getelementptr %p[%vpos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %vleft = arith.subi %len, %vpos : i64
    %b = func.call @quic_varint_get(%vq, %vleft, %vp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %bbad = arith.cmpi slt, %b, %c0 : i64
    cf.cond_br %bbad, ^ret(%e_frame : i64), ^check
  ^check:
    %id = llvm.load %idp : !llvm.ptr -> i64
    %v = llvm.load %vp : !llvm.ptr -> i64
    %next = arith.addi %vpos, %b : i64
    %ge2 = arith.cmpi uge, %id, %c2 : i64
    %le5 = arith.cmpi ule, %id, %c5 : i64
    %h2 = arith.andi %ge2, %le5 : i1
    cf.cond_br %h2, ^ret(%e_settings : i64), ^known
  ^known:
    %is1 = arith.cmpi eq, %id, %c1 : i64
    %is6 = arith.cmpi eq, %id, %c6 : i64
    %is7 = arith.cmpi eq, %id, %c7 : i64
    %c51 = arith.constant 51 : i64
    %c4 = arith.constant 4 : i64
    %isdg = arith.cmpi eq, %id, %c51 : i64
    %b6 = arith.select %is6, %c2, %c0 : i64
    %b7 = arith.select %is7, %c3, %b6 : i64
    %bdg = arith.select %isdg, %c4, %b7 : i64
    %bit0 = arith.select %is1, %c1, %bdg : i64
    %bit = arith.shli %c1, %bit0 : i64
    %track = arith.cmpi ne, %bit0, %c0 : i64
    %dupb = arith.andi %seen, %bit : i64
    %dup0 = arith.cmpi ne, %dupb, %c0 : i64
    %dup1 = arith.andi %dup0, %track : i1
    %dgbig = arith.cmpi ugt, %v, %c1 : i64
    %dgbad = arith.andi %isdg, %dgbig : i1
    %dup = arith.ori %dup1, %dgbad : i1
    cf.cond_br %dup, ^ret(%e_settings : i64), ^store
  ^store:
    %seen1 = arith.ori %seen, %bit : i64
    scf.if %is1 {
      layout.store %v, %out, @h3_settings::@qpack_cap : i64, !llvm.ptr
    }
    scf.if %is7 {
      layout.store %v, %out, @h3_settings::@qpack_blocked : i64, !llvm.ptr
    }
    scf.if %isdg {
      layout.store %v, %out, @h3_settings::@h3_datagram : i64, !llvm.ptr
    }
    cf.br ^loop(%next, %seen1 : i64, i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Opens a local unidirectional stream and writes its first bytes: sid |
  // -1.
  func.func private @open_uni(%conn: !llvm.ptr, %data: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %sid = func.call @quic_stream_open(%conn, %c0) : (!llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %sid, %c0 : i64
    cf.cond_br %bad, ^ret(%cm1 : i64), ^send
  ^send:
    %r = func.call @quic_stream_send(%conn, %sid, %data, %len, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %all = arith.cmpi eq, %r, %len : i64
    cf.cond_br %all, ^ret(%sid : i64), ^ret(%cm1 : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // The three local unidirectional streams (§6.2): control with SETTINGS
  // (plus SETTINGS_H3_DATAGRAM = 1 when dgram != 0, RFC 9297 §2.1.1), QPACK
  // encoder (0x02) and decoder (0x03).  0 | -1; @h3_uni_sids.
  func.func @h3_open_uni_streams(%conn: !llvm.ptr, %sids: !llvm.ptr, %dgram: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c13 = arith.constant 13 : i64
    %c15 = arith.constant 15 : i64
    %cm1 = arith.constant -1 : i64
    %withdg = arith.cmpi ne, %dgram, %c0 : i64
    %pre0 = llvm.mlir.addressof @ctrl_preface : !llvm.ptr
    %pre1 = llvm.mlir.addressof @ctrl_preface_dg : !llvm.ptr
    %pre = llvm.select %withdg, %pre1, %pre0 : i1, !llvm.ptr
    %plen = arith.select %withdg, %c15, %c13 : i64
    %enc = llvm.mlir.addressof @qpack_enc_type : !llvm.ptr
    %dec = llvm.mlir.addressof @qpack_dec_type : !llvm.ptr
    %r0 = func.call @open_uni(%conn, %pre, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %r1 = func.call @open_uni(%conn, %enc, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %r2 = func.call @open_uni(%conn, %dec, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    layout.store %r0, %sids, @h3_uni_sids::@ctrl : i64, !llvm.ptr
    layout.store %r1, %sids, @h3_uni_sids::@enc : i64, !llvm.ptr
    layout.store %r2, %sids, @h3_uni_sids::@dec : i64, !llvm.ptr
    %a = arith.ori %r0, %r1 : i64
    %b = arith.ori %a, %r2 : i64
    %bad = arith.cmpi slt, %b, %c0 : i64
    %r = arith.select %bad, %cm1, %c0 : i64
    return %r : i64
  }

  // Sends the pending QPACK decoder- and encoder-stream bytes: 0 | send
  // error | -12.
  func.func @h3_qpack_flush(%conn: !llvm.ptr, %dec: !llvm.ptr, %enc: !llvm.ptr, %dsid: i64, %esid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %n = func.call @qpack_dec_out(%dec, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %nbad = arith.cmpi slt, %n, %c0 : i64
    cf.cond_br %nbad, ^ret(%n : i64), ^dsend
  ^dsend:
    %dp = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %dr = func.call @h3_send_pending(%conn, %dsid, %dec, %dp, %n) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %dbad = arith.cmpi slt, %dr, %c0 : i64
    cf.cond_br %dbad, ^ret(%dr : i64), ^enc
  ^enc:
    %m = func.call @qpack_enc_out(%enc, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %ep = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %er = func.call @h3_send_pending(%conn, %esid, %enc, %ep, %m) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%er : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Sends n pending bytes of a QPACK object on sid and consumes what the
  // stream accepted: 0 | send error.
  func.func private @h3_send_pending(%conn: !llvm.ptr, %sid: i64, %obj: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %none = arith.cmpi eq, %n, %c0 : i64
    cf.cond_br %none, ^ret(%c0 : i64), ^send
  ^send:
    %r = func.call @quic_stream_send(%conn, %sid, %p, %n, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %bad = arith.cmpi slt, %r, %c0 : i64
    cf.cond_br %bad, ^ret(%r : i64), ^consume
  ^consume:
    func.call @qpack_out_consume(%obj, %r) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  //===-- GOAWAY (§5.2, §7.2.6) -----------------------------------------===//
  // Frame encoding and parsing, O(1).

  // GOAWAY with id on our control stream ctrl_sid: 0 | -1 (not all of the
  // frame was accepted).
  func.func @h3_goaway_send(%conn: !llvm.ptr, %ctrl_sid: i64, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %cm1 = arith.constant -1 : i64
    %buf = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
    %vl = func.call @quic_varint_len(%id) : (i64) -> i64
    %h = func.call @h3_frame_put(%buf, %c7, %vl) : (!llvm.ptr, i64, i64) -> i64
    %p = llvm.getelementptr %buf[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = func.call @quic_varint_put(%p, %id) : (!llvm.ptr, i64) -> i64
    %n = arith.addi %h, %v : i64
    %r = func.call @quic_stream_send(%conn, %ctrl_sid, %buf, %n, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %all = arith.cmpi eq, %r, %n : i64
    %res = arith.select %all, %c0, %cm1 : i64
    return %res : i64
  }

  // A GOAWAY payload: its id (exactly one varint) | -1.
  func.func @h3_goaway_parse(%p: !llvm.ptr, %len: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %v = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %n = func.call @quic_varint_get(%p, %len, %v) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %exact = arith.cmpi eq, %n, %len : i64
    %x = llvm.load %v : !llvm.ptr -> i64
    %r = arith.select %exact, %x, %cm1 : i64
    return %r : i64
  }

  //===-- stream and connection state -----------------------------------===//

  func.func private @conn_err(%h: !llvm.ptr, %code: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    layout.store %c1, %h, @h3_conn::@closing : i64, !llvm.ptr
    %conn = layout.load %h, @h3_conn::@conn : !llvm.ptr -> !llvm.ptr
    func.call @quic_conn_close(%conn, %code, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @count(%c2) : (i64) -> ()
    return
  }

  // Sends pending QPACK instructions: 0 | 1 when the connection was closed
  // (our QPACK stream refused: H3_CLOSED_CRITICAL_STREAM; out of memory:
  // H3_INTERNAL_ERROR).
  func.func private @flush(%h: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %e_internal = arith.constant 258 : i64
    %e_critical = arith.constant 260 : i64
    %conn = layout.load %h, @h3_conn::@conn : !llvm.ptr -> !llvm.ptr
    %dec = layout.load %h, @h3_conn::@dec : !llvm.ptr -> !llvm.ptr
    %enc = layout.load %h, @h3_conn::@enc : !llvm.ptr -> !llvm.ptr
    %esid = layout.load %h, @h3_conn::@enc_sid : !llvm.ptr -> i64
    %dsid = layout.load %h, @h3_conn::@dec_sid : !llvm.ptr -> i64
    %r = func.call @h3_qpack_flush(%conn, %dec, %enc, %dsid, %esid) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %bad = arith.cmpi slt, %r, %c0 : i64
    cf.cond_br %bad, ^close, ^ret(%c0 : i64)
  ^close:
    %nomem = arith.cmpi eq, %r, %enomem : i64
    %code = arith.select %nomem, %e_internal, %e_critical : i64
    func.call @conn_err(%h, %code) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c1 : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // The request stream is abandoned before its field section was
  // acknowledged: Stream Cancellation (RFC 9204 §4.4.2).
  func.func private @cancel(%h: !llvm.ptr, %s: !llvm.ptr) {
    %dec = layout.load %h, @h3_conn::@dec : !llvm.ptr -> !llvm.ptr
    %sid = layout.load %s, @h3_stream::@id : !llvm.ptr -> i64
    %r = func.call @qpack_dec_cancel(%dec, %sid) : (!llvm.ptr, i64) -> i64
    %f = func.call @flush(%h) : (!llvm.ptr) -> i64
    return
  }

  // Adds the connection's QPACK counters since the last call to h3_stat
  // 4..9 (snapshot in qpack_seen: decoder 0..2, encoder 0, 1, 4).
  func.func private @sync(%h: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %dec = layout.load %h, @h3_conn::@dec : !llvm.ptr -> !llvm.ptr
    %enc = layout.load %h, @h3_conn::@enc : !llvm.ptr -> !llvm.ptr
    scf.for %i = %c0 to %c6 step %c1 : i64 {
      %isdec = arith.cmpi ult, %i, %c3 : i64
      %ek0 = arith.subi %i, %c3 : i64
      %is5 = arith.cmpi eq, %i, %c3 : i64
      %last = arith.cmpi eq, %ek0, %c2 : i64
      %ek = arith.select %last, %c4, %ek0 : i64
      %v = scf.if %isdec -> (i64) {
        %dv = func.call @qpack_dec_stat(%dec, %i) : (!llvm.ptr, i64) -> i64
        scf.yield %dv : i64
      } else {
        %ev = func.call @qpack_enc_stat(%enc, %ek) : (!llvm.ptr, i64) -> i64
        scf.yield %ev : i64
      }
      %old = layout.load %h, @h3_conn::@qpack_seen[%i] : !llvm.ptr -> i64
      %d = arith.subi %v, %old : i64
      layout.store %v, %h, @h3_conn::@qpack_seen[%i] : i64, !llvm.ptr
      %k = arith.addi %i, %c4 : i64
      func.call @stat_add(%k, %d) : (i64, i64) -> ()
    }
    return
  }

  // Releases the stream's HEADERS buffer, the bytes held behind a blocked
  // section, request content (and the path copied behind it), and the
  // response's owned body.
  func.func private @release(%s: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %c0r = arith.constant 0 : i64
    %hb = layout.load %s, @h3_stream::@buf : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%hb) : (!llvm.ptr) -> ()
    layout.store %null, %s, @h3_stream::@buf : !llvm.ptr, !llvm.ptr
    %held = layout.load %s, @h3_stream::@held : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%held) : (!llvm.ptr) -> ()
    layout.store %null, %s, @h3_stream::@held : !llvm.ptr, !llvm.ptr
    layout.store %c0r, %s, @h3_stream::@held_len : i64, !llvm.ptr
    %info = layout.addr %s, @h3_stream::@info : !llvm.ptr
    layout.store %null, %info, @h3_req_info::@path : !llvm.ptr, !llvm.ptr
    %req = layout.addr %s, @h3_stream::@req : !llvm.ptr
    layout.store %null, %req, @http_req::@path : !llvm.ptr, !llvm.ptr
    %content = layout.load %req, @http_req::@body : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%content) : (!llvm.ptr) -> ()
    layout.store %null, %req, @http_req::@body : !llvm.ptr, !llvm.ptr
    %resp = layout.addr %s, @h3_stream::@resp : !llvm.ptr
    func.call @http_resp_release(%resp) : (!llvm.ptr) -> ()
    return
  }

  // Stream error (§8): abort both directions with code; the rest of the
  // stream is discarded.
  func.func private @stream_err(%h: !llvm.ptr, %s: !llvm.ptr, %code: i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %conn = layout.load %h, @h3_conn::@conn : !llvm.ptr -> !llvm.ptr
    %sid = layout.load %s, @h3_stream::@id : !llvm.ptr -> i64
    func.call @quic_stream_stop_sending(%conn, %sid, %code) : (!llvm.ptr, i64, i64) -> ()
    func.call @quic_stream_reset(%conn, %sid, %code) : (!llvm.ptr, i64, i64) -> ()
    %kind = layout.load %s, @h3_stream::@kind : !llvm.ptr -> i64
    %isreq = arith.cmpi eq, %kind, %c0 : i64
    scf.if %isreq {
      func.call @cancel(%h, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    func.call @release(%s) : (!llvm.ptr) -> ()
    layout.store %c4, %s, @h3_stream::@kind : i64, !llvm.ptr
    layout.store %c2, %s, @h3_stream::@phase : i64, !llvm.ptr
    func.call @count(%c2) : (i64) -> ()
    return
  }

  // The connection's streams: a tiny map from stream id to h3_stream
  // (lib/container/tinymap.mlir).
  func.func private @find(%h: !llvm.ptr, %sid: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %sm = layout.addr %h, @h3_conn::@streams : !llvm.ptr
    %sv = llvm.call @tm_get(%sm, %sid, %c0) : (!llvm.ptr, i64, i64) -> i64
    %r = llvm.inttoptr %sv : i64 to !llvm.ptr
    return %r : !llvm.ptr
  }

  func.func private @new_stream(%h: !llvm.ptr, %sid: i64, %kind: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %size = layout.size @h3_stream
    %s = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %s, %null : !llvm.ptr
    cf.cond_br %none, ^ret(%null : !llvm.ptr), ^init
  ^init:
    layout.store %sid, %s, @h3_stream::@id : i64, !llvm.ptr
    layout.store %kind, %s, @h3_stream::@kind : i64, !llvm.ptr
    %sm = layout.addr %h, @h3_conn::@streams : !llvm.ptr
    %si = llvm.ptrtoint %s : !llvm.ptr to i64
    %put = llvm.call @tm_put(%sm, %sid, %si) : (!llvm.ptr, i64, i64) -> i64
    %added = arith.cmpi eq, %put, %c0 : i64
    cf.cond_br %added, ^ret(%s : !llvm.ptr), ^nomem
  ^nomem:
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    cf.br ^ret(%null : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func private @free_stream(%h: !llvm.ptr, %s: !llvm.ptr) {
    %sm = layout.addr %h, @h3_conn::@streams : !llvm.ptr
    %sid = layout.load %s, @h3_stream::@id : !llvm.ptr -> i64
    %gone = llvm.call @tm_del(%sm, %sid) : (!llvm.ptr, i64) -> i64
    func.call @release(%s) : (!llvm.ptr) -> ()
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    return
  }

  //===-- response transmission -----------------------------------------===//

  // Sends as much of the response as the stream accepts; finishes the
  // response (and frees the stream once its receive side ended).  The
  // body is produced straight into the stream's send buffer
  // (quic_stream_send_span / _commit): one copy from the response source
  // instead of source -> bounce buffer -> stream.
  func.func private @pump(%h: !llvm.ptr, %s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %cancelled = arith.constant 268 : i64
    %conn = layout.load %h, @h3_conn::@conn : !llvm.ptr -> !llvm.ptr
    %sid = layout.load %s, @h3_stream::@id : !llvm.ptr -> i64
    %pend = layout.addr %s, @h3_stream::@head : !llvm.ptr
    %spp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %blen = layout.load %s, @h3_stream::@body_len : !llvm.ptr -> i64
    %plen = layout.load %s, @h3_stream::@head_len : !llvm.ptr -> i64
    cf.br ^loop
  ^loop:
    %ps = layout.load %s, @h3_stream::@head_sent : !llvm.ptr -> i64
    %hleft = arith.subi %plen, %ps : i64
    %inhdr = arith.cmpi ugt, %hleft, %c0 : i64
    cf.cond_br %inhdr, ^head, ^body
  ^head:
    %nobody = arith.cmpi eq, %blen, %c0 : i64
    %hfin = arith.extui %nobody : i1 to i64
    %hp = llvm.getelementptr %pend[%ps] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %hr = func.call @quic_stream_send(%conn, %sid, %hp, %hleft, %hfin) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %herr = arith.cmpi slt, %hr, %c0 : i64
    cf.cond_br %herr, ^abort, ^hsent
  ^hsent:
    %ps1 = arith.addi %ps, %hr : i64
    layout.store %ps1, %s, @h3_stream::@head_sent : i64, !llvm.ptr
    %hpart = arith.cmpi ult, %hr, %hleft : i64
    cf.cond_br %hpart, ^ret, ^hnext
  ^hnext:
    cf.cond_br %nobody, ^finish, ^loop
  ^body:
    %bs = layout.load %s, @h3_stream::@body_sent : !llvm.ptr -> i64
    %bleft = arith.subi %blen, %bs : i64
    %bdone = arith.cmpi eq, %bleft, %c0 : i64
    cf.cond_br %bdone, ^finish, ^chunk
  ^chunk:
    %span = func.call @quic_stream_send_span(%conn, %sid, %spp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %serr = arith.cmpi slt, %span, %c0 : i64
    cf.cond_br %serr, ^abort, ^room
  ^room:
    // A full buffer: on_writable resumes the response.
    %full = arith.cmpi eq, %span, %c0 : i64
    cf.cond_br %full, ^ret, ^fill
  ^fill:
    %n = func.call @minu(%bleft, %span) : (i64, i64) -> i64
    %dst = llvm.load %spp : !llvm.ptr -> !llvm.ptr
    %resp = layout.addr %s, @h3_stream::@resp : !llvm.ptr
    func.call @http_resp_body(%resp, %bs, %dst, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %last = arith.cmpi eq, %n, %bleft : i64
    %bfin = arith.extui %last : i1 to i64
    %br = func.call @quic_stream_send_commit(%conn, %sid, %n, %bfin) : (!llvm.ptr, i64, i64, i64) -> i64
    %berr = arith.cmpi slt, %br, %c0 : i64
    cf.cond_br %berr, ^abort, ^bsent
  ^bsent:
    %bs1 = arith.addi %bs, %n : i64
    layout.store %bs1, %s, @h3_stream::@body_sent : i64, !llvm.ptr
    cf.cond_br %last, ^finish, ^loop
  ^finish:
    func.call @count(%c1) : (i64) -> ()
    %total = arith.addi %plen, %blen : i64
    func.call @stat_add(%c3, %total) : (i64, i64) -> ()
    cf.br ^close
  ^abort:
    func.call @count(%c2) : (i64) -> ()
    %rxd0 = layout.load %s, @h3_stream::@rx_ended : !llvm.ptr -> i64
    %open = arith.cmpi eq, %rxd0, %c0 : i64
    scf.if %open {
      func.call @quic_stream_stop_sending(%conn, %sid, %cancelled) : (!llvm.ptr, i64, i64) -> ()
    }
    cf.br ^close
  ^close:
    layout.store %c2, %s, @h3_stream::@phase : i64, !llvm.ptr
    func.call @release(%s) : (!llvm.ptr) -> ()
    %rxd = layout.load %s, @h3_stream::@rx_ended : !llvm.ptr -> i64
    %ended = arith.cmpi ne, %rxd, %c0 : i64
    cf.cond_br %ended, ^free, ^ret
  ^free:
    func.call @free_stream(%h, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    cf.br ^ret
  ^ret:
    return
  }

  // Starts the response in the stream's @http_resp: head into the
  // stream's buffer, then pump.
  func.func private @respond(%h: !llvm.ptr, %s: !llvm.ptr, %head_only: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %e_internal = arith.constant 258 : i64
    %pend = layout.addr %s, @h3_stream::@head : !llvm.ptr
    %resp = layout.addr %s, @h3_stream::@resp : !llvm.ptr
    %status = layout.load %resp, @http_resp::@status : !llvm.ptr -> i64
    %ctype = layout.load %resp, @http_resp::@ctype : !llvm.ptr -> i64
    %blen = layout.load %resp, @http_resp::@length : !llvm.ptr -> i64
    %send = arith.select %head_only, %c0, %blen : i64
    layout.store %send, %s, @h3_stream::@body_len : i64, !llvm.ptr
    layout.store %c0, %s, @h3_stream::@body_sent : i64, !llvm.ptr
    %data = arith.select %head_only, %c0, %c1 : i64
    %enc = layout.load %h, @h3_conn::@enc : !llvm.ptr -> !llvm.ptr
    %sid = layout.load %s, @h3_stream::@id : !llvm.ptr -> i64
    %pl = func.call @h3_response_head(%enc, %sid, %pend, %status, %ctype, %blen, %data) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %bad = arith.cmpi slt, %pl, %c0 : i64
    cf.cond_br %bad, ^fail, ^go
  ^fail:
    func.call @stream_err(%h, %s, %e_internal) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  ^go:
    layout.store %pl, %s, @h3_stream::@head_len : i64, !llvm.ptr
    layout.store %c0, %s, @h3_stream::@head_sent : i64, !llvm.ptr
    // Encoder-stream inserts go out before the section referencing them.
    %f = func.call @flush(%h) : (!llvm.ptr) -> i64
    %closed = arith.cmpi ne, %f, %c0 : i64
    cf.cond_br %closed, ^done, ^pump
  ^pump:
    func.call @pump(%h, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    cf.br ^done
  ^done:
    return
  }

  // Dispatches the stream's request through the route table
  // (net/httproute.mlir) and starts the response.
  func.func private @serve(%h: !llvm.ptr, %s: !llvm.ptr, %head_only: i1) {
    %info = layout.addr %s, @h3_stream::@info : !llvm.ptr
    %req = layout.addr %s, @h3_stream::@req : !llvm.ptr
    %resp = layout.addr %s, @h3_stream::@resp : !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %proto = layout.constant @HTTP_PROTO_3
    %method = layout.load %info, @h3_req_info::@method : !llvm.ptr -> i64
    %path = layout.load %info, @h3_req_info::@path : !llvm.ptr -> !llvm.ptr
    %plen = layout.load %info, @h3_req_info::@path_len : !llvm.ptr -> i64
    layout.store %proto, %req, @http_req::@proto : i64, !llvm.ptr
    layout.store %method, %req, @http_req::@method : i64, !llvm.ptr
    layout.store %path, %req, @http_req::@path : !llvm.ptr, !llvm.ptr
    layout.store %plen, %req, @http_req::@path_len : i64, !llvm.ptr
    layout.store %null, %req, @http_req::@msg : !llvm.ptr, !llvm.ptr
    layout.store %null, %req, @http_req::@head : !llvm.ptr, !llvm.ptr
    func.call @http_dispatch(%req, %resp) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @respond(%h, %s, %head_only) : (!llvm.ptr, !llvm.ptr, i1) -> ()
    return
  }

  // The request's HEADERS frame is complete: decode, route, respond.
  // 0 | 1 when the connection was closed | 2 the section is blocked (the
  // stream is not read until the encoder stream unblocks it).
  func.func private @request(%h: !llvm.ptr, %s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c200 = arith.constant 200 : i64
    %c404 = arith.constant 404 : i64
    %c405 = arith.constant 405 : i64
    %pagecap = arith.constant 8192 : i64
    %l404 = arith.constant 10 : i64
    %l405 = arith.constant 19 : i64
    %eproto = arith.constant -71 : i64
    %ebadmsg = arith.constant -74 : i64
    %e_internal = arith.constant 258 : i64
    %e_message = arith.constant 270 : i64
    %e_qpack = arith.constant 512 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %hb = layout.load %s, @h3_stream::@buf : !llvm.ptr -> !llvm.ptr
    %fill = layout.load %s, @h3_stream::@buf_len : !llvm.ptr -> i64
    %info = layout.addr %s, @h3_stream::@info : !llvm.ptr
    %dec = layout.load %h, @h3_conn::@dec : !llvm.ptr -> !llvm.ptr
    %sid = layout.load %s, @h3_stream::@id : !llvm.ptr -> i64
    // Header decode scope in the task's scratch arena (h3_field copies the
    // path into it); a null arena makes h3_field fail with -ENOMEM.
    %scr = llvm.call @sched_scratch() : () -> !llvm.ptr
    %hasscr = llvm.icmp "ne" %scr, %null : !llvm.ptr
    %mark = scf.if %hasscr -> (i64) {
      %m = llvm.call @arena_mark(%scr) : (!llvm.ptr) -> i64
      scf.yield %m : i64
    } else {
      scf.yield %c0 : i64
    }
    %r = func.call @h3_request_parse(%dec, %sid, %hb, %fill, %info) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %blocked = arith.cmpi eq, %r, %c1 : i64
    cf.cond_br %blocked, ^block, ^parsed
  ^block:
    // RFC 9204 §2.2.1: keep the section until the encoder stream catches
    // up (h3 phase 3); the rest of the stream stays unread.
    layout.store %c3, %s, @h3_stream::@phase : i64, !llvm.ptr
    cf.br ^ret(%c2 : i64)
  ^parsed:
    llvm.call @free(%hb) : (!llvm.ptr) -> ()
    layout.store %null, %s, @h3_stream::@buf : !llvm.ptr, !llvm.ptr
    layout.store %c1, %s, @h3_stream::@phase : i64, !llvm.ptr
    %isq = arith.cmpi eq, %r, %eproto : i64
    cf.cond_br %isq, ^qpack, ^ack
  ^qpack:
    func.call @conn_err(%h, %e_qpack) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c1 : i64)
  ^ack:
    // Section Acknowledgment (or nothing for a static-only section).
    %fl = func.call @flush(%h) : (!llvm.ptr) -> i64
    %fclosed = arith.cmpi ne, %fl, %c0 : i64
    cf.cond_br %fclosed, ^ret(%c1 : i64), ^e2
  ^e2:
    %ismsg = arith.cmpi eq, %r, %ebadmsg : i64
    cf.cond_br %ismsg, ^serr(%e_message : i64), ^e3
  ^e3:
    %other = arith.cmpi ne, %r, %c0 : i64
    cf.cond_br %other, ^serr(%e_internal : i64), ^route
  ^serr(%code: i64):
    func.call @stream_err(%h, %s, %code) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^route:
    %method = layout.load %info, @h3_req_info::@method : !llvm.ptr -> i64
    %isget = arith.cmpi eq, %method, %c1 : i64
    %head = arith.cmpi eq, %method, %c2 : i64
    %safe = arith.ori %isget, %head : i1
    %t425 = arith.constant true
    %unsafe = arith.xori %safe, %t425 : i1
    %resp = layout.addr %s, @h3_stream::@resp : !llvm.ptr
    // A request that arrived in 0-RTT may be a replay: only the safe
    // methods are served from it (RFC 9114 §4.1 / RFC 8470 §5.2).
    %qc = layout.load %h, @h3_conn::@conn : !llvm.ptr -> !llvm.ptr
    %early = func.call @quic_stream_early(%qc, %sid) : (!llvm.ptr, i64) -> i1
    %tooearly = arith.andi %early, %unsafe : i1
    cf.cond_br %tooearly, ^r425, ^m2
  ^r425:
    %c425 = arith.constant 425 : i64
    %c10s = arith.constant 10 : i64
    func.call @count(%c10s) : (i64) -> ()
    func.call @http_resp_init(%resp) : (!llvm.ptr) -> ()
    func.call @http_resp_status(%resp, %c425) : (!llvm.ptr, i64) -> ()
    %false425 = arith.constant false
    func.call @respond(%h, %s, %false425) : (!llvm.ptr, !llvm.ptr, i1) -> ()
    cf.br ^ret(%c0 : i64)
  ^m2:
    cf.cond_br %unsafe, ^collect, ^dispatch
  ^collect:
    // Methods with content: it is collected (phase 4, at most
    // HTTP_BODY_MAX bytes) and the request dispatched when the stream
    // ends (end_of_stream).
    // The path outlives this scope: it is copied behind the content.
    %ecap = layout.constant @HTTP_BODY_MAX
    %cpath = layout.load %info, @h3_req_info::@path : !llvm.ptr -> !llvm.ptr
    %cplen = layout.load %info, @h3_req_info::@path_len : !llvm.ptr -> i64
    %ebsz = arith.addi %ecap, %cplen : i64
    %eb = llvm.call @alloc(%ebsz) : (i64) -> !llvm.ptr
    %ebnull = llvm.icmp "eq" %eb, %null : !llvm.ptr
    cf.cond_br %ebnull, ^serr(%e_internal : i64), ^ecollect
  ^ecollect:
    %kpath = llvm.getelementptr %eb[%ecap] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %kcp = llvm.call @memcpy(%kpath, %cpath, %cplen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %kpath, %info, @h3_req_info::@path : !llvm.ptr, !llvm.ptr
    %creq = layout.addr %s, @h3_stream::@req : !llvm.ptr
    layout.store %eb, %creq, @http_req::@body : !llvm.ptr, !llvm.ptr
    layout.store %c0, %creq, @http_req::@body_len : i64, !llvm.ptr
    layout.store %c0, %s, @h3_stream::@content_over : i64, !llvm.ptr
    %c4m = arith.constant 4 : i64
    layout.store %c4m, %s, @h3_stream::@phase : i64, !llvm.ptr
    %kept = arith.constant true
    cf.br ^scope(%c0, %kept : i64, i1)
  ^dispatch:
    func.call @serve(%h, %s, %head) : (!llvm.ptr, !llvm.ptr, i1) -> ()
    cf.br ^ret(%c0 : i64)
  ^ret(%res0: i64):
    %dropped = arith.constant false
    cf.br ^scope(%res0, %dropped : i64, i1)
  ^scope(%res: i64, %keep: i1):
    // End of the decode scope: a path left in the arena is forgotten.
    scf.if %keep {
    } else {
      layout.store %null, %info, @h3_req_info::@path : !llvm.ptr, !llvm.ptr
      %sreq = layout.addr %s, @h3_stream::@req : !llvm.ptr
      layout.store %null, %sreq, @http_req::@path : !llvm.ptr, !llvm.ptr
    }
    scf.if %hasscr {
      llvm.call @arena_release(%scr, %mark) : (!llvm.ptr, i64) -> ()
    }
    return %res : i64
  }

  //===-- stream input --------------------------------------------------===//

  // HTTP/2 frame types reserved in HTTP/3 (§7.2.8) and push frames a client
  // must not send on a request stream.
  func.func private @h2_type(%t: i64) -> i1 {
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

  // A frame header was read: 0 | 1 when the connection was closed.
  func.func private @frame_start(%h: !llvm.ptr, %s: !llvm.ptr, %t: i64, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %hcap = arith.constant 16448 : i64
    %e_internal = arith.constant 258 : i64
    %e_unexpected = arith.constant 261 : i64
    %e_missing = arith.constant 266 : i64
    %e_rejected = arith.constant 267 : i64
    layout.store %t, %s, @h3_stream::@ftype : i64, !llvm.ptr
    layout.store %len, %s, @h3_stream::@fleft : i64, !llvm.ptr
    %kind = layout.load %s, @h3_stream::@kind : !llvm.ptr -> i64
    %h2 = func.call @h2_type(%t) : (i64) -> i1
    %isdata = arith.cmpi eq, %t, %c0 : i64
    %isheaders = arith.cmpi eq, %t, %c1 : i64
    %issettings = arith.cmpi eq, %t, %c4 : i64
    %ispush = arith.cmpi eq, %t, %c5 : i64
    %ctrl = arith.cmpi eq, %kind, %c2 : i64
    cf.cond_br %ctrl, ^control, ^req
  ^control:
    %seen = layout.load %s, @h3_stream::@settings_seen : !llvm.ptr -> i64
    %first = arith.cmpi eq, %seen, %c0 : i64
    cf.cond_br %first, ^cfirst, ^cnext
  ^cfirst:
    cf.cond_br %issettings, ^csettings, ^close(%e_missing : i64)
  ^csettings:
    layout.store %c1, %s, @h3_stream::@settings_seen : i64, !llvm.ptr
    %scap = arith.constant 4096 : i64
    %e_load = arith.constant 263 : i64
    %sbig = arith.cmpi ugt, %len, %scap : i64
    cf.cond_br %sbig, ^close(%e_load : i64), ^halloc
  ^cnext:
    %x0 = arith.ori %issettings, %isdata : i1
    %x1 = arith.ori %x0, %isheaders : i1
    %x2 = arith.ori %x1, %ispush : i1
    %cbad = arith.ori %x2, %h2 : i1
    cf.cond_br %cbad, ^close(%e_unexpected : i64), ^cgoaway
  ^cgoaway:
    // GOAWAY (§7.2.6): one varint, collected for frame_end.
    %iscgo = arith.cmpi eq, %t, %c7 : i64
    cf.cond_br %iscgo, ^gsize, ^ret(%c0 : i64)
  ^gsize:
    %c8g = arith.constant 8 : i64
    %e_frame = arith.constant 262 : i64
    %gbig = arith.cmpi ugt, %len, %c8g : i64
    cf.cond_br %gbig, ^close(%e_frame : i64), ^halloc
  ^req:
    %iscancel = arith.cmpi eq, %t, %c3 : i64
    %isgoaway = arith.cmpi eq, %t, %c7 : i64
    %ismaxpush = arith.cmpi eq, %t, %c13 : i64
    %phase = layout.load %s, @h3_stream::@phase : !llvm.ptr -> i64
    %early = arith.cmpi eq, %phase, %c0 : i64
    %earlydata = arith.andi %isdata, %early : i1
    %y0 = arith.ori %iscancel, %issettings : i1
    %y1 = arith.ori %y0, %ispush : i1
    %y2 = arith.ori %y1, %isgoaway : i1
    %y3 = arith.ori %y2, %ismaxpush : i1
    %y4 = arith.ori %y3, %h2 : i1
    %rbad = arith.ori %y4, %earlydata : i1
    cf.cond_br %rbad, ^close(%e_unexpected : i64), ^rheaders
  ^rheaders:
    %collect = arith.andi %isheaders, %early : i1
    cf.cond_br %collect, ^hsize, ^ret(%c0 : i64)
  ^hsize:
    %big = arith.cmpi ugt, %len, %hcap : i64
    cf.cond_br %big, ^serr(%e_rejected : i64), ^halloc
  ^halloc:
    %sz = arith.maxui %len, %c1 : i64
    %hb = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
    %hnull_z = llvm.mlir.zero : !llvm.ptr
    %hnull = llvm.icmp "eq" %hb, %hnull_z : !llvm.ptr
    cf.cond_br %hnull, ^nomem, ^hset
  ^nomem:
    cf.cond_br %ctrl, ^close(%e_internal : i64), ^serr(%e_internal : i64)
  ^hset:
    layout.store %hb, %s, @h3_stream::@buf : !llvm.ptr, !llvm.ptr
    layout.store %c0, %s, @h3_stream::@buf_len : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^serr(%scode: i64):
    func.call @stream_err(%h, %s, %scode) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^close(%code: i64):
    func.call @conn_err(%h, %code) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c1 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // A frame's payload is complete: 0 | 1 when the connection was closed |
  // 2 the request section blocked (request).
  func.func private @frame_end(%h: !llvm.ptr, %s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %kind = layout.load %s, @h3_stream::@kind : !llvm.ptr -> i64
    %hb = layout.load %s, @h3_stream::@buf : !llvm.ptr -> !llvm.ptr
    %isreq = arith.cmpi eq, %kind, %c0 : i64
    %isctl = arith.cmpi eq, %kind, %c2 : i64
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %hb, %none_z : !llvm.ptr
    cf.cond_br %none, ^ret(%c0 : i64), ^which
  ^which:
    cf.cond_br %isreq, ^req, ^w2
  ^w2:
    cf.cond_br %isctl, ^ctl, ^ret(%c0 : i64)
  ^req:
    %rr = func.call @request(%h, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%rr : i64)
  ^ctl:
    %ft = layout.load %s, @h3_stream::@ftype : !llvm.ptr -> i64
    %c7 = arith.constant 7 : i64
    %isgo = arith.cmpi eq, %ft, %c7 : i64
    cf.cond_br %isgo, ^goaway, ^settings
  ^goaway:
    %rg = func.call @peer_goaway(%h, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%rg : i64)
  ^settings:
    %rs = func.call @settings(%h, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%rs : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // The client's GOAWAY (§5.2, §7.2.6) carries a push ID: exactly one
  // varint (else H3_FRAME_ERROR), never larger than an earlier one (else
  // H3_ID_ERROR).  We push nothing, so it only has to be valid.  0 | 1 when
  // the connection was closed.
  func.func private @peer_goaway(%h: !llvm.ptr, %s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %e_frame = arith.constant 262 : i64
    %e_id = arith.constant 264 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %hb = layout.load %s, @h3_stream::@buf : !llvm.ptr -> !llvm.ptr
    %fill = layout.load %s, @h3_stream::@buf_len : !llvm.ptr -> i64
    %id = func.call @h3_goaway_parse(%hb, %fill) : (!llvm.ptr, i64) -> i64
    llvm.call @free(%hb) : (!llvm.ptr) -> ()
    layout.store %null, %s, @h3_stream::@buf : !llvm.ptr, !llvm.ptr
    %bad = arith.cmpi slt, %id, %c0 : i64
    cf.cond_br %bad, ^close(%e_frame : i64), ^order
  ^order:
    %prev = layout.load %h, @h3_conn::@peer_goaway : !llvm.ptr -> i64
    %seen = arith.cmpi ne, %prev, %c0 : i64
    %id1 = arith.addi %id, %c1 : i64
    %up = arith.cmpi sgt, %id1, %prev : i64
    %wrong = arith.andi %seen, %up : i1
    cf.cond_br %wrong, ^close(%e_id : i64), ^keep
  ^keep:
    layout.store %id1, %h, @h3_conn::@peer_goaway : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^close(%code: i64):
    func.call @conn_err(%h, %code) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c1 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // The peer's SETTINGS payload is complete: our encoder may now use the
  // dynamic table it allows.  0 | 1 when the connection was closed.
  func.func private @settings(%h: !llvm.ptr, %s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %e_internal = arith.constant 258 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %osz = layout.size @h3_settings
    %out = llvm.alloca %osz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %hb = layout.load %s, @h3_stream::@buf : !llvm.ptr -> !llvm.ptr
    %fill = layout.load %s, @h3_stream::@buf_len : !llvm.ptr -> i64
    %code = func.call @h3_settings_parse(%hb, %fill, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @free(%hb) : (!llvm.ptr) -> ()
    layout.store %null, %s, @h3_stream::@buf : !llvm.ptr, !llvm.ptr
    %bad = arith.cmpi ne, %code, %c0 : i64
    cf.cond_br %bad, ^close(%code : i64), ^apply
  ^apply:
    %enc = layout.load %h, @h3_conn::@enc : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %out, @h3_settings::@qpack_cap : !llvm.ptr -> i64
    %blk = layout.load %out, @h3_settings::@qpack_blocked : !llvm.ptr -> i64
    %r = func.call @qpack_enc_settings(%enc, %cap, %blk) : (!llvm.ptr, i64, i64) -> i64
    %rbad = arith.cmpi ne, %r, %c0 : i64
    cf.cond_br %rbad, ^close(%e_internal : i64), ^flush
  ^flush:
    %f = func.call @flush(%h) : (!llvm.ptr) -> i64
    cf.br ^ret(%f : i64)
  ^close(%cc: i64):
    func.call @conn_err(%h, %cc) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c1 : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // Bytes of the peer's QPACK encoder (kind 3) or decoder (kind 5) stream,
  // or of an ignored stream (kind 4): 0 | 1 when the connection was closed.
  func.func private @qpack_in(%h: !llvm.ptr, %kind: i64, %data: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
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
    %dobj = layout.load %h, @h3_conn::@dec : !llvm.ptr -> !llvm.ptr
    %r = func.call @qpack_dec_encoder_input(%dobj, %data, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %rbad = arith.cmpi slt, %r, %c0 : i64
    %rproto = arith.cmpi eq, %r, %eproto : i64
    %rcode = arith.select %rproto, %e_encstream, %e_internal : i64
    cf.cond_br %rbad, ^close(%rcode : i64), ^unblock
  ^unblock:
    %u = func.call @unblock(%h) : (!llvm.ptr) -> i64
    %ustop = arith.cmpi ne, %u, %c0 : i64
    cf.cond_br %ustop, ^ret(%c1 : i64), ^eflush
  ^eflush:
    %f = func.call @flush(%h) : (!llvm.ptr) -> i64
    cf.br ^ret(%f : i64)
  ^dec:
    %eobj = layout.load %h, @h3_conn::@enc : !llvm.ptr -> !llvm.ptr
    %d = func.call @qpack_enc_decoder_input(%eobj, %data, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %dbad = arith.cmpi slt, %d, %c0 : i64
    %dproto = arith.cmpi eq, %d, %eproto : i64
    %dcode = arith.select %dproto, %e_decstream, %e_internal : i64
    cf.cond_br %dbad, ^close(%dcode : i64), ^ret(%c0 : i64)
  ^close(%code: i64):
    func.call @conn_err(%h, %code) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c1 : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // Decodes the request sections the encoder stream unblocked and resumes
  // their streams: 0 | 1 when the connection was closed.
  func.func private @unblock(%h: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %dec = layout.load %h, @h3_conn::@dec : !llvm.ptr -> !llvm.ptr
    cf.br ^loop
  ^loop:
    %sid = func.call @qpack_dec_unblocked(%dec) : (!llvm.ptr) -> i64
    %none = arith.cmpi slt, %sid, %c0 : i64
    cf.cond_br %none, ^ret(%c0 : i64), ^find
  ^find:
    %s = func.call @find(%h, %sid) : (!llvm.ptr, i64) -> !llvm.ptr
    %gone_z = llvm.mlir.zero : !llvm.ptr
    %gone = llvm.icmp "eq" %s, %gone_z : !llvm.ptr
    cf.cond_br %gone, ^loop, ^phase
  ^phase:
    %ph = layout.load %s, @h3_stream::@phase : !llvm.ptr -> i64
    %waiting = arith.cmpi eq, %ph, %c3 : i64
    cf.cond_br %waiting, ^decode, ^loop
  ^decode:
    // Decodable now (qpack_dec_unblocked), so request() does not block.
    %r = func.call @request(%h, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    %closed = arith.cmpi ne, %r, %c0 : i64
    cf.cond_br %closed, ^ret(%r : i64), ^resume
  ^resume:
    %rr = func.call @resume(%h, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    %rstop = arith.cmpi ne, %rr, %c0 : i64
    cf.cond_br %rstop, ^ret(%rr : i64), ^loop
  ^ret(%v: i64):
    return %v : i64
  }

  // The blocked request section of s was decoded: feed the bytes held
  // behind its HEADERS frame, honour a held FIN, then read the rest of the
  // stream (it was left unread while blocked, so no on_readable will
  // report it again).  The held bytes cannot block again: only the first
  // HEADERS frame of a request stream is decoded.  0 | 1 when the
  // connection was closed.
  func.func private @resume(%h: !llvm.ptr, %s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %hb = layout.load %s, @h3_stream::@held : !llvm.ptr -> !llvm.ptr
    %hn = layout.load %s, @h3_stream::@held_len : !llvm.ptr -> i64
    %hf = layout.load %s, @h3_stream::@held_fin : !llvm.ptr -> i64
    layout.store %null, %s, @h3_stream::@held : !llvm.ptr, !llvm.ptr
    layout.store %c0, %s, @h3_stream::@held_len : i64, !llvm.ptr
    layout.store %c0, %s, @h3_stream::@held_fin : i64, !llvm.ptr
    %fr = func.call @feed(%h, %s, %hb, %hn) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @free(%hb) : (!llvm.ptr) -> ()
    %stop = arith.cmpi ne, %fr, %c0 : i64
    cf.cond_br %stop, ^ret(%fr : i64), ^fin
  ^fin:
    %hasfin = arith.cmpi ne, %hf, %c0 : i64
    cf.cond_br %hasfin, ^end, ^more
  ^end:
    func.call @end_of_stream(%h, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    cf.br ^done
  ^more:
    %conn = layout.load %h, @h3_conn::@conn : !llvm.ptr -> !llvm.ptr
    %sid = layout.load %s, @h3_stream::@id : !llvm.ptr -> i64
    func.call @readable(%conn, %sid) : (!llvm.ptr, i64) -> ()
    cf.br ^done
  ^done:
    %closing = layout.load %h, @h3_conn::@closing : !llvm.ptr -> i64
    %closed = arith.cmpi ne, %closing, %c0 : i64
    %v = arith.extui %closed : i1 to i64
    cf.br ^ret(%v : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  // Peer unidirectional stream type t (§6.2): 0 | 1 when the connection was
  // closed.
  func.func private @uni_type(%h: !llvm.ptr, %s: !llvm.ptr, %t: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %e_creation = arith.constant 259 : i64
    %ispush = arith.cmpi eq, %t, %c1 : i64
    cf.cond_br %ispush, ^close, ^known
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
    %conn = layout.load %h, @h3_conn::@conn : !llvm.ptr -> !llvm.ptr
    %sid = layout.load %s, @h3_stream::@id : !llvm.ptr -> i64
    func.call @quic_stream_stop_sending(%conn, %sid, %e_creation) : (!llvm.ptr, i64, i64) -> ()
    layout.store %c4, %s, @h3_stream::@kind : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^critical:
    %seen = layout.load %h, @h3_conn::@crit_seen : !llvm.ptr -> i64
    %dup = arith.andi %seen, %bit : i64
    %again = arith.cmpi ne, %dup, %c0 : i64
    cf.cond_br %again, ^close, ^accept
  ^accept:
    %ns = arith.ori %seen, %bit : i64
    layout.store %ns, %h, @h3_conn::@crit_seen : i64, !llvm.ptr
    %c5 = arith.constant 5 : i64
    %kq = arith.select %isenc, %c3, %c5 : i64
    %k = arith.select %isctl, %c2, %kq : i64
    layout.store %k, %s, @h3_stream::@kind : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^close:
    func.call @conn_err(%h, %e_creation) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c1 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Parses n received bytes of stream s: 0 | 1 when the connection was
  // closed | 2 the request section blocked: the bytes after its HEADERS
  // frame are held in the stream (@h3_stream::@held, resume feeds them).
  func.func private @feed(%h: !llvm.ptr, %s: !llvm.ptr, %data: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %tslot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %lslot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hdr = layout.addr %s, @h3_stream::@hdr : !llvm.ptr
    cf.br ^loop(%c0 : i64)
  ^loop(%pos: i64):
    %done = arith.cmpi sge, %pos, %n : i64
    cf.cond_br %done, ^ret(%c0 : i64), ^dispatch
  ^dispatch:
    %kind = layout.load %s, @h3_stream::@kind : !llvm.ptr -> i64
    %left = arith.subi %n, %pos : i64
    %src = llvm.getelementptr %data[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %hl = layout.load %s, @h3_stream::@hdr_len : !llvm.ptr -> i64
    %hdst = llvm.getelementptr %hdr[%hl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %isuni = arith.cmpi eq, %kind, %c1 : i64
    %drain = arith.cmpi uge, %kind, %c3 : i64
    cf.cond_br %isuni, ^uni, ^d2
  ^d2:
    cf.cond_br %drain, ^qp, ^d3
  ^qp:
    %qr = func.call @qpack_in(%h, %kind, %src, %left) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^ret(%qr : i64)
  ^d3:
    %rem = layout.load %s, @h3_stream::@fleft : !llvm.ptr -> i64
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
    layout.store %utot, %s, @h3_stream::@hdr_len : i64, !llvm.ptr
    %upos = arith.addi %pos, %utake : i64
    cf.br ^loop(%upos : i64)
  ^utype:
    layout.store %c0, %s, @h3_stream::@hdr_len : i64, !llvm.ptr
    %ut = llvm.load %tslot : !llvm.ptr -> i64
    %uused = arith.subi %ur, %hl : i64
    %upos2 = arith.addi %pos, %uused : i64
    %urc = func.call @uni_type(%h, %s, %ut) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ustop = arith.cmpi ne, %urc, %c0 : i64
    cf.cond_br %ustop, ^ret(%c1 : i64), ^loop(%upos2 : i64)
  ^payload:
    %k = func.call @minu(%rem, %left) : (i64, i64) -> i64
    %hb = layout.load %s, @h3_stream::@buf : !llvm.ptr -> !llvm.ptr
    %nohb_z = llvm.mlir.zero : !llvm.ptr
    %nohb = llvm.icmp "eq" %hb, %nohb_z : !llvm.ptr
    %collect = arith.xori %nohb, %true : i1
    scf.if %collect {
      %fill = layout.load %s, @h3_stream::@buf_len : !llvm.ptr -> i64
      %hp = llvm.getelementptr %hb[%fill] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cx = llvm.call @memcpy(%hp, %src, %k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %fill1 = arith.addi %fill, %k : i64
      layout.store %fill1, %s, @h3_stream::@buf_len : i64, !llvm.ptr
    }
    // Request content (phase 4, DATA frames).
    %ph4 = layout.load %s, @h3_stream::@phase : !llvm.ptr -> i64
    %ftp = layout.load %s, @h3_stream::@ftype : !llvm.ptr -> i64
    %c4p = arith.constant 4 : i64
    %isph4 = arith.cmpi eq, %ph4, %c4p : i64
    %isdp = arith.cmpi eq, %ftp, %c0 : i64
    %isrq = arith.cmpi eq, %kind, %c0 : i64
    %ec0 = arith.andi %isph4, %isdp : i1
    %ecol = arith.andi %ec0, %isrq : i1
    scf.if %ecol {
      %ecapp = layout.constant @HTTP_BODY_MAX
      %creq = layout.addr %s, @h3_stream::@req : !llvm.ptr
      %eb = layout.load %creq, @http_req::@body : !llvm.ptr -> !llvm.ptr
      %got = layout.load %creq, @http_req::@body_len : !llvm.ptr -> i64
      %room = arith.subi %ecapp, %got : i64
      %take = func.call @minu(%room, %k) : (i64, i64) -> i64
      %dst = llvm.getelementptr %eb[%got] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ex = llvm.call @memcpy(%dst, %src, %take) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %got2 = arith.addi %got, %take : i64
      layout.store %got2, %creq, @http_req::@body_len : i64, !llvm.ptr
      %over = arith.cmpi ugt, %k, %room : i64
      scf.if %over {
        layout.store %c1, %s, @h3_stream::@content_over : i64, !llvm.ptr
      }
    }
    %rem1 = arith.subi %rem, %k : i64
    layout.store %rem1, %s, @h3_stream::@fleft : i64, !llvm.ptr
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
    layout.store %htot, %s, @h3_stream::@hdr_len : i64, !llvm.ptr
    %hpos = arith.addi %pos, %htake : i64
    cf.br ^loop(%hpos : i64)
  ^hframe:
    layout.store %c0, %s, @h3_stream::@hdr_len : i64, !llvm.ptr
    %ft = llvm.load %tslot : !llvm.ptr -> i64
    %fl = llvm.load %lslot : !llvm.ptr -> i64
    %hused = arith.subi %hr, %hl : i64
    %hpos2 = arith.addi %pos, %hused : i64
    %frc = func.call @frame_start(%h, %s, %ft, %fl) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %fstop = arith.cmpi ne, %frc, %c0 : i64
    cf.cond_br %fstop, ^ret(%c1 : i64), ^hempty
  ^hempty:
    %empty = arith.cmpi eq, %fl, %c0 : i64
    cf.cond_br %empty, ^fend(%hpos2 : i64), ^loop(%hpos2 : i64)
  ^fend(%epos: i64):
    %erc = func.call @frame_end(%h, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    %eclosed = arith.cmpi eq, %erc, %c1 : i64
    cf.cond_br %eclosed, ^ret(%c1 : i64), ^eblock
  ^eblock:
    %blocked = arith.cmpi eq, %erc, %c2 : i64
    cf.cond_br %blocked, ^hold(%epos : i64), ^loop(%epos : i64)
  ^hold(%bpos: i64):
    // The rest of this chunk waits with the blocked section.
    %rest = arith.subi %n, %bpos : i64
    %some = arith.cmpi sgt, %rest, %c0 : i64
    cf.cond_br %some, ^keep, ^ret(%c2 : i64)
  ^keep:
    %kb = llvm.call @alloc(%rest) : (i64) -> !llvm.ptr
    %knull_z = llvm.mlir.zero : !llvm.ptr
    %knull = llvm.icmp "eq" %kb, %knull_z : !llvm.ptr
    cf.cond_br %knull, ^nomem, ^kcopy
  ^nomem:
    %e_internal = arith.constant 258 : i64
    func.call @conn_err(%h, %e_internal) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c1 : i64)
  ^kcopy:
    %ksrc = llvm.getelementptr %data[%bpos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %kx = llvm.call @memcpy(%kb, %ksrc, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %kb, %s, @h3_stream::@held : !llvm.ptr, !llvm.ptr
    layout.store %rest, %s, @h3_stream::@held_len : i64, !llvm.ptr
    cf.br ^ret(%c2 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // The stream's FIN was consumed (a blocked request's FIN waits with its
  // held bytes until resume).
  func.func private @end_of_stream(%h: !llvm.ptr, %s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %e_critical = arith.constant 260 : i64
    %e_frame = arith.constant 262 : i64
    %e_incomplete = arith.constant 269 : i64
    %rxd = layout.load %s, @h3_stream::@rx_ended : !llvm.ptr -> i64
    %again = arith.cmpi ne, %rxd, %c0 : i64
    cf.cond_br %again, ^ret, ^kind
  ^kind:
    %kind = layout.load %s, @h3_stream::@kind : !llvm.ptr -> i64
    %critical = func.call @critical(%kind) : (i64) -> i1
    cf.cond_br %critical, ^critical, ^k2
  ^critical:
    func.call @conn_err(%h, %e_critical) : (!llvm.ptr, i64) -> ()
    cf.br ^ret
  ^k2:
    %isreq = arith.cmpi eq, %kind, %c0 : i64
    cf.cond_br %isreq, ^req, ^free
  ^req:
    %hl = layout.load %s, @h3_stream::@hdr_len : !llvm.ptr -> i64
    %rem = layout.load %s, @h3_stream::@fleft : !llvm.ptr -> i64
    %partial = arith.ori %hl, %rem : i64
    %inframe = arith.cmpi ne, %partial, %c0 : i64
    cf.cond_br %inframe, ^frame_err, ^phase
  ^frame_err:
    func.call @conn_err(%h, %e_frame) : (!llvm.ptr, i64) -> ()
    cf.br ^ret
  ^phase:
    %phase = layout.load %s, @h3_stream::@phase : !llvm.ptr -> i64
    %waiting = arith.cmpi eq, %phase, %c0 : i64
    %responding = arith.cmpi eq, %phase, %c1 : i64
    %c4q = arith.constant 4 : i64
    %collecting = arith.cmpi eq, %phase, %c4q : i64
    cf.cond_br %waiting, ^incomplete, ^p1
  ^p1:
    cf.cond_br %collecting, ^echo, ^p2
  ^echo:
    // The content is complete: dispatch, or 413 over HTTP_BODY_MAX.
    %eover = layout.load %s, @h3_stream::@content_over : !llvm.ptr -> i64
    layout.store %c1, %s, @h3_stream::@phase : i64, !llvm.ptr
    layout.store %c1, %s, @h3_stream::@rx_ended : i64, !llvm.ptr
    %c413q = arith.constant 413 : i64
    %fq = arith.constant false
    %toolarge = arith.cmpi ne, %eover, %c0 : i64
    cf.cond_br %toolarge, ^e413, ^edispatch
  ^edispatch:
    func.call @serve(%h, %s, %fq) : (!llvm.ptr, !llvm.ptr, i1) -> ()
    cf.br ^ret
  ^e413:
    %resp = layout.addr %s, @h3_stream::@resp : !llvm.ptr
    func.call @http_resp_init(%resp) : (!llvm.ptr) -> ()
    func.call @http_resp_status(%resp, %c413q) : (!llvm.ptr, i64) -> ()
    func.call @respond(%h, %s, %fq) : (!llvm.ptr, !llvm.ptr, i1) -> ()
    cf.br ^ret
  ^incomplete:
    %conn = layout.load %h, @h3_conn::@conn : !llvm.ptr -> !llvm.ptr
    %sid = layout.load %s, @h3_stream::@id : !llvm.ptr -> i64
    func.call @quic_stream_reset(%conn, %sid, %e_incomplete) : (!llvm.ptr, i64, i64) -> ()
    func.call @count(%c2) : (i64) -> ()
    cf.br ^free
  ^p2:
    cf.cond_br %responding, ^mark, ^free
  ^mark:
    layout.store %c1, %s, @h3_stream::@rx_ended : i64, !llvm.ptr
    cf.br ^ret
  ^free:
    func.call @free_stream(%h, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    cf.br ^ret
  ^ret:
    return
  }

  // Control and QPACK streams (§6.2.1, RFC 9204 §4.2).
  func.func private @critical(%kind: i64) -> i1 {
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %a = arith.cmpi eq, %kind, %c2 : i64
    %b = arith.cmpi eq, %kind, %c3 : i64
    %c = arith.cmpi eq, %kind, %c5 : i64
    %ab = arith.ori %a, %b : i1
    %r = arith.ori %ab, %c : i1
    return %r : i1
  }

  // The peer reset the stream (quic_stream_recv returned -104).
  func.func private @peer_reset(%h: !llvm.ptr, %s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %e_critical = arith.constant 260 : i64
    %e_cancelled = arith.constant 268 : i64
    %kind = layout.load %s, @h3_stream::@kind : !llvm.ptr -> i64
    %critical = func.call @critical(%kind) : (i64) -> i1
    cf.cond_br %critical, ^critical, ^k2
  ^critical:
    func.call @conn_err(%h, %e_critical) : (!llvm.ptr, i64) -> ()
    cf.br ^ret
  ^k2:
    %isreq = arith.cmpi eq, %kind, %c0 : i64
    %phase = layout.load %s, @h3_stream::@phase : !llvm.ptr -> i64
    %open = arith.cmpi ne, %phase, %c2 : i64
    %cancel = arith.andi %isreq, %open : i1
    scf.if %isreq {
      func.call @cancel(%h, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    scf.if %cancel {
      %conn = layout.load %h, @h3_conn::@conn : !llvm.ptr -> !llvm.ptr
      %sid = layout.load %s, @h3_stream::@id : !llvm.ptr -> i64
      func.call @quic_stream_reset(%conn, %sid, %e_cancelled) : (!llvm.ptr, i64, i64) -> ()
      func.call @count(%c2) : (i64) -> ()
    }
    func.call @free_stream(%h, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    cf.br ^ret
  ^ret:
    return
  }

  //===-- QUIC callbacks ------------------------------------------------===//

  // Connection state, created by the first callback: on_established, or
  // on_readable for a request that arrived in 0-RTT data.
  func.func private @conn_init(%conn: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %size = layout.size @h3_conn
    %e_internal = arith.constant 258 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @count(%c0) : (i64) -> ()
    %h = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %h, %none_z : !llvm.ptr
    cf.cond_br %none, ^nomem, ^init
  ^nomem:
    func.call @quic_conn_close(%conn, %e_internal, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @count(%c2) : (i64) -> ()
    cf.br ^ret
  ^init:
    layout.store %conn, %h, @h3_conn::@conn : !llvm.ptr, !llvm.ptr
    func.call @quic_conn_set_app(%conn, %h) : (!llvm.ptr, !llvm.ptr) -> ()
    %maxcap = arith.constant 4096 : i64
    %maxblk = arith.constant 16 : i64
    %dec = func.call @qpack_dec_new(%maxcap, %maxblk) : (i64, i64) -> !llvm.ptr
    %enc = func.call @qpack_enc_new(%c0) : (i64) -> !llvm.ptr
    layout.store %dec, %h, @h3_conn::@dec : !llvm.ptr, !llvm.ptr
    layout.store %enc, %h, @h3_conn::@enc : !llvm.ptr, !llvm.ptr
    %nd_z = llvm.mlir.zero : !llvm.ptr
    %nd = llvm.icmp "eq" %dec, %nd_z : !llvm.ptr
    %ne_z = llvm.mlir.zero : !llvm.ptr
    %ne = llvm.icmp "eq" %enc, %ne_z : !llvm.ptr
    %nq = arith.ori %nd, %ne : i1
    cf.cond_br %nq, ^fail, ^streams
  ^streams:
    %sids = layout.addr %h, @h3_conn::@ctrl_sid : !llvm.ptr
    %ru = func.call @h3_open_uni_streams(%conn, %sids, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %failed = arith.cmpi ne, %ru, %c0 : i64
    cf.cond_br %failed, ^fail, ^ret
  ^fail:
    func.call @conn_err(%h, %e_internal) : (!llvm.ptr, i64) -> ()
    cf.br ^ret
  ^ret:
    return
  }

  func.func private @h3_on_established(%ctx: !llvm.ptr, %conn: !llvm.ptr) {
    %h = func.call @quic_conn_app(%conn) : (!llvm.ptr) -> !llvm.ptr
    %fresh_z = llvm.mlir.zero : !llvm.ptr
    %fresh = llvm.icmp "eq" %h, %fresh_z : !llvm.ptr
    scf.if %fresh {
      func.call @conn_init(%conn) : (!llvm.ptr) -> ()
    }
    // The ticket of this handshake is out: a new 0-RTT context (policy 2).
    func.call @early_rotate() : () -> ()
    return
  }

  func.func private @h3_on_readable(%ctx: !llvm.ptr, %conn: !llvm.ptr, %sid: i64) {
    %h0 = func.call @quic_conn_app(%conn) : (!llvm.ptr) -> !llvm.ptr
    %fresh_z = llvm.mlir.zero : !llvm.ptr
    %fresh = llvm.icmp "eq" %h0, %fresh_z : !llvm.ptr
    scf.if %fresh {
      func.call @conn_init(%conn) : (!llvm.ptr) -> ()
    }
    func.call @readable(%conn, %sid) : (!llvm.ptr, i64) -> ()
    %h = func.call @quic_conn_app(%conn) : (!llvm.ptr) -> !llvm.ptr
    %noh_z = llvm.mlir.zero : !llvm.ptr
    %noh = llvm.icmp "eq" %h, %noh_z : !llvm.ptr
    %t = arith.constant true
    %live = arith.xori %noh, %t : i1
    scf.if %live {
      func.call @sync(%h) : (!llvm.ptr) -> ()
      func.call @drained_check(%h) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func private @readable(%conn: !llvm.ptr, %sid: i64) {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %rxcap = arith.constant 4096 : i64
    %econnreset = arith.constant -104 : i64
    %e_internal = arith.constant 258 : i64
    %finslot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %h = func.call @quic_conn_app(%conn) : (!llvm.ptr) -> !llvm.ptr
    %noh_z = llvm.mlir.zero : !llvm.ptr
    %noh = llvm.icmp "eq" %h, %noh_z : !llvm.ptr
    cf.cond_br %noh, ^ret, ^live
  ^live:
    %closing = layout.load %h, @h3_conn::@closing : !llvm.ptr -> i64
    %isclosing = arith.cmpi ne, %closing, %c0 : i64
    cf.cond_br %isclosing, ^ret, ^start
  ^start:
    %rx = layout.addr %h, @h3_conn::@rxbuf : !llvm.ptr
    %s0 = func.call @find(%h, %sid) : (!llvm.ptr, i64) -> !llvm.ptr
    cf.br ^loop(%s0 : !llvm.ptr)
  ^loop(%s: !llvm.ptr):
    // A blocked request (phase 3) is not read: its data stays in the
    // flow-control window (RFC 9204 §2.2.1) until resume; a zero-byte read
    // still takes a peer reset, or a FIN right after the held bytes.
    %nos_z = llvm.mlir.zero : !llvm.ptr
    %nos = llvm.icmp "eq" %s, %nos_z : !llvm.ptr
    %ph = scf.if %nos -> (i64) {
      scf.yield %c0 : i64
    } else {
      %p = layout.load %s, @h3_stream::@phase : !llvm.ptr -> i64
      scf.yield %p : i64
    }
    %blk = arith.cmpi eq, %ph, %c3 : i64
    %cap = arith.select %blk, %c0, %rxcap : i64
    %ly1 = arith.constant 0 : i64
    %ly2 = llvm.getelementptr %finslot[%ly1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %c0, %ly2 : i64, !llvm.ptr
    %r = func.call @quic_stream_recv(%conn, %sid, %rx, %cap, %finslot) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %ly3 = arith.constant 0 : i64
    %ly4 = llvm.getelementptr %finslot[%ly3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %fin = llvm.load %ly4 : !llvm.ptr -> i64
    %hasfin = arith.cmpi ne, %fin, %c0 : i64
    %isreset = arith.cmpi eq, %r, %econnreset : i64
    %err = arith.cmpi slt, %r, %c0 : i64
    %nodata = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %isreset, ^reset, ^l2
  ^l2:
    cf.cond_br %err, ^gone, ^l3
  ^l3:
    cf.cond_br %nodata, ^idle, ^data
  ^idle:
    %endnow = arith.xori %nos, %true : i1
    %finonly = arith.andi %hasfin, %endnow : i1
    cf.cond_br %finonly, ^finonly, ^ret
  ^finonly:
    cf.cond_br %blk, ^heldfin, ^end(%s : !llvm.ptr)
  ^heldfin:
    layout.store %c1, %s, @h3_stream::@held_fin : i64, !llvm.ptr
    cf.br ^ret
  ^data:
    cf.cond_br %nos, ^create, ^feed(%s : !llvm.ptr)
  ^create:
    %low = arith.andi %sid, %c3 : i64
    %isbidi = arith.cmpi eq, %low, %c0 : i64
    %isuni = arith.cmpi eq, %low, %c2 : i64
    %peer = arith.ori %isbidi, %isuni : i1
    %kind = arith.select %isbidi, %c0, %c1 : i64
    cf.cond_br %peer, ^accept, ^ret
  ^accept:
    // After our GOAWAY, requests at or above its id are not processed
    // (RFC 9114 §5.2): H3_REQUEST_REJECTED, the client may retry them.
    %dr = layout.load %h, @h3_conn::@draining : !llvm.ptr -> i64
    %gid = layout.load %h, @h3_conn::@goaway_id : !llvm.ptr -> i64
    %drn = arith.cmpi ne, %dr, %c0 : i64
    %late = arith.cmpi sge, %sid, %gid : i64
    %rj0 = arith.andi %drn, %late : i1
    %rj = arith.andi %rj0, %isbidi : i1
    cf.cond_br %rj, ^reject, ^alloc
  ^reject:
    %e_rejected = arith.constant 267 : i64
    func.call @quic_stream_stop_sending(%conn, %sid, %e_rejected) : (!llvm.ptr, i64, i64) -> ()
    func.call @quic_stream_reset(%conn, %sid, %e_rejected) : (!llvm.ptr, i64, i64) -> ()
    %c12r = arith.constant 12 : i64
    func.call @count(%c12r) : (i64) -> ()
    cf.br ^ret
  ^alloc:
    %ns = func.call @new_stream(%h, %sid, %kind) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %nsnull_z = llvm.mlir.zero : !llvm.ptr
    %nsnull = llvm.icmp "eq" %ns, %nsnull_z : !llvm.ptr
    cf.cond_br %nsnull, ^nomem, ^track(%ns : !llvm.ptr)
  ^track(%ts: !llvm.ptr):
    // The GOAWAY id: one past the highest request stream accepted.
    %c4t = arith.constant 4 : i64
    %nx0 = layout.load %h, @h3_conn::@next_req : !llvm.ptr -> i64
    %sid4 = arith.addi %sid, %c4t : i64
    %nx1 = arith.maxsi %nx0, %sid4 : i64
    %nx = arith.select %isbidi, %nx1, %nx0 : i64
    layout.store %nx, %h, @h3_conn::@next_req : i64, !llvm.ptr
    cf.br ^feed(%ts : !llvm.ptr)
  ^nomem:
    func.call @conn_err(%h, %e_internal) : (!llvm.ptr, i64) -> ()
    cf.br ^ret
  ^feed(%fs: !llvm.ptr):
    %frc = func.call @feed(%h, %fs, %rx, %r) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %fblock = arith.cmpi eq, %frc, %c2 : i64
    cf.cond_br %fblock, ^hold(%fs : !llvm.ptr), ^fdone
  ^hold(%bs: !llvm.ptr):
    // The section blocked: the FIN of this read waits with the held bytes.
    layout.store %fin, %bs, @h3_stream::@held_fin : i64, !llvm.ptr
    cf.br ^ret
  ^fdone:
    %stop = arith.cmpi ne, %frc, %c0 : i64
    cf.cond_br %stop, ^ret, ^after
  ^after:
    cf.cond_br %hasfin, ^end(%fs : !llvm.ptr), ^loop(%fs : !llvm.ptr)
  ^end(%es: !llvm.ptr):
    func.call @end_of_stream(%h, %es) : (!llvm.ptr, !llvm.ptr) -> ()
    cf.br ^ret
  ^reset:
    cf.cond_br %nos, ^ret, ^dropreset
  ^dropreset:
    func.call @peer_reset(%h, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    cf.br ^ret
  ^gone:
    cf.cond_br %nos, ^ret, ^dropgone
  ^dropgone:
    func.call @free_stream(%h, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    cf.br ^ret
  ^ret:
    return
  }

  func.func private @h3_on_writable(%ctx: !llvm.ptr, %conn: !llvm.ptr, %sid: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %h = func.call @quic_conn_app(%conn) : (!llvm.ptr) -> !llvm.ptr
    %noh_z = llvm.mlir.zero : !llvm.ptr
    %noh = llvm.icmp "eq" %h, %noh_z : !llvm.ptr
    cf.cond_br %noh, ^ret, ^live
  ^live:
    %closing = layout.load %h, @h3_conn::@closing : !llvm.ptr -> i64
    %isclosing = arith.cmpi ne, %closing, %c0 : i64
    cf.cond_br %isclosing, ^ret, ^find
  ^find:
    %s = func.call @find(%h, %sid) : (!llvm.ptr, i64) -> !llvm.ptr
    %nos_z = llvm.mlir.zero : !llvm.ptr
    %nos = llvm.icmp "eq" %s, %nos_z : !llvm.ptr
    cf.cond_br %nos, ^drained, ^check
  ^drained:
    // Acknowledgments of our control stream (a pending GOAWAY).
    func.call @drained_check(%h) : (!llvm.ptr) -> ()
    cf.br ^ret
  ^check:
    %kind = layout.load %s, @h3_stream::@kind : !llvm.ptr -> i64
    %phase = layout.load %s, @h3_stream::@phase : !llvm.ptr -> i64
    %isreq = arith.cmpi eq, %kind, %c0 : i64
    %responding = arith.cmpi eq, %phase, %c1 : i64
    %go = arith.andi %isreq, %responding : i1
    cf.cond_br %go, ^pump, ^ret
  ^pump:
    func.call @pump(%h, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @drained_check(%h) : (!llvm.ptr) -> ()
    cf.br ^ret
  ^ret:
    return
  }

  func.func private @h3_on_closed(%ctx: !llvm.ptr, %conn: !llvm.ptr, %code: i64, %app: i64) {
    %null = llvm.mlir.zero : !llvm.ptr
    %h = func.call @quic_conn_app(%conn) : (!llvm.ptr) -> !llvm.ptr
    %noh_z = llvm.mlir.zero : !llvm.ptr
    %noh = llvm.icmp "eq" %h, %noh_z : !llvm.ptr
    cf.cond_br %noh, ^ret, ^loop
  ^loop:
    %sm = layout.addr %h, @h3_conn::@streams : !llvm.ptr
    %left = llvm.call @tm_len(%sm) : (!llvm.ptr) -> i64
    %c0l = arith.constant 0 : i64
    %empty = arith.cmpi eq, %left, %c0l : i64
    cf.cond_br %empty, ^done, ^drop
  ^drop:
    %sv = llvm.call @tm_val(%sm, %c0l) : (!llvm.ptr, i64) -> i64
    %s = llvm.inttoptr %sv : i64 to !llvm.ptr
    func.call @free_stream(%h, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    cf.br ^loop
  ^done:
    llvm.call @tm_clear(%sm) : (!llvm.ptr) -> ()
    %dec = layout.load %h, @h3_conn::@dec : !llvm.ptr -> !llvm.ptr
    %enc = layout.load %h, @h3_conn::@enc : !llvm.ptr -> !llvm.ptr
    %nodec_z = llvm.mlir.zero : !llvm.ptr
    %nodec = llvm.icmp "eq" %dec, %nodec_z : !llvm.ptr
    %noenc_z = llvm.mlir.zero : !llvm.ptr
    %noenc = llvm.icmp "eq" %enc, %noenc_z : !llvm.ptr
    %partial = arith.ori %nodec, %noenc : i1
    %t = arith.constant true
    %both = arith.xori %partial, %t : i1
    scf.if %both {
      func.call @sync(%h) : (!llvm.ptr) -> ()
    }
    func.call @qpack_dec_free(%dec) : (!llvm.ptr) -> ()
    func.call @qpack_enc_free(%enc) : (!llvm.ptr) -> ()
    func.call @quic_conn_set_app(%conn, %null) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @free(%h) : (!llvm.ptr) -> ()
    cf.br ^ret
  ^ret:
    return
  }

  //===-- graceful shutdown (§5.2) ---------------------------------------===//
  // GOAWAY per connection, refused requests, close when drained; the
  // drained check scans the connection's streams: O(streams).

  // A draining connection closes with H3_NO_ERROR once no request stream
  // is left and its GOAWAY has been acknowledged (until then
  // quic_stream_unacked arms on_writable for the control stream, which
  // comes back here).
  func.func private @drained_check(%h: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %dr = layout.load %h, @h3_conn::@draining : !llvm.ptr -> i64
    %cl = layout.load %h, @h3_conn::@closing : !llvm.ptr -> i64
    %drn = arith.cmpi ne, %dr, %c0 : i64
    %open = arith.cmpi eq, %cl, %c0 : i64
    %go = arith.andi %drn, %open : i1
    cf.cond_br %go, ^scan, ^ret
  ^scan:
    // A request stream (kind 0) still open?
    %sm = layout.addr %h, @h3_conn::@streams : !llvm.ptr
    %ns = llvm.call @tm_len(%sm) : (!llvm.ptr) -> i64
    %pos = scf.while (%i = %c0) : (i64) -> i64 {
      %more = arith.cmpi slt, %i, %ns : i64
      %req = scf.if %more -> (i1) {
        %sv = llvm.call @tm_val(%sm, %i) : (!llvm.ptr, i64) -> i64
        %s = llvm.inttoptr %sv : i64 to !llvm.ptr
        %kind = layout.load %s, @h3_stream::@kind : !llvm.ptr -> i64
        %isreq = arith.cmpi eq, %kind, %c0 : i64
        scf.yield %isreq : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %nreq = arith.xori %req, %t : i1
      %cont = arith.andi %more, %nreq : i1
      scf.condition(%cont) %i : i64
    } do {
    ^bb0(%i: i64):
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    %inflight = arith.cmpi slt, %pos, %ns : i64
    cf.cond_br %inflight, ^ret, ^acked
  ^acked:
    %conn = layout.load %h, @h3_conn::@conn : !llvm.ptr -> !llvm.ptr
    %ctrl = layout.load %h, @h3_conn::@ctrl_sid : !llvm.ptr -> i64
    %left = func.call @quic_stream_unacked(%conn, %ctrl) : (!llvm.ptr, i64) -> i64
    %pending = arith.cmpi sgt, %left, %c0 : i64
    cf.cond_br %pending, ^ret, ^close
  ^close:
    %h3_no_error = arith.constant 256 : i64
    layout.store %c1, %h, @h3_conn::@closing : i64, !llvm.ptr
    func.call @quic_conn_close(%conn, %h3_no_error, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    cf.br ^ret
  ^ret:
    return
  }

  // quic_ep_each callback on a shard task: GOAWAY with the next
  // unprocessed client bidirectional stream id on the connection's control
  // stream (once), then the drained check.
  func.func private @h3_drain_one(%ctx: !llvm.ptr, %conn: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %e_internal = arith.constant 258 : i64
    %h = func.call @quic_conn_app(%conn) : (!llvm.ptr) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %noh = llvm.icmp "eq" %h, %null : !llvm.ptr
    cf.cond_br %noh, ^ret, ^state
  ^state:
    %dr = layout.load %h, @h3_conn::@draining : !llvm.ptr -> i64
    %cl = layout.load %h, @h3_conn::@closing : !llvm.ptr -> i64
    %busy = arith.ori %dr, %cl : i64
    %skip = arith.cmpi ne, %busy, %c0 : i64
    cf.cond_br %skip, ^ret, ^send
  ^send:
    %id = layout.load %h, @h3_conn::@next_req : !llvm.ptr -> i64
    %ctrl = layout.load %h, @h3_conn::@ctrl_sid : !llvm.ptr -> i64
    %r = func.call @h3_goaway_send(%conn, %ctrl, %id) : (!llvm.ptr, i64, i64) -> i64
    %bad = arith.cmpi ne, %r, %c0 : i64
    cf.cond_br %bad, ^fail, ^mark
  ^fail:
    func.call @conn_err(%h, %e_internal) : (!llvm.ptr, i64) -> ()
    cf.br ^ret
  ^mark:
    layout.store %id, %h, @h3_conn::@goaway_id : i64, !llvm.ptr
    layout.store %c1, %h, @h3_conn::@draining : i64, !llvm.ptr
    func.call @count(%c11) : (i64) -> ()
    func.call @drained_check(%h) : (!llvm.ptr) -> ()
    cf.br ^ret
  ^ret:
    return
  }

  // quic_ep_post callback, on every shard: its connections drain.
  func.func private @h3_drain_all(%ctx: !llvm.ptr, %sh: !llvm.ptr) {
    %fn = work.fn_addr @h3_drain_one
    func.call @quic_ep_each(%sh, %fn, %ctx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  func.func @h3_shutdown() -> i64 {
    %enoent = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ep = func.call @h3_endpoint() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %ep, %null : !llvm.ptr
    cf.cond_br %none, ^ret(%enoent : i64), ^post
  ^post:
    %fn = work.fn_addr @h3_drain_all
    %r = func.call @quic_ep_post(%ep, %fn, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%r : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  //===-- start ---------------------------------------------------------===//

  // Server TLS configuration from the persistent identity (net/tls/
  // identity.mlir, ECDSA P-256, key type 2): (cfg | null, 0 | error);
  // -EAGAIN while the identity is not available yet.
  func.func private @identity_cfg() -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %csz = layout.size @tls_cert
    %chain = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %lenp = layout.addr %chain, @tls_cert::@len : !llvm.ptr
    %keyp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %id = llvm.call @tls_identity_get(%chain, %lenp, %keyp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %idbad = arith.cmpi ne, %id, %c0 : i64
    cf.cond_br %idbad, ^ret(%null, %id : !llvm.ptr, i64), ^new
  ^new:
    %cfg = llvm.call @tls_config_new(%c1) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %cfg, %null : !llvm.ptr
    cf.cond_br %none, ^ret(%null, %enomem : !llvm.ptr, i64), ^cert
  ^cert:
    %key = llvm.load %keyp : !llvm.ptr -> !llvm.ptr
    %rc = llvm.call @tls_config_set_cert(%cfg, %chain, %c1, %c2, %key) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %bad = arith.cmpi ne, %rc, %c0 : i64
    cf.cond_br %bad, ^fail(%rc : i64), ^ret(%cfg, %c0 : !llvm.ptr, i64)
  ^fail(%fe: i64):
    llvm.call @tls_config_free(%cfg) : (!llvm.ptr) -> ()
    cf.br ^ret(%null, %fe : !llvm.ptr, i64)
  ^ret(%r: !llvm.ptr, %err: i64):
    return %r, %err : !llvm.ptr, i64
  }

  // Creates and starts the endpoint with server configuration cfg (owned
  // from here on: freed on failure).  0 | error; clears the started flag
  // on failure.
  func.func private @h3_serve(%port: i64, %cfg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @h3_started : !llvm.ptr
    %alpn = llvm.mlir.addressof @alpn_h3 : !llvm.ptr
    %ra = llvm.call @tls_config_set_alpn(%cfg, %alpn, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %rabad = arith.cmpi ne, %ra, %c0 : i64
    cf.cond_br %rabad, ^freecfg(%ra : i64), ^app
  ^app:
    %app = llvm.mlir.addressof @h3_app : !llvm.ptr
    %p0 = work.fn_addr @h3_on_established
    %p1 = work.fn_addr @h3_on_readable
    %p2 = work.fn_addr @h3_on_writable
    %p3 = work.fn_addr @h3_on_closed
    layout.store %p0, %app, @quic_app::@on_established : !llvm.ptr, !llvm.ptr
    layout.store %p1, %app, @quic_app::@on_readable : !llvm.ptr, !llvm.ptr
    layout.store %p2, %app, @quic_app::@on_writable : !llvm.ptr, !llvm.ptr
    layout.store %p3, %app, @quic_app::@on_closed : !llvm.ptr, !llvm.ptr
    layout.store %null, %app, @quic_app::@ctx : !llvm.ptr, !llvm.ptr
    %ep = func.call @quic_ep_new(%port, %c1, %cfg, %app) : (i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %noep = llvm.icmp "eq" %ep, %null : !llvm.ptr
    cf.cond_br %noep, ^freecfg(%enomem : i64), ^run
  ^run:
    // 0-RTT (RFC 9114 §7.2.4.2, RFC 9001 §4.6.1): tickets allow early data
    // bound to our SETTINGS.
    %pre = llvm.mlir.addressof @ctrl_preface : !llvm.ptr
    %c13 = arith.constant 13 : i64
    %re = func.call @quic_ep_set_early_data(%ep, %c1, %pre, %c13) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %epg = llvm.mlir.addressof @h3_ep : !llvm.ptr
    %epi = llvm.ptrtoint %ep : !llvm.ptr to i64
    llvm.store %epi, %epg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %rebad = arith.cmpi ne, %re, %c0 : i64
    cf.cond_br %rebad, ^stop(%re : i64), ^go
  ^go:
    %rs = func.call @quic_ep_start(%ep) : (!llvm.ptr) -> i64
    %rsbad = arith.cmpi ne, %rs, %c0 : i64
    cf.cond_br %rsbad, ^stop(%rs : i64), ^ret(%c0 : i64)
  ^stop(%se: i64):
    llvm.store %c0, %epg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    func.call @quic_ep_stop(%ep) : (!llvm.ptr) -> ()
    cf.br ^freecfg(%se : i64)
  ^freecfg(%fe: i64):
    llvm.call @tls_config_free(%cfg) : (!llvm.ptr) -> ()
    llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    cf.br ^ret(%fe : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Background start with the persistent identity: retried every second
  // while it is not available; another error is reported and leaves HTTP/3
  // off.
  func.func private @h3_identity_main(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %eagain = arith.constant -11 : i64
    %second = arith.constant 1000000000 : i64
    %port = llvm.ptrtoint %arg : !llvm.ptr to i64
    cf.br ^try(%c0 : i64)
  ^try(%n: i64):
    %r:2 = func.call @identity_cfg() : () -> (!llvm.ptr, i64)
    %again = arith.cmpi eq, %r#1, %eagain : i64
    cf.cond_br %again, ^wait(%n : i64), ^got
  ^wait(%k: i64):
    %first = arith.cmpi eq, %k, %c0 : i64
    scf.if %first {
      %m = llvm.mlir.addressof @m_idwait : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
    }
    %s = llvm.call @sleep_ns(%second) : (i64) -> i1
    %k1 = arith.addi %k, %c1 : i64
    cf.br ^try(%k1 : i64)
  ^got:
    %err = arith.cmpi ne, %r#1, %c0 : i64
    cf.cond_br %err, ^fail(%r#1 : i64), ^serve
  ^serve:
    %sv = func.call @h3_serve(%port, %r#0) : (i64, !llvm.ptr) -> i64
    %svbad = arith.cmpi ne, %sv, %c0 : i64
    cf.cond_br %svbad, ^report(%sv : i64), ^ret
  ^fail(%fe: i64):
    %g = llvm.mlir.addressof @h3_started : !llvm.ptr
    llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    cf.br ^report(%fe : i64)
  ^report(%re: i64):
    %m = llvm.mlir.addressof @m_idfail : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %pos = arith.subi %c0, %re : i64
    llvm.call @putu64(%pos) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    cf.br ^ret
  ^ret:
    return %c0 : i64
  }

  func.func @h3_start(%port: i64, %cfg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @http_routes_init() : () -> ()
    %g = llvm.mlir.addressof @h3_started : !llvm.ptr
    %mark = arith.addi %port, %c1 : i64
    %pair = llvm.cmpxchg %g, %c0, %mark acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
    %old = llvm.extractvalue %pair[0] : !llvm.struct<(i64, i1)>
    %fresh = arith.cmpi eq, %old, %c0 : i64
    %same = arith.cmpi eq, %old, %mark : i64
    cf.cond_br %fresh, ^config, ^started
  ^started:
    // Already running: a given configuration is not used.
    %given = llvm.icmp "ne" %cfg, %null : !llvm.ptr
    scf.if %given {
      llvm.call @tls_config_free(%cfg) : (!llvm.ptr) -> ()
    }
    cf.cond_br %same, ^ret(%c0 : i64), ^ret(%ebusy : i64)
  ^config:
    %useid = llvm.icmp "eq" %cfg, %null : !llvm.ptr
    cf.cond_br %useid, ^spawn, ^now
  ^now:
    %r = func.call @h3_serve(%port, %cfg) : (i64, !llvm.ptr) -> i64
    cf.br ^ret(%r : i64)
  ^spawn:
    %pa = llvm.inttoptr %port : i64 to !llvm.ptr
    %t = work.spawn @h3_identity_main(%pa) io
    %tn = llvm.icmp "eq" %t, %null : !llvm.ptr
    cf.cond_br %tn, ^unstart, ^detach
  ^detach:
    llvm.call @sched_detach(%t) : (!llvm.ptr) -> ()
    cf.br ^ret(%c0 : i64)
  ^unstart:
    llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    cf.br ^ret(%enomem : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  // The server's QUIC endpoint (null before h3_start).
  func.func @h3_endpoint() -> !llvm.ptr {
    %g = llvm.mlir.addressof @h3_ep : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %p = llvm.inttoptr %v : i64 to !llvm.ptr
    return %p : !llvm.ptr
  }

  // 0-RTT policy: 0 no early data, 1 tickets allow early data bound to our
  // SETTINGS, 2 tickets allow early data but the bound context changes
  // with every connection, so every early-data attempt is rejected (the
  // connection continues in 1-RTT; for exercising rejection).
  func.func @h3_early(%mode: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c13 = arith.constant 13 : i64
    %einval = arith.constant -22 : i64
    %enoent = arith.constant -2 : i64
    %lo = arith.cmpi slt, %mode, %c0 : i64
    %hi = arith.cmpi sgt, %mode, %c2 : i64
    %bad = arith.ori %lo, %hi : i1
    cf.cond_br %bad, ^ret(%einval : i64), ^ep
  ^ep:
    %ep = func.call @h3_endpoint() : () -> !llvm.ptr
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %ep, %none_z : !llvm.ptr
    cf.cond_br %none, ^ret(%enoent : i64), ^set
  ^set:
    %g = llvm.mlir.addressof @h3_early_mode : !llvm.ptr
    llvm.store %mode, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %on = arith.cmpi ne, %mode, %c0 : i64
    %en = arith.extui %on : i1 to i64
    %pre = llvm.mlir.addressof @ctrl_preface : !llvm.ptr
    %r = func.call @quic_ep_set_early_data(%ep, %en, %pre, %c13) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // Policy 2: a new early-data context (SETTINGS || generation) for the
  // tickets of the next connections; runs on a shard task.
  func.func private @early_rotate() {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c13 = arith.constant 13 : i64
    %c21 = arith.constant 21 : i64
    %g = llvm.mlir.addressof @h3_early_mode : !llvm.ptr
    %mode = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %rot = arith.cmpi eq, %mode, %c2 : i64
    scf.if %rot {
      %gg = llvm.mlir.addressof @h3_early_gen : !llvm.ptr
      %gen = llvm.atomicrmw add %gg, %c1 monotonic : !llvm.ptr, i64
      %buf = llvm.alloca %c21 x i8 : (i64) -> !llvm.ptr
      %pre = llvm.mlir.addressof @ctrl_preface : !llvm.ptr
      %m = llvm.call @memcpy(%buf, %pre, %c13) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %q = llvm.getelementptr %buf[13] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %gen, %q {alignment = 1 : i64} : i64, !llvm.ptr
      %ep = func.call @h3_endpoint() : () -> !llvm.ptr
      %r = func.call @quic_ep_set_early_data(%ep, %c1, %buf, %c21) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    }
    return
  }
}
