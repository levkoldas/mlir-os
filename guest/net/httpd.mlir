// HTTP/1.1 and HTTPS server (connections as continuations) with a WebSocket echo endpoint, and a
// small HTTP client (http_get), over the native TCP socket API
// (net/socket.mlir), net/http.mlir, net/ws.mlir and TLS 1.3
// (net/tls/conn.mlir, net/tls/config.mlir).
//
// Listeners and connections.  httpd_start opens one listening socket per
// port (backlog 16) and starts one I/O-class acceptor task per accept
// sub-queue (one per CPU, net/tcp_conn.mlir), each near its CPU; acceptor
// i blocks in tcp_accept on sub-queue i (the connections whose
// handshake completed on CPU i, i.e. whose packets arrive there), taking
// from the other sub-queues when its own is empty (Affinity-Accept,
// Pesterev et al., EuroSys 2012), and runs one I/O-class continuation per
// connection (work.run, sched/continuation): the connection's body starts
// on the acceptor, so on the CPU of the flow, and gets a coroutine frame
// only when it first has to wait (a request whose bytes are already in
// the receive ring is parsed and answered before that), after which a
// suspended connection costs its frame and its buffers, no stack.  The
// continuation owns the connection state (@httpd_io) and frees it when it
// ends.  Accept errors ECONNABORTED/ECONNRESET are skipped, ENOMEM backs
// off for 100 ms; any other error ends the listener with a console
// message.
//
// Event loop (non-blocking, so a continuation suspends only in its own
// body, never inside a callee).  Input is parsed in place (spec §10.1):
// a step looks at the transport's view with timeout 0 (-EAGAIN when
// none): the TCP receive ring (tcp_recv_view, net/socket.mlir) or, for
// HTTPS, the plaintext of the current TLS record where it was decrypted
// (tls_read_view), and consumes what it used (tcp_recv_consume /
// tls_read_consume).  Only a syntax unit that is incomplete in the view (a
// request head, chunk-size line, WebSocket frame header or control frame
// split across segments, records or the ring's wrap) is staged in the
// 32 KiB receive buffer and parsed there.  Output is appended to a
// per-connection queue and sent with tcp_send timeout 0.  The continuation alternates: send the
// queue (suspending in work.wait on the socket's send object while it does
// not fit), then one step of the state machine: TLS handshake, then phase
// 0 request head, 1 request content, 2 response body (16 KiB per step), 3
// WebSocket.  A step that needs input returns -EAGAIN with its progress
// kept in @httpd_io and the continuation waits on the socket's receive
// object.  Every wait is a `work.await` with the idle timeout as its
// deadline (the deadline timer lives in the continuation's frame): 30 s
// for HTTP (also the keep-alive idle limit), 300 s once
// a WebSocket is open.  NODELAY is set.  HTTPS runs TLS 1.3
// (net/tls/conn.mlir) over that transport: records go to the queue, a
// read of a partial record returns -EAGAIN and resumes later.
//
// HTTP (RFC 9112 section 9.3): a keep-alive loop; pipelined requests are
// parsed from the leftover bytes.  Every
// request goes through the shared route table (net/httproute.mlir,
// http_dispatch; production routes / and /ws): a request without content
// is dispatched with its head still where it was parsed (the WebSocket
// handshake reads its fields); content (Content-Length or chunked) is
// collected first, up to HTTP_BODY_MAX bytes (more is read, discarded and
// answered 413).  The response head carries Content-Type, Content-Length,
// Allow (405) and the handler's extra field lines; the body is pulled
// through http_resp_body 16 KiB at a time, none for HEAD.  A handler's
// WebSocket upgrade sends 101 and runs the echo session below.
//   unknown method token   501, then close
//   400 and 501 responses  close the connection
//   bad request            the parser's status (400/414/431/501/505), then
//                          close
// Responses carry Date when the wall clock is known (rtc_wall_ns).
//
// WebSocket echo (RFC 6455): client frames must be masked; text and binary
// messages are echoed as one unmasked frame once complete; fragmented
// messages are reassembled up to 1 MiB (else close 1009); text must be
// UTF-8 (else close 1007); ping -> pong with the same payload; pong is
// ignored; a close frame is validated (1002 / 1007 on error) and echoed
// with its code and reason, then the connection ends.  Protocol errors
// send close 1002.
//
// HTTPS: TLS 1.3 with the persistent server identity (net/tls/identity.mlir:
// an ECDSA P-256 and an ML-DSA-65 key, each with a self-signed
// certificate, generated on first boot and kept in the object store; the
// client's signature_algorithms order picks the credential); the HTTPS
// listener task asks for it before it accepts, every second while it is
// not available yet (store not mounted, no wall clock or address for a
// first certificate), and ends with a console message on any other error.
// ALPN offers "http/1.1".  HTTP/3 (net/quic/h3.mlir) serves the same
// routes with the identity's ECDSA credential.
//
// Client: http_get(host, port, path, out, cap, timeout_ns, tls_cfg, info)
// serves plain HTTP to this machine's own server in-process: when the
// host is one of our addresses or "localhost" and the port is the running
// HTTP listener's, the request goes straight to the route handlers
// (http_call, net/httproute.mlir) without a connection.  Otherwise it
// connects to host (NUL-terminated: an IP literal or a DNS name, net_connect_name in
// net/connect.mlir, Happy Eyeballs), sends "GET path HTTP/1.1" with Host
// (an IPv6 literal in brackets, ":port" unless 80 for HTTP or 443 for
// HTTPS) and Connection: close, skips 1xx interim responses and reads a
// Content-Length, chunked or close-delimited body into out.  tls_cfg null
// is plain HTTP; otherwise HTTPS: a TLS 1.3 client handshake with that
// client configuration (the caller's trust anchors, verification and
// server name; tls_config_new(0) verifies against the compiled-in trust
// store), then the same exchange over tls_write and the TLS plaintext
// views (a close-delimited body must end with close_notify).  The client
// reads through views too: head bytes are copied into its 32 KiB buffer,
// Content-Length and close-delimited bodies once from the view into out,
// chunked bodies decoded from the view straight into out.  timeout_ns bounds
// the connection setup and each send/receive.  Returns the body length
// for a 2xx status, -status for any other status, -EMSGSIZE (-90) when
// the body exceeds cap, -EPROTO (-71) for a malformed or truncated
// response, or the connection / TLS error.  info (null or 8 i64) receives
// for HTTPS the negotiated suite, group, resumption flag, the server
// certificate's length and (bytes 32..63) its SHA-256.
//
// API:
//   httpd_start(http_port, https_port) -> 0 | err (a port of 0 is skipped;
//       -EBUSY when already started, -ENOMEM, tcp_listen errors; HTTPS
//       starts serving once the TLS identity is available)
//   httpd_stat(k) -> count | -22: 0 HTTP requests, 1 HTTPS requests, 2 TLS
//       handshakes completed, 3 TLS handshakes failed, 4 WebSocket
//       messages echoed, 5 bad requests
//   http_get(host, port, path, out, cap, timeout_ns, tls_cfg, info) -> len | err
//
// Records in guest/layout/httpd.mlir: the connection state (@httpd_io:
// socket, TLS, buffers, output queue, the phase and its progress, the
// request and response being served, the idle timer) and the listener.
//
// Costs: O(bytes) per request: a head is parsed in the transport's view
// (copied only when staged), content copied once from the view into the
// content buffer (chunked: decoded into the staging buffer, then copied
// once), plain responses built in the output queue; per WebSocket
// message one copy from the view into the
// message buffer, unmasked in place; O(1) per accept and per wake-up.
module {
  llvm.mlir.global internal @started(0 : i64) {alignment = 8 : i64} : i64
  // Port of the running plain-HTTP listener (0: none): http_get serves
  // requests to it from our own addresses in-process (http_call).
  llvm.mlir.global internal @http_port_served(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @s_localhost("localhost")
  // Per-CPU counter block (core/pcpuctr.mlir), created on first use.
  llvm.mlir.global internal @stats() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  func.func private @pcpu_ctr_once(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @pcpu_ctr_add(!llvm.ptr, i64, i64)
  func.func private @pcpu_ctr_sum(!llvm.ptr, i64) -> i64
  func.func private @stats_ctr() -> !llvm.ptr {
    %s = llvm.mlir.addressof @stats : !llvm.ptr
    %n = arith.constant 6 : i64
    %c = func.call @pcpu_ctr_once(%s, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    return %c : !llvm.ptr
  }
  llvm.mlir.global internal constant @alpn("\08http/1.1")

  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @rtc_wall_ns() -> i64
  llvm.func @tcp_listen(!llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_accept(!llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_accept_queues(!llvm.ptr) -> i64
  llvm.func @tcp_connect(!llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_send(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_recv(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_recv_view(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @tcp_recv_consume(!llvm.ptr, i64)
  llvm.func @net_connect_name(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @ipa_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @net_addr_is_local(!llvm.ptr) -> i1
  llvm.func @ipa_is4(!llvm.ptr) -> i1
  llvm.func @tcp_close(!llvm.ptr)
  llvm.func @tcp_setopt(!llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_tls_send(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @tcp_tls_recv(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @tls_config_new(i64) -> !llvm.ptr
  llvm.func @tls_config_free(!llvm.ptr)
  llvm.func @tls_config_set_cert(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @tls_config_set_alpn(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @tls_conn_new(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @tls_conn_free(!llvm.ptr)
  llvm.func @tls_handshake(!llvm.ptr) -> i64
  llvm.func @tls_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @tls_read_view(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @tls_read_consume(!llvm.ptr, i64)
  llvm.func @tls_close(!llvm.ptr) -> i64
  llvm.func @tls_conn_hs(!llvm.ptr) -> !llvm.ptr
  llvm.func @tls_hs_suite(!llvm.ptr) -> i64
  llvm.func @tls_hs_group(!llvm.ptr) -> i64
  llvm.func @tls_hs_resumed(!llvm.ptr) -> i64
  llvm.func @tls_hs_peer_cert(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sha256_digest(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @tls_identity_get(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @tls_identity_get_mldsa(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @tcpi_wait(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @wait_signalled(!llvm.ptr) -> i1
  llvm.func @monotonic_ns() -> i64
  func.func private @http_msg_init(!llvm.ptr, i64)
  func.func private @http_msg_parse(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @http_msg_field(!llvm.ptr, i64) -> i64
  func.func private @http_chunk_init(!llvm.ptr)
  func.func private @http_chunk_decode(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @http_chunk_done(!llvm.ptr) -> i1
  func.func private @http_put(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  func.func private @http_put_dec(!llvm.ptr, i64, i64, i64) -> i64
  func.func private @http_end_head(!llvm.ptr, i64, i64) -> i64
  func.func private @http_resp_head(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
  func.func private @http_put_allow(!llvm.ptr, i64, i64, i64) -> i64
  func.func private @http_path_len(!llvm.ptr, i64) -> i64
  func.func private @http_routes_init()
  func.func private @http_dispatch(!llvm.ptr, !llvm.ptr)
  func.func private @http_call(i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @http_resp_init(!llvm.ptr)
  func.func private @http_resp_status(!llvm.ptr, i64)
  func.func private @http_resp_body(!llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @http_resp_release(!llvm.ptr)
  func.func private @ws_handshake_response(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @ws_frame_parse(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  func.func private @ws_frame_next_state(i64, i64, i64) -> i64
  func.func private @ws_mask(!llvm.ptr, i64, i64, i64)
  func.func private @ws_frame_head(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  func.func private @ws_frame_encode(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
  func.func private @ws_close_check(!llvm.ptr, i64) -> i64
  func.func private @utf8_valid(!llvm.ptr, i64) -> i1

  llvm.mlir.global internal constant @ct_html("text/html; charset=utf-8\00")
  llvm.mlir.global internal constant @ct_text("text/plain\00")
  llvm.mlir.global internal constant @ct_octet("application/octet-stream\00")
  llvm.mlir.global internal constant @q_get("GET \00")
  llvm.mlir.global internal constant @q_host(" HTTP/1.1\0D\0AHost: \00")
  llvm.mlir.global internal constant @q_lbr("[")
  llvm.mlir.global internal constant @q_rbr("]")
  llvm.mlir.global internal constant @q_colon(":")
  llvm.mlir.global internal constant @q_tail("\0D\0AUser-Agent: ring0\0D\0AAccept: */*\0D\0AConnection: close\0D\0A\0D\0A\00")
  llvm.mlir.global internal constant @m_idwait("httpd: HTTPS waits for the TLS identity (store, clock, address)\0A\00")
  llvm.mlir.global internal constant @m_idfail("httpd: no TLS identity, HTTPS off, error -\00")
  llvm.mlir.global internal constant @m_accept("httpd: accept failed, error -\00")

  //===-- helpers -------------------------------------------------------===//

  func.func private @sockp(%s: i64) -> !llvm.ptr {
    %p = llvm.inttoptr %s : i64 to !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @count(%k: i64) {
    %c1 = arith.constant 1 : i64
    %g = func.call @stats_ctr() : () -> !llvm.ptr
    func.call @pcpu_ctr_add(%g, %k, %c1) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  // Appends the NUL-terminated string s.
  func.func private @putz(%out: !llvm.ptr, %cap: i64, %pos: i64, %s: !llvm.ptr) -> i64 {
    %n = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
    %r = func.call @http_put(%out, %cap, %pos, %s, %n) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  // Wall-clock seconds for Date, -1 without a UTC clock.
  func.func private @date_s() -> i64 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %g = arith.constant 1000000000 : i64
    %w = llvm.call @rtc_wall_ns() : () -> i64
    %known = arith.cmpi sgt, %w, %c0 : i64
    %s = arith.divsi %w, %g : i64
    %r = arith.select %known, %s, %cm1 : i64
    return %r : i64
  }

  func.func @httpd_stat(%k: i64) -> i64 {
    %c6 = arith.constant 6 : i64
    %einval = arith.constant -22 : i64
    %ok = arith.cmpi ult, %k, %c6 : i64
    %r = scf.if %ok -> (i64) {
      %g = func.call @stats_ctr() : () -> !llvm.ptr
      %v = func.call @pcpu_ctr_sum(%g, %k) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  //===-- connection transport ------------------------------------------===//

  // Queues n bytes for the socket: 0 | -ENOMEM.  The queue grows by
  // doubling and is compacted when it grows.
  func.func private @out_put(%io: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %min = arith.constant 16384 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %len = layout.load %io, @httpd_io::@out_len : !llvm.ptr -> i64
    %cap = layout.load %io, @httpd_io::@out_cap : !llvm.ptr -> i64
    %need = arith.addi %len, %n : i64
    %fits = arith.cmpi ule, %need, %cap : i64
    cf.cond_br %fits, ^copy, ^grow
  ^grow:
    %off = layout.load %io, @httpd_io::@out_off : !llvm.ptr -> i64
    %old = layout.load %io, @httpd_io::@out : !llvm.ptr -> !llvm.ptr
    %live = arith.subi %len, %off : i64
    %need2 = arith.addi %live, %n : i64
    %dbl = arith.muli %cap, %c2 : i64
    %c0a = arith.maxui %dbl, %min : i64
    %ncap = arith.maxui %c0a, %need2 : i64
    %nb = llvm.call @alloc(%ncap) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %nb, %null : !llvm.ptr
    cf.cond_br %oom, ^ret(%enomem : i64), ^move
  ^move:
    %src = llvm.getelementptr %old[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m = llvm.call @memcpy(%nb, %src, %live) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @free(%old) : (!llvm.ptr) -> ()
    layout.store %nb, %io, @httpd_io::@out : !llvm.ptr, !llvm.ptr
    layout.store %ncap, %io, @httpd_io::@out_cap : i64, !llvm.ptr
    layout.store %live, %io, @httpd_io::@out_len : i64, !llvm.ptr
    layout.store %c0, %io, @httpd_io::@out_off : i64, !llvm.ptr
    cf.br ^copy
  ^copy:
    %buf = layout.load %io, @httpd_io::@out : !llvm.ptr -> !llvm.ptr
    %l2 = layout.load %io, @httpd_io::@out_len : !llvm.ptr -> i64
    %dst = llvm.getelementptr %buf[%l2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x = llvm.call @memcpy(%dst, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %nl = arith.addi %l2, %n : i64
    layout.store %nl, %io, @httpd_io::@out_len : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func private @out_pending(%io: !llvm.ptr) -> i1 {
    %len = layout.load %io, @httpd_io::@out_len : !llvm.ptr -> i64
    %off = layout.load %io, @httpd_io::@out_off : !llvm.ptr -> i64
    %p = arith.cmpi ne, %len, %off : i64
    return %p : i1
  }

  // Sends queued bytes without blocking: 0 all sent | -EAGAIN (the
  // socket's send buffer is full) | error.
  func.func private @drain(%io: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %eagain = arith.constant -11 : i64
    %sock = layout.load %io, @httpd_io::@sock : !llvm.ptr -> i64
    %sp = func.call @sockp(%sock) : (i64) -> !llvm.ptr
    %buf = layout.load %io, @httpd_io::@out : !llvm.ptr -> !llvm.ptr
    %len = layout.load %io, @httpd_io::@out_len : !llvm.ptr -> i64
    cf.br ^loop
  ^loop:
    %off = layout.load %io, @httpd_io::@out_off : !llvm.ptr -> i64
    %done = arith.cmpi eq, %off, %len : i64
    cf.cond_br %done, ^empty, ^send
  ^empty:
    layout.store %c0, %io, @httpd_io::@out_len : i64, !llvm.ptr
    layout.store %c0, %io, @httpd_io::@out_off : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^send:
    %p = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %left = arith.subi %len, %off : i64
    %r = llvm.call @tcp_send(%sp, %p, %left, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %some = arith.cmpi sgt, %r, %c0 : i64
    %zero = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %some, ^advance(%r : i64), ^stuck
  ^advance(%k: i64):
    %no = arith.addi %off, %k : i64
    layout.store %no, %io, @httpd_io::@out_off : i64, !llvm.ptr
    cf.br ^loop
  ^stuck:
    %e = arith.select %zero, %eagain, %r : i64
    cf.br ^ret(%e : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // TLS transport of a server connection (tctx = io): records go to the
  // output queue, input is read without blocking (-EAGAIN when none).
  func.func private @tls_out(%io: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %r = func.call @out_put(%io, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %r, %c0 : i64
    %v = arith.select %bad, %r, %n : i64
    return %v : i64
  }
  func.func private @tls_in(%io: !llvm.ptr, %buf: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %sock = layout.load %io, @httpd_io::@sock : !llvm.ptr -> i64
    %sp = func.call @sockp(%sock) : (i64) -> !llvm.ptr
    %r = llvm.call @tcp_recv(%sp, %buf, %cap, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  func.func private @staging(%io: !llvm.ptr) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %tx = layout.load %io, @httpd_io::@tx : !llvm.ptr -> !llvm.ptr
    %out = layout.load %io, @httpd_io::@out : !llvm.ptr -> !llvm.ptr
    %plain = llvm.icmp "eq" %tx, %null : !llvm.ptr
    %buf = arith.select %plain, %out, %tx : !llvm.ptr
    return %buf : !llvm.ptr
  }

  // Queues n bytes of the HTTP stream (through TLS for HTTPS): 0 | error.
  func.func private @io_send(%io: !llvm.ptr, %buf: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %https = layout.load %io, @httpd_io::@https : !llvm.ptr -> i64
    %tls = arith.cmpi ne, %https, %c0 : i64
    %r = scf.if %tls -> (i64) {
      %tc = layout.load %io, @httpd_io::@tc : !llvm.ptr -> !llvm.ptr
      %w = llvm.call @tls_write(%tc, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %bad = arith.cmpi slt, %w, %c0 : i64
      %v = arith.select %bad, %w, %c0 : i64
      scf.yield %v : i64
    } else {
      %out = layout.load %io, @httpd_io::@out : !llvm.ptr -> !llvm.ptr
      %direct = llvm.icmp "eq" %buf, %out : !llvm.ptr
      %v = scf.if %direct -> (i64) {
        layout.store %n, %io, @httpd_io::@out_len : i64, !llvm.ptr
        scf.yield %c0 : i64
      } else {
        %queued = func.call @out_put(%io, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %queued : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }

  // The transport's next received bytes in place, without blocking: the
  // first piece of the TCP receive ring's readable bytes (tcp_recv_view)
  // or, for HTTPS, the unread plaintext of the current TLS record, which
  // was decrypted in place (tls_read_view).  Returns (pointer, n > 0), or
  // (null, 0 end of stream | -EAGAIN | error).
  func.func private @tr_view(%io: !llvm.ptr) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %https = layout.load %io, @httpd_io::@https : !llvm.ptr -> i64
    %tls = arith.cmpi ne, %https, %c0 : i64
    %r:2 = scf.if %tls -> (!llvm.ptr, i64) {
      %tc = layout.load %io, @httpd_io::@tc : !llvm.ptr -> !llvm.ptr
      %pp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %n = llvm.call @tls_read_view(%tc, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
      %got = arith.cmpi sgt, %n, %c0 : i64
      %v = scf.if %got -> (!llvm.ptr) {
        %x = llvm.load %pp : !llvm.ptr -> !llvm.ptr
        scf.yield %x : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      scf.yield %v, %n : !llvm.ptr, i64
    } else {
      %sock = layout.load %io, @httpd_io::@sock : !llvm.ptr -> i64
      %sp = func.call @sockp(%sock) : (i64) -> !llvm.ptr
      %sgb = layout.size @sg
      %two = arith.constant 2 : i64
      %sgn = arith.muli %sgb, %two : i64
      %sg = llvm.alloca %sgn x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %n = llvm.call @tcp_recv_view(%sp, %sg, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %got = arith.cmpi sgt, %n, %c0 : i64
      %v:2 = scf.if %got -> (!llvm.ptr, i64) {
        %a = layout.load %sg, @sg::@addr : !llvm.ptr -> i64
        %l = layout.load %sg, @sg::@len : !llvm.ptr -> i64
        %x = llvm.inttoptr %a : i64 to !llvm.ptr
        scf.yield %x, %l : !llvm.ptr, i64
      } else {
        scf.yield %null, %n : !llvm.ptr, i64
      }
      scf.yield %v#0, %v#1 : !llvm.ptr, i64
    }
    return %r#0, %r#1 : !llvm.ptr, i64
  }

  // Releases the first k bytes of the transport's view.
  func.func private @tr_consume(%io: !llvm.ptr, %k: i64) {
    %c0 = arith.constant 0 : i64
    %https = layout.load %io, @httpd_io::@https : !llvm.ptr -> i64
    %tls = arith.cmpi ne, %https, %c0 : i64
    scf.if %tls {
      %tc = layout.load %io, @httpd_io::@tc : !llvm.ptr -> !llvm.ptr
      llvm.call @tls_read_consume(%tc, %k) : (!llvm.ptr, i64) -> ()
    } else {
      %sock = layout.load %io, @httpd_io::@sock : !llvm.ptr -> i64
      %sp = func.call @sockp(%sock) : (i64) -> !llvm.ptr
      llvm.call @tcp_recv_consume(%sp, %k) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // The input a step parses in place: the staged bytes of the receive
  // buffer while it holds any, else the transport's view (tr_view).
  func.func private @in_view(%io: !llvm.ptr) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %len = layout.load %io, @httpd_io::@rx_len : !llvm.ptr -> i64
    %staged = arith.cmpi sgt, %len, %c0 : i64
    %r:2 = scf.if %staged -> (!llvm.ptr, i64) {
      %rx = layout.load %io, @httpd_io::@rx : !llvm.ptr -> !llvm.ptr
      scf.yield %rx, %len : !llvm.ptr, i64
    } else {
      %v:2 = func.call @tr_view(%io) : (!llvm.ptr) -> (!llvm.ptr, i64)
      scf.yield %v#0, %v#1 : !llvm.ptr, i64
    }
    return %r#0, %r#1 : !llvm.ptr, i64
  }

  // Consumes the first k bytes of what in_view returned.
  func.func private @in_take(%io: !llvm.ptr, %k: i64) {
    %c0 = arith.constant 0 : i64
    %len = layout.load %io, @httpd_io::@rx_len : !llvm.ptr -> i64
    %staged = arith.cmpi sgt, %len, %c0 : i64
    scf.if %staged {
      func.call @rx_consume(%io, %k) : (!llvm.ptr, i64) -> ()
    } else {
      func.call @tr_consume(%io, %k) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // A step's result when in_view had no bytes (n <= 0): eof_code at the
  // end of the stream, else n (-EAGAIN or an error).
  func.func private @no_input(%n: i64, %eof_code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %eof = arith.cmpi eq, %n, %c0 : i64
    %r = arith.select %eof, %eof_code, %n : i64
    return %r : i64
  }

  // Stages more input for a step whose syntax unit (a request head, a
  // chunk-size line, a WebSocket frame header or control frame) is not
  // complete in what in_view returned: the transport's next view is
  // appended to the receive buffer and released.  Returns 0 progress |
  // eof_code at the end of the stream | -EAGAIN | -ENOBUFS (buffer full) |
  // error.
  func.func private @more(%io: !llvm.ptr, %eof_code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %rxcap = arith.constant 32768 : i64
    %enobufs = arith.constant -105 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %old = layout.load %io, @httpd_io::@rx : !llvm.ptr -> !llvm.ptr
    %missing = llvm.icmp "eq" %old, %null : !llvm.ptr
    %rx = scf.if %missing -> (!llvm.ptr) {
      %buf = llvm.call @alloc(%rxcap) : (i64) -> !llvm.ptr
      layout.store %buf, %io, @httpd_io::@rx : !llvm.ptr, !llvm.ptr
      scf.yield %buf : !llvm.ptr
    } else {
      scf.yield %old : !llvm.ptr
    }
    %oom = llvm.icmp "eq" %rx, %null : !llvm.ptr
    cf.cond_br %oom, ^oom, ^append
  ^oom:
    %enomem = arith.constant -12 : i64
    return %enomem : i64
  ^append:
    %len = layout.load %io, @httpd_io::@rx_len : !llvm.ptr -> i64
    %room = arith.subi %rxcap, %len : i64
    %full = arith.cmpi eq, %room, %c0 : i64
    %r = scf.if %full -> (i64) {
      scf.yield %enobufs : i64
    } else {
      %v:2 = func.call @tr_view(%io) : (!llvm.ptr) -> (!llvm.ptr, i64)
      %got = arith.cmpi sgt, %v#1, %c0 : i64
      %x = scf.if %got -> (i64) {
        %k = arith.minui %v#1, %room : i64
        %dst = llvm.getelementptr %rx[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %m = llvm.call @memcpy(%dst, %v#0, %k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        func.call @tr_consume(%io, %k) : (!llvm.ptr, i64) -> ()
        %nl = arith.addi %len, %k : i64
        layout.store %nl, %io, @httpd_io::@rx_len : i64, !llvm.ptr
        scf.yield %c0 : i64
      } else {
        %e = func.call @no_input(%v#1, %eof_code) : (i64, i64) -> i64
        scf.yield %e : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Drops the first k staged bytes.
  func.func private @rx_consume(%io: !llvm.ptr, %k: i64) {
    %rx = layout.load %io, @httpd_io::@rx : !llvm.ptr -> !llvm.ptr
    %len = layout.load %io, @httpd_io::@rx_len : !llvm.ptr -> i64
    %rest = arith.subi %len, %k : i64
    %src = llvm.getelementptr %rx[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %c0 = arith.constant 0 : i64
    %left = arith.cmpi sgt, %rest, %c0 : i64
    scf.if %left {
      %m = llvm.call @memmove(%rx, %src, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    layout.store %rest, %io, @httpd_io::@rx_len : i64, !llvm.ptr
    return
  }

  //===-- HTTP ----------------------------------------------------------===//

  // Content-type string for an HTTP_CT_* code.
  func.func private @ctype_str(%ct: i64) -> !llvm.ptr {
    %html = llvm.mlir.addressof @ct_html : !llvm.ptr
    %octet = llvm.mlir.addressof @ct_octet : !llvm.ptr
    %text = llvm.mlir.addressof @ct_text : !llvm.ptr
    %khtml = layout.constant @HTTP_CT_HTML
    %koctet = layout.constant @HTTP_CT_OCTET
    %ishtml = arith.cmpi eq, %ct, %khtml : i64
    %isoctet = arith.cmpi eq, %ct, %koctet : i64
    %a = arith.select %isoctet, %octet, %text : !llvm.ptr
    %r = arith.select %ishtml, %html, %a : !llvm.ptr
    return %r : !llvm.ptr
  }

  // Starts the response in io's @http_resp: queues the head and the
  // first body bytes (none for head_only): 0 | error.
  func.func private @respond(%io: !llvm.ptr, %ka: i64, %head_only: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c405 = arith.constant 405 : i64
    %cap = arith.constant 16384 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    layout.store %c2, %io, @httpd_io::@phase : i64, !llvm.ptr
    %tx = func.call @staging(%io) : (!llvm.ptr) -> !llvm.ptr
    %resp = layout.addr %io, @httpd_io::@resp : !llvm.ptr
    %status = layout.load %resp, @http_resp::@status : !llvm.ptr -> i64
    %ct = layout.load %resp, @http_resp::@ctype : !llvm.ptr -> i64
    %blen = layout.load %resp, @http_resp::@length : !llvm.ptr -> i64
    %allow = layout.load %resp, @http_resp::@allow : !llvm.ptr -> i64
    %extra = layout.load %resp, @http_resp::@hdrs : !llvm.ptr -> !llvm.ptr
    %ctype = func.call @ctype_str(%ct) : (i64) -> !llvm.ptr
    %ctl = llvm.call @strlen(%ctype) : (!llvm.ptr) -> i64
    %date = func.call @date_s() : () -> i64
    %n0 = func.call @http_resp_head(%tx, %cap, %status, %ctype, %ctl, %blen, %ka, %date) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    // Extra field lines go before the empty line that ends the head.
    %is405 = arith.cmpi eq, %status, %c405 : i64
    %noextra = llvm.icmp "eq" %extra, %null : !llvm.ptr
    %t = arith.constant true
    %hasextra = arith.xori %noextra, %t : i1
    %anyx = arith.ori %is405, %hasextra : i1
    %failed0 = arith.cmpi slt, %n0, %c0 : i64
    %ok0 = arith.xori %failed0, %t : i1
    %insert = arith.andi %anyx, %ok0 : i1
    %n1 = scf.if %insert -> (i64) {
      %at = arith.subi %n0, %c2 : i64
      %a1 = scf.if %is405 -> (i64) {
        %x = func.call @http_put_allow(%tx, %cap, %at, %allow) : (!llvm.ptr, i64, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %at : i64
      }
      %a2 = scf.if %hasextra -> (i64) {
        %x = func.call @putz(%tx, %cap, %a1, %extra) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %a1 : i64
      }
      %f = func.call @http_end_head(%tx, %cap, %a2) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %f : i64
    } else {
      scf.yield %n0 : i64
    }
    %headbad = arith.cmpi slt, %n1, %c0 : i64
    cf.cond_br %headbad, ^ret(%n1 : i64), ^queue
  ^queue:
    %send = arith.select %head_only, %c0, %blen : i64
    layout.store %ka, %io, @httpd_io::@ka : i64, !llvm.ptr
    layout.store %c0, %io, @httpd_io::@sent : i64, !llvm.ptr
    layout.store %send, %io, @httpd_io::@send_len : i64, !llvm.ptr
    %s = func.call @body_step(%io, %n1) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%s : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // A response that is only a status (text/plain reason phrase).
  func.func private @send_status(%io: !llvm.ptr, %status: i64, %ka: i64) -> i64 {
    %false = arith.constant false
    %resp = layout.addr %io, @httpd_io::@resp : !llvm.ptr
    func.call @http_resp_init(%resp) : (!llvm.ptr) -> ()
    func.call @http_resp_status(%resp, %status) : (!llvm.ptr, i64) -> ()
    %r = func.call @respond(%io, %ka, %false) : (!llvm.ptr, i64, i1) -> i64
    return %r : i64
  }

  // Phase 2: queues the next 16 KiB of the response body, pulled through
  // http_resp_body; once all is queued, releases the response and goes
  // back to phase 0 (or closes).  0 | error.
  func.func private @body_step(%io: !llvm.ptr, %prefix: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cap = arith.constant 16384 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tx = func.call @staging(%io) : (!llvm.ptr) -> !llvm.ptr
    %resp = layout.addr %io, @httpd_io::@resp : !llvm.ptr
    %sent = layout.load %io, @httpd_io::@sent : !llvm.ptr -> i64
    %total = layout.load %io, @httpd_io::@send_len : !llvm.ptr -> i64
    %left = arith.subi %total, %sent : i64
    %room = arith.subi %cap, %prefix : i64
    %k = arith.minui %left, %room : i64
    %some = arith.cmpi ugt, %k, %c0 : i64
    scf.if %some {
      %dst = llvm.getelementptr %tx[%prefix] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @http_resp_body(%resp, %sent, %dst, %k) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    %n = arith.addi %prefix, %k : i64
    %s = func.call @io_send(%io, %tx, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ns = arith.addi %sent, %k : i64
    %done = arith.cmpi eq, %ns, %total : i64
    cf.cond_br %done, ^finished, ^later
  ^later:
    layout.store %ns, %io, @httpd_io::@sent : i64, !llvm.ptr
    return %s : i64
  ^finished:
    func.call @http_resp_release(%resp) : (!llvm.ptr) -> ()
    %pc = layout.load %io, @httpd_io::@path : !llvm.ptr -> !llvm.ptr
    %copied = llvm.icmp "ne" %pc, %null : !llvm.ptr
    scf.if %copied {
      llvm.call @free(%pc) : (!llvm.ptr) -> ()
      layout.store %null, %io, @httpd_io::@path : !llvm.ptr, !llvm.ptr
    }
    layout.store %c0, %io, @httpd_io::@phase : i64, !llvm.ptr
    %m = layout.load %io, @httpd_io::@msg : !llvm.ptr -> !llvm.ptr
    func.call @http_msg_init(%m, %c0) : (!llvm.ptr, i64) -> ()
    %ka = layout.load %io, @httpd_io::@ka : !llvm.ptr -> i64
    %close = arith.cmpi eq, %ka, %c0 : i64
    scf.if %close {
      layout.store %c1, %io, @httpd_io::@closing : i64, !llvm.ptr
    }
    return %s : i64
  }

  // Appends n received content bytes from src to the request content
  // buffer while it has room; got = content bytes seen before.
  func.func private @store_content(%io: !llvm.ptr, %got: i64, %src: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %max = layout.constant @HTTP_BODY_MAX
    %body = layout.load %io, @httpd_io::@body : !llvm.ptr -> !llvm.ptr
    %room0 = arith.subi %max, %got : i64
    %room = arith.maxsi %room0, %c0 : i64
    %k = arith.minsi %room, %n : i64
    %some = arith.cmpi sgt, %k, %c0 : i64
    scf.if %some {
      %dst = llvm.getelementptr %body[%got] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.call @memcpy(%dst, %src, %k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return
  }

  // The handler has run: a WebSocket upgrade sends 101 and enters phase
  // 3, anything else starts the response.  0 | error.
  func.func private @after_dispatch(%io: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c400 = arith.constant 400 : i64
    %c501 = arith.constant 501 : i64
    %txcap = arith.constant 16384 : i64
    %wsidle = arith.constant 300000000000 : i64
    %resp = layout.addr %io, @httpd_io::@resp : !llvm.ptr
    %up = layout.load %resp, @http_resp::@upgrade : !llvm.ptr -> i64
    %isup = arith.cmpi ne, %up, %c0 : i64
    cf.cond_br %isup, ^upgrade, ^reply
  ^upgrade:
    %tx = func.call @staging(%io) : (!llvm.ptr) -> !llvm.ptr
    %acc = layout.addr %resp, @http_resp::@ws_accept : !llvm.ptr
    %un = func.call @ws_handshake_response(%tx, %txcap, %acc) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    func.call @http_resp_release(%resp) : (!llvm.ptr) -> ()
    %unbad = arith.cmpi slt, %un, %c0 : i64
    cf.cond_br %unbad, ^ret(%un : i64), ^upsend
  ^upsend:
    %us = func.call @io_send(%io, %tx, %un) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    layout.store %c3, %io, @httpd_io::@phase : i64, !llvm.ptr
    layout.store %wsidle, %io, @httpd_io::@idle : i64, !llvm.ptr
    cf.br ^ret(%us : i64)
  ^reply:
    // 400 (a refused WebSocket handshake) and 501 close the connection.
    %ka = layout.load %io, @httpd_io::@ka : !llvm.ptr -> i64
    %ho = layout.load %io, @httpd_io::@head_only : !llvm.ptr -> i64
    %head_only = arith.cmpi ne, %ho, %c0 : i64
    %status = layout.load %resp, @http_resp::@status : !llvm.ptr -> i64
    %is400 = arith.cmpi eq, %status, %c400 : i64
    %is501 = arith.cmpi eq, %status, %c501 : i64
    %closes = arith.ori %is400, %is501 : i1
    %rka = arith.select %closes, %c0, %ka : i64
    %sr = func.call @respond(%io, %rka, %head_only) : (!llvm.ptr, i64, i1) -> i64
    cf.br ^ret(%sr : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // A request the parser rejected (code = -status): counted, answered,
  // then the connection closes.
  func.func private @bad_request(%io: !llvm.ptr, %e: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c5 = arith.constant 5 : i64
    func.call @count(%c5) : (i64) -> ()
    %st = arith.subi %c0, %e : i64
    %r = func.call @send_status(%io, %st, %c0) : (!llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  // Phase 0: parses the next request head from the receive buffer.  A
  // request without content is dispatched with its head still in the
  // buffer (the WebSocket handshake reads its fields); one with content
  // keeps a copy of its path and enters phase 1.  0 | 1 end of stream |
  // -EAGAIN | error.
  func.func private @head_step(%io: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c501 = arith.constant 501 : i64
    %e400 = arith.constant -400 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %m = layout.load %io, @httpd_io::@msg : !llvm.ptr -> !llvm.ptr
    %https = layout.load %io, @httpd_io::@https : !llvm.ptr -> i64
    %req = layout.addr %io, @httpd_io::@req : !llvm.ptr
    %resp = layout.addr %io, @httpd_io::@resp : !llvm.ptr
    %proto = layout.constant @HTTP_PROTO_1
    %bodymax = layout.constant @HTTP_BODY_MAX
    // The head is parsed where it lies: in the transport's view, or in the
    // receive buffer once it had to be staged there (it arrived in pieces
    // or across the TCP ring's wrap).  The staged bytes are the view's, at
    // the same offsets, so the message (initialised when phase 0 began)
    // resumes its scan where the previous step stopped: a head arriving in
    // k pieces costs O(head) in total, not O(k * head).
    %rx, %rxlen = func.call @in_view(%io) : (!llvm.ptr) -> (!llvm.ptr, i64)
    %have = arith.cmpi sgt, %rxlen, %c0 : i64
    cf.cond_br %have, ^parse, ^none
  ^none:
    %noin = func.call @no_input(%rxlen, %c1) : (i64, i64) -> i64
    cf.br ^ret(%noin : i64)
  ^parse:
    %r = func.call @http_msg_parse(%m, %rx, %rxlen) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %rneg = arith.cmpi slt, %r, %c0 : i64
    %rzero = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %rneg, ^bad(%r : i64), ^parsed
  ^parsed:
    cf.cond_br %rzero, ^fill, ^got
  ^fill:
    %n = func.call @more(%io, %c1) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%n : i64)
  ^bad(%e: i64):
    %br = func.call @bad_request(%io, %e) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%br : i64)
  ^got:
    func.call @count(%https) : (i64) -> ()
    %method = func.call @http_msg_field(%m, %c1) : (!llvm.ptr, i64) -> i64
    %mode = func.call @http_msg_field(%m, %c3) : (!llvm.ptr, i64) -> i64
    %cl = func.call @http_msg_field(%m, %c4) : (!llvm.ptr, i64) -> i64
    %ka = func.call @http_msg_field(%m, %c5) : (!llvm.ptr, i64) -> i64
    %toff = func.call @http_msg_field(%m, %c8) : (!llvm.ptr, i64) -> i64
    %tlen = func.call @http_msg_field(%m, %c9) : (!llvm.ptr, i64) -> i64
    %tp = llvm.getelementptr %rx[%toff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %plen = func.call @http_path_len(%tp, %tlen) : (!llvm.ptr, i64) -> i64
    %head_only = arith.cmpi eq, %method, %c2 : i64
    %ho = arith.extui %head_only : i1 to i64
    layout.store %ka, %io, @httpd_io::@ka : i64, !llvm.ptr
    layout.store %ho, %io, @httpd_io::@head_only : i64, !llvm.ptr
    %unknown = arith.cmpi eq, %method, %c0 : i64
    cf.cond_br %unknown, ^notimpl, ^request
  ^notimpl:
    %ni = func.call @send_status(%io, %c501, %c0) : (!llvm.ptr, i64, i64) -> i64
    cf.br ^ret(%ni : i64)
  ^request:
    layout.store %proto, %req, @http_req::@proto : i64, !llvm.ptr
    layout.store %method, %req, @http_req::@method : i64, !llvm.ptr
    layout.store %plen, %req, @http_req::@path_len : i64, !llvm.ptr
    %nobody = arith.cmpi eq, %mode, %c0 : i64
    cf.cond_br %nobody, ^inplace, ^content
  ^inplace:
    layout.store %tp, %req, @http_req::@path : !llvm.ptr, !llvm.ptr
    layout.store %null, %req, @http_req::@body : !llvm.ptr, !llvm.ptr
    layout.store %c0, %req, @http_req::@body_len : i64, !llvm.ptr
    layout.store %m, %req, @http_req::@msg : !llvm.ptr, !llvm.ptr
    layout.store %rx, %req, @http_req::@head : !llvm.ptr, !llvm.ptr
    func.call @http_dispatch(%req, %resp) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @in_take(%io, %r) : (!llvm.ptr, i64) -> ()
    %ad = func.call @after_dispatch(%io) : (!llvm.ptr) -> i64
    cf.br ^ret(%ad : i64)
  ^content:
    %ismode1 = arith.cmpi eq, %mode, %c1 : i64
    %ismode2 = arith.cmpi eq, %mode, %c2 : i64
    %known = arith.ori %ismode1, %ismode2 : i1
    cf.cond_br %known, ^alloc, ^bad(%e400 : i64)
  ^alloc:
    // Reading the content moves the receive buffer: keep a copy of the
    // path, and the content (up to HTTP_BODY_MAX) in the content buffer.
    %b0 = layout.load %io, @httpd_io::@body : !llvm.ptr -> !llvm.ptr
    %nob = llvm.icmp "eq" %b0, %null : !llvm.ptr
    scf.if %nob {
      %nb = llvm.call @alloc(%bodymax) : (i64) -> !llvm.ptr
      layout.store %nb, %io, @httpd_io::@body : !llvm.ptr, !llvm.ptr
    }
    %body = layout.load %io, @httpd_io::@body : !llvm.ptr -> !llvm.ptr
    %pc = llvm.call @alloc(%plen) : (i64) -> !llvm.ptr
    %nobody2 = llvm.icmp "eq" %body, %null : !llvm.ptr
    %nopc = llvm.icmp "eq" %pc, %null : !llvm.ptr
    %oom = arith.ori %nobody2, %nopc : i1
    cf.cond_br %oom, ^oom(%pc : !llvm.ptr), ^copy
  ^oom(%fp: !llvm.ptr):
    llvm.call @free(%fp) : (!llvm.ptr) -> ()
    cf.br ^ret(%enomem : i64)
  ^copy:
    %pcx = llvm.call @memcpy(%pc, %tp, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %pc, %io, @httpd_io::@path : !llvm.ptr, !llvm.ptr
    layout.store %mode, %io, @httpd_io::@mode : i64, !llvm.ptr
    layout.store %cl, %io, @httpd_io::@clen : i64, !llvm.ptr
    layout.store %c0, %io, @httpd_io::@got : i64, !llvm.ptr
    scf.if %ismode2 {
      %cs = layout.addr %io, @httpd_io::@chunk : !llvm.ptr
      func.call @http_chunk_init(%cs) : (!llvm.ptr) -> ()
    }
    func.call @in_take(%io, %r) : (!llvm.ptr, i64) -> ()
    layout.store %c1, %io, @httpd_io::@phase : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // The content is complete (blen bytes): 413 over HTTP_BODY_MAX, else
  // dispatch.  0 | error.
  func.func private @content_done(%io: !llvm.ptr, %blen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c413 = arith.constant 413 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bodymax = layout.constant @HTTP_BODY_MAX
    %large = arith.cmpi sgt, %blen, %bodymax : i64
    cf.cond_br %large, ^toolarge, ^dispatch
  ^toolarge:
    %ka = layout.load %io, @httpd_io::@ka : !llvm.ptr -> i64
    %tl = func.call @send_status(%io, %c413, %ka) : (!llvm.ptr, i64, i64) -> i64
    cf.br ^ret(%tl : i64)
  ^dispatch:
    %req = layout.addr %io, @httpd_io::@req : !llvm.ptr
    %resp = layout.addr %io, @httpd_io::@resp : !llvm.ptr
    %pc = layout.load %io, @httpd_io::@path : !llvm.ptr -> !llvm.ptr
    %body = layout.load %io, @httpd_io::@body : !llvm.ptr -> !llvm.ptr
    layout.store %pc, %req, @http_req::@path : !llvm.ptr, !llvm.ptr
    layout.store %body, %req, @http_req::@body : !llvm.ptr, !llvm.ptr
    layout.store %blen, %req, @http_req::@body_len : i64, !llvm.ptr
    layout.store %null, %req, @http_req::@msg : !llvm.ptr, !llvm.ptr
    layout.store %null, %req, @http_req::@head : !llvm.ptr, !llvm.ptr
    func.call @http_dispatch(%req, %resp) : (!llvm.ptr, !llvm.ptr) -> ()
    %ad = func.call @after_dispatch(%io) : (!llvm.ptr) -> i64
    cf.br ^ret(%ad : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Phase 1: collects Content-Length or chunked content from the input
  // (in_view), keeping the first HTTP_BODY_MAX bytes (more is read and
  // discarded).  0 | -EAGAIN | error (-EPROTO when the stream ends early).
  func.func private @content_step(%io: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %txcap = arith.constant 16384 : i64
    %eproto = arith.constant -71 : i64
    %e400 = arith.constant -400 : i64
    %got = layout.load %io, @httpd_io::@got : !llvm.ptr -> i64
    %mode = layout.load %io, @httpd_io::@mode : !llvm.ptr -> i64
    // Content comes straight from the transport's view (or the staged
    // bytes left after the head) into the content buffer.
    %rx, %len = func.call @in_view(%io) : (!llvm.ptr) -> (!llvm.ptr, i64)
    %empty = arith.cmpi sle, %len, %c0 : i64
    %islen = arith.cmpi eq, %mode, %c1 : i64
    cf.cond_br %islen, ^length, ^chunked
  ^length:
    %cl = layout.load %io, @httpd_io::@clen : !llvm.ptr -> i64
    %left = arith.subi %cl, %got : i64
    %done = arith.cmpi eq, %left, %c0 : i64
    cf.cond_br %done, ^finish(%cl : i64), ^ltake
  ^ltake:
    cf.cond_br %empty, ^fill, ^lcopy
  ^lcopy:
    %take = arith.minui %len, %left : i64
    func.call @store_content(%io, %got, %rx, %take) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @in_take(%io, %take) : (!llvm.ptr, i64) -> ()
    %g1 = arith.addi %got, %take : i64
    layout.store %g1, %io, @httpd_io::@got : i64, !llvm.ptr
    %complete = arith.cmpi eq, %g1, %cl : i64
    cf.cond_br %complete, ^finish(%cl : i64), ^ret(%c0 : i64)
  ^chunked:
    %cs = layout.addr %io, @httpd_io::@chunk : !llvm.ptr
    cf.cond_br %empty, ^fill, ^decode
  ^decode:
    %tx = func.call @staging(%io) : (!llvm.ptr) -> !llvm.ptr
    %used = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %used : i64, !llvm.ptr
    %d = func.call @http_chunk_decode(%cs, %rx, %len, %tx, %txcap, %used) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %dbad = arith.cmpi slt, %d, %c0 : i64
    cf.cond_br %dbad, ^derr(%d : i64), ^stored
  ^derr(%de: i64):
    %is400 = arith.cmpi eq, %de, %e400 : i64
    cf.cond_br %is400, ^bad, ^ret(%de : i64)
  ^bad:
    %br = func.call @bad_request(%io, %e400) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%br : i64)
  ^stored:
    func.call @store_content(%io, %got, %tx, %d) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %u = llvm.load %used : !llvm.ptr -> i64
    func.call @in_take(%io, %u) : (!llvm.ptr, i64) -> ()
    %g2 = arith.addi %got, %d : i64
    layout.store %g2, %io, @httpd_io::@got : i64, !llvm.ptr
    %cdone = func.call @http_chunk_done(%cs) : (!llvm.ptr) -> i1
    cf.cond_br %cdone, ^finish(%g2 : i64), ^progress
  ^progress:
    // No progress: the decoder needs more input.
    %nod = arith.cmpi eq, %d, %c0 : i64
    %nou = arith.cmpi eq, %u, %c0 : i64
    %stall = arith.andi %nod, %nou : i1
    cf.cond_br %stall, ^stage, ^ret(%c0 : i64)
  ^stage:
    %n = func.call @more(%io, %eproto) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%n : i64)
  ^fill:
    %ni = func.call @no_input(%len, %eproto) : (i64, i64) -> i64
    cf.br ^ret(%ni : i64)
  ^finish(%blen: i64):
    %f = func.call @content_done(%io, %blen) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%f : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  //===-- WebSocket echo ------------------------------------------------===//

  // Queues one unmasked control frame (payload <= 125 bytes).
  func.func private @ws_control(%io: !llvm.ptr, %op: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c144 = arith.constant 144 : i64
    %buf = llvm.alloca %c144 x i8 : (i64) -> !llvm.ptr
    %len = func.call @ws_frame_encode(%buf, %c144, %c1, %op, %p, %n, %c0) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    %r = func.call @io_send(%io, %buf, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // Close frame with a status code (section 5.5.1); ends the session.
  // e: -1002 / -1007 from the parsers, or a positive close code.
  func.func private @ws_fail(%io: !llvm.ptr, %e: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %eneg = arith.cmpi slt, %e, %c0 : i64
    %ne = arith.subi %c0, %e : i64
    %code = arith.select %eneg, %ne, %e : i64
    %p = llvm.alloca %c2 x i8 : (i64) -> !llvm.ptr
    %hi = arith.shrui %code, %c8 : i64
    %lo = arith.andi %code, %c255 : i64
    %h8 = arith.trunci %hi : i64 to i8
    %l8 = arith.trunci %lo : i64 to i8
    %p1 = llvm.getelementptr %p[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %h8, %p : i8, !llvm.ptr
    llvm.store %l8, %p1 : i8, !llvm.ptr
    %r = func.call @ws_control(%io, %c8, %p, %c2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    layout.store %c1, %io, @httpd_io::@closing : i64, !llvm.ptr
    return %r : i64
  }

  // A data frame's payload is complete: unmask it and, at the end of a
  // message, validate and echo the message.  0 | error.
  func.func private @ws_frame_done(%io: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c1007 = arith.constant 1007 : i64
    %mb = layout.load %io, @httpd_io::@mb : !llvm.ptr -> !llvm.ptr
    %base = layout.load %io, @httpd_io::@fbase : !llvm.ptr -> i64
    %plen = layout.load %io, @httpd_io::@fplen : !llvm.ptr -> i64
    %key = layout.load %io, @httpd_io::@fkey : !llvm.ptr -> i64
    %ns = layout.load %io, @httpd_io::@fns : !llvm.ptr -> i64
    %msgop = layout.load %io, @httpd_io::@fop : !llvm.ptr -> i64
    %dst = llvm.getelementptr %mb[%base] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @ws_mask(%dst, %plen, %key, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    layout.store %c0, %io, @httpd_io::@in_frame : i64, !llvm.ptr
    %total = arith.addi %base, %plen : i64
    %msgdone = arith.cmpi eq, %ns, %c0 : i64
    cf.cond_br %msgdone, ^message, ^partial
  ^partial:
    layout.store %total, %io, @httpd_io::@mlen : i64, !llvm.ptr
    layout.store %ns, %io, @httpd_io::@wstate : i64, !llvm.ptr
    layout.store %msgop, %io, @httpd_io::@mop : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^message:
    layout.store %c0, %io, @httpd_io::@mlen : i64, !llvm.ptr
    layout.store %c0, %io, @httpd_io::@wstate : i64, !llvm.ptr
    layout.store %c0, %io, @httpd_io::@mop : i64, !llvm.ptr
    // RFC 6455 §8.1: only text messages must be UTF-8; a binary message
    // is not scanned (utf8_valid splits large messages across CPUs).
    %istext = arith.cmpi eq, %msgop, %c1 : i64
    %badtext = scf.if %istext -> (i1) {
      %valid = func.call @utf8_valid(%mb, %total) : (!llvm.ptr, i64) -> i1
      %t = arith.constant true
      %invalid = arith.xori %valid, %t : i1
      scf.yield %invalid : i1
    } else {
      scf.yield %istext : i1
    }
    cf.cond_br %badtext, ^fail, ^echo
  ^fail:
    %fr = func.call @ws_fail(%io, %c1007) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%fr : i64)
  ^echo:
    %hdr = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %ehl = func.call @ws_frame_head(%hdr, %c1, %msgop, %total, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %s1 = func.call @io_send(%io, %hdr, %ehl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %s1bad = arith.cmpi slt, %s1, %c0 : i64
    cf.cond_br %s1bad, ^ret(%s1 : i64), ^echo2
  ^echo2:
    %s2 = func.call @io_send(%io, %mb, %total) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %s2bad = arith.cmpi slt, %s2, %c0 : i64
    cf.cond_br %s2bad, ^ret(%s2 : i64), ^echoed
  ^echoed:
    func.call @count(%c4) : (i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Phase 3, the echo session after the 101 response: one frame header,
  // control frame or piece of data payload per step.  0 | 1 end of
  // stream | -EAGAIN | error.
  func.func private @ws_step(%io: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c1009 = arith.constant 1009 : i64
    %max = arith.constant 1048576 : i64
    %init_cap = arith.constant 65536 : i64
    %enomem = arith.constant -12 : i64
    %eproto = arith.constant -71 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %inf = layout.load %io, @httpd_io::@in_frame : !llvm.ptr -> i64
    %infr = arith.cmpi ne, %inf, %c0 : i64
    cf.cond_br %infr, ^payload, ^frame
  ^payload:
    %plen0 = layout.load %io, @httpd_io::@fplen : !llvm.ptr -> i64
    %fgot = layout.load %io, @httpd_io::@fgot : !llvm.ptr -> i64
    %pleft = arith.subi %plen0, %fgot : i64
    %pdone = arith.cmpi eq, %pleft, %c0 : i64
    cf.cond_br %pdone, ^framedone, ^pdata
  ^framedone:
    %fd = func.call @ws_frame_done(%io) : (!llvm.ptr) -> i64
    cf.br ^ret(%fd : i64)
  ^pdata:
    // Payload bytes go from the transport's view straight into the
    // message buffer.
    %pin, %pinlen = func.call @in_view(%io) : (!llvm.ptr) -> (!llvm.ptr, i64)
    %prx = arith.cmpi sle, %pinlen, %c0 : i64
    cf.cond_br %prx, ^pfill, ^pcopy
  ^pfill:
    %pn = func.call @no_input(%pinlen, %eproto) : (i64, i64) -> i64
    cf.br ^ret(%pn : i64)
  ^pcopy:
    %pmb = layout.load %io, @httpd_io::@mb : !llvm.ptr -> !llvm.ptr
    %pbase = layout.load %io, @httpd_io::@fbase : !llvm.ptr -> i64
    %ptake = arith.minui %pinlen, %pleft : i64
    %pat = arith.addi %pbase, %fgot : i64
    %pdst = llvm.getelementptr %pmb[%pat] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %pcx = llvm.call @memcpy(%pdst, %pin, %ptake) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    func.call @in_take(%io, %ptake) : (!llvm.ptr, i64) -> ()
    %fg1 = arith.addi %fgot, %ptake : i64
    layout.store %fg1, %io, @httpd_io::@fgot : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^frame:
    // Headers and control frames are parsed (and unmasked) in place;
    // when incomplete they are staged (more).
    %f = layout.addr %io, @httpd_io::@wsf : !llvm.ptr
    %rx, %rxin = func.call @in_view(%io) : (!llvm.ptr) -> (!llvm.ptr, i64)
    %rxlen = arith.maxsi %rxin, %c0 : i64
    %hl = func.call @ws_frame_parse(%f, %rx, %rxlen, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %hlneg = arith.cmpi slt, %hl, %c0 : i64
    %hlzero = arith.cmpi eq, %hl, %c0 : i64
    cf.cond_br %hlneg, ^fail(%hl : i64), ^frame2
  ^frame2:
    cf.cond_br %hlzero, ^fill, ^head
  ^fill:
    %n = func.call @more(%io, %c1) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%n : i64)
  ^head:
    %fin = layout.load %f, @ws_frame::@fin : !llvm.ptr -> i64
    %op = layout.load %f, @ws_frame::@opcode : !llvm.ptr -> i64
    %key = layout.load %f, @ws_frame::@key : !llvm.ptr -> i64
    %plen = layout.load %f, @ws_frame::@len : !llvm.ptr -> i64
    %ctl = arith.cmpi uge, %op, %c8 : i64
    cf.cond_br %ctl, ^control, ^data
  ^control:
    %need = arith.addi %hl, %plen : i64
    %have = arith.cmpi uge, %rxlen, %need : i64
    cf.cond_br %have, ^control2, ^fill
  ^control2:
    %cp = llvm.getelementptr %rx[%hl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @ws_mask(%cp, %plen, %key, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    %isclose = arith.cmpi eq, %op, %c8 : i64
    %isping = arith.cmpi eq, %op, %c9 : i64
    cf.cond_br %isclose, ^close, ^control3
  ^control3:
    cf.cond_br %isping, ^ping, ^pong
  ^ping:
    %pr = func.call @ws_control(%io, %c10, %cp, %plen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    func.call @in_take(%io, %need) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%pr : i64)
  ^pong:
    func.call @in_take(%io, %need) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^close:
    %code = func.call @ws_close_check(%cp, %plen) : (!llvm.ptr, i64) -> i64
    %codebad = arith.cmpi slt, %code, %c0 : i64
    cf.cond_br %codebad, ^fail(%code : i64), ^closeecho
  ^closeecho:
    // Echo the status code and reason (none for an empty close).
    %cr = func.call @ws_control(%io, %c8, %cp, %plen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    layout.store %c1, %io, @httpd_io::@closing : i64, !llvm.ptr
    cf.br ^ret(%cr : i64)
  ^data:
    %state = layout.load %io, @httpd_io::@wstate : !llvm.ptr -> i64
    %ns = func.call @ws_frame_next_state(%state, %op, %fin) : (i64, i64, i64) -> i64
    %nsbad = arith.cmpi slt, %ns, %c0 : i64
    cf.cond_br %nsbad, ^fail(%ns : i64), ^data2
  ^data2:
    %mlen = layout.load %io, @httpd_io::@mlen : !llvm.ptr -> i64
    %mop = layout.load %io, @httpd_io::@mop : !llvm.ptr -> i64
    %first = arith.cmpi ne, %op, %c0 : i64
    %base = arith.select %first, %c0, %mlen : i64
    %msgop = arith.select %first, %op, %mop : i64
    %total = arith.addi %base, %plen : i64
    %toobig = arith.cmpi ugt, %total, %max : i64
    cf.cond_br %toobig, ^fail(%c1009 : i64), ^grow
  ^grow:
    %mb = layout.load %io, @httpd_io::@mb : !llvm.ptr -> !llvm.ptr
    %mcap = layout.load %io, @httpd_io::@mcap : !llvm.ptr -> i64
    %fits = arith.cmpi ule, %total, %mcap : i64
    cf.cond_br %fits, ^start, ^realloc
  ^realloc:
    %dbl = arith.muli %mcap, %c4 : i64
    %c0a = arith.maxui %dbl, %init_cap : i64
    %c1a = arith.maxui %c0a, %total : i64
    %ncap = arith.minui %c1a, %max : i64
    %nb = llvm.call @alloc(%ncap) : (i64) -> !llvm.ptr
    %nbnull = llvm.icmp "eq" %nb, %null : !llvm.ptr
    cf.cond_br %nbnull, ^ret(%enomem : i64), ^realloc2
  ^realloc2:
    %hadbuf = llvm.icmp "ne" %mb, %null : !llvm.ptr
    scf.if %hadbuf {
      %cpy = llvm.call @memcpy(%nb, %mb, %base) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      llvm.call @free(%mb) : (!llvm.ptr) -> ()
    }
    layout.store %nb, %io, @httpd_io::@mb : !llvm.ptr, !llvm.ptr
    layout.store %ncap, %io, @httpd_io::@mcap : i64, !llvm.ptr
    cf.br ^start
  ^start:
    func.call @in_take(%io, %hl) : (!llvm.ptr, i64) -> ()
    layout.store %c1, %io, @httpd_io::@in_frame : i64, !llvm.ptr
    layout.store %base, %io, @httpd_io::@fbase : i64, !llvm.ptr
    layout.store %plen, %io, @httpd_io::@fplen : i64, !llvm.ptr
    layout.store %c0, %io, @httpd_io::@fgot : i64, !llvm.ptr
    layout.store %key, %io, @httpd_io::@fkey : i64, !llvm.ptr
    layout.store %ns, %io, @httpd_io::@fns : i64, !llvm.ptr
    layout.store %msgop, %io, @httpd_io::@fop : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^fail(%e: i64):
    %fr = func.call @ws_fail(%io, %e) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%fr : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  //===-- connections and listeners -------------------------------------===//

  // One step of the connection: the TLS handshake while it runs, then the
  // phase's step.  0 progress | 1 done (close) | -EAGAIN | error.
  func.func private @advance(%io: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %eagain = arith.constant -11 : i64
    %https = layout.load %io, @httpd_io::@https : !llvm.ptr -> i64
    %hsd = layout.load %io, @httpd_io::@hs_done : !llvm.ptr -> i64
    %tls = arith.cmpi ne, %https, %c0 : i64
    %pending = arith.cmpi eq, %hsd, %c0 : i64
    %hs = arith.andi %tls, %pending : i1
    cf.cond_br %hs, ^handshake, ^closing
  ^handshake:
    %tc = layout.load %io, @httpd_io::@tc : !llvm.ptr -> !llvm.ptr
    %h = llvm.call @tls_handshake(%tc) : (!llvm.ptr) -> i64
    %ok = arith.cmpi eq, %h, %c0 : i64
    %again = arith.cmpi eq, %h, %eagain : i64
    cf.cond_br %ok, ^hsok, ^hs2
  ^hsok:
    func.call @count(%c2) : (i64) -> ()
    layout.store %c1, %io, @httpd_io::@hs_done : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^hs2:
    cf.cond_br %again, ^ret(%h : i64), ^hsfail
  ^hsfail:
    func.call @count(%c3) : (i64) -> ()
    cf.br ^ret(%h : i64)
  ^closing:
    %cl = layout.load %io, @httpd_io::@closing : !llvm.ptr -> i64
    %isclosing = arith.cmpi ne, %cl, %c0 : i64
    cf.cond_br %isclosing, ^ret(%c1 : i64), ^phase
  ^phase:
    %ph = layout.load %io, @httpd_io::@phase : !llvm.ptr -> i64
    cf.switch %ph : i64, [
      default: ^p0,
      1: ^p1,
      2: ^p2,
      3: ^p3
    ]
  ^p0:
    %r0 = func.call @head_step(%io) : (!llvm.ptr) -> i64
    cf.br ^ret(%r0 : i64)
  ^p1:
    %r1 = func.call @content_step(%io) : (!llvm.ptr) -> i64
    cf.br ^ret(%r1 : i64)
  ^p2:
    %r2 = func.call @body_step(%io, %c0) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%r2 : i64)
  ^p3:
    %r3 = func.call @ws_step(%io) : (!llvm.ptr) -> i64
    cf.br ^ret(%r3 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // The idle timeout of the next wait as a deadline.
  func.func private @idle_deadline(%io: !llvm.ptr) -> i64 {
    %idle = layout.load %io, @httpd_io::@idle : !llvm.ptr -> i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %dl = arith.addi %now, %idle : i64
    return %dl : i64
  }

  // Buffers, socket options and (HTTPS) the TLS connection: 0 | error.
  func.func private @conn_setup(%io: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %msz = layout.size @http_msg
    %txcap = arith.constant 16384 : i64
    %idle = arith.constant 30000000000 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sock = layout.load %io, @httpd_io::@sock : !llvm.ptr -> i64
    %cfg = layout.load %io, @httpd_io::@cfg : !llvm.ptr -> !llvm.ptr
    %sp = func.call @sockp(%sock) : (i64) -> !llvm.ptr
    layout.store %idle, %io, @httpd_io::@idle : i64, !llvm.ptr
    %tx = llvm.call @alloc(%txcap) : (i64) -> !llvm.ptr
    %m = llvm.call @alloc(%msz) : (i64) -> !llvm.ptr
    %plain = llvm.icmp "eq" %cfg, %null : !llvm.ptr
    scf.if %plain {
      layout.store %tx, %io, @httpd_io::@out : !llvm.ptr, !llvm.ptr
      layout.store %txcap, %io, @httpd_io::@out_cap : i64, !llvm.ptr
    } else {
      layout.store %tx, %io, @httpd_io::@tx : !llvm.ptr, !llvm.ptr
    }
    layout.store %m, %io, @httpd_io::@msg : !llvm.ptr, !llvm.ptr
    %n2 = llvm.icmp "eq" %tx, %null : !llvm.ptr
    %n3 = llvm.icmp "eq" %m, %null : !llvm.ptr
    %nomem = arith.ori %n2, %n3 : i1
    cf.cond_br %nomem, ^ret(%enomem : i64), ^opts
  ^opts:
    // Phase 0 starts with a fresh request message.
    func.call @http_msg_init(%m, %c0) : (!llvm.ptr, i64) -> ()
    %o1 = llvm.call @tcp_setopt(%sp, %c1, %c1) : (!llvm.ptr, i64, i64) -> i64
    %o1bad = arith.cmpi slt, %o1, %c0 : i64
    cf.cond_br %o1bad, ^ret(%o1 : i64), ^kind
  ^kind:
    cf.cond_br %plain, ^ret(%c0 : i64), ^tls
  ^tls:
    %ts = work.fn_addr @tls_out
    %tr = work.fn_addr @tls_in
    %tc = llvm.call @tls_conn_new(%cfg, %io, %ts, %tr) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %tcnull = llvm.icmp "eq" %tc, %null : !llvm.ptr
    cf.cond_br %tcnull, ^ret(%enomem : i64), ^tlsok
  ^tlsok:
    layout.store %tc, %io, @httpd_io::@tc : !llvm.ptr, !llvm.ptr
    layout.store %c1, %io, @httpd_io::@https : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Frees everything the connection holds and closes the socket.
  func.func private @conn_free(%io: !llvm.ptr) {
    %c2 = arith.constant 2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tc = layout.load %io, @httpd_io::@tc : !llvm.ptr -> !llvm.ptr
    %hastc = llvm.icmp "ne" %tc, %null : !llvm.ptr
    scf.if %hastc {
      llvm.call @tls_conn_free(%tc) : (!llvm.ptr) -> ()
    }
    %ph = layout.load %io, @httpd_io::@phase : !llvm.ptr -> i64
    %responding = arith.cmpi eq, %ph, %c2 : i64
    scf.if %responding {
      %resp = layout.addr %io, @httpd_io::@resp : !llvm.ptr
      func.call @http_resp_release(%resp) : (!llvm.ptr) -> ()
    }
    %b = layout.load %io, @httpd_io::@body : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    %pc = layout.load %io, @httpd_io::@path : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%pc) : (!llvm.ptr) -> ()
    %mb = layout.load %io, @httpd_io::@mb : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%mb) : (!llvm.ptr) -> ()
    %m = layout.load %io, @httpd_io::@msg : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    %tx = layout.load %io, @httpd_io::@tx : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%tx) : (!llvm.ptr) -> ()
    %rx = layout.load %io, @httpd_io::@rx : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%rx) : (!llvm.ptr) -> ()
    %out = layout.load %io, @httpd_io::@out : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    %sock = layout.load %io, @httpd_io::@sock : !llvm.ptr -> i64
    %sp = func.call @sockp(%sock) : (i64) -> !llvm.ptr
    llvm.call @tcp_close(%sp) : (!llvm.ptr) -> ()
    llvm.call @free(%io) : (!llvm.ptr) -> ()
    return
  }

  // Connection continuation (work.start): drives @advance, suspending in
  // work.await on the socket's receive object when a step needs input and
  // on its send object while queued output does not fit the socket, each
  // until the idle deadline.  The step loop has no suspension of its own:
  // ring0-insert-yield-checks gives it a yield check, so a long response
  // body does not hold up the other connections on the executor.  At the end: close_notify for
  // HTTPS, the queued output flushed, everything freed (io included).
  func.func private @conn(%io: !llvm.ptr) attributes {work.continuation} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %eagain = arith.constant -11 : i64
    %etimedout = arith.constant -110 : i64
    %r0 = func.call @conn_setup(%io) : (!llvm.ptr) -> i64
    %sock = layout.load %io, @httpd_io::@sock : !llvm.ptr -> i64
    %sp = func.call @sockp(%sock) : (i64) -> !llvm.ptr
    %rw = llvm.call @tcpi_wait(%sp, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %ww = llvm.call @tcpi_wait(%sp, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %bad0 = arith.cmpi ne, %r0, %c0 : i64
    cf.cond_br %bad0, ^end, ^loop
  ^loop:
    %d = func.call @drain(%io) : (!llvm.ptr) -> i64
    %dblk = arith.cmpi eq, %d, %eagain : i64
    %derr = arith.cmpi slt, %d, %c0 : i64
    cf.cond_br %dblk, ^wait(%ww : !llvm.ptr), ^d2
  ^d2:
    cf.cond_br %derr, ^end, ^step
  ^step:
    %s = func.call @advance(%io) : (!llvm.ptr) -> i64
    %sprog = arith.cmpi eq, %s, %c0 : i64
    %sdone = arith.cmpi eq, %s, %c1 : i64
    %sblk = arith.cmpi eq, %s, %eagain : i64
    cf.cond_br %sprog, ^loop, ^s2
  ^s2:
    cf.cond_br %sdone, ^close, ^s3
  ^s3:
    cf.cond_br %sblk, ^s4, ^end
  ^s4:
    %pend = func.call @out_pending(%io) : (!llvm.ptr) -> i1
    cf.cond_br %pend, ^loop, ^wait(%rw : !llvm.ptr)
  ^wait(%w: !llvm.ptr):
    %ready = llvm.call @wait_signalled(%w) : (!llvm.ptr) -> i1
    cf.cond_br %ready, ^loop, ^park
  ^park:
    %dl = func.call @idle_deadline(%io) : (!llvm.ptr) -> i64
    %v, %to = work.await %w until %dl
    cf.cond_br %to, ^end, ^loop
  ^close:
    // close_notify (RFC 8446 section 6.1), then the rest of the output.
    %https = layout.load %io, @httpd_io::@https : !llvm.ptr -> i64
    %tls = arith.cmpi ne, %https, %c0 : i64
    scf.if %tls {
      %tc = layout.load %io, @httpd_io::@tc : !llvm.ptr -> !llvm.ptr
      %cn = llvm.call @tls_close(%tc) : (!llvm.ptr) -> i64
    }
    cf.br ^flush
  ^flush:
    %fd = func.call @drain(%io) : (!llvm.ptr) -> i64
    %fblk = arith.cmpi eq, %fd, %eagain : i64
    cf.cond_br %fblk, ^fwait, ^end
  ^fwait:
    %fdl = func.call @idle_deadline(%io) : (!llvm.ptr) -> i64
    %fv, %fto = work.await %ww until %fdl
    cf.cond_br %fto, ^end, ^flush
  ^end:
    func.call @conn_free(%io) : (!llvm.ptr) -> ()
    return
  }

  // An acceptor of listener l ends; the last one closes the socket.
  func.func private @acceptor_exit(%l: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %lp = layout.addr %l, @httpd_listener::@live : !llvm.ptr
    %o = llvm.atomicrmw sub %lp, %c1 acq_rel : !llvm.ptr, i64
    %last = arith.cmpi eq, %o, %c1 : i64
    scf.if %last {
      %ls = layout.load %l, @httpd_listener::@sock : !llvm.ptr -> i64
      %lsp = func.call @sockp(%ls) : (i64) -> !llvm.ptr
      llvm.call @tcp_close(%lsp) : (!llvm.ptr) -> ()
    }
    return
  }

  // Acceptor task (one per accept sub-queue of the listener, started near
  // its CPU): accepts forever from its sub-queue first (the children whose
  // handshake completed on its CPU, Affinity-Accept) and runs one
  // I/O-class connection continuation per connection (work.run: on this
  // task, so on the CPU that received the flow, until it first waits; the
  // continuation owns and frees its state).  The last acceptor to end
  // closes the listening socket.
  // ECONNABORTED/ECONNRESET are skipped, ENOMEM (no connection state)
  // backs off for 100 ms; any other error ends the listener with a console
  // message.
  func.func private @listen_main(%acc: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %l = layout.load %acc, @httpd_acceptor::@listener : !llvm.ptr -> !llvm.ptr
    %qi = layout.load %acc, @httpd_acceptor::@queue : !llvm.ptr -> i64
    llvm.call @free(%acc) : (!llvm.ptr) -> ()
    %forever = arith.constant -1 : i64
    %backoff = arith.constant 100000000 : i64
    %enomem = arith.constant -12 : i64
    %eaborted = arith.constant -103 : i64
    %ereset = arith.constant -104 : i64
    %ls = layout.load %l, @httpd_listener::@sock : !llvm.ptr -> i64
    %lsp = func.call @sockp(%ls) : (i64) -> !llvm.ptr
    %tls = layout.load %l, @httpd_listener::@tls : !llvm.ptr -> i64
    %istls = arith.cmpi ne, %tls, %c0 : i64
    %nocfg = llvm.mlir.zero : !llvm.ptr
    cf.cond_br %istls, ^identity, ^serve(%nocfg : !llvm.ptr)
  ^identity:
    // One acceptor builds the listener's TLS configuration (it may wait
    // for the identity); the others wait for it on @cfg_wait.
    %c1i = arith.constant 1 : i64
    %stp = layout.addr %l, @httpd_listener::@cfg_state : !llvm.ptr
    %claim = llvm.cmpxchg %stp, %c0, %c1i acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    %first = llvm.extractvalue %claim[1] : !llvm.struct<(i64, i1)>
    %cw = layout.addr %l, @httpd_listener::@cfg_wait : !llvm.ptr
    scf.if %first {
      %tc0 = func.call @https_config_wait() : () -> !llvm.ptr
      layout.store %tc0, %l, @httpd_listener::@cfg atomic release : !llvm.ptr, !llvm.ptr
      work.wake %cw, %c1i
    } else {
      %v = work.wait %cw
    }
    %tc = layout.load %l, @httpd_listener::@cfg atomic acquire : !llvm.ptr -> !llvm.ptr
    %tcnull = llvm.icmp "eq" %tc, %nocfg : !llvm.ptr
    cf.cond_br %tcnull, ^noid, ^serve(%tc : !llvm.ptr)
  ^noid:
    func.call @acceptor_exit(%l) : (!llvm.ptr) -> ()
    %enoid = arith.constant -126 : i64
    return %enoid : i64
  ^serve(%cfg: !llvm.ptr):
    cf.br ^accept
  ^accept:
    %s = llvm.call @tcp_accept(%lsp, %qi, %forever) : (!llvm.ptr, i64, i64) -> i64
    %isconn = arith.cmpi sge, %s, %c0 : i64
    cf.cond_br %isconn, ^start, ^error
  ^start:
    %sp = func.call @sockp(%s) : (i64) -> !llvm.ptr
    %iosz = layout.size @httpd_io
    %io = llvm.call @alloc_zeroed(%iosz) : (i64) -> !llvm.ptr
    %ionull = llvm.icmp "eq" %io, %nocfg : !llvm.ptr
    cf.cond_br %ionull, ^drop(%sp : !llvm.ptr), ^start2
  ^start2:
    layout.store %s, %io, @httpd_io::@sock : i64, !llvm.ptr
    layout.store %cfg, %io, @httpd_io::@cfg : !llvm.ptr, !llvm.ptr
    work.run @conn(%io) io
    cf.br ^accept
  ^drop(%ds: !llvm.ptr):
    llvm.call @tcp_close(%ds) : (!llvm.ptr) -> ()
    %slept = llvm.call @sleep_ns(%backoff) : (i64) -> i1
    cf.br ^accept
  ^error:
    %t2 = arith.cmpi eq, %s, %eaborted : i64
    %t3 = arith.cmpi eq, %s, %ereset : i64
    %skip = arith.ori %t2, %t3 : i1
    cf.cond_br %skip, ^accept, ^error2
  ^error2:
    %oom = arith.cmpi eq, %s, %enomem : i64
    cf.cond_br %oom, ^oom, ^fatal
  ^oom:
    %slept2 = llvm.call @sleep_ns(%backoff) : (i64) -> i1
    cf.br ^accept
  ^fatal:
    %msg = llvm.mlir.addressof @m_accept : !llvm.ptr
    llvm.call @puts(%msg) : (!llvm.ptr) -> ()
    %pos = arith.subi %c0, %s : i64
    llvm.call @putu64(%pos) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    func.call @acceptor_exit(%l) : (!llvm.ptr) -> ()
    return %s : i64
  }

  // Listening socket for port (bound to any address): socket | err.
  func.func private @open_listener(%port: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %none = arith.cmpi eq, %port, %c0 : i64
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %s = llvm.call @tcp_listen(%null, %port, %c16) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %s : i64
    }
    return %r : i64
  }

  // Starts the listener task for socket s (0 = none); tls = 1 serves
  // HTTPS with the persistent identity.  0 | -ENOMEM.
  func.func private @start_listener(%s: i64, %tls: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %none = arith.cmpi eq, %s, %c0 : i64
    cf.cond_br %none, ^ret(%c0 : i64), ^alloc
  ^alloc:
    %lsz = layout.size @httpd_listener
    %l = llvm.call @alloc_zeroed(%lsz) : (i64) -> !llvm.ptr
    %nullz15 = llvm.mlir.zero : !llvm.ptr
    %lnull = llvm.icmp "eq" %l, %nullz15 : !llvm.ptr
    cf.cond_br %lnull, ^ret(%enomem : i64), ^spawn
  ^spawn:
    layout.store %s, %l, @httpd_listener::@sock : i64, !llvm.ptr
    layout.store %tls, %l, @httpd_listener::@tls : i64, !llvm.ptr
    // One acceptor per accept sub-queue, each near its CPU.
    %sp = func.call @sockp(%s) : (i64) -> !llvm.ptr
    %nq = llvm.call @tcp_accept_queues(%sp) : (!llvm.ptr) -> i64
    layout.store %nq, %l, @httpd_listener::@live : i64, !llvm.ptr
    %c1s = arith.constant 1 : i64
    %asz = layout.size @httpd_acceptor
    %nullz16 = llvm.mlir.zero : !llvm.ptr
    %started = scf.for %i = %c0 to %nq step %c1s iter_args(%k = %c0) -> (i64) : i64 {
      %acc = llvm.call @alloc(%asz) : (i64) -> !llvm.ptr
      %anull = llvm.icmp "eq" %acc, %nullz16 : !llvm.ptr
      %kk = scf.if %anull -> (i64) {
        scf.yield %k : i64
      } else {
        layout.store %l, %acc, @httpd_acceptor::@listener : !llvm.ptr, !llvm.ptr
        layout.store %i, %acc, @httpd_acceptor::@queue : i64, !llvm.ptr
        %t = work.spawn @listen_main(%acc) io near %i
        %tnull = llvm.icmp "eq" %t, %nullz16 : !llvm.ptr
        %k1 = arith.addi %k, %c1s : i64
        %x = scf.if %tnull -> (i64) {
          llvm.call @free(%acc) : (!llvm.ptr) -> ()
          scf.yield %k : i64
        } else {
          scf.yield %k1 : i64
        }
        scf.yield %x : i64
      }
      scf.yield %kk : i64
    }
    // Acceptors that could not start leave their share of the count.
    %missing = arith.subi %nq, %started : i64
    %lp = layout.addr %l, @httpd_listener::@live : !llvm.ptr
    %o = llvm.atomicrmw sub %lp, %missing acq_rel : !llvm.ptr, i64
    %none0 = arith.cmpi eq, %started, %c0 : i64
    cf.cond_br %none0, ^fail(%l : !llvm.ptr), ^ret(%c0 : i64)
  ^fail(%fl: !llvm.ptr):
    llvm.call @free(%fl) : (!llvm.ptr) -> ()
    cf.br ^ret(%enomem : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Server TLS configuration: the persistent identity's two credentials
  // (ECDSA P-256, key type 2, and ML-DSA-65, key type 3; the client's
  // signature_algorithms order picks one) and ALPN http/1.1.  (cfg |
  // null, 0 | error); -EAGAIN while the identity is not available yet.
  func.func private @https_config() -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c9 = arith.constant 9 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %chsz = layout.size @tls_cert
    %chain = llvm.alloca %chsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %derp = layout.addr %chain, @tls_cert::@der : !llvm.ptr
    %lenp = layout.addr %chain, @tls_cert::@len : !llvm.ptr
    %keyp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %id = llvm.call @tls_identity_get(%derp, %lenp, %keyp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %idbad = arith.cmpi ne, %id, %c0 : i64
    cf.cond_br %idbad, ^ret(%null, %id : !llvm.ptr, i64), ^new
  ^new:
    %cfg = llvm.call @tls_config_new(%c1) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %cfg, %null : !llvm.ptr
    cf.cond_br %none, ^ret(%null, %enomem : !llvm.ptr, i64), ^cert
  ^cert:
    %key = llvm.load %keyp : !llvm.ptr -> !llvm.ptr
    %rc = llvm.call @tls_config_set_cert(%cfg, %chain, %c1, %c2, %key) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %mchain = llvm.alloca %chsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %mderp = layout.addr %mchain, @tls_cert::@der : !llvm.ptr
    %mlenp = layout.addr %mchain, @tls_cert::@len : !llvm.ptr
    %mid = llvm.call @tls_identity_get_mldsa(%mderp, %mlenp, %keyp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %mkey = llvm.load %keyp : !llvm.ptr -> !llvm.ptr
    %c3 = arith.constant 3 : i64
    %rm0 = llvm.call @tls_config_set_cert(%cfg, %mchain, %c1, %c3, %mkey) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %midbad = arith.cmpi ne, %mid, %c0 : i64
    %rm = arith.select %midbad, %mid, %rm0 : i64
    %alpn = llvm.mlir.addressof @alpn : !llvm.ptr
    %ra = llvm.call @tls_config_set_alpn(%cfg, %alpn, %c9) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e0 = arith.cmpi ne, %rc, %c0 : i64
    %em = arith.cmpi ne, %rm, %c0 : i64
    %e1 = arith.select %em, %rm, %ra : i64
    %e = arith.select %e0, %rc, %e1 : i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %bad, ^fail(%e : i64), ^ret(%cfg, %c0 : !llvm.ptr, i64)
  ^fail(%fe: i64):
    llvm.call @tls_config_free(%cfg) : (!llvm.ptr) -> ()
    cf.br ^ret(%null, %fe : !llvm.ptr, i64)
  ^ret(%r: !llvm.ptr, %err: i64):
    return %r, %err : !llvm.ptr, i64
  }

  // The HTTPS listener's configuration, retried every second while the
  // identity is not available (-EAGAIN); null on another error (reported).
  func.func private @https_config_wait() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %eagain = arith.constant -11 : i64
    %second = arith.constant 1000000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    cf.br ^try(%c0 : i64)
  ^try(%n: i64):
    %r:2 = func.call @https_config() : () -> (!llvm.ptr, i64)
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
    scf.if %err {
      %m = llvm.mlir.addressof @m_idfail : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      %pos = arith.subi %c0, %r#1 : i64
      llvm.call @putu64(%pos) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
    }
    return %r#0 : !llvm.ptr
  }

  func.func @httpd_start(%http_port: i64, %https_port: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    %g = llvm.mlir.addressof @started : !llvm.ptr
    %old = llvm.atomicrmw xchg %g, %c1 acq_rel : !llvm.ptr, i64
    %again = arith.cmpi ne, %old, %c0 : i64
    cf.cond_br %again, ^ret(%ebusy : i64), ^config
  ^config:
    func.call @http_routes_init() : () -> ()
    // Both sockets first, so a failure leaves nothing running.
    %s1 = func.call @open_listener(%http_port) : (i64) -> i64
    %s1bad = arith.cmpi slt, %s1, %c0 : i64
    cf.cond_br %s1bad, ^undo(%c0, %s1 : i64, i64), ^listen2
  ^listen2:
    %s2 = func.call @open_listener(%https_port) : (i64) -> i64
    %s2bad = arith.cmpi slt, %s2, %c0 : i64
    cf.cond_br %s2bad, ^undo(%s1, %s2 : i64, i64), ^tasks
  ^tasks:
    %r1 = func.call @start_listener(%s1, %c0) : (i64, i64) -> i64
    %r1bad = arith.cmpi slt, %r1, %c0 : i64
    cf.cond_br %r1bad, ^undo2(%s1, %s2, %r1 : i64, i64, i64), ^tasks2
  ^tasks2:
    %gps = llvm.mlir.addressof @http_port_served : !llvm.ptr
    llvm.store %http_port, %gps atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    // From here on the HTTP listener runs; an HTTPS task failure is
    // reported with HTTP still serving.
    %r2 = func.call @start_listener(%s2, %c1) : (i64, i64) -> i64
    %r2bad = arith.cmpi slt, %r2, %c0 : i64
    cf.cond_br %r2bad, ^ret(%r2 : i64), ^ret(%c0 : i64)
  ^undo2(%u1: i64, %u2: i64, %ue2: i64):
    %has1 = arith.cmpi ne, %u1, %c0 : i64
    scf.if %has1 {
      %p1 = func.call @sockp(%u1) : (i64) -> !llvm.ptr
      llvm.call @tcp_close(%p1) : (!llvm.ptr) -> ()
    }
    cf.br ^undo(%u2, %ue2 : i64, i64)
  ^undo(%us: i64, %ue: i64):
    %hass = arith.cmpi sgt, %us, %c0 : i64
    scf.if %hass {
      %p2 = func.call @sockp(%us) : (i64) -> !llvm.ptr
      llvm.call @tcp_close(%p2) : (!llvm.ptr) -> ()
    }
    llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    cf.br ^ret(%ue : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  //===-- client --------------------------------------------------------===//

  // info[8] of an established TLS client connection: 0 suite, 1 group,
  // 2 resumed (0/1), 3 server certificate length, then (bytes 32..63) the
  // certificate's SHA-256 (tls_hs_suite / _group / _resumed / _peer_cert).
  func.func private @tls_info_fill(%conn: !llvm.ptr, %info: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %hs = llvm.call @tls_conn_hs(%conn) : (!llvm.ptr) -> !llvm.ptr
    %su = llvm.call @tls_hs_suite(%hs) : (!llvm.ptr) -> i64
    %gr = llvm.call @tls_hs_group(%hs) : (!llvm.ptr) -> i64
    %re = llvm.call @tls_hs_resumed(%hs) : (!llvm.ptr) -> i64
    %pp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %cl = llvm.call @tls_hs_peer_cert(%hs, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %cp = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    llvm.store %su, %info : i64, !llvm.ptr
    %i1 = llvm.getelementptr %info[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %gr, %i1 : i64, !llvm.ptr
    %i2 = llvm.getelementptr %info[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %re, %i2 : i64, !llvm.ptr
    %i3 = llvm.getelementptr %info[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cl, %i3 : i64, !llvm.ptr
    %h = llvm.getelementptr %info[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.call @sha256_digest(%h, %cp, %cl) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // Client input: the next received bytes in place, waiting up to
  // timeout_ns: the first piece of the TCP receive ring's readable bytes
  // (tc null) or the TLS record's plaintext.  *pp receives the pointer;
  // returns n > 0, 0 at the end of the stream or an error.
  func.func private @cl_view(%sp: !llvm.ptr, %tc: !llvm.ptr, %timeout: i64, %pp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %plain = llvm.icmp "eq" %tc, %z : !llvm.ptr
    %r = scf.if %plain -> (i64) {
      %sgb = layout.size @sg
      %sgn = arith.muli %sgb, %c2 : i64
      %sg = llvm.alloca %sgn x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %n = llvm.call @tcp_recv_view(%sp, %sg, %timeout) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %got = arith.cmpi sgt, %n, %c0 : i64
      %v = scf.if %got -> (i64) {
        %a = layout.load %sg, @sg::@addr : !llvm.ptr -> i64
        %l = layout.load %sg, @sg::@len : !llvm.ptr -> i64
        %p = llvm.inttoptr %a : i64 to !llvm.ptr
        llvm.store %p, %pp : !llvm.ptr, !llvm.ptr
        scf.yield %l : i64
      } else {
        scf.yield %n : i64
      }
      scf.yield %v : i64
    } else {
      %n = llvm.call @tls_read_view(%tc, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %n : i64
    }
    return %r : i64
  }

  // Releases the first n bytes of cl_view's view.
  func.func private @cl_consume(%sp: !llvm.ptr, %tc: !llvm.ptr, %n: i64) {
    %z = llvm.mlir.zero : !llvm.ptr
    %plain = llvm.icmp "eq" %tc, %z : !llvm.ptr
    scf.if %plain {
      llvm.call @tcp_recv_consume(%sp, %n) : (!llvm.ptr, i64) -> ()
    } else {
      llvm.call @tls_read_consume(%tc, %n) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Receives up to cap bytes into buf (one copy, out of the view):
  // n > 0 | 0 at the end of the stream | error.
  func.func private @cl_recv(%sp: !llvm.ptr, %tc: !llvm.ptr, %timeout: i64, %buf: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %n = func.call @cl_view(%sp, %tc, %timeout, %pp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %got = arith.cmpi sgt, %n, %c0 : i64
    %r = scf.if %got -> (i64) {
      %p = llvm.load %pp : !llvm.ptr -> !llvm.ptr
      %k = arith.minui %n, %cap : i64
      %m = llvm.call @memcpy(%buf, %p, %k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      func.call @cl_consume(%sp, %tc, %k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      scf.yield %k : i64
    } else {
      scf.yield %n : i64
    }
    return %r : i64
  }

  // True when host (NUL-terminated, hl bytes) names this machine: an IP
  // literal of one of our addresses, or "localhost" (RFC 6761 §6.3).
  func.func private @host_is_local(%host: !llvm.ptr, %hl: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %lit = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %pa = llvm.call @ipa_parse(%host, %hl, %lit) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %isaddr = arith.cmpi eq, %pa, %c0 : i64
    %r = scf.if %isaddr -> (i1) {
      %l = llvm.call @net_addr_is_local(%lit) : (!llvm.ptr) -> i1
      scf.yield %l : i1
    } else {
      %n9 = arith.cmpi eq, %hl, %c9 : i64
      %e = scf.if %n9 -> (i1) {
        %lh = llvm.mlir.addressof @s_localhost : !llvm.ptr
        %d = llvm.call @memcmp(%host, %lh, %c9) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %z = arith.constant 0 : i32
        %eq = arith.cmpi eq, %d, %z : i32
        scf.yield %eq : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.yield %e : i1
    }
    return %r : i1
  }

  // Plain HTTP to our own server is an in-process call of its route
  // handlers (net/httproute.mlir http_call); everything else goes over
  // TCP (http_get_net).
  func.func @http_get(%host: !llvm.ptr, %port: i64, %path: !llvm.ptr, %out: !llvm.ptr, %cap: i64, %timeout: i64, %tlscfg: !llvm.ptr, %info: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gps = llvm.mlir.addressof @http_port_served : !llvm.ptr
    %served = llvm.load %gps atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %plain = llvm.icmp "eq" %tlscfg, %null : !llvm.ptr
    %up = arith.cmpi ne, %served, %c0 : i64
    %same = arith.cmpi eq, %port, %served : i64
    %c0a = arith.andi %plain, %up : i1
    %cand = arith.andi %c0a, %same : i1
    %local = scf.if %cand -> (i1) {
      %hl = llvm.call @strlen(%host) : (!llvm.ptr) -> i64
      %l = func.call @host_is_local(%host, %hl) : (!llvm.ptr, i64) -> i1
      scf.yield %l : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r = scf.if %local -> (i64) {
      %get = arith.constant 1 : i64
      %pl = llvm.call @strlen(%path) : (!llvm.ptr) -> i64
      %x = func.call @http_call(%get, %path, %pl, %null, %c0, %out, %cap) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      %x = func.call @http_get_net(%host, %port, %path, %out, %cap, %timeout, %tlscfg, %info) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func private @http_get_net(%host: !llvm.ptr, %port: i64, %path: !llvm.ptr, %out: !llvm.ptr, %cap: i64, %timeout: i64, %tlscfg: !llvm.ptr, %info: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c80 = arith.constant 80 : i64
    %c101 = arith.constant 101 : i64
    %c160 = arith.constant 160 : i64
    %c200 = arith.constant 200 : i64
    %c300 = arith.constant 300 : i64
    %c443 = arith.constant 443 : i64
    %msz = layout.size @http_msg
    %rxcap = arith.constant 32768 : i64
    %eproto = arith.constant -71 : i64
    %emsgsize = arith.constant -90 : i64
    %etimedout = arith.constant -110 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %used = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %cpp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %cssz = layout.size @http_chunk
    %cs = llvm.alloca %cssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %hl = llvm.call @strlen(%host) : (!llvm.ptr) -> i64
    %s = llvm.call @net_connect_name(%host, %hl, %port, %timeout) : (!llvm.ptr, i64, i64, i64) -> i64
    %sbad = arith.cmpi slt, %s, %c0 : i64
    cf.cond_br %sbad, ^out(%s : i64), ^connected
  ^connected:
    %sp = func.call @sockp(%s) : (i64) -> !llvm.ptr
    %o3 = llvm.call @tcp_setopt(%sp, %c3, %timeout) : (!llvm.ptr, i64, i64) -> i64
    %tsend = work.fn_addr @tcp_tls_send
    %trecv = work.fn_addr @tcp_tls_recv
    %plain = llvm.icmp "eq" %tlscfg, %z : !llvm.ptr
    cf.cond_br %plain, ^bufs(%sp, %tsend, %z : !llvm.ptr, !llvm.ptr, !llvm.ptr), ^tls
  ^tls:
    %conn = llvm.call @tls_conn_new(%tlscfg, %sp, %tsend, %trecv) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %cnull = llvm.icmp "eq" %conn, %z : !llvm.ptr
    cf.cond_br %cnull, ^closesock(%enomem : i64), ^handshake
  ^handshake:
    %h = llvm.call @tls_handshake(%conn) : (!llvm.ptr) -> i64
    %hbad = arith.cmpi slt, %h, %c0 : i64
    %wf = work.fn_addr @tls_write
    cf.cond_br %hbad, ^hsfail(%h : i64), ^tlsinfo
  ^tlsinfo:
    %wantinfo = llvm.icmp "ne" %info, %z : !llvm.ptr
    scf.if %wantinfo {
      func.call @tls_info_fill(%conn, %info) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    cf.br ^bufs(%conn, %wf, %conn : !llvm.ptr, !llvm.ptr, !llvm.ptr)
  ^hsfail(%he: i64):
    llvm.call @tls_conn_free(%conn) : (!llvm.ptr) -> ()
    cf.br ^closesock(%he : i64)
  ^closesock(%ce: i64):
    llvm.call @tcp_close(%sp) : (!llvm.ptr) -> ()
    cf.br ^out(%ce : i64)
  // Transport: io with send(io, buf, len); input through cl_view /
  // cl_recv; tc = the TLS connection (null for plain HTTP).
  ^bufs(%io: !llvm.ptr, %send: !llvm.ptr, %tc: !llvm.ptr):
    %pl = llvm.call @strlen(%path) : (!llvm.ptr) -> i64
    %hp = arith.addi %hl, %pl : i64
    %qcap = arith.addi %hp, %c160 : i64
    %q = llvm.call @alloc(%qcap) : (i64) -> !llvm.ptr
    %rx = llvm.call @alloc(%rxcap) : (i64) -> !llvm.ptr
    %m = llvm.call @alloc(%msz) : (i64) -> !llvm.ptr
    %qn = llvm.icmp "eq" %q, %z : !llvm.ptr
    %rn = llvm.icmp "eq" %rx, %z : !llvm.ptr
    %mn = llvm.icmp "eq" %m, %z : !llvm.ptr
    %x0 = arith.ori %qn, %rn : i1
    %nomem = arith.ori %x0, %mn : i1
    cf.cond_br %nomem, ^done(%enomem : i64), ^request
  ^request:
    // Host: an IPv6 literal in brackets (RFC 3986 §3.2.2), ":port" unless
    // the scheme's default (RFC 9110 §7.2).
    %lit = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %pa = llvm.call @ipa_parse(%host, %hl, %lit) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %isaddr = arith.cmpi eq, %pa, %c0 : i64
    %is4 = llvm.call @ipa_is4(%lit) : (!llvm.ptr) -> i1
    %true = arith.constant true
    %not4 = arith.xori %is4, %true : i1
    %v6 = arith.andi %isaddr, %not4 : i1
    %dport = arith.select %plain, %c80, %c443 : i64
    %nondef = arith.cmpi ne, %port, %dport : i64
    %qg = llvm.mlir.addressof @q_get : !llvm.ptr
    %qh = llvm.mlir.addressof @q_host : !llvm.ptr
    %qt = llvm.mlir.addressof @q_tail : !llvm.ptr
    %w0 = func.call @putz(%q, %qcap, %c0, %qg) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %w1 = func.call @http_put(%q, %qcap, %w0, %path, %pl) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %w2 = func.call @putz(%q, %qcap, %w1, %qh) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %lb = llvm.mlir.addressof @q_lbr : !llvm.ptr
    %rb = llvm.mlir.addressof @q_rbr : !llvm.ptr
    %colon = llvm.mlir.addressof @q_colon : !llvm.ptr
    %w2a = scf.if %v6 -> (i64) {
      %x = func.call @http_put(%q, %qcap, %w2, %lb, %c1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %w2 : i64
    }
    %w3 = func.call @http_put(%q, %qcap, %w2a, %host, %hl) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %w3a = scf.if %v6 -> (i64) {
      %x = func.call @http_put(%q, %qcap, %w3, %rb, %c1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %w3 : i64
    }
    %w3b = scf.if %nondef -> (i64) {
      %x = func.call @http_put(%q, %qcap, %w3a, %colon, %c1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %y = func.call @http_put_dec(%q, %qcap, %x, %port) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %y : i64
    } else {
      scf.yield %w3a : i64
    }
    %w4 = func.call @putz(%q, %qcap, %w3b, %qt) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %sent = llvm.call %send(%io, %q, %w4) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64) -> i64
    %sneg = arith.cmpi slt, %sent, %c0 : i64
    %sshort = arith.cmpi ne, %sent, %w4 : i64
    cf.cond_br %sneg, ^done(%sent : i64), ^sent
  ^sent:
    cf.cond_br %sshort, ^done(%etimedout : i64), ^head(%c0 : i64)
  ^head(%len0: i64):
    func.call @http_msg_init(%m, %c1) : (!llvm.ptr, i64) -> ()
    cf.br ^parse(%len0 : i64)
  ^parse(%len: i64):
    %r = func.call @http_msg_parse(%m, %rx, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %rneg = arith.cmpi slt, %r, %c0 : i64
    %rzero = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %rneg, ^done(%eproto : i64), ^parse2
  ^parse2:
    cf.cond_br %rzero, ^recvhead(%len : i64), ^status(%len, %r : i64, i64)
  ^recvhead(%hlen: i64):
    %hroom = arith.subi %rxcap, %hlen : i64
    %hp0 = llvm.getelementptr %rx[%hlen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %hn = func.call @cl_recv(%sp, %tc, %timeout, %hp0, %hroom) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %hnok = arith.cmpi sgt, %hn, %c0 : i64
    %hneof = arith.cmpi eq, %hn, %c0 : i64
    %hnerr = arith.select %hneof, %eproto, %hn : i64
    %hlen1 = arith.addi %hlen, %hn : i64
    cf.cond_br %hnok, ^parse(%hlen1 : i64), ^done(%hnerr : i64)
  ^status(%slen: i64, %head: i64):
    %code = func.call @http_msg_field(%m, %c1) : (!llvm.ptr, i64) -> i64
    %interim = arith.cmpi ult, %code, %c200 : i64
    %is101 = arith.cmpi eq, %code, %c101 : i64
    cf.cond_br %is101, ^done(%eproto : i64), ^status2
  ^status2:
    %rest = arith.subi %slen, %head : i64
    %src = llvm.getelementptr %rx[%head] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    cf.cond_br %interim, ^skip, ^final
  ^skip:
    %mv = llvm.call @memmove(%rx, %src, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    cf.br ^head(%rest : i64)
  ^final:
    %ok2xx = arith.cmpi ult, %code, %c300 : i64
    %negst = arith.subi %c0, %code : i64
    cf.cond_br %ok2xx, ^body, ^done(%negst : i64)
  ^body:
    %mode = func.call @http_msg_field(%m, %c3) : (!llvm.ptr, i64) -> i64
    %cl = func.call @http_msg_field(%m, %c4) : (!llvm.ptr, i64) -> i64
    cf.switch %mode : i64, [
      default: ^done(%c0 : i64),
      1: ^length,
      2: ^chunked,
      3: ^eof
    ]
  ^length:
    %clbig = arith.cmpi ugt, %cl, %cap : i64
    cf.cond_br %clbig, ^done(%emsgsize : i64), ^length2
  ^length2:
    %take = arith.minui %rest, %cl : i64
    %cp = llvm.call @memcpy(%out, %src, %take) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    cf.br ^lenloop(%take : i64)
  ^lenloop(%have: i64):
    %full = arith.cmpi eq, %have, %cl : i64
    cf.cond_br %full, ^done(%cl : i64), ^lenrecv
  ^lenrecv:
    %ldst = llvm.getelementptr %out[%have] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lwant = arith.subi %cl, %have : i64
    %ln = func.call @cl_recv(%sp, %tc, %timeout, %ldst, %lwant) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %lnok = arith.cmpi sgt, %ln, %c0 : i64
    %lneof = arith.cmpi eq, %ln, %c0 : i64
    %lnerr = arith.select %lneof, %eproto, %ln : i64
    %have1 = arith.addi %have, %ln : i64
    cf.cond_br %lnok, ^lenloop(%have1 : i64), ^done(%lnerr : i64)
  ^chunked:
    func.call @http_chunk_init(%cs) : (!llvm.ptr) -> ()
    %false = arith.constant false
    cf.br ^chunk(%src, %rest, %c0, %false : !llvm.ptr, i64, i64, i1)
  // Decodes from what follows the head in rx, then straight from the
  // transport's views (inview) into out.
  ^chunk(%cin: !llvm.ptr, %cinlen: i64, %o: i64, %inview: i1):
    %odst = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %oroom = arith.subi %cap, %o : i64
    %d = func.call @http_chunk_decode(%cs, %cin, %cinlen, %odst, %oroom, %used) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %u = llvm.load %used : !llvm.ptr -> i64
    scf.if %inview {
      func.call @cl_consume(%sp, %tc, %u) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    %dbad = arith.cmpi slt, %d, %c0 : i64
    cf.cond_br %dbad, ^done(%eproto : i64), ^chunk2
  ^chunk2:
    %o1 = arith.addi %o, %d : i64
    %cdone = func.call @http_chunk_done(%cs) : (!llvm.ptr) -> i1
    %left = arith.cmpi ult, %u, %cinlen : i64
    cf.cond_br %cdone, ^done(%o1 : i64), ^chunk3
  ^chunk3:
    // Input left over while not done means out is full.
    cf.cond_br %left, ^done(%emsgsize : i64), ^chunkrecv(%o1 : i64)
  ^chunkrecv(%o2: i64):
    %cn = func.call @cl_view(%sp, %tc, %timeout, %cpp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %cnok = arith.cmpi sgt, %cn, %c0 : i64
    %cneof = arith.cmpi eq, %cn, %c0 : i64
    %cnerr = arith.select %cneof, %eproto, %cn : i64
    cf.cond_br %cnok, ^chunkview(%o2 : i64), ^done(%cnerr : i64)
  ^chunkview(%ov: i64):
    %cv = llvm.load %cpp : !llvm.ptr -> !llvm.ptr
    %true2 = arith.constant true
    cf.br ^chunk(%cv, %cn, %ov, %true2 : !llvm.ptr, i64, i64, i1)
  ^eof:
    %ebig = arith.cmpi ugt, %rest, %cap : i64
    cf.cond_br %ebig, ^done(%emsgsize : i64), ^eof2
  ^eof2:
    %ecp = llvm.call @memcpy(%out, %src, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    cf.br ^eofloop(%rest : i64)
  ^eofloop(%eo: i64):
    // With out full, one more receive into rx tells end from overflow.
    %efull = arith.cmpi eq, %eo, %cap : i64
    %edst0 = llvm.getelementptr %out[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %eroom0 = arith.subi %cap, %eo : i64
    %edst = arith.select %efull, %rx, %edst0 : !llvm.ptr
    %eroom = arith.select %efull, %rxcap, %eroom0 : i64
    %en = func.call @cl_recv(%sp, %tc, %timeout, %edst, %eroom) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %enz = arith.cmpi eq, %en, %c0 : i64
    %enneg = arith.cmpi slt, %en, %c0 : i64
    cf.cond_br %enz, ^done(%eo : i64), ^eof3
  ^eof3:
    cf.cond_br %enneg, ^done(%en : i64), ^eof4
  ^eof4:
    %eo1 = arith.addi %eo, %en : i64
    cf.cond_br %efull, ^done(%emsgsize : i64), ^eofloop(%eo1 : i64)
  ^done(%res: i64):
    llvm.call @free(%q) : (!llvm.ptr) -> ()
    llvm.call @free(%rx) : (!llvm.ptr) -> ()
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    %istls = llvm.icmp "ne" %tc, %z : !llvm.ptr
    scf.if %istls {
      %cl2 = llvm.call @tls_close(%tc) : (!llvm.ptr) -> i64
      llvm.call @tls_conn_free(%tc) : (!llvm.ptr) -> ()
    }
    llvm.call @tcp_close(%sp) : (!llvm.ptr) -> ()
    cf.br ^out(%res : i64)
  ^out(%v: i64):
    return %v : i64
  }
}
