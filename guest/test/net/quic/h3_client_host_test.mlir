// HTTP/3 client and server against aioquic on the host (verify case
// h3-client, tools/h3_peer.py): the guest connects to the host's control
// port (the gateway, port "ctrl" of the boot command line's ports=, see
// test/hostenv.mlir), starts h3_start(443, the test certificate of
// test/net/tls_fixture.mlir) (the host's aioquic client reaches it
// through a hostfwd rule) and sends "READY".  On "GO", from the
// host's aioquic server, without certificate verification (the host
// certificate is self-signed per run):
//   1 h3_request GET https://<gateway>:<server>/ on a new connection
//   2 the same GET again: it must run on the pooled connection of 1
//     (out 152 = 1, h3_pool_stat 0 grew by 1 over both requests); the
//     guest prints "h3: reused <out 152>" on the console and reports
//     "REUSE status reused opened"
//   3 h3_request_open https://<gateway>:<server>/dgram (again the pooled
//     connection): the host answers 200 and keeps the stream open; an
//     HTTP Datagram (RFC 9297) "ring0 h3 datagram echo" goes out with
//     h3_datagram_send and must come back unchanged (h3_datagram_recv,
//     up to 5 tries of 2 s: datagrams are unreliable), then
//     h3_request_close ends the request; reported as "DGRAM open_status
//     send_rc echo_len echo_equal close_status reused"
//   4 GET https://h3host.ring0.test:<server>/big (the name put into the
//     resolver cache as the gateway) on a new connection (another
//     authority), offering the session ticket of request 1
//   5 POST 5000 bytes (http_test_pattern) to
//     https://h3host.ring0.test:<server>/echo on a new connection (flag
//     bit 2, the one of 4 is pooled) with the session of 4, asking for
//     0-RTT (flag bit 1): the host answers the early request 425 Too
//     Early and h3_request repeats it after the handshake (RFC 8470 §5.2)
//   6 h3_pool_close_all: each pooled connection (those of 1, 4 and 5)
//     sends GOAWAY and closes; reported as "POOL closed opened reused
//     retried" (h3_pool_close_all, h3_pool_stat 0, 1, 3 counted since
//     request 1)
// Requests 1, 4 and 5 report
//   METHOD i status length sha256-hex ins_recv refs_recv ins_sent
//       refs_sent acks session_stored zero_rtt retries (h3_request's
//       0-RTT outcome: 0 none, 2 accepted, 3 rejected; the resumed GET goes
//       out as 0-RTT data; retries: requests repeated after 425)
// then "STATS" with h3_stat 4..9 counted since READY, and passes when the
// host answers "DONE ok" and checks 2 and 3 held (else 4 and 5).  It runs
// only in that case (test.cases); a missing network device or lease fails
// it with 90, no listener on the control port with 91.
module {
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @net_pairs() -> i64
  llvm.func @dhcp_wait(i64) -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @tcp_connect(!llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_send(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_recv(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_close(!llvm.ptr)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  func.func private @sha256_digest(!llvm.ptr, !llvm.ptr, i64)
  func.func private @dns_cache_put(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
  func.func private @h3_start(i64, !llvm.ptr) -> i64
  func.func private @t_tls_server_cfg() -> !llvm.ptr
  func.func private @http_test_routes() -> i64
  func.func private @h3_stat(i64) -> i64
  func.func private @h3_request(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @h3_request_open(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @h3_request_close(!llvm.ptr) -> i64
  func.func private @h3_datagram_send(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @h3_datagram_recv(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  func.func private @h3_pool_stat(i64) -> i64
  func.func private @h3_pool_close_all() -> i64
  func.func private @http_test_pattern(!llvm.ptr, i64, i64)
  llvm.func @t_port(!llvm.ptr, i64) -> i64
  llvm.func @t_gateway4() -> i64
  llvm.func @ipa_format(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @m_nodev("h3-client: no network device or lease\0A\00")
  llvm.mlir.global internal constant @m_nopeer("h3-client: no host peer on the control port, error \00")
  llvm.mlir.global internal constant @m_line("h3-client: \00")
  llvm.mlir.global internal constant @s_ready("READY\0A")
  llvm.mlir.global internal constant @s_go("GO")
  llvm.mlir.global internal constant @s_doneok("DONE ok")
  llvm.mlir.global internal constant @s_https("https://")
  llvm.mlir.global internal constant @s_named("https://h3host.ring0.test")
  llvm.mlir.global internal constant @s_root("/")
  llvm.mlir.global internal constant @s_big("/big")
  llvm.mlir.global internal constant @s_echo("/echo")
  llvm.mlir.global internal constant @s_dgram("/dgram")
  llvm.mlir.global internal constant @s_reuse("REUSE")
  llvm.mlir.global internal constant @s_dgline("DGRAM")
  llvm.mlir.global internal constant @s_pool("POOL")
  llvm.mlir.global internal constant @s_payload("ring0 h3 datagram echo")
  llvm.mlir.global internal constant @m_reused("h3: reused \00")
  llvm.mlir.global internal constant @s_name("h3host.ring0.test")
  llvm.mlir.global internal constant @k_ctrl("ctrl")
  llvm.mlir.global internal constant @k_server("server")
  llvm.mlir.global internal constant @s_get("GET")
  llvm.mlir.global internal constant @s_post("POST")
  llvm.mlir.global internal constant @s_stats("STATS")
  llvm.mlir.global internal constant @hexd("0123456789abcdef")

  func.func private @st8(%p: !llvm.ptr, %off: i64, %v: i64) {
    %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i8
    llvm.store %t, %q : i8, !llvm.ptr
    return
  }
  // Appends s[0..n) at buf[pos]: new position.
  func.func private @app(%buf: !llvm.ptr, %pos: i64, %s: !llvm.ptr, %n: i64) -> i64 {
    %d = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x = llvm.call @memcpy(%d, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %r = arith.addi %pos, %n : i64
    return %r : i64
  }
  // Appends " " and decimal v (a negative v as "-" and its magnitude).
  func.func private @app_dec(%buf: !llvm.ptr, %pos: i64, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c32 = arith.constant 32 : i64
    %c45 = arith.constant 45 : i64
    %c48 = arith.constant 48 : i64
    func.call @st8(%buf, %pos, %c32) : (!llvm.ptr, i64, i64) -> ()
    %p1 = arith.addi %pos, %c1 : i64
    %neg = arith.cmpi slt, %v, %c0 : i64
    %mag0 = arith.subi %c0, %v : i64
    %mag = arith.select %neg, %mag0, %v : i64
    scf.if %neg {
      func.call @st8(%buf, %p1, %c45) : (!llvm.ptr, i64, i64) -> ()
    }
    %ni = arith.extui %neg : i1 to i64
    %p2 = arith.addi %p1, %ni : i64
    cf.br ^count(%mag, %c1 : i64, i64)
  ^count(%t: i64, %nd: i64):
    %more = arith.cmpi uge, %t, %c10 : i64
    %t1 = arith.divui %t, %c10 : i64
    %nd1 = arith.addi %nd, %c1 : i64
    cf.cond_br %more, ^count(%t1, %nd1 : i64, i64), ^write(%nd, %mag : i64, i64)
  ^write(%i: i64, %x: i64):
    %i1 = arith.subi %i, %c1 : i64
    %dg = arith.remui %x, %c10 : i64
    %ch = arith.addi %dg, %c48 : i64
    %o = arith.addi %p2, %i1 : i64
    func.call @st8(%buf, %o, %ch) : (!llvm.ptr, i64, i64) -> ()
    %x1 = arith.divui %x, %c10 : i64
    %fin = arith.cmpi eq, %i1, %c0 : i64
    cf.cond_br %fin, ^ret, ^write(%i1, %x1 : i64, i64)
  ^ret:
    %cnt = func.call @digits(%mag) : (i64) -> i64
    %r = arith.addi %p2, %cnt : i64
    return %r : i64
  }
  func.func private @digits(%v: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    cf.br ^loop(%v, %c1 : i64, i64)
  ^loop(%t: i64, %n: i64):
    %more = arith.cmpi uge, %t, %c10 : i64
    %t1 = arith.divui %t, %c10 : i64
    %n1 = arith.addi %n, %c1 : i64
    cf.cond_br %more, ^loop(%t1, %n1 : i64, i64), ^ret(%n : i64)
  ^ret(%r: i64):
    return %r : i64
  }
  // Appends " " and the hex digits of p[0..n).
  func.func private @app_hex(%buf: !llvm.ptr, %pos: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c32 = arith.constant 32 : i64
    %hx = llvm.mlir.addressof @hexd : !llvm.ptr
    func.call @st8(%buf, %pos, %c32) : (!llvm.ptr, i64, i64) -> ()
    %start = arith.addi %pos, %c1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b8 = llvm.load %q : !llvm.ptr -> i8
      %b = arith.extui %b8 : i8 to i64
      %hi = arith.shrui %b, %c4 : i64
      %lo = arith.andi %b, %c15 : i64
      %hq = llvm.getelementptr %hx[%hi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %lq = llvm.getelementptr %hx[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %hc = llvm.load %hq : !llvm.ptr -> i8
      %lc = llvm.load %lq : !llvm.ptr -> i8
      %o0 = arith.muli %i, %c2 : i64
      %o1 = arith.addi %start, %o0 : i64
      %d0 = llvm.getelementptr %buf[%o1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %hc, %d0 : i8, !llvm.ptr
      %d1 = llvm.getelementptr %d0[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %lc, %d1 : i8, !llvm.ptr
    }
    %twice = arith.muli %n, %c2 : i64
    %r = arith.addi %start, %twice : i64
    return %r : i64
  }

  // Reads one line (without "\n") into buf; length or a negative error.
  func.func private @read_line(%s: !llvm.ptr, %buf: !llvm.ptr, %cap: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nl = arith.constant 10 : i8
    %eio = arith.constant -5 : i64
    %r:2 = scf.while (%n = %c0, %stt = %c0) : (i64, i64) -> (i64, i64) {
      %go = arith.cmpi eq, %stt, %c0 : i64
      scf.condition(%go) %n, %stt : i64, i64
    } do {
    ^bb0(%n: i64, %stt: i64):
      %p = llvm.getelementptr %buf[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %g = llvm.call @tcp_recv(%s, %p, %c1, %timeout) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %one = arith.cmpi eq, %g, %c1 : i64
      %o:2 = scf.if %one -> (i64, i64) {
        %ch = llvm.load %p : !llvm.ptr -> i8
        %isnl = arith.cmpi eq, %ch, %nl : i8
        %n1 = arith.addi %n, %c1 : i64
        %full = arith.cmpi sge, %n1, %cap : i64
        %end = arith.ori %isnl, %full : i1
        %ns = arith.select %isnl, %n, %n1 : i64
        %s1 = arith.select %end, %c1, %c0 : i64
        scf.yield %ns, %s1 : i64, i64
      } else {
        %err = arith.cmpi slt, %g, %c0 : i64
        %e = arith.select %err, %g, %eio : i64
        scf.yield %e, %c1 : i64, i64
      }
      scf.yield %o#0, %o#1 : i64, i64
    }
    return %r#0 : i64
  }

  // Sends buf[0..n) + "\n" and echoes it to the console.
  func.func private @send_line(%s: !llvm.ptr, %buf: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %to = arith.constant 10000000000 : i64
    func.call @st8(%buf, %n, %c10) : (!llvm.ptr, i64, i64) -> ()
    %n1 = arith.addi %n, %c1 : i64
    %w = llvm.call @tcp_send(%s, %buf, %n1, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %m = llvm.mlir.addressof @m_line : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    func.call @st8(%buf, %n1, %c0) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @puts(%buf) : (!llvm.ptr) -> ()
    return
  }

  // One h3_request (method meth, content, flags | 1), reported as a line
  // starting with the method.
  func.func private @fetch(%s: !llvm.ptr, %i: i64, %url: !llvm.ptr, %ul: i64, %req: !llvm.ptr, %sess_in: !llvm.ptr, %sess_out: !llvm.ptr, %body: !llvm.ptr, %cap: i64, %line: !llvm.ptr, %meth: !llvm.ptr, %mlen: i64, %content: !llvm.ptr, %clen: i64, %flags: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %to = arith.constant 30000000000 : i64
    %rqsz = layout.size @h3_req
    %rqz = arith.constant 0 : i8
    %rqm = llvm.call @memset(%req, %rqz, %rqsz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %fl = arith.ori %flags, %c1 : i64
    layout.store %fl, %req, @h3_req::@flags : i64, !llvm.ptr
    layout.store %to, %req, @h3_req::@timeout : i64, !llvm.ptr
    %q112 = layout.addr %req, @h3_req::@method : !llvm.ptr
    llvm.store %meth, %q112 : !llvm.ptr, !llvm.ptr
    layout.store %mlen, %req, @h3_req::@method_len : i64, !llvm.ptr
    %q128 = layout.addr %req, @h3_req::@content : !llvm.ptr
    llvm.store %content, %q128 : !llvm.ptr, !llvm.ptr
    layout.store %clen, %req, @h3_req::@content_len : i64, !llvm.ptr
    %q24 = layout.addr %req, @h3_req::@session : !llvm.ptr
    llvm.store %sess_in, %q24 : !llvm.ptr, !llvm.ptr
    %q32 = layout.addr %req, @h3_req::@session_out : !llvm.ptr
    llvm.store %sess_out, %q32 : !llvm.ptr, !llvm.ptr
    %status = func.call @h3_request(%url, %ul, %req, %body, %cap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %blen = layout.load %req, @h3_req::@body_len : !llvm.ptr -> i64
    %dig = llvm.alloca %c1 x !llvm.array<32 x i8> : (i64) -> !llvm.ptr
    func.call @sha256_digest(%dig, %body, %blen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %pm = func.call @app(%line, %c0, %meth, %mlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %c32s = arith.constant 32 : i64
    func.call @st8(%line, %pm, %c32s) : (!llvm.ptr, i64, i64) -> ()
    %p0 = arith.addi %pm, %c1 : i64
    %ich = arith.constant 48 : i64
    %ic = arith.addi %i, %ich : i64
    func.call @st8(%line, %p0, %ic) : (!llvm.ptr, i64, i64) -> ()
    %p1 = arith.addi %p0, %c1 : i64
    %p2 = func.call @app_dec(%line, %p1, %status) : (!llvm.ptr, i64, i64) -> i64
    %p3 = func.call @app_dec(%line, %p2, %blen) : (!llvm.ptr, i64, i64) -> i64
    %c32b = arith.constant 32 : i64
    %p4 = func.call @app_hex(%line, %p3, %dig, %c32b) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %v56 = layout.load %req, @h3_req::@qp_inserts_rcvd : !llvm.ptr -> i64
    %v64 = layout.load %req, @h3_req::@qp_refs_dec : !llvm.ptr -> i64
    %v72 = layout.load %req, @h3_req::@qp_inserts_sent : !llvm.ptr -> i64
    %v80 = layout.load %req, @h3_req::@qp_refs_enc : !llvm.ptr -> i64
    %v88 = layout.load %req, @h3_req::@qp_acks : !llvm.ptr -> i64
    %v40 = layout.load %req, @h3_req::@session_stored : !llvm.ptr -> i64
    %p5 = func.call @app_dec(%line, %p4, %v56) : (!llvm.ptr, i64, i64) -> i64
    %p6 = func.call @app_dec(%line, %p5, %v64) : (!llvm.ptr, i64, i64) -> i64
    %p7 = func.call @app_dec(%line, %p6, %v72) : (!llvm.ptr, i64, i64) -> i64
    %p8 = func.call @app_dec(%line, %p7, %v80) : (!llvm.ptr, i64, i64) -> i64
    %p9 = func.call @app_dec(%line, %p8, %v88) : (!llvm.ptr, i64, i64) -> i64
    %p10 = func.call @app_dec(%line, %p9, %v40) : (!llvm.ptr, i64, i64) -> i64
    %v104 = layout.load %req, @h3_req::@zrtt : !llvm.ptr -> i64
    %p11 = func.call @app_dec(%line, %p10, %v104) : (!llvm.ptr, i64, i64) -> i64
    %v144 = layout.load %req, @h3_req::@retried : !llvm.ptr -> i64
    %p12 = func.call @app_dec(%line, %p11, %v144) : (!llvm.ptr, i64, i64) -> i64
    func.call @send_line(%s, %line, %p12) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // The host's verdict after the exchange; 0 for "DONE ok".
  // URL prefix (scheme and authority) + ":" port + path into buf; length.
  func.func private @url(%buf: !llvm.ptr, %pre: !llvm.ptr, %prelen: i64, %port: i64, %path: !llvm.ptr, %pathlen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %colon = arith.constant 58 : i64
    %p1 = func.call @app(%buf, %c0, %pre, %prelen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    // app_dec writes " <port>": the space becomes the ':'.
    %p2 = func.call @app_dec(%buf, %p1, %port) : (!llvm.ptr, i64, i64) -> i64
    func.call @st8(%buf, %p1, %colon) : (!llvm.ptr, i64, i64) -> ()
    %p3 = func.call @app(%buf, %p2, %path, %pathlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %p3 : i64
  }

  // Request 2: GET url again on the pooled connection.  Prints
  // "h3: reused N" and reports "REUSE status reused opened" (opened: how
  // many connections h3_pool_stat 0 counted since opened0).  True when
  // status 200, reused 1 and opened 1.
  func.func private @reuse(%s: !llvm.ptr, %url: !llvm.ptr, %ul: i64, %req: !llvm.ptr, %body: !llvm.ptr, %cap: i64, %line: !llvm.ptr, %opened0: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c200 = arith.constant 200 : i64
    %to = arith.constant 30000000000 : i64
    %rqsz = layout.size @h3_req
    %rqz = arith.constant 0 : i8
    %rqm = llvm.call @memset(%req, %rqz, %rqsz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    layout.store %c1, %req, @h3_req::@flags : i64, !llvm.ptr
    layout.store %to, %req, @h3_req::@timeout : i64, !llvm.ptr
    %st = func.call @h3_request(%url, %ul, %req, %body, %cap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %ru = layout.load %req, @h3_req::@reused : !llvm.ptr -> i64
    %o1 = func.call @h3_pool_stat(%c0) : (i64) -> i64
    %opened = arith.subi %o1, %opened0 : i64
    %m = llvm.mlir.addressof @m_reused : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%ru) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    %tag = llvm.mlir.addressof @s_reuse : !llvm.ptr
    %p0 = func.call @app(%line, %c0, %tag, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %p1 = func.call @app_dec(%line, %p0, %st) : (!llvm.ptr, i64, i64) -> i64
    %p2 = func.call @app_dec(%line, %p1, %ru) : (!llvm.ptr, i64, i64) -> i64
    %p3 = func.call @app_dec(%line, %p2, %opened) : (!llvm.ptr, i64, i64) -> i64
    func.call @send_line(%s, %line, %p3) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %a = arith.cmpi eq, %st, %c200 : i64
    %b = arith.cmpi eq, %ru, %c1 : i64
    %c = arith.cmpi eq, %opened, %c1 : i64
    %ab = arith.andi %a, %b : i1
    %ok = arith.andi %ab, %c : i1
    return %ok : i1
  }

  // Request 3: an open request on url with one HTTP Datagram echoed.
  // Reports "DGRAM open_status send_rc echo_len echo_equal close_status
  // reused"; true when all of it worked.
  func.func private @dgram(%s: !llvm.ptr, %url: !llvm.ptr, %ul: i64, %req: !llvm.ptr, %body: !llvm.ptr, %cap: i64, %line: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c22 = arith.constant 22 : i64
    %c256 = arith.constant 256 : i64
    %c200 = arith.constant 200 : i64
    %cm110 = arith.constant -110 : i64
    %to = arith.constant 30000000000 : i64
    %try = arith.constant 2000000000 : i64
    %z32 = arith.constant 0 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %rqsz = layout.size @h3_req
    %rqz = arith.constant 0 : i8
    %rqm = llvm.call @memset(%req, %rqz, %rqsz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    layout.store %c1, %req, @h3_req::@flags : i64, !llvm.ptr
    layout.store %to, %req, @h3_req::@timeout : i64, !llvm.ptr
    %hp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %rbuf = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %pay = llvm.mlir.addressof @s_payload : !llvm.ptr
    %st = func.call @h3_request_open(%url, %ul, %req, %body, %cap, %hp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
    %open = llvm.icmp "ne" %h, %null : !llvm.ptr
    %res:4 = scf.if %open -> (i64, i64, i1, i64) {
      // (send rc, received length, payload equal), up to 5 rounds.
      %f0 = arith.constant false
      %x:4 = scf.while (%k = %c0, %sr = %c0, %rn = %cm110, %eq = %f0) : (i64, i64, i64, i1) -> (i64, i64, i64, i1) {
        %more = arith.cmpi slt, %k, %c5 : i64
        %lost = arith.cmpi eq, %rn, %cm110 : i64
        %go = arith.andi %more, %lost : i1
        scf.condition(%go) %k, %sr, %rn, %eq : i64, i64, i64, i1
      } do {
      ^bb0(%k: i64, %sr: i64, %rn: i64, %eq: i1):
        %r1 = func.call @h3_datagram_send(%h, %pay, %c22) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %r2 = func.call @h3_datagram_recv(%h, %rbuf, %c256, %try) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %len22 = arith.cmpi eq, %r2, %c22 : i64
        %d = llvm.call @memcmp(%rbuf, %pay, %c22) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %same = arith.cmpi eq, %d, %z32 : i32
        %e = arith.andi %len22, %same : i1
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %k1, %r1, %r2, %e : i64, i64, i64, i1
      }
      %cs = func.call @h3_request_close(%h) : (!llvm.ptr) -> i64
      scf.yield %x#1, %x#2, %x#3, %cs : i64, i64, i1, i64
    } else {
      %f = arith.constant false
      scf.yield %c0, %c0, %f, %st : i64, i64, i1, i64
    }
    %ru = layout.load %req, @h3_req::@reused : !llvm.ptr -> i64
    %tag = llvm.mlir.addressof @s_dgline : !llvm.ptr
    %p0 = func.call @app(%line, %c0, %tag, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %p1 = func.call @app_dec(%line, %p0, %st) : (!llvm.ptr, i64, i64) -> i64
    %p2 = func.call @app_dec(%line, %p1, %res#0) : (!llvm.ptr, i64, i64) -> i64
    %p3 = func.call @app_dec(%line, %p2, %res#1) : (!llvm.ptr, i64, i64) -> i64
    %eqi = arith.extui %res#2 : i1 to i64
    %p4 = func.call @app_dec(%line, %p3, %eqi) : (!llvm.ptr, i64, i64) -> i64
    %p5 = func.call @app_dec(%line, %p4, %res#3) : (!llvm.ptr, i64, i64) -> i64
    %p6 = func.call @app_dec(%line, %p5, %ru) : (!llvm.ptr, i64, i64) -> i64
    func.call @send_line(%s, %line, %p6) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %a = arith.cmpi eq, %st, %c200 : i64
    %b = arith.cmpi eq, %res#0, %c0 : i64
    %c = arith.cmpi eq, %res#3, %c200 : i64
    %ab = arith.andi %a, %b : i1
    %abc = arith.andi %ab, %c : i1
    %ok = arith.andi %abc, %res#2 : i1
    return %ok : i1
  }

  func.func private @session(%s: !llvm.ptr, %gw: i64, %sport: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c17 = arith.constant 17 : i64
    %c300 = arith.constant 300 : i64
    %c443 = arith.constant 443 : i64
    %c2048 = arith.constant 2048 : i64
    %cap = arith.constant 524288 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %h3cfg = func.call @t_tls_server_cfg() : () -> !llvm.ptr
    %r_s = func.call @h3_start(%c443, %h3cfg) : (i64, !llvm.ptr) -> i64
    %r_t = func.call @http_test_routes() : () -> i64
    %r_tbad = arith.cmpi ne, %r_t, %c0 : i64
    %r = arith.select %r_tbad, %r_t, %r_s : i64
    %bad = arith.cmpi slt, %r, %c0 : i64
    cf.cond_br %bad, ^ret(%c1 : i64), ^ready
  ^ready:
    %base = llvm.alloca %c1 x !llvm.array<6 x i64> : (i64) -> !llvm.ptr
    %c4s = arith.constant 4 : i64
    %c10s = arith.constant 10 : i64
    scf.for %k0 = %c4s to %c10s step %c1 : i64 {
      %v0 = func.call @h3_stat(%k0) : (i64) -> i64
      %i0 = arith.subi %k0, %c4s : i64
      %q0p = llvm.getelementptr %base[%i0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v0, %q0p : i64, !llvm.ptr
    }
    %rd = llvm.mlir.addressof @s_ready : !llvm.ptr
    %to = arith.constant 10000000000 : i64
    %w = llvm.call @tcp_send(%s, %rd, %c6, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %line = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %lto = arith.constant 150000000000 : i64
    %n = func.call @read_line(%s, %line, %c2048, %lto) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %isgo = arith.cmpi eq, %n, %c2 : i64
    cf.cond_br %isgo, ^go, ^fail(%line : !llvm.ptr)
  ^go:
    %body = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %req = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %sess = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %sess2 = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %a16 = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    llvm.call @ipa_set4(%a16, %gw) : (!llvm.ptr, i64) -> ()
    %name = llvm.mlir.addressof @s_name : !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    %cp = func.call @dns_cache_put(%name, %c17, %c1, %c0, %a16, %c1, %c300, %now) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    // https://<gateway>:<server>/, https://h3host.ring0.test:<server>/big
    // and .../echo.
    %c128 = arith.constant 128 : i64
    %urls = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %u0 = llvm.getelementptr %urls[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %u1 = llvm.getelementptr %urls[512] : (!llvm.ptr) -> !llvm.ptr, i8
    %u2 = llvm.getelementptr %urls[1024] : (!llvm.ptr) -> !llvm.ptr, i8
    %auth = llvm.getelementptr %urls[1536] : (!llvm.ptr) -> !llvm.ptr, i8
    %hs = llvm.mlir.addressof @s_https : !llvm.ptr
    %c8 = arith.constant 8 : i64
    %ap = func.call @app(%auth, %c0, %hs, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ipt = llvm.getelementptr %auth[%ap] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ipl = llvm.call @ipa_format(%a16, %ipt, %c128) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %authlen = arith.addi %ap, %ipl : i64
    %sr = llvm.mlir.addressof @s_root : !llvm.ptr
    %sb = llvm.mlir.addressof @s_big : !llvm.ptr
    %se = llvm.mlir.addressof @s_echo : !llvm.ptr
    %sn = llvm.mlir.addressof @s_named : !llvm.ptr
    %c25 = arith.constant 25 : i64
    %l0 = func.call @url(%u0, %auth, %authlen, %sport, %sr, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %l1 = func.call @url(%u1, %sn, %c25, %sport, %sb, %c4) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %c5p = arith.constant 5 : i64
    %l2 = func.call @url(%u2, %sn, %c25, %sport, %se, %c5p) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %mg = llvm.mlir.addressof @s_get : !llvm.ptr
    %mp = llvm.mlir.addressof @s_post : !llvm.ptr
    %c3m = arith.constant 3 : i64
    %open0 = func.call @h3_pool_stat(%c0) : (i64) -> i64
    %reuse0 = func.call @h3_pool_stat(%c1) : (i64) -> i64
    %c3b = arith.constant 3 : i64
    %retry0 = func.call @h3_pool_stat(%c3b) : (i64) -> i64
    func.call @fetch(%s, %c0, %u0, %l0, %req, %null, %sess, %body, %cap, %line, %mg, %c3m, %null, %c0, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
    %reuse_ok = func.call @reuse(%s, %u0, %l0, %req, %body, %cap, %line, %open0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %u3 = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %sd = llvm.mlir.addressof @s_dgram : !llvm.ptr
    %c6d = arith.constant 6 : i64
    %l3 = func.call @url(%u3, %auth, %authlen, %sport, %sd, %c6d) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %dgram_ok = func.call @dgram(%s, %u3, %l3, %req, %body, %cap, %line) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    llvm.call @free(%u3) : (!llvm.ptr) -> ()
    func.call @fetch(%s, %c1, %u1, %l1, %req, %sess, %sess2, %body, %cap, %line, %mg, %c3m, %null, %c0, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
    // POST /echo asked to go out in 0-RTT (flag bit 1) on a new connection
    // (bit 2): the host answers 425 and h3_request repeats it after the
    // handshake.
    %clen = arith.constant 5000 : i64
    %content = llvm.call @alloc(%clen) : (i64) -> !llvm.ptr
    func.call @http_test_pattern(%content, %c0, %clen) : (!llvm.ptr, i64, i64) -> ()
    %sess3 = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %c6f = arith.constant 6 : i64
    func.call @fetch(%s, %c2, %u2, %l2, %req, %sess2, %sess3, %body, %cap, %line, %mp, %c4, %content, %clen, %c6f) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
    llvm.call @free(%content) : (!llvm.ptr) -> ()
    llvm.call @free(%sess3) : (!llvm.ptr) -> ()
    // Every pooled connection sends GOAWAY and closes.
    %closed = func.call @h3_pool_close_all() : () -> i64
    %c3p = arith.constant 3 : i64
    %po1 = func.call @h3_pool_stat(%c0) : (i64) -> i64
    %pr1 = func.call @h3_pool_stat(%c1) : (i64) -> i64
    %pt1 = func.call @h3_pool_stat(%c3p) : (i64) -> i64
    %po = arith.subi %po1, %open0 : i64
    %pr = arith.subi %pr1, %reuse0 : i64
    %pt = arith.subi %pt1, %retry0 : i64
    %ptag = llvm.mlir.addressof @s_pool : !llvm.ptr
    %c4p = arith.constant 4 : i64
    %q1 = func.call @app(%line, %c0, %ptag, %c4p) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %q2 = func.call @app_dec(%line, %q1, %closed) : (!llvm.ptr, i64, i64) -> i64
    %q3 = func.call @app_dec(%line, %q2, %po) : (!llvm.ptr, i64, i64) -> i64
    %q4 = func.call @app_dec(%line, %q3, %pr) : (!llvm.ptr, i64, i64) -> i64
    %q5 = func.call @app_dec(%line, %q4, %pt) : (!llvm.ptr, i64, i64) -> i64
    func.call @send_line(%s, %line, %q5) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %sp = llvm.mlir.addressof @s_stats : !llvm.ptr
    %q0 = func.call @app(%line, %c0, %sp, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %fin = scf.for %k = %c4 to %c10 step %c1 iter_args(%pos = %q0) -> (i64) : i64 {
      %vn = func.call @h3_stat(%k) : (i64) -> i64
      %bi = arith.subi %k, %c4 : i64
      %bq = llvm.getelementptr %base[%bi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %bv = llvm.load %bq : !llvm.ptr -> i64
      %v = arith.subi %vn, %bv : i64
      %p1 = func.call @app_dec(%line, %pos, %v) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %p1 : i64
    }
    func.call @send_line(%s, %line, %fin) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @free(%body) : (!llvm.ptr) -> ()
    llvm.call @free(%req) : (!llvm.ptr) -> ()
    llvm.call @free(%sess) : (!llvm.ptr) -> ()
    llvm.call @free(%sess2) : (!llvm.ptr) -> ()
    llvm.call @free(%a16) : (!llvm.ptr) -> ()
    llvm.call @free(%urls) : (!llvm.ptr) -> ()
    %n2 = func.call @read_line(%s, %line, %c2048, %lto) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %m = llvm.mlir.addressof @m_line : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %pos2 = arith.maxsi %n2, %c0 : i64
    func.call @st8(%line, %pos2, %c0) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @puts(%line) : (!llvm.ptr) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    %is7 = arith.cmpi eq, %n2, %c7 : i64
    %okline = scf.if %is7 -> (i1) {
      %d = llvm.mlir.addressof @s_doneok : !llvm.ptr
      %cmp = llvm.call @memcmp(%line, %d, %c7) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z = arith.constant 0 : i32
      %same = arith.cmpi eq, %cmp, %z : i32
      scf.yield %same : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    llvm.call @free(%line) : (!llvm.ptr) -> ()
    %c4r = arith.constant 4 : i64
    %c5r = arith.constant 5 : i64
    %r5 = arith.select %dgram_ok, %c0, %c5r : i64
    %r4 = arith.select %reuse_ok, %r5, %c4r : i64
    %res = arith.select %okline, %r4, %c2 : i64
    cf.br ^ret(%res : i64)
  ^fail(%fl: !llvm.ptr):
    llvm.call @free(%fl) : (!llvm.ptr) -> ()
    %c3 = arith.constant 3 : i64
    cf.br ^ret(%c3 : i64)
  ^ret(%rv: i64):
    return %rv : i64
  }

  func.func @test_h3_client_host() -> i64 attributes {test.cases = "h3-client", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %np = llvm.call @net_pairs() : () -> i64
    %dev = arith.cmpi ne, %np, %c0 : i64
    %lease = scf.if %dev -> (i1) {
      %t = arith.constant 20000000000 : i64
      %w = llvm.call @dhcp_wait(%t) : (i64) -> i64
      %ok = arith.cmpi eq, %w, %c0 : i64
      scf.yield %ok : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r = scf.if %lease -> (i64) {
      %host = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
      %gw = llvm.call @t_gateway4() : () -> i64
      llvm.call @ipa_set4(%host, %gw) : (!llvm.ptr, i64) -> ()
      %kc = llvm.mlir.addressof @k_ctrl : !llvm.ptr
      %ks = llvm.mlir.addressof @k_server : !llvm.ptr
      %c4k = arith.constant 4 : i64
      %c6k = arith.constant 6 : i64
      %port = llvm.call @t_port(%kc, %c4k) : (!llvm.ptr, i64) -> i64
      %sport = llvm.call @t_port(%ks, %c6k) : (!llvm.ptr, i64) -> i64
      %cto = arith.constant 3000000000 : i64
      %ti = llvm.call @tcp_connect(%host, %port, %cto) : (!llvm.ptr, i64, i64) -> i64
      %conn = arith.cmpi sge, %ti, %c0 : i64
      %x = scf.if %conn -> (i64) {
        %s = llvm.inttoptr %ti : i64 to !llvm.ptr
        %v = func.call @session(%s, %gw, %sport) : (!llvm.ptr, i64, i64) -> i64
        llvm.call @tcp_close(%s) : (!llvm.ptr) -> ()
        scf.yield %v : i64
      } else {
        %m = llvm.mlir.addressof @m_nopeer : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %e = arith.subi %c0, %ti : i64
        llvm.call @putu64(%e) : (i64) -> ()
        %nl = arith.constant 10 : i8
        llvm.call @putc(%nl) : (i8) -> ()
        %nopeer = arith.constant 91 : i64
        scf.yield %nopeer : i64
      }
      llvm.call @free(%host) : (!llvm.ptr) -> ()
      scf.yield %x : i64
    } else {
      %m = llvm.mlir.addressof @m_nodev : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      %nodev = arith.constant 90 : i64
      scf.yield %nodev : i64
    }
    return %r : i64
  }
}
