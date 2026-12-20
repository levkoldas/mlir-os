// HTTP/3 client (net/quic/h3client.mlir) against the guest's own HTTP/3
// server (net/quic/h3.mlir, h3_start(443, the test certificate of test/net/tls_fixture.mlir)) over UDP to our own address
// (ip4 loops it back).  Needs a network device with a DHCP lease (every
// user-network verify case); without one the test reports that and passes.
//
// test_h3_loopback checks, first failing check returned (1-based):
//   1 h3_start(443) (0 also when it already runs on 443) and the test
//     routes (net/http_routes.mlir)
//   2-3 GET https://<own address>/bytes/100000: 200, 100000 bytes equal to
//       http_test_pattern
//   4 the client inserted into the server's table, referenced it and got
//     a Section Acknowledgment (request side of the dynamic table)
//   5 the client received inserts and decoded dynamic references in the
//     response (response side)
//   6 a session ticket was stored
//   7 GET https://h3.ring0.test/ through the resolver cache
//     (dns_cache_put) offering that session: 200 with the status page,
//     the request sent as 0-RTT data the server accepted
//   8 GET /nope: 404 "Not Found" (the reason phrase, net/httproute.mlir)
//   9 /bytes/5000 into a 1000-byte buffer: -90 (EMSGSIZE)
//   10 "http://..." is -22
//   11 server h3_stat 4, 5, 7, 8, 9 (QPACK inserts / references in both
//      directions, acknowledgments) are all non-zero
//   12 POST https://h3.ring0.test/echo with 3000 bytes of content, asked
//      to go out in 0-RTT (flag bit 1) on a new connection (flag bit 2:
//      check 7's is pooled) with the session of check 8: the server
//      accepted the 0-RTT data but answered the unsafe request 425 Too
//      Early (h3_stat 10 grew), the client repeated it after the handshake
//      (out 144 = 1) and got 200 with the content echoed
//   13 the same POST without flag bits 1 and 2 (with check 12's session):
//      it goes out on check 12's pooled connection, no 425 (h3_stat 10
//      unchanged, no repetition), 200 with the content
// The pooled connections are closed at the end (h3_pool_close_all) and the
// test waits until the server freed its side of them (both tests,
// t_h3_settle of h3_settle.mlir).
//
// test_h3_goaway (graceful shutdown, RFC 9114 §5.2), first failing check:
//   1 h3_start(443, the test certificate) and the test routes
//   2 GET https://<own address>:443/bytes/100 on a new connection (out
//     152 = 0): 200
//   3 the same GET again: 200 on the pooled connection (out 152 = 1),
//     h3_pool_stat 0 grew by 1 and 1 by 1 over checks 2-3
//   4 h3_shutdown() = 0 and the server sent GOAWAY within 2 s (h3_stat 11
//     grew)
//   5 the same GET again: 200 on a new connection (out 152 = 0; the
//     pooled one saw the GOAWAY, or its request was refused with
//     H3_REQUEST_REJECTED and repeated), h3_pool_stat 0 grew by 1
//   6 the same GET again: 200 on that new, pooled connection
//   7 h3_pool_close_all() closed at least one connection and the pool is
//     empty (h3_pool_stat 2 = 0)
module {
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @net_pairs() -> i64
  llvm.func @net_addr4() -> i64
  llvm.func @dhcp_wait(i64) -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  func.func private @ipa_format(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @dns_cache_put(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
  func.func private @h3_start(i64, !llvm.ptr) -> i64
  func.func private @t_tls_server_cfg() -> !llvm.ptr
  func.func private @http_test_routes() -> i64
  func.func private @h3_stat(i64) -> i64
  func.func private @http_test_pattern(!llvm.ptr, i64, i64)
  func.func private @h3_request(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @h3_pool_close_all() -> i64
  func.func private @h3_pool_stat(i64) -> i64
  func.func private @h3_shutdown() -> i64
  llvm.func @sleep_ns(i64) -> i1
  func.func private @h3_endpoint() -> !llvm.ptr
  func.func private @t_h3_settle()
  func.func private @quic_ep_stat(!llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @m_nodev("h3 loopback: no network device or lease, skipped\0A\00")
  llvm.mlir.global internal constant @m_sum("h3 loopback: check \00")
  llvm.mlir.global internal constant @m_cli(" client qpack ins/refs/acks sent \00")
  llvm.mlir.global internal constant @m_rcv(" ins/refs received \00")
  llvm.mlir.global internal constant @m_srv(" server h3_stat 4..9 \00")
  llvm.mlir.global internal constant @m_post(" post status/length/0-RTT/repeated \00")
  llvm.mlir.global internal constant @m_425(" 425s \00")
  llvm.mlir.global internal constant @m_zrx(" server 0-RTT packets \00")
  llvm.mlir.global internal constant @s_https("https://")
  llvm.mlir.global internal constant @s_http("http://127.0.0.1/")
  llvm.mlir.global internal constant @s_bytes("/bytes/100000")
  llvm.mlir.global internal constant @s_small("/bytes/5000")
  llvm.mlir.global internal constant @s_nope(":443/nope")
  llvm.mlir.global internal constant @s_name("h3.ring0.test")
  llvm.mlir.global internal constant @s_byname("https://h3.ring0.test/")
  llvm.mlir.global internal constant @s_notfound("Not Found")
  llvm.mlir.global internal constant @s_title("<title>ring0</title>")
  llvm.mlir.global internal constant @s_echo("https://h3.ring0.test/echo")
  llvm.mlir.global internal constant @s_post("POST")
  llvm.mlir.global internal constant @s_b100(":443/bytes/100")
  llvm.mlir.global internal constant @m_goaway("h3 goaway: failover/opened/retried \00")

  // dst = "https://" ip suffix: length.
  func.func private @url(%dst: !llvm.ptr, %ip: !llvm.ptr, %il: i64, %sfx: !llvm.ptr, %sl: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %pre = llvm.mlir.addressof @s_https : !llvm.ptr
    %x0 = llvm.call @memcpy(%dst, %pre, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %d1 = llvm.getelementptr %dst[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x1 = llvm.call @memcpy(%d1, %ip, %il) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %o2 = arith.addi %c8, %il : i64
    %d2 = llvm.getelementptr %dst[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x2 = llvm.call @memcpy(%d2, %sfx, %sl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %n = arith.addi %o2, %sl : i64
    return %n : i64
  }
  // POST with content via h3_request (flags as given plus no certificate
  // verification).
  func.func private @post(%u: !llvm.ptr, %ul: i64, %req: !llvm.ptr, %body: !llvm.ptr, %cap: i64, %session: !llvm.ptr, %content: !llvm.ptr, %clen: i64, %flags: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %to = arith.constant 20000000000 : i64
    %rqsz = layout.size @h3_req
    %rqz = arith.constant 0 : i8
    %rqm = llvm.call @memset(%req, %rqz, %rqsz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %f = arith.ori %flags, %c1 : i64
    layout.store %f, %req, @h3_req::@flags : i64, !llvm.ptr
    layout.store %to, %req, @h3_req::@timeout : i64, !llvm.ptr
    %sq = layout.addr %req, @h3_req::@session : !llvm.ptr
    llvm.store %session, %sq : !llvm.ptr, !llvm.ptr
    %oq = layout.addr %req, @h3_req::@session_out : !llvm.ptr
    llvm.store %session, %oq : !llvm.ptr, !llvm.ptr
    %m = llvm.mlir.addressof @s_post : !llvm.ptr
    %mq = layout.addr %req, @h3_req::@method : !llvm.ptr
    llvm.store %m, %mq : !llvm.ptr, !llvm.ptr
    layout.store %c4, %req, @h3_req::@method_len : i64, !llvm.ptr
    %cq = layout.addr %req, @h3_req::@content : !llvm.ptr
    llvm.store %content, %cq : !llvm.ptr, !llvm.ptr
    layout.store %clen, %req, @h3_req::@content_len : i64, !llvm.ptr
    %r = func.call @h3_request(%u, %ul, %req, %body, %cap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  // A POST /echo check: status 200, the body equals the content, the
  // 0-RTT outcome (unless zrtt < 0) and the repetitions as wanted.
  func.func private @echo_ok(%st: i64, %req: !llvm.ptr, %body: !llvm.ptr, %content: !llvm.ptr, %clen: i64, %zrtt: i64, %tries: i64) -> i1 {
    %c200 = arith.constant 200 : i64
    %z32 = arith.constant 0 : i32
    %bl = layout.load %req, @h3_req::@body_len : !llvm.ptr -> i64
    %zo = layout.load %req, @h3_req::@zrtt : !llvm.ptr -> i64
    %rt = layout.load %req, @h3_req::@retried : !llvm.ptr -> i64
    %d = llvm.call @memcmp(%body, %content, %clen) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %a = arith.cmpi eq, %st, %c200 : i64
    %b = arith.cmpi eq, %bl, %clen : i64
    %c = arith.cmpi eq, %d, %z32 : i32
    %e0 = arith.cmpi eq, %zo, %zrtt : i64
    %c0e = arith.constant 0 : i64
    %anyz = arith.cmpi slt, %zrtt, %c0e : i64
    %e = arith.ori %e0, %anyz : i1
    %g = arith.cmpi eq, %rt, %tries : i64
    %ab = arith.andi %a, %b : i1
    %abc = arith.andi %ab, %c : i1
    %abce = arith.andi %abc, %e : i1
    %all = arith.andi %abce, %g : i1
    return %all : i1
  }
  // h3_request (GET) without certificate verification; req is zeroed
  // first.
  func.func private @http_get_req(%u: !llvm.ptr, %ul: i64, %req: !llvm.ptr, %body: !llvm.ptr, %cap: i64, %session: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %to = arith.constant 20000000000 : i64
    %rqsz = layout.size @h3_req
    %rqz = arith.constant 0 : i8
    %rqm = llvm.call @memset(%req, %rqz, %rqsz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    layout.store %c1, %req, @h3_req::@flags : i64, !llvm.ptr
    layout.store %to, %req, @h3_req::@timeout : i64, !llvm.ptr
    %sq = layout.addr %req, @h3_req::@session : !llvm.ptr
    llvm.store %session, %sq : !llvm.ptr, !llvm.ptr
    %oq = layout.addr %req, @h3_req::@session_out : !llvm.ptr
    llvm.store %session, %oq : !llvm.ptr, !llvm.ptr
    %r = func.call @h3_request(%u, %ul, %req, %body, %cap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  // needle occurs in hay[0..n).
  func.func private @contains(%hay: !llvm.ptr, %n: i64, %needle: !llvm.ptr, %nl: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = arith.constant 0 : i32
    %f = arith.constant false
    %t = arith.constant true
    %short = arith.cmpi ult, %n, %nl : i64
    cf.cond_br %short, ^ret(%f : i1), ^loop(%c0 : i64)
  ^loop(%i: i64):
    %last = arith.subi %n, %nl : i64
    %end = arith.cmpi ugt, %i, %last : i64
    cf.cond_br %end, ^ret(%f : i1), ^cmp
  ^cmp:
    %p = llvm.getelementptr %hay[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %d = llvm.call @memcmp(%p, %needle, %nl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %hit = arith.cmpi eq, %d, %z : i32
    %i1 = arith.addi %i, %c1 : i64
    cf.cond_br %hit, ^ret(%t : i1), ^loop(%i1 : i64)
  ^ret(%r: i1):
    return %r : i1
  }

  func.func private @run() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c13 = arith.constant 13 : i64
    %c17 = arith.constant 17 : i64
    %c20 = arith.constant 20 : i64
    %c22 = arith.constant 22 : i64
    %c64 = arith.constant 64 : i64
    %c200 = arith.constant 200 : i64
    %c300 = arith.constant 300 : i64
    %c404 = arith.constant 404 : i64
    %c443 = arith.constant 443 : i64
    %c1000 = arith.constant 1000 : i64
    %big = arith.constant 100000 : i64
    %cap = arith.constant 131072 : i64
    %c2048 = arith.constant 2048 : i64
    %emsgsize = arith.constant -90 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %h3cfg = func.call @t_tls_server_cfg() : () -> !llvm.ptr
    %rs_s = func.call @h3_start(%c443, %h3cfg) : (i64, !llvm.ptr) -> i64
    %rs_t = func.call @http_test_routes() : () -> i64
    %rs_tbad = arith.cmpi ne, %rs_t, %c0 : i64
    %rs = arith.select %rs_tbad, %rs_t, %rs_s : i64
    %ok1 = arith.cmpi eq, %rs, %c0 : i64
    cf.cond_br %ok1, ^go, ^ret(%c1 : i64)
  ^go:
    %body = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %want = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %req = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %sess = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %sess2 = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %u = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %ip = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
    %a16 = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
    %me = llvm.call @net_addr4() : () -> i64
    llvm.call @ipa_set4(%a16, %me) : (!llvm.ptr, i64) -> ()
    %il = func.call @ipa_format(%a16, %ip, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %sb = llvm.mlir.addressof @s_bytes : !llvm.ptr
    %ul = func.call @url(%u, %ip, %il, %sb, %c13) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %st2 = func.call @http_get_req(%u, %ul, %req, %body, %cap, %sess) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %ok2 = arith.cmpi eq, %st2, %c200 : i64
    %blen = layout.load %req, @h3_req::@body_len : !llvm.ptr -> i64
    func.call @http_test_pattern(%want, %c0, %big) : (!llvm.ptr, i64, i64) -> ()
    %d = llvm.call @memcmp(%body, %want, %big) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z32 = arith.constant 0 : i32
    %same = arith.cmpi eq, %d, %z32 : i32
    %lenok = arith.cmpi eq, %blen, %big : i64
    %ok3 = arith.andi %same, %lenok : i1
    %ins_s = layout.load %req, @h3_req::@qp_inserts_sent : !llvm.ptr -> i64
    %refs_s = layout.load %req, @h3_req::@qp_refs_enc : !llvm.ptr -> i64
    %acks = layout.load %req, @h3_req::@qp_acks : !llvm.ptr -> i64
    %ins_r = layout.load %req, @h3_req::@qp_inserts_rcvd : !llvm.ptr -> i64
    %refs_r = layout.load %req, @h3_req::@qp_refs_dec : !llvm.ptr -> i64
    %stored = layout.load %req, @h3_req::@session_stored : !llvm.ptr -> i64
    %a0 = arith.cmpi ugt, %ins_s, %c0 : i64
    %a1 = arith.cmpi ugt, %refs_s, %c0 : i64
    %a2 = arith.cmpi ugt, %acks, %c0 : i64
    %a01 = arith.andi %a0, %a1 : i1
    %ok4 = arith.andi %a01, %a2 : i1
    %b0 = arith.cmpi ugt, %ins_r, %c0 : i64
    %b1 = arith.cmpi ugt, %refs_r, %c0 : i64
    %ok5 = arith.andi %b0, %b1 : i1
    %ok6 = arith.cmpi eq, %stored, %c1 : i64
    // 7: by name through the resolver cache, resuming the session.
    %name = llvm.mlir.addressof @s_name : !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    %cp = func.call @dns_cache_put(%name, %c13, %c1, %c0, %a16, %c1, %c300, %now) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
    %byname = llvm.mlir.addressof @s_byname : !llvm.ptr
    %x = llvm.call @memcpy(%sess2, %sess, %c2048) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %st7 = func.call @http_get_req(%byname, %c22, %req, %body, %cap, %sess2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %l7 = layout.load %req, @h3_req::@body_len : !llvm.ptr -> i64
    %title = llvm.mlir.addressof @s_title : !llvm.ptr
    %has = func.call @contains(%body, %l7, %title, %c20) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %s7 = arith.cmpi eq, %st7, %c200 : i64
    %ok7a = arith.andi %s7, %has : i1
    // The resumed request went out as accepted 0-RTT data.
    %z7 = layout.load %req, @h3_req::@zrtt : !llvm.ptr -> i64
    %c2z = arith.constant 2 : i64
    %acc7 = arith.cmpi eq, %z7, %c2z : i64
    %ok7 = arith.andi %ok7a, %acc7 : i1
    // 8: 404.
    %np = llvm.mlir.addressof @s_nope : !llvm.ptr
    %nl = arith.constant 9 : i64
    %ul8 = func.call @url(%u, %ip, %il, %np, %nl) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    // (Its connection leaves a fresh session ticket for check 12: a
    // resumed 0-RTT exchange may finish before its own ticket arrives.)
    %sess3 = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %st8 = func.call @http_get_req(%u, %ul8, %req, %body, %cap, %sess3) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %l8 = layout.load %req, @h3_req::@body_len : !llvm.ptr -> i64
    %nf = llvm.mlir.addressof @s_notfound : !llvm.ptr
    %d8 = llvm.call @memcmp(%body, %nf, %c9) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %e8a = arith.cmpi eq, %st8, %c404 : i64
    %e8b = arith.cmpi eq, %l8, %c9 : i64
    %e8c = arith.cmpi eq, %d8, %z32 : i32
    %e8 = arith.andi %e8a, %e8b : i1
    %ok8 = arith.andi %e8, %e8c : i1
    // 9: body larger than the buffer.
    %sm = llvm.mlir.addressof @s_small : !llvm.ptr
    %c11 = arith.constant 11 : i64
    %ul9 = func.call @url(%u, %ip, %il, %sm, %c11) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %st9 = func.call @http_get_req(%u, %ul9, %req, %body, %c1000, %null) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %ok9 = arith.cmpi eq, %st9, %emsgsize : i64
    // 10: only https URLs.
    %hp = llvm.mlir.addressof @s_http : !llvm.ptr
    %st10 = func.call @http_get_req(%hp, %c17, %req, %body, %cap, %null) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %ok10 = arith.cmpi eq, %st10, %einval : i64
    // 12: POST in 0-RTT (flag bit 1): 425, repeated after the handshake.
    %clen = arith.constant 3000 : i64
    %content = llvm.call @alloc(%clen) : (i64) -> !llvm.ptr
    %c3000 = arith.constant 3000 : i64
    func.call @http_test_pattern(%content, %c1000, %c3000) : (!llvm.ptr, i64, i64) -> ()
    %ten = arith.constant 10 : i64
    %e0 = func.call @h3_stat(%ten) : (i64) -> i64
    %zep = func.call @h3_endpoint() : () -> !llvm.ptr
    %k15z = arith.constant 15 : i64
    %zr0 = func.call @quic_ep_stat(%zep, %k15z) : (!llvm.ptr, i64) -> i64
    %eu = llvm.mlir.addressof @s_echo : !llvm.ptr
    %c26 = arith.constant 26 : i64
    %c2f = arith.constant 6 : i64
    %st12 = func.call @post(%eu, %c26, %req, %body, %cap, %sess3, %content, %clen, %c2f) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %e1 = func.call @h3_stat(%ten) : (i64) -> i64
    %zr1 = func.call @quic_ep_stat(%zep, %k15z) : (!llvm.ptr, i64) -> i64
    %c2a = arith.constant 2 : i64
    %ok12a = func.call @echo_ok(%st12, %req, %body, %content, %clen, %c2a, %c1) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
    %pl12 = layout.load %req, @h3_req::@body_len : !llvm.ptr -> i64
    %pz12 = layout.load %req, @h3_req::@zrtt : !llvm.ptr -> i64
    %pr12 = layout.load %req, @h3_req::@retried : !llvm.ptr -> i64
    %grew = arith.cmpi ugt, %e1, %e0 : i64
    %ok12 = arith.andi %ok12a, %grew : i1
    // 13: the same POST without the flag: no 425, no repetition.
    %st13 = func.call @post(%eu, %c26, %req, %body, %cap, %sess3, %content, %clen, %c0) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %e2 = func.call @h3_stat(%ten) : (i64) -> i64
    %anyz = arith.constant -1 : i64
    %ok13a = func.call @echo_ok(%st13, %req, %body, %content, %clen, %anyz, %c0) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
    %same13 = arith.cmpi eq, %e2, %e1 : i64
    %ok13 = arith.andi %ok13a, %same13 : i1
    llvm.call @free(%content) : (!llvm.ptr) -> ()
    llvm.call @free(%sess3) : (!llvm.ptr) -> ()
    // 11: server-side QPACK counters.
    %h4 = func.call @h3_stat(%c4) : (i64) -> i64
    %h5 = func.call @h3_stat(%c5) : (i64) -> i64
    %c6 = arith.constant 6 : i64
    %h6 = func.call @h3_stat(%c6) : (i64) -> i64
    %h7 = func.call @h3_stat(%c7) : (i64) -> i64
    %h8 = func.call @h3_stat(%c8) : (i64) -> i64
    %h9 = func.call @h3_stat(%c9) : (i64) -> i64
    %m4 = arith.minui %h4, %h5 : i64
    %m7 = arith.minui %h7, %h8 : i64
    %m47 = arith.minui %m4, %m7 : i64
    %m = arith.minui %m47, %h9 : i64
    %ok11 = arith.cmpi ugt, %m, %c0 : i64
    %ms = llvm.mlir.addressof @m_sum : !llvm.ptr
    llvm.call @puts(%ms) : (!llvm.ptr) -> ()
    llvm.call @putu64(%st2) : (i64) -> ()
    %sp = arith.constant 32 : i8
    llvm.call @putc(%sp) : (i8) -> ()
    llvm.call @putu64(%blen) : (i64) -> ()
    %mc = llvm.mlir.addressof @m_cli : !llvm.ptr
    llvm.call @puts(%mc) : (!llvm.ptr) -> ()
    llvm.call @putu64(%ins_s) : (i64) -> ()
    llvm.call @putc(%sp) : (i8) -> ()
    llvm.call @putu64(%refs_s) : (i64) -> ()
    llvm.call @putc(%sp) : (i8) -> ()
    llvm.call @putu64(%acks) : (i64) -> ()
    %mr = llvm.mlir.addressof @m_rcv : !llvm.ptr
    llvm.call @puts(%mr) : (!llvm.ptr) -> ()
    llvm.call @putu64(%ins_r) : (i64) -> ()
    llvm.call @putc(%sp) : (i8) -> ()
    llvm.call @putu64(%refs_r) : (i64) -> ()
    %msv = llvm.mlir.addressof @m_srv : !llvm.ptr
    llvm.call @puts(%msv) : (!llvm.ptr) -> ()
    llvm.call @putu64(%h4) : (i64) -> ()
    llvm.call @putc(%sp) : (i8) -> ()
    llvm.call @putu64(%h5) : (i64) -> ()
    llvm.call @putc(%sp) : (i8) -> ()
    llvm.call @putu64(%h6) : (i64) -> ()
    llvm.call @putc(%sp) : (i8) -> ()
    llvm.call @putu64(%h7) : (i64) -> ()
    llvm.call @putc(%sp) : (i8) -> ()
    llvm.call @putu64(%h8) : (i64) -> ()
    llvm.call @putc(%sp) : (i8) -> ()
    llvm.call @putu64(%h9) : (i64) -> ()
    %mpo = llvm.mlir.addressof @m_post : !llvm.ptr
    llvm.call @puts(%mpo) : (!llvm.ptr) -> ()
    llvm.call @putu64(%st12) : (i64) -> ()
    llvm.call @putc(%sp) : (i8) -> ()
    llvm.call @putu64(%pl12) : (i64) -> ()
    llvm.call @putc(%sp) : (i8) -> ()
    llvm.call @putu64(%pz12) : (i64) -> ()
    llvm.call @putc(%sp) : (i8) -> ()
    llvm.call @putu64(%pr12) : (i64) -> ()
    %m425 = llvm.mlir.addressof @m_425 : !llvm.ptr
    llvm.call @puts(%m425) : (!llvm.ptr) -> ()
    %d425 = arith.subi %e1, %e0 : i64
    llvm.call @putu64(%d425) : (i64) -> ()
    %mzr = llvm.mlir.addressof @m_zrx : !llvm.ptr
    llvm.call @puts(%mzr) : (!llvm.ptr) -> ()
    %dzr = arith.subi %zr1, %zr0 : i64
    llvm.call @putu64(%dzr) : (i64) -> ()
    %nlc = arith.constant 10 : i8
    llvm.call @putc(%nlc) : (i8) -> ()
    llvm.call @free(%body) : (!llvm.ptr) -> ()
    llvm.call @free(%want) : (!llvm.ptr) -> ()
    llvm.call @free(%req) : (!llvm.ptr) -> ()
    llvm.call @free(%sess) : (!llvm.ptr) -> ()
    llvm.call @free(%sess2) : (!llvm.ptr) -> ()
    llvm.call @free(%u) : (!llvm.ptr) -> ()
    llvm.call @free(%ip) : (!llvm.ptr) -> ()
    llvm.call @free(%a16) : (!llvm.ptr) -> ()
    %closed = func.call @h3_pool_close_all() : () -> i64
    func.call @t_h3_settle() : () -> ()
    %c12r = arith.constant 12 : i64
    %c13r = arith.constant 13 : i64
    %r12 = arith.select %ok13, %c0, %c13r : i64
    %r11 = arith.select %ok12, %r12, %c12r : i64
    %r10 = arith.select %ok11, %r11, %c11 : i64
    %r9 = arith.select %ok10, %r10, %c10 : i64
    %r8 = arith.select %ok9, %r9, %c9 : i64
    %r7 = arith.select %ok8, %r8, %c8 : i64
    %r6 = arith.select %ok7, %r7, %c7 : i64
    %r5 = arith.select %ok6, %r6, %c6 : i64
    %r4 = arith.select %ok5, %r5, %c5 : i64
    %r3 = arith.select %ok4, %r4, %c4 : i64
    %c3 = arith.constant 3 : i64
    %c2 = arith.constant 2 : i64
    %r2 = arith.select %ok3, %r3, %c3 : i64
    %r1 = arith.select %ok2, %r2, %c2 : i64
    cf.br ^ret(%r1 : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  func.func @test_h3_loopback() -> i64 {
    %c0 = arith.constant 0 : i64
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
      %v = func.call @run() : () -> i64
      scf.yield %v : i64
    } else {
      %m = llvm.mlir.addressof @m_nodev : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // One GET of url (http_get_req): status 200 and out 152 = reused.
  func.func private @get_on(%u: !llvm.ptr, %ul: i64, %req: !llvm.ptr, %body: !llvm.ptr, %cap: i64, %reused: i64) -> i1 {
    %c200 = arith.constant 200 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = func.call @http_get_req(%u, %ul, %req, %body, %cap, %null) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %ru = layout.load %req, @h3_req::@reused : !llvm.ptr -> i64
    %a = arith.cmpi eq, %st, %c200 : i64
    %b = arith.cmpi eq, %ru, %reused : i64
    %ok = arith.andi %a, %b : i1
    return %ok : i1
  }

  // h3_stat 11 (GOAWAY frames sent) above g0 within 2 s.
  func.func private @goaway_sent(%g0: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %c200 = arith.constant 200 : i64
    %ms10 = arith.constant 10000000 : i64
    %r:2 = scf.while (%i = %c0, %seen = %c0) : (i64, i64) -> (i64, i64) {
      %g = func.call @h3_stat(%c11) : (i64) -> i64
      %grew = arith.cmpi sgt, %g, %g0 : i64
      %gi = arith.extui %grew : i1 to i64
      %wait = arith.cmpi slt, %i, %c200 : i64
      %t = arith.constant true
      %ng = arith.xori %grew, %t : i1
      %go = arith.andi %wait, %ng : i1
      scf.condition(%go) %i, %gi : i64, i64
    } do {
    ^bb0(%i: i64, %seen: i64):
      %s = llvm.call @sleep_ns(%ms10) : (i64) -> i1
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1, %seen : i64, i64
    }
    %ok = arith.cmpi ne, %r#1, %c0 : i64
    return %ok : i1
  }

  func.func private @goaway_run() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c11 = arith.constant 11 : i64
    %c14 = arith.constant 14 : i64
    %c64 = arith.constant 64 : i64
    %c443 = arith.constant 443 : i64
    %c2048 = arith.constant 2048 : i64
    %cap = arith.constant 4096 : i64
    %h3cfg = func.call @t_tls_server_cfg() : () -> !llvm.ptr
    %rs_s = func.call @h3_start(%c443, %h3cfg) : (i64, !llvm.ptr) -> i64
    %rs_t = func.call @http_test_routes() : () -> i64
    %rs_tbad = arith.cmpi ne, %rs_t, %c0 : i64
    %rs = arith.select %rs_tbad, %rs_t, %rs_s : i64
    %ok1 = arith.cmpi eq, %rs, %c0 : i64
    cf.cond_br %ok1, ^go, ^ret(%c1 : i64)
  ^go:
    %body = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %req = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %u = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %ip = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
    %a16 = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
    %me = llvm.call @net_addr4() : () -> i64
    llvm.call @ipa_set4(%a16, %me) : (!llvm.ptr, i64) -> ()
    %il = func.call @ipa_format(%a16, %ip, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %sfx = llvm.mlir.addressof @s_b100 : !llvm.ptr
    %ul = func.call @url(%u, %ip, %il, %sfx, %c14) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %x0 = func.call @h3_pool_close_all() : () -> i64
    %o0 = func.call @h3_pool_stat(%c0) : (i64) -> i64
    %p0 = func.call @h3_pool_stat(%c1) : (i64) -> i64
    %ok2 = func.call @get_on(%u, %ul, %req, %body, %cap, %c0) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %ok3a = func.call @get_on(%u, %ul, %req, %body, %cap, %c1) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %o1 = func.call @h3_pool_stat(%c0) : (i64) -> i64
    %p1 = func.call @h3_pool_stat(%c1) : (i64) -> i64
    %do1 = arith.subi %o1, %o0 : i64
    %dp1 = arith.subi %p1, %p0 : i64
    %e1 = arith.cmpi eq, %do1, %c1 : i64
    %e2 = arith.cmpi eq, %dp1, %c1 : i64
    %e12 = arith.andi %e1, %e2 : i1
    %ok3 = arith.andi %ok3a, %e12 : i1
    %g0 = func.call @h3_stat(%c11) : (i64) -> i64
    %sd = func.call @h3_shutdown() : () -> i64
    %sent = func.call @goaway_sent(%g0) : (i64) -> i1
    %sdok = arith.cmpi eq, %sd, %c0 : i64
    %ok4 = arith.andi %sdok, %sent : i1
    %ok5a = func.call @get_on(%u, %ul, %req, %body, %cap, %c0) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %o2 = func.call @h3_pool_stat(%c0) : (i64) -> i64
    %do2 = arith.subi %o2, %o1 : i64
    %e3 = arith.cmpi eq, %do2, %c1 : i64
    %ok5 = arith.andi %ok5a, %e3 : i1
    %ok6 = func.call @get_on(%u, %ul, %req, %body, %cap, %c1) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %rt = func.call @h3_pool_stat(%c3) : (i64) -> i64
    %closed = func.call @h3_pool_close_all() : () -> i64
    %left = func.call @h3_pool_stat(%c2) : (i64) -> i64
    %e4 = arith.cmpi sge, %closed, %c1 : i64
    %e5 = arith.cmpi eq, %left, %c0 : i64
    %ok7 = arith.andi %e4, %e5 : i1
    func.call @t_h3_settle() : () -> ()
    %mg = llvm.mlir.addressof @m_goaway : !llvm.ptr
    llvm.call @puts(%mg) : (!llvm.ptr) -> ()
    %oks = arith.extui %ok5 : i1 to i64
    llvm.call @putu64(%oks) : (i64) -> ()
    %sp = arith.constant 32 : i8
    llvm.call @putc(%sp) : (i8) -> ()
    llvm.call @putu64(%do2) : (i64) -> ()
    llvm.call @putc(%sp) : (i8) -> ()
    llvm.call @putu64(%rt) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    llvm.call @free(%body) : (!llvm.ptr) -> ()
    llvm.call @free(%req) : (!llvm.ptr) -> ()
    llvm.call @free(%u) : (!llvm.ptr) -> ()
    llvm.call @free(%ip) : (!llvm.ptr) -> ()
    llvm.call @free(%a16) : (!llvm.ptr) -> ()
    %r6 = arith.select %ok7, %c0, %c7 : i64
    %r5 = arith.select %ok6, %r6, %c6 : i64
    %r4 = arith.select %ok5, %r5, %c5 : i64
    %r3 = arith.select %ok4, %r4, %c4 : i64
    %r2 = arith.select %ok3, %r3, %c3 : i64
    %r1 = arith.select %ok2, %r2, %c2 : i64
    cf.br ^ret(%r1 : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  func.func @test_h3_goaway() -> i64 attributes {test.cases = "base,cpu-legacy,cpu-novex,cpu-variants,h3-client,hpet-clock,iommu,iommu-fs,lapic-oneshot,numa,overlap,packed,smt,viommu"} {
    %c0 = arith.constant 0 : i64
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
      %v = func.call @goaway_run() : () -> i64
      scf.yield %v : i64
    } else {
      %m = llvm.mlir.addressof @m_nodev : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }
}
