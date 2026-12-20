// HTTP request routing shared by the HTTP/1.1 server (net/httpd.mlir) and
// the HTTP/3 server (net/quic/h3.mlir): one handler interface, one route
// table.
//
// A transport parses a request into @http_req (method code from
// net/http.mlir, path = request target up to '?', the request content it
// collected, at most HTTP_BODY_MAX bytes) and calls http_dispatch, which
// fills @http_resp (guest/layout/httproute.mlir): status, content type,
// content length and a body writer.  The transport then frames the head
// in its own syntax (HTTP/1.1 status line and fields, or a QPACK-encoded
// HEADERS frame) and pulls the body through http_resp_body in pieces as
// its flow control allows, so a generated body of any length never needs
// to be in memory at once.  HEAD is served by the GET handler and the
// transport sends no content (RFC 9110 §9.3.2).
//
// Routes: http_route_add(methods, path, plen, match, handler) with methods
// a mask of 1 << method code and match exact or prefix.  Dispatch takes
// the first route whose path matches and whose mask holds the method; a
// path that matches only under other methods answers 405 with
// resp.allow = the union of their masks (RFC 9110 §15.5.6); no match is
// 404.  A handler returning -errno becomes 500.  Production routes
// (http_routes_init, called by httpd_start and h3_start):
//   GET|HEAD /    200 text/html, the status page: uptime, CPUs, IPv4
//                 address, httpd/net/IPv4/UDP counters
//   GET /ws       WebSocket opening handshake (RFC 6455 §4.2.2): on
//                 HTTP/1.1 a valid request gets upgrade = 1 and the
//                 Sec-WebSocket-Accept value (the transport sends 101 and
//                 runs the session); an invalid one 400, or 426 with the
//                 Upgrade / Sec-WebSocket-Version fields (§4.2.2 item 4);
//                 a request with content 400.  HTTP/3 offers no Upgrade
//                 (RFC 9114 §4.2) and we do not implement extended CONNECT
//                 (RFC 9220): 501.
// Test routes (/bytes/<n>, POST /echo) are registered by the test modules.
//
// Local callers (spec §11.2: a local caller invokes the same implementation
// as a network client): http_call runs a request through http_dispatch in
// the caller's task, with no TCP connection, TLS or message syntax, and
// copies the response body once into the caller's buffer.  The request's
// protocol is HTTP_PROTO_LOCAL, which has no HTTP/1.1 head (msg null, so
// /ws answers 501 as for HTTP/3).  The HTTP client (net/httpd.mlir
// http_get) takes this path for plain HTTP to one of our own addresses (or
// "localhost") on the port the local server listens on; the shell's
// `net http` therefore exercises it.
//
// The table is append-only: http_route_add serializes writers with a spin
// lock and publishes each entry by a release store of the count; dispatch
// reads the count with acquire and needs no lock.
//
// API:
//   http_route_add(methods, path, plen, match, handler) -> 0 | -22 (empty
//       mask or path) | -17 (EEXIST: the path and match already serve one
//       of these methods) | -28 (ENOSPC: HTTP_ROUTES_MAX routes)
//   http_routes_init()                      idempotent; returns once the
//       production routes are registered (also in a concurrent caller)
//   http_dispatch(req, resp)                initialises and fills resp
//   http_path_len(target, n) -> bytes before the first '?'
//   http_resp_init(resp)
//   http_resp_set(resp, status, ctype, body, len, owned)
//       a handler generating its body instead stores the body writer
//       gen(resp, off, out, n) (bytes [off, off + n) to out) in resp.gen
//   http_resp_status(resp, status)          text/plain reason phrase
//   http_resp_body(resp, off, out, n)       the body writer
//   http_resp_release(resp)                 frees an owned body
//   http_call(method, path, plen, body, blen, out, cap) -> body length for
//       a 2xx status (0 for HEAD) | -status | -EMSGSIZE (-90: the body
//       exceeds cap) | -ECONNREFUSED (-111: no server registered the
//       routes); O(route match + body bytes)
//
// Complexity: dispatch O(routes x path length) with at most
// HTTP_ROUTES_MAX = 16 routes (a linear scan beats any index at that
// size); the status page O(page bytes); bodies O(bytes).
module {
  llvm.mlir.global internal @table(dense<0> : tensor<83xi64>) {alignment = 8 : i64} : !llvm.array<83 x i64>
  llvm.mlir.global external @cpu_count() {addr_space = 0 : i32} : i64
  llvm.mlir.global internal constant @p_root("/")
  llvm.mlir.global internal constant @p_ws("/ws")
  llvm.mlir.global internal constant @x_upgrade("Upgrade: websocket\0D\0ASec-WebSocket-Version: 13\0D\0A\00")
  llvm.mlir.global internal constant @s_dot(".")
  llvm.mlir.global internal constant @h_top("<!DOCTYPE html>\0A<html><head><meta charset=\22utf-8\22><title>ring0</title></head>\0A<body><h1>ring0</h1>\0A<table>\0A\00")
  llvm.mlir.global internal constant @h_bottom("</table>\0A</body></html>\0A\00")
  llvm.mlir.global internal constant @h_row0("<tr><td>\00")
  llvm.mlir.global internal constant @h_row1("</td><td>\00")
  llvm.mlir.global internal constant @h_row2("</td></tr>\0A\00")
  llvm.mlir.global internal constant @l_uptime("uptime (s)\00")
  llvm.mlir.global internal constant @l_cpus("CPUs\00")
  llvm.mlir.global internal constant @l_ipv4("IPv4 address\00")
  llvm.mlir.global internal constant @l_http("HTTP requests\00")
  llvm.mlir.global internal constant @l_https("HTTPS requests\00")
  llvm.mlir.global internal constant @l_tls_ok("TLS handshakes\00")
  llvm.mlir.global internal constant @l_tls_bad("TLS handshake failures\00")
  llvm.mlir.global internal constant @l_ws("WebSocket messages echoed\00")
  llvm.mlir.global internal constant @l_bad("bad requests\00")
  llvm.mlir.global internal constant @l_rx("frames received\00")
  llvm.mlir.global internal constant @l_tx("frames sent\00")
  llvm.mlir.global internal constant @l_ip4("IPv4 packets received\00")
  llvm.mlir.global internal constant @l_udp_in("UDP datagrams received\00")
  llvm.mlir.global internal constant @l_udp_out("UDP datagrams sent\00")

  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @net_addr4() -> i64
  llvm.func @net_stat(i64) -> i64
  llvm.func @ip4_stat(i64) -> i64
  llvm.func @udp_stat(i64) -> i64
  llvm.func @httpd_stat(i64) -> i64
  func.func private @http_put(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  func.func private @http_put_dec(!llvm.ptr, i64, i64, i64) -> i64
  func.func private @http_reason(i64, !llvm.ptr) -> !llvm.ptr
  func.func private @ws_handshake_check(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64

  //===-- route table ---------------------------------------------------===//

  func.func private @tab() -> !llvm.ptr {
    %g = llvm.mlir.addressof @table : !llvm.ptr
    return %g : !llvm.ptr
  }

  // The path of route r matches [p, p + n).
  func.func private @matches(%r: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> i1 {
    %z = arith.constant 0 : i32
    %f = arith.constant false
    %rp = layout.load %r, @http_route::@path : !llvm.ptr -> !llvm.ptr
    %rl = layout.load %r, @http_route::@path_len : !llvm.ptr -> i64
    %m = layout.load %r, @http_route::@match : !llvm.ptr -> i64
    %kexact = layout.constant @HTTP_MATCH_EXACT
    %exact = arith.cmpi eq, %m, %kexact : i64
    %eqlen = arith.cmpi eq, %n, %rl : i64
    %fits = arith.cmpi sge, %n, %rl : i64
    %lenok = arith.select %exact, %eqlen, %fits : i1
    %r1 = scf.if %lenok -> (i1) {
      %c = llvm.call @memcmp(%p, %rp, %rl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq = arith.cmpi eq, %c, %z : i32
      scf.yield %eq : i1
    } else {
      scf.yield %f : i1
    }
    return %r1 : i1
  }

  func.func @http_route_add(%methods: i64, %path: !llvm.ptr, %plen: i64, %match: i64, %handler: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %eexist = arith.constant -17 : i64
    %enospc = arith.constant -28 : i64
    %nomask = arith.cmpi eq, %methods, %c0 : i64
    %nopath = arith.cmpi sle, %plen, %c0 : i64
    %bad = arith.ori %nomask, %nopath : i1
    cf.cond_br %bad, ^ret(%einval : i64), ^add
  ^add:
    %t = func.call @tab() : () -> !llvm.ptr
    %lock = layout.addr %t, @http_route_table::@lock : !llvm.ptr
    llvm.call @spin_lock(%lock) : (!llvm.ptr) -> ()
    %n = layout.load %t, @http_route_table::@count : !llvm.ptr -> i64
    // A route with the same path and match serving one of these methods.
    %dup = scf.for %i = %c0 to %n step %c1 iter_args(%d = %c0) -> (i64) : i64 {
      %r = layout.addr %t, @http_route_table::@routes[%i] : !llvm.ptr
      %rl = layout.load %r, @http_route::@path_len : !llvm.ptr -> i64
      %rm = layout.load %r, @http_route::@match : !llvm.ptr -> i64
      %rmeth = layout.load %r, @http_route::@methods : !llvm.ptr -> i64
      %samelen = arith.cmpi eq, %rl, %plen : i64
      %samematch = arith.cmpi eq, %rm, %match : i64
      %both = arith.andi %rmeth, %methods : i64
      %overlap = arith.cmpi ne, %both, %c0 : i64
      %c1x = arith.andi %samelen, %samematch : i1
      %cand = arith.andi %c1x, %overlap : i1
      %hit = scf.if %cand -> (i1) {
        %m = func.call @matches(%r, %path, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        scf.yield %m : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %inc = arith.extui %hit : i1 to i64
      %d1 = arith.addi %d, %inc : i64
      scf.yield %d1 : i64
    }
    %max = layout.constant @HTTP_ROUTES_MAX
    %isdup = arith.cmpi ne, %dup, %c0 : i64
    %full = arith.cmpi sge, %n, %max : i64
    %res = scf.if %isdup -> (i64) {
      scf.yield %eexist : i64
    } else {
      %r2 = scf.if %full -> (i64) {
        scf.yield %enospc : i64
      } else {
        %r = layout.addr %t, @http_route_table::@routes[%n] : !llvm.ptr
        layout.store %methods, %r, @http_route::@methods : i64, !llvm.ptr
        layout.store %match, %r, @http_route::@match : i64, !llvm.ptr
        layout.store %path, %r, @http_route::@path : !llvm.ptr, !llvm.ptr
        layout.store %plen, %r, @http_route::@path_len : i64, !llvm.ptr
        layout.store %handler, %r, @http_route::@handler : !llvm.ptr, !llvm.ptr
        %n1 = arith.addi %n, %c1 : i64
        layout.store %n1, %t, @http_route_table::@count atomic release : i64, !llvm.ptr
        scf.yield %c0 : i64
      }
      scf.yield %r2 : i64
    }
    llvm.call @spin_unlock(%lock) : (!llvm.ptr) -> ()
    cf.br ^ret(%res : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // @init: 0 nothing, 1 being registered, 2 registered.  The caller that
  // claims it registers the production routes and publishes 2; every
  // other caller returns only once they are in (the registration takes
  // no lock that could block), so no server starts on an empty table.
  func.func @http_routes_init() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %t = func.call @tab() : () -> !llvm.ptr
    %fp = layout.addr %t, @http_route_table::@init : !llvm.ptr
    %claim = llvm.cmpxchg %fp, %c0, %c1 acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
    %first = llvm.extractvalue %claim[1] : !llvm.struct<(i64, i1)>
    scf.if %first {
      %kget = arith.constant 2 : i64
      %kgethead = arith.constant 6 : i64
      %exact = layout.constant @HTTP_MATCH_EXACT
      %root = llvm.mlir.addressof @p_root : !llvm.ptr
      %ws = llvm.mlir.addressof @p_ws : !llvm.ptr
      %c3 = arith.constant 3 : i64
      %hpage = work.fn_addr @route_status_page
      %hws = work.fn_addr @route_ws
      %r1 = func.call @http_route_add(%kgethead, %root, %c1, %exact, %hpage) : (i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %r2 = func.call @http_route_add(%kget, %ws, %c3, %exact, %hws) : (i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      llvm.store %c2, %fp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    } else {
      scf.while : () -> () {
        %v = llvm.load %fp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %busy = arith.cmpi ne, %v, %c2 : i64
        scf.condition(%busy)
      } do {
        native.pause
        scf.yield
      }
    }
    return
  }

  func.func @http_path_len(%p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %q = arith.constant 63 : i8
    %r = scf.while (%i = %c0) : (i64) -> i64 {
      %in = arith.cmpi slt, %i, %n : i64
      %go = scf.if %in -> (i1) {
        %bp = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %bp : !llvm.ptr -> i8
        %notq = arith.cmpi ne, %b, %q : i8
        scf.yield %notq : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i: i64):
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    return %r : i64
  }

  func.func @http_dispatch(%req: !llvm.ptr, %resp: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c404 = arith.constant 404 : i64
    %c405 = arith.constant 405 : i64
    %c500 = arith.constant 500 : i64
    func.call @http_resp_init(%resp) : (!llvm.ptr) -> ()
    %t = func.call @tab() : () -> !llvm.ptr
    %n = layout.load %t, @http_route_table::@count atomic acquire : !llvm.ptr -> i64
    %method = layout.load %req, @http_req::@method : !llvm.ptr -> i64
    %path = layout.load %req, @http_req::@path : !llvm.ptr -> !llvm.ptr
    %plen = layout.load %req, @http_req::@path_len : !llvm.ptr -> i64
    %bit = arith.shli %c1, %method : i64
    cf.br ^scan(%c0, %c0 : i64, i64)
  ^scan(%i: i64, %allow: i64):
    %more = arith.cmpi ult, %i, %n : i64
    cf.cond_br %more, ^check, ^unrouted
  ^check:
    %r = layout.addr %t, @http_route_table::@routes[%i] : !llvm.ptr
    %next = arith.addi %i, %c1 : i64
    %match = func.call @matches(%r, %path, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    cf.cond_br %match, ^method, ^scan(%next, %allow : i64, i64)
  ^method:
    %mask = layout.load %r, @http_route::@methods : !llvm.ptr -> i64
    %both = arith.andi %mask, %bit : i64
    %serves = arith.cmpi ne, %both, %c0 : i64
    %union = arith.ori %allow, %mask : i64
    cf.cond_br %serves, ^handle, ^scan(%next, %union : i64, i64)
  ^handle:
    %h = layout.load %r, @http_route::@handler : !llvm.ptr -> !llvm.ptr
    %rc = llvm.call %h(%req, %resp) : !llvm.ptr, (!llvm.ptr, !llvm.ptr) -> i64
    %failed = arith.cmpi slt, %rc, %c0 : i64
    cf.cond_br %failed, ^internal, ^ret
  ^internal:
    func.call @http_resp_release(%resp) : (!llvm.ptr) -> ()
    func.call @http_resp_init(%resp) : (!llvm.ptr) -> ()
    func.call @http_resp_status(%resp, %c500) : (!llvm.ptr, i64) -> ()
    cf.br ^ret
  ^unrouted:
    %known = arith.cmpi ne, %allow, %c0 : i64
    cf.cond_br %known, ^notallowed, ^notfound
  ^notallowed:
    func.call @http_resp_status(%resp, %c405) : (!llvm.ptr, i64) -> ()
    layout.store %allow, %resp, @http_resp::@allow : i64, !llvm.ptr
    cf.br ^ret
  ^notfound:
    func.call @http_resp_status(%resp, %c404) : (!llvm.ptr, i64) -> ()
    cf.br ^ret
  ^ret:
    return
  }

  //===-- responses -----------------------------------------------------===//

  func.func @http_resp_init(%resp: !llvm.ptr) {
    %z = arith.constant 0 : i8
    %sz = layout.size @http_resp
    %m = llvm.call @memset(%resp, %z, %sz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    return
  }

  func.func @http_resp_set(%resp: !llvm.ptr, %status: i64, %ctype: i64, %body: !llvm.ptr, %len: i64, %owned: i64) {
    %null = llvm.mlir.zero : !llvm.ptr
    layout.store %status, %resp, @http_resp::@status : i64, !llvm.ptr
    layout.store %ctype, %resp, @http_resp::@ctype : i64, !llvm.ptr
    layout.store %len, %resp, @http_resp::@length : i64, !llvm.ptr
    layout.store %body, %resp, @http_resp::@body : !llvm.ptr, !llvm.ptr
    layout.store %owned, %resp, @http_resp::@owned : i64, !llvm.ptr
    layout.store %null, %resp, @http_resp::@gen : !llvm.ptr, !llvm.ptr
    return
  }

  func.func @http_resp_status(%resp: !llvm.ptr, %status: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ln = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %rp = func.call @http_reason(%status, %ln) : (i64, !llvm.ptr) -> !llvm.ptr
    %rl = llvm.load %ln : !llvm.ptr -> i64
    %text = layout.constant @HTTP_CT_TEXT
    func.call @http_resp_set(%resp, %status, %text, %rp, %rl, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> ()
    return
  }

  func.func @http_resp_body(%resp: !llvm.ptr, %off: i64, %out: !llvm.ptr, %n: i64) {
    %null = llvm.mlir.zero : !llvm.ptr
    %gen = layout.load %resp, @http_resp::@gen : !llvm.ptr -> !llvm.ptr
    %stored = llvm.icmp "eq" %gen, %null : !llvm.ptr
    scf.if %stored {
      %b = layout.load %resp, @http_resp::@body : !llvm.ptr -> !llvm.ptr
      %src = llvm.getelementptr %b[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.call @memcpy(%out, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    } else {
      llvm.call %gen(%resp, %off, %out, %n) : !llvm.ptr, (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    return
  }

  func.func @http_resp_release(%resp: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %owned = layout.load %resp, @http_resp::@owned : !llvm.ptr -> i64
    %has = arith.cmpi ne, %owned, %c0 : i64
    scf.if %has {
      %b = layout.load %resp, @http_resp::@body : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%b) : (!llvm.ptr) -> ()
    }
    layout.store %null, %resp, @http_resp::@body : !llvm.ptr, !llvm.ptr
    layout.store %c0, %resp, @http_resp::@owned : i64, !llvm.ptr
    return
  }

  //===-- production handlers -------------------------------------------===//

  // Appends the NUL-terminated string s.
  func.func private @putz(%out: !llvm.ptr, %cap: i64, %pos: i64, %s: !llvm.ptr) -> i64 {
    %n = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
    %r = func.call @http_put(%out, %cap, %pos, %s, %n) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func private @row(%out: !llvm.ptr, %cap: i64, %pos: i64, %label: !llvm.ptr, %v: i64) -> i64 {
    %r0 = llvm.mlir.addressof @h_row0 : !llvm.ptr
    %r1 = llvm.mlir.addressof @h_row1 : !llvm.ptr
    %r2 = llvm.mlir.addressof @h_row2 : !llvm.ptr
    %p0 = func.call @putz(%out, %cap, %pos, %r0) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %p1 = func.call @putz(%out, %cap, %p0, %label) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %p2 = func.call @putz(%out, %cap, %p1, %r1) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %p3 = func.call @http_put_dec(%out, %cap, %p2, %v) : (!llvm.ptr, i64, i64, i64) -> i64
    %p4 = func.call @putz(%out, %cap, %p3, %r2) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    return %p4 : i64
  }

  // The status page into out: length | -28.
  func.func private @status_page(%out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %g = arith.constant 1000000000 : i64
    %top = llvm.mlir.addressof @h_top : !llvm.ptr
    %bottom = llvm.mlir.addressof @h_bottom : !llvm.ptr
    %p0 = func.call @putz(%out, %cap, %c0, %top) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %up_ns = llvm.call @monotonic_ns() : () -> i64
    %up = arith.divui %up_ns, %g : i64
    %lu = llvm.mlir.addressof @l_uptime : !llvm.ptr
    %p1 = func.call @row(%out, %cap, %p0, %lu, %up) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cg : !llvm.ptr -> i64
    %lc = llvm.mlir.addressof @l_cpus : !llvm.ptr
    %p2 = func.call @row(%out, %cap, %p1, %lc, %ncpu) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    // Dotted-quad IPv4 address (0.0.0.0 before DHCP completes).
    %a4 = llvm.call @net_addr4() : () -> i64
    %o0 = arith.shrui %a4, %c24 : i64
    %o1s = arith.shrui %a4, %c16 : i64
    %o1 = arith.andi %o1s, %c255 : i64
    %o2s = arith.shrui %a4, %c8 : i64
    %o2 = arith.andi %o2s, %c255 : i64
    %o3 = arith.andi %a4, %c255 : i64
    %r0 = llvm.mlir.addressof @h_row0 : !llvm.ptr
    %r1 = llvm.mlir.addressof @h_row1 : !llvm.ptr
    %r2 = llvm.mlir.addressof @h_row2 : !llvm.ptr
    %li = llvm.mlir.addressof @l_ipv4 : !llvm.ptr
    %q0 = func.call @putz(%out, %cap, %p2, %r0) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %q1 = func.call @putz(%out, %cap, %q0, %li) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %q2 = func.call @putz(%out, %cap, %q1, %r1) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %dot = llvm.mlir.addressof @s_dot : !llvm.ptr
    %q3 = func.call @http_put_dec(%out, %cap, %q2, %o0) : (!llvm.ptr, i64, i64, i64) -> i64
    %q4 = func.call @http_put(%out, %cap, %q3, %dot, %c1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %q5 = func.call @http_put_dec(%out, %cap, %q4, %o1) : (!llvm.ptr, i64, i64, i64) -> i64
    %q6 = func.call @http_put(%out, %cap, %q5, %dot, %c1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %q7 = func.call @http_put_dec(%out, %cap, %q6, %o2) : (!llvm.ptr, i64, i64, i64) -> i64
    %q8 = func.call @http_put(%out, %cap, %q7, %dot, %c1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %q9 = func.call @http_put_dec(%out, %cap, %q8, %o3) : (!llvm.ptr, i64, i64, i64) -> i64
    %q10 = func.call @putz(%out, %cap, %q9, %r2) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %s0 = llvm.call @httpd_stat(%c0) : (i64) -> i64
    %s1 = llvm.call @httpd_stat(%c1) : (i64) -> i64
    %s2 = llvm.call @httpd_stat(%c2) : (i64) -> i64
    %s3 = llvm.call @httpd_stat(%c3) : (i64) -> i64
    %s4 = llvm.call @httpd_stat(%c4) : (i64) -> i64
    %s5 = llvm.call @httpd_stat(%c5) : (i64) -> i64
    %l0 = llvm.mlir.addressof @l_http : !llvm.ptr
    %l1 = llvm.mlir.addressof @l_https : !llvm.ptr
    %l2 = llvm.mlir.addressof @l_tls_ok : !llvm.ptr
    %l3 = llvm.mlir.addressof @l_tls_bad : !llvm.ptr
    %l4 = llvm.mlir.addressof @l_ws : !llvm.ptr
    %l5 = llvm.mlir.addressof @l_bad : !llvm.ptr
    %w0 = func.call @row(%out, %cap, %q10, %l0, %s0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %w1 = func.call @row(%out, %cap, %w0, %l1, %s1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %w2 = func.call @row(%out, %cap, %w1, %l2, %s2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %w3 = func.call @row(%out, %cap, %w2, %l3, %s3) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %w4 = func.call @row(%out, %cap, %w3, %l4, %s4) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %w5 = func.call @row(%out, %cap, %w4, %l5, %s5) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %n0 = llvm.call @net_stat(%c0) : (i64) -> i64
    %n1 = llvm.call @net_stat(%c1) : (i64) -> i64
    %i0 = llvm.call @ip4_stat(%c0) : (i64) -> i64
    %u0 = llvm.call @udp_stat(%c0) : (i64) -> i64
    %u4 = llvm.call @udp_stat(%c4) : (i64) -> i64
    %lrx = llvm.mlir.addressof @l_rx : !llvm.ptr
    %ltx = llvm.mlir.addressof @l_tx : !llvm.ptr
    %lip = llvm.mlir.addressof @l_ip4 : !llvm.ptr
    %lui = llvm.mlir.addressof @l_udp_in : !llvm.ptr
    %luo = llvm.mlir.addressof @l_udp_out : !llvm.ptr
    %v0 = func.call @row(%out, %cap, %w5, %lrx, %n0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v1 = func.call @row(%out, %cap, %v0, %ltx, %n1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v2 = func.call @row(%out, %cap, %v1, %lip, %i0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v3 = func.call @row(%out, %cap, %v2, %lui, %u0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %v4 = func.call @row(%out, %cap, %v3, %luo, %u4) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %end = func.call @putz(%out, %cap, %v4, %bottom) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    return %end : i64
  }

  // GET|HEAD /: the status page (8 KiB is enough).
  func.func private @route_status_page(%req: !llvm.ptr, %resp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c200 = arith.constant 200 : i64
    %cap = arith.constant 8192 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pg = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %pg, %null : !llvm.ptr
    cf.cond_br %none, ^ret(%enomem : i64), ^fill
  ^fill:
    %n = func.call @status_page(%pg, %cap) : (!llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %n, %c0 : i64
    cf.cond_br %bad, ^fail(%n : i64), ^ok
  ^fail(%e: i64):
    llvm.call @free(%pg) : (!llvm.ptr) -> ()
    cf.br ^ret(%e : i64)
  ^ok:
    %html = layout.constant @HTTP_CT_HTML
    func.call @http_resp_set(%resp, %c200, %html, %pg, %n, %c1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // GET /ws: the WebSocket opening handshake (see the header).
  func.func private @route_ws(%req: !llvm.ptr, %resp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c101 = arith.constant 101 : i64
    %c400 = arith.constant 400 : i64
    %c426 = arith.constant 426 : i64
    %c501 = arith.constant 501 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %proto = layout.load %req, @http_req::@proto : !llvm.ptr -> i64
    %k1 = layout.constant @HTTP_PROTO_1
    %h1 = arith.cmpi eq, %proto, %k1 : i64
    cf.cond_br %h1, ^h1, ^ret(%c501 : i64)
  ^h1:
    %msg = layout.load %req, @http_req::@msg : !llvm.ptr -> !llvm.ptr
    %nomsg = llvm.icmp "eq" %msg, %null : !llvm.ptr
    cf.cond_br %nomsg, ^ret(%c400 : i64), ^check
  ^check:
    %head = layout.load %req, @http_req::@head : !llvm.ptr -> !llvm.ptr
    %acc = layout.addr %resp, @http_resp::@ws_accept : !llvm.ptr
    %x = func.call @ws_handshake_check(%msg, %head, %acc) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %x, %c0 : i64
    cf.cond_br %ok, ^upgrade, ^refuse
  ^upgrade:
    %text = layout.constant @HTTP_CT_TEXT
    func.call @http_resp_set(%resp, %c101, %text, %null, %c0, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> ()
    layout.store %c1, %resp, @http_resp::@upgrade : i64, !llvm.ptr
    return %c0 : i64
  ^refuse:
    %neg = arith.cmpi slt, %x, %c0 : i64
    %st0 = arith.subi %c0, %x : i64
    %st = arith.select %neg, %st0, %c400 : i64
    cf.br ^ret(%st : i64)
  ^ret(%status: i64):
    func.call @http_resp_status(%resp, %status) : (!llvm.ptr, i64) -> ()
    %is426 = arith.cmpi eq, %status, %c426 : i64
    scf.if %is426 {
      %xu = llvm.mlir.addressof @x_upgrade : !llvm.ptr
      layout.store %xu, %resp, @http_resp::@hdrs : !llvm.ptr, !llvm.ptr
    }
    return %c0 : i64
  }

  //===-- local callers -------------------------------------------------===//

  func.func @http_call(%method: i64, %path: !llvm.ptr, %plen: i64, %body: !llvm.ptr, %blen: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c200 = arith.constant 200 : i64
    %c300 = arith.constant 300 : i64
    %emsgsize = arith.constant -90 : i64
    %econnrefused = arith.constant -111 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t = func.call @tab() : () -> !llvm.ptr
    %init = layout.load %t, @http_route_table::@init atomic acquire : !llvm.ptr -> i64
    %done = arith.constant 2 : i64
    %up = arith.cmpi eq, %init, %done : i64
    %r = scf.if %up -> (i64) {
      %rqs = layout.size @http_req
      %rss = layout.size @http_resp
      %req = llvm.alloca %rqs x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %resp = llvm.alloca %rss x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %proto = layout.constant @HTTP_PROTO_LOCAL
      layout.store %proto, %req, @http_req::@proto : i64, !llvm.ptr
      layout.store %method, %req, @http_req::@method : i64, !llvm.ptr
      %pl = func.call @http_path_len(%path, %plen) : (!llvm.ptr, i64) -> i64
      layout.store %path, %req, @http_req::@path : !llvm.ptr, !llvm.ptr
      layout.store %pl, %req, @http_req::@path_len : i64, !llvm.ptr
      layout.store %body, %req, @http_req::@body : !llvm.ptr, !llvm.ptr
      layout.store %blen, %req, @http_req::@body_len : i64, !llvm.ptr
      layout.store %null, %req, @http_req::@msg : !llvm.ptr, !llvm.ptr
      layout.store %null, %req, @http_req::@head : !llvm.ptr, !llvm.ptr
      func.call @http_dispatch(%req, %resp) : (!llvm.ptr, !llvm.ptr) -> ()
      %st = layout.load %resp, @http_resp::@status : !llvm.ptr -> i64
      %len = layout.load %resp, @http_resp::@length : !llvm.ptr -> i64
      %ge = arith.cmpi sge, %st, %c200 : i64
      %lt = arith.cmpi slt, %st, %c300 : i64
      %ok = arith.andi %ge, %lt : i1
      %res = scf.if %ok -> (i64) {
        %head = arith.cmpi eq, %method, %c2 : i64
        %n = scf.if %head -> (i64) {
          scf.yield %c0 : i64
        } else {
          %big = arith.cmpi ugt, %len, %cap : i64
          %v = scf.if %big -> (i64) {
            scf.yield %emsgsize : i64
          } else {
            func.call @http_resp_body(%resp, %c0, %out, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
            scf.yield %len : i64
          }
          scf.yield %v : i64
        }
        scf.yield %n : i64
      } else {
        %neg = arith.subi %c0, %st : i64
        scf.yield %neg : i64
      }
      func.call @http_resp_release(%resp) : (!llvm.ptr) -> ()
      scf.yield %res : i64
    } else {
      scf.yield %econnrefused : i64
    }
    return %r : i64
  }
}
