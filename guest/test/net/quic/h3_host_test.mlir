// HTTP/3 server (net/quic/h3.mlir) against curl --http3-only on the host
// (verify case quic, tools/quic_peer.py): the guest connects to the
// host's control port (the gateway, port "ctrl" of the boot command line's
// ports=, see test/hostenv.mlir), starts h3_start(443, the test certificate of test/net/tls_fixture.mlir) and sends "READY";
// the host fetches the status page and a 1 MiB /bytes resource through a
// hostfwd rule to udp 443, asks "STATS?" (answered with "STATS" and
// h3_stat 4..9 counted since READY, the QPACK counters the host checks) and answers "DONE ok"
// or "DONE fail"; the guest then reports the congestion controller its
// connections started with ("quic: congestion controller <name>, <n>
// connections", net/cc.mlir cc_inits; case quic-bbr boots with
// net.cc=bbr) and the PMTU probes the server's connections had
// acknowledged ("quic: PMTU probes acknowledged <n>", quic_ep_stat 17).  test_quic6_h3_host does the same over IPv6 in case
// quic6 (netns relay; the host is the advertised IPv6 router and curl
// reaches our address directly).  The tests run only in those cases
// (test.cases); a missing network device, lease or IPv6 router fails them
// with 90, no listener on the control port with 91.
module {
  llvm.func @cc_default() -> i64
  llvm.func @cc_inits(i64) -> i64
  llvm.func @cc_name(i64) -> !llvm.ptr
  llvm.mlir.global internal constant @m_qcc("quic: congestion controller \00")
  llvm.mlir.global internal constant @m_qpmtu("quic: PMTU probes acknowledged \00")
  llvm.func @h3_endpoint() -> !llvm.ptr
  llvm.func @quic_ep_stat(!llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @m_qcc2(", \00")
  llvm.mlir.global internal constant @m_qcc3(" connections\0A\00")
  llvm.func @t_port(!llvm.ptr, i64) -> i64
  llvm.func @t_gateway4() -> i64
  llvm.func @t_gateway6(!llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @k_ctrl("ctrl")
  llvm.func @net_pairs() -> i64
  llvm.func @dhcp_wait(i64) -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @tcp_connect(!llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_send(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_recv(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_close(!llvm.ptr)
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  func.func private @h3_start(i64, !llvm.ptr) -> i64
  func.func private @t_tls_server_cfg() -> !llvm.ptr
  func.func private @http_test_routes() -> i64
  func.func private @h3_stat(i64) -> i64
  llvm.mlir.global internal constant @m_nodev("quic: no network device or lease\0A\00")
  llvm.mlir.global internal constant @m_nopeer("quic: no host peer on the control port, error \00")
  llvm.mlir.global internal constant @m_start("quic: h3_start failed \00")
  llvm.mlir.global internal constant @m_host("quic: host curl verdict: \00")
  llvm.mlir.global internal constant @m_conns("quic: h3 connections \00")
  llvm.mlir.global internal constant @m_reqs(" requests \00")
  llvm.mlir.global internal constant @m_bytes(" response bytes \00")
  llvm.mlir.global internal constant @s_ready("READY\0A")
  llvm.mlir.global internal constant @s_doneok("DONE ok")
  llvm.mlir.global internal constant @s_query("STATS?")

  // Reads one line (without "\n") into buf; length or a negative error.
  func.func private @read_line(%s: !llvm.ptr, %buf: !llvm.ptr, %cap: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nl = arith.constant 10 : i8
    %eio = arith.constant -5 : i64
    %r:2 = scf.while (%n = %c0, %st = %c0) : (i64, i64) -> (i64, i64) {
      %go = arith.cmpi eq, %st, %c0 : i64
      scf.condition(%go) %n, %st : i64, i64
    } do {
    ^bb0(%n: i64, %st: i64):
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

  // h3_stat 4..9 into base[6].
  func.func private @snap(%base: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    scf.for %k = %c4 to %c10 step %c1 : i64 {
      %v = func.call @h3_stat(%k) : (i64) -> i64
      %i = arith.subi %k, %c4 : i64
      %q = llvm.getelementptr %base[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %q : i64, !llvm.ptr
    }
    return
  }

  // Sends "STATS" and h3_stat 4..9 minus base as decimal numbers.
  func.func private @send_stats(%s: !llvm.ptr, %base: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    %c256 = arith.constant 256 : i64
    %to = arith.constant 10000000000 : i64
    %buf = llvm.call @alloc_zeroed(%c256) : (i64) -> !llvm.ptr
    %hd = llvm.mlir.addressof @s_query : !llvm.ptr
    %x = llvm.call @memcpy(%buf, %hd, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %end = scf.for %k = %c4 to %c10 step %c1 iter_args(%pos = %c5) -> (i64) : i64 {
      %v0 = func.call @h3_stat(%k) : (i64) -> i64
      %bi = arith.subi %k, %c4 : i64
      %bq = llvm.getelementptr %base[%bi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %bv = llvm.load %bq : !llvm.ptr -> i64
      %v = arith.subi %v0, %bv : i64
      %sp = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %sp8 = arith.constant 32 : i8
      llvm.store %sp8, %sp : i8, !llvm.ptr
      %p1 = arith.addi %pos, %c1 : i64
      %ndw:2 = scf.while (%t = %v, %d = %c1) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi uge, %t, %c10 : i64
        scf.condition(%more) %t, %d : i64, i64
      } do {
      ^bb0(%t2: i64, %d2: i64):
        %t3 = arith.divui %t2, %c10 : i64
        %d3 = arith.addi %d2, %c1 : i64
        scf.yield %t3, %d3 : i64, i64
      }
      %nd = arith.addi %ndw#1, %c0 : i64
      %last = arith.addi %p1, %nd : i64
      %w = scf.for %j = %c0 to %nd step %c1 iter_args(%val = %v) -> (i64) : i64 {
        %dg = arith.remui %val, %c10 : i64
        %ch = arith.addi %dg, %c48 : i64
        %ch8 = arith.trunci %ch : i64 to i8
        %o0 = arith.subi %last, %j : i64
        %o = arith.subi %o0, %c1 : i64
        %q = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %ch8, %q : i8, !llvm.ptr
        %nv = arith.divui %val, %c10 : i64
        scf.yield %nv : i64
      }
      scf.yield %last : i64
    }
    %nlq = llvm.getelementptr %buf[%end] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %nl8 = arith.constant 10 : i8
    llvm.store %nl8, %nlq : i8, !llvm.ptr
    %len = arith.addi %end, %c1 : i64
    %r = llvm.call @tcp_send(%s, %buf, %len, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return
  }

  // The host's verdict once the server is up; 0 for "DONE ok".
  func.func private @session(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c64 = arith.constant 64 : i64
    %c443 = arith.constant 443 : i64
    // Connections started with the default congestion controller before
    // the session (net/cc.mlir cc_inits).
    %ccid = llvm.call @cc_default() : () -> i64
    %cc0 = llvm.call @cc_inits(%ccid) : (i64) -> i64
    %h3cfg = func.call @t_tls_server_cfg() : () -> !llvm.ptr
    %r_s = func.call @h3_start(%c443, %h3cfg) : (i64, !llvm.ptr) -> i64
    %r_t = func.call @http_test_routes() : () -> i64
    %r_tbad = arith.cmpi ne, %r_t, %c0 : i64
    %r = arith.select %r_tbad, %r_t, %r_s : i64
    %bad = arith.cmpi slt, %r, %c0 : i64
    cf.cond_br %bad, ^nostart, ^ready
  ^nostart:
    %m = llvm.mlir.addressof @m_start : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %e = arith.subi %c0, %r : i64
    llvm.call @putu64(%e) : (i64) -> ()
    %nl0 = arith.constant 10 : i8
    llvm.call @putc(%nl0) : (i8) -> ()
    return %c1 : i64
  ^ready:
    %base = llvm.alloca %c1 x !llvm.array<6 x i64> : (i64) -> !llvm.ptr
    func.call @snap(%base) : (!llvm.ptr) -> ()
    %rd = llvm.mlir.addressof @s_ready : !llvm.ptr
    %to = arith.constant 10000000000 : i64
    %w = llvm.call @tcp_send(%s, %rd, %c6, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %line = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
    %lto = arith.constant 150000000000 : i64
    %n0 = func.call @read_line(%s, %line, %c64, %lto) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %isq = arith.cmpi eq, %n0, %c6 : i64
    %query = scf.if %isq -> (i1) {
      %qs = llvm.mlir.addressof @s_query : !llvm.ptr
      %qc = llvm.call @memcmp(%line, %qs, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z0 = arith.constant 0 : i32
      %qe = arith.cmpi eq, %qc, %z0 : i32
      scf.yield %qe : i1
    } else {
      %f0 = arith.constant false
      scf.yield %f0 : i1
    }
    %n = scf.if %query -> (i64) {
      func.call @send_stats(%s, %base) : (!llvm.ptr, !llvm.ptr) -> ()
      %n1 = func.call @read_line(%s, %line, %c64, %lto) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %n1 : i64
    } else {
      scf.yield %n0 : i64
    }
    %mh = llvm.mlir.addressof @m_host : !llvm.ptr
    llvm.call @puts(%mh) : (!llvm.ptr) -> ()
    %pos = arith.cmpi sgt, %n, %c0 : i64
    scf.if %pos {
      %c0p = arith.constant 0 : i64
      %nz = arith.addi %n, %c0p : i64
      %end = llvm.getelementptr %line[%nz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %z8 = arith.constant 0 : i8
      llvm.store %z8, %end : i8, !llvm.ptr
      llvm.call @puts(%line) : (!llvm.ptr) -> ()
    }
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    %mc = llvm.mlir.addressof @m_conns : !llvm.ptr
    llvm.call @puts(%mc) : (!llvm.ptr) -> ()
    %s0 = func.call @h3_stat(%c0) : (i64) -> i64
    llvm.call @putu64(%s0) : (i64) -> ()
    %mr = llvm.mlir.addressof @m_reqs : !llvm.ptr
    llvm.call @puts(%mr) : (!llvm.ptr) -> ()
    %s1 = func.call @h3_stat(%c1) : (i64) -> i64
    llvm.call @putu64(%s1) : (i64) -> ()
    %mb = llvm.mlir.addressof @m_bytes : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    %s3 = func.call @h3_stat(%c3) : (i64) -> i64
    llvm.call @putu64(%s3) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    // "quic: congestion controller <name>, <n> connections".
    %mq = llvm.mlir.addressof @m_qcc : !llvm.ptr
    llvm.call @puts(%mq) : (!llvm.ptr) -> ()
    %ccn = llvm.call @cc_name(%ccid) : (i64) -> !llvm.ptr
    llvm.call @puts(%ccn) : (!llvm.ptr) -> ()
    %mqc = llvm.mlir.addressof @m_qcc2 : !llvm.ptr
    llvm.call @puts(%mqc) : (!llvm.ptr) -> ()
    %cc1 = llvm.call @cc_inits(%ccid) : (i64) -> i64
    %ccd = arith.subi %cc1, %cc0 : i64
    llvm.call @putu64(%ccd) : (i64) -> ()
    %mqc3 = llvm.mlir.addressof @m_qcc3 : !llvm.ptr
    llvm.call @puts(%mqc3) : (!llvm.ptr) -> ()
    // "quic: PMTU probes acknowledged <n>" (DPLPMTUD on the host path).
    %mpm = llvm.mlir.addressof @m_qpmtu : !llvm.ptr
    llvm.call @puts(%mpm) : (!llvm.ptr) -> ()
    %hep = llvm.call @h3_endpoint() : () -> !llvm.ptr
    %k17 = arith.constant 17 : i64
    %pmn = llvm.call @quic_ep_stat(%hep, %k17) : (!llvm.ptr, i64) -> i64
    llvm.call @putu64(%pmn) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    %is7 = arith.cmpi eq, %n, %c7 : i64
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
    // Both requests must have been served.
    %two = arith.cmpi sge, %s1, %c2 : i64
    %ok = arith.andi %okline, %two : i1
    llvm.call @free(%line) : (!llvm.ptr) -> ()
    %res = arith.select %ok, %c0, %c2 : i64
    return %res : i64
  }

  func.func @test_quic_h3_host() -> i64 attributes {test.cases = "quic,quic-bbr", test.timeout_ms = 180000 : i64} {
    %false = arith.constant false
    %r = func.call @host_test(%false) : (i1) -> i64
    return %r : i64
  }

  // Over IPv6 (case quic6): the host reaches our UDP 443 at our RFC 7217
  // address (the control connection's source) through the netns relay.
  func.func @test_quic6_h3_host() -> i64 attributes {test.cases = "quic6", test.timeout_ms = 180000 : i64} {
    %true = arith.constant true
    %r = func.call @host_test(%true) : (i1) -> i64
    return %r : i64
  }

  func.func private @host_test(%v6: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %np = llvm.call @net_pairs() : () -> i64
    %dev = arith.cmpi ne, %np, %c0 : i64
    %host = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
    %lease = scf.if %dev -> (i1) {
      %t = arith.constant 20000000000 : i64
      %ok = scf.if %v6 -> (i1) {
        %g = llvm.call @t_gateway6(%host, %t) : (!llvm.ptr, i64) -> i64
        %ok6 = arith.cmpi eq, %g, %c0 : i64
        scf.yield %ok6 : i1
      } else {
        %w = llvm.call @dhcp_wait(%t) : (i64) -> i64
        %ok4 = arith.cmpi eq, %w, %c0 : i64
        scf.if %ok4 {
          %gw = llvm.call @t_gateway4() : () -> i64
          llvm.call @ipa_set4(%host, %gw) : (!llvm.ptr, i64) -> ()
        }
        scf.yield %ok4 : i1
      }
      scf.yield %ok : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r = scf.if %lease -> (i64) {
      %kp_ctrl = llvm.mlir.addressof @k_ctrl : !llvm.ptr
      %kl_ctrl = arith.constant 4 : i64
      %port = llvm.call @t_port(%kp_ctrl, %kl_ctrl) : (!llvm.ptr, i64) -> i64
      %cto = arith.constant 3000000000 : i64
      %ti = llvm.call @tcp_connect(%host, %port, %cto) : (!llvm.ptr, i64, i64) -> i64
      %conn = arith.cmpi sge, %ti, %c0 : i64
      %x = scf.if %conn -> (i64) {
        %s = llvm.inttoptr %ti : i64 to !llvm.ptr
        %v = func.call @session(%s) : (!llvm.ptr) -> i64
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
      scf.yield %x : i64
    } else {
      %m = llvm.mlir.addressof @m_nodev : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      %nodev = arith.constant 90 : i64
      scf.yield %nodev : i64
    }
    llvm.call @free(%host) : (!llvm.ptr) -> ()
    return %r : i64
  }
}
