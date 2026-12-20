// TCP against a Linux peer (tools/tcp_peer.py on the host): through
// QEMU's user network (verify cases tcp-bulk, tcp-streams, http, https, ws) or straight
// to the Linux stack of a network namespace behind a packet relay (cases
// tcp-oob, tcp-reorder, tcp-ecn, tcp6; tools/netns_tcp.sh) or on a TAP
// device with vhost-net (case net-tap).  The host is
// the IPv4 gateway (test_tcp_host_peer) or, in case tcp6, the IPv6 router
// whose global address the relay advertises (test_tcp6_host_peer); its
// ports come from the boot command line's ports= ("ctrl", "sink", "web";
// see test/hostenv.mlir).  The tests run only in those cases
// (test.cases); a missing network device, lease or IPv6 router fails them
// with 90, no host peer on the control port with 91.
//
// Protocol: the host sends "MODE <mode>\n"; the guest sends 1 MiB in
// 16 KiB pieces and checks the echo of each; then per mode:
//   echo   done.
//   bulk   1 GiB of xorshift64 data to the host's port "sink", SHA-256 computed
//          while sending; after our FIN the host sends 64 MiB back and
//          closes; "DIGEST <hex> <bytes> <ns>\n" (sent data, time until
//          the host's first byte) and "RDIGEST <hex> <bytes> <ns>\n"
//          (received data) on the control connection.
//   streams     "STREAMS <n>\n" from the host, then n tasks send 1 GiB
//               in total to the sink on n concurrent connections
//               (per-stream xorshift64 data and SHA-256); "SDIGEST <hex>
//               <bytes>\n" per stream and "SDONE <bytes> <ns>\n".
//   http / ws   httpd_start(80, 0), "READY\n", wait for "DONE ok"; http
//               then fetches /len, /chunked and /close from the host's
//               test server (port "web") with http_get.
//   https       httpd_start(0, 443), waits for the persistent TLS identity
//               and runs `net cert` (fingerprint and PEM on the console,
//               which the host's curl --cacert uses), "READY\n", wait for
//               "DONE ok"; then http_get over HTTPS to our own address with
//               the identity's two certificates as the only trust anchors:
//               the client lists mldsa65 first, so the server must present
//               its ML-DSA-65 certificate (checked through http_get's
//               info).
//   oob         urgent data both ways against BSD sockets (oob_mode):
//               out of band, then with OOBINLINE on both sides.
//   reorder     8 MiB each way while the relay reorders and duplicates
//               frames, then "STATS ..." from tcp_info (D-SACKs sent and
//               received, reo_wnd growth, undone recoveries).
//   ecn         the same transfer while the relay marks CE (RFC 3168)
//               both ways, then "STATS ecn=.. ce=.. cuts=.. rcvbuf=..".
module {
  llvm.func @cc_name(i64) -> !llvm.ptr
  llvm.func @t_port(!llvm.ptr, i64) -> i64
  llvm.func @t_gateway4() -> i64
  llvm.func @t_gateway6(!llvm.ptr, i64) -> i64
  llvm.func @ipa_format(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @k_ctrl("ctrl")
  llvm.mlir.global internal constant @k_sink("sink")
  llvm.mlir.global internal constant @k_web("web")
  llvm.func @net_pairs() -> i64
  llvm.func @dhcp_wait(i64) -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @tcp_connect(!llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_send(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_recv(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_close(!llvm.ptr)
  llvm.func @tcp_send_urgent(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_recv_oob(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @tcp_urgent_mark(!llvm.ptr) -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @tcp_shutdown(!llvm.ptr, i64) -> i64
  llvm.func @tcp_setopt(!llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_info(!llvm.ptr, !llvm.ptr)
  llvm.func @tcp_stat(i64) -> i64
  llvm.func @httpd_start(i64, i64) -> i64
  llvm.func @tls_identity_fingerprint(!llvm.ptr) -> i64
  llvm.func @tls_identity_get(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @tls_identity_get_mldsa(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @x509_anchor_from_der(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @tls_config_new(i64) -> !llvm.ptr
  llvm.func @tls_config_free(!llvm.ptr)
  llvm.func @tls_config_set_trust(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @tls_config_set_server_name(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @t_sh_run(!llvm.ptr) -> i64
  llvm.func @net_addr4() -> i64
  func.func private @http_test_routes() -> i64
  llvm.func @httpd_stat(i64) -> i64
  llvm.func @http_get(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sha256_init(!llvm.ptr)
  llvm.func @sha256_update(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @sha256_final(!llvm.ptr, !llvm.ptr)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @puthex(i64)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @m_nodev("tcp: no network device or lease\0A\00")
  llvm.mlir.global internal constant @m_nopeer("tcp: no host peer on the control port, error \00")
  llvm.mlir.global internal constant @m_step("tcp: host step \00")
  llvm.mlir.global internal constant @m_got(" got \00")
  llvm.mlir.global internal constant @m_echo("tcp: echo ok, bytes \00")
  llvm.mlir.global internal constant @m_bulk("tcp: bulk sha256 \00")
  llvm.mlir.global internal constant @m_bytes(" bytes \00")
  llvm.mlir.global internal constant @m_ms(" ms \00")
  llvm.mlir.global internal constant @m_rate(" MiB/s \00")
  llvm.mlir.global internal constant @m_info("tcp: bulk sender retransmissions \00")
  llvm.mlir.global internal constant @m_rx("tcp: bulk received bytes \00")
  llvm.mlir.global internal constant @m_ccname("tcp: bulk controller \00")
  llvm.mlir.global internal constant @m_local("tcp: local http_get in-process \00")
  llvm.mlir.global internal constant @s_localhost("localhost\00")
  llvm.mlir.global internal constant @s_slash("/\00")
  llvm.mlir.global internal constant @m_web("tcp: host checked the web service, requests \00")
  llvm.mlir.global internal constant @s_mode("MODE \00")
  llvm.mlir.global internal constant @s_echo("echo\00")
  llvm.mlir.global internal constant @s_bulk("bulk\00")
  llvm.mlir.global internal constant @s_http("http\00")
  llvm.mlir.global internal constant @s_https("https\00")
  llvm.mlir.global internal constant @s_ws("ws\00")
  llvm.mlir.global internal constant @s_oob("oob\00")
  llvm.mlir.global internal constant @s_reorder("reorder\00")
  llvm.mlir.global internal constant @s_inline("INLINE\00")
  llvm.mlir.global internal constant @s_abc("abc")
  llvm.mlir.global internal constant @s_def("def")
  llvm.mlir.global internal constant @s_ghi("ghi")
  llvm.mlir.global internal constant @s_yjkl("Yjkl")
  llvm.mlir.global internal constant @s_pqr("PQR")
  llvm.mlir.global internal constant @s_st("ST\0A")
  llvm.mlir.global internal constant @s_uvw("UVW")
  llvm.mlir.global internal constant @s_xy("XY\0A")
  llvm.mlir.global internal constant @s_oobok("OOB ok\0A")
  llvm.mlir.global internal constant @s_oobfail("OOB fail\0A")
  llvm.mlir.global internal constant @m_oob("tcp: urgent data both ways with the host ok\0A\00")
  llvm.mlir.global internal constant @m_reorder("tcp: reorder \00")
  llvm.mlir.global internal constant @k_reo("STATS reo=")
  llvm.mlir.global internal constant @k_rounds(" rounds=")
  llvm.mlir.global internal constant @k_dsrx(" dsack_rx=")
  llvm.mlir.global internal constant @k_dstx(" dsack_tx=")
  llvm.mlir.global internal constant @k_undo(" undo=")
  llvm.mlir.global internal constant @k_retx(" retx=")
  llvm.mlir.global internal constant @s_ecn("ecn\00")
  llvm.mlir.global internal constant @m_ecn("tcp: ecn \00")
  llvm.mlir.global internal constant @k_ecn("STATS ecn=")
  llvm.mlir.global internal constant @k_ce(" ce=")
  llvm.mlir.global internal constant @k_cuts(" cuts=")
  llvm.mlir.global internal constant @k_rcvbuf(" rcvbuf=")
  llvm.mlir.global internal constant @s_ready("READY\0A")
  llvm.func @serial_flush()
  llvm.mlir.global internal constant @s_netcert("net cert\00")
  llvm.mlir.global internal constant @p_root("/\00")
  llvm.mlir.global internal constant @m_self("tcp: https self get bytes \00")
  llvm.mlir.global internal constant @s_doneok("DONE ok\00")
  llvm.mlir.global internal constant @s_digest("DIGEST ")
  llvm.mlir.global internal constant @s_streams("STREAMS ")
  llvm.mlir.global internal constant @s_sdigest("SDIGEST ")
  llvm.mlir.global internal constant @s_sdone("SDONE ")
  llvm.mlir.global internal constant @s_streams_mode("streams\00")
  llvm.mlir.global internal constant @m_streams("tcp: streams \00")
  llvm.mlir.global internal constant @hexdig("0123456789abcdef")
  llvm.mlir.global internal constant @p_len("/len\00")
  llvm.mlir.global internal constant @p_chunked("/chunked\00")
  llvm.mlir.global internal constant @p_close("/close\00")
  llvm.mlir.global internal constant @m_get("tcp: http_get from the host's web port \00")

  func.func private @expect(%acc: i64, %step: i64, %got: i64, %want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %clean = arith.cmpi eq, %acc, %c0 : i64
    %same = arith.cmpi eq, %got, %want : i64
    %t = arith.constant true
    %diff = arith.xori %same, %t : i1
    %report = arith.andi %diff, %clean : i1
    %r = scf.if %report -> (i64) {
      %m = llvm.mlir.addressof @m_step : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @putu64(%step) : (i64) -> ()
      %g = llvm.mlir.addressof @m_got : !llvm.ptr
      llvm.call @puts(%g) : (!llvm.ptr) -> ()
      llvm.call @puthex(%got) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
      scf.yield %step : i64
    } else {
      scf.yield %acc : i64
    }
    return %r : i64
  }

  // NUL-terminated string equality of a (length n, not terminated) and z.
  func.func private @streq(%a: !llvm.ptr, %n: i64, %z: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z8 = arith.constant 0 : i8
    %r:2 = scf.while (%i = %c0, %ok = %c1) : (i64, i64) -> (i64, i64) {
      %in = arith.cmpi slt, %i, %n : i64
      %good = arith.cmpi ne, %ok, %c0 : i64
      %more = arith.andi %in, %good : i1
      scf.condition(%more) %i, %ok : i64, i64
    } do {
    ^bb0(%i: i64, %ok: i64):
      %pa = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pz = llvm.getelementptr %z[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %va = llvm.load %pa : !llvm.ptr -> i8
      %vz = llvm.load %pz : !llvm.ptr -> i8
      %eq = arith.cmpi eq, %va, %vz : i8
      %e = arith.extui %eq : i1 to i64
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1, %e : i64, i64
    }
    %pz = llvm.getelementptr %z[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %end = llvm.load %pz : !llvm.ptr -> i8
    %term = arith.cmpi eq, %end, %z8 : i8
    %okb = arith.cmpi ne, %r#1, %c0 : i64
    %res = arith.andi %okb, %term : i1
    return %res : i1
  }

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

  // Receives exactly n bytes; n or a negative error.
  func.func private @recv_all(%s: !llvm.ptr, %buf: !llvm.ptr, %n: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %eio = arith.constant -5 : i64
    %r:2 = scf.while (%got = %c0, %err = %c0) : (i64, i64) -> (i64, i64) {
      %less = arith.cmpi slt, %got, %n : i64
      %ok = arith.cmpi eq, %err, %c0 : i64
      %more = arith.andi %less, %ok : i1
      scf.condition(%more) %got, %err : i64, i64
    } do {
    ^bb0(%got: i64, %err: i64):
      %p = llvm.getelementptr %buf[%got] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %left = arith.subi %n, %got : i64
      %x = llvm.call @tcp_recv(%s, %p, %left, %timeout) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %pos = arith.cmpi sgt, %x, %c0 : i64
      %g1 = arith.addi %got, %x : i64
      %gn = arith.select %pos, %g1, %got : i64
      %neg = arith.cmpi slt, %x, %c0 : i64
      %e0 = arith.select %neg, %x, %eio : i64
      %en = arith.select %pos, %c0, %e0 : i64
      scf.yield %gn, %en : i64, i64
    }
    %bad = arith.cmpi ne, %r#1, %c0 : i64
    %res = arith.select %bad, %r#1, %r#0 : i64
    return %res : i64
  }

  // Decimal digits of v at p; returns the count.
  func.func private @utoa(%p: !llvm.ptr, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    %c20 = arith.constant 20 : i64
    %tmp = llvm.alloca %c20 x i8 : (i64) -> !llvm.ptr
    %digits:2 = scf.while (%x = %v, %k = %c0) : (i64, i64) -> (i64, i64) {
      %first = arith.cmpi eq, %k, %c0 : i64
      %nz = arith.cmpi ne, %x, %c0 : i64
      %more = arith.ori %first, %nz : i1
      scf.condition(%more) %x, %k : i64, i64
    } do {
    ^bb0(%x: i64, %k: i64):
      %d = arith.remui %x, %c10 : i64
      %ch = arith.addi %d, %c48 : i64
      %b = arith.trunci %ch : i64 to i8
      %q = llvm.getelementptr %tmp[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %q : i8, !llvm.ptr
      %x1 = arith.divui %x, %c10 : i64
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %x1, %k1 : i64, i64
    }
    scf.for %i = %c0 to %digits#1 step %c1 : i64 {
      %ri0 = arith.subi %digits#1, %i : i64
      %ri = arith.subi %ri0, %c1 : i64
      %q = llvm.getelementptr %tmp[%ri] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %q : !llvm.ptr -> i8
      %d = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %d : i8, !llvm.ptr
    }
    return %digits#1 : i64
  }

  // 64 hex digits of a 32-byte digest at p.
  func.func private @hex32(%p: !llvm.ptr, %d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c32 = arith.constant 32 : i64
    %hx = llvm.mlir.addressof @hexdig : !llvm.ptr
    scf.for %i = %c0 to %c32 step %c1 : i64 {
      %bp = llvm.getelementptr %d[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b8 = llvm.load %bp : !llvm.ptr -> i8
      %b = arith.extui %b8 : i8 to i64
      %hi = arith.shrui %b, %c4 : i64
      %lo = arith.andi %b, %c15 : i64
      %hp = llvm.getelementptr %hx[%hi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %lp = llvm.getelementptr %hx[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %hc = llvm.load %hp : !llvm.ptr -> i8
      %lc = llvm.load %lp : !llvm.ptr -> i8
      %o2 = arith.addi %i, %i : i64
      %q0 = llvm.getelementptr %p[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %hc, %q0 : i8, !llvm.ptr
      %o3 = arith.addi %o2, %c1 : i64
      %q1 = llvm.getelementptr %p[%o3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %lc, %q1 : i8, !llvm.ptr
    }
    return
  }

  // 1 MiB in 16 KiB pieces, each echoed back by the host and compared.
  func.func private @echo_phase(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c131 = arith.constant 131 : i64
    %c255 = arith.constant 255 : i64
    %rounds = arith.constant 64 : i64
    %piece = arith.constant 16384 : i64
    %to = arith.constant 30000000000 : i64
    %out = llvm.call @alloc(%piece) : (i64) -> !llvm.ptr
    %in = llvm.call @alloc(%piece) : (i64) -> !llvm.ptr
    %r = scf.for %k = %c0 to %rounds step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %clean = arith.cmpi eq, %acc, %c0 : i64
      %x = scf.if %clean -> (i64) {
        scf.for %i = %c0 to %piece step %c1 : i64 {
          %a = arith.muli %i, %c131 : i64
          %b = arith.muli %k, %c7 : i64
          %v = arith.addi %a, %b : i64
          %m = arith.andi %v, %c255 : i64
          %t8 = arith.trunci %m : i64 to i8
          %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %t8, %p : i8, !llvm.ptr
        }
        %sent = llvm.call @tcp_send(%s, %out, %piece, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %c10 = arith.constant 10 : i64
        %e1 = func.call @expect(%c0, %c10, %sent, %piece) : (i64, i64, i64, i64) -> i64
        %got = func.call @recv_all(%s, %in, %piece, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %c11 = arith.constant 11 : i64
        %e2 = func.call @expect(%e1, %c11, %got, %piece) : (i64, i64, i64, i64) -> i64
        %cmp = llvm.call @memcmp(%out, %in, %piece) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %cmp64 = arith.extsi %cmp : i32 to i64
        %c12 = arith.constant 12 : i64
        %e3 = func.call @expect(%e2, %c12, %cmp64, %c0) : (i64, i64, i64, i64) -> i64
        scf.yield %e3 : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %x : i64
    }
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%in) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // 1 GiB of xorshift64 data to the host sink, SHA-256 alongside.
  func.func private @bulk(%ctrl: !llvm.ptr, %host: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c13 = arith.constant 13 : i64
    %c17 = arith.constant 17 : i64
    %c20 = arith.constant 20 : i64
    %c32 = arith.constant 32 : i64
    %c112 = arith.constant 112 : i64
    %ks = llvm.mlir.addressof @k_sink : !llvm.ptr
    %c4k = arith.constant 4 : i64
    %port = llvm.call @t_port(%ks, %c4k) : (!llvm.ptr, i64) -> i64
    %chunk = arith.constant 65536 : i64
    %words = arith.constant 8192 : i64
    %total = arith.constant 1073741824 : i64
    %cto = arith.constant 5000000000 : i64
    %sto = arith.constant 60000000000 : i64
    %c21 = arith.constant 21 : i64
    %ti = llvm.call @tcp_connect(%host, %port, %cto) : (!llvm.ptr, i64, i64) -> i64
    %ok = arith.cmpi sge, %ti, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %s = llvm.inttoptr %ti : i64 to !llvm.ptr
      %buf = llvm.call @alloc(%chunk) : (i64) -> !llvm.ptr
      %ctx = llvm.call @alloc(%c112) : (i64) -> !llvm.ptr
      llvm.call @sha256_init(%ctx) : (!llvm.ptr) -> ()
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %n = arith.divui %total, %chunk : i64
      %seed = arith.constant 7640891576956012809 : i64
      %res:3 = scf.for %k = %c0 to %n step %c1 iter_args(%x = %seed, %sent = %c0, %err = %c0) -> (i64, i64, i64) : i64 {
        %clean = arith.cmpi eq, %err, %c0 : i64
        %o:3 = scf.if %clean -> (i64, i64, i64) {
          %xe = scf.for %i = %c0 to %words step %c1 iter_args(%y = %x) -> (i64) : i64 {
            %a = arith.shli %y, %c13 : i64
            %y1 = arith.xori %y, %a : i64
            %b = arith.shrui %y1, %c7 : i64
            %y2 = arith.xori %y1, %b : i64
            %c = arith.shli %y2, %c17 : i64
            %y3 = arith.xori %y2, %c : i64
            %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %y3, %p : i64, !llvm.ptr
            scf.yield %y3 : i64
          }
          llvm.call @sha256_update(%ctx, %buf, %chunk) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          %w = llvm.call @tcp_send(%s, %buf, %chunk, %sto) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
          %full = arith.cmpi eq, %w, %chunk : i64
          %pos = arith.cmpi sgt, %w, %c0 : i64
          %add = arith.select %pos, %w, %c0 : i64
          %s1 = arith.addi %sent, %add : i64
          %eio = arith.constant -5 : i64
          %e0 = arith.select %pos, %eio, %w : i64
          %e1 = arith.select %full, %c0, %e0 : i64
          scf.yield %xe, %s1, %e1 : i64, i64, i64
        } else {
          scf.yield %x, %sent, %err : i64, i64, i64
        }
        scf.yield %o#0, %o#1, %o#2 : i64, i64, i64
      }
      %niw = layout.constant @TCP_INFO_WORDS
      %info = llvm.alloca %niw x i64 : (i64) -> !llvm.ptr
      llvm.call @tcp_info(%s, %info) : (!llvm.ptr, !llvm.ptr) -> ()
      %sh = llvm.call @tcp_shutdown(%s, %c1) : (!llvm.ptr, i64) -> i64
      // After our FIN the sink answers with 64 MiB of its own and closes:
      // its first byte marks the end of the send phase (every byte
      // arrived), the rest exercises the receive path.
      %rctx = llvm.call @alloc(%c112) : (i64) -> !llvm.ptr
      llvm.call @sha256_init(%rctx) : (!llvm.ptr) -> ()
      // (bytes, first-byte time, end time, result of the last recv)
      %rx:4 = scf.while (%rb = %c0, %tf = %c0, %te = %c0, %last = %c1) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
        %more = arith.cmpi sgt, %last, %c0 : i64
        scf.condition(%more) %rb, %tf, %te, %last : i64, i64, i64, i64
      } do {
      ^bb0(%rb: i64, %tf: i64, %te: i64, %last: i64):
        %g = llvm.call @tcp_recv(%s, %buf, %chunk, %sto) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %tn = llvm.call @monotonic_ns() : () -> i64
        %got = arith.cmpi sgt, %g, %c0 : i64
        scf.if %got {
          llvm.call @sha256_update(%rctx, %buf, %g) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        }
        %first = arith.cmpi eq, %tf, %c0 : i64
        %mark = arith.andi %first, %got : i1
        %tf1 = arith.select %mark, %tn, %tf : i64
        %add = arith.select %got, %g, %c0 : i64
        %rb1 = arith.addi %rb, %add : i64
        scf.yield %rb1, %tf1, %tn, %g : i64, i64, i64, i64
      }
      llvm.call @tcp_close(%s) : (!llvm.ptr) -> ()
      %dig = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
      llvm.call @sha256_final(%ctx, %dig) : (!llvm.ptr, !llvm.ptr) -> ()
      %ns = arith.subi %rx#1, %t0 : i64
      // Report on the console and to the host.
      %line = llvm.call @alloc_zeroed(%c112) : (i64) -> !llvm.ptr
      %dp = llvm.mlir.addressof @s_digest : !llvm.ptr
      %c7b = arith.constant 7 : i64
      scf.for %i = %c0 to %c7b step %c1 : i64 {
        %a = llvm.getelementptr %dp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.getelementptr %line[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v = llvm.load %a : !llvm.ptr -> i8
        llvm.store %v, %b : i8, !llvm.ptr
      }
      %hp = llvm.getelementptr %line[%c7b] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @hex32(%hp, %dig) : (!llvm.ptr, !llvm.ptr) -> ()
      %c71 = arith.constant 71 : i64
      %sp = arith.constant 32 : i8
      %p71 = llvm.getelementptr %line[%c71] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %sp, %p71 : i8, !llvm.ptr
      %c72 = arith.constant 72 : i64
      %p72 = llvm.getelementptr %line[%c72] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %l1 = func.call @utoa(%p72, %res#1) : (!llvm.ptr, i64) -> i64
      %o2 = arith.addi %c72, %l1 : i64
      %p2 = llvm.getelementptr %line[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %sp, %p2 : i8, !llvm.ptr
      %o3 = arith.addi %o2, %c1 : i64
      %p3 = llvm.getelementptr %line[%o3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %l2 = func.call @utoa(%p3, %ns) : (!llvm.ptr, i64) -> i64
      %o4 = arith.addi %o3, %l2 : i64
      %p4 = llvm.getelementptr %line[%o4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %nl = arith.constant 10 : i8
      llvm.store %nl, %p4 : i8, !llvm.ptr
      %len = arith.addi %o4, %c1 : i64
      %mb = llvm.mlir.addressof @m_bulk : !llvm.ptr
      llvm.call @puts(%mb) : (!llvm.ptr) -> ()
      %z = arith.constant 0 : i8
      %c71e = arith.constant 71 : i64
      %pe = llvm.getelementptr %line[%c71e] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %z, %pe : i8, !llvm.ptr
      llvm.call @puts(%hp) : (!llvm.ptr) -> ()
      llvm.store %sp, %pe : i8, !llvm.ptr
      %mby = llvm.mlir.addressof @m_bytes : !llvm.ptr
      llvm.call @puts(%mby) : (!llvm.ptr) -> ()
      llvm.call @putu64(%res#1) : (i64) -> ()
      %mms = llvm.mlir.addressof @m_ms : !llvm.ptr
      llvm.call @puts(%mms) : (!llvm.ptr) -> ()
      %msd = arith.constant 1000000 : i64
      %ms = arith.divui %ns, %msd : i64
      llvm.call @putu64(%ms) : (i64) -> ()
      %mr = llvm.mlir.addressof @m_rate : !llvm.ptr
      llvm.call @puts(%mr) : (!llvm.ptr) -> ()
      %ms1 = arith.maxui %ms, %c1 : i64
      %kb = arith.constant 1000 : i64
      %mib0 = arith.shrui %res#1, %c20 : i64
      %mib1 = arith.muli %mib0, %kb : i64
      %rate = arith.divui %mib1, %ms1 : i64
      llvm.call @putu64(%rate) : (i64) -> ()
      %nl2 = arith.constant 10 : i8
      llvm.call @putc(%nl2) : (i8) -> ()
      %mi = llvm.mlir.addressof @m_info : !llvm.ptr
      llvm.call @puts(%mi) : (!llvm.ptr) -> ()
      %c13i = arith.constant 13 : i64
      %rp = llvm.getelementptr %info[%c13i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %rtx = llvm.load %rp : !llvm.ptr -> i64
      llvm.call @putu64(%rtx) : (i64) -> ()
      llvm.call @putc(%nl2) : (i8) -> ()
      // The congestion controller that carried the bulk data (tcp_info 34).
      %mcn = llvm.mlir.addressof @m_ccname : !llvm.ptr
      llvm.call @puts(%mcn) : (!llvm.ptr) -> ()
      %c34i = arith.constant 34 : i64
      %cp = llvm.getelementptr %info[%c34i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %cid = llvm.load %cp : !llvm.ptr -> i64
      %cname = llvm.call @cc_name(%cid) : (i64) -> !llvm.ptr
      llvm.call @puts(%cname) : (!llvm.ptr) -> ()
      llvm.call @putc(%nl2) : (i8) -> ()
      %to = arith.constant 30000000000 : i64
      %wr = llvm.call @tcp_send(%ctrl, %line, %len, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      // "RDIGEST <hex> <bytes> <ns>\n" for the returned data.
      %rdig = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
      llvm.call @sha256_final(%rctx, %rdig) : (!llvm.ptr, !llvm.ptr) -> ()
      %rline = llvm.call @alloc_zeroed(%c112) : (i64) -> !llvm.ptr
      %R = arith.constant 82 : i8
      llvm.store %R, %rline : i8, !llvm.ptr
      %rl1 = llvm.getelementptr %rline[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.for %i = %c0 to %c7b step %c1 : i64 {
        %a = llvm.getelementptr %dp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.getelementptr %rl1[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v = llvm.load %a : !llvm.ptr -> i8
        llvm.store %v, %b : i8, !llvm.ptr
      }
      %c8r = arith.constant 8 : i64
      %rhp = llvm.getelementptr %rline[%c8r] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @hex32(%rhp, %rdig) : (!llvm.ptr, !llvm.ptr) -> ()
      %c72r = arith.constant 72 : i64
      %rp72 = llvm.getelementptr %rline[%c72r] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %sp, %rp72 : i8, !llvm.ptr
      %c73r = arith.constant 73 : i64
      %rp73 = llvm.getelementptr %rline[%c73r] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rl2 = func.call @utoa(%rp73, %rx#0) : (!llvm.ptr, i64) -> i64
      %ro3 = arith.addi %c73r, %rl2 : i64
      %rp3 = llvm.getelementptr %rline[%ro3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %sp, %rp3 : i8, !llvm.ptr
      %ro4 = arith.addi %ro3, %c1 : i64
      %rp4 = llvm.getelementptr %rline[%ro4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rns = arith.subi %rx#2, %rx#1 : i64
      %rl3 = func.call @utoa(%rp4, %rns) : (!llvm.ptr, i64) -> i64
      %ro5 = arith.addi %ro4, %rl3 : i64
      %rp5 = llvm.getelementptr %rline[%ro5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %nl, %rp5 : i8, !llvm.ptr
      %rlen = arith.addi %ro5, %c1 : i64
      %mrx = llvm.mlir.addressof @m_rx : !llvm.ptr
      llvm.call @puts(%mrx) : (!llvm.ptr) -> ()
      llvm.call @putu64(%rx#0) : (i64) -> ()
      llvm.call @puts(%mms) : (!llvm.ptr) -> ()
      %rms = arith.divui %rns, %msd : i64
      llvm.call @putu64(%rms) : (i64) -> ()
      llvm.call @putc(%nl2) : (i8) -> ()
      %wr2 = llvm.call @tcp_send(%ctrl, %rline, %rlen, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      llvm.call @free(%rline) : (!llvm.ptr) -> ()
      llvm.call @free(%rctx) : (!llvm.ptr) -> ()
      llvm.call @free(%line) : (!llvm.ptr) -> ()
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      llvm.call @free(%ctx) : (!llvm.ptr) -> ()
      %e1 = func.call @expect(%c0, %c20, %res#2, %c0) : (i64, i64, i64, i64) -> i64
      %e2 = func.call @expect(%e1, %c21, %res#1, %total) : (i64, i64, i64, i64) -> i64
      %c22 = arith.constant 22 : i64
      %e3 = func.call @expect(%e2, %c22, %rx#3, %c0) : (i64, i64, i64, i64) -> i64
      %c23 = arith.constant 23 : i64
      %e4 = func.call @expect(%e3, %c23, %wr, %len) : (i64, i64, i64, i64) -> i64
      %c24 = arith.constant 24 : i64
      %e5 = func.call @expect(%e4, %c24, %wr2, %rlen) : (i64, i64, i64, i64) -> i64
      %c25 = arith.constant 25 : i64
      %back = arith.constant 67108864 : i64
      %e6 = func.call @expect(%e5, %c25, %rx#0, %back) : (i64, i64, i64, i64) -> i64
      scf.yield %e6 : i64
    } else {
      %e = func.call @expect(%c0, %c20, %ti, %c0) : (i64, i64, i64, i64) -> i64
      scf.yield %e : i64
    }
    return %r : i64
  }

  // One stream of mode "streams" (a task): the record at %rec is
  // {host ptr, port, seed, bytes, sent (out), digest[32] (out)} at byte
  // offsets 0, 8, 16, 24, 32, 40.  Connects to the host's sink, sends
  // `bytes` of xorshift64 data from `seed` (SHA-256 alongside), closes
  // its sending half and waits for the host's close.  0 or the error.
  func.func private @stream_task(%rec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %c17 = arith.constant 17 : i64
    %c112 = arith.constant 112 : i64
    %chunk = arith.constant 65536 : i64
    %words = arith.constant 8192 : i64
    %cto = arith.constant 5000000000 : i64
    %sto = arith.constant 60000000000 : i64
    %host = llvm.load %rec : !llvm.ptr -> !llvm.ptr
    %pp = llvm.getelementptr %rec[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %port = llvm.load %pp : !llvm.ptr -> i64
    %sp = llvm.getelementptr %rec[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %seed = llvm.load %sp : !llvm.ptr -> i64
    %bp = llvm.getelementptr %rec[24] : (!llvm.ptr) -> !llvm.ptr, i8
    %bytes = llvm.load %bp : !llvm.ptr -> i64
    %ti = llvm.call @tcp_connect(%host, %port, %cto) : (!llvm.ptr, i64, i64) -> i64
    %ok = arith.cmpi sge, %ti, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %s = llvm.inttoptr %ti : i64 to !llvm.ptr
      %buf = llvm.call @alloc(%chunk) : (i64) -> !llvm.ptr
      %ctx = llvm.call @alloc(%c112) : (i64) -> !llvm.ptr
      llvm.call @sha256_init(%ctx) : (!llvm.ptr) -> ()
      %n = arith.divui %bytes, %chunk : i64
      %res:3 = scf.for %k = %c0 to %n step %c1 iter_args(%x = %seed, %sent = %c0, %err = %c0) -> (i64, i64, i64) : i64 {
        %clean = arith.cmpi eq, %err, %c0 : i64
        %o:3 = scf.if %clean -> (i64, i64, i64) {
          %xe = scf.for %i = %c0 to %words step %c1 iter_args(%y = %x) -> (i64) : i64 {
            %a = arith.shli %y, %c13 : i64
            %y1 = arith.xori %y, %a : i64
            %b = arith.shrui %y1, %c7 : i64
            %y2 = arith.xori %y1, %b : i64
            %c = arith.shli %y2, %c17 : i64
            %y3 = arith.xori %y2, %c : i64
            %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %y3, %p : i64, !llvm.ptr
            scf.yield %y3 : i64
          }
          llvm.call @sha256_update(%ctx, %buf, %chunk) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          %w = llvm.call @tcp_send(%s, %buf, %chunk, %sto) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
          %full = arith.cmpi eq, %w, %chunk : i64
          %pos = arith.cmpi sgt, %w, %c0 : i64
          %add = arith.select %pos, %w, %c0 : i64
          %s1 = arith.addi %sent, %add : i64
          %eio = arith.constant -5 : i64
          %e0 = arith.select %pos, %eio, %w : i64
          %e1 = arith.select %full, %c0, %e0 : i64
          scf.yield %xe, %s1, %e1 : i64, i64, i64
        } else {
          scf.yield %x, %sent, %err : i64, i64, i64
        }
        scf.yield %o#0, %o#1, %o#2 : i64, i64, i64
      }
      %dg = llvm.getelementptr %rec[40] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @sha256_final(%ctx, %dg) : (!llvm.ptr, !llvm.ptr) -> ()
      %snt = llvm.getelementptr %rec[32] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %res#1, %snt : i64, !llvm.ptr
      %sh = llvm.call @tcp_shutdown(%s, %c1) : (!llvm.ptr, i64) -> i64
      // The host closes once it has read our FIN: drain until then.
      %last = scf.while (%g = %c1) : (i64) -> i64 {
        %more = arith.cmpi sgt, %g, %c0 : i64
        scf.condition(%more) %g : i64
      } do {
      ^bb0(%g: i64):
        %g1 = llvm.call @tcp_recv(%s, %buf, %chunk, %sto) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        scf.yield %g1 : i64
      }
      llvm.call @tcp_close(%s) : (!llvm.ptr) -> ()
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      llvm.call @free(%ctx) : (!llvm.ptr) -> ()
      %bad = arith.cmpi ne, %res#2, %c0 : i64
      %r1 = arith.select %bad, %res#2, %last : i64
      scf.yield %r1 : i64
    } else {
      scf.yield %ti : i64
    }
    return %r : i64
  }

  // Mode "streams": the host sends "STREAMS <n>\n" (1 <= n <= 16); n tasks
  // each send 1 GiB / n (in 64 KiB units) of their own xorshift64 data to
  // the host's sink on their own connection, concurrently (iperf -P
  // style); then "SDIGEST <hex> <bytes>\n" per stream and "SDONE <bytes>
  // <ns>\n" (all streams, time from the first connect to the last close)
  // on the control connection.  0 or the failing step.
  func.func private @streams(%ctrl: !llvm.ptr, %host: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %rsz = arith.constant 72 : i64
    %c112 = arith.constant 112 : i64
    %c4k = arith.constant 4 : i64
    %sp = arith.constant 32 : i8
    %nl = arith.constant 10 : i8
    %to = arith.constant 30000000000 : i64
    %line = llvm.call @alloc_zeroed(%c112) : (i64) -> !llvm.ptr
    %ln = func.call @read_line(%ctrl, %line, %c64, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %kp = llvm.mlir.addressof @s_streams : !llvm.ptr
    %pre = llvm.call @memcmp(%line, %kp, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %pre0 = arith.constant 0 : i32
    %hdr = arith.cmpi eq, %pre, %pre0 : i32
    %long = arith.cmpi sgt, %ln, %c8 : i64
    %hok = arith.andi %hdr, %long : i1
    %hlen = arith.select %hok, %ln, %c8 : i64
    // Decimal stream count after "STREAMS ".
    %n = scf.for %i = %c8 to %hlen step %c1 iter_args(%v = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %line[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ch = llvm.load %p : !llvm.ptr -> i8
      %d = arith.extui %ch : i8 to i64
      %dv = arith.subi %d, %c48 : i64
      %v10 = arith.muli %v, %c10 : i64
      %v1 = arith.addi %v10, %dv : i64
      scf.yield %v1 : i64
    }
    %nlo = arith.cmpi sge, %n, %c1 : i64
    %nhi = arith.cmpi sle, %n, %c16 : i64
    %nok0 = arith.andi %nlo, %nhi : i1
    %nok = arith.andi %nok0, %hok : i1
    %nok64 = arith.extui %nok : i1 to i64
    %c40 = arith.constant 40 : i64
    %e0 = func.call @expect(%c0, %c40, %nok64, %c1) : (i64, i64, i64, i64) -> i64
    %r = scf.if %nok -> (i64) {
      %ks = llvm.mlir.addressof @k_sink : !llvm.ptr
      %port = llvm.call @t_port(%ks, %c4k) : (!llvm.ptr, i64) -> i64
      %total = arith.constant 1073741824 : i64
      %per0 = arith.divui %total, %n : i64
      %mask = arith.constant -65536 : i64
      %per = arith.andi %per0, %mask : i64
      %rb = arith.muli %n, %rsz : i64
      %recs = llvm.call @alloc_zeroed(%rb) : (i64) -> !llvm.ptr
      %tb = arith.muli %n, %c8 : i64
      %tasks = llvm.call @alloc_zeroed(%tb) : (i64) -> !llvm.ptr
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %golden = arith.constant -7046029254386353131 : i64
      %seed0 = arith.constant 7640891576956012809 : i64
      scf.for %k = %c0 to %n step %c1 : i64 {
        %off = arith.muli %k, %rsz : i64
        %rec = llvm.getelementptr %recs[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %host, %rec : !llvm.ptr, !llvm.ptr
        %pp = llvm.getelementptr %rec[8] : (!llvm.ptr) -> !llvm.ptr, i8
        llvm.store %port, %pp : i64, !llvm.ptr
        %k1 = arith.addi %k, %c1 : i64
        %mix = arith.muli %k1, %golden : i64
        %seed = arith.xori %seed0, %mix : i64
        %sdp = llvm.getelementptr %rec[16] : (!llvm.ptr) -> !llvm.ptr, i8
        llvm.store %seed, %sdp : i64, !llvm.ptr
        %bp = llvm.getelementptr %rec[24] : (!llvm.ptr) -> !llvm.ptr, i8
        llvm.store %per, %bp : i64, !llvm.ptr
        %task = work.spawn @stream_task(%rec) io
        %tp = llvm.getelementptr %tasks[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %task, %tp : !llvm.ptr, !llvm.ptr
      }
      // Join every stream; the first failure (its error) is reported.
      %jerr = scf.for %k = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %tp = llvm.getelementptr %tasks[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %task = llvm.load %tp : !llvm.ptr -> !llvm.ptr
        %res = work.join %task
        %first = arith.cmpi eq, %acc, %c0 : i64
        %a1 = arith.select %first, %res, %acc : i64
        scf.yield %a1 : i64
      }
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %ns = arith.subi %t1, %t0 : i64
      // "SDIGEST <hex> <bytes>\n" per stream.
      %dp = llvm.mlir.addressof @s_sdigest : !llvm.ptr
      %sum:2 = scf.for %k = %c0 to %n step %c1 iter_args(%bytes = %c0, %werr = %c0) -> (i64, i64) : i64 {
        %off = arith.muli %k, %rsz : i64
        %rec = llvm.getelementptr %recs[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %snp = llvm.getelementptr %rec[32] : (!llvm.ptr) -> !llvm.ptr, i8
        %sent = llvm.load %snp : !llvm.ptr -> i64
        %dg = llvm.getelementptr %rec[40] : (!llvm.ptr) -> !llvm.ptr, i8
        %c8b = arith.constant 8 : i64
        "llvm.intr.memcpy"(%line, %dp, %c8b) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %hp = llvm.getelementptr %line[8] : (!llvm.ptr) -> !llvm.ptr, i8
        func.call @hex32(%hp, %dg) : (!llvm.ptr, !llvm.ptr) -> ()
        %c72 = arith.constant 72 : i64
        %p72 = llvm.getelementptr %line[%c72] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %sp, %p72 : i8, !llvm.ptr
        %c73 = arith.constant 73 : i64
        %p73 = llvm.getelementptr %line[%c73] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %l = func.call @utoa(%p73, %sent) : (!llvm.ptr, i64) -> i64
        %o = arith.addi %c73, %l : i64
        %pe = llvm.getelementptr %line[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %nl, %pe : i8, !llvm.ptr
        %len = arith.addi %o, %c1 : i64
        %w = llvm.call @tcp_send(%ctrl, %line, %len, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %wok = arith.cmpi eq, %w, %len : i64
        %w1 = arith.select %wok, %werr, %c1 : i64
        %b1 = arith.addi %bytes, %sent : i64
        scf.yield %b1, %w1 : i64, i64
      }
      // "SDONE <bytes> <ns>\n".
      %dn = llvm.mlir.addressof @s_sdone : !llvm.ptr
      %c6 = arith.constant 6 : i64
      "llvm.intr.memcpy"(%line, %dn, %c6) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %q6 = llvm.getelementptr %line[6] : (!llvm.ptr) -> !llvm.ptr, i8
      %l1 = func.call @utoa(%q6, %sum#0) : (!llvm.ptr, i64) -> i64
      %o1 = arith.addi %c6, %l1 : i64
      %q1 = llvm.getelementptr %line[%o1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %sp, %q1 : i8, !llvm.ptr
      %o2 = arith.addi %o1, %c1 : i64
      %q2 = llvm.getelementptr %line[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %l2 = func.call @utoa(%q2, %ns) : (!llvm.ptr, i64) -> i64
      %o3 = arith.addi %o2, %l2 : i64
      %q3 = llvm.getelementptr %line[%o3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %nl, %q3 : i8, !llvm.ptr
      %dlen = arith.addi %o3, %c1 : i64
      %wd = llvm.call @tcp_send(%ctrl, %line, %dlen, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      // Console: "tcp: streams <n> bytes <total> ms <ms> MiB/s <rate>".
      %ms0 = llvm.mlir.addressof @m_streams : !llvm.ptr
      llvm.call @puts(%ms0) : (!llvm.ptr) -> ()
      llvm.call @putu64(%n) : (i64) -> ()
      %mby = llvm.mlir.addressof @m_bytes : !llvm.ptr
      llvm.call @puts(%mby) : (!llvm.ptr) -> ()
      llvm.call @putu64(%sum#0) : (i64) -> ()
      %mms = llvm.mlir.addressof @m_ms : !llvm.ptr
      llvm.call @puts(%mms) : (!llvm.ptr) -> ()
      %msd = arith.constant 1000000 : i64
      %ms = arith.divui %ns, %msd : i64
      llvm.call @putu64(%ms) : (i64) -> ()
      %mr = llvm.mlir.addressof @m_rate : !llvm.ptr
      llvm.call @puts(%mr) : (!llvm.ptr) -> ()
      %ms1 = arith.maxui %ms, %c1 : i64
      %kb = arith.constant 1000 : i64
      %mib0 = arith.shrui %sum#0, %c20 : i64
      %mib1 = arith.muli %mib0, %kb : i64
      %rate = arith.divui %mib1, %ms1 : i64
      llvm.call @putu64(%rate) : (i64) -> ()
      llvm.call @putc(%nl) : (i8) -> ()
      llvm.call @free(%tasks) : (!llvm.ptr) -> ()
      llvm.call @free(%recs) : (!llvm.ptr) -> ()
      %c41 = arith.constant 41 : i64
      %e1 = func.call @expect(%c0, %c41, %jerr, %c0) : (i64, i64, i64, i64) -> i64
      %all = arith.muli %per, %n : i64
      %c42 = arith.constant 42 : i64
      %e2 = func.call @expect(%e1, %c42, %sum#0, %all) : (i64, i64, i64, i64) -> i64
      %c43 = arith.constant 43 : i64
      %e3 = func.call @expect(%e2, %c43, %sum#1, %c0) : (i64, i64, i64, i64) -> i64
      %c44 = arith.constant 44 : i64
      %e4 = func.call @expect(%e3, %c44, %wd, %dlen) : (i64, i64, i64, i64) -> i64
      scf.yield %e4 : i64
    } else {
      scf.yield %e0 : i64
    }
    llvm.call @free(%line) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // http_get of `path` from the host's test server (port "web"):
  // 100000 bytes of (i * 7) & 255.  0 or the failing step.
  func.func private @get_one(%host: !llvm.ptr, %path: !llvm.ptr, %step: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c255 = arith.constant 255 : i64
    %kw = llvm.mlir.addressof @k_web : !llvm.ptr
    %c3k = arith.constant 3 : i64
    %port = llvm.call @t_port(%kw, %c3k) : (!llvm.ptr, i64) -> i64
    %cap = arith.constant 131072 : i64
    %want = arith.constant 100000 : i64
    %to = arith.constant 10000000000 : i64
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    // The gateway's dotted quad: connection target and Host header.
    %c64h = arith.constant 64 : i64
    %hn = llvm.alloca %c64h x i8 : (i64) -> !llvm.ptr
    %hl = llvm.call @ipa_format(%host, %hn, %c64h) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %nocfg = llvm.mlir.zero : !llvm.ptr
    %n = llvm.call @http_get(%hn, %port, %path, %buf, %cap, %to, %nocfg, %nocfg) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %m = llvm.mlir.addressof @m_get : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @puts(%path) : (!llvm.ptr) -> ()
    %sp = arith.constant 32 : i8
    llvm.call @putc(%sp) : (i8) -> ()
    %neg = arith.cmpi slt, %n, %c0 : i64
    scf.if %neg {
      %minus = arith.constant 45 : i8
      llvm.call @putc(%minus) : (i8) -> ()
    }
    %mag0 = arith.subi %c0, %n : i64
    %mag = arith.select %neg, %mag0, %n : i64
    llvm.call @putu64(%mag) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    %e1 = func.call @expect(%c0, %step, %n, %want) : (i64, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %e1, %c0 : i64
    %bad = scf.if %ok -> (i64) {
      %x = scf.for %i = %c0 to %want step %c1 iter_args(%b = %c0) -> (i64) : i64 {
        %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v8 = llvm.load %p : !llvm.ptr -> i8
        %v = arith.extui %v8 : i8 to i64
        %w0 = arith.muli %i, %c7 : i64
        %w = arith.andi %w0, %c255 : i64
        %ne = arith.cmpi ne, %v, %w : i64
        %ni = arith.extui %ne : i1 to i64
        %b1 = arith.addi %b, %ni : i64
        scf.yield %b1 : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %s1 = arith.addi %step, %c1 : i64
    %e2 = func.call @expect(%e1, %s1, %bad, %c0) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %e2 : i64
  }

  // HTTPS: waits up to 30 s for the persistent TLS identity (store,
  // clock and address are there once DHCP is done), then runs the shell's
  // `net cert`, which prints its fingerprint and PEM on the console for the
  // host's curl --cacert.  0 | the identity error | the command status.
  func.func private @identity_show() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %c300 = arith.constant 300 : i64
    %eagain = arith.constant -11 : i64
    %tick = arith.constant 100000000 : i64
    %h = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %r:2 = scf.while (%i = %c0, %st = %eagain) : (i64, i64) -> (i64, i64) {
      %again = arith.cmpi eq, %st, %eagain : i64
      %left = arith.cmpi slt, %i, %c300 : i64
      %more = arith.andi %again, %left : i1
      scf.condition(%more) %i, %st : i64, i64
    } do {
    ^bb0(%i0: i64, %s0: i64):
      %f = llvm.call @tls_identity_fingerprint(%h) : (!llvm.ptr) -> i64
      %wait = arith.cmpi eq, %f, %eagain : i64
      scf.if %wait {
        %sl = llvm.call @sleep_ns(%tick) : (i64) -> i1
      }
      %i1 = arith.addi %i0, %c1 : i64
      scf.yield %i1, %f : i64, i64
    }
    %ok = arith.cmpi eq, %r#1, %c0 : i64
    %res = scf.if %ok -> (i64) {
      %line = llvm.mlir.addressof @s_netcert : !llvm.ptr
      %st = func.call @t_sh_run(%line) : (!llvm.ptr) -> i64
      // The host reads the PEM from the log once we report: write the
      // console rings out first (the UART task drains them asynchronously).
      llvm.call @serial_flush() : () -> ()
      scf.yield %st : i64
    } else {
      scf.yield %r#1 : i64
    }
    return %res : i64
  }

  // http_get over HTTPS from our own address to our own server (port
  // 443), the persistent identity's ECDSA and ML-DSA-65 certificates as
  // the only trust anchors and our address as the reference identity (its
  // iPAddress entry): the body length or an error; -EINVAL when the server
  // presented another certificate than the ML-DSA one (the client lists
  // mldsa65 first, net/tls/hs_client.mlir).
  func.func private @https_self() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %c443 = arith.constant 443 : i64
    %cap = arith.constant 65536 : i64
    %to = arith.constant 10000000000 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %cp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %lp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %kp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %mcp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %mlp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %g = llvm.call @tls_identity_get(%cp, %lp, %kp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %gm = llvm.call @tls_identity_get_mldsa(%mcp, %mlp, %kp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %gbad0 = arith.cmpi ne, %g, %c0 : i64
    %gerr = arith.select %gbad0, %g, %gm : i64
    %gbad = arith.cmpi ne, %gerr, %c0 : i64
    cf.cond_br %gbad, ^ret(%gerr : i64), ^anchor
  ^anchor:
    %cert = llvm.load %cp : !llvm.ptr -> !llvm.ptr
    %len = llvm.load %lp : !llvm.ptr -> i64
    %mcert = llvm.load %mcp : !llvm.ptr -> !llvm.ptr
    %mlen = llvm.load %mlp : !llvm.ptr -> i64
    %entries = llvm.alloca %c14 x i64 : (i64) -> !llvm.ptr
    %entry1 = llvm.getelementptr %entries[7] : (!llvm.ptr) -> !llvm.ptr, i64
    %ae0 = llvm.call @x509_anchor_from_der(%entries, %cert, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ae1 = llvm.call @x509_anchor_from_der(%entry1, %mcert, %mlen) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %aebad0 = arith.cmpi ne, %ae0, %c0 : i64
    %ae = arith.select %aebad0, %ae0, %ae1 : i64
    %aebad = arith.cmpi ne, %ae, %c0 : i64
    cf.cond_br %aebad, ^ret(%ae : i64), ^cfg
  ^cfg:
    %cfg = llvm.call @tls_config_new(%c0) : (i64) -> !llvm.ptr
    %cn = llvm.icmp "eq" %cfg, %z : !llvm.ptr
    cf.cond_br %cn, ^ret(%enomem : i64), ^get
  ^get:
    llvm.call @tls_config_set_trust(%cfg, %entries, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %me = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %v4 = llvm.call @net_addr4() : () -> i64
    llvm.call @ipa_set4(%me, %v4) : (!llvm.ptr, i64) -> ()
    %hn = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %hl = llvm.call @ipa_format(%me, %hn, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    // Our address is also the reference identity (iPAddress SAN).
    %sn = llvm.call @tls_config_set_server_name(%cfg, %hn, %hl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %path = llvm.mlir.addressof @p_root : !llvm.ptr
    %info = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    %n = llvm.call @http_get(%hn, %c443, %path, %buf, %cap, %to, %cfg, %info) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @tls_config_free(%cfg) : (!llvm.ptr) -> ()
    %got = arith.cmpi sge, %n, %c0 : i64
    %clp = llvm.getelementptr %info[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %cl = llvm.load %clp : !llvm.ptr -> i64
    %isml = arith.cmpi eq, %cl, %mlen : i64
    %wrong0 = arith.xori %isml, %got : i1
    %wrong = arith.andi %wrong0, %got : i1
    %res = arith.select %wrong, %einval, %n : i64
    cf.br ^ret(%res : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Starts the web service, tells the host, waits for its verdict.
  // With `client`, also fetches /len, /chunked and /close from the host's
  // HTTP server with http_get.
  func.func private @web(%ctrl: !llvm.ptr, %http: i64, %https: i64, %client: i1, %host: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c6 = arith.constant 6 : i64
    %c30 = arith.constant 30 : i64
    %c31 = arith.constant 31 : i64
    %c32 = arith.constant 32 : i64
    %c33 = arith.constant 33 : i64
    %c64 = arith.constant 64 : i64
    %to = arith.constant 150000000000 : i64
    %st0 = llvm.call @httpd_start(%http, %https) : (i64, i64) -> i64
    %rt = func.call @http_test_routes() : () -> i64
    %rtbad = arith.cmpi ne, %rt, %c0 : i64
    %st = arith.select %rtbad, %rt, %st0 : i64
    %e1a = func.call @expect(%c0, %c30, %st, %c0) : (i64, i64, i64, i64) -> i64
    %tls = arith.cmpi ne, %https, %c0 : i64
    %e1 = scf.if %tls -> (i64) {
      %c34 = arith.constant 34 : i64
      %id = func.call @identity_show() : () -> i64
      %x = func.call @expect(%e1a, %c34, %id, %c0) : (i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %e1a : i64
    }
    %rd = llvm.mlir.addressof @s_ready : !llvm.ptr
    %w = llvm.call @tcp_send(%ctrl, %rd, %c6, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %e2 = func.call @expect(%e1, %c31, %w, %c6) : (i64, i64, i64, i64) -> i64
    %line = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
    %n = func.call @read_line(%ctrl, %line, %c64, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %okz = llvm.mlir.addressof @s_doneok : !llvm.ptr
    %ok = func.call @streq(%line, %n, %okz) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %oki = arith.extui %ok : i1 to i64
    %c1 = arith.constant 1 : i64
    %e3a = func.call @expect(%e2, %c32, %oki, %c1) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%line) : (!llvm.ptr) -> ()
    // Our own server through the client API: an in-process call of the
    // route handlers (net/httpd.mlir http_get -> http_call), no TCP
    // connection opened.
    %e3 = scf.if %tls -> (i64) {
      scf.yield %e3a : i64
    } else {
      %c5s = arith.constant 5 : i64
      %ao0 = llvm.call @tcp_stat(%c5s) : (i64) -> i64
      %cap = arith.constant 65536 : i64
      %lb = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
      %lh = llvm.mlir.addressof @s_localhost : !llvm.ptr
      %lp = llvm.mlir.addressof @s_slash : !llvm.ptr
      %nul = llvm.mlir.zero : !llvm.ptr
      %ln = llvm.call @http_get(%lh, %http, %lp, %lb, %cap, %to, %nul, %nul) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %ao1 = llvm.call @tcp_stat(%c5s) : (i64) -> i64
      llvm.call @free(%lb) : (!llvm.ptr) -> ()
      %lpos = arith.cmpi sgt, %ln, %c0 : i64
      %noconn = arith.cmpi eq, %ao0, %ao1 : i64
      %lok = arith.andi %lpos, %noconn : i1
      %loki = arith.extui %lok : i1 to i64
      %c36 = arith.constant 36 : i64
      %ml = llvm.mlir.addressof @m_local : !llvm.ptr
      llvm.call @puts(%ml) : (!llvm.ptr) -> ()
      llvm.call @putu64(%loki) : (i64) -> ()
      %nll = arith.constant 10 : i8
      llvm.call @putc(%nll) : (i8) -> ()
      %x = func.call @expect(%e3a, %c36, %loki, %c1) : (i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    %h0 = llvm.call @httpd_stat(%c0) : (i64) -> i64
    %h1 = llvm.call @httpd_stat(%c1) : (i64) -> i64
    %reqs = arith.addi %h0, %h1 : i64
    %m = llvm.mlir.addressof @m_web : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%reqs) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    %some = arith.cmpi sgt, %reqs, %c0 : i64
    %somei = arith.extui %some : i1 to i64
    %e4a = func.call @expect(%e3, %c33, %somei, %c1) : (i64, i64, i64, i64) -> i64
    %e4 = scf.if %tls -> (i64) {
      %c35 = arith.constant 35 : i64
      %sn = func.call @https_self() : () -> i64
      %ms = llvm.mlir.addressof @m_self : !llvm.ptr
      llvm.call @puts(%ms) : (!llvm.ptr) -> ()
      %neg = arith.cmpi slt, %sn, %c0 : i64
      scf.if %neg {
        %minus = arith.constant 45 : i8
        llvm.call @putc(%minus) : (i8) -> ()
      }
      %mag0 = arith.subi %c0, %sn : i64
      %mag = arith.select %neg, %mag0, %sn : i64
      llvm.call @putu64(%mag) : (i64) -> ()
      %nl2 = arith.constant 10 : i8
      llvm.call @putc(%nl2) : (i8) -> ()
      %pos = arith.cmpi sgt, %sn, %c0 : i64
      %posi = arith.extui %pos : i1 to i64
      %x = func.call @expect(%e4a, %c35, %posi, %c1) : (i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %e4a : i64
    }
    %e7 = scf.if %client -> (i64) {
      %c40 = arith.constant 40 : i64
      %c42 = arith.constant 42 : i64
      %c44 = arith.constant 44 : i64
      %pl = llvm.mlir.addressof @p_len : !llvm.ptr
      %pc = llvm.mlir.addressof @p_chunked : !llvm.ptr
      %px = llvm.mlir.addressof @p_close : !llvm.ptr
      %g1 = func.call @get_one(%host, %pl, %c40) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %g2 = func.call @get_one(%host, %pc, %c42) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %g3 = func.call @get_one(%host, %px, %c44) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %z4 = arith.cmpi ne, %e4, %c0 : i64
      %z1 = arith.cmpi ne, %g1, %c0 : i64
      %z2 = arith.cmpi ne, %g2, %c0 : i64
      %a3 = arith.select %z2, %g2, %g3 : i64
      %a2 = arith.select %z1, %g1, %a3 : i64
      %a1 = arith.select %z4, %e4, %a2 : i64
      scf.yield %a1 : i64
    } else {
      scf.yield %e4 : i64
    }
    return %e7 : i64
  }

  // Polls tcp_urgent_mark until the reader is at the mark (10 s): 0 or
  // the last value seen.
  func.func private @wait_mark0(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %limit = arith.constant 10000 : i64
    %ms = arith.constant 1000000 : i64
    %r:2 = scf.while (%i = %c0, %m = %c1) : (i64, i64) -> (i64, i64) {
      %v = llvm.call @tcp_urgent_mark(%s) : (!llvm.ptr) -> i64
      %at = arith.cmpi eq, %v, %c0 : i64
      %late = arith.cmpi sge, %i, %limit : i64
      %stop = arith.ori %at, %late : i1
      %true = arith.constant true
      %more = arith.xori %stop, %true : i1
      scf.condition(%more) %i, %v : i64, i64
    } do {
    ^bb0(%i: i64, %m: i64):
      %z = llvm.call @sleep_ns(%ms) : (i64) -> i1
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1, %m : i64, i64
    }
    return %r#1 : i64
  }

  // tcp_recv_oob, retried while the urgent byte has not arrived (10 s).
  func.func private @wait_oob(%s: !llvm.ptr, %b: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %eagain = arith.constant -11 : i64
    %limit = arith.constant 10000 : i64
    %ms = arith.constant 1000000 : i64
    %r:2 = scf.while (%i = %c0, %m = %eagain) : (i64, i64) -> (i64, i64) {
      %v = llvm.call @tcp_recv_oob(%s, %b) : (!llvm.ptr, !llvm.ptr) -> i64
      %ready = arith.cmpi ne, %v, %eagain : i64
      %late = arith.cmpi sge, %i, %limit : i64
      %stop = arith.ori %ready, %late : i1
      %true = arith.constant true
      %more = arith.xori %stop, %true : i1
      scf.condition(%more) %i, %v : i64, i64
    } do {
    ^bb0(%i: i64, %m: i64):
      %z = llvm.call @sleep_ns(%ms) : (i64) -> i1
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1, %m : i64, i64
    }
    return %r#1 : i64
  }

  // Receives exactly n bytes and compares them with want.
  func.func private @recv_eq(%acc: i64, %step: i64, %s: !llvm.ptr, %buf: !llvm.ptr, %want: !llvm.ptr, %n: i64, %to: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %got = func.call @recv_all(%s, %buf, %n, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %r1 = func.call @expect(%acc, %step, %got, %n) : (i64, i64, i64, i64) -> i64
    %cmp = llvm.call @memcmp(%buf, %want, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %cmp64 = arith.extsi %cmp : i32 to i64
    %s1 = arith.addi %step, %c1 : i64
    %r2 = func.call @expect(%r1, %s1, %cmp64, %c0) : (i64, i64, i64, i64) -> i64
    return %r2 : i64
  }

  // Urgent data both ways with the host's BSD sockets (mode oob; see
  // tools/tcp_peer.py): "abc", out-of-band 'X', "def" in; urgent "PQR"
  // and "ST\n" out; after "INLINE" from the host, OOBINLINE and urgent
  // "UVW" and "XY\n" out, then "ghi", in-line 'Y', "jkl" in; the verdict
  // goes back as "OOB ok" or "OOB fail".
  func.func private @oob_mode(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %chX = arith.constant 88 : i64
    %einval = arith.constant -22 : i64
    %to = arith.constant 30000000000 : i64
    %buf = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
    %abc = llvm.mlir.addressof @s_abc : !llvm.ptr
    %def = llvm.mlir.addressof @s_def : !llvm.ptr
    %ghi = llvm.mlir.addressof @s_ghi : !llvm.ptr
    %yjkl = llvm.mlir.addressof @s_yjkl : !llvm.ptr
    %pqr = llvm.mlir.addressof @s_pqr : !llvm.ptr
    %st = llvm.mlir.addressof @s_st : !llvm.ptr
    %uvw = llvm.mlir.addressof @s_uvw : !llvm.ptr
    %xy = llvm.mlir.addressof @s_xy : !llvm.ptr
    // Host -> guest, out of band.
    %st50 = arith.constant 50 : i64
    %e1 = func.call @recv_eq(%c0, %st50, %s, %buf, %abc, %c3, %to) : (i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %m1 = func.call @wait_mark0(%s) : (!llvm.ptr) -> i64
    %st52 = arith.constant 52 : i64
    %e2 = func.call @expect(%e1, %st52, %m1, %c0) : (i64, i64, i64, i64) -> i64
    %o1 = func.call @wait_oob(%s, %buf) : (!llvm.ptr, !llvm.ptr) -> i64
    %st53 = arith.constant 53 : i64
    %e3 = func.call @expect(%e2, %st53, %o1, %c1) : (i64, i64, i64, i64) -> i64
    %b8 = llvm.load %buf : !llvm.ptr -> i8
    %bx = arith.extui %b8 : i8 to i64
    %st54 = arith.constant 54 : i64
    %e4 = func.call @expect(%e3, %st54, %bx, %chX) : (i64, i64, i64, i64) -> i64
    %st55 = arith.constant 55 : i64
    %e5 = func.call @recv_eq(%e4, %st55, %s, %buf, %def, %c3, %to) : (i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    // Guest -> host, out of band.
    %w1 = llvm.call @tcp_send_urgent(%s, %pqr, %c3, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %st57 = arith.constant 57 : i64
    %e6 = func.call @expect(%e5, %st57, %w1, %c3) : (i64, i64, i64, i64) -> i64
    %w2 = llvm.call @tcp_send(%s, %st, %c3, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %st58 = arith.constant 58 : i64
    %e7 = func.call @expect(%e6, %st58, %w2, %c3) : (i64, i64, i64, i64) -> i64
    %line = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
    %n = func.call @read_line(%s, %line, %c64, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %il = llvm.mlir.addressof @s_inline : !llvm.ptr
    %isil = func.call @streq(%line, %n, %il) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %st59 = arith.constant 59 : i64
    %isili = arith.extui %isil : i1 to i64
    %e8 = func.call @expect(%e7, %st59, %isili, %c1) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%line) : (!llvm.ptr) -> ()
    // In line both ways.
    %so = llvm.call @tcp_setopt(%s, %c4, %c1) : (!llvm.ptr, i64, i64) -> i64
    %st60 = arith.constant 60 : i64
    %e9 = func.call @expect(%e8, %st60, %so, %c0) : (i64, i64, i64, i64) -> i64
    %w3 = llvm.call @tcp_send_urgent(%s, %uvw, %c3, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %st61 = arith.constant 61 : i64
    %e10 = func.call @expect(%e9, %st61, %w3, %c3) : (i64, i64, i64, i64) -> i64
    %w4 = llvm.call @tcp_send(%s, %xy, %c3, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %st62 = arith.constant 62 : i64
    %e11 = func.call @expect(%e10, %st62, %w4, %c3) : (i64, i64, i64, i64) -> i64
    %st63 = arith.constant 63 : i64
    %e12 = func.call @recv_eq(%e11, %st63, %s, %buf, %ghi, %c3, %to) : (i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %m2 = func.call @wait_mark0(%s) : (!llvm.ptr) -> i64
    %st65 = arith.constant 65 : i64
    %e13 = func.call @expect(%e12, %st65, %m2, %c0) : (i64, i64, i64, i64) -> i64
    %o2 = llvm.call @tcp_recv_oob(%s, %buf) : (!llvm.ptr, !llvm.ptr) -> i64
    %st66 = arith.constant 66 : i64
    %e14 = func.call @expect(%e13, %st66, %o2, %einval) : (i64, i64, i64, i64) -> i64
    %st67 = arith.constant 67 : i64
    %e15 = func.call @recv_eq(%e14, %st67, %s, %buf, %yjkl, %c4, %to) : (i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %ok = arith.cmpi eq, %e15, %c0 : i64
    %vok = llvm.mlir.addressof @s_oobok : !llvm.ptr
    %vfail = llvm.mlir.addressof @s_oobfail : !llvm.ptr
    %v = arith.select %ok, %vok, %vfail : !llvm.ptr
    %vlen = arith.select %ok, %c7, %c9 : i64
    %w5 = llvm.call @tcp_send(%s, %v, %vlen, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %st69 = arith.constant 69 : i64
    %e16 = func.call @expect(%e15, %st69, %w5, %vlen) : (i64, i64, i64, i64) -> i64
    %done = arith.cmpi eq, %e16, %c0 : i64
    scf.if %done {
      %m = llvm.mlir.addressof @m_oob : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %e16 : i64
  }

  // Appends key (klen bytes) and the decimal value v at p + off.
  func.func private @put_kv(%p: !llvm.ptr, %off: i64, %key: !llvm.ptr, %klen: i64, %v: i64) -> i64 {
    %d = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    "llvm.intr.memcpy"(%d, %key, %klen) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %o1 = arith.addi %off, %klen : i64
    %q = llvm.getelementptr %p[%o1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n = func.call @utoa(%q, %v) : (!llvm.ptr, i64) -> i64
    %o2 = arith.addi %o1, %n : i64
    return %o2 : i64
  }

  // Byte j of 64 KiB block k of the reorder pattern (7 i + (i >> 16)).
  func.func private @pat(%j: i64, %k: i64) -> i8 {
    %c7 = arith.constant 7 : i64
    %c255 = arith.constant 255 : i64
    %a = arith.muli %j, %c7 : i64
    %b = arith.addi %a, %k : i64
    %m = arith.andi %b, %c255 : i64
    %t = arith.trunci %m : i64 to i8
    return %t : i8
  }

  // Bulk transfer both ways behind the host's relay: REORDER_BYTES (8 MiB)
  // of the pattern out, the same back (checked), then "STATS ..." from
  // tcp_info for the host: mode reorder (the relay reorders and
  // duplicates) reports loss-recovery counters, mode ecn (the relay marks
  // CE both ways) "STATS ecn=<negotiated 0|1> ce=<CE-marked segments
  // received> cuts=<cwnd reductions for ECE> rcvbuf=<receive buffer>".
  func.func private @reorder_mode(%s: !llvm.ptr, %ecn: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c13 = arith.constant 13 : i64
    %c20 = arith.constant 20 : i64
    %c21 = arith.constant 21 : i64
    %c22 = arith.constant 22 : i64
    %c23 = arith.constant 23 : i64
    %c24 = arith.constant 24 : i64
    %c26 = arith.constant 26 : i64
    %c256 = arith.constant 256 : i64
    %chunk = arith.constant 65536 : i64
    %blocks = arith.constant 128 : i64
    %to = arith.constant 60000000000 : i64
    %buf = llvm.call @alloc(%chunk) : (i64) -> !llvm.ptr
    %e1 = scf.for %k = %c0 to %blocks step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %clean = arith.cmpi eq, %acc, %c0 : i64
      %x = scf.if %clean -> (i64) {
        scf.for %j = %c0 to %chunk step %c1 : i64 {
          %v = func.call @pat(%j, %k) : (i64, i64) -> i8
          %p = llvm.getelementptr %buf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %v, %p : i8, !llvm.ptr
        }
        %w = llvm.call @tcp_send(%s, %buf, %chunk, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %st70 = arith.constant 70 : i64
        %y = func.call @expect(%acc, %st70, %w, %chunk) : (i64, i64, i64, i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %x : i64
    }
    %e2 = scf.for %k = %c0 to %blocks step %c1 iter_args(%acc = %e1) -> (i64) : i64 {
      %clean = arith.cmpi eq, %acc, %c0 : i64
      %x = scf.if %clean -> (i64) {
        %n = func.call @recv_all(%s, %buf, %chunk, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %st71 = arith.constant 71 : i64
        %y = func.call @expect(%acc, %st71, %n, %chunk) : (i64, i64, i64, i64) -> i64
        %bad = scf.for %j = %c0 to %chunk step %c1 iter_args(%b = %c0) -> (i64) : i64 {
          %v = func.call @pat(%j, %k) : (i64, i64) -> i8
          %p = llvm.getelementptr %buf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %g = llvm.load %p : !llvm.ptr -> i8
          %ne = arith.cmpi ne, %g, %v : i8
          %ni = arith.extui %ne : i1 to i64
          %b1 = arith.addi %b, %ni : i64
          scf.yield %b1 : i64
        }
        %st72 = arith.constant 72 : i64
        %z = func.call @expect(%y, %st72, %bad, %c0) : (i64, i64, i64, i64) -> i64
        scf.yield %z : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %x : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %niw = layout.constant @TCP_INFO_WORDS
    %c8w = arith.constant 8 : i64
    %nib = arith.muli %niw, %c8w : i64
    %info = llvm.call @alloc_zeroed(%nib) : (i64) -> !llvm.ptr
    llvm.call @tcp_info(%s, %info) : (!llvm.ptr, !llvm.ptr) -> ()
    %line = llvm.call @alloc_zeroed(%c256) : (i64) -> !llvm.ptr
    %o6 = scf.if %ecn -> (i64) {
      %e8 = arith.constant 8 : i64
      %e14 = arith.constant 14 : i64
      %e26 = arith.constant 26 : i64
      %e27 = arith.constant 27 : i64
      %e28 = arith.constant 28 : i64
      %po = llvm.getelementptr %info[%e14] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %opts = llvm.load %po : !llvm.ptr -> i64
      %o8 = arith.andi %opts, %e8 : i64
      %on = arith.cmpi ne, %o8, %c0 : i64
      %onv = arith.extui %on : i1 to i64
      %pce = llvm.getelementptr %info[%e26] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %ce = llvm.load %pce : !llvm.ptr -> i64
      %pcu = llvm.getelementptr %info[%e27] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %cuts = llvm.load %pcu : !llvm.ptr -> i64
      %prb = llvm.getelementptr %info[%e28] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %rcvbuf = llvm.load %prb : !llvm.ptr -> i64
      %k1 = llvm.mlir.addressof @k_ecn : !llvm.ptr
      %k2 = llvm.mlir.addressof @k_ce : !llvm.ptr
      %k3 = llvm.mlir.addressof @k_cuts : !llvm.ptr
      %k4 = llvm.mlir.addressof @k_rcvbuf : !llvm.ptr
      %l1 = arith.constant 10 : i64
      %l2 = arith.constant 4 : i64
      %l3 = arith.constant 6 : i64
      %l4 = arith.constant 8 : i64
      %o1 = func.call @put_kv(%line, %c0, %k1, %l1, %onv) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %o2 = func.call @put_kv(%line, %o1, %k2, %l2, %ce) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %o3 = func.call @put_kv(%line, %o2, %k3, %l3, %cuts) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %o4 = func.call @put_kv(%line, %o3, %k4, %l4, %rcvbuf) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %me = llvm.mlir.addressof @m_ecn : !llvm.ptr
      llvm.call @puts(%me) : (!llvm.ptr) -> ()
      scf.yield %o4 : i64
    } else {
      %pr = llvm.getelementptr %info[%c20] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %reo = llvm.load %pr : !llvm.ptr -> i64
      %pd = llvm.getelementptr %info[%c21] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %dsrx = llvm.load %pd : !llvm.ptr -> i64
      %pt = llvm.getelementptr %info[%c22] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %dstx = llvm.load %pt : !llvm.ptr -> i64
      %pu = llvm.getelementptr %info[%c23] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %undo = llvm.load %pu : !llvm.ptr -> i64
      %pg = llvm.getelementptr %info[%c24] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %rounds = llvm.load %pg : !llvm.ptr -> i64
      %px = llvm.getelementptr %info[%c13] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %retx = llvm.load %px : !llvm.ptr -> i64
      %k1 = llvm.mlir.addressof @k_reo : !llvm.ptr
      %k2 = llvm.mlir.addressof @k_rounds : !llvm.ptr
      %k3 = llvm.mlir.addressof @k_dsrx : !llvm.ptr
      %k4 = llvm.mlir.addressof @k_dstx : !llvm.ptr
      %k5 = llvm.mlir.addressof @k_undo : !llvm.ptr
      %k6 = llvm.mlir.addressof @k_retx : !llvm.ptr
      %l1 = arith.constant 10 : i64
      %l2 = arith.constant 8 : i64
      %l3 = arith.constant 10 : i64
      %l4 = arith.constant 10 : i64
      %l5 = arith.constant 6 : i64
      %l6 = arith.constant 6 : i64
      %o1 = func.call @put_kv(%line, %c0, %k1, %l1, %reo) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %o2 = func.call @put_kv(%line, %o1, %k2, %l2, %rounds) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %o3 = func.call @put_kv(%line, %o2, %k3, %l3, %dsrx) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %o4 = func.call @put_kv(%line, %o3, %k4, %l4, %dstx) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %o5 = func.call @put_kv(%line, %o4, %k5, %l5, %undo) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %o6r = func.call @put_kv(%line, %o5, %k6, %l6, %retx) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %mr = llvm.mlir.addressof @m_reorder : !llvm.ptr
      llvm.call @puts(%mr) : (!llvm.ptr) -> ()
      scf.yield %o6r : i64
    }
    llvm.call @free(%info) : (!llvm.ptr) -> ()
    %nlp = llvm.getelementptr %line[%o6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %nl = arith.constant 10 : i8
    llvm.store %nl, %nlp : i8, !llvm.ptr
    %len = arith.addi %o6, %c1 : i64
    llvm.call @puts(%line) : (!llvm.ptr) -> ()
    %w = llvm.call @tcp_send(%s, %line, %len, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %st73 = arith.constant 73 : i64
    %e3 = func.call @expect(%e2, %st73, %w, %len) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%line) : (!llvm.ptr) -> ()
    return %e3 : i64
  }

  func.func @test_tcp_host_peer() -> i64 attributes {test.cases = "tcp-bulk,tcp-streams,tcp-bbr,http,https,ws,tcp-oob,tcp-reorder,tcp-ecn,iommu-tcp,net-tap", test.timeout_ms = 240000 : i64} {
    %false = arith.constant false
    %r = func.call @host_peer(%false) : (i1) -> i64
    return %r : i64
  }

  // The same over IPv6 (case tcp6): the host is the router whose global
  // address the relay's RA advertises; we connect from our RFC 7217
  // address.
  func.func @test_tcp6_host_peer() -> i64 attributes {test.cases = "tcp6", test.timeout_ms = 240000 : i64} {
    %true = arith.constant true
    %r = func.call @host_peer(%true) : (i1) -> i64
    return %r : i64
  }

  func.func private @host_peer(%v6: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %c80 = arith.constant 80 : i64
    %c443 = arith.constant 443 : i64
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
      %false = arith.constant false
      scf.yield %false : i1
    }
    %r = scf.if %lease -> (i64) {
      %kc = llvm.mlir.addressof @k_ctrl : !llvm.ptr
      %c4k = arith.constant 4 : i64
      %ctlport = llvm.call @t_port(%kc, %c4k) : (!llvm.ptr, i64) -> i64
      %cto = arith.constant 3000000000 : i64
      %ti = llvm.call @tcp_connect(%host, %ctlport, %cto) : (!llvm.ptr, i64, i64) -> i64
      %conn = arith.cmpi sge, %ti, %c0 : i64
      %x = scf.if %conn -> (i64) {
        %s = llvm.inttoptr %ti : i64 to !llvm.ptr
        %nd = llvm.call @tcp_setopt(%s, %c1, %c1) : (!llvm.ptr, i64, i64) -> i64
        %line = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
        %lto = arith.constant 30000000000 : i64
        %n = func.call @read_line(%s, %line, %c64, %lto) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        // "MODE " prefix, then the mode name.
        %ok1 = arith.cmpi sgt, %n, %c5 : i64
        %ok1i = arith.extui %ok1 : i1 to i64
        %e1 = func.call @expect(%c0, %c1, %ok1i, %c1) : (i64, i64, i64, i64) -> i64
        %mp = llvm.mlir.addressof @s_mode : !llvm.ptr
        %pre = llvm.call @memcmp(%line, %mp, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %pre64 = arith.extsi %pre : i32 to i64
        %e2 = func.call @expect(%e1, %c2, %pre64, %c0) : (i64, i64, i64, i64) -> i64
        %name = llvm.getelementptr %line[%c5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %nlen = arith.subi %n, %c5 : i64
        %e3 = func.call @echo_phase(%s) : (!llvm.ptr) -> i64
        %hdr_ok = arith.cmpi eq, %e2, %c0 : i64
        %e4 = arith.select %hdr_ok, %e3, %e2 : i64
        %echo_ok = arith.cmpi eq, %e4, %c0 : i64
        scf.if %echo_ok {
          %m = llvm.mlir.addressof @m_echo : !llvm.ptr
          llvm.call @puts(%m) : (!llvm.ptr) -> ()
          %mib = arith.constant 1048576 : i64
          llvm.call @putu64(%mib) : (i64) -> ()
          %nl = arith.constant 10 : i8
          llvm.call @putc(%nl) : (i8) -> ()
        }
        %zb = llvm.mlir.addressof @s_bulk : !llvm.ptr
        %zh = llvm.mlir.addressof @s_http : !llvm.ptr
        %zs = llvm.mlir.addressof @s_https : !llvm.ptr
        %zw = llvm.mlir.addressof @s_ws : !llvm.ptr
        %isb = func.call @streq(%name, %nlen, %zb) : (!llvm.ptr, i64, !llvm.ptr) -> i1
        %zm = llvm.mlir.addressof @s_streams_mode : !llvm.ptr
        %ism = func.call @streq(%name, %nlen, %zm) : (!llvm.ptr, i64, !llvm.ptr) -> i1
        %ish = func.call @streq(%name, %nlen, %zh) : (!llvm.ptr, i64, !llvm.ptr) -> i1
        %iss = func.call @streq(%name, %nlen, %zs) : (!llvm.ptr, i64, !llvm.ptr) -> i1
        %isw = func.call @streq(%name, %nlen, %zw) : (!llvm.ptr, i64, !llvm.ptr) -> i1
        %zo = llvm.mlir.addressof @s_oob : !llvm.ptr
        %zr = llvm.mlir.addressof @s_reorder : !llvm.ptr
        %iso = func.call @streq(%name, %nlen, %zo) : (!llvm.ptr, i64, !llvm.ptr) -> i1
        %isr = func.call @streq(%name, %nlen, %zr) : (!llvm.ptr, i64, !llvm.ptr) -> i1
        %plain = arith.ori %ish, %isw : i1
        %e5 = scf.if %echo_ok -> (i64) {
          %b = scf.if %isb -> (i64) {
            %v = func.call @bulk(%s, %host) : (!llvm.ptr, !llvm.ptr) -> i64
            scf.yield %v : i64
          } else {
            %bm = scf.if %ism -> (i64) {
              %v = func.call @streams(%s, %host) : (!llvm.ptr, !llvm.ptr) -> i64
              scf.yield %v : i64
            } else {
              %v = scf.if %plain -> (i64) {
                %y = func.call @web(%s, %c80, %c0, %ish, %host) : (!llvm.ptr, i64, i64, i1, !llvm.ptr) -> i64
                scf.yield %y : i64
              } else {
                %y = scf.if %iss -> (i64) {
                  %false = arith.constant false
                  %z = func.call @web(%s, %c0, %c443, %false, %host) : (!llvm.ptr, i64, i64, i1, !llvm.ptr) -> i64
                  scf.yield %z : i64
                } else {
                  %z = scf.if %iso -> (i64) {
                    %o = func.call @oob_mode(%s) : (!llvm.ptr) -> i64
                    scf.yield %o : i64
                  } else {
                    %ze = llvm.mlir.addressof @s_ecn : !llvm.ptr
                    %ise = func.call @streq(%name, %nlen, %ze) : (!llvm.ptr, i64, !llvm.ptr) -> i1
                    %bulk2 = arith.ori %isr, %ise : i1
                    %o = scf.if %bulk2 -> (i64) {
                      %q = func.call @reorder_mode(%s, %ise) : (!llvm.ptr, i1) -> i64
                      scf.yield %q : i64
                    } else {
                      scf.yield %c0 : i64
                    }
                    scf.yield %o : i64
                  }
                  scf.yield %z : i64
                }
                scf.yield %y : i64
              }
              scf.yield %v : i64
            }
            scf.yield %bm : i64
          }
          scf.yield %b : i64
        } else {
          scf.yield %e4 : i64
        }
        llvm.call @tcp_close(%s) : (!llvm.ptr) -> ()
        llvm.call @free(%line) : (!llvm.ptr) -> ()
        scf.yield %e5 : i64
      } else {
        %m = llvm.mlir.addressof @m_nopeer : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %neg = arith.subi %c0, %ti : i64
        llvm.call @putu64(%neg) : (i64) -> ()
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
