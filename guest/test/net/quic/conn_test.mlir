// QUIC client and server in one guest over UDP to our own address
// (net/quic/endpoint.mlir; ip4 loops datagrams to our own address back
// through the stack).  Needs a network device with a DHCP lease (every
// user-network verify case); without one the tests are skipped.
//
// Both endpoints are polled from the test task (quic_ep_poll), so the
// application callbacks below run here too.  The server echoes every byte
// of a client bidirectional stream back on the same stream and finishes it
// after the client's FIN; the client sends 1 MiB (byte i = (7 i + 13 (i >>
// 9)) mod 256), SHA-256 is taken of what the client sent, what the server
// received and what the client got back.  The ALPN is "r0test", the server
// uses the loopback test certificate (test/net/tls_fixture.mlir), the
// client does not verify it.
//
// test_quic_echo        plain transfer; when 256 KiB have come back the
//                       client initiates a 1-RTT key update (RFC 9001 §6):
//                       both sides must have changed read phase; the
//                       client closes with application code 0, which the
//                       server must report (CONNECTION_CLOSE 0x1d)
// test_quic_echo_loss   the server endpoint drops every 13th and the
//                       client endpoint every 11th outgoing datagram
//                       (handshake included): the transfer completes
//                       through loss detection / PTO; the client counts
//                       lost packets and congestion events, and its window
//                       must shrink below the largest window before the
//                       first loss and later grow again
// test_quic_echo_flow   the server advertises 16 KiB stream / 64 KiB
//                       connection windows and does not read until the
//                       client has sent STREAM_DATA_BLOCKED or DATA_BLOCKED;
//                       after it reads the transfer completes; the server
//                       then closes with application code 0x1234 and
//                       reason "done", which the client must report
// test_quic_echo_cc     the plain transfer with per-endpoint congestion
//                       controllers (quic_ep_set_cc): the client's
//                       connection reports BBR and the server's LEDBAT++
//                       (quic_conn_stat 37; both would be the system
//                       default without the setter), else 30
// Each prints one summary line and returns 0 or the first failing check.
//
// Transport scenarios (@scenario; 1 MiB echo, statistics printed as
// "quic: scenario N ..."), first failing check 20+ returned:
// test_quic_migrate     the client migrates (quic_conn_migrate) after 256
//                       KiB: a validated path switch at the client, the
//                       server saw the peer move
// test_quic_retry_ecn   the server sends Retry to every connection: a
//                       Retry sent, its token validated, the client used
//                       it; ECN validated (capable) on the loopback path
//                       and ECT(0) counted at the server
// test_quic_preferred_address  the server offers preferred_address (port
//                       24433): the client probes and moves there
// test_quic_relay_ecn   (verify case quic-ecn only, test.cases)
//                       through tools/quic_relay.py's reflector 10.0.3.2
//                       marking CE: CE counted at the server, a CE
//                       congestion response at the client, ECN capable
// test_quic_relay_migrate  (quic-migrate only, test.cases) the
//                       relay rebinds the client's port and the client
//                       migrates after 512 KiB: two peer moves at the
//                       server, a path switch at the client
// test_quic_zrtt        a first connection leaves a session ticket and a
//                       NEW_TOKEN token; the second sends 0-RTT data the
//                       server accepts (early stream, accepted count, token
//                       validated).  The server endpoint is polled between
//                       quic_ep_connect and the queuing of that data: the
//                       data still shares the ClientHello's first flight
// test_quic_zrtt_reject the server stops accepting early data: the client
//                       learns the rejection and the data arrives over 1-RTT
//                       (polled the same way)
// test_quic_stateless_reset  the server aborts its connection after 256
//                       KiB; the client's next packets get stateless
//                       resets and it drains with -ECONNRESET
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @net_pairs() -> i64
  llvm.func @dhcp_wait(i64) -> i64
  llvm.func @net_addr4() -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  func.func private @sha256_init(!llvm.ptr)
  func.func private @sha256_update(!llvm.ptr, !llvm.ptr, i64)
  func.func private @sha256_final(!llvm.ptr, !llvm.ptr)
  func.func private @tls_config_new(i64) -> !llvm.ptr
  func.func private @tls_config_free(!llvm.ptr)
  func.func private @tls_config_set_cert(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @tls_config_set_alpn(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_config_set_verify(!llvm.ptr, i64)
  func.func private @t_tls_cert(!llvm.ptr) -> i64
  func.func private @t_tls_seed() -> !llvm.ptr
  func.func private @quic_ep_new(i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @quic_ep_stop(!llvm.ptr)
  func.func private @quic_ep_poll(!llvm.ptr, i64)
  func.func private @quic_ep_connect(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  func.func private @quic_ep_set_cc(!llvm.ptr, i64) -> i64
  func.func private @quic_ep_port(!llvm.ptr) -> i64
  func.func private @quic_ep_set_drop(!llvm.ptr, i64)
  func.func private @quic_ep_set_limits(!llvm.ptr, i64, i64, i64, i64) -> i64
  func.func private @quic_ep_stat(!llvm.ptr, i64) -> i64
  func.func private @quic_stream_open(!llvm.ptr, i64) -> i64
  func.func private @quic_stream_send(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  func.func private @quic_stream_recv(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @quic_conn_close(!llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @quic_conn_stat(!llvm.ptr, i64) -> i64
  func.func private @quic_conn_key_update(!llvm.ptr) -> i64
  func.func private @quic_conn_alpn(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @quic_conn_migrate(!llvm.ptr) -> i64
  func.func private @quic_conn_abort(!llvm.ptr)
  func.func private @quic_conn_early(!llvm.ptr) -> i64
  func.func private @quic_conn_session(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @quic_stream_early(!llvm.ptr, i64) -> i1
  func.func private @quic_ep_set_retry(!llvm.ptr, i64) -> i64
  func.func private @quic_ep_set_preferred(!llvm.ptr, i64) -> i64
  func.func private @quic_ep_set_early_data(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @tls_config_set_session(!llvm.ptr, !llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.mlir.global internal constant @ectx("r0test early context v1")
  llvm.mlir.global internal constant @m_scen("quic: scenario \00")
  llvm.mlir.global internal constant @m_cs(" client stats \00")
  llvm.mlir.global internal constant @m_ss(" server stats \00")
  llvm.mlir.global internal constant @m_es(" endpoint stats \00")
  llvm.mlir.global internal constant @m_sp(" \00")

  llvm.mlir.global internal constant @alpn("\06r0test")
  llvm.mlir.global internal constant @bye("bye")
  llvm.mlir.global internal constant @done("done")
  llvm.mlir.global internal constant @m_skip("quic: no network device or lease\00")
  llvm.mlir.global internal constant @m_head("quic: echo \00")
  llvm.mlir.global internal constant @m_bytes(" bytes \00")
  llvm.mlir.global internal constant @m_ms(" ms \00")
  llvm.mlir.global internal constant @m_sent(" pkts \00")
  llvm.mlir.global internal constant @m_lost(" lost \00")
  llvm.mlir.global internal constant @m_pto(" pto \00")
  llvm.mlir.global internal constant @m_cong(" congestion \00")
  llvm.mlir.global internal constant @m_cwnd(" cwnd max/min/end \00")
  llvm.mlir.global internal constant @m_slash("/\00")
  llvm.mlir.global internal constant @m_ku(" keyupdates \00")
  llvm.mlir.global internal constant @m_blk(" blocked \00")
  llvm.mlir.global internal constant @m_drop(" dropped \00")
  llvm.mlir.global internal constant @m_close(" close \00")
  llvm.mlir.global internal constant @m_fail(" FAIL \00")
  llvm.mlir.global internal @srv_app(dense<0> : tensor<5xi64>) {alignment = 8 : i64} : !llvm.array<5 x i64>
  llvm.mlir.global internal @cli_app(dense<0> : tensor<5xi64>) {alignment = 8 : i64} : !llvm.array<5 x i64>

  func.func private @kv(%m: !llvm.ptr, %v: i64) {
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%v) : (i64) -> ()
    return
  }

  // Test data: byte i = (7 i + 13 (i >> 9)) mod 256, for [off, off + n).
  func.func private @gen(%p: !llvm.ptr, %off: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c13 = arith.constant 13 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %v = arith.addi %i, %off : i64
      %a = arith.muli %v, %c7 : i64
      %h = arith.shrui %v, %c9 : i64
      %b = arith.muli %h, %c13 : i64
      %x = arith.addi %a, %b : i64
      %y = arith.trunci %x : i64 to i8
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %y, %q : i8, !llvm.ptr
    }
    return
  }

  //===-- server application -----------------------------------------------===//
  // Server context: @qt_echo_srv (guest/layout/quic_test.mlir).  A closed
  // connection is freed by its endpoint right after on_closed, which
  // keeps its statistics in the context.

  // One echo step; true while it made progress.
  func.func private @s_step(%x: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cap = arith.constant 65536 : i64
    %f = arith.constant false
    %paused = layout.load %x, @qt_echo_srv::@paused : !llvm.ptr -> i64
    %p = arith.cmpi ne, %paused, %c0 : i64
    cf.cond_br %p, ^stop, ^go
  ^stop:
    return %f : i1
  ^go:
    %c = layout.load %x, @qt_echo_srv::@conn : !llvm.ptr -> !llvm.ptr
    %sid = layout.load %x, @qt_echo_srv::@sid : !llvm.ptr -> i64
    %buf = layout.load %x, @qt_echo_srv::@buf : !llvm.ptr -> !llvm.ptr
    %pend = layout.load %x, @qt_echo_srv::@pending : !llvm.ptr -> i64
    %hasp = arith.cmpi sgt, %pend, %c0 : i64
    cf.cond_br %hasp, ^flush, ^read
  ^flush:
    %off = layout.load %x, @qt_echo_srv::@pend_off : !llvm.ptr -> i64
    %src = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n = func.call @quic_stream_send(%c, %sid, %src, %pend, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %bad = arith.cmpi slt, %n, %c0 : i64
    cf.cond_br %bad, ^stop, ^moved
  ^moved:
    %noff = arith.addi %off, %n : i64
    %npend = arith.subi %pend, %n : i64
    layout.store %noff, %x, @qt_echo_srv::@pend_off : i64, !llvm.ptr
    layout.store %npend, %x, @qt_echo_srv::@pending : i64, !llvm.ptr
    %all = arith.cmpi eq, %npend, %c0 : i64
    return %all : i1
  ^read:
    %finp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r = func.call @quic_stream_recv(%c, %sid, %buf, %cap, %finp) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %fin = llvm.load %finp : !llvm.ptr -> i64
    %gotfin = arith.cmpi ne, %fin, %c0 : i64
    scf.if %gotfin {
      layout.store %c1, %x, @qt_echo_srv::@fin_seen : i64, !llvm.ptr
    }
    %some = arith.cmpi sgt, %r, %c0 : i64
    cf.cond_br %some, ^data, ^tail
  ^data:
    %sha = layout.load %x, @qt_echo_srv::@sha : !llvm.ptr -> !llvm.ptr
    func.call @sha256_update(%sha, %buf, %r) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %rx = layout.load %x, @qt_echo_srv::@rx_bytes : !llvm.ptr -> i64
    %rx2 = arith.addi %rx, %r : i64
    layout.store %rx2, %x, @qt_echo_srv::@rx_bytes : i64, !llvm.ptr
    layout.store %r, %x, @qt_echo_srv::@pending : i64, !llvm.ptr
    layout.store %c0, %x, @qt_echo_srv::@pend_off : i64, !llvm.ptr
    %t = arith.constant true
    return %t : i1
  ^tail:
    %fs = layout.load %x, @qt_echo_srv::@fin_seen : !llvm.ptr -> i64
    %fsent = layout.load %x, @qt_echo_srv::@fin_sent : !llvm.ptr -> i64
    %seen = arith.cmpi ne, %fs, %c0 : i64
    %unsent = arith.cmpi eq, %fsent, %c0 : i64
    %dofin = arith.andi %seen, %unsent : i1
    scf.if %dofin {
      %w = func.call @quic_stream_send(%c, %sid, %buf, %c0, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %ok = arith.cmpi sge, %w, %c0 : i64
      scf.if %ok {
        layout.store %c1, %x, @qt_echo_srv::@fin_sent : i64, !llvm.ptr
      }
    }
    return %f : i1
  }

  func.func private @s_pump(%x: !llvm.ptr) {
    %t = arith.constant true
    %r = scf.while (%go = %t) : (i1) -> i1 {
      scf.condition(%go) %go : i1
    } do {
    ^bb0(%g: i1):
      %more = func.call @s_step(%x) : (!llvm.ptr) -> i1
      scf.yield %more : i1
    }
    return
  }

  func.func private @s_established(%x: !llvm.ptr, %c: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    layout.store %c, %x, @qt_echo_srv::@conn : !llvm.ptr, !llvm.ptr
    layout.store %c1, %x, @qt_echo_srv::@established : i64, !llvm.ptr
    return
  }
  func.func private @s_readable(%x: !llvm.ptr, %c: !llvm.ptr, %sid: i64) {
    layout.store %sid, %x, @qt_echo_srv::@sid : i64, !llvm.ptr
    layout.store %c, %x, @qt_echo_srv::@conn : !llvm.ptr, !llvm.ptr
    %early = func.call @quic_stream_early(%c, %sid) : (!llvm.ptr, i64) -> i1
    scf.if %early {
      %c1 = arith.constant 1 : i64
      layout.store %c1, %x, @qt_echo_srv::@early : i64, !llvm.ptr
    }
    func.call @s_pump(%x) : (!llvm.ptr) -> ()
    return
  }
  func.func private @s_writable(%x: !llvm.ptr, %c: !llvm.ptr, %sid: i64) {
    func.call @s_pump(%x) : (!llvm.ptr) -> ()
    return
  }
  func.func private @s_closed(%x: !llvm.ptr, %c: !llvm.ptr, %code: i64, %app: i64) {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    layout.store %c1, %x, @qt_echo_srv::@closed : i64, !llvm.ptr
    layout.store %code, %x, @qt_echo_srv::@close_code : i64, !llvm.ptr
    layout.store %app, %x, @qt_echo_srv::@close_app : i64, !llvm.ptr
    %ku = func.call @quic_conn_stat(%c, %c6) : (!llvm.ptr, i64) -> i64
    layout.store %ku, %x, @qt_echo_srv::@ku_at_close : i64, !llvm.ptr
    %st = layout.addr %x, @qt_echo_srv::@stats : !llvm.ptr
    func.call @grab(%c, %st) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  //===-- client application -----------------------------------------------===//
  // Client context: @qt_echo_cli (guest/layout/quic_test.mlir); on_closed
  // keeps the connection's statistics and quic_conn_early there, as for
  // the server.

  func.func private @c_send(%x: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %chunk = arith.constant 65536 : i64
    %c = layout.load %x, @qt_echo_cli::@conn : !llvm.ptr -> !llvm.ptr
    %sid = layout.load %x, @qt_echo_cli::@sid : !llvm.ptr -> i64
    %buf = layout.load %x, @qt_echo_cli::@sbuf : !llvm.ptr -> !llvm.ptr
    %sha = layout.load %x, @qt_echo_cli::@sha_sent : !llvm.ptr -> !llvm.ptr
    %total = layout.load %x, @qt_echo_cli::@total : !llvm.ptr -> i64
    %t = arith.constant true
    %r = scf.while (%go = %t) : (i1) -> i1 {
      scf.condition(%go) %go : i1
    } do {
    ^bb0(%g: i1):
      %sent = layout.load %x, @qt_echo_cli::@accepted : !llvm.ptr -> i64
      %left = arith.subi %total, %sent : i64
      %more = arith.cmpi sgt, %left, %c0 : i64
      %cont = scf.if %more -> (i1) {
        %n = arith.minsi %left, %chunk : i64
        func.call @gen(%buf, %sent, %n) : (!llvm.ptr, i64, i64) -> ()
        %last = arith.cmpi eq, %n, %left : i64
        %fin = arith.extui %last : i1 to i64
        %w = func.call @quic_stream_send(%c, %sid, %buf, %n, %fin) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %acc = arith.cmpi sgt, %w, %c0 : i64
        scf.if %acc {
          func.call @sha256_update(%sha, %buf, %w) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          %s2 = arith.addi %sent, %w : i64
          layout.store %s2, %x, @qt_echo_cli::@accepted : i64, !llvm.ptr
        }
        %whole = arith.cmpi eq, %w, %n : i64
        scf.yield %whole : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.yield %cont : i1
    }
    return
  }

  // Opens the echo stream and starts sending (once): at establishment,
  // or right after connecting when 0-RTT is available.
  func.func private @c_start(%x: !llvm.ptr, %c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    layout.store %c, %x, @qt_echo_cli::@conn : !llvm.ptr, !llvm.ptr
    %opened = layout.load %x, @qt_echo_cli::@opened : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %opened, %c0 : i64
    scf.if %fresh {
      layout.store %c1, %x, @qt_echo_cli::@opened : i64, !llvm.ptr
      %sid = func.call @quic_stream_open(%c, %c1) : (!llvm.ptr, i64) -> i64
      layout.store %sid, %x, @qt_echo_cli::@sid : i64, !llvm.ptr
      func.call @c_send(%x) : (!llvm.ptr) -> ()
    }
    return
  }
  func.func private @c_established(%x: !llvm.ptr, %c: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    layout.store %c1, %x, @qt_echo_cli::@established : i64, !llvm.ptr
    %pp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %al = func.call @quic_conn_alpn(%c, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    layout.store %al, %x, @qt_echo_cli::@alpn_len : i64, !llvm.ptr
    func.call @c_start(%x, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }
  func.func private @c_writable(%x: !llvm.ptr, %c: !llvm.ptr, %sid: i64) {
    func.call @c_send(%x) : (!llvm.ptr) -> ()
    return
  }
  func.func private @c_readable(%x: !llvm.ptr, %c: !llvm.ptr, %sid: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cap = arith.constant 65536 : i64
    %buf = layout.load %x, @qt_echo_cli::@rbuf : !llvm.ptr -> !llvm.ptr
    %sha = layout.load %x, @qt_echo_cli::@sha_rcvd : !llvm.ptr -> !llvm.ptr
    %finp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %t = arith.constant true
    %r = scf.while (%go = %t) : (i1) -> i1 {
      scf.condition(%go) %go : i1
    } do {
    ^bb0(%g: i1):
      %n = func.call @quic_stream_recv(%c, %sid, %buf, %cap, %finp) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %some = arith.cmpi sgt, %n, %c0 : i64
      scf.if %some {
        func.call @sha256_update(%sha, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %rx = layout.load %x, @qt_echo_cli::@rx_bytes : !llvm.ptr -> i64
        %rx2 = arith.addi %rx, %n : i64
        layout.store %rx2, %x, @qt_echo_cli::@rx_bytes : i64, !llvm.ptr
      }
      %fin = llvm.load %finp : !llvm.ptr -> i64
      %gotfin = arith.cmpi ne, %fin, %c0 : i64
      scf.if %gotfin {
        layout.store %c1, %x, @qt_echo_cli::@fin_rcvd : i64, !llvm.ptr
      }
      scf.yield %some : i1
    }
    return
  }
  func.func private @c_closed(%x: !llvm.ptr, %c: !llvm.ptr, %code: i64, %app: i64) {
    %c1 = arith.constant 1 : i64
    layout.store %c1, %x, @qt_echo_cli::@closed : i64, !llvm.ptr
    layout.store %code, %x, @qt_echo_cli::@close_code : i64, !llvm.ptr
    layout.store %app, %x, @qt_echo_cli::@close_app : i64, !llvm.ptr
    %st = layout.addr %x, @qt_echo_cli::@stats : !llvm.ptr
    func.call @grab(%c, %st) : (!llvm.ptr, !llvm.ptr) -> ()
    %z = func.call @quic_conn_early(%c) : (!llvm.ptr) -> i64
    layout.store %z, %x, @qt_echo_cli::@early_at_close : i64, !llvm.ptr
    return
  }

  //===-- harness ----------------------------------------------------------===//

  func.func private @ready() -> i1 {
    %c0 = arith.constant 0 : i64
    %np = llvm.call @net_pairs() : () -> i64
    %none = arith.cmpi eq, %np, %c0 : i64
    %r = scf.if %none -> (i1) {
      %f = arith.constant false
      scf.yield %f : i1
    } else {
      %t = arith.constant 20000000000 : i64
      %w = llvm.call @dhcp_wait(%t) : (i64) -> i64
      %ok = arith.cmpi eq, %w, %c0 : i64
      scf.yield %ok : i1
    }
    return %r : i1
  }

  func.func private @server_cfg() -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %cfg = func.call @tls_config_new(%c1) : (i64) -> !llvm.ptr
    %chain = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %len = func.call @t_tls_cert(%chain) : (!llvm.ptr) -> i64
    %lp = llvm.getelementptr %chain[8] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %len, %lp : i64, !llvm.ptr
    %seed = func.call @t_tls_seed() : () -> !llvm.ptr
    %r = func.call @tls_config_set_cert(%cfg, %chain, %c1, %c1, %seed) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %a = llvm.mlir.addressof @alpn : !llvm.ptr
    %r2 = func.call @tls_config_set_alpn(%cfg, %a, %c7) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %cfg : !llvm.ptr
  }

  func.func private @client_cfg() -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %cfg = func.call @tls_config_new(%c0) : (i64) -> !llvm.ptr
    func.call @tls_config_set_verify(%cfg, %c0) : (!llvm.ptr, i64) -> ()
    %a = llvm.mlir.addressof @alpn : !llvm.ptr
    %r = func.call @tls_config_set_alpn(%cfg, %a, %c7) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %cfg : !llvm.ptr
  }

  // Fills an application table with the server or client callbacks.
  func.func private @app_table(%t: !llvm.ptr, %srv: i1, %ctx: !llvm.ptr) {
    scf.if %srv {
      %ep = work.fn_addr @s_established
      %rp = work.fn_addr @s_readable
      %wp = work.fn_addr @s_writable
      %cp = work.fn_addr @s_closed
      layout.store %ep, %t, @quic_app::@on_established : !llvm.ptr, !llvm.ptr
      layout.store %rp, %t, @quic_app::@on_readable : !llvm.ptr, !llvm.ptr
      layout.store %wp, %t, @quic_app::@on_writable : !llvm.ptr, !llvm.ptr
      layout.store %cp, %t, @quic_app::@on_closed : !llvm.ptr, !llvm.ptr
    } else {
      %ep = work.fn_addr @c_established
      %rp = work.fn_addr @c_readable
      %wp = work.fn_addr @c_writable
      %cp = work.fn_addr @c_closed
      layout.store %ep, %t, @quic_app::@on_established : !llvm.ptr, !llvm.ptr
      layout.store %rp, %t, @quic_app::@on_readable : !llvm.ptr, !llvm.ptr
      layout.store %wp, %t, @quic_app::@on_writable : !llvm.ptr, !llvm.ptr
      layout.store %cp, %t, @quic_app::@on_closed : !llvm.ptr, !llvm.ptr
    }
    layout.store %ctx, %t, @quic_app::@ctx : !llvm.ptr, !llvm.ptr
    return
  }

  // One echo run of `variant` (0 plain + key update, 1 loss, 2 flow
  // control); returns 0 or the first failing check.
  func.func private @run(%variant: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c13 = arith.constant 13 : i64
    %c32 = arith.constant 32 : i64
    %c112 = arith.constant 112 : i64
    %c256 = arith.constant 256 : i64
    %cap = arith.constant 65536 : i64
    %total = arith.constant 1048576 : i64
    %ms = arith.constant 1000000 : i64
    %t = arith.constant true
    %f = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %ssz = layout.size @qt_echo_srv
    %csz = layout.size @qt_echo_cli
    %sx = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %cx = llvm.call @alloc_zeroed(%csz) : (i64) -> !llvm.ptr
    %ssha = llvm.call @alloc_zeroed(%c112) : (i64) -> !llvm.ptr
    %csha = llvm.call @alloc_zeroed(%c112) : (i64) -> !llvm.ptr
    %rsha = llvm.call @alloc_zeroed(%c112) : (i64) -> !llvm.ptr
    %sbuf = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %cbuf = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %rbuf = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %dig = llvm.call @alloc_zeroed(%c256) : (i64) -> !llvm.ptr
    func.call @sha256_init(%ssha) : (!llvm.ptr) -> ()
    func.call @sha256_init(%csha) : (!llvm.ptr) -> ()
    func.call @sha256_init(%rsha) : (!llvm.ptr) -> ()
    layout.store %ssha, %sx, @qt_echo_srv::@sha : !llvm.ptr, !llvm.ptr
    layout.store %sbuf, %sx, @qt_echo_srv::@buf : !llvm.ptr, !llvm.ptr
    layout.store %csha, %cx, @qt_echo_cli::@sha_sent : !llvm.ptr, !llvm.ptr
    layout.store %rsha, %cx, @qt_echo_cli::@sha_rcvd : !llvm.ptr, !llvm.ptr
    layout.store %cbuf, %cx, @qt_echo_cli::@sbuf : !llvm.ptr, !llvm.ptr
    layout.store %rbuf, %cx, @qt_echo_cli::@rbuf : !llvm.ptr, !llvm.ptr
    layout.store %total, %cx, @qt_echo_cli::@total : i64, !llvm.ptr
    %sapp = llvm.mlir.addressof @srv_app : !llvm.ptr
    %capp = llvm.mlir.addressof @cli_app : !llvm.ptr
    func.call @app_table(%sapp, %t, %sx) : (!llvm.ptr, i1, !llvm.ptr) -> ()
    func.call @app_table(%capp, %f, %cx) : (!llvm.ptr, i1, !llvm.ptr) -> ()
    %scfg = func.call @server_cfg() : () -> !llvm.ptr
    %ccfg = func.call @client_cfg() : () -> !llvm.ptr
    %sep = func.call @quic_ep_new(%c0, %c1, %scfg, %sapp) : (i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %cep = func.call @quic_ep_new(%c0, %c0, %ccfg, %capp) : (i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %isloss = arith.cmpi eq, %variant, %c1 : i64
    %isflow = arith.cmpi eq, %variant, %c2 : i64
    %isplain = arith.cmpi eq, %variant, %c0 : i64
    // Variant 3: per-endpoint congestion controllers (quic_ep_set_cc):
    // BBR for the client's connections, LEDBAT++ for the server's.
    %iscc = arith.cmpi eq, %variant, %c3 : i64
    %idbbr = layout.constant @CC_BBR
    %idled = layout.constant @CC_LEDBAT
    scf.if %iscc {
      %e1 = func.call @quic_ep_set_cc(%cep, %idbbr) : (!llvm.ptr, i64) -> i64
      %e2 = func.call @quic_ep_set_cc(%sep, %idled) : (!llvm.ptr, i64) -> i64
    }
    scf.if %isloss {
      func.call @quic_ep_set_drop(%sep, %c13) : (!llvm.ptr, i64) -> ()
      func.call @quic_ep_set_drop(%cep, %c11) : (!llvm.ptr, i64) -> ()
    }
    scf.if %isflow {
      %w = arith.constant 65536 : i64
      %sw = arith.constant 16384 : i64
      %hundred = arith.constant 100 : i64
      %r = func.call @quic_ep_set_limits(%sep, %w, %sw, %hundred, %hundred) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      layout.store %c1, %sx, @qt_echo_srv::@paused : i64, !llvm.ptr
    }
    %addr = llvm.alloca %c32 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %me = llvm.call @net_addr4() : () -> i64
    llvm.call @ipa_set4(%addr, %me) : (!llvm.ptr, i64) -> ()
    %port = func.call @quic_ep_port(%sep) : (!llvm.ptr) -> i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %conn = func.call @quic_ep_connect(%cep, %addr, %port) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %limit = arith.constant 60000000000 : i64
    %dl = arith.addi %t0, %limit : i64
    %big = arith.constant 9223372036854775807 : i64
    // (key update done, cwnd max before loss, cwnd min after, regrown)
    %loop:4 = scf.while (%ku = %c0, %cmax = %c0, %cmin = %big, %grew = %c0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %now = llvm.call @monotonic_ns() : () -> i64
      %early = arith.cmpi slt, %now, %dl : i64
      %fin = layout.load %cx, @qt_echo_cli::@fin_rcvd : !llvm.ptr -> i64
      %cl = layout.load %cx, @qt_echo_cli::@closed : !llvm.ptr -> i64
      %open0 = arith.cmpi eq, %fin, %c0 : i64
      %open1 = arith.cmpi eq, %cl, %c0 : i64
      %open = arith.andi %open0, %open1 : i1
      %go = arith.andi %early, %open : i1
      scf.condition(%go) %ku, %cmax, %cmin, %grew : i64, i64, i64, i64
    } do {
    ^bb0(%ku: i64, %cmax: i64, %cmin: i64, %grew: i64):
      func.call @quic_ep_poll(%sep, %c0) : (!llvm.ptr, i64) -> ()
      func.call @quic_ep_poll(%cep, %ms) : (!llvm.ptr, i64) -> ()
      %est = layout.load %cx, @qt_echo_cli::@established : !llvm.ptr -> i64
      %up = arith.cmpi ne, %est, %c0 : i64
      %res:4 = scf.if %up -> (i64, i64, i64, i64) {
        %cw = func.call @quic_conn_stat(%conn, %c0) : (!llvm.ptr, i64) -> i64
        %ce = func.call @quic_conn_stat(%conn, %c8) : (!llvm.ptr, i64) -> i64
        %before = arith.cmpi eq, %ce, %c0 : i64
        %m1 = arith.maxsi %cmax, %cw : i64
        %nmax = arith.select %before, %m1, %cmax : i64
        %lower = arith.cmpi slt, %cw, %cmin : i64
        %higher = arith.cmpi sgt, %cw, %cmin : i64
        %after = arith.xori %before, %t : i1
        %setmin = arith.andi %after, %lower : i1
        %nmin = arith.select %setmin, %cw, %cmin : i64
        %g1 = arith.andi %after, %higher : i1
        %g2 = arith.extui %g1 : i1 to i64
        %ngrew = arith.ori %grew, %g2 : i64
        // Key update once 256 KiB came back (plain run).
        %rx = layout.load %cx, @qt_echo_cli::@rx_bytes : !llvm.ptr -> i64
        %quarter = arith.constant 262144 : i64
        %far = arith.cmpi sge, %rx, %quarter : i64
        %notyet = arith.cmpi eq, %ku, %c0 : i64
        %k1 = arith.andi %isplain, %far : i1
        %k2 = arith.andi %k1, %notyet : i1
        %nku = scf.if %k2 -> (i64) {
          %r = func.call @quic_conn_key_update(%conn) : (!llvm.ptr) -> i64
          %ok = arith.cmpi eq, %r, %c0 : i64
          %v = arith.extui %ok : i1 to i64
          scf.yield %v : i64
        } else {
          scf.yield %ku : i64
        }
        // Flow run: release the server's reads once the client is blocked.
        %paused = layout.load %sx, @qt_echo_srv::@paused : !llvm.ptr -> i64
        %isp = arith.cmpi ne, %paused, %c0 : i64
        %blk = func.call @quic_conn_stat(%conn, %c7) : (!llvm.ptr, i64) -> i64
        %isb = arith.cmpi sgt, %blk, %c0 : i64
        %rel = arith.andi %isp, %isb : i1
        scf.if %rel {
          layout.store %c0, %sx, @qt_echo_srv::@paused : i64, !llvm.ptr
          func.call @s_pump(%sx) : (!llvm.ptr) -> ()
        }
        scf.yield %nku, %nmax, %nmin, %ngrew : i64, i64, i64, i64
      } else {
        scf.yield %ku, %cmax, %cmin, %grew : i64, i64, i64, i64
      }
      scf.yield %res#0, %res#1, %res#2, %res#3 : i64, i64, i64, i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    // Client statistics before closing.
    %cfin = layout.load %cx, @qt_echo_cli::@fin_rcvd : !llvm.ptr -> i64
    %okfin = arith.cmpi ne, %cfin, %c0 : i64
    %r1 = func.call @t_expect(%c0, %okfin, %c1) : (i64, i1, i64) -> i64
    %est2 = layout.load %cx, @qt_echo_cli::@established : !llvm.ptr -> i64
    %up2 = arith.cmpi ne, %est2, %c0 : i64
    %cl2 = layout.load %cx, @qt_echo_cli::@closed : !llvm.ptr -> i64
    %live = arith.cmpi eq, %cl2, %c0 : i64
    %statok = arith.andi %up2, %live : i1
    %stats = llvm.alloca %c32 x i64 : (i64) -> !llvm.ptr
    scf.for %k = %c0 to %c32 step %c1 : i64 {
      %v = scf.if %statok -> (i64) {
        %k16 = arith.constant 16 : i64
        %kk = arith.remui %k, %k16 : i64
        %s = func.call @quic_conn_stat(%conn, %kk) : (!llvm.ptr, i64) -> i64
        scf.yield %s : i64
      } else {
        scf.yield %c0 : i64
      }
      %p = llvm.getelementptr %stats[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %p : i64, !llvm.ptr
    }
    // Close: the client (code 0) or, in the flow run, the server (0x1234).
    %srvc = layout.load %sx, @qt_echo_srv::@conn : !llvm.ptr -> !llvm.ptr
    // Each connection reports its endpoint's controller (stat 37).
    %ccres = scf.if %iscc -> (i64) {
      %c37 = arith.constant 37 : i64
      %cid = scf.if %statok -> (i64) {
        %x = func.call @quic_conn_stat(%conn, %c37) : (!llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        %x = arith.constant -1 : i64
        scf.yield %x : i64
      }
      %sn = llvm.icmp "ne" %srvc, %null : !llvm.ptr
      %sid = scf.if %sn -> (i64) {
        %x = func.call @quic_conn_stat(%srvc, %c37) : (!llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        %x = arith.constant -1 : i64
        scf.yield %x : i64
      }
      %okc = arith.cmpi eq, %cid, %idbbr : i64
      %oks = arith.cmpi eq, %sid, %idled : i64
      %ok = arith.andi %okc, %oks : i1
      %c30 = arith.constant 30 : i64
      %v = arith.select %ok, %c0, %c30 : i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    scf.if %isflow {
      %code = arith.constant 4660 : i64
      %why = llvm.mlir.addressof @done : !llvm.ptr
      %sn = llvm.icmp "eq" %srvc, %null : !llvm.ptr
      %sok = arith.xori %sn, %t : i1
      scf.if %sok {
        func.call @quic_conn_close(%srvc, %code, %why, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      }
    } else {
      scf.if %statok {
        %why = llvm.mlir.addressof @bye : !llvm.ptr
        func.call @quic_conn_close(%conn, %c0, %why, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      }
    }
    %cdl0 = llvm.call @monotonic_ns() : () -> i64
    %five = arith.constant 5000000000 : i64
    %cdl = arith.addi %cdl0, %five : i64
    %wait = scf.while (%i = %c0) : (i64) -> i64 {
      %now = llvm.call @monotonic_ns() : () -> i64
      %early = arith.cmpi slt, %now, %cdl : i64
      %sc = layout.load %sx, @qt_echo_srv::@closed : !llvm.ptr -> i64
      %cc = layout.load %cx, @qt_echo_cli::@closed : !llvm.ptr -> i64
      %sdone = arith.cmpi ne, %sc, %c0 : i64
      %cdone = arith.cmpi ne, %cc, %c0 : i64
      %both = arith.andi %sdone, %cdone : i1
      %notboth = arith.xori %both, %t : i1
      %go = arith.andi %early, %notboth : i1
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i: i64):
      func.call @quic_ep_poll(%sep, %c0) : (!llvm.ptr, i64) -> ()
      func.call @quic_ep_poll(%cep, %ms) : (!llvm.ptr, i64) -> ()
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    // Checks.
    %crx = layout.load %cx, @qt_echo_cli::@rx_bytes : !llvm.ptr -> i64
    %srx = layout.load %sx, @qt_echo_srv::@rx_bytes : !llvm.ptr -> i64
    %e2 = arith.cmpi eq, %crx, %total : i64
    %r2 = func.call @t_expect(%r1, %e2, %c2) : (i64, i1, i64) -> i64
    %e3 = arith.cmpi eq, %srx, %total : i64
    %r3 = func.call @t_expect(%r2, %e3, %c3) : (i64, i1, i64) -> i64
    %d1 = llvm.getelementptr %dig[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %d2 = llvm.getelementptr %dig[64] : (!llvm.ptr) -> !llvm.ptr, i8
    func.call @sha256_final(%csha, %dig) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @sha256_final(%rsha, %d1) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @sha256_final(%ssha, %d2) : (!llvm.ptr, !llvm.ptr) -> ()
    %z32 = arith.constant 0 : i32
    %m1 = llvm.call @memcmp(%dig, %d1, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %m2 = llvm.call @memcmp(%dig, %d2, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %e4 = arith.cmpi eq, %m1, %z32 : i32
    %e5 = arith.cmpi eq, %m2, %z32 : i32
    %r4 = func.call @t_expect(%r3, %e4, %c4) : (i64, i1, i64) -> i64
    %r5 = func.call @t_expect(%r4, %e5, %c5) : (i64, i1, i64) -> i64
    // Close reports: the side that did not close sees code/app.
    %scl = layout.load %sx, @qt_echo_srv::@closed : !llvm.ptr -> i64
    %ccl = layout.load %cx, @qt_echo_cli::@closed : !llvm.ptr -> i64
    %scode = layout.load %sx, @qt_echo_srv::@close_code : !llvm.ptr -> i64
    %sapp2 = layout.load %sx, @qt_echo_srv::@close_app : !llvm.ptr -> i64
    %ccode = layout.load %cx, @qt_echo_cli::@close_code : !llvm.ptr -> i64
    %capp2 = layout.load %cx, @qt_echo_cli::@close_app : !llvm.ptr -> i64
    %bothc0 = arith.cmpi ne, %scl, %c0 : i64
    %bothc1 = arith.cmpi ne, %ccl, %c0 : i64
    %bothc = arith.andi %bothc0, %bothc1 : i1
    %r6 = func.call @t_expect(%r5, %bothc, %c6) : (i64, i1, i64) -> i64
    %want = arith.constant 4660 : i64
    %pcode = arith.select %isflow, %ccode, %scode : i64
    %papp = arith.select %isflow, %capp2, %sapp2 : i64
    %wcode = arith.select %isflow, %want, %c0 : i64
    %cok1 = arith.cmpi eq, %pcode, %wcode : i64
    %cok2 = arith.cmpi eq, %papp, %c1 : i64
    %cok = arith.andi %cok1, %cok2 : i1
    %r7 = func.call @t_expect(%r6, %cok, %c7) : (i64, i1, i64) -> i64
    // ALPN "r0test" negotiated.
    %al = layout.load %cx, @qt_echo_cli::@alpn_len : !llvm.ptr -> i64
    %c6b = arith.constant 6 : i64
    %alok = arith.cmpi eq, %al, %c6b : i64
    %r8 = func.call @t_expect(%r7, %alok, %c8) : (i64, i1, i64) -> i64
    // Variant checks.
    %s3 = llvm.getelementptr %stats[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %lost = llvm.load %s3 : !llvm.ptr -> i64
    %s4 = llvm.getelementptr %stats[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %pkts = llvm.load %s4 : !llvm.ptr -> i64
    %s5 = llvm.getelementptr %stats[5] : (!llvm.ptr) -> !llvm.ptr, i64
    %pto = llvm.load %s5 : !llvm.ptr -> i64
    %s6 = llvm.getelementptr %stats[6] : (!llvm.ptr) -> !llvm.ptr, i64
    %kuc = llvm.load %s6 : !llvm.ptr -> i64
    %s7 = llvm.getelementptr %stats[7] : (!llvm.ptr) -> !llvm.ptr, i64
    %blk = llvm.load %s7 : !llvm.ptr -> i64
    %s8 = llvm.getelementptr %stats[8] : (!llvm.ptr) -> !llvm.ptr, i64
    %cong = llvm.load %s8 : !llvm.ptr -> i64
    %s0 = llvm.getelementptr %stats[0] : (!llvm.ptr) -> !llvm.ptr, i64
    %cwend = llvm.load %s0 : !llvm.ptr -> i64
    %sku = layout.load %sx, @qt_echo_srv::@ku_at_close : !llvm.ptr -> i64
    %v0a = arith.cmpi sge, %kuc, %c1 : i64
    %v0b = arith.cmpi sge, %sku, %c1 : i64
    %t9 = arith.xori %isplain, %t : i1
    %ok9 = arith.ori %t9, %v0a : i1
    %c9 = arith.constant 9 : i64
    %r9 = func.call @t_expect(%r8, %ok9, %c9) : (i64, i1, i64) -> i64
    %ok10 = arith.ori %t9, %v0b : i1
    %c10 = arith.constant 10 : i64
    %r10 = func.call @t_expect(%r9, %ok10, %c10) : (i64, i1, i64) -> i64
    %t11 = arith.xori %isloss, %t : i1
    %l1 = arith.cmpi sgt, %lost, %c0 : i64
    %l2 = arith.cmpi sgt, %cong, %c0 : i64
    %l3 = arith.cmpi slt, %loop#2, %loop#1 : i64
    %l4 = arith.cmpi ne, %loop#3, %c0 : i64
    %ok11 = arith.ori %t11, %l1 : i1
    %ok12 = arith.ori %t11, %l2 : i1
    %ok13 = arith.ori %t11, %l3 : i1
    %ok14 = arith.ori %t11, %l4 : i1
    %r11 = func.call @t_expect(%r10, %ok11, %c11) : (i64, i1, i64) -> i64
    %c12 = arith.constant 12 : i64
    %r12 = func.call @t_expect(%r11, %ok12, %c12) : (i64, i1, i64) -> i64
    %r13 = func.call @t_expect(%r12, %ok13, %c13) : (i64, i1, i64) -> i64
    %c14 = arith.constant 14 : i64
    %r14 = func.call @t_expect(%r13, %ok14, %c14) : (i64, i1, i64) -> i64
    %t15 = arith.xori %isflow, %t : i1
    %f1 = arith.cmpi sgt, %blk, %c0 : i64
    %ok15 = arith.ori %t15, %f1 : i1
    %c15 = arith.constant 15 : i64
    %r15 = func.call @t_expect(%r14, %ok15, %c15) : (i64, i1, i64) -> i64
    // Summary.
    %dropped0 = func.call @quic_ep_stat(%sep, %c2) : (!llvm.ptr, i64) -> i64
    %dropped1 = func.call @quic_ep_stat(%cep, %c2) : (!llvm.ptr, i64) -> i64
    %dropped = arith.addi %dropped0, %dropped1 : i64
    %el = arith.subi %t1, %t0 : i64
    %elms = arith.divsi %el, %ms : i64
    %mh = llvm.mlir.addressof @m_head : !llvm.ptr
    func.call @kv(%mh, %variant) : (!llvm.ptr, i64) -> ()
    %mb = llvm.mlir.addressof @m_bytes : !llvm.ptr
    func.call @kv(%mb, %crx) : (!llvm.ptr, i64) -> ()
    %mm = llvm.mlir.addressof @m_ms : !llvm.ptr
    func.call @kv(%mm, %elms) : (!llvm.ptr, i64) -> ()
    %mp = llvm.mlir.addressof @m_sent : !llvm.ptr
    func.call @kv(%mp, %pkts) : (!llvm.ptr, i64) -> ()
    %ml = llvm.mlir.addressof @m_lost : !llvm.ptr
    func.call @kv(%ml, %lost) : (!llvm.ptr, i64) -> ()
    %mpt = llvm.mlir.addressof @m_pto : !llvm.ptr
    func.call @kv(%mpt, %pto) : (!llvm.ptr, i64) -> ()
    %mc = llvm.mlir.addressof @m_cong : !llvm.ptr
    func.call @kv(%mc, %cong) : (!llvm.ptr, i64) -> ()
    %mw = llvm.mlir.addressof @m_cwnd : !llvm.ptr
    func.call @kv(%mw, %loop#1) : (!llvm.ptr, i64) -> ()
    %msl = llvm.mlir.addressof @m_slash : !llvm.ptr
    %minshow = arith.cmpi eq, %loop#2, %big : i64
    %minv = arith.select %minshow, %c0, %loop#2 : i64
    func.call @kv(%msl, %minv) : (!llvm.ptr, i64) -> ()
    func.call @kv(%msl, %cwend) : (!llvm.ptr, i64) -> ()
    %mk = llvm.mlir.addressof @m_ku : !llvm.ptr
    func.call @kv(%mk, %kuc) : (!llvm.ptr, i64) -> ()
    func.call @kv(%msl, %sku) : (!llvm.ptr, i64) -> ()
    %mbk = llvm.mlir.addressof @m_blk : !llvm.ptr
    func.call @kv(%mbk, %blk) : (!llvm.ptr, i64) -> ()
    %md = llvm.mlir.addressof @m_drop : !llvm.ptr
    func.call @kv(%md, %dropped) : (!llvm.ptr, i64) -> ()
    %mcl = llvm.mlir.addressof @m_close : !llvm.ptr
    func.call @kv(%mcl, %pcode) : (!llvm.ptr, i64) -> ()
    %failed = arith.cmpi ne, %r15, %c0 : i64
    scf.if %failed {
      %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
      func.call @kv(%mf, %r15) : (!llvm.ptr, i64) -> ()
    }
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    func.call @quic_ep_stop(%cep) : (!llvm.ptr) -> ()
    func.call @quic_ep_stop(%sep) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%scfg) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%ccfg) : (!llvm.ptr) -> ()
    llvm.call @free(%sx) : (!llvm.ptr) -> ()
    llvm.call @free(%cx) : (!llvm.ptr) -> ()
    llvm.call @free(%ssha) : (!llvm.ptr) -> ()
    llvm.call @free(%csha) : (!llvm.ptr) -> ()
    llvm.call @free(%rsha) : (!llvm.ptr) -> ()
    llvm.call @free(%sbuf) : (!llvm.ptr) -> ()
    llvm.call @free(%cbuf) : (!llvm.ptr) -> ()
    llvm.call @free(%rbuf) : (!llvm.ptr) -> ()
    llvm.call @free(%dig) : (!llvm.ptr) -> ()
    %r15ok = arith.cmpi eq, %r15, %c0 : i64
    %rfin = arith.select %r15ok, %ccres, %r15 : i64
    return %rfin : i64
  }

  func.func private @guarded(%variant: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %ok = func.call @ready() : () -> i1
    %r = scf.if %ok -> (i64) {
      %v = func.call @run(%variant) : (i64) -> i64
      scf.yield %v : i64
    } else {
      %m = llvm.mlir.addressof @m_skip : !llvm.ptr
      %sk = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %sk : i64
    }
    return %r : i64
  }

  func.func @test_quic_echo() -> i64 attributes {test.cases = "audio-net,h3-client,hotplug,http,https,iommu-tcp,mcast,msg,msg-loss,net,net-mq,net-rps,net-rss,net-tap,net-user,overlap,quic,quic-0rtt,quic-0rtt-reject,quic-bbr,quic-ecn,quic-migrate,quic-retry,quic6,tcp-bbr,tcp-bulk,tcp-ecn,tcp-oob,tcp-reorder,tcp-streams,tcp6,ws"} {
    %v = arith.constant 0 : i64
    %r = func.call @guarded(%v) : (i64) -> i64
    return %r : i64
  }
  func.func @test_quic_echo_loss() -> i64 attributes {test.cases = "audio-net,h3-client,hotplug,http,https,iommu-tcp,mcast,msg,msg-loss,net,net-mq,net-rps,net-rss,net-tap,net-user,overlap,quic,quic-0rtt,quic-0rtt-reject,quic-bbr,quic-ecn,quic-migrate,quic-retry,quic6,tcp-bbr,tcp-bulk,tcp-ecn,tcp-oob,tcp-reorder,tcp-streams,tcp6,ws"} {
    %v = arith.constant 1 : i64
    %r = func.call @guarded(%v) : (i64) -> i64
    return %r : i64
  }
  func.func @test_quic_echo_cc() -> i64 attributes {test.cases = "audio-net,h3-client,hotplug,http,https,iommu-tcp,mcast,msg,msg-loss,net,net-mq,net-rps,net-rss,net-tap,net-user,overlap,quic,quic-0rtt,quic-0rtt-reject,quic-bbr,quic-ecn,quic-migrate,quic-retry,quic6,tcp-bbr,tcp-bulk,tcp-ecn,tcp-oob,tcp-reorder,tcp-streams,tcp6,ws"} {
    %v = arith.constant 3 : i64
    %r = func.call @guarded(%v) : (i64) -> i64
    return %r : i64
  }
  func.func @test_quic_echo_flow() -> i64 attributes {test.cases = "audio-net,h3-client,hotplug,http,https,iommu-tcp,mcast,msg,msg-loss,net,net-mq,net-rps,net-rss,net-tap,net-user,overlap,quic,quic-0rtt,quic-0rtt-reject,quic-bbr,quic-ecn,quic-migrate,quic-retry,quic6,tcp-bbr,tcp-bulk,tcp-ecn,tcp-oob,tcp-reorder,tcp-streams,tcp6,ws"} {
    %v = arith.constant 2 : i64
    %r = func.call @guarded(%v) : (i64) -> i64
    return %r : i64
  }

  //===-- transport scenarios ----------------------------------------------===//
  // Each scenario echoes data over one or two connections between a client
  // and a server endpoint in this guest and checks one transport feature
  // (see the test list at the top of the file).

  // Server and client application contexts for `total` bytes.
  func.func private @mk_ctx(%total: i64) -> (!llvm.ptr, !llvm.ptr) {
    %c112 = arith.constant 112 : i64
    %cap = arith.constant 65536 : i64
    %ssz = layout.size @qt_echo_srv
    %csz = layout.size @qt_echo_cli
    %sx = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %cx = llvm.call @alloc_zeroed(%csz) : (i64) -> !llvm.ptr
    %ssha = llvm.call @alloc_zeroed(%c112) : (i64) -> !llvm.ptr
    %csha = llvm.call @alloc_zeroed(%c112) : (i64) -> !llvm.ptr
    %rsha = llvm.call @alloc_zeroed(%c112) : (i64) -> !llvm.ptr
    %sbuf = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %cbuf = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %rbuf = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    func.call @sha256_init(%ssha) : (!llvm.ptr) -> ()
    func.call @sha256_init(%csha) : (!llvm.ptr) -> ()
    func.call @sha256_init(%rsha) : (!llvm.ptr) -> ()
    layout.store %ssha, %sx, @qt_echo_srv::@sha : !llvm.ptr, !llvm.ptr
    layout.store %sbuf, %sx, @qt_echo_srv::@buf : !llvm.ptr, !llvm.ptr
    layout.store %csha, %cx, @qt_echo_cli::@sha_sent : !llvm.ptr, !llvm.ptr
    layout.store %rsha, %cx, @qt_echo_cli::@sha_rcvd : !llvm.ptr, !llvm.ptr
    layout.store %cbuf, %cx, @qt_echo_cli::@sbuf : !llvm.ptr, !llvm.ptr
    layout.store %rbuf, %cx, @qt_echo_cli::@rbuf : !llvm.ptr, !llvm.ptr
    layout.store %total, %cx, @qt_echo_cli::@total : i64, !llvm.ptr
    return %sx, %cx : !llvm.ptr, !llvm.ptr
  }

  func.func private @free_ctx(%sx: !llvm.ptr, %cx: !llvm.ptr) {
    %a = layout.load %sx, @qt_echo_srv::@sha : !llvm.ptr -> !llvm.ptr
    %b = layout.load %sx, @qt_echo_srv::@buf : !llvm.ptr -> !llvm.ptr
    %d = layout.load %cx, @qt_echo_cli::@sha_sent : !llvm.ptr -> !llvm.ptr
    %e = layout.load %cx, @qt_echo_cli::@sha_rcvd : !llvm.ptr -> !llvm.ptr
    %g = layout.load %cx, @qt_echo_cli::@sbuf : !llvm.ptr -> !llvm.ptr
    %h = layout.load %cx, @qt_echo_cli::@rbuf : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    llvm.call @free(%e) : (!llvm.ptr) -> ()
    llvm.call @free(%g) : (!llvm.ptr) -> ()
    llvm.call @free(%h) : (!llvm.ptr) -> ()
    llvm.call @free(%sx) : (!llvm.ptr) -> ()
    llvm.call @free(%cx) : (!llvm.ptr) -> ()
    return
  }

  // quic_conn_stat 0..30 of c into arr (zeros for a null connection).
  func.func private @grab(%c: !llvm.ptr, %arr: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = arith.constant 31 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %c, %null : !llvm.ptr
    scf.for %k = %c0 to %n step %c1 : i64 {
      %v = scf.if %none -> (i64) {
        scf.yield %c0 : i64
      } else {
        %s = func.call @quic_conn_stat(%c, %k) : (!llvm.ptr, i64) -> i64
        scf.yield %s : i64
      }
      %p = llvm.getelementptr %arr[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %p : i64, !llvm.ptr
    }
    return
  }
  func.func private @at_stat(%arr: !llvm.ptr, %k: i64) -> i64 {
    %p = llvm.getelementptr %arr[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // Polls both endpoints until the client has the FIN or is closed (or
  // 60 s pass).  action: 0 none, 1 client migration once 256 KiB came
  // back, 2 the server aborts its connection once 256 KiB came back, 3
  // client migration after 512 KiB.  Statistics of both connections go to
  // cs / ss just before it returns; the result is 1 when the action ran.
  func.func private @drive(%sep: !llvm.ptr, %cep: !llvm.ptr, %sx: !llvm.ptr, %cx: !llvm.ptr, %conn: !llvm.ptr, %action: i64, %cs: !llvm.ptr, %ss: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %ms = arith.constant 1000000 : i64
    %quarter = arith.constant 262144 : i64
    %half = arith.constant 524288 : i64
    %limit = arith.constant 60000000000 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %dl = arith.addi %t0, %limit : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %done = scf.while (%did = %c0) : (i64) -> i64 {
      %now = llvm.call @monotonic_ns() : () -> i64
      %early = arith.cmpi slt, %now, %dl : i64
      %fin = layout.load %cx, @qt_echo_cli::@fin_rcvd : !llvm.ptr -> i64
      %cl = layout.load %cx, @qt_echo_cli::@closed : !llvm.ptr -> i64
      %open0 = arith.cmpi eq, %fin, %c0 : i64
      %open1 = arith.cmpi eq, %cl, %c0 : i64
      %open = arith.andi %open0, %open1 : i1
      %go = arith.andi %early, %open : i1
      scf.condition(%go) %did : i64
    } do {
    ^bb0(%did: i64):
      func.call @quic_ep_poll(%sep, %c0) : (!llvm.ptr, i64) -> ()
      func.call @quic_ep_poll(%cep, %ms) : (!llvm.ptr, i64) -> ()
      %rx = layout.load %cx, @qt_echo_cli::@rx_bytes : !llvm.ptr -> i64
      // The polls may have closed (and freed) the client's connection.
      %ccl = layout.load %cx, @qt_echo_cli::@closed : !llvm.ptr -> i64
      %copen = arith.cmpi eq, %ccl, %c0 : i64
      %notyet0 = arith.cmpi eq, %did, %c0 : i64
      %notyet = arith.andi %notyet0, %copen : i1
      %is1 = arith.cmpi eq, %action, %c1 : i64
      %is2 = arith.cmpi eq, %action, %c2 : i64
      %is3 = arith.cmpi eq, %action, %c3 : i64
      %q = arith.cmpi sge, %rx, %quarter : i64
      %h = arith.cmpi sge, %rx, %half : i64
      %m1 = arith.andi %is1, %q : i1
      %m3 = arith.andi %is3, %h : i1
      %mig0 = arith.ori %m1, %m3 : i1
      %mig = arith.andi %mig0, %notyet : i1
      %ab0 = arith.andi %is2, %q : i1
      %ab = arith.andi %ab0, %notyet : i1
      %d1 = scf.if %mig -> (i64) {
        %r = func.call @quic_conn_migrate(%conn) : (!llvm.ptr) -> i64
        %ok = arith.cmpi eq, %r, %c0 : i64
        %v = arith.extui %ok : i1 to i64
        scf.yield %v : i64
      } else {
        scf.yield %did : i64
      }
      %d2 = scf.if %ab -> (i64) {
        %sc = layout.load %sx, @qt_echo_srv::@conn : !llvm.ptr -> !llvm.ptr
        %scn = llvm.icmp "eq" %sc, %null : !llvm.ptr
        %v = scf.if %scn -> (i64) {
          scf.yield %c0 : i64
        } else {
          func.call @grab(%sc, %ss) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @quic_conn_abort(%sc) : (!llvm.ptr) -> ()
          scf.yield %c1 : i64
        }
        scf.yield %v : i64
      } else {
        scf.yield %d1 : i64
      }
      scf.yield %d2 : i64
    }
    // Statistics of both connections: as on_closed left them for a
    // closed (freed) one, else now (the server's was taken before an
    // abort).
    %isab = arith.cmpi eq, %action, %c2 : i64
    %ccl = layout.load %cx, @qt_echo_cli::@closed : !llvm.ptr -> i64
    %cgone = arith.cmpi ne, %ccl, %c0 : i64
    %cst = layout.addr %cx, @qt_echo_cli::@stats : !llvm.ptr
    func.call @stats_of(%cgone, %cst, %conn, %cs) : (i1, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %true1 = arith.constant true
    %notab = arith.xori %isab, %true1 : i1
    scf.if %notab {
      %scl = layout.load %sx, @qt_echo_srv::@closed : !llvm.ptr -> i64
      %sgone = arith.cmpi ne, %scl, %c0 : i64
      %sst = layout.addr %sx, @qt_echo_srv::@stats : !llvm.ptr
      %sc = layout.load %sx, @qt_echo_srv::@conn : !llvm.ptr -> !llvm.ptr
      func.call @stats_of(%sgone, %sst, %sc, %ss) : (i1, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    return %done : i64
  }

  // Statistics 0..30 into arr: the copy kept at on_closed when gone, else
  // those of the live connection c.
  func.func private @stats_of(%gone: i1, %kept: !llvm.ptr, %c: !llvm.ptr, %arr: !llvm.ptr) {
    scf.if %gone {
      %c0 = arith.constant 0 : i64
      %c1 = arith.constant 1 : i64
      %n = arith.constant 31 : i64
      scf.for %k = %c0 to %n step %c1 : i64 {
        %v = func.call @at_stat(%kept, %k) : (!llvm.ptr, i64) -> i64
        %p = llvm.getelementptr %arr[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %v, %p : i64, !llvm.ptr
      }
    } else {
      func.call @grab(%c, %arr) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // Closes the client's connection (code 0) unless it is closed already
  // and polls until both sides reported on_closed (at most 5 s).
  func.func private @close_wait(%sep: !llvm.ptr, %cep: !llvm.ptr, %sx: !llvm.ptr, %cx: !llvm.ptr, %conn: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %ms = arith.constant 1000000 : i64
    %t = arith.constant true
    %cl = layout.load %cx, @qt_echo_cli::@closed : !llvm.ptr -> i64
    %open = arith.cmpi eq, %cl, %c0 : i64
    scf.if %open {
      %why = llvm.mlir.addressof @bye : !llvm.ptr
      func.call @quic_conn_close(%conn, %c0, %why, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %five = arith.constant 5000000000 : i64
    %dl = arith.addi %t0, %five : i64
    %w = scf.while (%i = %c0) : (i64) -> i64 {
      %now = llvm.call @monotonic_ns() : () -> i64
      %early = arith.cmpi slt, %now, %dl : i64
      %sc = layout.load %sx, @qt_echo_srv::@closed : !llvm.ptr -> i64
      %cc = layout.load %cx, @qt_echo_cli::@closed : !llvm.ptr -> i64
      %sd = arith.cmpi ne, %sc, %c0 : i64
      %cd = arith.cmpi ne, %cc, %c0 : i64
      %both = arith.andi %sd, %cd : i1
      %nb = arith.xori %both, %t : i1
      %go = arith.andi %early, %nb : i1
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i: i64):
      func.call @quic_ep_poll(%sep, %c0) : (!llvm.ptr, i64) -> ()
      func.call @quic_ep_poll(%cep, %ms) : (!llvm.ptr, i64) -> ()
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    return
  }

  // Client got the whole echo and all three digests agree.
  func.func private @echo_ok(%sx: !llvm.ptr, %cx: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %c96 = arith.constant 96 : i64
    %dig = llvm.alloca %c96 x i8 : (i64) -> !llvm.ptr
    %d1 = llvm.getelementptr %dig[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %d2 = llvm.getelementptr %dig[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %csha = layout.load %cx, @qt_echo_cli::@sha_sent : !llvm.ptr -> !llvm.ptr
    %rsha = layout.load %cx, @qt_echo_cli::@sha_rcvd : !llvm.ptr -> !llvm.ptr
    %ssha = layout.load %sx, @qt_echo_srv::@sha : !llvm.ptr -> !llvm.ptr
    func.call @sha256_final(%csha, %dig) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @sha256_final(%rsha, %d1) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @sha256_final(%ssha, %d2) : (!llvm.ptr, !llvm.ptr) -> ()
    %z = arith.constant 0 : i32
    %m1 = llvm.call @memcmp(%dig, %d1, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %m2 = llvm.call @memcmp(%dig, %d2, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %e1 = arith.cmpi eq, %m1, %z : i32
    %e2 = arith.cmpi eq, %m2, %z : i32
    %total = layout.load %cx, @qt_echo_cli::@total : !llvm.ptr -> i64
    %crx = layout.load %cx, @qt_echo_cli::@rx_bytes : !llvm.ptr -> i64
    %srx = layout.load %sx, @qt_echo_srv::@rx_bytes : !llvm.ptr -> i64
    %fin = layout.load %cx, @qt_echo_cli::@fin_rcvd : !llvm.ptr -> i64
    %e3 = arith.cmpi eq, %crx, %total : i64
    %e4 = arith.cmpi eq, %srx, %total : i64
    %e5 = arith.cmpi ne, %fin, %c0 : i64
    %a = arith.andi %e1, %e2 : i1
    %b = arith.andi %e3, %e4 : i1
    %ab = arith.andi %a, %b : i1
    %r = arith.andi %ab, %e5 : i1
    return %r : i1
  }

  // Prints "quic: scenario v" and the listed statistics.
  func.func private @report(%v: i64, %cs: !llvm.ptr, %ss: !llvm.ptr, %sep: !llvm.ptr, %cep: !llvm.ptr, %res: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = arith.constant 31 : i64
    %ne = arith.constant 15 : i64
    %mh = llvm.mlir.addressof @m_scen : !llvm.ptr
    func.call @kv(%mh, %v) : (!llvm.ptr, i64) -> ()
    %sp = llvm.mlir.addressof @m_sp : !llvm.ptr
    %mc = llvm.mlir.addressof @m_cs : !llvm.ptr
    llvm.call @puts(%mc) : (!llvm.ptr) -> ()
    scf.for %k = %c0 to %n step %c1 : i64 {
      %x = func.call @at_stat(%cs, %k) : (!llvm.ptr, i64) -> i64
      func.call @kv(%sp, %x) : (!llvm.ptr, i64) -> ()
    }
    %ms = llvm.mlir.addressof @m_ss : !llvm.ptr
    llvm.call @puts(%ms) : (!llvm.ptr) -> ()
    scf.for %k = %c0 to %n step %c1 : i64 {
      %x = func.call @at_stat(%ss, %k) : (!llvm.ptr, i64) -> i64
      func.call @kv(%sp, %x) : (!llvm.ptr, i64) -> ()
    }
    %me = llvm.mlir.addressof @m_es : !llvm.ptr
    llvm.call @puts(%me) : (!llvm.ptr) -> ()
    scf.for %k = %c0 to %ne step %c1 : i64 {
      %x = func.call @quic_ep_stat(%sep, %k) : (!llvm.ptr, i64) -> i64
      func.call @kv(%sp, %x) : (!llvm.ptr, i64) -> ()
    }
    %msl = llvm.mlir.addressof @m_slash : !llvm.ptr
    llvm.call @puts(%msl) : (!llvm.ptr) -> ()
    scf.for %k = %c0 to %ne step %c1 : i64 {
      %x = func.call @quic_ep_stat(%cep, %k) : (!llvm.ptr, i64) -> i64
      func.call @kv(%sp, %x) : (!llvm.ptr, i64) -> ()
    }
    %failed = arith.cmpi ne, %res, %c0 : i64
    scf.if %failed {
      %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
      func.call @kv(%mf, %res) : (!llvm.ptr, i64) -> ()
    }
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  // Scenarios: 3 migration, 4 Retry + ECN on loopback, 5 preferred
  // address, 6 ECN through the CE-marking relay, 7 NAT rebinding and
  // migration through the relay, 8 0-RTT accepted + NEW_TOKEN, 9 0-RTT
  // rejected, 10 stateless reset.  0 or the first failing check (20+).
  func.func private @scenario(%v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c32 = arith.constant 32 : i64
    %c2048 = arith.constant 2048 : i64
    %mib = arith.constant 1048576 : i64
    %small = arith.constant 65536 : i64
    %t = arith.constant true
    %f = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %is3 = arith.cmpi eq, %v, %c3 : i64
    %is6 = arith.cmpi eq, %v, %c6 : i64
    %is7 = arith.cmpi eq, %v, %c7 : i64
    %is8 = arith.cmpi eq, %v, %c8 : i64
    %is9 = arith.cmpi eq, %v, %c9 : i64
    %is10 = arith.cmpi eq, %v, %c10 : i64
    %relay = arith.ori %is6, %is7 : i1
    %zrtt = arith.ori %is8, %is9 : i1
    %ready = func.call @ready() : () -> i1
    cf.cond_br %ready, ^go, ^nonet
  ^nonet:
    // Without a network the relay scenarios (run only in their verify
    // cases) fail; the loopback ones are skipped.
    %m = llvm.mlir.addressof @m_skip : !llvm.ptr
    %sk = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
    %nonet = arith.constant 19 : i64
    %rn = arith.select %relay, %nonet, %sk : i64
    return %rn : i64
  ^go:
    %cs = llvm.alloca %c32 x i64 : (i64) -> !llvm.ptr
    %ss = llvm.alloca %c32 x i64 : (i64) -> !llvm.ptr
    %sx, %cx = func.call @mk_ctx(%mib) : (i64) -> (!llvm.ptr, !llvm.ptr)
    %sapp = llvm.mlir.addressof @srv_app : !llvm.ptr
    %capp = llvm.mlir.addressof @cli_app : !llvm.ptr
    %scfg = func.call @server_cfg() : () -> !llvm.ptr
    %ccfg = func.call @client_cfg() : () -> !llvm.ptr
    %rport = arith.constant 4433 : i64
    %sport = arith.select %relay, %rport, %c0 : i64
    %sep = func.call @quic_ep_new(%sport, %c1, %scfg, %sapp) : (i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %cep = func.call @quic_ep_new(%c0, %c0, %ccfg, %capp) : (i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %v4 = arith.constant 4 : i64
    %isretry = arith.cmpi eq, %v, %v4 : i64
    scf.if %isretry {
      %r = func.call @quic_ep_set_retry(%sep, %c1) : (!llvm.ptr, i64) -> i64
    }
    %ispref = arith.cmpi eq, %v, %c5 : i64
    scf.if %ispref {
      %pp = arith.constant 24433 : i64
      %r = func.call @quic_ep_set_preferred(%sep, %pp) : (!llvm.ptr, i64) -> i64
    }
    %ectx = llvm.mlir.addressof @ectx : !llvm.ptr
    %elen = arith.constant 23 : i64
    scf.if %zrtt {
      %r1 = func.call @quic_ep_set_early_data(%sep, %c1, %ectx, %elen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %r2 = func.call @quic_ep_set_early_data(%cep, %c1, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    }
    %addr = llvm.alloca %c32 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %me = llvm.call @net_addr4() : () -> i64
    %refl = arith.constant 167772930 : i64
    %dst = arith.select %relay, %refl, %me : i64
    llvm.call @ipa_set4(%addr, %dst) : (!llvm.ptr, i64) -> ()
    %port = func.call @quic_ep_port(%sep) : (!llvm.ptr) -> i64
    // 0-RTT scenarios: a first connection leaves a session ticket (and a
    // NEW_TOKEN token in the client endpoint).
    %sess = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %ctx2:2 = scf.if %zrtt -> (!llvm.ptr, !llvm.ptr) {
      %p:2 = func.call @mk_ctx(%small) : (i64) -> (!llvm.ptr, !llvm.ptr)
      func.call @app_table(%sapp, %t, %p#0) : (!llvm.ptr, i1, !llvm.ptr) -> ()
      func.call @app_table(%capp, %f, %p#1) : (!llvm.ptr, i1, !llvm.ptr) -> ()
      %ca = func.call @quic_ep_connect(%cep, %addr, %port) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %d = func.call @drive(%sep, %cep, %p#0, %p#1, %ca, %c0, %cs, %ss) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %g = func.call @quic_conn_session(%ca, %sess) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @close_wait(%sep, %cep, %p#0, %p#1, %ca) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      func.call @tls_config_set_session(%ccfg, %sess) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.if %is9 {
        %r = func.call @quic_ep_set_early_data(%sep, %c0, %ectx, %elen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      }
      scf.yield %p#0, %p#1 : !llvm.ptr, !llvm.ptr
    } else {
      scf.yield %null, %null : !llvm.ptr, !llvm.ptr
    }
    func.call @app_table(%sapp, %t, %sx) : (!llvm.ptr, i1, !llvm.ptr) -> ()
    func.call @app_table(%capp, %f, %cx) : (!llvm.ptr, i1, !llvm.ptr) -> ()
    %conn = func.call @quic_ep_connect(%cep, %addr, %port) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // The server runs before the client queues its early data, as a
    // started server would: the ClientHello must not have left yet, or
    // the server's answer would overtake the 0-RTT data (which then goes
    // out in 1-RTT packets, check 35).
    scf.if %zrtt {
      func.call @quic_ep_poll(%sep, %c0) : (!llvm.ptr, i64) -> ()
    }
    // With 0-RTT keys the client sends before the handshake completes.
    %z0 = func.call @quic_conn_early(%conn) : (!llvm.ptr) -> i64
    %offered = arith.cmpi eq, %z0, %c1 : i64
    scf.if %offered {
      func.call @c_start(%cx, %conn) : (!llvm.ptr, !llvm.ptr) -> ()
      // The first flight: ClientHello and the queued data in 0-RTT
      // packets.
      func.call @quic_ep_poll(%cep, %c0) : (!llvm.ptr, i64) -> ()
    }
    %a1 = arith.select %is3, %c1, %c0 : i64
    %a2 = arith.select %is10, %c2, %a1 : i64
    %action = arith.select %is7, %c3, %a2 : i64
    %did = func.call @drive(%sep, %cep, %sx, %cx, %conn, %action, %cs, %ss) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %cclosed = layout.load %cx, @qt_echo_cli::@closed : !llvm.ptr -> i64
    %cgone = arith.cmpi ne, %cclosed, %c0 : i64
    %zend = scf.if %cgone -> (i64) {
      %z = layout.load %cx, @qt_echo_cli::@early_at_close : !llvm.ptr -> i64
      scf.yield %z : i64
    } else {
      %z = func.call @quic_conn_early(%conn) : (!llvm.ptr) -> i64
      scf.yield %z : i64
    }
    %ccode = layout.load %cx, @qt_echo_cli::@close_code : !llvm.ptr -> i64
    %echo = func.call @echo_ok(%sx, %cx) : (!llvm.ptr, !llvm.ptr) -> i1
    // Checks.
    %c20 = arith.constant 20 : i64
    %noreset = arith.xori %is10, %t : i1
    %ok20 = arith.ori %is10, %echo : i1
    %r20 = func.call @t_expect(%c0, %ok20, %c20) : (i64, i1, i64) -> i64
    %k16 = arith.constant 16 : i64
    %k17 = arith.constant 17 : i64
    %k18 = arith.constant 18 : i64
    %k19 = arith.constant 19 : i64
    %k21 = arith.constant 21 : i64
    %k22 = arith.constant 22 : i64
    %k24 = arith.constant 24 : i64
    %k26 = arith.constant 26 : i64
    %k27 = arith.constant 27 : i64
    %k28 = arith.constant 28 : i64
    %cmig = func.call @at_stat(%cs, %k21) : (!llvm.ptr, i64) -> i64
    %cval = func.call @at_stat(%cs, %k22) : (!llvm.ptr, i64) -> i64
    %smoved = func.call @at_stat(%ss, %k24) : (!llvm.ptr, i64) -> i64
    %cecn = func.call @at_stat(%cs, %k16) : (!llvm.ptr, i64) -> i64
    %sect0 = func.call @at_stat(%ss, %k17) : (!llvm.ptr, i64) -> i64
    %sce = func.call @at_stat(%ss, %k18) : (!llvm.ptr, i64) -> i64
    %ccong = func.call @at_stat(%cs, %k19) : (!llvm.ptr, i64) -> i64
    %cz = func.call @at_stat(%cs, %k26) : (!llvm.ptr, i64) -> i64
    %crst = func.call @at_stat(%cs, %k27) : (!llvm.ptr, i64) -> i64
    %cretry = func.call @at_stat(%cs, %k28) : (!llvm.ptr, i64) -> i64
    // 21-23: migration (3, 7): the client switched paths after validating
    // one; the server saw the peer move.
    %mv = arith.ori %is3, %is7 : i1
    %nmv = arith.xori %mv, %t : i1
    %m21 = arith.cmpi sge, %cmig, %c1 : i64
    %m22 = arith.cmpi sge, %cval, %c1 : i64
    %want24 = arith.select %is7, %c2, %c1 : i64
    %m23 = arith.cmpi sge, %smoved, %want24 : i64
    %ok21 = arith.ori %nmv, %m21 : i1
    %ok22 = arith.ori %nmv, %m22 : i1
    %ok23 = arith.ori %nmv, %m23 : i1
    %r21 = func.call @t_expect(%r20, %ok21, %k21) : (i64, i1, i64) -> i64
    %r22 = func.call @t_expect(%r21, %ok22, %k22) : (i64, i1, i64) -> i64
    %c23 = arith.constant 23 : i64
    %r23 = func.call @t_expect(%r22, %ok23, %c23) : (i64, i1, i64) -> i64
    // 24-27: Retry (4): one sent, its token validated, the client used it;
    // ECN validated on the loopback path.
    %rs = func.call @quic_ep_stat(%sep, %c5) : (!llvm.ptr, i64) -> i64
    %rt = func.call @quic_ep_stat(%sep, %c6) : (!llvm.ptr, i64) -> i64
    %nr = arith.xori %isretry, %t : i1
    %e24 = arith.cmpi sge, %rs, %c1 : i64
    %e25 = arith.cmpi sge, %rt, %c1 : i64
    %e26 = arith.cmpi eq, %cretry, %c1 : i64
    %e27a = arith.cmpi eq, %cecn, %c2 : i64
    %e27b = arith.cmpi sgt, %sect0, %c0 : i64
    %e27 = arith.andi %e27a, %e27b : i1
    %ok24 = arith.ori %nr, %e24 : i1
    %ok25 = arith.ori %nr, %e25 : i1
    %ok26 = arith.ori %nr, %e26 : i1
    %ok27 = arith.ori %nr, %e27 : i1
    %r24 = func.call @t_expect(%r23, %ok24, %k24) : (i64, i1, i64) -> i64
    %c25 = arith.constant 25 : i64
    %r25 = func.call @t_expect(%r24, %ok25, %c25) : (i64, i1, i64) -> i64
    %r26 = func.call @t_expect(%r25, %ok26, %k26) : (i64, i1, i64) -> i64
    %r27 = func.call @t_expect(%r26, %ok27, %k27) : (i64, i1, i64) -> i64
    // 28-29: preferred address (5): the client moved there.
    %np = arith.xori %ispref, %t : i1
    %ok28 = arith.ori %np, %m21 : i1
    %ok29 = arith.ori %np, %m23 : i1
    %r28 = func.call @t_expect(%r27, %ok28, %k28) : (i64, i1, i64) -> i64
    %c29 = arith.constant 29 : i64
    %r29 = func.call @t_expect(%r28, %ok29, %c29) : (i64, i1, i64) -> i64
    // 30-32: ECN through the relay (6): CE seen by the server, a CE
    // congestion response at the client, ECN validated.
    %n6 = arith.xori %is6, %t : i1
    %e30 = arith.cmpi sgt, %sce, %c0 : i64
    %e31 = arith.cmpi sge, %ccong, %c1 : i64
    %ok30 = arith.ori %n6, %e30 : i1
    %ok31 = arith.ori %n6, %e31 : i1
    %ok32 = arith.ori %n6, %e27a : i1
    %c30 = arith.constant 30 : i64
    %c31 = arith.constant 31 : i64
    %c32b = arith.constant 32 : i64
    %r30 = func.call @t_expect(%r29, %ok30, %c30) : (i64, i1, i64) -> i64
    %r31 = func.call @t_expect(%r30, %ok31, %c31) : (i64, i1, i64) -> i64
    %r32 = func.call @t_expect(%r31, %ok32, %c32b) : (i64, i1, i64) -> i64
    // 33-36: 0-RTT accepted (8): early data, an early stream at the
    // server, the server counted it, the NEW_TOKEN token was valid.
    %n8 = arith.xori %is8, %t : i1
    %e33 = arith.cmpi eq, %zend, %c2 : i64
    %e34 = arith.cmpi sgt, %cz, %c0 : i64
    %sel = layout.load %sx, @qt_echo_srv::@early : !llvm.ptr -> i64
    %e35 = arith.cmpi ne, %sel, %c0 : i64
    %k11 = arith.constant 11 : i64
    %acc = func.call @quic_ep_stat(%sep, %k11) : (!llvm.ptr, i64) -> i64
    %k7 = arith.constant 7 : i64
    %ntv = func.call @quic_ep_stat(%sep, %k7) : (!llvm.ptr, i64) -> i64
    %e36a = arith.cmpi sge, %acc, %c1 : i64
    %e36b = arith.cmpi sge, %ntv, %c1 : i64
    %e36 = arith.andi %e36a, %e36b : i1
    %ok33 = arith.ori %n8, %e33 : i1
    %ok34 = arith.ori %n8, %e34 : i1
    %ok35 = arith.ori %n8, %e35 : i1
    %ok36 = arith.ori %n8, %e36 : i1
    %c33 = arith.constant 33 : i64
    %c34 = arith.constant 34 : i64
    %c35 = arith.constant 35 : i64
    %c36 = arith.constant 36 : i64
    %r33 = func.call @t_expect(%r32, %ok33, %c33) : (i64, i1, i64) -> i64
    %r34 = func.call @t_expect(%r33, %ok34, %c34) : (i64, i1, i64) -> i64
    %r35 = func.call @t_expect(%r34, %ok35, %c35) : (i64, i1, i64) -> i64
    %r36 = func.call @t_expect(%r35, %ok36, %c36) : (i64, i1, i64) -> i64
    // 37-38: 0-RTT rejected (9): sent, rejected, counted by the client
    // endpoint, and the data still arrived (check 20).
    %n9 = arith.xori %is9, %t : i1
    %c12 = arith.constant 12 : i64
    %rej = func.call @quic_ep_stat(%cep, %c12) : (!llvm.ptr, i64) -> i64
    %e37a = arith.cmpi eq, %zend, %c3 : i64
    %e37 = arith.andi %e37a, %e34 : i1
    %e38 = arith.cmpi sge, %rej, %c1 : i64
    %ok37 = arith.ori %n9, %e37 : i1
    %ok38 = arith.ori %n9, %e38 : i1
    %c37 = arith.constant 37 : i64
    %c38 = arith.constant 38 : i64
    %r37 = func.call @t_expect(%r36, %ok37, %c37) : (i64, i1, i64) -> i64
    %r38 = func.call @t_expect(%r37, %ok38, %c38) : (i64, i1, i64) -> i64
    // 39-41: stateless reset (10): the client drained with -ECONNRESET on
    // the server endpoint's reset.
    %e39a = arith.cmpi ne, %cclosed, %c0 : i64
    %econnreset = arith.constant -104 : i64
    %e39b = arith.cmpi eq, %ccode, %econnreset : i64
    %e39 = arith.andi %e39a, %e39b : i1
    %e40 = arith.cmpi eq, %crst, %c1 : i64
    %k9 = arith.constant 9 : i64
    %k10 = arith.constant 10 : i64
    %sent9 = func.call @quic_ep_stat(%sep, %k9) : (!llvm.ptr, i64) -> i64
    %got10 = func.call @quic_ep_stat(%cep, %k10) : (!llvm.ptr, i64) -> i64
    %e41a = arith.cmpi sge, %sent9, %c1 : i64
    %e41b = arith.cmpi sge, %got10, %c1 : i64
    %e41 = arith.andi %e41a, %e41b : i1
    %ok39 = arith.ori %noreset, %e39 : i1
    %ok40 = arith.ori %noreset, %e40 : i1
    %ok41 = arith.ori %noreset, %e41 : i1
    %c39 = arith.constant 39 : i64
    %c40 = arith.constant 40 : i64
    %c41 = arith.constant 41 : i64
    %r39 = func.call @t_expect(%r38, %ok39, %c39) : (i64, i1, i64) -> i64
    %r40 = func.call @t_expect(%r39, %ok40, %c40) : (i64, i1, i64) -> i64
    %r41 = func.call @t_expect(%r40, %ok41, %c41) : (i64, i1, i64) -> i64
    // The action (migration / abort) ran where one was planned.
    %wantact = arith.cmpi ne, %action, %c0 : i64
    %didok = arith.cmpi ne, %did, %c0 : i64
    %noact = arith.xori %wantact, %t : i1
    %ok42 = arith.ori %noact, %didok : i1
    %c42 = arith.constant 42 : i64
    %r42 = func.call @t_expect(%r41, %ok42, %c42) : (i64, i1, i64) -> i64
    func.call @report(%v, %cs, %ss, %sep, %cep, %r42) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    scf.if %noreset {
      func.call @close_wait(%sep, %cep, %sx, %cx, %conn) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    func.call @quic_ep_stop(%cep) : (!llvm.ptr) -> ()
    func.call @quic_ep_stop(%sep) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%scfg) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%ccfg) : (!llvm.ptr) -> ()
    llvm.call @free(%sess) : (!llvm.ptr) -> ()
    func.call @free_ctx(%sx, %cx) : (!llvm.ptr, !llvm.ptr) -> ()
    scf.if %zrtt {
      func.call @free_ctx(%ctx2#0, %ctx2#1) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return %r42 : i64
  }

  func.func @test_quic_migrate() -> i64 attributes {test.cases = "audio-net,h3-client,hotplug,http,https,iommu-tcp,mcast,msg,msg-loss,net,net-mq,net-rps,net-rss,net-tap,net-user,overlap,quic,quic-0rtt,quic-0rtt-reject,quic-bbr,quic-ecn,quic-migrate,quic-retry,quic6,tcp-bbr,tcp-bulk,tcp-ecn,tcp-oob,tcp-reorder,tcp-streams,tcp6,ws"} {
    %v = arith.constant 3 : i64
    %r = func.call @scenario(%v) : (i64) -> i64
    return %r : i64
  }
  func.func @test_quic_retry_ecn() -> i64 attributes {test.cases = "audio-net,h3-client,hotplug,http,https,iommu-tcp,mcast,msg,msg-loss,net,net-mq,net-rps,net-rss,net-tap,net-user,overlap,quic,quic-0rtt,quic-0rtt-reject,quic-bbr,quic-ecn,quic-migrate,quic-retry,quic6,tcp-bbr,tcp-bulk,tcp-ecn,tcp-oob,tcp-reorder,tcp-streams,tcp6,ws"} {
    %v = arith.constant 4 : i64
    %r = func.call @scenario(%v) : (i64) -> i64
    return %r : i64
  }
  func.func @test_quic_preferred_address() -> i64 attributes {test.cases = "audio-net,h3-client,hotplug,http,https,iommu-tcp,mcast,msg,msg-loss,net,net-mq,net-rps,net-rss,net-tap,net-user,overlap,quic,quic-0rtt,quic-0rtt-reject,quic-bbr,quic-ecn,quic-migrate,quic-retry,quic6,tcp-bbr,tcp-bulk,tcp-ecn,tcp-oob,tcp-reorder,tcp-streams,tcp6,ws"} {
    %v = arith.constant 5 : i64
    %r = func.call @scenario(%v) : (i64) -> i64
    return %r : i64
  }
  func.func @test_quic_relay_ecn() -> i64 attributes {test.cases = "quic-ecn"} {
    %v = arith.constant 6 : i64
    %r = func.call @scenario(%v) : (i64) -> i64
    return %r : i64
  }
  func.func @test_quic_relay_migrate() -> i64 attributes {test.cases = "quic-migrate"} {
    %v = arith.constant 7 : i64
    %r = func.call @scenario(%v) : (i64) -> i64
    return %r : i64
  }
  func.func @test_quic_zrtt() -> i64 attributes {test.cases = "audio-net,h3-client,hotplug,http,https,iommu-tcp,mcast,msg,msg-loss,net,net-mq,net-rps,net-rss,net-tap,net-user,overlap,quic,quic-0rtt,quic-0rtt-reject,quic-bbr,quic-ecn,quic-migrate,quic-retry,quic6,tcp-bbr,tcp-bulk,tcp-ecn,tcp-oob,tcp-reorder,tcp-streams,tcp6,ws"} {
    %v = arith.constant 8 : i64
    %r = func.call @scenario(%v) : (i64) -> i64
    return %r : i64
  }
  func.func @test_quic_zrtt_reject() -> i64 attributes {test.cases = "audio-net,h3-client,hotplug,http,https,iommu-tcp,mcast,msg,msg-loss,net,net-mq,net-rps,net-rss,net-tap,net-user,overlap,quic,quic-0rtt,quic-0rtt-reject,quic-bbr,quic-ecn,quic-migrate,quic-retry,quic6,tcp-bbr,tcp-bulk,tcp-ecn,tcp-oob,tcp-reorder,tcp-streams,tcp6,ws"} {
    %v = arith.constant 9 : i64
    %r = func.call @scenario(%v) : (i64) -> i64
    return %r : i64
  }
  func.func @test_quic_stateless_reset() -> i64 attributes {test.cases = "audio-net,h3-client,hotplug,http,https,iommu-tcp,mcast,msg,msg-loss,net,net-mq,net-rps,net-rss,net-tap,net-user,overlap,quic,quic-0rtt,quic-0rtt-reject,quic-bbr,quic-ecn,quic-migrate,quic-retry,quic6,tcp-bbr,tcp-bulk,tcp-ecn,tcp-oob,tcp-reorder,tcp-streams,tcp6,ws"} {
    %v = arith.constant 10 : i64
    %r = func.call @scenario(%v) : (i64) -> i64
    return %r : i64
  }
}
