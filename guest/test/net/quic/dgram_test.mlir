// QUIC DATAGRAM frames (RFC 9221, net/quic/api.mlir quic_conn_datagram_*)
// between a client and a server endpoint in one guest over UDP to our own
// address (ip4 loops it back), both polled from the test task.  Needs a
// network device with a DHCP lease (every user-network verify case);
// without one the test reports that and passes.
//
// test_quic_datagram, first failing check returned:
//   1 the server endpoint (max_datagram_frame_size 64) and a client
//     (65535) complete the handshake within 10 s
//   2 each saw the other's max_datagram_frame_size (quic_conn_stat 36)
//   3 "ring0 quic datagram" from the client reaches the server's queue
//     and the server's echo comes back equal (3 tries of 2 s: datagrams
//     are unreliable), DATAGRAM frames counted (stat 34 sent, 33 received)
//   4 the client cannot send 63 bytes (the frame, type and length
//     included, would exceed the server's 64: -90) and the server cannot
//     send 1101 bytes to the client that allows 65535 (more than a
//     1200-byte packet holds: -90)
//   5 a datagram longer than the receive buffer is discarded: -90, then
//     the queue is empty (-11)
//   6 a second client endpoint without DATAGRAM support connects: the
//     server's sends to it fail with -22
// It prints "quic dgram: <check> ..." and returns 0 or the first failing
// check.
module {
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
  func.func private @tls_config_new(i64) -> !llvm.ptr
  func.func private @tls_config_free(!llvm.ptr)
  func.func private @tls_config_set_alpn(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_config_set_verify(!llvm.ptr, i64)
  func.func private @t_tls_server_cfg() -> !llvm.ptr
  func.func private @quic_ep_new(i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @quic_ep_stop(!llvm.ptr)
  func.func private @quic_ep_poll(!llvm.ptr, i64)
  func.func private @quic_ep_connect(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  func.func private @quic_ep_port(!llvm.ptr) -> i64
  func.func private @quic_ep_set_datagram(!llvm.ptr, i64) -> i64
  func.func private @quic_conn_stat(!llvm.ptr, i64) -> i64
  func.func private @quic_conn_datagram_send(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @quic_conn_datagram_recv(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @alpn("\06r0test")
  llvm.mlir.global internal constant @payload("ring0 quic datagram")
  llvm.mlir.global internal constant @m_skip("quic dgram: no network device or lease, skipped\0A\00")
  llvm.mlir.global internal constant @m_head("quic dgram: check \00")
  llvm.mlir.global internal constant @m_stats(" sent/received \00")
  llvm.mlir.global internal @srv_app(dense<0> : tensor<5xi64>) {alignment = 8 : i64} : !llvm.array<5 x i64>
  llvm.mlir.global internal @cli_app(dense<0> : tensor<5xi64>) {alignment = 8 : i64} : !llvm.array<5 x i64>

  // on_established: the connection into the context (@qt_dgram).
  func.func private @established(%x: !llvm.ptr, %c: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %n = layout.load %x, @qt_dgram::@n : !llvm.ptr -> i64
    %room = arith.cmpi slt, %n, %c2 : i64
    scf.if %room {
      layout.store %c, %x, @qt_dgram::@conns[%n] : !llvm.ptr, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %x, @qt_dgram::@n : i64, !llvm.ptr
    }
    return
  }
  func.func private @closed(%x: !llvm.ptr, %c: !llvm.ptr, %code: i64, %app: i64) {
    %c1 = arith.constant 1 : i64
    layout.store %c1, %x, @qt_dgram::@closed : i64, !llvm.ptr
    return
  }

  func.func private @app_table(%t: !llvm.ptr, %ctx: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %ep = work.fn_addr @established
    %cp = work.fn_addr @closed
    layout.store %ep, %t, @quic_app::@on_established : !llvm.ptr, !llvm.ptr
    layout.store %null, %t, @quic_app::@on_readable : !llvm.ptr, !llvm.ptr
    layout.store %null, %t, @quic_app::@on_writable : !llvm.ptr, !llvm.ptr
    layout.store %cp, %t, @quic_app::@on_closed : !llvm.ptr, !llvm.ptr
    layout.store %ctx, %t, @quic_app::@ctx : !llvm.ptr, !llvm.ptr
    return
  }

  // The test certificate (test/net/tls_fixture.mlir) with ALPN "r0test".
  func.func private @server_cfg() -> !llvm.ptr {
    %c7 = arith.constant 7 : i64
    %cfg = func.call @t_tls_server_cfg() : () -> !llvm.ptr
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

  // Polls both endpoints until context x reports `want` connections or
  // ms milliseconds pass: true when it did.
  func.func private @until_conns(%sep: !llvm.ptr, %cep: !llvm.ptr, %x: !llvm.ptr, %want: i64, %ms: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %k = arith.constant 1000000 : i64
    %slice = arith.constant 1000000 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %span = arith.muli %ms, %k : i64
    %dl = arith.addi %t0, %span : i64
    %r = scf.while (%go = %c0) : (i64) -> i64 {
      %n = layout.load %x, @qt_dgram::@n : !llvm.ptr -> i64
      %have = arith.cmpi sge, %n, %want : i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %early = arith.cmpi slt, %now, %dl : i64
      %t = arith.constant true
      %nh = arith.xori %have, %t : i1
      %more = arith.andi %nh, %early : i1
      scf.condition(%more) %go : i64
    } do {
    ^bb0(%go: i64):
      func.call @quic_ep_poll(%sep, %c0) : (!llvm.ptr, i64) -> ()
      func.call @quic_ep_poll(%cep, %slice) : (!llvm.ptr, i64) -> ()
      scf.yield %go : i64
    }
    %n2 = layout.load %x, @qt_dgram::@n : !llvm.ptr -> i64
    %ok = arith.cmpi sge, %n2, %want : i64
    return %ok : i1
  }

  // Polls both endpoints until conn's receive queue yields a datagram into
  // buf (cap) or 2 s pass: its length or the last quic_conn_datagram_recv
  // result.
  func.func private @recv_wait(%sep: !llvm.ptr, %cep: !llvm.ptr, %conn: !llvm.ptr, %buf: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %eagain = arith.constant -11 : i64
    %slice = arith.constant 1000000 : i64
    %span = arith.constant 2000000000 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %dl = arith.addi %t0, %span : i64
    %r = scf.while (%v = %eagain) : (i64) -> i64 {
      %none = arith.cmpi eq, %v, %eagain : i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %early = arith.cmpi slt, %now, %dl : i64
      %more = arith.andi %none, %early : i1
      scf.condition(%more) %v : i64
    } do {
    ^bb0(%v: i64):
      func.call @quic_ep_poll(%sep, %c0) : (!llvm.ptr, i64) -> ()
      func.call @quic_ep_poll(%cep, %slice) : (!llvm.ptr, i64) -> ()
      %x = func.call @quic_conn_datagram_recv(%conn, %buf, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Check 3: one echo round trip (up to 3 tries): true when the echo
  // equals the payload.
  func.func private @echo(%sep: !llvm.ptr, %cep: !llvm.ptr, %cc: !llvm.ptr, %sc: !llvm.ptr, %buf: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c19 = arith.constant 19 : i64
    %c64 = arith.constant 64 : i64
    %z32 = arith.constant 0 : i32
    %f = arith.constant false
    %pay = llvm.mlir.addressof @payload : !llvm.ptr
    %r:2 = scf.while (%k = %c0, %ok = %f) : (i64, i1) -> (i64, i1) {
      %more = arith.cmpi slt, %k, %c3 : i64
      %t = arith.constant true
      %no = arith.xori %ok, %t : i1
      %go = arith.andi %more, %no : i1
      scf.condition(%go) %k, %ok : i64, i1
    } do {
    ^bb0(%k: i64, %ok: i1):
      %s1 = func.call @quic_conn_datagram_send(%cc, %pay, %c19) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %n1 = func.call @recv_wait(%sep, %cep, %sc, %buf, %c64) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      %got1 = arith.cmpi eq, %n1, %c19 : i64
      %n2 = scf.if %got1 -> (i64) {
        %s2 = func.call @quic_conn_datagram_send(%sc, %buf, %n1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %x = func.call @recv_wait(%sep, %cep, %cc, %buf, %c64) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %n1 : i64
      }
      %len = arith.cmpi eq, %n2, %c19 : i64
      %d = llvm.call @memcmp(%buf, %pay, %c19) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %same = arith.cmpi eq, %d, %z32 : i32
      %e = arith.andi %len, %same : i1
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1, %e : i64, i1
    }
    return %r#1 : i1
  }

  func.func private @run() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c19 = arith.constant 19 : i64
    %c32 = arith.constant 32 : i64
    %c33 = arith.constant 33 : i64
    %c34 = arith.constant 34 : i64
    %c36 = arith.constant 36 : i64
    %c64 = arith.constant 64 : i64
    %c1101 = arith.constant 1101 : i64
    %c63 = arith.constant 63 : i64
    %c64s = arith.constant 64 : i64
    %c2048 = arith.constant 2048 : i64
    %c10000 = arith.constant 10000 : i64
    %c65535 = arith.constant 65535 : i64
    %einval = arith.constant -22 : i64
    %eagain = arith.constant -11 : i64
    %emsgsize = arith.constant -90 : i64
    %csz = layout.size @qt_dgram
    %mh = llvm.mlir.addressof @m_head : !llvm.ptr
    %nl = arith.constant 10 : i8
    %pay = llvm.mlir.addressof @payload : !llvm.ptr
    %sx = llvm.call @alloc_zeroed(%csz) : (i64) -> !llvm.ptr
    %cx = llvm.call @alloc_zeroed(%csz) : (i64) -> !llvm.ptr
    %cx2 = llvm.call @alloc_zeroed(%csz) : (i64) -> !llvm.ptr
    %buf = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %app2 = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
    %sapp = llvm.mlir.addressof @srv_app : !llvm.ptr
    %capp = llvm.mlir.addressof @cli_app : !llvm.ptr
    func.call @app_table(%sapp, %sx) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @app_table(%capp, %cx) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @app_table(%app2, %cx2) : (!llvm.ptr, !llvm.ptr) -> ()
    %scfg = func.call @server_cfg() : () -> !llvm.ptr
    %ccfg = func.call @client_cfg() : () -> !llvm.ptr
    %sep = func.call @quic_ep_new(%c0, %c1, %scfg, %sapp) : (i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %cep = func.call @quic_ep_new(%c0, %c0, %ccfg, %capp) : (i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %cep2 = func.call @quic_ep_new(%c0, %c0, %ccfg, %app2) : (i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %ds = func.call @quic_ep_set_datagram(%sep, %c64s) : (!llvm.ptr, i64) -> i64
    %dc = func.call @quic_ep_set_datagram(%cep, %c65535) : (!llvm.ptr, i64) -> i64
    %addr = llvm.alloca %c32 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %me = llvm.call @net_addr4() : () -> i64
    llvm.call @ipa_set4(%addr, %me) : (!llvm.ptr, i64) -> ()
    %port = func.call @quic_ep_port(%sep) : (!llvm.ptr) -> i64
    %cc = func.call @quic_ep_connect(%cep, %addr, %port) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // 1: handshake (the client's on_established, then the server's).
    %up1 = func.call @until_conns(%sep, %cep, %cx, %c1, %c10000) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %up2 = func.call @until_conns(%sep, %cep, %sx, %c1, %c10000) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %ok1 = arith.andi %up1, %up2 : i1
    cf.cond_br %ok1, ^limits, ^done(%c1 : i64)
  ^limits:
    %i0 = arith.constant 0 : i64
    %sc = layout.load %sx, @qt_dgram::@conns[%i0] : !llvm.ptr -> !llvm.ptr
    // 2: the peers' max_datagram_frame_size.
    %pc = func.call @quic_conn_stat(%cc, %c36) : (!llvm.ptr, i64) -> i64
    %ps = func.call @quic_conn_stat(%sc, %c36) : (!llvm.ptr, i64) -> i64
    %e2a = arith.cmpi eq, %pc, %c64s : i64
    %e2b = arith.cmpi eq, %ps, %c65535 : i64
    %ok2 = arith.andi %e2a, %e2b : i1
    cf.cond_br %ok2, ^echo, ^done(%c2 : i64)
  ^echo:
    // 3: echo round trip.
    %e3 = func.call @echo(%sep, %cep, %cc, %sc, %buf) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    %sent = func.call @quic_conn_stat(%cc, %c34) : (!llvm.ptr, i64) -> i64
    %rcvd = func.call @quic_conn_stat(%sc, %c33) : (!llvm.ptr, i64) -> i64
    %e3b = arith.cmpi sge, %sent, %c1 : i64
    %e3c = arith.cmpi sge, %rcvd, %c1 : i64
    %e3bc = arith.andi %e3b, %e3c : i1
    %ok3 = arith.andi %e3, %e3bc : i1
    llvm.call @puts(%mh) : (!llvm.ptr) -> ()
    %ok3i = arith.extui %ok3 : i1 to i64
    llvm.call @putu64(%ok3i) : (i64) -> ()
    %ms = llvm.mlir.addressof @m_stats : !llvm.ptr
    llvm.call @puts(%ms) : (!llvm.ptr) -> ()
    llvm.call @putu64(%sent) : (i64) -> ()
    %sl = arith.constant 47 : i8
    llvm.call @putc(%sl) : (i8) -> ()
    llvm.call @putu64(%rcvd) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    cf.cond_br %ok3, ^sizes, ^done(%c3 : i64)
  ^sizes:
    // 4: 63 + type + length = 65 > 64; 1101 > 1100.
    %r4a = func.call @quic_conn_datagram_send(%cc, %buf, %c63) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %r4b = func.call @quic_conn_datagram_send(%sc, %buf, %c1101) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e4a = arith.cmpi eq, %r4a, %emsgsize : i64
    %e4b = arith.cmpi eq, %r4b, %emsgsize : i64
    %ok4 = arith.andi %e4a, %e4b : i1
    cf.cond_br %ok4, ^small, ^done(%c4 : i64)
  ^small:
    // 5: 19 bytes into an 8-byte buffer.
    %s5 = func.call @quic_conn_datagram_send(%cc, %pay, %c19) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %r5 = func.call @recv_wait(%sep, %cep, %sc, %buf, %c8) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %r5b = func.call @quic_conn_datagram_recv(%sc, %buf, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e5a = arith.cmpi eq, %r5, %emsgsize : i64
    %e5b = arith.cmpi eq, %r5b, %eagain : i64
    %ok5 = arith.andi %e5a, %e5b : i1
    cf.cond_br %ok5, ^plain, ^done(%c5 : i64)
  ^plain:
    // 6: a client without DATAGRAM support.
    %cc2 = func.call @quic_ep_connect(%cep2, %addr, %port) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %up6 = func.call @until_conns(%sep, %cep2, %sx, %c2, %c10000) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %i1 = arith.constant 1 : i64
    %sc2 = layout.load %sx, @qt_dgram::@conns[%i1] : !llvm.ptr -> !llvm.ptr
    %r6 = scf.if %up6 -> (i64) {
      %x = func.call @quic_conn_datagram_send(%sc2, %pay, %c19) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %ok6 = arith.cmpi eq, %r6, %einval : i64
    %res6 = arith.select %ok6, %c0, %c6 : i64
    cf.br ^done(%res6 : i64)
  ^done(%res: i64):
    func.call @quic_ep_stop(%cep2) : (!llvm.ptr) -> ()
    func.call @quic_ep_stop(%cep) : (!llvm.ptr) -> ()
    func.call @quic_ep_stop(%sep) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%ccfg) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%scfg) : (!llvm.ptr) -> ()
    llvm.call @free(%app2) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%cx2) : (!llvm.ptr) -> ()
    llvm.call @free(%cx) : (!llvm.ptr) -> ()
    llvm.call @free(%sx) : (!llvm.ptr) -> ()
    llvm.call @puts(%mh) : (!llvm.ptr) -> ()
    llvm.call @putu64(%res) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    return %res : i64
  }

  func.func @test_quic_datagram() -> i64 attributes {test.cases = "base,cpu-legacy,cpu-novex,cpu-variants,h3-client,hpet-clock,iommu,iommu-fs,lapic-oneshot,numa,overlap,packed,smt,viommu"} {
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
      %m = llvm.mlir.addressof @m_skip : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }
}
