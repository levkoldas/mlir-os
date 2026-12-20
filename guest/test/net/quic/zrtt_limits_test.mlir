// QUIC 0-RTT rejected under lowered limits (RFC 9000 §7.4.1, RFC 9001
// §4.6.2): two endpoints of this guest on loopback.  A first connection
// leaves a session ticket that allows early data under the server's default
// limits.  The server then stops accepting early data and lowers its limits
// to initial_max_data 4096, initial_max_stream_data 4096 and
// initial_max_streams_bidi 1.  The client opens four bidirectional streams
// right after connecting and sends 24 KiB + FIN on each in 0-RTT packets;
// the server rejects, so everything sent in 0-RTT (more than the new
// MAX_DATA, on more streams than the new MAX_STREAMS) must go out again in
// 1-RTT packets under the new limits: streams beyond MAX_STREAMS wait
// (STREAMS_BLOCKED), data waits for MAX_DATA / MAX_STREAM_DATA.  The server
// checks every byte's pattern and answers each stream with its byte count
// and FIN.
//
// test_quic_zrtt_lowered_limits checks (first failure returned):
//   1 first connection completed (reply received) and left a session
//   2 the second connection offered 0-RTT and sent 0-RTT packets
//   3 the 0-RTT stream data sent exceeded the new MAX_DATA (stat 31 >
//     4096) and the server's new limits were in force (1 bidi stream)
//   4 the client learned the rejection (stat 25 = 3)
//   5 STREAMS_BLOCKED sent (stat 32 >= 1)
//   6 every stream's 24 KiB arrived intact at the server, with FIN
//   7 every stream's reply (the byte count) and FIN arrived at the client
//   8 neither side closed the connection with an error
// It prints "quic: 0-RTT lowered limits ..." with the statistics.  Without a
// network device or lease it reports that and passes.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @net_pairs() -> i64
  llvm.func @dhcp_wait(i64) -> i64
  llvm.func @net_addr4() -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  func.func private @tls_config_new(i64) -> !llvm.ptr
  func.func private @tls_config_free(!llvm.ptr)
  func.func private @tls_config_set_cert(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @tls_config_set_alpn(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_config_set_verify(!llvm.ptr, i64)
  func.func private @tls_config_set_session(!llvm.ptr, !llvm.ptr)
  func.func private @t_tls_cert(!llvm.ptr) -> i64
  func.func private @t_tls_seed() -> !llvm.ptr
  func.func private @quic_ep_new(i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @quic_ep_stop(!llvm.ptr)
  func.func private @quic_ep_poll(!llvm.ptr, i64)
  func.func private @quic_ep_connect(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  func.func private @quic_ep_port(!llvm.ptr) -> i64
  func.func private @quic_ep_set_limits(!llvm.ptr, i64, i64, i64, i64) -> i64
  func.func private @quic_ep_set_early_data(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @quic_stream_open(!llvm.ptr, i64) -> i64
  func.func private @quic_stream_send(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  func.func private @quic_stream_recv(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @quic_conn_close(!llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @quic_conn_stat(!llvm.ptr, i64) -> i64
  func.func private @quic_conn_early(!llvm.ptr) -> i64
  func.func private @quic_conn_session(!llvm.ptr, !llvm.ptr) -> i64

  llvm.mlir.global internal constant @alpn("\06r0test")
  llvm.mlir.global internal constant @ectx("r0test lowered limits v1")
  llvm.mlir.global internal constant @bye("bye")
  llvm.mlir.global internal constant @m_skip("quic: no network device or lease, 0-RTT limits test skipped\0A\00")
  llvm.mlir.global internal constant @m_head("quic: 0-RTT lowered limits: 0-RTT \00")
  llvm.mlir.global internal constant @m_zp(" zrtt-pkts \00")
  llvm.mlir.global internal constant @m_rw(" rewound \00")
  llvm.mlir.global internal constant @m_sb(" streams-blocked \00")
  llvm.mlir.global internal constant @m_bl(" blocked-frames \00")
  llvm.mlir.global internal constant @m_rx(" server-bytes \00")
  llvm.mlir.global internal constant @m_rp(" replies \00")
  llvm.mlir.global internal constant @m_res(" result \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")
  llvm.mlir.global internal @srv_app(dense<0> : tensor<5xi64>) {alignment = 8 : i64} : !llvm.array<5 x i64>
  llvm.mlir.global internal @cli_app(dense<0> : tensor<5xi64>) {alignment = 8 : i64} : !llvm.array<5 x i64>

  // Per-stream slot: base + 8 * (sid >> 2).
  func.func private @slot(%sid: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %i0 = arith.shrui %sid, %c2 : i64
    %i = arith.andi %i0, %c7 : i64
    return %i : i64
  }
  func.func private @kv(%m: !llvm.ptr, %v: i64) {
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%v) : (i64) -> ()
    return
  }

  // Stream data: byte at offset o of stream sid = (7 o + 13 sid + (o >> 8))
  // mod 256.
  func.func private @pat(%sid: i64, %o: i64) -> i8 {
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c13 = arith.constant 13 : i64
    %a = arith.muli %o, %c7 : i64
    %b = arith.muli %sid, %c13 : i64
    %h = arith.shrui %o, %c8 : i64
    %s0 = arith.addi %a, %b : i64
    %s = arith.addi %s0, %h : i64
    %y = arith.trunci %s : i64 to i8
    return %y : i8
  }

  //===-- server application -----------------------------------------------===//
  // Context: @qt_zrtt_srv (guest/layout/quic_test.mlir).

  func.func private @s_established(%x: !llvm.ptr, %c: !llvm.ptr) {
    layout.store %c, %x, @qt_zrtt_srv::@conn : !llvm.ptr, !llvm.ptr
    return
  }

  // The reply: the stream's byte count (8 bytes, little endian) and FIN.
  func.func private @s_reply(%x: !llvm.ptr, %c: !llvm.ptr, %sid: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %fo_i = func.call @slot(%sid) : (i64) -> i64
    %fo = layout.addr %x, @qt_zrtt_srv::@fin[%fo_i] : !llvm.ptr
    %so_i = func.call @slot(%sid) : (i64) -> i64
    %so = layout.addr %x, @qt_zrtt_srv::@replied[%so_i] : !llvm.ptr
    %fin = llvm.load %fo : !llvm.ptr -> i64
    %sent = llvm.load %so : !llvm.ptr -> i64
    %f1 = arith.cmpi ne, %fin, %c0 : i64
    %s0 = arith.cmpi eq, %sent, %c0 : i64
    %due = arith.andi %f1, %s0 : i1
    scf.if %due {
      %ro_i = func.call @slot(%sid) : (i64) -> i64
      %ro = layout.addr %x, @qt_zrtt_srv::@rcvd[%ro_i] : !llvm.ptr
      %n = llvm.load %ro : !llvm.ptr -> i64
      %b = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      llvm.store %n, %b : i64, !llvm.ptr
      %w = func.call @quic_stream_send(%c, %sid, %b, %c8, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %all = arith.cmpi eq, %w, %c8 : i64
      scf.if %all {
        llvm.store %c1, %so : i64, !llvm.ptr
      }
    }
    return
  }

  func.func private @s_readable(%x: !llvm.ptr, %c: !llvm.ptr, %sid: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cap = arith.constant 4096 : i64
    %t = arith.constant true
    layout.store %c, %x, @qt_zrtt_srv::@conn : !llvm.ptr, !llvm.ptr
    %buf = layout.load %x, @qt_zrtt_srv::@buf : !llvm.ptr -> !llvm.ptr
    %ro_i = func.call @slot(%sid) : (i64) -> i64
    %ro = layout.addr %x, @qt_zrtt_srv::@rcvd[%ro_i] : !llvm.ptr
    %eo_i = func.call @slot(%sid) : (i64) -> i64
    %eo = layout.addr %x, @qt_zrtt_srv::@errors[%eo_i] : !llvm.ptr
    %fo_i = func.call @slot(%sid) : (i64) -> i64
    %fo = layout.addr %x, @qt_zrtt_srv::@fin[%fo_i] : !llvm.ptr
    %finp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r = scf.while (%go = %t) : (i1) -> i1 {
      scf.condition(%go) %go : i1
    } do {
    ^bb0(%g: i1):
      llvm.store %c0, %finp : i64, !llvm.ptr
      %n = func.call @quic_stream_recv(%c, %sid, %buf, %cap, %finp) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %some = arith.cmpi sgt, %n, %c0 : i64
      scf.if %some {
        %base = llvm.load %ro : !llvm.ptr -> i64
        %bad = scf.for %i = %c0 to %n step %c1 iter_args(%e = %c0) -> (i64) : i64 {
          %q = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %v = llvm.load %q : !llvm.ptr -> i8
          %off = arith.addi %base, %i : i64
          %want = func.call @pat(%sid, %off) : (i64, i64) -> i8
          %ne = arith.cmpi ne, %v, %want : i8
          %ni = arith.extui %ne : i1 to i64
          %e2 = arith.addi %e, %ni : i64
          scf.yield %e2 : i64
        }
        %errs = llvm.load %eo : !llvm.ptr -> i64
        %errs2 = arith.addi %errs, %bad : i64
        llvm.store %errs2, %eo : i64, !llvm.ptr
        %nb = arith.addi %base, %n : i64
        llvm.store %nb, %ro : i64, !llvm.ptr
      }
      %fin = llvm.load %finp : !llvm.ptr -> i64
      %gotfin = arith.cmpi ne, %fin, %c0 : i64
      scf.if %gotfin {
        llvm.store %c1, %fo : i64, !llvm.ptr
      }
      scf.yield %some : i1
    }
    func.call @s_reply(%x, %c, %sid) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }
  func.func private @s_writable(%x: !llvm.ptr, %c: !llvm.ptr, %sid: i64) {
    func.call @s_reply(%x, %c, %sid) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }
  func.func private @s_closed(%x: !llvm.ptr, %c: !llvm.ptr, %code: i64, %app: i64) {
    %c1 = arith.constant 1 : i64
    layout.store %c1, %x, @qt_zrtt_srv::@closed : i64, !llvm.ptr
    layout.store %code, %x, @qt_zrtt_srv::@close_code : i64, !llvm.ptr
    layout.store %app, %x, @qt_zrtt_srv::@close_app : i64, !llvm.ptr
    return
  }

  //===-- client application -----------------------------------------------===//
  // Context: @qt_zrtt_cli (guest/layout/quic_test.mlir).

  // Sends what the stream still has to send (pattern, FIN with the last
  // byte), as far as the send buffer takes it.
  func.func private @c_fill(%x: !llvm.ptr, %c: !llvm.ptr, %sid: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %chunk = arith.constant 4096 : i64
    %t = arith.constant true
    %buf = layout.load %x, @qt_zrtt_cli::@buf : !llvm.ptr -> !llvm.ptr
    %total = layout.load %x, @qt_zrtt_cli::@per_stream : !llvm.ptr -> i64
    %ao_i = func.call @slot(%sid) : (i64) -> i64
    %ao = layout.addr %x, @qt_zrtt_cli::@accepted[%ao_i] : !llvm.ptr
    %r = scf.while (%go = %t) : (i1) -> i1 {
      scf.condition(%go) %go : i1
    } do {
    ^bb0(%g: i1):
      %sent = llvm.load %ao : !llvm.ptr -> i64
      %left = arith.subi %total, %sent : i64
      %more = arith.cmpi sgt, %left, %c0 : i64
      %cont = scf.if %more -> (i1) {
        %n = arith.minsi %left, %chunk : i64
        scf.for %i = %c0 to %n step %c1 : i64 {
          %off = arith.addi %sent, %i : i64
          %v = func.call @pat(%sid, %off) : (i64, i64) -> i8
          %q = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %v, %q : i8, !llvm.ptr
        }
        %last = arith.cmpi eq, %n, %left : i64
        %fin = arith.extui %last : i1 to i64
        %w = func.call @quic_stream_send(%c, %sid, %buf, %n, %fin) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %acc = arith.cmpi sgt, %w, %c0 : i64
        scf.if %acc {
          %s2 = arith.addi %sent, %w : i64
          llvm.store %s2, %ao : i64, !llvm.ptr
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

  // Opens the streams and starts sending (once): right after connecting
  // with 0-RTT keys, or at establishment.
  func.func private @c_start(%x: !llvm.ptr, %c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    layout.store %c, %x, @qt_zrtt_cli::@conn : !llvm.ptr, !llvm.ptr
    %started = layout.load %x, @qt_zrtt_cli::@started : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %started, %c0 : i64
    scf.if %fresh {
      layout.store %c1, %x, @qt_zrtt_cli::@started : i64, !llvm.ptr
      %n = layout.load %x, @qt_zrtt_cli::@nstreams : !llvm.ptr -> i64
      scf.for %i = %c0 to %n step %c1 : i64 {
        %sid = func.call @quic_stream_open(%c, %c1) : (!llvm.ptr, i64) -> i64
        layout.store %sid, %x, @qt_zrtt_cli::@sid[%i] : i64, !llvm.ptr
        %ok = arith.cmpi sge, %sid, %c0 : i64
        scf.if %ok {
          func.call @c_fill(%x, %c, %sid) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        }
      }
    }
    return
  }
  func.func private @c_established(%x: !llvm.ptr, %c: !llvm.ptr) {
    func.call @c_start(%x, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }
  func.func private @c_writable(%x: !llvm.ptr, %c: !llvm.ptr, %sid: i64) {
    func.call @c_fill(%x, %c, %sid) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }
  func.func private @c_readable(%x: !llvm.ptr, %c: !llvm.ptr, %sid: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %t = arith.constant true
    %si = func.call @slot(%sid) : (i64) -> i64
    %go = layout.addr %x, @qt_zrtt_cli::@reply_read[%si] : !llvm.ptr
    %fo = layout.addr %x, @qt_zrtt_cli::@reply_fin[%si] : !llvm.ptr
    %finp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r = scf.while (%again = %t) : (i1) -> i1 {
      scf.condition(%again) %again : i1
    } do {
    ^bb0(%g: i1):
      %got = llvm.load %go : !llvm.ptr -> i64
      %room0 = arith.subi %c8, %got : i64
      %room = arith.maxsi %room0, %c1 : i64
      %dst = layout.addr %x, @qt_zrtt_cli::@reply[%si] : !llvm.ptr
      %full = arith.cmpi sge, %got, %c8 : i64
      %tmp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %into0 = llvm.getelementptr %dst[%got] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %into = arith.select %full, %tmp, %into0 : !llvm.ptr
      llvm.store %c0, %finp : i64, !llvm.ptr
      %n = func.call @quic_stream_recv(%c, %sid, %into, %room, %finp) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %some = arith.cmpi sgt, %n, %c0 : i64
      scf.if %some {
        %g2 = arith.addi %got, %n : i64
        llvm.store %g2, %go : i64, !llvm.ptr
      }
      %fin = llvm.load %finp : !llvm.ptr -> i64
      %gotfin = arith.cmpi ne, %fin, %c0 : i64
      scf.if %gotfin {
        llvm.store %c1, %fo : i64, !llvm.ptr
      }
      scf.yield %some : i1
    }
    return
  }
  func.func private @c_closed(%x: !llvm.ptr, %c: !llvm.ptr, %code: i64, %app: i64) {
    %c1 = arith.constant 1 : i64
    layout.store %c1, %x, @qt_zrtt_cli::@closed : i64, !llvm.ptr
    layout.store %code, %x, @qt_zrtt_cli::@close_code : i64, !llvm.ptr
    layout.store %app, %x, @qt_zrtt_cli::@close_app : i64, !llvm.ptr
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

  // Contexts: server and client for `n` streams of `bytes` each.
  func.func private @mk_ctx(%n: i64, %bytes: i64) -> (!llvm.ptr, !llvm.ptr) {
    %ssz = layout.size @qt_zrtt_srv
    %csz = layout.size @qt_zrtt_cli
    %cap = arith.constant 4096 : i64
    %sx = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %cx = llvm.call @alloc_zeroed(%csz) : (i64) -> !llvm.ptr
    %sb = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %cb = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    layout.store %sb, %sx, @qt_zrtt_srv::@buf : !llvm.ptr, !llvm.ptr
    layout.store %cb, %cx, @qt_zrtt_cli::@buf : !llvm.ptr, !llvm.ptr
    layout.store %n, %cx, @qt_zrtt_cli::@nstreams : i64, !llvm.ptr
    layout.store %bytes, %cx, @qt_zrtt_cli::@per_stream : i64, !llvm.ptr
    return %sx, %cx : !llvm.ptr, !llvm.ptr
  }
  func.func private @free_ctx(%sx: !llvm.ptr, %cx: !llvm.ptr) {
    %sb = layout.load %sx, @qt_zrtt_srv::@buf : !llvm.ptr -> !llvm.ptr
    %cb = layout.load %cx, @qt_zrtt_cli::@buf : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%sb) : (!llvm.ptr) -> ()
    llvm.call @free(%cb) : (!llvm.ptr) -> ()
    llvm.call @free(%sx) : (!llvm.ptr) -> ()
    llvm.call @free(%cx) : (!llvm.ptr) -> ()
    return
  }

  // Replies (with FIN) received on all n streams.
  func.func private @all_replies(%cx: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t = arith.constant true
    %n = layout.load %cx, @qt_zrtt_cli::@nstreams : !llvm.ptr -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %t) -> (i1) : i64 {
      %f = layout.load %cx, @qt_zrtt_cli::@reply_fin[%i] : !llvm.ptr -> i64
      %ok = arith.cmpi ne, %f, %c0 : i64
      %a2 = arith.andi %a, %ok : i1
      scf.yield %a2 : i1
    }
    return %r : i1
  }

  // Polls both endpoints until every reply arrived, the client's
  // connection closed or 30 s passed.
  func.func private @drive(%sep: !llvm.ptr, %cep: !llvm.ptr, %cx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %ms = arith.constant 1000000 : i64
    %limit = arith.constant 30000000000 : i64
    %t = arith.constant true
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %dl = arith.addi %t0, %limit : i64
    scf.while : () -> () {
      %now = llvm.call @monotonic_ns() : () -> i64
      %early = arith.cmpi slt, %now, %dl : i64
      %done = func.call @all_replies(%cx) : (!llvm.ptr) -> i1
      %cl = layout.load %cx, @qt_zrtt_cli::@closed : !llvm.ptr -> i64
      %open = arith.cmpi eq, %cl, %c0 : i64
      %nd = arith.xori %done, %t : i1
      %g0 = arith.andi %early, %open : i1
      %go = arith.andi %g0, %nd : i1
      scf.condition(%go)
    } do {
      func.call @quic_ep_poll(%sep, %c0) : (!llvm.ptr, i64) -> ()
      func.call @quic_ep_poll(%cep, %ms) : (!llvm.ptr, i64) -> ()
      scf.yield
    }
    return
  }

  // Closes the client's connection and polls until both sides reported
  // on_closed (at most 5 s).
  func.func private @close_wait(%sep: !llvm.ptr, %cep: !llvm.ptr, %sx: !llvm.ptr, %cx: !llvm.ptr, %conn: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %ms = arith.constant 1000000 : i64
    %t = arith.constant true
    %cl = layout.load %cx, @qt_zrtt_cli::@closed : !llvm.ptr -> i64
    %open = arith.cmpi eq, %cl, %c0 : i64
    scf.if %open {
      %why = llvm.mlir.addressof @bye : !llvm.ptr
      func.call @quic_conn_close(%conn, %c0, %why, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %five = arith.constant 5000000000 : i64
    %dl = arith.addi %t0, %five : i64
    scf.while : () -> () {
      %now = llvm.call @monotonic_ns() : () -> i64
      %early = arith.cmpi slt, %now, %dl : i64
      %sc = layout.load %sx, @qt_zrtt_srv::@closed : !llvm.ptr -> i64
      %cc = layout.load %cx, @qt_zrtt_cli::@closed : !llvm.ptr -> i64
      %sd = arith.cmpi ne, %sc, %c0 : i64
      %cd = arith.cmpi ne, %cc, %c0 : i64
      %both = arith.andi %sd, %cd : i1
      %nb = arith.xori %both, %t : i1
      %go = arith.andi %early, %nb : i1
      scf.condition(%go)
    } do {
      func.call @quic_ep_poll(%sep, %c0) : (!llvm.ptr, i64) -> ()
      func.call @quic_ep_poll(%cep, %ms) : (!llvm.ptr, i64) -> ()
      scf.yield
    }
    return
  }

  func.func @test_quic_zrtt_lowered_limits() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c2048 = arith.constant 2048 : i64
    %k4096 = arith.constant 4096 : i64
    %per = arith.constant 24576 : i64
    %t = arith.constant true
    %ready = func.call @ready() : () -> i1
    cf.cond_br %ready, ^go, ^skip
  ^skip:
    %m = llvm.mlir.addressof @m_skip : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    return %c0 : i64
  ^go:
    %sapp = llvm.mlir.addressof @srv_app : !llvm.ptr
    %capp = llvm.mlir.addressof @cli_app : !llvm.ptr
    %scfg = func.call @server_cfg() : () -> !llvm.ptr
    %ccfg = func.call @client_cfg() : () -> !llvm.ptr
    %sep = func.call @quic_ep_new(%c0, %c1, %scfg, %sapp) : (i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %cep = func.call @quic_ep_new(%c0, %c0, %ccfg, %capp) : (i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %ectx = llvm.mlir.addressof @ectx : !llvm.ptr
    %elen = arith.constant 24 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %e1 = func.call @quic_ep_set_early_data(%sep, %c1, %ectx, %elen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e2 = func.call @quic_ep_set_early_data(%cep, %c1, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %addr = llvm.alloca %c32 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %me = llvm.call @net_addr4() : () -> i64
    llvm.call @ipa_set4(%addr, %me) : (!llvm.ptr, i64) -> ()
    %port = func.call @quic_ep_port(%sep) : (!llvm.ptr) -> i64
    // First connection: one stream, the session ticket.
    %p1:2 = func.call @mk_ctx(%c1, %k4096) : (i64, i64) -> (!llvm.ptr, !llvm.ptr)
    func.call @app_table(%sapp, %t, %p1#0) : (!llvm.ptr, i1, !llvm.ptr) -> ()
    %f = arith.constant false
    func.call @app_table(%capp, %f, %p1#1) : (!llvm.ptr, i1, !llvm.ptr) -> ()
    %a1 = func.call @quic_ep_connect(%cep, %addr, %port) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    func.call @drive(%sep, %cep, %p1#1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %first = func.call @all_replies(%p1#1) : (!llvm.ptr) -> i1
    %sess = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %g = func.call @quic_conn_session(%a1, %sess) : (!llvm.ptr, !llvm.ptr) -> i64
    func.call @close_wait(%sep, %cep, %p1#0, %p1#1, %a1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %gok = arith.cmpi eq, %g, %c0 : i64
    %ok1 = arith.andi %first, %gok : i1
    %r1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    func.call @tls_config_set_session(%ccfg, %sess) : (!llvm.ptr, !llvm.ptr) -> ()
    // The server rejects early data and lowers its limits.
    %e3 = func.call @quic_ep_set_early_data(%sep, %c0, %ectx, %elen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %l = func.call @quic_ep_set_limits(%sep, %k4096, %k4096, %c1, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    // Second connection: four streams of 24 KiB started in 0-RTT.
    %p2:2 = func.call @mk_ctx(%c4, %per) : (i64, i64) -> (!llvm.ptr, !llvm.ptr)
    func.call @app_table(%sapp, %t, %p2#0) : (!llvm.ptr, i1, !llvm.ptr) -> ()
    func.call @app_table(%capp, %f, %p2#1) : (!llvm.ptr, i1, !llvm.ptr) -> ()
    %conn = func.call @quic_ep_connect(%cep, %addr, %port) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %z0 = func.call @quic_conn_early(%conn) : (!llvm.ptr) -> i64
    %offered = arith.cmpi eq, %z0, %c1 : i64
    scf.if %offered {
      func.call @c_start(%p2#1, %conn) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @quic_ep_poll(%cep, %c0) : (!llvm.ptr, i64) -> ()
    }
    func.call @drive(%sep, %cep, %p2#1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %k7 = arith.constant 7 : i64
    %k25 = arith.constant 25 : i64
    %k26 = arith.constant 26 : i64
    %k31 = arith.constant 31 : i64
    %k32 = arith.constant 32 : i64
    %zst = func.call @quic_conn_stat(%conn, %k25) : (!llvm.ptr, i64) -> i64
    %zp = func.call @quic_conn_stat(%conn, %k26) : (!llvm.ptr, i64) -> i64
    %rw = func.call @quic_conn_stat(%conn, %k31) : (!llvm.ptr, i64) -> i64
    %sb = func.call @quic_conn_stat(%conn, %k32) : (!llvm.ptr, i64) -> i64
    %bl = func.call @quic_conn_stat(%conn, %k7) : (!llvm.ptr, i64) -> i64
    %sc = layout.load %p2#0, @qt_zrtt_srv::@conn : !llvm.ptr -> !llvm.ptr
    // 2: 0-RTT offered and sent.
    %zs = arith.cmpi sgt, %zp, %c0 : i64
    %ok2 = arith.andi %offered, %zs : i1
    %r2 = func.call @t_expect(%r1, %ok2, %c2) : (i64, i1, i64) -> i64
    // 3: more 0-RTT stream data than the new MAX_DATA allows.
    %ok3 = arith.cmpi sgt, %rw, %k4096 : i64
    %r3 = func.call @t_expect(%r2, %ok3, %c3) : (i64, i1, i64) -> i64
    // 4: rejection seen.
    %ok4 = arith.cmpi eq, %zst, %c3 : i64
    %r4 = func.call @t_expect(%r3, %ok4, %c4) : (i64, i1, i64) -> i64
    // 5: STREAMS_BLOCKED sent.
    %ok5 = arith.cmpi sge, %sb, %c1 : i64
    %c5 = arith.constant 5 : i64
    %r5 = func.call @t_expect(%r4, %ok5, %c5) : (i64, i1, i64) -> i64
    // 6: the server got every stream intact; 7: the client every reply.
    %ck:4 = scf.for %i = %c0 to %c4 step %c1 iter_args(%a6 = %t, %a7 = %t, %rx = %c0, %rp = %c0) -> (i1, i1, i64, i64) : i64 {
      %n = layout.load %p2#0, @qt_zrtt_srv::@rcvd[%i] : !llvm.ptr -> i64
      %e = layout.load %p2#0, @qt_zrtt_srv::@errors[%i] : !llvm.ptr -> i64
      %fin = layout.load %p2#0, @qt_zrtt_srv::@fin[%i] : !llvm.ptr -> i64
      %b1 = arith.cmpi eq, %n, %per : i64
      %b2 = arith.cmpi eq, %e, %c0 : i64
      %b3 = arith.cmpi ne, %fin, %c0 : i64
      %b12 = arith.andi %b1, %b2 : i1
      %b123 = arith.andi %b12, %b3 : i1
      %v = layout.load %p2#1, @qt_zrtt_cli::@reply[%i] : !llvm.ptr -> i64
      %vg = layout.load %p2#1, @qt_zrtt_cli::@reply_read[%i] : !llvm.ptr -> i64
      %d1 = arith.cmpi eq, %v, %per : i64
      %d2 = arith.cmpi eq, %vg, %c8 : i64
      %d12 = arith.andi %d1, %d2 : i1
      %a6n = arith.andi %a6, %b123 : i1
      %a7n = arith.andi %a7, %d12 : i1
      %rxn = arith.addi %rx, %n : i64
      %one = arith.extui %d12 : i1 to i64
      %rpn = arith.addi %rp, %one : i64
      scf.yield %a6n, %a7n, %rxn, %rpn : i1, i1, i64, i64
    }
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %r6 = func.call @t_expect(%r5, %ck#0, %c6) : (i64, i1, i64) -> i64
    %all = func.call @all_replies(%p2#1) : (!llvm.ptr) -> i1
    %ok7 = arith.andi %ck#1, %all : i1
    %r7 = func.call @t_expect(%r6, %ok7, %c7) : (i64, i1, i64) -> i64
    // 8: no error close on either side.
    %ccl = layout.load %p2#1, @qt_zrtt_cli::@closed : !llvm.ptr -> i64
    %scl = layout.load %p2#0, @qt_zrtt_srv::@closed : !llvm.ptr -> i64
    %copen = arith.cmpi eq, %ccl, %c0 : i64
    %sopen = arith.cmpi eq, %scl, %c0 : i64
    %ok8 = arith.andi %copen, %sopen : i1
    %r8 = func.call @t_expect(%r7, %ok8, %c8) : (i64, i1, i64) -> i64
    %mh = llvm.mlir.addressof @m_head : !llvm.ptr
    func.call @kv(%mh, %zst) : (!llvm.ptr, i64) -> ()
    %mz = llvm.mlir.addressof @m_zp : !llvm.ptr
    func.call @kv(%mz, %zp) : (!llvm.ptr, i64) -> ()
    %mr = llvm.mlir.addressof @m_rw : !llvm.ptr
    func.call @kv(%mr, %rw) : (!llvm.ptr, i64) -> ()
    %ms = llvm.mlir.addressof @m_sb : !llvm.ptr
    func.call @kv(%ms, %sb) : (!llvm.ptr, i64) -> ()
    %mb = llvm.mlir.addressof @m_bl : !llvm.ptr
    func.call @kv(%mb, %bl) : (!llvm.ptr, i64) -> ()
    %mx = llvm.mlir.addressof @m_rx : !llvm.ptr
    func.call @kv(%mx, %ck#2) : (!llvm.ptr, i64) -> ()
    %mp = llvm.mlir.addressof @m_rp : !llvm.ptr
    func.call @kv(%mp, %ck#3) : (!llvm.ptr, i64) -> ()
    %mres = llvm.mlir.addressof @m_res : !llvm.ptr
    func.call @kv(%mres, %r8) : (!llvm.ptr, i64) -> ()
    %mn = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    func.call @close_wait(%sep, %cep, %p2#0, %p2#1, %conn) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    func.call @quic_ep_stop(%cep) : (!llvm.ptr) -> ()
    func.call @quic_ep_stop(%sep) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%scfg) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%ccfg) : (!llvm.ptr) -> ()
    llvm.call @free(%sess) : (!llvm.ptr) -> ()
    func.call @free_ctx(%p1#0, %p1#1) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @free_ctx(%p2#0, %p2#1) : (!llvm.ptr, !llvm.ptr) -> ()
    return %r8 : i64
  }
}
