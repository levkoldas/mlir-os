// QUIC endpoint shards (net/quic/endpoint.mlir) over UDP to our own
// address (needs a network device with a DHCP lease, like conn_test.mlir;
// skipped otherwise).
//
// test_quic_shards  a started server endpoint (one shard per CPU, at least
//   two) serves 12 client connections at once: 8 from a client endpoint
//   the test task polls and 4 from a started client endpoint (placed on
//   its shards, least loaded first).  Every connection sends 8 KiB on a
//   bidirectional stream with FIN and checks the echo byte for byte, then
//   closes.  Checks: all 12 echoes completed and none was corrupt; the
//   server's connections landed on at least two shards; every server
//   callback ran on its shard's task; a shard other than 0 received
//   datagrams through its mailbox (routed by connection ID in the
//   receive callbacks) and processed datagrams; the started client placed its
//   connections on at least two shards; with early data enabled, no server
//   connection's TLS configuration shares the endpoint's 0-RTT context
//   (which the endpoint frees when the context is replaced).
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @sched_current() -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @net_pairs() -> i64
  llvm.func @dhcp_wait(i64) -> i64
  llvm.func @net_addr4() -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @t_skip(!llvm.ptr) -> i64
  func.func private @tls_config_new(i64) -> !llvm.ptr
  func.func private @tls_config_free(!llvm.ptr)
  func.func private @tls_config_set_cert(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @tls_config_set_alpn(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_config_set_verify(!llvm.ptr, i64)
  func.func private @t_tls_cert(!llvm.ptr) -> i64
  func.func private @t_tls_seed() -> !llvm.ptr
  func.func private @quic_ep_new(i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @quic_ep_start(!llvm.ptr) -> i64
  func.func private @quic_ep_set_early_data(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @quic_ep_stop(!llvm.ptr)
  func.func private @quic_ep_poll(!llvm.ptr, i64)
  func.func private @quic_ep_connect(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  func.func private @quic_ep_port(!llvm.ptr) -> i64
  func.func private @quic_ep_stat(!llvm.ptr, i64) -> i64
  func.func private @quic_ep_shard_stat(!llvm.ptr, i64, i64) -> i64
  func.func private @quic_conn_stat(!llvm.ptr, i64) -> i64
  func.func private @quic_conn_set_app(!llvm.ptr, !llvm.ptr)
  func.func private @quic_conn_app(!llvm.ptr) -> !llvm.ptr
  func.func private @quic_conn_close(!llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @quic_stream_open(!llvm.ptr, i64) -> i64
  func.func private @quic_stream_send(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  func.func private @quic_stream_recv(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.mlir.global internal constant @alpn("\06r0test")
  llvm.mlir.global internal constant @m_skip("quic shards: no network device or lease\00")
  llvm.mlir.global internal constant @m_head("quic shards: \00")
  llvm.mlir.global internal constant @m_done(" done \00")
  llvm.mlir.global internal constant @m_seen(" server shard mask \00")
  llvm.mlir.global internal constant @m_shard("\0Aquic shard \00")
  llvm.mlir.global internal constant @m_kv(" \00")
  llvm.mlir.global internal @srv_app(dense<0> : tensor<5xi64>) {alignment = 8 : i64} : !llvm.array<5 x i64>
  llvm.mlir.global internal @cli_app(dense<0> : tensor<5xi64>) {alignment = 8 : i64} : !llvm.array<5 x i64>

  // Message byte i of a connection with seed s.
  func.func private @pat(%i: i64, %s: i64) -> i8 {
    %c7 = arith.constant 7 : i64
    %a = arith.muli %i, %c7 : i64
    %b = arith.addi %a, %s : i64
    %v = arith.trunci %b : i64 to i8
    return %v : i8
  }
  func.func private @bump(%p: !llvm.ptr, %d: i64) {
    %o = llvm.atomicrmw add %p, %d monotonic : !llvm.ptr, i64
    return
  }

  //===-- server: echo, recording shard and CPU ----------------------------===//

  func.func private @s_record(%x: !llvm.ptr, %c: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %ep = layout.load %x, @qt_shard_srv::@ep : !llvm.ptr -> !llvm.ptr
    %k38 = arith.constant 38 : i64
    %idx = func.call @quic_conn_stat(%c, %k38) : (!llvm.ptr, i64) -> i64
    %bit = arith.shli %c1, %idx : i64
    %sp = layout.addr %x, @qt_shard_srv::@seen : !llvm.ptr
    %o = llvm.atomicrmw _or %sp, %bit monotonic : !llvm.ptr, i64
    // Shards are tasks started near their CPU, not pinned: the
    // invariant is that only the shard's own task touches its
    // connections.
    %sh = layout.load %ep, @quic_endpoint::@shards[%idx] : !llvm.ptr -> !llvm.ptr
    %task = layout.load %sh, @quic_shard::@task : !llvm.ptr -> !llvm.ptr
    %cur = llvm.call @sched_current() : () -> !llvm.ptr
    %off = llvm.icmp "ne" %task, %cur : !llvm.ptr
    scf.if %off {
      %bp = layout.addr %x, @qt_shard_srv::@cpu_bad : !llvm.ptr
      func.call @bump(%bp, %c1) : (!llvm.ptr, i64) -> ()
    }
    %cp = layout.addr %x, @qt_shard_srv::@calls : !llvm.ptr
    func.call @bump(%cp, %c1) : (!llvm.ptr, i64) -> ()
    return
  }
  func.func private @s_established(%x: !llvm.ptr, %c: !llvm.ptr) {
    func.call @s_record(%x, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    // The connection's TLS configuration must own its 0-RTT context: the
    // endpoint frees its own when it is replaced (quic_ep_set_early_data).
    %ep = layout.load %x, @qt_shard_srv::@ep : !llvm.ptr -> !llvm.ptr
    %ectx = layout.load %ep, @quic_endpoint::@zrtt_ctx : !llvm.ptr -> !llvm.ptr
    %cfg = layout.load %c, @quic_conn::@tls_cfg : !llvm.ptr -> !llvm.ptr
    %cctx = layout.load %cfg, @tls_config::@early_ctx : !llvm.ptr -> !llvm.ptr
    %same = llvm.icmp "eq" %ectx, %cctx : !llvm.ptr
    scf.if %same {
      %one = arith.constant 1 : i64
      %p = layout.addr %x, @qt_shard_srv::@shared_ctx : !llvm.ptr
      func.call @bump(%p, %one) : (!llvm.ptr, i64) -> ()
    }
    return
  }
  func.func private @s_readable(%x: !llvm.ptr, %c: !llvm.ptr, %sid: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cap = arith.constant 4096 : i64
    func.call @s_record(%x, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    %buf = llvm.alloca %cap x i8 : (i64) -> !llvm.ptr
    %finp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %finp : i64, !llvm.ptr
    %t = arith.constant true
    %r = scf.while (%go = %t) : (i1) -> i1 {
      scf.condition(%go) %go : i1
    } do {
    ^bb0(%g: i1):
      %n = func.call @quic_stream_recv(%c, %sid, %buf, %cap, %finp) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %some = arith.cmpi sgt, %n, %c0 : i64
      scf.if %some {
        // 8 KiB per stream fit the 256 KiB send buffer.
        %w = func.call @quic_stream_send(%c, %sid, %buf, %n, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      }
      scf.yield %some : i1
    }
    %fin = llvm.load %finp : !llvm.ptr -> i64
    %gotfin = arith.cmpi ne, %fin, %c0 : i64
    scf.if %gotfin {
      %w = func.call @quic_stream_send(%c, %sid, %buf, %c0, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    }
    return
  }
  func.func private @s_writable(%x: !llvm.ptr, %c: !llvm.ptr, %sid: i64) {
    return
  }
  func.func private @s_closed(%x: !llvm.ptr, %c: !llvm.ptr, %code: i64, %app: i64) {
    return
  }

  //===-- clients: 8 KiB each, echo checked ---------------------------------===//

  func.func private @c_established(%x: !llvm.ptr, %c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c255 = arith.constant 255 : i64
    %len = arith.constant 8192 : i64
    %csz = layout.size @qt_shard_cli
    %y = llvm.call @alloc_zeroed(%csz) : (i64) -> !llvm.ptr
    func.call @quic_conn_set_app(%c, %y) : (!llvm.ptr, !llvm.ptr) -> ()
    %ci = llvm.ptrtoint %c : !llvm.ptr to i64
    %s0 = arith.shrui %ci, %c4 : i64
    %seed = arith.andi %s0, %c255 : i64
    layout.store %seed, %y, @qt_shard_cli::@seed : i64, !llvm.ptr
    %sid = func.call @quic_stream_open(%c, %c1) : (!llvm.ptr, i64) -> i64
    // 8 KiB is the whole frame budget; the payload lives on the heap.
    %buf = llvm.call @alloc(%len) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %len step %c1 : i64 {
      %v = func.call @pat(%i, %seed) : (i64, i64) -> i8
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %v, %p : i8, !llvm.ptr
    }
    %w = func.call @quic_stream_send(%c, %sid, %buf, %len, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %all = arith.cmpi eq, %w, %len : i64
    scf.if %all {
    } else {
      %bp = layout.addr %x, @qt_shard_cstate::@bad : !llvm.ptr
      func.call @bump(%bp, %c1) : (!llvm.ptr, i64) -> ()
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return
  }
  func.func private @c_readable(%x: !llvm.ptr, %c: !llvm.ptr, %sid: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cap = arith.constant 4096 : i64
    %len = arith.constant 8192 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %y = func.call @quic_conn_app(%c) : (!llvm.ptr) -> !llvm.ptr
    %noy = llvm.icmp "eq" %y, %null : !llvm.ptr
    cf.cond_br %noy, ^ret, ^read
  ^read:
    %seed = layout.load %y, @qt_shard_cli::@seed : !llvm.ptr -> i64
    %buf = llvm.alloca %cap x i8 : (i64) -> !llvm.ptr
    %finp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %finp : i64, !llvm.ptr
    %t = arith.constant true
    %r = scf.while (%go = %t) : (i1) -> i1 {
      scf.condition(%go) %go : i1
    } do {
    ^bb0(%g: i1):
      %n = func.call @quic_stream_recv(%c, %sid, %buf, %cap, %finp) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %some = arith.cmpi sgt, %n, %c0 : i64
      scf.if %some {
        %rx = layout.load %y, @qt_shard_cli::@rx : !llvm.ptr -> i64
        %bad = scf.for %i = %c0 to %n step %c1 iter_args(%b = %c0) -> (i64) : i64 {
          %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %v = llvm.load %p : !llvm.ptr -> i8
          %at = arith.addi %rx, %i : i64
          %e = func.call @pat(%at, %seed) : (i64, i64) -> i8
          %ne = arith.cmpi ne, %v, %e : i8
          %ni = arith.extui %ne : i1 to i64
          %b2 = arith.addi %b, %ni : i64
          scf.yield %b2 : i64
        }
        %mm = layout.load %y, @qt_shard_cli::@mism : !llvm.ptr -> i64
        %mm2 = arith.addi %mm, %bad : i64
        layout.store %mm2, %y, @qt_shard_cli::@mism : i64, !llvm.ptr
        %rx2 = arith.addi %rx, %n : i64
        layout.store %rx2, %y, @qt_shard_cli::@rx : i64, !llvm.ptr
      }
      scf.yield %some : i1
    }
    %fin = llvm.load %finp : !llvm.ptr -> i64
    %gotfin = arith.cmpi ne, %fin, %c0 : i64
    cf.cond_br %gotfin, ^end, ^ret
  ^end:
    %rx = layout.load %y, @qt_shard_cli::@rx : !llvm.ptr -> i64
    %mm = layout.load %y, @qt_shard_cli::@mism : !llvm.ptr -> i64
    %full = arith.cmpi eq, %rx, %len : i64
    %clean = arith.cmpi eq, %mm, %c0 : i64
    %ok = arith.andi %full, %clean : i1
    %dp = layout.addr %x, @qt_shard_cstate::@done : !llvm.ptr
    %bp = layout.addr %x, @qt_shard_cstate::@bad : !llvm.ptr
    %which = llvm.select %ok, %dp, %bp : i1, !llvm.ptr
    func.call @bump(%which, %c1) : (!llvm.ptr, i64) -> ()
    func.call @quic_conn_close(%c, %c0, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    cf.br ^ret
  ^ret:
    return
  }
  func.func private @c_writable(%x: !llvm.ptr, %c: !llvm.ptr, %sid: i64) {
    return
  }
  func.func private @c_closed(%x: !llvm.ptr, %c: !llvm.ptr, %code: i64, %app: i64) {
    %null = llvm.mlir.zero : !llvm.ptr
    %y = func.call @quic_conn_app(%c) : (!llvm.ptr) -> !llvm.ptr
    %has = llvm.icmp "ne" %y, %null : !llvm.ptr
    scf.if %has {
      func.call @quic_conn_set_app(%c, %null) : (!llvm.ptr, !llvm.ptr) -> ()
      llvm.call @free(%y) : (!llvm.ptr) -> ()
    }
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

  // Shards of ep with stat k > 0.
  func.func private @shards_with(%ep: !llvm.ptr, %k: i64, %from: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %n = func.call @quic_ep_stat(%ep, %c16) : (!llvm.ptr, i64) -> i64
    %r = scf.for %i = %from to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %v = func.call @quic_ep_shard_stat(%ep, %i, %k) : (!llvm.ptr, i64, i64) -> i64
      %pos = arith.cmpi sgt, %v, %c0 : i64
      %pi = arith.extui %pos : i1 to i64
      %a2 = arith.addi %a, %pi : i64
      scf.yield %a2 : i64
    }
    return %r : i64
  }

  // "quic shard i placed=.. dgrams=.. handed=.. cpu=.." of ep's shards.
  func.func private @report(%ep: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %n = func.call @quic_ep_stat(%ep, %c16) : (!llvm.ptr, i64) -> i64
    %ms = llvm.mlir.addressof @m_shard : !llvm.ptr
    %kv = llvm.mlir.addressof @m_kv : !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      llvm.call @puts(%ms) : (!llvm.ptr) -> ()
      llvm.call @putu64(%i) : (i64) -> ()
      %c8 = arith.constant 8 : i64
      scf.for %k = %c1 to %c8 step %c1 : i64 {
        llvm.call @puts(%kv) : (!llvm.ptr) -> ()
        %v = func.call @quic_ep_shard_stat(%ep, %i, %k) : (!llvm.ptr, i64, i64) -> i64
        llvm.call @putu64(%v) : (i64) -> ()
      }
    }
    return
  }

  func.func private @run() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %ms = arith.constant 1000000 : i64
    %total = arith.constant 12 : i64
    %t = arith.constant true
    %f = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %ssz = layout.size @qt_shard_srv
    %csz = layout.size @qt_shard_cstate
    %sx = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %cx = llvm.call @alloc_zeroed(%csz) : (i64) -> !llvm.ptr
    %sapp = llvm.mlir.addressof @srv_app : !llvm.ptr
    %capp = llvm.mlir.addressof @cli_app : !llvm.ptr
    func.call @app_table(%sapp, %t, %sx) : (!llvm.ptr, i1, !llvm.ptr) -> ()
    func.call @app_table(%capp, %f, %cx) : (!llvm.ptr, i1, !llvm.ptr) -> ()
    %scfg = func.call @server_cfg() : () -> !llvm.ptr
    %ccfg = func.call @client_cfg() : () -> !llvm.ptr
    %sep = func.call @quic_ep_new(%c0, %c1, %scfg, %sapp) : (i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    layout.store %sep, %sx, @qt_shard_srv::@ep : !llvm.ptr, !llvm.ptr
    %alpn0 = llvm.mlir.addressof @alpn : !llvm.ptr
    %c7e = arith.constant 7 : i64
    %ed = func.call @quic_ep_set_early_data(%sep, %c1, %alpn0, %c7e) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ss = func.call @quic_ep_start(%sep) : (!llvm.ptr) -> i64
    %a0 = func.call @t_expect_eq(%c0, %ss, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %nsh = func.call @quic_ep_stat(%sep, %c16) : (!llvm.ptr, i64) -> i64
    %multi = arith.cmpi sge, %nsh, %c2 : i64
    %a1 = func.call @t_expect(%a0, %multi, %c2) : (i64, i1, i64) -> i64
    %cep = func.call @quic_ep_new(%c0, %c0, %ccfg, %capp) : (i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %cep2 = func.call @quic_ep_new(%c0, %c0, %ccfg, %capp) : (i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %cs = func.call @quic_ep_start(%cep2) : (!llvm.ptr) -> i64
    %a2 = func.call @t_expect_eq(%a1, %cs, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %addr = llvm.alloca %c32 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %me = llvm.call @net_addr4() : () -> i64
    llvm.call @ipa_set4(%addr, %me) : (!llvm.ptr, i64) -> ()
    %port = func.call @quic_ep_port(%sep) : (!llvm.ptr) -> i64
    %c8 = arith.constant 8 : i64
    %c4 = arith.constant 4 : i64
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %c = func.call @quic_ep_connect(%cep, %addr, %port) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      %c = func.call @quic_ep_connect(%cep2, %addr, %port) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %limit = arith.constant 60000000000 : i64
    %dl = arith.addi %t0, %limit : i64
    %donep = layout.addr %cx, @qt_shard_cstate::@done : !llvm.ptr
    %badp = layout.addr %cx, @qt_shard_cstate::@bad : !llvm.ptr
    %fin = scf.while (%go = %t) : (i1) -> i1 {
      scf.condition(%go) %go : i1
    } do {
    ^bb0(%g: i1):
      func.call @quic_ep_poll(%cep, %ms) : (!llvm.ptr, i64) -> ()
      %d = llvm.load %donep atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %b = llvm.load %badp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %all = arith.addi %d, %b : i64
      %more = arith.cmpi slt, %all, %total : i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %intime = arith.cmpi slt, %now, %dl : i64
      %cont = arith.andi %more, %intime : i1
      scf.yield %cont : i1
    }
    %done = llvm.load %donep atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %bad = llvm.load %badp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %seen = layout.load %sx, @qt_shard_srv::@seen : !llvm.ptr -> i64
    %cpubad = layout.load %sx, @qt_shard_srv::@cpu_bad : !llvm.ptr -> i64
    %mh = llvm.mlir.addressof @m_head : !llvm.ptr
    %md = llvm.mlir.addressof @m_done : !llvm.ptr
    %msn = llvm.mlir.addressof @m_seen : !llvm.ptr
    llvm.call @puts(%mh) : (!llvm.ptr) -> ()
    llvm.call @puts(%md) : (!llvm.ptr) -> ()
    llvm.call @putu64(%done) : (i64) -> ()
    llvm.call @puts(%msn) : (!llvm.ptr) -> ()
    llvm.call @putu64(%seen) : (i64) -> ()
    func.call @report(%sep) : (!llvm.ptr) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    %a3 = func.call @t_expect_eq(%a2, %done, %total, %c4) : (i64, i64, i64, i64) -> i64
    %c5 = arith.constant 5 : i64
    %a4 = func.call @t_expect_eq(%a3, %bad, %c0, %c5) : (i64, i64, i64, i64) -> i64
    // At least two server shards had connections.
    %pc = llvm.intr.ctpop(%seen) : (i64) -> i64
    %two = arith.cmpi sge, %pc, %c2 : i64
    %c6 = arith.constant 6 : i64
    %a5 = func.call @t_expect(%a4, %two, %c6) : (i64, i1, i64) -> i64
    %c7 = arith.constant 7 : i64
    %a6 = func.call @t_expect_eq(%a5, %cpubad, %c0, %c7) : (i64, i64, i64, i64) -> i64
    // Shards beyond 0 got datagrams routed through their mailboxes.
    %routed = func.call @shards_with(%sep, %c3, %c1) : (!llvm.ptr, i64, i64) -> i64
    %some = arith.cmpi sge, %routed, %c1 : i64
    %a7 = func.call @t_expect(%a6, %some, %c8) : (i64, i1, i64) -> i64
    %busy = func.call @shards_with(%sep, %c2, %c0) : (!llvm.ptr, i64, i64) -> i64
    %two2 = arith.cmpi sge, %busy, %c2 : i64
    %c9 = arith.constant 9 : i64
    %a8 = func.call @t_expect(%a7, %two2, %c9) : (i64, i1, i64) -> i64
    // The started client spread its connections.
    %placed = func.call @shards_with(%cep2, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
    %two3 = arith.cmpi sge, %placed, %c2 : i64
    %c10 = arith.constant 10 : i64
    %a9 = func.call @t_expect(%a8, %two3, %c10) : (i64, i1, i64) -> i64
    %shc = layout.load %sx, @qt_shard_srv::@shared_ctx : !llvm.ptr -> i64
    %c11 = arith.constant 11 : i64
    %a10 = func.call @t_expect_eq(%a9, %shc, %c0, %c11) : (i64, i64, i64, i64) -> i64
    func.call @quic_ep_stop(%cep) : (!llvm.ptr) -> ()
    func.call @quic_ep_stop(%cep2) : (!llvm.ptr) -> ()
    func.call @quic_ep_stop(%sep) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%scfg) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%ccfg) : (!llvm.ptr) -> ()
    llvm.call @free(%sx) : (!llvm.ptr) -> ()
    llvm.call @free(%cx) : (!llvm.ptr) -> ()
    return %a10 : i64
  }

  func.func @test_quic_shards() -> i64 attributes {test.cases = "audio-net,h3-client,hotplug,http,https,iommu-tcp,mcast,msg,msg-loss,net,net-mq,net-rps,net-rss,net-tap,net-user,overlap,quic,quic-0rtt,quic-0rtt-reject,quic-bbr,quic-ecn,quic-migrate,quic-retry,quic6,tcp-bbr,tcp-bulk,tcp-ecn,tcp-oob,tcp-reorder,tcp-streams,tcp6,ws"} {
    %ok = func.call @ready() : () -> i1
    %r = scf.if %ok -> (i64) {
      %x = func.call @run() : () -> i64
      scf.yield %x : i64
    } else {
      %m = llvm.mlir.addressof @m_skip : !llvm.ptr
      %sk = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %sk : i64
    }
    return %r : i64
  }
}
