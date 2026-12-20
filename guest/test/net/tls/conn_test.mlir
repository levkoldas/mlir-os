// TLS over a byte stream (net/tls/conn.mlir): a client in the test task
// and a server task connected by two in-memory single-producer pipes
// (64 KiB rings, acquire/release indices, sched_yield while empty/full).
// Credentials as in handshake_test.mlir.
//
// test_tls_conn_echo   per cipher suite (AES-128-GCM, AES-256-GCM,
//                      ChaCha20-Poly1305): handshake, 40000 bytes
//                      (multi-record) echoed back byte-exact with a
//                      KeyUpdate(update_requested) from the client half way,
//                      close_notify both ways.  The server reads with
//                      tls_read_view and echoes straight from the view,
//                      which must lie inside its connection's record input
//                      buffer (decrypted in place; else the server fails
//                      with -1000); the client reads with tls_read.
// test_tls_conn_batch  receive batching (tls_record_open_batch): the
//                      client writes two 16 KiB records, a KeyUpdate and
//                      a third record before the server reads anything,
//                      so the server's input buffer (grown for bulk
//                      records) holds them all: they are opened as one
//                      batch (at least 3 queued records), the record
//                      after the KeyUpdate is opened again under the new
//                      key, and all 48 KiB come back byte-exact
// test_tls_conn_alert  the client does not trust the server's root: its
//                      handshake fails with unknown issuer (-516) and the
//                      server receives the fatal unknown_ca alert
//                      (TLS_E_PEER(48) = -816)
module {
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sched_yield()
  func.func private @tls_config_new(i64) -> !llvm.ptr
  func.func private @tls_config_free(!llvm.ptr)
  func.func private @tls_config_set_trust(!llvm.ptr, !llvm.ptr, i64)
  func.func private @tls_config_set_time(!llvm.ptr, i64)
  func.func private @tls_config_set_server_name(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_config_set_suites(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_conn_hs(!llvm.ptr) -> !llvm.ptr
  func.func private @tls_hs_suite(!llvm.ptr) -> i64
  func.func private @tls_config_set_cert(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @tls_conn_new(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @tls_conn_free(!llvm.ptr)
  func.func private @tls_handshake(!llvm.ptr) -> i64
  func.func private @tls_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_read(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_read_view(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @tls_read_consume(!llvm.ptr, i64)
  func.func private @tls_key_update(!llvm.ptr, i64) -> i64
  func.func private @tls_close(!llvm.ptr) -> i64
  func.func private @x509_anchor_from_der(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.mlir.global external constant @fx_root_ed() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_root_ed_len() : i64
  llvm.mlir.global external constant @fx_inter_ec() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_inter_ec_len() : i64
  llvm.mlir.global external constant @fx_leaf_ed() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_leaf_ed_len() : i64
  llvm.mlir.global external constant @fx_leaf_ed_seed() : !llvm.array<32 x i8>
  llvm.mlir.global internal constant @name_ok("server.r0.test") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s_1301("\01\13") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s_1302("\02\13") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s_1303("\03\13") {addr_space = 0 : i32}

  func.func private @chki(%v: i64, %want: i64, %code: i64, %acc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %ne = arith.cmpi ne, %v, %want : i64
    %first = arith.cmpi eq, %acc, %c0 : i64
    %f = arith.andi %ne, %first : i1
    %o = arith.select %f, %code, %acc : i64
    return %o : i64
  }

  //===-- pipes ---------------------------------------------------------===//
  // Pipe: @tls_test_pipe (guest/layout/tls_test.mlir).

  func.func private @pipe_new() -> !llvm.ptr {
    %size = layout.size @tls_test_pipe
    %p = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @pipe_close(%p: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    layout.store %c1, %p, @tls_test_pipe::@closed atomic release : i64, !llvm.ptr
    return
  }

  // Copies n bytes between the ring at logical position pos and flat
  // memory (to_ring selects the direction).
  func.func private @ring_copy(%p: !llvm.ptr, %pos: i64, %mem: !llvm.ptr, %n: i64, %to_ring: i1) {
    %mask = arith.constant 65535 : i64
    %size = arith.constant 65536 : i64
    %ring = layout.addr %p, @tls_test_pipe::@ring : !llvm.ptr
    %at = arith.andi %pos, %mask : i64
    %room = arith.subi %size, %at : i64
    %first = arith.minui %n, %room : i64
    %rest = arith.subi %n, %first : i64
    %rp = llvm.getelementptr %ring[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %mp = llvm.getelementptr %mem[%first] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    scf.if %to_ring {
      %a = llvm.call @memcpy(%rp, %mem, %first) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %b = llvm.call @memcpy(%ring, %mp, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    } else {
      %a = llvm.call @memcpy(%mem, %rp, %first) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %b = llvm.call @memcpy(%mp, %ring, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return
  }

  func.func private @pipe_send(%ctx: !llvm.ptr, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %size = arith.constant 65536 : i64
    %t = arith.constant true
    %p = layout.load %ctx, @tls_test_link::@out : !llvm.ptr -> !llvm.ptr
    cf.br ^wait
  ^wait:
    %head = layout.load %p, @tls_test_pipe::@written : !llvm.ptr -> i64
    %tail = layout.load %p, @tls_test_pipe::@read atomic acquire : !llvm.ptr -> i64
    %used = arith.subi %head, %tail : i64
    %free = arith.subi %size, %used : i64
    %full = arith.cmpi eq, %free, %c0 : i64
    cf.cond_br %full, ^yield, ^copy
  ^yield:
    llvm.call @sched_yield() : () -> ()
    cf.br ^wait
  ^copy:
    %n = arith.minui %len, %free : i64
    func.call @ring_copy(%p, %head, %buf, %n, %t) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> ()
    %nh = arith.addi %head, %n : i64
    layout.store %nh, %p, @tls_test_pipe::@written atomic release : i64, !llvm.ptr
    return %n : i64
  }

  func.func private @pipe_recv(%ctx: !llvm.ptr, %buf: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %f = arith.constant false
    %p = layout.load %ctx, @tls_test_link::@in : !llvm.ptr -> !llvm.ptr
    cf.br ^wait
  ^wait:
    %tail = layout.load %p, @tls_test_pipe::@read : !llvm.ptr -> i64
    %head = layout.load %p, @tls_test_pipe::@written atomic acquire : !llvm.ptr -> i64
    %avail = arith.subi %head, %tail : i64
    %empty = arith.cmpi eq, %avail, %c0 : i64
    cf.cond_br %empty, ^closed, ^copy
  ^closed:
    %cl = layout.load %p, @tls_test_pipe::@closed atomic acquire : !llvm.ptr -> i64
    %isc = arith.cmpi ne, %cl, %c0 : i64
    cf.cond_br %isc, ^drained, ^yield
  ^drained:
    // Bytes written before the close are still delivered.
    %h2 = layout.load %p, @tls_test_pipe::@written atomic acquire : !llvm.ptr -> i64
    %none = arith.cmpi eq, %h2, %tail : i64
    cf.cond_br %none, ^eof, ^wait
  ^eof:
    return %c0 : i64
  ^yield:
    llvm.call @sched_yield() : () -> ()
    cf.br ^wait
  ^copy:
    %n = arith.minui %cap, %avail : i64
    func.call @ring_copy(%p, %tail, %buf, %n, %f) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> ()
    %nt = arith.addi %tail, %n : i64
    layout.store %nt, %p, @tls_test_pipe::@read atomic release : i64, !llvm.ptr
    return %n : i64
  }

  // Transport context {out pipe, in pipe}.
  func.func private @link(%out: !llvm.ptr, %in: !llvm.ptr) -> !llvm.ptr {
    %size = layout.size @tls_test_link
    %l = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    layout.store %out, %l, @tls_test_link::@out : !llvm.ptr, !llvm.ptr
    layout.store %in, %l, @tls_test_link::@in : !llvm.ptr, !llvm.ptr
    return %l : !llvm.ptr
  }

  func.func private @conn(%cfg: !llvm.ptr, %link: !llvm.ptr) -> !llvm.ptr {
    %sp = work.fn_addr @pipe_send
    %rp = work.fn_addr @pipe_recv
    %c = func.call @tls_conn_new(%cfg, %link, %sp, %rp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    return %c : !llvm.ptr
  }

  //===-- endpoints -----------------------------------------------------===//

  func.func private @server_cfg() -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c0 = arith.constant 0 : i64
    %cfg = func.call @tls_config_new(%c1) : (i64) -> !llvm.ptr
    %chsz = layout.size @tls_test_chain
    %chain = llvm.alloca %chsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %leaf = llvm.mlir.addressof @fx_leaf_ed : !llvm.ptr
    %leafl = llvm.mlir.addressof @fx_leaf_ed_len : !llvm.ptr
    %inter = llvm.mlir.addressof @fx_inter_ec : !llvm.ptr
    %interl = llvm.mlir.addressof @fx_inter_ec_len : !llvm.ptr
    %ll = llvm.load %leafl : !llvm.ptr -> i64
    %il = llvm.load %interl : !llvm.ptr -> i64
    %e0 = layout.addr %chain, @tls_test_chain::@certs[%c0] : !llvm.ptr
    layout.store %leaf, %e0, @tls_cert::@der : !llvm.ptr, !llvm.ptr
    layout.store %ll, %e0, @tls_cert::@len : i64, !llvm.ptr
    %e1 = layout.addr %chain, @tls_test_chain::@certs[%c1] : !llvm.ptr
    layout.store %inter, %e1, @tls_cert::@der : !llvm.ptr, !llvm.ptr
    layout.store %il, %e1, @tls_cert::@len : i64, !llvm.ptr
    %seed = llvm.mlir.addressof @fx_leaf_ed_seed : !llvm.ptr
    %r = func.call @tls_config_set_cert(%cfg, %chain, %c2, %c1, %seed) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    return %cfg : !llvm.ptr
  }

  // Client trusting the fixture root (ntrust = 1) or nothing (0).
  func.func private @client_cfg(%anchor: !llvm.ptr, %ntrust: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c14 = arith.constant 14 : i64
    %now = arith.constant 1780272000 : i64
    %cfg = func.call @tls_config_new(%c0) : (i64) -> !llvm.ptr
    func.call @tls_config_set_trust(%cfg, %anchor, %ntrust) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_config_set_time(%cfg, %now) : (!llvm.ptr, i64) -> ()
    %n = llvm.mlir.addressof @name_ok : !llvm.ptr
    %r = func.call @tls_config_set_server_name(%cfg, %n, %c14) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %cfg : !llvm.ptr
  }

  // Server task: arg = {cfg, link}.  Echoes application data until the
  // client's close_notify, then closes; returns the bytes echoed or the
  // first error (-1000: a view outside the connection's input buffer).
  func.func private @server_task(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %eview = arith.constant -1000 : i64
    %cfg = layout.load %arg, @tls_test_arg::@cfg : !llvm.ptr -> !llvm.ptr
    %link = layout.load %arg, @tls_test_arg::@link : !llvm.ptr -> !llvm.ptr
    %out = layout.load %link, @tls_test_link::@out : !llvm.ptr -> !llvm.ptr
    %conn = func.call @conn(%cfg, %link) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %pp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %h = func.call @tls_handshake(%conn) : (!llvm.ptr) -> i64
    %hbad = arith.cmpi ne, %h, %c0 : i64
    cf.cond_br %hbad, ^done(%h : i64), ^hold
  ^hold:
    %mode = layout.load %arg, @tls_test_arg::@mode : !llvm.ptr -> i64
    %held = arith.cmpi ne, %mode, %c0 : i64
    scf.if %held {
      scf.while : () -> () {
        %g = layout.load %arg, @tls_test_arg::@go atomic acquire : !llvm.ptr -> i64
        %wait = arith.cmpi eq, %g, %c0 : i64
        scf.condition(%wait)
      } do {
        llvm.call @sched_yield() : () -> ()
        scf.yield
      }
    }
    cf.br ^loop(%c0 : i64)
  ^loop(%total: i64):
    %n = func.call @tls_read_view(%conn, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %qn = layout.load %conn, @tls_conn::@rq_n : !llvm.ptr -> i64
    %bm = layout.load %arg, @tls_test_arg::@batch_max : !llvm.ptr -> i64
    %bm2 = arith.maxsi %bm, %qn : i64
    layout.store %bm2, %arg, @tls_test_arg::@batch_max : i64, !llvm.ptr
    %neg = arith.cmpi slt, %n, %c0 : i64
    cf.cond_br %neg, ^done(%n : i64), ^eof
  ^eof:
    %zero = arith.cmpi eq, %n, %c0 : i64
    cf.cond_br %zero, ^close(%total : i64), ^inplace
  ^inplace:
    %v = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %ib = layout.load %conn, @tls_conn::@inbuf : !llvm.ptr -> !llvm.ptr
    %inb = layout.load %conn, @tls_conn::@in_cap : !llvm.ptr -> i64
    %vi = llvm.ptrtoint %v : !llvm.ptr to i64
    %ii = llvm.ptrtoint %ib : !llvm.ptr to i64
    %ve = arith.addi %vi, %n : i64
    %ie = arith.addi %ii, %inb : i64
    %lo = arith.cmpi uge, %vi, %ii : i64
    %hi = arith.cmpi ule, %ve, %ie : i64
    %inside = arith.andi %lo, %hi : i1
    cf.cond_br %inside, ^echo(%v : !llvm.ptr), ^done(%eview : i64)
  ^echo(%vp: !llvm.ptr):
    %w = func.call @tls_write(%conn, %vp, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    func.call @tls_read_consume(%conn, %n) : (!llvm.ptr, i64) -> ()
    %wbad = arith.cmpi slt, %w, %c0 : i64
    %t2 = arith.addi %total, %n : i64
    cf.cond_br %wbad, ^done(%w : i64), ^loop(%t2 : i64)
  ^close(%tot: i64):
    %cl = func.call @tls_close(%conn) : (!llvm.ptr) -> i64
    %clbad = arith.cmpi ne, %cl, %c0 : i64
    %res = arith.select %clbad, %cl, %tot : i64
    cf.br ^done(%res : i64)
  ^done(%r: i64):
    func.call @pipe_close(%out) : (!llvm.ptr) -> ()
    func.call @tls_conn_free(%conn) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func private @anchor() -> !llvm.ptr {
    %c56 = arith.constant 56 : i64
    %a = llvm.call @alloc_zeroed(%c56) : (i64) -> !llvm.ptr
    %der = llvm.mlir.addressof @fx_root_ed : !llvm.ptr
    %lp = llvm.mlir.addressof @fx_root_ed_len : !llvm.ptr
    %len = llvm.load %lp : !llvm.ptr -> i64
    %r = func.call @x509_anchor_from_der(%a, %der, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %a : !llvm.ptr
  }

  // Starts the echo server on fresh pipes; returns {task, client link,
  // c2s pipe, s2c pipe, server link, arg} (48 B).
  func.func private @start_server(%scfg: !llvm.ptr, %mode: i64) -> !llvm.ptr {
    %envsz = layout.size @tls_test_env
    %env = llvm.call @alloc_zeroed(%envsz) : (i64) -> !llvm.ptr
    %c2s = func.call @pipe_new() : () -> !llvm.ptr
    %s2c = func.call @pipe_new() : () -> !llvm.ptr
    %cl = func.call @link(%c2s, %s2c) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %sl = func.call @link(%s2c, %c2s) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %argsz = layout.size @tls_test_arg
    %arg = llvm.call @alloc_zeroed(%argsz) : (i64) -> !llvm.ptr
    layout.store %scfg, %arg, @tls_test_arg::@cfg : !llvm.ptr, !llvm.ptr
    layout.store %sl, %arg, @tls_test_arg::@link : !llvm.ptr, !llvm.ptr
    layout.store %mode, %arg, @tls_test_arg::@mode : i64, !llvm.ptr
    %t = work.spawn @server_task(%arg) io
    layout.store %t, %env, @tls_test_env::@task : !llvm.ptr, !llvm.ptr
    layout.store %cl, %env, @tls_test_env::@client_link : !llvm.ptr, !llvm.ptr
    layout.store %c2s, %env, @tls_test_env::@c2s : !llvm.ptr, !llvm.ptr
    layout.store %s2c, %env, @tls_test_env::@s2c : !llvm.ptr, !llvm.ptr
    layout.store %sl, %env, @tls_test_env::@server_link : !llvm.ptr, !llvm.ptr
    layout.store %arg, %env, @tls_test_env::@arg : !llvm.ptr, !llvm.ptr
    return %env : !llvm.ptr
  }

  // Closes the client's pipe, joins the server and frees the plumbing;
  // returns the server task's result and stores its batch_max at bm.
  func.func private @finish_server(%env: !llvm.ptr, %bm: !llvm.ptr) -> i64 {
    %c2s = layout.load %env, @tls_test_env::@c2s : !llvm.ptr -> !llvm.ptr
    func.call @pipe_close(%c2s) : (!llvm.ptr) -> ()
    %t = layout.load %env, @tls_test_env::@task : !llvm.ptr -> !llvm.ptr
    %r = work.join %t
    %cl = layout.load %env, @tls_test_env::@client_link : !llvm.ptr -> !llvm.ptr
    %s2c = layout.load %env, @tls_test_env::@s2c : !llvm.ptr -> !llvm.ptr
    %sl = layout.load %env, @tls_test_env::@server_link : !llvm.ptr -> !llvm.ptr
    %arg = layout.load %env, @tls_test_env::@arg : !llvm.ptr -> !llvm.ptr
    %m = layout.load %arg, @tls_test_arg::@batch_max : !llvm.ptr -> i64
    llvm.store %m, %bm : i64, !llvm.ptr
    llvm.call @free(%c2s) : (!llvm.ptr) -> ()
    llvm.call @free(%s2c) : (!llvm.ptr) -> ()
    llvm.call @free(%cl) : (!llvm.ptr) -> ()
    llvm.call @free(%sl) : (!llvm.ptr) -> ()
    llvm.call @free(%arg) : (!llvm.ptr) -> ()
    llvm.call @free(%env) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Reads exactly n bytes; returns n or the first error / early EOF (0).
  func.func private @read_all(%conn: !llvm.ptr, %buf: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    cf.br ^loop(%c0 : i64)
  ^loop(%got: i64):
    %done = arith.cmpi uge, %got, %n : i64
    cf.cond_br %done, ^ret(%got : i64), ^read
  ^read:
    %p = llvm.getelementptr %buf[%got] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %left = arith.subi %n, %got : i64
    %r = func.call @tls_read(%conn, %p, %left) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %stop = arith.cmpi sle, %r, %c0 : i64
    %g2 = arith.addi %got, %r : i64
    cf.cond_br %stop, ^ret(%r : i64), ^loop(%g2 : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // One echo session with the client restricted to the suite at sl.
  func.func private @echo_case(%sl: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %half = arith.constant 20000 : i64
    %total = arith.constant 40000 : i64
    %a = func.call @anchor() : () -> !llvm.ptr
    %sc = func.call @server_cfg() : () -> !llvm.ptr
    %cc = func.call @client_cfg(%a, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %ss = func.call @tls_config_set_suites(%cc, %sl, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %data = llvm.call @alloc_zeroed(%total) : (i64) -> !llvm.ptr
    %back = llvm.call @alloc_zeroed(%total) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %total step %c1 : i64 {
      %v0 = arith.muli %i, %c7 : i64
      %v = arith.addi %v0, %c3 : i64
      %b = arith.trunci %v : i64 to i8
      %p = llvm.getelementptr %data[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    %env = func.call @start_server(%sc, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %cl = layout.load %env, @tls_test_env::@client_link : !llvm.ptr -> !llvm.ptr
    %conn = func.call @conn(%cc, %cl) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %h = func.call @tls_handshake(%conn) : (!llvm.ptr) -> i64
    %a1 = func.call @chki(%h, %c0, %c1, %c0) : (i64, i64, i64, i64) -> i64
    %w1 = func.call @tls_write(%conn, %data, %half) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a2 = func.call @chki(%w1, %half, %c2, %a1) : (i64, i64, i64, i64) -> i64
    %k = func.call @tls_key_update(%conn, %c1) : (!llvm.ptr, i64) -> i64
    %a3 = func.call @chki(%k, %c0, %c3, %a2) : (i64, i64, i64, i64) -> i64
    %d2 = llvm.getelementptr %data[20000] : (!llvm.ptr) -> !llvm.ptr, i8
    %w2 = func.call @tls_write(%conn, %d2, %half) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a4 = func.call @chki(%w2, %half, %c4, %a3) : (i64, i64, i64, i64) -> i64
    %rd = func.call @read_all(%conn, %back, %total) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a5 = func.call @chki(%rd, %total, %c5, %a4) : (i64, i64, i64, i64) -> i64
    %cmp = llvm.call @memcmp(%data, %back, %total) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %cmp64 = arith.extsi %cmp : i32 to i64
    %a6 = func.call @chki(%cmp64, %c0, %c6, %a5) : (i64, i64, i64, i64) -> i64
    %close = func.call @tls_close(%conn) : (!llvm.ptr) -> i64
    %a7 = func.call @chki(%close, %c0, %c7, %a6) : (i64, i64, i64, i64) -> i64
    %eof = func.call @tls_read(%conn, %back, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a8 = func.call @chki(%eof, %c0, %c8, %a7) : (i64, i64, i64, i64) -> i64
    %bmx = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %srv = func.call @finish_server(%env, %bmx) : (!llvm.ptr, !llvm.ptr) -> i64
    %a9 = func.call @chki(%srv, %total, %c9, %a8) : (i64, i64, i64, i64) -> i64
    %hs = func.call @tls_conn_hs(%conn) : (!llvm.ptr) -> !llvm.ptr
    %suite = func.call @tls_hs_suite(%hs) : (!llvm.ptr) -> i64
    %sv = llvm.load %sl {alignment = 1 : i64} : !llvm.ptr -> i16
    %want = arith.extui %sv : i16 to i64
    %c10 = arith.constant 10 : i64
    %a10 = func.call @chki(%suite, %want, %c10, %a9) : (i64, i64, i64, i64) -> i64
    %a11 = func.call @chki(%ss, %c0, %c10, %a10) : (i64, i64, i64, i64) -> i64
    func.call @tls_conn_free(%conn) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cc) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%sc) : (!llvm.ptr) -> ()
    llvm.call @free(%data) : (!llvm.ptr) -> ()
    llvm.call @free(%back) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return %a11 : i64
  }

  // Codes: 10 + check for TLS_AES_128_GCM_SHA256, 20 + check for
  // TLS_AES_256_GCM_SHA384, 30 + check for TLS_CHACHA20_POLY1305_SHA256.
  func.func @test_tls_conn_echo() -> i64 {
    %c0 = arith.constant 0 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c30 = arith.constant 30 : i64
    %s1 = llvm.mlir.addressof @s_1301 : !llvm.ptr
    %s2 = llvm.mlir.addressof @s_1302 : !llvm.ptr
    %s3 = llvm.mlir.addressof @s_1303 : !llvm.ptr
    %r1 = func.call @echo_case(%s1) : (!llvm.ptr) -> i64
    %r2 = func.call @echo_case(%s2) : (!llvm.ptr) -> i64
    %r3 = func.call @echo_case(%s3) : (!llvm.ptr) -> i64
    %e1 = arith.addi %r1, %c10 : i64
    %e2 = arith.addi %r2, %c20 : i64
    %e3 = arith.addi %r3, %c30 : i64
    %z1 = arith.cmpi eq, %r1, %c0 : i64
    %z2 = arith.cmpi eq, %r2, %c0 : i64
    %z3 = arith.cmpi eq, %r3, %c0 : i64
    %x3 = arith.select %z3, %c0, %e3 : i64
    %x2 = arith.select %z2, %x3, %e2 : i64
    %x1 = arith.select %z1, %x2, %e1 : i64
    return %x1 : i64
  }

  func.func @test_tls_conn_batch() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %two = arith.constant 32768 : i64
    %one = arith.constant 16384 : i64
    %total = arith.constant 49152 : i64
    %a = func.call @anchor() : () -> !llvm.ptr
    %sc = func.call @server_cfg() : () -> !llvm.ptr
    %cc = func.call @client_cfg(%a, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %data = llvm.call @alloc_zeroed(%total) : (i64) -> !llvm.ptr
    %back = llvm.call @alloc_zeroed(%total) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %total step %c1 : i64 {
      %v0 = arith.muli %i, %c5 : i64
      %v = arith.addi %v0, %c1 : i64
      %b = arith.trunci %v : i64 to i8
      %p = llvm.getelementptr %data[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    %env = func.call @start_server(%sc, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %cl = layout.load %env, @tls_test_env::@client_link : !llvm.ptr -> !llvm.ptr
    %conn = func.call @conn(%cc, %cl) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %h = func.call @tls_handshake(%conn) : (!llvm.ptr) -> i64
    %a1 = func.call @chki(%h, %c0, %c1, %c0) : (i64, i64, i64, i64) -> i64
    %w1 = func.call @tls_write(%conn, %data, %two) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a2 = func.call @chki(%w1, %two, %c2, %a1) : (i64, i64, i64, i64) -> i64
    %k = func.call @tls_key_update(%conn, %c0) : (!llvm.ptr, i64) -> i64
    %a3 = func.call @chki(%k, %c0, %c3, %a2) : (i64, i64, i64, i64) -> i64
    %d2 = llvm.getelementptr %data[32768] : (!llvm.ptr) -> !llvm.ptr, i8
    %w2 = func.call @tls_write(%conn, %d2, %one) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a4 = func.call @chki(%w2, %one, %c4, %a3) : (i64, i64, i64, i64) -> i64
    %arg = layout.load %env, @tls_test_env::@arg : !llvm.ptr -> !llvm.ptr
    layout.store %c1, %arg, @tls_test_arg::@go atomic release : i64, !llvm.ptr
    %rd = func.call @read_all(%conn, %back, %total) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a5 = func.call @chki(%rd, %total, %c5, %a4) : (i64, i64, i64, i64) -> i64
    %cmp = llvm.call @memcmp(%data, %back, %total) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %cmp64 = arith.extsi %cmp : i32 to i64
    %a6 = func.call @chki(%cmp64, %c0, %c6, %a5) : (i64, i64, i64, i64) -> i64
    %close = func.call @tls_close(%conn) : (!llvm.ptr) -> i64
    %a7 = func.call @chki(%close, %c0, %c7, %a6) : (i64, i64, i64, i64) -> i64
    %bm = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %srv = func.call @finish_server(%env, %bm) : (!llvm.ptr, !llvm.ptr) -> i64
    %a8 = func.call @chki(%srv, %total, %c8, %a7) : (i64, i64, i64, i64) -> i64
    %m = llvm.load %bm : !llvm.ptr -> i64
    %batched = arith.cmpi sge, %m, %c3 : i64
    %c9 = arith.constant 9 : i64
    %ok = arith.cmpi eq, %a8, %c0 : i64
    %fail9 = arith.xori %batched, %ok : i1
    %bad = arith.andi %fail9, %ok : i1
    %a9 = arith.select %bad, %c9, %a8 : i64
    func.call @tls_conn_free(%conn) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cc) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%sc) : (!llvm.ptr) -> ()
    llvm.call @free(%data) : (!llvm.ptr) -> ()
    llvm.call @free(%back) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return %a9 : i64
  }

  func.func @test_tls_conn_alert() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %eca = arith.constant -516 : i64
    %epeer = arith.constant -816 : i64
    %a = func.call @anchor() : () -> !llvm.ptr
    %sc = func.call @server_cfg() : () -> !llvm.ptr
    %cc = func.call @client_cfg(%a, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %env = func.call @start_server(%sc, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %cl = layout.load %env, @tls_test_env::@client_link : !llvm.ptr -> !llvm.ptr
    %conn = func.call @conn(%cc, %cl) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %h = func.call @tls_handshake(%conn) : (!llvm.ptr) -> i64
    %a1 = func.call @chki(%h, %eca, %c1, %c0) : (i64, i64, i64, i64) -> i64
    // The error is sticky.
    %buf = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %r = func.call @tls_read(%conn, %buf, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a2 = func.call @chki(%r, %eca, %c2, %a1) : (i64, i64, i64, i64) -> i64
    %bmx = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %srv = func.call @finish_server(%env, %bmx) : (!llvm.ptr, !llvm.ptr) -> i64
    %a3 = func.call @chki(%srv, %epeer, %c3, %a2) : (i64, i64, i64, i64) -> i64
    func.call @tls_conn_free(%conn) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cc) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%sc) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return %a3 : i64
  }
}
