// TLS 1.3 handshake, server side (net/tls/hs_server.mlir; RFC 8446 §4):
// session tickets, ClientHello processing (ALPN, group, PSK and early-data
// decisions), HelloRetryRequest, the server flight, client
// authentication and the client Finished.  The handshake object, API and
// shared machinery are net/tls/hs_common.mlir.
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @ct_wipe(!llvm.ptr, i64)
  llvm.func @ct_memeq(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @rng_bytes(!llvm.ptr, i64)
  llvm.func @monotonic_ns() -> i64
  func.func private @tls_rd_init(!llvm.ptr, !llvm.ptr, i64)
  func.func private @tls_rd_be(!llvm.ptr, i64) -> i64
  func.func private @tls_rd_ptr(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @tls_rd_vec(!llvm.ptr, i64, !llvm.ptr)
  func.func private @tls_rd_left(!llvm.ptr) -> i64
  func.func private @tls_rd_err(!llvm.ptr) -> i64
  func.func private @tls_wr_init(!llvm.ptr, !llvm.ptr, i64)
  func.func private @tls_wr_be(!llvm.ptr, i64, i64)
  func.func private @tls_wr_bytes(!llvm.ptr, !llvm.ptr, i64)
  func.func private @tls_wr_skip(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @tls_wr_open(!llvm.ptr, i64) -> i64
  func.func private @tls_wr_close(!llvm.ptr, i64, i64)
  func.func private @tls_wr_pos(!llvm.ptr) -> i64
  func.func private @tls_wr_err(!llvm.ptr) -> i64
  func.func private @tls_suite_hl(i64) -> i64
  func.func private @tls13_expand_label(i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @tls13_finished(i64, !llvm.ptr, !llvm.ptr, !llvm.ptr)
  func.func private @tls_th_hrr(!llvm.ptr, i64)
  func.func private @sha256_digest(!llvm.ptr, !llvm.ptr, i64)
  func.func private @tls_strike_use(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.mlir.global external constant @tls_hs_l_resumption() : !llvm.array<10 x i8>
  llvm.mlir.global external constant @tls_hs_sig_algs() : !llvm.array<28 x i8>
  llvm.mlir.global external constant @tls_hs_hrr_random() : !llvm.array<32 x i8>
  func.func private @tls_hs_te(i64) -> i64
  func.func private @tls_hs_hl(!llvm.ptr) -> i64
  func.func private @tls_hs_cfg(!llvm.ptr) -> !llvm.ptr
  func.func private @tls_hs_quic(!llvm.ptr) -> i1
  func.func private @tls_hs_scratch_buf(i64) -> (!llvm.ptr, i64, !llvm.ptr)
  func.func private @tls_hs_scratch_done(!llvm.ptr, i64)
  func.func private @tls_hs_rd_bad(!llvm.ptr) -> i1
  func.func private @tls_hs_rd_cur(!llvm.ptr) -> !llvm.ptr
  func.func private @tls_hs_cb_secret(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @tls_hs_cb_emit(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @tls_hs_th_add(!llvm.ptr, !llvm.ptr, i64)
  func.func private @tls_hs_th_get(!llvm.ptr, !llvm.ptr)
  func.func private @tls_hs_put_be(!llvm.ptr, i64, i64)
  func.func private @tls_hs_get_be(!llvm.ptr, i64) -> i64
  func.func private @tls_hs_u16_has(!llvm.ptr, i64, i64) -> i1
  func.func private @tls_hs_alpn_has(!llvm.ptr, i64, !llvm.ptr, i64) -> i1
  func.func private @tls_hs_ks_handshake(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_hs_ks_master(!llvm.ptr) -> i64
  func.func private @tls_hs_ks_res(!llvm.ptr) -> i64
  func.func private @tls_hs_binder(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @tls_hs_ks_early_traffic(!llvm.ptr, i64) -> i64
  func.func private @tls_hs_kex_server(i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @tls_hs_keep_copy(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_hs_pick_scheme(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_hs_peer_chain(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  func.func private @tls_hs_check_cv(!llvm.ptr, !llvm.ptr, i64, i1) -> i64
  func.func private @tls_hs_write_cert(!llvm.ptr, !llvm.ptr, i64)
  func.func private @tls_hs_auth_bytes(!llvm.ptr) -> i64
  func.func private @tls_hs_write_cv(!llvm.ptr, !llvm.ptr, i64, i1) -> i64

  // The client Finished the server expects (§4.4.4): the verify data over
  // the transcript so far under the client handshake traffic secret.
  func.func private @expect_cfin(%hs: !llvm.ptr) {
    %c48 = arith.constant 48 : i64
    %hl = func.call @tls_hs_hl(%hs) : (!llvm.ptr) -> i64
    %h = llvm.alloca %c48 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @tls_hs_th_get(%hs, %h) : (!llvm.ptr, !llvm.ptr) -> ()
    %cfin = layout.addr %hs, @tls_hs::@client_fin : !llvm.ptr
    %chs = layout.addr %hs, @tls_hs::@c_hs : !llvm.ptr
    func.call @tls13_finished(%hl, %cfin, %chs, %h) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  //===-- server --------------------------------------------------------===//

  // Opens a session ticket (layout in the header) into pt (374 bytes).
  // Returns 1 with the PSK in @tls_hs::@psk and the plaintext left in pt (the
  // caller wipes it) when it authenticates, matches hash hl and is younger
  // than its lifetime; 0 otherwise (pt wiped).
  func.func private @ticket_open(%hs: !llvm.ptr, %tk: !llvm.ptr, %tl: i64, %hl: i64, %pt: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c12 = arith.constant 12 : i64
    %c28 = arith.constant 28 : i64
    %c48 = arith.constant 48 : i64
    %c118 = arith.constant 118 : i64
    %c119 = arith.constant 119 : i64
    %c147 = arith.constant 147 : i64
    %c374 = arith.constant 374 : i64
    %c402 = arith.constant 402 : i64
    %bil = arith.constant 1000000000 : i64
    %z32 = arith.constant 0 : i32
    %short = arith.cmpi ult, %tl, %c147 : i64
    %long = arith.cmpi ugt, %tl, %c402 : i64
    %badlen = arith.ori %short, %long : i1
    cf.cond_br %badlen, ^ret(%c0 : i64), ^open
  ^open:
    %cfg = func.call @tls_hs_cfg(%hs) : (!llvm.ptr) -> !llvm.ptr
    %tctx = layout.load %cfg, @tls_config::@ticket_aead : !llvm.ptr -> !llvm.ptr
    %ct = llvm.getelementptr %tk[12] : (!llvm.ptr) -> !llvm.ptr, i8
    %ctl = arith.subi %tl, %c12 : i64
    %auth = algo.aead_open %tctx, %tk, %tk, %c0, %ct, %ctl, %pt
    cf.cond_br %auth, ^check, ^wipe
  ^check:
    %ptl = arith.subi %tl, %c28 : i64
    %lb4 = llvm.getelementptr %pt[%c118] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lb4b = llvm.load %lb4 : !llvm.ptr -> i8
    %al = arith.extui %lb4b : i8 to i64
    %want = arith.addi %al, %c119 : i64
    %shape = arith.cmpi eq, %want, %ptl : i64
    %suite = func.call @tls_hs_get_be(%pt, %c2) : (!llvm.ptr, i64) -> i64
    %shl = func.call @tls_suite_hl(%suite) : (i64) -> i64
    %ip = llvm.getelementptr %pt[54] : (!llvm.ptr) -> !llvm.ptr, i8
    %issued = llvm.load %ip {alignment = 1 : i64} : !llvm.ptr -> i64
    %lp = llvm.getelementptr %pt[62] : (!llvm.ptr) -> !llvm.ptr, i8
    %life = func.call @tls_hs_get_be(%lp, %c4) : (!llvm.ptr, i64) -> i64
    %lifens = arith.muli %life, %bil : i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %past = arith.cmpi ule, %issued, %now : i64
    %age = arith.subi %now, %issued : i64
    %young = arith.cmpi ult, %age, %lifens : i64
    %same = arith.cmpi eq, %shl, %hl : i64
    %a = arith.andi %past, %young : i1
    %b = arith.andi %a, %same : i1
    %ok = arith.andi %b, %shape : i1
    cf.cond_br %ok, ^take, ^wipe
  ^take:
    %src = llvm.getelementptr %pt[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %dst = layout.addr %hs, @tls_hs::@psk : !llvm.ptr
    %m = llvm.call @memcpy(%dst, %src, %c48) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    cf.br ^ret(%c1 : i64)
  ^wipe:
    llvm.call @ct_wipe(%pt, %c374) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // NewSessionTicket for the completed handshake (§4.6.1).  With early
  // data enabled in QUIC mode the ticket permits it and the message
  // carries early_data with max_early_data_size 0xffffffff (RFC 9001
  // §4.6.1); the ticket binds the negotiated ALPN and SHA-256 of the
  // configured early data ctx.
  func.func private @send_ticket(%hs: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c119 = arith.constant 119 : i64
    %c374 = arith.constant 374 : i64
    %c512 = arith.constant 512 : i64
    %t_early = arith.constant 42 : i64
    %quicmax = arith.constant 4294967295 : i64
    %life = arith.constant 7200 : i64
    %a80 = arith.constant 80 : i64
    %eint = func.call @tls_hs_te(%a80) : (i64) -> i64
    %hl = func.call @tls_hs_hl(%hs) : (!llvm.ptr) -> i64
    %cfg = func.call @tls_hs_cfg(%hs) : (!llvm.ptr) -> !llvm.ptr
    %seq = layout.load %hs, @tls_hs::@tickets_sent : !llvm.ptr -> i64
    %seq1 = arith.addi %seq, %c1 : i64
    layout.store %seq1, %hs, @tls_hs::@tickets_sent : i64, !llvm.ptr
    %nonce = llvm.alloca %c8 x i8 : (i64) -> !llvm.ptr
    func.call @tls_hs_put_be(%nonce, %seq, %c8) : (!llvm.ptr, i64, i64) -> ()
    %pt = llvm.alloca %c374 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %z8 = arith.constant 0 : i8
    "llvm.intr.memset"(%pt, %z8, %c374) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %suite = layout.load %hs, @tls_hs::@suite : !llvm.ptr -> i64
    func.call @tls_hs_put_be(%pt, %suite, %c2) : (!llvm.ptr, i64, i64) -> ()
    %psk = llvm.getelementptr %pt[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %res = layout.addr %hs, @tls_hs::@res_master : !llvm.ptr
    %lr = llvm.mlir.addressof @tls_hs_l_resumption : !llvm.ptr
    %e = func.call @tls13_expand_label(%hl, %psk, %hl, %res, %lr, %c10, %nonce, %c8) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %addp = llvm.getelementptr %pt[50] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @rng_bytes(%addp, %c4) : (!llvm.ptr, i64) -> ()
    %add = func.call @tls_hs_get_be(%addp, %c4) : (!llvm.ptr, i64) -> i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %ip = llvm.getelementptr %pt[54] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %now, %ip {alignment = 1 : i64} : i64, !llvm.ptr
    %lp = llvm.getelementptr %pt[62] : (!llvm.ptr) -> !llvm.ptr, i8
    func.call @tls_hs_put_be(%lp, %life, %c4) : (!llvm.ptr, i64, i64) -> ()
    %en = layout.load %cfg, @tls_config::@early_on : !llvm.ptr -> i64
    %isq = func.call @tls_hs_quic(%hs) : (!llvm.ptr) -> i1
    %enon = arith.cmpi ne, %en, %c0 : i64
    %early = arith.andi %isq, %enon : i1
    %maxe = arith.select %early, %quicmax, %c0 : i64
    %mp = llvm.getelementptr %pt[66] : (!llvm.ptr) -> !llvm.ptr, i8
    func.call @tls_hs_put_be(%mp, %maxe, %c4) : (!llvm.ptr, i64, i64) -> ()
    %idp = llvm.getelementptr %pt[70] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @rng_bytes(%idp, %c16) : (!llvm.ptr, i64) -> ()
    scf.if %early {
      %ctx = layout.load %cfg, @tls_config::@early_ctx : !llvm.ptr -> !llvm.ptr
      %ctxl = layout.load %cfg, @tls_config::@early_ctx_len : !llvm.ptr -> i64
      %hp = llvm.getelementptr %pt[86] : (!llvm.ptr) -> !llvm.ptr, i8
      func.call @sha256_digest(%hp, %ctx, %ctxl) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    %al = layout.load %hs, @tls_hs::@alpn_len : !llvm.ptr -> i64
    %alp = llvm.getelementptr %pt[118] : (!llvm.ptr) -> !llvm.ptr, i8
    %al8 = arith.trunci %al : i64 to i8
    llvm.store %al8, %alp : i8, !llvm.ptr
    %an = layout.addr %hs, @tls_hs::@alpn : !llvm.ptr
    %adst = llvm.getelementptr %pt[119] : (!llvm.ptr) -> !llvm.ptr, i8
    %ma = llvm.call @memcpy(%adst, %an, %al) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %ptl = arith.addi %al, %c119 : i64
    %ctl = arith.addi %ptl, %c16 : i64
    %tl = arith.addi %ctl, %c12 : i64
    %m = llvm.alloca %c512 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %w_rsz = layout.size @tls_rd
    %w = llvm.alloca %w_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @tls_wr_init(%w, %m, %c512) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_wr_be(%w, %c4, %c1) : (!llvm.ptr, i64, i64) -> ()
    %m0 = func.call @tls_wr_open(%w, %c3) : (!llvm.ptr, i64) -> i64
    func.call @tls_wr_be(%w, %life, %c4) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_be(%w, %add, %c4) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_be(%w, %c8, %c1) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_bytes(%w, %nonce, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_wr_be(%w, %tl, %c2) : (!llvm.ptr, i64, i64) -> ()
    %tk = func.call @tls_wr_skip(%w, %tl) : (!llvm.ptr, i64) -> !llvm.ptr
    %ex = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
    scf.if %early {
      func.call @tls_wr_be(%w, %t_early, %c2) : (!llvm.ptr, i64, i64) -> ()
      func.call @tls_wr_be(%w, %c4, %c2) : (!llvm.ptr, i64, i64) -> ()
      func.call @tls_wr_be(%w, %quicmax, %c4) : (!llvm.ptr, i64, i64) -> ()
    }
    func.call @tls_wr_close(%w, %ex, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_close(%w, %m0, %c3) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @rng_bytes(%tk, %c12) : (!llvm.ptr, i64) -> ()
    %tctx = layout.load %cfg, @tls_config::@ticket_aead : !llvm.ptr -> !llvm.ptr
    %ct = llvm.getelementptr %tk[12] : (!llvm.ptr) -> !llvm.ptr, i8
    %sok = algo.aead_seal %tctx, %tk, %tk, %c0, %pt, %ptl, %ct
    llvm.call @ct_wipe(%pt, %c374) : (!llvm.ptr, i64) -> ()
    %werr = func.call @tls_wr_err(%w) : (!llvm.ptr) -> i64
    %strue = arith.constant true
    %sfail = arith.xori %sok, %strue : i1
    %sfi = arith.extui %sfail : i1 to i64
    %bad0 = arith.ori %werr, %e : i64
    %bad = arith.ori %bad0, %sfi : i64
    %isbad = arith.cmpi ne, %bad, %c0 : i64
    cf.cond_br %isbad, ^ret(%eint : i64), ^send
  ^send:
    %n = func.call @tls_wr_pos(%w) : (!llvm.ptr) -> i64
    %r = func.call @tls_hs_cb_emit(%hs, %c3, %m, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // HelloRetryRequest asking for group g (§4.1.4).
  func.func private @server_hrr(%hs: !llvm.ptr, %msg: !llvm.ptr, %total: i64, %g: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c11 = arith.constant 11 : i64
    %c32 = arith.constant 32 : i64
    %c128 = arith.constant 128 : i64
    %v12 = arith.constant 771 : i64
    %v13 = arith.constant 772 : i64
    %t_sv = arith.constant 43 : i64
    %t_ks = arith.constant 51 : i64
    %a80 = arith.constant 80 : i64
    %eint = func.call @tls_hs_te(%a80) : (i64) -> i64
    %hl = func.call @tls_hs_hl(%hs) : (!llvm.ptr) -> i64
    func.call @tls_hs_th_add(%hs, %msg, %total) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %th = layout.addr %hs, @tls_hs::@transcript : !llvm.ptr
    func.call @tls_th_hrr(%th, %hl) : (!llvm.ptr, i64) -> ()
    %m = llvm.alloca %c128 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %w_rsz = layout.size @tls_rd
    %w = llvm.alloca %w_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @tls_wr_init(%w, %m, %c128) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_wr_be(%w, %c2, %c1) : (!llvm.ptr, i64, i64) -> ()
    %m0 = func.call @tls_wr_open(%w, %c3) : (!llvm.ptr, i64) -> i64
    func.call @tls_wr_be(%w, %v12, %c2) : (!llvm.ptr, i64, i64) -> ()
    %hr = llvm.mlir.addressof @tls_hs_hrr_random : !llvm.ptr
    func.call @tls_wr_bytes(%w, %hr, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %sidl = layout.load %hs, @tls_hs::@sid_len : !llvm.ptr -> i64
    %sid = layout.addr %hs, @tls_hs::@sid : !llvm.ptr
    func.call @tls_wr_be(%w, %sidl, %c1) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_bytes(%w, %sid, %sidl) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %suite = layout.load %hs, @tls_hs::@suite : !llvm.ptr -> i64
    func.call @tls_wr_be(%w, %suite, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_be(%w, %c0, %c1) : (!llvm.ptr, i64, i64) -> ()
    %ex = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
    func.call @tls_wr_be(%w, %t_sv, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_be(%w, %c2, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_be(%w, %v13, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_be(%w, %t_ks, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_be(%w, %c2, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_be(%w, %g, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_close(%w, %ex, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_close(%w, %m0, %c3) : (!llvm.ptr, i64, i64) -> ()
    %werr = func.call @tls_wr_err(%w) : (!llvm.ptr) -> i64
    %bad = arith.cmpi ne, %werr, %c0 : i64
    cf.cond_br %bad, ^ret(%eint : i64), ^send
  ^send:
    %n = func.call @tls_wr_pos(%w) : (!llvm.ptr) -> i64
    func.call @tls_hs_th_add(%hs, %m, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    layout.store %c1, %hs, @tls_hs::@hrr_done : i64, !llvm.ptr
    layout.store %g, %hs, @tls_hs::@hrr_group : i64, !llvm.ptr
    layout.store %c11, %hs, @tls_hs::@state : i64, !llvm.ptr
    %r = func.call @tls_hs_cb_emit(%hs, %c0, %m, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // EncryptedExtensions, CertificateRequest (client authentication on,
  // not resuming: §4.3.2), Certificate and CertificateVerify (unless
  // resuming) and Finished, emitted as one Handshake-level flight.
  func.func private @server_flight(%hs: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c20 = arith.constant 20 : i64
    %c48 = arith.constant 48 : i64
    %c1024 = arith.constant 1024 : i64
    %t_alpn = arith.constant 16 : i64
    %t_quic = arith.constant 57 : i64
    %enomem = arith.constant -12 : i64
    %a80 = arith.constant 80 : i64
    %eint = func.call @tls_hs_te(%a80) : (i64) -> i64
    %cfg = func.call @tls_hs_cfg(%hs) : (!llvm.ptr) -> !llvm.ptr
    %hl = func.call @tls_hs_hl(%hs) : (!llvm.ptr) -> i64
    %mode = layout.load %hs, @tls_hs::@psk_mode : !llvm.ptr -> i64
    %resumed = arith.cmpi eq, %mode, %c2 : i64
    %certbytes = func.call @tls_hs_auth_bytes(%cfg) : (!llvm.ptr) -> i64
    %tplen = layout.load %hs, @tls_hs::@quic_tp_len : !llvm.ptr -> i64
    %s0 = arith.addi %c1024, %certbytes : i64
    %size = arith.addi %s0, %tplen : i64
    %scra, %scrm, %buf = func.call @tls_hs_scratch_buf(%size) : (i64) -> (!llvm.ptr, i64, !llvm.ptr)
    %nullz10 = llvm.mlir.zero : !llvm.ptr
    %nb = llvm.icmp "eq" %buf, %nullz10 : !llvm.ptr
    cf.cond_br %nb, ^nomem, ^ee
  ^nomem:
    return %enomem : i64
  ^ee:
    %w_rsz = layout.size @tls_rd
    %w = llvm.alloca %w_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @tls_wr_init(%w, %buf, %size) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %c8t = arith.constant 8 : i64
    func.call @tls_wr_be(%w, %c8t, %c1) : (!llvm.ptr, i64, i64) -> ()
    %m0 = func.call @tls_wr_open(%w, %c3) : (!llvm.ptr, i64) -> i64
    %ex = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
    %alen = layout.load %hs, @tls_hs::@alpn_len : !llvm.ptr -> i64
    %hasalpn = arith.cmpi ne, %alen, %c0 : i64
    scf.if %hasalpn {
      func.call @tls_wr_be(%w, %t_alpn, %c2) : (!llvm.ptr, i64, i64) -> ()
      %a = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
      %b = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
      func.call @tls_wr_be(%w, %alen, %c1) : (!llvm.ptr, i64, i64) -> ()
      %an = layout.addr %hs, @tls_hs::@alpn : !llvm.ptr
      func.call @tls_wr_bytes(%w, %an, %alen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @tls_wr_close(%w, %b, %c2) : (!llvm.ptr, i64, i64) -> ()
      func.call @tls_wr_close(%w, %a, %c2) : (!llvm.ptr, i64, i64) -> ()
    }
    %isq = func.call @tls_hs_quic(%hs) : (!llvm.ptr) -> i1
    scf.if %isq {
      func.call @tls_wr_be(%w, %t_quic, %c2) : (!llvm.ptr, i64, i64) -> ()
      %a = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
      %tp = layout.load %hs, @tls_hs::@quic_tp : !llvm.ptr -> !llvm.ptr
      func.call @tls_wr_bytes(%w, %tp, %tplen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @tls_wr_close(%w, %a, %c2) : (!llvm.ptr, i64, i64) -> ()
    }
    // early_data (empty) announces accepted early data (§4.2.10).
    %est = layout.load %hs, @tls_hs::@early_state : !llvm.ptr -> i64
    %eacc = arith.cmpi eq, %est, %c2 : i64
    scf.if %eacc {
      %t_early = arith.constant 42 : i64
      func.call @tls_wr_be(%w, %t_early, %c2) : (!llvm.ptr, i64, i64) -> ()
      func.call @tls_wr_be(%w, %c0, %c2) : (!llvm.ptr, i64, i64) -> ()
    }
    func.call @tls_wr_close(%w, %ex, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_close(%w, %m0, %c3) : (!llvm.ptr, i64, i64) -> ()
    %p1 = func.call @tls_wr_pos(%w) : (!llvm.ptr) -> i64
    func.call @tls_hs_th_add(%hs, %buf, %p1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    cf.cond_br %resumed, ^fin(%p1 : i64), ^certreq
  ^certreq:
    // CertificateRequest: empty context, signature_algorithms (§4.3.2).
    %camode = layout.load %cfg, @tls_config::@client_auth : !llvm.ptr -> i64
    %ask = arith.cmpi ne, %camode, %c0 : i64
    scf.if %ask {
      %c13 = arith.constant 13 : i64
      %c28 = arith.constant 28 : i64
      func.call @tls_wr_be(%w, %c13, %c1) : (!llvm.ptr, i64, i64) -> ()
      %mr = func.call @tls_wr_open(%w, %c3) : (!llvm.ptr, i64) -> i64
      func.call @tls_wr_be(%w, %c0, %c1) : (!llvm.ptr, i64, i64) -> ()
      %xr = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
      func.call @tls_wr_be(%w, %c13, %c2) : (!llvm.ptr, i64, i64) -> ()
      %sa = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
      %sb = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
      %salgs = llvm.mlir.addressof @tls_hs_sig_algs : !llvm.ptr
      func.call @tls_wr_bytes(%w, %salgs, %c28) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @tls_wr_close(%w, %sb, %c2) : (!llvm.ptr, i64, i64) -> ()
      func.call @tls_wr_close(%w, %sa, %c2) : (!llvm.ptr, i64, i64) -> ()
      func.call @tls_wr_close(%w, %xr, %c2) : (!llvm.ptr, i64, i64) -> ()
      func.call @tls_wr_close(%w, %mr, %c3) : (!llvm.ptr, i64, i64) -> ()
    }
    %askv = arith.extui %ask : i1 to i64
    layout.store %askv, %hs, @tls_hs::@cert_requested : i64, !llvm.ptr
    %pr = func.call @tls_wr_pos(%w) : (!llvm.ptr) -> i64
    %crmsg = llvm.getelementptr %buf[%p1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %crlen = arith.subi %pr, %p1 : i64
    func.call @tls_hs_th_add(%hs, %crmsg, %crlen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %true = arith.constant true
    %scheme = layout.load %hs, @tls_hs::@cv_scheme : !llvm.ptr -> i64
    func.call @tls_hs_write_cert(%w, %cfg, %scheme) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %p2 = func.call @tls_wr_pos(%w) : (!llvm.ptr) -> i64
    %certmsg = llvm.getelementptr %buf[%pr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %certlen = arith.subi %p2, %pr : i64
    func.call @tls_hs_th_add(%hs, %certmsg, %certlen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    // CertificateVerify with the credential server_ch chose from the
    // client's signature_algorithms.
    %cv = func.call @tls_hs_write_cv(%hs, %w, %scheme, %true) : (!llvm.ptr, !llvm.ptr, i64, i1) -> i64
    %p3 = func.call @tls_wr_pos(%w) : (!llvm.ptr) -> i64
    %cvmsg = llvm.getelementptr %buf[%p2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cvlen = arith.subi %p3, %p2 : i64
    func.call @tls_hs_th_add(%hs, %cvmsg, %cvlen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %cvbad = arith.cmpi ne, %cv, %c0 : i64
    cf.cond_br %cvbad, ^out(%cv : i64), ^fin(%p3 : i64)
  ^fin(%pf: i64):
    %h = llvm.alloca %c48 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @tls_hs_th_get(%hs, %h) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @tls_wr_be(%w, %c20, %c1) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_be(%w, %hl, %c3) : (!llvm.ptr, i64, i64) -> ()
    %fv = func.call @tls_wr_skip(%w, %hl) : (!llvm.ptr, i64) -> !llvm.ptr
    %werr = func.call @tls_wr_err(%w) : (!llvm.ptr) -> i64
    %bad = arith.cmpi ne, %werr, %c0 : i64
    cf.cond_br %bad, ^out(%eint : i64), ^finish
  ^finish:
    %shs = layout.addr %hs, @tls_hs::@s_hs : !llvm.ptr
    func.call @tls13_finished(%hl, %fv, %shs, %h) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %pe = func.call @tls_wr_pos(%w) : (!llvm.ptr) -> i64
    %finmsg = llvm.getelementptr %buf[%pf] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %finlen = arith.subi %pe, %pf : i64
    func.call @tls_hs_th_add(%hs, %finmsg, %finlen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %r = func.call @tls_hs_cb_emit(%hs, %c2, %buf, %pe) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    func.call @tls_hs_scratch_done(%scra, %scrm) : (!llvm.ptr, i64) -> ()
    return %res : i64
  }

  // ClientHello (§4.1.2) through the server's first flight.  Scratch x:
  // @tls_hs_ch.
  func.func @tls_hs_server_ch(%hs: !llvm.ptr, %msg: !llvm.ptr, %total: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %c128 = arith.constant 128 : i64
    %c136 = arith.constant 136 : i64
    %c144 = arith.constant 144 : i64
    %c255 = arith.constant 255 : i64
    %v13 = arith.constant 772 : i64
    %true = arith.constant true
    %z8 = arith.constant 0 : i8
    %a40 = arith.constant 40 : i64
    %a47 = arith.constant 47 : i64
    %a50 = arith.constant 50 : i64
    %a70 = arith.constant 70 : i64
    %a109 = arith.constant 109 : i64
    %a80k = arith.constant 80 : i64
    %c512x = arith.constant 512 : i64
    %eHF = func.call @tls_hs_te(%a40) : (i64) -> i64
    %eill = func.call @tls_hs_te(%a47) : (i64) -> i64
    %edec = func.call @tls_hs_te(%a50) : (i64) -> i64
    %eproto = func.call @tls_hs_te(%a70) : (i64) -> i64
    %emiss = func.call @tls_hs_te(%a109) : (i64) -> i64
    %xsz = layout.size @tls_hs_ch
    %x = llvm.alloca %xsz x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    "llvm.intr.memset"(%x, %z8, %xsz) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %r_rsz = layout.size @tls_rd
    %r = llvm.alloca %r_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sid_rsz = layout.size @tls_rd
    %sid = llvm.alloca %sid_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %suites_rsz = layout.size @tls_rd
    %suites = llvm.alloca %suites_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %comp_rsz = layout.size @tls_rd
    %comp = llvm.alloca %comp_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %exts_rsz = layout.size @tls_rd
    %exts = llvm.alloca %exts_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ed_rsz = layout.size @tls_rd
    %ed = llvm.alloca %ed_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %body = llvm.getelementptr %msg[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %blen = arith.subi %total, %c4 : i64
    func.call @tls_rd_init(%r, %body, %blen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %ver = func.call @tls_rd_be(%r, %c2) : (!llvm.ptr, i64) -> i64
    %rnd = func.call @tls_rd_ptr(%r, %c32) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @tls_rd_vec(%r, %c1, %sid) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @tls_rd_vec(%r, %c2, %suites) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @tls_rd_vec(%r, %c1, %comp) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @tls_rd_vec(%r, %c2, %exts) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %rbad = func.call @tls_hs_rd_bad(%r) : (!llvm.ptr) -> i1
    cf.cond_br %rbad, ^ret(%edec : i64), ^basic
  ^basic:
    // legacy_version below TLS 1.2 is refused outright (§4.1.2, D.5).
    %v12x = arith.constant 771 : i64
    %verold = arith.cmpi ult, %ver, %v12x : i64
    cf.cond_br %verold, ^ret(%eproto : i64), ^basic2
  ^basic2:
    %sidl = func.call @tls_rd_left(%sid) : (!llvm.ptr) -> i64
    %sidbig = arith.cmpi ugt, %sidl, %c32 : i64
    %cl = func.call @tls_rd_left(%comp) : (!llvm.ptr) -> i64
    %cm = func.call @tls_rd_be(%comp, %c1) : (!llvm.ptr, i64) -> i64
    %c_one = arith.cmpi eq, %cl, %c1 : i64
    %c_null = arith.cmpi eq, %cm, %c0 : i64
    %compok = arith.andi %c_one, %c_null : i1
    %compbad = arith.xori %compok, %true : i1
    %b0 = arith.ori %sidbig, %compbad : i1
    cf.cond_br %b0, ^ret(%eill : i64), ^keepsid
  ^keepsid:
    %sp = func.call @tls_rd_ptr(%sid, %sidl) : (!llvm.ptr, i64) -> !llvm.ptr
    %sdst = layout.addr %hs, @tls_hs::@sid : !llvm.ptr
    %m1 = llvm.call @memcpy(%sdst, %sp, %sidl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %sidl, %hs, @tls_hs::@sid_len : i64, !llvm.ptr
    cf.br ^loop
  ^loop:
    %left = func.call @tls_rd_left(%exts) : (!llvm.ptr) -> i64
    %end = arith.cmpi eq, %left, %c0 : i64
    cf.cond_br %end, ^after, ^ext
  ^ext:
    // pre_shared_key must be the last extension (§4.2.11).
    %pskseen = layout.load %x, @tls_hs_ch::@psk : !llvm.ptr -> !llvm.ptr
    %nullpsk = llvm.mlir.zero : !llvm.ptr
    %notlast = llvm.icmp "ne" %pskseen, %nullpsk : !llvm.ptr
    cf.cond_br %notlast, ^ret(%eill : i64), ^read
  ^read:
    %t = func.call @tls_rd_be(%exts, %c2) : (!llvm.ptr, i64) -> i64
    func.call @tls_rd_vec(%exts, %c2, %ed) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %ee = func.call @tls_rd_err(%exts) : (!llvm.ptr) -> i64
    %eebad = arith.cmpi ne, %ee, %c0 : i64
    cf.cond_br %eebad, ^ret(%edec : i64), ^which
  ^which:
    %t0 = arith.constant 0 : i64
    %t10 = arith.constant 10 : i64
    %t13 = arith.constant 13 : i64
    %t16 = arith.constant 16 : i64
    %t41 = arith.constant 41 : i64
    %t43 = arith.constant 43 : i64
    %t45 = arith.constant 45 : i64
    %t51 = arith.constant 51 : i64
    %t57 = arith.constant 57 : i64
    %t42 = arith.constant 42 : i64
    %is0 = arith.cmpi eq, %t, %t0 : i64
    %is10 = arith.cmpi eq, %t, %t10 : i64
    %is13 = arith.cmpi eq, %t, %t13 : i64
    %is16 = arith.cmpi eq, %t, %t16 : i64
    %is41 = arith.cmpi eq, %t, %t41 : i64
    %is43 = arith.cmpi eq, %t, %t43 : i64
    %is45 = arith.cmpi eq, %t, %t45 : i64
    %is51 = arith.cmpi eq, %t, %t51 : i64
    %is57 = arith.cmpi eq, %t, %t57 : i64
    %is42 = arith.cmpi eq, %t, %t42 : i64
    %k1 = arith.constant 1 : i64
    %k2 = arith.constant 2 : i64
    %k4 = arith.constant 4 : i64
    %k8 = arith.constant 8 : i64
    %k16 = arith.constant 16 : i64
    %k32 = arith.constant 32 : i64
    %k64 = arith.constant 64 : i64
    %k128 = arith.constant 128 : i64
    %k256 = arith.constant 256 : i64
    %k512 = arith.constant 512 : i64
    %s0 = arith.select %is0, %k1, %c0 : i64
    %s1 = arith.select %is10, %k2, %s0 : i64
    %s2 = arith.select %is13, %k4, %s1 : i64
    %s3 = arith.select %is16, %k8, %s2 : i64
    %s4 = arith.select %is41, %k16, %s3 : i64
    %s5 = arith.select %is43, %k32, %s4 : i64
    %s6 = arith.select %is45, %k64, %s5 : i64
    %s7 = arith.select %is51, %k128, %s6 : i64
    %s8 = arith.select %is57, %k256, %s7 : i64
    %bit = arith.select %is42, %k512, %s8 : i64
    %seen = layout.load %x, @tls_hs_ch::@seen : !llvm.ptr -> i64
    %had = arith.andi %seen, %bit : i64
    %dupl = arith.cmpi ne, %had, %c0 : i64
    %nseen = arith.ori %seen, %bit : i64
    layout.store %nseen, %x, @tls_hs_ch::@seen : i64, !llvm.ptr
    cf.cond_br %dupl, ^ret(%eill : i64), ^dispatch
  ^dispatch:
    %xg = layout.addr %x, @tls_hs_ch::@groups : !llvm.ptr
    %xgl = layout.addr %x, @tls_hs_ch::@groups_len : !llvm.ptr
    %xk = layout.addr %x, @tls_hs_ch::@shares : !llvm.ptr
    %xkl = layout.addr %x, @tls_hs_ch::@shares_len : !llvm.ptr
    %xs = layout.addr %x, @tls_hs_ch::@sigalgs : !llvm.ptr
    %xsl = layout.addr %x, @tls_hs_ch::@sigalgs_len : !llvm.ptr
    %xa = layout.addr %x, @tls_hs_ch::@alpn : !llvm.ptr
    %xal = layout.addr %x, @tls_hs_ch::@alpn_len : !llvm.ptr
    %el = func.call @tls_rd_left(%ed) : (!llvm.ptr) -> i64
    %ep = func.call @tls_hs_rd_cur(%ed) : (!llvm.ptr) -> !llvm.ptr
    cf.cond_br %is43, ^sv, ^d1
  ^d1:
    cf.cond_br %is10, ^vec2(%xg, %xgl : !llvm.ptr, !llvm.ptr), ^d2
  ^d2:
    cf.cond_br %is51, ^vec2(%xk, %xkl : !llvm.ptr, !llvm.ptr), ^d3
  ^d3:
    cf.cond_br %is13, ^vec2(%xs, %xsl : !llvm.ptr, !llvm.ptr), ^d4
  ^d4:
    cf.cond_br %is16, ^vec2(%xa, %xal : !llvm.ptr, !llvm.ptr), ^d5
  ^d5:
    cf.cond_br %is45, ^modes, ^d6
  ^d6:
    cf.cond_br %is41, ^psk, ^d7
  ^d7:
    cf.cond_br %is57, ^tp, ^d8
  ^d8:
    cf.cond_br %is0, ^sni, ^d9
  ^d9:
    cf.cond_br %is42, ^early, ^loop
  ^early:
    // Empty in a ClientHello (§4.2.10) and gone after HelloRetryRequest
    // (§4.1.2).
    %elen_bad = arith.cmpi ne, %el, %c0 : i64
    cf.cond_br %elen_bad, ^ret(%edec : i64), ^early_hrr
  ^early_hrr:
    %hrr_e = layout.load %hs, @tls_hs::@hrr_done : !llvm.ptr -> i64
    %after_hrr = arith.cmpi ne, %hrr_e, %c0 : i64
    cf.cond_br %after_hrr, ^ret(%eill : i64), ^loop
  ^sv:
    %svl_rsz = layout.size @tls_rd
    %svl = llvm.alloca %svl_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @tls_rd_vec(%ed, %c1, %svl) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %svbad = func.call @tls_hs_rd_bad(%ed) : (!llvm.ptr) -> i1
    cf.cond_br %svbad, ^ret(%edec : i64), ^svscan
  ^svscan:
    %svn = func.call @tls_rd_left(%svl) : (!llvm.ptr) -> i64
    %svp = func.call @tls_hs_rd_cur(%svl) : (!llvm.ptr) -> !llvm.ptr
    %has13 = func.call @tls_hs_u16_has(%svp, %svn, %v13) : (!llvm.ptr, i64, i64) -> i1
    %h13 = arith.extui %has13 : i1 to i64
    layout.store %h13, %x, @tls_hs_ch::@tls13 : i64, !llvm.ptr
    cf.br ^loop
  ^vec2(%slot: !llvm.ptr, %slotl: !llvm.ptr):
    // A u16-length vector filling the whole extension: keep its contents.
    %vr_rsz = layout.size @tls_rd
    %vr = llvm.alloca %vr_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @tls_rd_vec(%ed, %c2, %vr) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %vbad = func.call @tls_hs_rd_bad(%ed) : (!llvm.ptr) -> i1
    cf.cond_br %vbad, ^ret(%edec : i64), ^vkeep
  ^vkeep:
    %vp = func.call @tls_hs_rd_cur(%vr) : (!llvm.ptr) -> !llvm.ptr
    %vn = func.call @tls_rd_left(%vr) : (!llvm.ptr) -> i64
    llvm.store %vp, %slot : !llvm.ptr, !llvm.ptr
    llvm.store %vn, %slotl : i64, !llvm.ptr
    cf.br ^loop
  ^modes:
    %ml_rsz = layout.size @tls_rd
    %ml = llvm.alloca %ml_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @tls_rd_vec(%ed, %c1, %ml) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %mbad = func.call @tls_hs_rd_bad(%ed) : (!llvm.ptr) -> i1
    cf.cond_br %mbad, ^ret(%edec : i64), ^mscan
  ^mscan:
    %mn = func.call @tls_rd_left(%ml) : (!llvm.ptr) -> i64
    %mp = func.call @tls_hs_rd_cur(%ml) : (!llvm.ptr) -> !llvm.ptr
    %dhe = scf.for %i = %c0 to %mn step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %lb5 = llvm.getelementptr %mp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %lb5b = llvm.load %lb5 : !llvm.ptr -> i8
      %b = arith.extui %lb5b : i8 to i64
      %is1 = arith.cmpi eq, %b, %c1 : i64
      %e1 = arith.extui %is1 : i1 to i64
      %o = arith.ori %acc, %e1 : i64
      scf.yield %o : i64
    }
    layout.store %dhe, %x, @tls_hs_ch::@dhe : i64, !llvm.ptr
    cf.br ^loop
  ^psk:
    %ids_rsz = layout.size @tls_rd
    %ids = llvm.alloca %ids_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @tls_rd_vec(%ed, %c2, %ids) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %bstart = func.call @tls_hs_rd_cur(%ed) : (!llvm.ptr) -> !llvm.ptr
    %bl_rsz = layout.size @tls_rd
    %bl = llvm.alloca %bl_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @tls_rd_vec(%ed, %c2, %bl) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %pbad = func.call @tls_hs_rd_bad(%ed) : (!llvm.ptr) -> i1
    cf.cond_br %pbad, ^ret(%edec : i64), ^pkeep
  ^pkeep:
    layout.store %ep, %x, @tls_hs_ch::@psk : !llvm.ptr, !llvm.ptr
    layout.store %el, %x, @tls_hs_ch::@psk_len : i64, !llvm.ptr
    %bsi = llvm.ptrtoint %bstart : !llvm.ptr to i64
    %msi = llvm.ptrtoint %msg : !llvm.ptr to i64
    %boff = arith.subi %bsi, %msi : i64
    layout.store %boff, %x, @tls_hs_ch::@binders_off : i64, !llvm.ptr
    cf.br ^loop
  ^tp:
    %tq = func.call @tls_hs_quic(%hs) : (!llvm.ptr) -> i1
    cf.cond_br %tq, ^tpkeep, ^loop
  ^tpkeep:
    layout.store %ep, %x, @tls_hs_ch::@tp : !llvm.ptr, !llvm.ptr
    layout.store %el, %x, @tls_hs_ch::@tp_len : i64, !llvm.ptr
    cf.br ^loop
  ^sni:
    // server_name_list with one host_name entry (RFC 6066 §3).
    %nl_rsz = layout.size @tls_rd
    %nl = llvm.alloca %nl_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %nm_rsz = layout.size @tls_rd
    %nm = llvm.alloca %nm_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @tls_rd_vec(%ed, %c2, %nl) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %ntype = func.call @tls_rd_be(%nl, %c1) : (!llvm.ptr, i64) -> i64
    func.call @tls_rd_vec(%nl, %c2, %nm) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %nb1 = func.call @tls_hs_rd_bad(%ed) : (!llvm.ptr) -> i1
    %nb2 = func.call @tls_rd_err(%nl) : (!llvm.ptr) -> i64
    %nb2b = arith.cmpi ne, %nb2, %c0 : i64
    %nn = func.call @tls_rd_left(%nm) : (!llvm.ptr) -> i64
    %nnp = func.call @tls_hs_rd_cur(%nm) : (!llvm.ptr) -> !llvm.ptr
    %nhost = arith.cmpi ne, %ntype, %c0 : i64
    %nempty = arith.cmpi eq, %nn, %c0 : i64
    %nlong = arith.cmpi ugt, %nn, %c255 : i64
    %nb3 = arith.ori %nb1, %nb2b : i1
    %nb4 = arith.ori %nb3, %nhost : i1
    %nb5 = arith.ori %nb4, %nempty : i1
    %nbad = arith.ori %nb5, %nlong : i1
    cf.cond_br %nbad, ^ret(%edec : i64), ^snikeep
  ^snikeep:
    %ndst = layout.addr %hs, @tls_hs::@sni : !llvm.ptr
    %m2 = llvm.call @memcpy(%ndst, %nnp, %nn) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %nn, %hs, @tls_hs::@sni_len : i64, !llvm.ptr
    cf.br ^loop
  ^after:
    %has13x = layout.load %x, @tls_hs_ch::@tls13 : !llvm.ptr -> i64
    %no13 = arith.cmpi eq, %has13x, %c0 : i64
    cf.cond_br %no13, ^ret(%eproto : i64), ^suite
  ^suite:
    %cfg = func.call @tls_hs_cfg(%hs) : (!llvm.ptr) -> !llvm.ptr
    %ns = layout.load %cfg, @tls_config::@nsuites : !llvm.ptr -> i64
    %slp = func.call @tls_hs_rd_cur(%suites) : (!llvm.ptr) -> !llvm.ptr
    %sln = func.call @tls_rd_left(%suites) : (!llvm.ptr) -> i64
    %chosen = scf.for %i = %c0 to %ns step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %s = layout.load %cfg, @tls_config::@suites[%i] : !llvm.ptr -> i64
      %has = func.call @tls_hs_u16_has(%slp, %sln, %s) : (!llvm.ptr, i64, i64) -> i1
      %none = arith.cmpi eq, %acc, %c0 : i64
      %take = arith.andi %has, %none : i1
      %n2 = arith.select %take, %s, %acc : i64
      scf.yield %n2 : i64
    }
    %nosuite = arith.cmpi eq, %chosen, %c0 : i64
    cf.cond_br %nosuite, ^ret(%eHF : i64), ^suitehrr
  ^suitehrr:
    %hrr = layout.load %hs, @tls_hs::@hrr_done : !llvm.ptr -> i64
    %wasHrr = arith.cmpi ne, %hrr, %c0 : i64
    %old = layout.load %hs, @tls_hs::@suite : !llvm.ptr -> i64
    %changed = arith.cmpi ne, %old, %chosen : i64
    %sbad = arith.andi %wasHrr, %changed : i1
    cf.cond_br %sbad, ^ret(%eill : i64), ^setsuite
  ^setsuite:
    %hl = func.call @tls_suite_hl(%chosen) : (i64) -> i64
    layout.store %chosen, %hs, @tls_hs::@suite : i64, !llvm.ptr
    layout.store %hl, %hs, @tls_hs::@hl : i64, !llvm.ptr
    %isq = func.call @tls_hs_quic(%hs) : (!llvm.ptr) -> i1
    %tpl = layout.load %x, @tls_hs_ch::@tp_len : !llvm.ptr -> i64
    %tpseen = layout.load %x, @tls_hs_ch::@tp : !llvm.ptr -> !llvm.ptr
    %nullz11 = llvm.mlir.zero : !llvm.ptr
    %notp = llvm.icmp "eq" %tpseen, %nullz11 : !llvm.ptr
    %qmiss = arith.andi %isq, %notp : i1
    cf.cond_br %qmiss, ^ret(%emiss : i64), ^tpstore
  ^tpstore:
    cf.cond_br %isq, ^tpcopy, ^alpn
  ^tpcopy:
    %kcp = layout.addr %hs, @tls_hs::@peer_tp : !llvm.ptr
    %kcl = layout.addr %hs, @tls_hs::@peer_tp_len : !llvm.ptr
    %kc = func.call @tls_hs_keep_copy(%kcp, %kcl, %tpseen, %tpl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %kcbad = arith.cmpi ne, %kc, %c0 : i64
    cf.cond_br %kcbad, ^ret(%kc : i64), ^alpn
  ^alpn:
    %sa = func.call @server_alpn(%hs, %x) : (!llvm.ptr, !llvm.ptr) -> i64
    %sabad = arith.cmpi ne, %sa, %c0 : i64
    cf.cond_br %sabad, ^ret(%sa : i64), ^group
  ^group:
    %selsz = layout.size @tls_hs_sel
    %sel = llvm.alloca %selsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %gr = func.call @server_group(%hs, %x, %sel) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %grbad = arith.cmpi slt, %gr, %c0 : i64
    cf.cond_br %grbad, ^ret(%gr : i64), ^grhrr
  ^grhrr:
    %needhrr = arith.cmpi eq, %gr, %c1 : i64
    cf.cond_br %needhrr, ^sendhrr, ^pskcheck
  ^sendhrr:
    // A HelloRetryRequest rejects early data (§4.2.10).
    %seen_h = layout.load %x, @tls_hs_ch::@seen : !llvm.ptr -> i64
    %eb_h = arith.andi %seen_h, %c512x : i64
    %eo_h = arith.cmpi ne, %eb_h, %c0 : i64
    scf.if %eo_h {
      %c3h = arith.constant 3 : i64
      layout.store %c3h, %hs, @tls_hs::@early_state : i64, !llvm.ptr
    }
    %hg = layout.load %sel, @tls_hs_sel::@group : !llvm.ptr -> i64
    %hr = func.call @server_hrr(%hs, %msg, %total, %hg) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    cf.br ^ret(%hr : i64)
  ^pskcheck:
    %pr = func.call @server_psk(%hs, %msg, %x) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %prbad = arith.cmpi slt, %pr, %c0 : i64
    cf.cond_br %prbad, ^ret(%pr : i64), ^auth
  ^auth:
    %c2m = arith.constant 2 : i64
    %prb = arith.cmpi ne, %pr, %c0 : i64
    %mode2 = arith.select %prb, %c2m, %c0 : i64
    layout.store %mode2, %hs, @tls_hs::@psk_mode : i64, !llvm.ptr
    // Offered early data that server_psk did not accept is rejected.
    %seen_a = layout.load %x, @tls_hs_ch::@seen : !llvm.ptr -> i64
    %eb_a = arith.andi %seen_a, %c512x : i64
    %eo_a = arith.cmpi ne, %eb_a, %c0 : i64
    %est_a = layout.load %hs, @tls_hs::@early_state : !llvm.ptr -> i64
    %undecided = arith.cmpi eq, %est_a, %c0 : i64
    %rej_a = arith.andi %eo_a, %undecided : i1
    scf.if %rej_a {
      %c3a = arith.constant 3 : i64
      layout.store %c3a, %hs, @tls_hs::@early_state : i64, !llvm.ptr
    }
    cf.cond_br %prb, ^hello, ^needcert
  ^needcert:
    %ncert = layout.load %cfg, @tls_config::@ncerts : !llvm.ptr -> i64
    %nmcert = layout.load %cfg, @tls_config::@mldsa_ncerts : !llvm.ptr -> i64
    %anycert = arith.ori %ncert, %nmcert : i64
    %nocert = arith.cmpi eq, %anycert, %c0 : i64
    cf.cond_br %nocert, ^ret(%eHF : i64), ^sigalgs
  ^sigalgs:
    %sap = layout.load %x, @tls_hs_ch::@sigalgs : !llvm.ptr -> !llvm.ptr
    %san = layout.load %x, @tls_hs_ch::@sigalgs_len : !llvm.ptr -> i64
    %nullz12 = llvm.mlir.zero : !llvm.ptr
    %nosa = llvm.icmp "eq" %sap, %nullz12 : !llvm.ptr
    cf.cond_br %nosa, ^ret(%emiss : i64), ^edcheck
  ^edcheck:
    // A configured credential's CertificateVerify scheme must be offered
    // (§4.2.3, §4.4.2.2): the one the client lists first is used,
    // handshake_failure without one.
    %own = func.call @tls_hs_pick_scheme(%cfg, %sap, %san) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    layout.store %own, %hs, @tls_hs::@cv_scheme : i64, !llvm.ptr
    %hasown = arith.cmpi ne, %own, %c0 : i64
    cf.cond_br %hasown, ^hello, ^ret(%eHF : i64)
  ^hello:
    func.call @tls_hs_th_add(%hs, %msg, %total) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %est_k = layout.load %hs, @tls_hs::@early_state : !llvm.ptr -> i64
    %accepted = arith.cmpi eq, %est_k, %c2 : i64
    cf.cond_br %accepted, ^early_keys, ^shello
  ^early_keys:
    // 0-RTT read keys over the ClientHello, before the Handshake keys.
    %hl_k = func.call @tls_hs_hl(%hs) : (!llvm.ptr) -> i64
    %ek = func.call @tls_hs_ks_early_traffic(%hs, %hl_k) : (!llvm.ptr, i64) -> i64
    %ekbad = arith.cmpi ne, %ek, %c0 : i64
    %eint_k = func.call @tls_hs_te(%a80k) : (i64) -> i64
    cf.cond_br %ekbad, ^ret(%eint_k : i64), ^early_install
  ^early_install:
    %cet = layout.addr %hs, @tls_hs::@c_early : !llvm.ptr
    %si = func.call @tls_hs_cb_secret(%hs, %c1, %c0, %cet) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %sibad = arith.cmpi ne, %si, %c0 : i64
    cf.cond_br %sibad, ^ret(%si : i64), ^shello
  ^shello:
    %g = layout.load %sel, @tls_hs_sel::@group : !llvm.ptr -> i64
    %shp = layout.load %sel, @tls_hs_sel::@share : !llvm.ptr -> !llvm.ptr
    %shl = layout.load %sel, @tls_hs_sel::@share_len : !llvm.ptr -> i64
    %sh = func.call @server_hello(%hs, %g, %shp, %shl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^ret(%sh : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // ALPN (RFC 7301 §3.2): the first server protocol the client offers;
  // no overlap is fatal (no_application_protocol), and so is no offer at
  // all in QUIC mode with a configured list (RFC 9001 §8.1).
  func.func private @server_alpn(%hs: !llvm.ptr, %x: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %a120 = arith.constant 120 : i64
    %enoap = func.call @tls_hs_te(%a120) : (i64) -> i64
    %cfg = func.call @tls_hs_cfg(%hs) : (!llvm.ptr) -> !llvm.ptr
    %slen = layout.load %cfg, @tls_config::@alpn_len : !llvm.ptr -> i64
    %slist = layout.addr %cfg, @tls_config::@alpn : !llvm.ptr
    %cp = layout.load %x, @tls_hs_ch::@alpn : !llvm.ptr -> !llvm.ptr
    %cn = layout.load %x, @tls_hs_ch::@alpn_len : !llvm.ptr -> i64
    %nullz13 = llvm.mlir.zero : !llvm.ptr
    %nocl = llvm.icmp "eq" %cp, %nullz13 : !llvm.ptr
    %nosrv = arith.cmpi eq, %slen, %c0 : i64
    // QUIC needs a negotiated protocol (RFC 9001 §8.1): a configured
    // server ALPN and a client offering none is no_application_protocol.
    %isq = func.call @tls_hs_quic(%hs) : (!llvm.ptr) -> i1
    %t = arith.constant true
    %srvset = arith.xori %nosrv, %t : i1
    %qmiss0 = arith.andi %isq, %srvset : i1
    %qmiss = arith.andi %qmiss0, %nocl : i1
    cf.cond_br %qmiss, ^ret(%enoap : i64), ^opt
  ^opt:
    %skip = arith.ori %nocl, %nosrv : i1
    cf.cond_br %skip, ^ret(%c0 : i64), ^walk(%c0 : i64)
  ^walk(%pos: i64):
    %end = arith.cmpi uge, %pos, %slen : i64
    cf.cond_br %end, ^ret(%enoap : i64), ^try
  ^try:
    %lb6 = llvm.getelementptr %slist[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lb6b = llvm.load %lb6 : !llvm.ptr -> i8
    %l = arith.extui %lb6b : i8 to i64
    %p1 = arith.addi %pos, %c1 : i64
    %name = llvm.getelementptr %slist[%p1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %next = arith.addi %p1, %l : i64
    %has = func.call @tls_hs_alpn_has(%cp, %cn, %name, %l) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    cf.cond_br %has, ^take, ^walk(%next : i64)
  ^take:
    %dst = layout.addr %hs, @tls_hs::@alpn : !llvm.ptr
    %m = llvm.call @memcpy(%dst, %name, %l) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %l, %hs, @tls_hs::@alpn_len : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // Group selection: the first server group the client sent a share for
  // (sel = {group, share ptr, share len}, returns 0), else the first
  // server group the client supports (sel[0], returns 1: send an HRR).
  func.func private @server_group(%hs: !llvm.ptr, %x: !llvm.ptr, %sel: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %a40 = arith.constant 40 : i64
    %a47 = arith.constant 47 : i64
    %a50 = arith.constant 50 : i64
    %a109 = arith.constant 109 : i64
    %eHF = func.call @tls_hs_te(%a40) : (i64) -> i64
    %eill = func.call @tls_hs_te(%a47) : (i64) -> i64
    %edec = func.call @tls_hs_te(%a50) : (i64) -> i64
    %emiss = func.call @tls_hs_te(%a109) : (i64) -> i64
    %cfg = func.call @tls_hs_cfg(%hs) : (!llvm.ptr) -> !llvm.ptr
    %ng = layout.load %cfg, @tls_config::@ngroups : !llvm.ptr -> i64
    %gp = layout.load %x, @tls_hs_ch::@groups : !llvm.ptr -> !llvm.ptr
    %gn = layout.load %x, @tls_hs_ch::@groups_len : !llvm.ptr -> i64
    %kp = layout.load %x, @tls_hs_ch::@shares : !llvm.ptr -> !llvm.ptr
    %kn = layout.load %x, @tls_hs_ch::@shares_len : !llvm.ptr -> i64
    %nullz14 = llvm.mlir.zero : !llvm.ptr
    %nog = llvm.icmp "eq" %gp, %nullz14 : !llvm.ptr
    %nullz15 = llvm.mlir.zero : !llvm.ptr
    // Readers for the key_share walk, allocated once: the walk runs per
    // client-supplied entry, so no stack may grow inside it.
    %ks_rsz = layout.size @tls_rd
    %ks = llvm.alloca %ks_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sh = llvm.alloca %ks_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %nok = llvm.icmp "eq" %kp, %nullz15 : !llvm.ptr
    %miss = arith.ori %nog, %nok : i1
    cf.cond_br %miss, ^ret(%emiss : i64), ^scan(%c0 : i64)
  ^scan(%i: i64):
    %done = arith.cmpi eq, %i, %ng : i64
    cf.cond_br %done, ^nohit, ^try
  ^try:
    %g = layout.load %cfg, @tls_config::@groups[%i] : !llvm.ptr -> i64
    func.call @tls_rd_init(%ks, %kp, %kn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    cf.br ^entries
  ^entries:
    %left = func.call @tls_rd_left(%ks) : (!llvm.ptr) -> i64
    %end = arith.cmpi eq, %left, %c0 : i64
    %i1 = arith.addi %i, %c1 : i64
    cf.cond_br %end, ^scan(%i1 : i64), ^entry
  ^entry:
    %eg = func.call @tls_rd_be(%ks, %c2) : (!llvm.ptr, i64) -> i64
    func.call @tls_rd_vec(%ks, %c2, %sh) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %ke = func.call @tls_rd_err(%ks) : (!llvm.ptr) -> i64
    %kbad = arith.cmpi ne, %ke, %c0 : i64
    cf.cond_br %kbad, ^ret(%edec : i64), ^match
  ^match:
    %hit = arith.cmpi eq, %eg, %g : i64
    cf.cond_br %hit, ^found, ^entries
  ^found:
    %sp = func.call @tls_hs_rd_cur(%sh) : (!llvm.ptr) -> !llvm.ptr
    %sl = func.call @tls_rd_left(%sh) : (!llvm.ptr) -> i64
    // After an HRR the share must be for the requested group.
    %hrr = layout.load %hs, @tls_hs::@hrr_done : !llvm.ptr -> i64
    %hg = layout.load %hs, @tls_hs::@hrr_group : !llvm.ptr -> i64
    %was = arith.cmpi ne, %hrr, %c0 : i64
    %other = arith.cmpi ne, %g, %hg : i64
    %bad = arith.andi %was, %other : i1
    cf.cond_br %bad, ^ret(%eill : i64), ^take
  ^take:
    layout.store %g, %sel, @tls_hs_sel::@group : i64, !llvm.ptr
    layout.store %sp, %sel, @tls_hs_sel::@share : !llvm.ptr, !llvm.ptr
    layout.store %sl, %sel, @tls_hs_sel::@share_len : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^nohit:
    %hrr2 = layout.load %hs, @tls_hs::@hrr_done : !llvm.ptr -> i64
    %again = arith.cmpi ne, %hrr2, %c0 : i64
    cf.cond_br %again, ^ret(%eill : i64), ^support(%c0 : i64)
  ^support(%j: i64):
    %sdone = arith.cmpi eq, %j, %ng : i64
    cf.cond_br %sdone, ^ret(%eHF : i64), ^stry
  ^stry:
    %g2 = layout.load %cfg, @tls_config::@groups[%j] : !llvm.ptr -> i64
    %sup = func.call @tls_hs_u16_has(%gp, %gn, %g2) : (!llvm.ptr, i64, i64) -> i1
    %j1 = arith.addi %j, %c1 : i64
    cf.cond_br %sup, ^hrr(%g2 : i64), ^support(%j1 : i64)
  ^hrr(%hgsel: i64):
    layout.store %hgsel, %sel, @tls_hs_sel::@group : i64, !llvm.ptr
    cf.br ^ret(%c1 : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // Early data verdict for an accepted PSK whose ticket plaintext is pt
  // and obfuscated_ticket_age obf (§4.2.10, §8; RFC 9001 §4.6): @early_state
  // becomes 2 (accept) or 3 (reject) when the ClientHello offered it.  The
  // ticket id enters the strike register last, so only an otherwise
  // acceptable attempt uses it up.
  func.func private @early_decide(%hs: !llvm.ptr, %x: !llvm.ptr, %pt: !llvm.ptr, %obf: i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %c118 = arith.constant 118 : i64
    %c512 = arith.constant 512 : i64
    %mask32 = arith.constant 4294967295 : i64
    %mil = arith.constant 1000000 : i64
    %bil = arith.constant 1000000000 : i64
    %window = arith.constant 10000 : i64
    %z32 = arith.constant 0 : i32
    %seen = layout.load %x, @tls_hs_ch::@seen : !llvm.ptr -> i64
    %eb = arith.andi %seen, %c512 : i64
    %offered = arith.cmpi ne, %eb, %c0 : i64
    cf.cond_br %offered, ^policy, ^done
  ^policy:
    // Enabled, QUIC, no HelloRetryRequest, a ticket that allows it, the
    // same suite.
    %cfg = func.call @tls_hs_cfg(%hs) : (!llvm.ptr) -> !llvm.ptr
    %en = layout.load %cfg, @tls_config::@early_on : !llvm.ptr -> i64
    %isq = func.call @tls_hs_quic(%hs) : (!llvm.ptr) -> i1
    %hrr = layout.load %hs, @tls_hs::@hrr_done : !llvm.ptr -> i64
    %mp = llvm.getelementptr %pt[66] : (!llvm.ptr) -> !llvm.ptr, i8
    %maxe = func.call @tls_hs_get_be(%mp, %c4) : (!llvm.ptr, i64) -> i64
    %tsuite = func.call @tls_hs_get_be(%pt, %c2) : (!llvm.ptr, i64) -> i64
    %suite = layout.load %hs, @tls_hs::@suite : !llvm.ptr -> i64
    %p0 = arith.cmpi ne, %en, %c0 : i64
    %p1 = arith.cmpi eq, %hrr, %c0 : i64
    %p2 = arith.cmpi ne, %maxe, %c0 : i64
    %p3 = arith.cmpi eq, %tsuite, %suite : i64
    %q0 = arith.andi %p0, %isq : i1
    %q1 = arith.andi %q0, %p1 : i1
    %q2 = arith.andi %q1, %p2 : i1
    %q3 = arith.andi %q2, %p3 : i1
    cf.cond_br %q3, ^alpn, ^verdict(%c3 : i64)
  ^alpn:
    %lb7 = llvm.getelementptr %pt[%c118] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lb7b = llvm.load %lb7 : !llvm.ptr -> i8
    %tal = arith.extui %lb7b : i8 to i64
    %nal = layout.load %hs, @tls_hs::@alpn_len : !llvm.ptr -> i64
    %lsame = arith.cmpi eq, %tal, %nal : i64
    cf.cond_br %lsame, ^alpn_bytes, ^verdict(%c3 : i64)
  ^alpn_bytes:
    %ta = llvm.getelementptr %pt[119] : (!llvm.ptr) -> !llvm.ptr, i8
    %na = layout.addr %hs, @tls_hs::@alpn : !llvm.ptr
    %ac = llvm.call @memcmp(%ta, %na, %nal) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %asame = arith.cmpi eq, %ac, %z32 : i32
    cf.cond_br %asame, ^ctx, ^verdict(%c3 : i64)
  ^ctx:
    %ctx = layout.load %cfg, @tls_config::@early_ctx : !llvm.ptr -> !llvm.ptr
    %ctxl = layout.load %cfg, @tls_config::@early_ctx_len : !llvm.ptr -> i64
    %h = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @sha256_digest(%h, %ctx, %ctxl) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %th = llvm.getelementptr %pt[86] : (!llvm.ptr) -> !llvm.ptr, i8
    %hc = llvm.call @memcmp(%h, %th, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %hsame = arith.cmpi eq, %hc, %z32 : i32
    cf.cond_br %hsame, ^fresh, ^verdict(%c3 : i64)
  ^fresh:
    // §8.3: the client's view of the ticket age (obfuscated age minus
    // age_add, mod 2^32) within 10 s of the server's.
    %ap = llvm.getelementptr %pt[50] : (!llvm.ptr) -> !llvm.ptr, i8
    %add = func.call @tls_hs_get_be(%ap, %c4) : (!llvm.ptr, i64) -> i64
    %cd = arith.subi %obf, %add : i64
    %client_ms = arith.andi %cd, %mask32 : i64
    %ip = llvm.getelementptr %pt[54] : (!llvm.ptr) -> !llvm.ptr, i8
    %issued = llvm.load %ip {alignment = 1 : i64} : !llvm.ptr -> i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %sns = arith.subi %now, %issued : i64
    %server_ms = arith.divui %sns, %mil : i64
    %d = arith.subi %client_ms, %server_ms : i64
    %nd = arith.subi %c0, %d : i64
    %neg = arith.cmpi slt, %d, %c0 : i64
    %ad = arith.select %neg, %nd, %d : i64
    %close = arith.cmpi ule, %ad, %window : i64
    cf.cond_br %close, ^strike, ^verdict(%c3 : i64)
  ^strike:
    // §8.1: single use; the id is remembered until the ticket expires.
    %reg = layout.load %cfg, @tls_config::@strike : !llvm.ptr -> !llvm.ptr
    %nullz16 = llvm.mlir.zero : !llvm.ptr
    %noreg = llvm.icmp "eq" %reg, %nullz16 : !llvm.ptr
    cf.cond_br %noreg, ^verdict(%c3 : i64), ^use
  ^use:
    %lp = llvm.getelementptr %pt[62] : (!llvm.ptr) -> !llvm.ptr, i8
    %life = func.call @tls_hs_get_be(%lp, %c4) : (!llvm.ptr, i64) -> i64
    %lifens = arith.muli %life, %bil : i64
    %expiry = arith.addi %issued, %lifens : i64
    %id = llvm.getelementptr %pt[70] : (!llvm.ptr) -> !llvm.ptr, i8
    %su = func.call @tls_strike_use(%reg, %id, %expiry, %now) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %fresh_id = arith.cmpi eq, %su, %c0 : i64
    %v = arith.select %fresh_id, %c2, %c3 : i64
    cf.br ^verdict(%v : i64)
  ^verdict(%r: i64):
    layout.store %r, %hs, @tls_hs::@early_state : i64, !llvm.ptr
    cf.br ^done
  ^done:
    return
  }

  // PSK resumption: 1 accepted (binder verified), 0 not offered or not
  // usable (full handshake), or an error (bad binder: decrypt_error).
  func.func private @server_psk(%hs: !llvm.ptr, %msg: !llvm.ptr, %x: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c48 = arith.constant 48 : i64
    %c374 = arith.constant 374 : i64
    %a47 = arith.constant 47 : i64
    %a50 = arith.constant 50 : i64
    %a51 = arith.constant 51 : i64
    %a80 = arith.constant 80 : i64
    %eill = func.call @tls_hs_te(%a47) : (i64) -> i64
    %edec = func.call @tls_hs_te(%a50) : (i64) -> i64
    %edecr = func.call @tls_hs_te(%a51) : (i64) -> i64
    %eint = func.call @tls_hs_te(%a80) : (i64) -> i64
    %pp = layout.load %x, @tls_hs_ch::@psk : !llvm.ptr -> !llvm.ptr
    %pl = layout.load %x, @tls_hs_ch::@psk_len : !llvm.ptr -> i64
    %dhe = layout.load %x, @tls_hs_ch::@dhe : !llvm.ptr -> i64
    %cfg = func.call @tls_hs_cfg(%hs) : (!llvm.ptr) -> !llvm.ptr
    %tickets = layout.load %cfg, @tls_config::@tickets : !llvm.ptr -> i64
    %nullz17 = llvm.mlir.zero : !llvm.ptr
    %nopsk = llvm.icmp "eq" %pp, %nullz17 : !llvm.ptr
    %nodhe = arith.cmpi eq, %dhe, %c0 : i64
    %notk = arith.cmpi eq, %tickets, %c0 : i64
    %s0 = arith.ori %nopsk, %nodhe : i1
    %skip = arith.ori %s0, %notk : i1
    cf.cond_br %skip, ^ret(%c0 : i64), ^parse
  ^parse:
    %r_rsz = layout.size @tls_rd
    %r = llvm.alloca %r_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ids_rsz = layout.size @tls_rd
    %ids = llvm.alloca %ids_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %id_rsz = layout.size @tls_rd
    %id = llvm.alloca %id_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %bl_rsz = layout.size @tls_rd
    %bl = llvm.alloca %bl_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %b_rsz = layout.size @tls_rd
    %b = llvm.alloca %b_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @tls_rd_init(%r, %pp, %pl) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_rd_vec(%r, %c2, %ids) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @tls_rd_vec(%r, %c2, %bl) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @tls_rd_vec(%ids, %c2, %id) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %age = func.call @tls_rd_be(%ids, %c4) : (!llvm.ptr, i64) -> i64
    func.call @tls_rd_vec(%bl, %c1, %b) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %e1 = func.call @tls_hs_rd_bad(%r) : (!llvm.ptr) -> i1
    %e2 = func.call @tls_rd_err(%ids) : (!llvm.ptr) -> i64
    %e3 = func.call @tls_rd_err(%bl) : (!llvm.ptr) -> i64
    %e23 = arith.ori %e2, %e3 : i64
    %e23b = arith.cmpi ne, %e23, %c0 : i64
    %bad = arith.ori %e1, %e23b : i1
    cf.cond_br %bad, ^ret(%edec : i64), ^open
  ^open:
    %hl = func.call @tls_hs_hl(%hs) : (!llvm.ptr) -> i64
    %tl = func.call @tls_rd_left(%id) : (!llvm.ptr) -> i64
    %tp = func.call @tls_hs_rd_cur(%id) : (!llvm.ptr) -> !llvm.ptr
    %pt = llvm.alloca %c374 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %ok = func.call @ticket_open(%hs, %tp, %tl, %hl, %pt) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %use = arith.cmpi eq, %ok, %c1 : i64
    cf.cond_br %use, ^binder, ^ret(%c0 : i64)
  ^binder:
    %bn = func.call @tls_rd_left(%b) : (!llvm.ptr) -> i64
    %bp = func.call @tls_hs_rd_cur(%b) : (!llvm.ptr) -> !llvm.ptr
    %blen_ok = arith.cmpi eq, %bn, %hl : i64
    cf.cond_br %blen_ok, ^compute, ^wiped(%edecr : i64)
  ^compute:
    %want = llvm.alloca %c48 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %boff = layout.load %x, @tls_hs_ch::@binders_off : !llvm.ptr -> i64
    %psk = layout.addr %hs, @tls_hs::@psk : !llvm.ptr
    %br = func.call @tls_hs_binder(%hs, %hl, %psk, %msg, %boff, %want) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %eq = llvm.call @ct_memeq(%want, %bp, %hl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %brbad = arith.cmpi ne, %br, %c0 : i64
    cf.cond_br %brbad, ^wiped(%eint : i64), ^verdict
  ^verdict:
    %match = arith.cmpi eq, %eq, %c1 : i64
    cf.cond_br %match, ^early, ^wiped(%edecr : i64)
  ^early:
    func.call @early_decide(%hs, %x, %pt, %age) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    cf.br ^wiped(%c1 : i64)
  ^wiped(%wv: i64):
    llvm.call @ct_wipe(%pt, %c374) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%wv : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // ServerHello, handshake keys and the server's first flight; the
  // ClientHello is already in the transcript.
  func.func private @server_hello(%hs: !llvm.ptr, %g: i64, %share: !llvm.ptr, %slen: i64) -> i64 {
    %true = arith.constant true
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c12 = arith.constant 12 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c2048 = arith.constant 2048 : i64
    %v12 = arith.constant 771 : i64
    %v13 = arith.constant 772 : i64
    %t_sv = arith.constant 43 : i64
    %t_ks = arith.constant 51 : i64
    %t_psk = arith.constant 41 : i64
    %enomem = arith.constant -12 : i64
    %a80 = arith.constant 80 : i64
    %eint = func.call @tls_hs_te(%a80) : (i64) -> i64
    layout.store %g, %hs, @tls_hs::@group : i64, !llvm.ptr
    %scra, %scrm, %buf = func.call @tls_hs_scratch_buf(%c2048) : (i64) -> (!llvm.ptr, i64, !llvm.ptr)
    %nullz18 = llvm.mlir.zero : !llvm.ptr
    %nb = llvm.icmp "eq" %buf, %nullz18 : !llvm.ptr
    cf.cond_br %nb, ^nomem, ^build
  ^nomem:
    return %enomem : i64
  ^build:
    %shared = llvm.alloca %c64 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %w_rsz = layout.size @tls_rd
    %w = llvm.alloca %w_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @tls_wr_init(%w, %buf, %c2048) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_wr_be(%w, %c2, %c1) : (!llvm.ptr, i64, i64) -> ()
    %m0 = func.call @tls_wr_open(%w, %c3) : (!llvm.ptr, i64) -> i64
    func.call @tls_wr_be(%w, %v12, %c2) : (!llvm.ptr, i64, i64) -> ()
    %rnd = func.call @tls_wr_skip(%w, %c32) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @rng_bytes(%rnd, %c32) : (!llvm.ptr, i64) -> ()
    %sidl = layout.load %hs, @tls_hs::@sid_len : !llvm.ptr -> i64
    %sid = layout.addr %hs, @tls_hs::@sid : !llvm.ptr
    func.call @tls_wr_be(%w, %sidl, %c1) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_bytes(%w, %sid, %sidl) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %suite = layout.load %hs, @tls_hs::@suite : !llvm.ptr -> i64
    func.call @tls_wr_be(%w, %suite, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_be(%w, %c0, %c1) : (!llvm.ptr, i64, i64) -> ()
    %ex = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
    func.call @tls_wr_be(%w, %t_sv, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_be(%w, %c2, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_be(%w, %v13, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_be(%w, %t_ks, %c2) : (!llvm.ptr, i64, i64) -> ()
    %ka = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
    func.call @tls_wr_be(%w, %g, %c2) : (!llvm.ptr, i64, i64) -> ()
    %kb = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
    %sl = func.call @tls_hs_kex_server(%g, %share, %slen, %w, %shared) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    func.call @tls_wr_close(%w, %kb, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_close(%w, %ka, %c2) : (!llvm.ptr, i64, i64) -> ()
    %mode = layout.load %hs, @tls_hs::@psk_mode : !llvm.ptr -> i64
    %resumed = arith.cmpi eq, %mode, %c2 : i64
    scf.if %resumed {
      func.call @tls_wr_be(%w, %t_psk, %c2) : (!llvm.ptr, i64, i64) -> ()
      func.call @tls_wr_be(%w, %c2, %c2) : (!llvm.ptr, i64, i64) -> ()
      func.call @tls_wr_be(%w, %c0, %c2) : (!llvm.ptr, i64, i64) -> ()
    }
    func.call @tls_wr_close(%w, %ex, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_close(%w, %m0, %c3) : (!llvm.ptr, i64, i64) -> ()
    %kbad = arith.cmpi slt, %sl, %c0 : i64
    cf.cond_br %kbad, ^out(%sl : i64), ^werr
  ^werr:
    %we = func.call @tls_wr_err(%w) : (!llvm.ptr) -> i64
    %webad = arith.cmpi ne, %we, %c0 : i64
    cf.cond_br %webad, ^out(%eint : i64), ^send
  ^send:
    %n = func.call @tls_wr_pos(%w) : (!llvm.ptr) -> i64
    func.call @tls_hs_th_add(%hs, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %er = func.call @tls_hs_cb_emit(%hs, %c0, %buf, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %erbad = arith.cmpi ne, %er, %c0 : i64
    cf.cond_br %erbad, ^out(%er : i64), ^keys
  ^keys:
    %kr = func.call @tls_hs_ks_handshake(%hs, %shared, %sl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %krbad = arith.cmpi ne, %kr, %c0 : i64
    cf.cond_br %krbad, ^out(%eint : i64), ^install
  ^install:
    %shs = layout.addr %hs, @tls_hs::@s_hs : !llvm.ptr
    %chs = layout.addr %hs, @tls_hs::@c_hs : !llvm.ptr
    %s1 = func.call @tls_hs_cb_secret(%hs, %c2, %c1, %shs) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %s1bad = arith.cmpi ne, %s1, %c0 : i64
    cf.cond_br %s1bad, ^out(%s1 : i64), ^install2
  ^install2:
    %s2 = func.call @tls_hs_cb_secret(%hs, %c2, %c0, %chs) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %s2bad = arith.cmpi ne, %s2, %c0 : i64
    cf.cond_br %s2bad, ^out(%s2 : i64), ^flight
  ^flight:
    %fr = func.call @server_flight(%hs) : (!llvm.ptr) -> i64
    %frbad = arith.cmpi ne, %fr, %c0 : i64
    cf.cond_br %frbad, ^out(%fr : i64), ^master
  ^master:
    %mr = func.call @tls_hs_ks_master(%hs) : (!llvm.ptr) -> i64
    %mrbad = arith.cmpi ne, %mr, %c0 : i64
    cf.cond_br %mrbad, ^out(%eint : i64), ^expect
  ^expect:
    // After a CertificateRequest the client Finished also covers its
    // Certificate (and CertificateVerify): expected once they arrived.
    %creq = layout.load %hs, @tls_hs::@cert_requested : !llvm.ptr -> i64
    %asked = arith.cmpi ne, %creq, %c0 : i64
    %notasked = arith.xori %asked, %true : i1
    scf.if %notasked {
      func.call @expect_cfin(%hs) : (!llvm.ptr) -> ()
    }
    %sap = layout.addr %hs, @tls_hs::@s_ap : !llvm.ptr
    %s3 = func.call @tls_hs_cb_secret(%hs, %c3, %c1, %sap) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %c12s = arith.constant 12 : i64
    %c13s = arith.constant 13 : i64
    %next = arith.select %asked, %c13s, %c12s : i64
    layout.store %next, %hs, @tls_hs::@state : i64, !llvm.ptr
    cf.br ^out(%s3 : i64)
  ^out(%res: i64):
    llvm.call @ct_wipe(%shared, %c64) : (!llvm.ptr, i64) -> ()
    func.call @tls_hs_scratch_done(%scra, %scrm) : (!llvm.ptr, i64) -> ()
    return %res : i64
  }

  // Client Certificate after a CertificateRequest (§4.4.2): an empty list
  // is certificate_required under client_auth mode 2 (§4.4.2.4) and
  // accepted under mode 1 (the client Finished follows); a chain is
  // validated for clientAuth (peer_chain, purpose 2) and its
  // CertificateVerify must follow.
  func.func @tls_hs_server_ccert(%hs: !llvm.ptr, %msg: !llvm.ptr, %total: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %a116 = arith.constant 116 : i64
    %ereq = func.call @tls_hs_te(%a116) : (i64) -> i64
    %n = func.call @tls_hs_peer_chain(%hs, %msg, %total, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %err = arith.cmpi slt, %n, %c0 : i64
    cf.cond_br %err, ^ret(%n : i64), ^count
  ^count:
    %none = arith.cmpi eq, %n, %c0 : i64
    cf.cond_br %none, ^empty, ^chain
  ^empty:
    %cfg = func.call @tls_hs_cfg(%hs) : (!llvm.ptr) -> !llvm.ptr
    %mode = layout.load %cfg, @tls_config::@client_auth : !llvm.ptr -> i64
    %required = arith.cmpi eq, %mode, %c2 : i64
    cf.cond_br %required, ^ret(%ereq : i64), ^anon
  ^anon:
    func.call @expect_cfin(%hs) : (!llvm.ptr) -> ()
    layout.store %c12, %hs, @tls_hs::@state : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^chain:
    layout.store %c14, %hs, @tls_hs::@state : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  // Client CertificateVerify (§4.4.3, client context string), then the
  // client Finished is expected.
  func.func @tls_hs_server_ccv(%hs: !llvm.ptr, %msg: !llvm.ptr, %total: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c12 = arith.constant 12 : i64
    %false = arith.constant false
    %v = func.call @tls_hs_check_cv(%hs, %msg, %total, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> i64
    %ok = arith.cmpi eq, %v, %c0 : i64
    scf.if %ok {
      func.call @expect_cfin(%hs) : (!llvm.ptr) -> ()
      layout.store %c12, %hs, @tls_hs::@state : i64, !llvm.ptr
    }
    return %v : i64
  }

  // Client Finished (§4.4.4); then session tickets.
  func.func @tls_hs_server_fin(%hs: !llvm.ptr, %msg: !llvm.ptr, %total: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %a50 = arith.constant 50 : i64
    %a51 = arith.constant 51 : i64
    %a80 = arith.constant 80 : i64
    %edec = func.call @tls_hs_te(%a50) : (i64) -> i64
    %edecr = func.call @tls_hs_te(%a51) : (i64) -> i64
    %eint = func.call @tls_hs_te(%a80) : (i64) -> i64
    %hl = func.call @tls_hs_hl(%hs) : (!llvm.ptr) -> i64
    %blen = arith.subi %total, %c4 : i64
    %lok = arith.cmpi eq, %blen, %hl : i64
    cf.cond_br %lok, ^check, ^ret(%edec : i64)
  ^check:
    %body = llvm.getelementptr %msg[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %cfin = layout.addr %hs, @tls_hs::@client_fin : !llvm.ptr
    %eq = llvm.call @ct_memeq(%cfin, %body, %hl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %good = arith.cmpi eq, %eq, %c1 : i64
    cf.cond_br %good, ^accept, ^ret(%edecr : i64)
  ^accept:
    func.call @tls_hs_th_add(%hs, %msg, %total) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %rr = func.call @tls_hs_ks_res(%hs) : (!llvm.ptr) -> i64
    %rbad = arith.cmpi ne, %rr, %c0 : i64
    cf.cond_br %rbad, ^ret(%eint : i64), ^install
  ^install:
    %cap = layout.addr %hs, @tls_hs::@c_ap : !llvm.ptr
    %s = func.call @tls_hs_cb_secret(%hs, %c3, %c0, %cap) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %sbad = arith.cmpi ne, %s, %c0 : i64
    cf.cond_br %sbad, ^ret(%s : i64), ^done
  ^done:
    layout.store %c7, %hs, @tls_hs::@state : i64, !llvm.ptr
    %cfg = func.call @tls_hs_cfg(%hs) : (!llvm.ptr) -> !llvm.ptr
    %n = layout.load %cfg, @tls_config::@tickets : !llvm.ptr -> i64
    cf.br ^tickets(%c0 : i64)
  ^tickets(%i: i64):
    %more = arith.cmpi ult, %i, %n : i64
    cf.cond_br %more, ^one, ^ret(%c0 : i64)
  ^one:
    %t = func.call @send_ticket(%hs) : (!llvm.ptr) -> i64
    %tbad = arith.cmpi ne, %t, %c0 : i64
    %i1 = arith.addi %i, %c1 : i64
    cf.cond_br %tbad, ^ret(%t : i64), ^tickets(%i1 : i64)
  ^ret(%v: i64):
    return %v : i64
  }
}
