// TLS 1.3 handshake, client side (net/tls/hs_client.mlir; RFC 8446 §4):
// PSK and early-data offers, ClientHello, HelloRetryRequest, ServerHello,
// EncryptedExtensions, CertificateRequest, the server's Certificate,
// CertificateVerify and Finished, and NewSessionTicket.  The handshake
// object, API and shared machinery are net/tls/hs_common.mlir.
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @ct_wipe(!llvm.ptr, i64)
  llvm.func @ct_memeq(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @rng_bytes(!llvm.ptr, i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @ipa_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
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
  func.func private @tls_hs_te(i64) -> i64
  func.func private @tls_hs_hl(!llvm.ptr) -> i64
  func.func private @tls_hs_cfg(!llvm.ptr) -> !llvm.ptr
  func.func private @tls_hs_quic(!llvm.ptr) -> i1
  func.func private @tls_hs_scratch_buf(i64) -> (!llvm.ptr, i64, !llvm.ptr)
  func.func private @tls_hs_scratch_done(!llvm.ptr, i64)
  func.func private @tls_hs_rd_bad(!llvm.ptr) -> i1
  func.func private @tls_hs_rd_cur(!llvm.ptr) -> !llvm.ptr
  func.func private @tls_hs_cb_secret_as(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @tls_hs_cb_secret(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @tls_hs_cb_emit(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @tls_hs_th_add(!llvm.ptr, !llvm.ptr, i64)
  func.func private @tls_hs_th_get(!llvm.ptr, !llvm.ptr)
  func.func private @tls_hs_list_find(!llvm.ptr, i64, i64) -> i64
  func.func private @tls_hs_alpn_has(!llvm.ptr, i64, !llvm.ptr, i64) -> i1
  func.func private @tls_hs_ks_handshake(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_hs_ks_master(!llvm.ptr) -> i64
  func.func private @tls_hs_ks_res(!llvm.ptr) -> i64
  func.func private @tls_hs_binder(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @tls_hs_ks_early_traffic(!llvm.ptr, i64) -> i64
  func.func private @tls_hs_kex_client(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @tls_hs_kex_client_finish(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @tls_hs_pick_scheme(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_hs_peer_chain(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  func.func private @tls_hs_check_cv(!llvm.ptr, !llvm.ptr, i64, i1) -> i64
  func.func private @tls_hs_write_cert(!llvm.ptr, !llvm.ptr, i64)
  func.func private @tls_hs_auth_bytes(!llvm.ptr) -> i64
  func.func private @tls_hs_write_cv(!llvm.ptr, !llvm.ptr, i64, i1) -> i64

  llvm.mlir.global external constant @tls_hs_l_resumption("resumption") {addr_space = 0 : i32}
  llvm.mlir.global external constant @tls_hs_sig_algs("\09\05\08\07\04\03\05\03\06\03\08\04\08\05\08\06\08\09\08\0A\08\0B\04\01\05\01\06\01") {addr_space = 0 : i32}
  // SHA-256("HelloRetryRequest"), the ServerHello.random of an HRR (§4.1.3).
  llvm.mlir.global external constant @tls_hs_hrr_random("\CF\21\AD\74\E5\9A\61\11\BE\1D\8C\02\1E\65\B8\91\C2\A2\11\16\7A\BB\8C\5E\07\9E\09\E2\C8\A8\33\9C") {addr_space = 0 : i32}

  //===-- client --------------------------------------------------------===//

  // Offers the configured session when it is still alive and its hash
  // matches an offered suite (after an HRR: the selected suite).  Copies
  // the PSK and returns the session, or null.
  func.func private @psk_offer(%hs: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c48 = arith.constant 48 : i64
    %c1 = arith.constant 1 : i64
    %bil = arith.constant 1000000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cfg = func.call @tls_hs_cfg(%hs) : (!llvm.ptr) -> !llvm.ptr
    %s = layout.load %cfg, @tls_config::@session : !llvm.ptr -> !llvm.ptr
    %nullz3 = llvm.mlir.zero : !llvm.ptr
    %ns = llvm.icmp "eq" %s, %nullz3 : !llvm.ptr
    cf.cond_br %ns, ^no, ^valid
  ^valid:
    %v = layout.load %s, @tls_session::@valid : !llvm.ptr -> i64
    %isv = arith.cmpi ne, %v, %c0 : i64
    cf.cond_br %isv, ^age, ^no
  ^age:
    %life = layout.load %s, @tls_session::@lifetime_s : !llvm.ptr -> i64
    %recv = layout.load %s, @tls_session::@received_ns : !llvm.ptr -> i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %el = arith.subi %now, %recv : i64
    %lim = arith.muli %life, %bil : i64
    %alive = arith.cmpi ult, %el, %lim : i64
    cf.cond_br %alive, ^suite, ^no
  ^suite:
    %ssuite = layout.load %s, @tls_session::@suite : !llvm.ptr -> i64
    %shl = func.call @tls_suite_hl(%ssuite) : (i64) -> i64
    %hrr = layout.load %hs, @tls_hs::@hrr_done : !llvm.ptr -> i64
    %after = arith.cmpi ne, %hrr, %c0 : i64
    cf.cond_br %after, ^hrrcheck, ^listcheck
  ^hrrcheck:
    %hl = func.call @tls_hs_hl(%hs) : (!llvm.ptr) -> i64
    %same = arith.cmpi eq, %hl, %shl : i64
    cf.cond_br %same, ^take(%shl : i64), ^no
  ^listcheck:
    %nsu = layout.load %cfg, @tls_config::@nsuites : !llvm.ptr -> i64
    %idxl = layout.addr %cfg, @tls_config::@suites : !llvm.ptr
    %idx = func.call @tls_hs_list_find(%idxl, %nsu, %ssuite) : (!llvm.ptr, i64, i64) -> i64
    %found = arith.cmpi sge, %idx, %c0 : i64
    cf.cond_br %found, ^take(%shl : i64), ^no
  ^take(%h: i64):
    %src = layout.addr %s, @tls_session::@psk : !llvm.ptr
    %dst = layout.addr %hs, @tls_hs::@psk : !llvm.ptr
    %m = llvm.call @memcpy(%dst, %src, %c48) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %h, %hs, @tls_hs::@psk_hl : i64, !llvm.ptr
    layout.store %c1, %hs, @tls_hs::@psk_mode : i64, !llvm.ptr
    return %s : !llvm.ptr
  ^no:
    layout.store %c0, %hs, @tls_hs::@psk_mode : i64, !llvm.ptr
    return %null : !llvm.ptr
  }

  // 1 when the ClientHello offers early data with the session sess just
  // chosen by psk_offer (null = none): QUIC mode, enabled, no
  // HelloRetryRequest yet, max_early_data > 0 and the session's ALPN among
  // the configured ones (or no ALPN on either, §4.2.10).  Keeps the
  // session's suite and ALPN for checking EncryptedExtensions and its
  // transport parameters for tls_hs_early_tp.
  func.func private @early_offer(%hs: !llvm.ptr, %sess: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %f = arith.constant false
    %t = arith.constant true
    %nullz4 = llvm.mlir.zero : !llvm.ptr
    %ns = llvm.icmp "eq" %sess, %nullz4 : !llvm.ptr
    cf.cond_br %ns, ^ret(%f : i1), ^mode
  ^mode:
    %cfg = func.call @tls_hs_cfg(%hs) : (!llvm.ptr) -> !llvm.ptr
    %isq = func.call @tls_hs_quic(%hs) : (!llvm.ptr) -> i1
    %en = layout.load %cfg, @tls_config::@early_on : !llvm.ptr -> i64
    %hrr = layout.load %hs, @tls_hs::@hrr_done : !llvm.ptr -> i64
    %maxe = layout.load %sess, @tls_session::@max_early : !llvm.ptr -> i64
    %on = arith.cmpi ne, %en, %c0 : i64
    %first = arith.cmpi eq, %hrr, %c0 : i64
    %allowed = arith.cmpi ne, %maxe, %c0 : i64
    %m0 = arith.andi %isq, %on : i1
    %m1 = arith.andi %m0, %first : i1
    %m2 = arith.andi %m1, %allowed : i1
    cf.cond_br %m2, ^alpn, ^ret(%f : i1)
  ^alpn:
    %sal = layout.load %sess, @tls_session::@alpn_len : !llvm.ptr -> i64
    %san = layout.addr %sess, @tls_session::@alpn : !llvm.ptr
    %cal = layout.load %cfg, @tls_config::@alpn_len : !llvm.ptr -> i64
    %calist = layout.addr %cfg, @tls_config::@alpn : !llvm.ptr
    %snone = arith.cmpi eq, %sal, %c0 : i64
    cf.cond_br %snone, ^noalpn, ^listed
  ^noalpn:
    %cnone = arith.cmpi eq, %cal, %c0 : i64
    cf.cond_br %cnone, ^keep, ^ret(%f : i1)
  ^listed:
    %has = func.call @tls_hs_alpn_has(%calist, %cal, %san, %sal) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    cf.cond_br %has, ^keep, ^ret(%f : i1)
  ^keep:
    %suite = layout.load %sess, @tls_session::@suite : !llvm.ptr -> i64
    layout.store %suite, %hs, @tls_hs::@early_suite : i64, !llvm.ptr
    layout.store %sal, %hs, @tls_hs::@early_alpn_len : i64, !llvm.ptr
    %dst = layout.addr %hs, @tls_hs::@early_alpn : !llvm.ptr
    %m = llvm.call @memcpy(%dst, %san, %sal) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // Remembered transport parameters for the QUIC layer (tls_hs_early_tp).
    %tpl = layout.load %sess, @tls_session::@tp_len : !llvm.ptr -> i64
    %tps = layout.addr %sess, @tls_session::@tp : !llvm.ptr
    %tpd = layout.addr %hs, @tls_hs::@early_tp : !llvm.ptr
    %mt = llvm.call @memcpy(%tpd, %tps, %tpl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %tpl, %hs, @tls_hs::@early_tp_len : i64, !llvm.ptr
    cf.br ^ret(%t : i1)
  ^ret(%v: i1):
    return %v : i1
  }

  // An offered (1) early data attempt becomes rejected (3).
  func.func private @early_reject(%hs: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %st = layout.load %hs, @tls_hs::@early_state : !llvm.ptr -> i64
    %offered = arith.cmpi eq, %st, %c1 : i64
    %n = arith.select %offered, %c3, %st : i64
    layout.store %n, %hs, @tls_hs::@early_state : i64, !llvm.ptr
    return
  }

  func.func @tls_hs_client_hello(%hs: !llvm.ptr) -> i64 {
    %true = arith.constant true
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c88 = arith.constant 88 : i64
    %c16sv = arith.constant 16 : i64
    %c4096 = arith.constant 4096 : i64
    %v12 = arith.constant 771 : i64
    %v13 = arith.constant 772 : i64
    %e_sv = arith.constant 43 : i64
    %e_groups = arith.constant 10 : i64
    %e_sig = arith.constant 13 : i64
    %e_ks = arith.constant 51 : i64
    %e_alpn = arith.constant 16 : i64
    %e_quic = arith.constant 57 : i64
    %e_cookie = arith.constant 44 : i64
    %e_modes = arith.constant 45 : i64
    %e_psk = arith.constant 41 : i64
    %ed = arith.constant 2055 : i64
    %ecdsa = arith.constant 1027 : i64
    %enomem = arith.constant -12 : i64
    %a80 = arith.constant 80 : i64
    %eint = func.call @tls_hs_te(%a80) : (i64) -> i64
    %mil = arith.constant 1000000 : i64
    %cfg = func.call @tls_hs_cfg(%hs) : (!llvm.ptr) -> !llvm.ptr
    %tplen = layout.load %hs, @tls_hs::@quic_tp_len : !llvm.ptr -> i64
    %size = arith.addi %c4096, %tplen : i64
    %scra, %scrm, %buf = func.call @tls_hs_scratch_buf(%size) : (i64) -> (!llvm.ptr, i64, !llvm.ptr)
    %nullz5 = llvm.mlir.zero : !llvm.ptr
    %nb = llvm.icmp "eq" %buf, %nullz5 : !llvm.ptr
    cf.cond_br %nb, ^nomem, ^build
  ^nomem:
    return %enomem : i64
  ^build:
    %w_rsz = layout.size @tls_rd
    %w = llvm.alloca %w_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @tls_wr_init(%w, %buf, %size) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_wr_be(%w, %c1, %c1) : (!llvm.ptr, i64, i64) -> ()
    %m0 = func.call @tls_wr_open(%w, %c3) : (!llvm.ptr, i64) -> i64
    func.call @tls_wr_be(%w, %v12, %c2) : (!llvm.ptr, i64, i64) -> ()
    // The random is drawn once and repeated in a ClientHello after HRR.
    %rnd = layout.addr %hs, @tls_hs::@client_random : !llvm.ptr
    %hrr = layout.load %hs, @tls_hs::@hrr_done : !llvm.ptr -> i64
    %first = arith.cmpi eq, %hrr, %c0 : i64
    scf.if %first {
      llvm.call @rng_bytes(%rnd, %c32) : (!llvm.ptr, i64) -> ()
    }
    func.call @tls_wr_bytes(%w, %rnd, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_wr_be(%w, %c0, %c1) : (!llvm.ptr, i64, i64) -> ()
    %nsu = layout.load %cfg, @tls_config::@nsuites : !llvm.ptr -> i64
    %ms = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
    scf.for %i = %c0 to %nsu step %c1 : i64 {
      %s = layout.load %cfg, @tls_config::@suites[%i] : !llvm.ptr -> i64
      func.call @tls_wr_be(%w, %s, %c2) : (!llvm.ptr, i64, i64) -> ()
    }
    func.call @tls_wr_close(%w, %ms, %c2) : (!llvm.ptr, i64, i64) -> ()
    %comp = arith.constant 256 : i64
    func.call @tls_wr_be(%w, %comp, %c2) : (!llvm.ptr, i64, i64) -> ()
    %me = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
    // server_name (RFC 6066 §3): a host name only; an IP literal is the
    // certificate's reference identity but never sent as SNI.
    %snil = layout.load %cfg, @tls_config::@sni_len : !llvm.ptr -> i64
    %named = arith.cmpi ne, %snil, %c0 : i64
    %sniname = layout.addr %cfg, @tls_config::@sni : !llvm.ptr
    %c16sni = arith.constant 16 : i64
    %sniip = llvm.alloca %c16sni x i8 : (i64) -> !llvm.ptr
    %snipe = llvm.call @ipa_parse(%sniname, %snil, %sniip) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %sniislit = arith.cmpi eq, %snipe, %c0 : i64
    %truesni = arith.constant true
    %snihost = arith.xori %sniislit, %truesni : i1
    %hassni = arith.andi %named, %snihost : i1
    scf.if %hassni {
      func.call @tls_wr_be(%w, %c0, %c2) : (!llvm.ptr, i64, i64) -> ()
      %a = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
      %b = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
      func.call @tls_wr_be(%w, %c0, %c1) : (!llvm.ptr, i64, i64) -> ()
      func.call @tls_wr_be(%w, %snil, %c2) : (!llvm.ptr, i64, i64) -> ()
      %sni = layout.addr %cfg, @tls_config::@sni : !llvm.ptr
      func.call @tls_wr_bytes(%w, %sni, %snil) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @tls_wr_close(%w, %b, %c2) : (!llvm.ptr, i64, i64) -> ()
      func.call @tls_wr_close(%w, %a, %c2) : (!llvm.ptr, i64, i64) -> ()
    }
    // supported_versions: TLS 1.3 only
    func.call @tls_wr_be(%w, %e_sv, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_be(%w, %c3, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_be(%w, %c2, %c1) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_be(%w, %v13, %c2) : (!llvm.ptr, i64, i64) -> ()
    // supported_groups
    func.call @tls_wr_be(%w, %e_groups, %c2) : (!llvm.ptr, i64, i64) -> ()
    %ga = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
    %gb = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
    %ng = layout.load %cfg, @tls_config::@ngroups : !llvm.ptr -> i64
    scf.for %i = %c0 to %ng step %c1 : i64 {
      %g = layout.load %cfg, @tls_config::@groups[%i] : !llvm.ptr -> i64
      func.call @tls_wr_be(%w, %g, %c2) : (!llvm.ptr, i64, i64) -> ()
    }
    func.call @tls_wr_close(%w, %gb, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_close(%w, %ga, %c2) : (!llvm.ptr, i64, i64) -> ()
    // signature_algorithms (§4.2.3), in preference order: mldsa65
    // (0x0905, post-quantum first), ed25519, ecdsa_secp256r1_sha256, ecdsa_secp384r1_sha384, ecdsa_secp521r1_sha512,
    // rsa_pss_rsae_sha256/384/512, rsa_pss_pss_sha256/384/512, and
    // rsa_pkcs1_sha256/384/512, which only certificates may use.
    func.call @tls_wr_be(%w, %e_sig, %c2) : (!llvm.ptr, i64, i64) -> ()
    %sa = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
    %sb = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
    %salgs = llvm.mlir.addressof @tls_hs_sig_algs : !llvm.ptr
    %c28 = arith.constant 28 : i64
    func.call @tls_wr_bytes(%w, %salgs, %c28) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_wr_close(%w, %sb, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_close(%w, %sa, %c2) : (!llvm.ptr, i64, i64) -> ()
    // key_share
    func.call @tls_wr_be(%w, %e_ks, %c2) : (!llvm.ptr, i64, i64) -> ()
    %ka = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
    %kb = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
    %kr = func.call @tls_hs_kex_client(%hs, %w) : (!llvm.ptr, !llvm.ptr) -> i64
    func.call @tls_wr_close(%w, %kb, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_close(%w, %ka, %c2) : (!llvm.ptr, i64, i64) -> ()
    // application_layer_protocol_negotiation
    %alen = layout.load %cfg, @tls_config::@alpn_len : !llvm.ptr -> i64
    %hasalpn = arith.cmpi ne, %alen, %c0 : i64
    scf.if %hasalpn {
      func.call @tls_wr_be(%w, %e_alpn, %c2) : (!llvm.ptr, i64, i64) -> ()
      %a = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
      %b = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
      %al = layout.addr %cfg, @tls_config::@alpn : !llvm.ptr
      func.call @tls_wr_bytes(%w, %al, %alen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @tls_wr_close(%w, %b, %c2) : (!llvm.ptr, i64, i64) -> ()
      func.call @tls_wr_close(%w, %a, %c2) : (!llvm.ptr, i64, i64) -> ()
    }
    // quic_transport_parameters (RFC 9001 §8.2)
    %isq = func.call @tls_hs_quic(%hs) : (!llvm.ptr) -> i1
    scf.if %isq {
      func.call @tls_wr_be(%w, %e_quic, %c2) : (!llvm.ptr, i64, i64) -> ()
      %a = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
      %tp = layout.load %hs, @tls_hs::@quic_tp : !llvm.ptr -> !llvm.ptr
      func.call @tls_wr_bytes(%w, %tp, %tplen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @tls_wr_close(%w, %a, %c2) : (!llvm.ptr, i64, i64) -> ()
    }
    // cookie echoed from a HelloRetryRequest
    %clen = layout.load %hs, @tls_hs::@cookie_len : !llvm.ptr -> i64
    %hascookie = arith.cmpi ne, %clen, %c0 : i64
    scf.if %hascookie {
      func.call @tls_wr_be(%w, %e_cookie, %c2) : (!llvm.ptr, i64, i64) -> ()
      %a = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
      %b = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
      %ck = layout.load %hs, @tls_hs::@cookie : !llvm.ptr -> !llvm.ptr
      func.call @tls_wr_bytes(%w, %ck, %clen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @tls_wr_close(%w, %b, %c2) : (!llvm.ptr, i64, i64) -> ()
      func.call @tls_wr_close(%w, %a, %c2) : (!llvm.ptr, i64, i64) -> ()
    }
    // psk_key_exchange_modes: psk_dhe_ke
    func.call @tls_wr_be(%w, %e_modes, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_be(%w, %c2, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_be(%w, %c1, %c1) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_be(%w, %c1, %c1) : (!llvm.ptr, i64, i64) -> ()
    // pre_shared_key, last (§4.2.11)
    %sess = func.call @psk_offer(%hs) : (!llvm.ptr) -> !llvm.ptr
    %nullz6 = llvm.mlir.zero : !llvm.ptr
    %nos = llvm.icmp "eq" %sess, %nullz6 : !llvm.ptr
    %offer = arith.xori %nos, %true : i1
    %phl = layout.load %hs, @tls_hs::@psk_hl : !llvm.ptr -> i64
    // early_data (§4.2.10), empty, before pre_shared_key.
    %early = func.call @early_offer(%hs, %sess) : (!llvm.ptr, !llvm.ptr) -> i1
    scf.if %early {
      %e_early = arith.constant 42 : i64
      func.call @tls_wr_be(%w, %e_early, %c2) : (!llvm.ptr, i64, i64) -> ()
      func.call @tls_wr_be(%w, %c0, %c2) : (!llvm.ptr, i64, i64) -> ()
    }
    scf.if %offer {
      func.call @tls_wr_be(%w, %e_psk, %c2) : (!llvm.ptr, i64, i64) -> ()
      %a = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
      %ids = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
      %tl = layout.load %sess, @tls_session::@ticket_len : !llvm.ptr -> i64
      func.call @tls_wr_be(%w, %tl, %c2) : (!llvm.ptr, i64, i64) -> ()
      %tk = layout.addr %sess, @tls_session::@ticket : !llvm.ptr
      func.call @tls_wr_bytes(%w, %tk, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %addv = layout.load %sess, @tls_session::@age_add : !llvm.ptr -> i64
      %recv = layout.load %sess, @tls_session::@received_ns : !llvm.ptr -> i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %el = arith.subi %now, %recv : i64
      %ms2 = arith.divui %el, %mil : i64
      %age = arith.addi %ms2, %addv : i64
      %c4b = arith.constant 4 : i64
      func.call @tls_wr_be(%w, %age, %c4b) : (!llvm.ptr, i64, i64) -> ()
      func.call @tls_wr_close(%w, %ids, %c2) : (!llvm.ptr, i64, i64) -> ()
      %bs = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
      func.call @tls_wr_be(%w, %phl, %c1) : (!llvm.ptr, i64, i64) -> ()
      %bp = func.call @tls_wr_skip(%w, %phl) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @tls_wr_close(%w, %bs, %c2) : (!llvm.ptr, i64, i64) -> ()
      func.call @tls_wr_close(%w, %a, %c2) : (!llvm.ptr, i64, i64) -> ()
    }
    func.call @tls_wr_close(%w, %me, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_close(%w, %m0, %c3) : (!llvm.ptr, i64, i64) -> ()
    %werr = func.call @tls_wr_err(%w) : (!llvm.ptr) -> i64
    %bad = arith.cmpi ne, %werr, %c0 : i64
    %kbad = arith.cmpi slt, %kr, %c0 : i64
    cf.cond_br %kbad, ^out(%kr : i64), ^chkw
  ^chkw:
    cf.cond_br %bad, ^out(%eint : i64), ^binders
  ^binders:
    %len = func.call @tls_wr_pos(%w) : (!llvm.ptr) -> i64
    cf.cond_br %offer, ^bind, ^send
  ^bind:
    // Truncated ClientHello: everything before the binders list (its
    // u16 length, the u8 binder length and the binder).
    %tail = arith.addi %phl, %c3 : i64
    %tlen = arith.subi %len, %tail : i64
    %boff = arith.subi %len, %phl : i64
    %bdst = llvm.getelementptr %buf[%boff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %psk = layout.addr %hs, @tls_hs::@psk : !llvm.ptr
    %br = func.call @tls_hs_binder(%hs, %phl, %psk, %buf, %tlen, %bdst) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %brbad = arith.cmpi ne, %br, %c0 : i64
    cf.cond_br %brbad, ^out(%eint : i64), ^send
  ^send:
    func.call @tls_hs_th_add(%hs, %buf, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %r = func.call @tls_hs_cb_emit(%hs, %c0, %buf, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    layout.store %c1, %hs, @tls_hs::@state : i64, !llvm.ptr
    %rbad = arith.cmpi ne, %r, %c0 : i64
    cf.cond_br %rbad, ^out(%r : i64), ^sent
  ^sent:
    cf.cond_br %early, ^early_keys, ^out(%c0 : i64)
  ^early_keys:
    // 0-RTT write keys under the session's suite (§7.1, RFC 9001 §4.6.1).
    %ek = func.call @tls_hs_ks_early_traffic(%hs, %phl) : (!llvm.ptr, i64) -> i64
    %ekbad = arith.cmpi ne, %ek, %c0 : i64
    cf.cond_br %ekbad, ^out(%eint : i64), ^early_install
  ^early_install:
    %esuite = layout.load %hs, @tls_hs::@early_suite : !llvm.ptr -> i64
    %cet = layout.addr %hs, @tls_hs::@c_early : !llvm.ptr
    layout.store %c1, %hs, @tls_hs::@early_state : i64, !llvm.ptr
    %si = func.call @tls_hs_cb_secret_as(%hs, %c1, %c1, %esuite, %phl, %cet) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    cf.br ^out(%si : i64)
  ^out(%res: i64):
    func.call @tls_hs_scratch_done(%scra, %scrm) : (!llvm.ptr, i64) -> ()
    return %res : i64
  }

  // HelloRetryRequest (§4.1.4): checks the request, rewrites the
  // transcript and sends the second ClientHello.
  func.func private @client_hrr(%hs: !llvm.ptr, %msg: !llvm.ptr, %total: i64, %suite: i64, %x: !llvm.ptr) -> i64 {
    %true = arith.constant true
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %gx = arith.constant 29 : i64
    %gp = arith.constant 23 : i64
    %enomem = arith.constant -12 : i64
    %a10 = arith.constant 10 : i64
    %a47 = arith.constant 47 : i64
    %eunexp = func.call @tls_hs_te(%a10) : (i64) -> i64
    %eill = func.call @tls_hs_te(%a47) : (i64) -> i64
    %hrr = layout.load %hs, @tls_hs::@hrr_done : !llvm.ptr -> i64
    %again = arith.cmpi ne, %hrr, %c0 : i64
    cf.cond_br %again, ^ret(%eunexp : i64), ^check
  ^check:
    %seen = layout.load %x, @tls_hs_sh::@seen : !llvm.ptr -> i64
    %pskbit = arith.andi %seen, %c4 : i64
    %haspsk = arith.cmpi ne, %pskbit, %c0 : i64
    %ksbit = arith.andi %seen, %c2 : i64
    %hasks = arith.cmpi ne, %ksbit, %c0 : i64
    %ckbit = arith.andi %seen, %c8 : i64
    %hasck = arith.cmpi ne, %ckbit, %c0 : i64
    %changes = arith.ori %hasks, %hasck : i1
    %nochange = arith.xori %changes, %true : i1
    %bad0 = arith.ori %haspsk, %nochange : i1
    cf.cond_br %bad0, ^ret(%eill : i64), ^group
  ^group:
    %g = layout.load %x, @tls_hs_sh::@group : !llvm.ptr -> i64
    %cfg = func.call @tls_hs_cfg(%hs) : (!llvm.ptr) -> !llvm.ptr
    %ng = layout.load %cfg, @tls_config::@ngroups : !llvm.ptr -> i64
    %gil = layout.addr %cfg, @tls_config::@groups : !llvm.ptr
    %gi = func.call @tls_hs_list_find(%gil, %ng, %g) : (!llvm.ptr, i64, i64) -> i64
    %known = arith.cmpi sge, %gi, %c0 : i64
    %mask = layout.load %hs, @tls_hs::@shares_sent : !llvm.ptr -> i64
    %isx = arith.cmpi eq, %g, %gx : i64
    %isp = arith.cmpi eq, %g, %gp : i64
    %bit0 = arith.select %isx, %c1, %c2 : i64
    %bit = arith.select %isp, %c4, %bit0 : i64
    %sb = arith.andi %mask, %bit : i64
    %sent = arith.cmpi ne, %sb, %c0 : i64
    %gok0 = arith.xori %sent, %true : i1
    %gok = arith.andi %known, %gok0 : i1
    %nokscheck = arith.xori %hasks, %true : i1
    %gfine = arith.ori %gok, %nokscheck : i1
    cf.cond_br %gfine, ^accept, ^ret(%eill : i64)
  ^accept:
    // Early data is not permitted after a HelloRetryRequest (§4.1.2).
    func.call @early_reject(%hs) : (!llvm.ptr) -> ()
    %hl = func.call @tls_suite_hl(%suite) : (i64) -> i64
    layout.store %suite, %hs, @tls_hs::@suite : i64, !llvm.ptr
    layout.store %hl, %hs, @tls_hs::@hl : i64, !llvm.ptr
    layout.store %c1, %hs, @tls_hs::@hrr_done : i64, !llvm.ptr
    %gsel = arith.select %hasks, %g, %c0 : i64
    layout.store %gsel, %hs, @tls_hs::@hrr_group : i64, !llvm.ptr
    %th = layout.addr %hs, @tls_hs::@transcript : !llvm.ptr
    func.call @tls_th_hrr(%th, %hl) : (!llvm.ptr, i64) -> ()
    func.call @tls_hs_th_add(%hs, %msg, %total) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    cf.cond_br %hasck, ^cookie, ^resend
  ^cookie:
    %cp = layout.load %x, @tls_hs_sh::@cookie : !llvm.ptr -> !llvm.ptr
    %cl = layout.load %x, @tls_hs_sh::@cookie_len : !llvm.ptr -> i64
    %copy = llvm.call @alloc(%cl) : (i64) -> !llvm.ptr
    %nullz7 = llvm.mlir.zero : !llvm.ptr
    %nc = llvm.icmp "eq" %copy, %nullz7 : !llvm.ptr
    cf.cond_br %nc, ^ret(%enomem : i64), ^keep
  ^keep:
    %m = llvm.call @memcpy(%copy, %cp, %cl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %copy, %hs, @tls_hs::@cookie : !llvm.ptr, !llvm.ptr
    layout.store %cl, %hs, @tls_hs::@cookie_len : i64, !llvm.ptr
    cf.br ^resend
  ^resend:
    %r = func.call @tls_hs_client_hello(%hs) : (!llvm.ptr) -> i64
    cf.br ^ret(%r : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // ServerHello or HelloRetryRequest (§4.1.3).  Scratch x: @tls_hs_sh.
  func.func @tls_hs_client_sh(%hs: !llvm.ptr, %msg: !llvm.ptr, %total: i64) -> i64 {
    %true = arith.constant true
    %z8 = arith.constant 0 : i8
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %v12 = arith.constant 771 : i64
    %v13 = arith.constant 772 : i64
    %t_sv = arith.constant 43 : i64
    %t_ks = arith.constant 51 : i64
    %t_psk = arith.constant 41 : i64
    %t_ck = arith.constant 44 : i64
    %z32 = arith.constant 0 : i32
    %a47 = arith.constant 47 : i64
    %a50 = arith.constant 50 : i64
    %a70 = arith.constant 70 : i64
    %a80 = arith.constant 80 : i64
    %a109 = arith.constant 109 : i64
    %a110 = arith.constant 110 : i64
    %eill = func.call @tls_hs_te(%a47) : (i64) -> i64
    %edec = func.call @tls_hs_te(%a50) : (i64) -> i64
    %eproto = func.call @tls_hs_te(%a70) : (i64) -> i64
    %eint = func.call @tls_hs_te(%a80) : (i64) -> i64
    %emiss = func.call @tls_hs_te(%a109) : (i64) -> i64
    %eunsup = func.call @tls_hs_te(%a110) : (i64) -> i64
    %xsz = layout.size @tls_hs_sh
    %x = llvm.alloca %xsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    "llvm.intr.memset"(%x, %z8, %xsz) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %r_rsz = layout.size @tls_rd
    %r = llvm.alloca %r_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sid_rsz = layout.size @tls_rd
    %sid = llvm.alloca %sid_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %exts_rsz = layout.size @tls_rd
    %exts = llvm.alloca %exts_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ed_rsz = layout.size @tls_rd
    %ed = llvm.alloca %ed_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sub_rsz = layout.size @tls_rd
    %sub = llvm.alloca %sub_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %body = llvm.getelementptr %msg[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %blen = arith.subi %total, %c4 : i64
    func.call @tls_rd_init(%r, %body, %blen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %ver = func.call @tls_rd_be(%r, %c2) : (!llvm.ptr, i64) -> i64
    %rnd = func.call @tls_rd_ptr(%r, %c32) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @tls_rd_vec(%r, %c1, %sid) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %suite = func.call @tls_rd_be(%r, %c2) : (!llvm.ptr, i64) -> i64
    %comp = func.call @tls_rd_be(%r, %c1) : (!llvm.ptr, i64) -> i64
    func.call @tls_rd_vec(%r, %c2, %exts) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %rbad = func.call @tls_hs_rd_bad(%r) : (!llvm.ptr) -> i1
    cf.cond_br %rbad, ^ret(%edec : i64), ^fields
  ^fields:
    %sidl = func.call @tls_rd_left(%sid) : (!llvm.ptr) -> i64
    %cfg = func.call @tls_hs_cfg(%hs) : (!llvm.ptr) -> !llvm.ptr
    %nsu = layout.load %cfg, @tls_config::@nsuites : !llvm.ptr -> i64
    %sil = layout.addr %cfg, @tls_config::@suites : !llvm.ptr
    %si = func.call @tls_hs_list_find(%sil, %nsu, %suite) : (!llvm.ptr, i64, i64) -> i64
    %offered = arith.cmpi sge, %si, %c0 : i64
    %hrr = layout.load %hs, @tls_hs::@hrr_done : !llvm.ptr -> i64
    %oldsuite = layout.load %hs, @tls_hs::@suite : !llvm.ptr -> i64
    %wasHrr = arith.cmpi ne, %hrr, %c0 : i64
    %samesuite = arith.cmpi eq, %suite, %oldsuite : i64
    %nothrr = arith.xori %wasHrr, %true : i1
    %suiteok0 = arith.ori %nothrr, %samesuite : i1
    %suiteok = arith.andi %offered, %suiteok0 : i1
    %vok = arith.cmpi eq, %ver, %v12 : i64
    %cok = arith.cmpi eq, %comp, %c0 : i64
    %sok = arith.cmpi eq, %sidl, %c0 : i64
    %ok0 = arith.andi %vok, %cok : i1
    %ok1 = arith.andi %ok0, %sok : i1
    %ok = arith.andi %ok1, %suiteok : i1
    cf.cond_br %ok, ^classify, ^ret(%eill : i64)
  ^classify:
    %hr = llvm.mlir.addressof @tls_hs_hrr_random : !llvm.ptr
    %cmp = llvm.call @memcmp(%rnd, %hr, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %ishrr = arith.cmpi eq, %cmp, %z32 : i32
    cf.br ^loop
  ^loop:
    %left = func.call @tls_rd_left(%exts) : (!llvm.ptr) -> i64
    %end = arith.cmpi eq, %left, %c0 : i64
    cf.cond_br %end, ^after, ^ext
  ^ext:
    %t = func.call @tls_rd_be(%exts, %c2) : (!llvm.ptr, i64) -> i64
    func.call @tls_rd_vec(%exts, %c2, %ed) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %ee = func.call @tls_rd_err(%exts) : (!llvm.ptr) -> i64
    %eebad = arith.cmpi ne, %ee, %c0 : i64
    cf.cond_br %eebad, ^ret(%edec : i64), ^which
  ^which:
    %seen = layout.load %x, @tls_hs_sh::@seen : !llvm.ptr -> i64
    %issv = arith.cmpi eq, %t, %t_sv : i64
    %isks = arith.cmpi eq, %t, %t_ks : i64
    %ispsk = arith.cmpi eq, %t, %t_psk : i64
    %isck = arith.cmpi eq, %t, %t_ck : i64
    %b0 = arith.select %issv, %c1, %c0 : i64
    %b1 = arith.select %isks, %c2, %b0 : i64
    %b2 = arith.select %ispsk, %c4, %b1 : i64
    %bit = arith.select %isck, %c8, %b2 : i64
    %unknown = arith.cmpi eq, %bit, %c0 : i64
    cf.cond_br %unknown, ^ret(%eunsup : i64), ^dup
  ^dup:
    %had = arith.andi %seen, %bit : i64
    %dupl = arith.cmpi ne, %had, %c0 : i64
    %nseen = arith.ori %seen, %bit : i64
    layout.store %nseen, %x, @tls_hs_sh::@seen : i64, !llvm.ptr
    cf.cond_br %dupl, ^ret(%eill : i64), ^parse
  ^parse:
    cf.cond_br %issv, ^p_sv, ^p_other
  ^p_sv:
    %v = func.call @tls_rd_be(%ed, %c2) : (!llvm.ptr, i64) -> i64
    layout.store %v, %x, @tls_hs_sh::@version : i64, !llvm.ptr
    cf.br ^p_end
  ^p_other:
    cf.cond_br %isks, ^p_ks, ^p_other2
  ^p_ks:
    %g = func.call @tls_rd_be(%ed, %c2) : (!llvm.ptr, i64) -> i64
    layout.store %g, %x, @tls_hs_sh::@group : i64, !llvm.ptr
    cf.cond_br %ishrr, ^p_end, ^p_share
  ^p_share:
    func.call @tls_rd_vec(%ed, %c2, %sub) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %sp = func.call @tls_hs_rd_cur(%sub) : (!llvm.ptr) -> !llvm.ptr
    %sl = func.call @tls_rd_left(%sub) : (!llvm.ptr) -> i64
    layout.store %sp, %x, @tls_hs_sh::@share : !llvm.ptr, !llvm.ptr
    layout.store %sl, %x, @tls_hs_sh::@share_len : i64, !llvm.ptr
    cf.br ^p_end
  ^p_other2:
    cf.cond_br %ispsk, ^p_psk, ^p_ck
  ^p_psk:
    %id = func.call @tls_rd_be(%ed, %c2) : (!llvm.ptr, i64) -> i64
    layout.store %id, %x, @tls_hs_sh::@identity : i64, !llvm.ptr
    cf.br ^p_end
  ^p_ck:
    func.call @tls_rd_vec(%ed, %c2, %sub) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %cp = func.call @tls_hs_rd_cur(%sub) : (!llvm.ptr) -> !llvm.ptr
    %cl = func.call @tls_rd_left(%sub) : (!llvm.ptr) -> i64
    layout.store %cp, %x, @tls_hs_sh::@cookie : !llvm.ptr, !llvm.ptr
    layout.store %cl, %x, @tls_hs_sh::@cookie_len : i64, !llvm.ptr
    %ckempty = arith.cmpi eq, %cl, %c0 : i64
    cf.cond_br %ckempty, ^ret(%edec : i64), ^p_end
  ^p_end:
    %edbad = func.call @tls_hs_rd_bad(%ed) : (!llvm.ptr) -> i1
    cf.cond_br %edbad, ^ret(%edec : i64), ^loop
  ^after:
    %seen2 = layout.load %x, @tls_hs_sh::@seen : !llvm.ptr -> i64
    %svb = arith.andi %seen2, %c1 : i64
    %hassv = arith.cmpi ne, %svb, %c0 : i64
    cf.cond_br %hassv, ^svval, ^ret(%eproto : i64)
  ^svval:
    %svv = layout.load %x, @tls_hs_sh::@version : !llvm.ptr -> i64
    %is13 = arith.cmpi eq, %svv, %v13 : i64
    cf.cond_br %is13, ^kind, ^ret(%eill : i64)
  ^kind:
    cf.cond_br %ishrr, ^hrr, ^sh
  ^hrr:
    %hr2 = func.call @client_hrr(%hs, %msg, %total, %suite, %x) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    cf.br ^ret(%hr2 : i64)
  ^sh:
    %ksb = arith.andi %seen2, %c2 : i64
    %hasks = arith.cmpi ne, %ksb, %c0 : i64
    %ckb = arith.andi %seen2, %c8 : i64
    %hasck = arith.cmpi ne, %ckb, %c0 : i64
    cf.cond_br %hasks, ^ckcheck, ^ret(%emiss : i64)
  ^ckcheck:
    cf.cond_br %hasck, ^ret(%eunsup : i64), ^accept
  ^accept:
    %hl = func.call @tls_suite_hl(%suite) : (i64) -> i64
    layout.store %suite, %hs, @tls_hs::@suite : i64, !llvm.ptr
    layout.store %hl, %hs, @tls_hs::@hl : i64, !llvm.ptr
    func.call @tls_hs_th_add(%hs, %msg, %total) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %pskb = arith.andi %seen2, %c4 : i64
    %haspsk = arith.cmpi ne, %pskb, %c0 : i64
    %mode = layout.load %hs, @tls_hs::@psk_mode : !llvm.ptr -> i64
    cf.cond_br %haspsk, ^pskcheck, ^nopsk
  ^pskcheck:
    %idsel = layout.load %x, @tls_hs_sh::@identity : !llvm.ptr -> i64
    %phl = layout.load %hs, @tls_hs::@psk_hl : !llvm.ptr -> i64
    %wasoff = arith.cmpi eq, %mode, %c1 : i64
    %id0 = arith.cmpi eq, %idsel, %c0 : i64
    %hsame = arith.cmpi eq, %phl, %hl : i64
    %p0 = arith.andi %wasoff, %id0 : i1
    %pok = arith.andi %p0, %hsame : i1
    %c2m = arith.constant 2 : i64
    cf.cond_br %pok, ^setmode(%c2m : i64), ^ret(%eill : i64)
  ^nopsk:
    cf.br ^setmode(%c0 : i64)
  ^setmode(%nm: i64):
    layout.store %nm, %hs, @tls_hs::@psk_mode : i64, !llvm.ptr
    // Without the PSK the server cannot have accepted early data.
    %nopskmode = arith.cmpi ne, %nm, %c2 : i64
    scf.if %nopskmode {
      func.call @early_reject(%hs) : (!llvm.ptr) -> ()
    }
    %shared = llvm.alloca %c64 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %g2 = layout.load %x, @tls_hs_sh::@group : !llvm.ptr -> i64
    %sp2 = layout.load %x, @tls_hs_sh::@share : !llvm.ptr -> !llvm.ptr
    %sl2 = layout.load %x, @tls_hs_sh::@share_len : !llvm.ptr -> i64
    %slen = func.call @tls_hs_kex_client_finish(%hs, %g2, %sp2, %sl2, %shared) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %kbad = arith.cmpi slt, %slen, %c0 : i64
    cf.cond_br %kbad, ^ret(%slen : i64), ^keys
  ^keys:
    %kr = func.call @tls_hs_ks_handshake(%hs, %shared, %slen) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @ct_wipe(%shared, %c64) : (!llvm.ptr, i64) -> ()
    %krbad = arith.cmpi ne, %kr, %c0 : i64
    cf.cond_br %krbad, ^ret(%eint : i64), ^install
  ^install:
    %shs = layout.addr %hs, @tls_hs::@s_hs : !llvm.ptr
    %chs = layout.addr %hs, @tls_hs::@c_hs : !llvm.ptr
    %c2l = arith.constant 2 : i64
    %s1 = func.call @tls_hs_cb_secret(%hs, %c2l, %c0, %shs) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %s1bad = arith.cmpi ne, %s1, %c0 : i64
    cf.cond_br %s1bad, ^ret(%s1 : i64), ^install2
  ^install2:
    %s2 = func.call @tls_hs_cb_secret(%hs, %c2l, %c1, %chs) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    func.call @tls_hs_drop_kex(%hs) : (!llvm.ptr) -> ()
    layout.store %c2l, %hs, @tls_hs::@state : i64, !llvm.ptr
    cf.br ^ret(%s2 : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  func.func @tls_hs_drop_kex(%hs: !llvm.ptr) {
    %kexsz = layout.size @tls_hs_kex
    %k = layout.load %hs, @tls_hs::@kex : !llvm.ptr -> !llvm.ptr
    %nullz8 = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %k, %nullz8 : !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    cf.cond_br %n, ^done, ^wipe
  ^wipe:
    llvm.call @ct_wipe(%k, %kexsz) : (!llvm.ptr, i64) -> ()
    llvm.call @free(%k) : (!llvm.ptr) -> ()
    layout.store %null, %hs, @tls_hs::@kex : !llvm.ptr, !llvm.ptr
    cf.br ^done
  ^done:
    return
  }

  // Copies [p, p + n) to a fresh buffer stored at the pointer field pp
  // and its length at lp, freeing an older copy.
  func.func @tls_hs_keep_copy(%pp: !llvm.ptr, %lp: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %old = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%old) : (!llvm.ptr) -> ()
    %b = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %nullz9 = llvm.mlir.zero : !llvm.ptr
    %nb = llvm.icmp "eq" %b, %nullz9 : !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    cf.cond_br %nb, ^nomem, ^copy
  ^nomem:
    llvm.store %null, %pp : !llvm.ptr, !llvm.ptr
    return %enomem : i64
  ^copy:
    %m = llvm.call @memcpy(%b, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.store %b, %pp : !llvm.ptr, !llvm.ptr
    llvm.store %n, %lp : i64, !llvm.ptr
    return %c0 : i64
  }

  // EncryptedExtensions (§4.3.1).
  func.func @tls_hs_client_ee(%hs: !llvm.ptr, %msg: !llvm.ptr, %total: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %t_sni = arith.constant 0 : i64
    %t_groups = arith.constant 10 : i64
    %t_alpn = arith.constant 16 : i64
    %t_quic = arith.constant 57 : i64
    %t_early = arith.constant 42 : i64
    %a47 = arith.constant 47 : i64
    %a50 = arith.constant 50 : i64
    %a109 = arith.constant 109 : i64
    %a110 = arith.constant 110 : i64
    %eill = func.call @tls_hs_te(%a47) : (i64) -> i64
    %edec = func.call @tls_hs_te(%a50) : (i64) -> i64
    %emiss = func.call @tls_hs_te(%a109) : (i64) -> i64
    %eunsup = func.call @tls_hs_te(%a110) : (i64) -> i64
    %isq = func.call @tls_hs_quic(%hs) : (!llvm.ptr) -> i1
    %r_rsz = layout.size @tls_rd
    %r = llvm.alloca %r_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %exts_rsz = layout.size @tls_rd
    %exts = llvm.alloca %exts_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ed_rsz = layout.size @tls_rd
    %ed = llvm.alloca %ed_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %l1_rsz = layout.size @tls_rd
    %l1 = llvm.alloca %l1_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %l2_rsz = layout.size @tls_rd
    %l2 = llvm.alloca %l2_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %body = llvm.getelementptr %msg[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %blen = arith.subi %total, %c4 : i64
    func.call @tls_rd_init(%r, %body, %blen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_rd_vec(%r, %c2, %exts) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %rbad = func.call @tls_hs_rd_bad(%r) : (!llvm.ptr) -> i1
    cf.cond_br %rbad, ^ret(%edec : i64), ^loop(%c0 : i64)
  ^loop(%seen: i64):
    %left = func.call @tls_rd_left(%exts) : (!llvm.ptr) -> i64
    %end = arith.cmpi eq, %left, %c0 : i64
    cf.cond_br %end, ^after(%seen : i64), ^ext
  ^ext:
    %t = func.call @tls_rd_be(%exts, %c2) : (!llvm.ptr, i64) -> i64
    func.call @tls_rd_vec(%exts, %c2, %ed) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %ee = func.call @tls_rd_err(%exts) : (!llvm.ptr) -> i64
    %eebad = arith.cmpi ne, %ee, %c0 : i64
    cf.cond_br %eebad, ^ret(%edec : i64), ^which
  ^which:
    %issni = arith.cmpi eq, %t, %t_sni : i64
    %isgr = arith.cmpi eq, %t, %t_groups : i64
    %isal = arith.cmpi eq, %t, %t_alpn : i64
    %isqt = arith.cmpi eq, %t, %t_quic : i64
    %ised = arith.cmpi eq, %t, %t_early : i64
    %qok = arith.andi %isqt, %isq : i1
    %b0 = arith.select %issni, %c1, %c0 : i64
    %b1 = arith.select %isgr, %c2, %b0 : i64
    %b2 = arith.select %isal, %c4, %b1 : i64
    %b3 = arith.select %qok, %c8, %b2 : i64
    %bit = arith.select %ised, %c16, %b3 : i64
    %unknown = arith.cmpi eq, %bit, %c0 : i64
    cf.cond_br %unknown, ^ret(%eunsup : i64), ^dup
  ^dup:
    %had = arith.andi %seen, %bit : i64
    %dupl = arith.cmpi ne, %had, %c0 : i64
    %nseen = arith.ori %seen, %bit : i64
    cf.cond_br %dupl, ^ret(%eill : i64), ^parse
  ^parse:
    cf.cond_br %isal, ^alpn, ^notalpn
  ^notalpn:
    cf.cond_br %qok, ^tp, ^notquic
  ^notquic:
    cf.cond_br %ised, ^early, ^skip
  ^early:
    // Empty in EncryptedExtensions; only an answer to our offer (§4.2).
    %el = func.call @tls_rd_left(%ed) : (!llvm.ptr) -> i64
    %elbad = arith.cmpi ne, %el, %c0 : i64
    cf.cond_br %elbad, ^ret(%edec : i64), ^early_asked
  ^early_asked:
    %est = layout.load %hs, @tls_hs::@early_state : !llvm.ptr -> i64
    %asked = arith.cmpi eq, %est, %c1 : i64
    cf.cond_br %asked, ^loop(%nseen : i64), ^ret(%eunsup : i64)
  ^skip:
    // server_name acknowledgement (empty) and supported_groups (advisory).
    %sl = func.call @tls_rd_left(%ed) : (!llvm.ptr) -> i64
    %sp = func.call @tls_rd_ptr(%ed, %sl) : (!llvm.ptr, i64) -> !llvm.ptr
    %snil = arith.cmpi ne, %sl, %c0 : i64
    %snibad = arith.andi %issni, %snil : i1
    cf.cond_br %snibad, ^ret(%edec : i64), ^loop(%nseen : i64)
  ^tp:
    %tl = func.call @tls_rd_left(%ed) : (!llvm.ptr) -> i64
    %tp = func.call @tls_rd_ptr(%ed, %tl) : (!llvm.ptr, i64) -> !llvm.ptr
    %krp = layout.addr %hs, @tls_hs::@peer_tp : !llvm.ptr
    %krl = layout.addr %hs, @tls_hs::@peer_tp_len : !llvm.ptr
    %kr = func.call @tls_hs_keep_copy(%krp, %krl, %tp, %tl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %krbad = arith.cmpi ne, %kr, %c0 : i64
    cf.cond_br %krbad, ^ret(%kr : i64), ^loop(%nseen : i64)
  ^alpn:
    // Exactly one name, which the client offered (RFC 7301 §3.1).
    func.call @tls_rd_vec(%ed, %c2, %l1) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @tls_rd_vec(%l1, %c1, %l2) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %n = func.call @tls_rd_left(%l2) : (!llvm.ptr) -> i64
    %np = func.call @tls_rd_ptr(%l2, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    %b_ed = func.call @tls_hs_rd_bad(%ed) : (!llvm.ptr) -> i1
    %b_l1 = func.call @tls_hs_rd_bad(%l1) : (!llvm.ptr) -> i1
    %b_l2 = func.call @tls_hs_rd_bad(%l2) : (!llvm.ptr) -> i1
    %empty = arith.cmpi eq, %n, %c0 : i64
    %ab0 = arith.ori %b_ed, %b_l1 : i1
    %ab1 = arith.ori %ab0, %b_l2 : i1
    %ab = arith.ori %ab1, %empty : i1
    cf.cond_br %ab, ^ret(%edec : i64), ^alpncheck
  ^alpncheck:
    %cfg = func.call @tls_hs_cfg(%hs) : (!llvm.ptr) -> !llvm.ptr
    %alen = layout.load %cfg, @tls_config::@alpn_len : !llvm.ptr -> i64
    %alist = layout.addr %cfg, @tls_config::@alpn : !llvm.ptr
    // An answer to no offer is unsupported_extension (§4.2), a name we
    // did not offer illegal_parameter (RFC 7301 §3.1).
    %unasked = arith.cmpi eq, %alen, %c0 : i64
    cf.cond_br %unasked, ^ret(%eunsup : i64), ^alpnlist
  ^alpnlist:
    %has = func.call @tls_hs_alpn_has(%alist, %alen, %np, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    cf.cond_br %has, ^alpnkeep, ^ret(%eill : i64)
  ^alpnkeep:
    %dst = layout.addr %hs, @tls_hs::@alpn : !llvm.ptr
    %m = llvm.call @memcpy(%dst, %np, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %n, %hs, @tls_hs::@alpn_len : i64, !llvm.ptr
    cf.br ^loop(%nseen : i64)
  ^after(%fin: i64):
    %tpb = arith.andi %fin, %c8 : i64
    %notp = arith.cmpi eq, %tpb, %c0 : i64
    %missing = arith.andi %isq, %notp : i1
    cf.cond_br %missing, ^ret(%emiss : i64), ^alpn_needed
  ^alpn_needed:
    // QUIC: an offered ALPN must be answered (RFC 9001 §8.1).
    %cfga = func.call @tls_hs_cfg(%hs) : (!llvm.ptr) -> !llvm.ptr
    %offl = layout.load %cfga, @tls_config::@alpn_len : !llvm.ptr -> i64
    %offered = arith.cmpi ne, %offl, %c0 : i64
    %alb = arith.andi %fin, %c4 : i64
    %noal = arith.cmpi eq, %alb, %c0 : i64
    %qa0 = arith.andi %isq, %offered : i1
    %qa = arith.andi %qa0, %noal : i1
    %a120 = arith.constant 120 : i64
    %enoap = func.call @tls_hs_te(%a120) : (i64) -> i64
    cf.cond_br %qa, ^ret(%enoap : i64), ^early_verdict
  ^early_verdict:
    %edb = arith.andi %fin, %c16 : i64
    %accepted = arith.cmpi ne, %edb, %c0 : i64
    cf.cond_br %accepted, ^early_check, ^early_none
  ^early_none:
    func.call @early_reject(%hs) : (!llvm.ptr) -> ()
    cf.br ^done
  ^early_check:
    // Accepted early data was protected under the session's PSK (identity
    // 0, already required by client_sh), suite and ALPN (§4.2.10).
    %modee = layout.load %hs, @tls_hs::@psk_mode : !llvm.ptr -> i64
    %pskok = arith.cmpi eq, %modee, %c2 : i64
    %suite = layout.load %hs, @tls_hs::@suite : !llvm.ptr -> i64
    %esuite = layout.load %hs, @tls_hs::@early_suite : !llvm.ptr -> i64
    %suiteok = arith.cmpi eq, %suite, %esuite : i64
    %nal = layout.load %hs, @tls_hs::@alpn_len : !llvm.ptr -> i64
    %eal = layout.load %hs, @tls_hs::@early_alpn_len : !llvm.ptr -> i64
    %lenok = arith.cmpi eq, %nal, %eal : i64
    %k0 = arith.andi %pskok, %suiteok : i1
    %k1 = arith.andi %k0, %lenok : i1
    cf.cond_br %k1, ^early_alpn, ^ret(%eill : i64)
  ^early_alpn:
    %na = layout.addr %hs, @tls_hs::@alpn : !llvm.ptr
    %ea = layout.addr %hs, @tls_hs::@early_alpn : !llvm.ptr
    %z32 = arith.constant 0 : i32
    %cmp = llvm.call @memcmp(%na, %ea, %nal) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %same = arith.cmpi eq, %cmp, %z32 : i32
    cf.cond_br %same, ^early_ok, ^ret(%eill : i64)
  ^early_ok:
    layout.store %c2, %hs, @tls_hs::@early_state : i64, !llvm.ptr
    cf.br ^done
  ^done:
    func.call @tls_hs_th_add(%hs, %msg, %total) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %mode = layout.load %hs, @tls_hs::@psk_mode : !llvm.ptr -> i64
    %resumed = arith.cmpi eq, %mode, %c2 : i64
    %next = arith.select %resumed, %c6, %c3 : i64
    layout.store %next, %hs, @tls_hs::@state : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  // CertificateRequest during the handshake (§4.3.2): the context must be
  // empty and signature_algorithms present (missing_extension otherwise;
  // other extensions are ignored).  With a configured credential whose
  // CertificateVerify scheme the server lists (tls_hs_pick_scheme, the
  // server's preference order), the client answers with that chain and a
  // CertificateVerify; otherwise with an empty Certificate (§4.4.2.3).
  func.func @tls_hs_client_cr(%hs: !llvm.ptr, %msg: !llvm.ptr, %total: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %t_sig = arith.constant 13 : i64
    %a47 = arith.constant 47 : i64
    %a50 = arith.constant 50 : i64
    %a109 = arith.constant 109 : i64
    %eill = func.call @tls_hs_te(%a47) : (i64) -> i64
    %edec = func.call @tls_hs_te(%a50) : (i64) -> i64
    %emiss = func.call @tls_hs_te(%a109) : (i64) -> i64
    %null = llvm.mlir.zero : !llvm.ptr
    %r_rsz = layout.size @tls_rd
    %r = llvm.alloca %r_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ctx_rsz = layout.size @tls_rd
    %ctx = llvm.alloca %ctx_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %exts_rsz = layout.size @tls_rd
    %exts = llvm.alloca %exts_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ed_rsz = layout.size @tls_rd
    %ed = llvm.alloca %ed_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sl_rsz = layout.size @tls_rd
    %sl = llvm.alloca %sl_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %body = llvm.getelementptr %msg[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %blen = arith.subi %total, %c4 : i64
    func.call @tls_rd_init(%r, %body, %blen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_rd_vec(%r, %c1, %ctx) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @tls_rd_vec(%r, %c2, %exts) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %bad = func.call @tls_hs_rd_bad(%r) : (!llvm.ptr) -> i1
    cf.cond_br %bad, ^ret(%edec : i64), ^ctx
  ^ctx:
    %cl = func.call @tls_rd_left(%ctx) : (!llvm.ptr) -> i64
    %nonempty = arith.cmpi ne, %cl, %c0 : i64
    cf.cond_br %nonempty, ^ret(%eill : i64), ^loop(%c0, %null, %c0 : i64, !llvm.ptr, i64)
  ^loop(%found: i64, %lp: !llvm.ptr, %ln: i64):
    %left = func.call @tls_rd_left(%exts) : (!llvm.ptr) -> i64
    %end = arith.cmpi eq, %left, %c0 : i64
    cf.cond_br %end, ^after(%found, %lp, %ln : i64, !llvm.ptr, i64), ^ext
  ^ext:
    %t = func.call @tls_rd_be(%exts, %c2) : (!llvm.ptr, i64) -> i64
    func.call @tls_rd_vec(%exts, %c2, %ed) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %ee = func.call @tls_rd_err(%exts) : (!llvm.ptr) -> i64
    %eebad = arith.cmpi ne, %ee, %c0 : i64
    cf.cond_br %eebad, ^ret(%edec : i64), ^which
  ^which:
    %issig = arith.cmpi eq, %t, %t_sig : i64
    cf.cond_br %issig, ^sig, ^loop(%found, %lp, %ln : i64, !llvm.ptr, i64)
  ^sig:
    %dup = arith.cmpi ne, %found, %c0 : i64
    cf.cond_br %dup, ^ret(%eill : i64), ^siglist
  ^siglist:
    func.call @tls_rd_vec(%ed, %c2, %sl) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %sbad = func.call @tls_hs_rd_bad(%ed) : (!llvm.ptr) -> i1
    %n = func.call @tls_rd_left(%sl) : (!llvm.ptr) -> i64
    %p = func.call @tls_hs_rd_cur(%sl) : (!llvm.ptr) -> !llvm.ptr
    %odd = arith.andi %n, %c1 : i64
    %isodd = arith.cmpi ne, %odd, %c0 : i64
    %empty = arith.cmpi eq, %n, %c0 : i64
    %b0 = arith.ori %sbad, %isodd : i1
    %b1 = arith.ori %b0, %empty : i1
    cf.cond_br %b1, ^ret(%edec : i64), ^loop(%c1, %p, %n : i64, !llvm.ptr, i64)
  ^after(%f: i64, %ap: !llvm.ptr, %an: i64):
    %nosig = arith.cmpi eq, %f, %c0 : i64
    cf.cond_br %nosig, ^ret(%emiss : i64), ^choose
  ^choose:
    %cfg = func.call @tls_hs_cfg(%hs) : (!llvm.ptr) -> !llvm.ptr
    %scheme = func.call @tls_hs_pick_scheme(%cfg, %ap, %an) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    layout.store %scheme, %hs, @tls_hs::@cv_scheme : i64, !llvm.ptr
    func.call @tls_hs_th_add(%hs, %msg, %total) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    layout.store %c1, %hs, @tls_hs::@cert_requested : i64, !llvm.ptr
    layout.store %c4, %hs, @tls_hs::@state : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  // Server Certificate (§4.4.2) and path validation; an empty chain is a
  // decode_error.
  func.func @tls_hs_client_cert(%hs: !llvm.ptr, %msg: !llvm.ptr, %total: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %a50 = arith.constant 50 : i64
    %edec = func.call @tls_hs_te(%a50) : (i64) -> i64
    %n = func.call @tls_hs_peer_chain(%hs, %msg, %total, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %err = arith.cmpi slt, %n, %c0 : i64
    cf.cond_br %err, ^ret(%n : i64), ^count
  ^count:
    %none = arith.cmpi eq, %n, %c0 : i64
    cf.cond_br %none, ^ret(%edec : i64), ^ok
  ^ok:
    layout.store %c5, %hs, @tls_hs::@state : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  // Server CertificateVerify.
  func.func @tls_hs_client_cv(%hs: !llvm.ptr, %msg: !llvm.ptr, %total: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c6 = arith.constant 6 : i64
    %true = arith.constant true
    %v = func.call @tls_hs_check_cv(%hs, %msg, %total, %true) : (!llvm.ptr, !llvm.ptr, i64, i1) -> i64
    %ok = arith.cmpi eq, %v, %c0 : i64
    scf.if %ok {
      layout.store %c6, %hs, @tls_hs::@state : i64, !llvm.ptr
    }
    return %v : i64
  }

  // Server Finished (§4.4.4), then the client's second flight.
  func.func @tls_hs_client_fin(%hs: !llvm.ptr, %msg: !llvm.ptr, %total: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c20 = arith.constant 20 : i64
    %c48 = arith.constant 48 : i64
    %c1024 = arith.constant 1024 : i64
    %false = arith.constant false
    %enomem = arith.constant -12 : i64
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
    %h = llvm.alloca %c48 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %want = llvm.alloca %c48 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @tls_hs_th_get(%hs, %h) : (!llvm.ptr, !llvm.ptr) -> ()
    %shs = layout.addr %hs, @tls_hs::@s_hs : !llvm.ptr
    func.call @tls13_finished(%hl, %want, %shs, %h) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %body = llvm.getelementptr %msg[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %eq = llvm.call @ct_memeq(%want, %body, %hl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %good = arith.cmpi eq, %eq, %c1 : i64
    cf.cond_br %good, ^accept, ^ret(%edecr : i64)
  ^accept:
    func.call @tls_hs_th_add(%hs, %msg, %total) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %mr = func.call @tls_hs_ks_master(%hs) : (!llvm.ptr) -> i64
    %mbad = arith.cmpi ne, %mr, %c0 : i64
    cf.cond_br %mbad, ^ret(%eint : i64), ^read3
  ^read3:
    %sap = layout.addr %hs, @tls_hs::@s_ap : !llvm.ptr
    %s1 = func.call @tls_hs_cb_secret(%hs, %c3, %c0, %sap) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %s1bad = arith.cmpi ne, %s1, %c0 : i64
    cf.cond_br %s1bad, ^ret(%s1 : i64), ^flight
  ^flight:
    // Certificate (with the chain when cv_scheme names a credential,
    // otherwise empty), CertificateVerify, Finished (§4.4).
    %cfg = func.call @tls_hs_cfg(%hs) : (!llvm.ptr) -> !llvm.ptr
    %creq = layout.load %hs, @tls_hs::@cert_requested : !llvm.ptr -> i64
    %sendcert = arith.cmpi ne, %creq, %c0 : i64
    %scheme = layout.load %hs, @tls_hs::@cv_scheme : !llvm.ptr -> i64
    %withkey = arith.cmpi ne, %scheme, %c0 : i64
    %cb = func.call @tls_hs_auth_bytes(%cfg) : (!llvm.ptr) -> i64
    %size = arith.addi %cb, %c1024 : i64
    %scra, %scrm, %buf = func.call @tls_hs_scratch_buf(%size) : (i64) -> (!llvm.ptr, i64, !llvm.ptr)
    %nullb = llvm.mlir.zero : !llvm.ptr
    %nobuf = llvm.icmp "eq" %buf, %nullb : !llvm.ptr
    cf.cond_br %nobuf, ^ret(%enomem : i64), ^build
  ^build:
    %w_rsz = layout.size @tls_rd
    %w = llvm.alloca %w_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @tls_wr_init(%w, %buf, %size) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    scf.if %sendcert {
      func.call @tls_hs_write_cert(%w, %cfg, %scheme) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    %p1 = func.call @tls_wr_pos(%w) : (!llvm.ptr) -> i64
    func.call @tls_hs_th_add(%hs, %buf, %p1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    cf.cond_br %withkey, ^ccv, ^cfin(%p1 : i64)
  ^ccv:
    %cv = func.call @tls_hs_write_cv(%hs, %w, %scheme, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> i64
    %p2 = func.call @tls_wr_pos(%w) : (!llvm.ptr) -> i64
    %cvmsg = llvm.getelementptr %buf[%p1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cvlen = arith.subi %p2, %p1 : i64
    func.call @tls_hs_th_add(%hs, %cvmsg, %cvlen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %cvbad = arith.cmpi ne, %cv, %c0 : i64
    cf.cond_br %cvbad, ^out(%cv : i64), ^cfin(%p2 : i64)
  ^cfin(%pf: i64):
    func.call @tls_hs_th_get(%hs, %h) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @tls_wr_be(%w, %c20, %c1) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_be(%w, %hl, %c3) : (!llvm.ptr, i64, i64) -> ()
    %fv = func.call @tls_wr_skip(%w, %hl) : (!llvm.ptr, i64) -> !llvm.ptr
    %werr = func.call @tls_wr_err(%w) : (!llvm.ptr) -> i64
    %wbad = arith.cmpi ne, %werr, %c0 : i64
    cf.cond_br %wbad, ^out(%eint : i64), ^fmac
  ^fmac:
    %chs = layout.addr %hs, @tls_hs::@c_hs : !llvm.ptr
    func.call @tls13_finished(%hl, %fv, %chs, %h) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %pe = func.call @tls_wr_pos(%w) : (!llvm.ptr) -> i64
    %fm = llvm.getelementptr %buf[%pf] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %fmlen = arith.subi %pe, %pf : i64
    func.call @tls_hs_th_add(%hs, %fm, %fmlen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %er = func.call @tls_hs_cb_emit(%hs, %c2, %buf, %pe) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^out(%er : i64)
  ^out(%o: i64):
    func.call @tls_hs_scratch_done(%scra, %scrm) : (!llvm.ptr, i64) -> ()
    %obad = arith.cmpi ne, %o, %c0 : i64
    cf.cond_br %obad, ^ret(%o : i64), ^res
  ^res:
    %rr = func.call @tls_hs_ks_res(%hs) : (!llvm.ptr) -> i64
    %rbad = arith.cmpi ne, %rr, %c0 : i64
    cf.cond_br %rbad, ^ret(%eint : i64), ^write3
  ^write3:
    %cap = layout.addr %hs, @tls_hs::@c_ap : !llvm.ptr
    %s2 = func.call @tls_hs_cb_secret(%hs, %c3, %c1, %cap) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    layout.store %c7, %hs, @tls_hs::@state : i64, !llvm.ptr
    cf.br ^ret(%s2 : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  // NewSessionTicket (§4.6.1): keeps the ticket, its PSK, its early_data
  // max_early_data_size (§4.2.10), the connection's ALPN and (QUIC) the
  // server's transport parameters.
  func.func @tls_hs_client_nst(%hs: !llvm.ptr, %msg: !llvm.ptr, %total: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %c512 = arith.constant 512 : i64
    %t_early = arith.constant 42 : i64
    %quicmax = arith.constant 4294967295 : i64
    %week = arith.constant 604800 : i64
    %a47 = arith.constant 47 : i64
    %a50 = arith.constant 50 : i64
    %a80 = arith.constant 80 : i64
    %eill = func.call @tls_hs_te(%a47) : (i64) -> i64
    %edec = func.call @tls_hs_te(%a50) : (i64) -> i64
    %eint = func.call @tls_hs_te(%a80) : (i64) -> i64
    %r_rsz = layout.size @tls_rd
    %r = llvm.alloca %r_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %nonce_rsz = layout.size @tls_rd
    %nonce = llvm.alloca %nonce_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tk_rsz = layout.size @tls_rd
    %tk = llvm.alloca %tk_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %exts_rsz = layout.size @tls_rd
    %exts = llvm.alloca %exts_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ed_rsz = layout.size @tls_rd
    %ed = llvm.alloca %ed_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %body = llvm.getelementptr %msg[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %blen = arith.subi %total, %c4 : i64
    func.call @tls_rd_init(%r, %body, %blen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %life = func.call @tls_rd_be(%r, %c4) : (!llvm.ptr, i64) -> i64
    %add = func.call @tls_rd_be(%r, %c4) : (!llvm.ptr, i64) -> i64
    func.call @tls_rd_vec(%r, %c1, %nonce) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @tls_rd_vec(%r, %c2, %tk) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @tls_rd_vec(%r, %c2, %exts) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %bad = func.call @tls_hs_rd_bad(%r) : (!llvm.ptr) -> i1
    %tl = func.call @tls_rd_left(%tk) : (!llvm.ptr) -> i64
    %notk = arith.cmpi eq, %tl, %c0 : i64
    %bad2 = arith.ori %bad, %notk : i1
    cf.cond_br %bad2, ^ret(%edec : i64), ^exts(%c0, %c0 : i64, i64)
  ^exts(%seen: i64, %maxe: i64):
    // Unknown extensions are ignored (§4.6.1); early_data holds a u32.
    %left = func.call @tls_rd_left(%exts) : (!llvm.ptr) -> i64
    %end = arith.cmpi eq, %left, %c0 : i64
    cf.cond_br %end, ^life, ^ext
  ^ext:
    %t = func.call @tls_rd_be(%exts, %c2) : (!llvm.ptr, i64) -> i64
    func.call @tls_rd_vec(%exts, %c2, %ed) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %ee = func.call @tls_rd_err(%exts) : (!llvm.ptr) -> i64
    %eebad = arith.cmpi ne, %ee, %c0 : i64
    cf.cond_br %eebad, ^ret(%edec : i64), ^which
  ^which:
    %isearly = arith.cmpi eq, %t, %t_early : i64
    cf.cond_br %isearly, ^early, ^exts(%seen, %maxe : i64, i64)
  ^early:
    %dup = arith.cmpi ne, %seen, %c0 : i64
    cf.cond_br %dup, ^ret(%eill : i64), ^early_val
  ^early_val:
    %v = func.call @tls_rd_be(%ed, %c4) : (!llvm.ptr, i64) -> i64
    %vbad = func.call @tls_hs_rd_bad(%ed) : (!llvm.ptr) -> i1
    cf.cond_br %vbad, ^ret(%edec : i64), ^early_quic
  ^early_quic:
    // RFC 9001 §4.6.1: any other size is a PROTOCOL_VIOLATION.
    %isq = func.call @tls_hs_quic(%hs) : (!llvm.ptr) -> i1
    %notmax = arith.cmpi ne, %v, %quicmax : i64
    %qbad = arith.andi %isq, %notmax : i1
    cf.cond_br %qbad, ^ret(%eill : i64), ^exts(%c1, %v : i64, i64)
  ^life:
    %toolong = arith.cmpi ugt, %life, %week : i64
    cf.cond_br %toolong, ^ret(%eill : i64), ^keepable
  ^keepable:
    %zero = arith.cmpi eq, %life, %c0 : i64
    %big = arith.cmpi ugt, %tl, %c512 : i64
    %skip = arith.ori %zero, %big : i1
    cf.cond_br %skip, ^ret(%c0 : i64), ^keep
  ^keep:
    %hl = func.call @tls_hs_hl(%hs) : (!llvm.ptr) -> i64
    %s = layout.addr %hs, @tls_hs::@session : !llvm.ptr
    %psk = layout.addr %s, @tls_session::@psk : !llvm.ptr
    %res = layout.addr %hs, @tls_hs::@res_master : !llvm.ptr
    %nl = func.call @tls_rd_left(%nonce) : (!llvm.ptr) -> i64
    %np = func.call @tls_rd_ptr(%nonce, %nl) : (!llvm.ptr, i64) -> !llvm.ptr
    %lr = llvm.mlir.addressof @tls_hs_l_resumption : !llvm.ptr
    %e = func.call @tls13_expand_label(%hl, %psk, %hl, %res, %lr, %c10, %np, %nl) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ebad = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %ebad, ^ret(%eint : i64), ^fill
  ^fill:
    %suite = layout.load %hs, @tls_hs::@suite : !llvm.ptr -> i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %tp = func.call @tls_rd_ptr(%tk, %tl) : (!llvm.ptr, i64) -> !llvm.ptr
    %td = layout.addr %s, @tls_session::@ticket : !llvm.ptr
    %m = llvm.call @memcpy(%td, %tp, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %suite, %s, @tls_session::@suite : i64, !llvm.ptr
    layout.store %add, %s, @tls_session::@age_add : i64, !llvm.ptr
    layout.store %life, %s, @tls_session::@lifetime_s : i64, !llvm.ptr
    layout.store %now, %s, @tls_session::@received_ns : i64, !llvm.ptr
    layout.store %tl, %s, @tls_session::@ticket_len : i64, !llvm.ptr
    // The connection's ALPN, which early data must use again.
    %al = layout.load %hs, @tls_hs::@alpn_len : !llvm.ptr -> i64
    %asrc = layout.addr %hs, @tls_hs::@alpn : !llvm.ptr
    %adst = layout.addr %s, @tls_session::@alpn : !llvm.ptr
    %ma = llvm.call @memcpy(%adst, %asrc, %al) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %al, %s, @tls_session::@alpn_len : i64, !llvm.ptr
    // The server's transport parameters (RFC 9000 §7.4.1); without room
    // for them the session cannot carry early data.
    %ptp = layout.load %hs, @tls_hs::@peer_tp : !llvm.ptr -> !llvm.ptr
    %ptl = layout.load %hs, @tls_hs::@peer_tp_len : !llvm.ptr -> i64
    %fits = arith.cmpi ule, %ptl, %c512 : i64
    %kept = arith.select %fits, %ptl, %c0 : i64
    %tdst = layout.addr %s, @tls_session::@tp : !llvm.ptr
    %mt = llvm.call @memcpy(%tdst, %ptp, %kept) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %kept, %s, @tls_session::@tp_len : i64, !llvm.ptr
    %emax = arith.select %fits, %maxe, %c0 : i64
    layout.store %emax, %s, @tls_session::@max_early : i64, !llvm.ptr
    layout.store %c1, %s, @tls_session::@valid : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%rv: i64):
    return %rv : i64
  }
}
