// TLS 1.3 handshake state machine, client and server (RFC 8446 §4), kept
// separate from the record layer so TLS over a byte stream
// (net/tls/conn.mlir) and QUIC (RFC 9001 §4) drive the same code: the
// caller feeds handshake bytes per encryption level and receives outgoing
// handshake bytes and traffic secrets through two callbacks.
//
// Encryption levels: 0 Initial (plaintext), 1 0-RTT (early data, QUIC
// only), 2 Handshake, 3 Application.
//
//   tls_hs_new(cfg, ctx, secret_fn, emit_fn) -> hs | null (out of memory)
//     secret_fn(ctx, level, dir, suite, secret, hl) -> 0 | error
//         install a traffic secret: dir 0 = read (from the peer), 1 =
//         write.  Write secrets for a level are installed only after every
//         message of the previous level has been emitted.
//     emit_fn(ctx, level, data, len) -> 0 | error
//         send handshake bytes at that level (whole messages)
//   tls_hs_set_quic(hs, tp, tplen)      before tls_hs_start: QUIC mode
//       (RFC 9001) for this handshake: no KeyUpdate messages,
//       quic_transport_parameters (0x39) sent with tp (pointer kept, not
//       copied) and required from the peer.  Per handshake, so one
//       configuration (tls_config_ref) serves every QUIC connection
//   tls_hs_start(hs) -> 0 | error       client: emit the ClientHello
//   tls_hs_input(hs, level, data, len) -> 0 | error
//       consume handshake bytes received at a level; messages may span
//       calls but not levels (§5.1).  Post-handshake: NewSessionTicket
//       (client) and KeyUpdate (both; rejected in QUIC mode).
//   tls_hs_key_update(hs, request_peer) -> 0 | error     §4.6.3
//   tls_hs_done(hs) -> 1 when both Finished messages are verified
//   tls_hs_suite / tls_hs_group / tls_hs_resumed(hs) -> i64
//   tls_hs_early(hs) -> 0 early data not offered (or not applicable), 1
//       client offered it and awaits EncryptedExtensions, 2 accepted, 3
//       rejected (the handshake goes on as 1-RTT)
//   tls_hs_early_tp(hs, &ptr) -> length: client, when this handshake
//       offered early data, the server transport parameters remembered in
//       the offered session (copied into hs, valid while hs lives), which
//       QUIC applies before sending 0-RTT (RFC 9000 §7.4.1); else 0
//   tls_hs_alpn(hs, &ptr) /
//   tls_hs_peer_tp(hs, &ptr) -> length (0 = none)
//   tls_hs_peer_cert(hs, &ptr) -> length: the DER leaf certificate the
//       peer presented (server: the client's, after client
//       authentication; client: the server's), copied into hs and valid
//       while hs lives; 0 = none
//   tls_hs_session(hs, out) -> 0 | -ENOENT: client copies the last
//       NewSessionTicket as an @tls_session record for
//       tls_config_set_session
//   tls_hs_free(hs)                     wipes secrets, frees buffers
// Errors: TLS_E(alert) = -(256 + alert), X.509 codes, -errno (see
// net/tls/record.mlir); after an error every call returns it again.
//
// Supported: suites 0x1301/0x1302/0x1303; groups X25519 (RFC 7748),
// X25519MLKEM768 (0x11EC, draft-ietf-tls-ecdhe-mlkem §3: client share =
// ML-KEM-768 ek || X25519 public, server share = ciphertext || X25519
// public, secret = K || X25519 secret) and secp256r1 (0x0017, §4.2.8.2:
// 65-byte UncompressedPointRepresentation validated per SEC 1 §3.2.2.1,
// illegal_parameter otherwise; secret = the 32-byte x-coordinate of the
// ECDH result, §7.4.2; crypto/ecdsa.mlir ecdh_p256); HelloRetryRequest
// with cookie echo (§4.1.4, transcript message_hash §4.4.1); server_name,
// ALPN (RFC 7301), signature_algorithms (sent: mldsa65, ed25519,
// ecdsa_secp256r1_sha256, ecdsa_secp384r1_sha384, ecdsa_secp521r1_sha512,
// rsa_pss_rsae_*, rsa_pss_pss_* and, for certificates only, rsa_pkcs1_*;
// see tls_cv_verify); Certificate + CertificateVerify (§4.4.2-3) signed
// with a configured credential (tls_config_set_cert: ed25519 0x0807,
// ecdsa_secp256r1_sha256 0x0403 with an RFC 6979 nonce and a DER
// signature, or mldsa65 0x0905, draft-ietf-tls-mldsa: hedged
// ML-DSA-65 over the CertificateVerify content with the empty context,
// FIPS 204 Algorithm 2); with a classical and an ML-DSA credential the
// one whose scheme comes first in the peer's signature_algorithms is used
// (the peer's preference order, §4.2.3; tls_hs_pick_scheme), and one must
// be listed (server: handshake_failure otherwise, §4.2.3, §4.4.2.2);
// Ed25519/ECDSA/RSA-PSS/ML-DSA-65 verification; X.509 path validation
// (crypto/x509.mlir, purpose serverAuth for a server chain, clientAuth for
// a client chain).  Client authentication (§4.3.2, §4.4.2-3): a server
// with tls_config_set_client_auth mode 1 or 2 sends a CertificateRequest
// (empty context, signature_algorithms) after EncryptedExtensions in a
// full handshake (never when resuming), then expects the client
// Certificate and, for a non-empty chain, a CertificateVerify signed
// with the "TLS 1.3, client CertificateVerify" context before the client
// Finished; an empty chain is certificate_required (116) under mode 2.  A
// client answers a CertificateRequest with its configured chain and a
// CertificateVerify when its key's scheme is in the request's
// signature_algorithms, otherwise (or without a certificate) with an
// empty Certificate (§4.4.2.3); PSK resumption with psk_dhe_ke only (§4.2.9-11,
// binders §4.2.11.2) and stateless tickets sealed with ChaCha20-Poly1305
// under the server ticket key (7200 s lifetime):
//   ticket = nonce(12) || AEAD(plaintext), plaintext: 0 suite u16
//   2 psk[48]  50 age_add u32  54 issued_ns u64 (monotonic, native order)
//   62 lifetime_s u32  66 max_early_data u32 (0 = no early data)
//   70 ticket id[16] (random)  86 SHA-256(early data ctx)[32]
//   118 ALPN length u8  119 ALPN (the protocol negotiated when issued)
//
// Early data (0-RTT) for QUIC (§2.3, §4.2.10, §7.1, §8; RFC 9001 §4.6,
// §8.3), enabled by tls_config_set_early_data and only offered or accepted
// while the handshake is in QUIC mode.  No EndOfEarlyData
// is sent or expected (RFC 9001 §8.3), so early data never runs over a
// byte stream.
// Client: offers early_data when the session allows it (max_early_data >
// 0, alive, its ALPN in the configured list, or no ALPN on either), never
// after a HelloRetryRequest, and installs client_early_traffic_secret =
// Derive-Secret(Early Secret(PSK), "c e traffic", ClientHello) at level 1
// for writing (session's suite) right after emitting the ClientHello.  An
// HRR or a ServerHello without the PSK rejects it; early_data in
// EncryptedExtensions accepts it, but only for PSK identity 0, the
// session's suite and its ALPN (illegal_parameter otherwise), and is
// unsupported_extension when not offered.  A NewSessionTicket early_data
// extension must hold 4 bytes; in QUIC mode a max_early_data_size other
// than 0xffffffff is RFC 9001's PROTOCOL_VIOLATION, reported as
// illegal_parameter (TLS_E(47)).
// Server: NewSessionTickets carry early_data (0xffffffff) when enabled.
// Early data is accepted (level 1 read secret installed before the
// Handshake secrets, early_data in EncryptedExtensions) only when it is
// enabled, the ticket for PSK identity 0 allows it, no HelloRetryRequest
// was sent, the negotiated suite and ALPN equal the ticket's, SHA-256 of
// the configured ctx equals the bound one, the ticket age is fresh (§8.3:
// |(obfuscated_ticket_age - age_add) - (now - issued)| <= 10 s) and the
// ticket id enters the configuration's strike register (§8.1, single
// use; a replay or a register full of live ids rejects).  Otherwise the
// PSK handshake goes on and early data is rejected; early_data in a
// ClientHello after HelloRetryRequest is illegal_parameter.
//
// Session record @tls_session and handshake object @tls_hs (with the
// scratch records @tls_hs_kex, @tls_hs_sh, @tls_hs_ch, @tls_hs_sel) are
// declared in guest/layout/tls_hs.mlir; a session keeps tickets and
// transport parameters of at most 512 bytes (longer tickets are not kept,
// longer transport parameters disable early data).
// States: 0 new, 1 wait ServerHello, 2 wait EncryptedExtensions,
//   3 wait CertificateRequest/Certificate, 4 wait Certificate, 5 wait
//   CertificateVerify, 6 wait Finished (client), 7 connected, 10 wait
//   ClientHello, 11 wait ClientHello after HRR, 12 wait Finished (server),
//   13 wait client Certificate, 14 wait client CertificateVerify, 99
//   failed.
// Cost: one key exchange, one signature (two with client authentication:
// one per side), O(chain) verifications and
// O(transcript) hashing per handshake, plus O(ctx) hashing and one
// strike-register probe (O(1) expected) per early data attempt; buffers
// are bounded (handshake messages up to 128 KiB).  Outgoing flights are
// built in the calling task's scratch arena (sched_scratch) and released
// once emitted, so a handshake step allocates from the heap only when a
// flight outgrows the arena's chunk.
//
// Forks (parallel audit A2-A4; the shared fork rule of docs/SPEC.md
// §19.6): independent public-key operations of about 30 us or more run as
// one work.parallel_for over the operation index with grain 1.  Lazy
// binary splitting (sched/pfor.mlir) splits only when this CPU's deque is
// empty, so one CPU or a crowded deque runs them inline in index order,
// with no second heuristic here.  Client shares: P-256 keygen, ML-KEM-768
// KeyGen and one X25519 base multiplication (its public value is copied
// into the second share when X25519 and X25519MLKEM768 are both offered,
// where it was computed twice before).  Server: hybrid Encaps, X25519 and
// X25519 base; X25519 shared and base; P-256 d G and ECDH d Q after d is
// drawn.  Client finish, hybrid: Decaps and X25519.  Either side: the
// peer's path validation and its CertificateVerify signature when the
// latter is already buffered (tls_hs_peer_chain).  Wire bytes are
// reserved in wire order before the fork, so the output is identical to
// the serial order's.  test_tls_kex_fork checks every share against the
// primitives on the same secrets and both sides' secrets per group, and
// prints forked against serial times (4 vCPUs pinned under SCHED_RR, 4
// boots, medians): client shares 1.74 -> 1.48 ms, server hybrid 420 ->
// 284 us, client hybrid finish 265 -> 214 us, server secp256r1 2.92 ->
// 1.55 ms; the peer chain [Ed25519 leaf, ECDSA intermediate] with a P-256
// CertificateVerify 2394 -> 1662 us (test_tls_chain_cv_fork_bench;
// docs/SPEC.md §19.6).
//
// This part (net/tls/hs_common.mlir): helpers, the key schedule, key
// exchange, certificate and CertificateVerify handling shared by both
// sides, KeyUpdate, message dispatch and the API.  The client side is
// net/tls/hs_client.mlir, the server side net/tls/hs_server.mlir.
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sched_scratch() -> !llvm.ptr
  llvm.func @arena_mark(!llvm.ptr) -> i64
  llvm.func @arena_alloc(!llvm.ptr, i64, i64) -> !llvm.ptr
  llvm.func @arena_release(!llvm.ptr, i64)
  llvm.func @ct_wipe(!llvm.ptr, i64)
  llvm.func @rng_bytes(!llvm.ptr, i64)
  func.func private @civil_ns() -> i64
  func.func private @tls_rd_init(!llvm.ptr, !llvm.ptr, i64)
  func.func private @tls_rd_be(!llvm.ptr, i64) -> i64
  func.func private @tls_rd_ptr(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @tls_rd_vec(!llvm.ptr, i64, !llvm.ptr)
  func.func private @tls_rd_left(!llvm.ptr) -> i64
  func.func private @tls_rd_err(!llvm.ptr) -> i64
  func.func private @tls_wr_be(!llvm.ptr, i64, i64)
  func.func private @tls_wr_bytes(!llvm.ptr, !llvm.ptr, i64)
  func.func private @tls_wr_skip(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @tls_wr_open(!llvm.ptr, i64) -> i64
  func.func private @tls_wr_close(!llvm.ptr, i64, i64)
  func.func private @tls13_extract(i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @tls13_derive_secret(i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @tls13_finished(i64, !llvm.ptr, !llvm.ptr, !llvm.ptr)
  func.func private @tls13_update_secret(i64, !llvm.ptr) -> i64
  func.func private @tls_th_init(!llvm.ptr)
  func.func private @tls_th_update(!llvm.ptr, !llvm.ptr, i64)
  func.func private @tls_th_hash(!llvm.ptr, i64, !llvm.ptr)
  func.func private @tls_th_fix(!llvm.ptr, i64)
  func.func private @x25519(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @x25519_base(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @mlkem768_keypair_derand(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)
  func.func private @mlkem768_encaps_derand(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @mlkem768_decaps(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @ed25519_sign(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr)
  func.func private @ed25519_verify(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @mldsa65_sign(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @mldsa65_verify(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @sha256_digest(!llvm.ptr, !llvm.ptr, i64)
  func.func private @sha384_digest(!llvm.ptr, !llvm.ptr, i64)
  func.func private @x509_verify_chain(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @x509_spki(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @sha512_digest(!llvm.ptr, !llvm.ptr, i64)
  func.func private @ecdsa_verify_der(i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @rsa_pss_verify(!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  func.func private @ecdsa_p256_keygen(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @ecdsa_p256_sign(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @ecdsa_sig_der(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @ecdh_p256(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @ecdsa_p256_draw(!llvm.ptr)
  func.func private @ecdsa_p256_pubkey(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @tls_hs_client_hello(!llvm.ptr) -> i64
  func.func private @tls_hs_client_sh(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_hs_drop_kex(!llvm.ptr)
  func.func private @tls_hs_keep_copy(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_hs_client_ee(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_hs_client_cr(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_hs_client_cert(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_hs_client_cv(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_hs_client_fin(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_hs_client_nst(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_hs_server_ch(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_hs_server_ccert(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_hs_server_ccv(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_hs_server_fin(!llvm.ptr, !llvm.ptr, i64) -> i64

  llvm.mlir.global internal constant @l_derived("derived") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_chs("c hs traffic") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_shs("s hs traffic") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_cap("c ap traffic") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_sap("s ap traffic") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_exp("exp master") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_res("res master") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_binder("res binder") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_cet("c e traffic") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @cv_ctx_server("TLS 1.3, server CertificateVerify") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @cv_ctx_client("TLS 1.3, client CertificateVerify") {addr_space = 0 : i32}

  //===-- small helpers -------------------------------------------------===//

  // TLS_E(alert)
  func.func @tls_hs_te(%alert: i64) -> i64 {
    %m256 = arith.constant -256 : i64
    %e = arith.subi %m256, %alert : i64
    return %e : i64
  }
  // Records the first error and fails the handshake.
  func.func private @fail(%hs: !llvm.ptr, %e: i64) -> i64 {
    %c99 = arith.constant 99 : i64
    layout.store %e, %hs, @tls_hs::@error : i64, !llvm.ptr
    layout.store %c99, %hs, @tls_hs::@state : i64, !llvm.ptr
    return %e : i64
  }
  func.func @tls_hs_hl(%hs: !llvm.ptr) -> i64 {
    %v = layout.load %hs, @tls_hs::@hl : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @tls_hs_cfg(%hs: !llvm.ptr) -> !llvm.ptr {
    %v = layout.load %hs, @tls_hs::@cfg : !llvm.ptr -> !llvm.ptr
    return %v : !llvm.ptr
  }
  func.func @tls_hs_quic(%hs: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %q = layout.load %hs, @tls_hs::@quic : !llvm.ptr -> i64
    %b = arith.cmpi ne, %q, %c0 : i64
    return %b : i1
  }
  func.func @tls_hs_set_quic(%hs: !llvm.ptr, %tp: !llvm.ptr, %len: i64) {
    %c1 = arith.constant 1 : i64
    layout.store %c1, %hs, @tls_hs::@quic : i64, !llvm.ptr
    layout.store %tp, %hs, @tls_hs::@quic_tp : !llvm.ptr, !llvm.ptr
    layout.store %len, %hs, @tls_hs::@quic_tp_len : i64, !llvm.ptr
    return
  }
  // Flight buffers come from the task's scratch arena (sched_scratch,
  // mm/arena.mlir) under a mark released when the flight has been emitted
  // (the emit callback copies it): (arena, mark, buffer), buffer null when
  // memory runs out.
  func.func @tls_hs_scratch_buf(%size: i64) -> (!llvm.ptr, i64, !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %a = llvm.call @sched_scratch() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %a, %z : !llvm.ptr
    %r:2 = scf.if %none -> (i64, !llvm.ptr) {
      scf.yield %c0, %z : i64, !llvm.ptr
    } else {
      %m = llvm.call @arena_mark(%a) : (!llvm.ptr) -> i64
      %b = llvm.call @arena_alloc(%a, %size, %c16) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      scf.yield %m, %b : i64, !llvm.ptr
    }
    return %a, %r#0, %r#1 : !llvm.ptr, i64, !llvm.ptr
  }
  func.func @tls_hs_scratch_done(%a: !llvm.ptr, %m: i64) {
    llvm.call @arena_release(%a, %m) : (!llvm.ptr, i64) -> ()
    return
  }
  // 1 when r failed or has bytes left.
  func.func @tls_hs_rd_bad(%r: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %e = func.call @tls_rd_err(%r) : (!llvm.ptr) -> i64
    %l = func.call @tls_rd_left(%r) : (!llvm.ptr) -> i64
    %x = arith.ori %e, %l : i64
    %b = arith.cmpi ne, %x, %c0 : i64
    return %b : i1
  }
  func.func @tls_hs_rd_cur(%r: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %p = func.call @tls_rd_ptr(%r, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }

  // Installs a secret of the given suite (hash length hl).
  func.func @tls_hs_cb_secret_as(%hs: !llvm.ptr, %level: i64, %dir: i64, %suite: i64, %hl: i64, %secret: !llvm.ptr) -> i64 {
    %ctx = layout.load %hs, @tls_hs::@ctx : !llvm.ptr -> !llvm.ptr
    %fp = layout.load %hs, @tls_hs::@secret_fn : !llvm.ptr -> !llvm.ptr
    %r = llvm.call %fp(%ctx, %level, %dir, %suite, %secret, %hl) : !llvm.ptr, (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  // Installs a secret of the negotiated suite.
  func.func @tls_hs_cb_secret(%hs: !llvm.ptr, %level: i64, %dir: i64, %secret: !llvm.ptr) -> i64 {
    %suite = layout.load %hs, @tls_hs::@suite : !llvm.ptr -> i64
    %hl = func.call @tls_hs_hl(%hs) : (!llvm.ptr) -> i64
    %r = func.call @tls_hs_cb_secret_as(%hs, %level, %dir, %suite, %hl, %secret) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }
  func.func @tls_hs_cb_emit(%hs: !llvm.ptr, %level: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %ctx = layout.load %hs, @tls_hs::@ctx : !llvm.ptr -> !llvm.ptr
    %fp = layout.load %hs, @tls_hs::@emit_fn : !llvm.ptr -> !llvm.ptr
    %r = llvm.call %fp(%ctx, %level, %p, %n) : !llvm.ptr, (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @tls_hs_th_add(%hs: !llvm.ptr, %p: !llvm.ptr, %n: i64) {
    %th = layout.addr %hs, @tls_hs::@transcript : !llvm.ptr
    func.call @tls_th_update(%th, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }
  func.func @tls_hs_th_get(%hs: !llvm.ptr, %out: !llvm.ptr) {
    %th = layout.addr %hs, @tls_hs::@transcript : !llvm.ptr
    %hl = func.call @tls_hs_hl(%hs) : (!llvm.ptr) -> i64
    func.call @tls_th_hash(%th, %hl, %out) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    return
  }
  func.func private @empty_hash(%hl: i64, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %is256 = arith.cmpi eq, %hl, %c32 : i64
    scf.if %is256 {
      func.call @sha256_digest(%out, %out, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    } else {
      func.call @sha384_digest(%out, %out, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }
  // Big-endian store of the low n bytes of v.
  func.func @tls_hs_put_be(%p: !llvm.ptr, %v: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %k = arith.subi %n, %i : i64
      %k1 = arith.subi %k, %c1 : i64
      %sh = arith.muli %k1, %c8 : i64
      %b = arith.shrui %v, %sh : i64
      %t = arith.trunci %b : i64 to i8
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %t, %q : i8, !llvm.ptr
    }
    return
  }
  func.func @tls_hs_get_be(%p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %v = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %lb1 = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %lb1b = llvm.load %lb1 : !llvm.ptr -> i8
      %b = arith.extui %lb1b : i8 to i64
      %s = arith.shli %acc, %c8 : i64
      %o = arith.ori %s, %b : i64
      scf.yield %o : i64
    }
    return %v : i64
  }
  // Index of v in the i64 list list[0..n), or -1.
  func.func @tls_hs_list_find(%list: !llvm.ptr, %n: i64, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %m1) -> (i64) : i64 {
      %a = llvm.getelementptr %list[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %x = llvm.load %a : !llvm.ptr -> i64
      %eq = arith.cmpi eq, %x, %v : i64
      %none = arith.cmpi slt, %acc, %c0 : i64
      %take = arith.andi %eq, %none : i1
      %nacc = arith.select %take, %i, %acc : i64
      scf.yield %nacc : i64
    }
    return %r : i64
  }
  // 1 when the u16 list held by reader-range [p, p + n) contains v.
  func.func @tls_hs_u16_has(%p: !llvm.ptr, %n: i64, %v: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cnt = arith.divui %n, %c2 : i64
    %f = scf.for %i = %c0 to %cnt step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %o = arith.muli %i, %c2 : i64
      %q = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x = func.call @tls_hs_get_be(%q, %c2) : (!llvm.ptr, i64) -> i64
      %eq = arith.cmpi eq, %x, %v : i64
      %e = arith.extui %eq : i1 to i64
      %o2 = arith.ori %acc, %e : i64
      scf.yield %o2 : i64
    }
    %b = arith.cmpi ne, %f, %c0 : i64
    return %b : i1
  }
  // 1 when the ALPN ProtocolNameList contents [list, list + len) contain
  // the name [p, p + n).
  func.func @tls_hs_alpn_has(%list: !llvm.ptr, %len: i64, %p: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z32 = arith.constant 0 : i32
    %f = arith.constant false
    %t = arith.constant true
    cf.br ^walk(%c0 : i64)
  ^walk(%pos: i64):
    %end = arith.cmpi uge, %pos, %len : i64
    cf.cond_br %end, ^ret(%f : i1), ^entry
  ^entry:
    %lb2 = llvm.getelementptr %list[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lb2b = llvm.load %lb2 : !llvm.ptr -> i8
    %l = arith.extui %lb2b : i8 to i64
    %p1 = arith.addi %pos, %c1 : i64
    %next = arith.addi %p1, %l : i64
    %same = arith.cmpi eq, %l, %n : i64
    %fits = arith.cmpi ule, %next, %len : i64
    %cand = arith.andi %same, %fits : i1
    cf.cond_br %cand, ^cmp, ^walk(%next : i64)
  ^cmp:
    %q = llvm.getelementptr %list[%p1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r = llvm.call @memcmp(%q, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %eq = arith.cmpi eq, %r, %z32 : i32
    cf.cond_br %eq, ^ret(%t : i1), ^walk(%next : i64)
  ^ret(%res: i1):
    return %res : i1
  }

  // Unix seconds from the configuration or the RTC (negative errno when
  // there is no wall clock).
  func.func private @now_s(%hs: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %bil = arith.constant 1000000000 : i64
    %cfg = func.call @tls_hs_cfg(%hs) : (!llvm.ptr) -> !llvm.ptr
    %fixed = layout.load %cfg, @tls_config::@now_s : !llvm.ptr -> i64
    %set = arith.cmpi ne, %fixed, %c0 : i64
    cf.cond_br %set, ^ret(%fixed : i64), ^rtc
  ^rtc:
    // The SNTP-synchronised clock, else the RTC (net/sntp.mlir civil_ns).
    %w = func.call @civil_ns() : () -> i64
    %neg = arith.cmpi slt, %w, %c0 : i64
    %s = arith.divui %w, %bil : i64
    %r = arith.select %neg, %w, %s : i64
    cf.br ^ret(%r : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  //===-- key schedule (§7.1) -------------------------------------------===//

  // Early secret from the accepted PSK, or from hl zero bytes.
  func.func private @ks_early(%hs: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %hl = func.call @tls_hs_hl(%hs) : (!llvm.ptr) -> i64
    %mode = layout.load %hs, @tls_hs::@psk_mode : !llvm.ptr -> i64
    %use = arith.cmpi eq, %mode, %c2 : i64
    %psk = layout.addr %hs, @tls_hs::@psk : !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %ikm = llvm.select %use, %psk, %null : i1, !llvm.ptr
    %early = layout.addr %hs, @tls_hs::@early_secret : !llvm.ptr
    func.call @tls13_extract(%hl, %early, %null, %c0, %ikm, %hl) : (i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    return
  }

  // Derive-Secret(prev, "derived", "") into out.
  func.func private @ks_derived(%hl: i64, %out: !llvm.ptr, %prev: !llvm.ptr) -> i64 {
    %c7 = arith.constant 7 : i64
    %c48 = arith.constant 48 : i64
    %e = llvm.alloca %c48 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @empty_hash(%hl, %e) : (i64, !llvm.ptr) -> ()
    %ld = llvm.mlir.addressof @l_derived : !llvm.ptr
    %r = func.call @tls13_derive_secret(%hl, %out, %prev, %ld, %c7, %e) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @tls_hs_ks_handshake(%hs: !llvm.ptr, %shared: !llvm.ptr, %slen: i64) -> i64 {
    %c12 = arith.constant 12 : i64
    %c48 = arith.constant 48 : i64
    %hl = func.call @tls_hs_hl(%hs) : (!llvm.ptr) -> i64
    func.call @ks_early(%hs) : (!llvm.ptr) -> ()
    %d = llvm.alloca %c48 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %h = llvm.alloca %c48 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %early = layout.addr %hs, @tls_hs::@early_secret : !llvm.ptr
    %hsec = layout.addr %hs, @tls_hs::@hs_secret : !llvm.ptr
    %chs = layout.addr %hs, @tls_hs::@c_hs : !llvm.ptr
    %shs = layout.addr %hs, @tls_hs::@s_hs : !llvm.ptr
    %r1 = func.call @ks_derived(%hl, %d, %early) : (i64, !llvm.ptr, !llvm.ptr) -> i64
    func.call @tls13_extract(%hl, %hsec, %d, %hl, %shared, %slen) : (i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @tls_hs_th_get(%hs, %h) : (!llvm.ptr, !llvm.ptr) -> ()
    // Suite and binders are settled: only the suite's hash runs on.
    %th = layout.addr %hs, @tls_hs::@transcript : !llvm.ptr
    func.call @tls_th_fix(%th, %hl) : (!llvm.ptr, i64) -> ()
    %lc = llvm.mlir.addressof @l_chs : !llvm.ptr
    %ls = llvm.mlir.addressof @l_shs : !llvm.ptr
    %r2 = func.call @tls13_derive_secret(%hl, %chs, %hsec, %lc, %c12, %h) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %r3 = func.call @tls13_derive_secret(%hl, %shs, %hsec, %ls, %c12, %h) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @ct_wipe(%d, %c48) : (!llvm.ptr, i64) -> ()
    %r12 = arith.ori %r1, %r2 : i64
    %r = arith.ori %r12, %r3 : i64
    return %r : i64
  }

  // Master secret and the application/exporter secrets over the
  // transcript through the server Finished.
  func.func @tls_hs_ks_master(%hs: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c48 = arith.constant 48 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %hl = func.call @tls_hs_hl(%hs) : (!llvm.ptr) -> i64
    %d = llvm.alloca %c48 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %h = llvm.alloca %c48 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %hsec = layout.addr %hs, @tls_hs::@hs_secret : !llvm.ptr
    %master = layout.addr %hs, @tls_hs::@master : !llvm.ptr
    %cap = layout.addr %hs, @tls_hs::@c_ap : !llvm.ptr
    %sap = layout.addr %hs, @tls_hs::@s_ap : !llvm.ptr
    %exp = layout.addr %hs, @tls_hs::@exporter : !llvm.ptr
    %r1 = func.call @ks_derived(%hl, %d, %hsec) : (i64, !llvm.ptr, !llvm.ptr) -> i64
    func.call @tls13_extract(%hl, %master, %d, %hl, %null, %c0) : (i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @tls_hs_th_get(%hs, %h) : (!llvm.ptr, !llvm.ptr) -> ()
    %lc = llvm.mlir.addressof @l_cap : !llvm.ptr
    %ls = llvm.mlir.addressof @l_sap : !llvm.ptr
    %le = llvm.mlir.addressof @l_exp : !llvm.ptr
    %r2 = func.call @tls13_derive_secret(%hl, %cap, %master, %lc, %c12, %h) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %r3 = func.call @tls13_derive_secret(%hl, %sap, %master, %ls, %c12, %h) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %r4 = func.call @tls13_derive_secret(%hl, %exp, %master, %le, %c10, %h) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @ct_wipe(%d, %c48) : (!llvm.ptr, i64) -> ()
    %a = arith.ori %r1, %r2 : i64
    %b = arith.ori %r3, %r4 : i64
    %r = arith.ori %a, %b : i64
    return %r : i64
  }

  func.func @tls_hs_ks_res(%hs: !llvm.ptr) -> i64 {
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    %hl = func.call @tls_hs_hl(%hs) : (!llvm.ptr) -> i64
    %h = llvm.alloca %c48 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @tls_hs_th_get(%hs, %h) : (!llvm.ptr, !llvm.ptr) -> ()
    %master = layout.addr %hs, @tls_hs::@master : !llvm.ptr
    %res = layout.addr %hs, @tls_hs::@res_master : !llvm.ptr
    %lr = llvm.mlir.addressof @l_res : !llvm.ptr
    %r = func.call @tls13_derive_secret(%hl, %res, %master, %lr, %c10, %h) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  // PSK binder (§4.2.11.2): HMAC over Transcript-Hash(transcript so far ||
  // trunc[0..tlen)) with the finished key of Derive-Secret(Early(psk),
  // "res binder", "").
  func.func @tls_hs_binder(%hs: !llvm.ptr, %hl: i64, %psk: !llvm.ptr, %trunc: !llvm.ptr, %tlen: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    %c416 = arith.constant 416 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %early = llvm.alloca %c48 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %bk = llvm.alloca %c48 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %e = llvm.alloca %c48 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %h = llvm.alloca %c48 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %th = llvm.alloca %c416 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @tls13_extract(%hl, %early, %null, %c0, %psk, %hl) : (i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @empty_hash(%hl, %e) : (i64, !llvm.ptr) -> ()
    %lb = llvm.mlir.addressof @l_binder : !llvm.ptr
    %r = func.call @tls13_derive_secret(%hl, %bk, %early, %lb, %c10, %e) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %src = layout.addr %hs, @tls_hs::@transcript : !llvm.ptr
    %m = llvm.call @memcpy(%th, %src, %c416) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    func.call @tls_th_update(%th, %trunc, %tlen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_th_hash(%th, %hl, %h) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @tls13_finished(%hl, %out, %bk, %h) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    llvm.call @ct_wipe(%early, %c48) : (!llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%bk, %c48) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  // client_early_traffic_secret (§7.1) into @tls_hs::@c_early: Derive-Secret(Early
  // Secret(psk), "c e traffic", ClientHello) under hash length hl, while
  // the transcript holds exactly the ClientHello.
  func.func @tls_hs_ks_early_traffic(%hs: !llvm.ptr, %hl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c11 = arith.constant 11 : i64
    %c48 = arith.constant 48 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %es = llvm.alloca %c48 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %h = llvm.alloca %c48 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %psk = layout.addr %hs, @tls_hs::@psk : !llvm.ptr
    %out = layout.addr %hs, @tls_hs::@c_early : !llvm.ptr
    %th = layout.addr %hs, @tls_hs::@transcript : !llvm.ptr
    func.call @tls13_extract(%hl, %es, %null, %c0, %psk, %hl) : (i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @tls_th_hash(%th, %hl, %h) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %l = llvm.mlir.addressof @l_cet : !llvm.ptr
    %r = func.call @tls13_derive_secret(%hl, %out, %es, %l, %c11, %h) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @ct_wipe(%es, %c48) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  // CertificateVerify signed content (§4.4.3) into out (<= 146 bytes) with
  // the context string of the signer (server or client); returns its
  // length.
  func.func private @cv_content(%hs: !llvm.ptr, %out: !llvm.ptr, %server: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c33 = arith.constant 33 : i64
    %c64 = arith.constant 64 : i64
    %c98 = arith.constant 98 : i64
    %sp = arith.constant 32 : i8
    %z = arith.constant 0 : i8
    scf.for %i = %c0 to %c64 step %c33 : i64 {
      %q = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %n0 = arith.subi %c64, %i : i64
      %n = arith.minui %n0, %c33 : i64
      "llvm.intr.memset"(%q, %sp, %n) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    }
    %s = llvm.getelementptr %out[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %sctx = llvm.mlir.addressof @cv_ctx_server : !llvm.ptr
    %cctx = llvm.mlir.addressof @cv_ctx_client : !llvm.ptr
    %ctx = llvm.select %server, %sctx, %cctx : i1, !llvm.ptr
    %m = llvm.call @memcpy(%s, %ctx, %c33) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %zp = llvm.getelementptr %out[97] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %z, %zp : i8, !llvm.ptr
    %hp = llvm.getelementptr %out[98] : (!llvm.ptr) -> !llvm.ptr, i8
    func.call @tls_hs_th_get(%hs, %hp) : (!llvm.ptr, !llvm.ptr) -> ()
    %hl = func.call @tls_hs_hl(%hs) : (!llvm.ptr) -> i64
    %n = arith.addi %hl, %c98 : i64
    return %n : i64
  }

  //===-- key exchange -------------------------------------------------===//

  // Client key shares (KeyShareEntry list contents) for the configured
  // groups, or only the group a HelloRetryRequest asked for.  One X25519
  // secret serves both the X25519 and the hybrid share, and its public
  // value is computed once and copied into the second share; a secp256r1
  // share is a fresh P-256 key pair (UncompressedPointRepresentation,
  // §4.2.8.2).  The wire layout is written first (each share's bytes
  // reserved in wire order), then the independent key generations (P-256
  // keygen, ML-KEM-768 KeyGen, X25519 base multiplication) run as one
  // work.parallel_for over their index with grain 1 (header: forks).
  func.func @tls_hs_kex_client(%hs: !llvm.ptr, %w: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c4 = arith.constant 4 : i64
    %c65 = arith.constant 65 : i64
    %c1184 = arith.constant 1184 : i64
    %kexsz = layout.size @tls_hs_kex
    %gx = arith.constant 29 : i64
    %gp = arith.constant 23 : i64
    %ghyb = arith.constant 4588 : i64
    %enomem = arith.constant -12 : i64
    %cfg = func.call @tls_hs_cfg(%hs) : (!llvm.ptr) -> !llvm.ptr
    %old = layout.load %hs, @tls_hs::@kex : !llvm.ptr -> !llvm.ptr
    %nullz1 = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %old, %nullz1 : !llvm.ptr
    cf.cond_br %none, ^alloc, ^have(%old : !llvm.ptr)
  ^alloc:
    %k = llvm.call @alloc(%kexsz) : (i64) -> !llvm.ptr
    %nullz2 = llvm.mlir.zero : !llvm.ptr
    %kn = llvm.icmp "eq" %k, %nullz2 : !llvm.ptr
    cf.cond_br %kn, ^nomem, ^stored
  ^stored:
    layout.store %k, %hs, @tls_hs::@kex : !llvm.ptr, !llvm.ptr
    cf.br ^have(%k : !llvm.ptr)
  ^nomem:
    return %enomem : i64
  ^have(%kex: !llvm.ptr):
    llvm.call @rng_bytes(%kex, %c32) : (!llvm.ptr, i64) -> ()
    %dk = layout.addr %kex, @tls_hs_kex::@mlkem_dk : !llvm.ptr
    %kp = layout.addr %kex, @tls_hs_kex::@p256 : !llvm.ptr
    %hrr = layout.load %hs, @tls_hs::@hrr_done : !llvm.ptr -> i64
    %hg = layout.load %hs, @tls_hs::@hrr_group : !llvm.ptr -> i64
    %ishrr = arith.cmpi ne, %hrr, %c0 : i64
    %hasg = arith.cmpi ne, %hg, %c0 : i64
    %one = arith.andi %ishrr, %hasg : i1
    %ns = layout.load %cfg, @tls_config::@nshares : !llvm.ptr -> i64
    %count = arith.select %one, %c1, %ns : i64
    // Destinations, null when the group is not offered: 0 P-256 point,
    // 1 ML-KEM ek, 2 first X25519 public value, 3 second one (a copy).
    %dst = llvm.alloca %c4 x !llvm.ptr {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %d1 = llvm.getelementptr %dst[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %d2 = llvm.getelementptr %dst[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %d3 = llvm.getelementptr %dst[3] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %nullz1, %dst : !llvm.ptr, !llvm.ptr
    llvm.store %nullz1, %d1 : !llvm.ptr, !llvm.ptr
    llvm.store %nullz1, %d2 : !llvm.ptr, !llvm.ptr
    llvm.store %nullz1, %d3 : !llvm.ptr, !llvm.ptr
    %mask = scf.for %i = %c0 to %count step %c1 iter_args(%m = %c0) -> (i64) : i64 {
      %cg = layout.load %cfg, @tls_config::@groups[%i] : !llvm.ptr -> i64
      %g = arith.select %one, %hg, %cg : i64
      func.call @tls_wr_be(%w, %g, %c2) : (!llvm.ptr, i64, i64) -> ()
      %mk = func.call @tls_wr_open(%w, %c2) : (!llvm.ptr, i64) -> i64
      %ishyb = arith.cmpi eq, %g, %ghyb : i64
      %isp = arith.cmpi eq, %g, %gp : i64
      scf.if %isp {
        %pp = func.call @tls_wr_skip(%w, %c65) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.store %pp, %dst : !llvm.ptr, !llvm.ptr
      } else {
        scf.if %ishyb {
          %ek = func.call @tls_wr_skip(%w, %c1184) : (!llvm.ptr, i64) -> !llvm.ptr
          llvm.store %ek, %d1 : !llvm.ptr, !llvm.ptr
        }
        %pub = func.call @tls_wr_skip(%w, %c32) : (!llvm.ptr, i64) -> !llvm.ptr
        %first = llvm.load %d2 : !llvm.ptr -> !llvm.ptr
        %nofirst = llvm.icmp "eq" %first, %nullz1 : !llvm.ptr
        %slot = arith.select %nofirst, %d2, %d3 : !llvm.ptr
        llvm.store %pub, %slot : !llvm.ptr, !llvm.ptr
      }
      func.call @tls_wr_close(%w, %mk, %c2) : (!llvm.ptr, i64, i64) -> ()
      %bit0 = arith.select %ishyb, %c2, %c1 : i64
      %bit = arith.select %isp, %c4, %bit0 : i64
      %nm = arith.ori %m, %bit : i64
      scf.yield %nm : i64
    }
    // The key generations to run (op codes 0 P-256, 1 ML-KEM, 2 X25519).
    %ops = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %nops = scf.for %o = %c0 to %c3 step %c1 iter_args(%n = %c0) -> (i64) : i64 {
      %dp = llvm.getelementptr %dst[%o] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %d = llvm.load %dp : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %d, %nullz1 : !llvm.ptr
      %n2 = scf.if %has -> (i64) {
        %op = llvm.getelementptr %ops[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %o, %op : i64, !llvm.ptr
        %n1 = arith.addi %n, %c1 : i64
        scf.yield %n1 : i64
      } else {
        scf.yield %n : i64
      }
      scf.yield %n2 : i64
    }
    %seed = llvm.alloca %c64 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    llvm.call @rng_bytes(%seed, %c64) : (!llvm.ptr, i64) -> ()
    work.parallel_for %c0 to %nops grain %c1 {
    ^bb0(%j: i64):
      %opp = llvm.getelementptr %ops[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %code = llvm.load %opp : !llvm.ptr -> i64
      %dp = llvm.getelementptr %dst[%code] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %d = llvm.load %dp : !llvm.ptr -> !llvm.ptr
      %ci = arith.index_cast %code : i64 to index
      scf.index_switch %ci
      case 0 {
        %kg = func.call @ecdsa_p256_keygen(%kp, %d) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield
      }
      case 1 {
        %z = llvm.getelementptr %seed[32] : (!llvm.ptr) -> !llvm.ptr, i8
        func.call @mlkem768_keypair_derand(%d, %dk, %seed, %z) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        scf.yield
      }
      default {
        %xr = func.call @x25519_base(%d, %kex) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield
      }
      work.parallel_yield
    }
    llvm.call @ct_wipe(%seed, %c64) : (!llvm.ptr, i64) -> ()
    %second = llvm.load %d3 : !llvm.ptr -> !llvm.ptr
    %dup = llvm.icmp "ne" %second, %nullz1 : !llvm.ptr
    scf.if %dup {
      %firstx = llvm.load %d2 : !llvm.ptr -> !llvm.ptr
      %cp = llvm.call @memcpy(%second, %firstx, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    layout.store %mask, %hs, @tls_hs::@shares_sent : i64, !llvm.ptr
    return %c0 : i64
  }

  // Shared secret from the server's share; returns its length.
  func.func @tls_hs_kex_client_finish(%hs: !llvm.ptr, %g: i64, %share: !llvm.ptr, %slen: i64, %shared: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c1120 = arith.constant 1120 : i64
    %gx = arith.constant 29 : i64
    %gp = arith.constant 23 : i64
    %ghyb = arith.constant 4588 : i64
    %a47 = arith.constant 47 : i64
    %eill = func.call @tls_hs_te(%a47) : (i64) -> i64
    %mask = layout.load %hs, @tls_hs::@shares_sent : !llvm.ptr -> i64
    %kex = layout.load %hs, @tls_hs::@kex : !llvm.ptr -> !llvm.ptr
    layout.store %g, %hs, @tls_hs::@group : i64, !llvm.ptr
    %isx = arith.cmpi eq, %g, %gx : i64
    %mx = arith.andi %mask, %c1 : i64
    %sentx = arith.cmpi ne, %mx, %c0 : i64
    %lx = arith.cmpi eq, %slen, %c32 : i64
    %okx0 = arith.andi %isx, %sentx : i1
    %okx = arith.andi %okx0, %lx : i1
    cf.cond_br %okx, ^x25519, ^tryhyb
  ^x25519:
    %r = func.call @x25519(%shared, %kex, %share) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %good = arith.cmpi eq, %r, %c1 : i64
    cf.cond_br %good, ^ret(%c32 : i64), ^ret(%eill : i64)
  ^tryhyb:
    %ish = arith.cmpi eq, %g, %ghyb : i64
    %mh = arith.andi %mask, %c2 : i64
    %senth = arith.cmpi ne, %mh, %c0 : i64
    %lh = arith.cmpi eq, %slen, %c1120 : i64
    %okh0 = arith.andi %ish, %senth : i1
    %okh = arith.andi %okh0, %lh : i1
    cf.cond_br %okh, ^hybrid, ^tryp256
  ^tryp256:
    // secp256r1: the server's point is validated by ecdh_p256 (SEC 1
    // §3.2.2.1; any failure is illegal_parameter) and the shared secret is
    // the x-coordinate (§7.4.2).
    %isp = arith.cmpi eq, %g, %gp : i64
    %mp = arith.andi %mask, %c4 : i64
    %sentp = arith.cmpi ne, %mp, %c0 : i64
    %okp = arith.andi %isp, %sentp : i1
    cf.cond_br %okp, ^p256, ^ret(%eill : i64)
  ^p256:
    %kp = layout.addr %kex, @tls_hs_kex::@p256 : !llvm.ptr
    %pr = func.call @ecdh_p256(%kp, %share, %slen, %shared) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %pok = arith.cmpi eq, %pr, %c0 : i64
    cf.cond_br %pok, ^ret(%c32 : i64), ^ret(%eill : i64)
  ^hybrid:
    // ML-KEM Decaps and the X25519 exchange are independent: one fork.
    %dk = layout.addr %kex, @tls_hs_kex::@mlkem_dk : !llvm.ptr
    %xs = llvm.getelementptr %shared[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %xp = llvm.getelementptr %share[1088] : (!llvm.ptr) -> !llvm.ptr, i8
    %res = llvm.alloca %c2 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    work.parallel_for %c0 to %c2 grain %c1 {
    ^bb0(%j: i64):
      %rp = llvm.getelementptr %res[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %isdec = arith.cmpi eq, %j, %c0 : i64
      %v = scf.if %isdec -> (i64) {
        %dv = func.call @mlkem768_decaps(%shared, %share, %dk) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %dv : i64
      } else {
        %xv = func.call @x25519(%xs, %kex, %xp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %xv : i64
      }
      llvm.store %v, %rp : i64, !llvm.ptr
      work.parallel_yield
    }
    %r1p = llvm.getelementptr %res[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %d = llvm.load %res : !llvm.ptr -> i64
    %r2 = llvm.load %r1p : !llvm.ptr -> i64
    %dok = arith.cmpi eq, %d, %c0 : i64
    %xok = arith.cmpi eq, %r2, %c1 : i64
    %ok = arith.andi %dok, %xok : i1
    cf.cond_br %ok, ^ret(%c64 : i64), ^ret(%eill : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // Server share for group g (X25519, X25519MLKEM768 or secp256r1) written
  // as KeyShareEntry.key_exchange contents into w; shared secret into
  // shared.  Returns its length.  The operations of a group are
  // independent once the secret is drawn and run as one work.parallel_for
  // over their index with grain 1 (header: forks): hybrid ML-KEM Encaps,
  // X25519(shared) and X25519 base; X25519 shared and base; P-256 the
  // public key d G and the ECDH d Q after d is drawn by FIPS 186-5
  // rejection sampling (ecdsa_p256_draw).
  func.func @tls_hs_kex_server(%g: i64, %share: !llvm.ptr, %slen: i64, %w: !llvm.ptr, %shared: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c1088 = arith.constant 1088 : i64
    %c1216 = arith.constant 1216 : i64
    %c65 = arith.constant 65 : i64
    %gx = arith.constant 29 : i64
    %gp = arith.constant 23 : i64
    %a47 = arith.constant 47 : i64
    %eill = func.call @tls_hs_te(%a47) : (i64) -> i64
    %priv = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %res = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %res1 = llvm.getelementptr %res[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %isx = arith.cmpi eq, %g, %gx : i64
    %isp = arith.cmpi eq, %g, %gp : i64
    cf.cond_br %isp, ^p256, ^notp256
  ^p256:
    // secp256r1 (§4.2.8.2): a fresh key pair; the client's point is
    // validated by ecdh_p256 (illegal_parameter when it is not on the
    // curve), the secret is its x-coordinate.
    func.call @ecdsa_p256_draw(%priv) : (!llvm.ptr) -> ()
    %pub3 = func.call @tls_wr_skip(%w, %c65) : (!llvm.ptr, i64) -> !llvm.ptr
    work.parallel_for %c0 to %c2 grain %c1 {
    ^bb0(%j: i64):
      %rp = llvm.getelementptr %res[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %isk = arith.cmpi eq, %j, %c0 : i64
      %v = scf.if %isk -> (i64) {
        %kg = func.call @ecdsa_p256_pubkey(%priv, %pub3) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %kg : i64
      } else {
        %pr = func.call @ecdh_p256(%priv, %share, %slen, %shared) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %pr : i64
      }
      llvm.store %v, %rp : i64, !llvm.ptr
      work.parallel_yield
    }
    %pr2 = llvm.load %res1 : !llvm.ptr -> i64
    %pok = arith.cmpi eq, %pr2, %c0 : i64
    cf.cond_br %pok, ^done(%c32 : i64), ^bad
  ^notp256:
    llvm.call @rng_bytes(%priv, %c32) : (!llvm.ptr, i64) -> ()
    cf.cond_br %isx, ^x25519, ^hybrid
  ^x25519:
    %lx = arith.cmpi eq, %slen, %c32 : i64
    cf.cond_br %lx, ^xgo, ^bad
  ^xgo:
    %pub = func.call @tls_wr_skip(%w, %c32) : (!llvm.ptr, i64) -> !llvm.ptr
    work.parallel_for %c0 to %c2 grain %c1 {
    ^bb0(%j: i64):
      %rp = llvm.getelementptr %res[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %iss = arith.cmpi eq, %j, %c0 : i64
      %v = scf.if %iss -> (i64) {
        %r = func.call @x25519(%shared, %priv, %share) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %r : i64
      } else {
        %b = func.call @x25519_base(%pub, %priv) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %b : i64
      }
      llvm.store %v, %rp : i64, !llvm.ptr
      work.parallel_yield
    }
    %rx = llvm.load %res : !llvm.ptr -> i64
    %ok = arith.cmpi eq, %rx, %c1 : i64
    cf.cond_br %ok, ^done(%c32 : i64), ^bad
  ^hybrid:
    %lh = arith.cmpi eq, %slen, %c1216 : i64
    cf.cond_br %lh, ^hgo, ^bad
  ^hgo:
    %m = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    llvm.call @rng_bytes(%m, %c32) : (!llvm.ptr, i64) -> ()
    %ct = func.call @tls_wr_skip(%w, %c1088) : (!llvm.ptr, i64) -> !llvm.ptr
    %pub2 = func.call @tls_wr_skip(%w, %c32) : (!llvm.ptr, i64) -> !llvm.ptr
    %xs = llvm.getelementptr %shared[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %cx = llvm.getelementptr %share[1184] : (!llvm.ptr) -> !llvm.ptr, i8
    work.parallel_for %c0 to %c3 grain %c1 {
    ^bb0(%j: i64):
      %rp = llvm.getelementptr %res[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %ji = arith.index_cast %j : i64 to index
      %v = scf.index_switch %ji -> i64
      case 0 {
        %e = func.call @mlkem768_encaps_derand(%ct, %shared, %share, %m) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %e : i64
      }
      case 1 {
        %r2 = func.call @x25519(%xs, %priv, %cx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %r2 : i64
      }
      default {
        %b2 = func.call @x25519_base(%pub2, %priv) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %b2 : i64
      }
      llvm.store %v, %rp : i64, !llvm.ptr
      work.parallel_yield
    }
    llvm.call @ct_wipe(%m, %c32) : (!llvm.ptr, i64) -> ()
    %e0 = llvm.load %res : !llvm.ptr -> i64
    %x0 = llvm.load %res1 : !llvm.ptr -> i64
    %eok = arith.cmpi eq, %e0, %c0 : i64
    %xok = arith.cmpi eq, %x0, %c1 : i64
    %ok2 = arith.andi %eok, %xok : i1
    cf.cond_br %ok2, ^done(%c64 : i64), ^bad
  ^done(%n: i64):
    llvm.call @ct_wipe(%priv, %c32) : (!llvm.ptr, i64) -> ()
    return %n : i64
  ^bad:
    llvm.call @ct_wipe(%priv, %c32) : (!llvm.ptr, i64) -> ()
    return %eill : i64
  }

  // The CertificateVerify scheme to sign with for a peer whose
  // signature_algorithms list is the n bytes at list (u16 entries in its
  // preference order): the first entry that a configured credential
  // provides (ed25519 0x0807 for key_type 1, ecdsa_secp256r1_sha256 0x0403
  // for key_type 2, mldsa65 0x0905 for an ML-DSA chain), else 0.  O(n).
  func.func @tls_hs_pick_scheme(%cfg: !llvm.ptr, %list: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %ed = arith.constant 2055 : i64
    %e256 = arith.constant 1027 : i64
    %ml = arith.constant 2309 : i64
    %kt = layout.load %cfg, @tls_config::@key_type : !llvm.ptr -> i64
    %nc = layout.load %cfg, @tls_config::@ncerts : !llvm.ptr -> i64
    %nm = layout.load %cfg, @tls_config::@mldsa_ncerts : !llvm.ptr -> i64
    %is1 = arith.cmpi eq, %kt, %c1 : i64
    %is2 = arith.cmpi eq, %kt, %c2 : i64
    %s0 = arith.select %is2, %e256, %c0 : i64
    %own0 = arith.select %is1, %ed, %s0 : i64
    %hasc = arith.cmpi ne, %nc, %c0 : i64
    %own = arith.select %hasc, %own0, %c0 : i64
    %hasm = arith.cmpi ne, %nm, %c0 : i64
    %cnt = arith.divui %n, %c2 : i64
    %r:2 = scf.while (%i = %c0, %found = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %i, %cnt : i64
      %none = arith.cmpi eq, %found, %c0 : i64
      %go = arith.andi %more, %none : i1
      scf.condition(%go) %i, %found : i64, i64
    } do {
    ^bb0(%i: i64, %found: i64):
      %o = arith.muli %i, %c2 : i64
      %q = llvm.getelementptr %list[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x = func.call @tls_hs_get_be(%q, %c2) : (!llvm.ptr, i64) -> i64
      %isown = arith.cmpi eq, %x, %own : i64
      %nz = arith.cmpi ne, %own, %c0 : i64
      %m1 = arith.andi %isown, %nz : i1
      %isml = arith.cmpi eq, %x, %ml : i64
      %m2 = arith.andi %isml, %hasm : i1
      %hit = arith.ori %m1, %m2 : i1
      %f = arith.select %hit, %x, %c0 : i64
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1, %f : i64, i64
    }
    return %r#1 : i64
  }

  // The peer's Certificate (§4.4.2): an empty certificate_request_context
  // (the only one sent or accepted during the handshake), then the chain.
  // Returns the number of entries (0: an empty list, nothing checked) or
  // an error; once the message parses it is added to the transcript.  A
  // non-empty chain is validated by x509_verify_chain for purpose 1 (a
  // server: host name = SNI) or 2 (a client: no host name) when
  // verification is on, else only the leaf's key is taken (x509_spki).
  // The leaf key must suit a CertificateVerify (unsupported_certificate
  // otherwise); it and a copy of the leaf DER (tls_hs_peer_cert) are kept.
  // When the CertificateVerify that must follow is already whole in the
  // input buffer (the usual case: one flight arrives together) and its
  // key from x509_spki suits it, its signature check is independent of
  // the path validation: both run as one work.parallel_for over two
  // indices with grain 1 (header: forks), the chain's status is returned
  // and the signature's is kept in @tls_hs::@cv_pre for tls_hs_check_cv,
  // so the errors keep the serial order (chain first).
  func.func @tls_hs_peer_chain(%hs: !llvm.ptr, %msg: !llvm.ptr, %total: i64, %purpose: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c65 = arith.constant 65 : i64
    %a43 = arith.constant 43 : i64
    %a47 = arith.constant 47 : i64
    %a50 = arith.constant 50 : i64
    %eunsup = func.call @tls_hs_te(%a43) : (i64) -> i64
    %eill = func.call @tls_hs_te(%a47) : (i64) -> i64
    %edec = func.call @tls_hs_te(%a50) : (i64) -> i64
    %r_rsz = layout.size @tls_rd
    %r = llvm.alloca %r_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ctx_rsz = layout.size @tls_rd
    %ctx = llvm.alloca %ctx_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %list_rsz = layout.size @tls_rd
    %list = llvm.alloca %list_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ent_rsz = layout.size @tls_rd
    %ent = llvm.alloca %ent_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ext_rsz = layout.size @tls_rd
    %ext = llvm.alloca %ext_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %certsz = layout.size @tls_hs_certs
    %certs = llvm.alloca %certsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %leafsz = layout.size @tls_leaf_key
    %leaf = llvm.alloca %leafsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %body = llvm.getelementptr %msg[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %blen = arith.subi %total, %c4 : i64
    func.call @tls_rd_init(%r, %body, %blen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_rd_vec(%r, %c1, %ctx) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @tls_rd_vec(%r, %c3, %list) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %bad = func.call @tls_hs_rd_bad(%r) : (!llvm.ptr) -> i1
    cf.cond_br %bad, ^ret(%edec : i64), ^ctx
  ^ctx:
    %cl = func.call @tls_rd_left(%ctx) : (!llvm.ptr) -> i64
    %nonempty = arith.cmpi ne, %cl, %c0 : i64
    cf.cond_br %nonempty, ^ret(%eill : i64), ^loop(%c0 : i64)
  ^loop(%n: i64):
    %left = func.call @tls_rd_left(%list) : (!llvm.ptr) -> i64
    %end = arith.cmpi eq, %left, %c0 : i64
    cf.cond_br %end, ^after(%n : i64), ^entry
  ^entry:
    func.call @tls_rd_vec(%list, %c3, %ent) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @tls_rd_vec(%list, %c2, %ext) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %le = func.call @tls_rd_err(%list) : (!llvm.ptr) -> i64
    %lbad = arith.cmpi ne, %le, %c0 : i64
    cf.cond_br %lbad, ^ret(%edec : i64), ^store
  ^store:
    // The path validator takes at most 8 certificates; later ones (beyond
    // any usable path) are not passed on.
    %room = arith.cmpi ult, %n, %c8 : i64
    %dl = func.call @tls_rd_left(%ent) : (!llvm.ptr) -> i64
    %dp = func.call @tls_rd_ptr(%ent, %dl) : (!llvm.ptr, i64) -> !llvm.ptr
    scf.if %room {
      %ce = layout.addr %certs, @tls_hs_certs::@certs[%n] : !llvm.ptr
      layout.store %dp, %ce, @tls_cert::@der : !llvm.ptr, !llvm.ptr
      layout.store %dl, %ce, @tls_cert::@len : i64, !llvm.ptr
    }
    %inc = arith.extui %room : i1 to i64
    %n1 = arith.addi %n, %inc : i64
    cf.br ^loop(%n1 : i64)
  ^after(%cnt: i64):
    func.call @tls_hs_th_add(%hs, %msg, %total) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %none = arith.cmpi eq, %cnt, %c0 : i64
    cf.cond_br %none, ^ret(%c0 : i64), ^validate
  ^validate:
    %cfg = func.call @tls_hs_cfg(%hs) : (!llvm.ptr) -> !llvm.ptr
    %verify = layout.load %cfg, @tls_config::@verify : !llvm.ptr -> i64
    %dov = arith.cmpi ne, %verify, %c0 : i64
    cf.cond_br %dov, ^chain, ^spki
  ^chain:
    %now = func.call @now_s(%hs) : (!llvm.ptr) -> i64
    %noclock = arith.cmpi slt, %now, %c0 : i64
    cf.cond_br %noclock, ^ret(%now : i64), ^path
  ^path:
    %anch = layout.load %cfg, @tls_config::@anchors : !llvm.ptr -> !llvm.ptr
    %na = layout.load %cfg, @tls_config::@nanchors : !llvm.ptr -> i64
    %sni_l = layout.load %cfg, @tls_config::@sni_len : !llvm.ptr -> i64
    %host = layout.addr %cfg, @tls_config::@sni : !llvm.ptr
    %isserver = arith.cmpi eq, %purpose, %c1 : i64
    %hostl = arith.select %isserver, %sni_l, %c0 : i64
    %sigr_rsz = layout.size @tls_rd
    %sigr = llvm.alloca %sigr_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cvsch = func.call @cv_next(%hs, %msg, %total, %sigr) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %hascv = arith.cmpi sge, %cvsch, %c0 : i64
    cf.cond_br %hascv, ^prekey, ^serial
  ^prekey:
    %pk = llvm.alloca %leafsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %leafp = layout.addr %certs, @tls_hs_certs::@certs : !llvm.ptr
    %lpp = layout.load %leafp, @tls_cert::@der : !llvm.ptr -> !llvm.ptr
    %llp = layout.load %leafp, @tls_cert::@len : !llvm.ptr -> i64
    %pr = func.call @x509_spki(%lpp, %llp, %pk) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %prok = arith.cmpi eq, %pr, %c0 : i64
    cf.cond_br %prok, ^presuit, ^serial
  ^presuit:
    %pka = layout.load %pk, @tls_leaf_key::@alg : !llvm.ptr -> i64
    %pkp = layout.load %pk, @tls_leaf_key::@key : !llvm.ptr -> !llvm.ptr
    %pkl = layout.load %pk, @tls_leaf_key::@len : !llvm.ptr -> i64
    %suits = func.call @cv_key_ok(%pka, %pkl) : (i64, i64) -> i1
    cf.cond_br %suits, ^fork, ^serial
  ^fork:
    %c160 = arith.constant 160 : i64
    %content = llvm.alloca %c160 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %cvl = func.call @cv_content(%hs, %content, %isserver) : (!llvm.ptr, !llvm.ptr, i1) -> i64
    %sgl = func.call @tls_rd_left(%sigr) : (!llvm.ptr) -> i64
    %sgp = func.call @tls_rd_ptr(%sigr, %sgl) : (!llvm.ptr, i64) -> !llvm.ptr
    %forkr = llvm.alloca %c2 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    work.parallel_for %c0 to %c2 grain %c1 {
    ^bb0(%j: i64):
      %ischain = arith.cmpi eq, %j, %c0 : i64
      %v = scf.if %ischain -> (i64) {
        %vc = func.call @x509_verify_chain(%certs, %cnt, %anch, %na, %host, %hostl, %now, %purpose, %leaf) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        scf.yield %vc : i64
      } else {
        %vs = func.call @tls_cv_verify(%cvsch, %pka, %pkp, %pkl, %content, %cvl, %sgp, %sgl) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        scf.yield %vs : i64
      }
      %rp = llvm.getelementptr %forkr[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %rp : i64, !llvm.ptr
      work.parallel_yield
    }
    %vr2 = llvm.load %forkr : !llvm.ptr -> i64
    %cvp = llvm.getelementptr %forkr[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %cvr = llvm.load %cvp : !llvm.ptr -> i64
    %cvok = arith.cmpi eq, %cvr, %c0 : i64
    %pre = arith.select %cvok, %c1, %cvr : i64
    layout.store %pre, %hs, @tls_hs::@cv_pre : i64, !llvm.ptr
    cf.br ^checked(%vr2 : i64)
  ^serial:
    %vr = func.call @x509_verify_chain(%certs, %cnt, %anch, %na, %host, %hostl, %now, %purpose, %leaf) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    cf.br ^checked(%vr : i64)
  ^spki:
    %leafc0 = layout.addr %certs, @tls_hs_certs::@certs : !llvm.ptr
    %lp0 = layout.load %leafc0, @tls_cert::@der : !llvm.ptr -> !llvm.ptr
    %ll0 = layout.load %leafc0, @tls_cert::@len : !llvm.ptr -> i64
    %sr = func.call @x509_spki(%lp0, %ll0, %leaf) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    cf.br ^checked(%sr : i64)
  ^checked(%cr: i64):
    %cbad = arith.cmpi ne, %cr, %c0 : i64
    cf.cond_br %cbad, ^ret(%cr : i64), ^key
  ^key:
    %alg = layout.load %leaf, @tls_leaf_key::@alg : !llvm.ptr -> i64
    %kp = layout.load %leaf, @tls_leaf_key::@key : !llvm.ptr -> !llvm.ptr
    %kl = layout.load %leaf, @tls_leaf_key::@len : !llvm.ptr -> i64
    %kok = func.call @cv_key_ok(%alg, %kl) : (i64, i64) -> i1
    cf.cond_br %kok, ^keep, ^ret(%eunsup : i64)
  ^keep:
    %kc2p = layout.addr %hs, @tls_hs::@peer_key : !llvm.ptr
    %kc2l = layout.addr %hs, @tls_hs::@peer_key_len : !llvm.ptr
    %kc2 = func.call @tls_hs_keep_copy(%kc2p, %kc2l, %kp, %kl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %kcbad = arith.cmpi ne, %kc2, %c0 : i64
    cf.cond_br %kcbad, ^ret(%kc2 : i64), ^leafcopy
  ^leafcopy:
    layout.store %alg, %hs, @tls_hs::@peer_key_alg : i64, !llvm.ptr
    %leafc = layout.addr %certs, @tls_hs_certs::@certs : !llvm.ptr
    %lp = layout.load %leafc, @tls_cert::@der : !llvm.ptr -> !llvm.ptr
    %ll = layout.load %leafc, @tls_cert::@len : !llvm.ptr -> i64
    %pcp = layout.addr %hs, @tls_hs::@peer_cert : !llvm.ptr
    %pcl = layout.addr %hs, @tls_hs::@peer_cert_len : !llvm.ptr
    %pc = func.call @tls_hs_keep_copy(%pcp, %pcl, %lp, %ll) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %pcbad = arith.cmpi ne, %pc, %c0 : i64
    cf.cond_br %pcbad, ^ret(%pc : i64), ^ret(%cnt : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  // Keys a CertificateVerify can use (x509 key code, key length):
  // Ed25519, P-256/384/521 points, ML-DSA-65 (1952 bytes), rsaEncryption
  // or RSASSA-PSS RSAPublicKey (checked when used).
  func.func private @cv_key_ok(%alg: i64, %kl: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c65 = arith.constant 65 : i64
    %c97 = arith.constant 97 : i64
    %c133 = arith.constant 133 : i64
    %c1952 = arith.constant 1952 : i64
    %ised = arith.cmpi eq, %alg, %c1 : i64
    %isp256 = arith.cmpi eq, %alg, %c2 : i64
    %isrsa = arith.cmpi eq, %alg, %c3 : i64
    %isp384 = arith.cmpi eq, %alg, %c4 : i64
    %isp521 = arith.cmpi eq, %alg, %c5 : i64
    %ispss = arith.cmpi eq, %alg, %c6 : i64
    %isml = arith.cmpi eq, %alg, %c8 : i64
    %l32 = arith.cmpi eq, %kl, %c32 : i64
    %l65 = arith.cmpi eq, %kl, %c65 : i64
    %l97 = arith.cmpi eq, %kl, %c97 : i64
    %l133 = arith.cmpi eq, %kl, %c133 : i64
    %l1952 = arith.cmpi eq, %kl, %c1952 : i64
    %k1 = arith.andi %ised, %l32 : i1
    %k2 = arith.andi %isp256, %l65 : i1
    %k3 = arith.andi %isp384, %l97 : i1
    %k4 = arith.andi %isp521, %l133 : i1
    %k5r = arith.ori %isrsa, %ispss : i1
    %k6 = arith.andi %isml, %l1952 : i1
    %k5 = arith.ori %k5r, %k6 : i1
    %ka = arith.ori %k1, %k2 : i1
    %kb = arith.ori %k3, %k4 : i1
    %kc = arith.ori %ka, %kb : i1
    %ok = arith.ori %kc, %k5 : i1
    return %ok : i1
  }

  // The CertificateVerify right after the Certificate msg[0, total) when
  // it is already whole in the input buffer (msg is the buffer's first
  // message, tls_hs_input): its signature scheme, with sig set to a reader
  // over the signature; -1 when it is not there yet or does not parse (it
  // is then checked when it is processed, tls_hs_check_cv).
  func.func private @cv_next(%hs: !llvm.ptr, %msg: !llvm.ptr, %total: i64, %sig: !llvm.ptr) -> i64 {
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %cm1 = arith.constant -1 : i64
    %b = layout.load %hs, @tls_hs::@inbuf : !llvm.ptr -> !llvm.ptr
    %have = layout.load %hs, @tls_hs::@in_len : !llvm.ptr -> i64
    %first = llvm.icmp "eq" %b, %msg : !llvm.ptr
    %hend = arith.addi %total, %c4 : i64
    %hdr = arith.cmpi uge, %have, %hend : i64
    %go = arith.andi %first, %hdr : i1
    cf.cond_br %go, ^head, ^ret(%cm1 : i64)
  ^head:
    %next = llvm.getelementptr %msg[%total] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t8 = llvm.load %next : !llvm.ptr -> i8
    %t = arith.extui %t8 : i8 to i64
    %iscv = arith.cmpi eq, %t, %c15 : i64
    %lp = llvm.getelementptr %next[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %ml = func.call @tls_hs_get_be(%lp, %c3) : (!llvm.ptr, i64) -> i64
    %end = arith.addi %hend, %ml : i64
    %whole = arith.cmpi ule, %end, %have : i64
    %there = arith.andi %iscv, %whole : i1
    cf.cond_br %there, ^parse, ^ret(%cm1 : i64)
  ^parse:
    %r_rsz = layout.size @tls_rd
    %r = llvm.alloca %r_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %body = llvm.getelementptr %next[4] : (!llvm.ptr) -> !llvm.ptr, i8
    func.call @tls_rd_init(%r, %body, %ml) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %alg = func.call @tls_rd_be(%r, %c2) : (!llvm.ptr, i64) -> i64
    func.call @tls_rd_vec(%r, %c2, %sig) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %bad = func.call @tls_hs_rd_bad(%r) : (!llvm.ptr) -> i1
    %res = arith.select %bad, %cm1, %alg : i64
    cf.br ^ret(%res : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // Signature over the CertificateVerify content with the peer's leaf key
  // (verification is on public data; §4.4.3, §4.2.3).  keyalg uses the
  // crypto/x509.mlir codes.  Scheme / key pairs:
  //   0x0807 ed25519 / 1; 0x0403, 0x0503, 0x0603 ecdsa_secp256r1_sha256,
  //   secp384r1_sha384, secp521r1_sha512 / 2, 4, 5 (the curve is part of the
  //   scheme); 0x0804-0x0806 rsa_pss_rsae_sha256/384/512 / 3;
  //   0x0809-0x080B rsa_pss_pss_sha256/384/512 / 6 (PSS salt = hash
  //   length); 0x0905 mldsa65 / 8 (ML-DSA.Verify of the content itself with
  //   the empty context, draft-ietf-tls-mldsa).  Any other pairing
  //   (including rsa_pkcs1_*, which TLS 1.3 forbids here) is
  //   illegal_parameter; a failed signature decrypt_error; an RSA key the
  //   RSA module refuses unsupported_certificate.
  func.func @tls_cv_verify(%alg: i64, %keyalg: i64, %key: !llvm.ptr, %keylen: i64, %content: !llvm.ptr, %clen: i64, %sig: !llvm.ptr, %slen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %ed = arith.constant 2055 : i64
    %e256 = arith.constant 1027 : i64
    %e384 = arith.constant 1283 : i64
    %e521 = arith.constant 1539 : i64
    %rsae0 = arith.constant 2052 : i64
    %rsae2 = arith.constant 2054 : i64
    %pss0 = arith.constant 2057 : i64
    %pss2 = arith.constant 2059 : i64
    %a43 = arith.constant 43 : i64
    %a47 = arith.constant 47 : i64
    %a51 = arith.constant 51 : i64
    %eunsup = func.call @tls_hs_te(%a43) : (i64) -> i64
    %eill = func.call @tls_hs_te(%a47) : (i64) -> i64
    %edecr = func.call @tls_hs_te(%a51) : (i64) -> i64
    %h = llvm.alloca %c64 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %ised = arith.cmpi eq, %alg, %ed : i64
    %ked = arith.cmpi eq, %keyalg, %c1 : i64
    %use_ed = arith.andi %ised, %ked : i1
    cf.cond_br %use_ed, ^ed, ^pq
  ^pq:
    %mlsch = arith.constant 2309 : i64
    %c8m = arith.constant 8 : i64
    %isms = arith.cmpi eq, %alg, %mlsch : i64
    %kml = arith.cmpi eq, %keyalg, %c8m : i64
    %use_ml = arith.andi %isms, %kml : i1
    cf.cond_br %use_ml, ^mlv, ^ecdsa
  ^mlv:
    %noctx = llvm.mlir.zero : !llvm.ptr
    %vm = func.call @mldsa65_verify(%key, %content, %clen, %noctx, %c0, %sig, %slen) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^verdict(%vm : i64)
  ^ed:
    %l64 = arith.cmpi eq, %slen, %c64 : i64
    cf.cond_br %l64, ^edv, ^ret(%edecr : i64)
  ^edv:
    %v = func.call @ed25519_verify(%sig, %content, %clen, %key) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    cf.br ^verdict(%v : i64)
  ^ecdsa:
    // (scheme, key) -> curve 1..3, or 0.
    %s1 = arith.cmpi eq, %alg, %e256 : i64
    %s2 = arith.cmpi eq, %alg, %e384 : i64
    %s3 = arith.cmpi eq, %alg, %e521 : i64
    %k2 = arith.cmpi eq, %keyalg, %c2 : i64
    %k4 = arith.cmpi eq, %keyalg, %c4 : i64
    %k5 = arith.cmpi eq, %keyalg, %c5 : i64
    %m1 = arith.andi %s1, %k2 : i1
    %m2 = arith.andi %s2, %k4 : i1
    %m3 = arith.andi %s3, %k5 : i1
    %cv0 = arith.select %m3, %c3, %c0 : i64
    %cv1 = arith.select %m2, %c2, %cv0 : i64
    %curve = arith.select %m1, %c1, %cv1 : i64
    %isec = arith.cmpi ne, %curve, %c0 : i64
    cf.cond_br %isec, ^echash, ^rsa
  ^echash:
    // Each ECDSA scheme pairs curve i with hash id i (SHA-256/384/512).
    %hl = func.call @cv_hash(%curve, %content, %clen, %h) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %v2 = func.call @ecdsa_verify_der(%curve, %h, %hl, %sig, %slen, %key, %keylen) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^verdict(%v2 : i64)
  ^rsa:
    %ra = arith.cmpi uge, %alg, %rsae0 : i64
    %rb = arith.cmpi ule, %alg, %rsae2 : i64
    %pa = arith.cmpi uge, %alg, %pss0 : i64
    %pb = arith.cmpi ule, %alg, %pss2 : i64
    %isrsae = arith.andi %ra, %rb : i1
    %ispss = arith.andi %pa, %pb : i1
    %k3 = arith.cmpi eq, %keyalg, %c3 : i64
    %k6 = arith.cmpi eq, %keyalg, %c6 : i64
    %u1 = arith.andi %isrsae, %k3 : i1
    %u2 = arith.andi %ispss, %k6 : i1
    %use = arith.ori %u1, %u2 : i1
    cf.cond_br %use, ^pss, ^ret(%eill : i64)
  ^pss:
    %first = arith.select %isrsae, %rsae0, %pss0 : i64
    %d = arith.subi %alg, %first : i64
    %hid = arith.addi %d, %c1 : i64
    %hl2 = func.call @cv_hash(%hid, %content, %clen, %h) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %v3 = func.call @rsa_pss_verify(%key, %keylen, %hid, %h, %hl2, %sig, %slen, %hl2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %keybad = arith.cmpi slt, %v3, %c0 : i64
    cf.cond_br %keybad, ^ret(%eunsup : i64), ^verdict(%v3 : i64)
  ^verdict(%ok: i64):
    %good = arith.cmpi eq, %ok, %c1 : i64
    cf.cond_br %good, ^ret(%c0 : i64), ^ret(%edecr : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  // SHA-256 / SHA-384 / SHA-512 (id 1 / 2 / 3) of p[0..n) into out;
  // returns the digest length.
  func.func private @cv_hash(%id: i64, %p: !llvm.ptr, %n: i64, %out: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %is1 = arith.cmpi eq, %id, %c1 : i64
    %is2 = arith.cmpi eq, %id, %c2 : i64
    scf.if %is1 {
      func.call @sha256_digest(%out, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    } else {
      scf.if %is2 {
        func.call @sha384_digest(%out, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      } else {
        func.call @sha512_digest(%out, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      }
    }
    %l0 = arith.select %is2, %c48, %c64 : i64
    %l = arith.select %is1, %c32, %l0 : i64
    return %l : i64
  }

  // The peer's CertificateVerify (§4.4.3), signed by the server (server =
  // true) or the client, checked with the kept leaf key over the
  // transcript so far, or already checked with the chain (@cv_pre,
  // tls_hs_peer_chain); added to the transcript when it verifies.
  func.func @tls_hs_check_cv(%hs: !llvm.ptr, %msg: !llvm.ptr, %total: i64, %server: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c160 = arith.constant 160 : i64
    %a50 = arith.constant 50 : i64
    %pre = layout.load %hs, @tls_hs::@cv_pre : !llvm.ptr -> i64
    %had = arith.cmpi ne, %pre, %c0 : i64
    cf.cond_br %had, ^pre, ^parse
  ^pre:
    layout.store %c0, %hs, @tls_hs::@cv_pre : i64, !llvm.ptr
    %pok = arith.cmpi eq, %pre, %c1 : i64
    cf.cond_br %pok, ^ok, ^ret(%pre : i64)
  ^parse:
    %edec = func.call @tls_hs_te(%a50) : (i64) -> i64
    %r_rsz = layout.size @tls_rd
    %r = llvm.alloca %r_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sigr_rsz = layout.size @tls_rd
    %sigr = llvm.alloca %sigr_rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %content = llvm.alloca %c160 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %body = llvm.getelementptr %msg[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %blen = arith.subi %total, %c4 : i64
    func.call @tls_rd_init(%r, %body, %blen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %alg = func.call @tls_rd_be(%r, %c2) : (!llvm.ptr, i64) -> i64
    func.call @tls_rd_vec(%r, %c2, %sigr) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %bad = func.call @tls_hs_rd_bad(%r) : (!llvm.ptr) -> i1
    cf.cond_br %bad, ^ret(%edec : i64), ^verify
  ^verify:
    %sl = func.call @tls_rd_left(%sigr) : (!llvm.ptr) -> i64
    %sp = func.call @tls_rd_ptr(%sigr, %sl) : (!llvm.ptr, i64) -> !llvm.ptr
    %cl = func.call @cv_content(%hs, %content, %server) : (!llvm.ptr, !llvm.ptr, i1) -> i64
    %ka = layout.load %hs, @tls_hs::@peer_key_alg : !llvm.ptr -> i64
    %key = layout.load %hs, @tls_hs::@peer_key : !llvm.ptr -> !llvm.ptr
    %kl = layout.load %hs, @tls_hs::@peer_key_len : !llvm.ptr -> i64
    %v = func.call @tls_cv_verify(%alg, %ka, %key, %kl, %content, %cl, %sp, %sl) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %vbad = arith.cmpi ne, %v, %c0 : i64
    cf.cond_br %vbad, ^ret(%v : i64), ^ok
  ^ok:
    func.call @tls_hs_th_add(%hs, %msg, %total) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  // Certificate (§4.4.2) with an empty certificate_request_context and the
  // chain of the credential for scheme (tls_hs_pick_scheme; 0: no
  // entries), written to w.
  func.func @tls_hs_write_cert(%w: !llvm.ptr, %cfg: !llvm.ptr, %scheme: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c11 = arith.constant 11 : i64
    %ml = arith.constant 2309 : i64
    %ispq = arith.cmpi eq, %scheme, %ml : i64
    %none = arith.cmpi eq, %scheme, %c0 : i64
    %nc = layout.load %cfg, @tls_config::@ncerts : !llvm.ptr -> i64
    %nm = layout.load %cfg, @tls_config::@mldsa_ncerts : !llvm.ptr -> i64
    %n0 = arith.select %ispq, %nm, %nc : i64
    %n = arith.select %none, %c0, %n0 : i64
    %classic = layout.addr %cfg, @tls_config::@chain : !llvm.ptr
    %pq = layout.addr %cfg, @tls_config::@mldsa_chain : !llvm.ptr
    %chain = llvm.select %ispq, %pq, %classic : i1, !llvm.ptr
    func.call @tls_wr_be(%w, %c11, %c1) : (!llvm.ptr, i64, i64) -> ()
    %m1 = func.call @tls_wr_open(%w, %c3) : (!llvm.ptr, i64) -> i64
    func.call @tls_wr_be(%w, %c0, %c1) : (!llvm.ptr, i64, i64) -> ()
    %lst = func.call @tls_wr_open(%w, %c3) : (!llvm.ptr, i64) -> i64
    %esz = layout.size @tls_cert
    scf.for %i = %c0 to %n step %c1 : i64 {
      %o = arith.muli %i, %esz : i64
      %ce = llvm.getelementptr %chain[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %p = layout.load %ce, @tls_cert::@der : !llvm.ptr -> !llvm.ptr
      %l = layout.load %ce, @tls_cert::@len : !llvm.ptr -> i64
      func.call @tls_wr_be(%w, %l, %c3) : (!llvm.ptr, i64, i64) -> ()
      func.call @tls_wr_bytes(%w, %p, %l) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @tls_wr_be(%w, %c0, %c2) : (!llvm.ptr, i64, i64) -> ()
    }
    func.call @tls_wr_close(%w, %lst, %c3) : (!llvm.ptr, i64, i64) -> ()
    func.call @tls_wr_close(%w, %m1, %c3) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Bytes the Certificate and CertificateVerify of any configured
  // credential may take beyond a 1 KiB allowance for headers and classical
  // signatures: the chain lengths of both credentials plus an ML-DSA-65
  // signature (3309 bytes) when one is configured.
  func.func @tls_hs_auth_bytes(%cfg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3309 = arith.constant 3309 : i64
    %ncert = layout.load %cfg, @tls_config::@ncerts : !llvm.ptr -> i64
    %n = scf.for %i = %c0 to %ncert step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %ce = layout.addr %cfg, @tls_config::@chain[%i] : !llvm.ptr
      %l = layout.load %ce, @tls_cert::@len : !llvm.ptr -> i64
      %a = arith.addi %acc, %l : i64
      scf.yield %a : i64
    }
    %nm = layout.load %cfg, @tls_config::@mldsa_ncerts : !llvm.ptr -> i64
    %m = scf.for %i = %c0 to %nm step %c1 iter_args(%acc = %n) -> (i64) : i64 {
      %ce = layout.addr %cfg, @tls_config::@mldsa_chain[%i] : !llvm.ptr
      %l = layout.load %ce, @tls_cert::@len : !llvm.ptr -> i64
      %a = arith.addi %acc, %l : i64
      scf.yield %a : i64
    }
    %hasm = arith.cmpi ne, %nm, %c0 : i64
    %sig = arith.select %hasm, %c3309, %c0 : i64
    %t = arith.addi %m, %sig : i64
    return %t : i64
  }

  // CertificateVerify (§4.4.3) with the credential for scheme
  // (tls_hs_pick_scheme) over the transcript so far, signed as the server
  // (server = true) or the client, written to w: ed25519 signs the
  // content, ecdsa_secp256r1_sha256 its SHA-256 (RFC 6979 nonce) as a DER
  // ECDSA-Sig-Value, mldsa65 the content with ML-DSA.Sign (hedged: 32
  // fresh rng bytes, empty context; 3309 bytes).  Returns 0 or
  // internal_error.
  func.func @tls_hs_write_cv(%hs: !llvm.ptr, %w: !llvm.ptr, %scheme: i64, %server: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c15 = arith.constant 15 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c72 = arith.constant 72 : i64
    %c160 = arith.constant 160 : i64
    %ed = arith.constant 2055 : i64
    %a80 = arith.constant 80 : i64
    %eint = func.call @tls_hs_te(%a80) : (i64) -> i64
    %content = llvm.alloca %c160 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %h = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %rs = llvm.alloca %c64 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %der = llvm.alloca %c72 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %clen = func.call @cv_content(%hs, %content, %server) : (!llvm.ptr, !llvm.ptr, i1) -> i64
    %cfg = func.call @tls_hs_cfg(%hs) : (!llvm.ptr) -> !llvm.ptr
    %key = layout.addr %cfg, @tls_config::@key : !llvm.ptr
    func.call @tls_wr_be(%w, %c15, %c1) : (!llvm.ptr, i64, i64) -> ()
    %m = func.call @tls_wr_open(%w, %c3) : (!llvm.ptr, i64) -> i64
    func.call @tls_wr_be(%w, %scheme, %c2) : (!llvm.ptr, i64, i64) -> ()
    %ised = arith.cmpi eq, %scheme, %ed : i64
    %ml = arith.constant 2309 : i64
    %isml = arith.cmpi eq, %scheme, %ml : i64
    %r = scf.if %ised -> (i64) {
      func.call @tls_wr_be(%w, %c64, %c2) : (!llvm.ptr, i64, i64) -> ()
      %sig = func.call @tls_wr_skip(%w, %c64) : (!llvm.ptr, i64) -> !llvm.ptr
      %pk = layout.addr %cfg, @tls_config::@key_pub : !llvm.ptr
      func.call @ed25519_sign(%sig, %content, %clen, %key, %pk) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
     %rr = scf.if %isml -> (i64) {
      %c3309 = arith.constant 3309 : i64
      func.call @tls_wr_be(%w, %c3309, %c2) : (!llvm.ptr, i64, i64) -> ()
      %sig = func.call @tls_wr_skip(%w, %c3309) : (!llvm.ptr, i64) -> !llvm.ptr
      %rnd = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
      llvm.call @rng_bytes(%rnd, %c32) : (!llvm.ptr, i64) -> ()
      %mk = layout.addr %cfg, @tls_config::@mldsa_key : !llvm.ptr
      %noctx = llvm.mlir.zero : !llvm.ptr
      %e = func.call @mldsa65_sign(%sig, %mk, %content, %clen, %noctx, %c0, %rnd) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      llvm.call @ct_wipe(%rnd, %c32) : (!llvm.ptr, i64) -> ()
      %ebad = arith.cmpi ne, %e, %c0 : i64
      %v = arith.select %ebad, %eint, %c0 : i64
      scf.yield %v : i64
     } else {
      func.call @sha256_digest(%h, %content, %clen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %e = func.call @ecdsa_p256_sign(%key, %h, %c32, %rs) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %n = func.call @ecdsa_sig_der(%rs, %der, %c72) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      func.call @tls_wr_be(%w, %n, %c2) : (!llvm.ptr, i64, i64) -> ()
      func.call @tls_wr_bytes(%w, %der, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %ebad = arith.cmpi ne, %e, %c0 : i64
      %v = arith.select %ebad, %eint, %c0 : i64
      scf.yield %v : i64
     }
     scf.yield %rr : i64
    }
    func.call @tls_wr_close(%w, %m, %c3) : (!llvm.ptr, i64, i64) -> ()
    return %r : i64
  }

  // KeyUpdate (§4.6.3): sends one and moves the write secret forward.
  func.func private @send_key_update(%hs: !llvm.ptr, %req: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %a80 = arith.constant 80 : i64
    %eint = func.call @tls_hs_te(%a80) : (i64) -> i64
    %m = llvm.alloca %c8 x i8 : (i64) -> !llvm.ptr
    // 18 00 00 01 req
    %w = arith.constant 16777240 : i32
    llvm.store %w, %m {alignment = 1 : i64} : i32, !llvm.ptr
    %p4 = llvm.getelementptr %m[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %r8 = arith.trunci %req : i64 to i8
    llvm.store %r8, %p4 : i8, !llvm.ptr
    %er = func.call @tls_hs_cb_emit(%hs, %c3, %m, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %erbad = arith.cmpi ne, %er, %c0 : i64
    cf.cond_br %erbad, ^ret(%er : i64), ^update
  ^update:
    %srv = layout.load %hs, @tls_hs::@is_server : !llvm.ptr -> i64
    %issrv = arith.cmpi ne, %srv, %c0 : i64
    %cap = layout.addr %hs, @tls_hs::@c_ap : !llvm.ptr
    %sap = layout.addr %hs, @tls_hs::@s_ap : !llvm.ptr
    %own = llvm.select %issrv, %sap, %cap : i1, !llvm.ptr
    %hl = func.call @tls_hs_hl(%hs) : (!llvm.ptr) -> i64
    %u = func.call @tls13_update_secret(%hl, %own) : (i64, !llvm.ptr) -> i64
    %ubad = arith.cmpi ne, %u, %c0 : i64
    cf.cond_br %ubad, ^ret(%eint : i64), ^install
  ^install:
    %s = func.call @tls_hs_cb_secret(%hs, %c3, %c1, %own) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    cf.br ^ret(%s : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  func.func private @key_update(%hs: !llvm.ptr, %msg: !llvm.ptr, %total: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %a10 = arith.constant 10 : i64
    %a47 = arith.constant 47 : i64
    %a50 = arith.constant 50 : i64
    %a80 = arith.constant 80 : i64
    %eunexp = func.call @tls_hs_te(%a10) : (i64) -> i64
    %eill = func.call @tls_hs_te(%a47) : (i64) -> i64
    %edec = func.call @tls_hs_te(%a50) : (i64) -> i64
    %eint = func.call @tls_hs_te(%a80) : (i64) -> i64
    %isq = func.call @tls_hs_quic(%hs) : (!llvm.ptr) -> i1
    cf.cond_br %isq, ^ret(%eunexp : i64), ^len
  ^len:
    %lok = arith.cmpi eq, %total, %c5 : i64
    cf.cond_br %lok, ^val, ^ret(%edec : i64)
  ^val:
    %lb3 = llvm.getelementptr %msg[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lb3b = llvm.load %lb3 : !llvm.ptr -> i8
    %req = arith.extui %lb3b : i8 to i64
    %vbad = arith.cmpi ugt, %req, %c1 : i64
    cf.cond_br %vbad, ^ret(%eill : i64), ^peer
  ^peer:
    %srv = layout.load %hs, @tls_hs::@is_server : !llvm.ptr -> i64
    %issrv = arith.cmpi ne, %srv, %c0 : i64
    %cap = layout.addr %hs, @tls_hs::@c_ap : !llvm.ptr
    %sap = layout.addr %hs, @tls_hs::@s_ap : !llvm.ptr
    %peer = llvm.select %issrv, %cap, %sap : i1, !llvm.ptr
    %hl = func.call @tls_hs_hl(%hs) : (!llvm.ptr) -> i64
    %u = func.call @tls13_update_secret(%hl, %peer) : (i64, !llvm.ptr) -> i64
    %ubad = arith.cmpi ne, %u, %c0 : i64
    cf.cond_br %ubad, ^ret(%eint : i64), ^install
  ^install:
    %s = func.call @tls_hs_cb_secret(%hs, %c3, %c0, %peer) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %sbad = arith.cmpi ne, %s, %c0 : i64
    %reply = arith.cmpi eq, %req, %c1 : i64
    cf.cond_br %sbad, ^ret(%s : i64), ^answer
  ^answer:
    cf.cond_br %reply, ^send, ^ret(%c0 : i64)
  ^send:
    %k = func.call @send_key_update(%hs, %c0) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%k : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  //===-- dispatch and API ----------------------------------------------===//

  // Routes one complete message by state, checking the level it came at.
  func.func private @process(%hs: !llvm.ptr, %level: i64, %msg: !llvm.ptr, %total: i64) -> i64 {
    %true = arith.constant true
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c15 = arith.constant 15 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %a10 = arith.constant 10 : i64
    %eunexp = func.call @tls_hs_te(%a10) : (i64) -> i64
    %lb8 = llvm.getelementptr %msg[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lb8b = llvm.load %lb8 : !llvm.ptr -> i8
    %type = arith.extui %lb8b : i8 to i64
    %state = layout.load %hs, @tls_hs::@state : !llvm.ptr -> i64
    %srv = layout.load %hs, @tls_hs::@is_server : !llvm.ptr -> i64
    %issrv = arith.cmpi ne, %srv, %c0 : i64
    %lv0 = arith.cmpi eq, %level, %c0 : i64
    %lv2 = arith.cmpi eq, %level, %c2 : i64
    %lv3 = arith.cmpi eq, %level, %c3 : i64
    %st1 = arith.cmpi eq, %state, %c1 : i64
    %st2 = arith.cmpi eq, %state, %c2 : i64
    %st3 = arith.cmpi eq, %state, %c3 : i64
    %st4 = arith.cmpi eq, %state, %c4 : i64
    %st5 = arith.cmpi eq, %state, %c5 : i64
    %st6 = arith.cmpi eq, %state, %c6 : i64
    %st7 = arith.cmpi eq, %state, %c7 : i64
    %st10 = arith.cmpi eq, %state, %c10 : i64
    %st11 = arith.cmpi eq, %state, %c11 : i64
    %st12 = arith.cmpi eq, %state, %c12 : i64
    %ty1 = arith.cmpi eq, %type, %c1 : i64
    %ty2 = arith.cmpi eq, %type, %c2 : i64
    %ty4 = arith.cmpi eq, %type, %c4 : i64
    %ty8 = arith.cmpi eq, %type, %c8 : i64
    %ty11 = arith.cmpi eq, %type, %c11 : i64
    %ty13 = arith.cmpi eq, %type, %c13 : i64
    %ty15 = arith.cmpi eq, %type, %c15 : i64
    %ty20 = arith.cmpi eq, %type, %c20 : i64
    %ty24 = arith.cmpi eq, %type, %c24 : i64
    %ch0 = arith.ori %st10, %st11 : i1
    %ch1 = arith.andi %ch0, %ty1 : i1
    %ch = arith.andi %ch1, %lv0 : i1
    cf.cond_br %ch, ^ch, ^n1
  ^ch:
    %r1 = func.call @tls_hs_server_ch(%hs, %msg, %total) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r1 : i64)
  ^n1:
    %sh0 = arith.andi %st1, %ty2 : i1
    %sh = arith.andi %sh0, %lv0 : i1
    cf.cond_br %sh, ^sh, ^n2
  ^sh:
    %r2 = func.call @tls_hs_client_sh(%hs, %msg, %total) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r2 : i64)
  ^n2:
    cf.cond_br %lv2, ^hslevel, ^n9
  ^hslevel:
    %ee = arith.andi %st2, %ty8 : i1
    cf.cond_br %ee, ^ee, ^n3
  ^ee:
    %r3 = func.call @tls_hs_client_ee(%hs, %msg, %total) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r3 : i64)
  ^n3:
    %cr = arith.andi %st3, %ty13 : i1
    cf.cond_br %cr, ^cr, ^n4
  ^cr:
    %r4 = func.call @tls_hs_client_cr(%hs, %msg, %total) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r4 : i64)
  ^n4:
    %ct0 = arith.ori %st3, %st4 : i1
    %ct = arith.andi %ct0, %ty11 : i1
    cf.cond_br %ct, ^cert, ^n5
  ^cert:
    %r5 = func.call @tls_hs_client_cert(%hs, %msg, %total) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r5 : i64)
  ^n5:
    %cv = arith.andi %st5, %ty15 : i1
    cf.cond_br %cv, ^cv, ^n6
  ^cv:
    %r6 = func.call @tls_hs_client_cv(%hs, %msg, %total) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r6 : i64)
  ^n6:
    %cf = arith.andi %st6, %ty20 : i1
    cf.cond_br %cf, ^cfin, ^n7
  ^cfin:
    %r7 = func.call @tls_hs_client_fin(%hs, %msg, %total) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r7 : i64)
  ^n7:
    %sf = arith.andi %st12, %ty20 : i1
    cf.cond_br %sf, ^sfin, ^n8
  ^sfin:
    %r8 = func.call @tls_hs_server_fin(%hs, %msg, %total) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r8 : i64)
  ^n8:
    %st13 = arith.cmpi eq, %state, %c13 : i64
    %scc = arith.andi %st13, %ty11 : i1
    cf.cond_br %scc, ^sccert, ^n8b
  ^sccert:
    %r11 = func.call @tls_hs_server_ccert(%hs, %msg, %total) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r11 : i64)
  ^n8b:
    %c14 = arith.constant 14 : i64
    %st14 = arith.cmpi eq, %state, %c14 : i64
    %scv = arith.andi %st14, %ty15 : i1
    cf.cond_br %scv, ^sccv, ^ret(%eunexp : i64)
  ^sccv:
    %r12 = func.call @tls_hs_server_ccv(%hs, %msg, %total) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r12 : i64)
  ^n9:
    %post = arith.andi %st7, %lv3 : i1
    cf.cond_br %post, ^post, ^ret(%eunexp : i64)
  ^post:
    %isclient = arith.xori %issrv, %true : i1
    %nst = arith.andi %isclient, %ty4 : i1
    cf.cond_br %nst, ^nst, ^n10
  ^nst:
    %r9 = func.call @tls_hs_client_nst(%hs, %msg, %total) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r9 : i64)
  ^n10:
    cf.cond_br %ty24, ^ku, ^ret(%eunexp : i64)
  ^ku:
    %r10 = func.call @key_update(%hs, %msg, %total) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r10 : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  func.func @tls_hs_new(%cfg: !llvm.ptr, %ctx: !llvm.ptr, %secret_fn: !llvm.ptr, %emit_fn: !llvm.ptr) -> !llvm.ptr {
    %size = layout.size @tls_hs
    %hs = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %nullz19 = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %hs, %nullz19 : !llvm.ptr
    cf.cond_br %n, ^ret, ^init
  ^init:
    layout.store %cfg, %hs, @tls_hs::@cfg : !llvm.ptr, !llvm.ptr
    %srv = layout.load %cfg, @tls_config::@is_server : !llvm.ptr -> i64
    layout.store %srv, %hs, @tls_hs::@is_server : i64, !llvm.ptr
    layout.store %ctx, %hs, @tls_hs::@ctx : !llvm.ptr, !llvm.ptr
    layout.store %secret_fn, %hs, @tls_hs::@secret_fn : !llvm.ptr, !llvm.ptr
    layout.store %emit_fn, %hs, @tls_hs::@emit_fn : !llvm.ptr, !llvm.ptr
    %th = layout.addr %hs, @tls_hs::@transcript : !llvm.ptr
    func.call @tls_th_init(%th) : (!llvm.ptr) -> ()
    cf.br ^ret
  ^ret:
    return %hs : !llvm.ptr
  }

  func.func @tls_hs_free(%hs: !llvm.ptr) {
    %size = layout.size @tls_hs
    func.call @tls_hs_drop_kex(%hs) : (!llvm.ptr) -> ()
    %ck = layout.load %hs, @tls_hs::@cookie : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%ck) : (!llvm.ptr) -> ()
    %tp = layout.load %hs, @tls_hs::@peer_tp : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%tp) : (!llvm.ptr) -> ()
    %ib = layout.load %hs, @tls_hs::@inbuf : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%ib) : (!llvm.ptr) -> ()
    %pk = layout.load %hs, @tls_hs::@peer_key : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%pk) : (!llvm.ptr) -> ()
    %pc = layout.load %hs, @tls_hs::@peer_cert : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%pc) : (!llvm.ptr) -> ()
    llvm.call @ct_wipe(%hs, %size) : (!llvm.ptr, i64) -> ()
    llvm.call @free(%hs) : (!llvm.ptr) -> ()
    return
  }

  func.func @tls_hs_start(%hs: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c10 = arith.constant 10 : i64
    %a10 = arith.constant 10 : i64
    %eunexp = func.call @tls_hs_te(%a10) : (i64) -> i64
    %state = layout.load %hs, @tls_hs::@state : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %state, %c0 : i64
    cf.cond_br %fresh, ^go, ^ret(%eunexp : i64)
  ^go:
    %srv = layout.load %hs, @tls_hs::@is_server : !llvm.ptr -> i64
    %issrv = arith.cmpi ne, %srv, %c0 : i64
    cf.cond_br %issrv, ^server, ^client
  ^server:
    layout.store %c10, %hs, @tls_hs::@state : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^client:
    %r = func.call @tls_hs_client_hello(%hs) : (!llvm.ptr) -> i64
    %bad = arith.cmpi slt, %r, %c0 : i64
    cf.cond_br %bad, ^failed(%r : i64), ^ret(%r : i64)
  ^failed(%e: i64):
    %f = func.call @fail(%hs, %e) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%f : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  func.func @tls_hs_input(%hs: !llvm.ptr, %level: i64, %data: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c99 = arith.constant 99 : i64
    %c4096 = arith.constant 4096 : i64
    %max = arith.constant 131072 : i64
    %enomem = arith.constant -12 : i64
    %a10 = arith.constant 10 : i64
    %a50 = arith.constant 50 : i64
    %eunexp = func.call @tls_hs_te(%a10) : (i64) -> i64
    %edec = func.call @tls_hs_te(%a50) : (i64) -> i64
    %state = layout.load %hs, @tls_hs::@state : !llvm.ptr -> i64
    %dead = arith.cmpi eq, %state, %c99 : i64
    cf.cond_br %dead, ^dead, ^level
  ^dead:
    %e = layout.load %hs, @tls_hs::@error : !llvm.ptr -> i64
    return %e : i64
  ^level:
    %inlen = layout.load %hs, @tls_hs::@in_len : !llvm.ptr -> i64
    %inlev = layout.load %hs, @tls_hs::@in_level : !llvm.ptr -> i64
    %pending = arith.cmpi ne, %inlen, %c0 : i64
    %other = arith.cmpi ne, %inlev, %level : i64
    %mix = arith.andi %pending, %other : i1
    cf.cond_br %mix, ^fail(%eunexp : i64), ^room
  ^room:
    layout.store %level, %hs, @tls_hs::@in_level : i64, !llvm.ptr
    %need = arith.addi %inlen, %len : i64
    %toobig = arith.cmpi ugt, %need, %max : i64
    cf.cond_br %toobig, ^fail(%edec : i64), ^cap
  ^cap:
    %cap = layout.load %hs, @tls_hs::@in_cap : !llvm.ptr -> i64
    %fits = arith.cmpi ule, %need, %cap : i64
    cf.cond_br %fits, ^append, ^grow
  ^grow:
    %d = arith.muli %cap, %c2 : i64
    %d1 = arith.maxui %d, %c4096 : i64
    %ncap = arith.maxui %d1, %need : i64
    %nb = llvm.call @alloc(%ncap) : (i64) -> !llvm.ptr
    %nullz20 = llvm.mlir.zero : !llvm.ptr
    %nbn = llvm.icmp "eq" %nb, %nullz20 : !llvm.ptr
    cf.cond_br %nbn, ^fail(%enomem : i64), ^move
  ^move:
    %ob = layout.load %hs, @tls_hs::@inbuf : !llvm.ptr -> !llvm.ptr
    %m = llvm.call @memcpy(%nb, %ob, %inlen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @free(%ob) : (!llvm.ptr) -> ()
    layout.store %nb, %hs, @tls_hs::@inbuf : !llvm.ptr, !llvm.ptr
    layout.store %ncap, %hs, @tls_hs::@in_cap : i64, !llvm.ptr
    cf.br ^append
  ^append:
    %buf = layout.load %hs, @tls_hs::@inbuf : !llvm.ptr -> !llvm.ptr
    %dst = llvm.getelementptr %buf[%inlen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m2 = llvm.call @memcpy(%dst, %data, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %need, %hs, @tls_hs::@in_len : i64, !llvm.ptr
    cf.br ^next
  ^next:
    %b = layout.load %hs, @tls_hs::@inbuf : !llvm.ptr -> !llvm.ptr
    %have = layout.load %hs, @tls_hs::@in_len : !llvm.ptr -> i64
    %hdr = arith.cmpi uge, %have, %c4 : i64
    cf.cond_br %hdr, ^msglen, ^ret(%c0 : i64)
  ^msglen:
    %lp = llvm.getelementptr %b[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %ml = func.call @tls_hs_get_be(%lp, %c3) : (!llvm.ptr, i64) -> i64
    %total = arith.addi %ml, %c4 : i64
    %mbig = arith.cmpi ugt, %total, %max : i64
    cf.cond_br %mbig, ^fail(%edec : i64), ^whole
  ^whole:
    %got = arith.cmpi uge, %have, %total : i64
    cf.cond_br %got, ^run, ^ret(%c0 : i64)
  ^run:
    %r = func.call @process(%hs, %level, %b, %total) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %rbad = arith.cmpi slt, %r, %c0 : i64
    cf.cond_br %rbad, ^fail(%r : i64), ^consume
  ^consume:
    %b2 = layout.load %hs, @tls_hs::@inbuf : !llvm.ptr -> !llvm.ptr
    %have2 = layout.load %hs, @tls_hs::@in_len : !llvm.ptr -> i64
    %rest = arith.subi %have2, %total : i64
    // A KeyUpdate changes the read key within a level: it must end its
    // record (§5.1), so bytes after it in the same input are
    // unexpected_message (a level change is caught by the level check).
    %t8 = llvm.load %b2 : !llvm.ptr -> i8
    %ku8 = arith.constant 24 : i8
    %isku = arith.cmpi eq, %t8, %ku8 : i8
    %more = arith.cmpi ne, %rest, %c0 : i64
    %split = arith.andi %isku, %more : i1
    cf.cond_br %split, ^fail(%eunexp : i64), ^shift
  ^shift:
    %src = llvm.getelementptr %b2[%total] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %mv = llvm.call @memmove(%b2, %src, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %rest, %hs, @tls_hs::@in_len : i64, !llvm.ptr
    cf.br ^next
  ^fail(%err: i64):
    %f = func.call @fail(%hs, %err) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%f : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  func.func @tls_hs_key_update(%hs: !llvm.ptr, %request: i64) -> i64 {
    %true = arith.constant true
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %einval = arith.constant -22 : i64
    %state = layout.load %hs, @tls_hs::@state : !llvm.ptr -> i64
    %up = arith.cmpi eq, %state, %c7 : i64
    %isq = func.call @tls_hs_quic(%hs) : (!llvm.ptr) -> i1
    %notq = arith.xori %isq, %true : i1
    %ok = arith.andi %up, %notq : i1
    cf.cond_br %ok, ^send, ^ret(%einval : i64)
  ^send:
    %c1 = arith.constant 1 : i64
    %req = arith.minui %request, %c1 : i64
    %r = func.call @send_key_update(%hs, %req) : (!llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %r, %c0 : i64
    cf.cond_br %bad, ^failed(%r : i64), ^ret(%r : i64)
  ^failed(%e: i64):
    %f = func.call @fail(%hs, %e) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%f : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  func.func @tls_hs_done(%hs: !llvm.ptr) -> i64 {
    %c7 = arith.constant 7 : i64
    %state = layout.load %hs, @tls_hs::@state : !llvm.ptr -> i64
    %d = arith.cmpi eq, %state, %c7 : i64
    %r = arith.extui %d : i1 to i64
    return %r : i64
  }

  func.func @tls_hs_suite(%hs: !llvm.ptr) -> i64 {
    %v = layout.load %hs, @tls_hs::@suite : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @tls_hs_group(%hs: !llvm.ptr) -> i64 {
    %v = layout.load %hs, @tls_hs::@group : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @tls_hs_resumed(%hs: !llvm.ptr) -> i64 {
    %c2 = arith.constant 2 : i64
    %v = layout.load %hs, @tls_hs::@psk_mode : !llvm.ptr -> i64
    %r = arith.cmpi eq, %v, %c2 : i64
    %e = arith.extui %r : i1 to i64
    return %e : i64
  }

  func.func @tls_hs_early(%hs: !llvm.ptr) -> i64 {
    %v = layout.load %hs, @tls_hs::@early_state : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @tls_hs_early_tp(%hs: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %p = layout.addr %hs, @tls_hs::@early_tp : !llvm.ptr
    llvm.store %p, %out : !llvm.ptr, !llvm.ptr
    %n = layout.load %hs, @tls_hs::@early_tp_len : !llvm.ptr -> i64
    return %n : i64
  }

  func.func @tls_hs_alpn(%hs: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %p = layout.addr %hs, @tls_hs::@alpn : !llvm.ptr
    llvm.store %p, %out : !llvm.ptr, !llvm.ptr
    %n = layout.load %hs, @tls_hs::@alpn_len : !llvm.ptr -> i64
    return %n : i64
  }

  func.func @tls_hs_peer_tp(%hs: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %p = layout.load %hs, @tls_hs::@peer_tp : !llvm.ptr -> !llvm.ptr
    llvm.store %p, %out : !llvm.ptr, !llvm.ptr
    %n = layout.load %hs, @tls_hs::@peer_tp_len : !llvm.ptr -> i64
    return %n : i64
  }

  func.func @tls_hs_peer_cert(%hs: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %p = layout.load %hs, @tls_hs::@peer_cert : !llvm.ptr -> !llvm.ptr
    llvm.store %p, %out : !llvm.ptr, !llvm.ptr
    %n = layout.load %hs, @tls_hs::@peer_cert_len : !llvm.ptr -> i64
    return %n : i64
  }

  func.func @tls_hs_session(%hs: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %size = layout.size @tls_session
    %enoent = arith.constant -2 : i64
    %s = layout.addr %hs, @tls_hs::@session : !llvm.ptr
    %v = layout.load %s, @tls_session::@valid : !llvm.ptr -> i64
    %valid = arith.cmpi ne, %v, %c0 : i64
    cf.cond_br %valid, ^copy, ^none
  ^copy:
    %m = llvm.call @memcpy(%out, %s, %size) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return %c0 : i64
  ^none:
    return %enoent : i64
  }
}
