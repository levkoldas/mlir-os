// TLS 1.3 handshake tests (net/tls/hs_*.mlir, test image only).
//
// Two endpoints run in lockstep through the level-based handshake API:
// each side's emit callback queues bytes per encryption level and the
// secret callback records every installed traffic secret, and @pump hands
// the queued bytes to the peer until both are quiet.  Server credentials
// are the fixtures of guest/test/crypto/x509_fixtures.mlir (Ed25519 leaf
// "server.r0.test" under a P-256 intermediate and an Ed25519 root); the
// client trusts the root only, at 2026-06-01T00:00:00Z (1780272000).
//
// test_tls_hs_suites      each cipher suite with X25519MLKEM768, ALPN
//                         selection, matching handshake and application
//                         secrets on both sides
// test_tls_hs_x25519      X25519 only
// test_tls_hs_hrr         HelloRetryRequest: client shares X25519MLKEM768
//                         only, server accepts X25519 only
// test_tls_hs_resume      NewSessionTicket, PSK (psk_dhe_ke) resumption
//                         without certificates, a corrupted ticket falling
//                         back to a full handshake, a corrupted binder
//                         rejected with decrypt_error
// test_tls_hs_key_update  KeyUpdate with update_requested, both directions
// test_tls_cv_ed25519_bench  prints the TSC cycles of one server Ed25519
//                         CertificateVerify (tls_hs_write_cv)
// test_tls_hs_quic        QUIC mode: transport parameters exchanged both
//                         ways, KeyUpdate messages refused
// test_tls_config_snapshot  tls_config_dup is a snapshot with its own copy
//                         of the 0-RTT context and the template's
//                         generation; every setter changes the generation;
//                         tls_config_ref keeps a configuration alive until
//                         the last tls_config_free
// test_tls_hs_early_accept  0-RTT (QUIC mode per handshake, the server on a
//                         shared configuration as net/quic does): a ticket with
//                         early_data 0xffffffff and the server's transport
//                         parameters in the session; no offer while the
//                         client has early data off; accepted with equal
//                         level-1 secrets on both sides and the remembered
//                         parameters from tls_hs_early_tp; bad arguments
// test_tls_hs_early_replay  the same ticket again: early data rejected by
//                         the shared strike register, PSK handshake done
// test_tls_hs_early_mismatch  rejected for another ALPN, another ctx, a
//                         ticket age 20 s off; a rejected attempt does not
//                         use up the ticket; 5 s off is accepted
// test_tls_hs_early_hrr   a HelloRetryRequest rejects early data
// test_tls_hs_early_nst   NewSessionTicket early_data: other than
//                         0xffffffff in QUIC mode, or twice, is
//                         illegal_parameter; any size is kept over a stream
// test_tls_hs_failures    bad server Finished, bad CertificateVerify
//                         signature, unknown CA, wrong host, expired leaf,
//                         unknown CA and a bad signature together (the
//                         chain's error first)
// test_tls_cv_signatures  every CertificateVerify scheme the client accepts
//                         (ECDSA P-256/P-384/P-521, RSA-PSS rsae/pss) against
//                         host-made signatures, and the rejections
// test_tls_hs_ecdsa_server  a server with an ECDSA P-256 certificate
//                         (ecdsa_secp256r1_sha256 CertificateVerify), the
//                         client verifying it against that certificate
// test_tls_hs_mldsa_server  a server with ECDSA and ML-DSA-65 credentials:
//                         the client's preference (mldsa65 first) picks
//                         the ML-DSA chain, verified through its ML-DSA
//                         root and an mldsa65 CertificateVerify
// test_tls_hs_secp256r1   group secp256r1 on both sides, by
//                         HelloRetryRequest, and an off-curve client share
// test_tls_hs_client_auth  CertificateRequest / client Certificate +
//                         CertificateVerify with Ed25519 and ECDSA client
//                         certificates, certificate_required, optional
//                         client authentication, an unknown client issuer
// Each test returns 0 or the number of the first failed check.
module {
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @tls_config_new(i64) -> !llvm.ptr
  func.func private @tls_config_free(!llvm.ptr)
  func.func private @tls_config_set_suites(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_config_set_groups(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  func.func private @tls_config_set_trust(!llvm.ptr, !llvm.ptr, i64)
  func.func private @tls_config_set_time(!llvm.ptr, i64)
  func.func private @tls_config_set_server_name(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_config_set_alpn(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @tls_config_set_cert(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @tls_config_set_session(!llvm.ptr, !llvm.ptr)
  func.func private @tls_hs_set_quic(!llvm.ptr, !llvm.ptr, i64)
  func.func private @tls_config_set_early_data(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @tls_config_gen(!llvm.ptr) -> i64
  func.func private @tls_config_dup(!llvm.ptr) -> !llvm.ptr
  func.func private @tls_config_ref(!llvm.ptr) -> !llvm.ptr
  func.func private @tls_hs_early(!llvm.ptr) -> i64
  func.func private @tls_hs_early_tp(!llvm.ptr, !llvm.ptr) -> i64
  // Session record fields (@tls_session): the remembered transport
  // parameters and max_early_data_size (0 unless the record is valid).
  func.func private @tls_session_tp(%session: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %p = layout.addr %session, @tls_session::@tp : !llvm.ptr
    llvm.store %p, %out : !llvm.ptr, !llvm.ptr
    %n = layout.load %session, @tls_session::@tp_len : !llvm.ptr -> i64
    return %n : i64
  }
  func.func private @tls_session_early(%session: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %v = layout.load %session, @tls_session::@valid : !llvm.ptr -> i64
    %m = layout.load %session, @tls_session::@max_early : !llvm.ptr -> i64
    %valid = arith.cmpi ne, %v, %c0 : i64
    %r = arith.select %valid, %m, %c0 : i64
    return %r : i64
  }
  // The SNI a server handshake received (@tls_hs::@sni).
  func.func private @tls_hs_server_name(%hs: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %p = layout.addr %hs, @tls_hs::@sni : !llvm.ptr
    llvm.store %p, %out : !llvm.ptr, !llvm.ptr
    %n = layout.load %hs, @tls_hs::@sni_len : !llvm.ptr -> i64
    return %n : i64
  }
  func.func private @tls_hs_new(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @tls_hs_free(!llvm.ptr)
  func.func private @tls_hs_start(!llvm.ptr) -> i64
  func.func private @tls_hs_input(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @tls_hs_done(!llvm.ptr) -> i64
  func.func private @tls_hs_suite(!llvm.ptr) -> i64
  func.func private @tls_hs_group(!llvm.ptr) -> i64
  func.func private @tls_hs_resumed(!llvm.ptr) -> i64
  func.func private @tls_hs_alpn(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @tls_hs_peer_tp(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @tls_hs_session(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @tls_hs_key_update(!llvm.ptr, i64) -> i64
  func.func private @tls_hs_peer_cert(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @tls_config_set_client_auth(!llvm.ptr, i64) -> i64
  func.func private @tls_config_set_verify(!llvm.ptr, i64)
  func.func private @tls_cv_verify(i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @x509_anchor_from_der(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @mldsa65_keypair_derand(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.mlir.global external constant @fx_root_ed() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_root_ed_len() : i64
  llvm.mlir.global external constant @fx_inter_ec() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_inter_ec_len() : i64
  llvm.mlir.global external constant @fx_leaf_ed() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_leaf_ed_len() : i64
  llvm.mlir.global external constant @fx_leaf_ed_seed() : !llvm.array<32 x i8>
  llvm.mlir.global external constant @fx_root_ml() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_root_ml_len() : i64
  llvm.mlir.global external constant @fx_leaf_ml() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_leaf_ml_len() : i64
  llvm.mlir.global external constant @fx_leaf_ml_seed() : !llvm.array<32 x i8>
  llvm.mlir.global internal constant @name_ok("server.r0.test") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @name_bad("other.r0.test") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @alpn_srv("\02h2\08http/1.1") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @alpn_cli("\08http/1.1\02h2") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @h2("h2") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @alpn_h11("\08http/1.1") {addr_space = 0 : i32}
  // Early data contexts (remembered transport parameters + SETTINGS), 25 B.
  llvm.mlir.global internal constant @ectx_a("tp:max_data=1M;h3:qpack=0") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ectx_b("tp:max_data=2M;h3:qpack=0") {addr_space = 0 : i32}
  // NewSessionTickets (lifetime 7200, age_add 1, nonce 00, ticket "abcd")
  // with early_data 0x4000 / 0xffffffff (30 B) and early_data twice (38 B).
  llvm.mlir.global internal constant @nst_small("\04\00\00\1A\00\00\1C\20\00\00\00\01\01\00\00\04\61\62\63\64\00\08\00\2A\00\04\00\00\40\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nst_max("\04\00\00\1A\00\00\1C\20\00\00\00\01\01\00\00\04\61\62\63\64\00\08\00\2A\00\04\FF\FF\FF\FF") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nst_dup("\04\00\00\22\00\00\1C\20\00\00\00\01\01\00\00\04\61\62\63\64\00\10\00\2A\00\04\FF\FF\FF\FF\00\2A\00\04\FF\FF\FF\FF") {addr_space = 0 : i32}
  // u16 lists in memory order (little-endian values).
  llvm.mlir.global internal constant @g_x("\1D\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @g_p("\17\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @g_x_p("\1D\00\17\00") {addr_space = 0 : i32}
  // A secp256r1 KeyShareEntry header: group 0x0017, length 65, tag 04.
  llvm.mlir.global internal constant @ks_p256("\00\17\00\41\04") {addr_space = 0 : i32}
  // ECDSA P-256 test credentials (self-signed, valid 2025-01-01..2035-01-01)
  // and their private scalars, made with OpenSSL 4.1:
  //   openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes
  //     -keyout srv_key.pem -out srv.pem -subj "/O=ring0/CN=server.r0.test"
  //     -addext "subjectAltName=DNS:server.r0.test"
  //     -addext "extendedKeyUsage=serverAuth"
  //     -not_before 20250101000000Z -not_after 20350101000000Z
  //   openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes
  //     -keyout cli_key.pem -out cli.pem -subj "/O=ring0/CN=client.r0.test"
  //     -addext "extendedKeyUsage=clientAuth"
  //     -not_before 20250101000000Z -not_after 20350101000000Z
  //   openssl x509 -in srv.pem -outform DER   (likewise cli.pem)
  //   openssl pkey -in srv_key.pem -noout -text   ("priv:", 32 bytes)
  llvm.mlir.global internal constant @srv_ec("\30\82\01\B5\30\82\01\5C\A0\03\02\01\02\02\14\1C\EA\D4\B0\45\48\3D\B7\B4\24\41\99\86\C1\11\60\61\E0\A8\F7\30\0A\06\08\2A\86\48\CE\3D\04\03\02\30\29\31\0E\30\0C\06\03\55\04\0A\0C\05\72\69\6E\67\30\31\17\30\15\06\03\55\04\03\0C\0E\73\65\72\76\65\72\2E\72\30\2E\74\65\73\74\30\1E\17\0D\32\35\30\31\30\31\30\30\30\30\30\30\5A\17\0D\33\35\30\31\30\31\30\30\30\30\30\30\5A\30\29\31\0E\30\0C\06\03\55\04\0A\0C\05\72\69\6E\67\30\31\17\30\15\06\03\55\04\03\0C\0E\73\65\72\76\65\72\2E\72\30\2E\74\65\73\74\30\59\30\13\06\07\2A\86\48\CE\3D\02\01\06\08\2A\86\48\CE\3D\03\01\07\03\42\00\04\AC\BA\42\97\38\B9\B2\8B\E0\0A\6E\96\B0\18\7D\10\17\32\34\9F\42\E9\6D\40\C4\83\31\02\E9\6C\F6\ED\B3\C9\DC\5F\31\B8\20\C2\9E\D1\4A\A7\0A\2D\D4\10\48\3A\CB\F5\90\DB\9F\01\98\50\86\53\01\12\92\0F\A3\62\30\60\30\1D\06\03\55\1D\0E\04\16\04\14\5F\E2\F4\33\63\D8\50\F7\8F\B6\B4\1D\EF\2C\D8\DB\60\D1\81\3F\30\0F\06\03\55\1D\13\01\01\FF\04\05\30\03\01\01\FF\30\19\06\03\55\1D\11\04\12\30\10\82\0E\73\65\72\76\65\72\2E\72\30\2E\74\65\73\74\30\13\06\03\55\1D\25\04\0C\30\0A\06\08\2B\06\01\05\05\07\03\01\30\0A\06\08\2A\86\48\CE\3D\04\03\02\03\47\00\30\44\02\20\78\77\EF\A8\8B\B9\6B\59\14\B0\DE\AC\44\B9\CD\41\4B\DB\E6\32\43\30\1F\7B\3E\CB\45\AA\AE\76\3D\12\02\20\2C\30\1F\B5\2A\7D\8A\EB\D6\60\58\B1\61\D5\C3\0B\FA\41\07\04\15\AF\0A\26\2F\22\F8\41\49\7C\25\70") {addr_space = 0 : i32}  // 441 B
  llvm.mlir.global internal constant @srv_ec_key("\A8\36\4D\25\63\A1\10\55\D7\A9\FE\C8\BE\04\B2\B2\4F\05\0C\4E\E2\C4\29\B4\5E\02\CE\51\D2\62\C7\79") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @cli_ec("\30\82\01\9B\30\82\01\41\A0\03\02\01\02\02\14\71\CF\A7\DA\AA\FE\A9\2A\D1\7B\CF\77\4F\40\D5\9C\04\D3\C3\7B\30\0A\06\08\2A\86\48\CE\3D\04\03\02\30\29\31\0E\30\0C\06\03\55\04\0A\0C\05\72\69\6E\67\30\31\17\30\15\06\03\55\04\03\0C\0E\63\6C\69\65\6E\74\2E\72\30\2E\74\65\73\74\30\1E\17\0D\32\35\30\31\30\31\30\30\30\30\30\30\5A\17\0D\33\35\30\31\30\31\30\30\30\30\30\30\5A\30\29\31\0E\30\0C\06\03\55\04\0A\0C\05\72\69\6E\67\30\31\17\30\15\06\03\55\04\03\0C\0E\63\6C\69\65\6E\74\2E\72\30\2E\74\65\73\74\30\59\30\13\06\07\2A\86\48\CE\3D\02\01\06\08\2A\86\48\CE\3D\03\01\07\03\42\00\04\CB\57\20\2B\42\0D\5B\E8\B7\CC\35\B5\75\57\5C\93\08\C6\F3\F0\05\C4\C5\77\D7\4C\CA\DB\4D\2A\55\D7\42\F3\63\21\FC\FE\DC\B4\03\8B\71\28\17\A1\F9\92\33\16\6A\5B\EA\FB\A1\A5\10\F8\B9\95\E5\98\38\22\A3\47\30\45\30\1D\06\03\55\1D\0E\04\16\04\14\2A\47\66\E1\EA\B7\06\86\64\A7\6A\30\17\73\5F\EF\51\53\BA\14\30\0F\06\03\55\1D\13\01\01\FF\04\05\30\03\01\01\FF\30\13\06\03\55\1D\25\04\0C\30\0A\06\08\2B\06\01\05\05\07\03\02\30\0A\06\08\2A\86\48\CE\3D\04\03\02\03\48\00\30\45\02\21\00\8E\DE\5C\DA\50\75\1C\A6\77\58\04\83\3B\A2\05\F7\D0\87\9A\82\DB\49\11\CC\AE\40\50\14\0B\46\5E\FA\02\20\2C\B4\82\A8\CB\5C\8D\32\E9\A0\80\0C\FB\51\A4\AE\71\42\D9\D4\06\AE\5B\28\9C\8D\65\9D\E7\D7\04\6B") {addr_space = 0 : i32}  // 415 B
  llvm.mlir.global internal constant @cli_ec_key("\55\A1\7D\49\49\DF\53\BF\B3\08\2F\B1\47\9A\4F\F2\96\6C\59\D5\44\AA\72\AD\BA\37\D4\18\42\EF\76\E1") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @g_hyb_x("\EC\11\1D\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s_1301("\01\13") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s_1302("\02\13") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s_1303("\03\13") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tp_cli("\01\04\80\00\75\30\04\04\80\10\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tp_srv("\00\08\01\02\03\04\05\06\07\08\01\04\80\00\EA\60") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @cv_rsa_sig("\5D\75\FA\57\5D\E9\D4\1C\58\2E\1D\22\39\06\F2\79\F8\59\B2\FF\F7\D1\B1\45\B6\FB\DC\69\DF\06\B0\7C\F8\11\1E\5A\3C\FB\0D\03\53\1D\B8\CE\4D\C9\BB\23\42\BF\71\A8\5B\81\82\7F\A8\01\E4\9E\5A\DC\9E\06\5F\5C\2D\F0\97\D8\32\F5\2E\5F\45\BC\60\6D\42\6B\2E\53\7C\A3\9C\F8\20\4C\FD\1B\6B\C9\8D\C0\17\AF\82\C5\8E\33\76\A6\72\70\75\B5\55\A3\5E\39\49\97\F6\03\66\21\09\55\16\C2\B6\26\F0\28\98\66\C5\B2\65\A5\D8\85\0E\BB\9B\CF\61\84\F0\52\D8\EB\76\31\FA\6A\20\36\CF\48\01\4B\E9\EE\F6\04\1A\8E\32\D0\95\79\63\EA\7A\17\1F\AF\4B\2B\5D\19\C2\E4\FF\69\8A\16\94\BF\C8\C1\1E\B3\F8\01\D5\9B\29\37\CF\DD\1D\8A\E2\BD\D7\5D\F5\A8\F5\31\DD\BB\E4\C7\C9\22\07\04\CE\E0\FD\0A\17\92\54\6C\46\11\4C\67\93\28\C9\43\31\8D\18\DA\C4\6E\34\91\89\02\16\54\8E\DF\22\78\0A\BC\16\34\B1\E7\14\E2\C8\07\87\6F\73\BF") {addr_space = 0 : i32}  // 256 B
  llvm.mlir.global internal constant @cv_rsa_pub("\30\82\01\0A\02\82\01\01\00\90\31\63\8E\D1\28\96\CE\00\75\36\B5\E2\62\CD\E1\71\8E\5F\91\86\E6\8B\29\8C\C7\8B\65\FA\E3\D9\50\D5\D4\61\9B\D2\07\DD\BD\83\A9\78\DA\29\D2\3F\A9\10\65\46\ED\64\E4\03\E0\73\B0\5E\68\AD\FF\A1\62\AF\80\AE\D4\AB\FE\B0\F5\9C\2C\DF\90\F8\AD\65\10\AB\9C\C2\42\6F\38\22\82\A9\A6\5A\8A\43\8F\30\87\1F\45\56\95\6A\F0\33\AD\1D\30\CA\2B\CD\04\7A\3E\F7\FA\45\AC\87\29\46\C1\59\07\4D\B3\81\5E\C7\DA\40\7B\64\7E\AB\B4\63\F3\AB\EB\2A\33\C7\BB\9E\4F\CF\29\EC\B6\72\FE\33\07\73\5C\8B\97\F8\29\53\88\31\32\C0\89\72\74\74\78\C1\45\A9\0F\F2\14\8E\7F\AE\F7\A0\A8\2A\8A\9A\38\47\D6\40\84\24\E4\7A\36\EE\6E\82\BD\60\30\55\7E\B1\7F\E8\76\70\EB\A4\D8\C2\6C\77\09\A3\04\C9\6A\7C\FB\0D\B5\DC\75\A6\DE\09\E0\D3\79\2C\52\22\50\B2\9A\F8\F3\FF\0D\8B\04\89\26\4C\A8\7A\86\48\6D\1F\FC\27\59\FB\A7\FC\FF\02\03\01\00\01") {addr_space = 0 : i32}  // 270 B
  llvm.mlir.global internal constant @cv_content384("\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\54\4C\53\20\31\2E\33\2C\20\73\65\72\76\65\72\20\43\65\72\74\69\66\69\63\61\74\65\56\65\72\69\66\79\00\80\E3\0C\40\74\FF\49\EE\CA\D3\A1\5E\6E\4A\CC\7F\29\3F\7C\39\C8\DE\12\3C\22\3C\46\A5\DA\4B\BB\07\CE\F5\E7\C7\CC\D7\3D\BF\9C\FE\E5\46\1B\D0\79\58") {addr_space = 0 : i32}  // 146 B
  llvm.mlir.global internal constant @cv_p384_sig("\30\66\02\31\00\AC\79\88\5E\95\21\5B\AA\C0\E4\E1\D9\34\60\3D\80\A9\8F\5B\13\73\E1\4D\C8\02\66\EF\49\9E\59\89\62\BF\C2\C7\D4\82\BA\A4\E7\A3\9F\F3\7E\C4\CE\39\0C\02\31\00\CF\29\75\A4\D6\25\EA\19\08\C0\35\DC\43\F4\17\E0\6F\85\B7\C8\2F\75\58\A6\B6\0C\FC\50\27\A8\D8\D7\9E\A1\FE\6C\6C\1E\02\77\E7\81\8A\D2\28\45\EC\27") {addr_space = 0 : i32}  // 104 B
  llvm.mlir.global internal constant @cv_p384_pub("\04\19\BC\74\44\70\B6\D1\0E\5A\95\0F\2B\2E\C7\96\F2\97\88\7F\5C\6A\27\DD\B3\C4\82\E5\7A\FC\D0\34\8E\B4\53\2B\28\DB\F8\01\52\10\48\52\4A\AE\C5\CD\D2\D1\4C\E3\1D\84\90\AC\20\AE\D0\9A\9B\7D\A1\A5\4E\79\6B\88\22\30\9A\A8\33\2B\44\5F\CE\FF\4E\48\C0\CB\B2\7F\94\25\CE\90\9D\61\BF\1A\40\B2\54\8C\72") {addr_space = 0 : i32}  // 97 B
  llvm.mlir.global internal constant @cv_content512("\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\54\4C\53\20\31\2E\33\2C\20\73\65\72\76\65\72\20\43\65\72\74\69\66\69\63\61\74\65\56\65\72\69\66\79\00\E4\D8\96\DF\31\1C\DD\DD\12\B1\82\97\24\C9\41\BF\8F\C1\FA\41\7F\4B\8B\26\F2\A5\23\F9\22\B7\46\06\32\9D\AB\AC\68\E0\BA\6A\57\F2\EB\A7\C5\91\86\83\AB\32\2B\79\06\BC\1C\20\CA\C9\F1\CD\8F\92\DB\93") {addr_space = 0 : i32}  // 162 B
  llvm.mlir.global internal constant @cv_p521_sig("\30\81\87\02\41\4C\92\85\CE\43\F3\6D\FD\36\96\02\C0\E5\BD\53\AF\6A\A5\77\43\B9\3C\65\EA\C4\9F\A0\AB\3E\1F\3F\5D\DB\76\26\C7\6C\A4\53\6E\10\06\FB\32\FF\DC\A3\97\1B\AE\5E\16\3F\7A\6C\2C\BD\5C\7B\38\5A\F8\10\39\76\02\42\01\A6\DB\07\C3\C3\60\92\D9\59\8B\86\F1\57\4E\96\C3\2E\36\D9\29\97\62\00\29\01\8B\2A\D5\BE\78\12\27\5D\22\3E\A5\1A\EA\A9\8F\5B\45\61\90\8F\D7\B3\62\D9\7E\6A\64\88\EC\62\A7\3A\BA\E2\79\A1\A6\B6\96\48") {addr_space = 0 : i32}  // 138 B
  llvm.mlir.global internal constant @cv_p521_pub("\04\01\9E\42\1D\9D\C7\EB\30\A7\C9\7B\9C\AD\42\88\A7\EA\FA\46\65\08\FF\0D\28\1C\42\17\9C\EC\6A\2A\ED\A4\57\73\04\64\57\80\23\DC\BF\88\96\82\06\DB\CD\99\A2\40\61\00\AF\86\CF\6E\41\F8\3E\D0\82\94\AC\B6\71\01\46\3D\64\F2\1D\F2\10\94\2C\BD\8B\AE\23\A6\37\D2\B5\08\46\AB\CB\71\37\91\33\3E\F0\F8\42\29\EE\34\AB\EC\78\7E\C0\09\D4\28\10\07\A8\63\2D\FD\EF\D3\22\0E\9F\35\3D\EC\CC\8F\74\AA\9E\8D\36\9B\6D\05\4D") {addr_space = 0 : i32}  // 133 B
  llvm.mlir.global internal constant @cv_content("\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\20\54\4C\53\20\31\2E\33\2C\20\73\65\72\76\65\72\20\43\65\72\74\69\66\69\63\61\74\65\56\65\72\69\66\79\00\C2\B2\C3\24\FD\D4\D8\FC\4D\17\7A\FA\44\3F\00\CD\61\61\D6\A7\D4\5F\52\D6\AE\BF\8F\CA\AC\31\3C\11") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @cv_sig("\30\45\02\21\00\FA\F5\BA\CF\F8\45\BD\06\A5\DF\85\6A\34\26\19\AE\72\69\1B\33\96\9A\B8\8A\72\1B\6A\A3\D8\BB\E8\44\02\20\69\EB\56\92\82\6D\3B\D2\89\01\6F\42\0A\CA\01\9B\4E\06\5E\90\9B\D2\18\0C\5F\4E\FA\3A\16\6F\57\C4") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @cv_pub("\04\2F\60\09\AA\A9\4D\35\94\ED\32\D2\E4\5F\3C\BB\2C\38\3C\88\32\2B\47\27\99\D2\57\2B\A2\EA\B9\24\F9\68\91\2D\42\C6\67\82\8F\F3\9E\B9\A4\3D\48\9B\84\A1\4E\0B\55\8B\FD\77\2E\F0\64\CA\91\73\0E\76\FD") {addr_space = 0 : i32}

  //===-- harness -------------------------------------------------------===//

  func.func private @flip(%p: !llvm.ptr, %off: i64) {
    %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    %one = arith.constant 1 : i8
    %x = arith.xori %b, %one : i8
    llvm.store %x, %q : i8, !llvm.ptr
    return
  }
  // acc, or code when acc is still 0 and v != want.
  func.func private @chki(%v: i64, %want: i64, %code: i64, %acc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %ne = arith.cmpi ne, %v, %want : i64
    %first = arith.cmpi eq, %acc, %c0 : i64
    %f = arith.andi %ne, %first : i1
    %o = arith.select %f, %code, %acc : i64
    return %o : i64
  }
  func.func private @chkb(%ok: i1, %code: i64, %acc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %t = arith.constant true
    %bad = arith.xori %ok, %t : i1
    %first = arith.cmpi eq, %acc, %c0 : i64
    %f = arith.andi %bad, %first : i1
    %o = arith.select %f, %code, %acc : i64
    return %o : i64
  }
  func.func private @same(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> i1 {
    %z = arith.constant 0 : i32
    %r = llvm.call @memcmp(%a, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %e = arith.cmpi eq, %r, %z : i32
    return %e : i1
  }

  // Side: @tls_test_side (guest/layout/tls_test.mlir), queues and their
  // 64 KiB buffers indexed 0/1/2 for levels 0/2/3.
  func.func private @idx_of(%level: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %l0 = arith.cmpi eq, %level, %c0 : i64
    %l2 = arith.cmpi eq, %level, %c2 : i64
    %a = arith.select %l2, %c1, %c2 : i64
    %i = arith.select %l0, %c0, %a : i64
    return %i : i64
  }

  func.func private @cb_emit(%s: !llvm.ptr, %level: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %cap = arith.constant 65536 : i64
    %enomem = arith.constant -12 : i64
    %i = func.call @idx_of(%level) : (i64) -> i64
    %len = layout.load %s, @tls_test_side::@queued[%i] : !llvm.ptr -> i64
    %buf = layout.load %s, @tls_test_side::@bufs[%i] : !llvm.ptr -> !llvm.ptr
    %nl = arith.addi %len, %n : i64
    %full = arith.cmpi ugt, %nl, %cap : i64
    cf.cond_br %full, ^full, ^copy
  ^full:
    return %enomem : i64
  ^copy:
    %d = llvm.getelementptr %buf[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m = llvm.call @memcpy(%d, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %nl, %s, @tls_test_side::@queued[%i] : i64, !llvm.ptr
    return %c0 : i64
  }

  func.func private @cb_secret(%s: !llvm.ptr, %level: i64, %dir: i64, %suite: i64, %secret: !llvm.ptr, %hl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %rd = arith.cmpi eq, %dir, %c0 : i64
    %rp = layout.addr %s, @tls_test_side::@rd[%level] : !llvm.ptr
    %wp = layout.addr %s, @tls_test_side::@wr[%level] : !llvm.ptr
    %d = llvm.select %rd, %rp, %wp : i1, !llvm.ptr
    %m = llvm.call @memcpy(%d, %secret, %hl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %suite, %s, @tls_test_side::@suite : i64, !llvm.ptr
    %n = layout.load %s, @tls_test_side::@installed : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %s, @tls_test_side::@installed : i64, !llvm.ptr
    return %c0 : i64
  }

  func.func private @side_new(%cfg: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %size = layout.size @tls_test_side
    %cap = arith.constant 65536 : i64
    %s = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %b0 = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %b1 = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %b2 = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    layout.store %b0, %s, @tls_test_side::@bufs[%c0] : !llvm.ptr, !llvm.ptr
    layout.store %b1, %s, @tls_test_side::@bufs[%c1] : !llvm.ptr, !llvm.ptr
    layout.store %b2, %s, @tls_test_side::@bufs[%c2] : !llvm.ptr, !llvm.ptr
    %sp = work.fn_addr @cb_secret
    %ep = work.fn_addr @cb_emit
    %hs = func.call @tls_hs_new(%cfg, %s, %sp, %ep) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    layout.store %hs, %s, @tls_test_side::@hs : !llvm.ptr, !llvm.ptr
    return %s : !llvm.ptr
  }

  func.func private @side_free(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %hs = layout.load %s, @tls_test_side::@hs : !llvm.ptr -> !llvm.ptr
    func.call @tls_hs_free(%hs) : (!llvm.ptr) -> ()
    %b0 = layout.load %s, @tls_test_side::@bufs[%c0] : !llvm.ptr -> !llvm.ptr
    %b1 = layout.load %s, @tls_test_side::@bufs[%c1] : !llvm.ptr -> !llvm.ptr
    %b2 = layout.load %s, @tls_test_side::@bufs[%c2] : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%b0) : (!llvm.ptr) -> ()
    llvm.call @free(%b1) : (!llvm.ptr) -> ()
    llvm.call @free(%b2) : (!llvm.ptr) -> ()
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    return
  }

  // Puts side s's handshake in QUIC mode with transport parameters tp.
  func.func private @qmode(%s: !llvm.ptr, %tp: !llvm.ptr, %len: i64) {
    %hs = layout.load %s, @tls_test_side::@hs : !llvm.ptr -> !llvm.ptr
    func.call @tls_hs_set_quic(%hs, %tp, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  func.func private @hs_of(%s: !llvm.ptr) -> !llvm.ptr {
    %hs = layout.load %s, @tls_test_side::@hs : !llvm.ptr -> !llvm.ptr
    return %hs : !llvm.ptr
  }

  // Hands from's queued bytes of level index idx (0, 1, 2 = levels 0, 2,
  // 3) to `to`.  Returns 1 when something moved, 0 when the queue was
  // empty, or the receiver's error.
  func.func private @deliver(%from: !llvm.ptr, %to: !llvm.ptr, %idx: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %len = layout.load %from, @tls_test_side::@queued[%idx] : !llvm.ptr -> i64
    %empty = arith.cmpi eq, %len, %c0 : i64
    cf.cond_br %empty, ^ret(%c0 : i64), ^send
  ^send:
    %buf = layout.load %from, @tls_test_side::@bufs[%idx] : !llvm.ptr -> !llvm.ptr
    %i0 = arith.cmpi eq, %idx, %c0 : i64
    %i1 = arith.cmpi eq, %idx, %c1 : i64
    %l = arith.select %i1, %c2, %c3 : i64
    %level = arith.select %i0, %c0, %l : i64
    %hs = func.call @hs_of(%to) : (!llvm.ptr) -> !llvm.ptr
    %r = func.call @tls_hs_input(%hs, %level, %buf, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    layout.store %c0, %from, @tls_test_side::@queued[%idx] : i64, !llvm.ptr
    %bad = arith.cmpi slt, %r, %c0 : i64
    %res = arith.select %bad, %r, %c1 : i64
    cf.br ^ret(%res : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // Delivers queued bytes both ways until neither side has anything left;
  // returns 0 or the first error.
  func.func private @pump(%c: !llvm.ptr, %s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    cf.br ^round
  ^round:
    cf.br ^dir(%c0, %c0 : i64, i64)
  ^dir(%k: i64, %moved: i64):
    %done = arith.cmpi eq, %k, %c3 : i64
    cf.cond_br %done, ^check(%moved : i64), ^cs
  ^cs:
    %a = func.call @deliver(%c, %s, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %abad = arith.cmpi slt, %a, %c0 : i64
    cf.cond_br %abad, ^ret(%a : i64), ^sc
  ^sc:
    %b = func.call @deliver(%s, %c, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %bbad = arith.cmpi slt, %b, %c0 : i64
    %ab = arith.addi %a, %b : i64
    %m = arith.addi %moved, %ab : i64
    %k1 = arith.addi %k, %c1 : i64
    cf.cond_br %bbad, ^ret(%b : i64), ^dir(%k1, %m : i64, i64)
  ^check(%mv: i64):
    %quiet = arith.cmpi eq, %mv, %c0 : i64
    cf.cond_br %quiet, ^ret(%c0 : i64), ^round
  ^ret(%v: i64):
    return %v : i64
  }

  // Full handshake: 0, the first error, or 1000 when it stalled.
  func.func private @run(%c: !llvm.ptr, %s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1000 = arith.constant 1000 : i64
    %hc = func.call @hs_of(%c) : (!llvm.ptr) -> !llvm.ptr
    %hsv = func.call @hs_of(%s) : (!llvm.ptr) -> !llvm.ptr
    %r1 = func.call @tls_hs_start(%hsv) : (!llvm.ptr) -> i64
    %r2 = func.call @tls_hs_start(%hc) : (!llvm.ptr) -> i64
    %bad1 = arith.cmpi ne, %r1, %c0 : i64
    %bad2 = arith.cmpi ne, %r2, %c0 : i64
    cf.cond_br %bad1, ^ret(%r1 : i64), ^c2
  ^c2:
    cf.cond_br %bad2, ^ret(%r2 : i64), ^pump
  ^pump:
    %p = func.call @pump(%c, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    %pbad = arith.cmpi ne, %p, %c0 : i64
    cf.cond_br %pbad, ^ret(%p : i64), ^done
  ^done:
    %dc = func.call @tls_hs_done(%hc) : (!llvm.ptr) -> i64
    %ds = func.call @tls_hs_done(%hsv) : (!llvm.ptr) -> i64
    %both = arith.andi %dc, %ds : i64
    %ok = arith.cmpi ne, %both, %c0 : i64
    %r = arith.select %ok, %c0, %c1000 : i64
    cf.br ^ret(%r : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  // The client's write secret at `level` equals the server's read secret
  // and vice versa.
  func.func private @keys_match(%c: !llvm.ptr, %s: !llvm.ptr, %level: i64, %hl: i64) -> i1 {
    %cw = layout.addr %c, @tls_test_side::@wr[%level] : !llvm.ptr
    %sr = layout.addr %s, @tls_test_side::@rd[%level] : !llvm.ptr
    %cr = layout.addr %c, @tls_test_side::@rd[%level] : !llvm.ptr
    %sw = layout.addr %s, @tls_test_side::@wr[%level] : !llvm.ptr
    %a = func.call @same(%cw, %sr, %hl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %b = func.call @same(%cr, %sw, %hl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %d = func.call @same(%cw, %cr, %hl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %t = arith.constant true
    %nd = arith.xori %d, %t : i1
    %ab = arith.andi %a, %b : i1
    %r = arith.andi %ab, %nd : i1
    return %r : i1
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

  // tls_config_set_cert with the Ed25519 chain leaf_ed + inter_ec and the
  // leaf's seed.
  func.func private @set_ed_chain(%cfg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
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
    return %r : i64
  }

  func.func private @server_cfg() -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %cfg = func.call @tls_config_new(%c1) : (i64) -> !llvm.ptr
    %r1 = func.call @set_ed_chain(%cfg) : (!llvm.ptr) -> i64
    %al = llvm.mlir.addressof @alpn_srv : !llvm.ptr
    %r2 = func.call @tls_config_set_alpn(%cfg, %al, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %cfg : !llvm.ptr
  }

  func.func private @client_cfg(%anchor: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %now = arith.constant 1780272000 : i64
    %cfg = func.call @tls_config_new(%c0) : (i64) -> !llvm.ptr
    func.call @tls_config_set_trust(%cfg, %anchor, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_config_set_time(%cfg, %now) : (!llvm.ptr, i64) -> ()
    %n = llvm.mlir.addressof @name_ok : !llvm.ptr
    %r1 = func.call @tls_config_set_server_name(%cfg, %n, %c14) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %al = llvm.mlir.addressof @alpn_cli : !llvm.ptr
    %r2 = func.call @tls_config_set_alpn(%cfg, %al, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %cfg : !llvm.ptr
  }

  // A complete handshake with the client restricted to one suite.
  func.func private @suite_case(%sl: !llvm.ptr, %hl: i64) -> i64 {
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
    %c14 = arith.constant 14 : i64
    %ghyb = arith.constant 4588 : i64
    %one = arith.constant 1 : i64
    %pp = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
    %a = func.call @anchor() : () -> !llvm.ptr
    %sc = func.call @server_cfg() : () -> !llvm.ptr
    %cc = func.call @client_cfg(%a) : (!llvm.ptr) -> !llvm.ptr
    %r0 = func.call @tls_config_set_suites(%cc, %sl, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a0 = func.call @chki(%r0, %c0, %c1, %c0) : (i64, i64, i64, i64) -> i64
    %c = func.call @side_new(%cc) : (!llvm.ptr) -> !llvm.ptr
    %s = func.call @side_new(%sc) : (!llvm.ptr) -> !llvm.ptr
    %r = func.call @run(%c, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    %a1 = func.call @chki(%r, %c0, %c2, %a0) : (i64, i64, i64, i64) -> i64
    %hc = func.call @hs_of(%c) : (!llvm.ptr) -> !llvm.ptr
    %hsv = func.call @hs_of(%s) : (!llvm.ptr) -> !llvm.ptr
    %sv = llvm.load %sl {alignment = 1 : i64} : !llvm.ptr -> i16
    %want = arith.extui %sv : i16 to i64
    %su1 = func.call @tls_hs_suite(%hc) : (!llvm.ptr) -> i64
    %su2 = func.call @tls_hs_suite(%hsv) : (!llvm.ptr) -> i64
    %a2 = func.call @chki(%su1, %want, %c3, %a1) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @chki(%su2, %want, %c3, %a2) : (i64, i64, i64, i64) -> i64
    %g1 = func.call @tls_hs_group(%hc) : (!llvm.ptr) -> i64
    %g2 = func.call @tls_hs_group(%hsv) : (!llvm.ptr) -> i64
    %a4 = func.call @chki(%g1, %ghyb, %c4, %a3) : (i64, i64, i64, i64) -> i64
    %a5 = func.call @chki(%g2, %ghyb, %c4, %a4) : (i64, i64, i64, i64) -> i64
    %an = func.call @tls_hs_alpn(%hc, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %ap = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %h2 = llvm.mlir.addressof @h2 : !llvm.ptr
    %a6 = func.call @chki(%an, %c2, %c5, %a5) : (i64, i64, i64, i64) -> i64
    %ah = func.call @same(%ap, %h2, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a7 = func.call @chkb(%ah, %c5, %a6) : (i1, i64, i64) -> i64
    %sn = func.call @tls_hs_server_name(%hsv, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %snp = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %nameok = llvm.mlir.addressof @name_ok : !llvm.ptr
    %a8 = func.call @chki(%sn, %c14, %c6, %a7) : (i64, i64, i64, i64) -> i64
    %sm = func.call @same(%snp, %nameok, %c14) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a9 = func.call @chkb(%sm, %c6, %a8) : (i1, i64, i64) -> i64
    %k2 = func.call @keys_match(%c, %s, %c2, %hl) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a10 = func.call @chkb(%k2, %c7, %a9) : (i1, i64, i64) -> i64
    %k3 = func.call @keys_match(%c, %s, %c3, %hl) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a11 = func.call @chkb(%k3, %c8, %a10) : (i1, i64, i64) -> i64
    %res = func.call @tls_hs_resumed(%hc) : (!llvm.ptr) -> i64
    %a12 = func.call @chki(%res, %c0, %c9, %a11) : (i64, i64, i64, i64) -> i64
    func.call @side_free(%c) : (!llvm.ptr) -> ()
    func.call @side_free(%s) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cc) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%sc) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return %a12 : i64
  }

  //===-- tests ---------------------------------------------------------===//

  func.func @test_tls_hs_suites() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c30 = arith.constant 30 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %s1 = llvm.mlir.addressof @s_1301 : !llvm.ptr
    %s2 = llvm.mlir.addressof @s_1302 : !llvm.ptr
    %s3 = llvm.mlir.addressof @s_1303 : !llvm.ptr
    %r1 = func.call @suite_case(%s1, %c32) : (!llvm.ptr, i64) -> i64
    %r2 = func.call @suite_case(%s2, %c48) : (!llvm.ptr, i64) -> i64
    %r3 = func.call @suite_case(%s3, %c32) : (!llvm.ptr, i64) -> i64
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

  // Both sides restricted to the given groups; returns 0 or a check code.
  func.func private @group_case(%cg: !llvm.ptr, %cn: i64, %cshares: i64, %sg: !llvm.ptr, %sn: i64, %want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c32 = arith.constant 32 : i64
    %a = func.call @anchor() : () -> !llvm.ptr
    %sc = func.call @server_cfg() : () -> !llvm.ptr
    %cc = func.call @client_cfg(%a) : (!llvm.ptr) -> !llvm.ptr
    %g1 = func.call @tls_config_set_groups(%cc, %cg, %cn, %cshares) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %g2 = func.call @tls_config_set_groups(%sc, %sg, %sn, %sn) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %gg = arith.ori %g1, %g2 : i64
    %a0 = func.call @chki(%gg, %c0, %c1, %c0) : (i64, i64, i64, i64) -> i64
    %c = func.call @side_new(%cc) : (!llvm.ptr) -> !llvm.ptr
    %s = func.call @side_new(%sc) : (!llvm.ptr) -> !llvm.ptr
    %r = func.call @run(%c, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    %a1 = func.call @chki(%r, %c0, %c2, %a0) : (i64, i64, i64, i64) -> i64
    %hc = func.call @hs_of(%c) : (!llvm.ptr) -> !llvm.ptr
    %hsv = func.call @hs_of(%s) : (!llvm.ptr) -> !llvm.ptr
    %gc = func.call @tls_hs_group(%hc) : (!llvm.ptr) -> i64
    %gs = func.call @tls_hs_group(%hsv) : (!llvm.ptr) -> i64
    %a2 = func.call @chki(%gc, %want, %c3, %a1) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @chki(%gs, %want, %c3, %a2) : (i64, i64, i64, i64) -> i64
    %k2 = func.call @keys_match(%c, %s, %c2, %c32) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a4 = func.call @chkb(%k2, %c4, %a3) : (i1, i64, i64) -> i64
    %k3 = func.call @keys_match(%c, %s, %c3, %c32) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a5 = func.call @chkb(%k3, %c5, %a4) : (i1, i64, i64) -> i64
    func.call @side_free(%c) : (!llvm.ptr) -> ()
    func.call @side_free(%s) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cc) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%sc) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return %a5 : i64
  }

  func.func @test_tls_hs_x25519() -> i64 attributes {test.pure} {
    %c1 = arith.constant 1 : i64
    %gx = arith.constant 29 : i64
    %g = llvm.mlir.addressof @g_x : !llvm.ptr
    %r = func.call @group_case(%g, %c1, %c1, %g, %c1, %gx) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  func.func @test_tls_hs_hrr() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %gx = arith.constant 29 : i64
    %ghyb = arith.constant 4588 : i64
    %both = llvm.mlir.addressof @g_hyb_x : !llvm.ptr
    %x = llvm.mlir.addressof @g_x : !llvm.ptr
    // Client shares only X25519MLKEM768; the server only takes X25519.
    %r1 = func.call @group_case(%both, %c2, %c1, %x, %c1, %gx) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    // Shares for both: the server's preferred hybrid group, no HRR.
    %r2 = func.call @group_case(%both, %c2, %c2, %both, %c2, %ghyb) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %e2 = arith.addi %r2, %c10 : i64
    %z1 = arith.cmpi eq, %r1, %c0 : i64
    %z2 = arith.cmpi eq, %r2, %c0 : i64
    %x2 = arith.select %z2, %c0, %e2 : i64
    %res = arith.select %z1, %x2, %r1 : i64
    return %res : i64
  }

  func.func @test_tls_hs_resume() -> i64 attributes {test.pure} {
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
    %c10 = arith.constant 10 : i64
    %c32 = arith.constant 32 : i64
    %c20 = arith.constant 20 : i64
    %ssz = layout.size @tls_session
    %edecr = arith.constant -307 : i64
    %a = func.call @anchor() : () -> !llvm.ptr
    %sc = func.call @server_cfg() : () -> !llvm.ptr
    %cc = func.call @client_cfg(%a) : (!llvm.ptr) -> !llvm.ptr
    %sess = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %bad = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    // Full handshake; the client keeps the ticket.
    %c = func.call @side_new(%cc) : (!llvm.ptr) -> !llvm.ptr
    %s = func.call @side_new(%sc) : (!llvm.ptr) -> !llvm.ptr
    %r = func.call @run(%c, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    %a1 = func.call @chki(%r, %c0, %c1, %c0) : (i64, i64, i64, i64) -> i64
    %hc = func.call @hs_of(%c) : (!llvm.ptr) -> !llvm.ptr
    %gs = func.call @tls_hs_session(%hc, %sess) : (!llvm.ptr, !llvm.ptr) -> i64
    %a2 = func.call @chki(%gs, %c0, %c2, %a1) : (i64, i64, i64, i64) -> i64
    // Resumption with the ticket.
    %cc2 = func.call @client_cfg(%a) : (!llvm.ptr) -> !llvm.ptr
    func.call @tls_config_set_session(%cc2, %sess) : (!llvm.ptr, !llvm.ptr) -> ()
    %c2s = func.call @side_new(%cc2) : (!llvm.ptr) -> !llvm.ptr
    %s2 = func.call @side_new(%sc) : (!llvm.ptr) -> !llvm.ptr
    %rr = func.call @run(%c2s, %s2) : (!llvm.ptr, !llvm.ptr) -> i64
    %a3 = func.call @chki(%rr, %c0, %c3, %a2) : (i64, i64, i64, i64) -> i64
    %h2c = func.call @hs_of(%c2s) : (!llvm.ptr) -> !llvm.ptr
    %h2s = func.call @hs_of(%s2) : (!llvm.ptr) -> !llvm.ptr
    %res1 = func.call @tls_hs_resumed(%h2c) : (!llvm.ptr) -> i64
    %res2 = func.call @tls_hs_resumed(%h2s) : (!llvm.ptr) -> i64
    %a4 = func.call @chki(%res1, %c1, %c4, %a3) : (i64, i64, i64, i64) -> i64
    %a5 = func.call @chki(%res2, %c1, %c4, %a4) : (i64, i64, i64, i64) -> i64
    %k2 = func.call @keys_match(%c2s, %s2, %c2, %c32) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a6 = func.call @chkb(%k2, %c5, %a5) : (i1, i64, i64) -> i64
    %k3 = func.call @keys_match(%c2s, %s2, %c3, %c32) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a7 = func.call @chkb(%k3, %c6, %a6) : (i1, i64, i64) -> i64
    // A corrupted ticket cannot be opened: full handshake instead.
    %m = llvm.call @memcpy(%bad, %sess, %ssz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %badtk = layout.addr %bad, @tls_session::@ticket : !llvm.ptr
    func.call @flip(%badtk, %c20) : (!llvm.ptr, i64) -> ()
    %cc3 = func.call @client_cfg(%a) : (!llvm.ptr) -> !llvm.ptr
    func.call @tls_config_set_session(%cc3, %bad) : (!llvm.ptr, !llvm.ptr) -> ()
    %c3s = func.call @side_new(%cc3) : (!llvm.ptr) -> !llvm.ptr
    %s3 = func.call @side_new(%sc) : (!llvm.ptr) -> !llvm.ptr
    %r3 = func.call @run(%c3s, %s3) : (!llvm.ptr, !llvm.ptr) -> i64
    %a8 = func.call @chki(%r3, %c0, %c7, %a7) : (i64, i64, i64, i64) -> i64
    %h3c = func.call @hs_of(%c3s) : (!llvm.ptr) -> !llvm.ptr
    %res3 = func.call @tls_hs_resumed(%h3c) : (!llvm.ptr) -> i64
    %a9 = func.call @chki(%res3, %c0, %c8, %a8) : (i64, i64, i64, i64) -> i64
    // A corrupted binder (the last ClientHello byte) is decrypt_error.
    %c4s = func.call @side_new(%cc2) : (!llvm.ptr) -> !llvm.ptr
    %s4 = func.call @side_new(%sc) : (!llvm.ptr) -> !llvm.ptr
    %h4c = func.call @hs_of(%c4s) : (!llvm.ptr) -> !llvm.ptr
    %h4s = func.call @hs_of(%s4) : (!llvm.ptr) -> !llvm.ptr
    %st1 = func.call @tls_hs_start(%h4s) : (!llvm.ptr) -> i64
    %st2 = func.call @tls_hs_start(%h4c) : (!llvm.ptr) -> i64
    %chlen = layout.load %c4s, @tls_test_side::@queued[%c0] : !llvm.ptr -> i64
    %chbuf = layout.load %c4s, @tls_test_side::@bufs[%c0] : !llvm.ptr -> !llvm.ptr
    %last = arith.subi %chlen, %c1 : i64
    func.call @flip(%chbuf, %last) : (!llvm.ptr, i64) -> ()
    %d = func.call @deliver(%c4s, %s4, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a10 = func.call @chki(%d, %edecr, %c9, %a9) : (i64, i64, i64, i64) -> i64
    %stt = arith.ori %st1, %st2 : i64
    %a11 = func.call @chki(%stt, %c0, %c10, %a10) : (i64, i64, i64, i64) -> i64
    func.call @side_free(%c) : (!llvm.ptr) -> ()
    func.call @side_free(%s) : (!llvm.ptr) -> ()
    func.call @side_free(%c2s) : (!llvm.ptr) -> ()
    func.call @side_free(%s2) : (!llvm.ptr) -> ()
    func.call @side_free(%c3s) : (!llvm.ptr) -> ()
    func.call @side_free(%s3) : (!llvm.ptr) -> ()
    func.call @side_free(%c4s) : (!llvm.ptr) -> ()
    func.call @side_free(%s4) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cc) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cc2) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cc3) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%sc) : (!llvm.ptr) -> ()
    llvm.call @free(%sess) : (!llvm.ptr) -> ()
    llvm.call @free(%bad) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return %a11 : i64
  }

  func.func @test_tls_hs_key_update() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c200 = arith.constant 200 : i64
    %t = arith.constant true
    %a = func.call @anchor() : () -> !llvm.ptr
    %sc = func.call @server_cfg() : () -> !llvm.ptr
    %cc = func.call @client_cfg(%a) : (!llvm.ptr) -> !llvm.ptr
    %c = func.call @side_new(%cc) : (!llvm.ptr) -> !llvm.ptr
    %s = func.call @side_new(%sc) : (!llvm.ptr) -> !llvm.ptr
    %r = func.call @run(%c, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    %a1 = func.call @chki(%r, %c0, %c1, %c0) : (i64, i64, i64, i64) -> i64
    %c64x = arith.constant 64 : i64
    %old = llvm.alloca %c64x x i8 : (i64) -> !llvm.ptr
    %cw = layout.addr %c, @tls_test_side::@wr[%c3] : !llvm.ptr
    %sw = layout.addr %s, @tls_test_side::@wr[%c3] : !llvm.ptr
    %old2 = llvm.getelementptr %old[%c32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m1 = llvm.call @memcpy(%old, %cw, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %m2 = llvm.call @memcpy(%old2, %sw, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // Client updates and requests the server to update too.
    %hc = func.call @hs_of(%c) : (!llvm.ptr) -> !llvm.ptr
    %u = func.call @tls_hs_key_update(%hc, %c1) : (!llvm.ptr, i64) -> i64
    %a2 = func.call @chki(%u, %c0, %c2, %a1) : (i64, i64, i64, i64) -> i64
    %p = func.call @pump(%c, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    %a3 = func.call @chki(%p, %c0, %c3, %a2) : (i64, i64, i64, i64) -> i64
    %k = func.call @keys_match(%c, %s, %c3, %c32) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a4 = func.call @chkb(%k, %c4, %a3) : (i1, i64, i64) -> i64
    %sc1 = func.call @same(%old, %cw, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %sc2 = func.call @same(%old2, %sw, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %ch1 = arith.xori %sc1, %t : i1
    %ch2 = arith.xori %sc2, %t : i1
    %a5 = func.call @chkb(%ch1, %c5, %a4) : (i1, i64, i64) -> i64
    %a6 = func.call @chkb(%ch2, %c5, %a5) : (i1, i64, i64) -> i64
    // Server updates its own direction only.
    %m3 = llvm.call @memcpy(%old, %cw, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %m4 = llvm.call @memcpy(%old2, %sw, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %hsv = func.call @hs_of(%s) : (!llvm.ptr) -> !llvm.ptr
    %u2 = func.call @tls_hs_key_update(%hsv, %c0) : (!llvm.ptr, i64) -> i64
    %p2 = func.call @pump(%c, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    %up = arith.ori %u2, %p2 : i64
    %a7 = func.call @chki(%up, %c0, %c6, %a6) : (i64, i64, i64, i64) -> i64
    %k2 = func.call @keys_match(%c, %s, %c3, %c32) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a8 = func.call @chkb(%k2, %c7, %a7) : (i1, i64, i64) -> i64
    %sc3 = func.call @same(%old, %cw, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %sc4 = func.call @same(%old2, %sw, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %ch4 = arith.xori %sc4, %t : i1
    %okk = arith.andi %sc3, %ch4 : i1
    %a9 = func.call @chkb(%okk, %c8, %a8) : (i1, i64, i64) -> i64
    func.call @side_free(%c) : (!llvm.ptr) -> ()
    func.call @side_free(%s) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cc) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%sc) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return %a9 : i64
  }

  func.func @test_tls_config_snapshot() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c25 = arith.constant 25 : i64
    %ctxa = llvm.mlir.addressof @ectx_a : !llvm.ptr
    %sc = func.call @tls_config_new(%c1) : (i64) -> !llvm.ptr
    %g0 = func.call @tls_config_gen(%sc) : (!llvm.ptr) -> i64
    %r = func.call @tls_config_set_early_data(%sc, %c1, %ctxa, %c25) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %g1 = func.call @tls_config_gen(%sc) : (!llvm.ptr) -> i64
    %moved = arith.cmpi ne, %g1, %g0 : i64
    %a1 = func.call @chkb(%moved, %c1, %c0) : (i1, i64, i64) -> i64
    %d = func.call @tls_config_dup(%sc) : (!llvm.ptr) -> !llvm.ptr
    %dctx = layout.load %d, @tls_config::@early_ctx : !llvm.ptr -> !llvm.ptr
    %own = llvm.icmp "ne" %dctx, %ctxa : !llvm.ptr
    %eq = func.call @same(%dctx, %ctxa, %c25) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %both = arith.andi %own, %eq : i1
    %a2 = func.call @chkb(%both, %c2, %a1) : (i1, i64, i64) -> i64
    %dg = func.call @tls_config_gen(%d) : (!llvm.ptr) -> i64
    %a3 = func.call @chki(%dg, %g1, %c3, %a2) : (i64, i64, i64, i64) -> i64
    // A second reference: the first free leaves the snapshot (and its
    // context) intact.
    %d2 = func.call @tls_config_ref(%d) : (!llvm.ptr) -> !llvm.ptr
    func.call @tls_config_free(%d) : (!llvm.ptr) -> ()
    %eq2 = func.call @same(%dctx, %ctxa, %c25) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a4 = func.call @chkb(%eq2, %c4, %a3) : (i1, i64, i64) -> i64
    %dg2 = func.call @tls_config_gen(%d2) : (!llvm.ptr) -> i64
    %a5 = func.call @chki(%dg2, %g1, %c5, %a4) : (i64, i64, i64, i64) -> i64
    func.call @tls_config_free(%d2) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%sc) : (!llvm.ptr) -> ()
    return %a5 : i64
  }

  func.func @test_tls_hs_quic() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %einval = arith.constant -22 : i64
    %emiss = arith.constant -365 : i64
    %one = arith.constant 1 : i64
    %pp = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
    %tpc = llvm.mlir.addressof @tp_cli : !llvm.ptr
    %tps = llvm.mlir.addressof @tp_srv : !llvm.ptr
    %a = func.call @anchor() : () -> !llvm.ptr
    %sc = func.call @server_cfg() : () -> !llvm.ptr
    %cc = func.call @client_cfg(%a) : (!llvm.ptr) -> !llvm.ptr
    // A server without QUIC mode does not answer with transport
    // parameters: missing_extension at the client.
    %c = func.call @side_new(%cc) : (!llvm.ptr) -> !llvm.ptr
    func.call @qmode(%c, %tpc, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %s = func.call @side_new(%sc) : (!llvm.ptr) -> !llvm.ptr
    %r0 = func.call @run(%c, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    %a0 = func.call @chki(%r0, %emiss, %c1, %c0) : (i64, i64, i64, i64) -> i64
    %c2s = func.call @side_new(%cc) : (!llvm.ptr) -> !llvm.ptr
    func.call @qmode(%c2s, %tpc, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %s2 = func.call @side_new(%sc) : (!llvm.ptr) -> !llvm.ptr
    func.call @qmode(%s2, %tps, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %r = func.call @run(%c2s, %s2) : (!llvm.ptr, !llvm.ptr) -> i64
    %a1 = func.call @chki(%r, %c0, %c2, %a0) : (i64, i64, i64, i64) -> i64
    %hc = func.call @hs_of(%c2s) : (!llvm.ptr) -> !llvm.ptr
    %hsv = func.call @hs_of(%s2) : (!llvm.ptr) -> !llvm.ptr
    %n1 = func.call @tls_hs_peer_tp(%hc, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %p1 = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %a2 = func.call @chki(%n1, %c16, %c3, %a1) : (i64, i64, i64, i64) -> i64
    %e1 = func.call @same(%p1, %tps, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a3 = func.call @chkb(%e1, %c3, %a2) : (i1, i64, i64) -> i64
    %n2 = func.call @tls_hs_peer_tp(%hsv, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %p2 = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %a4 = func.call @chki(%n2, %c12, %c4, %a3) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @same(%p2, %tpc, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a5 = func.call @chkb(%e2, %c4, %a4) : (i1, i64, i64) -> i64
    %u = func.call @tls_hs_key_update(%hc, %c1) : (!llvm.ptr, i64) -> i64
    %a6 = func.call @chki(%u, %einval, %c5, %a5) : (i64, i64, i64, i64) -> i64
    // A QUIC client offering no ALPN to a server that has a list:
    // no_application_protocol (RFC 9001 §8.1; it used to complete).
    %c6 = arith.constant 6 : i64
    %enoap = arith.constant -376 : i64
    %nal = llvm.mlir.zero : !llvm.ptr
    %ra = func.call @tls_config_set_alpn(%cc, %nal, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %c3s = func.call @side_new(%cc) : (!llvm.ptr) -> !llvm.ptr
    func.call @qmode(%c3s, %tpc, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %s3 = func.call @side_new(%sc) : (!llvm.ptr) -> !llvm.ptr
    func.call @qmode(%s3, %tps, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %r3 = func.call @run(%c3s, %s3) : (!llvm.ptr, !llvm.ptr) -> i64
    %a7 = func.call @chki(%r3, %enoap, %c6, %a6) : (i64, i64, i64, i64) -> i64
    func.call @side_free(%c3s) : (!llvm.ptr) -> ()
    func.call @side_free(%s3) : (!llvm.ptr) -> ()
    func.call @side_free(%c) : (!llvm.ptr) -> ()
    func.call @side_free(%s) : (!llvm.ptr) -> ()
    func.call @side_free(%c2s) : (!llvm.ptr) -> ()
    func.call @side_free(%s2) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cc) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%sc) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return %a7 : i64
  }

  //===-- early data (0-RTT) --------------------------------------------===//

  // One QUIC-mode connection as net/quic makes it: both handshakes in QUIC
  // mode (tls_hs_set_quic), the server side on a reference to the shared
  // configuration sc (tls_config_ref, as connections share the endpoint's
  // snapshot).  out = {client side, server side, that reference}; returns
  // run's verdict.
  func.func private @quic_pair(%sc: !llvm.ptr, %cc: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %d = func.call @tls_config_ref(%sc) : (!llvm.ptr) -> !llvm.ptr
    %tps = llvm.mlir.addressof @tp_srv : !llvm.ptr
    %tpc = llvm.mlir.addressof @tp_cli : !llvm.ptr
    %c = func.call @side_new(%cc) : (!llvm.ptr) -> !llvm.ptr
    func.call @qmode(%c, %tpc, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %s = func.call @side_new(%d) : (!llvm.ptr) -> !llvm.ptr
    func.call @qmode(%s, %tps, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    layout.store %c, %out, @tls_test_pair::@sides[%c0] : !llvm.ptr, !llvm.ptr
    layout.store %s, %out, @tls_test_pair::@sides[%c1] : !llvm.ptr, !llvm.ptr
    layout.store %d, %out, @tls_test_pair::@cfg : !llvm.ptr, !llvm.ptr
    %r = func.call @run(%c, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func private @pair_free(%out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c = layout.load %out, @tls_test_pair::@sides[%c0] : !llvm.ptr -> !llvm.ptr
    %s = layout.load %out, @tls_test_pair::@sides[%c1] : !llvm.ptr -> !llvm.ptr
    %d = layout.load %out, @tls_test_pair::@cfg : !llvm.ptr -> !llvm.ptr
    func.call @side_free(%c) : (!llvm.ptr) -> ()
    func.call @side_free(%s) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%d) : (!llvm.ptr) -> ()
    return
  }

  // Handshake of side k (0 client, 1 server) of a pair.
  func.func private @pair_hs(%out: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %side = layout.load %out, @tls_test_pair::@sides[%k] : !llvm.ptr -> !llvm.ptr
    %hs = func.call @hs_of(%side) : (!llvm.ptr) -> !llvm.ptr
    return %hs : !llvm.ptr
  }

  // acc, or code when acc is still 0 and either side's tls_hs_early or
  // tls_hs_resumed differs from want / wres.
  func.func private @chk_early(%out: !llvm.ptr, %want: i64, %wres: i64, %code: i64, %acc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %hc = func.call @pair_hs(%out, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %hsv = func.call @pair_hs(%out, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %ec = func.call @tls_hs_early(%hc) : (!llvm.ptr) -> i64
    %es = func.call @tls_hs_early(%hsv) : (!llvm.ptr) -> i64
    %rc = func.call @tls_hs_resumed(%hc) : (!llvm.ptr) -> i64
    %rs = func.call @tls_hs_resumed(%hsv) : (!llvm.ptr) -> i64
    %a1 = func.call @chki(%ec, %want, %code, %acc) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @chki(%es, %want, %code, %a1) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @chki(%rc, %wres, %code, %a2) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @chki(%rs, %wres, %code, %a3) : (i64, i64, i64, i64) -> i64
    return %a4 : i64
  }

  // The client's level-1 write secret (32 bytes) was installed, and the
  // server installed the same one for reading when accepted (else none).
  func.func private @early_keys(%out: !llvm.ptr, %accepted: i1) -> i1 {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %c = layout.load %out, @tls_test_pair::@sides[%c0] : !llvm.ptr -> !llvm.ptr
    %s = layout.load %out, @tls_test_pair::@sides[%c1] : !llvm.ptr -> !llvm.ptr
    %cw = layout.addr %c, @tls_test_side::@wr[%c1] : !llvm.ptr
    %sr = layout.addr %s, @tls_test_side::@rd[%c1] : !llvm.ptr
    %cw0 = llvm.load %cw : !llvm.ptr -> i64
    %sr0 = llvm.load %sr : !llvm.ptr -> i64
    %wrote = arith.cmpi ne, %cw0, %c0 : i64
    %none = arith.cmpi eq, %sr0, %c0 : i64
    %eq = func.call @same(%cw, %sr, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %read = arith.select %accepted, %eq, %none : i1
    %r = arith.andi %wrote, %read : i1
    return %r : i1
  }

  // Client configuration offering session sess (null = none), with early
  // data on when on != 0 (quic_pair puts its handshakes in QUIC mode).
  func.func private @early_client(%a: !llvm.ptr, %sess: !llvm.ptr, %on: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cc = func.call @client_cfg(%a) : (!llvm.ptr) -> !llvm.ptr
    %en = arith.cmpi ne, %on, %c0 : i64
    scf.if %en {
      %r = func.call @tls_config_set_early_data(%cc, %on, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    }
    func.call @tls_config_set_session(%cc, %sess) : (!llvm.ptr, !llvm.ptr) -> ()
    return %cc : !llvm.ptr
  }

  // Server template with early data bound to ctx (25 bytes); QUIC mode is
  // per handshake (quic_pair).
  func.func private @early_server(%ctx: !llvm.ptr) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c25 = arith.constant 25 : i64
    %sc = func.call @server_cfg() : () -> !llvm.ptr
    %r = func.call @tls_config_set_early_data(%sc, %c1, %ctx, %c25) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %sc : !llvm.ptr
  }

  // A full QUIC-mode handshake whose ticket lands in sess (1400 bytes);
  // returns 0 or code.
  func.func private @early_ticket(%sc: !llvm.ptr, %cc: !llvm.ptr, %sess: !llvm.ptr, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %outsz = layout.size @tls_test_pair
    %out = llvm.alloca %outsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %r = func.call @quic_pair(%sc, %cc, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %a1 = func.call @chki(%r, %c0, %code, %c0) : (i64, i64, i64, i64) -> i64
    %hc = func.call @pair_hs(%out, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %g = func.call @tls_hs_session(%hc, %sess) : (!llvm.ptr, !llvm.ptr) -> i64
    %a2 = func.call @chki(%g, %c0, %code, %a1) : (i64, i64, i64, i64) -> i64
    func.call @pair_free(%out) : (!llvm.ptr) -> ()
    return %a2 : i64
  }

  func.func @test_tls_hs_early_accept() -> i64 attributes {test.pure} {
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
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %c25 = arith.constant 25 : i64
    %c32 = arith.constant 32 : i64
    %ssz = layout.size @tls_session
    %einval = arith.constant -22 : i64
    %quicmax = arith.constant 4294967295 : i64
    %t = arith.constant true
    %f = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %pp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %out1sz = layout.size @tls_test_pair
    %out1 = llvm.alloca %out1sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %out2sz = layout.size @tls_test_pair
    %out2 = llvm.alloca %out2sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %out3sz = layout.size @tls_test_pair
    %out3 = llvm.alloca %out3sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ctxa = llvm.mlir.addressof @ectx_a : !llvm.ptr
    %tps = llvm.mlir.addressof @tp_srv : !llvm.ptr
    %a = func.call @anchor() : () -> !llvm.ptr
    %sess = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    // Template configuration and argument checks.
    %sc = func.call @server_cfg() : () -> !llvm.ptr
    %r0 = func.call @tls_config_set_early_data(%sc, %c1, %ctxa, %c25) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a0 = func.call @chki(%r0, %c0, %c1, %c0) : (i64, i64, i64, i64) -> i64
    %rb1 = func.call @tls_config_set_early_data(%sc, %c2, %ctxa, %c25) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a0b = func.call @chki(%rb1, %einval, %c1, %a0) : (i64, i64, i64, i64) -> i64
    %rb2 = func.call @tls_config_set_early_data(%sc, %c1, %null, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a0c = func.call @chki(%rb2, %einval, %c1, %a0b) : (i64, i64, i64, i64) -> i64
    // Full handshake: a ticket allowing early data, the server's transport
    // parameters kept with it.
    %cc = func.call @early_client(%a, %null, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %r1 = func.call @quic_pair(%sc, %cc, %out1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %a1 = func.call @chki(%r1, %c0, %c2, %a0c) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @chk_early(%out1, %c0, %c0, %c3, %a1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %hc1 = func.call @pair_hs(%out1, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %g = func.call @tls_hs_session(%hc1, %sess) : (!llvm.ptr, !llvm.ptr) -> i64
    %a3 = func.call @chki(%g, %c0, %c4, %a2) : (i64, i64, i64, i64) -> i64
    %me = func.call @tls_session_early(%sess) : (!llvm.ptr) -> i64
    %a4 = func.call @chki(%me, %quicmax, %c5, %a3) : (i64, i64, i64, i64) -> i64
    %tn = func.call @tls_session_tp(%sess, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %tpp = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %a5 = func.call @chki(%tn, %c16, %c6, %a4) : (i64, i64, i64, i64) -> i64
    %tsame = func.call @same(%tpp, %tps, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a6 = func.call @chkb(%tsame, %c6, %a5) : (i1, i64, i64) -> i64
    // Early data off on the client: resumption without an offer.
    %coff = func.call @early_client(%a, %sess, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %r2 = func.call @quic_pair(%sc, %coff, %out2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %a7 = func.call @chki(%r2, %c0, %c7, %a6) : (i64, i64, i64, i64) -> i64
    %a8 = func.call @chk_early(%out2, %c0, %c1, %c8, %a7) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    // Early data on: accepted, the same 0-RTT secret on both sides.
    %con = func.call @early_client(%a, %sess, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %r3 = func.call @quic_pair(%sc, %con, %out3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %a9 = func.call @chki(%r3, %c0, %c9, %a8) : (i64, i64, i64, i64) -> i64
    %a10 = func.call @chk_early(%out3, %c2, %c1, %c10, %a9) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ek = func.call @early_keys(%out3, %t) : (!llvm.ptr, i1) -> i1
    %a11 = func.call @chkb(%ek, %c11, %a10) : (i1, i64, i64) -> i64
    %c3s = layout.load %out3, @tls_test_pair::@sides[%c0] : !llvm.ptr -> !llvm.ptr
    %s3s = layout.load %out3, @tls_test_pair::@sides[%c1] : !llvm.ptr -> !llvm.ptr
    %k2 = func.call @keys_match(%c3s, %s3s, %c2, %c32) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %k3 = func.call @keys_match(%c3s, %s3s, %c3, %c32) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %k23 = arith.andi %k2, %k3 : i1
    %c12 = arith.constant 12 : i64
    %a12 = func.call @chkb(%k23, %c12, %a11) : (i1, i64, i64) -> i64
    // Without an offer the client installs no 0-RTT keys either.
    %c2s = layout.load %out2, @tls_test_pair::@sides[%c0] : !llvm.ptr -> !llvm.ptr
    %cwp = layout.addr %c2s, @tls_test_side::@wr[%c1] : !llvm.ptr
    %cw = llvm.load %cwp : !llvm.ptr -> i64
    %c13 = arith.constant 13 : i64
    %a13 = func.call @chki(%cw, %c0, %c13, %a12) : (i64, i64, i64, i64) -> i64
    // The offering client exposes the remembered transport parameters.
    %hc2 = func.call @pair_hs(%out2, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %hc3 = func.call @pair_hs(%out3, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %c14 = arith.constant 14 : i64
    %et2 = func.call @tls_hs_early_tp(%hc2, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %a14 = func.call @chki(%et2, %c0, %c14, %a13) : (i64, i64, i64, i64) -> i64
    %et3 = func.call @tls_hs_early_tp(%hc3, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %etp = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %a15 = func.call @chki(%et3, %c16, %c14, %a14) : (i64, i64, i64, i64) -> i64
    %esame = func.call @same(%etp, %tps, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a16 = func.call @chkb(%esame, %c14, %a15) : (i1, i64, i64) -> i64
    func.call @pair_free(%out1) : (!llvm.ptr) -> ()
    func.call @pair_free(%out2) : (!llvm.ptr) -> ()
    func.call @pair_free(%out3) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cc) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%coff) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%con) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%sc) : (!llvm.ptr) -> ()
    llvm.call @free(%sess) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return %a16 : i64
  }

  func.func @test_tls_hs_early_replay() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %ssz = layout.size @tls_session
    %t = arith.constant true
    %f = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %out1sz = layout.size @tls_test_pair
    %out1 = llvm.alloca %out1sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %out2sz = layout.size @tls_test_pair
    %out2 = llvm.alloca %out2sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ctxa = llvm.mlir.addressof @ectx_a : !llvm.ptr
    %a = func.call @anchor() : () -> !llvm.ptr
    %sess = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %sc = func.call @early_server(%ctxa) : (!llvm.ptr) -> !llvm.ptr
    %cc = func.call @early_client(%a, %null, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %a1 = func.call @early_ticket(%sc, %cc, %sess, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %con = func.call @early_client(%a, %sess, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // First use, then a replay through another copy of the template.
    %r1 = func.call @quic_pair(%sc, %con, %out1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %a2 = func.call @chki(%r1, %c0, %c2, %a1) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @chk_early(%out1, %c2, %c1, %c3, %a2) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %r2 = func.call @quic_pair(%sc, %con, %out2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %a4 = func.call @chki(%r2, %c0, %c4, %a3) : (i64, i64, i64, i64) -> i64
    %a5 = func.call @chk_early(%out2, %c3, %c1, %c5, %a4) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %k1 = func.call @early_keys(%out1, %t) : (!llvm.ptr, i1) -> i1
    %k2 = func.call @early_keys(%out2, %f) : (!llvm.ptr, i1) -> i1
    %kk = arith.andi %k1, %k2 : i1
    %a6 = func.call @chkb(%kk, %c6, %a5) : (i1, i64, i64) -> i64
    func.call @pair_free(%out1) : (!llvm.ptr) -> ()
    func.call @pair_free(%out2) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cc) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%con) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%sc) : (!llvm.ptr) -> ()
    llvm.call @free(%sess) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return %a6 : i64
  }

  // Resumes sess (QUIC, early data on) against template sc; returns 0 or
  // code when the run fails or the early data verdict / resumption differ
  // from want / 1.
  func.func private @early_resume(%sc: !llvm.ptr, %a: !llvm.ptr, %sess: !llvm.ptr, %want: i64, %code: i64, %acc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %outsz = layout.size @tls_test_pair
    %out = llvm.alloca %outsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cc = func.call @early_client(%a, %sess, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %r = func.call @quic_pair(%sc, %cc, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %a1 = func.call @chki(%r, %c0, %code, %acc) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @chk_early(%out, %want, %c1, %code, %a1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    func.call @pair_free(%out) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cc) : (!llvm.ptr) -> ()
    return %a2 : i64
  }

  func.func @test_tls_hs_early_mismatch() -> i64 attributes {test.pure} {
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
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c25 = arith.constant 25 : i64
    %ssz = layout.size @tls_session
    %s20 = arith.constant 20000000000 : i64
    %s5 = arith.constant 5000000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ctxa = llvm.mlir.addressof @ectx_a : !llvm.ptr
    %ctxb = llvm.mlir.addressof @ectx_b : !llvm.ptr
    %h11 = llvm.mlir.addressof @alpn_h11 : !llvm.ptr
    %a = func.call @anchor() : () -> !llvm.ptr
    %s1 = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %s2 = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %s3 = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %s4 = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %sc = func.call @early_server(%ctxa) : (!llvm.ptr) -> !llvm.ptr
    // ALPN: the ticket is bound to http/1.1; the resumed connection
    // negotiates h2 (the server's preference), so early data is refused
    // although the client may offer it (http/1.1 is in its list).
    %cc1 = func.call @early_client(%a, %null, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %ra = func.call @tls_config_set_alpn(%cc1, %h11, %c9) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a0 = func.call @chki(%ra, %c0, %c1, %c0) : (i64, i64, i64, i64) -> i64
    %t1 = func.call @early_ticket(%sc, %cc1, %s1, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %a1 = func.call @chki(%t1, %c0, %c1, %a0) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @early_resume(%sc, %a, %s1, %c3, %c2, %a1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    // ctx: another application/transport context refuses early data; the
    // refused attempt leaves the ticket unused, so it is accepted once the
    // context is back.
    %cc2 = func.call @early_client(%a, %null, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %t2 = func.call @early_ticket(%sc, %cc2, %s2, %c3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %a3 = func.call @chki(%t2, %c0, %c3, %a2) : (i64, i64, i64, i64) -> i64
    %rb = func.call @tls_config_set_early_data(%sc, %c1, %ctxb, %c25) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a4 = func.call @chki(%rb, %c0, %c4, %a3) : (i64, i64, i64, i64) -> i64
    %a5 = func.call @early_resume(%sc, %a, %s2, %c3, %c5, %a4) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %rc = func.call @tls_config_set_early_data(%sc, %c1, %ctxa, %c25) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a6 = func.call @chki(%rc, %c0, %c6, %a5) : (i64, i64, i64, i64) -> i64
    %a7 = func.call @early_resume(%sc, %a, %s2, %c2, %c7, %a6) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    // Ticket age (§8.3): received 20 s earlier than it was is refused,
    // 5 s is inside the window.
    %cc3 = func.call @early_client(%a, %null, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %t3 = func.call @early_ticket(%sc, %cc3, %s3, %c8) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %a8 = func.call @chki(%t3, %c0, %c8, %a7) : (i64, i64, i64, i64) -> i64
    %m = llvm.call @memcpy(%s4, %s3, %ssz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %recv = layout.load %s3, @tls_session::@received_ns : !llvm.ptr -> i64
    %stale = arith.subi %recv, %s20 : i64
    %slight = arith.subi %recv, %s5 : i64
    layout.store %stale, %s3, @tls_session::@received_ns : i64, !llvm.ptr
    layout.store %slight, %s4, @tls_session::@received_ns : i64, !llvm.ptr
    %a9 = func.call @early_resume(%sc, %a, %s3, %c3, %c9, %a8) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %a10 = func.call @early_resume(%sc, %a, %s4, %c2, %c10, %a9) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    func.call @tls_config_free(%cc1) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cc2) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cc3) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%sc) : (!llvm.ptr) -> ()
    llvm.call @free(%s1) : (!llvm.ptr) -> ()
    llvm.call @free(%s2) : (!llvm.ptr) -> ()
    llvm.call @free(%s3) : (!llvm.ptr) -> ()
    llvm.call @free(%s4) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return %a10 : i64
  }

  func.func @test_tls_hs_early_hrr() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %ssz = layout.size @tls_session
    %gxv = arith.constant 29 : i64
    %f = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %outsz = layout.size @tls_test_pair
    %out = llvm.alloca %outsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ctxa = llvm.mlir.addressof @ectx_a : !llvm.ptr
    %gx = llvm.mlir.addressof @g_x : !llvm.ptr
    %ghx = llvm.mlir.addressof @g_hyb_x : !llvm.ptr
    %a = func.call @anchor() : () -> !llvm.ptr
    %sess = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    // The server takes X25519 only; the first client shares both groups.
    %sc = func.call @early_server(%ctxa) : (!llvm.ptr) -> !llvm.ptr
    %g1 = func.call @tls_config_set_groups(%sc, %gx, %c1, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %a0 = func.call @chki(%g1, %c0, %c1, %c0) : (i64, i64, i64, i64) -> i64
    %cc = func.call @early_client(%a, %null, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %t = func.call @early_ticket(%sc, %cc, %sess, %c2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %a1 = func.call @chki(%t, %c0, %c2, %a0) : (i64, i64, i64, i64) -> i64
    // The resuming client shares X25519MLKEM768 only: HelloRetryRequest.
    %con = func.call @early_client(%a, %sess, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %g2 = func.call @tls_config_set_groups(%con, %ghx, %c2, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %a2 = func.call @chki(%g2, %c0, %c3, %a1) : (i64, i64, i64, i64) -> i64
    %r = func.call @quic_pair(%sc, %con, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %a3 = func.call @chki(%r, %c0, %c3, %a2) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @chk_early(%out, %c3, %c1, %c4, %a3) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %hc = func.call @pair_hs(%out, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %grp = func.call @tls_hs_group(%hc) : (!llvm.ptr) -> i64
    %a5 = func.call @chki(%grp, %gxv, %c5, %a4) : (i64, i64, i64, i64) -> i64
    %k = func.call @early_keys(%out, %f) : (!llvm.ptr, i1) -> i1
    %a6 = func.call @chkb(%k, %c6, %a5) : (i1, i64, i64) -> i64
    func.call @pair_free(%out) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cc) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%con) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%sc) : (!llvm.ptr) -> ()
    llvm.call @free(%sess) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return %a6 : i64
  }

  func.func @test_tls_hs_early_nst() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c30 = arith.constant 30 : i64
    %c38 = arith.constant 38 : i64
    %ssz = layout.size @tls_session
    %small = arith.constant 16384 : i64
    %quicmax = arith.constant 4294967295 : i64
    %eill = arith.constant -303 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %out1sz = layout.size @tls_test_pair
    %out1 = llvm.alloca %out1sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %out2sz = layout.size @tls_test_pair
    %out2 = llvm.alloca %out2sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %nsmall = llvm.mlir.addressof @nst_small : !llvm.ptr
    %nmax = llvm.mlir.addressof @nst_max : !llvm.ptr
    %ndup = llvm.mlir.addressof @nst_dup : !llvm.ptr
    %a = func.call @anchor() : () -> !llvm.ptr
    %sess = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %sc = func.call @server_cfg() : () -> !llvm.ptr
    // QUIC: 0xffffffff is kept, anything else is PROTOCOL_VIOLATION
    // (illegal_parameter).
    %cc = func.call @early_client(%a, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %r1 = func.call @quic_pair(%sc, %cc, %out1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %a1 = func.call @chki(%r1, %c0, %c1, %c0) : (i64, i64, i64, i64) -> i64
    %hc1 = func.call @pair_hs(%out1, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %i1 = func.call @tls_hs_input(%hc1, %c3, %nmax, %c30) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a2 = func.call @chki(%i1, %c0, %c2, %a1) : (i64, i64, i64, i64) -> i64
    %g1 = func.call @tls_hs_session(%hc1, %sess) : (!llvm.ptr, !llvm.ptr) -> i64
    %e1 = func.call @tls_session_early(%sess) : (!llvm.ptr) -> i64
    %t1 = func.call @tls_session_tp(%sess, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %a3 = func.call @chki(%g1, %c0, %c3, %a2) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @chki(%e1, %quicmax, %c3, %a3) : (i64, i64, i64, i64) -> i64
    %a5 = func.call @chki(%t1, %c16, %c3, %a4) : (i64, i64, i64, i64) -> i64
    %i2 = func.call @tls_hs_input(%hc1, %c3, %nsmall, %c30) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a6 = func.call @chki(%i2, %eill, %c4, %a5) : (i64, i64, i64, i64) -> i64
    %r2 = func.call @quic_pair(%sc, %cc, %out2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %hc2 = func.call @pair_hs(%out2, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %i3 = func.call @tls_hs_input(%hc2, %c3, %ndup, %c38) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a7 = func.call @chki(%r2, %c0, %c5, %a6) : (i64, i64, i64, i64) -> i64
    %a8 = func.call @chki(%i3, %eill, %c5, %a7) : (i64, i64, i64, i64) -> i64
    // Over a byte stream the size is kept as sent.
    %cs = func.call @client_cfg(%a) : (!llvm.ptr) -> !llvm.ptr
    %c = func.call @side_new(%cs) : (!llvm.ptr) -> !llvm.ptr
    %s = func.call @side_new(%sc) : (!llvm.ptr) -> !llvm.ptr
    %r3 = func.call @run(%c, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    %a9 = func.call @chki(%r3, %c0, %c6, %a8) : (i64, i64, i64, i64) -> i64
    %hc3 = func.call @hs_of(%c) : (!llvm.ptr) -> !llvm.ptr
    %i4 = func.call @tls_hs_input(%hc3, %c3, %nsmall, %c30) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %g2 = func.call @tls_hs_session(%hc3, %sess) : (!llvm.ptr, !llvm.ptr) -> i64
    %e2 = func.call @tls_session_early(%sess) : (!llvm.ptr) -> i64
    %t2 = func.call @tls_session_tp(%sess, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %i4g = arith.ori %i4, %g2 : i64
    %a10 = func.call @chki(%i4g, %c0, %c7, %a9) : (i64, i64, i64, i64) -> i64
    %a11 = func.call @chki(%e2, %small, %c7, %a10) : (i64, i64, i64, i64) -> i64
    %a12 = func.call @chki(%t2, %c0, %c7, %a11) : (i64, i64, i64, i64) -> i64
    func.call @pair_free(%out1) : (!llvm.ptr) -> ()
    func.call @pair_free(%out2) : (!llvm.ptr) -> ()
    func.call @side_free(%c) : (!llvm.ptr) -> ()
    func.call @side_free(%s) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cc) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cs) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%sc) : (!llvm.ptr) -> ()
    llvm.call @free(%sess) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return %a12 : i64
  }

  // Server flight delivered with byte `back` bytes from its end flipped,
  // the client trusting ntrust (0 or 1) anchors; returns the client's
  // verdict.
  func.func private @tamper_case(%back: i64, %ntrust: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %a = func.call @anchor() : () -> !llvm.ptr
    %sc = func.call @server_cfg() : () -> !llvm.ptr
    %cc = func.call @client_cfg(%a) : (!llvm.ptr) -> !llvm.ptr
    func.call @tls_config_set_trust(%cc, %a, %ntrust) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %s1 = llvm.mlir.addressof @s_1301 : !llvm.ptr
    %rs = func.call @tls_config_set_suites(%cc, %s1, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %c = func.call @side_new(%cc) : (!llvm.ptr) -> !llvm.ptr
    %s = func.call @side_new(%sc) : (!llvm.ptr) -> !llvm.ptr
    %hc = func.call @hs_of(%c) : (!llvm.ptr) -> !llvm.ptr
    %hsv = func.call @hs_of(%s) : (!llvm.ptr) -> !llvm.ptr
    %r1 = func.call @tls_hs_start(%hsv) : (!llvm.ptr) -> i64
    %r2 = func.call @tls_hs_start(%hc) : (!llvm.ptr) -> i64
    %d1 = func.call @deliver(%c, %s, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %d2 = func.call @deliver(%s, %c, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %len = layout.load %s, @tls_test_side::@queued[%c1] : !llvm.ptr -> i64
    %buf = layout.load %s, @tls_test_side::@bufs[%c1] : !llvm.ptr -> !llvm.ptr
    %pos = arith.subi %len, %back : i64
    func.call @flip(%buf, %pos) : (!llvm.ptr, i64) -> ()
    %d3 = func.call @deliver(%s, %c, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    func.call @side_free(%c) : (!llvm.ptr) -> ()
    func.call @side_free(%s) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cc) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%sc) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return %d3 : i64
  }

  // Client configuration variant (0 no anchors, 1 wrong host, 2 clock in
  // 2040) against the normal server; returns the handshake result.
  func.func private @client_case(%variant: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c13 = arith.constant 13 : i64
    %later = arith.constant 2208988800 : i64
    %a = func.call @anchor() : () -> !llvm.ptr
    %sc = func.call @server_cfg() : () -> !llvm.ptr
    %cc = func.call @client_cfg(%a) : (!llvm.ptr) -> !llvm.ptr
    %v0 = arith.cmpi eq, %variant, %c0 : i64
    %v1 = arith.cmpi eq, %variant, %c1 : i64
    scf.if %v0 {
      func.call @tls_config_set_trust(%cc, %a, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    } else {
      scf.if %v1 {
        %n = llvm.mlir.addressof @name_bad : !llvm.ptr
        %r = func.call @tls_config_set_server_name(%cc, %n, %c13) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      } else {
        func.call @tls_config_set_time(%cc, %later) : (!llvm.ptr, i64) -> ()
      }
    }
    %c = func.call @side_new(%cc) : (!llvm.ptr) -> !llvm.ptr
    %s = func.call @side_new(%sc) : (!llvm.ptr) -> !llvm.ptr
    %r = func.call @run(%c, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    func.call @side_free(%c) : (!llvm.ptr) -> ()
    func.call @side_free(%s) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cc) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%sc) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_tls_hs_failures() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c46 = arith.constant 46 : i64
    %edecr = arith.constant -307 : i64
    %eca = arith.constant -516 : i64
    %ehost = arith.constant -519 : i64
    %eexp = arith.constant -514 : i64
    // Last byte of the server Finished verify_data.
    %r1 = func.call @tamper_case(%c1, %c1) : (i64, i64) -> i64
    %a1 = func.call @chki(%r1, %edecr, %c1, %c0) : (i64, i64, i64, i64) -> i64
    // A byte inside the CertificateVerify signature (Finished is 36 bytes
    // with SHA-256); the signature is checked with the chain (both are in
    // one flight) and reported at the CertificateVerify.
    %r2 = func.call @tamper_case(%c46, %c1) : (i64, i64) -> i64
    %a2 = func.call @chki(%r2, %edecr, %c2, %a1) : (i64, i64, i64, i64) -> i64
    %r3 = func.call @client_case(%c0) : (i64) -> i64
    %a3 = func.call @chki(%r3, %eca, %c3, %a2) : (i64, i64, i64, i64) -> i64
    %r4 = func.call @client_case(%c1) : (i64) -> i64
    %a4 = func.call @chki(%r4, %ehost, %c4, %a3) : (i64, i64, i64, i64) -> i64
    %r5 = func.call @client_case(%c2) : (i64) -> i64
    %a5 = func.call @chki(%r5, %eexp, %c5, %a4) : (i64, i64, i64, i64) -> i64
    // An unknown CA and a bad CertificateVerify signature in one flight:
    // the chain's error comes first, as in the serial order.
    %r6 = func.call @tamper_case(%c46, %c0) : (i64, i64) -> i64
    %c6 = arith.constant 6 : i64
    %a6 = func.call @chki(%r6, %eca, %c6, %a5) : (i64, i64, i64, i64) -> i64
    return %a6 : i64
  }

  // CertificateVerify signature schemes (tls_cv_verify), with signatures
  // made on the host by Python `cryptography` over 64 spaces || "TLS 1.3,
  // server CertificateVerify" || 0 || SHA-2("ring0 tls cv test") (SHA-256
  // for cv_content, SHA-384 / SHA-512 for cv_content384 / cv_content512):
  // ecdsa_secp256r1_sha256 with the fixture intermediate's P-256 key,
  // rsa_pss_rsae_sha256 (salt 32) with ww_leaf_rsa's RSA-2048 key (also
  // accepted as rsa_pss_pss_sha256 for an RSASSA-PSS key),
  // ecdsa_secp384r1_sha384 with ww_leaf_p384's key, ecdsa_secp521r1_sha512
  // with ww_root_p521's key.  Rejections: altered content or a different
  // hash (decrypt_error -307), scheme/key mismatches including
  // rsa_pkcs1_sha256 and the P-256 scheme on a P-384 key
  // (illegal_parameter -303), a malformed RSA key (unsupported_certificate
  // -299).  Returns the number of the first failing case.
  func.func @test_tls_cv_signatures() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c100 = arith.constant 100 : i64
    %c130 = arith.constant 130 : i64
    %src = llvm.mlir.addressof @cv_content : !llvm.ptr
    %copy = llvm.call @alloc_zeroed(%c130) : (i64) -> !llvm.ptr
    %m = llvm.call @memcpy(%copy, %src, %c130) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    func.call @flip(%copy, %c100) : (!llvm.ptr, i64) -> ()
    %pub1 = llvm.mlir.addressof @cv_pub : !llvm.ptr
    %ct1 = llvm.mlir.addressof @cv_content : !llvm.ptr
    %sig1 = llvm.mlir.addressof @cv_sig : !llvm.ptr
    %alg1 = arith.constant 1027 : i64
    %ka1 = arith.constant 2 : i64
    %pl1 = arith.constant 65 : i64
    %cl1 = arith.constant 130 : i64
    %sl1 = arith.constant 71 : i64
    %want1 = arith.constant 0 : i64
    %code1 = arith.constant 1 : i64
    %r1 = func.call @tls_cv_verify(%alg1, %ka1, %pub1, %pl1, %ct1, %cl1, %sig1, %sl1) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a1 = func.call @chki(%r1, %want1, %code1, %c0) : (i64, i64, i64, i64) -> i64
    %pub2 = llvm.mlir.addressof @cv_pub : !llvm.ptr
    %sig2 = llvm.mlir.addressof @cv_sig : !llvm.ptr
    %alg2 = arith.constant 1027 : i64
    %ka2 = arith.constant 2 : i64
    %pl2 = arith.constant 65 : i64
    %cl2 = arith.constant 130 : i64
    %sl2 = arith.constant 71 : i64
    %want2 = arith.constant -307 : i64
    %code2 = arith.constant 2 : i64
    %r2 = func.call @tls_cv_verify(%alg2, %ka2, %pub2, %pl2, %copy, %cl2, %sig2, %sl2) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a2 = func.call @chki(%r2, %want2, %code2, %a1) : (i64, i64, i64, i64) -> i64
    %pub3 = llvm.mlir.addressof @cv_pub : !llvm.ptr
    %ct3 = llvm.mlir.addressof @cv_content : !llvm.ptr
    %sig3 = llvm.mlir.addressof @cv_sig : !llvm.ptr
    %alg3 = arith.constant 2055 : i64
    %ka3 = arith.constant 2 : i64
    %pl3 = arith.constant 65 : i64
    %cl3 = arith.constant 130 : i64
    %sl3 = arith.constant 71 : i64
    %want3 = arith.constant -303 : i64
    %code3 = arith.constant 3 : i64
    %r3 = func.call @tls_cv_verify(%alg3, %ka3, %pub3, %pl3, %ct3, %cl3, %sig3, %sl3) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a3 = func.call @chki(%r3, %want3, %code3, %a2) : (i64, i64, i64, i64) -> i64
    %pub4 = llvm.mlir.addressof @cv_pub : !llvm.ptr
    %ct4 = llvm.mlir.addressof @cv_content : !llvm.ptr
    %sig4 = llvm.mlir.addressof @cv_sig : !llvm.ptr
    %alg4 = arith.constant 1027 : i64
    %ka4 = arith.constant 1 : i64
    %pl4 = arith.constant 65 : i64
    %cl4 = arith.constant 130 : i64
    %sl4 = arith.constant 71 : i64
    %want4 = arith.constant -303 : i64
    %code4 = arith.constant 4 : i64
    %r4 = func.call @tls_cv_verify(%alg4, %ka4, %pub4, %pl4, %ct4, %cl4, %sig4, %sl4) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a4 = func.call @chki(%r4, %want4, %code4, %a3) : (i64, i64, i64, i64) -> i64
    %pub5 = llvm.mlir.addressof @cv_rsa_pub : !llvm.ptr
    %ct5 = llvm.mlir.addressof @cv_content : !llvm.ptr
    %sig5 = llvm.mlir.addressof @cv_rsa_sig : !llvm.ptr
    %alg5 = arith.constant 2052 : i64
    %ka5 = arith.constant 3 : i64
    %pl5 = arith.constant 270 : i64
    %cl5 = arith.constant 130 : i64
    %sl5 = arith.constant 256 : i64
    %want5 = arith.constant 0 : i64
    %code5 = arith.constant 5 : i64
    %r5 = func.call @tls_cv_verify(%alg5, %ka5, %pub5, %pl5, %ct5, %cl5, %sig5, %sl5) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a5 = func.call @chki(%r5, %want5, %code5, %a4) : (i64, i64, i64, i64) -> i64
    %pub6 = llvm.mlir.addressof @cv_rsa_pub : !llvm.ptr
    %ct6 = llvm.mlir.addressof @cv_content : !llvm.ptr
    %sig6 = llvm.mlir.addressof @cv_rsa_sig : !llvm.ptr
    %alg6 = arith.constant 2057 : i64
    %ka6 = arith.constant 6 : i64
    %pl6 = arith.constant 270 : i64
    %cl6 = arith.constant 130 : i64
    %sl6 = arith.constant 256 : i64
    %want6 = arith.constant 0 : i64
    %code6 = arith.constant 6 : i64
    %r6 = func.call @tls_cv_verify(%alg6, %ka6, %pub6, %pl6, %ct6, %cl6, %sig6, %sl6) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a6 = func.call @chki(%r6, %want6, %code6, %a5) : (i64, i64, i64, i64) -> i64
    %pub7 = llvm.mlir.addressof @cv_rsa_pub : !llvm.ptr
    %sig7 = llvm.mlir.addressof @cv_rsa_sig : !llvm.ptr
    %alg7 = arith.constant 2052 : i64
    %ka7 = arith.constant 3 : i64
    %pl7 = arith.constant 270 : i64
    %cl7 = arith.constant 130 : i64
    %sl7 = arith.constant 256 : i64
    %want7 = arith.constant -307 : i64
    %code7 = arith.constant 7 : i64
    %r7 = func.call @tls_cv_verify(%alg7, %ka7, %pub7, %pl7, %copy, %cl7, %sig7, %sl7) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a7 = func.call @chki(%r7, %want7, %code7, %a6) : (i64, i64, i64, i64) -> i64
    %pub8 = llvm.mlir.addressof @cv_rsa_pub : !llvm.ptr
    %ct8 = llvm.mlir.addressof @cv_content : !llvm.ptr
    %sig8 = llvm.mlir.addressof @cv_rsa_sig : !llvm.ptr
    %alg8 = arith.constant 2053 : i64
    %ka8 = arith.constant 3 : i64
    %pl8 = arith.constant 270 : i64
    %cl8 = arith.constant 130 : i64
    %sl8 = arith.constant 256 : i64
    %want8 = arith.constant -307 : i64
    %code8 = arith.constant 8 : i64
    %r8 = func.call @tls_cv_verify(%alg8, %ka8, %pub8, %pl8, %ct8, %cl8, %sig8, %sl8) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a8 = func.call @chki(%r8, %want8, %code8, %a7) : (i64, i64, i64, i64) -> i64
    %pub9 = llvm.mlir.addressof @cv_rsa_pub : !llvm.ptr
    %ct9 = llvm.mlir.addressof @cv_content : !llvm.ptr
    %sig9 = llvm.mlir.addressof @cv_rsa_sig : !llvm.ptr
    %alg9 = arith.constant 2052 : i64
    %ka9 = arith.constant 6 : i64
    %pl9 = arith.constant 270 : i64
    %cl9 = arith.constant 130 : i64
    %sl9 = arith.constant 256 : i64
    %want9 = arith.constant -303 : i64
    %code9 = arith.constant 9 : i64
    %r9 = func.call @tls_cv_verify(%alg9, %ka9, %pub9, %pl9, %ct9, %cl9, %sig9, %sl9) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a9 = func.call @chki(%r9, %want9, %code9, %a8) : (i64, i64, i64, i64) -> i64
    %pub10 = llvm.mlir.addressof @cv_rsa_pub : !llvm.ptr
    %ct10 = llvm.mlir.addressof @cv_content : !llvm.ptr
    %sig10 = llvm.mlir.addressof @cv_rsa_sig : !llvm.ptr
    %alg10 = arith.constant 1025 : i64
    %ka10 = arith.constant 3 : i64
    %pl10 = arith.constant 270 : i64
    %cl10 = arith.constant 130 : i64
    %sl10 = arith.constant 256 : i64
    %want10 = arith.constant -303 : i64
    %code10 = arith.constant 10 : i64
    %r10 = func.call @tls_cv_verify(%alg10, %ka10, %pub10, %pl10, %ct10, %cl10, %sig10, %sl10) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a10 = func.call @chki(%r10, %want10, %code10, %a9) : (i64, i64, i64, i64) -> i64
    %pub11 = llvm.mlir.addressof @cv_rsa_pub : !llvm.ptr
    %ct11 = llvm.mlir.addressof @cv_content : !llvm.ptr
    %sig11 = llvm.mlir.addressof @cv_rsa_sig : !llvm.ptr
    %alg11 = arith.constant 2052 : i64
    %ka11 = arith.constant 3 : i64
    %pl11 = arith.constant 10 : i64
    %cl11 = arith.constant 130 : i64
    %sl11 = arith.constant 256 : i64
    %want11 = arith.constant -299 : i64
    %code11 = arith.constant 11 : i64
    %r11 = func.call @tls_cv_verify(%alg11, %ka11, %pub11, %pl11, %ct11, %cl11, %sig11, %sl11) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a11 = func.call @chki(%r11, %want11, %code11, %a10) : (i64, i64, i64, i64) -> i64
    %pub12 = llvm.mlir.addressof @cv_p384_pub : !llvm.ptr
    %ct12 = llvm.mlir.addressof @cv_content384 : !llvm.ptr
    %sig12 = llvm.mlir.addressof @cv_p384_sig : !llvm.ptr
    %alg12 = arith.constant 1283 : i64
    %ka12 = arith.constant 4 : i64
    %pl12 = arith.constant 97 : i64
    %cl12 = arith.constant 146 : i64
    %sl12 = arith.constant 104 : i64
    %want12 = arith.constant 0 : i64
    %code12 = arith.constant 12 : i64
    %r12 = func.call @tls_cv_verify(%alg12, %ka12, %pub12, %pl12, %ct12, %cl12, %sig12, %sl12) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a12 = func.call @chki(%r12, %want12, %code12, %a11) : (i64, i64, i64, i64) -> i64
    %pub13 = llvm.mlir.addressof @cv_p384_pub : !llvm.ptr
    %ct13 = llvm.mlir.addressof @cv_content384 : !llvm.ptr
    %sig13 = llvm.mlir.addressof @cv_p384_sig : !llvm.ptr
    %alg13 = arith.constant 1027 : i64
    %ka13 = arith.constant 4 : i64
    %pl13 = arith.constant 97 : i64
    %cl13 = arith.constant 146 : i64
    %sl13 = arith.constant 104 : i64
    %want13 = arith.constant -303 : i64
    %code13 = arith.constant 13 : i64
    %r13 = func.call @tls_cv_verify(%alg13, %ka13, %pub13, %pl13, %ct13, %cl13, %sig13, %sl13) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a13 = func.call @chki(%r13, %want13, %code13, %a12) : (i64, i64, i64, i64) -> i64
    %pub14 = llvm.mlir.addressof @cv_p521_pub : !llvm.ptr
    %ct14 = llvm.mlir.addressof @cv_content512 : !llvm.ptr
    %sig14 = llvm.mlir.addressof @cv_p521_sig : !llvm.ptr
    %alg14 = arith.constant 1539 : i64
    %ka14 = arith.constant 5 : i64
    %pl14 = arith.constant 133 : i64
    %cl14 = arith.constant 162 : i64
    %sl14 = arith.constant 138 : i64
    %want14 = arith.constant 0 : i64
    %code14 = arith.constant 14 : i64
    %r14 = func.call @tls_cv_verify(%alg14, %ka14, %pub14, %pl14, %ct14, %cl14, %sig14, %sl14) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a14 = func.call @chki(%r14, %want14, %code14, %a13) : (i64, i64, i64, i64) -> i64
    %pub15 = llvm.mlir.addressof @cv_p521_pub : !llvm.ptr
    %ct15 = llvm.mlir.addressof @cv_content384 : !llvm.ptr
    %sig15 = llvm.mlir.addressof @cv_p521_sig : !llvm.ptr
    %alg15 = arith.constant 1539 : i64
    %ka15 = arith.constant 5 : i64
    %pl15 = arith.constant 133 : i64
    %cl15 = arith.constant 146 : i64
    %sl15 = arith.constant 138 : i64
    %want15 = arith.constant -307 : i64
    %code15 = arith.constant 15 : i64
    %r15 = func.call @tls_cv_verify(%alg15, %ka15, %pub15, %pl15, %ct15, %cl15, %sig15, %sl15) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a15 = func.call @chki(%r15, %want15, %code15, %a14) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%copy) : (!llvm.ptr) -> ()
    return %a15 : i64
  }

  //===-- ECDSA P-256 credentials, secp256r1, client authentication ---===//

  // A 56-byte trust anchor entry for a DER certificate (caller frees).
  func.func private @anchor_der(%der: !llvm.ptr, %len: i64) -> !llvm.ptr {
    %c56 = arith.constant 56 : i64
    %a = llvm.call @alloc_zeroed(%c56) : (i64) -> !llvm.ptr
    %r = func.call @x509_anchor_from_der(%a, %der, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %a : !llvm.ptr
  }

  // tls_config_set_cert with the one-certificate chain der[len].
  func.func private @set_cert1(%cfg: !llvm.ptr, %der: !llvm.ptr, %len: i64, %kt: i64, %key: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %chsz = layout.size @tls_test_chain
    %chain = llvm.alloca %chsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %e0 = layout.addr %chain, @tls_test_chain::@certs[%c0] : !llvm.ptr
    layout.store %der, %e0, @tls_cert::@der : !llvm.ptr, !llvm.ptr
    layout.store %len, %e0, @tls_cert::@len : i64, !llvm.ptr
    %r = func.call @tls_config_set_cert(%cfg, %chain, %c1, %kt, %key) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  // Server with the ECDSA P-256 certificate srv_ec: the client (anchor
  // srv_ec, verification on, SNI server.r0.test) checks the 0x0403
  // CertificateVerify; tls_hs_peer_cert gives it srv_ec.  Invalid keys
  // (scalar 0, unknown key type 4) are refused by tls_config_set_cert.
  func.func @test_tls_hs_ecdsa_server() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c12 = arith.constant 12 : i64
    %c32 = arith.constant 32 : i64
    %srvl = arith.constant 441 : i64
    %einval = arith.constant -22 : i64
    %z8 = arith.constant 0 : i8
    %one = arith.constant 1 : i64
    %pp = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
    %zero = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    "llvm.intr.memset"(%zero, %z8, %c32) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %srv = llvm.mlir.addressof @srv_ec : !llvm.ptr
    %key = llvm.mlir.addressof @srv_ec_key : !llvm.ptr
    %a = func.call @anchor_der(%srv, %srvl) : (!llvm.ptr, i64) -> !llvm.ptr
    %sc = func.call @tls_config_new(%c1) : (i64) -> !llvm.ptr
    %r0 = func.call @set_cert1(%sc, %srv, %srvl, %c2, %key) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %a0 = func.call @chki(%r0, %c0, %c1, %c0) : (i64, i64, i64, i64) -> i64
    %al = llvm.mlir.addressof @alpn_srv : !llvm.ptr
    %ra = func.call @tls_config_set_alpn(%sc, %al, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %cc = func.call @client_cfg(%a) : (!llvm.ptr) -> !llvm.ptr
    %c = func.call @side_new(%cc) : (!llvm.ptr) -> !llvm.ptr
    %s = func.call @side_new(%sc) : (!llvm.ptr) -> !llvm.ptr
    %r = func.call @run(%c, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    %a1 = func.call @chki(%r, %c0, %c2, %a0) : (i64, i64, i64, i64) -> i64
    %hc = func.call @hs_of(%c) : (!llvm.ptr) -> !llvm.ptr
    %n = func.call @tls_hs_peer_cert(%hc, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %cp = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %a2 = func.call @chki(%n, %srvl, %c3, %a1) : (i64, i64, i64, i64) -> i64
    %same3 = func.call @same(%cp, %srv, %srvl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a3 = func.call @chkb(%same3, %c3, %a2) : (i1, i64, i64) -> i64
    %k3 = func.call @keys_match(%c, %s, %c3, %c32) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a4 = func.call @chkb(%k3, %c4, %a3) : (i1, i64, i64) -> i64
    %r5 = func.call @set_cert1(%sc, %srv, %srvl, %c2, %zero) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %a5 = func.call @chki(%r5, %einval, %c5, %a4) : (i64, i64, i64, i64) -> i64
    %r6 = func.call @set_cert1(%sc, %srv, %srvl, %c4, %key) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %a6 = func.call @chki(%r6, %einval, %c6, %a5) : (i64, i64, i64, i64) -> i64
    func.call @side_free(%c) : (!llvm.ptr) -> ()
    func.call @side_free(%s) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cc) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%sc) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return %a6 : i64
  }

  // A server holding both the ECDSA credential srv_ec and the ML-DSA-65
  // chain fx_leaf_ml + fx_root_ml (crypto/x509_fixtures; key from
  // fx_leaf_ml_seed): the client (anchor fx_root_ml, verification on)
  // lists mldsa65 first, so the server presents fx_leaf_ml and signs its
  // CertificateVerify with ML-DSA-65 (0x0905); the client checks the
  // root's ML-DSA signature on the leaf (x509) and the CertificateVerify.  tls_config_set_cert refuses an ML-DSA key whose tr
  // does not match the leaf and the ML-DSA leaf under key type 2.
  func.func @test_tls_hs_mldsa_server() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c12 = arith.constant 12 : i64
    %c32 = arith.constant 32 : i64
    %c100 = arith.constant 100 : i64
    %npk = arith.constant 1952 : i64
    %nsk = arith.constant 4032 : i64
    %srvl = arith.constant 441 : i64
    %einval = arith.constant -22 : i64
    %pp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %pk = llvm.call @alloc_zeroed(%npk) : (i64) -> !llvm.ptr
    %sk = llvm.call @alloc_zeroed(%nsk) : (i64) -> !llvm.ptr
    %seed = llvm.mlir.addressof @fx_leaf_ml_seed : !llvm.ptr
    func.call @mldsa65_keypair_derand(%pk, %sk, %seed) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %root = llvm.mlir.addressof @fx_root_ml : !llvm.ptr
    %leaf = llvm.mlir.addressof @fx_leaf_ml : !llvm.ptr
    %rootlp = llvm.mlir.addressof @fx_root_ml_len : !llvm.ptr
    %rootl = llvm.load %rootlp : !llvm.ptr -> i64
    %leaflp = llvm.mlir.addressof @fx_leaf_ml_len : !llvm.ptr
    %leafl = llvm.load %leaflp : !llvm.ptr -> i64
    %srv = llvm.mlir.addressof @srv_ec : !llvm.ptr
    %key = llvm.mlir.addressof @srv_ec_key : !llvm.ptr
    %sc = func.call @tls_config_new(%c1) : (i64) -> !llvm.ptr
    %r0 = func.call @set_cert1(%sc, %srv, %srvl, %c2, %key) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %a0 = func.call @chki(%r0, %c0, %c1, %c0) : (i64, i64, i64, i64) -> i64
    %chsz = layout.size @tls_test_chain
    %chain = llvm.alloca %chsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %e0 = layout.addr %chain, @tls_test_chain::@certs[%c0] : !llvm.ptr
    layout.store %leaf, %e0, @tls_cert::@der : !llvm.ptr, !llvm.ptr
    layout.store %leafl, %e0, @tls_cert::@len : i64, !llvm.ptr
    %e1 = layout.addr %chain, @tls_test_chain::@certs[%c1] : !llvm.ptr
    layout.store %root, %e1, @tls_cert::@der : !llvm.ptr, !llvm.ptr
    layout.store %rootl, %e1, @tls_cert::@len : i64, !llvm.ptr
    %r1 = func.call @tls_config_set_cert(%sc, %chain, %c2, %c3, %sk) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %a1 = func.call @chki(%r1, %c0, %c2, %a0) : (i64, i64, i64, i64) -> i64
    %al = llvm.mlir.addressof @alpn_srv : !llvm.ptr
    %ra = func.call @tls_config_set_alpn(%sc, %al, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a = func.call @anchor_der(%root, %rootl) : (!llvm.ptr, i64) -> !llvm.ptr
    %cc = func.call @client_cfg(%a) : (!llvm.ptr) -> !llvm.ptr
    %c = func.call @side_new(%cc) : (!llvm.ptr) -> !llvm.ptr
    %s = func.call @side_new(%sc) : (!llvm.ptr) -> !llvm.ptr
    %r = func.call @run(%c, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    %a2 = func.call @chki(%r, %c0, %c3, %a1) : (i64, i64, i64, i64) -> i64
    %hc = func.call @hs_of(%c) : (!llvm.ptr) -> !llvm.ptr
    %n = func.call @tls_hs_peer_cert(%hc, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %cp = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %a3 = func.call @chki(%n, %leafl, %c4, %a2) : (i64, i64, i64, i64) -> i64
    %same4 = func.call @same(%cp, %leaf, %leafl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a4 = func.call @chkb(%same4, %c4, %a3) : (i1, i64, i64) -> i64
    %k5 = func.call @keys_match(%c, %s, %c3, %c32) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %a5 = func.call @chkb(%k5, %c5, %a4) : (i1, i64, i64) -> i64
    // tr (sk bytes 64..127) altered: not this leaf's key.
    func.call @flip(%sk, %c100) : (!llvm.ptr, i64) -> ()
    %r6 = func.call @tls_config_set_cert(%sc, %chain, %c2, %c3, %sk) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %a6 = func.call @chki(%r6, %einval, %c6, %a5) : (i64, i64, i64, i64) -> i64
    %r7 = func.call @set_cert1(%sc, %leaf, %leafl, %c2, %key) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %a7 = func.call @chki(%r7, %einval, %c7, %a6) : (i64, i64, i64, i64) -> i64
    func.call @side_free(%c) : (!llvm.ptr) -> ()
    func.call @side_free(%s) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cc) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%sc) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%pk) : (!llvm.ptr) -> ()
    llvm.call @free(%sk) : (!llvm.ptr) -> ()
    return %a7 : i64
  }

  // Index of the first n-byte pattern pat in buf[len], or -1.
  func.func private @find(%buf: !llvm.ptr, %len: i64, %pat: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %lim0 = arith.subi %len, %n : i64
    %lim = arith.addi %lim0, %c1 : i64
    %r = scf.for %i = %c0 to %lim step %c1 iter_args(%acc = %m1) -> (i64) : i64 {
      %q = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %eq = func.call @same(%q, %pat, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %none = arith.cmpi slt, %acc, %c0 : i64
      %take = arith.andi %eq, %none : i1
      %v = arith.select %take, %i, %acc : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // A secp256r1 key share whose point is off the curve (the last byte of
  // Y flipped in the queued ClientHello): the server fails with
  // illegal_parameter (TLS_E(47) = -303).
  func.func private @bad_p256_share() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c68 = arith.constant 68 : i64
    %eill = arith.constant -303 : i64
    %gp = llvm.mlir.addressof @g_p : !llvm.ptr
    %pat = llvm.mlir.addressof @ks_p256 : !llvm.ptr
    %a = func.call @anchor() : () -> !llvm.ptr
    %sc = func.call @server_cfg() : () -> !llvm.ptr
    %cc = func.call @client_cfg(%a) : (!llvm.ptr) -> !llvm.ptr
    %g1 = func.call @tls_config_set_groups(%cc, %gp, %c1, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %g2 = func.call @tls_config_set_groups(%sc, %gp, %c1, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %gg = arith.ori %g1, %g2 : i64
    %a0 = func.call @chki(%gg, %c0, %c1, %c0) : (i64, i64, i64, i64) -> i64
    %c = func.call @side_new(%cc) : (!llvm.ptr) -> !llvm.ptr
    %s = func.call @side_new(%sc) : (!llvm.ptr) -> !llvm.ptr
    %hc = func.call @hs_of(%c) : (!llvm.ptr) -> !llvm.ptr
    %hsv = func.call @hs_of(%s) : (!llvm.ptr) -> !llvm.ptr
    %r1 = func.call @tls_hs_start(%hsv) : (!llvm.ptr) -> i64
    %r2 = func.call @tls_hs_start(%hc) : (!llvm.ptr) -> i64
    %r12 = arith.ori %r1, %r2 : i64
    %a1 = func.call @chki(%r12, %c0, %c1, %a0) : (i64, i64, i64, i64) -> i64
    %buf = layout.load %c, @tls_test_side::@bufs[%c0] : !llvm.ptr -> !llvm.ptr
    %len = layout.load %c, @tls_test_side::@queued[%c0] : !llvm.ptr -> i64
    // KeyShareEntry 00 17 00 41 04 X Y: Y's last byte is 68 bytes in
    %i = func.call @find(%buf, %len, %pat, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %found = arith.cmpi sge, %i, %c0 : i64
    %a2 = func.call @chkb(%found, %c2, %a1) : (i1, i64, i64) -> i64
    scf.if %found {
      %off = arith.addi %i, %c68 : i64
      func.call @flip(%buf, %off) : (!llvm.ptr, i64) -> ()
    }
    %d = func.call @deliver(%c, %s, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %c3 = arith.constant 3 : i64
    %a3 = func.call @chki(%d, %eill, %c3, %a2) : (i64, i64, i64, i64) -> i64
    func.call @side_free(%c) : (!llvm.ptr) -> ()
    func.call @side_free(%s) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cc) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%sc) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return %a3 : i64
  }

  // secp256r1 (0x0017): both sides restricted to it; HelloRetryRequest to
  // it (the client shares X25519 only, the server supports secp256r1
  // only); an invalid client point.
  func.func @test_tls_hs_secp256r1() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %gpv = arith.constant 23 : i64
    %gp = llvm.mlir.addressof @g_p : !llvm.ptr
    %gxp = llvm.mlir.addressof @g_x_p : !llvm.ptr
    %r1 = func.call @group_case(%gp, %c1, %c1, %gp, %c1, %gpv) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %r2 = func.call @group_case(%gxp, %c2, %c1, %gp, %c1, %gpv) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %r3 = func.call @bad_p256_share() : () -> i64
    %e2 = arith.addi %r2, %c10 : i64
    %e3 = arith.addi %r3, %c20 : i64
    %z1 = arith.cmpi eq, %r1, %c0 : i64
    %z2 = arith.cmpi eq, %r2, %c0 : i64
    %z3 = arith.cmpi eq, %r3, %c0 : i64
    %x3 = arith.select %z3, %c0, %e3 : i64
    %x2 = arith.select %z2, %x3, %e2 : i64
    %x1 = arith.select %z1, %x2, %r1 : i64
    return %x1 : i64
  }

  // One client authentication handshake against the Ed25519 test server
  // with tls_config_set_client_auth(mode): client certificate ckt (0
  // none, 1 the Ed25519 chain leaf_ed + inter_ec, 2 cli_ec), server-side
  // chain verification va (0 off, 1 anchor cli_ec, 2 anchor root_ed).
  // The handshake result must be want; on success tls_hs_peer_cert on the
  // server gives wcert[wlen] (wlen 0: none) and the application secrets
  // match.
  func.func private @auth_case(%ckt: i64, %mode: i64, %va: i64, %want: i64, %wcert: !llvm.ptr, %wlen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %clil = arith.constant 415 : i64
    %now = arith.constant 1780272000 : i64
    %one = arith.constant 1 : i64
    %pp = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
    %cli = llvm.mlir.addressof @cli_ec : !llvm.ptr
    %clikey = llvm.mlir.addressof @cli_ec_key : !llvm.ptr
    %a = func.call @anchor() : () -> !llvm.ptr
    %ca = func.call @anchor_der(%cli, %clil) : (!llvm.ptr, i64) -> !llvm.ptr
    %sc = func.call @server_cfg() : () -> !llvm.ptr
    %cc = func.call @client_cfg(%a) : (!llvm.ptr) -> !llvm.ptr
    %m = func.call @tls_config_set_client_auth(%sc, %mode) : (!llvm.ptr, i64) -> i64
    %ised = arith.cmpi eq, %ckt, %c1 : i64
    %isec = arith.cmpi eq, %ckt, %c2 : i64
    %k = scf.if %ised -> (i64) {
      %r = func.call @set_ed_chain(%cc) : (!llvm.ptr) -> i64
      scf.yield %r : i64
    } else {
      %r = scf.if %isec -> (i64) {
        %r2 = func.call @set_cert1(%cc, %cli, %clil, %c2, %clikey) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
        scf.yield %r2 : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %r : i64
    }
    %setup = arith.ori %m, %k : i64
    %a0 = func.call @chki(%setup, %c0, %c1, %c0) : (i64, i64, i64, i64) -> i64
    %von = arith.cmpi ne, %va, %c0 : i64
    scf.if %von {
      %useca = arith.cmpi eq, %va, %c1 : i64
      %anc = llvm.select %useca, %ca, %a : i1, !llvm.ptr
      func.call @tls_config_set_verify(%sc, %c1) : (!llvm.ptr, i64) -> ()
      func.call @tls_config_set_trust(%sc, %anc, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @tls_config_set_time(%sc, %now) : (!llvm.ptr, i64) -> ()
    }
    %c = func.call @side_new(%cc) : (!llvm.ptr) -> !llvm.ptr
    %s = func.call @side_new(%sc) : (!llvm.ptr) -> !llvm.ptr
    %r = func.call @run(%c, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    %a1 = func.call @chki(%r, %want, %c2, %a0) : (i64, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %want, %c0 : i64
    %t = arith.constant true
    %fail = arith.xori %ok, %t : i1
    %hsv = func.call @hs_of(%s) : (!llvm.ptr) -> !llvm.ptr
    %n = func.call @tls_hs_peer_cert(%hsv, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
    %p = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %nok = arith.cmpi eq, %n, %wlen : i64
    %same = func.call @same(%p, %wcert, %wlen) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %cok = arith.andi %nok, %same : i1
    %b3 = arith.ori %fail, %cok : i1
    %a2 = func.call @chkb(%b3, %c3, %a1) : (i1, i64, i64) -> i64
    %k3 = func.call @keys_match(%c, %s, %c3, %c32) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %b4 = arith.ori %fail, %k3 : i1
    %a3 = func.call @chkb(%b4, %c4, %a2) : (i1, i64, i64) -> i64
    func.call @side_free(%c) : (!llvm.ptr) -> ()
    func.call @side_free(%s) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%cc) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%sc) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%ca) : (!llvm.ptr) -> ()
    return %a3 : i64
  }

  // Client authentication (RFC 8446 §4.3.2, §4.4.2-3), failure code 10 k +
  // the auth_case code of case k:
  //   1 required, Ed25519 client chain, server verification off
  //   2 required, ECDSA client certificate cli_ec (extKeyUsage clientAuth
  //     only) verified against the anchor cli_ec
  //   3 required, no client certificate: certificate_required (-372)
  //   4 requested, no client certificate: success, no peer certificate
  //   5 required, cli_ec against the wrong anchor (root_ed): unknown
  //     issuer (X509_E_UNKNOWN_ISSUER -516) on the server
  //   6 tls_config_set_client_auth(cfg, 3) is -22
  func.func @test_tls_hs_client_auth() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c30 = arith.constant 30 : i64
    %c40 = arith.constant 40 : i64
    %c50 = arith.constant 50 : i64
    %c60 = arith.constant 60 : i64
    %clil = arith.constant 415 : i64
    %ecertreq = arith.constant -372 : i64
    %eissuer = arith.constant -516 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %leaf = llvm.mlir.addressof @fx_leaf_ed : !llvm.ptr
    %leafl = llvm.mlir.addressof @fx_leaf_ed_len : !llvm.ptr
    %ll = llvm.load %leafl : !llvm.ptr -> i64
    %cli = llvm.mlir.addressof @cli_ec : !llvm.ptr
    %r1 = func.call @auth_case(%c1, %c2, %c0, %c0, %leaf, %ll) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %r2 = func.call @auth_case(%c2, %c2, %c1, %c0, %cli, %clil) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %r3 = func.call @auth_case(%c0, %c2, %c0, %ecertreq, %null, %c0) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %r4 = func.call @auth_case(%c0, %c1, %c0, %c0, %null, %c0) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %r5 = func.call @auth_case(%c2, %c2, %c2, %eissuer, %null, %c0) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %cfg = func.call @tls_config_new(%c1) : (i64) -> !llvm.ptr
    %m6 = func.call @tls_config_set_client_auth(%cfg, %c3) : (!llvm.ptr, i64) -> i64
    func.call @tls_config_free(%cfg) : (!llvm.ptr) -> ()
    %r6 = func.call @chki(%m6, %einval, %c1, %c0) : (i64, i64, i64, i64) -> i64
    %e1 = arith.addi %r1, %c10 : i64
    %e2 = arith.addi %r2, %c20 : i64
    %e3 = arith.addi %r3, %c30 : i64
    %e4 = arith.addi %r4, %c40 : i64
    %e5 = arith.addi %r5, %c50 : i64
    %e6 = arith.addi %r6, %c60 : i64
    %z1 = arith.cmpi eq, %r1, %c0 : i64
    %z2 = arith.cmpi eq, %r2, %c0 : i64
    %z3 = arith.cmpi eq, %r3, %c0 : i64
    %z4 = arith.cmpi eq, %r4, %c0 : i64
    %z5 = arith.cmpi eq, %r5, %c0 : i64
    %z6 = arith.cmpi eq, %r6, %c0 : i64
    %x6 = arith.select %z6, %c0, %e6 : i64
    %x5 = arith.select %z5, %x6, %e5 : i64
    %x4 = arith.select %z4, %x5, %e4 : i64
    %x3 = arith.select %z3, %x4, %e3 : i64
    %x2 = arith.select %z2, %x3, %e2 : i64
    %x1 = arith.select %z1, %x2, %e1 : i64
    return %x1 : i64
  }

  func.func private @x509_verify_chain(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @m_fork("tls: chain [leaf_ed, inter_ec] + P-256 CertificateVerify, best of 8: one after the other us \00")
  llvm.mlir.global internal constant @m_fork2(", forked (tls_hs_peer_chain) us \00")
  llvm.mlir.global internal constant @m_fork3("\0A\00")

  // The cost tls_hs_peer_chain's fork takes off a handshake: the path
  // validation of [leaf_ed, inter_ec] under root_ed (x509_verify_chain,
  // whose two signature checks fork among themselves) and the
  // CertificateVerify signature of test_tls_cv_signatures (ECDSA P-256,
  // tls_cv_verify) one after the other against as the two-way
  // work.parallel_for the handshake runs; 8 alternating rounds, every
  // check succeeds; prints the best of each.
  func.func @test_tls_chain_cv_fork_bench() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c1000 = arith.constant 1000 : i64
    %now = arith.constant 1780272000 : i64
    %alg = arith.constant 1027 : i64
    %ka = arith.constant 2 : i64
    %pl = arith.constant 65 : i64
    %cl = arith.constant 130 : i64
    %sl = arith.constant 71 : i64
    %max = arith.constant 9223372036854775807 : i64
    %anc = func.call @anchor() : () -> !llvm.ptr
    %certs = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %leaf = llvm.mlir.addressof @fx_leaf_ed : !llvm.ptr
    %leafl = llvm.mlir.addressof @fx_leaf_ed_len : !llvm.ptr
    %inter = llvm.mlir.addressof @fx_inter_ec : !llvm.ptr
    %interl = llvm.mlir.addressof @fx_inter_ec_len : !llvm.ptr
    %ll = llvm.load %leafl : !llvm.ptr -> i64
    %il = llvm.load %interl : !llvm.ptr -> i64
    llvm.store %leaf, %certs : !llvm.ptr, !llvm.ptr
    %q1 = llvm.getelementptr %certs[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %ll, %q1 : i64, !llvm.ptr
    %q2 = llvm.getelementptr %certs[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %inter, %q2 : !llvm.ptr, !llvm.ptr
    %q3 = llvm.getelementptr %certs[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %il, %q3 : i64, !llvm.ptr
    %kout = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %pub = llvm.mlir.addressof @cv_pub : !llvm.ptr
    %ct = llvm.mlir.addressof @cv_content : !llvm.ptr
    %sig = llvm.mlir.addressof @cv_sig : !llvm.ptr
    %host = llvm.mlir.zero : !llvm.ptr
    %forkr = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    // (best serial ns, best forked ns, failures)
    %bt:3 = scf.for %k = %c0 to %c8 step %c1 iter_args(%bs = %max, %bf = %max, %bad = %c0) -> (i64, i64, i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %vc = func.call @x509_verify_chain(%certs, %c2, %anc, %c1, %host, %c0, %now, %c1, %kout) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %vs = func.call @tls_cv_verify(%alg, %ka, %pub, %pl, %ct, %cl, %sig, %sl) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      work.parallel_for %c0 to %c2 grain %c1 {
      ^bb0(%j: i64):
        %ischain = arith.cmpi eq, %j, %c0 : i64
        %v = scf.if %ischain -> (i64) {
          %x = func.call @x509_verify_chain(%certs, %c2, %anc, %c1, %host, %c0, %now, %c1, %kout) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
          scf.yield %x : i64
        } else {
          %x = func.call @tls_cv_verify(%alg, %ka, %pub, %pl, %ct, %cl, %sig, %sl) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
          scf.yield %x : i64
        }
        %rp = llvm.getelementptr %forkr[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %v, %rp : i64, !llvm.ptr
        work.parallel_yield
      }
      %t2 = llvm.call @monotonic_ns() : () -> i64
      %fc = llvm.load %forkr : !llvm.ptr -> i64
      %fsp = llvm.getelementptr %forkr[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %fs = llvm.load %fsp : !llvm.ptr -> i64
      %o1 = arith.ori %vc, %vs : i64
      %o2 = arith.ori %fc, %fs : i64
      %o = arith.ori %o1, %o2 : i64
      %nz = arith.cmpi ne, %o, %c0 : i64
      %x = arith.extui %nz : i1 to i64
      %bad1 = arith.addi %bad, %x : i64
      %ds = arith.subi %t1, %t0 : i64
      %df = arith.subi %t2, %t1 : i64
      %bs1 = arith.minui %bs, %ds : i64
      %bf1 = arith.minui %bf, %df : i64
      scf.yield %bs1, %bf1, %bad1 : i64, i64, i64
    }
    llvm.call @free(%anc) : (!llvm.ptr) -> ()
    %m0 = llvm.mlir.addressof @m_fork : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    %su = arith.divui %bt#0, %c1000 : i64
    llvm.call @putu64(%su) : (i64) -> ()
    %m1 = llvm.mlir.addressof @m_fork2 : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    %fu = arith.divui %bt#1, %c1000 : i64
    llvm.call @putu64(%fu) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_fork3 : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    %ok = arith.cmpi eq, %bt#2, %c0 : i64
    %r = arith.select %ok, %c0, %c1 : i64
    return %r : i64
  }
  func.func private @tls_hs_write_cv(!llvm.ptr, !llvm.ptr, i64, i1) -> i64
  func.func private @tls_wr_init(!llvm.ptr, !llvm.ptr, i64)
  func.func private @tls_wr_pos(!llvm.ptr) -> i64
  func.func private @tls_wr_err(!llvm.ptr) -> i64
  llvm.mlir.global internal constant @m_cvbench("tls: Ed25519 CertificateVerify (tls_hs_write_cv), best of 16: \00")
  llvm.mlir.global internal constant @m_cvcyc(" cycles\0A\00")
  llvm.mlir.global internal constant @m_cvpk("tls: Ed25519 public key derivation (no longer per signature), best of 16: \00")
  llvm.func @ed25519_public_key(!llvm.ptr, !llvm.ptr)

  // TSC cycles of one server Ed25519 CertificateVerify (signature over
  // the 130-byte content, tls_hs_write_cv), best of 16, and of the public
  // key derivation each signature used to repeat (interleaved, so host
  // load hits both alike); every message is 72 bytes (header 4, scheme 2,
  // length 2, signature 64) without error.
  func.func @test_tls_cv_ed25519_bench() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c72 = arith.constant 72 : i64
    %c256 = arith.constant 256 : i64
    %c32b = arith.constant 32 : i64
    %ed = arith.constant 2055 : i64
    %t = arith.constant true
    %max = arith.constant 9223372036854775807 : i64
    %sc = func.call @server_cfg() : () -> !llvm.ptr
    %side = func.call @side_new(%sc) : (!llvm.ptr) -> !llvm.ptr
    %hs = func.call @hs_of(%side) : (!llvm.ptr) -> !llvm.ptr
    %buf = llvm.alloca %c256 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %wsz = layout.size @tls_rd
    %w = llvm.alloca %wsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pk = llvm.alloca %c32b x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %seed = layout.addr %sc, @tls_config::@key : !llvm.ptr
    %r:3 = scf.for %i = %c0 to %c16 step %c1 iter_args(%best = %max, %bad = %c0, %bpk = %max) -> (i64, i64, i64) : i64 {
      %p0 = native.rdtsc
      llvm.call @ed25519_public_key(%pk, %seed) : (!llvm.ptr, !llvm.ptr) -> ()
      %p1 = native.rdtsc
      %dp = arith.subi %p1, %p0 : i64
      %npk = arith.minui %bpk, %dp : i64
      func.call @tls_wr_init(%w, %buf, %c256) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %s0 = native.rdtsc
      %v = func.call @tls_hs_write_cv(%hs, %w, %ed, %t) : (!llvm.ptr, !llvm.ptr, i64, i1) -> i64
      %s1 = native.rdtsc
      %d = arith.subi %s1, %s0 : i64
      %nb = arith.minui %best, %d : i64
      %pos = func.call @tls_wr_pos(%w) : (!llvm.ptr) -> i64
      %we = func.call @tls_wr_err(%w) : (!llvm.ptr) -> i64
      %okp = arith.cmpi eq, %pos, %c72 : i64
      %okv = arith.cmpi eq, %v, %c0 : i64
      %okw = arith.cmpi eq, %we, %c0 : i64
      %ok0 = arith.andi %okp, %okv : i1
      %ok = arith.andi %ok0, %okw : i1
      %f = arith.select %ok, %c0, %c1 : i64
      %b2 = arith.ori %bad, %f : i64
      scf.yield %nb, %b2, %npk : i64, i64, i64
    }
    %mb = llvm.mlir.addressof @m_cvbench : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    llvm.call @putu64(%r#0) : (i64) -> ()
    %mc = llvm.mlir.addressof @m_cvcyc : !llvm.ptr
    llvm.call @puts(%mc) : (!llvm.ptr) -> ()
    %mp = llvm.mlir.addressof @m_cvpk : !llvm.ptr
    llvm.call @puts(%mp) : (!llvm.ptr) -> ()
    llvm.call @putu64(%r#2) : (i64) -> ()
    llvm.call @puts(%mc) : (!llvm.ptr) -> ()
    // The cached key is the derived one.
    %kp = layout.addr %sc, @tls_config::@key_pub : !llvm.ptr
    %c32c = arith.constant 32 : i64
    %pkeq = func.call @same(%pk, %kp, %c32c) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %c2c = arith.constant 2 : i64
    %res = arith.select %pkeq, %r#1, %c2c : i64
    func.call @side_free(%side) : (!llvm.ptr) -> ()
    func.call @tls_config_free(%sc) : (!llvm.ptr) -> ()
    return %res : i64
  }
}
