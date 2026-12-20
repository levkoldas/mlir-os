// RFC 8448 "Example Handshake Traces for TLS 1.3" reproduced byte for byte
// with the key schedule (net/tls/keysched.mlir) and record layer
// (net/tls/record.mlir).  Vectors copied from RFC 8448 §3 (simple 1-RTT
// handshake, TLS_AES_128_GCM_SHA256, X25519) and §4 (PSK binder), extracted
// from https://www.rfc-editor.org/rfc/rfc8448.txt with a script that reads
// each "(N octets):" block.
//
// test_tls_rfc8448_secrets   ECDHE, early/handshake/master secrets, the
//   four traffic secrets, exporter and resumption master secrets, the
//   resumption PSK (ticket nonce 00 00), both Finished verify_data values,
//   and the handshake/application traffic keys and IVs.
// test_tls_rfc8448_records   every protected record of §3: the server's
//   encrypted flight (EE..Finished), client Finished, NewSessionTicket, both
//   application data records and both close_notify alerts sealed with the
//   right sequence numbers, and the server flight / client Finished opened
//   again (each as a batch of one); a flipped ciphertext bit is rejected
//   with bad_record_mac; then the server's NewSessionTicket, data and
//   close_notify records opened as one batch of three
//   (tls_record_open_batch), and again with the data record's ciphertext
//   tampered: index 1 fails with bad_record_mac while records 0 and 2 are
//   still opened.
// test_tls_rfc8448_binder    §4 PSK binder: early secret from the PSK,
//   "res binder" key and the binder over the truncated ClientHello.
// test_tls_rfc8448_early     §4 0-RTT: the complete ClientHello (prefix ||
//   binders) hash, client_early_traffic_secret ("c e traffic"),
//   early_exporter_master_secret ("e exp master"), the early traffic key /
//   IV and the 0-RTT application_data record "ABCDEF" sealed under them.
//   Vectors checked on the host with Python hashlib/hmac and AES-GCM.
// test_tls_hkdf_label_limits HkdfLabel length rules (§7.1).
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @x25519(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @tls13_extract(i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @tls13_expand_label(i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @tls13_derive_secret(i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @tls13_traffic_keys(i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @tls13_finished(i64, !llvm.ptr, !llvm.ptr, !llvm.ptr)
  func.func private @tls_th_init(!llvm.ptr)
  func.func private @tls_th_update(!llvm.ptr, !llvm.ptr, i64)
  func.func private @tls_th_hash(!llvm.ptr, i64, !llvm.ptr)
  func.func private @tls_aead_init(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @tls_record_seal(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @tls_record_open_batch(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.mlir.global internal constant @l_derived("derived") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_chs("c hs traffic") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_shs("s hs traffic") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_cap("c ap traffic") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_sap("s ap traffic") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_exp("exp master") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_res("res master") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_resumption("resumption") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_binder("res binder") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_cet("c e traffic") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_eem("e exp master") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @early_app("ABCDEF") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @nonce00("\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @alert_close("\01\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @r_cpriv("\49\AF\42\BA\7F\79\94\85\2D\71\3E\F2\78\4B\CB\CA\A7\91\1D\E2\6A\DC\56\42\CB\63\45\40\E7\EA\50\05") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @r_spub("\C9\82\88\76\11\20\95\FE\66\76\2B\DB\F7\C6\72\E1\56\D6\CC\25\3B\83\3D\F1\DD\69\B1\B0\4E\75\1F\0F") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @r_ch("\01\00\00\C0\03\03\CB\34\EC\B1\E7\81\63\BA\1C\38\C6\DA\CB\19\6A\6D\FF\A2\1A\8D\99\12\EC\18\A2\EF\62\83\02\4D\EC\E7\00\00\06\13\01\13\03\13\02\01\00\00\91\00\00\00\0B\00\09\00\00\06\73\65\72\76\65\72\FF\01\00\01\00\00\0A\00\14\00\12\00\1D\00\17\00\18\00\19\01\00\01\01\01\02\01\03\01\04\00\23\00\00\00\33\00\26\00\24\00\1D\00\20\99\38\1D\E5\60\E4\BD\43\D2\3D\8E\43\5A\7D\BA\FE\B3\C0\6E\51\C1\3C\AE\4D\54\13\69\1E\52\9A\AF\2C\00\2B\00\03\02\03\04\00\0D\00\20\00\1E\04\03\05\03\06\03\02\03\08\04\08\05\08\06\04\01\05\01\06\01\02\01\04\02\05\02\06\02\02\02\00\2D\00\02\01\01\00\1C\00\02\40\01") {addr_space = 0 : i32}  // 196 B
  llvm.mlir.global internal constant @r_sh("\02\00\00\56\03\03\A6\AF\06\A4\12\18\60\DC\5E\6E\60\24\9C\D3\4C\95\93\0C\8A\C5\CB\14\34\DA\C1\55\77\2E\D3\E2\69\28\00\13\01\00\00\2E\00\33\00\24\00\1D\00\20\C9\82\88\76\11\20\95\FE\66\76\2B\DB\F7\C6\72\E1\56\D6\CC\25\3B\83\3D\F1\DD\69\B1\B0\4E\75\1F\0F\00\2B\00\02\03\04") {addr_space = 0 : i32}  // 90 B
  llvm.mlir.global internal constant @r_ikm("\8B\D4\05\4F\B5\5B\9D\63\FD\FB\AC\F9\F0\4B\9F\0D\35\E6\D6\3F\53\75\63\EF\D4\62\72\90\0F\89\49\2D") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @r_early("\33\AD\0A\1C\60\7E\C0\3B\09\E6\CD\98\93\68\0C\E2\10\AD\F3\00\AA\1F\26\60\E1\B2\2E\10\F1\70\F9\2A") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @r_hs("\1D\C8\26\E9\36\06\AA\6F\DC\0A\AD\C1\2F\74\1B\01\04\6A\A6\B9\9F\69\1E\D2\21\A9\F0\CA\04\3F\BE\AC") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @r_chs("\B3\ED\DB\12\6E\06\7F\35\A7\80\B3\AB\F4\5E\2D\8F\3B\1A\95\07\38\F5\2E\96\00\74\6A\0E\27\A5\5A\21") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @r_shs("\B6\7B\7D\69\0C\C1\6C\4E\75\E5\42\13\CB\2D\37\B4\E9\C9\12\BC\DE\D9\10\5D\42\BE\FD\59\D3\91\AD\38") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @r_master("\18\DF\06\84\3D\13\A0\8B\F2\A4\49\84\4C\5F\8A\47\80\01\BC\4D\4C\62\79\84\D5\A4\1D\A8\D0\40\29\19") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @r_shs_key("\3F\CE\51\60\09\C2\17\27\D0\F2\E4\E8\6E\E4\03\BC") {addr_space = 0 : i32}  // 16 B
  llvm.mlir.global internal constant @r_shs_iv("\5D\31\3E\B2\67\12\76\EE\13\00\0B\30") {addr_space = 0 : i32}  // 12 B
  llvm.mlir.global internal constant @r_chs_key("\DB\FA\A6\93\D1\76\2C\5B\66\6A\F5\D9\50\25\8D\01") {addr_space = 0 : i32}  // 16 B
  llvm.mlir.global internal constant @r_chs_iv("\5B\D3\C7\1B\83\6E\0B\76\BB\73\26\5F") {addr_space = 0 : i32}  // 12 B
  llvm.mlir.global internal constant @r_sflight("\08\00\00\24\00\22\00\0A\00\14\00\12\00\1D\00\17\00\18\00\19\01\00\01\01\01\02\01\03\01\04\00\1C\00\02\40\01\00\00\00\00\0B\00\01\B9\00\00\01\B5\00\01\B0\30\82\01\AC\30\82\01\15\A0\03\02\01\02\02\01\02\30\0D\06\09\2A\86\48\86\F7\0D\01\01\0B\05\00\30\0E\31\0C\30\0A\06\03\55\04\03\13\03\72\73\61\30\1E\17\0D\31\36\30\37\33\30\30\31\32\33\35\39\5A\17\0D\32\36\30\37\33\30\30\31\32\33\35\39\5A\30\0E\31\0C\30\0A\06\03\55\04\03\13\03\72\73\61\30\81\9F\30\0D\06\09\2A\86\48\86\F7\0D\01\01\01\05\00\03\81\8D\00\30\81\89\02\81\81\00\B4\BB\49\8F\82\79\30\3D\98\08\36\39\9B\36\C6\98\8C\0C\68\DE\55\E1\BD\B8\26\D3\90\1A\24\61\EA\FD\2D\E4\9A\91\D0\15\AB\BC\9A\95\13\7A\CE\6C\1A\F1\9E\AA\6A\F9\8C\7C\ED\43\12\09\98\E1\87\A8\0E\E0\CC\B0\52\4B\1B\01\8C\3E\0B\63\26\4D\44\9A\6D\38\E2\2A\5F\DA\43\08\46\74\80\30\53\0E\F0\46\1C\8C\A9\D9\EF\BF\AE\8E\A6\D1\D0\3E\2B\D1\93\EF\F0\AB\9A\80\02\C4\74\28\A6\D3\5A\8D\88\D7\9F\7F\1E\3F\02\03\01\00\01\A3\1A\30\18\30\09\06\03\55\1D\13\04\02\30\00\30\0B\06\03\55\1D\0F\04\04\03\02\05\A0\30\0D\06\09\2A\86\48\86\F7\0D\01\01\0B\05\00\03\81\81\00\85\AA\D2\A0\E5\B9\27\6B\90\8C\65\F7\3A\72\67\17\06\18\A5\4C\5F\8A\7B\33\7D\2D\F7\A5\94\36\54\17\F2\EA\E8\F8\A5\8C\8F\81\72\F9\31\9C\F3\6B\7F\D6\C5\5B\80\F2\1A\03\01\51\56\72\60\96\FD\33\5E\5E\67\F2\DB\F1\02\70\2E\60\8C\CA\E6\BE\C1\FC\63\A4\2A\99\BE\5C\3E\B7\10\7C\3C\54\E9\B9\EB\2B\D5\20\3B\1C\3B\84\E0\A8\B2\F7\59\40\9B\A3\EA\C9\D9\1D\40\2D\CC\0C\C8\F8\96\12\29\AC\91\87\B4\2B\4D\E1\00\00\0F\00\00\84\08\04\00\80\5A\74\7C\5D\88\FA\9B\D2\E5\5A\B0\85\A6\10\15\B7\21\1F\82\4C\D4\84\14\5A\B3\FF\52\F1\FD\A8\47\7B\0B\7A\BC\90\DB\78\E2\D3\3A\5C\14\1A\07\86\53\FA\6B\EF\78\0C\5E\A2\48\EE\AA\A7\85\C4\F3\94\CA\B6\D3\0B\BE\8D\48\59\EE\51\1F\60\29\57\B1\54\11\AC\02\76\71\45\9E\46\44\5C\9E\A5\8C\18\1E\81\8E\95\B8\C3\FB\0B\F3\27\84\09\D3\BE\15\2A\3D\A5\04\3E\06\3D\DA\65\CD\F5\AE\A2\0D\53\DF\AC\D4\2F\74\F3\14\00\00\20\9B\9B\14\1D\90\63\37\FB\D2\CB\DC\E7\1D\F4\DE\DA\4A\B4\2C\30\95\72\CB\7F\FF\EE\54\54\B7\8F\07\18") {addr_space = 0 : i32}  // 657 B
  llvm.mlir.global internal constant @r_srec("\17\03\03\02\A2\D1\FF\33\4A\56\F5\BF\F6\59\4A\07\CC\87\B5\80\23\3F\50\0F\45\E4\89\E7\F3\3A\F3\5E\DF\78\69\FC\F4\0A\A4\0A\A2\B8\EA\73\F8\48\A7\CA\07\61\2E\F9\F9\45\CB\96\0B\40\68\90\51\23\EA\78\B1\11\B4\29\BA\91\91\CD\05\D2\A3\89\28\0F\52\61\34\AA\DC\7F\C7\8C\4B\72\9D\F8\28\B5\EC\F7\B1\3B\D9\AE\FB\0E\57\F2\71\58\5B\8E\A9\BB\35\5C\7C\79\02\07\16\CF\B9\B1\18\3E\F3\AB\20\E3\7D\57\A6\B9\D7\47\76\09\AE\E6\E1\22\A4\CF\51\42\73\25\25\0C\7D\0E\50\92\89\44\4C\9B\3A\64\8F\1D\71\03\5D\2E\D6\5B\0E\3C\DD\0C\BA\E8\BF\2D\0B\22\78\12\CB\B3\60\98\72\55\CC\74\41\10\C4\53\BA\A4\FC\D6\10\92\8D\80\98\10\E4\B7\ED\1A\8F\D9\91\F0\6A\A6\24\82\04\79\7E\36\A6\A7\3B\70\A2\55\9C\09\EA\D6\86\94\5B\A2\46\AB\66\E5\ED\D8\04\4B\4C\6D\E3\FC\F2\A8\94\41\AC\66\27\2F\D8\FB\33\0E\F8\19\05\79\B3\68\45\96\C9\60\BD\59\6E\EA\52\0A\56\A8\D6\50\F5\63\AA\D2\74\09\96\0D\CA\63\D3\E6\88\61\1E\A5\E2\2F\44\15\CF\95\38\D5\1A\20\0C\27\03\42\72\96\8A\26\4E\D6\54\0C\84\83\8D\89\F7\2C\24\46\1A\AD\6D\26\F5\9E\CA\BA\9A\CB\BB\31\7B\66\D9\02\F4\F2\92\A3\6A\C1\B6\39\C6\37\CE\34\31\17\B6\59\62\22\45\31\7B\49\EE\DA\0C\62\58\F1\00\D7\D9\61\FF\B1\38\64\7E\92\EA\33\0F\AE\EA\6D\FA\31\C7\A8\4D\C3\BD\7E\1B\7A\6C\71\78\AF\36\87\90\18\E3\F2\52\10\7F\24\3D\24\3D\C7\33\9D\56\84\C8\B0\37\8B\F3\02\44\DA\8C\87\C8\43\F5\E5\6E\B4\C5\E8\28\0A\2B\48\05\2C\F9\3B\16\49\9A\66\DB\7C\CA\71\E4\59\94\26\F7\D4\61\E6\6F\99\88\2B\D8\9F\C5\08\00\BE\CC\A6\2D\6C\74\11\6D\BD\29\72\FD\A1\FA\80\F8\5D\F8\81\ED\BE\5A\37\66\89\36\B3\35\58\3B\59\91\86\DC\5C\69\18\A3\96\FA\48\A1\81\D6\B6\FA\4F\9D\62\D5\13\AF\BB\99\2F\2B\99\2F\67\F8\AF\E6\7F\76\91\3F\A3\88\CB\56\30\C8\CA\01\E0\C6\5D\11\C6\6A\1E\2A\C4\C8\59\77\B7\C7\A6\99\9B\BF\10\DC\35\AE\69\F5\51\56\14\63\6C\0B\9B\68\C1\9E\D2\E3\1C\0B\3B\66\76\30\38\EB\BA\42\F3\B3\8E\DC\03\99\F3\A9\F2\3F\AA\63\97\8C\31\7F\C9\FA\66\A7\3F\60\F0\50\4D\E9\3B\5B\84\5E\27\55\92\C1\23\35\EE\34\0B\BC\4F\DD\D5\02\78\40\16\E4\B3\BE\7E\F0\4D\DA\49\F4\B4\40\A3\0C\B5\D2\AF\93\98\28\FD\4A\E3\79\4E\44\F9\4D\F5\A6\31\ED\E4\2C\17\19\BF\DA\BF\02\53\FE\51\75\BE\89\8E\75\0E\DC\53\37\0D\2B") {addr_space = 0 : i32}  // 679 B
  llvm.mlir.global internal constant @r_sfin("\9B\9B\14\1D\90\63\37\FB\D2\CB\DC\E7\1D\F4\DE\DA\4A\B4\2C\30\95\72\CB\7F\FF\EE\54\54\B7\8F\07\18") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @r_cfin("\A8\EC\43\6D\67\76\34\AE\52\5A\C1\FC\EB\E1\1A\03\9E\C1\76\94\FA\C6\E9\85\27\B6\42\F2\ED\D5\CE\61") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @r_cap("\9E\40\64\6C\E7\9A\7F\9D\C0\5A\F8\88\9B\CE\65\52\87\5A\FA\0B\06\DF\00\87\F7\92\EB\B7\C1\75\04\A5") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @r_sap("\A1\1A\F9\F0\55\31\F8\56\AD\47\11\6B\45\A9\50\32\82\04\B4\F4\4B\FB\6B\3A\4B\4F\1F\3F\CB\63\16\43") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @r_exp("\FE\22\F8\81\17\6E\DA\18\EB\8F\44\52\9E\67\92\C5\0C\9A\3F\89\45\2F\68\D8\AE\31\1B\43\09\D3\CF\50") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @r_cfinrec("\17\03\03\00\35\75\EC\4D\C2\38\CC\E6\0B\29\80\44\A7\1E\21\9C\56\CC\77\B0\51\7F\E9\B9\3C\7A\4B\FC\44\D8\7F\38\F8\03\38\AC\98\FC\46\DE\B3\84\BD\1C\AE\AC\AB\68\67\D7\26\C4\05\46") {addr_space = 0 : i32}  // 58 B
  llvm.mlir.global internal constant @r_sap_key("\9F\02\28\3B\6C\9C\07\EF\C2\6B\B9\F2\AC\92\E3\56") {addr_space = 0 : i32}  // 16 B
  llvm.mlir.global internal constant @r_sap_iv("\CF\78\2B\88\DD\83\54\9A\AD\F1\E9\84") {addr_space = 0 : i32}  // 12 B
  llvm.mlir.global internal constant @r_cap_key("\17\42\2D\DA\59\6E\D5\D9\AC\D8\90\E3\C6\3F\50\51") {addr_space = 0 : i32}  // 16 B
  llvm.mlir.global internal constant @r_cap_iv("\5B\78\92\3D\EE\08\57\90\33\E5\23\D9") {addr_space = 0 : i32}  // 12 B
  llvm.mlir.global internal constant @r_resm("\7D\F2\35\F2\03\1D\2A\05\12\87\D0\2B\02\41\B0\BF\DA\F8\6C\C8\56\23\1F\2D\5A\BA\46\C4\34\EC\19\6C") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @r_psk("\4E\CD\0E\B6\EC\3B\4D\87\F5\D6\02\8F\92\2C\A4\C5\85\1A\27\7F\D4\13\11\C9\E6\2D\2C\94\92\E1\C4\F3") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @r_nst("\04\00\00\C9\00\00\00\1E\FA\D6\AA\C5\02\00\00\00\B2\2C\03\5D\82\93\59\EE\5F\F7\AF\4E\C9\00\00\00\00\26\2A\64\94\DC\48\6D\2C\8A\34\CB\33\FA\90\BF\1B\00\70\AD\3C\49\88\83\C9\36\7C\09\A2\BE\78\5A\BC\55\CD\22\60\97\A3\A9\82\11\72\83\F8\2A\03\A1\43\EF\D3\FF\5D\D3\6D\64\E8\61\BE\7F\D6\1D\28\27\DB\27\9C\CE\14\50\77\D4\54\A3\66\4D\4E\6D\A4\D2\9E\E0\37\25\A6\A4\DA\FC\D0\FC\67\D2\AE\A7\05\29\51\3E\3D\A2\67\7F\A5\90\6C\5B\3F\7D\8F\92\F2\28\BD\A4\0D\DA\72\14\70\F9\FB\F2\97\B5\AE\A6\17\64\6F\AC\5C\03\27\2E\97\07\27\C6\21\A7\91\41\EF\5F\7D\E6\50\5E\5B\FB\C3\88\E9\33\43\69\40\93\93\4A\E4\D3\57\00\08\00\2A\00\04\00\00\04\00") {addr_space = 0 : i32}  // 205 B
  llvm.mlir.global internal constant @r_nstrec("\17\03\03\00\DE\3A\6B\8F\90\41\4A\97\D6\95\9C\34\87\68\0D\E5\13\4A\2B\24\0E\6C\FF\AC\11\6E\95\D4\1D\6A\F8\F6\B5\80\DC\F3\D1\1D\63\C7\58\DB\28\9A\01\59\40\25\2F\55\71\3E\06\1D\C1\3E\07\88\91\A3\8E\FB\CF\57\53\AD\8E\F1\70\AD\3C\73\53\D1\6D\9D\A7\73\B9\CA\7F\2B\9F\A1\B6\C0\D4\A3\D0\3F\75\E0\9C\30\BA\1E\62\97\2A\C4\6F\75\F7\B9\81\BE\63\43\9B\29\99\CE\13\06\46\15\13\98\91\D5\E4\C5\B4\06\F1\6E\3F\C1\81\A7\7C\A4\75\84\00\25\DB\2F\0A\77\F8\1B\5A\B0\5B\94\C0\13\46\75\5F\69\23\2C\86\51\9D\86\CB\EE\AC\87\AA\C3\47\D1\43\F9\60\5D\64\F6\50\DB\4D\02\3E\70\E9\52\CA\49\FE\51\37\12\1C\74\BC\26\97\68\7E\24\87\46\D6\DF\35\30\05\F3\BC\E1\86\96\12\9C\81\53\55\6B\3B\6C\67\79\B3\7B\F1\59\85\68\4F") {addr_space = 0 : i32}  // 227 B
  llvm.mlir.global internal constant @r_capp("\00\01\02\03\04\05\06\07\08\09\0A\0B\0C\0D\0E\0F\10\11\12\13\14\15\16\17\18\19\1A\1B\1C\1D\1E\1F\20\21\22\23\24\25\26\27\28\29\2A\2B\2C\2D\2E\2F\30\31") {addr_space = 0 : i32}  // 50 B
  llvm.mlir.global internal constant @r_capprec("\17\03\03\00\43\A2\3F\70\54\B6\2C\94\D0\AF\FA\FE\82\28\BA\55\CB\EF\AC\EA\42\F9\14\AA\66\BC\AB\3F\2B\98\19\A8\A5\B4\6B\39\5B\D5\4A\9A\20\44\1E\2B\62\97\4E\1F\5A\62\92\A2\97\70\14\BD\1E\3D\EA\E6\3A\EE\BB\21\69\49\15\E4") {addr_space = 0 : i32}  // 72 B
  llvm.mlir.global internal constant @r_sapprec("\17\03\03\00\43\2E\93\7E\11\EF\4A\C7\40\E5\38\AD\36\00\5F\C4\A4\69\32\FC\32\25\D0\5F\82\AA\1B\36\E3\0E\FA\F9\7D\90\E6\DF\FC\60\2D\CB\50\1A\59\A8\FC\C4\9C\4B\F2\E5\F0\A2\1C\00\47\C2\AB\F3\32\54\0D\D0\32\E1\67\C2\95\5D") {addr_space = 0 : i32}  // 72 B
  llvm.mlir.global internal constant @r_calert("\17\03\03\00\13\C9\87\27\60\65\56\66\B7\4D\7F\F1\15\3E\FD\6D\B6\D0\B0\E3") {addr_space = 0 : i32}  // 24 B
  llvm.mlir.global internal constant @r_salert("\17\03\03\00\13\B5\8F\D6\71\66\EB\F5\99\D2\47\20\CF\BE\7E\FA\7A\88\64\A9") {addr_space = 0 : i32}  // 24 B
  llvm.mlir.global internal constant @r_res_early("\9B\21\88\E9\B2\FC\6D\64\D7\1D\C3\29\90\0E\20\BB\41\91\50\00\F6\78\AA\83\9C\BB\79\7C\B7\D8\33\2C") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @r_binder_prefix("\01\00\01\FC\03\03\1B\C3\CE\B6\BB\E3\9C\FF\93\83\55\B5\A5\0A\DB\6D\B2\1B\7A\6A\F6\49\D7\B4\BC\41\9D\78\76\48\7D\95\00\00\06\13\01\13\03\13\02\01\00\01\CD\00\00\00\0B\00\09\00\00\06\73\65\72\76\65\72\FF\01\00\01\00\00\0A\00\14\00\12\00\1D\00\17\00\18\00\19\01\00\01\01\01\02\01\03\01\04\00\33\00\26\00\24\00\1D\00\20\E4\FF\B6\8A\C0\5F\8D\96\C9\9D\A2\66\98\34\6C\6B\E1\64\82\BA\DD\DA\FE\05\1A\66\B4\F1\8D\66\8F\0B\00\2A\00\00\00\2B\00\03\02\03\04\00\0D\00\20\00\1E\04\03\05\03\06\03\02\03\08\04\08\05\08\06\04\01\05\01\06\01\02\01\04\02\05\02\06\02\02\02\00\2D\00\02\01\01\00\1C\00\02\40\01\00\15\00\57\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\29\00\DD\00\B8\00\B2\2C\03\5D\82\93\59\EE\5F\F7\AF\4E\C9\00\00\00\00\26\2A\64\94\DC\48\6D\2C\8A\34\CB\33\FA\90\BF\1B\00\70\AD\3C\49\88\83\C9\36\7C\09\A2\BE\78\5A\BC\55\CD\22\60\97\A3\A9\82\11\72\83\F8\2A\03\A1\43\EF\D3\FF\5D\D3\6D\64\E8\61\BE\7F\D6\1D\28\27\DB\27\9C\CE\14\50\77\D4\54\A3\66\4D\4E\6D\A4\D2\9E\E0\37\25\A6\A4\DA\FC\D0\FC\67\D2\AE\A7\05\29\51\3E\3D\A2\67\7F\A5\90\6C\5B\3F\7D\8F\92\F2\28\BD\A4\0D\DA\72\14\70\F9\FB\F2\97\B5\AE\A6\17\64\6F\AC\5C\03\27\2E\97\07\27\C6\21\A7\91\41\EF\5F\7D\E6\50\5E\5B\FB\C3\88\E9\33\43\69\40\93\93\4A\E4\D3\57\FA\D6\AA\CB") {addr_space = 0 : i32}  // 477 B
  llvm.mlir.global internal constant @r_binder_key("\69\FE\13\1A\3B\BA\D5\D6\3C\64\EE\BC\C3\0E\39\5B\9D\81\07\72\6A\13\D0\74\E3\89\DB\C8\A4\E4\72\56") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @r_binder("\3A\DD\4F\B2\D8\FD\F8\22\A0\CA\3C\F7\67\8E\F5\E8\8D\AE\99\01\41\C5\92\4D\57\BB\6F\A3\1B\9E\5F\9D") {addr_space = 0 : i32}  // 32 B

  llvm.mlir.global internal constant @r0_tail("\00\21\20\3A\DD\4F\B2\D8\FD\F8\22\A0\CA\3C\F7\67\8E\F5\E8\8D\AE\99\01\41\C5\92\4D\57\BB\6F\A3\1B\9E\5F\9D") {addr_space = 0 : i32}  // 35 B: binders list
  llvm.mlir.global internal constant @r0_ch_hash("\08\AD\0F\A0\5D\7C\72\33\B1\77\5B\A2\FF\9F\4C\5B\8B\59\27\6B\7F\22\7F\13\A9\76\24\5F\5D\96\09\13") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @r0_cet("\3F\BB\E6\A6\0D\EB\66\C3\0A\32\79\5A\BA\0E\FF\7E\AA\10\10\55\86\E7\BE\5C\09\67\8D\63\B6\CA\AB\62") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @r0_eem("\B2\02\68\66\61\09\37\D7\42\3E\5B\E9\08\62\CC\F2\4C\0E\60\91\18\6D\34\F8\12\08\9F\F5\BE\2E\F7\DF") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @r0_key("\92\02\05\A5\B7\BF\21\15\E6\FC\5C\29\42\83\4F\54") {addr_space = 0 : i32}  // 16 B
  llvm.mlir.global internal constant @r0_iv("\6D\47\5F\09\93\C8\E5\64\61\0D\B2\B9") {addr_space = 0 : i32}  // 12 B
  llvm.mlir.global internal constant @r0_rec("\17\03\03\00\17\AB\1D\F4\20\E7\5C\45\7A\7C\C5\D2\84\4F\76\D5\AE\E4\B4\ED\BF\04\9B\E0") {addr_space = 0 : i32}  // 28 B
  // acc, or code when acc is still 0 and v != want.
  func.func private @chki(%v: i64, %want: i64, %code: i64, %acc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %ne = arith.cmpi ne, %v, %want : i64
    %first = arith.cmpi eq, %acc, %c0 : i64
    %f = arith.andi %ne, %first : i1
    %o = arith.select %f, %code, %acc : i64
    return %o : i64
  }
  // Finished handshake message 14 00 00 20 || verify_data into out[36].
  func.func private @fin_msg(%out: !llvm.ptr, %vd: !llvm.ptr) {
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    // Bytes 14 00 00 20 as a little-endian word.
    %hdr = arith.constant 536870932 : i32
    llvm.store %hdr, %out {alignment = 1 : i64} : i32, !llvm.ptr
    %d = llvm.getelementptr %out[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r = llvm.call @memcpy(%d, %vd, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return
  }

  func.func @test_tls_rfc8448_secrets() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c36 = arith.constant 36 : i64
    %c90 = arith.constant 90 : i64
    %c196 = arith.constant 196 : i64
    %c621 = arith.constant 621 : i64
    %suite = arith.constant 4865 : i64
    %size = arith.constant 1536 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %o32 = arith.constant 32 : i64
    %o64 = arith.constant 64 : i64
    %o96 = arith.constant 96 : i64
    %o128 = arith.constant 128 : i64
    %o160 = arith.constant 160 : i64
    %o192 = arith.constant 192 : i64
    %o224 = arith.constant 224 : i64
    %o256 = arith.constant 256 : i64
    %o288 = arith.constant 288 : i64
    %o320 = arith.constant 320 : i64
    %o352 = arith.constant 352 : i64
    %o384 = arith.constant 384 : i64
    %o448 = arith.constant 448 : i64
    %o480 = arith.constant 480 : i64
    %o512 = arith.constant 512 : i64
    %o544 = arith.constant 544 : i64
    %o576 = arith.constant 576 : i64
    %o1024 = arith.constant 1024 : i64
    %shared = llvm.getelementptr %buf[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %early = llvm.getelementptr %buf[%o32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %derived = llvm.getelementptr %buf[%o64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %hs = llvm.getelementptr %buf[%o96] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %chs = llvm.getelementptr %buf[%o128] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %shs = llvm.getelementptr %buf[%o160] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %master = llvm.getelementptr %buf[%o192] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cap = llvm.getelementptr %buf[%o224] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %sap = llvm.getelementptr %buf[%o256] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %exp = llvm.getelementptr %buf[%o288] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %resm = llvm.getelementptr %buf[%o320] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %psk = llvm.getelementptr %buf[%o352] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %hash = llvm.getelementptr %buf[%o384] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %key = llvm.getelementptr %buf[%o448] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %iv = llvm.getelementptr %buf[%o480] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %fin = llvm.getelementptr %buf[%o512] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %empty = llvm.getelementptr %buf[%o544] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %th = llvm.getelementptr %buf[%o576] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %msg = llvm.getelementptr %buf[%o1024] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ld = llvm.mlir.addressof @l_derived : !llvm.ptr
    // (EC)DHE
    %cpriv = llvm.mlir.addressof @r_cpriv : !llvm.ptr
    %spub = llvm.mlir.addressof @r_spub : !llvm.ptr
    %xok = func.call @x25519(%shared, %cpriv, %spub) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %a0 = func.call @chki(%xok, %c1, %c1, %c0) : (i64, i64, i64, i64) -> i64
    %rikm = llvm.mlir.addressof @r_ikm : !llvm.ptr
    %a1_eq = func.call @t_memeq(%shared, %rikm, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a1 = func.call @t_expect(%a0, %a1_eq, %c1) : (i64, i1, i64) -> i64
    // Early and handshake secrets.
    func.call @tls_th_init(%th) : (!llvm.ptr) -> ()
    func.call @tls_th_hash(%th, %c32, %empty) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @tls13_extract(%c32, %early, %null, %c0, %null, %c0) : (i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %rearly = llvm.mlir.addressof @r_early : !llvm.ptr
    %a2_eq = func.call @t_memeq(%early, %rearly, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a2 = func.call @t_expect(%a1, %a2_eq, %c2) : (i64, i1, i64) -> i64
    %d1 = func.call @tls13_derive_secret(%c32, %derived, %early, %ld, %c7, %empty) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    func.call @tls13_extract(%c32, %hs, %derived, %c32, %shared, %c32) : (i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %rhs = llvm.mlir.addressof @r_hs : !llvm.ptr
    %c3 = arith.constant 3 : i64
    %a3_eq = func.call @t_memeq(%hs, %rhs, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a3 = func.call @t_expect(%a2, %a3_eq, %c3) : (i64, i1, i64) -> i64
    %ch = llvm.mlir.addressof @r_ch : !llvm.ptr
    %sh = llvm.mlir.addressof @r_sh : !llvm.ptr
    func.call @tls_th_update(%th, %ch, %c196) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_th_update(%th, %sh, %c90) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_th_hash(%th, %c32, %hash) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %lchs = llvm.mlir.addressof @l_chs : !llvm.ptr
    %lshs = llvm.mlir.addressof @l_shs : !llvm.ptr
    %d2 = func.call @tls13_derive_secret(%c32, %chs, %hs, %lchs, %c12, %hash) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %d3 = func.call @tls13_derive_secret(%c32, %shs, %hs, %lshs, %c12, %hash) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %rchs = llvm.mlir.addressof @r_chs : !llvm.ptr
    %rshs = llvm.mlir.addressof @r_shs : !llvm.ptr
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %a4_eq = func.call @t_memeq(%chs, %rchs, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a4 = func.call @t_expect(%a3, %a4_eq, %c4) : (i64, i1, i64) -> i64
    %a5_eq = func.call @t_memeq(%shs, %rshs, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a5 = func.call @t_expect(%a4, %a5_eq, %c5) : (i64, i1, i64) -> i64
    // Handshake traffic keys.
    %k1 = func.call @tls13_traffic_keys(%suite, %shs, %key, %iv) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %rsk = llvm.mlir.addressof @r_shs_key : !llvm.ptr
    %rsi = llvm.mlir.addressof @r_shs_iv : !llvm.ptr
    %c6 = arith.constant 6 : i64
    %a6_eq = func.call @t_memeq(%key, %rsk, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a6 = func.call @t_expect(%a5, %a6_eq, %c6) : (i64, i1, i64) -> i64
    %a7_eq = func.call @t_memeq(%iv, %rsi, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a7 = func.call @t_expect(%a6, %a7_eq, %c7) : (i64, i1, i64) -> i64
    %k2 = func.call @tls13_traffic_keys(%suite, %chs, %key, %iv) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %rck = llvm.mlir.addressof @r_chs_key : !llvm.ptr
    %rci = llvm.mlir.addressof @r_chs_iv : !llvm.ptr
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %a8_eq = func.call @t_memeq(%key, %rck, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a8 = func.call @t_expect(%a7, %a8_eq, %c8) : (i64, i1, i64) -> i64
    %a9_eq = func.call @t_memeq(%iv, %rci, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a9 = func.call @t_expect(%a8, %a9_eq, %c9) : (i64, i1, i64) -> i64
    // Server Finished over CH..CertificateVerify.
    %sfl = llvm.mlir.addressof @r_sflight : !llvm.ptr
    func.call @tls_th_update(%th, %sfl, %c621) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_th_hash(%th, %c32, %hash) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @tls13_finished(%c32, %fin, %shs, %hash) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %rsfin = llvm.mlir.addressof @r_sfin : !llvm.ptr
    %a10_eq = func.call @t_memeq(%fin, %rsfin, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a10 = func.call @t_expect(%a9, %a10_eq, %c10) : (i64, i1, i64) -> i64
    %sfmsg = llvm.getelementptr %sfl[%c621] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @tls_th_update(%th, %sfmsg, %c36) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_th_hash(%th, %c32, %hash) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    // Master secret and application secrets.
    %d4 = func.call @tls13_derive_secret(%c32, %derived, %hs, %ld, %c7, %empty) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    func.call @tls13_extract(%c32, %master, %derived, %c32, %null, %c0) : (i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %rmaster = llvm.mlir.addressof @r_master : !llvm.ptr
    %c11 = arith.constant 11 : i64
    %a11_eq = func.call @t_memeq(%master, %rmaster, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a11 = func.call @t_expect(%a10, %a11_eq, %c11) : (i64, i1, i64) -> i64
    %lcap = llvm.mlir.addressof @l_cap : !llvm.ptr
    %lsap = llvm.mlir.addressof @l_sap : !llvm.ptr
    %lexp = llvm.mlir.addressof @l_exp : !llvm.ptr
    %d5 = func.call @tls13_derive_secret(%c32, %cap, %master, %lcap, %c12, %hash) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %d6 = func.call @tls13_derive_secret(%c32, %sap, %master, %lsap, %c12, %hash) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %d7 = func.call @tls13_derive_secret(%c32, %exp, %master, %lexp, %c10, %hash) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %rcap = llvm.mlir.addressof @r_cap : !llvm.ptr
    %rsap = llvm.mlir.addressof @r_sap : !llvm.ptr
    %rexp = llvm.mlir.addressof @r_exp : !llvm.ptr
    %c12x = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %a12_eq = func.call @t_memeq(%cap, %rcap, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a12 = func.call @t_expect(%a11, %a12_eq, %c12x) : (i64, i1, i64) -> i64
    %a13_eq = func.call @t_memeq(%sap, %rsap, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a13 = func.call @t_expect(%a12, %a13_eq, %c13) : (i64, i1, i64) -> i64
    %a14_eq = func.call @t_memeq(%exp, %rexp, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a14 = func.call @t_expect(%a13, %a14_eq, %c14) : (i64, i1, i64) -> i64
    // Client Finished over CH..server Finished.
    func.call @tls13_finished(%c32, %fin, %chs, %hash) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %rcfin = llvm.mlir.addressof @r_cfin : !llvm.ptr
    %c15 = arith.constant 15 : i64
    %a15_eq = func.call @t_memeq(%fin, %rcfin, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a15 = func.call @t_expect(%a14, %a15_eq, %c15) : (i64, i1, i64) -> i64
    // Application traffic keys.
    %k3 = func.call @tls13_traffic_keys(%suite, %sap, %key, %iv) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %rak = llvm.mlir.addressof @r_sap_key : !llvm.ptr
    %rai = llvm.mlir.addressof @r_sap_iv : !llvm.ptr
    %c16x = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %a16_eq = func.call @t_memeq(%key, %rak, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a16 = func.call @t_expect(%a15, %a16_eq, %c16x) : (i64, i1, i64) -> i64
    %a17_eq = func.call @t_memeq(%iv, %rai, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a17 = func.call @t_expect(%a16, %a17_eq, %c17) : (i64, i1, i64) -> i64
    %k4 = func.call @tls13_traffic_keys(%suite, %cap, %key, %iv) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %rbk = llvm.mlir.addressof @r_cap_key : !llvm.ptr
    %rbi = llvm.mlir.addressof @r_cap_iv : !llvm.ptr
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %a18_eq = func.call @t_memeq(%key, %rbk, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a18 = func.call @t_expect(%a17, %a18_eq, %c18) : (i64, i1, i64) -> i64
    %a19_eq = func.call @t_memeq(%iv, %rbi, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a19 = func.call @t_expect(%a18, %a19_eq, %c19) : (i64, i1, i64) -> i64
    // Resumption master secret over CH..client Finished, and the PSK.
    func.call @fin_msg(%msg, %fin) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @tls_th_update(%th, %msg, %c36) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_th_hash(%th, %c32, %hash) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %lres = llvm.mlir.addressof @l_res : !llvm.ptr
    %d8 = func.call @tls13_derive_secret(%c32, %resm, %master, %lres, %c10, %hash) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %rresm = llvm.mlir.addressof @r_resm : !llvm.ptr
    %c20 = arith.constant 20 : i64
    %a20_eq = func.call @t_memeq(%resm, %rresm, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a20 = func.call @t_expect(%a19, %a20_eq, %c20) : (i64, i1, i64) -> i64
    %lrs = llvm.mlir.addressof @l_resumption : !llvm.ptr
    %n00 = llvm.mlir.addressof @nonce00 : !llvm.ptr
    %d9 = func.call @tls13_expand_label(%c32, %psk, %c32, %resm, %lrs, %c10, %n00, %c2) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %rpsk = llvm.mlir.addressof @r_psk : !llvm.ptr
    %c21 = arith.constant 21 : i64
    %a21_eq = func.call @t_memeq(%psk, %rpsk, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a21 = func.call @t_expect(%a20, %a21_eq, %c21) : (i64, i1, i64) -> i64
    // Every derivation reported success.
    %e0 = arith.ori %d1, %d2 : i64
    %e1 = arith.ori %e0, %d3 : i64
    %e2 = arith.ori %e1, %d4 : i64
    %e3 = arith.ori %e2, %d5 : i64
    %e4 = arith.ori %e3, %d6 : i64
    %e5 = arith.ori %e4, %d7 : i64
    %e6 = arith.ori %e5, %d8 : i64
    %e7 = arith.ori %e6, %d9 : i64
    %e8 = arith.ori %e7, %k1 : i64
    %e9 = arith.ori %e8, %k2 : i64
    %e10 = arith.ori %e9, %k3 : i64
    %e11 = arith.ori %e10, %k4 : i64
    %c22 = arith.constant 22 : i64
    %a22 = func.call @chki(%e11, %c0, %c22, %a21) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %a22 : i64
  }

  // Opens the reclen-byte record rec as a batch of one: copied to scratch
  // and opened in place there, the plaintext copied to out.  Returns the
  // plaintext length or the error; the content type goes to tp.
  func.func private @open1(%a: !llvm.ptr, %rec: !llvm.ptr, %reclen: i64, %out: !llvm.ptr, %tp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2048 = arith.constant 2048 : i64
    %scr = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    "llvm.intr.memcpy"(%scr, %rec, %reclen) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %recs = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.store %scr, %recs : !llvm.ptr, !llvm.ptr
    %lens = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %k = func.call @tls_record_open_batch(%a, %recs, %c1, %lens, %tp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %n = llvm.load %lens : !llvm.ptr -> i64
    %ok = arith.cmpi sge, %n, %c0 : i64
    scf.if %ok {
      %pt = llvm.getelementptr %scr[5] : (!llvm.ptr) -> !llvm.ptr, i8
      "llvm.intr.memcpy"(%out, %pt, %n) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    llvm.call @free(%scr) : (!llvm.ptr) -> ()
    // k is the first failing index: 0 exactly when the record failed.
    %fail = arith.cmpi eq, %k, %c0 : i64
    %m999 = arith.constant -999 : i64
    %agree = arith.cmpi ne, %fail, %ok : i1
    %r = arith.select %agree, %n, %m999 : i64
    return %r : i64
  }

  // Seals (type, in, len) with a and compares the record with want.
  func.func private @seal_chk(%a: !llvm.ptr, %type: i64, %in: !llvm.ptr, %len: i64, %out: !llvm.ptr, %want: !llvm.ptr, %wlen: i64, %code: i64, %acc: i64) -> i64 {
    %n = func.call @tls_record_seal(%a, %type, %in, %len, %out) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %a1 = func.call @chki(%n, %wlen, %code, %acc) : (i64, i64, i64, i64) -> i64
    %a2_eq = func.call @t_memeq(%out, %want, %wlen) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a2 = func.call @t_expect(%a1, %a2_eq, %code) : (i64, i1, i64) -> i64
    return %a2 : i64
  }

  // The NewSessionTicket (227 B), data (72 B) and close_notify (24 B)
  // records back to back, opened with a keyed by sap as one batch;
  // tamper = 1 flips a ciphertext bit of the data record first.  Checks
  // every result (index 1 bad_record_mac when tampered).
  func.func private @batch3(%a: !llvm.ptr, %sap: !llvm.ptr, %r0: !llvm.ptr, %r1: !llvm.ptr, %r2: !llvm.ptr, %nst: !llvm.ptr, %capp: !llvm.ptr, %tamper: i64, %code: i64, %acc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c21 = arith.constant 21 : i64
    %c22 = arith.constant 22 : i64
    %c23 = arith.constant 23 : i64
    %c24 = arith.constant 24 : i64
    %c50 = arith.constant 50 : i64
    %c72 = arith.constant 72 : i64
    %c205 = arith.constant 205 : i64
    %c227 = arith.constant 227 : i64
    %c299 = arith.constant 299 : i64
    %c512 = arith.constant 512 : i64
    %emac = arith.constant -276 : i64
    %suite = arith.constant 4865 : i64
    %i = func.call @tls_aead_init(%a, %suite, %sap) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %buf = llvm.call @alloc_zeroed(%c512) : (i64) -> !llvm.ptr
    %b1 = llvm.getelementptr %buf[227] : (!llvm.ptr) -> !llvm.ptr, i8
    %b2 = llvm.getelementptr %buf[299] : (!llvm.ptr) -> !llvm.ptr, i8
    "llvm.intr.memcpy"(%buf, %r0, %c227) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    "llvm.intr.memcpy"(%b1, %r1, %c72) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    "llvm.intr.memcpy"(%b2, %r2, %c24) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t = arith.cmpi ne, %tamper, %c0 : i64
    scf.if %t {
      %p = llvm.getelementptr %b1[9] : (!llvm.ptr) -> !llvm.ptr, i8
      %v = llvm.load %p : !llvm.ptr -> i8
      %bit = arith.constant 4 : i8
      %x = arith.xori %v, %bit : i8
      llvm.store %x, %p : i8, !llvm.ptr
    }
    %recs = llvm.alloca %c3 x !llvm.ptr : (i64) -> !llvm.ptr
    %rp1 = llvm.getelementptr %recs[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %rp2 = llvm.getelementptr %recs[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %buf, %recs : !llvm.ptr, !llvm.ptr
    llvm.store %b1, %rp1 : !llvm.ptr, !llvm.ptr
    llvm.store %b2, %rp2 : !llvm.ptr, !llvm.ptr
    %lens = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %types = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %k = func.call @tls_record_open_batch(%a, %recs, %c3, %lens, %types) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %wk = arith.select %t, %c1, %c3 : i64
    %a0 = func.call @chki(%k, %wk, %code, %acc) : (i64, i64, i64, i64) -> i64
    %l0 = llvm.load %lens : !llvm.ptr -> i64
    %lp1 = llvm.getelementptr %lens[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %l1 = llvm.load %lp1 : !llvm.ptr -> i64
    %lp2 = llvm.getelementptr %lens[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %l2 = llvm.load %lp2 : !llvm.ptr -> i64
    %t0 = llvm.load %types : !llvm.ptr -> i64
    %tp2 = llvm.getelementptr %types[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %t2 = llvm.load %tp2 : !llvm.ptr -> i64
    %a1 = func.call @chki(%l0, %c205, %code, %a0) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @chki(%t0, %c22, %code, %a1) : (i64, i64, i64, i64) -> i64
    %wl1 = arith.select %t, %emac, %c50 : i64
    %a3 = func.call @chki(%l1, %wl1, %code, %a2) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @chki(%l2, %c2, %code, %a3) : (i64, i64, i64, i64) -> i64
    %a5 = func.call @chki(%t2, %c21, %code, %a4) : (i64, i64, i64, i64) -> i64
    %p0 = llvm.getelementptr %buf[5] : (!llvm.ptr) -> !llvm.ptr, i8
    %e0 = func.call @t_memeq(%p0, %nst, %c205) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a6 = func.call @t_expect(%a5, %e0, %code) : (i64, i1, i64) -> i64
    %a7 = scf.if %t -> (i64) {
      scf.yield %a6 : i64
    } else {
      %tp1 = llvm.getelementptr %types[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %t1 = llvm.load %tp1 : !llvm.ptr -> i64
      %x = func.call @chki(%t1, %c23, %code, %a6) : (i64, i64, i64, i64) -> i64
      %p1 = llvm.getelementptr %b1[5] : (!llvm.ptr) -> !llvm.ptr, i8
      %e1 = func.call @t_memeq(%p1, %capp, %c50) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %y = func.call @t_expect(%x, %e1, %code) : (i64, i1, i64) -> i64
      scf.yield %y : i64
    }
    %a8 = func.call @chki(%i, %c0, %code, %a7) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %a8 : i64
  }

  func.func @test_tls_rfc8448_records() -> i64 attributes {test.pure} {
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
    %c21 = arith.constant 21 : i64
    %c22 = arith.constant 22 : i64
    %c23 = arith.constant 23 : i64
    %c24 = arith.constant 24 : i64
    %c36 = arith.constant 36 : i64
    %c50 = arith.constant 50 : i64
    %c58 = arith.constant 58 : i64
    %c72 = arith.constant 72 : i64
    %c205 = arith.constant 205 : i64
    %c227 = arith.constant 227 : i64
    %c657 = arith.constant 657 : i64
    %c679 = arith.constant 679 : i64
    %asz = layout.size @tls_aead
    %c1024 = arith.constant 1024 : i64
    %emac = arith.constant -276 : i64
    %suite = arith.constant 4865 : i64
    %one = arith.constant 1 : i64
    %tp = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    %a = llvm.call @alloc_zeroed(%asz) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc_zeroed(%c1024) : (i64) -> !llvm.ptr
    %msg = llvm.call @alloc_zeroed(%c1024) : (i64) -> !llvm.ptr
    %shs = llvm.mlir.addressof @r_shs : !llvm.ptr
    %chs = llvm.mlir.addressof @r_chs : !llvm.ptr
    %sap = llvm.mlir.addressof @r_sap : !llvm.ptr
    %cap = llvm.mlir.addressof @r_cap : !llvm.ptr
    // Server handshake flight, sealed then opened.
    %i1 = func.call @tls_aead_init(%a, %suite, %shs) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a0 = func.call @chki(%i1, %c0, %c1, %c0) : (i64, i64, i64, i64) -> i64
    %sfl = llvm.mlir.addressof @r_sflight : !llvm.ptr
    %srec = llvm.mlir.addressof @r_srec : !llvm.ptr
    %a1 = func.call @seal_chk(%a, %c22, %sfl, %c657, %out, %srec, %c679, %c2, %a0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %i2 = func.call @tls_aead_init(%a, %suite, %shs) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %n3 = func.call @open1(%a, %srec, %c679, %out, %tp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %a2 = func.call @chki(%n3, %c657, %c3, %a1) : (i64, i64, i64, i64) -> i64
    %t3 = llvm.load %tp : !llvm.ptr -> i64
    %a3 = func.call @chki(%t3, %c22, %c3, %a2) : (i64, i64, i64, i64) -> i64
    %a4_eq = func.call @t_memeq(%out, %sfl, %c657) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a4 = func.call @t_expect(%a3, %a4_eq, %c3) : (i64, i1, i64) -> i64
    // Client Finished; then the same record with one ciphertext bit flipped.
    %i3 = func.call @tls_aead_init(%a, %suite, %chs) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %rcfin = llvm.mlir.addressof @r_cfin : !llvm.ptr
    func.call @fin_msg(%msg, %rcfin) : (!llvm.ptr, !llvm.ptr) -> ()
    %cfrec = llvm.mlir.addressof @r_cfinrec : !llvm.ptr
    %a5 = func.call @seal_chk(%a, %c22, %msg, %c36, %out, %cfrec, %c58, %c4, %a4) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %i4 = func.call @tls_aead_init(%a, %suite, %chs) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %p9 = llvm.getelementptr %out[9] : (!llvm.ptr) -> !llvm.ptr, i8
    %b9 = llvm.load %p9 : !llvm.ptr -> i8
    %bit = arith.constant 4 : i8
    %f9 = arith.xori %b9, %bit : i8
    llvm.store %f9, %p9 : i8, !llvm.ptr
    %n6 = func.call @open1(%a, %out, %c58, %msg, %tp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %a6 = func.call @chki(%n6, %emac, %c5, %a5) : (i64, i64, i64, i64) -> i64
    // Server application traffic: NewSessionTicket, data, close_notify.
    %i5 = func.call @tls_aead_init(%a, %suite, %sap) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %nst = llvm.mlir.addressof @r_nst : !llvm.ptr
    %nstrec = llvm.mlir.addressof @r_nstrec : !llvm.ptr
    %a7 = func.call @seal_chk(%a, %c22, %nst, %c205, %out, %nstrec, %c227, %c6, %a6) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %capp = llvm.mlir.addressof @r_capp : !llvm.ptr
    %sapprec = llvm.mlir.addressof @r_sapprec : !llvm.ptr
    %a8 = func.call @seal_chk(%a, %c23, %capp, %c50, %out, %sapprec, %c72, %c7, %a7) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %alert = llvm.mlir.addressof @alert_close : !llvm.ptr
    %salert = llvm.mlir.addressof @r_salert : !llvm.ptr
    %a9 = func.call @seal_chk(%a, %c21, %alert, %c2, %out, %salert, %c24, %c8, %a8) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    // Client application traffic: data, close_notify.
    %i6 = func.call @tls_aead_init(%a, %suite, %cap) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %capprec = llvm.mlir.addressof @r_capprec : !llvm.ptr
    %a10 = func.call @seal_chk(%a, %c23, %capp, %c50, %out, %capprec, %c72, %c9, %a9) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %calert = llvm.mlir.addressof @r_calert : !llvm.ptr
    %a11 = func.call @seal_chk(%a, %c21, %alert, %c2, %out, %calert, %c24, %c10, %a10) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %e0 = arith.ori %i2, %i3 : i64
    %e1 = arith.ori %e0, %i4 : i64
    %e2 = arith.ori %e1, %i5 : i64
    %e3 = arith.ori %e2, %i6 : i64
    %a12x = func.call @chki(%e3, %c0, %c11, %a11) : (i64, i64, i64, i64) -> i64
    // The server's application flight opened as one batch, then with the
    // data record tampered.
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %a12y = func.call @batch3(%a, %sap, %nstrec, %sapprec, %salert, %nst, %capp, %c0, %c12, %a12x) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %a12 = func.call @batch3(%a, %sap, %nstrec, %sapprec, %salert, %nst, %capp, %c1, %c13, %a12y) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%msg) : (!llvm.ptr) -> ()
    return %a12 : i64
  }

  func.func @test_tls_rfc8448_binder() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %c32 = arith.constant 32 : i64
    %c477 = arith.constant 477 : i64
    %c1024 = arith.constant 1024 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = llvm.call @alloc_zeroed(%c1024) : (i64) -> !llvm.ptr
    %o64 = arith.constant 64 : i64
    %o128 = arith.constant 128 : i64
    %o192 = arith.constant 192 : i64
    %o256 = arith.constant 256 : i64
    %o320 = arith.constant 320 : i64
    %early = llvm.getelementptr %buf[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %empty = llvm.getelementptr %buf[%o64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %bk = llvm.getelementptr %buf[%o128] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %hash = llvm.getelementptr %buf[%o192] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %binder = llvm.getelementptr %buf[%o256] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %th = llvm.getelementptr %buf[%o320] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %psk = llvm.mlir.addressof @r_psk : !llvm.ptr
    func.call @tls13_extract(%c32, %early, %null, %c0, %psk, %c32) : (i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %re = llvm.mlir.addressof @r_res_early : !llvm.ptr
    %a1_eq = func.call @t_memeq(%early, %re, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a1 = func.call @t_expect(%c0, %a1_eq, %c1) : (i64, i1, i64) -> i64
    func.call @tls_th_init(%th) : (!llvm.ptr) -> ()
    func.call @tls_th_hash(%th, %c32, %empty) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %lb = llvm.mlir.addressof @l_binder : !llvm.ptr
    %d = func.call @tls13_derive_secret(%c32, %bk, %early, %lb, %c10, %empty) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %rbk = llvm.mlir.addressof @r_binder_key : !llvm.ptr
    %a2_eq = func.call @t_memeq(%bk, %rbk, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a2 = func.call @t_expect(%a1, %a2_eq, %c2) : (i64, i1, i64) -> i64
    %a2b = func.call @chki(%d, %c0, %c2, %a2) : (i64, i64, i64, i64) -> i64
    %prefix = llvm.mlir.addressof @r_binder_prefix : !llvm.ptr
    func.call @tls_th_update(%th, %prefix, %c477) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_th_hash(%th, %c32, %hash) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @tls13_finished(%c32, %binder, %bk, %hash) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %rb = llvm.mlir.addressof @r_binder : !llvm.ptr
    %a3_eq = func.call @t_memeq(%binder, %rb, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a3 = func.call @t_expect(%a2b, %a3_eq, %c3) : (i64, i1, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %a3 : i64
  }

  func.func @test_tls_rfc8448_early() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c23 = arith.constant 23 : i64
    %c28 = arith.constant 28 : i64
    %c32 = arith.constant 32 : i64
    %c35 = arith.constant 35 : i64
    %c477 = arith.constant 477 : i64
    %c512 = arith.constant 512 : i64
    %asz = layout.size @tls_aead
    %c2048 = arith.constant 2048 : i64
    %suite = arith.constant 4865 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = llvm.call @alloc_zeroed(%c2048) : (i64) -> !llvm.ptr
    %o32 = arith.constant 32 : i64
    %o64 = arith.constant 64 : i64
    %o96 = arith.constant 96 : i64
    %o128 = arith.constant 128 : i64
    %o160 = arith.constant 160 : i64
    %o192 = arith.constant 192 : i64
    %o256 = arith.constant 256 : i64
    %o704 = arith.constant 704 : i64
    %o1280 = arith.constant 1280 : i64
    %early = llvm.getelementptr %buf[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %hash = llvm.getelementptr %buf[%o32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cet = llvm.getelementptr %buf[%o64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %eem = llvm.getelementptr %buf[%o96] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %key = llvm.getelementptr %buf[%o128] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %iv = llvm.getelementptr %buf[%o160] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %rec = llvm.getelementptr %buf[%o192] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %th = llvm.getelementptr %buf[%o256] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ch = llvm.getelementptr %buf[%o704] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %aead = llvm.getelementptr %buf[%o1280] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    // Early Secret from the resumption PSK.
    %psk = llvm.mlir.addressof @r_psk : !llvm.ptr
    func.call @tls13_extract(%c32, %early, %null, %c0, %psk, %c32) : (i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %re = llvm.mlir.addressof @r_res_early : !llvm.ptr
    %a1_eq = func.call @t_memeq(%early, %re, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a1 = func.call @t_expect(%c0, %a1_eq, %c1) : (i64, i1, i64) -> i64
    // ClientHello (512 bytes) = truncated prefix || binders.
    %prefix = llvm.mlir.addressof @r_binder_prefix : !llvm.ptr
    %tail = llvm.mlir.addressof @r0_tail : !llvm.ptr
    %m1 = llvm.call @memcpy(%ch, %prefix, %c477) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %cht = llvm.getelementptr %ch[%c477] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m2 = llvm.call @memcpy(%cht, %tail, %c35) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    func.call @tls_th_init(%th) : (!llvm.ptr) -> ()
    func.call @tls_th_update(%th, %ch, %c512) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @tls_th_hash(%th, %c32, %hash) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %rh = llvm.mlir.addressof @r0_ch_hash : !llvm.ptr
    %a2_eq = func.call @t_memeq(%hash, %rh, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a2 = func.call @t_expect(%a1, %a2_eq, %c2) : (i64, i1, i64) -> i64
    // client_early_traffic_secret and early_exporter_master_secret (§7.1).
    %lcet = llvm.mlir.addressof @l_cet : !llvm.ptr
    %leem = llvm.mlir.addressof @l_eem : !llvm.ptr
    %d1 = func.call @tls13_derive_secret(%c32, %cet, %early, %lcet, %c11, %hash) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %d2 = func.call @tls13_derive_secret(%c32, %eem, %early, %leem, %c12, %hash) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %rcet = llvm.mlir.addressof @r0_cet : !llvm.ptr
    %reem = llvm.mlir.addressof @r0_eem : !llvm.ptr
    %a3_eq = func.call @t_memeq(%cet, %rcet, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a3 = func.call @t_expect(%a2, %a3_eq, %c3) : (i64, i1, i64) -> i64
    %a4_eq = func.call @t_memeq(%eem, %reem, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a4 = func.call @t_expect(%a3, %a4_eq, %c4) : (i64, i1, i64) -> i64
    // Early traffic key and IV (§7.3).
    %k = func.call @tls13_traffic_keys(%suite, %cet, %key, %iv) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %rk = llvm.mlir.addressof @r0_key : !llvm.ptr
    %ri = llvm.mlir.addressof @r0_iv : !llvm.ptr
    %a5_eq = func.call @t_memeq(%key, %rk, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a5 = func.call @t_expect(%a4, %a5_eq, %c5) : (i64, i1, i64) -> i64
    %a6_eq = func.call @t_memeq(%iv, %ri, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a6 = func.call @t_expect(%a5, %a6_eq, %c5) : (i64, i1, i64) -> i64
    // The 0-RTT application_data record, sequence number 0.
    %ai = func.call @tls_aead_init(%aead, %suite, %cet) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %app = llvm.mlir.addressof @early_app : !llvm.ptr
    %rrec = llvm.mlir.addressof @r0_rec : !llvm.ptr
    %a7 = func.call @seal_chk(%aead, %c23, %app, %c6, %rec, %rrec, %c28, %c6, %a6) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %e0 = arith.ori %d1, %d2 : i64
    %e1 = arith.ori %e0, %k : i64
    %e2 = arith.ori %e1, %ai : i64
    %a8 = func.call @chki(%e2, %c0, %c7, %a7) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %a8 : i64
  }

  func.func @test_tls_hkdf_label_limits() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c249 = arith.constant 249 : i64
    %c250 = arith.constant 250 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %c8161 = arith.constant 8161 : i64
    %c12240 = arith.constant 12240 : i64
    %einval = arith.constant -22 : i64
    %c12288 = arith.constant 12288 : i64
    %buf = llvm.call @alloc_zeroed(%c12288) : (i64) -> !llvm.ptr
    // A 48-byte secret after the 12240-byte output area.
    %sec = llvm.getelementptr %buf[12240] : (!llvm.ptr) -> !llvm.ptr, i8
    %r1 = func.call @tls13_expand_label(%c32, %buf, %c32, %sec, %buf, %c250, %buf, %c0) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a1 = func.call @chki(%r1, %einval, %c1, %c0) : (i64, i64, i64, i64) -> i64
    %r2 = func.call @tls13_expand_label(%c32, %buf, %c32, %sec, %buf, %c249, %buf, %c0) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a2 = func.call @chki(%r2, %c0, %c2, %a1) : (i64, i64, i64, i64) -> i64
    %r3 = func.call @tls13_expand_label(%c32, %buf, %c32, %sec, %buf, %c3, %buf, %c256) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a3 = func.call @chki(%r3, %einval, %c3, %a2) : (i64, i64, i64, i64) -> i64
    %r4 = func.call @tls13_expand_label(%c32, %buf, %c32, %sec, %buf, %c3, %buf, %c255) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a4 = func.call @chki(%r4, %c0, %c4, %a3) : (i64, i64, i64, i64) -> i64
    %r5 = func.call @tls13_expand_label(%c32, %buf, %c8161, %sec, %buf, %c3, %buf, %c0) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a5 = func.call @chki(%r5, %einval, %c5, %a4) : (i64, i64, i64, i64) -> i64
    %r6 = func.call @tls13_expand_label(%c48, %buf, %c12240, %sec, %buf, %c3, %buf, %c0) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %c6 = arith.constant 6 : i64
    %a6 = func.call @chki(%r6, %c0, %c6, %a5) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %a6 : i64
  }
}
