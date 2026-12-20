// x509.mlir tests (guest/crypto/x509.mlir) over the X.509 fixtures of
// x509_fixtures.mlir: DER TLV headers and OIDs (ported from the former
// lib/parse DER/OID tests), certificate field extraction, anchors, SPKI,
// signature dispatch, path validation success and every error code, and
// mutation/fuzz robustness; ML-DSA-65 (RFC 9881) certificates.
//
// Host-side provenance of every expected value (Python 3 + cryptography 50
// + OpenSSL 4.1 over /tmp/r0tls-fx/*.der, the fixture sources):
//   * offsets/lengths: a 20-line Python DER TLV walker over the DER files,
//     each range checked against cryptography (tbs_certificate_bytes,
//     subject/issuer.public_bytes(), public_bytes(Raw / X962
//     UncompressedPoint / PKCS1)); times from not_valid_before/after_utc;
//   * tv_leaf_* variants: leaf_ed's extension list re-encoded with a small
//     Python DER encoder (TLV lengths recomputed, original signature kept);
//     cryptography parses leaf_ca/leaf_ku_cs/leaf_eku_client/leaf_nosan/
//     leaf_crit and rejects leaf_dup ("Duplicate 2.5.29.15 extension") and
//     leaf_false (EncodedDefault on Extension.critical);
//   * chain outcomes: `openssl verify -attime T -CAfile root_ed.pem
//     -untrusted inter_ec.pem [-verify_hostname H]` as cited per test.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.mlir.global external constant @fx_root_ed() {addr_space = 0 : i32} : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_root_ed_len() {addr_space = 0 : i32} : i64
  llvm.mlir.global external constant @fx_inter_ec() {addr_space = 0 : i32} : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_inter_ec_len() {addr_space = 0 : i32} : i64
  llvm.mlir.global external constant @fx_leaf_ed() {addr_space = 0 : i32} : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_leaf_ed_len() {addr_space = 0 : i32} : i64
  llvm.mlir.global external constant @fx_leaf_expired() {addr_space = 0 : i32} : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_leaf_expired_len() {addr_space = 0 : i32} : i64
  llvm.mlir.global external constant @fx_child_of_leaf() {addr_space = 0 : i32} : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_child_of_leaf_len() {addr_space = 0 : i32} : i64
  llvm.mlir.global external constant @fx_root_ml() {addr_space = 0 : i32} : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_root_ml_len() {addr_space = 0 : i32} : i64
  llvm.mlir.global external constant @fx_leaf_ml() {addr_space = 0 : i32} : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_leaf_ml_len() {addr_space = 0 : i32} : i64
  llvm.mlir.global external constant @fx_root_rsa() {addr_space = 0 : i32} : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_root_rsa_len() {addr_space = 0 : i32} : i64
  llvm.mlir.global external constant @fx_leaf_rsa() {addr_space = 0 : i32} : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_leaf_rsa_len() {addr_space = 0 : i32} : i64
  // DER TLV vectors.
  llvm.mlir.global internal constant @dt_msg("0\08\02\01*\04\03abc") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @dt_outer(dense<[48, 2, 8, 10]> : tensor<4xi64>) {addr_space = 0 : i32} : !llvm.array<4 x i64>
  llvm.mlir.global internal constant @dt_int(dense<[2, 4, 1, 5]> : tensor<4xi64>) {addr_space = 0 : i32} : !llvm.array<4 x i64>
  llvm.mlir.global internal constant @dt_octets(dense<[4, 7, 3, 10]> : tensor<4xi64>) {addr_space = 0 : i32} : !llvm.array<4 x i64>
  llvm.mlir.global internal constant @dt_huge("0\83\FF\FF\FF") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @dt_short("0\82\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @dt_five("\04\85\00\00\00\00\01\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @dt_indef("0\80\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @dt_nonmin("\04\81\03abc") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @dt_hightag("\BF\81\01\01\AA") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @dt_l128_exp(dense<[4, 3, 128, 131]> : tensor<4xi64>) {addr_space = 0 : i32} : !llvm.array<4 x i64>
  llvm.mlir.global internal constant @dt_l256_exp(dense<[4, 4, 256, 260]> : tensor<4xi64>) {addr_space = 0 : i32} : !llvm.array<4 x i64>
  // OID vectors.
  llvm.mlir.global internal constant @do_oid("*\86H\86\F7\0D\01\01\0B") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @do_expect(dense<[8, 1, 2, 840, 113549, 1, 1, 11]> : tensor<8xi64>) {addr_space = 0 : i32} : !llvm.array<8 x i64>
  llvm.mlir.global internal constant @do_multi("\887") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @do_multi_expect(dense<[3, 2, 999]> : tensor<3xi64>) {addr_space = 0 : i32} : !llvm.array<3 x i64>
  llvm.mlir.global internal constant @do_max("*\FF\FF\FF\FF\FF\FF\FF\FF\7F") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @do_max_expect(dense<[4, 1, 2, 9223372036854775807]> : tensor<4xi64>) {addr_space = 0 : i32} : !llvm.array<4 x i64>
  llvm.mlir.global internal constant @do_pad("*\80\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @do_ten("*\81\81\81\81\81\81\81\81\81\00") {addr_space = 0 : i32}
  // Host names.
  llvm.mlir.global internal constant @h_server("server.r0.test") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @h_wild("foo.apps.r0.test") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @h_mixed("FOO.Apps.R0.Test") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @h_other("other.r0.test") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @h_ab("a.b.apps.r0.test") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @h_apps("apps.r0.test") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @h_dotapps(".apps.r0.test") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @h_star("*.apps.r0.test") {addr_space = 0 : i32}
  // Re-encoded leaf variants, leaf/intermediate keys and expected
  // x509_cert_parse words (see header).
  llvm.mlir.global internal constant @tv_leaf_ca("\30\82\01\71\30\82\01\16\A0\03\02\01\02\02\01\03\30\0A\06\08\2A\86\48\CE\3D\04\03\02\30\34\31\0E\30\0C\06\03\55\04\0A\0C\05\72\69\6E\67\30\31\22\30\20\06\03\55\04\03\0C\19\52\30\20\54\65\73\74\20\49\6E\74\65\72\6D\65\64\69\61\74\65\20\50\32\35\36\30\1E\17\0D\32\35\30\31\30\31\30\30\30\30\30\30\5A\17\0D\33\35\30\31\30\31\30\30\30\30\30\30\5A\30\29\31\0E\30\0C\06\03\55\04\0A\0C\05\72\69\6E\67\30\31\17\30\15\06\03\55\04\03\0C\0E\73\65\72\76\65\72\2E\72\30\2E\74\65\73\74\30\2A\30\05\06\03\2B\65\70\03\21\00\9E\49\D2\EC\B0\D0\4D\7A\53\E7\EF\D3\22\69\FB\00\A2\44\82\C8\1B\C1\E4\D6\3D\9A\52\DE\75\D4\11\4C\A3\53\30\51\30\0F\06\03\55\1D\13\01\01\FF\04\05\30\03\01\01\FF\30\13\06\03\55\1D\25\04\0C\30\0A\06\08\2B\06\01\05\05\07\03\01\30\29\06\03\55\1D\11\04\22\30\20\82\0E\73\65\72\76\65\72\2E\72\30\2E\74\65\73\74\82\0E\2A\2E\61\70\70\73\2E\72\30\2E\74\65\73\74\30\0A\06\08\2A\86\48\CE\3D\04\03\02\03\49\00\30\46\02\21\00\9B\65\1A\E7\D5\91\64\BE\5E\C4\C9\FD\43\36\41\80\80\94\32\09\CB\B4\B9\87\9F\37\8F\AD\C6\9C\3A\72\02\21\00\D7\65\EE\F8\B0\51\F6\24\4D\97\3D\20\52\62\3A\33\11\C0\FD\E8\43\01\47\AD\3E\0C\F5\D9\0D\15\61\33") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tv_leaf_crit("\30\82\01\92\30\82\01\37\A0\03\02\01\02\02\01\03\30\0A\06\08\2A\86\48\CE\3D\04\03\02\30\34\31\0E\30\0C\06\03\55\04\0A\0C\05\72\69\6E\67\30\31\22\30\20\06\03\55\04\03\0C\19\52\30\20\54\65\73\74\20\49\6E\74\65\72\6D\65\64\69\61\74\65\20\50\32\35\36\30\1E\17\0D\32\35\30\31\30\31\30\30\30\30\30\30\5A\17\0D\33\35\30\31\30\31\30\30\30\30\30\30\5A\30\29\31\0E\30\0C\06\03\55\04\0A\0C\05\72\69\6E\67\30\31\17\30\15\06\03\55\04\03\0C\0E\73\65\72\76\65\72\2E\72\30\2E\74\65\73\74\30\2A\30\05\06\03\2B\65\70\03\21\00\9E\49\D2\EC\B0\D0\4D\7A\53\E7\EF\D3\22\69\FB\00\A2\44\82\C8\1B\C1\E4\D6\3D\9A\52\DE\75\D4\11\4C\A3\74\30\72\30\0C\06\03\55\1D\13\01\01\FF\04\02\30\00\30\0E\06\03\55\1D\0F\01\01\FF\04\04\03\02\07\80\30\13\06\03\55\1D\25\04\0C\30\0A\06\08\2B\06\01\05\05\07\03\01\30\29\06\03\55\1D\11\04\22\30\20\82\0E\73\65\72\76\65\72\2E\72\30\2E\74\65\73\74\82\0E\2A\2E\61\70\70\73\2E\72\30\2E\74\65\73\74\30\12\06\09\2B\06\01\04\01\83\B2\03\01\01\01\FF\04\02\05\00\30\0A\06\08\2A\86\48\CE\3D\04\03\02\03\49\00\30\46\02\21\00\9B\65\1A\E7\D5\91\64\BE\5E\C4\C9\FD\43\36\41\80\80\94\32\09\CB\B4\B9\87\9F\37\8F\AD\C6\9C\3A\72\02\21\00\D7\65\EE\F8\B0\51\F6\24\4D\97\3D\20\52\62\3A\33\11\C0\FD\E8\43\01\47\AD\3E\0C\F5\D9\0D\15\61\33") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tv_leaf_dup("\30\82\01\8E\30\82\01\33\A0\03\02\01\02\02\01\03\30\0A\06\08\2A\86\48\CE\3D\04\03\02\30\34\31\0E\30\0C\06\03\55\04\0A\0C\05\72\69\6E\67\30\31\22\30\20\06\03\55\04\03\0C\19\52\30\20\54\65\73\74\20\49\6E\74\65\72\6D\65\64\69\61\74\65\20\50\32\35\36\30\1E\17\0D\32\35\30\31\30\31\30\30\30\30\30\30\5A\17\0D\33\35\30\31\30\31\30\30\30\30\30\30\5A\30\29\31\0E\30\0C\06\03\55\04\0A\0C\05\72\69\6E\67\30\31\17\30\15\06\03\55\04\03\0C\0E\73\65\72\76\65\72\2E\72\30\2E\74\65\73\74\30\2A\30\05\06\03\2B\65\70\03\21\00\9E\49\D2\EC\B0\D0\4D\7A\53\E7\EF\D3\22\69\FB\00\A2\44\82\C8\1B\C1\E4\D6\3D\9A\52\DE\75\D4\11\4C\A3\70\30\6E\30\0C\06\03\55\1D\13\01\01\FF\04\02\30\00\30\0E\06\03\55\1D\0F\01\01\FF\04\04\03\02\07\80\30\0E\06\03\55\1D\0F\01\01\FF\04\04\03\02\07\80\30\13\06\03\55\1D\25\04\0C\30\0A\06\08\2B\06\01\05\05\07\03\01\30\29\06\03\55\1D\11\04\22\30\20\82\0E\73\65\72\76\65\72\2E\72\30\2E\74\65\73\74\82\0E\2A\2E\61\70\70\73\2E\72\30\2E\74\65\73\74\30\0A\06\08\2A\86\48\CE\3D\04\03\02\03\49\00\30\46\02\21\00\9B\65\1A\E7\D5\91\64\BE\5E\C4\C9\FD\43\36\41\80\80\94\32\09\CB\B4\B9\87\9F\37\8F\AD\C6\9C\3A\72\02\21\00\D7\65\EE\F8\B0\51\F6\24\4D\97\3D\20\52\62\3A\33\11\C0\FD\E8\43\01\47\AD\3E\0C\F5\D9\0D\15\61\33") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tv_leaf_ku_cs("\30\82\01\7E\30\82\01\23\A0\03\02\01\02\02\01\03\30\0A\06\08\2A\86\48\CE\3D\04\03\02\30\34\31\0E\30\0C\06\03\55\04\0A\0C\05\72\69\6E\67\30\31\22\30\20\06\03\55\04\03\0C\19\52\30\20\54\65\73\74\20\49\6E\74\65\72\6D\65\64\69\61\74\65\20\50\32\35\36\30\1E\17\0D\32\35\30\31\30\31\30\30\30\30\30\30\5A\17\0D\33\35\30\31\30\31\30\30\30\30\30\30\5A\30\29\31\0E\30\0C\06\03\55\04\0A\0C\05\72\69\6E\67\30\31\17\30\15\06\03\55\04\03\0C\0E\73\65\72\76\65\72\2E\72\30\2E\74\65\73\74\30\2A\30\05\06\03\2B\65\70\03\21\00\9E\49\D2\EC\B0\D0\4D\7A\53\E7\EF\D3\22\69\FB\00\A2\44\82\C8\1B\C1\E4\D6\3D\9A\52\DE\75\D4\11\4C\A3\60\30\5E\30\0C\06\03\55\1D\13\01\01\FF\04\02\30\00\30\0E\06\03\55\1D\0F\01\01\FF\04\04\03\02\02\04\30\13\06\03\55\1D\25\04\0C\30\0A\06\08\2B\06\01\05\05\07\03\01\30\29\06\03\55\1D\11\04\22\30\20\82\0E\73\65\72\76\65\72\2E\72\30\2E\74\65\73\74\82\0E\2A\2E\61\70\70\73\2E\72\30\2E\74\65\73\74\30\0A\06\08\2A\86\48\CE\3D\04\03\02\03\49\00\30\46\02\21\00\9B\65\1A\E7\D5\91\64\BE\5E\C4\C9\FD\43\36\41\80\80\94\32\09\CB\B4\B9\87\9F\37\8F\AD\C6\9C\3A\72\02\21\00\D7\65\EE\F8\B0\51\F6\24\4D\97\3D\20\52\62\3A\33\11\C0\FD\E8\43\01\47\AD\3E\0C\F5\D9\0D\15\61\33") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tv_leaf_eku_client("\30\82\01\7E\30\82\01\23\A0\03\02\01\02\02\01\03\30\0A\06\08\2A\86\48\CE\3D\04\03\02\30\34\31\0E\30\0C\06\03\55\04\0A\0C\05\72\69\6E\67\30\31\22\30\20\06\03\55\04\03\0C\19\52\30\20\54\65\73\74\20\49\6E\74\65\72\6D\65\64\69\61\74\65\20\50\32\35\36\30\1E\17\0D\32\35\30\31\30\31\30\30\30\30\30\30\5A\17\0D\33\35\30\31\30\31\30\30\30\30\30\30\5A\30\29\31\0E\30\0C\06\03\55\04\0A\0C\05\72\69\6E\67\30\31\17\30\15\06\03\55\04\03\0C\0E\73\65\72\76\65\72\2E\72\30\2E\74\65\73\74\30\2A\30\05\06\03\2B\65\70\03\21\00\9E\49\D2\EC\B0\D0\4D\7A\53\E7\EF\D3\22\69\FB\00\A2\44\82\C8\1B\C1\E4\D6\3D\9A\52\DE\75\D4\11\4C\A3\60\30\5E\30\0C\06\03\55\1D\13\01\01\FF\04\02\30\00\30\0E\06\03\55\1D\0F\01\01\FF\04\04\03\02\07\80\30\13\06\03\55\1D\25\04\0C\30\0A\06\08\2B\06\01\05\05\07\03\02\30\29\06\03\55\1D\11\04\22\30\20\82\0E\73\65\72\76\65\72\2E\72\30\2E\74\65\73\74\82\0E\2A\2E\61\70\70\73\2E\72\30\2E\74\65\73\74\30\0A\06\08\2A\86\48\CE\3D\04\03\02\03\49\00\30\46\02\21\00\9B\65\1A\E7\D5\91\64\BE\5E\C4\C9\FD\43\36\41\80\80\94\32\09\CB\B4\B9\87\9F\37\8F\AD\C6\9C\3A\72\02\21\00\D7\65\EE\F8\B0\51\F6\24\4D\97\3D\20\52\62\3A\33\11\C0\FD\E8\43\01\47\AD\3E\0C\F5\D9\0D\15\61\33") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tv_leaf_nosan("\30\82\01\52\30\81\F8\A0\03\02\01\02\02\01\03\30\0A\06\08\2A\86\48\CE\3D\04\03\02\30\34\31\0E\30\0C\06\03\55\04\0A\0C\05\72\69\6E\67\30\31\22\30\20\06\03\55\04\03\0C\19\52\30\20\54\65\73\74\20\49\6E\74\65\72\6D\65\64\69\61\74\65\20\50\32\35\36\30\1E\17\0D\32\35\30\31\30\31\30\30\30\30\30\30\5A\17\0D\33\35\30\31\30\31\30\30\30\30\30\30\5A\30\29\31\0E\30\0C\06\03\55\04\0A\0C\05\72\69\6E\67\30\31\17\30\15\06\03\55\04\03\0C\0E\73\65\72\76\65\72\2E\72\30\2E\74\65\73\74\30\2A\30\05\06\03\2B\65\70\03\21\00\9E\49\D2\EC\B0\D0\4D\7A\53\E7\EF\D3\22\69\FB\00\A2\44\82\C8\1B\C1\E4\D6\3D\9A\52\DE\75\D4\11\4C\A3\35\30\33\30\0C\06\03\55\1D\13\01\01\FF\04\02\30\00\30\0E\06\03\55\1D\0F\01\01\FF\04\04\03\02\07\80\30\13\06\03\55\1D\25\04\0C\30\0A\06\08\2B\06\01\05\05\07\03\01\30\0A\06\08\2A\86\48\CE\3D\04\03\02\03\49\00\30\46\02\21\00\9B\65\1A\E7\D5\91\64\BE\5E\C4\C9\FD\43\36\41\80\80\94\32\09\CB\B4\B9\87\9F\37\8F\AD\C6\9C\3A\72\02\21\00\D7\65\EE\F8\B0\51\F6\24\4D\97\3D\20\52\62\3A\33\11\C0\FD\E8\43\01\47\AD\3E\0C\F5\D9\0D\15\61\33") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tv_leaf_false("\30\82\01\71\30\82\01\16\A0\03\02\01\02\02\01\03\30\0A\06\08\2A\86\48\CE\3D\04\03\02\30\34\31\0E\30\0C\06\03\55\04\0A\0C\05\72\69\6E\67\30\31\22\30\20\06\03\55\04\03\0C\19\52\30\20\54\65\73\74\20\49\6E\74\65\72\6D\65\64\69\61\74\65\20\50\32\35\36\30\1E\17\0D\32\35\30\31\30\31\30\30\30\30\30\30\5A\17\0D\33\35\30\31\30\31\30\30\30\30\30\30\5A\30\29\31\0E\30\0C\06\03\55\04\0A\0C\05\72\69\6E\67\30\31\17\30\15\06\03\55\04\03\0C\0E\73\65\72\76\65\72\2E\72\30\2E\74\65\73\74\30\2A\30\05\06\03\2B\65\70\03\21\00\9E\49\D2\EC\B0\D0\4D\7A\53\E7\EF\D3\22\69\FB\00\A2\44\82\C8\1B\C1\E4\D6\3D\9A\52\DE\75\D4\11\4C\A3\53\30\51\30\0F\06\03\55\1D\13\01\01\00\04\05\30\03\01\01\FF\30\13\06\03\55\1D\25\04\0C\30\0A\06\08\2B\06\01\05\05\07\03\01\30\29\06\03\55\1D\11\04\22\30\20\82\0E\73\65\72\76\65\72\2E\72\30\2E\74\65\73\74\82\0E\2A\2E\61\70\70\73\2E\72\30\2E\74\65\73\74\30\0A\06\08\2A\86\48\CE\3D\04\03\02\03\49\00\30\46\02\21\00\9B\65\1A\E7\D5\91\64\BE\5E\C4\C9\FD\43\36\41\80\80\94\32\09\CB\B4\B9\87\9F\37\8F\AD\C6\9C\3A\72\02\21\00\D7\65\EE\F8\B0\51\F6\24\4D\97\3D\20\52\62\3A\33\11\C0\FD\E8\43\01\47\AD\3E\0C\F5\D9\0D\15\61\33") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tv_leaf_key("\9E\49\D2\EC\B0\D0\4D\7A\53\E7\EF\D3\22\69\FB\00\A2\44\82\C8\1B\C1\E4\D6\3D\9A\52\DE\75\D4\11\4C") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tv_inter_point("\04\2F\60\09\AA\A9\4D\35\94\ED\32\D2\E4\5F\3C\BB\2C\38\3C\88\32\2B\47\27\99\D2\57\2B\A2\EA\B9\24\F9\68\91\2D\42\C6\67\82\8F\F3\9E\B9\A4\3D\48\9B\84\A1\4E\0B\55\8B\FD\77\2E\F0\64\CA\91\73\0E\76\FD") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @tv_w_leaf_ed(dense<[4, 295, 2, 16, 12, 2, 28, 54, 1735689600, 2051222400, 114, 43, 1, 169, 32, 314, 72, 29, -1, 32768, 1, 267, 32, 15, 1]> : tensor<25xi64>) {addr_space = 0 : i32} : !llvm.array<25 x i64>
  llvm.mlir.global internal constant @tv_w_inter_ec(dense<[4, 349, 2, 16, 7, 1, 23, 49, 1735689600, 2366841600, 104, 54, 2, 184, 65, 363, 64, 7, 0, 1536, 0, 0, 0, 15, 1]> : tensor<25xi64>) {addr_space = 0 : i32} : !llvm.array<25 x i64>
  llvm.mlir.global internal constant @tv_w_root_ed(dense<[4, 261, 2, 16, 7, 1, 23, 49, 1735689600, 2366841600, 104, 49, 1, 165, 32, 275, 64, 7, -1, 1536, 0, 0, 0, 15, 1]> : tensor<25xi64>) {addr_space = 0 : i32} : !llvm.array<25 x i64>
  llvm.mlir.global internal constant @tv_w_leaf_crit(dense<[4, 315, 2, 16, 12, 2, 28, 54, 1735689600, 2051222400, 114, 43, 1, 169, 32, 334, 72, 61, -1, 32768, 1, 267, 32, 15, 1]> : tensor<25xi64>) {addr_space = 0 : i32} : !llvm.array<25 x i64>
  llvm.mlir.global internal constant @tv_w_leaf_ca(dense<[4, 282, 2, 16, 12, 2, 28, 54, 1735689600, 2051222400, 114, 43, 1, 169, 32, 301, 72, 27, -1, 0, 1, 254, 32, 15, 1]> : tensor<25xi64>) {addr_space = 0 : i32} : !llvm.array<25 x i64>

  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  func.func private @x509_der_tlv(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @x509_oid_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @x509_cert_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @x509_spki(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @x509_anchor_from_der(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @x509_sig_verify(i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @x509_verify_chain(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64

  // --- helpers ---------------------------------------------------------

  // chk(acc, got == want, code).
  func.func private @chk_eq(%acc: i64, %got: i64, %want: i64, %code: i64) -> i64 {
    %ok = arith.cmpi eq, %got, %want : i64
    %r = func.call @t_expect(%acc, %ok, %code) : (i64, i1, i64) -> i64
    return %r : i64
  }

  func.func private @word(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @memeq(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> i1 {
    %z = arith.constant 0 : i32
    %d = llvm.call @memcmp(%a, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %e = arith.cmpi eq, %d, %z : i32
    return %e : i1
  }

  // 1 if x509_der_tlv returns 0 and out equals the 4-word expect.
  func.func private @tlv_is(%buf: !llvm.ptr, %end: i64, %off: i64, %out: !llvm.ptr, %expect: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %rc = func.call @x509_der_tlv(%buf, %end, %off, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %k1 = arith.cmpi eq, %rc, %c0 : i64
    %k2 = func.call @memeq(%out, %expect, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %ok = arith.andi %k1, %k2 : i1
    return %ok : i1
  }

  func.func private @tlv_rejects(%buf: !llvm.ptr, %end: i64, %off: i64, %out: !llvm.ptr) -> i1 {
    %mal = arith.constant -513 : i64
    %rc = func.call @x509_der_tlv(%buf, %end, %off, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %rc, %mal : i64
    return %ok : i1
  }

  // x509_cert_parse succeeds and yields the 25-word expect.
  func.func private @parses_as(%der: !llvm.ptr, %len: i64, %expect: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c25 = arith.constant 25 : i64
    %c200 = arith.constant 200 : i64
    %c = llvm.alloca %c25 x i64 : (i64) -> !llvm.ptr
    %rc = func.call @x509_cert_parse(%der, %len, %c) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %k1 = arith.cmpi eq, %rc, %c0 : i64
    %k2 = func.call @memeq(%c, %expect, %c200) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %ok = arith.andi %k1, %k2 : i1
    return %ok : i1
  }

  func.func private @parse_rc(%der: !llvm.ptr, %len: i64) -> i64 {
    %c25 = arith.constant 25 : i64
    %c = llvm.alloca %c25 x i64 : (i64) -> !llvm.ptr
    %rc = func.call @x509_cert_parse(%der, %len, %c) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    return %rc : i64
  }

  func.func private @gload(%p: !llvm.ptr) -> i64 {
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // certs[i] = {der, len}.
  func.func private @setc(%certs: !llvm.ptr, %i: i64, %der: !llvm.ptr, %len: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %w = arith.muli %i, %c2 : i64
    %q = llvm.getelementptr %certs[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %der, %q : !llvm.ptr, !llvm.ptr
    %w1 = arith.addi %w, %c1 : i64
    %q1 = llvm.getelementptr %certs[%w1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %len, %q1 : i64, !llvm.ptr
    return
  }

  // x509_verify_chain for purpose (1 serverAuth, 2 clientAuth) over the
  // first n of (a, b, c) with a throw-away leaf_key_out.
  func.func private @run_for(%purpose: i64, %a: !llvm.ptr, %al: i64, %b: !llvm.ptr, %bl: i64, %c: !llvm.ptr, %cl: i64, %n: i64, %anchors: !llvm.ptr, %na: i64, %host: !llvm.ptr, %hl: i64, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %certs = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %kout = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    func.call @setc(%certs, %c0, %a, %al) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @setc(%certs, %c1, %b, %bl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @setc(%certs, %c2, %c, %cl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %r = func.call @x509_verify_chain(%certs, %n, %anchors, %na, %host, %hl, %now, %purpose, %kout) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  // @run_for a TLS server certificate (purpose 1).
  func.func private @run(%a: !llvm.ptr, %al: i64, %b: !llvm.ptr, %bl: i64, %c: !llvm.ptr, %cl: i64, %n: i64, %anchors: !llvm.ptr, %na: i64, %host: !llvm.ptr, %hl: i64, %now: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %r = func.call @run_for(%c1, %a, %al, %b, %bl, %c, %cl, %n, %anchors, %na, %host, %hl, %now) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  // anchors[0] = root_ed, anchors[1] = root_rsa (14 words); returns 0 or
  // the first x509_anchor_from_der error.
  func.func private @anchors(%anc: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %pr = llvm.mlir.addressof @fx_root_ed : !llvm.ptr
    %prl = llvm.mlir.addressof @fx_root_ed_len : !llvm.ptr
    %rl = llvm.load %prl : !llvm.ptr -> i64
    %ps = llvm.mlir.addressof @fx_root_rsa : !llvm.ptr
    %psl = llvm.mlir.addressof @fx_root_rsa_len : !llvm.ptr
    %sl = llvm.load %psl : !llvm.ptr -> i64
    %e1 = llvm.getelementptr %anc[7] : (!llvm.ptr) -> !llvm.ptr, i64
    %r0 = func.call @x509_anchor_from_der(%anc, %pr, %rl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %r1 = func.call @x509_anchor_from_der(%e1, %ps, %sl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %z = arith.cmpi eq, %r0, %c0 : i64
    %r = arith.select %z, %r1, %r0 : i64
    return %r : i64
  }

  func.func private @xorshift(%x: i64) -> i64 {
    %c13 = arith.constant 13 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %a = arith.shli %x, %c13 : i64
    %x1 = arith.xori %x, %a : i64
    %b = arith.shrui %x1, %c7 : i64
    %x2 = arith.xori %x1, %b : i64
    %c = arith.shli %x2, %c17 : i64
    %x3 = arith.xori %x2, %c : i64
    return %x3 : i64
  }

  // --- DER TLV ---------------------------------------------------------

  // SEQUENCE { INTEGER 42, OCTET STRING "abc" } at every TLV offset into
  // two interleaved output buffers; long-form lengths (0x81 0x80, 0x82
  // 0x01 0x00); rejection of truncated headers, content past the end or
  // past the enclosing element, the indefinite length, non-minimal long
  // forms (0x81 0x03, 0x82 0x00 0x80), 5+ length octets and the
  // high-tag-number form.  Expected words are {tag, value_off, value_len,
  // next} read off X.690 §8.1 by hand.
  func.func @test_x509_der_tlv() -> i64 attributes {test.pure} {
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
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %c20 = arith.constant 20 : i64
    %c32 = arith.constant 32 : i64
    %c130 = arith.constant 130 : i64
    %c131 = arith.constant 131 : i64
    %c260 = arith.constant 260 : i64
    %c512 = arith.constant 512 : i64
    %z8 = arith.constant 0 : i8
    %msg = llvm.mlir.addressof @dt_msg : !llvm.ptr
    %outer = llvm.mlir.addressof @dt_outer : !llvm.ptr
    %int = llvm.mlir.addressof @dt_int : !llvm.ptr
    %oct = llvm.mlir.addressof @dt_octets : !llvm.ptr
    %huge = llvm.mlir.addressof @dt_huge : !llvm.ptr
    %short = llvm.mlir.addressof @dt_short : !llvm.ptr
    %five = llvm.mlir.addressof @dt_five : !llvm.ptr
    %indef = llvm.mlir.addressof @dt_indef : !llvm.ptr
    %nonmin = llvm.mlir.addressof @dt_nonmin : !llvm.ptr
    %ht = llvm.mlir.addressof @dt_hightag : !llvm.ptr
    %l128x = llvm.mlir.addressof @dt_l128_exp : !llvm.ptr
    %l256x = llvm.mlir.addressof @dt_l256_exp : !llvm.ptr
    %oa = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %ob = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %big = llvm.alloca %c512 x i8 : (i64) -> !llvm.ptr
    %k1 = func.call @tlv_is(%msg, %c10, %c0, %oa, %outer) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i1
    %k2 = func.call @tlv_is(%msg, %c10, %c2, %ob, %int) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i1
    // B's parse must not disturb A.
    %k3 = func.call @memeq(%oa, %outer, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k4 = func.call @tlv_is(%msg, %c10, %c5, %oa, %oct) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i1
    %k5 = func.call @memeq(%ob, %int, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k6 = func.call @tlv_rejects(%huge, %c5, %c0, %ob) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %k7 = func.call @tlv_rejects(%short, %c3, %c0, %ob) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %k8 = func.call @tlv_rejects(%msg, %c10, %c10, %ob) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    // Rejected parses leave out untouched.
    %k9 = func.call @memeq(%ob, %int, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k10 = func.call @tlv_rejects(%five, %c12, %c0, %ob) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %k11 = func.call @tlv_rejects(%indef, %c4, %c0, %ob) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %k12 = func.call @tlv_rejects(%nonmin, %c6, %c0, %ob) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %k13 = func.call @tlv_rejects(%ht, %c5, %c0, %oa) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    // Outer SEQUENCE truncated to 9 bytes: content runs past the end.
    %k14 = func.call @tlv_rejects(%msg, %c9, %c0, %oa) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    // INTEGER at 2 bounded by an enclosing element ending at 4.
    %k15 = func.call @tlv_rejects(%msg, %c4, %c2, %oa) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    // OCTET STRING 04 81 80 + 128 zero bytes; one byte short is rejected.
    %d0 = llvm.call @memset(%big, %z8, %c512) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %t4 = arith.constant 4 : i8
    %l81 = arith.constant -127 : i8
    %l80 = arith.constant -128 : i8
    %b1 = llvm.getelementptr %big[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %b2 = llvm.getelementptr %big[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %b3 = llvm.getelementptr %big[3] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %t4, %big : i8, !llvm.ptr
    llvm.store %l81, %b1 : i8, !llvm.ptr
    llvm.store %l80, %b2 : i8, !llvm.ptr
    %k16 = func.call @tlv_is(%big, %c131, %c0, %oa, %l128x) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i1
    %k17 = func.call @tlv_rejects(%big, %c130, %c0, %oa) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    // 04 82 01 00 + 256 bytes, then the non-minimal 04 82 00 80.
    %l82 = arith.constant -126 : i8
    %one = arith.constant 1 : i8
    llvm.store %l82, %b1 : i8, !llvm.ptr
    llvm.store %one, %b2 : i8, !llvm.ptr
    llvm.store %z8, %b3 : i8, !llvm.ptr
    %k18 = func.call @tlv_is(%big, %c260, %c0, %oa, %l256x) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i1
    llvm.store %z8, %b2 : i8, !llvm.ptr
    llvm.store %l80, %b3 : i8, !llvm.ptr
    %k19 = func.call @tlv_rejects(%big, %c260, %c0, %oa) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    // A one-byte buffer has no room for a length octet.
    %k20 = func.call @tlv_rejects(%msg, %c1, %c0, %oa) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %e1 = func.call @t_expect(%c0, %k1, %c1) : (i64, i1, i64) -> i64
    %e2 = func.call @t_expect(%e1, %k2, %c2) : (i64, i1, i64) -> i64
    %e3 = func.call @t_expect(%e2, %k3, %c3) : (i64, i1, i64) -> i64
    %e4 = func.call @t_expect(%e3, %k4, %c4) : (i64, i1, i64) -> i64
    %e5 = func.call @t_expect(%e4, %k5, %c5) : (i64, i1, i64) -> i64
    %e6 = func.call @t_expect(%e5, %k6, %c6) : (i64, i1, i64) -> i64
    %e7 = func.call @t_expect(%e6, %k7, %c7) : (i64, i1, i64) -> i64
    %e8 = func.call @t_expect(%e7, %k8, %c8) : (i64, i1, i64) -> i64
    %e9 = func.call @t_expect(%e8, %k9, %c9) : (i64, i1, i64) -> i64
    %e10 = func.call @t_expect(%e9, %k10, %c10) : (i64, i1, i64) -> i64
    %e11 = func.call @t_expect(%e10, %k11, %c11) : (i64, i1, i64) -> i64
    %e12 = func.call @t_expect(%e11, %k12, %c12) : (i64, i1, i64) -> i64
    %e13 = func.call @t_expect(%e12, %k13, %c13) : (i64, i1, i64) -> i64
    %e14 = func.call @t_expect(%e13, %k14, %c14) : (i64, i1, i64) -> i64
    %e15 = func.call @t_expect(%e14, %k15, %c15) : (i64, i1, i64) -> i64
    %e16 = func.call @t_expect(%e15, %k16, %c16) : (i64, i1, i64) -> i64
    %e17 = func.call @t_expect(%e16, %k17, %c17) : (i64, i1, i64) -> i64
    %e18 = func.call @t_expect(%e17, %k18, %c18) : (i64, i1, i64) -> i64
    %e19 = func.call @t_expect(%e18, %k19, %c19) : (i64, i1, i64) -> i64
    %e20 = func.call @t_expect(%e19, %k20, %c20) : (i64, i1, i64) -> i64
    return %e20 : i64
  }

  // 20000 random short buffers (bytes biased small so plausible headers
  // come up often): every result is -513 or a header that is consistent,
  // inside the buffer, low-tag-number and minimally encoded.
  func.func @test_x509_der_tlv_fuzz() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c13 = arith.constant 13 : i64
    %c31 = arith.constant 31 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %mal = arith.constant -513 : i64
    %trials = arith.constant 20000 : i64
    %buf = llvm.alloca %c13 x i8 : (i64) -> !llvm.ptr
    %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %seed = arith.constant 6364136223846793005 : i64
    %res:3 = scf.for %k = %c0 to %trials step %c1 iter_args(%x = %seed, %err = %c0, %good = %c0) -> (i64, i64, i64) : i64 {
      %x1 = func.call @xorshift(%x) : (i64) -> i64
      %len = arith.remui %x1, %c13 : i64
      %x2 = scf.for %i = %c0 to %len step %c1 iter_args(%y = %x1) -> (i64) : i64 {
        %yn = func.call @xorshift(%y) : (i64) -> i64
        %sel = arith.andi %yn, %c3 : i64
        %small = arith.shrui %yn, %c8 : i64
        %s7 = arith.andi %small, %c7 : i64
        %anyb = arith.andi %small, %c255 : i64
        %isany = arith.cmpi eq, %sel, %c0 : i64
        %v = arith.select %isany, %anyb, %s7 : i64
        %v8 = arith.trunci %v : i64 to i8
        %q = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %v8, %q : i8, !llvm.ptr
        scf.yield %yn : i64
      }
      %x3 = func.call @xorshift(%x2) : (i64) -> i64
      %l1 = arith.addi %len, %c1 : i64
      %off = arith.remui %x3, %l1 : i64
      %rc = func.call @x509_der_tlv(%buf, %len, %off, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %is0 = arith.cmpi eq, %rc, %c0 : i64
      %ismal = arith.cmpi eq, %rc, %mal : i64
      %known = arith.ori %is0, %ismal : i1
      %sane = scf.if %is0 -> (i1) {
        %tag = func.call @word(%out, %c0) : (!llvm.ptr, i64) -> i64
        %voff = func.call @word(%out, %c1) : (!llvm.ptr, i64) -> i64
        %vlen = func.call @word(%out, %c2) : (!llvm.ptr, i64) -> i64
        %next = func.call @word(%out, %c3) : (!llvm.ptr, i64) -> i64
        %bp = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b0 = llvm.load %bp : !llvm.ptr -> i8
        %b0w = arith.extui %b0 : i8 to i64
        %a1 = arith.cmpi eq, %tag, %b0w : i64
        %hdr = arith.addi %off, %c2 : i64
        %a2 = arith.cmpi uge, %voff, %hdr : i64
        %end = arith.addi %voff, %vlen : i64
        %a3 = arith.cmpi ule, %end, %len : i64
        %a4 = arith.cmpi eq, %next, %end : i64
        %low = arith.andi %tag, %c31 : i64
        %a5 = arith.cmpi ne, %low, %c31 : i64
        %longf = arith.cmpi ugt, %voff, %hdr : i64
        %big = arith.cmpi uge, %vlen, %c128 : i64
        %t = arith.constant true
        %shortf = arith.xori %longf, %t : i1
        %a6 = arith.ori %shortf, %big : i1
        %b1 = arith.andi %a1, %a2 : i1
        %b2 = arith.andi %b1, %a3 : i1
        %b3 = arith.andi %b2, %a4 : i1
        %b4 = arith.andi %b3, %a5 : i1
        %b5 = arith.andi %b4, %a6 : i1
        scf.yield %b5 : i1
      } else {
        scf.yield %known : i1
      }
      %clean = arith.cmpi eq, %err, %c0 : i64
      %t2 = arith.constant true
      %insane = arith.xori %sane, %t2 : i1
      %first = arith.andi %clean, %insane : i1
      %k1 = arith.addi %k, %c1 : i64
      %err1 = arith.select %first, %k1, %err : i64
      %g = arith.extui %is0 : i1 to i64
      %good1 = arith.addi %good, %g : i64
      scf.yield %x3, %err1, %good1 : i64, i64, i64
    }
    // Code: 1 + first bad trial; 100001 if almost nothing parsed.
    %c1000 = arith.constant 1000 : i64
    %few = arith.cmpi ult, %res#2, %c1000 : i64
    %clean2 = arith.cmpi eq, %res#1, %c0 : i64
    %vac = arith.andi %clean2, %few : i1
    %vcode = arith.constant 100001 : i64
    %r = arith.select %vac, %vcode, %res#1 : i64
    return %r : i64
  }

  // --- OBJECT IDENTIFIER -----------------------------------------------

  // 1.2.840.113549.1.1.11 (sha256WithRSAEncryption, RFC 4055 §5) and the
  // X.690 §8.19.5 example 2.999 ("88 37"); a 9-octet subidentifier
  // 2^63 - 1; rejections: cap too small, empty, truncated, non-minimal
  // 0x80 lead, 10-octet subidentifier.
  func.func @test_x509_oid_decode() -> i64 attributes {test.pure} {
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
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %mal = arith.constant -513 : i64
    %oid = llvm.mlir.addressof @do_oid : !llvm.ptr
    %exp = llvm.mlir.addressof @do_expect : !llvm.ptr
    %multi = llvm.mlir.addressof @do_multi : !llvm.ptr
    %mexp = llvm.mlir.addressof @do_multi_expect : !llvm.ptr
    %max = llvm.mlir.addressof @do_max : !llvm.ptr
    %maxx = llvm.mlir.addressof @do_max_expect : !llvm.ptr
    %pad = llvm.mlir.addressof @do_pad : !llvm.ptr
    %ten = llvm.mlir.addressof @do_ten : !llvm.ptr
    %out = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %r1 = func.call @x509_oid_decode(%oid, %c9, %out, %c9) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k1 = func.call @memeq(%out, %exp, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r2 = func.call @x509_oid_decode(%oid, %c9, %out, %c7) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r3 = func.call @x509_oid_decode(%multi, %c2, %out, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k3 = func.call @memeq(%out, %mexp, %c24) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r4 = func.call @x509_oid_decode(%max, %c10, %out, %c9) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k4 = func.call @memeq(%out, %maxx, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r5 = func.call @x509_oid_decode(%oid, %c0, %out, %c9) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    // "2A 86": continuation bit on the last octet.
    %r6 = func.call @x509_oid_decode(%oid, %c2, %out, %c9) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r7 = func.call @x509_oid_decode(%pad, %c3, %out, %c9) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r8 = func.call @x509_oid_decode(%ten, %c11, %out, %c9) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r9 = func.call @x509_oid_decode(%multi, %c2, %out, %c2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e1 = func.call @chk_eq(%c0, %r1, %c8, %c1) : (i64, i64, i64, i64) -> i64
    %e1b = func.call @t_expect(%e1, %k1, %c1) : (i64, i1, i64) -> i64
    %e2 = func.call @chk_eq(%e1b, %r2, %mal, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @chk_eq(%e2, %r3, %c3, %c3) : (i64, i64, i64, i64) -> i64
    %e3b = func.call @t_expect(%e3, %k3, %c3) : (i64, i1, i64) -> i64
    %e4 = func.call @chk_eq(%e3b, %r4, %c4, %c4) : (i64, i64, i64, i64) -> i64
    %e4b = func.call @t_expect(%e4, %k4, %c4) : (i64, i1, i64) -> i64
    %e5 = func.call @chk_eq(%e4b, %r5, %mal, %c5) : (i64, i64, i64, i64) -> i64
    %e6 = func.call @chk_eq(%e5, %r6, %mal, %c6) : (i64, i64, i64, i64) -> i64
    %e7 = func.call @chk_eq(%e6, %r7, %mal, %c7) : (i64, i64, i64, i64) -> i64
    %e8 = func.call @chk_eq(%e7, %r8, %mal, %c8) : (i64, i64, i64, i64) -> i64
    %e9 = func.call @chk_eq(%e8, %r9, %mal, %c9) : (i64, i64, i64, i64) -> i64
    return %e9 : i64
  }

  // --- certificate fields ----------------------------------------------

  // x509_cert_parse words of the fixtures, computed on the host by walking
  // the DER with a Python TLV reader and cross-checked against
  // cryptography 50 (tbs_certificate_bytes, subject/issuer.public_bytes(),
  // public_key raw bytes, not_valid_before/after_utc, extensions).
  func.func @test_x509_parse_fields() -> i64 attributes {test.pure} {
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
    %c12 = arith.constant 12 : i64
    %mal = arith.constant -513 : i64
    %leaf = llvm.mlir.addressof @fx_leaf_ed : !llvm.ptr
    %leafl = llvm.mlir.addressof @fx_leaf_ed_len : !llvm.ptr
    %inter = llvm.mlir.addressof @fx_inter_ec : !llvm.ptr
    %interl = llvm.mlir.addressof @fx_inter_ec_len : !llvm.ptr
    %root = llvm.mlir.addressof @fx_root_ed : !llvm.ptr
    %rootl = llvm.mlir.addressof @fx_root_ed_len : !llvm.ptr
    %rsa = llvm.mlir.addressof @fx_root_rsa : !llvm.ptr
    %rsal = llvm.mlir.addressof @fx_root_rsa_len : !llvm.ptr
    %wl = llvm.mlir.addressof @tv_w_leaf_ed : !llvm.ptr
    %wi = llvm.mlir.addressof @tv_w_inter_ec : !llvm.ptr
    %wr = llvm.mlir.addressof @tv_w_root_ed : !llvm.ptr
    %wc = llvm.mlir.addressof @tv_w_leaf_crit : !llvm.ptr
    %wa = llvm.mlir.addressof @tv_w_leaf_ca : !llvm.ptr
    %crit = llvm.mlir.addressof @tv_leaf_crit : !llvm.ptr
    %ca = llvm.mlir.addressof @tv_leaf_ca : !llvm.ptr
    %dup = llvm.mlir.addressof @tv_leaf_dup : !llvm.ptr
    %false = llvm.mlir.addressof @tv_leaf_false : !llvm.ptr
    %ll = func.call @gload(%leafl) : (!llvm.ptr) -> i64
    %il = func.call @gload(%interl) : (!llvm.ptr) -> i64
    %rl = func.call @gload(%rootl) : (!llvm.ptr) -> i64
    %sl = func.call @gload(%rsal) : (!llvm.ptr) -> i64
    %k1 = func.call @parses_as(%leaf, %ll, %wl) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %k2 = func.call @parses_as(%inter, %il, %wi) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %k3 = func.call @parses_as(%root, %rl, %wr) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    // Re-encoded leaf variants (host-built, see header): an extra critical
    // private extension sets flag 32; CA:TRUE without keyUsage.
    %n406 = arith.constant 406 : i64
    %n373 = arith.constant 373 : i64
    %n402 = arith.constant 402 : i64
    %k4 = func.call @parses_as(%crit, %n406, %wc) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %k5 = func.call @parses_as(%ca, %n373, %wa) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    // Duplicate keyUsage (§4.2) and an explicitly encoded critical FALSE
    // (X.690 §11.5 DEFAULT) are malformed.
    %r6 = func.call @parse_rc(%dup, %n402) : (!llvm.ptr, i64) -> i64
    %r7 = func.call @parse_rc(%false, %n373) : (!llvm.ptr, i64) -> i64
    // Trailing byte after the Certificate SEQUENCE.
    %n512 = arith.constant 512 : i64
    %z8 = arith.constant 0 : i8
    %buf = llvm.alloca %n512 x i8 : (i64) -> !llvm.ptr
    %d0 = llvm.call @memset(%buf, %z8, %n512) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %d1 = llvm.call @memcpy(%buf, %leaf, %ll) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %ll1 = arith.addi %ll, %c1 : i64
    %r8 = func.call @parse_rc(%buf, %ll1) : (!llvm.ptr, i64) -> i64
    %r9 = func.call @parse_rc(%rsa, %sl) : (!llvm.ptr, i64) -> i64
    // keyUsage digitalSignature is 03 02 07 80 (unused-bits octet at byte
    // 233 of fx_leaf_ed); 00 80 and 06 80 leave trailing zero bits, which
    // DER removes (X.690 §11.2.2), and must be malformed.
    %n233 = arith.constant 233 : i64
    %kub = llvm.getelementptr %buf[%n233] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u0 = arith.constant 0 : i8
    %u6 = arith.constant 6 : i8
    %u7 = arith.constant 7 : i8
    llvm.store %u0, %kub : i8, !llvm.ptr
    %r10 = func.call @parse_rc(%buf, %ll) : (!llvm.ptr, i64) -> i64
    llvm.store %u6, %kub : i8, !llvm.ptr
    %r11 = func.call @parse_rc(%buf, %ll) : (!llvm.ptr, i64) -> i64
    llvm.store %u7, %kub : i8, !llvm.ptr
    %r12 = func.call @parse_rc(%buf, %ll) : (!llvm.ptr, i64) -> i64
    %e1 = func.call @t_expect(%c0, %k1, %c1) : (i64, i1, i64) -> i64
    %e2 = func.call @t_expect(%e1, %k2, %c2) : (i64, i1, i64) -> i64
    %e3 = func.call @t_expect(%e2, %k3, %c3) : (i64, i1, i64) -> i64
    %e4 = func.call @t_expect(%e3, %k4, %c4) : (i64, i1, i64) -> i64
    %e5 = func.call @t_expect(%e4, %k5, %c5) : (i64, i1, i64) -> i64
    %e6 = func.call @chk_eq(%e5, %r6, %mal, %c6) : (i64, i64, i64, i64) -> i64
    %e7 = func.call @chk_eq(%e6, %r7, %mal, %c7) : (i64, i64, i64, i64) -> i64
    %e8 = func.call @chk_eq(%e7, %r8, %mal, %c8) : (i64, i64, i64, i64) -> i64
    %e9 = func.call @chk_eq(%e8, %r9, %c0, %c9) : (i64, i64, i64, i64) -> i64
    %e10 = func.call @chk_eq(%e9, %r10, %mal, %c10) : (i64, i64, i64, i64) -> i64
    %e11 = func.call @chk_eq(%e10, %r11, %mal, %c11) : (i64, i64, i64, i64) -> i64
    %e12 = func.call @chk_eq(%e11, %r12, %c0, %c12) : (i64, i64, i64, i64) -> i64
    return %e12 : i64
  }

  // Anchor entries and SPKI extraction.  Host values: root_ed subject Name
  // TLV at 104 (49 bytes), Ed25519 key at 165 (32 bytes); root_rsa subject
  // at 108 (45), RSAPublicKey at 177 (270); inter_ec P-256 point at 184
  // (65 bytes, equal to cryptography's X962 UncompressedPoint).
  func.func @test_x509_anchor_spki() -> i64 attributes {test.pure} {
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
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c45 = arith.constant 45 : i64
    %c49 = arith.constant 49 : i64
    %c65 = arith.constant 65 : i64
    %c104 = arith.constant 104 : i64
    %c108 = arith.constant 108 : i64
    %c165 = arith.constant 165 : i64
    %c177 = arith.constant 177 : i64
    %c184 = arith.constant 184 : i64
    %c270 = arith.constant 270 : i64
    %mal = arith.constant -513 : i64
    %root = llvm.mlir.addressof @fx_root_ed : !llvm.ptr
    %rootl = llvm.mlir.addressof @fx_root_ed_len : !llvm.ptr
    %rsa = llvm.mlir.addressof @fx_root_rsa : !llvm.ptr
    %rsal = llvm.mlir.addressof @fx_root_rsa_len : !llvm.ptr
    %inter = llvm.mlir.addressof @fx_inter_ec : !llvm.ptr
    %interl = llvm.mlir.addressof @fx_inter_ec_len : !llvm.ptr
    %pt = llvm.mlir.addressof @tv_inter_point : !llvm.ptr
    %rl = func.call @gload(%rootl) : (!llvm.ptr) -> i64
    %sl = func.call @gload(%rsal) : (!llvm.ptr) -> i64
    %il = func.call @gload(%interl) : (!llvm.ptr) -> i64
    %anc = llvm.alloca %c14 x i64 : (i64) -> !llvm.ptr
    %ra = func.call @anchors(%anc) : (!llvm.ptr) -> i64
    %a0 = llvm.load %anc : !llvm.ptr -> !llvm.ptr
    %k1 = llvm.icmp "eq" %a0, %root : !llvm.ptr
    %w1 = func.call @word(%anc, %c1) : (!llvm.ptr, i64) -> i64
    %w2 = func.call @word(%anc, %c2) : (!llvm.ptr, i64) -> i64
    %w3 = func.call @word(%anc, %c3) : (!llvm.ptr, i64) -> i64
    %w4 = func.call @word(%anc, %c4) : (!llvm.ptr, i64) -> i64
    %w5 = func.call @word(%anc, %c5) : (!llvm.ptr, i64) -> i64
    %w6 = func.call @word(%anc, %c6) : (!llvm.ptr, i64) -> i64
    %w9 = func.call @word(%anc, %c9) : (!llvm.ptr, i64) -> i64
    %w10 = func.call @word(%anc, %c10) : (!llvm.ptr, i64) -> i64
    %w11 = func.call @word(%anc, %c11) : (!llvm.ptr, i64) -> i64
    %w12 = func.call @word(%anc, %c12) : (!llvm.ptr, i64) -> i64
    %w13 = func.call @word(%anc, %c13) : (!llvm.ptr, i64) -> i64
    %out = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %rs = func.call @x509_spki(%inter, %il, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %alg = func.call @word(%out, %c0) : (!llvm.ptr, i64) -> i64
    %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %kp = llvm.load %o1 : !llvm.ptr -> !llvm.ptr
    %klen = func.call @word(%out, %c2) : (!llvm.ptr, i64) -> i64
    %want = llvm.getelementptr %inter[%c184] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %k15 = llvm.icmp "eq" %kp, %want : !llvm.ptr
    %k16 = func.call @memeq(%kp, %pt, %c65) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    // Truncated input propagates the parse error.
    %il1 = arith.subi %il, %c1 : i64
    %rt = func.call @x509_spki(%inter, %il1, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %rat = func.call @x509_anchor_from_der(%anc, %root, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e1 = func.call @chk_eq(%c0, %ra, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @t_expect(%e1, %k1, %c2) : (i64, i1, i64) -> i64
    %e3 = func.call @chk_eq(%e2, %w1, %rl, %c3) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @chk_eq(%e3, %w2, %c104, %c4) : (i64, i64, i64, i64) -> i64
    %e5 = func.call @chk_eq(%e4, %w3, %c49, %c5) : (i64, i64, i64, i64) -> i64
    %e6 = func.call @chk_eq(%e5, %w4, %c1, %c6) : (i64, i64, i64, i64) -> i64
    %e7 = func.call @chk_eq(%e6, %w5, %c165, %c7) : (i64, i64, i64, i64) -> i64
    %e8 = func.call @chk_eq(%e7, %w6, %c32, %c8) : (i64, i64, i64, i64) -> i64
    %e9 = func.call @chk_eq(%e8, %w9, %c108, %c9) : (i64, i64, i64, i64) -> i64
    %e10 = func.call @chk_eq(%e9, %w10, %c45, %c10) : (i64, i64, i64, i64) -> i64
    %e11 = func.call @chk_eq(%e10, %w11, %c3, %c11) : (i64, i64, i64, i64) -> i64
    %e12 = func.call @chk_eq(%e11, %w12, %c177, %c12) : (i64, i64, i64, i64) -> i64
    %e13 = func.call @chk_eq(%e12, %w13, %c270, %c13) : (i64, i64, i64, i64) -> i64
    %e14 = func.call @chk_eq(%e13, %rs, %c0, %c14) : (i64, i64, i64, i64) -> i64
    %e14b = func.call @chk_eq(%e14, %alg, %c2, %c14) : (i64, i64, i64, i64) -> i64
    %e14c = func.call @chk_eq(%e14b, %klen, %c65, %c14) : (i64, i64, i64, i64) -> i64
    %e15 = func.call @t_expect(%e14c, %k15, %c15) : (i64, i1, i64) -> i64
    %e16 = func.call @t_expect(%e15, %k16, %c16) : (i64, i1, i64) -> i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %e17 = func.call @chk_eq(%e16, %rt, %mal, %c17) : (i64, i64, i64, i64) -> i64
    %e18 = func.call @chk_eq(%e17, %rat, %mal, %c18) : (i64, i64, i64, i64) -> i64
    %w8 = func.call @word(%anc, %c8) : (!llvm.ptr, i64) -> i64
    %c19 = arith.constant 19 : i64
    %e19 = func.call @chk_eq(%e18, %w8, %sl, %c19) : (i64, i64, i64, i64) -> i64
    return %e19 : i64
  }

  // x509_sig_verify on the fixtures' own signatures: root_ed self-signature
  // (Ed25519), inter_ec's signature over leaf_ed (ecdsa-with-SHA256);
  // algorithm/key mismatches are unsupported, wrong lengths and other
  // messages are bad signatures.  Offsets from the host walk: root_ed TBS
  // 4+261, signature 275+64, key 165+32; leaf_ed TBS 4+295, signature
  // 314+72; inter_ec point 184+65.
  func.func @test_x509_sig_verify() -> i64 attributes {test.pure} {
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
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %c65 = arith.constant 65 : i64
    %c72 = arith.constant 72 : i64
    %badsig = arith.constant -515 : i64
    %unsup = arith.constant -520 : i64
    %root = llvm.mlir.addressof @fx_root_ed : !llvm.ptr
    %leaf = llvm.mlir.addressof @fx_leaf_ed : !llvm.ptr
    %inter = llvm.mlir.addressof @fx_inter_ec : !llvm.ptr
    %n4 = arith.constant 4 : i64
    %rtbs = llvm.getelementptr %root[%n4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n275 = arith.constant 275 : i64
    %rsig = llvm.getelementptr %root[%n275] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n165 = arith.constant 165 : i64
    %rkey = llvm.getelementptr %root[%n165] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n261 = arith.constant 261 : i64
    %ltbs = llvm.getelementptr %leaf[%n4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n314 = arith.constant 314 : i64
    %lsig = llvm.getelementptr %leaf[%n314] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n295 = arith.constant 295 : i64
    %n184 = arith.constant 184 : i64
    %ikey = llvm.getelementptr %inter[%n184] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r1 = func.call @x509_sig_verify(%c1, %rkey, %c32, %c1, %rtbs, %n261, %rsig, %c64) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r2 = func.call @x509_sig_verify(%c2, %ikey, %c65, %c2, %ltbs, %n295, %lsig, %c72) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    // One message byte fewer.
    %n260 = arith.constant 260 : i64
    %r3 = func.call @x509_sig_verify(%c1, %rkey, %c32, %c1, %rtbs, %n260, %rsig, %c64) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %n294 = arith.constant 294 : i64
    %r4 = func.call @x509_sig_verify(%c2, %ikey, %c65, %c2, %ltbs, %n294, %lsig, %c72) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    // Ed25519 signature algorithm with a P-256 key and vice versa; RSA.
    %r5 = func.call @x509_sig_verify(%c2, %ikey, %c65, %c1, %rtbs, %n261, %rsig, %c64) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r6 = func.call @x509_sig_verify(%c1, %rkey, %c32, %c2, %ltbs, %n295, %lsig, %c72) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r7 = func.call @x509_sig_verify(%c3, %rkey, %c32, %c0, %rtbs, %n261, %rsig, %c64) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    // Ed25519 signature of the wrong length.
    %r8 = func.call @x509_sig_verify(%c1, %rkey, %c32, %c1, %rtbs, %n261, %rsig, %c63) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e1 = func.call @chk_eq(%c0, %r1, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @chk_eq(%e1, %r2, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @chk_eq(%e2, %r3, %badsig, %c3) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @chk_eq(%e3, %r4, %badsig, %c4) : (i64, i64, i64, i64) -> i64
    %e5 = func.call @chk_eq(%e4, %r5, %unsup, %c5) : (i64, i64, i64, i64) -> i64
    %e6 = func.call @chk_eq(%e5, %r6, %unsup, %c6) : (i64, i64, i64, i64) -> i64
    %e7 = func.call @chk_eq(%e6, %r7, %unsup, %c7) : (i64, i64, i64, i64) -> i64
    %e8 = func.call @chk_eq(%e7, %r8, %badsig, %c8) : (i64, i64, i64, i64) -> i64
    return %e8 : i64
  }

  // --- path validation ---------------------------------------------------

  // [leaf_ed, inter_ec] -> root_ed at 2026-06-01T00:00:00Z (1780272000,
  // calendar.timegm) for host server.r0.test, the wildcard
  // foo.apps.r0.test, mixed case and no host; leaf_key_out is the leaf's
  // Ed25519 key (offset 169, bytes from cryptography's raw public key).
  // Validity bounds are inclusive: leaf notAfter 2035-01-01 (2051222400).
  // [leaf, inter, root_ed] ends in a certificate identical to the anchor.
  // `openssl verify -attime 1780272000 -CAfile root_ed.pem -untrusted
  // inter_ec.pem -verify_hostname <host> leaf_ed.pem` agrees on all hosts.
  func.func @test_x509_chain_ok() -> i64 attributes {test.pure} {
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
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c169 = arith.constant 169 : i64
    %now = arith.constant 1780272000 : i64
    %na = arith.constant 2051222400 : i64
    %expired = arith.constant -514 : i64
    %leaf = llvm.mlir.addressof @fx_leaf_ed : !llvm.ptr
    %leafl = llvm.mlir.addressof @fx_leaf_ed_len : !llvm.ptr
    %inter = llvm.mlir.addressof @fx_inter_ec : !llvm.ptr
    %interl = llvm.mlir.addressof @fx_inter_ec_len : !llvm.ptr
    %root = llvm.mlir.addressof @fx_root_ed : !llvm.ptr
    %rootl = llvm.mlir.addressof @fx_root_ed_len : !llvm.ptr
    %hs = llvm.mlir.addressof @h_server : !llvm.ptr
    %hw = llvm.mlir.addressof @h_wild : !llvm.ptr
    %hm = llvm.mlir.addressof @h_mixed : !llvm.ptr
    %lk = llvm.mlir.addressof @tv_leaf_key : !llvm.ptr
    %ll = func.call @gload(%leafl) : (!llvm.ptr) -> i64
    %il = func.call @gload(%interl) : (!llvm.ptr) -> i64
    %rl = func.call @gload(%rootl) : (!llvm.ptr) -> i64
    %anc = llvm.alloca %c14 x i64 : (i64) -> !llvm.ptr
    %ra = func.call @anchors(%anc) : (!llvm.ptr) -> i64
    %certs = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %kout = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    func.call @setc(%certs, %c0, %leaf, %ll) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @setc(%certs, %c1, %inter, %il) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %r1 = func.call @x509_verify_chain(%certs, %c2, %anc, %c2, %hs, %c14, %now, %c1, %kout) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %alg = func.call @word(%kout, %c0) : (!llvm.ptr, i64) -> i64
    %o1 = llvm.getelementptr %kout[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %kp = llvm.load %o1 : !llvm.ptr -> !llvm.ptr
    %klen = func.call @word(%kout, %c2) : (!llvm.ptr, i64) -> i64
    %want = llvm.getelementptr %leaf[%c169] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %kpok = llvm.icmp "eq" %kp, %want : !llvm.ptr
    %kbytes = func.call @memeq(%kp, %lk, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r2 = func.call @run(%leaf, %ll, %inter, %il, %root, %rl, %c2, %anc, %c2, %hw, %c16, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %r3 = func.call @run(%leaf, %ll, %inter, %il, %root, %rl, %c2, %anc, %c2, %hm, %c16, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %r4 = func.call @run(%leaf, %ll, %inter, %il, %root, %rl, %c2, %anc, %c2, %hs, %c0, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %r5 = func.call @run(%leaf, %ll, %inter, %il, %root, %rl, %c3, %anc, %c2, %hs, %c14, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %r6 = func.call @run(%leaf, %ll, %inter, %il, %root, %rl, %c2, %anc, %c2, %hs, %c14, %na) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %na1 = arith.addi %na, %c1 : i64
    %r7 = func.call @run(%leaf, %ll, %inter, %il, %root, %rl, %c2, %anc, %c2, %hs, %c14, %na1) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    // Only root_ed as anchor (na = 1).
    %r8 = func.call @run(%leaf, %ll, %inter, %il, %root, %rl, %c2, %anc, %c1, %hs, %c14, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %e0 = func.call @chk_eq(%c0, %ra, %c0, %c9) : (i64, i64, i64, i64) -> i64
    %e1 = func.call @chk_eq(%e0, %r1, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %e1a = func.call @chk_eq(%e1, %alg, %c1, %c8) : (i64, i64, i64, i64) -> i64
    %e1b = func.call @chk_eq(%e1a, %klen, %c32, %c8) : (i64, i64, i64, i64) -> i64
    %e1c = func.call @t_expect(%e1b, %kpok, %c8) : (i64, i1, i64) -> i64
    %e1d = func.call @t_expect(%e1c, %kbytes, %c8) : (i64, i1, i64) -> i64
    %e2 = func.call @chk_eq(%e1d, %r2, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @chk_eq(%e2, %r3, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @chk_eq(%e3, %r4, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %e5 = func.call @chk_eq(%e4, %r5, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %e6 = func.call @chk_eq(%e5, %r6, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %e7 = func.call @chk_eq(%e6, %r7, %expired, %c7) : (i64, i64, i64, i64) -> i64
    %c10 = arith.constant 10 : i64
    %e8 = func.call @chk_eq(%e7, %r8, %c0, %c10) : (i64, i64, i64, i64) -> i64
    return %e8 : i64
  }

  // Error codes on the real fixtures.  Expectations match `openssl
  // verify` (expired, not yet valid at 1735689599 = notBefore - 1,
  // hostname mismatch, missing issuer, CA misuse; OpenSSL reports the
  // child_of_leaf case as its missing keyCertSign, this validator checks
  // cA first).
  func.func @test_x509_chain_errors() -> i64 attributes {test.pure} {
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
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %c512 = arith.constant 512 : i64
    %now = arith.constant 1780272000 : i64
    %early = arith.constant 1735689599 : i64
    %mal = arith.constant -513 : i64
    %expired = arith.constant -514 : i64
    %badsig = arith.constant -515 : i64
    %unknown = arith.constant -516 : i64
    %notca = arith.constant -517 : i64
    %hosterr = arith.constant -519 : i64
    %unsup = arith.constant -520 : i64
    %pathlen = arith.constant -521 : i64
    %leaf = llvm.mlir.addressof @fx_leaf_ed : !llvm.ptr
    %leafl = llvm.mlir.addressof @fx_leaf_ed_len : !llvm.ptr
    %exp = llvm.mlir.addressof @fx_leaf_expired : !llvm.ptr
    %expl = llvm.mlir.addressof @fx_leaf_expired_len : !llvm.ptr
    %inter = llvm.mlir.addressof @fx_inter_ec : !llvm.ptr
    %interl = llvm.mlir.addressof @fx_inter_ec_len : !llvm.ptr
    %child = llvm.mlir.addressof @fx_child_of_leaf : !llvm.ptr
    %childl = llvm.mlir.addressof @fx_child_of_leaf_len : !llvm.ptr
    %lrsa = llvm.mlir.addressof @fx_leaf_rsa : !llvm.ptr
    %lrsal = llvm.mlir.addressof @fx_leaf_rsa_len : !llvm.ptr
    %hs = llvm.mlir.addressof @h_server : !llvm.ptr
    %ho = llvm.mlir.addressof @h_other : !llvm.ptr
    %hab = llvm.mlir.addressof @h_ab : !llvm.ptr
    %happs = llvm.mlir.addressof @h_apps : !llvm.ptr
    %hdot = llvm.mlir.addressof @h_dotapps : !llvm.ptr
    %hstar = llvm.mlir.addressof @h_star : !llvm.ptr
    %ll = func.call @gload(%leafl) : (!llvm.ptr) -> i64
    %el = func.call @gload(%expl) : (!llvm.ptr) -> i64
    %il = func.call @gload(%interl) : (!llvm.ptr) -> i64
    %cl = func.call @gload(%childl) : (!llvm.ptr) -> i64
    %rsl = func.call @gload(%lrsal) : (!llvm.ptr) -> i64
    %anc = llvm.alloca %c14 x i64 : (i64) -> !llvm.ptr
    %ra = func.call @anchors(%anc) : (!llvm.ptr) -> i64
    %buf = llvm.alloca %c512 x i8 : (i64) -> !llvm.ptr
    %r1 = func.call @run(%exp, %el, %inter, %il, %inter, %il, %c2, %anc, %c2, %hs, %c14, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %r2 = func.call @run(%leaf, %ll, %inter, %il, %inter, %il, %c2, %anc, %c2, %hs, %c14, %early) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %r3 = func.call @run(%leaf, %ll, %inter, %il, %inter, %il, %c2, %anc, %c2, %ho, %c13, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %r4 = func.call @run(%leaf, %ll, %inter, %il, %inter, %il, %c2, %anc, %c2, %hab, %c16, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %r5 = func.call @run(%leaf, %ll, %inter, %il, %inter, %il, %c2, %anc, %c2, %happs, %c12, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %r6 = func.call @run(%leaf, %ll, %inter, %il, %inter, %il, %c2, %anc, %c2, %hdot, %c13, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %r7 = func.call @run(%leaf, %ll, %inter, %il, %inter, %il, %c2, %anc, %c2, %hstar, %c14, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    // Leaf with its last signature byte (an ECDSA s octet at 385) flipped.
    %d1 = llvm.call @memcpy(%buf, %leaf, %ll) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %n385 = arith.constant 385 : i64
    %p385 = llvm.getelementptr %buf[%n385] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b385 = llvm.load %p385 : !llvm.ptr -> i8
    %one8 = arith.constant 1 : i8
    %x385 = arith.xori %b385, %one8 : i8
    llvm.store %x385, %p385 : i8, !llvm.ptr
    %r8 = func.call @run(%buf, %ll, %inter, %il, %inter, %il, %c2, %anc, %c2, %hs, %c14, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    // inter_ec with its last Ed25519 signature byte (426) flipped.
    %d2 = llvm.call @memcpy(%buf, %inter, %il) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %n426 = arith.constant 426 : i64
    %p426 = llvm.getelementptr %buf[%n426] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b426 = llvm.load %p426 : !llvm.ptr -> i8
    %x426 = arith.xori %b426, %one8 : i8
    llvm.store %x426, %p426 : i8, !llvm.ptr
    %r9 = func.call @run(%leaf, %ll, %buf, %il, %inter, %il, %c2, %anc, %c2, %hs, %c14, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    // Missing intermediate; empty anchor list.
    %r10 = func.call @run(%leaf, %ll, %inter, %il, %inter, %il, %c1, %anc, %c2, %hs, %c14, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %r11 = func.call @run(%leaf, %ll, %inter, %il, %inter, %il, %c2, %anc, %c0, %hs, %c14, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    // child_of_leaf issued by the CA:FALSE leaf.
    %r12 = func.call @run(%child, %cl, %leaf, %ll, %inter, %il, %c3, %anc, %c2, %hs, %c0, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    // sha256WithRSAEncryption leaf under the RSA-2048 anchor verifies
    // (`openssl verify -attime 1780272000 -CAfile root_rsa.pem
    // -verify_hostname server.r0.test leaf_rsa.pem`: OK).
    %r13 = func.call @run(%lrsa, %rsl, %inter, %il, %inter, %il, %c1, %anc, %c2, %hs, %c14, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    // n = 0 and n = 9.
    %r14 = func.call @run(%leaf, %ll, %inter, %il, %inter, %il, %c0, %anc, %c2, %hs, %c14, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %r15 = func.call @run(%leaf, %ll, %inter, %il, %inter, %il, %c9, %anc, %c2, %hs, %c14, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    // child_of_leaf is not the leaf's issuer (issuer/subject mismatch).
    %r16 = func.call @run(%leaf, %ll, %child, %cl, %inter, %il, %c2, %anc, %c2, %hs, %c0, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %e0 = func.call @chk_eq(%c0, %ra, %c0, %c19) : (i64, i64, i64, i64) -> i64
    %e1 = func.call @chk_eq(%e0, %r1, %expired, %c1) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @chk_eq(%e1, %r2, %expired, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @chk_eq(%e2, %r3, %hosterr, %c3) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @chk_eq(%e3, %r4, %hosterr, %c4) : (i64, i64, i64, i64) -> i64
    %e5 = func.call @chk_eq(%e4, %r5, %hosterr, %c5) : (i64, i64, i64, i64) -> i64
    %e6 = func.call @chk_eq(%e5, %r6, %hosterr, %c6) : (i64, i64, i64, i64) -> i64
    %e7 = func.call @chk_eq(%e6, %r7, %hosterr, %c7) : (i64, i64, i64, i64) -> i64
    %e8 = func.call @chk_eq(%e7, %r8, %badsig, %c8) : (i64, i64, i64, i64) -> i64
    %e9 = func.call @chk_eq(%e8, %r9, %badsig, %c9) : (i64, i64, i64, i64) -> i64
    %e10 = func.call @chk_eq(%e9, %r10, %unknown, %c10) : (i64, i64, i64, i64) -> i64
    %e11 = func.call @chk_eq(%e10, %r11, %unknown, %c11) : (i64, i64, i64, i64) -> i64
    %e12 = func.call @chk_eq(%e11, %r12, %notca, %c12) : (i64, i64, i64, i64) -> i64
    %e13 = func.call @chk_eq(%e12, %r13, %c0, %c13) : (i64, i64, i64, i64) -> i64
    %e14 = func.call @chk_eq(%e13, %r14, %mal, %c14) : (i64, i64, i64, i64) -> i64
    %e15 = func.call @chk_eq(%e14, %r15, %pathlen, %c15) : (i64, i64, i64, i64) -> i64
    %e16 = func.call @chk_eq(%e15, %r16, %unknown, %c16) : (i64, i64, i64, i64) -> i64
    return %e16 : i64
  }

  // Re-encoded leaf_ed variants (host-built from leaf_ed's extension list
  // with a Python DER encoder; their signatures no longer verify, but each
  // fails a check that runs before signature verification):
  //   leaf_ca:   basicConstraints CA:TRUE, no keyUsage, used as an
  //              intermediate between child_of_leaf and inter_ec (pathlen 0)
  //              -> -521
  //   leaf_crit: extra critical extension 1.3.6.1.4.1.55555.1 -> -518
  //   leaf_ku_cs: keyUsage keyCertSign only -> -518
  //   leaf_eku_client: extKeyUsage clientAuth only -> -518 as a server
  //              certificate; as a client certificate (purpose 2) it passes
  //              the extKeyUsage check and fails only on its signature
  //              (the original one, over the unmodified TBS) -> -515
  //   leaf_nosan: no subjectAltName (subject CN is still server.r0.test,
  //              no CN fallback) -> -519
  func.func @test_x509_chain_tampered() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c14 = arith.constant 14 : i64
    %now = arith.constant 1780272000 : i64
    %kuerr = arith.constant -518 : i64
    %hosterr = arith.constant -519 : i64
    %pathlen = arith.constant -521 : i64
    %inter = llvm.mlir.addressof @fx_inter_ec : !llvm.ptr
    %interl = llvm.mlir.addressof @fx_inter_ec_len : !llvm.ptr
    %child = llvm.mlir.addressof @fx_child_of_leaf : !llvm.ptr
    %childl = llvm.mlir.addressof @fx_child_of_leaf_len : !llvm.ptr
    %ca = llvm.mlir.addressof @tv_leaf_ca : !llvm.ptr
    %crit = llvm.mlir.addressof @tv_leaf_crit : !llvm.ptr
    %kucs = llvm.mlir.addressof @tv_leaf_ku_cs : !llvm.ptr
    %ekuc = llvm.mlir.addressof @tv_leaf_eku_client : !llvm.ptr
    %nosan = llvm.mlir.addressof @tv_leaf_nosan : !llvm.ptr
    %hs = llvm.mlir.addressof @h_server : !llvm.ptr
    %il = func.call @gload(%interl) : (!llvm.ptr) -> i64
    %cl = func.call @gload(%childl) : (!llvm.ptr) -> i64
    %n373 = arith.constant 373 : i64
    %n406 = arith.constant 406 : i64
    %n386 = arith.constant 386 : i64
    %n342 = arith.constant 342 : i64
    %anc = llvm.alloca %c14 x i64 : (i64) -> !llvm.ptr
    %ra = func.call @anchors(%anc) : (!llvm.ptr) -> i64
    %r1 = func.call @run(%child, %cl, %ca, %n373, %inter, %il, %c3, %anc, %c2, %hs, %c0, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %r2 = func.call @run(%crit, %n406, %inter, %il, %inter, %il, %c2, %anc, %c2, %hs, %c14, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %r3 = func.call @run(%kucs, %n386, %inter, %il, %inter, %il, %c2, %anc, %c2, %hs, %c14, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %r4 = func.call @run(%ekuc, %n386, %inter, %il, %inter, %il, %c2, %anc, %c2, %hs, %c14, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %r5 = func.call @run(%nosan, %n342, %inter, %il, %inter, %il, %c2, %anc, %c2, %hs, %c14, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %e0 = func.call @chk_eq(%c0, %ra, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %e1 = func.call @chk_eq(%e0, %r1, %pathlen, %c1) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @chk_eq(%e1, %r2, %kuerr, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @chk_eq(%e2, %r3, %kuerr, %c3) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @chk_eq(%e3, %r4, %kuerr, %c4) : (i64, i64, i64, i64) -> i64
    %e5 = func.call @chk_eq(%e4, %r5, %hosterr, %c5) : (i64, i64, i64, i64) -> i64
    %r7 = func.call @run_for(%c2, %ekuc, %n386, %inter, %il, %inter, %il, %c2, %anc, %c2, %hs, %c0, %now) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %sigerr = arith.constant -515 : i64
    %e7 = func.call @chk_eq(%e5, %r7, %sigerr, %c7) : (i64, i64, i64, i64) -> i64
    return %e7 : i64
  }

  // Every truncation length 0..len-1 of leaf_ed is -513; every single-byte
  // change inside the leaf's tbsCertificate (bytes 0..298: outer header +
  // TBS at 4, 295 bytes) and 64 random changes anywhere make the full
  // chain check fail (every byte is either structure or signed).
  func.func @test_x509_chain_mutations() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c14 = arith.constant 14 : i64
    %c64 = arith.constant 64 : i64
    %c255 = arith.constant 255 : i64
    %c299 = arith.constant 299 : i64
    %c512 = arith.constant 512 : i64
    %now = arith.constant 1780272000 : i64
    %mal = arith.constant -513 : i64
    %leaf = llvm.mlir.addressof @fx_leaf_ed : !llvm.ptr
    %leafl = llvm.mlir.addressof @fx_leaf_ed_len : !llvm.ptr
    %inter = llvm.mlir.addressof @fx_inter_ec : !llvm.ptr
    %interl = llvm.mlir.addressof @fx_inter_ec_len : !llvm.ptr
    %hs = llvm.mlir.addressof @h_server : !llvm.ptr
    %ll = func.call @gload(%leafl) : (!llvm.ptr) -> i64
    %il = func.call @gload(%interl) : (!llvm.ptr) -> i64
    %anc = llvm.alloca %c14 x i64 : (i64) -> !llvm.ptr
    %ra = func.call @anchors(%anc) : (!llvm.ptr) -> i64
    %buf = llvm.alloca %c512 x i8 : (i64) -> !llvm.ptr
    %d0 = llvm.call @memcpy(%buf, %leaf, %ll) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // Code 1000 + L for the first truncation not rejected as malformed.
    %c1000 = arith.constant 1000 : i64
    %t = scf.for %l = %c0 to %ll step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %r = func.call @run(%buf, %l, %inter, %il, %inter, %il, %c2, %anc, %c2, %hs, %c14, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %code = arith.addi %c1000, %l : i64
      %e = func.call @chk_eq(%err, %r, %mal, %code) : (i64, i64, i64, i64) -> i64
      scf.yield %e : i64
    }
    // Code 2000 + position for an accepted TBS change.
    %c2000 = arith.constant 2000 : i64
    %seed = arith.constant 88172645463325252 : i64
    %f:2 = scf.for %p = %c0 to %c299 step %c1 iter_args(%err = %t, %x = %seed) -> (i64, i64) : i64 {
      %x1 = func.call @xorshift(%x) : (i64) -> i64
      %v = arith.remui %x1, %c255 : i64
      %v1 = arith.addi %v, %c1 : i64
      %v8 = arith.trunci %v1 : i64 to i8
      %q = llvm.getelementptr %buf[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %old = llvm.load %q : !llvm.ptr -> i8
      %new = arith.xori %old, %v8 : i8
      llvm.store %new, %q : i8, !llvm.ptr
      %r = func.call @run(%buf, %ll, %inter, %il, %inter, %il, %c2, %anc, %c2, %hs, %c14, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      llvm.store %old, %q : i8, !llvm.ptr
      %ok = arith.cmpi ne, %r, %c0 : i64
      %code = arith.addi %c2000, %p : i64
      %e = func.call @t_expect(%err, %ok, %code) : (i64, i1, i64) -> i64
      scf.yield %e, %x1 : i64, i64
    }
    // Code 3000 + trial for an accepted random change.
    %c3000 = arith.constant 3000 : i64
    %g:2 = scf.for %k = %c0 to %c64 step %c1 iter_args(%err = %f#0, %x = %f#1) -> (i64, i64) : i64 {
      %x1 = func.call @xorshift(%x) : (i64) -> i64
      %p = arith.remui %x1, %ll : i64
      %sh = arith.shrui %x1, %c8 : i64
      %v = arith.remui %sh, %c255 : i64
      %v1 = arith.addi %v, %c1 : i64
      %v8 = arith.trunci %v1 : i64 to i8
      %q = llvm.getelementptr %buf[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %old = llvm.load %q : !llvm.ptr -> i8
      %new = arith.xori %old, %v8 : i8
      llvm.store %new, %q : i8, !llvm.ptr
      %r = func.call @run(%buf, %ll, %inter, %il, %inter, %il, %c2, %anc, %c2, %hs, %c14, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      llvm.store %old, %q : i8, !llvm.ptr
      %ok = arith.cmpi ne, %r, %c0 : i64
      %code = arith.addi %c3000, %k : i64
      %e = func.call @t_expect(%err, %ok, %code) : (i64, i1, i64) -> i64
      scf.yield %e, %x1 : i64, i64
    }
    // The restored copy still verifies (code 4000).
    %r0 = func.call @run(%buf, %ll, %inter, %il, %inter, %il, %c2, %anc, %c2, %hs, %c14, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %c4000 = arith.constant 4000 : i64
    %e1 = func.call @chk_eq(%g#0, %r0, %c0, %c4000) : (i64, i64, i64, i64) -> i64
    %c4001 = arith.constant 4001 : i64
    %e2 = func.call @chk_eq(%e1, %ra, %c0, %c4001) : (i64, i64, i64, i64) -> i64
    return %e2 : i64
  }

  // 2000 copies of a random fixture with one random byte replaced and a
  // random length (1 in 16 truncated): x509_cert_parse returns 0 or -513,
  // and on success every reported field lies inside the buffer and the
  // signature ends at len.
  func.func @test_x509_parse_fuzz() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c21 = arith.constant 21 : i64
    %c22 = arith.constant 22 : i64
    %c25 = arith.constant 25 : i64
    %c1024 = arith.constant 1024 : i64
    %mal = arith.constant -513 : i64
    %trials = arith.constant 2000 : i64
    %buf = llvm.alloca %c1024 x i8 : (i64) -> !llvm.ptr
    %c = llvm.alloca %c25 x i64 : (i64) -> !llvm.ptr
    %tab = llvm.alloca %c14 x i64 : (i64) -> !llvm.ptr
    %f0 = llvm.mlir.addressof @fx_root_ed : !llvm.ptr
    %l0 = llvm.mlir.addressof @fx_root_ed_len : !llvm.ptr
    %f1 = llvm.mlir.addressof @fx_inter_ec : !llvm.ptr
    %l1 = llvm.mlir.addressof @fx_inter_ec_len : !llvm.ptr
    %f2 = llvm.mlir.addressof @fx_leaf_ed : !llvm.ptr
    %l2 = llvm.mlir.addressof @fx_leaf_ed_len : !llvm.ptr
    %f3 = llvm.mlir.addressof @fx_leaf_expired : !llvm.ptr
    %l3 = llvm.mlir.addressof @fx_leaf_expired_len : !llvm.ptr
    %f4 = llvm.mlir.addressof @fx_child_of_leaf : !llvm.ptr
    %l4 = llvm.mlir.addressof @fx_child_of_leaf_len : !llvm.ptr
    %f5 = llvm.mlir.addressof @fx_root_rsa : !llvm.ptr
    %l5 = llvm.mlir.addressof @fx_root_rsa_len : !llvm.ptr
    %f6 = llvm.mlir.addressof @fx_leaf_rsa : !llvm.ptr
    %l6 = llvm.mlir.addressof @fx_leaf_rsa_len : !llvm.ptr
    %v0 = func.call @gload(%l0) : (!llvm.ptr) -> i64
    %v1 = func.call @gload(%l1) : (!llvm.ptr) -> i64
    %v2 = func.call @gload(%l2) : (!llvm.ptr) -> i64
    %v3 = func.call @gload(%l3) : (!llvm.ptr) -> i64
    %v4 = func.call @gload(%l4) : (!llvm.ptr) -> i64
    %v5 = func.call @gload(%l5) : (!llvm.ptr) -> i64
    %v6 = func.call @gload(%l6) : (!llvm.ptr) -> i64
    %i0 = arith.constant 0 : i64
    %i1 = arith.constant 1 : i64
    %i2 = arith.constant 2 : i64
    %i3 = arith.constant 3 : i64
    %i4 = arith.constant 4 : i64
    %i5 = arith.constant 5 : i64
    %i6 = arith.constant 6 : i64
    func.call @setc(%tab, %i0, %f0, %v0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @setc(%tab, %i1, %f1, %v1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @setc(%tab, %i2, %f2, %v2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @setc(%tab, %i3, %f3, %v3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @setc(%tab, %i4, %f4, %v4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @setc(%tab, %i5, %f5, %v5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @setc(%tab, %i6, %f6, %v6) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %seed = arith.constant 1442695040888963407 : i64
    %res:3 = scf.for %k = %c0 to %trials step %c1 iter_args(%x = %seed, %err = %c0, %good = %c0) -> (i64, i64, i64) : i64 {
      %x1 = func.call @xorshift(%x) : (i64) -> i64
      %which = arith.remui %x1, %c7 : i64
      %w2 = arith.muli %which, %c2 : i64
      %pe = llvm.getelementptr %tab[%w2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %src = llvm.load %pe : !llvm.ptr -> !llvm.ptr
      %w21 = arith.addi %w2, %c1 : i64
      %full = func.call @word(%tab, %w21) : (!llvm.ptr, i64) -> i64
      %d = llvm.call @memcpy(%buf, %src, %full) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %x2 = func.call @xorshift(%x1) : (i64) -> i64
      %pos = arith.remui %x2, %full : i64
      %sh = arith.shrui %x2, %c12 : i64
      %v8 = arith.trunci %sh : i64 to i8
      %q = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %v8, %q : i8, !llvm.ptr
      %x3 = func.call @xorshift(%x2) : (i64) -> i64
      %full1 = arith.addi %full, %c1 : i64
      %cut = arith.remui %x3, %full1 : i64
      %sel = arith.remui %x3, %c16 : i64
      %keep = arith.cmpi ne, %sel, %c0 : i64
      %len = arith.select %keep, %full, %cut : i64
      %rc = func.call @x509_cert_parse(%buf, %len, %c) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %is0 = arith.cmpi eq, %rc, %c0 : i64
      %ismal = arith.cmpi eq, %rc, %mal : i64
      %known = arith.ori %is0, %ismal : i1
      %sane = scf.if %is0 -> (i1) {
        %to = func.call @word(%c, %c0) : (!llvm.ptr, i64) -> i64
        %tl = func.call @word(%c, %c1) : (!llvm.ptr, i64) -> i64
        %so = func.call @word(%c, %c10) : (!llvm.ptr, i64) -> i64
        %sl = func.call @word(%c, %c11) : (!llvm.ptr, i64) -> i64
        %ko = func.call @word(%c, %c13) : (!llvm.ptr, i64) -> i64
        %kl = func.call @word(%c, %c14) : (!llvm.ptr, i64) -> i64
        %go = func.call @word(%c, %c15) : (!llvm.ptr, i64) -> i64
        %gl = func.call @word(%c, %c16) : (!llvm.ptr, i64) -> i64
        %ao = func.call @word(%c, %c21) : (!llvm.ptr, i64) -> i64
        %al = func.call @word(%c, %c22) : (!llvm.ptr, i64) -> i64
        %te = arith.addi %to, %tl : i64
        %se = arith.addi %so, %sl : i64
        %ke = arith.addi %ko, %kl : i64
        %ge = arith.addi %go, %gl : i64
        %ae = arith.addi %ao, %al : i64
        %a1 = arith.cmpi ule, %te, %len : i64
        %a2 = arith.cmpi ule, %se, %te : i64
        %a3 = arith.cmpi ule, %ke, %te : i64
        %a4 = arith.cmpi eq, %ge, %len : i64
        %a5 = arith.cmpi ule, %ae, %te : i64
        %a6 = arith.cmpi ule, %tl, %len : i64
        %b1 = arith.andi %a1, %a2 : i1
        %b2 = arith.andi %b1, %a3 : i1
        %b3 = arith.andi %b2, %a4 : i1
        %b4 = arith.andi %b3, %a5 : i1
        %b5 = arith.andi %b4, %a6 : i1
        scf.yield %b5 : i1
      } else {
        scf.yield %known : i1
      }
      %t = arith.constant true
      %insane = arith.xori %sane, %t : i1
      %clean = arith.cmpi eq, %err, %c0 : i64
      %first = arith.andi %clean, %insane : i1
      %k1 = arith.addi %k, %c1 : i64
      %err1 = arith.select %first, %k1, %err : i64
      %gi = arith.extui %is0 : i1 to i64
      %good1 = arith.addi %good, %gi : i64
      scf.yield %x3, %err1, %good1 : i64, i64, i64
    }
    // Key and signature bytes are opaque to the parser, so a large share of
    // single-byte changes must still parse (code 100001 otherwise).
    %c500 = arith.constant 500 : i64
    %few = arith.cmpi ult, %res#2, %c500 : i64
    %clean2 = arith.cmpi eq, %res#1, %c0 : i64
    %vac = arith.andi %clean2, %few : i1
    %vcode = arith.constant 100001 : i64
    %r = arith.select %vac, %vcode, %res#1 : i64
    return %r : i64
  }

  // ML-DSA-65 (RFC 9881): fx_leaf_ml parses as signature algorithm 11 and
  // key algorithm 8 with the 1952-byte key; fx_root_ml is a usable anchor;
  // the chain leaf -> root verifies (the root's ML-DSA signature on the
  // leaf, `openssl verify -CAfile ml_root.pem ml_leaf.pem`: OK); the leaf
  // with its last signature byte changed is -515.
  func.func @test_x509_mldsa() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %c25 = arith.constant 25 : i64
    %c1952 = arith.constant 1952 : i64
    %now = arith.constant 1780272000 : i64
    %sigerr = arith.constant -515 : i64
    %leaf = llvm.mlir.addressof @fx_leaf_ml : !llvm.ptr
    %leaflp = llvm.mlir.addressof @fx_leaf_ml_len : !llvm.ptr
    %ll = func.call @gload(%leaflp) : (!llvm.ptr) -> i64
    %root = llvm.mlir.addressof @fx_root_ml : !llvm.ptr
    %rootlp = llvm.mlir.addressof @fx_root_ml_len : !llvm.ptr
    %rl = func.call @gload(%rootlp) : (!llvm.ptr) -> i64
    %hs = llvm.mlir.addressof @h_server : !llvm.ptr
    %c = llvm.alloca %c25 x i64 : (i64) -> !llvm.ptr
    %rp = func.call @x509_cert_parse(%leaf, %ll, %c) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %e1 = func.call @chk_eq(%c0, %rp, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %salg = func.call @word(%c, %c5) : (!llvm.ptr, i64) -> i64
    %e2 = func.call @chk_eq(%e1, %salg, %c11, %c2) : (i64, i64, i64, i64) -> i64
    %kalg = func.call @word(%c, %c12) : (!llvm.ptr, i64) -> i64
    %e3 = func.call @chk_eq(%e2, %kalg, %c8, %c3) : (i64, i64, i64, i64) -> i64
    %klen = func.call @word(%c, %c14) : (!llvm.ptr, i64) -> i64
    %e4 = func.call @chk_eq(%e3, %klen, %c1952, %c3) : (i64, i64, i64, i64) -> i64
    %anc = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
    %ra = func.call @x509_anchor_from_der(%anc, %root, %rl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e5 = func.call @chk_eq(%e4, %ra, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %r1 = func.call @run(%leaf, %ll, %root, %rl, %root, %rl, %c2, %anc, %c1, %hs, %c14, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %e6 = func.call @chk_eq(%e5, %r1, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %copy = llvm.alloca %ll x i8 : (i64) -> !llvm.ptr
    %m = llvm.call @memcpy(%copy, %leaf, %ll) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %last = arith.subi %ll, %c1 : i64
    %lp = llvm.getelementptr %copy[%last] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %lp : !llvm.ptr -> i8
    %one8 = arith.constant 1 : i8
    %bx = arith.xori %b, %one8 : i8
    llvm.store %bx, %lp : i8, !llvm.ptr
    %r2 = func.call @run(%copy, %ll, %root, %rl, %root, %rl, %c2, %anc, %c1, %hs, %c14, %now) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %e7 = func.call @chk_eq(%e6, %r2, %sigerr, %c7) : (i64, i64, i64, i64) -> i64
    return %e7 : i64
  }
}
