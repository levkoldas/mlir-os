// QUIC packet protection and header tests (net/quic/packet.mlir) against
// the RFC 9001 Appendix A and RFC 9000 Appendix A.2/A.3 vectors, extracted
// from https://www.rfc-editor.org/rfc/rfc9001.txt.
//
// test_packet_pn_rfc9000      A.2 encoding lengths, A.3 decoding, window
//   wrap-around in both directions
// test_packet_initial_keys    A.1 client/server Initial key, iv, hp, secret
// test_packet_client_initial  A.2 header build, 1200-byte protected packet
//   byte-exact, then parse + header-protection removal + open round trip
// test_packet_server_initial  A.3 server Initial byte-exact, round trip, a
//   tampered tag rejected with the packet left untouched
// test_packet_chacha_short    A.5 ChaCha20-Poly1305 keys, "quic ku" update,
//   21-byte short-header packet byte-exact and opened again
// test_packet_parse_errors    truncated/oversized/unknown-version headers,
//   Retry (A.4) parsing, Version Negotiation build/parse
// test_packet_retry_rfc9001   A.4 Retry integrity tag recomputed from the
//   ODCID 0x8394c8f03e515708, quic_write_retry layout + self-verification,
//   the same packet with the RFC's 0xff first byte byte-exact, verify
//   accepts A.4 and rejects a bit flip / wrong ODCID / short packet, parsed
//   Retry Token, truncated tag and write errors
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @tls13_expand_label(i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @quic_keys_init(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @quic_keys_next(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @quic_keys_clear(!llvm.ptr)
  func.func private @quic_initial_keys(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @quic_pn_len(i64, i64) -> i64
  func.func private @quic_pn_decode(i64, i64, i64) -> i64
  func.func private @quic_seal_packet(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  func.func private @quic_hp_remove(!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @quic_open_job(!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @aead_open_batch(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64

  // One packet opened as the receive path does (quic_open_job, a batch of
  // one): plaintext length (len - hdrlen - 16) | -1.
  func.func private @open_packet(%k: !llvm.ptr, %pkt: !llvm.ptr, %hl: i64, %len: i64, %pn: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %jsz = layout.size @aead_job
    %job = llvm.alloca %jsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %j = func.call @quic_open_job(%k, %pkt, %hl, %len, %pn, %job) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %j, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %ctx = layout.load %k, @quic_keys::@aead : !llvm.ptr -> !llvm.ptr
      %b = func.call @aead_open_batch(%ctx, %job, %c1, %null) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %st = layout.load %job, @aead_job::@status : !llvm.ptr -> i64
      %auth = arith.cmpi eq, %st, %c0 : i64
      %cl = arith.subi %len, %hl : i64
      %pl = arith.subi %cl, %c16 : i64
      %v = arith.select %auth, %pl, %m1 : i64
      scf.yield %v : i64
    } else {
      scf.yield %m1 : i64
    }
    return %r : i64
  }
  func.func private @quic_parse_header(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @quic_write_long(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
  func.func private @quic_write_short(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  func.func private @quic_write_vn(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @quic_retry_tag(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @quic_write_retry(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @quic_retry_verify(!llvm.ptr, i64, !llvm.ptr, i64) -> i1
  llvm.mlir.global internal constant @l_key("quic key") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_iv("quic iv") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @dcid("\83\94\C8\F0\3E\51\57\08") {addr_space = 0 : i32}  // 8 B
  llvm.mlir.global internal constant @scid("\F0\67\A5\50\2A\42\62\B5") {addr_space = 0 : i32}  // 8 B
  llvm.mlir.global internal constant @c_secret("\C0\0C\F1\51\CA\5B\E0\75\ED\0E\BF\B5\C8\03\23\C4\2D\6B\7D\B6\78\81\28\9A\F4\00\8F\1F\6C\35\7A\EA") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @c_key("\1F\36\96\13\DD\76\D5\46\77\30\EF\CB\E3\B1\A2\2D") {addr_space = 0 : i32}  // 16 B
  llvm.mlir.global internal constant @c_iv("\FA\04\4B\2F\42\A3\FD\3B\46\FB\25\5C") {addr_space = 0 : i32}  // 12 B
  llvm.mlir.global internal constant @c_hp("\9F\50\44\9E\04\A0\E8\10\28\3A\1E\99\33\AD\ED\D2") {addr_space = 0 : i32}  // 16 B
  llvm.mlir.global internal constant @s_secret("\3C\19\98\28\FD\13\9E\FD\21\6C\15\5A\D8\44\CC\81\FB\82\FA\8D\74\46\FA\7D\78\BE\80\3A\CD\DA\95\1B") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @s_key("\CF\3A\53\31\65\3C\36\4C\88\F0\F3\79\B6\06\7E\37") {addr_space = 0 : i32}  // 16 B
  llvm.mlir.global internal constant @s_iv("\0A\C1\49\3C\A1\90\58\53\B0\BB\A0\3E") {addr_space = 0 : i32}  // 12 B
  llvm.mlir.global internal constant @s_hp("\C2\06\B8\D9\B9\F0\F3\76\44\43\0B\49\0E\EA\A3\14") {addr_space = 0 : i32}  // 16 B
  llvm.mlir.global internal constant @c_crypto("\06\00\40\F1\01\00\00\ED\03\03\EB\F8\FA\56\F1\29\39\B9\58\4A\38\96\47\2E\C4\0B\B8\63\CF\D3\E8\68\04\FE\3A\47\F0\6A\2B\69\48\4C\00\00\04\13\01\13\02\01\00\00\C0\00\00\00\10\00\0E\00\00\0B\65\78\61\6D\70\6C\65\2E\63\6F\6D\FF\01\00\01\00\00\0A\00\08\00\06\00\1D\00\17\00\18\00\10\00\07\00\05\04\61\6C\70\6E\00\05\00\05\01\00\00\00\00\00\33\00\26\00\24\00\1D\00\20\93\70\B2\C9\CA\A4\7F\BA\BA\F4\55\9F\ED\BA\75\3D\E1\71\FA\71\F5\0F\1C\E1\5D\43\E9\94\EC\74\D7\48\00\2B\00\03\02\03\04\00\0D\00\10\00\0E\04\03\05\03\06\03\02\03\08\04\08\05\08\06\00\2D\00\02\01\01\00\1C\00\02\40\01\00\39\00\32\04\08\FF\FF\FF\FF\FF\FF\FF\FF\05\04\80\00\FF\FF\07\04\80\00\FF\FF\08\01\10\01\04\80\00\75\30\09\01\10\0F\08\83\94\C8\F0\3E\51\57\08\06\04\80\00\FF\FF") {addr_space = 0 : i32}  // 245 B
  llvm.mlir.global internal constant @c_hdr("\C3\00\00\00\01\08\83\94\C8\F0\3E\51\57\08\00\00\44\9E\00\00\00\02") {addr_space = 0 : i32}  // 22 B
  llvm.mlir.global internal constant @c_pkt("\C0\00\00\00\01\08\83\94\C8\F0\3E\51\57\08\00\00\44\9E\7B\9A\EC\34\D1\B1\C9\8D\D7\68\9F\B8\EC\11\D2\42\B1\23\DC\9B\D8\BA\B9\36\B4\7D\92\EC\35\6C\0B\AB\7D\F5\97\6D\27\CD\44\9F\63\30\00\99\F3\99\1C\26\0E\C4\C6\0D\17\B3\1F\84\29\15\7B\B3\5A\12\82\A6\43\A8\D2\26\2C\AD\67\50\0C\AD\B8\E7\37\8C\8E\B7\53\9E\C4\D4\90\5F\ED\1B\EE\1F\C8\AA\FB\A1\7C\75\0E\2C\7A\CE\01\E6\00\5F\80\FC\B7\DF\62\12\30\C8\37\11\B3\93\43\FA\02\8C\EA\7F\7F\B5\FF\89\EA\C2\30\82\49\A0\22\52\15\5E\23\47\B6\3D\58\C5\45\7A\FD\84\D0\5D\FF\FD\B2\03\92\84\4A\E8\12\15\46\82\E9\CF\01\2F\90\21\A6\F0\BE\17\DD\D0\C2\08\4D\CE\25\FF\9B\06\CD\E5\35\D0\F9\20\A2\DB\1B\F3\62\C2\3E\59\6D\11\A4\F5\A6\CF\39\48\83\8A\3A\EC\4E\15\DA\F8\50\0A\6E\F6\9E\C4\E3\FE\B6\B1\D9\8E\61\0A\C8\B7\EC\3F\AF\6A\D7\60\B7\BA\D1\DB\4B\A3\48\5E\8A\94\DC\25\0A\E3\FD\B4\1E\D1\5F\B6\A8\E5\EB\A0\FC\3D\D6\0B\C8\E3\0C\5C\42\87\E5\38\05\DB\05\9A\E0\64\8D\B2\F6\42\64\ED\5E\39\BE\2E\20\D8\2D\F5\66\DA\8D\D5\99\8C\CA\BD\AE\05\30\60\AE\6C\7B\43\78\E8\46\D2\9F\37\ED\7B\4E\A9\EC\5D\82\E7\96\1B\7F\25\A9\32\38\51\F6\81\D5\82\36\3A\A5\F8\99\37\F5\A6\72\58\BF\63\AD\6F\1A\0B\1D\96\DB\D4\FA\DD\FC\EF\C5\26\6B\A6\61\17\22\39\5C\90\65\56\BE\52\AF\E3\F5\65\63\6A\D1\B1\7D\50\8B\73\D8\74\3E\EB\52\4B\E2\2B\3D\CB\C2\C7\46\8D\54\11\9C\74\68\44\9A\13\D8\E3\B9\58\11\A1\98\F3\49\1D\E3\E7\FE\94\2B\33\04\07\AB\F8\2A\4E\D7\C1\B3\11\66\3A\C6\98\90\F4\15\70\15\85\3D\91\E9\23\03\7C\22\7A\33\CD\D5\EC\28\1C\A3\F7\9C\44\54\6B\9D\90\CA\00\F0\64\C9\9E\3D\D9\79\11\D3\9F\E9\C5\D0\B2\3A\22\9A\23\4C\B3\61\86\C4\81\9E\8B\9C\59\27\72\66\32\29\1D\6A\41\82\11\CC\29\62\E2\0F\E4\7F\EB\3E\DF\33\0F\2C\60\3A\9D\48\C0\FC\B5\69\9D\BF\E5\89\64\25\C5\BA\C4\AE\E8\2E\57\A8\5A\AF\4E\25\13\E4\F0\57\96\B0\7B\A2\EE\47\D8\05\06\F8\D2\C2\5E\50\FD\14\DE\71\E6\C4\18\55\93\02\F9\39\B0\E1\AB\D5\76\F2\79\C4\B2\E0\FE\B8\5C\1F\28\FF\18\F5\88\91\FF\EF\13\2E\EF\2F\A0\93\46\AE\E3\3C\28\EB\13\0F\F2\8F\5B\76\69\53\33\41\13\21\19\96\D2\00\11\A1\98\E3\FC\43\3F\9F\25\41\01\0A\E1\7C\1B\F2\02\58\0F\60\47\47\2F\B3\68\57\FE\84\3B\19\F5\98\40\09\DD\C3\24\04\4E\84\7A\4F\4A\0A\B3\4F\71\95\95\DE\37\25\2D\62\35\36\5E\9B\84\39\2B\06\10\85\34\9D\73\20\3A\4A\13\E9\6F\54\32\EC\0F\D4\A1\EE\65\AC\CD\D5\E3\90\4D\F5\4C\1D\A5\10\B0\FF\20\DC\C0\C7\7F\CB\2C\0E\0E\B6\05\CB\05\04\DB\87\63\2C\F3\D8\B4\DA\E6\E7\05\76\9D\1D\E3\54\27\01\23\CB\11\45\0E\FC\60\AC\47\68\3D\7B\8D\0F\81\13\65\56\5F\D9\8C\4C\8E\B9\36\BC\AB\8D\06\9F\C3\3B\D8\01\B0\3A\DE\A2\E1\FB\C5\AA\46\3D\08\CA\19\89\6D\2B\F5\9A\07\1B\85\1E\6C\23\90\52\17\2F\29\6B\FB\5E\72\40\47\90\A2\18\10\14\F3\B9\4A\4E\97\D1\17\B4\38\13\03\68\CC\39\DB\B2\D1\98\06\5A\E3\98\65\47\92\6C\D2\16\2F\40\A2\9F\0C\3C\87\45\C0\F5\0F\BA\38\52\E5\66\D4\45\75\C2\9D\39\A0\3F\0C\DA\72\19\84\B6\F4\40\59\1F\35\5E\12\D4\39\FF\15\0A\AB\76\13\49\9D\BD\49\AD\AB\C8\67\6E\EF\02\3B\15\B6\5B\FC\5C\A0\69\48\10\9F\23\F3\50\DB\82\12\35\35\EB\8A\74\33\BD\AB\CB\90\92\71\A6\EC\BC\B5\8B\93\6A\88\CD\4E\8F\2E\6F\F5\80\01\75\F1\13\25\3D\8F\A9\CA\88\85\C2\F5\52\E6\57\DC\60\3F\25\2E\1A\8E\30\8F\76\F0\BE\79\E2\FB\8F\5D\5F\BB\E2\E3\0E\CA\DD\22\07\23\C8\C0\AE\A8\07\8C\DF\CB\38\68\26\3F\F8\F0\94\00\54\DA\48\78\18\93\A7\E4\9A\D5\AF\F4\AF\30\0C\D8\04\A6\B6\27\9A\B3\FF\3A\FB\64\49\1C\85\19\4A\AB\76\0D\58\A6\06\65\4F\9F\44\00\E8\B3\85\91\35\6F\BF\64\25\AC\A2\6D\C8\52\44\25\9F\F2\B1\9C\41\B9\F9\6F\3C\A9\EC\1D\DE\43\4D\A7\D2\D3\92\B9\05\DD\F3\D1\F9\AF\93\D1\AF\59\50\BD\49\3F\5A\A7\31\B4\05\6D\F3\1B\D2\67\B6\B9\0A\07\98\31\AA\F5\79\BE\0A\39\01\31\37\AA\C6\D4\04\F5\18\CF\D4\68\40\64\7E\78\BF\E7\06\CA\4C\F5\E9\C5\45\3E\9F\7C\FD\2B\8B\4C\8D\16\9A\44\E5\5C\88\D4\A9\A7\F9\47\42\41\E2\21\AF\44\86\00\18\AB\08\56\97\2E\19\4C\D9\34") {addr_space = 0 : i32}  // 1200 B
  llvm.mlir.global internal constant @s_payload("\02\00\00\00\00\06\00\40\5A\02\00\00\56\03\03\EE\FC\E7\F7\B3\7B\A1\D1\63\2E\96\67\78\25\DD\F7\39\88\CF\C7\98\25\DF\56\6D\C5\43\0B\9A\04\5A\12\00\13\01\00\00\2E\00\33\00\24\00\1D\00\20\9D\3C\94\0D\89\69\0B\84\D0\8A\60\99\3C\14\4E\CA\68\4D\10\81\28\7C\83\4D\53\11\BC\F3\2B\B9\DA\1A\00\2B\00\02\03\04") {addr_space = 0 : i32}  // 99 B
  llvm.mlir.global internal constant @s_hdr("\C1\00\00\00\01\00\08\F0\67\A5\50\2A\42\62\B5\00\40\75\00\01") {addr_space = 0 : i32}  // 20 B
  llvm.mlir.global internal constant @s_pkt("\CF\00\00\00\01\00\08\F0\67\A5\50\2A\42\62\B5\00\40\75\C0\D9\5A\48\2C\D0\99\1C\D2\5B\0A\AC\40\6A\58\16\B6\39\41\00\F3\7A\1C\69\79\75\54\78\0B\B3\8C\C5\A9\9F\5E\DE\4C\F7\3C\3E\C2\49\3A\18\39\B3\DB\CB\A3\F6\EA\46\C5\B7\68\4D\F3\54\8E\7D\DE\B9\C3\BF\9C\73\CC\3F\3B\DE\D7\4B\56\2B\FB\19\FB\84\02\2F\8E\F4\CD\D9\37\95\D7\7D\06\ED\BB\7A\AF\2F\58\89\18\50\AB\BD\CA\3D\20\39\8C\27\64\56\CB\C4\21\58\40\7D\D0\74\EE") {addr_space = 0 : i32}  // 135 B
  llvm.mlir.global internal constant @cc_secret("\9A\C3\12\A7\F8\77\46\8E\BE\69\42\27\48\AD\00\A1\54\43\F1\82\03\A0\7D\60\60\F6\88\F3\0F\21\63\2B") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @cc_key("\C6\D9\8F\F3\44\1C\3F\E1\B2\18\20\94\F6\9C\AA\2E\D4\B7\16\B6\54\88\96\0A\7A\98\49\79\FB\23\E1\C8") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @cc_iv("\E0\45\9B\34\74\BD\D0\E4\4A\41\C1\44") {addr_space = 0 : i32}  // 12 B
  llvm.mlir.global internal constant @cc_hp("\25\A2\82\B9\E8\2F\06\F2\1F\48\89\17\A4\FC\8F\1B\73\57\36\85\60\85\97\D0\EF\CB\07\6B\0A\B7\A7\A4") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @cc_ku("\12\23\50\47\55\03\6D\55\63\42\EE\93\61\D2\53\42\1A\82\6C\9E\CD\F3\C7\14\86\84\B3\6B\71\48\81\F9") {addr_space = 0 : i32}  // 32 B
  llvm.mlir.global internal constant @cc_hdr("\42\00\BF\F4") {addr_space = 0 : i32}  // 4 B
  llvm.mlir.global internal constant @cc_pkt("\4C\FE\41\89\65\5E\5C\D5\5C\41\F6\90\80\57\5D\79\99\C2\5A\5B\FB") {addr_space = 0 : i32}  // 21 B
  llvm.mlir.global internal constant @retry("\FF\00\00\00\01\00\08\F0\67\A5\50\2A\42\62\B5\74\6F\6B\65\6E\04\A2\65\BA\2E\FF\4D\82\90\58\FB\3F\0F\24\96\BA") {addr_space = 0 : i32}  // 36 B
  llvm.mlir.global internal constant @bad_dcid("\C3\00\00\00\01\15\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\40\15\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}  // 52 B
  llvm.mlir.global internal constant @bad_ver("\C3\FF\00\00\1D\08\83\94\C8\F0\3E\51\57\08\00\00\44\9E\00\00\00\02") {addr_space = 0 : i32}  // 22 B
  llvm.mlir.global internal constant @bad_fixed("\83\00\00\00\01\08\83\94\C8\F0\3E\51\57\08\00\00\40\15\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}  // 39 B
  llvm.mlir.global internal constant @bad_token("\C3\00\00\00\01\08\83\94\C8\F0\3E\51\57\08\00\3F\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}  // 24 B
  llvm.mlir.global internal constant @ok_hs("\E3\00\00\00\01\00\08\F0\67\A5\50\2A\42\62\B5\40\15\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\C3") {addr_space = 0 : i32}  // 39 B
  llvm.mlir.global internal constant @retry_token("token") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @vn_ver("\00\00\00\01") {addr_space = 0 : i32}  // 4 B

  // First failing check wins: prev if nonzero, else 0 when ok, else code.


  func.func @test_packet_pn_rfc9000() -> i64 {
    %k0 = arith.constant 11295746 : i64
    %k1 = arith.constant 11266227 : i64
    %k2 = arith.constant 2 : i64
    %k3 = arith.constant 1 : i64
    %k4 = arith.constant 11331838 : i64
    %k5 = arith.constant 3 : i64
    %k6 = arith.constant 0 : i64
    %k7 = arith.constant -1 : i64
    %k8 = arith.constant 126 : i64
    %k9 = arith.constant 4 : i64
    %k10 = arith.constant 127 : i64
    %k11 = arith.constant 5 : i64
    %k12 = arith.constant 200 : i64
    %k13 = arith.constant 6 : i64
    %k14 = arith.constant 11298994 : i64
    %k15 = arith.constant 7 : i64
    %k16 = arith.constant 11298995 : i64
    %k17 = arith.constant 8 : i64
    %k18 = arith.constant 1073741824 : i64
    %k19 = arith.constant 9 : i64
    %k20 = arith.constant 2147483647 : i64
    %k21 = arith.constant 10 : i64
    %k22 = arith.constant 2821665002 : i64
    %k23 = arith.constant 39730 : i64
    %k24 = arith.constant 16 : i64
    %k25 = arith.constant 2821692210 : i64
    %k26 = arith.constant 11 : i64
    %k27 = arith.constant 23554 : i64
    %k28 = arith.constant 12 : i64
    %k29 = arith.constant 24 : i64
    %k30 = arith.constant 13 : i64
    %k31 = arith.constant 14 : i64
    %k32 = arith.constant 32 : i64
    %k33 = arith.constant 15 : i64
    %k34 = arith.constant 255 : i64
    %k35 = arith.constant 256 : i64
    %k36 = arith.constant 17 : i64
    %k37 = arith.constant 511 : i64
    %k38 = arith.constant 513 : i64
    %k39 = arith.constant 18 : i64
    %k40 = arith.constant 383 : i64
    %k41 = arith.constant 128 : i64
    %k42 = arith.constant 384 : i64
    %k43 = arith.constant 19 : i64
    %k44 = arith.constant 767 : i64
    %k45 = arith.constant 254 : i64
    %k46 = arith.constant 766 : i64
    %k47 = arith.constant 20 : i64
    %k48 = arith.constant 65534 : i64
    %k49 = arith.constant 65537 : i64
    %k50 = arith.constant 21 : i64
    %k51 = arith.constant 65536 : i64
    %k52 = arith.constant 65535 : i64
    %k53 = arith.constant 22 : i64
    %k54 = arith.constant 654360563 : i64
    %k55 = arith.constant 49140 : i64
    %k56 = arith.constant 654360564 : i64
    %k57 = arith.constant 23 : i64
    %f0 = arith.constant 0 : i64
    %v1 = func.call @quic_pn_len(%k0, %k1) : (i64, i64) -> i64
    %v2 = arith.cmpi eq, %v1, %k2 : i64
    %v3 = func.call @t_expect(%f0, %v2, %k3) : (i64, i1, i64) -> i64
    %v4 = func.call @quic_pn_len(%k4, %k1) : (i64, i64) -> i64
    %v5 = arith.cmpi eq, %v4, %k5 : i64
    %v6 = func.call @t_expect(%v3, %v5, %k2) : (i64, i1, i64) -> i64
    %v7 = func.call @quic_pn_len(%k6, %k7) : (i64, i64) -> i64
    %v8 = arith.cmpi eq, %v7, %k3 : i64
    %v9 = func.call @t_expect(%v6, %v8, %k5) : (i64, i1, i64) -> i64
    %v10 = func.call @quic_pn_len(%k8, %k7) : (i64, i64) -> i64
    %v11 = arith.cmpi eq, %v10, %k3 : i64
    %v12 = func.call @t_expect(%v9, %v11, %k9) : (i64, i1, i64) -> i64
    %v13 = func.call @quic_pn_len(%k10, %k7) : (i64, i64) -> i64
    %v14 = arith.cmpi eq, %v13, %k2 : i64
    %v15 = func.call @t_expect(%v12, %v14, %k11) : (i64, i1, i64) -> i64
    %v16 = func.call @quic_pn_len(%k12, %k7) : (i64, i64) -> i64
    %v17 = arith.cmpi eq, %v16, %k2 : i64
    %v18 = func.call @t_expect(%v15, %v17, %k13) : (i64, i1, i64) -> i64
    %v19 = func.call @quic_pn_len(%k14, %k1) : (i64, i64) -> i64
    %v20 = arith.cmpi eq, %v19, %k2 : i64
    %v21 = func.call @t_expect(%v18, %v20, %k15) : (i64, i1, i64) -> i64
    %v22 = func.call @quic_pn_len(%k16, %k1) : (i64, i64) -> i64
    %v23 = arith.cmpi eq, %v22, %k5 : i64
    %v24 = func.call @t_expect(%v21, %v23, %k17) : (i64, i1, i64) -> i64
    %v25 = func.call @quic_pn_len(%k18, %k6) : (i64, i64) -> i64
    %v26 = arith.cmpi eq, %v25, %k9 : i64
    %v27 = func.call @t_expect(%v24, %v26, %k19) : (i64, i1, i64) -> i64
    %v28 = func.call @quic_pn_len(%k20, %k6) : (i64, i64) -> i64
    %v29 = arith.cmpi eq, %v28, %k9 : i64
    %v30 = func.call @t_expect(%v27, %v29, %k21) : (i64, i1, i64) -> i64
    %v31 = func.call @quic_pn_decode(%k22, %k23, %k24) : (i64, i64, i64) -> i64
    %v32 = arith.cmpi eq, %v31, %k25 : i64
    %v33 = func.call @t_expect(%v30, %v32, %k26) : (i64, i1, i64) -> i64
    %v34 = func.call @quic_pn_decode(%k1, %k27, %k24) : (i64, i64, i64) -> i64
    %v35 = arith.cmpi eq, %v34, %k0 : i64
    %v36 = func.call @t_expect(%v33, %v35, %k28) : (i64, i1, i64) -> i64
    %v37 = func.call @quic_pn_decode(%k1, %k4, %k29) : (i64, i64, i64) -> i64
    %v38 = arith.cmpi eq, %v37, %k4 : i64
    %v39 = func.call @t_expect(%v36, %v38, %k30) : (i64, i1, i64) -> i64
    %v40 = func.call @quic_pn_decode(%k7, %k6, %k17) : (i64, i64, i64) -> i64
    %v41 = arith.cmpi eq, %v40, %k6 : i64
    %v42 = func.call @t_expect(%v39, %v41, %k31) : (i64, i1, i64) -> i64
    %v43 = func.call @quic_pn_decode(%k7, %k2, %k32) : (i64, i64, i64) -> i64
    %v44 = arith.cmpi eq, %v43, %k2 : i64
    %v45 = func.call @t_expect(%v42, %v44, %k33) : (i64, i1, i64) -> i64
    %v46 = func.call @quic_pn_decode(%k34, %k6, %k17) : (i64, i64, i64) -> i64
    %v47 = arith.cmpi eq, %v46, %k35 : i64
    %v48 = func.call @t_expect(%v45, %v47, %k24) : (i64, i1, i64) -> i64
    %v49 = func.call @quic_pn_decode(%k35, %k34, %k17) : (i64, i64, i64) -> i64
    %v50 = arith.cmpi eq, %v49, %k34 : i64
    %v51 = func.call @t_expect(%v48, %v50, %k36) : (i64, i1, i64) -> i64
    %v52 = func.call @quic_pn_decode(%k37, %k3, %k17) : (i64, i64, i64) -> i64
    %v53 = arith.cmpi eq, %v52, %k38 : i64
    %v54 = func.call @t_expect(%v51, %v53, %k39) : (i64, i1, i64) -> i64
    %v55 = func.call @quic_pn_decode(%k40, %k41, %k17) : (i64, i64, i64) -> i64
    %v56 = arith.cmpi eq, %v55, %k42 : i64
    %v57 = func.call @t_expect(%v54, %v56, %k43) : (i64, i1, i64) -> i64
    %v58 = func.call @quic_pn_decode(%k44, %k45, %k17) : (i64, i64, i64) -> i64
    %v59 = arith.cmpi eq, %v58, %k46 : i64
    %v60 = func.call @t_expect(%v57, %v59, %k47) : (i64, i1, i64) -> i64
    %v61 = func.call @quic_pn_decode(%k48, %k3, %k24) : (i64, i64, i64) -> i64
    %v62 = arith.cmpi eq, %v61, %k49 : i64
    %v63 = func.call @t_expect(%v60, %v62, %k50) : (i64, i1, i64) -> i64
    %v64 = func.call @quic_pn_decode(%k51, %k52, %k24) : (i64, i64, i64) -> i64
    %v65 = arith.cmpi eq, %v64, %k52 : i64
    %v66 = func.call @t_expect(%v63, %v65, %k53) : (i64, i1, i64) -> i64
    %v67 = func.call @quic_pn_decode(%k54, %k55, %k29) : (i64, i64, i64) -> i64
    %v68 = arith.cmpi eq, %v67, %k56 : i64
    %v69 = func.call @t_expect(%v66, %v68, %k57) : (i64, i1, i64) -> i64
    return %v69 : i64
  }

  func.func @test_packet_initial_keys() -> i64 {
    %k0 = layout.size @quic_keys
    %k1 = arith.constant 8 : i64
    %k2 = arith.constant 0 : i64
    %k3 = arith.constant 1 : i64
    %k4 = arith.constant 4865 : i64
    %k5 = arith.constant 2 : i64
    %k6 = arith.constant 32 : i64
    %k7 = arith.constant 3 : i64
    %k8 = layout.offset @quic_keys::@secret
    %k9 = arith.constant 4 : i64
    %k10 = arith.constant 16 : i64
    %k11 = arith.constant 12 : i64
    %k12 = arith.constant 5 : i64
    %k13 = arith.constant 6 : i64
    %k14 = layout.offset @quic_keys::@hp
    %k15 = arith.constant 7 : i64
    %k16 = arith.constant 9 : i64
    %k17 = arith.constant 10 : i64
    %k18 = arith.constant 11 : i64
    %k19 = arith.constant 13 : i64
    %k20 = arith.constant 14 : i64
    %k21 = arith.constant 15 : i64
    %k22 = arith.constant 4868 : i64
    %k23 = arith.constant -22 : i64
    %k24 = arith.constant 17 : i64
    %f0 = arith.constant 0 : i64
    %true = arith.constant true
    %v1 = llvm.call @alloc_zeroed(%k0) : (i64) -> !llvm.ptr
    %v2 = llvm.call @alloc_zeroed(%k0) : (i64) -> !llvm.ptr
    %v3 = llvm.mlir.addressof @dcid : !llvm.ptr
    %v4 = func.call @quic_initial_keys(%v3, %k1, %v1, %v2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %v5 = arith.cmpi eq, %v4, %k2 : i64
    %v6 = func.call @t_expect(%f0, %v5, %k3) : (i64, i1, i64) -> i64
    %v7 = llvm.getelementptr %v1[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v8 = llvm.load %v7 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v9 = arith.cmpi eq, %v8, %k4 : i64
    %v10 = func.call @t_expect(%v6, %v9, %k5) : (i64, i1, i64) -> i64
    %v11 = llvm.getelementptr %v1[%k1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v12 = llvm.load %v11 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v13 = arith.cmpi eq, %v12, %k6 : i64
    %v14 = func.call @t_expect(%v10, %v13, %k7) : (i64, i1, i64) -> i64
    %v15 = llvm.getelementptr %v1[%k8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v16 = llvm.mlir.addressof @c_secret : !llvm.ptr
    %v17 = func.call @t_memeq(%v15, %v16, %k6) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v18 = func.call @t_expect(%v14, %v17, %k9) : (i64, i1, i64) -> i64
    %v19 = llvm.getelementptr %v1[%k10] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v20 = llvm.mlir.addressof @c_iv : !llvm.ptr
    %v21 = func.call @t_memeq(%v19, %v20, %k11) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v22 = func.call @t_expect(%v18, %v21, %k12) : (i64, i1, i64) -> i64
    %v23_c = layout.load %v1, @quic_keys::@aead : !llvm.ptr -> !llvm.ptr
    %v23 = layout.addr %v23_c, @aead_ctx::@state : !llvm.ptr
    %v24 = llvm.mlir.addressof @c_key : !llvm.ptr
    %v25 = func.call @t_memeq(%v23, %v24, %k10) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v26 = func.call @t_expect(%v22, %v25, %k13) : (i64, i1, i64) -> i64
    %v27 = llvm.getelementptr %v1[%k14] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v28 = llvm.mlir.addressof @c_hp : !llvm.ptr
    %v29 = func.call @t_memeq(%v27, %v28, %k10) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v30 = func.call @t_expect(%v26, %v29, %k15) : (i64, i1, i64) -> i64
    %v31 = llvm.getelementptr %v2[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v32 = llvm.load %v31 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v33 = arith.cmpi eq, %v32, %k4 : i64
    %v34 = func.call @t_expect(%v30, %v33, %k1) : (i64, i1, i64) -> i64
    %v35 = llvm.getelementptr %v2[%k1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v36 = llvm.load %v35 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v37 = arith.cmpi eq, %v36, %k6 : i64
    %v38 = func.call @t_expect(%v34, %v37, %k16) : (i64, i1, i64) -> i64
    %v39 = llvm.getelementptr %v2[%k8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v40 = llvm.mlir.addressof @s_secret : !llvm.ptr
    %v41 = func.call @t_memeq(%v39, %v40, %k6) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v42 = func.call @t_expect(%v38, %v41, %k17) : (i64, i1, i64) -> i64
    %v43 = llvm.getelementptr %v2[%k10] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v44 = llvm.mlir.addressof @s_iv : !llvm.ptr
    %v45 = func.call @t_memeq(%v43, %v44, %k11) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v46 = func.call @t_expect(%v42, %v45, %k18) : (i64, i1, i64) -> i64
    %v47_c = layout.load %v2, @quic_keys::@aead : !llvm.ptr -> !llvm.ptr
    %v47 = layout.addr %v47_c, @aead_ctx::@state : !llvm.ptr
    %v48 = llvm.mlir.addressof @s_key : !llvm.ptr
    %v49 = func.call @t_memeq(%v47, %v48, %k10) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v50 = func.call @t_expect(%v46, %v49, %k11) : (i64, i1, i64) -> i64
    %v51 = llvm.getelementptr %v2[%k14] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v52 = llvm.mlir.addressof @s_hp : !llvm.ptr
    %v53 = func.call @t_memeq(%v51, %v52, %k10) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v54 = func.call @t_expect(%v50, %v53, %k19) : (i64, i1, i64) -> i64
    // Keys are ready while their suite is set.
    %v55s = layout.load %v1, @quic_keys::@suite : !llvm.ptr -> i64
    %z55 = arith.constant 0 : i64
    %v55 = arith.cmpi ne, %v55s, %z55 : i64
    %v56 = func.call @t_expect(%v54, %v55, %k20) : (i64, i1, i64) -> i64
    func.call @quic_keys_clear(%v1) : (!llvm.ptr) -> ()
    %v57s = layout.load %v1, @quic_keys::@suite : !llvm.ptr -> i64
    %v57 = arith.cmpi ne, %v57s, %z55 : i64
    %v58 = arith.xori %v57, %true : i1
    %v59 = func.call @t_expect(%v56, %v58, %k21) : (i64, i1, i64) -> i64
    %v60 = llvm.mlir.addressof @c_secret : !llvm.ptr
    %v61 = func.call @quic_keys_init(%v1, %k22, %v60) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v62 = arith.cmpi eq, %v61, %k23 : i64
    %v63 = func.call @t_expect(%v59, %v62, %k10) : (i64, i1, i64) -> i64
    %v64 = func.call @quic_keys_next(%v2, %v1) : (!llvm.ptr, !llvm.ptr) -> i64
    %v65 = arith.cmpi eq, %v64, %k23 : i64
    %v66 = func.call @t_expect(%v63, %v65, %k24) : (i64, i1, i64) -> i64
    func.call @quic_keys_clear(%v1) : (!llvm.ptr) -> ()
    llvm.call @free(%v1) : (!llvm.ptr) -> ()
    func.call @quic_keys_clear(%v2) : (!llvm.ptr) -> ()
    llvm.call @free(%v2) : (!llvm.ptr) -> ()
    return %v66 : i64
  }

  func.func @test_packet_client_initial() -> i64 {
    %k0 = layout.size @quic_keys
    %k1 = arith.constant 1200 : i64
    %k2 = layout.size @quic_hdr
    %k3 = arith.constant 8 : i64
    %k4 = arith.constant 1162 : i64
    %k5 = arith.constant 0 : i64
    %k6 = arith.constant 1 : i64
    %k7 = arith.constant 4 : i64
    %k8 = arith.constant 2 : i64
    %k9 = arith.constant 22 : i64
    %k10 = arith.constant 3 : i64
    %k11 = arith.constant 245 : i64
    %k12 = arith.constant 5 : i64
    %k13 = arith.constant 6 : i64
    %k14 = arith.constant 7 : i64
    %k15 = arith.constant 16 : i64
    %k16 = arith.constant 9 : i64
    %k17 = arith.constant 24 : i64
    %k18 = arith.constant 10 : i64
    %k19 = arith.constant 32 : i64
    %k20 = arith.constant 11 : i64
    %k21 = arith.constant 48 : i64
    %k22 = arith.constant 12 : i64
    %k23 = arith.constant 64 : i64
    %k24 = arith.constant 13 : i64
    %k25 = arith.constant 72 : i64
    %k26 = arith.constant 18 : i64
    %k27 = arith.constant 14 : i64
    %k28 = arith.constant 80 : i64
    %k29 = arith.constant 15 : i64
    %k30 = arith.constant -1 : i64
    %k31 = arith.constant 17 : i64
    %k32 = arith.constant 19 : i64
    %k33 = arith.constant 20 : i64
    %k34 = arith.constant 267 : i64
    %k35 = arith.constant 917 : i64
    %k36 = arith.constant 21 : i64
    %f0 = arith.constant 0 : i64
    %v1 = llvm.call @alloc_zeroed(%k0) : (i64) -> !llvm.ptr
    %v2 = llvm.call @alloc_zeroed(%k0) : (i64) -> !llvm.ptr
    %v3 = llvm.call @alloc_zeroed(%k1) : (i64) -> !llvm.ptr
    %v4 = llvm.call @alloc_zeroed(%k2) : (i64) -> !llvm.ptr
    %v5 = llvm.call @alloc_zeroed(%k3) : (i64) -> !llvm.ptr
    %v6 = llvm.call @alloc_zeroed(%k4) : (i64) -> !llvm.ptr
    %v7 = llvm.mlir.addressof @dcid : !llvm.ptr
    %v8 = llvm.mlir.zero : !llvm.ptr
    %v9 = func.call @quic_initial_keys(%v7, %k3, %v1, %v2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %v10 = arith.cmpi eq, %v9, %k5 : i64
    %v11 = func.call @t_expect(%f0, %v10, %k6) : (i64, i1, i64) -> i64
    %v12 = func.call @quic_write_long(%v3, %k5, %v7, %k3, %v8, %k5, %v8, %k5, %k7, %k8, %k4) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %v13 = arith.cmpi eq, %v12, %k9 : i64
    %v14 = func.call @t_expect(%v11, %v13, %k8) : (i64, i1, i64) -> i64
    %v15 = llvm.mlir.addressof @c_hdr : !llvm.ptr
    %v16 = func.call @t_memeq(%v3, %v15, %k9) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v17 = func.call @t_expect(%v14, %v16, %k10) : (i64, i1, i64) -> i64
    %v18 = llvm.getelementptr %v3[%k9] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v19 = llvm.mlir.addressof @c_crypto : !llvm.ptr
    %v20 = llvm.call @memcpy(%v18, %v19, %k11) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %v21 = func.call @quic_seal_packet(%v1, %v3, %k9, %k7, %k8, %k4) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %v22 = arith.cmpi eq, %v21, %k1 : i64
    %v23 = func.call @t_expect(%v17, %v22, %k7) : (i64, i1, i64) -> i64
    %v24 = llvm.mlir.addressof @c_pkt : !llvm.ptr
    %v25 = func.call @t_memeq(%v3, %v24, %k1) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v26 = func.call @t_expect(%v23, %v25, %k12) : (i64, i1, i64) -> i64
    %v27 = func.call @quic_parse_header(%v3, %k1, %k5, %v4) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %v28 = arith.cmpi eq, %v27, %k5 : i64
    %v29 = func.call @t_expect(%v26, %v28, %k13) : (i64, i1, i64) -> i64
    %v30 = llvm.getelementptr %v4[%k5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v31 = llvm.load %v30 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v32 = arith.cmpi eq, %v31, %k6 : i64
    %v33 = func.call @t_expect(%v29, %v32, %k14) : (i64, i1, i64) -> i64
    %v34 = llvm.getelementptr %v4[%k3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v35 = llvm.load %v34 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v36 = arith.cmpi eq, %v35, %k5 : i64
    %v37 = func.call @t_expect(%v33, %v36, %k3) : (i64, i1, i64) -> i64
    %v38 = llvm.getelementptr %v4[%k15] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v39 = llvm.load %v38 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v40 = arith.cmpi eq, %v39, %k6 : i64
    %v41 = func.call @t_expect(%v37, %v40, %k16) : (i64, i1, i64) -> i64
    %v42 = llvm.getelementptr %v4[%k17] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v43 = llvm.load %v42 {alignment = 1 : i64} : !llvm.ptr -> !llvm.ptr
    %v44 = llvm.getelementptr %v3[%k13] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v45 = llvm.icmp "eq" %v43, %v44 : !llvm.ptr
    %v46 = func.call @t_expect(%v41, %v45, %k18) : (i64, i1, i64) -> i64
    %v47 = llvm.getelementptr %v4[%k19] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v48 = llvm.load %v47 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v49 = arith.cmpi eq, %v48, %k3 : i64
    %v50 = func.call @t_expect(%v46, %v49, %k20) : (i64, i1, i64) -> i64
    %v51 = llvm.getelementptr %v4[%k21] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v52 = llvm.load %v51 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v53 = arith.cmpi eq, %v52, %k5 : i64
    %v54 = func.call @t_expect(%v50, %v53, %k22) : (i64, i1, i64) -> i64
    %v55 = llvm.getelementptr %v4[%k23] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v56 = llvm.load %v55 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v57 = arith.cmpi eq, %v56, %k5 : i64
    %v58 = func.call @t_expect(%v54, %v57, %k24) : (i64, i1, i64) -> i64
    %v59 = llvm.getelementptr %v4[%k25] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v60 = llvm.load %v59 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v61 = arith.cmpi eq, %v60, %k26 : i64
    %v62 = func.call @t_expect(%v58, %v61, %k27) : (i64, i1, i64) -> i64
    %v63 = llvm.getelementptr %v4[%k28] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v64 = llvm.load %v63 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v65 = arith.cmpi eq, %v64, %k1 : i64
    %v66 = func.call @t_expect(%v62, %v65, %k29) : (i64, i1, i64) -> i64
    %v67 = func.call @quic_hp_remove(%v1, %v3, %k1, %k26, %k30, %v5) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %v68 = arith.cmpi eq, %v67, %k9 : i64
    %v69 = func.call @t_expect(%v66, %v68, %k15) : (i64, i1, i64) -> i64
    %v70 = llvm.getelementptr %v5[%k5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v71 = llvm.load %v70 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v72 = arith.cmpi eq, %v71, %k8 : i64
    %v73 = func.call @t_expect(%v69, %v72, %k31) : (i64, i1, i64) -> i64
    %v74 = llvm.mlir.addressof @c_hdr : !llvm.ptr
    %v75 = func.call @t_memeq(%v3, %v74, %k9) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v76 = func.call @t_expect(%v73, %v75, %k26) : (i64, i1, i64) -> i64
    %v77 = func.call @open_packet(%v1, %v3, %k9, %k1, %k8) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %v78 = arith.cmpi eq, %v77, %k4 : i64
    %v79 = func.call @t_expect(%v76, %v78, %k32) : (i64, i1, i64) -> i64
    %v80 = llvm.getelementptr %v3[%k9] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v81 = llvm.mlir.addressof @c_crypto : !llvm.ptr
    %v82 = func.call @t_memeq(%v80, %v81, %k11) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v83 = func.call @t_expect(%v79, %v82, %k33) : (i64, i1, i64) -> i64
    %v84 = llvm.getelementptr %v3[%k34] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v85 = func.call @t_memeq(%v84, %v6, %k35) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v86 = func.call @t_expect(%v83, %v85, %k36) : (i64, i1, i64) -> i64
    func.call @quic_keys_clear(%v1) : (!llvm.ptr) -> ()
    llvm.call @free(%v1) : (!llvm.ptr) -> ()
    func.call @quic_keys_clear(%v2) : (!llvm.ptr) -> ()
    llvm.call @free(%v2) : (!llvm.ptr) -> ()
    llvm.call @free(%v3) : (!llvm.ptr) -> ()
    llvm.call @free(%v4) : (!llvm.ptr) -> ()
    llvm.call @free(%v5) : (!llvm.ptr) -> ()
    llvm.call @free(%v6) : (!llvm.ptr) -> ()
    return %v86 : i64
  }

  func.func @test_packet_server_initial() -> i64 {
    %k0 = layout.size @quic_keys
    %k1 = arith.constant 256 : i64
    %k2 = layout.size @quic_hdr
    %k3 = arith.constant 8 : i64
    %k4 = arith.constant 0 : i64
    %k5 = arith.constant 1 : i64
    %k6 = arith.constant 2 : i64
    %k7 = arith.constant 99 : i64
    %k8 = arith.constant 20 : i64
    %k9 = arith.constant 3 : i64
    %k10 = arith.constant 135 : i64
    %k11 = arith.constant 4 : i64
    %k12 = arith.constant 5 : i64
    %k13 = arith.constant 6 : i64
    %k14 = arith.constant 32 : i64
    %k15 = arith.constant 7 : i64
    %k16 = arith.constant 40 : i64
    %k17 = arith.constant 48 : i64
    %k18 = arith.constant 9 : i64
    %k19 = arith.constant 72 : i64
    %k20 = arith.constant 18 : i64
    %k21 = arith.constant 10 : i64
    %k22 = arith.constant 80 : i64
    %k23 = arith.constant 11 : i64
    %k24 = arith.constant 12 : i64
    %k25 = arith.constant 13 : i64
    %k26 = arith.constant 14 : i64
    %k27 = arith.constant 15 : i64
    %k28 = arith.constant 16 : i64
    %k29 = arith.constant 134 : i64
    %k30 = arith.constant 17 : i64
    %k31 = arith.constant -1 : i64
    %k32 = arith.constant 114 : i64
    %k33 = arith.constant 19 : i64
    %k34 = arith.constant 37 : i64
    %f0 = arith.constant 0 : i64
    %v1 = llvm.call @alloc_zeroed(%k0) : (i64) -> !llvm.ptr
    %v2 = llvm.call @alloc_zeroed(%k0) : (i64) -> !llvm.ptr
    %v3 = llvm.call @alloc_zeroed(%k1) : (i64) -> !llvm.ptr
    %v4 = llvm.call @alloc_zeroed(%k1) : (i64) -> !llvm.ptr
    %v5 = llvm.call @alloc_zeroed(%k2) : (i64) -> !llvm.ptr
    %v6 = llvm.call @alloc_zeroed(%k3) : (i64) -> !llvm.ptr
    %v7 = llvm.mlir.addressof @dcid : !llvm.ptr
    %v8 = llvm.mlir.addressof @scid : !llvm.ptr
    %v9 = llvm.mlir.zero : !llvm.ptr
    %v10 = func.call @quic_initial_keys(%v7, %k3, %v1, %v2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %v11 = arith.cmpi eq, %v10, %k4 : i64
    %v12 = func.call @t_expect(%f0, %v11, %k5) : (i64, i1, i64) -> i64
    %v13 = func.call @quic_write_long(%v3, %k4, %v9, %k4, %v8, %k3, %v9, %k4, %k6, %k5, %k7) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %v14 = arith.cmpi eq, %v13, %k8 : i64
    %v15 = func.call @t_expect(%v12, %v14, %k6) : (i64, i1, i64) -> i64
    %v16 = llvm.mlir.addressof @s_hdr : !llvm.ptr
    %v17 = func.call @t_memeq(%v3, %v16, %k8) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v18 = func.call @t_expect(%v15, %v17, %k9) : (i64, i1, i64) -> i64
    %v19 = llvm.getelementptr %v3[%k8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v20 = llvm.mlir.addressof @s_payload : !llvm.ptr
    %v21 = llvm.call @memcpy(%v19, %v20, %k7) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %v22 = func.call @quic_seal_packet(%v2, %v3, %k8, %k6, %k5, %k7) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %v23 = arith.cmpi eq, %v22, %k10 : i64
    %v24 = func.call @t_expect(%v18, %v23, %k11) : (i64, i1, i64) -> i64
    %v25 = llvm.mlir.addressof @s_pkt : !llvm.ptr
    %v26 = func.call @t_memeq(%v3, %v25, %k10) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v27 = func.call @t_expect(%v24, %v26, %k12) : (i64, i1, i64) -> i64
    %v28 = llvm.call @memcpy(%v4, %v3, %k10) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %v29 = func.call @quic_parse_header(%v3, %k10, %k4, %v5) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %v30 = arith.cmpi eq, %v29, %k4 : i64
    %v31 = func.call @t_expect(%v27, %v30, %k13) : (i64, i1, i64) -> i64
    %v32 = llvm.getelementptr %v5[%k14] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v33 = llvm.load %v32 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v34 = arith.cmpi eq, %v33, %k4 : i64
    %v35 = func.call @t_expect(%v31, %v34, %k15) : (i64, i1, i64) -> i64
    %v36 = llvm.getelementptr %v5[%k16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v37 = llvm.load %v36 {alignment = 1 : i64} : !llvm.ptr -> !llvm.ptr
    %v38 = llvm.getelementptr %v3[%k15] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v39 = llvm.icmp "eq" %v37, %v38 : !llvm.ptr
    %v40 = func.call @t_expect(%v35, %v39, %k3) : (i64, i1, i64) -> i64
    %v41 = llvm.getelementptr %v5[%k17] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v42 = llvm.load %v41 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v43 = arith.cmpi eq, %v42, %k3 : i64
    %v44 = func.call @t_expect(%v40, %v43, %k18) : (i64, i1, i64) -> i64
    %v45 = llvm.getelementptr %v5[%k19] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v46 = llvm.load %v45 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v47 = arith.cmpi eq, %v46, %k20 : i64
    %v48 = func.call @t_expect(%v44, %v47, %k21) : (i64, i1, i64) -> i64
    %v49 = llvm.getelementptr %v5[%k22] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v50 = llvm.load %v49 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v51 = arith.cmpi eq, %v50, %k10 : i64
    %v52 = func.call @t_expect(%v48, %v51, %k23) : (i64, i1, i64) -> i64
    %v53 = func.call @quic_hp_remove(%v2, %v3, %k10, %k20, %k4, %v6) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %v54 = arith.cmpi eq, %v53, %k8 : i64
    %v55 = func.call @t_expect(%v52, %v54, %k24) : (i64, i1, i64) -> i64
    %v56 = llvm.getelementptr %v6[%k4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v57 = llvm.load %v56 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v58 = arith.cmpi eq, %v57, %k5 : i64
    %v59 = func.call @t_expect(%v55, %v58, %k25) : (i64, i1, i64) -> i64
    %v60 = llvm.mlir.addressof @s_hdr : !llvm.ptr
    %v61 = func.call @t_memeq(%v3, %v60, %k8) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v62 = func.call @t_expect(%v59, %v61, %k26) : (i64, i1, i64) -> i64
    %v63 = func.call @open_packet(%v2, %v3, %k8, %k10, %k5) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %v64 = arith.cmpi eq, %v63, %k7 : i64
    %v65 = func.call @t_expect(%v62, %v64, %k27) : (i64, i1, i64) -> i64
    %v66 = llvm.getelementptr %v3[%k8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v67 = llvm.mlir.addressof @s_payload : !llvm.ptr
    %v68 = func.call @t_memeq(%v66, %v67, %k7) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v69 = func.call @t_expect(%v65, %v68, %k28) : (i64, i1, i64) -> i64
    %v70 = llvm.getelementptr %v4[%k29] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v71 = llvm.load %v70 {alignment = 1 : i64} : !llvm.ptr -> i8
    %v72 = arith.extui %v71 : i8 to i64
    %v73 = arith.xori %v72, %k5 : i64
    %v74 = llvm.getelementptr %v4[%k29] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v75 = arith.trunci %v73 : i64 to i8
    llvm.store %v75, %v74 {alignment = 1 : i64} : i8, !llvm.ptr
    %v76 = func.call @quic_hp_remove(%v2, %v4, %k10, %k20, %k4, %v6) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %v77 = arith.cmpi eq, %v76, %k8 : i64
    %v78 = func.call @t_expect(%v69, %v77, %k30) : (i64, i1, i64) -> i64
    %v79 = func.call @open_packet(%v2, %v4, %k8, %k10, %k5) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %v80 = arith.cmpi eq, %v79, %k31 : i64
    %v81 = func.call @t_expect(%v78, %v80, %k20) : (i64, i1, i64) -> i64
    %v82 = llvm.getelementptr %v4[%k8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v83 = llvm.mlir.addressof @s_pkt : !llvm.ptr
    %v84 = llvm.getelementptr %v83[%k8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v85 = func.call @t_memeq(%v82, %v84, %k32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v86 = func.call @t_expect(%v81, %v85, %k33) : (i64, i1, i64) -> i64
    %v87 = func.call @quic_hp_remove(%v2, %v4, %k34, %k20, %k4, %v6) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %v88 = arith.cmpi eq, %v87, %k31 : i64
    %v89 = func.call @t_expect(%v86, %v88, %k8) : (i64, i1, i64) -> i64
    func.call @quic_keys_clear(%v1) : (!llvm.ptr) -> ()
    llvm.call @free(%v1) : (!llvm.ptr) -> ()
    func.call @quic_keys_clear(%v2) : (!llvm.ptr) -> ()
    llvm.call @free(%v2) : (!llvm.ptr) -> ()
    llvm.call @free(%v3) : (!llvm.ptr) -> ()
    llvm.call @free(%v4) : (!llvm.ptr) -> ()
    llvm.call @free(%v5) : (!llvm.ptr) -> ()
    llvm.call @free(%v6) : (!llvm.ptr) -> ()
    return %v89 : i64
  }

  func.func @test_packet_chacha_short() -> i64 {
    %k0 = layout.size @quic_keys
    %k1 = arith.constant 64 : i64
    %k2 = layout.size @quic_hdr
    %k3 = arith.constant 8 : i64
    %k4 = arith.constant 32 : i64
    %k5 = arith.constant 4867 : i64
    %k6 = arith.constant 0 : i64
    %k7 = arith.constant 1 : i64
    %k8 = arith.constant 2 : i64
    %k9 = arith.constant 3 : i64
    %k10 = arith.constant 16 : i64
    %k11 = arith.constant 12 : i64
    %k12 = arith.constant 4 : i64
    %k13 = layout.offset @quic_keys::@hp
    %k14 = arith.constant 5 : i64
    %k15 = layout.offset @quic_keys::@secret
    %k16 = arith.constant 6 : i64
    %k17 = arith.constant 7 : i64
    %k18 = arith.constant 9 : i64
    %k19 = arith.constant 10 : i64
    %k20 = arith.constant 11 : i64
    %k21 = arith.constant 13 : i64
    %k22 = arith.constant 14 : i64
    %k23 = arith.constant 654360564 : i64
    %k24 = arith.constant 15 : i64
    %k25 = arith.constant 21 : i64
    %k26 = arith.constant 17 : i64
    %k27 = arith.constant 18 : i64
    %k28 = arith.constant 19 : i64
    %k29 = arith.constant 20 : i64
    %k30 = arith.constant 22 : i64
    %k31 = arith.constant 72 : i64
    %k32 = arith.constant 23 : i64
    %k33 = arith.constant 80 : i64
    %k34 = arith.constant 24 : i64
    %k35 = arith.constant 654360563 : i64
    %k36 = arith.constant 25 : i64
    %k37 = arith.constant 26 : i64
    %k38 = arith.constant 27 : i64
    %k39 = arith.constant 28 : i64
    %k40 = arith.constant 29 : i64
    %k41 = arith.constant 30 : i64
    %k42 = arith.constant -1 : i64
    %k43 = arith.constant 31 : i64
    %k44 = arith.constant 4660 : i64
    %k45 = arith.constant 69 : i64
    %k46 = arith.constant 33 : i64
    %k47 = arith.constant 34 : i64
    %k48 = arith.constant 35 : i64
    %k49 = arith.constant 52 : i64
    %k50 = arith.constant 36 : i64
    %k51 = arith.constant 37 : i64
    %k52 = arith.constant 38 : i64
    %k53 = arith.constant 39 : i64
    %k54 = arith.constant 40 : i64
    %k55 = arith.constant 41 : i64
    %f0 = arith.constant 0 : i64
    %v1 = llvm.call @alloc_zeroed(%k0) : (i64) -> !llvm.ptr
    %v2 = llvm.call @alloc_zeroed(%k0) : (i64) -> !llvm.ptr
    %v3 = llvm.call @alloc_zeroed(%k1) : (i64) -> !llvm.ptr
    %v4 = llvm.call @alloc_zeroed(%k2) : (i64) -> !llvm.ptr
    %v5 = llvm.call @alloc_zeroed(%k3) : (i64) -> !llvm.ptr
    %v6 = llvm.call @alloc_zeroed(%k4) : (i64) -> !llvm.ptr
    %v7 = llvm.mlir.addressof @cc_secret : !llvm.ptr
    %v8 = func.call @quic_keys_init(%v1, %k5, %v7) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v9 = arith.cmpi eq, %v8, %k6 : i64
    %v10 = func.call @t_expect(%f0, %v9, %k7) : (i64, i1, i64) -> i64
    %v11 = llvm.getelementptr %v1[%k6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v12 = llvm.load %v11 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v13 = arith.cmpi eq, %v12, %k5 : i64
    %v14 = func.call @t_expect(%v10, %v13, %k8) : (i64, i1, i64) -> i64
    %v15_c = layout.load %v1, @quic_keys::@aead : !llvm.ptr -> !llvm.ptr
    %v15 = layout.addr %v15_c, @aead_ctx::@state : !llvm.ptr
    %v16 = llvm.mlir.addressof @cc_key : !llvm.ptr
    %v17 = func.call @t_memeq(%v15, %v16, %k4) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v18 = func.call @t_expect(%v14, %v17, %k9) : (i64, i1, i64) -> i64
    %v19 = llvm.getelementptr %v1[%k10] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v20 = llvm.mlir.addressof @cc_iv : !llvm.ptr
    %v21 = func.call @t_memeq(%v19, %v20, %k11) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v22 = func.call @t_expect(%v18, %v21, %k12) : (i64, i1, i64) -> i64
    %v23 = llvm.getelementptr %v1[%k13] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v24 = llvm.mlir.addressof @cc_hp : !llvm.ptr
    %v25 = func.call @t_memeq(%v23, %v24, %k4) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v26 = func.call @t_expect(%v22, %v25, %k14) : (i64, i1, i64) -> i64
    %v27 = llvm.getelementptr %v1[%k15] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v28 = llvm.mlir.addressof @cc_secret : !llvm.ptr
    %v29 = func.call @t_memeq(%v27, %v28, %k4) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v30 = func.call @t_expect(%v26, %v29, %k16) : (i64, i1, i64) -> i64
    %v31 = func.call @quic_keys_next(%v2, %v1) : (!llvm.ptr, !llvm.ptr) -> i64
    %v32 = arith.cmpi eq, %v31, %k6 : i64
    %v33 = func.call @t_expect(%v30, %v32, %k17) : (i64, i1, i64) -> i64
    %v34 = llvm.getelementptr %v2[%k6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v35 = llvm.load %v34 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v36 = arith.cmpi eq, %v35, %k5 : i64
    %v37 = func.call @t_expect(%v33, %v36, %k3) : (i64, i1, i64) -> i64
    %v38 = llvm.getelementptr %v2[%k15] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v39 = llvm.mlir.addressof @cc_ku : !llvm.ptr
    %v40 = func.call @t_memeq(%v38, %v39, %k4) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v41 = func.call @t_expect(%v37, %v40, %k18) : (i64, i1, i64) -> i64
    %v42 = llvm.getelementptr %v2[%k13] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v43 = llvm.mlir.addressof @cc_hp : !llvm.ptr
    %v44 = func.call @t_memeq(%v42, %v43, %k4) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v45 = func.call @t_expect(%v41, %v44, %k19) : (i64, i1, i64) -> i64
    %v46 = llvm.mlir.addressof @l_key : !llvm.ptr
    %v47 = llvm.mlir.addressof @l_iv : !llvm.ptr
    %v48 = llvm.mlir.addressof @cc_ku : !llvm.ptr
    %v49 = func.call @tls13_expand_label(%k4, %v6, %k4, %v48, %v46, %k3, %v46, %k6) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %v50 = arith.cmpi eq, %v49, %k6 : i64
    %v51 = func.call @t_expect(%v45, %v50, %k20) : (i64, i1, i64) -> i64
    %v52_c = layout.load %v2, @quic_keys::@aead : !llvm.ptr -> !llvm.ptr
    %v52 = layout.addr %v52_c, @aead_ctx::@state : !llvm.ptr
    %v53 = func.call @t_memeq(%v52, %v6, %k4) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v54 = func.call @t_expect(%v51, %v53, %k11) : (i64, i1, i64) -> i64
    %v55 = func.call @tls13_expand_label(%k4, %v6, %k11, %v48, %v47, %k17, %v47, %k6) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %v56 = arith.cmpi eq, %v55, %k6 : i64
    %v57 = func.call @t_expect(%v54, %v56, %k21) : (i64, i1, i64) -> i64
    %v58 = llvm.getelementptr %v2[%k10] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v59 = func.call @t_memeq(%v58, %v6, %k11) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v60 = func.call @t_expect(%v57, %v59, %k22) : (i64, i1, i64) -> i64
    %v61 = llvm.mlir.zero : !llvm.ptr
    %v62 = func.call @quic_write_short(%v3, %v61, %k6, %k6, %k9, %k23) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %v63 = arith.cmpi eq, %v62, %k12 : i64
    %v64 = func.call @t_expect(%v60, %v63, %k24) : (i64, i1, i64) -> i64
    %v65 = llvm.mlir.addressof @cc_hdr : !llvm.ptr
    %v66 = func.call @t_memeq(%v3, %v65, %k12) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v67 = func.call @t_expect(%v64, %v66, %k10) : (i64, i1, i64) -> i64
    %v68 = llvm.getelementptr %v3[%k12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v69 = arith.constant 1 : i8
    llvm.store %v69, %v68 {alignment = 1 : i64} : i8, !llvm.ptr
    %v70 = func.call @quic_seal_packet(%v1, %v3, %k12, %k9, %k23, %k7) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %v71 = arith.cmpi eq, %v70, %k25 : i64
    %v72 = func.call @t_expect(%v67, %v71, %k26) : (i64, i1, i64) -> i64
    %v73 = llvm.mlir.addressof @cc_pkt : !llvm.ptr
    %v74 = func.call @t_memeq(%v3, %v73, %k25) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v75 = func.call @t_expect(%v72, %v74, %k27) : (i64, i1, i64) -> i64
    %v76 = func.call @quic_parse_header(%v3, %k25, %k6, %v4) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %v77 = arith.cmpi eq, %v76, %k6 : i64
    %v78 = func.call @t_expect(%v75, %v77, %k28) : (i64, i1, i64) -> i64
    %v79 = llvm.getelementptr %v4[%k6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v80 = llvm.load %v79 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v81 = arith.cmpi eq, %v80, %k6 : i64
    %v82 = func.call @t_expect(%v78, %v81, %k29) : (i64, i1, i64) -> i64
    %v83 = llvm.getelementptr %v4[%k3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v84 = llvm.load %v83 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v85 = arith.cmpi eq, %v84, %k12 : i64
    %v86 = func.call @t_expect(%v82, %v85, %k25) : (i64, i1, i64) -> i64
    %v87 = llvm.getelementptr %v4[%k4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v88 = llvm.load %v87 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v89 = arith.cmpi eq, %v88, %k6 : i64
    %v90 = func.call @t_expect(%v86, %v89, %k30) : (i64, i1, i64) -> i64
    %v91 = llvm.getelementptr %v4[%k31] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v92 = llvm.load %v91 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v93 = arith.cmpi eq, %v92, %k7 : i64
    %v94 = func.call @t_expect(%v90, %v93, %k32) : (i64, i1, i64) -> i64
    %v95 = llvm.getelementptr %v4[%k33] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v96 = llvm.load %v95 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v97 = arith.cmpi eq, %v96, %k25 : i64
    %v98 = func.call @t_expect(%v94, %v97, %k34) : (i64, i1, i64) -> i64
    %v99 = func.call @quic_hp_remove(%v1, %v3, %k25, %k7, %k35, %v5) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %v100 = arith.cmpi eq, %v99, %k12 : i64
    %v101 = func.call @t_expect(%v98, %v100, %k36) : (i64, i1, i64) -> i64
    %v102 = llvm.getelementptr %v5[%k6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v103 = llvm.load %v102 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v104 = arith.cmpi eq, %v103, %k23 : i64
    %v105 = func.call @t_expect(%v101, %v104, %k37) : (i64, i1, i64) -> i64
    %v106 = llvm.mlir.addressof @cc_hdr : !llvm.ptr
    %v107 = func.call @t_memeq(%v3, %v106, %k12) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v108 = func.call @t_expect(%v105, %v107, %k38) : (i64, i1, i64) -> i64
    %v109 = func.call @open_packet(%v1, %v3, %k12, %k25, %k23) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %v110 = arith.cmpi eq, %v109, %k7 : i64
    %v111 = func.call @t_expect(%v108, %v110, %k39) : (i64, i1, i64) -> i64
    %v112 = llvm.getelementptr %v3[%k12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v113 = llvm.load %v112 {alignment = 1 : i64} : !llvm.ptr -> i8
    %v114 = arith.extui %v113 : i8 to i64
    %v115 = arith.cmpi eq, %v114, %k7 : i64
    %v116 = func.call @t_expect(%v111, %v115, %k40) : (i64, i1, i64) -> i64
    %v117 = llvm.mlir.addressof @cc_pkt : !llvm.ptr
    %v118 = llvm.call @memcpy(%v3, %v117, %k25) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %v119 = func.call @quic_hp_remove(%v2, %v3, %k25, %k7, %k35, %v5) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %v120 = arith.cmpi eq, %v119, %k12 : i64
    %v121 = func.call @t_expect(%v116, %v120, %k41) : (i64, i1, i64) -> i64
    %v122 = llvm.mlir.addressof @cc_hdr : !llvm.ptr
    %v123 = llvm.call @memcpy(%v3, %v122, %k12) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %v124 = func.call @open_packet(%v2, %v3, %k12, %k25, %k23) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %v125 = arith.cmpi eq, %v124, %k42 : i64
    %v126 = func.call @t_expect(%v121, %v125, %k43) : (i64, i1, i64) -> i64
    %v127 = llvm.mlir.addressof @scid : !llvm.ptr
    %v128 = func.call @quic_write_short(%v3, %v127, %k3, %k7, %k8, %k44) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    %v129 = arith.cmpi eq, %v128, %k20 : i64
    %v130 = func.call @t_expect(%v126, %v129, %k4) : (i64, i1, i64) -> i64
    %v131 = llvm.getelementptr %v3[%k6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v132 = llvm.load %v131 {alignment = 1 : i64} : !llvm.ptr -> i8
    %v133 = arith.extui %v132 : i8 to i64
    %v134 = arith.cmpi eq, %v133, %k45 : i64
    %v135 = func.call @t_expect(%v130, %v134, %k46) : (i64, i1, i64) -> i64
    %v136 = llvm.getelementptr %v3[%k7] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v137 = func.call @t_memeq(%v136, %v127, %k3) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v138 = func.call @t_expect(%v135, %v137, %k47) : (i64, i1, i64) -> i64
    %v139 = llvm.getelementptr %v3[%k18] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v140 = llvm.load %v139 {alignment = 1 : i64} : !llvm.ptr -> i8
    %v141 = arith.extui %v140 : i8 to i64
    %v142 = arith.cmpi eq, %v141, %k27 : i64
    %v143 = func.call @t_expect(%v138, %v142, %k48) : (i64, i1, i64) -> i64
    %v144 = llvm.getelementptr %v3[%k19] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v145 = llvm.load %v144 {alignment = 1 : i64} : !llvm.ptr -> i8
    %v146 = arith.extui %v145 : i8 to i64
    %v147 = arith.cmpi eq, %v146, %k49 : i64
    %v148 = func.call @t_expect(%v143, %v147, %k50) : (i64, i1, i64) -> i64
    %v149 = func.call @quic_parse_header(%v3, %k41, %k3, %v4) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %v150 = arith.cmpi eq, %v149, %k6 : i64
    %v151 = func.call @t_expect(%v148, %v150, %k51) : (i64, i1, i64) -> i64
    %v152 = llvm.getelementptr %v4[%k34] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v153 = llvm.load %v152 {alignment = 1 : i64} : !llvm.ptr -> !llvm.ptr
    %v154 = llvm.getelementptr %v3[%k7] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v155 = llvm.icmp "eq" %v153, %v154 : !llvm.ptr
    %v156 = func.call @t_expect(%v151, %v155, %k52) : (i64, i1, i64) -> i64
    %v157 = llvm.getelementptr %v4[%k4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v158 = llvm.load %v157 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v159 = arith.cmpi eq, %v158, %k3 : i64
    %v160 = func.call @t_expect(%v156, %v159, %k53) : (i64, i1, i64) -> i64
    %v161 = llvm.getelementptr %v4[%k31] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v162 = llvm.load %v161 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v163 = arith.cmpi eq, %v162, %k18 : i64
    %v164 = func.call @t_expect(%v160, %v163, %k54) : (i64, i1, i64) -> i64
    %v165 = llvm.getelementptr %v4[%k33] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v166 = llvm.load %v165 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v167 = arith.cmpi eq, %v166, %k41 : i64
    %v168 = func.call @t_expect(%v164, %v167, %k55) : (i64, i1, i64) -> i64
    func.call @quic_keys_clear(%v1) : (!llvm.ptr) -> ()
    llvm.call @free(%v1) : (!llvm.ptr) -> ()
    func.call @quic_keys_clear(%v2) : (!llvm.ptr) -> ()
    llvm.call @free(%v2) : (!llvm.ptr) -> ()
    llvm.call @free(%v3) : (!llvm.ptr) -> ()
    llvm.call @free(%v4) : (!llvm.ptr) -> ()
    llvm.call @free(%v5) : (!llvm.ptr) -> ()
    llvm.call @free(%v6) : (!llvm.ptr) -> ()
    return %v168 : i64
  }

  func.func @test_packet_parse_errors() -> i64 {
    %k0 = layout.size @quic_hdr
    %k1 = arith.constant 64 : i64
    %k2 = arith.constant 0 : i64
    %k3 = arith.constant -1 : i64
    %k4 = arith.constant 1 : i64
    %k5 = arith.constant 2 : i64
    %k6 = arith.constant 5 : i64
    %k7 = arith.constant 3 : i64
    %k8 = arith.constant 6 : i64
    %k9 = arith.constant 4 : i64
    %k10 = arith.constant 13 : i64
    %k11 = arith.constant 14 : i64
    %k12 = arith.constant 22 : i64
    %k13 = arith.constant 7 : i64
    %k14 = arith.constant 52 : i64
    %k15 = arith.constant 8 : i64
    %k16 = arith.constant 39 : i64
    %k17 = arith.constant 9 : i64
    %k18 = arith.constant 24 : i64
    %k19 = arith.constant 10 : i64
    %k20 = arith.constant -2 : i64
    %k21 = arith.constant 11 : i64
    %k22 = arith.constant 16 : i64
    %k23 = arith.constant 4278190109 : i64
    %k24 = arith.constant 12 : i64
    %k25 = arith.constant 32 : i64
    %k26 = arith.constant 15 : i64
    %k27 = arith.constant 72 : i64
    %k28 = arith.constant 17 : i64
    %k29 = arith.constant 80 : i64
    %k30 = arith.constant 38 : i64
    %k31 = arith.constant 18 : i64
    %k32 = arith.constant 37 : i64
    %k33 = arith.constant 19 : i64
    %k34 = arith.constant 36 : i64
    %k35 = arith.constant 20 : i64
    %k36 = arith.constant 21 : i64
    %k37 = arith.constant 48 : i64
    %k38 = arith.constant 23 : i64
    %k39 = arith.constant 25 : i64
    %k40 = arith.constant 26 : i64
    %k41 = arith.constant 27 : i64
    %k42 = arith.constant 192 : i64
    %k43 = arith.constant 28 : i64
    %k44 = arith.constant 29 : i64
    %k45 = arith.constant 30 : i64
    %k46 = arith.constant 31 : i64
    %k47 = arith.constant 33 : i64
    %k48 = arith.constant 34 : i64
    %k49 = arith.constant 35 : i64
    %k50 = arith.constant 40 : i64
    %k51 = arith.constant 16364 : i64
    %f0 = arith.constant 0 : i64
    %v1 = llvm.call @alloc_zeroed(%k0) : (i64) -> !llvm.ptr
    %v2 = llvm.call @alloc_zeroed(%k1) : (i64) -> !llvm.ptr
    %v3 = llvm.mlir.addressof @c_hdr : !llvm.ptr
    %v4 = func.call @quic_parse_header(%v3, %k2, %k2, %v1) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %v5 = arith.cmpi eq, %v4, %k3 : i64
    %v6 = func.call @t_expect(%f0, %v5, %k4) : (i64, i1, i64) -> i64
    %v7 = func.call @quic_parse_header(%v3, %k4, %k2, %v1) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %v8 = arith.cmpi eq, %v7, %k3 : i64
    %v9 = func.call @t_expect(%v6, %v8, %k5) : (i64, i1, i64) -> i64
    %v10 = func.call @quic_parse_header(%v3, %k6, %k2, %v1) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %v11 = arith.cmpi eq, %v10, %k3 : i64
    %v12 = func.call @t_expect(%v9, %v11, %k7) : (i64, i1, i64) -> i64
    %v13 = func.call @quic_parse_header(%v3, %k8, %k2, %v1) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %v14 = arith.cmpi eq, %v13, %k3 : i64
    %v15 = func.call @t_expect(%v12, %v14, %k9) : (i64, i1, i64) -> i64
    %v16 = func.call @quic_parse_header(%v3, %k10, %k2, %v1) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %v17 = arith.cmpi eq, %v16, %k3 : i64
    %v18 = func.call @t_expect(%v15, %v17, %k6) : (i64, i1, i64) -> i64
    %v19 = func.call @quic_parse_header(%v3, %k11, %k2, %v1) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %v20 = arith.cmpi eq, %v19, %k3 : i64
    %v21 = func.call @t_expect(%v18, %v20, %k8) : (i64, i1, i64) -> i64
    %v22 = func.call @quic_parse_header(%v3, %k12, %k2, %v1) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %v23 = arith.cmpi eq, %v22, %k3 : i64
    %v24 = func.call @t_expect(%v21, %v23, %k13) : (i64, i1, i64) -> i64
    %v25 = llvm.mlir.addressof @bad_dcid : !llvm.ptr
    %v26 = func.call @quic_parse_header(%v25, %k14, %k2, %v1) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %v27 = arith.cmpi eq, %v26, %k3 : i64
    %v28 = func.call @t_expect(%v24, %v27, %k15) : (i64, i1, i64) -> i64
    %v29 = llvm.mlir.addressof @bad_fixed : !llvm.ptr
    %v30 = func.call @quic_parse_header(%v29, %k16, %k2, %v1) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %v31 = arith.cmpi eq, %v30, %k3 : i64
    %v32 = func.call @t_expect(%v28, %v31, %k17) : (i64, i1, i64) -> i64
    %v33 = llvm.mlir.addressof @bad_token : !llvm.ptr
    %v34 = func.call @quic_parse_header(%v33, %k18, %k2, %v1) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %v35 = arith.cmpi eq, %v34, %k3 : i64
    %v36 = func.call @t_expect(%v32, %v35, %k19) : (i64, i1, i64) -> i64
    %v37 = llvm.mlir.addressof @bad_ver : !llvm.ptr
    %v38 = func.call @quic_parse_header(%v37, %k12, %k2, %v1) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %v39 = arith.cmpi eq, %v38, %k20 : i64
    %v40 = func.call @t_expect(%v36, %v39, %k21) : (i64, i1, i64) -> i64
    %v41 = llvm.getelementptr %v1[%k22] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v42 = llvm.load %v41 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v43 = arith.cmpi eq, %v42, %k23 : i64
    %v44 = func.call @t_expect(%v40, %v43, %k24) : (i64, i1, i64) -> i64
    %v45 = llvm.getelementptr %v1[%k25] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v46 = llvm.load %v45 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v47 = arith.cmpi eq, %v46, %k15 : i64
    %v48 = func.call @t_expect(%v44, %v47, %k10) : (i64, i1, i64) -> i64
    %v49 = llvm.getelementptr %v1[%k18] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v50 = llvm.load %v49 {alignment = 1 : i64} : !llvm.ptr -> !llvm.ptr
    %v51 = llvm.mlir.addressof @dcid : !llvm.ptr
    %v52 = func.call @t_memeq(%v50, %v51, %k15) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v53 = func.call @t_expect(%v48, %v52, %k11) : (i64, i1, i64) -> i64
    %v54 = llvm.mlir.addressof @ok_hs : !llvm.ptr
    %v55 = func.call @quic_parse_header(%v54, %k16, %k2, %v1) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %v56 = arith.cmpi eq, %v55, %k2 : i64
    %v57 = func.call @t_expect(%v53, %v56, %k26) : (i64, i1, i64) -> i64
    %v58 = llvm.getelementptr %v1[%k15] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v59 = llvm.load %v58 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v60 = arith.cmpi eq, %v59, %k5 : i64
    %v61 = func.call @t_expect(%v57, %v60, %k22) : (i64, i1, i64) -> i64
    %v62 = llvm.getelementptr %v1[%k27] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v63 = llvm.load %v62 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v64 = arith.cmpi eq, %v63, %k28 : i64
    %v65 = func.call @t_expect(%v61, %v64, %k28) : (i64, i1, i64) -> i64
    %v66 = llvm.getelementptr %v1[%k29] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v67 = llvm.load %v66 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v68 = arith.cmpi eq, %v67, %k30 : i64
    %v69 = func.call @t_expect(%v65, %v68, %k31) : (i64, i1, i64) -> i64
    %v70 = func.call @quic_parse_header(%v54, %k32, %k2, %v1) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %v71 = arith.cmpi eq, %v70, %k3 : i64
    %v72 = func.call @t_expect(%v69, %v71, %k33) : (i64, i1, i64) -> i64
    %v73 = llvm.mlir.addressof @retry : !llvm.ptr
    %v74 = func.call @quic_parse_header(%v73, %k34, %k2, %v1) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %v75 = arith.cmpi eq, %v74, %k2 : i64
    %v76 = func.call @t_expect(%v72, %v75, %k35) : (i64, i1, i64) -> i64
    %v77 = llvm.getelementptr %v1[%k15] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v78 = llvm.load %v77 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v79 = arith.cmpi eq, %v78, %k7 : i64
    %v80 = func.call @t_expect(%v76, %v79, %k36) : (i64, i1, i64) -> i64
    %v81 = llvm.getelementptr %v1[%k37] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v82 = llvm.load %v81 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v83 = arith.cmpi eq, %v82, %k15 : i64
    %v84 = func.call @t_expect(%v80, %v83, %k12) : (i64, i1, i64) -> i64
    %v85 = llvm.getelementptr %v1[%k27] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v86 = llvm.load %v85 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v87 = arith.cmpi eq, %v86, %k26 : i64
    %v88 = func.call @t_expect(%v84, %v87, %k38) : (i64, i1, i64) -> i64
    %v89 = llvm.getelementptr %v1[%k29] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v90 = llvm.load %v89 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v91 = arith.cmpi eq, %v90, %k34 : i64
    %v92 = func.call @t_expect(%v88, %v91, %k18) : (i64, i1, i64) -> i64
    %v93 = llvm.mlir.addressof @cc_pkt : !llvm.ptr
    %v94 = func.call @quic_parse_header(%v93, %k15, %k15, %v1) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %v95 = arith.cmpi eq, %v94, %k3 : i64
    %v96 = func.call @t_expect(%v92, %v95, %k39) : (i64, i1, i64) -> i64
    %v97 = llvm.getelementptr %v2[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v98 = arith.constant 1 : i8
    llvm.store %v98, %v97 {alignment = 1 : i64} : i8, !llvm.ptr
    %v99 = func.call @quic_parse_header(%v2, %k36, %k2, %v1) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %v100 = arith.cmpi eq, %v99, %k3 : i64
    %v101 = func.call @t_expect(%v96, %v100, %k40) : (i64, i1, i64) -> i64
    %v102 = llvm.mlir.addressof @dcid : !llvm.ptr
    %v103 = llvm.mlir.addressof @scid : !llvm.ptr
    %v104 = func.call @quic_write_vn(%v2, %v102, %k15, %v103, %k15) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %v105 = arith.cmpi eq, %v104, %k41 : i64
    %v106 = func.call @t_expect(%v101, %v105, %k41) : (i64, i1, i64) -> i64
    %v107 = llvm.getelementptr %v2[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v108 = llvm.load %v107 {alignment = 1 : i64} : !llvm.ptr -> i8
    %v109 = arith.extui %v108 : i8 to i64
    %v110 = arith.cmpi eq, %v109, %k42 : i64
    %v111 = func.call @t_expect(%v106, %v110, %k43) : (i64, i1, i64) -> i64
    %v112 = llvm.getelementptr %v2[%k38] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v113 = llvm.mlir.addressof @vn_ver : !llvm.ptr
    %v114 = func.call @t_memeq(%v112, %v113, %k9) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v115 = func.call @t_expect(%v111, %v114, %k44) : (i64, i1, i64) -> i64
    %v116 = func.call @quic_parse_header(%v2, %k41, %k2, %v1) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %v117 = arith.cmpi eq, %v116, %k20 : i64
    %v118 = func.call @t_expect(%v115, %v117, %k45) : (i64, i1, i64) -> i64
    %v119 = llvm.getelementptr %v1[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v120 = llvm.load %v119 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v121 = arith.cmpi eq, %v120, %k4 : i64
    %v122 = func.call @t_expect(%v118, %v121, %k46) : (i64, i1, i64) -> i64
    %v123 = llvm.getelementptr %v1[%k22] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v124 = llvm.load %v123 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v125 = arith.cmpi eq, %v124, %k2 : i64
    %v126 = func.call @t_expect(%v122, %v125, %k25) : (i64, i1, i64) -> i64
    %v127 = llvm.getelementptr %v1[%k18] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v128 = llvm.load %v127 {alignment = 1 : i64} : !llvm.ptr -> !llvm.ptr
    %v129 = llvm.getelementptr %v2[%k8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v130 = llvm.icmp "eq" %v128, %v129 : !llvm.ptr
    %v131 = func.call @t_expect(%v126, %v130, %k47) : (i64, i1, i64) -> i64
    %v132 = llvm.getelementptr %v1[%k25] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v133 = llvm.load %v132 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v134 = arith.cmpi eq, %v133, %k15 : i64
    %v135 = func.call @t_expect(%v131, %v134, %k48) : (i64, i1, i64) -> i64
    %v136 = llvm.getelementptr %v1[%k18] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v137 = llvm.load %v136 {alignment = 1 : i64} : !llvm.ptr -> !llvm.ptr
    %v138 = func.call @t_memeq(%v137, %v102, %k15) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v139 = func.call @t_expect(%v135, %v138, %k49) : (i64, i1, i64) -> i64
    %v140 = llvm.getelementptr %v1[%k37] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v141 = llvm.load %v140 {alignment = 1 : i64} : !llvm.ptr -> i64
    %v142 = arith.cmpi eq, %v141, %k15 : i64
    %v143 = func.call @t_expect(%v139, %v142, %k34) : (i64, i1, i64) -> i64
    %v144 = llvm.getelementptr %v1[%k50] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v145 = llvm.load %v144 {alignment = 1 : i64} : !llvm.ptr -> !llvm.ptr
    %v146 = func.call @t_memeq(%v145, %v103, %k15) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v147 = func.call @t_expect(%v143, %v146, %k32) : (i64, i1, i64) -> i64
    %v148 = llvm.mlir.zero : !llvm.ptr
    %v149 = func.call @quic_write_long(%v2, %k5, %v102, %k15, %v103, %k15, %v148, %k2, %k9, %k2, %k51) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
    %v150 = arith.cmpi eq, %v149, %k3 : i64
    %v151 = func.call @t_expect(%v147, %v150, %k30) : (i64, i1, i64) -> i64
    llvm.call @free(%v1) : (!llvm.ptr) -> ()
    llvm.call @free(%v2) : (!llvm.ptr) -> ()
    return %v151 : i64
  }

  func.func @test_packet_retry_rfc9001() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c19 = arith.constant 19 : i64
    %c20 = arith.constant 20 : i64
    %c22 = arith.constant 22 : i64
    %c30 = arith.constant 30 : i64
    %c35 = arith.constant 35 : i64
    %c36 = arith.constant 36 : i64
    %c96 = layout.size @quic_hdr
    %c128 = arith.constant 128 : i64
    %c240 = arith.constant 240 : i64
    %c255 = arith.constant 255 : i64
    %m1 = arith.constant -1 : i64
    %m22 = arith.constant -22 : i64
    %c2_code = arith.constant 2 : i64
    %c3_code = arith.constant 3 : i64
    %c4_code = arith.constant 4 : i64
    %c5_code = arith.constant 5 : i64
    %c6_code = arith.constant 6 : i64
    %c7_code = arith.constant 7 : i64
    %c8_code = arith.constant 8 : i64
    %c9_code = arith.constant 9 : i64
    %c10_code = arith.constant 10 : i64
    %c11_code = arith.constant 11 : i64
    %c12_code = arith.constant 12 : i64
    %c13_code = arith.constant 13 : i64
    %c14_code = arith.constant 14 : i64
    %c15_code = arith.constant 15 : i64
    %c16_code = arith.constant 16 : i64
    %c17_code = arith.constant 17 : i64
    %c18_code = arith.constant 18 : i64
    %c19_code = arith.constant 19 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %rfc = llvm.mlir.addressof @retry : !llvm.ptr
    %odcid = llvm.mlir.addressof @dcid : !llvm.ptr
    %scid = llvm.mlir.addressof @scid : !llvm.ptr
    %tok = llvm.mlir.addressof @retry_token : !llvm.ptr
    %h = llvm.call @alloc_zeroed(%c96) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc_zeroed(%c128) : (i64) -> !llvm.ptr
    %t = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
    // Tag over the A.4 packet without its tag.
    %r1 = func.call @quic_retry_tag(%odcid, %c8, %rfc, %c20, %t) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %o1 = arith.cmpi eq, %r1, %c0 : i64
    %e1 = func.call @t_expect(%c0, %o1, %c1) : (i64, i1, i64) -> i64
    %rtag = llvm.getelementptr %rfc[20] : (!llvm.ptr) -> !llvm.ptr, i8
    %o2 = func.call @t_memeq(%t, %rtag, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e2 = func.call @t_expect(%e1, %o2, %c2_code) : (i64, i1, i64) -> i64
    // Build: DCID empty (client SCID), SCID f067a5502a4262b5, "token".
    %w = func.call @quic_write_retry(%b, %c128, %null, %c0, %scid, %c8, %tok, %c5, %odcid, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %o3 = arith.cmpi eq, %w, %c36 : i64
    %e3 = func.call @t_expect(%e2, %o3, %c3_code) : (i64, i1, i64) -> i64
    %f0 = llvm.load %b {alignment = 1 : i64} : !llvm.ptr -> i8
    %f = arith.extui %f0 : i8 to i64
    %fh = arith.andi %f, %c240 : i64
    %o4 = arith.cmpi eq, %fh, %c240 : i64
    %e4 = func.call @t_expect(%e3, %o4, %c4_code) : (i64, i1, i64) -> i64
    %b1 = llvm.getelementptr %b[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %rf1 = llvm.getelementptr %rfc[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %o5 = func.call @t_memeq(%b1, %rf1, %c19) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e5 = func.call @t_expect(%e4, %o5, %c5_code) : (i64, i1, i64) -> i64
    %v6 = func.call @quic_retry_verify(%b, %c36, %odcid, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %e6 = func.call @t_expect(%e5, %v6, %c6_code) : (i64, i1, i64) -> i64
    // With the RFC's first byte 0xff the packet is A.4 byte for byte.
    %ff = arith.trunci %c255 : i64 to i8
    llvm.store %ff, %b {alignment = 1 : i64} : i8, !llvm.ptr
    %b20 = llvm.getelementptr %b[20] : (!llvm.ptr) -> !llvm.ptr, i8
    %r7 = func.call @quic_retry_tag(%odcid, %c8, %b, %c20, %b20) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %o7a = arith.cmpi eq, %r7, %c0 : i64
    %o7b = func.call @t_memeq(%b, %rfc, %c36) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %o7 = arith.andi %o7a, %o7b : i1
    %e7 = func.call @t_expect(%e6, %o7, %c7_code) : (i64, i1, i64) -> i64
    // Verify: A.4 accepted; one flipped bit, another ODCID, short: rejected.
    %v8 = func.call @quic_retry_verify(%rfc, %c36, %odcid, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %e8 = func.call @t_expect(%e7, %v8, %c8_code) : (i64, i1, i64) -> i64
    %b9 = llvm.getelementptr %b[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %x9 = llvm.load %b9 {alignment = 1 : i64} : !llvm.ptr -> i8
    %one8 = arith.constant 1 : i8
    %y9 = arith.xori %x9, %one8 : i8
    llvm.store %y9, %b9 {alignment = 1 : i64} : i8, !llvm.ptr
    %v9 = func.call @quic_retry_verify(%b, %c36, %odcid, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %o9 = arith.cmpi eq, %v9, %false : i1
    %e9 = func.call @t_expect(%e8, %o9, %c9_code) : (i64, i1, i64) -> i64
    %v10 = func.call @quic_retry_verify(%rfc, %c36, %scid, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %o10 = arith.cmpi eq, %v10, %false : i1
    %e10 = func.call @t_expect(%e9, %o10, %c10_code) : (i64, i1, i64) -> i64
    %v11 = func.call @quic_retry_verify(%rfc, %c22, %odcid, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %o11 = arith.cmpi eq, %v11, %false : i1
    %e11 = func.call @t_expect(%e10, %o11, %c11_code) : (i64, i1, i64) -> i64
    // Parse: Retry Token = "token", packet = whole datagram.
    %p12 = func.call @quic_parse_header(%rfc, %c36, %c8, %h) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %o12 = arith.cmpi eq, %p12, %c0 : i64
    %e12 = func.call @t_expect(%e11, %o12, %c12_code) : (i64, i1, i64) -> i64
    %htp = layout.addr %h, @quic_hdr::@token : !llvm.ptr
    %tp = llvm.load %htp {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %rf15 = llvm.getelementptr %rfc[15] : (!llvm.ptr) -> !llvm.ptr, i8
    %o13 = llvm.icmp "eq" %tp, %rf15 : !llvm.ptr
    %e13 = func.call @t_expect(%e12, %o13, %c13_code) : (i64, i1, i64) -> i64
    %htl = layout.addr %h, @quic_hdr::@token_len : !llvm.ptr
    %tl = llvm.load %htl {alignment = 8 : i64} : !llvm.ptr -> i64
    %o14a = arith.cmpi eq, %tl, %c5 : i64
    %o14b = func.call @t_memeq(%tp, %tok, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %o14 = arith.andi %o14a, %o14b : i1
    %e14 = func.call @t_expect(%e13, %o14, %c14_code) : (i64, i1, i64) -> i64
    %hpl = layout.addr %h, @quic_hdr::@pkt_len : !llvm.ptr
    %pl = llvm.load %hpl {alignment = 8 : i64} : !llvm.ptr -> i64
    %hpn = layout.addr %h, @quic_hdr::@pn_off : !llvm.ptr
    %pn = llvm.load %hpn {alignment = 8 : i64} : !llvm.ptr -> i64
    %o15a = arith.cmpi eq, %pl, %c36 : i64
    %o15b = arith.cmpi eq, %pn, %c15 : i64
    %o15 = arith.andi %o15a, %o15b : i1
    %e15 = func.call @t_expect(%e14, %o15, %c15_code) : (i64, i1, i64) -> i64
    // 15 bytes after the SCID: no room for the 16-byte tag.
    %p16 = func.call @quic_parse_header(%rfc, %c30, %c8, %h) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %o16 = arith.cmpi eq, %p16, %m1 : i64
    %e16 = func.call @t_expect(%e15, %o16, %c16_code) : (i64, i1, i64) -> i64
    // Write errors: empty token, buffer one byte short, 21-byte SCID.
    %w17 = func.call @quic_write_retry(%b, %c128, %null, %c0, %scid, %c8, %tok, %c0, %odcid, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %w18 = func.call @quic_write_retry(%b, %c35, %null, %c0, %scid, %c8, %tok, %c5, %odcid, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %c21 = arith.constant 21 : i64
    %w19 = func.call @quic_write_retry(%b, %c128, %null, %c0, %b, %c21, %tok, %c5, %odcid, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %o17 = arith.cmpi eq, %w17, %m22 : i64
    %o18 = arith.cmpi eq, %w18, %m22 : i64
    %o19 = arith.cmpi eq, %w19, %m22 : i64
    %e17 = func.call @t_expect(%e16, %o17, %c17_code) : (i64, i1, i64) -> i64
    %e18 = func.call @t_expect(%e17, %o18, %c18_code) : (i64, i1, i64) -> i64
    %e19 = func.call @t_expect(%e18, %o19, %c19_code) : (i64, i1, i64) -> i64
    llvm.call @free(%h) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    llvm.call @free(%t) : (!llvm.ptr) -> ()
    return %e19 : i64
  }
}
