// AES-GCM-SIV (crypto/gcmsiv.mlir) tests.
//
// test_gcmsiv_vectors: known answers from RFC 8452 Appendix C.2
// (AEAD_AES_256_GCM_SIV) and C.3 (counter wrap), each sealed (into a
// separate buffer and in place) and compared with ciphertext || tag,
// opened (separately and in place) back to the plaintext, and opened again
// with one tag bit flipped and with one AAD bit flipped (or one AAD byte
// appended when the AAD is empty), both of which must be rejected with the
// output zeroised.  A 1000-byte message with 300-byte AAD exercises the
// 8-block aggregated POLYVAL path against pyca/cryptography 50.0.2
// AESGCMSIV, and bad key and message lengths are rejected.  Failure code:
// 16 * vector + check (checks listed on siv_kat), or 200+ for the rest.
//
// test_gcmsiv_parallel: random keys, nonces, AAD and plaintexts of
// 300001, 131072, 393232 and 4194309 bytes sealed with the default
// parallel chunks and as one chunk (the serial computation) give the same
// ciphertext and tag; gcmsiv_open (parallel) recovers the plaintext and
// rejects a flipped byte in the last chunk; prints the time to seal 4 MiB
// both ways (fastest of 3).  Failure code 10 * length index + check.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @gcmsiv_init(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @gcmsiv_seal(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @gcmsiv_open(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @gcmsiv_seal_chunked(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @rng_bytes(!llvm.ptr, i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @m_siv("gcmsiv: seal 4 MiB, one chunk \00")
  llvm.mlir.global internal constant @m_siv2(" ns, chunked \00")
  llvm.mlir.global internal constant @m_siv3(" ns\00")
  llvm.mlir.global internal constant @siv_lens(dense<[300001, 131072, 393232, 4194309]> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  // RFC 8452 C.2 #1: empty plaintext, empty AAD.
  llvm.mlir.global internal constant @v1_k("\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v1_n("\03\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v1_a("\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v1_p("\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v1_r("\07\F5\F4\16\9B\BF\55\A8\40\0C\D4\7E\A6\FD\40\0F") {addr_space = 0 : i32}
  // RFC 8452 C.2 #2: 8-byte plaintext.
  llvm.mlir.global internal constant @v2_k("\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v2_n("\03\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v2_a("\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v2_p("\01\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v2_r("\C2\EF\32\8E\5C\71\C8\3B\84\31\22\13\0F\73\64\B7\61\E0\B9\74\27\E3\DF\28") {addr_space = 0 : i32}
  // RFC 8452 C.2 #5: 32-byte plaintext.
  llvm.mlir.global internal constant @v3_k("\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v3_n("\03\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v3_a("\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v3_p("\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\02\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v3_r("\4A\6A\9D\B4\C8\C6\54\92\01\B9\ED\B5\30\06\CB\A8\21\EC\9C\F8\50\94\8A\7C\86\C6\8A\C7\53\9D\02\7F\E8\19\E6\3A\BC\D0\20\B0\06\A9\76\39\76\32\EB\5D") {addr_space = 0 : i32}
  // RFC 8452 C.2 #16: 18-byte plaintext, 20-byte AAD.
  llvm.mlir.global internal constant @v4_k("\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v4_n("\03\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v4_a("\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\02\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v4_p("\03\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\04\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v4_r("\46\24\01\72\4B\5C\E6\58\8D\5A\54\AA\E5\37\55\13\A0\75\CF\CD\F5\04\21\12\AA\29\68\5C\91\2F\C2\05\65\43") {addr_space = 0 : i32}
  // RFC 8452 C.2 #18: 3-byte plaintext, 5-byte AAD, random key.
  llvm.mlir.global internal constant @v5_k("\BA\E8\E3\7F\C8\34\41\B1\60\34\56\6B\7A\80\6C\46\BB\91\C3\C5\AE\DB\64\A6\C5\90\BC\84\D1\A5\E2\69") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v5_n("\E4\B4\78\01\AF\C0\57\7E\34\69\9B\9E") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v5_a("\4F\BD\C6\6F\14") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v5_p("\67\1F\DD") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v5_r("\0E\AC\CB\93\DA\9B\B8\13\33\AE\E0\C7\85\B2\40\D3\19\71\9D") {addr_space = 0 : i32}
  // RFC 8452 C.3 #1: counter wraps after the first block.
  llvm.mlir.global internal constant @v6_k("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v6_n("\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v6_a("\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v6_p("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\4D\B9\23\DC\79\3E\E6\49\7C\76\DC\C0\3A\98\E1\08") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v6_r("\F3\F8\0F\2C\F0\CB\2D\D9\C5\98\4F\CD\A9\08\45\6C\C5\37\70\3B\5B\A7\03\24\A6\79\3A\7B\F2\18\D3\EA\FF\FF\FF\FF\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  // RFC 8452 C.3 #2: counter starts at 0xFFFFFFFF.
  llvm.mlir.global internal constant @v7_k("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v7_n("\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v7_a("\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v7_p("\EB\36\40\27\7C\7F\FD\13\03\C7\A5\42\D0\2D\3E\4C\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @v7_r("\18\CE\4F\0B\8C\B4\D0\CA\C6\5F\EA\8F\79\25\7B\20\88\8E\53\E7\22\99\E5\6D\FF\FF\FF\FF\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  // 1000-byte message, 300-byte AAD (8-block aggregated POLYVAL path and
  // a 63-block CTR run): key 00..1f, nonce 00..0b, pt[i] = 7i mod 256,
  // aad[i] = 13i mod 256; ciphertext || tag from pyca/cryptography 50.0.2
  // AESGCMSIV.
  llvm.mlir.global internal constant @big_r("\3F\5B\7A\42\16\AB\A8\8D\43\47\01\47\5A\6D\B7\57\D8\50\2B\B1\F4\F0\10\26\76\84\48\B3\83\1F\32\51\1B\78\4A\95\B0\D6\A2\18\95\83\14\BC\B5\62\0C\6B\A8\34\D1\94\EC\58\BC\CD\EF\D5\5A\53\D0\0E\96\08\A2\0D\CF\FC\07\A9\CD\8E\BF\DC\63\DC\59\D3\90\04\21\20\4B\AC\6F\72\E0\22\2C\DC\EB\B3\5C\B2\1C\90\03\2E\F3\89\5B\2E\7B\83\85\9B\B2\DF\A1\04\60\E1\ED\11\C6\7F\E4\F7\61\BC\CA\49\01\68\B7\B3\A1\53\C1\21\D7\D6\61\9F\EF\88\77\7D\06\75\29\EC\3C\19\77\25\DD\4D\A8\63\BA\C5\71\6E\2A\6F\98\F6\0D\ED\72\BE\AA\2E\7B\9F\37\2E\23\8D\BC\85\83\F1\BE\E7\07\93\52\A5\B6\A7\63\54\7F\CA\47\D0\14\20\CF\FA\80\A2\25\8C\F6\FA\86\3F\C3\3F\0A\3E\38\65\9E\B5\77\45\BB\92\44\92\A1\94\07\11\03\48\9A\1F\AA\84\79\E9\66\80\0C\1F\BB\65\71\BD\A2\F8\65\60\17\E4\F3\5C\A9\57\D2\E5\64\D8\B4\C0\99\CE\09\D4\A1\17\60\BF\AB\DF\3F\03\3F\9D\16\D5\95\32\AB\8F\0B\EA\A8\23\12\5D\E5\6A\D9\75\D4\58\BA\DD\5E\6E\95\47\E9\8F\BF\80\D2\43\83\47\B3\EB\BF\0E\7D\9C\8E\98\00\B6\5F\1B\08\33\48\0C\9B\31\1E\E2\02\3D\F7\48\43\44\09\B6\A3\C9\DE\EB\7C\46\EA\A6\C4\A6\A6\3A\E0\E9\64\70\88\57\2D\C7\FA\6E\81\AE\05\89\1E\36\C7\BB\5B\B0\D3\F9\F4\A3\73\49\DE\5D\1B\CB\A9\F8\5C\06\E6\8F\D7\96\10\1B\3A\28\8A\6C\8F\CF\34\DC\60\EC\C2\F4\5C\4D\27\35\A0\AE\CE\DF\51\1E\D3\76\9E\69\CF\A7\54\AD\CD\16\53\F4\4E\A5\C8\BB\4B\38\F4\80\0F\53\30\93\79\54\BB\D0\27\31\CC\68\CF\6C\B9\2D\A5\86\D6\12\9C\1A\03\A3\36\27\9F\53\65\C2\40\69\9F\DA\46\A8\11\80\F2\93\D3\23\90\D6\7E\91\0B\74\BE\84\A5\97\21\F3\6B\F9\F1\8F\5B\84\AE\63\F1\61\23\AB\FE\F9\B1\3F\94\2B\17\21\BF\C7\D4\8A\64\88\4F\7B\F0\0B\1F\0C\D4\AD\EE\A2\91\FF\52\34\03\AD\68\41\06\91\73\5F\30\71\2D\10\1E\6E\E3\93\2E\7B\02\81\F7\6A\F4\C6\98\C3\39\99\55\BF\D6\0A\9E\CD\B8\70\47\00\EC\67\3F\97\E5\54\43\5E\53\02\4A\9C\5F\3D\58\A3\9E\12\B7\31\24\32\08\5D\1C\EA\13\4B\FE\69\DB\F8\8B\2D\68\5F\8F\F9\19\06\4F\0C\8C\80\18\6B\75\DD\30\8B\6D\F8\E4\17\55\04\48\CD\64\CA\EE\15\67\A8\46\89\05\4F\C2\15\11\77\E8\77\4A\D5\00\8C\A5\4D\7D\B1\1E\5F\38\18\9B\7C\AD\F9\F3\6A\0B\12\0F\B3\0E\46\40\03\82\3B\72\20\19\38\4C\C4\A0\CE\53\BF\D7\08\99\9F\16\87\35\28\CD\BC\67\2E\A5\BF\72\57\0D\DB\9E\D4\6F\89\FF\EC\AC\6B\3C\C6\B7\F3\96\80\B1\5F\73\37\34\A3\31\41\FB\56\9A\CB\5F\9D\10\52\91\81\12\FC\05\58\CB\0E\EC\9A\C7\99\0F\AF\DD\E4\D8\C6\DA\6D\07\75\20\42\BE\62\17\89\93\F7\E5\96\25\15\6B\D5\24\99\DB\94\37\5D\FB\1B\A2\AF\93\52\12\A8\5D\0C\B0\D3\3A\73\E3\F5\3C\A1\EA\E0\59\34\11\64\FE\2A\E3\8E\9A\97\9C\D0\33\74\1D\B5\87\67\1B\77\F2\F4\63\19\A4\E5\07\58\ED\4D\90\8C\F3\95\1A\4B\3D\E9\B0\C7\0C\FA\D9\C4\DA\A4\C5\D6\B1\56\2E\12\DB\0E\84\1E\90\46\C2\D1\19\07\74\89\47\0D\26\90\D5\6B\C4\59\0C\53\05\25\DF\78\C7\0A\3A\FF\D7\8F\58\68\A1\6D\D9\49\E6\52\4C\26\E2\98\40\0A\E6\77\19\E2\78\83\D0\24\2B\AD\06\8E\8C\E7\EA\AA\AA\57\93\F5\8E\81\E2\47\7A\40\09\42\62\4D\72\18\0C\F9\0D\1E\5B\64\76\46\96\A1\6F\68\7E\A3\3F\F1\45\A7\BD\F6\F4\0A\FC\4B\D7\9A\28\6D\3A\A8\0E\21\FC\6B\D7\F8\5F\25\60\2C\06\53\61\2D\74\80\08\F5\F3\85\DA\E2\B6\1E\6F\E9\53\9F\63\67\71\EB\C3\0C\7D\F5\2F\79\F2\CF\F8\E1\3F\C6\1E\38\94\20\22\43\39\45\26\D8\1B\48\8C\CB\17\E5\D2\FB\DE\36\BF\8D\80\AA\E3\D8\5B\A7\7D\D2\29\5A\18\AC\DE\06\3A\E8\F3\DF") {addr_space = 0 : i32}

  // One RFC vector; 0 on success, else the first failing check:
  // 1 init, 2 seal status, 3 ciphertext || tag, 4 open status, 5 opened
  // plaintext, 6 flipped tag accepted, 7 rejected open left output
  // non-zero, 8 flipped AAD accepted, 9 rejected AAD open left output
  // non-zero, 10 in-place seal, 11 in-place open.
  func.func private @siv_kat(%key: !llvm.ptr, %klen: i64, %nonce: !llvm.ptr, %aad: !llvm.ptr, %alen: i64, %pt: !llvm.ptr, %plen: i64, %exp: !llvm.ptr) -> i64 {
    %one = arith.constant 1 : i32
    %ctx = llvm.alloca %one x !llvm.array<248 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %sealed = llvm.alloca %one x !llvm.array<64 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %opened = llvm.alloca %one x !llvm.array<64 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %ib = llvm.alloca %one x !llvm.array<64 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %zero = llvm.alloca %one x !llvm.array<64 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %abuf = llvm.alloca %one x !llvm.array<64 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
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
    %c64 = arith.constant 64 : i64
    %m1 = arith.constant -1 : i64
    %z8 = arith.constant 0 : i8
    %fill = arith.constant -91 : i8
    %bit = arith.constant 1 : i8
    "llvm.intr.memset"(%zero, %z8, %c64) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %total = arith.addi %plen, %c16 : i64
    %ir = func.call @gcmsiv_init(%ctx, %key, %klen) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %ir, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %sr = func.call @gcmsiv_seal(%ctx, %nonce, %aad, %alen, %pt, %plen, %sealed) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %a2 = func.call @t_expect_eq(%a1, %sr, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %sm = func.call @t_memeq(%sealed, %exp, %total) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a3 = func.call @t_expect(%a2, %sm, %c3) : (i64, i1, i64) -> i64
    %or = func.call @gcmsiv_open(%ctx, %nonce, %aad, %alen, %exp, %total, %opened) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %a4 = func.call @t_expect_eq(%a3, %or, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %om = func.call @t_memeq(%opened, %pt, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a5 = func.call @t_expect(%a4, %om, %c5) : (i64, i1, i64) -> i64
    // Flip the lowest bit of the last tag byte.
    "llvm.intr.memset"(%opened, %fill, %c64) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %last = arith.subi %total, %c1 : i64
    %lp = llvm.getelementptr %sealed[%last] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lb = llvm.load %lp : !llvm.ptr -> i8
    %fl = arith.xori %lb, %bit : i8
    llvm.store %fl, %lp : i8, !llvm.ptr
    %tr = func.call @gcmsiv_open(%ctx, %nonce, %aad, %alen, %sealed, %total, %opened) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.store %lb, %lp : i8, !llvm.ptr
    %a6 = func.call @t_expect_eq(%a5, %tr, %m1, %c6) : (i64, i64, i64, i64) -> i64
    %tz = func.call @t_memeq(%opened, %zero, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a7 = func.call @t_expect(%a6, %tz, %c7) : (i64, i1, i64) -> i64
    // Flip the lowest bit of the first AAD byte, or append a zero byte to
    // an empty AAD.
    "llvm.intr.memset"(%opened, %fill, %c64) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    "llvm.intr.memset"(%abuf, %z8, %c64) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    "llvm.intr.memcpy"(%abuf, %aad, %alen) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %noaad = arith.cmpi eq, %alen, %c0 : i64
    %alen2 = arith.select %noaad, %c1, %alen : i64
    %ab0 = llvm.load %abuf : !llvm.ptr -> i8
    %ab1 = arith.xori %ab0, %bit : i8
    %ab = arith.select %noaad, %ab0, %ab1 : i8
    llvm.store %ab, %abuf : i8, !llvm.ptr
    %ar = func.call @gcmsiv_open(%ctx, %nonce, %abuf, %alen2, %sealed, %total, %opened) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %a8 = func.call @t_expect_eq(%a7, %ar, %m1, %c8) : (i64, i64, i64, i64) -> i64
    %az = func.call @t_memeq(%opened, %zero, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a9 = func.call @t_expect(%a8, %az, %c9) : (i64, i1, i64) -> i64
    // In place: seal ib -> ib, then open ib -> ib.
    "llvm.intr.memcpy"(%ib, %pt, %plen) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %ps = func.call @gcmsiv_seal(%ctx, %nonce, %aad, %alen, %ib, %plen, %ib) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %pm = func.call @t_memeq(%ib, %exp, %total) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %psok = arith.cmpi eq, %ps, %c0 : i64
    %pok = arith.andi %psok, %pm : i1
    %a10 = func.call @t_expect(%a9, %pok, %c10) : (i64, i1, i64) -> i64
    %po = func.call @gcmsiv_open(%ctx, %nonce, %aad, %alen, %ib, %total, %ib) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %pp = func.call @t_memeq(%ib, %pt, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %pook = arith.cmpi eq, %po, %c0 : i64
    %ook = arith.andi %pook, %pp : i1
    %a11 = func.call @t_expect(%a10, %ook, %c11) : (i64, i1, i64) -> i64
    return %a11 : i64
  }

  // 1000-byte / 300-byte-AAD vector; 0 or the first failing check:
  // 1 seal status or ciphertext || tag, 2 open, 3 flipped AAD accepted.
  func.func private @siv_big() -> i64 {
    %one = arith.constant 1 : i32
    %ctx = llvm.alloca %one x !llvm.array<248 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %key = llvm.alloca %one x !llvm.array<32 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %nonce = llvm.alloca %one x !llvm.array<12 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %pt = llvm.alloca %one x !llvm.array<1000 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %aad = llvm.alloca %one x !llvm.array<300 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %sealed = llvm.alloca %one x !llvm.array<1016 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %opened = llvm.alloca %one x !llvm.array<1000 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c32 = arith.constant 32 : i64
    %c300 = arith.constant 300 : i64
    %c1000 = arith.constant 1000 : i64
    %c1016 = arith.constant 1016 : i64
    %m1 = arith.constant -1 : i64
    scf.for %i = %c0 to %c32 step %c1 : i64 {
      %b = arith.trunci %i : i64 to i8
      %p = llvm.getelementptr %key[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    scf.for %i = %c0 to %c12 step %c1 : i64 {
      %b = arith.trunci %i : i64 to i8
      %p = llvm.getelementptr %nonce[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    scf.for %i = %c0 to %c1000 step %c1 : i64 {
      %v = arith.muli %i, %c7 : i64
      %b = arith.trunci %v : i64 to i8
      %p = llvm.getelementptr %pt[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    scf.for %i = %c0 to %c300 step %c1 : i64 {
      %v = arith.muli %i, %c13 : i64
      %b = arith.trunci %v : i64 to i8
      %p = llvm.getelementptr %aad[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    %ir = func.call @gcmsiv_init(%ctx, %key, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %sr = func.call @gcmsiv_seal(%ctx, %nonce, %aad, %c300, %pt, %c1000, %sealed) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %exp = llvm.mlir.addressof @big_r : !llvm.ptr
    %sm = func.call @t_memeq(%sealed, %exp, %c1016) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %rs = arith.ori %ir, %sr : i64
    %rsok = arith.cmpi eq, %rs, %c0 : i64
    %sok = arith.andi %rsok, %sm : i1
    %a1 = func.call @t_expect(%c0, %sok, %c1) : (i64, i1, i64) -> i64
    %or = func.call @gcmsiv_open(%ctx, %nonce, %aad, %c300, %sealed, %c1016, %opened) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %om = func.call @t_memeq(%opened, %pt, %c1000) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %orok = arith.cmpi eq, %or, %c0 : i64
    %ook = arith.andi %orok, %om : i1
    %a2 = func.call @t_expect(%a1, %ook, %c2) : (i64, i1, i64) -> i64
    // Flip a bit in the last AAD byte (inside the 8-block-aggregated part
    // of the AAD stream's tail).
    %lp = llvm.getelementptr %aad[299] : (!llvm.ptr) -> !llvm.ptr, i8
    %lb = llvm.load %lp : !llvm.ptr -> i8
    %bit = arith.constant 128 : i8
    %fl = arith.xori %lb, %bit : i8
    llvm.store %fl, %lp : i8, !llvm.ptr
    %fr = func.call @gcmsiv_open(%ctx, %nonce, %aad, %c300, %sealed, %c1016, %opened) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %a3 = func.call @t_expect_eq(%a2, %fr, %m1, %c3) : (i64, i64, i64, i64) -> i64
    return %a3 : i64
  }

  func.func @test_gcmsiv_vectors() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %kl = arith.constant 32 : i64
    %acc0 = arith.constant 0 : i64
    %k1 = llvm.mlir.addressof @v1_k : !llvm.ptr
    %n1 = llvm.mlir.addressof @v1_n : !llvm.ptr
    %a1 = llvm.mlir.addressof @v1_a : !llvm.ptr
    %p1 = llvm.mlir.addressof @v1_p : !llvm.ptr
    %r1 = llvm.mlir.addressof @v1_r : !llvm.ptr
    %al1 = arith.constant 0 : i64
    %pl1 = arith.constant 0 : i64
    %e1 = func.call @siv_kat(%k1, %kl, %n1, %a1, %al1, %p1, %pl1, %r1) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %base1 = arith.constant 16 : i64
    %code1 = arith.addi %base1, %e1 : i64
    %ok1 = arith.cmpi eq, %e1, %c0 : i64
    %acc1 = func.call @t_expect(%acc0, %ok1, %code1) : (i64, i1, i64) -> i64
    %k2 = llvm.mlir.addressof @v2_k : !llvm.ptr
    %n2 = llvm.mlir.addressof @v2_n : !llvm.ptr
    %a2 = llvm.mlir.addressof @v2_a : !llvm.ptr
    %p2 = llvm.mlir.addressof @v2_p : !llvm.ptr
    %r2 = llvm.mlir.addressof @v2_r : !llvm.ptr
    %al2 = arith.constant 0 : i64
    %pl2 = arith.constant 8 : i64
    %e2 = func.call @siv_kat(%k2, %kl, %n2, %a2, %al2, %p2, %pl2, %r2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %base2 = arith.constant 32 : i64
    %code2 = arith.addi %base2, %e2 : i64
    %ok2 = arith.cmpi eq, %e2, %c0 : i64
    %acc2 = func.call @t_expect(%acc1, %ok2, %code2) : (i64, i1, i64) -> i64
    %k3 = llvm.mlir.addressof @v3_k : !llvm.ptr
    %n3 = llvm.mlir.addressof @v3_n : !llvm.ptr
    %a3 = llvm.mlir.addressof @v3_a : !llvm.ptr
    %p3 = llvm.mlir.addressof @v3_p : !llvm.ptr
    %r3 = llvm.mlir.addressof @v3_r : !llvm.ptr
    %al3 = arith.constant 0 : i64
    %pl3 = arith.constant 32 : i64
    %e3 = func.call @siv_kat(%k3, %kl, %n3, %a3, %al3, %p3, %pl3, %r3) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %base3 = arith.constant 48 : i64
    %code3 = arith.addi %base3, %e3 : i64
    %ok3 = arith.cmpi eq, %e3, %c0 : i64
    %acc3 = func.call @t_expect(%acc2, %ok3, %code3) : (i64, i1, i64) -> i64
    %k4 = llvm.mlir.addressof @v4_k : !llvm.ptr
    %n4 = llvm.mlir.addressof @v4_n : !llvm.ptr
    %a4 = llvm.mlir.addressof @v4_a : !llvm.ptr
    %p4 = llvm.mlir.addressof @v4_p : !llvm.ptr
    %r4 = llvm.mlir.addressof @v4_r : !llvm.ptr
    %al4 = arith.constant 20 : i64
    %pl4 = arith.constant 18 : i64
    %e4 = func.call @siv_kat(%k4, %kl, %n4, %a4, %al4, %p4, %pl4, %r4) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %base4 = arith.constant 64 : i64
    %code4 = arith.addi %base4, %e4 : i64
    %ok4 = arith.cmpi eq, %e4, %c0 : i64
    %acc4 = func.call @t_expect(%acc3, %ok4, %code4) : (i64, i1, i64) -> i64
    %k5 = llvm.mlir.addressof @v5_k : !llvm.ptr
    %n5 = llvm.mlir.addressof @v5_n : !llvm.ptr
    %a5 = llvm.mlir.addressof @v5_a : !llvm.ptr
    %p5 = llvm.mlir.addressof @v5_p : !llvm.ptr
    %r5 = llvm.mlir.addressof @v5_r : !llvm.ptr
    %al5 = arith.constant 5 : i64
    %pl5 = arith.constant 3 : i64
    %e5 = func.call @siv_kat(%k5, %kl, %n5, %a5, %al5, %p5, %pl5, %r5) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %base5 = arith.constant 80 : i64
    %code5 = arith.addi %base5, %e5 : i64
    %ok5 = arith.cmpi eq, %e5, %c0 : i64
    %acc5 = func.call @t_expect(%acc4, %ok5, %code5) : (i64, i1, i64) -> i64
    %k6 = llvm.mlir.addressof @v6_k : !llvm.ptr
    %n6 = llvm.mlir.addressof @v6_n : !llvm.ptr
    %a6 = llvm.mlir.addressof @v6_a : !llvm.ptr
    %p6 = llvm.mlir.addressof @v6_p : !llvm.ptr
    %r6 = llvm.mlir.addressof @v6_r : !llvm.ptr
    %al6 = arith.constant 0 : i64
    %pl6 = arith.constant 32 : i64
    %e6 = func.call @siv_kat(%k6, %kl, %n6, %a6, %al6, %p6, %pl6, %r6) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %base6 = arith.constant 96 : i64
    %code6 = arith.addi %base6, %e6 : i64
    %ok6 = arith.cmpi eq, %e6, %c0 : i64
    %acc6 = func.call @t_expect(%acc5, %ok6, %code6) : (i64, i1, i64) -> i64
    %k7 = llvm.mlir.addressof @v7_k : !llvm.ptr
    %n7 = llvm.mlir.addressof @v7_n : !llvm.ptr
    %a7 = llvm.mlir.addressof @v7_a : !llvm.ptr
    %p7 = llvm.mlir.addressof @v7_p : !llvm.ptr
    %r7 = llvm.mlir.addressof @v7_r : !llvm.ptr
    %al7 = arith.constant 0 : i64
    %pl7 = arith.constant 24 : i64
    %e7 = func.call @siv_kat(%k7, %kl, %n7, %a7, %al7, %p7, %pl7, %r7) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %base7 = arith.constant 112 : i64
    %code7 = arith.addi %base7, %e7 : i64
    %ok7 = arith.cmpi eq, %e7, %c0 : i64
    %acc7 = func.call @t_expect(%acc6, %ok7, %code7) : (i64, i1, i64) -> i64
    %eb = func.call @siv_big() : () -> i64
    %cb = arith.constant 200 : i64
    %codeb = arith.addi %cb, %eb : i64
    %okb = arith.cmpi eq, %eb, %c0 : i64
    %accb = func.call @t_expect(%acc7, %okb, %codeb) : (i64, i1, i64) -> i64
    // Key length 24 is AES-192, which RFC 8452 does not define.
    %one = arith.constant 1 : i32
    %ctx = llvm.alloca %one x !llvm.array<248 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %c24 = arith.constant 24 : i64
    %m1 = arith.constant -1 : i64
    %bk = func.call @gcmsiv_init(%ctx, %k1, %c24) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %code210 = arith.constant 210 : i64
    %accc = func.call @t_expect_eq(%accb, %bk, %m1, %code210) : (i64, i64, i64, i64) -> i64
    // Plaintext and AAD above 2^36 bytes and a too-short open input are
    // refused before any memory is touched.
    %ki = func.call @gcmsiv_init(%ctx, %k1, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %code211 = arith.constant 211 : i64
    %accd = func.call @t_expect_eq(%accc, %ki, %c0, %code211) : (i64, i64, i64, i64) -> i64
    %huge = arith.constant 68719476737 : i64
    %hs = func.call @gcmsiv_seal(%ctx, %n1, %n1, %c0, %n1, %huge, %n1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %code212 = arith.constant 212 : i64
    %acce = func.call @t_expect_eq(%accd, %hs, %m1, %code212) : (i64, i64, i64, i64) -> i64
    %ha = func.call @gcmsiv_seal(%ctx, %n1, %n1, %huge, %n1, %c0, %n1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %code213 = arith.constant 213 : i64
    %accf = func.call @t_expect_eq(%acce, %ha, %m1, %code213) : (i64, i64, i64, i64) -> i64
    %c15 = arith.constant 15 : i64
    %so = func.call @gcmsiv_open(%ctx, %n1, %n1, %c0, %n1, %c15, %n1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %code214 = arith.constant 214 : i64
    %accg = func.call @t_expect_eq(%accf, %so, %m1, %code214) : (i64, i64, i64, i64) -> i64
    return %accg : i64
  }

  // 1..2 wrong derived key (c = 1, c = 80000), 3..4 -EINVAL cases.
  func.func @test_gcmsiv_parallel() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c248 = arith.constant 248 : i64
    %m1 = arith.constant -1 : i64
    %one = arith.constant 1099511627776 : i64
    %big = arith.constant 9223372036854775807 : i64
    %cap = arith.constant 4194400 : i64
    %pt = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %ca = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %cb = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %ks = llvm.call @alloc(%c248) : (i64) -> !llvm.ptr
    %sm = llvm.call @alloc(%c248) : (i64) -> !llvm.ptr
    %key = llvm.getelementptr %sm[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %nonce = llvm.getelementptr %sm[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %aad = llvm.getelementptr %sm[48] : (!llvm.ptr) -> !llvm.ptr, i8
    %lens = llvm.mlir.addressof @siv_lens : !llvm.ptr
    %err = scf.for %li = %c0 to %c4 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %lp = llvm.getelementptr %lens[%li] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %len = llvm.load %lp : !llvm.ptr -> i64
      %code = arith.muli %li, %c10 : i64
      llvm.call @rng_bytes(%sm, %c248) : (!llvm.ptr, i64) -> ()
      llvm.call @rng_bytes(%pt, %len) : (!llvm.ptr, i64) -> ()
      %ik = func.call @gcmsiv_init(%ks, %key, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %ra = func.call @gcmsiv_seal(%ks, %nonce, %aad, %c64, %pt, %len, %ca) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %rb = func.call @gcmsiv_seal_chunked(%ks, %nonce, %aad, %c64, %pt, %len, %cb, %one) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %rab = arith.ori %ra, %rb : i64
      %rab2 = arith.ori %rab, %ik : i64
      %k1 = arith.addi %code, %c1 : i64
      %e1 = func.call @t_expect_eq(%e, %rab2, %c0, %k1) : (i64, i64, i64, i64) -> i64
      %tl = arith.addi %len, %c16 : i64
      %same = func.call @t_memeq(%ca, %cb, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %k2 = arith.addi %code, %c2 : i64
      %e2 = func.call @t_expect(%e1, %same, %k2) : (i64, i1, i64) -> i64
      // Parallel open of the one-chunk ciphertext (in place over cb).
      %ro = func.call @gcmsiv_open(%ks, %nonce, %aad, %c64, %cb, %tl, %cb) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %k3 = arith.addi %code, %c3 : i64
      %e3 = func.call @t_expect_eq(%e2, %ro, %c0, %k3) : (i64, i64, i64, i64) -> i64
      %back = func.call @t_memeq(%cb, %pt, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %k4 = arith.addi %code, %c4 : i64
      %e4 = func.call @t_expect(%e3, %back, %k4) : (i64, i1, i64) -> i64
      // A flipped ciphertext byte near the end is rejected.
      %lm = arith.subi %len, %c3 : i64
      %fp = llvm.getelementptr %ca[%lm] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %fb = llvm.load %fp : !llvm.ptr -> i8
      %x1 = arith.constant 1 : i8
      %fb2 = arith.xori %fb, %x1 : i8
      llvm.store %fb2, %fp : i8, !llvm.ptr
      %rr = func.call @gcmsiv_open(%ks, %nonce, %aad, %c64, %ca, %tl, %cb) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %c5 = arith.constant 5 : i64
      %k5 = arith.addi %code, %c5 : i64
      %e5 = func.call @t_expect_eq(%e4, %rr, %m1, %k5) : (i64, i64, i64, i64) -> i64
      scf.yield %e5 : i64
    }
    // Cost: 4 MiB + 5 bytes, fastest of 3.
    %c3l = llvm.getelementptr %lens[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %blen = llvm.load %c3l : !llvm.ptr -> i64
    %t:2 = scf.for %rep = %c0 to %c3 step %c1 iter_args(%ts = %big, %tp = %big) -> (i64, i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %r1 = func.call @gcmsiv_seal_chunked(%ks, %nonce, %aad, %c64, %pt, %blen, %cb, %one) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %r2 = func.call @gcmsiv_seal(%ks, %nonce, %aad, %c64, %pt, %blen, %ca) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %t2 = llvm.call @monotonic_ns() : () -> i64
      %d1 = arith.subi %t1, %t0 : i64
      %d2 = arith.subi %t2, %t1 : i64
      %a = arith.minsi %ts, %d1 : i64
      %b = arith.minsi %tp, %d2 : i64
      scf.yield %a, %b : i64, i64
    }
    %ma = llvm.mlir.addressof @m_siv : !llvm.ptr
    %mb = llvm.mlir.addressof @m_siv2 : !llvm.ptr
    %mc = llvm.mlir.addressof @m_siv3 : !llvm.ptr
    llvm.call @puts(%ma) : (!llvm.ptr) -> ()
    llvm.call @putu64(%t#0) : (i64) -> ()
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    llvm.call @putu64(%t#1) : (i64) -> ()
    llvm.call @puts(%mc) : (!llvm.ptr) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    llvm.call @free(%pt) : (!llvm.ptr) -> ()
    llvm.call @free(%ca) : (!llvm.ptr) -> ()
    llvm.call @free(%cb) : (!llvm.ptr) -> ()
    llvm.call @free(%ks) : (!llvm.ptr) -> ()
    llvm.call @free(%sm) : (!llvm.ptr) -> ()
    return %err : i64
  }
}
