// virtio-crypto HASH, MAC and AKCIPHER services (virtio/crypto.mlir, virtio
// 1.2 §5.9.7.2.1, §5.9.7.5, §5.9.7.6, §5.9.7.8).  Case vcrypto-aead
// (tools/vhost/crypto_backend.py) offers all three: test_vcrypto_hash
// checks the FIPS 180-4 (and NIST CSRC example) "abc" digests of SHA-1,
// SHA-224, SHA-256, SHA-384 and SHA-512, the empty-message SHA-256, a
// truncated result and 1000 random bytes against crypto/sha256.mlir;
// test_vcrypto_mac RFC 4231 test cases 1 and 2 (HMAC-SHA-256, -512), RFC
// 2202 test case 1 (HMAC-SHA-1) and random data against crypto/hmac.mlir;
// test_vcrypto_akcipher an RSA-2048 PKCS#1 v1.5 / SHA-256 signature made by
// the device (equal to the deterministic signature computed offline, and
// accepted by crypto/rsa.mlir) verified again by the device, a corrupted
// signature refused (-EKEYREJECTED), and P-256 ECDSA both ways between the
// device and crypto/ecdsa.mlir.  Case vcrypto (QEMU's builtin back-end)
// advertises HASH (SHA-1) and MAC with no algorithm, and its front end
// refuses those sessions; it has no AKCIPHER without an RSA library in
// QEMU: the tests check those refusals ("vcrypto: hash refused by device",
// "vcrypto: no mac algorithms", "vcrypto: no akcipher service").
module {
  llvm.func @vcrypto_services() -> i64
  llvm.func @vcrypto_hash_algos() -> i64
  llvm.func @vcrypto_mac_algos() -> i64
  llvm.func @vcrypto_akcipher_algos() -> i64
  llvm.func @vcrypto_hash_session(i64, i64, !llvm.ptr) -> i64
  llvm.func @vcrypto_mac_session(i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @vcrypto_akcipher_session(i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @vcrypto_session_destroy(i64, i64) -> i64
  llvm.func @vcrypto_hash(i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @vcrypto_mac(i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @vcrypto_akcipher(i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @rng_bytes(!llvm.ptr, i64)
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  func.func private @sha256_digest(!llvm.ptr, !llvm.ptr, i64)
  func.func private @hmac_sha256(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @rsa_pkcs1_verify(!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @ecdsa_p256_keygen(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @ecdsa_p256_sign(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @ecdsa_sig_der(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @ecdsa_verify_der(i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.mlir.global internal constant @abc("abc")
  llvm.mlir.global internal constant @hi_there("Hi There")
  llvm.mlir.global internal constant @jefe("Jefe")
  llvm.mlir.global internal constant @jefe_msg("what do ya want for nothing?")
  llvm.mlir.global internal constant @key0b("\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B\0B")
  llvm.mlir.global internal constant @d_sha1("\A9\99\3E\36\47\06\81\6A\BA\3E\25\71\78\50\C2\6C\9C\D0\D8\9D")
  llvm.mlir.global internal constant @d_sha224("\23\09\7D\22\34\05\D8\22\86\42\A4\77\BD\A2\55\B3\2A\AD\BC\E4\BD\A0\B3\F7\E3\6C\9D\A7")
  llvm.mlir.global internal constant @d_sha256("\BA\78\16\BF\8F\01\CF\EA\41\41\40\DE\5D\AE\22\23\B0\03\61\A3\96\17\7A\9C\B4\10\FF\61\F2\00\15\AD")
  llvm.mlir.global internal constant @d_sha384("\CB\00\75\3F\45\A3\5E\8B\B5\A0\3D\69\9A\C6\50\07\27\2C\32\AB\0E\DE\D1\63\1A\8B\60\5A\43\FF\5B\ED\80\86\07\2B\A1\E7\CC\23\58\BA\EC\A1\34\C8\25\A7")
  llvm.mlir.global internal constant @d_sha512("\DD\AF\35\A1\93\61\7A\BA\CC\41\73\49\AE\20\41\31\12\E6\FA\4E\89\A9\7E\A2\0A\9E\EE\E6\4B\55\D3\9A\21\92\99\2A\27\4F\C1\A8\36\BA\3C\23\A3\FE\EB\BD\45\4D\44\23\64\3C\E8\0E\2A\9A\C9\4F\A5\4C\A4\9F")
  llvm.mlir.global internal constant @d_empty("\E3\B0\C4\42\98\FC\1C\14\9A\FB\F4\C8\99\6F\B9\24\27\AE\41\E4\64\9B\93\4C\A4\95\99\1B\78\52\B8\55")
  llvm.mlir.global internal constant @m_4231_1_256("\B0\34\4C\61\D8\DB\38\53\5C\A8\AF\CE\AF\0B\F1\2B\88\1D\C2\00\C9\83\3D\A7\26\E9\37\6C\2E\32\CF\F7")
  llvm.mlir.global internal constant @m_4231_1_512("\87\AA\7C\DE\A5\EF\61\9D\4F\F0\B4\24\1A\1D\6C\B0\23\79\F4\E2\CE\4E\C2\78\7A\D0\B3\05\45\E1\7C\DE\DA\A8\33\B7\D6\B8\A7\02\03\8B\27\4E\AE\A3\F4\E4\BE\9D\91\4E\EB\61\F1\70\2E\69\6C\20\3A\12\68\54")
  llvm.mlir.global internal constant @m_4231_2_256("\5B\DC\C1\46\BF\60\75\4E\6A\04\24\26\08\95\75\C7\5A\00\3F\08\9D\27\39\83\9D\EC\58\B9\64\EC\38\43")
  llvm.mlir.global internal constant @m_2202_1("\B6\17\31\86\55\05\72\64\E2\8B\C0\B6\FB\37\8C\8E\F1\46\BE\00")
  // RSA-2048 key pair (RSAPrivateKey / RSAPublicKey DER, RFC 8017 §A.1) and
  // the RSASSA-PKCS1-v1_5 SHA-256 signature of "abc" under it.
  llvm.mlir.global internal constant @rsa_priv("\30\82\04\A4\02\01\00\02\82\01\01\00\D4\47\4C\61\C7\61\0F\C6\6A\B2\46\FC\89\14\36\D9\9A\6C\95\C3\80\CE\26\83\3E\2A\70\E3\80\04\0A\57\05\92\25\B7\52\2B\73\9A\3C\52\77\3E\C4\97\BC\38\C0\31\58\3C\C7\BF\F1\B1\48\A4\EA\CF\61\F5\B6\2B\57\F2\6D\F5\13\73\03\33\BF\52\76\39\02\79\6F\A5\AB\14\E5\BB\2B\9E\C4\19\28\E3\E2\CA\2C\51\C2\06\EF\01\C8\04\C3\42\8A\1D\B8\08\73\4C\A6\3C\08\AC\AB\43\A8\F4\1C\75\33\09\10\1D\52\DD\C0\75\DD\F9\54\C5\B7\0E\A1\11\0A\D0\73\A7\87\2B\C1\9D\82\31\A7\DE\D6\7C\59\6E\B2\16\4A\F5\16\D4\EE\C7\CE\57\D3\13\B5\D5\EB\01\8F\50\0C\36\7C\AC\93\3C\FD\53\73\EE\9A\A5\71\A9\5D\43\3A\9A\4A\B3\3C\D5\CB\75\03\2C\72\B0\28\9B\D7\4A\81\3D\E0\A5\C0\02\56\4D\63\5F\E6\9D\D6\23\FC\EB\CC\2A\EE\22\9B\66\E2\60\62\9D\56\7E\6A\42\81\61\B1\6A\92\96\4C\96\DC\22\A0\C9\12\56\62\4A\ED\63\74\49\60\A1\91\F2\AC\13\02\03\01\00\01\02\82\01\00\5C\84\DC\AE\0B\1B\6B\28\33\ED\92\91\D3\5E\EB\8F\08\C6\85\B9\89\44\90\35\88\5D\30\09\7F\8C\83\43\2D\4A\E6\C4\50\FC\5E\2C\9D\58\E5\DF\06\09\0A\00\84\07\9D\A9\13\F8\3C\EB\63\39\79\9B\BC\5A\BE\B4\82\66\C7\74\D6\AE\BC\79\0B\CC\71\79\64\72\2F\EE\79\33\A8\F2\DC\4E\9C\B2\48\87\96\1B\3E\98\BD\A3\8E\FC\EC\43\E3\24\77\94\FF\56\33\86\77\37\58\22\85\9C\7E\21\32\DC\03\CB\D1\E9\AD\E9\B7\4D\C7\D9\ED\8A\24\EF\98\A6\54\9A\7D\A9\44\5C\8A\1F\F7\5C\32\0F\5E\96\B7\AC\49\F4\C3\3C\09\D7\92\63\DB\23\50\72\0E\A6\59\0A\A4\59\3A\6A\2C\BF\60\93\01\DB\C9\7A\30\F9\AB\56\81\DB\5A\45\60\1F\0F\DD\05\65\81\99\0B\D7\78\29\91\16\B8\51\9F\9A\C0\36\19\04\55\80\55\A6\B0\C5\19\2B\63\44\62\43\21\68\76\71\A2\23\10\0F\46\B9\E6\45\26\D5\DE\47\38\1E\B1\6F\6C\40\10\AD\B4\B1\5E\EA\2E\6D\08\AF\65\4E\30\81\02\81\81\00\F6\89\5C\57\86\53\9B\AC\80\27\30\13\73\B3\0D\57\44\5B\76\78\84\D0\B5\D5\54\5D\BC\E7\63\34\14\EB\27\93\9D\09\E8\9A\A0\E0\AF\E8\78\1C\45\AA\2D\B4\9A\E8\49\53\1E\5B\F6\5D\A8\11\D9\15\CF\83\B9\4A\0F\0E\04\8B\55\E8\B7\CA\48\7E\ED\F8\CE\52\F4\88\1F\CB\66\BE\AE\7D\4A\20\C5\1C\9A\7A\63\9E\B7\22\CD\36\BA\83\0C\BC\AD\E5\70\E8\4A\AC\24\BA\B1\C2\C9\64\E4\06\66\DB\05\F3\BB\50\62\2D\2A\0A\FF\81\02\81\81\00\DC\6D\4B\53\12\C8\2D\8A\86\43\A4\3D\C4\86\7D\2F\CE\71\AC\3D\79\93\7D\38\10\F7\11\E8\AA\E4\83\0D\52\5E\9D\DB\FC\DF\4F\E0\56\DD\8A\A8\F2\6D\0F\C6\9C\7E\03\19\26\A0\93\99\32\89\C8\DF\D1\19\66\19\EA\7B\D5\56\78\80\3B\57\1B\69\BF\2B\55\B0\9B\94\47\83\5A\57\4F\A9\5E\A9\8E\C6\E6\65\31\E4\89\58\87\51\A9\86\91\6F\B7\37\9B\7B\82\3C\BD\CF\EA\F4\6C\9F\0F\83\D0\3A\71\1C\FA\52\17\F1\D4\DC\75\93\02\81\81\00\80\6A\92\50\00\E7\22\0A\9B\82\4E\17\83\C7\BB\66\3E\74\09\E4\C3\01\D8\05\33\F9\D3\C1\0F\3A\7C\BE\F4\91\7E\56\3F\F3\F3\62\B6\1E\38\1A\39\EB\67\FD\50\47\38\92\74\18\E0\DE\6E\02\45\FA\87\6A\0C\A4\D7\EC\AC\4F\4B\C3\79\A0\83\5C\A2\66\5C\4A\77\97\44\40\75\D7\53\1A\6D\F7\5D\D5\05\5E\44\EF\D2\62\ED\53\D9\99\13\94\60\5C\48\10\A7\7C\BD\71\05\D0\F9\88\75\02\24\A7\67\95\4A\77\97\7C\01\0F\53\81\02\81\80\64\D7\63\64\67\ED\48\58\5D\40\48\BD\31\51\4D\A8\37\4B\ED\BE\5A\06\4D\7C\FE\D5\E9\4D\86\10\F0\9B\81\99\63\A2\A6\B7\0A\F5\D9\07\95\4D\E1\4A\5F\B3\3F\18\AF\16\2C\83\BD\C2\92\4A\52\A9\82\21\9A\82\34\B1\DE\51\A6\E3\13\42\B0\79\DA\49\5A\F4\66\D8\99\36\D0\77\AD\2C\10\F0\85\2F\1D\6C\22\3D\29\50\64\E7\C9\24\95\18\84\BB\5D\D8\4D\26\B8\B7\8C\07\B2\41\BA\79\55\23\C7\67\B8\65\22\2B\32\74\81\1D\02\81\81\00\9D\17\A2\AD\F7\28\67\FB\D2\A3\E5\B1\A3\FB\9F\D2\31\87\B3\13\BD\F2\64\0A\1F\9E\B7\32\EA\3A\5E\A7\24\5C\1D\F6\43\F9\AF\FD\82\67\5D\D6\C7\7F\5A\7E\2A\6E\83\67\D0\0D\65\AA\79\81\DF\79\53\51\53\63\82\EE\5C\FD\BF\15\C7\61\EE\8A\68\E1\B6\AD\2D\3F\E9\6C\E5\6C\A5\49\CE\34\C9\11\FE\49\14\90\87\74\2D\92\B5\ED\25\CF\D6\5E\CB\EF\9F\C6\1E\34\D5\4E\64\D1\18\AC\9A\86\74\47\31\46\70\0E\0C\14\55\01")
  llvm.mlir.global internal constant @rsa_pub("\30\82\01\0A\02\82\01\01\00\D4\47\4C\61\C7\61\0F\C6\6A\B2\46\FC\89\14\36\D9\9A\6C\95\C3\80\CE\26\83\3E\2A\70\E3\80\04\0A\57\05\92\25\B7\52\2B\73\9A\3C\52\77\3E\C4\97\BC\38\C0\31\58\3C\C7\BF\F1\B1\48\A4\EA\CF\61\F5\B6\2B\57\F2\6D\F5\13\73\03\33\BF\52\76\39\02\79\6F\A5\AB\14\E5\BB\2B\9E\C4\19\28\E3\E2\CA\2C\51\C2\06\EF\01\C8\04\C3\42\8A\1D\B8\08\73\4C\A6\3C\08\AC\AB\43\A8\F4\1C\75\33\09\10\1D\52\DD\C0\75\DD\F9\54\C5\B7\0E\A1\11\0A\D0\73\A7\87\2B\C1\9D\82\31\A7\DE\D6\7C\59\6E\B2\16\4A\F5\16\D4\EE\C7\CE\57\D3\13\B5\D5\EB\01\8F\50\0C\36\7C\AC\93\3C\FD\53\73\EE\9A\A5\71\A9\5D\43\3A\9A\4A\B3\3C\D5\CB\75\03\2C\72\B0\28\9B\D7\4A\81\3D\E0\A5\C0\02\56\4D\63\5F\E6\9D\D6\23\FC\EB\CC\2A\EE\22\9B\66\E2\60\62\9D\56\7E\6A\42\81\61\B1\6A\92\96\4C\96\DC\22\A0\C9\12\56\62\4A\ED\63\74\49\60\A1\91\F2\AC\13\02\03\01\00\01")
  llvm.mlir.global internal constant @rsa_sig("\C9\D1\C1\07\26\0E\0B\29\7F\13\DF\4C\3E\73\B0\94\98\61\4A\25\6D\C9\15\43\22\DF\0D\C6\0F\09\55\7E\DD\A8\2F\51\B3\0F\C9\24\07\C5\AA\CF\C0\EB\F7\8A\73\BF\5F\15\EE\69\BA\22\04\88\F7\0B\E2\93\05\09\E3\F4\3F\89\FE\8C\FB\0A\2D\D1\A9\ED\72\14\01\52\37\EA\9D\26\71\0E\4F\6F\BF\5B\15\6C\1F\95\DF\DD\CD\77\80\3A\D4\6E\D4\F6\49\6D\02\E2\87\AF\A1\DF\FA\A9\92\8F\1A\6F\16\93\98\D2\19\FB\FD\B7\4B\F9\17\BE\91\5D\99\B9\C3\66\56\4F\B0\B2\6B\9C\25\65\C8\61\92\C7\7C\18\47\BD\FF\FE\BA\58\3D\4D\28\2C\F6\50\E6\17\52\B8\AC\E9\72\9A\CB\5A\08\DA\62\52\B4\EC\77\8A\4D\24\65\77\3F\AB\0F\A5\78\45\6C\36\66\80\CC\7B\B8\78\03\B3\C9\CE\D7\6C\D6\80\F4\21\7A\C0\3D\00\42\57\71\7A\24\1D\41\D0\B1\6E\FB\BB\E6\29\1D\D5\3A\DB\AC\F9\4E\CE\9B\9A\E7\BD\13\93\7C\8B\27\CF\4F\31\F3\5B\5C\91\4F\E0\EB\3C\2F\17")
  llvm.mlir.global internal constant @ec_der_head("\30\31\02\01\01\04\20")
  llvm.mlir.global internal constant @ec_der_tail("\A0\0A\06\08\2A\86\48\CE\3D\03\01\07")
  llvm.mlir.global internal constant @m_none("vcrypto: none\0A\00")
  llvm.mlir.global internal constant @m_hash_ok("vcrypto: hash ok\0A\00")
  llvm.mlir.global internal constant @m_hash_refused("vcrypto: hash refused by device\0A\00")
  llvm.mlir.global internal constant @m_mac_ok("vcrypto: mac ok\0A\00")
  llvm.mlir.global internal constant @m_mac_none("vcrypto: no mac algorithms\0A\00")
  llvm.mlir.global internal constant @m_ak_ok("vcrypto: akcipher ok\0A\00")
  llvm.mlir.global internal constant @m_ak_none("vcrypto: no akcipher service\0A\00")

  func.func private @present() -> i1 {
    %s = llvm.call @vcrypto_services() : () -> i64
    %c0 = arith.constant 0 : i64
    %p = arith.cmpi ne, %s, %c0 : i64
    return %p : i1
  }

  // Bit b of mask.
  func.func private @has(%mask: i64, %b: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m = arith.shli %c1, %b : i64
    %a = arith.andi %mask, %m : i64
    %r = arith.cmpi ne, %a, %c0 : i64
    return %r : i1
  }

  // One digest (mac false: HASH; true: MAC with key) of msg through a
  // fresh session, compared with want (wlen bytes, the result length);
  // codes code (session), code + 1 (operation), code + 2 (digest),
  // code + 3 (destroy).
  func.func private @kat(%acc: i64, %mac: i1, %algo: i64, %key: !llvm.ptr, %klen: i64, %msg: !llvm.ptr, %mlen: i64, %want: !llvm.ptr, %wlen: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c64 = arith.constant 64 : i64
    %id = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %out = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %s = scf.if %mac -> (i64) {
      %x = llvm.call @vcrypto_mac_session(%algo, %key, %klen, %wlen, %id) : (i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      %x = llvm.call @vcrypto_hash_session(%algo, %wlen, %id) : (i64, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    %a0 = func.call @t_expect_eq(%acc, %s, %c0, %code) : (i64, i64, i64, i64) -> i64
    %made = arith.cmpi eq, %s, %c0 : i64
    %r = scf.if %made -> (i64) {
      %sid = llvm.load %id : !llvm.ptr -> i64
      %e = scf.if %mac -> (i64) {
        %x = llvm.call @vcrypto_mac(%sid, %algo, %msg, %mlen, %out, %wlen) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        %x = llvm.call @vcrypto_hash(%sid, %algo, %msg, %mlen, %out, %wlen) : (i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      }
      %k1 = arith.addi %code, %c1 : i64
      %a1 = func.call @t_expect_eq(%a0, %e, %c0, %k1) : (i64, i64, i64, i64) -> i64
      %same = func.call @t_memeq(%out, %want, %wlen) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %k2 = arith.addi %code, %c2 : i64
      %a2 = func.call @t_expect(%a1, %same, %k2) : (i64, i1, i64) -> i64
      %service = arith.select %mac, %c2, %c1 : i64
      %d = llvm.call @vcrypto_session_destroy(%service, %sid) : (i64, i64) -> i64
      %k3 = arith.addi %code, %c3 : i64
      %a3 = func.call @t_expect_eq(%a2, %d, %c0, %k3) : (i64, i64, i64, i64) -> i64
      scf.yield %a3 : i64
    } else {
      scf.yield %a0 : i64
    }
    return %r : i64
  }

  func.func @test_vcrypto_hash() -> i64 attributes {test.cases = "vcrypto,vcrypto-aead"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c28 = arith.constant 28 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %c1000 = arith.constant 1000 : i64
    %false = arith.constant false
    %eopnotsupp = arith.constant -95 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %p = func.call @present() : () -> i1
    %r = scf.if %p -> (i64) {
      %algos = llvm.call @vcrypto_hash_algos() : () -> i64
      %sha256 = func.call @has(%algos, %c4) : (i64, i64) -> i1
      %rr = scf.if %sha256 -> (i64) {
        %abc = llvm.mlir.addressof @abc : !llvm.ptr
        %w1 = llvm.mlir.addressof @d_sha1 : !llvm.ptr
        %w2 = llvm.mlir.addressof @d_sha224 : !llvm.ptr
        %w3 = llvm.mlir.addressof @d_sha256 : !llvm.ptr
        %w4 = llvm.mlir.addressof @d_sha384 : !llvm.ptr
        %w5 = llvm.mlir.addressof @d_sha512 : !llvm.ptr
        %w6 = llvm.mlir.addressof @d_empty : !llvm.ptr
        %b10 = arith.constant 10 : i64
        %b20 = arith.constant 20 : i64
        %b30 = arith.constant 30 : i64
        %b40 = arith.constant 40 : i64
        %b50 = arith.constant 50 : i64
        %b60 = arith.constant 60 : i64
        %b70 = arith.constant 70 : i64
        %b80 = arith.constant 80 : i64
        %a1 = func.call @kat(%c0, %false, %c2, %null, %c0, %abc, %c3, %w1, %c20, %b10) : (i64, i1, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %a2 = func.call @kat(%a1, %false, %c3, %null, %c0, %abc, %c3, %w2, %c28, %b20) : (i64, i1, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %a3 = func.call @kat(%a2, %false, %c4, %null, %c0, %abc, %c3, %w3, %c32, %b30) : (i64, i1, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %a4 = func.call @kat(%a3, %false, %c5, %null, %c0, %abc, %c3, %w4, %c48, %b40) : (i64, i1, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %a5 = func.call @kat(%a4, %false, %c6, %null, %c0, %abc, %c3, %w5, %c64, %b50) : (i64, i1, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        // The empty message (no source buffer) and a 16-byte truncation.
        %a6 = func.call @kat(%a5, %false, %c4, %null, %c0, %abc, %c0, %w6, %c32, %b60) : (i64, i1, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %a7 = func.call @kat(%a6, %false, %c4, %null, %c0, %abc, %c3, %w3, %c16, %b70) : (i64, i1, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        // 1000 random bytes against crypto/sha256.mlir.
        %buf = llvm.call @alloc(%c1000) : (i64) -> !llvm.ptr
        llvm.call @rng_bytes(%buf, %c1000) : (!llvm.ptr, i64) -> ()
        %ref = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
        func.call @sha256_digest(%ref, %buf, %c1000) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %a8 = func.call @kat(%a7, %false, %c4, %null, %c0, %buf, %c1000, %ref, %c32, %b80) : (i64, i1, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        // A result longer than the digest is the device's to refuse; an
        // empty one the driver's.
        %id = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        %big = arith.constant 33 : i64
        %s9 = llvm.call @vcrypto_hash_session(%c4, %big, %id) : (i64, i64, !llvm.ptr) -> i64
        %eio = arith.constant -5 : i64
        %c90 = arith.constant 90 : i64
        %a9 = func.call @t_expect_eq(%a8, %s9, %eio, %c90) : (i64, i64, i64, i64) -> i64
        %s10 = llvm.call @vcrypto_hash_session(%c4, %c0, %id) : (i64, i64, !llvm.ptr) -> i64
        %einval = arith.constant -22 : i64
        %c91 = arith.constant 91 : i64
        %a10 = func.call @t_expect_eq(%a9, %s10, %einval, %c91) : (i64, i64, i64, i64) -> i64
        %ok = arith.cmpi eq, %a10, %c0 : i64
        scf.if %ok {
          %m = llvm.mlir.addressof @m_hash_ok : !llvm.ptr
          llvm.call @puts(%m) : (!llvm.ptr) -> ()
        }
        scf.yield %a10 : i64
      } else {
        // QEMU: HASH with SHA-1 advertised, the session refused by the
        // device; SHA-256 refused by the driver (not advertised).
        %id = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        %s1 = llvm.call @vcrypto_hash_session(%c2, %c20, %id) : (i64, i64, !llvm.ptr) -> i64
        %s2 = llvm.call @vcrypto_hash_session(%c4, %c32, %id) : (i64, i64, !llvm.ptr) -> i64
        %sv = llvm.call @vcrypto_services() : () -> i64
        %hs = func.call @has(%sv, %c1) : (i64, i64) -> i1
        %sha1 = func.call @has(%algos, %c2) : (i64, i64) -> i1
        %a1 = func.call @t_expect_eq(%c0, %s1, %eopnotsupp, %c1) : (i64, i64, i64, i64) -> i64
        %a2 = func.call @t_expect_eq(%a1, %s2, %eopnotsupp, %c2) : (i64, i64, i64, i64) -> i64
        %both = arith.andi %hs, %sha1 : i1
        %ok = arith.cmpi eq, %a2, %c0 : i64
        %say = arith.andi %ok, %both : i1
        scf.if %say {
          %m = llvm.mlir.addressof @m_hash_refused : !llvm.ptr
          llvm.call @puts(%m) : (!llvm.ptr) -> ()
        }
        scf.yield %a2 : i64
      }
      scf.yield %rr : i64
    } else {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }

  func.func @test_vcrypto_mac() -> i64 attributes {test.cases = "vcrypto,vcrypto-aead"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c20 = arith.constant 20 : i64
    %c28 = arith.constant 28 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c777 = arith.constant 777 : i64
    %true = arith.constant true
    %eopnotsupp = arith.constant -95 : i64
    %p = func.call @present() : () -> i1
    %r = scf.if %p -> (i64) {
      %algos = llvm.call @vcrypto_mac_algos() : () -> i64
      %h256 = func.call @has(%algos, %c4) : (i64, i64) -> i1
      %rr = scf.if %h256 -> (i64) {
        %k0b = llvm.mlir.addressof @key0b : !llvm.ptr
        %hi = llvm.mlir.addressof @hi_there : !llvm.ptr
        %jefe = llvm.mlir.addressof @jefe : !llvm.ptr
        %jm = llvm.mlir.addressof @jefe_msg : !llvm.ptr
        %w1 = llvm.mlir.addressof @m_4231_1_256 : !llvm.ptr
        %w2 = llvm.mlir.addressof @m_4231_1_512 : !llvm.ptr
        %w3 = llvm.mlir.addressof @m_4231_2_256 : !llvm.ptr
        %w4 = llvm.mlir.addressof @m_2202_1 : !llvm.ptr
        %b10 = arith.constant 10 : i64
        %b20 = arith.constant 20 : i64
        %b30 = arith.constant 30 : i64
        %b40 = arith.constant 40 : i64
        %b50 = arith.constant 50 : i64
        %a1 = func.call @kat(%c0, %true, %c4, %k0b, %c20, %hi, %c8, %w1, %c32, %b10) : (i64, i1, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %a2 = func.call @kat(%a1, %true, %c6, %k0b, %c20, %hi, %c8, %w2, %c64, %b20) : (i64, i1, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %a3 = func.call @kat(%a2, %true, %c4, %jefe, %c4, %jm, %c28, %w3, %c32, %b30) : (i64, i1, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %a4 = func.call @kat(%a3, %true, %c2, %k0b, %c20, %hi, %c8, %w4, %c20, %b40) : (i64, i1, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        // Random key and message against crypto/hmac.mlir.
        %key = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
        llvm.call @rng_bytes(%key, %c64) : (!llvm.ptr, i64) -> ()
        %buf = llvm.call @alloc(%c777) : (i64) -> !llvm.ptr
        llvm.call @rng_bytes(%buf, %c777) : (!llvm.ptr, i64) -> ()
        %ref = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
        func.call @hmac_sha256(%ref, %key, %c64, %buf, %c777) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
        %a5 = func.call @kat(%a4, %true, %c4, %key, %c64, %buf, %c777, %ref, %c32, %b50) : (i64, i1, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        // A key over max_auth_key_len (128) is refused by the driver.
        %id = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        %c129 = arith.constant 129 : i64
        %s6 = llvm.call @vcrypto_mac_session(%c4, %buf, %c129, %c32, %id) : (i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
        %c60 = arith.constant 60 : i64
        %a6 = func.call @t_expect_eq(%a5, %s6, %eopnotsupp, %c60) : (i64, i64, i64, i64) -> i64
        %ok = arith.cmpi eq, %a6, %c0 : i64
        scf.if %ok {
          %m = llvm.mlir.addressof @m_mac_ok : !llvm.ptr
          llvm.call @puts(%m) : (!llvm.ptr) -> ()
        }
        scf.yield %a6 : i64
      } else {
        // QEMU: MAC advertised with an empty mac_algo mask.
        %id = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        %k0b = llvm.mlir.addressof @key0b : !llvm.ptr
        %s = llvm.call @vcrypto_mac_session(%c4, %k0b, %c20, %c32, %id) : (i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
        %a1 = func.call @t_expect_eq(%c0, %s, %eopnotsupp, %c1) : (i64, i64, i64, i64) -> i64
        %none = arith.cmpi eq, %algos, %c0 : i64
        %ok = arith.cmpi eq, %a1, %c0 : i64
        %say = arith.andi %ok, %none : i1
        scf.if %say {
          %m = llvm.mlir.addressof @m_mac_none : !llvm.ptr
          llvm.call @puts(%m) : (!llvm.ptr) -> ()
        }
        scf.yield %a1 : i64
      }
      scf.yield %rr : i64
    } else {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }

  // RSA: device signature (private key session, PKCS#1 v1.5, SHA-256) of
  // SHA-256("abc") equals the offline one and passes rsa_pkcs1_verify; the
  // device verifies it with a public key session and refuses it corrupted.
  func.func private @ak_rsa(%acc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c32 = arith.constant 32 : i64
    %c256 = arith.constant 256 : i64
    %klpriv = arith.constant 1192 : i64
    %klpub = arith.constant 270 : i64
    %ekeyrejected = arith.constant -129 : i64
    %priv = llvm.mlir.addressof @rsa_priv : !llvm.ptr
    %pub = llvm.mlir.addressof @rsa_pub : !llvm.ptr
    %want = llvm.mlir.addressof @rsa_sig : !llvm.ptr
    %abc = llvm.mlir.addressof @abc : !llvm.ptr
    %h = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    func.call @sha256_digest(%h, %abc, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %id = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %sig = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %b0 = arith.constant 100 : i64
    %s1 = llvm.call @vcrypto_akcipher_session(%c1, %c2, %priv, %klpriv, %c1, %c6, %id) : (i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %a1 = func.call @t_expect_eq(%acc, %s1, %c0, %b0) : (i64, i64, i64, i64) -> i64
    %sid = llvm.load %id : !llvm.ptr -> i64
    %e1 = llvm.call @vcrypto_akcipher(%sid, %c1, %c2, %h, %c32, %sig, %c256) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %d1 = llvm.call @vcrypto_session_destroy(%c4, %sid) : (i64, i64) -> i64
    %b1 = arith.constant 101 : i64
    %b2 = arith.constant 102 : i64
    %b3 = arith.constant 103 : i64
    %b4 = arith.constant 104 : i64
    %a2 = func.call @t_expect_eq(%a1, %e1, %c0, %b1) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %d1, %c0, %b2) : (i64, i64, i64, i64) -> i64
    %same = func.call @t_memeq(%sig, %want, %c256) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a4 = func.call @t_expect(%a3, %same, %b3) : (i64, i1, i64) -> i64
    // crypto/rsa.mlir: hash_id 1 = SHA-256.
    %v = func.call @rsa_pkcs1_verify(%pub, %klpub, %c1, %h, %c32, %sig, %c256) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %v, %c1, %b4) : (i64, i64, i64, i64) -> i64
    %s2 = llvm.call @vcrypto_akcipher_session(%c1, %c1, %pub, %klpub, %c1, %c6, %id) : (i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %b5 = arith.constant 105 : i64
    %a6 = func.call @t_expect_eq(%a5, %s2, %c0, %b5) : (i64, i64, i64, i64) -> i64
    %vid = llvm.load %id : !llvm.ptr -> i64
    %e2 = llvm.call @vcrypto_akcipher(%vid, %c1, %c3, %sig, %c256, %h, %c32) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %last = llvm.getelementptr %sig[255] : (!llvm.ptr) -> !llvm.ptr, i8
    %lb = llvm.load %last : !llvm.ptr -> i8
    %one8 = arith.constant 1 : i8
    %lx = arith.xori %lb, %one8 : i8
    llvm.store %lx, %last : i8, !llvm.ptr
    %e3 = llvm.call @vcrypto_akcipher(%vid, %c1, %c3, %sig, %c256, %h, %c32) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    // Signing needs the private key: a public key session refuses.
    %e4 = llvm.call @vcrypto_akcipher(%vid, %c1, %c2, %h, %c32, %sig, %c256) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %d2 = llvm.call @vcrypto_session_destroy(%c4, %vid) : (i64, i64) -> i64
    %b6 = arith.constant 106 : i64
    %b7 = arith.constant 107 : i64
    %b8 = arith.constant 108 : i64
    %b9 = arith.constant 109 : i64
    %eio = arith.constant -5 : i64
    %a7 = func.call @t_expect_eq(%a6, %e2, %c0, %b6) : (i64, i64, i64, i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %e3, %ekeyrejected, %b7) : (i64, i64, i64, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %e4, %eio, %b8) : (i64, i64, i64, i64) -> i64
    %a10 = func.call @t_expect_eq(%a9, %d2, %c0, %b9) : (i64, i64, i64, i64) -> i64
    return %a10 : i64
  }

  // ECDSA P-256 with a guest key pair: the device signs (ECPrivateKey
  // session) and crypto/ecdsa.mlir verifies; the guest signs and the device
  // verifies (uncompressed point session), refusing an altered digest.
  func.func private @ak_ecdsa(%acc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c12 = arith.constant 12 : i64
    %c32 = arith.constant 32 : i64
    %c51 = arith.constant 51 : i64
    %c64 = arith.constant 64 : i64
    %c65 = arith.constant 65 : i64
    %c72 = arith.constant 72 : i64
    %ekeyrejected = arith.constant -129 : i64
    %z8 = arith.constant 0 : i8
    %h = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    llvm.call @rng_bytes(%h, %c32) : (!llvm.ptr, i64) -> ()
    %pub = llvm.alloca %c65 x i8 : (i64) -> !llvm.ptr
    %der = llvm.alloca %c51 x i8 : (i64) -> !llvm.ptr
    %priv = llvm.getelementptr %der[7] : (!llvm.ptr) -> !llvm.ptr, i8
    %kg = func.call @ecdsa_p256_keygen(%priv, %pub) : (!llvm.ptr, !llvm.ptr) -> i64
    %head = llvm.mlir.addressof @ec_der_head : !llvm.ptr
    %tail = llvm.mlir.addressof @ec_der_tail : !llvm.ptr
    %tp = llvm.getelementptr %der[39] : (!llvm.ptr) -> !llvm.ptr, i8
    %x0 = llvm.call @memcpy(%der, %head, %c7) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %x1 = llvm.call @memcpy(%tp, %tail, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %id = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %s1 = llvm.call @vcrypto_akcipher_session(%c2, %c2, %der, %c51, %c3, %c0, %id) : (i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %b0 = arith.constant 200 : i64
    %a1 = func.call @t_expect_eq(%acc, %s1, %c0, %b0) : (i64, i64, i64, i64) -> i64
    %sid = llvm.load %id : !llvm.ptr -> i64
    %dsig = llvm.alloca %c72 x i8 : (i64) -> !llvm.ptr
    "llvm.intr.memset"(%dsig, %z8, %c72) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %e1 = llvm.call @vcrypto_akcipher(%sid, %c2, %c2, %h, %c32, %dsig, %c72) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %d1 = llvm.call @vcrypto_session_destroy(%c4, %sid) : (i64, i64) -> i64
    %lp = llvm.getelementptr %dsig[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %l8 = llvm.load %lp : !llvm.ptr -> i8
    %l = arith.extui %l8 : i8 to i64
    %dl0 = arith.addi %l, %c2 : i64
    %dlen = arith.minui %dl0, %c72 : i64
    %v1 = func.call @ecdsa_verify_der(%c1, %h, %c32, %dsig, %dlen, %pub, %c65) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %raw = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %gs = func.call @ecdsa_p256_sign(%priv, %h, %c32, %raw) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %gsig = llvm.alloca %c72 x i8 : (i64) -> !llvm.ptr
    %glen = func.call @ecdsa_sig_der(%raw, %gsig, %c72) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %s2 = llvm.call @vcrypto_akcipher_session(%c2, %c1, %pub, %c65, %c3, %c0, %id) : (i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %vid = llvm.load %id : !llvm.ptr -> i64
    %e2 = llvm.call @vcrypto_akcipher(%vid, %c2, %c3, %gsig, %glen, %h, %c32) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %hb = llvm.load %h : !llvm.ptr -> i8
    %one8 = arith.constant 1 : i8
    %hx = arith.xori %hb, %one8 : i8
    llvm.store %hx, %h : i8, !llvm.ptr
    %e3 = llvm.call @vcrypto_akcipher(%vid, %c2, %c3, %gsig, %glen, %h, %c32) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    // ECDSA has no encryption.
    %e4 = llvm.call @vcrypto_akcipher(%vid, %c2, %c0, %h, %c32, %dsig, %c72) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %d2 = llvm.call @vcrypto_session_destroy(%c4, %vid) : (i64, i64) -> i64
    %eopnotsupp = arith.constant -95 : i64
    %b1 = arith.constant 201 : i64
    %b2 = arith.constant 202 : i64
    %b3 = arith.constant 203 : i64
    %b4 = arith.constant 204 : i64
    %b5 = arith.constant 205 : i64
    %b6 = arith.constant 206 : i64
    %b7 = arith.constant 207 : i64
    %b8 = arith.constant 208 : i64
    %b9 = arith.constant 209 : i64
    %b10 = arith.constant 210 : i64
    %a2 = func.call @t_expect_eq(%a1, %kg, %c0, %b1) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %e1, %c0, %b2) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %d1, %c0, %b3) : (i64, i64, i64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %v1, %c1, %b4) : (i64, i64, i64, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %gs, %c0, %b5) : (i64, i64, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %s2, %c0, %b6) : (i64, i64, i64, i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %e2, %c0, %b7) : (i64, i64, i64, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %e3, %ekeyrejected, %b8) : (i64, i64, i64, i64) -> i64
    %a10 = func.call @t_expect_eq(%a9, %e4, %eopnotsupp, %b9) : (i64, i64, i64, i64) -> i64
    %a11 = func.call @t_expect_eq(%a10, %d2, %c0, %b10) : (i64, i64, i64, i64) -> i64
    "llvm.intr.memset"(%der, %z8, %c51) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    return %a11 : i64
  }

  func.func @test_vcrypto_akcipher() -> i64 attributes {test.cases = "vcrypto,vcrypto-aead"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %eopnotsupp = arith.constant -95 : i64
    %p = func.call @present() : () -> i1
    %r = scf.if %p -> (i64) {
      %sv = llvm.call @vcrypto_services() : () -> i64
      %algos = llvm.call @vcrypto_akcipher_algos() : () -> i64
      %svc = func.call @has(%sv, %c4) : (i64, i64) -> i1
      %rr = scf.if %svc -> (i64) {
        %hrsa = func.call @has(%algos, %c1) : (i64, i64) -> i1
        %hec = func.call @has(%algos, %c2) : (i64, i64) -> i1
        %a1 = scf.if %hrsa -> (i64) {
          %x = func.call @ak_rsa(%c0) : (i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        %a2 = scf.if %hec -> (i64) {
          %x = func.call @ak_ecdsa(%a1) : (i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %a1 : i64
        }
        %ok = arith.cmpi eq, %a2, %c0 : i64
        scf.if %ok {
          %m = llvm.mlir.addressof @m_ak_ok : !llvm.ptr
          llvm.call @puts(%m) : (!llvm.ptr) -> ()
        }
        scf.yield %a2 : i64
      } else {
        %id = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        %pub = llvm.mlir.addressof @rsa_pub : !llvm.ptr
        %klpub = arith.constant 270 : i64
        %s = llvm.call @vcrypto_akcipher_session(%c1, %c1, %pub, %klpub, %c1, %c6, %id) : (i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        %a1 = func.call @t_expect_eq(%c0, %s, %eopnotsupp, %c1) : (i64, i64, i64, i64) -> i64
        %ok = arith.cmpi eq, %a1, %c0 : i64
        scf.if %ok {
          %m = llvm.mlir.addressof @m_ak_none : !llvm.ptr
          llvm.call @puts(%m) : (!llvm.ptr) -> ()
        }
        scf.yield %a1 : i64
      }
      scf.yield %rr : i64
    } else {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }
}
