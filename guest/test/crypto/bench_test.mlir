// Cycle counts of the crypto primitives (guest/crypto), the measurement the
// optimisation work of the slice is judged by.
//
// test_crypto_bench: TSC cycles (best of `reps` runs, native.rdtsc around
// each call) printed one line per primitive as
//   "bench: <name> <cycles> cycles"            (public-key operations)
//   "bench: <name> <cycles> cycles <c/B> c/B"  (bulk, 16 KiB or 64 B)
// Bulk: AES-128/256-GCM and ChaCha20-Poly1305 seal of a 16 KiB record (a
// TLS record) and of 64 bytes (a short QUIC packet) through aead_seal,
// ChaCha20 and Poly1305 alone, SHA-256, SHA-512, SHA3-256 and BLAKE3 of
// 16 KiB.  Public key: X25519
// (variable base and base point), Ed25519 sign and verify, ECDSA P-256
// sign, verify, ECDH and public key, P-384 verify and RSA-2048 PKCS#1 v1.5
// verify (e = 65537).  Every signature made here is verified, and the
// P-384 and RSA records (host-generated with Python cryptography 51:
// SECP384R1 / SHA-384 and a 2048-bit key with SHA-256 over
// "ring0 crypto bench") must verify, so the test also fails on a wrong
// result.  Only the numbers are informative; the test does not judge them.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @aead_new(i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @aead_seal(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
  llvm.func @aead_free(!llvm.ptr)
  llvm.func @chacha20_xor(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i32, !llvm.ptr)
  llvm.func @poly1305_init(!llvm.ptr, !llvm.ptr)
  llvm.func @poly1305_update(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @poly1305_final(!llvm.ptr, !llvm.ptr)
  llvm.func @sha256_digest(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @sha512_digest(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @sha3_256(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @blake3_digest(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @x25519(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @x25519_base(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @ed25519_public_key(!llvm.ptr, !llvm.ptr)
  llvm.func @ed25519_sign(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr)
  llvm.func @ed25519_verify(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @ecdsa_p256_pubkey(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @ecdsa_p256_sign(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @ecdsa_verify(i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @ecdh_p256(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @rsa_pkcs1_verify(!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64

  llvm.mlir.global internal constant @m_bench("bench: \00")
  llvm.mlir.global internal constant @m_cyc(" cycles\00")
  llvm.mlir.global internal constant @m_cpb(" c/B\00")
  llvm.mlir.global internal constant @n_gcm128("aes128gcm-seal-16k\00")
  llvm.mlir.global internal constant @n_gcm256("aes256gcm-seal-16k\00")
  llvm.mlir.global internal constant @n_cp("chacha20poly1305-seal-16k\00")
  llvm.mlir.global internal constant @n_gcm128s("aes128gcm-seal-64\00")
  llvm.mlir.global internal constant @n_cps("chacha20poly1305-seal-64\00")
  llvm.mlir.global internal constant @n_chacha("chacha20-16k\00")
  llvm.mlir.global internal constant @n_poly("poly1305-16k\00")
  llvm.mlir.global internal constant @n_sha256("sha256-16k\00")
  llvm.mlir.global internal constant @n_sha512("sha512-16k\00")
  llvm.mlir.global internal constant @n_sha3("sha3-256-16k\00")
  llvm.mlir.global internal constant @n_blake3("blake3-16k\00")
  llvm.mlir.global internal constant @n_x25519("x25519\00")
  llvm.mlir.global internal constant @n_x25519b("x25519-base\00")
  llvm.mlir.global internal constant @n_edsign("ed25519-sign\00")
  llvm.mlir.global internal constant @n_edver("ed25519-verify\00")
  llvm.mlir.global internal constant @n_p256sign("p256-sign\00")
  llvm.mlir.global internal constant @n_p256ver("p256-verify\00")
  llvm.mlir.global internal constant @n_p256dh("p256-ecdh\00")
  llvm.mlir.global internal constant @n_p256pub("p256-pubkey\00")
  llvm.mlir.global internal constant @n_p384ver("p384-verify\00")
  llvm.mlir.global internal constant @n_rsaver("rsa2048-verify\00")

  llvm.mlir.global internal constant @rsa_pub("\30\82\01\0A\02\82\01\01\00\9F\46\C1\67\B4\2B\DC\B7\A9\4E\ED\A3\1B\6A\D4\A2\B7\46\D3\69\F2\A6\77\22\3B\23\56\48\29\7F\3E\1E\3E\D9\CE\99\B5\48\A7\FC\DD\12\B7\69\1F\50\6C\ED\3F\8E\F0\BB\EB\AD\41\7E\4F\27\4F\6D\CB\9A\E4\47\B0\A9\E7\A9\3D\2B\0A\B5\94\0B\84\B3\94\EA\27\0C\88\0E\36\D9\05\74\13\F8\40\11\C3\A9\F3\D0\7F\D1\9F\4C\02\B1\71\F8\3B\13\41\70\56\93\6D\4E\64\1B\26\41\1F\5F\90\37\1D\74\64\40\CB\39\BC\45\24\12\A4\46\6D\C7\87\30\80\E2\19\A1\EA\64\BD\95\07\27\9E\D7\DE\C6\06\66\2D\3A\AA\79\29\88\CE\CC\17\DF\73\73\FF\06\EA\C5\5D\11\3E\C1\E7\C8\AE\04\64\18\4B\34\42\37\D0\9A\0E\94\83\CF\71\4F\50\E1\95\55\60\77\33\33\2D\DD\F1\6C\D4\F6\A0\D2\67\F8\C9\FE\84\F4\38\67\4F\7B\4E\DC\EF\46\02\C3\BA\85\04\F5\1D\2E\EB\F1\BF\38\4B\7C\7E\12\EE\AE\25\70\24\D0\F8\32\8A\2E\DF\2F\ED\8E\35\1F\07\DF\DA\0D\20\A5\02\03\01\00\01")
  llvm.mlir.global internal constant @rsa_sig("\59\95\D1\44\51\14\55\4A\99\54\B1\52\53\F0\22\42\2F\D8\E5\6F\AB\EF\A0\66\80\9B\E7\3D\ED\80\8D\72\4B\3B\30\0C\9F\42\C2\04\39\9D\6A\D7\2A\B9\BB\41\93\CC\7C\D5\1E\2C\77\2B\AD\89\15\9E\27\32\EE\F2\58\0C\B6\22\59\E3\DE\FD\1F\4D\08\74\FE\F3\54\21\57\BB\0A\39\D6\A1\D8\5B\5A\5C\4E\9D\29\17\67\EE\CA\91\3E\68\24\24\AE\A9\2C\71\CC\11\80\BF\B7\FD\35\B4\29\DB\9A\DE\D9\9E\7C\40\A7\A6\AB\B8\9C\85\53\52\38\ED\BC\A0\D9\66\0B\3A\94\EB\0B\61\FA\58\A0\EE\93\7A\A8\1E\3C\5D\2A\9A\62\25\7F\68\8C\72\E5\36\ED\0B\63\81\21\D0\DC\FB\90\EB\ED\B4\F7\36\1A\45\2C\21\9D\AC\EA\3D\62\D6\42\8B\36\53\07\E3\59\AC\CD\40\5E\45\D3\2C\3F\56\61\B9\42\80\52\A9\00\94\ED\DF\48\91\E0\08\67\FB\DA\21\FC\CB\2A\C9\DF\CC\FD\CD\0F\95\12\11\4D\F0\74\A2\DC\C9\A5\38\BE\9C\CE\67\51\6B\55\B9\F8\8A\F9\A4\C2\84\B6\39")
  llvm.mlir.global internal constant @h256("\2A\98\C1\59\36\B0\A4\B3\C8\E0\D8\2D\0D\67\CC\38\E7\0B\80\F3\6E\31\11\9F\1A\2A\E0\5B\28\C1\3C\BD")
  llvm.mlir.global internal constant @p384_r("\A5\A4\EB\62\BC\B7\CD\EE\82\08\1D\A3\80\53\E3\62\18\4C\2D\10\90\B8\B5\8E\51\43\FB\30\E1\33\EE\21\8F\AC\B2\11\73\8C\F4\F8\37\B8\49\05\00\12\DE\C0")
  llvm.mlir.global internal constant @p384_s("\6B\BE\82\E8\76\A5\CF\83\77\FC\BF\39\2E\6A\C5\F8\87\56\CF\7A\6E\3E\35\43\3E\16\AC\7A\F9\D8\93\64\E2\94\48\F6\21\B4\1C\2F\F8\0C\2A\EF\EC\2C\B8\9E")
  llvm.mlir.global internal constant @p384_pub("\04\AD\F3\62\B5\1E\F5\41\22\8E\16\3A\4C\A2\85\D1\B2\9F\81\77\32\68\95\AA\67\22\7C\C1\98\68\24\68\56\4F\24\6B\FA\06\AF\E3\EA\CE\86\90\B7\BA\A8\E3\AB\FB\39\64\6B\CA\73\2F\B9\9B\9A\B4\5A\15\17\82\38\70\66\E9\F9\18\4B\64\22\A4\E2\0A\36\8B\7D\5A\E9\AD\07\D9\8B\F7\CF\D0\53\DF\A2\25\3B\C8\67\AE\08")
  llvm.mlir.global internal constant @h384("\90\E2\8B\39\0D\9B\21\6C\CB\E0\4E\41\F7\73\FF\6E\E6\F6\B1\82\63\1D\61\F7\97\4E\70\2C\A2\B2\A3\E4\62\62\01\3E\1A\86\EB\B9\A2\44\A8\99\46\E5\DC\04")

  // Bench state (one zeroed heap block): [0, 16384) input, [16384,
  // 32784) output, 32832 AES-128-GCM context, 32840 AES-256-GCM context,
  // 32848 key / seed (32 B), 32880 nonce (12 B), 32896 scratch (512 B),
  // 33408 Ed25519 public key, 33440 Ed25519 signature, 33504 P-256
  // private key, 33536 P-256 public key (65 B), 33608 P-256 signature,
  // 33672 X25519 u, 33704 X25519 output, 33736 result flags (i64: 1 while
  // every verification held).
  func.func private @at(%s: !llvm.ptr, %o: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %s[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // flags &= v (v = 1 for a verification that held).
  func.func private @hold(%s: !llvm.ptr, %v: i64) {
    %o = arith.constant 33736 : i64
    %p = func.call @at(%s, %o) : (!llvm.ptr, i64) -> !llvm.ptr
    %f = llvm.load %p : !llvm.ptr -> i64
    %n = arith.andi %f, %v : i64
    llvm.store %n, %p : i64, !llvm.ptr
    return
  }

  llvm.func internal @op_gcm128(%s: !llvm.ptr) {
    %c32832 = arith.constant 32832 : i64
    %c16384 = arith.constant 16384 : i64
    %c32880 = arith.constant 32880 : i64
    %c0 = arith.constant 0 : i64
    %cp = func.call @at(%s, %c32832) : (!llvm.ptr, i64) -> !llvm.ptr
    %ctx = llvm.load %cp : !llvm.ptr -> !llvm.ptr
    %n = func.call @at(%s, %c32880) : (!llvm.ptr, i64) -> !llvm.ptr
    %o = func.call @at(%s, %c16384) : (!llvm.ptr, i64) -> !llvm.ptr
    %r = llvm.call @aead_seal(%ctx, %n, %s, %c0, %s, %c16384, %o) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
    llvm.return
  }

  llvm.func internal @op_gcm256(%s: !llvm.ptr) {
    %c32840 = arith.constant 32840 : i64
    %c16384 = arith.constant 16384 : i64
    %c32880 = arith.constant 32880 : i64
    %c0 = arith.constant 0 : i64
    %cp = func.call @at(%s, %c32840) : (!llvm.ptr, i64) -> !llvm.ptr
    %ctx = llvm.load %cp : !llvm.ptr -> !llvm.ptr
    %n = func.call @at(%s, %c32880) : (!llvm.ptr, i64) -> !llvm.ptr
    %o = func.call @at(%s, %c16384) : (!llvm.ptr, i64) -> !llvm.ptr
    %r = llvm.call @aead_seal(%ctx, %n, %s, %c0, %s, %c16384, %o) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
    llvm.return
  }

  // ChaCha20-Poly1305 through its keyed context at scratch[0..8).
  llvm.func internal @op_cp(%s: !llvm.ptr) {
    %c32896 = arith.constant 32896 : i64
    %c16384 = arith.constant 16384 : i64
    %c32880 = arith.constant 32880 : i64
    %c0 = arith.constant 0 : i64
    %cp = func.call @at(%s, %c32896) : (!llvm.ptr, i64) -> !llvm.ptr
    %ctx = llvm.load %cp : !llvm.ptr -> !llvm.ptr
    %n = func.call @at(%s, %c32880) : (!llvm.ptr, i64) -> !llvm.ptr
    %o = func.call @at(%s, %c16384) : (!llvm.ptr, i64) -> !llvm.ptr
    %r = llvm.call @aead_seal(%ctx, %n, %s, %c0, %s, %c16384, %o) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
    llvm.return
  }

  llvm.func internal @op_gcm128s(%s: !llvm.ptr) {
    %c32832 = arith.constant 32832 : i64
    %c16384 = arith.constant 16384 : i64
    %c32880 = arith.constant 32880 : i64
    %c64 = arith.constant 64 : i64
    %c0 = arith.constant 0 : i64
    %cp = func.call @at(%s, %c32832) : (!llvm.ptr, i64) -> !llvm.ptr
    %ctx = llvm.load %cp : !llvm.ptr -> !llvm.ptr
    %n = func.call @at(%s, %c32880) : (!llvm.ptr, i64) -> !llvm.ptr
    %o = func.call @at(%s, %c16384) : (!llvm.ptr, i64) -> !llvm.ptr
    %r = llvm.call @aead_seal(%ctx, %n, %s, %c0, %s, %c64, %o) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
    llvm.return
  }

  llvm.func internal @op_cps(%s: !llvm.ptr) {
    %c32896 = arith.constant 32896 : i64
    %c16384 = arith.constant 16384 : i64
    %c32880 = arith.constant 32880 : i64
    %c64 = arith.constant 64 : i64
    %c0 = arith.constant 0 : i64
    %cp = func.call @at(%s, %c32896) : (!llvm.ptr, i64) -> !llvm.ptr
    %ctx = llvm.load %cp : !llvm.ptr -> !llvm.ptr
    %n = func.call @at(%s, %c32880) : (!llvm.ptr, i64) -> !llvm.ptr
    %o = func.call @at(%s, %c16384) : (!llvm.ptr, i64) -> !llvm.ptr
    %r = llvm.call @aead_seal(%ctx, %n, %s, %c0, %s, %c64, %o) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
    llvm.return
  }

  // The two halves of ChaCha20-Poly1305 alone: the cipher over 16 KiB and
  // the authenticator over 16 KiB (one-time key = the first 32 bytes).
  llvm.func internal @op_chacha(%s: !llvm.ptr) {
    %c16384 = arith.constant 16384 : i64
    %c32880 = arith.constant 32880 : i64
    %one = arith.constant 1 : i32
    %n = func.call @at(%s, %c32880) : (!llvm.ptr, i64) -> !llvm.ptr
    %o = func.call @at(%s, %c16384) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @chacha20_xor(%o, %s, %c16384, %s, %one, %n) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i32, !llvm.ptr) -> ()
    llvm.return
  }

  llvm.func internal @op_poly(%s: !llvm.ptr) {
    %c16384 = arith.constant 16384 : i64
    %sz = layout.size @poly1305_state
    %st = llvm.alloca %sz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %o = func.call @at(%s, %c16384) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @poly1305_init(%st, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @poly1305_update(%st, %s, %c16384) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @poly1305_final(%st, %o) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.return
  }

  llvm.func internal @op_sha256(%s: !llvm.ptr) {
    %c16384 = arith.constant 16384 : i64
    %o = func.call @at(%s, %c16384) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @sha256_digest(%o, %s, %c16384) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.return
  }

  llvm.func internal @op_sha512(%s: !llvm.ptr) {
    %c16384 = arith.constant 16384 : i64
    %o = func.call @at(%s, %c16384) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @sha512_digest(%o, %s, %c16384) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.return
  }

  llvm.func internal @op_sha3(%s: !llvm.ptr) {
    %c16384 = arith.constant 16384 : i64
    %o = func.call @at(%s, %c16384) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @sha3_256(%o, %s, %c16384) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.return
  }

  llvm.func internal @op_blake3(%s: !llvm.ptr) {
    %c16384 = arith.constant 16384 : i64
    %o = func.call @at(%s, %c16384) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @blake3_digest(%o, %s, %c16384) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.return
  }

  llvm.func internal @op_x25519(%s: !llvm.ptr) {
    %c32848 = arith.constant 32848 : i64
    %c33672 = arith.constant 33672 : i64
    %c33704 = arith.constant 33704 : i64
    %k = func.call @at(%s, %c32848) : (!llvm.ptr, i64) -> !llvm.ptr
    %u = func.call @at(%s, %c33672) : (!llvm.ptr, i64) -> !llvm.ptr
    %o = func.call @at(%s, %c33704) : (!llvm.ptr, i64) -> !llvm.ptr
    %r = llvm.call @x25519(%o, %k, %u) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    func.call @hold(%s, %r) : (!llvm.ptr, i64) -> ()
    llvm.return
  }

  llvm.func internal @op_x25519b(%s: !llvm.ptr) {
    %c32848 = arith.constant 32848 : i64
    %c33704 = arith.constant 33704 : i64
    %k = func.call @at(%s, %c32848) : (!llvm.ptr, i64) -> !llvm.ptr
    %o = func.call @at(%s, %c33704) : (!llvm.ptr, i64) -> !llvm.ptr
    %r = llvm.call @x25519_base(%o, %k) : (!llvm.ptr, !llvm.ptr) -> i64
    func.call @hold(%s, %r) : (!llvm.ptr, i64) -> ()
    llvm.return
  }

  llvm.func internal @op_edsign(%s: !llvm.ptr) {
    %c32848 = arith.constant 32848 : i64
    %c33440 = arith.constant 33440 : i64
    %c64 = arith.constant 64 : i64
    %k = func.call @at(%s, %c32848) : (!llvm.ptr, i64) -> !llvm.ptr
    %sig = func.call @at(%s, %c33440) : (!llvm.ptr, i64) -> !llvm.ptr
    %c33408 = arith.constant 33408 : i64
    %pk = func.call @at(%s, %c33408) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @ed25519_sign(%sig, %s, %c64, %k, %pk) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
    llvm.return
  }

  llvm.func internal @op_edver(%s: !llvm.ptr) {
    %c33408 = arith.constant 33408 : i64
    %c33440 = arith.constant 33440 : i64
    %c64 = arith.constant 64 : i64
    %pk = func.call @at(%s, %c33408) : (!llvm.ptr, i64) -> !llvm.ptr
    %sig = func.call @at(%s, %c33440) : (!llvm.ptr, i64) -> !llvm.ptr
    %r = llvm.call @ed25519_verify(%sig, %s, %c64, %pk) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    func.call @hold(%s, %r) : (!llvm.ptr, i64) -> ()
    llvm.return
  }

  // P-256 signature over the first 32 input bytes (as the hash).
  llvm.func internal @op_p256sign(%s: !llvm.ptr) {
    %c33504 = arith.constant 33504 : i64
    %c33608 = arith.constant 33608 : i64
    %c32 = arith.constant 32 : i64
    %c0 = arith.constant 0 : i64
    %d = func.call @at(%s, %c33504) : (!llvm.ptr, i64) -> !llvm.ptr
    %sig = func.call @at(%s, %c33608) : (!llvm.ptr, i64) -> !llvm.ptr
    %r = llvm.call @ecdsa_p256_sign(%d, %s, %c32, %sig) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %v = arith.extui %ok : i1 to i64
    func.call @hold(%s, %v) : (!llvm.ptr, i64) -> ()
    llvm.return
  }

  llvm.func internal @op_p256ver(%s: !llvm.ptr) {
    %c33536 = arith.constant 33536 : i64
    %c33608 = arith.constant 33608 : i64
    %c33640 = arith.constant 33640 : i64
    %c32 = arith.constant 32 : i64
    %c1 = arith.constant 1 : i64
    %pub = func.call @at(%s, %c33536) : (!llvm.ptr, i64) -> !llvm.ptr
    %r = func.call @at(%s, %c33608) : (!llvm.ptr, i64) -> !llvm.ptr
    %sv = func.call @at(%s, %c33640) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = llvm.call @ecdsa_verify(%c1, %s, %c32, %r, %sv, %pub) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    func.call @hold(%s, %v) : (!llvm.ptr, i64) -> ()
    llvm.return
  }

  llvm.func internal @op_p256dh(%s: !llvm.ptr) {
    %c33504 = arith.constant 33504 : i64
    %c33536 = arith.constant 33536 : i64
    %c32896 = arith.constant 32896 : i64
    %c65 = arith.constant 65 : i64
    %c0 = arith.constant 0 : i64
    %d = func.call @at(%s, %c33504) : (!llvm.ptr, i64) -> !llvm.ptr
    %pub = func.call @at(%s, %c33536) : (!llvm.ptr, i64) -> !llvm.ptr
    %o = func.call @at(%s, %c32896) : (!llvm.ptr, i64) -> !llvm.ptr
    %o8 = llvm.getelementptr %o[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %r = llvm.call @ecdh_p256(%d, %pub, %c65, %o8) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %v = arith.extui %ok : i1 to i64
    func.call @hold(%s, %v) : (!llvm.ptr, i64) -> ()
    llvm.return
  }

  llvm.func internal @op_p256pub(%s: !llvm.ptr) {
    %c33504 = arith.constant 33504 : i64
    %c32896 = arith.constant 32896 : i64
    %c0 = arith.constant 0 : i64
    %d = func.call @at(%s, %c33504) : (!llvm.ptr, i64) -> !llvm.ptr
    %o = func.call @at(%s, %c32896) : (!llvm.ptr, i64) -> !llvm.ptr
    %o8 = llvm.getelementptr %o[128] : (!llvm.ptr) -> !llvm.ptr, i8
    %r = llvm.call @ecdsa_p256_pubkey(%d, %o8) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %v = arith.extui %ok : i1 to i64
    func.call @hold(%s, %v) : (!llvm.ptr, i64) -> ()
    llvm.return
  }

  llvm.func internal @op_p384ver(%s: !llvm.ptr) {
    %c2 = arith.constant 2 : i64
    %c48 = arith.constant 48 : i64
    %h = llvm.mlir.addressof @h384 : !llvm.ptr
    %r = llvm.mlir.addressof @p384_r : !llvm.ptr
    %sv = llvm.mlir.addressof @p384_s : !llvm.ptr
    %pub = llvm.mlir.addressof @p384_pub : !llvm.ptr
    %v = llvm.call @ecdsa_verify(%c2, %h, %c48, %r, %sv, %pub) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    func.call @hold(%s, %v) : (!llvm.ptr, i64) -> ()
    llvm.return
  }

  llvm.func internal @op_rsaver(%s: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %c256 = arith.constant 256 : i64
    %c270 = arith.constant 270 : i64
    %key = llvm.mlir.addressof @rsa_pub : !llvm.ptr
    %h = llvm.mlir.addressof @h256 : !llvm.ptr
    %sig = llvm.mlir.addressof @rsa_sig : !llvm.ptr
    %r = llvm.call @rsa_pkcs1_verify(%key, %c270, %c1, %h, %c32, %sig, %c256) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %r, %c1 : i64
    %v = arith.extui %ok : i1 to i64
    func.call @hold(%s, %v) : (!llvm.ptr, i64) -> ()
    llvm.return
  }

  // Prints v / 100 "." two decimals.
  func.func private @put_centi(%v: i64) {
    %c10 = arith.constant 10 : i64
    %c100 = arith.constant 100 : i64
    %zero = arith.constant 48 : i64
    %dot = arith.constant 46 : i8
    %ip = arith.divui %v, %c100 : i64
    %fp = arith.remui %v, %c100 : i64
    %d1 = arith.divui %fp, %c10 : i64
    %d2 = arith.remui %fp, %c10 : i64
    %a1 = arith.addi %d1, %zero : i64
    %a2 = arith.addi %d2, %zero : i64
    %b1 = arith.trunci %a1 : i64 to i8
    %b2 = arith.trunci %a2 : i64 to i8
    llvm.call @putu64(%ip) : (i64) -> ()
    llvm.call @putc(%dot) : (i8) -> ()
    llvm.call @putc(%b1) : (i8) -> ()
    llvm.call @putc(%b2) : (i8) -> ()
    return
  }

  // Best of `reps` timed calls of op(s); bytes > 0 adds cycles per byte.
  func.func private @bench(%name: !llvm.ptr, %op: !llvm.ptr, %s: !llvm.ptr, %reps: i64, %bytes: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c100 = arith.constant 100 : i64
    %max = arith.constant -1 : i64
    %nl = arith.constant 10 : i8
    %best = scf.for %i = %c0 to %reps step %c1 iter_args(%b = %max) -> (i64) : i64 {
      %t0 = native.rdtsc
      llvm.call %op(%s) : !llvm.ptr, (!llvm.ptr) -> ()
      %t1 = native.rdtsc
      %dt = arith.subi %t1, %t0 : i64
      %nb = arith.minui %b, %dt : i64
      scf.yield %nb : i64
    }
    %mb = llvm.mlir.addressof @m_bench : !llvm.ptr
    %mc = llvm.mlir.addressof @m_cyc : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    llvm.call @puts(%name) : (!llvm.ptr) -> ()
    %sp = arith.constant 32 : i8
    llvm.call @putc(%sp) : (i8) -> ()
    llvm.call @putu64(%best) : (i64) -> ()
    llvm.call @puts(%mc) : (!llvm.ptr) -> ()
    %bulk = arith.cmpi ne, %bytes, %c0 : i64
    scf.if %bulk {
      %x = arith.muli %best, %c100 : i64
      %cpb = arith.divui %x, %bytes : i64
      llvm.call @putc(%sp) : (i8) -> ()
      func.call @put_centi(%cpb) : (i64) -> ()
      %mp = llvm.mlir.addressof @m_cpb : !llvm.ptr
      llvm.call @puts(%mp) : (!llvm.ptr) -> ()
    }
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  func.func @test_crypto_bench() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i64
    %c16384 = arith.constant 16384 : i64
    %c34000 = arith.constant 34000 : i64
    %s = llvm.call @alloc_zeroed(%c34000) : (i64) -> !llvm.ptr
    // Input bytes i * 7 + 1, key bytes 0x40 + i, X25519 u = 9 + i.
    scf.for %i = %c0 to %c16384 step %c1 : i64 {
      %v0 = arith.muli %i, %c8 : i64
      %v1 = arith.subi %v0, %i : i64
      %v = arith.addi %v1, %c1 : i64
      %b = arith.trunci %v : i64 to i8
      %p = func.call @at(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %b, %p : i8, !llvm.ptr
    }
    %ko = arith.constant 32848 : i64
    %uo = arith.constant 33672 : i64
    %c9 = arith.constant 9 : i64
    %c64k = arith.constant 64 : i64
    scf.for %i = %c0 to %c32 step %c1 : i64 {
      %kv = arith.addi %i, %c64k : i64
      %kb = arith.trunci %kv : i64 to i8
      %ki = arith.addi %ko, %i : i64
      %kp = func.call @at(%s, %ki) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %kb, %kp : i8, !llvm.ptr
      %uv = arith.addi %i, %c9 : i64
      %ub = arith.trunci %uv : i64 to i8
      %ui = arith.addi %uo, %i : i64
      %up = func.call @at(%s, %ui) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %ub, %up : i8, !llvm.ptr
    }
    %fo = arith.constant 33736 : i64
    %fp = func.call @at(%s, %fo) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %c1, %fp : i64, !llvm.ptr
    %key = func.call @at(%s, %ko) : (!llvm.ptr, i64) -> !llvm.ptr
    %g128 = llvm.call @aead_new(%c0, %key) : (i64, !llvm.ptr) -> !llvm.ptr
    %g256 = llvm.call @aead_new(%c1, %key) : (i64, !llvm.ptr) -> !llvm.ptr
    %gcp = llvm.call @aead_new(%c2, %key) : (i64, !llvm.ptr) -> !llvm.ptr
    %o1 = arith.constant 32832 : i64
    %o2 = arith.constant 32840 : i64
    %o3 = arith.constant 32896 : i64
    %p1 = func.call @at(%s, %o1) : (!llvm.ptr, i64) -> !llvm.ptr
    %p2 = func.call @at(%s, %o2) : (!llvm.ptr, i64) -> !llvm.ptr
    %p3 = func.call @at(%s, %o3) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %g128, %p1 : !llvm.ptr, !llvm.ptr
    llvm.store %g256, %p2 : !llvm.ptr, !llvm.ptr
    llvm.store %gcp, %p3 : !llvm.ptr, !llvm.ptr
    // Ed25519 key from the seed; P-256 key d = the seed (< n).
    %pko = arith.constant 33408 : i64
    %pk = func.call @at(%s, %pko) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @ed25519_public_key(%pk, %key) : (!llvm.ptr, !llvm.ptr) -> ()
    %do = arith.constant 33504 : i64
    %d = func.call @at(%s, %do) : (!llvm.ptr, i64) -> !llvm.ptr
    "llvm.intr.memcpy"(%d, %key, %c32) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %qo = arith.constant 33536 : i64
    %q = func.call @at(%s, %qo) : (!llvm.ptr, i64) -> !llvm.ptr
    %pr = llvm.call @ecdsa_p256_pubkey(%d, %q) : (!llvm.ptr, !llvm.ptr) -> i64
    %pok = arith.cmpi eq, %pr, %c0 : i64
    %pv = arith.extui %pok : i1 to i64
    func.call @hold(%s, %pv) : (!llvm.ptr, i64) -> ()

    %n1 = llvm.mlir.addressof @n_gcm128 : !llvm.ptr
    %f1 = llvm.mlir.addressof @op_gcm128 : !llvm.ptr
    func.call @bench(%n1, %f1, %s, %c16, %c16384) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %n2 = llvm.mlir.addressof @n_gcm256 : !llvm.ptr
    %f2 = llvm.mlir.addressof @op_gcm256 : !llvm.ptr
    func.call @bench(%n2, %f2, %s, %c16, %c16384) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %n3 = llvm.mlir.addressof @n_cp : !llvm.ptr
    %f3 = llvm.mlir.addressof @op_cp : !llvm.ptr
    func.call @bench(%n3, %f3, %s, %c16, %c16384) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %n4 = llvm.mlir.addressof @n_gcm128s : !llvm.ptr
    %f4 = llvm.mlir.addressof @op_gcm128s : !llvm.ptr
    func.call @bench(%n4, %f4, %s, %c256, %c64) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %n5 = llvm.mlir.addressof @n_cps : !llvm.ptr
    %f5 = llvm.mlir.addressof @op_cps : !llvm.ptr
    func.call @bench(%n5, %f5, %s, %c256, %c64) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %n5a = llvm.mlir.addressof @n_chacha : !llvm.ptr
    %f5a = llvm.mlir.addressof @op_chacha : !llvm.ptr
    func.call @bench(%n5a, %f5a, %s, %c16, %c16384) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %n5b = llvm.mlir.addressof @n_poly : !llvm.ptr
    %f5b = llvm.mlir.addressof @op_poly : !llvm.ptr
    func.call @bench(%n5b, %f5b, %s, %c16, %c16384) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %n6 = llvm.mlir.addressof @n_sha256 : !llvm.ptr
    %f6 = llvm.mlir.addressof @op_sha256 : !llvm.ptr
    func.call @bench(%n6, %f6, %s, %c16, %c16384) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %n7 = llvm.mlir.addressof @n_sha512 : !llvm.ptr
    %f7 = llvm.mlir.addressof @op_sha512 : !llvm.ptr
    func.call @bench(%n7, %f7, %s, %c16, %c16384) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %n8 = llvm.mlir.addressof @n_sha3 : !llvm.ptr
    %f8 = llvm.mlir.addressof @op_sha3 : !llvm.ptr
    func.call @bench(%n8, %f8, %s, %c16, %c16384) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %n9 = llvm.mlir.addressof @n_blake3 : !llvm.ptr
    %f9 = llvm.mlir.addressof @op_blake3 : !llvm.ptr
    func.call @bench(%n9, %f9, %s, %c16, %c16384) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %n10 = llvm.mlir.addressof @n_x25519 : !llvm.ptr
    %f10 = llvm.mlir.addressof @op_x25519 : !llvm.ptr
    func.call @bench(%n10, %f10, %s, %c16, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %n11 = llvm.mlir.addressof @n_x25519b : !llvm.ptr
    %f11 = llvm.mlir.addressof @op_x25519b : !llvm.ptr
    func.call @bench(%n11, %f11, %s, %c16, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %n12 = llvm.mlir.addressof @n_edsign : !llvm.ptr
    %f12 = llvm.mlir.addressof @op_edsign : !llvm.ptr
    func.call @bench(%n12, %f12, %s, %c16, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %n13 = llvm.mlir.addressof @n_edver : !llvm.ptr
    %f13 = llvm.mlir.addressof @op_edver : !llvm.ptr
    func.call @bench(%n13, %f13, %s, %c16, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %n14 = llvm.mlir.addressof @n_p256sign : !llvm.ptr
    %f14 = llvm.mlir.addressof @op_p256sign : !llvm.ptr
    func.call @bench(%n14, %f14, %s, %c8, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %n15 = llvm.mlir.addressof @n_p256ver : !llvm.ptr
    %f15 = llvm.mlir.addressof @op_p256ver : !llvm.ptr
    func.call @bench(%n15, %f15, %s, %c8, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %n16 = llvm.mlir.addressof @n_p256dh : !llvm.ptr
    %f16 = llvm.mlir.addressof @op_p256dh : !llvm.ptr
    func.call @bench(%n16, %f16, %s, %c8, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %n17 = llvm.mlir.addressof @n_p256pub : !llvm.ptr
    %f17 = llvm.mlir.addressof @op_p256pub : !llvm.ptr
    func.call @bench(%n17, %f17, %s, %c8, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %n18 = llvm.mlir.addressof @n_p384ver : !llvm.ptr
    %f18 = llvm.mlir.addressof @op_p384ver : !llvm.ptr
    func.call @bench(%n18, %f18, %s, %c8, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %n19 = llvm.mlir.addressof @n_rsaver : !llvm.ptr
    %f19 = llvm.mlir.addressof @op_rsaver : !llvm.ptr
    func.call @bench(%n19, %f19, %s, %c16, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()

    %flags = llvm.load %fp : !llvm.ptr -> i64
    llvm.call @aead_free(%g128) : (!llvm.ptr) -> ()
    llvm.call @aead_free(%g256) : (!llvm.ptr) -> ()
    llvm.call @aead_free(%gcp) : (!llvm.ptr) -> ()
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    %good = arith.cmpi eq, %flags, %c1 : i64
    %r = arith.select %good, %c0, %c1 : i64
    return %r : i64
  }
}
