// virtio-crypto against the attached device; skips with "vcrypto: none" without one.
// verify vcrypto: QEMU's virtio-crypto-pci with cryptodev-backend-builtin
// (CIPHER only); vcrypto-aead: tools/vhost/crypto_backend.py on
// vhost-user-test-device-pci (CIPHER and AEAD).  AES-CBC results are
// checked against NIST SP 800-38A F.2.1/F.2.5 and the guest AES
// (crypto/aes.mlir); AEAD results against RFC 8439 §2.8.2 and the GCM
// specification's test cases 3, 4 and 16 (McGrew & Viega, as published
// with NIST's GCM validation), and on random data against the guest's
// crypto/gcm.mlir and crypto/chacha_poly.mlir.  test_vcrypto_mq encrypts
// from every CPU through the data queue set (vcrypto: four data queues).
module {
  llvm.func @vcrypto_services() -> i64
  llvm.func @vcrypto_cipher_algos() -> i64
  llvm.func @vcrypto_aead_algos() -> i64
  llvm.func @vcrypto_cipher_session(i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @vcrypto_aead_session(i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @vcrypto_session_destroy(i64, i64) -> i64
  llvm.func @vcrypto_cipher(i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @vcrypto_aead(i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @gcm_init(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @gcm_seal(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
  llvm.func @chacha20poly1305_seal(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
  llvm.func @rng_bytes(!llvm.ptr, i64)
  llvm.func @aes_key_init(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @aes_encrypt_block(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @vcrypto_queues() -> !llvm.ptr
  func.func private @t_mq_run(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.mlir.global internal constant @m_name("vcrypto\00")
  llvm.mlir.global internal constant @k128("\2B\7E\15\16\28\AE\D2\A6\AB\F7\15\88\09\CF\4F\3C")
  llvm.mlir.global internal constant @k256("\60\3D\EB\10\15\CA\71\BE\2B\73\AE\F0\85\7D\77\81\1F\35\2C\07\3B\61\08\D7\2D\98\10\A3\09\14\DF\F4")
  llvm.mlir.global internal constant @iv("\00\01\02\03\04\05\06\07\08\09\0A\0B\0C\0D\0E\0F")
  llvm.mlir.global internal constant @pt("\6B\C1\BE\E2\2E\40\9F\96\E9\3D\7E\11\73\93\17\2A\AE\2D\8A\57\1E\03\AC\9C\9E\B7\6F\AC\45\AF\8E\51\30\C8\1C\46\A3\5C\E4\11\E5\FB\C1\19\1A\0A\52\EF\F6\9F\24\45\DF\4F\9B\17\AD\2B\41\7B\E6\6C\37\10")
  llvm.mlir.global internal constant @c128("\76\49\AB\AC\81\19\B2\46\CE\E9\8E\9B\12\E9\19\7D\50\86\CB\9B\50\72\19\EE\95\DB\11\3A\91\76\78\B2\73\BE\D6\B8\E3\C1\74\3B\71\16\E6\9E\22\22\95\16\3F\F1\CA\A1\68\1F\AC\09\12\0E\CA\30\75\86\E1\A7")
  llvm.mlir.global internal constant @c256("\F5\8C\4C\04\D6\E5\F1\BA\77\9E\AB\FB\5F\7B\FB\D6\9C\FC\4E\96\7E\DB\80\8D\67\9F\77\7B\C6\70\2C\7D\39\F2\33\69\A9\D9\BA\CF\A5\30\E2\63\04\23\14\61\B2\EB\05\E2\C3\9B\E9\FC\DA\6C\19\07\8C\6A\9D\1B")
  llvm.mlir.global internal constant @cp_key("\80\81\82\83\84\85\86\87\88\89\8A\8B\8C\8D\8E\8F\90\91\92\93\94\95\96\97\98\99\9A\9B\9C\9D\9E\9F")
  llvm.mlir.global internal constant @cp_iv("\07\00\00\00\40\41\42\43\44\45\46\47")
  llvm.mlir.global internal constant @cp_aad("\50\51\52\53\C0\C1\C2\C3\C4\C5\C6\C7")
  llvm.mlir.global internal constant @cp_pt("\4C\61\64\69\65\73\20\61\6E\64\20\47\65\6E\74\6C\65\6D\65\6E\20\6F\66\20\74\68\65\20\63\6C\61\73\73\20\6F\66\20\27\39\39\3A\20\49\66\20\49\20\63\6F\75\6C\64\20\6F\66\66\65\72\20\79\6F\75\20\6F\6E\6C\79\20\6F\6E\65\20\74\69\70\20\66\6F\72\20\74\68\65\20\66\75\74\75\72\65\2C\20\73\75\6E\73\63\72\65\65\6E\20\77\6F\75\6C\64\20\62\65\20\69\74\2E")
  llvm.mlir.global internal constant @cp_ct("\D3\1A\8D\34\64\8E\60\DB\7B\86\AF\BC\53\EF\7E\C2\A4\AD\ED\51\29\6E\08\FE\A9\E2\B5\A7\36\EE\62\D6\3D\BE\A4\5E\8C\A9\67\12\82\FA\FB\69\DA\92\72\8B\1A\71\DE\0A\9E\06\0B\29\05\D6\A5\B6\7E\CD\3B\36\92\DD\BD\7F\2D\77\8B\8C\98\03\AE\E3\28\09\1B\58\FA\B3\24\E4\FA\D6\75\94\55\85\80\8B\48\31\D7\BC\3F\F4\DE\F0\8E\4B\7A\9D\E5\76\D2\65\86\CE\C6\4B\61\16\1A\E1\0B\59\4F\09\E2\6A\7E\90\2E\CB\D0\60\06\91")
  llvm.mlir.global internal constant @g_k128("\FE\FF\E9\92\86\65\73\1C\6D\6A\8F\94\67\30\83\08")
  llvm.mlir.global internal constant @g_k256("\FE\FF\E9\92\86\65\73\1C\6D\6A\8F\94\67\30\83\08\FE\FF\E9\92\86\65\73\1C\6D\6A\8F\94\67\30\83\08")
  llvm.mlir.global internal constant @g_iv("\CA\FE\BA\BE\FA\CE\DB\AD\DE\CA\F8\88")
  llvm.mlir.global internal constant @g_aad("\FE\ED\FA\CE\DE\AD\BE\EF\FE\ED\FA\CE\DE\AD\BE\EF\AB\AD\DA\D2")
  llvm.mlir.global internal constant @g_pt("\D9\31\32\25\F8\84\06\E5\A5\59\09\C5\AF\F5\26\9A\86\A7\A9\53\15\34\F7\DA\2E\4C\30\3D\8A\31\8A\72\1C\3C\0C\95\95\68\09\53\2F\CF\0E\24\49\A6\B5\25\B1\6A\ED\F5\AA\0D\E6\57\BA\63\7B\39\1A\AF\D2\55")
  llvm.mlir.global internal constant @g_tc3("\42\83\1E\C2\21\77\74\24\4B\72\21\B7\84\D0\D4\9C\E3\AA\21\2F\2C\02\A4\E0\35\C1\7E\23\29\AC\A1\2E\21\D5\14\B2\54\66\93\1C\7D\8F\6A\5A\AC\84\AA\05\1B\A3\0B\39\6A\0A\AC\97\3D\58\E0\91\47\3F\59\85\4D\5C\2A\F3\27\CD\64\A6\2C\F3\5A\BD\2B\A6\FA\B4")
  llvm.mlir.global internal constant @g_tc4("\42\83\1E\C2\21\77\74\24\4B\72\21\B7\84\D0\D4\9C\E3\AA\21\2F\2C\02\A4\E0\35\C1\7E\23\29\AC\A1\2E\21\D5\14\B2\54\66\93\1C\7D\8F\6A\5A\AC\84\AA\05\1B\A3\0B\39\6A\0A\AC\97\3D\58\E0\91\5B\C9\4F\BC\32\21\A5\DB\94\FA\E9\5A\E7\12\1A\47")
  llvm.mlir.global internal constant @g_tc16("\52\2D\C1\F0\99\56\7D\07\F4\7F\37\A3\2A\84\42\7D\64\3A\8C\DC\BF\E5\C0\C9\75\98\A2\BD\25\55\D1\AA\8C\B0\8E\48\59\0D\BB\3D\A7\B0\8B\10\56\82\88\38\C5\F6\1E\63\93\BA\7A\0A\BC\C9\F6\62\76\FC\6E\CE\0F\4E\17\68\CD\DF\88\53\BB\2D\55\1B")
  llvm.mlir.global internal constant @m_none("vcrypto: none\0A\00")
  llvm.mlir.global internal constant @m_noaead("vcrypto: no aead service\0A\00")
  llvm.mlir.global internal constant @m_aeadok("vcrypto: aead ok\0A\00")
  llvm.mlir.global internal constant @m_ok("vcrypto: ok\0A\00")
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  func.func private @present() -> i1 {
    %s = llvm.call @vcrypto_services() : () -> i64
    %c0 = arith.constant 0 : i64
    %p = arith.cmpi ne, %s, %c0 : i64
    return %p : i1
  }

  // AES-CBC encryption of 64 bytes with the guest AES: the reference.
  func.func private @cbc_ref(%key: !llvm.ptr, %klen: i64, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %ksz = arith.constant 248 : i64
    %ks = llvm.alloca %ksz x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %x = llvm.alloca %c16 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %k = llvm.call @aes_key_init(%ks, %key, %klen) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %iv = llvm.mlir.addressof @iv : !llvm.ptr
    %pt = llvm.mlir.addressof @pt : !llvm.ptr
    scf.for %b = %c0 to %c4 step %c1 : i64 {
      %off = arith.muli %b, %c16 : i64
      %first = arith.cmpi eq, %b, %c0 : i64
      %poff = arith.subi %off, %c16 : i64
      %pc = llvm.getelementptr %out[%poff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %prev = arith.select %first, %iv, %pc : !llvm.ptr
      %p = llvm.getelementptr %pt[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.for %i = %c0 to %c16 step %c1 : i64 {
        %pa = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %va = llvm.load %pa : !llvm.ptr -> i8
        %pb = llvm.getelementptr %prev[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %vb = llvm.load %pb : !llvm.ptr -> i8
        %v = arith.xori %va, %vb : i8
        %px = llvm.getelementptr %x[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %v, %px : i8, !llvm.ptr
      }
      %o = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @aes_encrypt_block(%ks, %o, %x) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // Encrypt and decrypt sessions for one key; base numbers the steps.
  func.func private @cbc_case(%acc0: i64, %base: i64, %key: !llvm.ptr, %klen: i64, %expect: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %eio = arith.constant -5 : i64
    %ids = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %ct = llvm.alloca %c64 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %ref = llvm.alloca %c64 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %back = llvm.alloca %c64 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %iv = llvm.mlir.addressof @iv : !llvm.ptr
    %pt = llvm.mlir.addressof @pt : !llvm.ptr
    %ide = llvm.getelementptr %ids[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %s0 = llvm.call @vcrypto_cipher_session(%c3, %key, %klen, %c1, %ids) : (i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %t0 = arith.addi %base, %c0 : i64
    %a0 = func.call @t_expect_eq(%acc0, %s0, %c0, %t0) : (i64, i64, i64, i64) -> i64
    %s1 = llvm.call @vcrypto_cipher_session(%c3, %key, %klen, %c2, %ide) : (i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %t1 = arith.addi %base, %c1 : i64
    %a1 = func.call @t_expect_eq(%a0, %s1, %c0, %t1) : (i64, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %a1, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %enc = llvm.load %ids : !llvm.ptr -> i64
      %dec = llvm.load %ide : !llvm.ptr -> i64
      %e = llvm.call @vcrypto_cipher(%enc, %c3, %c1, %iv, %c16, %pt, %ct, %c64) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %t2 = arith.addi %base, %c2 : i64
      %a2 = func.call @t_expect_eq(%a1, %e, %c0, %t2) : (i64, i64, i64, i64) -> i64
      // Device ciphertext == NIST vector == guest AES.
      %nist_eq = func.call @t_memeq(%ct, %expect, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %nist = arith.extui %nist_eq : i1 to i64
      %t3 = arith.addi %base, %c3 : i64
      %a3 = func.call @t_expect_eq(%a2, %nist, %c1, %t3) : (i64, i64, i64, i64) -> i64
      func.call @cbc_ref(%key, %klen, %ref) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      %guest_eq = func.call @t_memeq(%ct, %ref, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %guest = arith.extui %guest_eq : i1 to i64
      %c4 = arith.constant 4 : i64
      %t4 = arith.addi %base, %c4 : i64
      %a4 = func.call @t_expect_eq(%a3, %guest, %c1, %t4) : (i64, i64, i64, i64) -> i64
      %d = llvm.call @vcrypto_cipher(%dec, %c3, %c2, %iv, %c16, %ct, %back, %c64) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %c5 = arith.constant 5 : i64
      %t5 = arith.addi %base, %c5 : i64
      %a5 = func.call @t_expect_eq(%a4, %d, %c0, %t5) : (i64, i64, i64, i64) -> i64
      %rt_eq = func.call @t_memeq(%back, %pt, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %rt = arith.extui %rt_eq : i1 to i64
      %c6 = arith.constant 6 : i64
      %t6 = arith.addi %base, %c6 : i64
      %a6 = func.call @t_expect_eq(%a5, %rt, %c1, %t6) : (i64, i64, i64, i64) -> i64
      %x0 = llvm.call @vcrypto_session_destroy(%c0, %enc) : (i64, i64) -> i64
      %c7 = arith.constant 7 : i64
      %t7 = arith.addi %base, %c7 : i64
      %a7 = func.call @t_expect_eq(%a6, %x0, %c0, %t7) : (i64, i64, i64, i64) -> i64
      %x1 = llvm.call @vcrypto_session_destroy(%c0, %dec) : (i64, i64) -> i64
      %c8 = arith.constant 8 : i64
      %t8 = arith.addi %base, %c8 : i64
      %a8 = func.call @t_expect_eq(%a7, %x1, %c0, %t8) : (i64, i64, i64, i64) -> i64
      // A destroyed session is unknown to the device, which reports
      // VIRTIO_CRYPTO_ERR.
      %x2 = llvm.call @vcrypto_session_destroy(%c0, %enc) : (i64, i64) -> i64
      %c9 = arith.constant 9 : i64
      %t9 = arith.addi %base, %c9 : i64
      %a9 = func.call @t_expect_eq(%a8, %x2, %eio, %t9) : (i64, i64, i64, i64) -> i64
      scf.yield %a9 : i64
    } else {
      scf.yield %a1 : i64
    }
    return %r : i64
  }

  func.func @test_vcrypto_aes_cbc() -> i64 attributes {test.cases = "vcrypto,vcrypto-aead"} {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %p = func.call @present() : () -> i1
    %r = scf.if %p -> (i64) {
      %k1 = llvm.mlir.addressof @k128 : !llvm.ptr
      %e1 = llvm.mlir.addressof @c128 : !llvm.ptr
      %b1 = arith.constant 100 : i64
      %a1 = func.call @cbc_case(%c0, %b1, %k1, %c16, %e1) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %k2 = llvm.mlir.addressof @k256 : !llvm.ptr
      %e2 = llvm.mlir.addressof @c256 : !llvm.ptr
      %b2 = arith.constant 200 : i64
      %a2 = func.call @cbc_case(%a1, %b2, %k2, %c32, %e2) : (i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %a2, %c0 : i64
      scf.if %ok {
        %m = llvm.mlir.addressof @m_ok : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
      }
      scf.yield %a2 : i64
    } else {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }

  // The device advertises the cipher service with AES-CBC; the driver
  // refuses a cipher algorithm outside cipher_algo, a bad op and a
  // zero-length key without sending anything.
  func.func @test_vcrypto_capabilities() -> i64 attributes {test.cases = "vcrypto,vcrypto-aead"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %eopnotsupp = arith.constant -95 : i64
    %einval = arith.constant -22 : i64
    %id = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %p = func.call @present() : () -> i1
    %r = scf.if %p -> (i64) {
      %k = llvm.mlir.addressof @k128 : !llvm.ptr
      %sv = llvm.call @vcrypto_services() : () -> i64
      %ca = llvm.call @vcrypto_cipher_algos() : () -> i64
      // The cipher service with AES-CBC (algo 3) is advertised.
      %cbit = arith.andi %sv, %c1 : i64
      %a0 = func.call @t_expect_eq(%c0, %cbit, %c1, %c1) : (i64, i64, i64, i64) -> i64
      %eight = arith.constant 8 : i64
      %cbc = arith.andi %ca, %eight : i64
      %c2 = arith.constant 2 : i64
      %a1 = func.call @t_expect_eq(%a0, %cbc, %eight, %c2) : (i64, i64, i64, i64) -> i64
      // First cipher algorithm id the device does not list (1..14).
      %c15 = arith.constant 15 : i64
      %miss = scf.for %i = %c1 to %c15 step %c1 iter_args(%m = %c0) -> (i64) : i64 {
        %bit = arith.shli %c1, %i : i64
        %has = arith.andi %ca, %bit : i64
        %absent = arith.cmpi eq, %has, %c0 : i64
        %none = arith.cmpi eq, %m, %c0 : i64
        %take = arith.andi %absent, %none : i1
        %m1 = arith.select %take, %i, %m : i64
        scf.yield %m1 : i64
      }
      %hasmiss = arith.cmpi ne, %miss, %c0 : i64
      %a2 = scf.if %hasmiss -> (i64) {
        %s = llvm.call @vcrypto_cipher_session(%miss, %k, %c16, %c1, %id) : (i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
        %x = func.call @t_expect_eq(%a1, %s, %eopnotsupp, %c3) : (i64, i64, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %a1 : i64
      }
      %bop = llvm.call @vcrypto_cipher_session(%c3, %k, %c16, %c3, %id) : (i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %c4 = arith.constant 4 : i64
      %a5 = func.call @t_expect_eq(%a2, %bop, %einval, %c4) : (i64, i64, i64, i64) -> i64
      %bk = llvm.call @vcrypto_cipher_session(%c3, %k, %c0, %c1, %id) : (i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %c5 = arith.constant 5 : i64
      %a6 = func.call @t_expect_eq(%a5, %bk, %eopnotsupp, %c5) : (i64, i64, i64, i64) -> i64
      scf.yield %a6 : i64
    } else {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }

  func.func private @allzero(%p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z8 = arith.constant 0 : i8
    %acc = scf.for %i = %c0 to %n step %c1 iter_args(%a = %z8) -> (i8) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %q : !llvm.ptr -> i8
      %o = arith.ori %a, %v : i8
      scf.yield %o : i8
    }
    %e = arith.cmpi eq, %acc, %z8 : i8
    %r = arith.extui %e : i1 to i64
    return %r : i64
  }

  // One AEAD message through the device: an encrypt and a decrypt session
  // (tag length `tag`, AAD up to `alen`), ciphertext || tag compared with
  // `want`, the decryption compared with `pt`; a corrupted tag is
  // -EBADMSG with the destination zeroed; after DESTROY_SESSION the
  // session id is unknown to the device (INVSESS, -EINVAL).  The IV is 12
  // bytes.  Steps base .. base+10.
  func.func private @aead_kat(%acc0: i64, %base: i64, %algo: i64, %key: !llvm.ptr, %klen: i64, %iv: !llvm.ptr, %aad: !llvm.ptr, %alen: i64, %pt: !llvm.ptr, %plen: i64, %want: !llvm.ptr, %tag: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %ebadmsg = arith.constant -74 : i64
    %einval = arith.constant -22 : i64
    %ids = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %ide = llvm.getelementptr %ids[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %room = arith.addi %plen, %c16 : i64
    %ct = llvm.alloca %room x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %back = llvm.alloca %room x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %s0 = llvm.call @vcrypto_aead_session(%algo, %key, %klen, %tag, %alen, %c1, %ids) : (i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %a0 = func.call @t_expect_eq(%acc0, %s0, %c0, %base) : (i64, i64, i64, i64) -> i64
    %s1 = llvm.call @vcrypto_aead_session(%algo, %key, %klen, %tag, %alen, %c2, %ide) : (i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %t1 = arith.addi %base, %c1 : i64
    %a1 = func.call @t_expect_eq(%a0, %s1, %c0, %t1) : (i64, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %a1, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %enc = llvm.load %ids : !llvm.ptr -> i64
      %dec = llvm.load %ide : !llvm.ptr -> i64
      %clen = arith.addi %plen, %tag : i64
      %e = llvm.call @vcrypto_aead(%enc, %algo, %c1, %iv, %c12, %aad, %alen, %pt, %plen, %ct, %clen, %tag) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %t2 = arith.addi %base, %c2 : i64
      %a2 = func.call @t_expect_eq(%a1, %e, %c0, %t2) : (i64, i64, i64, i64) -> i64
      %m_eq = func.call @t_memeq(%ct, %want, %clen) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %m = arith.extui %m_eq : i1 to i64
      %t3 = arith.addi %base, %c3 : i64
      %a3 = func.call @t_expect_eq(%a2, %m, %c1, %t3) : (i64, i64, i64, i64) -> i64
      %d = llvm.call @vcrypto_aead(%dec, %algo, %c2, %iv, %c12, %aad, %alen, %ct, %clen, %back, %plen, %tag) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %c4 = arith.constant 4 : i64
      %t4 = arith.addi %base, %c4 : i64
      %a4 = func.call @t_expect_eq(%a3, %d, %c0, %t4) : (i64, i64, i64, i64) -> i64
      %m2_eq = func.call @t_memeq(%back, %pt, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %m2 = arith.extui %m2_eq : i1 to i64
      %c5 = arith.constant 5 : i64
      %t5 = arith.addi %base, %c5 : i64
      %a5 = func.call @t_expect_eq(%a4, %m2, %c1, %t5) : (i64, i64, i64, i64) -> i64
      // Corrupt the last tag byte.
      %last = arith.subi %clen, %c1 : i64
      %pl = llvm.getelementptr %ct[%last] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %pl : !llvm.ptr -> i8
      %one = arith.constant 1 : i8
      %v2 = arith.xori %v, %one : i8
      llvm.store %v2, %pl : i8, !llvm.ptr
      %b = llvm.call @vcrypto_aead(%dec, %algo, %c2, %iv, %c12, %aad, %alen, %ct, %clen, %back, %plen, %tag) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %c6 = arith.constant 6 : i64
      %t6 = arith.addi %base, %c6 : i64
      %a6 = func.call @t_expect_eq(%a5, %b, %ebadmsg, %t6) : (i64, i64, i64, i64) -> i64
      %z = func.call @allzero(%back, %plen) : (!llvm.ptr, i64) -> i64
      %c7 = arith.constant 7 : i64
      %t7 = arith.addi %base, %c7 : i64
      %a7 = func.call @t_expect_eq(%a6, %z, %c1, %t7) : (i64, i64, i64, i64) -> i64
      %x0 = llvm.call @vcrypto_session_destroy(%c3, %enc) : (i64, i64) -> i64
      %c8 = arith.constant 8 : i64
      %t8 = arith.addi %base, %c8 : i64
      %a8 = func.call @t_expect_eq(%a7, %x0, %c0, %t8) : (i64, i64, i64, i64) -> i64
      %x1 = llvm.call @vcrypto_session_destroy(%c3, %dec) : (i64, i64) -> i64
      %c9 = arith.constant 9 : i64
      %t9 = arith.addi %base, %c9 : i64
      %a9 = func.call @t_expect_eq(%a8, %x1, %c0, %t9) : (i64, i64, i64, i64) -> i64
      %g = llvm.call @vcrypto_aead(%enc, %algo, %c1, %iv, %c12, %aad, %alen, %pt, %plen, %ct, %clen, %tag) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %c10 = arith.constant 10 : i64
      %t10 = arith.addi %base, %c10 : i64
      %a10 = func.call @t_expect_eq(%a9, %g, %einval, %t10) : (i64, i64, i64, i64) -> i64
      scf.yield %a10 : i64
    } else {
      scf.yield %a1 : i64
    }
    return %r : i64
  }

  // Random key, IV, AAD (alen bytes) and plaintext (plen bytes): the
  // device must agree with the guest's own AES-GCM (algo 1) or
  // ChaCha20-Poly1305 (algo 3).  Steps base .. base+11.
  func.func private @aead_cross(%acc0: i64, %base: i64, %algo: i64, %klen: i64, %alen: i64, %plen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %ctxsz = arith.constant 376 : i64
    %key = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %iv = llvm.alloca %c16 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %asz = arith.addi %alen, %c16 : i64
    %aad = llvm.alloca %asz x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %psz = arith.addi %plen, %c16 : i64
    %pt = llvm.alloca %psz x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %ref = llvm.alloca %psz x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %ctx = llvm.alloca %ctxsz x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    llvm.call @rng_bytes(%key, %klen) : (!llvm.ptr, i64) -> ()
    llvm.call @rng_bytes(%iv, %c12) : (!llvm.ptr, i64) -> ()
    llvm.call @rng_bytes(%aad, %alen) : (!llvm.ptr, i64) -> ()
    llvm.call @rng_bytes(%pt, %plen) : (!llvm.ptr, i64) -> ()
    %isgcm = arith.cmpi eq, %algo, %c1 : i64
    %sealed = scf.if %isgcm -> (i64) {
      %i = llvm.call @gcm_init(%ctx, %key, %klen) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %s = llvm.call @gcm_seal(%ctx, %iv, %aad, %alen, %pt, %plen, %ref) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
      %s64 = arith.extsi %s : i32 to i64
      %both = arith.ori %i, %s64 : i64
      scf.yield %both : i64
    } else {
      %s = llvm.call @chacha20poly1305_seal(%key, %iv, %aad, %alen, %pt, %plen, %ref) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i32
      %s64 = arith.extsi %s : i32 to i64
      scf.yield %s64 : i64
    }
    %a0 = func.call @t_expect_eq(%acc0, %sealed, %c0, %base) : (i64, i64, i64, i64) -> i64
    %b1 = arith.addi %base, %c1 : i64
    %r = func.call @aead_kat(%a0, %b1, %algo, %key, %klen, %iv, %aad, %alen, %pt, %plen, %ref, %c16) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // Requests the device rejects on a valid AES-128-GCM session (tag 16,
  // AAD up to 20): a 16-byte GCM J0 (NOTSUPP), a tag length other than the
  // session's and an AAD longer than the session's (ERR), and destroying
  // the AEAD session through the CIPHER service (ERR).  Steps base ..
  // base+5.
  func.func private @aead_device_errors(%acc0: i64, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c60 = arith.constant 60 : i64
    %c72 = arith.constant 72 : i64
    %c76 = arith.constant 76 : i64
    %c80 = arith.constant 80 : i64
    %eio = arith.constant -5 : i64
    %eopnotsupp = arith.constant -95 : i64
    %id = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ct = llvm.alloca %c80 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %key = llvm.mlir.addressof @g_k128 : !llvm.ptr
    %iv = llvm.mlir.addressof @g_iv : !llvm.ptr
    %aad = llvm.mlir.addressof @g_aad : !llvm.ptr
    %pt = llvm.mlir.addressof @g_pt : !llvm.ptr
    %s = llvm.call @vcrypto_aead_session(%c1, %key, %c16, %c16, %c20, %c1, %id) : (i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %a0 = func.call @t_expect_eq(%acc0, %s, %c0, %base) : (i64, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %a0, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %sid = llvm.load %id : !llvm.ptr -> i64
      // The plaintext's first 16 bytes stand in for a J0 block.
      %j = llvm.call @vcrypto_aead(%sid, %c1, %c1, %pt, %c16, %aad, %c20, %pt, %c60, %ct, %c76, %c16) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %t1 = arith.addi %base, %c1 : i64
      %a1 = func.call @t_expect_eq(%a0, %j, %eopnotsupp, %t1) : (i64, i64, i64, i64) -> i64
      %t = llvm.call @vcrypto_aead(%sid, %c1, %c1, %iv, %c12, %aad, %c20, %pt, %c60, %ct, %c72, %c12) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %c2 = arith.constant 2 : i64
      %t2 = arith.addi %base, %c2 : i64
      %a2 = func.call @t_expect_eq(%a1, %t, %eio, %t2) : (i64, i64, i64, i64) -> i64
      %c21 = arith.constant 21 : i64
      %l = llvm.call @vcrypto_aead(%sid, %c1, %c1, %iv, %c12, %pt, %c21, %pt, %c60, %ct, %c76, %c16) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %t3 = arith.addi %base, %c3 : i64
      %a3 = func.call @t_expect_eq(%a2, %l, %eio, %t3) : (i64, i64, i64, i64) -> i64
      %w = llvm.call @vcrypto_session_destroy(%c0, %sid) : (i64, i64) -> i64
      %c4 = arith.constant 4 : i64
      %t4 = arith.addi %base, %c4 : i64
      %a4 = func.call @t_expect_eq(%a3, %w, %eio, %t4) : (i64, i64, i64, i64) -> i64
      %x = llvm.call @vcrypto_session_destroy(%c3, %sid) : (i64, i64) -> i64
      %c5 = arith.constant 5 : i64
      %t5 = arith.addi %base, %c5 : i64
      %a5 = func.call @t_expect_eq(%a4, %x, %c0, %t5) : (i64, i64, i64, i64) -> i64
      scf.yield %a5 : i64
    } else {
      scf.yield %a0 : i64
    }
    return %r : i64
  }

  // AEAD on a device offering the service (vcrypto-aead): known answers,
  // AAD of 0..33 bytes, a truncated GCM tag, an empty plaintext, random
  // data against the guest implementations, tag failures, destroyed
  // sessions and the device's parameter checks.
  func.func @test_vcrypto_aead() -> i64 attributes {test.cases = "vcrypto,vcrypto-aead"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c32 = arith.constant 32 : i64
    %c60 = arith.constant 60 : i64
    %c64 = arith.constant 64 : i64
    %p = func.call @present() : () -> i1
    %r = scf.if %p -> (i64) {
      %sv = llvm.call @vcrypto_services() : () -> i64
      %aeadbit = arith.andi %sv, %c8 : i64
      %hasaead = arith.cmpi ne, %aeadbit, %c0 : i64
      %rr = scf.if %hasaead -> (i64) {
        // GCM (1) and ChaCha20-Poly1305 (3) advertised.
        %aa = llvm.call @vcrypto_aead_algos() : () -> i64
        %ten = arith.constant 10 : i64
        %algs = arith.andi %aa, %ten : i64
        %b0 = arith.constant 290 : i64
        %a0 = func.call @t_expect_eq(%c0, %algs, %ten, %b0) : (i64, i64, i64, i64) -> i64
        // RFC 8439 §2.8.2.
        %ck = llvm.mlir.addressof @cp_key : !llvm.ptr
        %civ = llvm.mlir.addressof @cp_iv : !llvm.ptr
        %caad = llvm.mlir.addressof @cp_aad : !llvm.ptr
        %cpt = llvm.mlir.addressof @cp_pt : !llvm.ptr
        %cct = llvm.mlir.addressof @cp_ct : !llvm.ptr
        %n114 = arith.constant 114 : i64
        %b1 = arith.constant 300 : i64
        %a1 = func.call @aead_kat(%a0, %b1, %c3, %ck, %c32, %civ, %caad, %c12, %cpt, %n114, %cct, %c16) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        // GCM test cases 3 (no AAD), 4 and 16 (AES-256).
        %k1 = llvm.mlir.addressof @g_k128 : !llvm.ptr
        %k2 = llvm.mlir.addressof @g_k256 : !llvm.ptr
        %giv = llvm.mlir.addressof @g_iv : !llvm.ptr
        %gaad = llvm.mlir.addressof @g_aad : !llvm.ptr
        %gpt = llvm.mlir.addressof @g_pt : !llvm.ptr
        %tc3 = llvm.mlir.addressof @g_tc3 : !llvm.ptr
        %tc4 = llvm.mlir.addressof @g_tc4 : !llvm.ptr
        %tc16 = llvm.mlir.addressof @g_tc16 : !llvm.ptr
        %b2 = arith.constant 320 : i64
        %a2 = func.call @aead_kat(%a1, %b2, %c1, %k1, %c16, %giv, %gaad, %c0, %gpt, %c64, %tc3, %c16) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %b3 = arith.constant 340 : i64
        %a3 = func.call @aead_kat(%a2, %b3, %c1, %k1, %c16, %giv, %gaad, %c20, %gpt, %c60, %tc4, %c16) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %b4 = arith.constant 360 : i64
        %a4 = func.call @aead_kat(%a3, %b4, %c1, %k2, %c32, %giv, %gaad, %c20, %gpt, %c60, %tc16, %c16) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        // Test case 4 with the tag truncated to 96 bits (SP 800-38D §5.2.1.2).
        %b5 = arith.constant 380 : i64
        %a5 = func.call @aead_kat(%a4, %b5, %c1, %k1, %c16, %giv, %gaad, %c20, %gpt, %c60, %tc4, %c12) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        // Random messages against the guest's AES-GCM and ChaCha20-Poly1305.
        %b6 = arith.constant 400 : i64
        %a6 = func.call @aead_cross(%a5, %b6, %c1, %c16, %c0, %c1) : (i64, i64, i64, i64, i64, i64) -> i64
        %b7 = arith.constant 420 : i64
        %n13 = arith.constant 13 : i64
        %n1000 = arith.constant 1000 : i64
        %a7 = func.call @aead_cross(%a6, %b7, %c1, %c32, %n13, %n1000) : (i64, i64, i64, i64, i64, i64) -> i64
        %b8 = arith.constant 440 : i64
        %a8 = func.call @aead_cross(%a7, %b8, %c1, %c16, %c16, %c0) : (i64, i64, i64, i64, i64, i64) -> i64
        %b9 = arith.constant 460 : i64
        %n255 = arith.constant 255 : i64
        %a9 = func.call @aead_cross(%a8, %b9, %c3, %c32, %c0, %n255) : (i64, i64, i64, i64, i64, i64) -> i64
        %b10 = arith.constant 480 : i64
        %n33 = arith.constant 33 : i64
        %a10 = func.call @aead_cross(%a9, %b10, %c3, %c32, %n33, %c64) : (i64, i64, i64, i64, i64, i64) -> i64
        %b11 = arith.constant 500 : i64
        %a11 = func.call @aead_device_errors(%a10, %b11) : (i64, i64) -> i64
        %ok = arith.cmpi eq, %a11, %c0 : i64
        scf.if %ok {
          %m = llvm.mlir.addressof @m_aeadok : !llvm.ptr
          llvm.call @puts(%m) : (!llvm.ptr) -> ()
        }
        scf.yield %a11 : i64
      } else {
        %m = llvm.mlir.addressof @m_noaead : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %skipped = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
        scf.yield %skipped : i64
      }
      scf.yield %rr : i64
    } else {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }

  // One task of test_vcrypto_mq: four AES-128-CBC encryptions of the NIST
  // SP 800-38A F.2.1 plaintext on the session *arg, each checked against
  // the vector.  Returns the failed encryptions.
  func.func private @vc_mq_work(%arg: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %ct = llvm.alloca %c64 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %id = llvm.load %arg : !llvm.ptr -> i64
    %iv = llvm.mlir.addressof @iv : !llvm.ptr
    %pt = llvm.mlir.addressof @pt : !llvm.ptr
    %want = llvm.mlir.addressof @c128 : !llvm.ptr
    %bad = scf.for %round = %c0 to %c4 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %z = arith.constant 0 : i8
      "llvm.intr.memset"(%ct, %z, %c64) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      %e = llvm.call @vcrypto_cipher(%id, %c3, %c1, %iv, %c16, %pt, %ct, %c64) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %same = func.call @t_memeq(%ct, %want, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %done = arith.cmpi eq, %e, %c0 : i64
      %ok = arith.andi %done, %same : i1
      %x = arith.select %ok, %c0, %c1 : i64
      %b1 = arith.addi %b, %x : i64
      scf.yield %b1 : i64
    }
    return %bad : i64
  }

  // Encryptions from every CPU on one session, each on its CPU's data
  // queue (test/virtio/mq.mlir checks).  Step 100: the session could not
  // be created; 101: it could not be destroyed.
  func.func @test_vcrypto_mq() -> i64 attributes {test.cases = "vcrypto,vcrypto-aead"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %c100 = arith.constant 100 : i64
    %c101 = arith.constant 101 : i64
    %p = func.call @present() : () -> i1
    %r = scf.if %p -> (i64) {
      %id = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %key = llvm.mlir.addressof @k128 : !llvm.ptr
      %s = llvm.call @vcrypto_cipher_session(%c3, %key, %c16, %c1, %id) : (i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %made = arith.cmpi eq, %s, %c0 : i64
      %v = scf.if %made -> (i64) {
        %name = llvm.mlir.addressof @m_name : !llvm.ptr
        %set = llvm.call @vcrypto_queues() : () -> !llvm.ptr
        %fn = work.fn_addr @vc_mq_work
        %m = func.call @t_mq_run(%name, %set, %fn, %id) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        %sid = llvm.load %id : !llvm.ptr -> i64
        %x = llvm.call @vcrypto_session_destroy(%c0, %sid) : (i64, i64) -> i64
        %w = func.call @t_expect_eq(%m, %x, %c0, %c101) : (i64, i64, i64, i64) -> i64
        scf.yield %w : i64
      } else {
        scf.yield %c100 : i64
      }
      scf.yield %v : i64
    } else {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }
}
