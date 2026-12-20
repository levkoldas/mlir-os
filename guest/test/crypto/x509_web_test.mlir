// X.509 path validation over real-world-shaped chains (fixtures ww_* in
// x509_fixtures.mlir, generated with OpenSSL; commands in its header):
//   A  RSA-4096 root -(sha384WithRSAEncryption)-> RSA-2048 CA
//      -(sha256WithRSAEncryption)-> P-384 leaf
//   B  P-384 root -(ecdsa-with-SHA384)-> RSA-3072 CA -(RSASSA-PSS, SHA-512,
//      MGF1-SHA-512, salt 64)-> RSA-2048 leaf
//   C  P-521 root -(ecdsa-with-SHA512)-> P-256 leaf
// All leaves carry SAN www.r0.test and r0.test, valid 2025..2035; checked
// at 2026-06-01T00:00:00Z (1780272000).  `openssl verify -attime
// 1780272000 -CAfile <root> [-untrusted <ca>] -verify_hostname www.r0.test
// <leaf>` reports OK for all three.
//
// test_x509_web_chains   the three chains verify and report the leaf key
//   (P-384 97 B, RSA, P-256 65 B); one flipped byte in the last signature
//   octet of each signed certificate is -515; chain A against the P-384
//   root is -516.
// test_x509_web_fields   signature algorithm ids of every ww certificate
//   (6, 5, 3, 10, 4 for A's CA and leaf, B's CA and leaf, C's leaf) and the
//   anchor key types of the three roots (3, 4, 5).
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @x509_verify_chain(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @x509_anchor_from_der(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @x509_cert_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @x509_sig_verify(i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @m_chain("x509: chain A verify, serial \00")
  llvm.mlir.global internal constant @m_fork(" ns, forked \00")
  llvm.mlir.global internal constant @m_ns(" ns\00")
  llvm.mlir.global external constant @fx_ww_root_rsa() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_ww_root_rsa_len() : i64
  llvm.mlir.global external constant @fx_ww_inter_rsa() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_ww_inter_rsa_len() : i64
  llvm.mlir.global external constant @fx_ww_leaf_p384() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_ww_leaf_p384_len() : i64
  llvm.mlir.global external constant @fx_ww_root_p384() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_ww_root_p384_len() : i64
  llvm.mlir.global external constant @fx_ww_inter_pss() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_ww_inter_pss_len() : i64
  llvm.mlir.global external constant @fx_ww_leaf_rsa() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_ww_leaf_rsa_len() : i64
  llvm.mlir.global external constant @fx_ww_root_p521() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_ww_root_p521_len() : i64
  llvm.mlir.global external constant @fx_ww_leaf_p256() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @fx_ww_leaf_p256_len() : i64
  llvm.mlir.global internal constant @host("www.r0.test") {addr_space = 0 : i32}

  func.func private @chki(%v: i64, %want: i64, %code: i64, %acc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %ne = arith.cmpi ne, %v, %want : i64
    %first = arith.cmpi eq, %acc, %c0 : i64
    %f = arith.andi %ne, %first : i1
    %o = arith.select %f, %code, %acc : i64
    return %o : i64
  }
  func.func private @gl(%p: !llvm.ptr) -> i64 {
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // Validates [a] or [a, b] (n = 1 or 2) against the single anchor root;
  // with flip = 1 the last byte of a copy of `which` (0 = a, 1 = b) is
  // inverted first.  kout receives the leaf key triple.
  func.func private @run(%a: !llvm.ptr, %al: i64, %b: !llvm.ptr, %bl: i64, %n: i64, %root: !llvm.ptr, %rl: i64, %flip: i64, %which: i64, %kout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c56 = arith.constant 56 : i64
    %c4096 = arith.constant 4096 : i64
    %now = arith.constant 1780272000 : i64
    %anc = llvm.call @alloc_zeroed(%c56) : (i64) -> !llvm.ptr
    %ra = func.call @x509_anchor_from_der(%anc, %root, %rl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %copy = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
    %certs = llvm.call @alloc_zeroed(%c56) : (i64) -> !llvm.ptr
    %fb = arith.cmpi eq, %which, %c1 : i64
    %src = llvm.select %fb, %b, %a : i1, !llvm.ptr
    %sl = arith.select %fb, %bl, %al : i64
    %m = llvm.call @memcpy(%copy, %src, %sl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %doflip = arith.cmpi ne, %flip, %c0 : i64
    scf.if %doflip {
      %last = arith.subi %sl, %c1 : i64
      %q = llvm.getelementptr %copy[%last] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x = llvm.load %q : !llvm.ptr -> i8
      %one = arith.constant 1 : i8
      %y = arith.xori %x, %one : i8
      llvm.store %y, %q : i8, !llvm.ptr
    }
    %pa = llvm.select %fb, %a, %copy : i1, !llvm.ptr
    %pb = llvm.select %fb, %copy, %b : i1, !llvm.ptr
    llvm.store %pa, %certs : !llvm.ptr, !llvm.ptr
    %p8 = llvm.getelementptr %certs[8] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %al, %p8 : i64, !llvm.ptr
    %p16 = llvm.getelementptr %certs[16] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %pb, %p16 : !llvm.ptr, !llvm.ptr
    %p24 = llvm.getelementptr %certs[24] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %bl, %p24 : i64, !llvm.ptr
    %h = llvm.mlir.addressof @host : !llvm.ptr
    %r = func.call @x509_verify_chain(%certs, %n, %anc, %c1, %h, %c11, %now, %c1, %kout) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    llvm.call @free(%anc) : (!llvm.ptr) -> ()
    llvm.call @free(%copy) : (!llvm.ptr) -> ()
    llvm.call @free(%certs) : (!llvm.ptr) -> ()
    %rabad = arith.cmpi ne, %ra, %c0 : i64
    %res = arith.select %rabad, %ra, %r : i64
    return %res : i64
  }

  func.func @test_x509_web_chains() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c65 = arith.constant 65 : i64
    %c97 = arith.constant 97 : i64
    %badsig = arith.constant -515 : i64
    %unknown = arith.constant -516 : i64
    %k = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %kl = llvm.getelementptr %k[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %ww_root_rsa = llvm.mlir.addressof @fx_ww_root_rsa : !llvm.ptr
    %ww_root_rsa_lp = llvm.mlir.addressof @fx_ww_root_rsa_len : !llvm.ptr
    %ww_root_rsa_l = func.call @gl(%ww_root_rsa_lp) : (!llvm.ptr) -> i64
    %ww_inter_rsa = llvm.mlir.addressof @fx_ww_inter_rsa : !llvm.ptr
    %ww_inter_rsa_lp = llvm.mlir.addressof @fx_ww_inter_rsa_len : !llvm.ptr
    %ww_inter_rsa_l = func.call @gl(%ww_inter_rsa_lp) : (!llvm.ptr) -> i64
    %ww_leaf_p384 = llvm.mlir.addressof @fx_ww_leaf_p384 : !llvm.ptr
    %ww_leaf_p384_lp = llvm.mlir.addressof @fx_ww_leaf_p384_len : !llvm.ptr
    %ww_leaf_p384_l = func.call @gl(%ww_leaf_p384_lp) : (!llvm.ptr) -> i64
    %ww_root_p384 = llvm.mlir.addressof @fx_ww_root_p384 : !llvm.ptr
    %ww_root_p384_lp = llvm.mlir.addressof @fx_ww_root_p384_len : !llvm.ptr
    %ww_root_p384_l = func.call @gl(%ww_root_p384_lp) : (!llvm.ptr) -> i64
    %ww_inter_pss = llvm.mlir.addressof @fx_ww_inter_pss : !llvm.ptr
    %ww_inter_pss_lp = llvm.mlir.addressof @fx_ww_inter_pss_len : !llvm.ptr
    %ww_inter_pss_l = func.call @gl(%ww_inter_pss_lp) : (!llvm.ptr) -> i64
    %ww_leaf_rsa = llvm.mlir.addressof @fx_ww_leaf_rsa : !llvm.ptr
    %ww_leaf_rsa_lp = llvm.mlir.addressof @fx_ww_leaf_rsa_len : !llvm.ptr
    %ww_leaf_rsa_l = func.call @gl(%ww_leaf_rsa_lp) : (!llvm.ptr) -> i64
    %ww_root_p521 = llvm.mlir.addressof @fx_ww_root_p521 : !llvm.ptr
    %ww_root_p521_lp = llvm.mlir.addressof @fx_ww_root_p521_len : !llvm.ptr
    %ww_root_p521_l = func.call @gl(%ww_root_p521_lp) : (!llvm.ptr) -> i64
    %ww_leaf_p256 = llvm.mlir.addressof @fx_ww_leaf_p256 : !llvm.ptr
    %ww_leaf_p256_lp = llvm.mlir.addressof @fx_ww_leaf_p256_len : !llvm.ptr
    %ww_leaf_p256_l = func.call @gl(%ww_leaf_p256_lp) : (!llvm.ptr) -> i64
    %f_A = arith.constant 0 : i64
    %w_A = arith.constant 0 : i64
    %r_A = func.call @run(%ww_leaf_p384, %ww_leaf_p384_l, %ww_inter_rsa, %ww_inter_rsa_l, %c2, %ww_root_rsa, %ww_root_rsa_l, %f_A, %w_A, %k) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %code1 = arith.constant 1 : i64
    %a1 = func.call @chki(%r_A, %c0, %code1, %c0) : (i64, i64, i64, i64) -> i64
    %alg_A = llvm.load %k : !llvm.ptr -> i64
    %ea_A = arith.constant 4 : i64
    %a2 = func.call @chki(%alg_A, %ea_A, %code1, %a1) : (i64, i64, i64, i64) -> i64
    %kl_A = llvm.load %kl : !llvm.ptr -> i64
    %a3 = func.call @chki(%kl_A, %c97, %code1, %a2) : (i64, i64, i64, i64) -> i64
    %f_B = arith.constant 0 : i64
    %w_B = arith.constant 0 : i64
    %r_B = func.call @run(%ww_leaf_rsa, %ww_leaf_rsa_l, %ww_inter_pss, %ww_inter_pss_l, %c2, %ww_root_p384, %ww_root_p384_l, %f_B, %w_B, %k) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %code4 = arith.constant 4 : i64
    %a4 = func.call @chki(%r_B, %c0, %code4, %a3) : (i64, i64, i64, i64) -> i64
    %alg_B = llvm.load %k : !llvm.ptr -> i64
    %ea_B = arith.constant 3 : i64
    %a5 = func.call @chki(%alg_B, %ea_B, %code4, %a4) : (i64, i64, i64, i64) -> i64
    %f_C = arith.constant 0 : i64
    %w_C = arith.constant 0 : i64
    %r_C = func.call @run(%ww_leaf_p256, %ww_leaf_p256_l, %ww_leaf_p256, %ww_leaf_p256_l, %c1, %ww_root_p521, %ww_root_p521_l, %f_C, %w_C, %k) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %code6 = arith.constant 6 : i64
    %a6 = func.call @chki(%r_C, %c0, %code6, %a5) : (i64, i64, i64, i64) -> i64
    %alg_C = llvm.load %k : !llvm.ptr -> i64
    %ea_C = arith.constant 2 : i64
    %a7 = func.call @chki(%alg_C, %ea_C, %code6, %a6) : (i64, i64, i64, i64) -> i64
    %kl_C = llvm.load %kl : !llvm.ptr -> i64
    %a8 = func.call @chki(%kl_C, %c65, %code6, %a7) : (i64, i64, i64, i64) -> i64
    %f_Af0 = arith.constant 1 : i64
    %w_Af0 = arith.constant 0 : i64
    %r_Af0 = func.call @run(%ww_leaf_p384, %ww_leaf_p384_l, %ww_inter_rsa, %ww_inter_rsa_l, %c2, %ww_root_rsa, %ww_root_rsa_l, %f_Af0, %w_Af0, %k) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %code9 = arith.constant 9 : i64
    %a9 = func.call @chki(%r_Af0, %badsig, %code9, %a8) : (i64, i64, i64, i64) -> i64
    %f_Af1 = arith.constant 1 : i64
    %w_Af1 = arith.constant 1 : i64
    %r_Af1 = func.call @run(%ww_leaf_p384, %ww_leaf_p384_l, %ww_inter_rsa, %ww_inter_rsa_l, %c2, %ww_root_rsa, %ww_root_rsa_l, %f_Af1, %w_Af1, %k) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %code10 = arith.constant 10 : i64
    %a10 = func.call @chki(%r_Af1, %badsig, %code10, %a9) : (i64, i64, i64, i64) -> i64
    %f_Bf0 = arith.constant 1 : i64
    %w_Bf0 = arith.constant 0 : i64
    %r_Bf0 = func.call @run(%ww_leaf_rsa, %ww_leaf_rsa_l, %ww_inter_pss, %ww_inter_pss_l, %c2, %ww_root_p384, %ww_root_p384_l, %f_Bf0, %w_Bf0, %k) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %code11 = arith.constant 11 : i64
    %a11 = func.call @chki(%r_Bf0, %badsig, %code11, %a10) : (i64, i64, i64, i64) -> i64
    %f_Bf1 = arith.constant 1 : i64
    %w_Bf1 = arith.constant 1 : i64
    %r_Bf1 = func.call @run(%ww_leaf_rsa, %ww_leaf_rsa_l, %ww_inter_pss, %ww_inter_pss_l, %c2, %ww_root_p384, %ww_root_p384_l, %f_Bf1, %w_Bf1, %k) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %code12 = arith.constant 12 : i64
    %a12 = func.call @chki(%r_Bf1, %badsig, %code12, %a11) : (i64, i64, i64, i64) -> i64
    %f_Cf0 = arith.constant 1 : i64
    %w_Cf0 = arith.constant 0 : i64
    %r_Cf0 = func.call @run(%ww_leaf_p256, %ww_leaf_p256_l, %ww_leaf_p256, %ww_leaf_p256_l, %c1, %ww_root_p521, %ww_root_p521_l, %f_Cf0, %w_Cf0, %k) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %code13 = arith.constant 13 : i64
    %a13 = func.call @chki(%r_Cf0, %badsig, %code13, %a12) : (i64, i64, i64, i64) -> i64
    %f_Ax = arith.constant 0 : i64
    %w_Ax = arith.constant 0 : i64
    %r_Ax = func.call @run(%ww_leaf_p384, %ww_leaf_p384_l, %ww_inter_rsa, %ww_inter_rsa_l, %c2, %ww_root_p384, %ww_root_p384_l, %f_Ax, %w_Ax, %k) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %code14 = arith.constant 14 : i64
    %a14 = func.call @chki(%r_Ax, %unknown, %code14, %a13) : (i64, i64, i64, i64) -> i64
    return %a14 : i64
  }

  // Signature algorithm id (parsed word 5) of a certificate, or its error.
  func.func private @salg(%der: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c5 = arith.constant 5 : i64
    %c25 = arith.constant 25 : i64
    %c = llvm.alloca %c25 x i64 : (i64) -> !llvm.ptr
    %r = func.call @x509_cert_parse(%der, %len, %c) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %p = llvm.getelementptr %c[5] : (!llvm.ptr) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    %bad = arith.cmpi ne, %r, %c0 : i64
    %o = arith.select %bad, %r, %v : i64
    return %o : i64
  }

  // Anchor key type of a root, or its error.
  func.func private @kalg(%der: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %e = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
    %r = func.call @x509_anchor_from_der(%e, %der, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %p = llvm.getelementptr %e[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    %bad = arith.cmpi ne, %r, %c0 : i64
    %o = arith.select %bad, %r, %v : i64
    return %o : i64
  }

  func.func @test_x509_web_fields() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %ww_root_rsa = llvm.mlir.addressof @fx_ww_root_rsa : !llvm.ptr
    %ww_root_rsa_lp = llvm.mlir.addressof @fx_ww_root_rsa_len : !llvm.ptr
    %ww_root_rsa_l = func.call @gl(%ww_root_rsa_lp) : (!llvm.ptr) -> i64
    %ww_inter_rsa = llvm.mlir.addressof @fx_ww_inter_rsa : !llvm.ptr
    %ww_inter_rsa_lp = llvm.mlir.addressof @fx_ww_inter_rsa_len : !llvm.ptr
    %ww_inter_rsa_l = func.call @gl(%ww_inter_rsa_lp) : (!llvm.ptr) -> i64
    %ww_leaf_p384 = llvm.mlir.addressof @fx_ww_leaf_p384 : !llvm.ptr
    %ww_leaf_p384_lp = llvm.mlir.addressof @fx_ww_leaf_p384_len : !llvm.ptr
    %ww_leaf_p384_l = func.call @gl(%ww_leaf_p384_lp) : (!llvm.ptr) -> i64
    %ww_root_p384 = llvm.mlir.addressof @fx_ww_root_p384 : !llvm.ptr
    %ww_root_p384_lp = llvm.mlir.addressof @fx_ww_root_p384_len : !llvm.ptr
    %ww_root_p384_l = func.call @gl(%ww_root_p384_lp) : (!llvm.ptr) -> i64
    %ww_inter_pss = llvm.mlir.addressof @fx_ww_inter_pss : !llvm.ptr
    %ww_inter_pss_lp = llvm.mlir.addressof @fx_ww_inter_pss_len : !llvm.ptr
    %ww_inter_pss_l = func.call @gl(%ww_inter_pss_lp) : (!llvm.ptr) -> i64
    %ww_leaf_rsa = llvm.mlir.addressof @fx_ww_leaf_rsa : !llvm.ptr
    %ww_leaf_rsa_lp = llvm.mlir.addressof @fx_ww_leaf_rsa_len : !llvm.ptr
    %ww_leaf_rsa_l = func.call @gl(%ww_leaf_rsa_lp) : (!llvm.ptr) -> i64
    %ww_root_p521 = llvm.mlir.addressof @fx_ww_root_p521 : !llvm.ptr
    %ww_root_p521_lp = llvm.mlir.addressof @fx_ww_root_p521_len : !llvm.ptr
    %ww_root_p521_l = func.call @gl(%ww_root_p521_lp) : (!llvm.ptr) -> i64
    %ww_leaf_p256 = llvm.mlir.addressof @fx_ww_leaf_p256 : !llvm.ptr
    %ww_leaf_p256_lp = llvm.mlir.addressof @fx_ww_leaf_p256_len : !llvm.ptr
    %ww_leaf_p256_l = func.call @gl(%ww_leaf_p256_lp) : (!llvm.ptr) -> i64
    %v1 = func.call @salg(%ww_inter_rsa, %ww_inter_rsa_l) : (!llvm.ptr, i64) -> i64
    %w1 = arith.constant 6 : i64
    %k1 = arith.constant 1 : i64
    %a1 = func.call @chki(%v1, %w1, %k1, %c0) : (i64, i64, i64, i64) -> i64
    %v2 = func.call @salg(%ww_leaf_p384, %ww_leaf_p384_l) : (!llvm.ptr, i64) -> i64
    %w2 = arith.constant 5 : i64
    %k2 = arith.constant 2 : i64
    %a2 = func.call @chki(%v2, %w2, %k2, %a1) : (i64, i64, i64, i64) -> i64
    %v3 = func.call @salg(%ww_inter_pss, %ww_inter_pss_l) : (!llvm.ptr, i64) -> i64
    %w3 = arith.constant 3 : i64
    %k3 = arith.constant 3 : i64
    %a3 = func.call @chki(%v3, %w3, %k3, %a2) : (i64, i64, i64, i64) -> i64
    %v4 = func.call @salg(%ww_leaf_rsa, %ww_leaf_rsa_l) : (!llvm.ptr, i64) -> i64
    %w4 = arith.constant 10 : i64
    %k4 = arith.constant 4 : i64
    %a4 = func.call @chki(%v4, %w4, %k4, %a3) : (i64, i64, i64, i64) -> i64
    %v5 = func.call @salg(%ww_leaf_p256, %ww_leaf_p256_l) : (!llvm.ptr, i64) -> i64
    %w5 = arith.constant 4 : i64
    %k5 = arith.constant 5 : i64
    %a5 = func.call @chki(%v5, %w5, %k5, %a4) : (i64, i64, i64, i64) -> i64
    %v6 = func.call @kalg(%ww_root_rsa, %ww_root_rsa_l) : (!llvm.ptr, i64) -> i64
    %w6 = arith.constant 3 : i64
    %k6 = arith.constant 6 : i64
    %a6 = func.call @chki(%v6, %w6, %k6, %a5) : (i64, i64, i64, i64) -> i64
    %v7 = func.call @kalg(%ww_root_p384, %ww_root_p384_l) : (!llvm.ptr, i64) -> i64
    %w7 = arith.constant 4 : i64
    %k7 = arith.constant 7 : i64
    %a7 = func.call @chki(%v7, %w7, %k7, %a6) : (i64, i64, i64, i64) -> i64
    %v8 = func.call @kalg(%ww_root_p521, %ww_root_p521_l) : (!llvm.ptr, i64) -> i64
    %w8 = arith.constant 5 : i64
    %k8 = arith.constant 8 : i64
    %a8 = func.call @chki(%v8, %w8, %k8, %a7) : (i64, i64, i64, i64) -> i64
    return %a8 : i64
  }

  // Signature of the parsed certificate c (der) under the parsed issuer ic
  // (ider): the serial reference for the timing below.
  func.func private @sig_under(%der: !llvm.ptr, %c: !llvm.ptr, %ider: !llvm.ptr, %ic: !llvm.ptr) -> i64 {
    %c0w = arith.constant 0 : i64
    %c1w = arith.constant 1 : i64
    %c5w = arith.constant 5 : i64
    %c12w = arith.constant 12 : i64
    %c13w = arith.constant 13 : i64
    %c14w = arith.constant 14 : i64
    %c15w = arith.constant 15 : i64
    %c16w = arith.constant 16 : i64
    %to = func.call @w(%c, %c0w) : (!llvm.ptr, i64) -> i64
    %tl = func.call @w(%c, %c1w) : (!llvm.ptr, i64) -> i64
    %sa = func.call @w(%c, %c5w) : (!llvm.ptr, i64) -> i64
    %so = func.call @w(%c, %c15w) : (!llvm.ptr, i64) -> i64
    %sl = func.call @w(%c, %c16w) : (!llvm.ptr, i64) -> i64
    %ka = func.call @w(%ic, %c12w) : (!llvm.ptr, i64) -> i64
    %ko = func.call @w(%ic, %c13w) : (!llvm.ptr, i64) -> i64
    %kl = func.call @w(%ic, %c14w) : (!llvm.ptr, i64) -> i64
    %tp = llvm.getelementptr %der[%to] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %sp = llvm.getelementptr %der[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %kp = llvm.getelementptr %ider[%ko] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r = func.call @x509_sig_verify(%ka, %kp, %kl, %sa, %tp, %tl, %sp, %sl) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  func.func private @w(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }

  // Parallel chain verification (crypto/x509.mlir x509_verify_chain): the
  // first error in the serial order wins (chain A under the wrong root
  // with a flipped leaf signature is -516, the anchor's error, not -515),
  // and chain A's two verifications (the CA under the RSA-4096 root, the
  // leaf under the RSA-2048 CA) forked against one after another; fastest
  // of 5.
  func.func @test_x509_chain_parallel() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c11 = arith.constant 11 : i64
    %c25 = arith.constant 25 : i64
    %c56 = arith.constant 56 : i64
    %big = arith.constant 9223372036854775807 : i64
    %unknown = arith.constant -516 : i64
    %now = arith.constant 1780272000 : i64
    %k = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %leaf = llvm.mlir.addressof @fx_ww_leaf_p384 : !llvm.ptr
    %leaflp = llvm.mlir.addressof @fx_ww_leaf_p384_len : !llvm.ptr
    %leafl = func.call @gl(%leaflp) : (!llvm.ptr) -> i64
    %ca = llvm.mlir.addressof @fx_ww_inter_rsa : !llvm.ptr
    %calp = llvm.mlir.addressof @fx_ww_inter_rsa_len : !llvm.ptr
    %cal = func.call @gl(%calp) : (!llvm.ptr) -> i64
    %root = llvm.mlir.addressof @fx_ww_root_rsa : !llvm.ptr
    %rootlp = llvm.mlir.addressof @fx_ww_root_rsa_len : !llvm.ptr
    %rootl = func.call @gl(%rootlp) : (!llvm.ptr) -> i64
    %wrong = llvm.mlir.addressof @fx_ww_root_p384 : !llvm.ptr
    %wronglp = llvm.mlir.addressof @fx_ww_root_p384_len : !llvm.ptr
    %wrongl = func.call @gl(%wronglp) : (!llvm.ptr) -> i64
    %r1 = func.call @run(%leaf, %leafl, %ca, %cal, %c2, %wrong, %wrongl, %c1, %c0, %k) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %a1 = func.call @chki(%r1, %unknown, %c1, %c0) : (i64, i64, i64, i64) -> i64
    // Timing on chain A.
    %anc = llvm.call @alloc_zeroed(%c56) : (i64) -> !llvm.ptr
    %ra = func.call @x509_anchor_from_der(%anc, %root, %rootl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a2 = func.call @chki(%ra, %c0, %c2, %a1) : (i64, i64, i64, i64) -> i64
    %certs = llvm.call @alloc_zeroed(%c56) : (i64) -> !llvm.ptr
    llvm.store %leaf, %certs : !llvm.ptr, !llvm.ptr
    %p8 = llvm.getelementptr %certs[8] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %leafl, %p8 : i64, !llvm.ptr
    %p16 = llvm.getelementptr %certs[16] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %ca, %p16 : !llvm.ptr, !llvm.ptr
    %p24 = llvm.getelementptr %certs[24] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %cal, %p24 : i64, !llvm.ptr
    %pl = llvm.alloca %c25 x i64 : (i64) -> !llvm.ptr
    %pc = llvm.alloca %c25 x i64 : (i64) -> !llvm.ptr
    %pr = llvm.alloca %c25 x i64 : (i64) -> !llvm.ptr
    %h = llvm.mlir.addressof @host : !llvm.ptr
    %t:3 = scf.for %rep = %c0 to %c5 step %c1 iter_args(%tf = %big, %ts = %big, %e = %a2) -> (i64, i64, i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %r = func.call @x509_verify_chain(%certs, %c2, %anc, %c1, %h, %c11, %now, %c1, %k) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %q1 = func.call @x509_cert_parse(%leaf, %leafl, %pl) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %q2 = func.call @x509_cert_parse(%ca, %cal, %pc) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %q3 = func.call @x509_cert_parse(%root, %rootl, %pr) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %v1 = func.call @sig_under(%ca, %pc, %root, %pr) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %v2 = func.call @sig_under(%leaf, %pl, %ca, %pc) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %t2 = llvm.call @monotonic_ns() : () -> i64
      %e1 = func.call @chki(%r, %c0, %c3, %e) : (i64, i64, i64, i64) -> i64
      %v12 = arith.ori %v1, %v2 : i64
      %c4 = arith.constant 4 : i64
      %e2 = func.call @chki(%v12, %c0, %c4, %e1) : (i64, i64, i64, i64) -> i64
      %df = arith.subi %t1, %t0 : i64
      %ds = arith.subi %t2, %t1 : i64
      %tf2 = arith.minsi %tf, %df : i64
      %ts2 = arith.minsi %ts, %ds : i64
      scf.yield %tf2, %ts2, %e2 : i64, i64, i64
    }
    %mc = llvm.mlir.addressof @m_chain : !llvm.ptr
    %mf = llvm.mlir.addressof @m_fork : !llvm.ptr
    %mn = llvm.mlir.addressof @m_ns : !llvm.ptr
    llvm.call @puts(%mc) : (!llvm.ptr) -> ()
    llvm.call @putu64(%t#1) : (i64) -> ()
    llvm.call @puts(%mf) : (!llvm.ptr) -> ()
    llvm.call @putu64(%t#0) : (i64) -> ()
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    llvm.call @free(%anc) : (!llvm.ptr) -> ()
    llvm.call @free(%certs) : (!llvm.ptr) -> ()
    return %t#2 : i64
  }
}
