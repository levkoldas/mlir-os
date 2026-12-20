// X.509 v3 certificate parsing and server-certificate path validation
// (RFC 5280 §4.1 / §4.2 / §6.1 subset, DER per ITU-T X.690 §8 and §10).
//
// API (errors are negative i64: X509_E_MALFORMED -513, _EXPIRED -514,
// _BAD_SIGNATURE -515, _UNKNOWN_ISSUER -516, _NOT_CA -517, _KEY_USAGE -518,
// _HOSTNAME -519, _UNSUPPORTED -520, _PATH_LEN -521):
//
//   x509_der_tlv(buf, end, off, out[4]) -> 0 | -513
//       One DER TLV header at buf[off], content inside buf[0..end):
//       out = {tag, value_off, value_len, next_off}.  Rejects the
//       high-tag-number form (unused by X.509), the indefinite length
//       (BER only), non-minimal long-form lengths (leading zero octet, or
//       long form for a length < 128; X.690 §10.1), lengths of more than
//       4 octets and content past end.  out is untouched on error.
//   x509_oid_decode(in, n, out, cap) -> words | -513
//       OBJECT IDENTIFIER content octets (X.690 §8.19) to arcs: out[0] =
//       words used (1 + arcs), out[1..] = arcs, the first subidentifier
//       split as 40*X + Y (X capped at 2).  Rejects n = 0, cap < 3, a
//       truncated last subidentifier, a non-minimal subidentifier (leading
//       0x80 octet), subidentifiers of more than 9 octets (> 63 bits) and
//       more arcs than fit in cap.
//   x509_cert_parse(der, len, c[25]) -> 0 | error
//       Certificate ::= SEQUENCE { tbsCertificate, signatureAlgorithm,
//       signatureValue } covering exactly der[0..len).  Word layout of c
//       (offsets are into der; "TLV" = tag + length + content):
//         0,1  tbsCertificate TLV offset, length (the signed bytes)
//         2    version (0 = v1, 1 = v2, 2 = v3)
//         3,4  tbsCertificate.signature AlgorithmIdentifier TLV
//         5    signature algorithm, matched on the exact DER encoding of
//              the AlgorithmIdentifier: 1 Ed25519 (RFC 8410 §3), 2/3/4
//              ecdsa-with-SHA256/384/512 (RFC 5758 §3.2, no parameters),
//              5/6/7 sha256/384/512WithRSAEncryption (RFC 4055 §5, NULL
//              parameters), 8/9/10 RSASSA-PSS with SHA-256/384/512, MGF1 of
//              the same hash and salt = hash length (RFC 4055 §3.1, the
//              CA/B Forum BR §7.1.3.2.1 encodings), 11 id-ml-dsa-65 (RFC
//              9881 §2, parameters absent), 0 anything else (e.g.
//              sha1WithRSAEncryption); the outer signatureAlgorithm must be
//              byte-identical to the TBS one (§4.1.1.2)
//         6,7  issuer Name TLV          8,9  notBefore, notAfter (Unix s)
//         10,11 subject Name TLV
//         12   key algorithm: 1 Ed25519, 2 EC P-256 (RFC 5480 §2.1.1
//              id-ecPublicKey + prime256v1), 3 rsaEncryption (RFC 3279
//              §2.3.1), 4 EC P-384 (secp384r1), 5 EC P-521 (secp521r1),
//              6 id-RSASSA-PSS key (RFC 4055 §3.1; PSS signatures only),
//              7 other named curve / parameters, 8 ML-DSA-65 (RFC 9881 §4,
//              id-ml-dsa-65 with parameters absent), 0 unknown
//         13,14 subjectPublicKey BIT STRING content after the unused-bits
//              octet (Ed25519: exactly 32 bytes; ML-DSA-65: exactly the
//              1952-byte FIPS 204 public key)
//         15,16 signatureValue BIT STRING content after the unused-bits octet
//         17   flags: 1 basicConstraints, 2 cA, 4 keyUsage, 8 extKeyUsage,
//              16 subjectAltName, 32 unrecognised critical extension
//         18   pathLenConstraint, -1 when absent
//         19   keyUsage bits as (first << 8) | second content octet:
//              digitalSignature 0x8000, keyCertSign 0x0400 (§4.2.1.3)
//         20   extKeyUsage: 1 id-kp-serverAuth, 2 anyExtendedKeyUsage,
//              4 id-kp-clientAuth
//         21,22 subjectAltName GeneralNames content offset, length
//         23,24 serialNumber content offset, length (1..32 octets)
//       Parsing is strict DER: every SEQUENCE is consumed exactly, version
//       is explicit only for v2/v3 (DEFAULT v1 omitted), BOOLEAN TRUE is
//       0xFF and an explicit FALSE (DEFAULT) is rejected, extensions only
//       in v3 and at least one, uniqueIDs not in v1, known extensions
//       (basicConstraints, keyUsage, extKeyUsage, subjectAltName) at most
//       once, every OID well formed, validity times UTCTime with seconds
//       (13 octets) or GeneralizedTime (15 octets) via der_utctime_parse /
//       der_gentime_parse (guest/lib/parse/utctime.mlir, §4.1.2.5).
//   x509_spki(der, len, out[3]) -> 0 | error
//       out = {key_alg, key ptr into der, key_len} of a parsed certificate.
//   x509_anchor_from_der(entry[7], der, len) -> 0 | error
//       Trust anchor entry {der ptr (not copied), der_len, subject_off,
//       subject_len, key_alg, key_off, key_len}, the layout `r0-gen certs`
//       emits as @x509_trust_store.  -520 unless the key is usable for
//       x509_sig_verify: Ed25519, ML-DSA-65, a valid point on P-256/384/521
//       (ecdsa_point_valid) or an RSA modulus of 2048..4096 bits
//       (rsa_key_bits); a bad anchor is refused when it is added, not at
//       the first verification.
//   x509_sig_verify(key_alg, key, key_len, sig_alg, msg, mlen, sig, slen)
//       -> 0 | -515 | -520
//       sig_alg 1: Ed25519 (RFC 8032 §5.1.7) with a 32-byte Ed25519 key and
//       a 64-byte signature.  Otherwise msg is hashed with the algorithm's
//       SHA-2 function (FIPS 180-4) and checked with ecdsa_verify_der
//       (crypto/ecdsa.mlir, FIPS 186-5 §6.4.2) for sig_alg 2..4 and a P-256,
//       P-384 or P-521 key, rsa_pkcs1_verify (crypto/rsa.mlir, RFC 8017
//       §8.2.2) for 5..7 and an rsaEncryption key, rsa_pss_verify (§8.1.2,
//       salt = hash length) for 8..10 and an rsaEncryption or RSASSA-PSS
//       key; sig_alg 11 with an ML-DSA-65 key: ML-DSA.Verify (FIPS 204
//       Algorithm 3, crypto/mldsa.mlir) of msg itself with the empty
//       context string (RFC 9881 §3, pure ML-DSA).  An unknown algorithm, a
//       key of the wrong type, or an RSA key
//       the RSA module refuses (malformed, modulus outside 2048..4096 bits)
//       is -520; a signature that does not verify is -515.
//   x509_verify_chain(certs[n]{der, len}, n, anchors[na][7], na, host,
//       hostlen, now_s, purpose, leaf_key_out[3]) -> 0 | error
//       certs[0] is the leaf, certs[i + 1] issued certs[i].  Checks, in this
//       order (first failure returned): n in 1..8 (-513 / -521); every
//       certificate parses; per certificate i: now within [notBefore,
//       notAfter] (-514), no unrecognised critical extension (-518); leaf:
//       keyUsage (if present) has digitalSignature, extKeyUsage (if present)
//       has anyExtendedKeyUsage or the purpose's key purpose, purpose 1
//       id-kp-serverAuth (a TLS server), 2 id-kp-clientAuth (a TLS client;
//       RFC 5280 §4.2.1.12) (-518); issuers i >= 1:
//       issuer Name of i - 1 byte-equal to subject Name of i (-516),
//       basicConstraints cA (-517), keyUsage (if present) keyCertSign
//       (-518), i - 1 <= pathLenConstraint (-521); host (if hostlen > 0):
//       an IPv4 / IPv6 literal against the leaf's subjectAltName iPAddress
//       entries (RFC 9525 §6.2, byte-equal), any other name against its
//       dNSName entries, ASCII case-insensitive, a wildcard only as the
//       whole leftmost label "*." standing for exactly one non-empty
//       label, no commonName fallback (RFC 9525 §6.3; -519); the last certificate is byte-identical to an
//       anchor, or an anchor whose subject equals its issuer verifies its
//       signature (-516 if no anchor names it, otherwise the last
//       verification error); finally each certs[i] signature verifies with
//       the key of certs[i + 1].  On success leaf_key_out = {key_alg, key
//       ptr into certs[0].der, key_len}.
//       Not implemented (subset): name constraints, policies, revocation,
//       the self-issued pathLen exception, anchor validity/constraints.
//
// All scratch lives in stack frames (verify_chain: 8 parsed certificates,
// 1600 bytes, read-only once parsed; each signature verification's
// scratch in the frame of the task running it); no allocation, no global
// state.
// Complexity: parsing O(len); x509_verify_chain O(sum of lengths + n * na
// name compares) plus at most n - 1 + na signature verifications.
// Parallel verification (parallel audit A1; the shared fork rule of
// docs/SPEC.md §19.6): after the serial structural checks the anchor
// check and the n - 1 chain signatures (30 us for RSA-2048 to 200 us for
// P-384 or ML-DSA-65 each) run as one work.parallel_reduce minsi over
// their position in the serial order with grain 1; each iteration records
// its status and yields its position when it failed, so the error
// returned is the one the serial loop returned first (anchor, then
// certs[0], certs[1], ...).  Lazy splitting runs them inline on one CPU
// or a crowded deque.  Siblings are not cancelled: a failing chain is
// rare and the losers finish within one verification time.
// test_x509_chain_parallel checks the first-error order and prints the
// forked time against the same verifications one after another: on a
// host loaded to a load average of 84-130, chain A 682 / 1173 / 599 us
// serial against 653 / 1150 / 557 us (docs/SPEC.md §19.6).
module {
  llvm.func @ipa_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @ipa_is4(!llvm.ptr) -> i1
  // AlgorithmIdentifier TLVs (parameters absent) and OBJECT IDENTIFIER TLVs.
  llvm.mlir.global internal constant @x5_alg_ed25519("\30\05\06\03\2B\65\70") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @x5_alg_ecdsa256("\30\0A\06\08\2A\86\48\CE\3D\04\03\02") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @x5_alg_ecdsa384("\30\0A\06\08\2A\86\48\CE\3D\04\03\03") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @x5_alg_ecdsa512("\30\0A\06\08\2A\86\48\CE\3D\04\03\04") {addr_space = 0 : i32}
  // sha{256,384,512}WithRSAEncryption with NULL parameters (RFC 4055 §5).
  llvm.mlir.global internal constant @x5_alg_rsa256("\30\0D\06\09\2A\86\48\86\F7\0D\01\01\0B\05\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @x5_alg_rsa384("\30\0D\06\09\2A\86\48\86\F7\0D\01\01\0C\05\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @x5_alg_rsa512("\30\0D\06\09\2A\86\48\86\F7\0D\01\01\0D\05\00") {addr_space = 0 : i32}
  // RSASSA-PSS with SHA-256/384/512, MGF1 with the same hash, salt length
  // equal to the hash length, trailerField default: the three encodings
  // CA/Browser Forum Baseline Requirements §7.1.3.2.1 permits.
  llvm.mlir.global internal constant @x5_alg_pss256("\30\41\06\09\2A\86\48\86\F7\0D\01\01\0A\30\34\A0\0F\30\0D\06\09\60\86\48\01\65\03\04\02\01\05\00\A1\1C\30\1A\06\09\2A\86\48\86\F7\0D\01\01\08\30\0D\06\09\60\86\48\01\65\03\04\02\01\05\00\A2\03\02\01\20") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @x5_alg_pss384("\30\41\06\09\2A\86\48\86\F7\0D\01\01\0A\30\34\A0\0F\30\0D\06\09\60\86\48\01\65\03\04\02\02\05\00\A1\1C\30\1A\06\09\2A\86\48\86\F7\0D\01\01\08\30\0D\06\09\60\86\48\01\65\03\04\02\02\05\00\A2\03\02\01\30") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @x5_alg_pss512("\30\41\06\09\2A\86\48\86\F7\0D\01\01\0A\30\34\A0\0F\30\0D\06\09\60\86\48\01\65\03\04\02\03\05\00\A1\1C\30\1A\06\09\2A\86\48\86\F7\0D\01\01\08\30\0D\06\09\60\86\48\01\65\03\04\02\03\05\00\A2\03\02\01\40") {addr_space = 0 : i32}
  // id-ml-dsa-65 (2.16.840.1.101.3.4.3.18), parameters absent: both the
  // signature and the subjectPublicKeyInfo algorithm (RFC 9881 §2, §4).
  llvm.mlir.global internal constant @x5_alg_mldsa65("\30\0B\06\09\60\86\48\01\65\03\04\03\12") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @x5_oid_ecpub("\06\07\2A\86\48\CE\3D\02\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @x5_oid_p256("\06\08\2A\86\48\CE\3D\03\01\07") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @x5_oid_p384("\06\05\2B\81\04\00\22") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @x5_oid_rsa("\06\09\2A\86\48\86\F7\0D\01\01\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @x5_oid_p521("\06\05\2B\81\04\00\23") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @x5_oid_rsapss("\06\09\2A\86\48\86\F7\0D\01\01\0A") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @x5_oid_server_auth("\06\08\2B\06\01\05\05\07\03\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @x5_oid_client_auth("\06\08\2B\06\01\05\05\07\03\02") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @x5_oid_any_eku("\06\04\55\1D\25\00") {addr_space = 0 : i32}
  // id-ce (2.5.29) extension OID TLV prefix; the fifth octet is the arc.
  llvm.mlir.global internal constant @x5_oid_ce("\06\03\55\1D") {addr_space = 0 : i32}

  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @der_utctime_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @der_gentime_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @sha256_digest(!llvm.ptr, !llvm.ptr, i64)
  func.func private @ed25519_verify(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @sha384_digest(!llvm.ptr, !llvm.ptr, i64)
  func.func private @sha512_digest(!llvm.ptr, !llvm.ptr, i64)
  func.func private @ecdsa_verify_der(i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @rsa_pkcs1_verify(!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @rsa_pss_verify(!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  func.func private @ecdsa_point_valid(i64, !llvm.ptr, i64) -> i64
  func.func private @rsa_key_bits(!llvm.ptr, i64) -> i64
  func.func private @mldsa65_verify(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64

  func.func private @x5_byte(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    %w = arith.extui %b : i8 to i64
    return %w : i64
  }

  func.func private @x5_get(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @x5_set(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q : i64, !llvm.ptr
    return
  }

  func.func private @x5_or(%p: !llvm.ptr, %i: i64, %v: i64) {
    %o = func.call @x5_get(%p, %i) : (!llvm.ptr, i64) -> i64
    %n = arith.ori %o, %v : i64
    func.call @x5_set(%p, %i, %n) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func private @x5_at(%p: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %q : !llvm.ptr
  }

  // a[0..an) == b[0..bn).
  func.func private @x5_eq(%a: !llvm.ptr, %an: i64, %b: !llvm.ptr, %bn: i64) -> i1 {
    %z = arith.constant 0 : i32
    %f = arith.constant false
    %same = arith.cmpi eq, %an, %bn : i64
    cf.cond_br %same, ^cmp, ^no
  ^cmp:
    %d = llvm.call @memcmp(%a, %b, %an) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %e = arith.cmpi eq, %d, %z : i32
    return %e : i1
  ^no:
    return %f : i1
  }

  // der[off..end) equals the constant g[0..glen).
  func.func private @x5_is(%der: !llvm.ptr, %off: i64, %end: i64, %g: !llvm.ptr, %glen: i64) -> i1 {
    %p = func.call @x5_at(%der, %off) : (!llvm.ptr, i64) -> !llvm.ptr
    %n = arith.subi %end, %off : i64
    %r = func.call @x5_eq(%p, %n, %g, %glen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    return %r : i1
  }

  func.func @x509_der_tlv(%buf: !llvm.ptr, %end: i64, %off: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c31 = arith.constant 31 : i64
    %c127 = arith.constant 127 : i64
    %c128 = arith.constant 128 : i64
    %mal = arith.constant -513 : i64
    %inb = arith.cmpi ult, %off, %end : i64
    cf.cond_br %inb, ^room, ^bad
  ^room:
    %left = arith.subi %end, %off : i64
    %two = arith.cmpi uge, %left, %c2 : i64
    cf.cond_br %two, ^tag, ^bad
  ^tag:
    %tag = func.call @x5_byte(%buf, %off) : (!llvm.ptr, i64) -> i64
    %low = arith.andi %tag, %c31 : i64
    %high = arith.cmpi eq, %low, %c31 : i64
    cf.cond_br %high, ^bad, ^len
  ^len:
    %lpos = arith.addi %off, %c1 : i64
    %l0 = func.call @x5_byte(%buf, %lpos) : (!llvm.ptr, i64) -> i64
    %start = arith.addi %off, %c2 : i64
    %short = arith.cmpi ult, %l0, %c128 : i64
    cf.cond_br %short, ^fin(%l0, %start : i64, i64), ^long
  ^long:
    %nb = arith.andi %l0, %c127 : i64
    %nb1 = arith.cmpi uge, %nb, %c1 : i64
    %nb4 = arith.cmpi ule, %nb, %c4 : i64
    %avail = arith.subi %end, %start : i64
    %fits = arith.cmpi ule, %nb, %avail : i64
    %k1 = arith.andi %nb1, %nb4 : i1
    %k2 = arith.andi %k1, %fits : i1
    cf.cond_br %k2, ^lead, ^bad
  ^lead:
    %first = func.call @x5_byte(%buf, %start) : (!llvm.ptr, i64) -> i64
    %nz = arith.cmpi ne, %first, %c0 : i64
    cf.cond_br %nz, ^acc, ^bad
  ^acc:
    %v = scf.for %k = %c0 to %nb step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %q = arith.addi %start, %k : i64
      %b = func.call @x5_byte(%buf, %q) : (!llvm.ptr, i64) -> i64
      %s = arith.shli %a, %c8 : i64
      %a1 = arith.ori %s, %b : i64
      scf.yield %a1 : i64
    }
    %vo = arith.addi %start, %nb : i64
    %minimal = arith.cmpi uge, %v, %c128 : i64
    cf.cond_br %minimal, ^fin(%v, %vo : i64, i64), ^bad
  ^fin(%vl: i64, %voff: i64):
    %rem = arith.subi %end, %voff : i64
    %vfit = arith.cmpi ule, %vl, %rem : i64
    cf.cond_br %vfit, ^ok, ^bad
  ^ok:
    %next = arith.addi %voff, %vl : i64
    func.call @x5_set(%out, %c0, %tag) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_set(%out, %c1, %voff) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_set(%out, %c2, %vl) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_set(%out, %c3, %next) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  ^bad:
    return %mal : i64
  }

  // x509_der_tlv plus a tag check.
  func.func private @x5_expect(%der: !llvm.ptr, %end: i64, %off: i64, %tag: i64, %t: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %mal = arith.constant -513 : i64
    %rc = func.call @x509_der_tlv(%der, %end, %off, %t) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %ok, ^tag, ^bad
  ^tag:
    %got = func.call @x5_get(%t, %c0) : (!llvm.ptr, i64) -> i64
    %same = arith.cmpi eq, %got, %tag : i64
    cf.cond_br %same, ^good, ^bad
  ^good:
    return %c0 : i64
  ^bad:
    return %mal : i64
  }

  func.func @x509_oid_decode(%in: !llvm.ptr, %n: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c40 = arith.constant 40 : i64
    %c127 = arith.constant 127 : i64
    %c128 = arith.constant 128 : i64
    %mal = arith.constant -513 : i64
    %nok = arith.cmpi ugt, %n, %c0 : i64
    %cok = arith.cmpi sge, %cap, %c3 : i64
    %ok = arith.andi %nok, %cok : i1
    cf.cond_br %ok, ^sub(%c0, %c1 : i64, i64), ^bad
  ^sub(%i: i64, %w: i64):
    %more = arith.cmpi ult, %i, %n : i64
    cf.cond_br %more, ^start, ^done
  ^start:
    %b0 = func.call @x5_byte(%in, %i) : (!llvm.ptr, i64) -> i64
    %pad = arith.cmpi eq, %b0, %c128 : i64
    cf.cond_br %pad, ^bad, ^grp(%i, %c0, %c0 : i64, i64, i64)
  ^grp(%j: i64, %acc: i64, %g: i64):
    %inb = arith.cmpi ult, %j, %n : i64
    %g1 = arith.addi %g, %c1 : i64
    %gok = arith.cmpi ule, %g1, %c9 : i64
    %go = arith.andi %inb, %gok : i1
    cf.cond_br %go, ^octet, ^bad
  ^octet:
    %b = func.call @x5_byte(%in, %j) : (!llvm.ptr, i64) -> i64
    %bits = arith.andi %b, %c127 : i64
    %sh = arith.shli %acc, %c7 : i64
    %acc1 = arith.ori %sh, %bits : i64
    %j1 = arith.addi %j, %c1 : i64
    %cont = arith.cmpi uge, %b, %c128 : i64
    cf.cond_br %cont, ^grp(%j1, %acc1, %g1 : i64, i64, i64), ^emit(%j1, %acc1 : i64, i64)
  ^emit(%e: i64, %v: i64):
    %isfirst = arith.cmpi eq, %w, %c1 : i64
    cf.cond_br %isfirst, ^first, ^arc
  ^first:
    %q = arith.divui %v, %c40 : i64
    %big = arith.cmpi ugt, %q, %c2 : i64
    %x = arith.select %big, %c2, %q : i64
    %x40 = arith.muli %x, %c40 : i64
    %y = arith.subi %v, %x40 : i64
    func.call @x5_set(%out, %c1, %x) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_set(%out, %c2, %y) : (!llvm.ptr, i64, i64) -> ()
    cf.br ^sub(%e, %c3 : i64, i64)
  ^arc:
    %fit = arith.cmpi slt, %w, %cap : i64
    cf.cond_br %fit, ^store, ^bad
  ^store:
    func.call @x5_set(%out, %w, %v) : (!llvm.ptr, i64, i64) -> ()
    %w1 = arith.addi %w, %c1 : i64
    cf.br ^sub(%e, %w1 : i64, i64)
  ^done:
    func.call @x5_set(%out, %c0, %w) : (!llvm.ptr, i64, i64) -> ()
    return %w : i64
  ^bad:
    return %mal : i64
  }

  // OBJECT IDENTIFIER TLV at der[off] inside der[0..end) with well-formed
  // content; t receives the TLV header.
  func.func private @x5_oid_at(%der: !llvm.ptr, %end: i64, %off: i64, %t: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c24 = arith.constant 24 : i64
    %mal = arith.constant -513 : i64
    %arcs = llvm.alloca %c24 x i64 : (i64) -> !llvm.ptr
    %rc = func.call @x5_expect(%der, %end, %off, %c6, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %ok, ^dec, ^bad
  ^dec:
    %v = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %l = func.call @x5_get(%t, %c2) : (!llvm.ptr, i64) -> i64
    %p = func.call @x5_at(%der, %v) : (!llvm.ptr, i64) -> !llvm.ptr
    %w = func.call @x509_oid_decode(%p, %l, %arcs, %c24) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %wok = arith.cmpi sgt, %w, %c0 : i64
    cf.cond_br %wok, ^good, ^bad
  ^good:
    return %c0 : i64
  ^bad:
    return %mal : i64
  }

  // AlgorithmIdentifier ::= SEQUENCE { algorithm OID, parameters ANY
  // OPTIONAL } at der[off]; o = {OID TLV offset, OID TLV end}.  Returns the
  // offset after the SEQUENCE or -513.
  func.func private @x5_algid(%der: !llvm.ptr, %end: i64, %off: i64, %o: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c48 = arith.constant 48 : i64
    %mal = arith.constant -513 : i64
    %t = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %rc = func.call @x5_expect(%der, %end, %off, %c48, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %ok, ^oid, ^bad
  ^oid:
    %ae = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %ao = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %rc2 = func.call @x5_oid_at(%der, %ae, %ao, %t) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ok2 = arith.cmpi eq, %rc2, %c0 : i64
    cf.cond_br %ok2, ^params, ^bad
  ^params:
    %oe = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    func.call @x5_set(%o, %c0, %ao) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_set(%o, %c1, %oe) : (!llvm.ptr, i64, i64) -> ()
    %has = arith.cmpi ult, %oe, %ae : i64
    cf.cond_br %has, ^one, ^done
  ^one:
    %rc3 = func.call @x509_der_tlv(%der, %ae, %oe, %t) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ok3 = arith.cmpi eq, %rc3, %c0 : i64
    cf.cond_br %ok3, ^whole, ^bad
  ^whole:
    %pe = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %all = arith.cmpi eq, %pe, %ae : i64
    cf.cond_br %all, ^done, ^bad
  ^done:
    return %ae : i64
  ^bad:
    return %mal : i64
  }

  // Signature algorithm id of the AlgorithmIdentifier TLV der[off..end)
  // (table in the header), 0 when it is not one of the exact encodings.
  func.func private @x5_sigalg_id(%der: !llvm.ptr, %off: i64, %end: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %c12 = arith.constant 12 : i64
    %c15 = arith.constant 15 : i64
    %c67 = arith.constant 67 : i64
    %g1 = llvm.mlir.addressof @x5_alg_ed25519 : !llvm.ptr
    %g2 = llvm.mlir.addressof @x5_alg_ecdsa256 : !llvm.ptr
    %g3 = llvm.mlir.addressof @x5_alg_ecdsa384 : !llvm.ptr
    %g4 = llvm.mlir.addressof @x5_alg_ecdsa512 : !llvm.ptr
    %g5 = llvm.mlir.addressof @x5_alg_rsa256 : !llvm.ptr
    %g6 = llvm.mlir.addressof @x5_alg_rsa384 : !llvm.ptr
    %g7 = llvm.mlir.addressof @x5_alg_rsa512 : !llvm.ptr
    %g8 = llvm.mlir.addressof @x5_alg_pss256 : !llvm.ptr
    %g9 = llvm.mlir.addressof @x5_alg_pss384 : !llvm.ptr
    %g10 = llvm.mlir.addressof @x5_alg_pss512 : !llvm.ptr
    %m1 = func.call @x5_is(%der, %off, %end, %g1, %c7) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %m2 = func.call @x5_is(%der, %off, %end, %g2, %c12) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %m3 = func.call @x5_is(%der, %off, %end, %g3, %c12) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %m4 = func.call @x5_is(%der, %off, %end, %g4, %c12) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %m5 = func.call @x5_is(%der, %off, %end, %g5, %c15) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %m6 = func.call @x5_is(%der, %off, %end, %g6, %c15) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %m7 = func.call @x5_is(%der, %off, %end, %g7, %c15) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %m8 = func.call @x5_is(%der, %off, %end, %g8, %c67) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %m9 = func.call @x5_is(%der, %off, %end, %g9, %c67) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %m10 = func.call @x5_is(%der, %off, %end, %g10, %c67) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %g11 = llvm.mlir.addressof @x5_alg_mldsa65 : !llvm.ptr
    %c13 = arith.constant 13 : i64
    %m11 = func.call @x5_is(%der, %off, %end, %g11, %c13) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %i1 = arith.constant 1 : i64
    %i2 = arith.constant 2 : i64
    %i3 = arith.constant 3 : i64
    %i4 = arith.constant 4 : i64
    %i5 = arith.constant 5 : i64
    %i6 = arith.constant 6 : i64
    %i7 = arith.constant 7 : i64
    %i8 = arith.constant 8 : i64
    %i9 = arith.constant 9 : i64
    %i10 = arith.constant 10 : i64
    %i11 = arith.constant 11 : i64
    %r11 = arith.select %m11, %i11, %c0 : i64
    %r10 = arith.select %m10, %i10, %r11 : i64
    %r9 = arith.select %m9, %i9, %r10 : i64
    %r8 = arith.select %m8, %i8, %r9 : i64
    %r7 = arith.select %m7, %i7, %r8 : i64
    %r6 = arith.select %m6, %i6, %r7 : i64
    %r5 = arith.select %m5, %i5, %r6 : i64
    %r4 = arith.select %m4, %i4, %r5 : i64
    %r3 = arith.select %m3, %i3, %r4 : i64
    %r2 = arith.select %m2, %i2, %r3 : i64
    %r = arith.select %m1, %i1, %r2 : i64
    return %r : i64
  }

  // Time ::= CHOICE { UTCTime, GeneralizedTime } at der[off]; stores Unix
  // seconds to *dst and returns the next offset, or -513.
  func.func private @x5_time(%der: !llvm.ptr, %end: i64, %off: i64, %dst: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %c15 = arith.constant 15 : i64
    %c23 = arith.constant 23 : i64
    %c24 = arith.constant 24 : i64
    %mal = arith.constant -513 : i64
    %t = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %tm = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
    %rc = func.call @x509_der_tlv(%der, %end, %off, %t) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %ok, ^kind, ^bad
  ^kind:
    %tag = func.call @x5_get(%t, %c0) : (!llvm.ptr, i64) -> i64
    %v = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %l = func.call @x5_get(%t, %c2) : (!llvm.ptr, i64) -> i64
    %p = func.call @x5_at(%der, %v) : (!llvm.ptr, i64) -> !llvm.ptr
    %isu = arith.cmpi eq, %tag, %c23 : i64
    %l13 = arith.cmpi eq, %l, %c13 : i64
    %utc = arith.andi %isu, %l13 : i1
    %isg = arith.cmpi eq, %tag, %c24 : i64
    %l15 = arith.cmpi eq, %l, %c15 : i64
    %gen = arith.andi %isg, %l15 : i1
    cf.cond_br %utc, ^u, ^g0
  ^u:
    %ru = llvm.call @der_utctime_parse(%p, %l, %tm) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    cf.br ^chk(%ru : i64)
  ^g0:
    cf.cond_br %gen, ^g, ^bad
  ^g:
    %rg = llvm.call @der_gentime_parse(%p, %l, %tm) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    cf.br ^chk(%rg : i64)
  ^chk(%r: i64):
    %good = arith.cmpi eq, %r, %c7 : i64
    cf.cond_br %good, ^store, ^bad
  ^store:
    %secs = func.call @x5_get(%tm, %c6) : (!llvm.ptr, i64) -> i64
    llvm.store %secs, %dst : i64, !llvm.ptr
    %next = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    return %next : i64
  ^bad:
    return %mal : i64
  }

  // SubjectPublicKeyInfo ::= SEQUENCE { algorithm AlgorithmIdentifier,
  // subjectPublicKey BIT STRING } at der[off]; fills c[12..14] and returns
  // the next offset, or -513.
  func.func private @x5_spki(%der: !llvm.ptr, %end: i64, %off: i64, %c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %mal = arith.constant -513 : i64
    %t = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %o = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %rc = func.call @x5_expect(%der, %end, %off, %c48, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %ok, ^alg, ^bad
  ^alg:
    %se = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %q = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %ae = func.call @x5_algid(%der, %se, %q, %o) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %aok = arith.cmpi sge, %ae, %c0 : i64
    cf.cond_br %aok, ^classify, ^bad
  ^classify:
    %oo = func.call @x5_get(%o, %c0) : (!llvm.ptr, i64) -> i64
    %oe = func.call @x5_get(%o, %c1) : (!llvm.ptr, i64) -> i64
    %ged = llvm.mlir.addressof @x5_alg_ed25519 : !llvm.ptr
    %grsa = llvm.mlir.addressof @x5_oid_rsa : !llvm.ptr
    %gec = llvm.mlir.addressof @x5_oid_ecpub : !llvm.ptr
    %g256 = llvm.mlir.addressof @x5_oid_p256 : !llvm.ptr
    %g384 = llvm.mlir.addressof @x5_oid_p384 : !llvm.ptr
    %ed = func.call @x5_is(%der, %q, %ae, %ged, %c7) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %rsa = func.call @x5_is(%der, %oo, %oe, %grsa, %c11) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %ec = func.call @x5_is(%der, %oo, %oe, %gec, %c9) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %p256 = func.call @x5_is(%der, %oe, %ae, %g256, %c10) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %p384 = func.call @x5_is(%der, %oe, %ae, %g384, %c7) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %g521 = llvm.mlir.addressof @x5_oid_p521 : !llvm.ptr
    %gpss = llvm.mlir.addressof @x5_oid_rsapss : !llvm.ptr
    %p521 = func.call @x5_is(%der, %oe, %ae, %g521, %c7) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %pss = func.call @x5_is(%der, %oo, %oe, %gpss, %c11) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %gml = llvm.mlir.addressof @x5_alg_mldsa65 : !llvm.ptr
    %ml = func.call @x5_is(%der, %q, %ae, %gml, %c13) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %c6k = arith.constant 6 : i64
    %c7k = arith.constant 7 : i64
    %c8k = arith.constant 8 : i64
    %e0 = arith.select %p521, %c5, %c7k : i64
    %e1 = arith.select %p384, %c4, %e0 : i64
    %eid = arith.select %p256, %c2, %e1 : i64
    %a0 = arith.select %ec, %eid, %c0 : i64
    %a1 = arith.select %pss, %c6k, %a0 : i64
    %a2 = arith.select %rsa, %c3, %a1 : i64
    %a3 = arith.select %ml, %c8k, %a2 : i64
    %alg = arith.select %ed, %c1, %a3 : i64
    %rb = func.call @x5_expect(%der, %se, %ae, %c3, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %bok = arith.cmpi eq, %rb, %c0 : i64
    cf.cond_br %bok, ^bits, ^bad
  ^bits:
    %be = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %bv = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %bl = func.call @x5_get(%t, %c2) : (!llvm.ptr, i64) -> i64
    %whole = arith.cmpi eq, %be, %se : i64
    %nonempty = arith.cmpi uge, %bl, %c1 : i64
    %k = arith.andi %whole, %nonempty : i1
    cf.cond_br %k, ^unused, ^bad
  ^unused:
    %ub = func.call @x5_byte(%der, %bv) : (!llvm.ptr, i64) -> i64
    %klen = arith.subi %bl, %c1 : i64
    %koff = arith.addi %bv, %c1 : i64
    %u0 = arith.cmpi eq, %ub, %c0 : i64
    // Fixed key sizes: Ed25519 32 bytes, ML-DSA-65 1952 bytes.
    %ised = arith.cmpi eq, %alg, %c1 : i64
    %isml = arith.cmpi eq, %alg, %c8k : i64
    %c1952 = arith.constant 1952 : i64
    %want = arith.select %ised, %c32, %c1952 : i64
    %fixed = arith.ori %ised, %isml : i1
    %lw = arith.cmpi eq, %klen, %want : i64
    %true = arith.constant true
    %notw = arith.xori %lw, %true : i1
    %wrong = arith.andi %fixed, %notw : i1
    %okl = arith.xori %wrong, %true : i1
    %good = arith.andi %u0, %okl : i1
    cf.cond_br %good, ^store, ^bad
  ^store:
    func.call @x5_set(%c, %c12, %alg) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_set(%c, %c13, %koff) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_set(%c, %c14, %klen) : (!llvm.ptr, i64, i64) -> ()
    return %se : i64
  ^bad:
    return %mal : i64
  }

  // BasicConstraints ::= SEQUENCE { cA BOOLEAN DEFAULT FALSE,
  // pathLenConstraint INTEGER (0..MAX) OPTIONAL } (§4.2.1.9).
  func.func private @x5_ext_bc(%der: !llvm.ptr, %vo: i64, %ve: i64, %c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c48 = arith.constant 48 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %cm1 = arith.constant -1 : i64
    %mal = arith.constant -513 : i64
    %t = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %rc = func.call @x5_expect(%der, %ve, %vo, %c48, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %ok, ^seq, ^bad
  ^seq:
    %se = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %q = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %whole = arith.cmpi eq, %se, %ve : i64
    cf.cond_br %whole, ^ca0, ^bad
  ^ca0:
    %hasca = arith.cmpi ult, %q, %se : i64
    cf.cond_br %hasca, ^ca1, ^pl(%q, %c0 : i64, i64)
  ^ca1:
    %b = func.call @x5_byte(%der, %q) : (!llvm.ptr, i64) -> i64
    %isb = arith.cmpi eq, %b, %c1 : i64
    cf.cond_br %isb, ^ca2, ^pl(%q, %c0 : i64, i64)
  ^ca2:
    %rb = func.call @x5_expect(%der, %se, %q, %c1, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %bok = arith.cmpi eq, %rb, %c0 : i64
    cf.cond_br %bok, ^ca3, ^bad
  ^ca3:
    %bl = func.call @x5_get(%t, %c2) : (!llvm.ptr, i64) -> i64
    %bv = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %bn = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %l1 = arith.cmpi eq, %bl, %c1 : i64
    cf.cond_br %l1, ^ca4, ^bad
  ^ca4:
    %val = func.call @x5_byte(%der, %bv) : (!llvm.ptr, i64) -> i64
    %true = arith.cmpi eq, %val, %c255 : i64
    cf.cond_br %true, ^pl(%bn, %c2 : i64, i64), ^bad
  ^pl(%p: i64, %ca: i64):
    %haspl = arith.cmpi ult, %p, %se : i64
    cf.cond_br %haspl, ^int, ^done(%p, %ca, %cm1 : i64, i64, i64)
  ^int:
    %c2tag = arith.constant 2 : i64
    %ri = func.call @x5_expect(%der, %se, %p, %c2tag, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %iok = arith.cmpi eq, %ri, %c0 : i64
    cf.cond_br %iok, ^int2, ^bad
  ^int2:
    %iv = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %il = func.call @x5_get(%t, %c2) : (!llvm.ptr, i64) -> i64
    %in = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %lmin = arith.cmpi uge, %il, %c1 : i64
    %lmax = arith.cmpi ule, %il, %c4 : i64
    %lok = arith.andi %lmin, %lmax : i1
    cf.cond_br %lok, ^int3, ^bad
  ^int3:
    // Non-negative (top bit clear) and minimal (no redundant 0x00 lead).
    %b0 = func.call @x5_byte(%der, %iv) : (!llvm.ptr, i64) -> i64
    %two = arith.cmpi uge, %il, %c2 : i64
    %iv1 = arith.addi %iv, %c1 : i64
    %pos1 = arith.select %two, %iv1, %iv : i64
    %b1 = func.call @x5_byte(%der, %pos1) : (!llvm.ptr, i64) -> i64
    %nonneg = arith.cmpi ult, %b0, %c128 : i64
    %one = arith.cmpi eq, %il, %c1 : i64
    %lead = arith.cmpi ne, %b0, %c0 : i64
    %needed = arith.cmpi uge, %b1, %c128 : i64
    %m1 = arith.ori %one, %lead : i1
    %minimal = arith.ori %m1, %needed : i1
    %iok2 = arith.andi %nonneg, %minimal : i1
    %v = scf.for %k = %c0 to %il step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %pk = arith.addi %iv, %k : i64
      %bk = func.call @x5_byte(%der, %pk) : (!llvm.ptr, i64) -> i64
      %s = arith.shli %a, %c8 : i64
      %a1 = arith.ori %s, %bk : i64
      scf.yield %a1 : i64
    }
    cf.cond_br %iok2, ^done(%in, %ca, %v : i64, i64, i64), ^bad
  ^done(%e: i64, %cab: i64, %pl: i64):
    %end = arith.cmpi eq, %e, %se : i64
    cf.cond_br %end, ^store, ^bad
  ^store:
    %fl = arith.ori %cab, %c1 : i64
    func.call @x5_or(%c, %c17, %fl) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_set(%c, %c18, %pl) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  ^bad:
    return %mal : i64
  }

  // KeyUsage ::= BIT STRING (§4.2.1.3), DER named-bit encoding: 1 or 2
  // content octets after the unused-bits octet, trailing zero bits removed.
  func.func private @x5_ext_ku(%der: !llvm.ptr, %vo: i64, %ve: i64, %c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c17 = arith.constant 17 : i64
    %c19 = arith.constant 19 : i64
    %mal = arith.constant -513 : i64
    %t = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %rc = func.call @x5_expect(%der, %ve, %vo, %c3, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %ok, ^len, ^bad
  ^len:
    %e = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %v = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %n = func.call @x5_get(%t, %c2) : (!llvm.ptr, i64) -> i64
    %whole = arith.cmpi eq, %e, %ve : i64
    %nmin = arith.cmpi uge, %n, %c2 : i64
    %nmax = arith.cmpi ule, %n, %c3 : i64
    %k1 = arith.andi %whole, %nmin : i1
    %k2 = arith.andi %k1, %nmax : i1
    cf.cond_br %k2, ^bits, ^bad
  ^bits:
    %ub = func.call @x5_byte(%der, %v) : (!llvm.ptr, i64) -> i64
    %v1 = arith.addi %v, %c1 : i64
    %b1 = func.call @x5_byte(%der, %v1) : (!llvm.ptr, i64) -> i64
    %lpos0 = arith.addi %v, %n : i64
    %lpos = arith.subi %lpos0, %c1 : i64
    %last = func.call @x5_byte(%der, %lpos) : (!llvm.ptr, i64) -> i64
    %is3 = arith.cmpi eq, %n, %c3 : i64
    %b2 = arith.select %is3, %last, %c0 : i64
    %ubok = arith.cmpi ult, %ub, %c8 : i64
    %one = arith.shli %c1, %ub : i64
    %mask = arith.subi %one, %c1 : i64
    %pad = arith.andi %last, %mask : i64
    %padz = arith.cmpi eq, %pad, %c0 : i64
    // X.690 §11.2.2: trailing zero bits are removed, so the last used bit
    // is set and the unused-bits count is exactly the trailing zero count.
    %lastbit = arith.shrui %last, %ub : i64
    %lb = arith.andi %lastbit, %c1 : i64
    %lastset = arith.cmpi eq, %lb, %c1 : i64
    %g1 = arith.andi %ubok, %padz : i1
    %good = arith.andi %g1, %lastset : i1
    cf.cond_br %good, ^store, ^bad
  ^store:
    %hi = arith.shli %b1, %c8 : i64
    %ku = arith.ori %hi, %b2 : i64
    func.call @x5_set(%c, %c19, %ku) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_or(%c, %c17, %c4) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  ^bad:
    return %mal : i64
  }

  // ExtKeyUsageSyntax ::= SEQUENCE SIZE (1..MAX) OF KeyPurposeId (§4.2.1.12).
  func.func private @x5_ext_eku(%der: !llvm.ptr, %vo: i64, %ve: i64, %c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c17 = arith.constant 17 : i64
    %c20 = arith.constant 20 : i64
    %c48 = arith.constant 48 : i64
    %mal = arith.constant -513 : i64
    %gsa = llvm.mlir.addressof @x5_oid_server_auth : !llvm.ptr
    %gany = llvm.mlir.addressof @x5_oid_any_eku : !llvm.ptr
    %gca = llvm.mlir.addressof @x5_oid_client_auth : !llvm.ptr
    %t = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %rc = func.call @x5_expect(%der, %ve, %vo, %c48, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %ok, ^seq, ^bad
  ^seq:
    %e = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %q0 = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %n = func.call @x5_get(%t, %c2) : (!llvm.ptr, i64) -> i64
    %whole = arith.cmpi eq, %e, %ve : i64
    %nonempty = arith.cmpi ugt, %n, %c0 : i64
    %k = arith.andi %whole, %nonempty : i1
    cf.cond_br %k, ^loop(%q0, %c0 : i64, i64), ^bad
  ^loop(%q: i64, %bits: i64):
    %more = arith.cmpi ult, %q, %ve : i64
    cf.cond_br %more, ^item, ^done
  ^item:
    %ro = func.call @x5_oid_at(%der, %ve, %q, %t) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ook = arith.cmpi eq, %ro, %c0 : i64
    cf.cond_br %ook, ^match, ^bad
  ^match:
    %qe = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %sa = func.call @x5_is(%der, %q, %qe, %gsa, %c10) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %any = func.call @x5_is(%der, %q, %qe, %gany, %c6) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %ca = func.call @x5_is(%der, %q, %qe, %gca, %c10) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    %sab = arith.select %sa, %c1, %c0 : i64
    %anyb = arith.select %any, %c2, %c0 : i64
    %cab = arith.select %ca, %c4, %c0 : i64
    %b1 = arith.ori %bits, %sab : i64
    %b0 = arith.ori %b1, %anyb : i64
    %b2 = arith.ori %b0, %cab : i64
    cf.br ^loop(%qe, %b2 : i64, i64)
  ^done:
    func.call @x5_set(%c, %c20, %bits) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_or(%c, %c17, %c8) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  ^bad:
    return %mal : i64
  }

  // GeneralNames ::= SEQUENCE SIZE (1..MAX) OF GeneralName (§4.2.1.6);
  // each GeneralName must be a well-formed TLV, matched later by tag.
  func.func private @x5_ext_san(%der: !llvm.ptr, %vo: i64, %ve: i64, %c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c21 = arith.constant 21 : i64
    %c22 = arith.constant 22 : i64
    %c48 = arith.constant 48 : i64
    %mal = arith.constant -513 : i64
    %t = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %rc = func.call @x5_expect(%der, %ve, %vo, %c48, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %ok, ^seq, ^bad
  ^seq:
    %e = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %q0 = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %n = func.call @x5_get(%t, %c2) : (!llvm.ptr, i64) -> i64
    %whole = arith.cmpi eq, %e, %ve : i64
    %nonempty = arith.cmpi ugt, %n, %c0 : i64
    %k = arith.andi %whole, %nonempty : i1
    cf.cond_br %k, ^loop(%q0 : i64), ^bad
  ^loop(%q: i64):
    %more = arith.cmpi ult, %q, %ve : i64
    cf.cond_br %more, ^item, ^done
  ^item:
    %ri = func.call @x509_der_tlv(%der, %ve, %q, %t) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %iok = arith.cmpi eq, %ri, %c0 : i64
    %qn = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    cf.cond_br %iok, ^loop(%qn : i64), ^bad
  ^done:
    func.call @x5_set(%c, %c21, %q0) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_set(%c, %c22, %n) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_or(%c, %c17, %c16) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  ^bad:
    return %mal : i64
  }

  // Extension ::= SEQUENCE { extnID OID, critical BOOLEAN DEFAULT FALSE,
  // extnValue OCTET STRING } at der[off] (§4.1.2.9, §4.2).  Returns the
  // next offset or -513.
  func.func private @x5_ext(%der: !llvm.ptr, %end: i64, %off: i64, %c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c19 = arith.constant 19 : i64
    %c32 = arith.constant 32 : i64
    %c37 = arith.constant 37 : i64
    %c48 = arith.constant 48 : i64
    %c255 = arith.constant 255 : i64
    %cm1 = arith.constant -1 : i64
    %mal = arith.constant -513 : i64
    %gce = llvm.mlir.addressof @x5_oid_ce : !llvm.ptr
    %t = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %rc = func.call @x5_expect(%der, %end, %off, %c48, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %ok, ^oid, ^bad
  ^oid:
    %xe = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %oo = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %ro = func.call @x5_oid_at(%der, %xe, %oo, %t) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ook = arith.cmpi eq, %ro, %c0 : i64
    cf.cond_br %ook, ^id, ^bad
  ^id:
    %oe = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %olen = arith.subi %oe, %oo : i64
    %is5 = arith.cmpi eq, %olen, %c5 : i64
    cf.cond_br %is5, ^ce, ^crit(%cm1 : i64)
  ^ce:
    %po = func.call @x5_at(%der, %oo) : (!llvm.ptr, i64) -> !llvm.ptr
    %pre = func.call @x5_eq(%po, %c4, %gce, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %o4 = arith.addi %oo, %c4 : i64
    %arc = func.call @x5_byte(%der, %o4) : (!llvm.ptr, i64) -> i64
    %idv = arith.select %pre, %arc, %cm1 : i64
    cf.br ^crit(%idv : i64)
  ^crit(%id: i64):
    %hasb = arith.cmpi ult, %oe, %xe : i64
    cf.cond_br %hasb, ^crit1, ^val(%oe, %c0 : i64, i64)
  ^crit1:
    %b = func.call @x5_byte(%der, %oe) : (!llvm.ptr, i64) -> i64
    %isb = arith.cmpi eq, %b, %c1 : i64
    cf.cond_br %isb, ^crit2, ^val(%oe, %c0 : i64, i64)
  ^crit2:
    %rb = func.call @x5_expect(%der, %xe, %oe, %c1, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %bok = arith.cmpi eq, %rb, %c0 : i64
    cf.cond_br %bok, ^crit3, ^bad
  ^crit3:
    %bv = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %bl = func.call @x5_get(%t, %c2) : (!llvm.ptr, i64) -> i64
    %bn = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %l1 = arith.cmpi eq, %bl, %c1 : i64
    cf.cond_br %l1, ^crit4, ^bad
  ^crit4:
    // DER: DEFAULT FALSE is omitted, so an explicit value must be TRUE.
    %val = func.call @x5_byte(%der, %bv) : (!llvm.ptr, i64) -> i64
    %true = arith.cmpi eq, %val, %c255 : i64
    cf.cond_br %true, ^val(%bn, %c1 : i64, i64), ^bad
  ^val(%p: i64, %crit: i64):
    %rv = func.call @x5_expect(%der, %xe, %p, %c4, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %vok = arith.cmpi eq, %rv, %c0 : i64
    cf.cond_br %vok, ^val2, ^bad
  ^val2:
    %vo = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %ve = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %whole = arith.cmpi eq, %ve, %xe : i64
    %isbc = arith.cmpi eq, %id, %c19 : i64
    %isku = arith.cmpi eq, %id, %c15 : i64
    %iseku = arith.cmpi eq, %id, %c37 : i64
    %issan = arith.cmpi eq, %id, %c17 : i64
    %s1 = arith.select %issan, %c16, %c0 : i64
    %s2 = arith.select %iseku, %c8, %s1 : i64
    %s3 = arith.select %isku, %c4, %s2 : i64
    %bit = arith.select %isbc, %c1, %s3 : i64
    %flags = func.call @x5_get(%c, %c17) : (!llvm.ptr, i64) -> i64
    %seen = arith.andi %flags, %bit : i64
    %fresh = arith.cmpi eq, %seen, %c0 : i64
    %go = arith.andi %whole, %fresh : i1
    cf.cond_br %go, ^d1, ^bad
  ^d1:
    cf.cond_br %isbc, ^bc, ^d2
  ^d2:
    cf.cond_br %isku, ^ku, ^d3
  ^d3:
    cf.cond_br %iseku, ^eku, ^d4
  ^d4:
    cf.cond_br %issan, ^san, ^unknown
  ^bc:
    %r1 = func.call @x5_ext_bc(%der, %vo, %ve, %c) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    cf.br ^after(%r1 : i64)
  ^ku:
    %r2 = func.call @x5_ext_ku(%der, %vo, %ve, %c) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    cf.br ^after(%r2 : i64)
  ^eku:
    %r3 = func.call @x5_ext_eku(%der, %vo, %ve, %c) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    cf.br ^after(%r3 : i64)
  ^san:
    %r4 = func.call @x5_ext_san(%der, %vo, %ve, %c) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    cf.br ^after(%r4 : i64)
  ^unknown:
    %iscrit = arith.cmpi ne, %crit, %c0 : i64
    %cbit = arith.select %iscrit, %c32, %c0 : i64
    func.call @x5_or(%c, %c17, %cbit) : (!llvm.ptr, i64, i64) -> ()
    cf.br ^after(%c0 : i64)
  ^after(%r: i64):
    %fine = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %fine, ^next, ^bad
  ^next:
    return %xe : i64
  ^bad:
    return %mal : i64
  }

  // extensions [3] EXPLICIT Extensions (SEQUENCE SIZE (1..MAX) OF
  // Extension) at der[off]; returns the next offset or -513.
  func.func private @x5_exts(%der: !llvm.ptr, %end: i64, %off: i64, %c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c48 = arith.constant 48 : i64
    %c163 = arith.constant 163 : i64
    %mal = arith.constant -513 : i64
    %t = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %rc = func.call @x5_expect(%der, %end, %off, %c163, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %ok, ^seq, ^bad
  ^seq:
    %ee = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %iv = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %rs = func.call @x5_expect(%der, %ee, %iv, %c48, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %sok = arith.cmpi eq, %rs, %c0 : i64
    cf.cond_br %sok, ^seq2, ^bad
  ^seq2:
    %se = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %q0 = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %n = func.call @x5_get(%t, %c2) : (!llvm.ptr, i64) -> i64
    %whole = arith.cmpi eq, %se, %ee : i64
    %nonempty = arith.cmpi ugt, %n, %c0 : i64
    %k = arith.andi %whole, %nonempty : i1
    cf.cond_br %k, ^loop(%q0 : i64), ^bad
  ^loop(%q: i64):
    %more = arith.cmpi ult, %q, %ee : i64
    cf.cond_br %more, ^item, ^done
  ^item:
    %r = func.call @x5_ext(%der, %ee, %q, %c) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %rok = arith.cmpi sge, %r, %c0 : i64
    cf.cond_br %rok, ^loop(%r : i64), ^bad
  ^done:
    return %ee : i64
  ^bad:
    return %mal : i64
  }

  func.func @x509_cert_parse(%der: !llvm.ptr, %len: i64, %c: !llvm.ptr) -> i64 {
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
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c23 = arith.constant 23 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c129 = arith.constant 129 : i64
    %c130 = arith.constant 130 : i64
    %c160 = arith.constant 160 : i64
    %c200 = arith.constant 200 : i64
    %cm1 = arith.constant -1 : i64
    %mal = arith.constant -513 : i64
    %z8 = arith.constant 0 : i8
    %t = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %a = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %d0 = llvm.call @memset(%c, %z8, %c200) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    func.call @x5_set(%c, %c18, %cm1) : (!llvm.ptr, i64, i64) -> ()
    // Certificate ::= SEQUENCE spanning exactly der[0..len).
    %r0 = func.call @x5_expect(%der, %len, %c0, %c48, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %k0 = arith.cmpi eq, %r0, %c0 : i64
    cf.cond_br %k0, ^outer, ^bad
  ^outer:
    %cend = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %tbs0 = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %exact = arith.cmpi eq, %cend, %len : i64
    cf.cond_br %exact, ^tbs, ^bad
  ^tbs:
    %r1 = func.call @x5_expect(%der, %cend, %tbs0, %c48, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %k1 = arith.cmpi eq, %r1, %c0 : i64
    cf.cond_br %k1, ^osa, ^bad
  ^osa:
    %tbse = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %tv = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %tbsl = arith.subi %tbse, %tbs0 : i64
    func.call @x5_set(%c, %c0, %tbs0) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_set(%c, %c1, %tbsl) : (!llvm.ptr, i64, i64) -> ()
    %osae = func.call @x5_algid(%der, %cend, %tbse, %a) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %k2 = arith.cmpi sge, %osae, %c0 : i64
    cf.cond_br %k2, ^sigval, ^bad
  ^sigval:
    %r3 = func.call @x5_expect(%der, %cend, %osae, %c3, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %k3 = arith.cmpi eq, %r3, %c0 : i64
    cf.cond_br %k3, ^sigval2, ^bad
  ^sigval2:
    %be = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %bv = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %bl = func.call @x5_get(%t, %c2) : (!llvm.ptr, i64) -> i64
    %bend = arith.cmpi eq, %be, %cend : i64
    %bne = arith.cmpi uge, %bl, %c1 : i64
    %k4 = arith.andi %bend, %bne : i1
    cf.cond_br %k4, ^sigval3, ^bad
  ^sigval3:
    %ub = func.call @x5_byte(%der, %bv) : (!llvm.ptr, i64) -> i64
    %u0 = arith.cmpi eq, %ub, %c0 : i64
    %sv = arith.addi %bv, %c1 : i64
    %sl = arith.subi %bl, %c1 : i64
    func.call @x5_set(%c, %c15, %sv) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_set(%c, %c16, %sl) : (!llvm.ptr, i64, i64) -> ()
    cf.cond_br %u0, ^ver0, ^bad
  ^ver0:
    %tne = arith.cmpi ult, %tv, %tbse : i64
    cf.cond_br %tne, ^ver1, ^bad
  ^ver1:
    %vt = func.call @x5_byte(%der, %tv) : (!llvm.ptr, i64) -> i64
    %hasv = arith.cmpi eq, %vt, %c160 : i64
    cf.cond_br %hasv, ^ver2, ^serial(%tv : i64)
  ^ver2:
    %rv = func.call @x5_expect(%der, %tbse, %tv, %c160, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %kv = arith.cmpi eq, %rv, %c0 : i64
    cf.cond_br %kv, ^ver3, ^bad
  ^ver3:
    %vend = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %vin = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %rvi = func.call @x5_expect(%der, %vend, %vin, %c2, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %kvi = arith.cmpi eq, %rvi, %c0 : i64
    cf.cond_br %kvi, ^ver4, ^bad
  ^ver4:
    %vie = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %viv = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %vil = func.call @x5_get(%t, %c2) : (!llvm.ptr, i64) -> i64
    %vwhole = arith.cmpi eq, %vie, %vend : i64
    %vl1 = arith.cmpi eq, %vil, %c1 : i64
    %k5 = arith.andi %vwhole, %vl1 : i1
    cf.cond_br %k5, ^ver5, ^bad
  ^ver5:
    // v2 (1) or v3 (2); v1 is the DEFAULT and must be omitted.
    %ver = func.call @x5_byte(%der, %viv) : (!llvm.ptr, i64) -> i64
    %vlo = arith.cmpi uge, %ver, %c1 : i64
    %vhi = arith.cmpi ule, %ver, %c2 : i64
    %vok = arith.andi %vlo, %vhi : i1
    func.call @x5_set(%c, %c2, %ver) : (!llvm.ptr, i64, i64) -> ()
    cf.cond_br %vok, ^serial(%vend : i64), ^bad
  ^serial(%ps: i64):
    %rsn = func.call @x5_expect(%der, %tbse, %ps, %c2, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %ksn = arith.cmpi eq, %rsn, %c0 : i64
    cf.cond_br %ksn, ^serial2, ^bad
  ^serial2:
    %snv = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %snl = func.call @x5_get(%t, %c2) : (!llvm.ptr, i64) -> i64
    %sne = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %snlo = arith.cmpi uge, %snl, %c1 : i64
    %snhi = arith.cmpi ule, %snl, %c32 : i64
    %ksl = arith.andi %snlo, %snhi : i1
    func.call @x5_set(%c, %c23, %snv) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_set(%c, %c24, %snl) : (!llvm.ptr, i64, i64) -> ()
    cf.cond_br %ksl, ^sigalg(%sne : i64), ^bad
  ^sigalg(%pa: i64):
    %sae = func.call @x5_algid(%der, %tbse, %pa, %a) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ksa = arith.cmpi sge, %sae, %c0 : i64
    cf.cond_br %ksa, ^sigalg2, ^bad
  ^sigalg2:
    // §4.1.1.2: signatureAlgorithm MUST equal tbsCertificate.signature.
    %sal = arith.subi %sae, %pa : i64
    %osal = arith.subi %osae, %tbse : i64
    %psa = func.call @x5_at(%der, %pa) : (!llvm.ptr, i64) -> !llvm.ptr
    %posa = func.call @x5_at(%der, %tbse) : (!llvm.ptr, i64) -> !llvm.ptr
    %same = func.call @x5_eq(%psa, %sal, %posa, %osal) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %sid = func.call @x5_sigalg_id(%der, %pa, %sae) : (!llvm.ptr, i64, i64) -> i64
    func.call @x5_set(%c, %c3, %pa) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_set(%c, %c4, %sal) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_set(%c, %c5, %sid) : (!llvm.ptr, i64, i64) -> ()
    cf.cond_br %same, ^issuer(%sae : i64), ^bad
  ^issuer(%pi: i64):
    %ri = func.call @x5_expect(%der, %tbse, %pi, %c48, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %ki = arith.cmpi eq, %ri, %c0 : i64
    cf.cond_br %ki, ^issuer2, ^bad
  ^issuer2:
    %ie = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %ilv = func.call @x5_get(%t, %c2) : (!llvm.ptr, i64) -> i64
    %il = arith.subi %ie, %pi : i64
    func.call @x5_set(%c, %c6, %pi) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_set(%c, %c7, %il) : (!llvm.ptr, i64, i64) -> ()
    // §4.1.2.4: the issuer field MUST contain a non-empty name.
    %ine = arith.cmpi ugt, %ilv, %c0 : i64
    cf.cond_br %ine, ^validity(%ie : i64), ^bad
  ^validity(%pv: i64):
    %rva = func.call @x5_expect(%der, %tbse, %pv, %c48, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %kva = arith.cmpi eq, %rva, %c0 : i64
    cf.cond_br %kva, ^validity2, ^bad
  ^validity2:
    %vae = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %vav = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %pnb = llvm.getelementptr %c[8] : (!llvm.ptr) -> !llvm.ptr, i64
    %pna = llvm.getelementptr %c[9] : (!llvm.ptr) -> !llvm.ptr, i64
    %tn = func.call @x5_time(%der, %vae, %vav, %pnb) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ktn = arith.cmpi sge, %tn, %c0 : i64
    cf.cond_br %ktn, ^validity3, ^bad
  ^validity3:
    %ta = func.call @x5_time(%der, %vae, %tn, %pna) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %kta = arith.cmpi eq, %ta, %vae : i64
    cf.cond_br %kta, ^subject(%vae : i64), ^bad
  ^subject(%pj: i64):
    %rj = func.call @x5_expect(%der, %tbse, %pj, %c48, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %kj = arith.cmpi eq, %rj, %c0 : i64
    cf.cond_br %kj, ^subject2, ^bad
  ^subject2:
    %je = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %jl = arith.subi %je, %pj : i64
    func.call @x5_set(%c, %c10, %pj) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_set(%c, %c11, %jl) : (!llvm.ptr, i64, i64) -> ()
    %ke = func.call @x5_spki(%der, %tbse, %je, %c) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %kke = arith.cmpi sge, %ke, %c0 : i64
    cf.cond_br %kke, ^uid1(%ke : i64), ^bad
  ^uid1(%pu: i64):
    // issuerUniqueID [1] / subjectUniqueID [2] IMPLICIT BIT STRING: v2+.
    %more1 = arith.cmpi ult, %pu, %tbse : i64
    cf.cond_br %more1, ^uid1b, ^end(%pu : i64)
  ^uid1b:
    %u1t = func.call @x5_byte(%der, %pu) : (!llvm.ptr, i64) -> i64
    %isu1 = arith.cmpi eq, %u1t, %c129 : i64
    cf.cond_br %isu1, ^uid1c, ^uid2(%pu : i64)
  ^uid1c:
    %ru1 = func.call @x5_expect(%der, %tbse, %pu, %c129, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %u1e = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %ku1 = arith.cmpi eq, %ru1, %c0 : i64
    cf.cond_br %ku1, ^uidver(%u1e : i64), ^bad
  ^uid2(%pw: i64):
    %more2 = arith.cmpi ult, %pw, %tbse : i64
    cf.cond_br %more2, ^uid2b, ^end(%pw : i64)
  ^uid2b:
    %u2t = func.call @x5_byte(%der, %pw) : (!llvm.ptr, i64) -> i64
    %isu2 = arith.cmpi eq, %u2t, %c130 : i64
    cf.cond_br %isu2, ^uid2c, ^exts(%pw : i64)
  ^uid2c:
    %ru2 = func.call @x5_expect(%der, %tbse, %pw, %c130, %t) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %u2e = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %ku2 = arith.cmpi eq, %ru2, %c0 : i64
    %verw = func.call @x5_get(%c, %c2) : (!llvm.ptr, i64) -> i64
    %v2p = arith.cmpi uge, %verw, %c1 : i64
    %ku2v = arith.andi %ku2, %v2p : i1
    cf.cond_br %ku2v, ^exts(%u2e : i64), ^bad
  ^uidver(%pu1: i64):
    %veru = func.call @x5_get(%c, %c2) : (!llvm.ptr, i64) -> i64
    %v2u = arith.cmpi uge, %veru, %c1 : i64
    cf.cond_br %v2u, ^uid2(%pu1 : i64), ^bad
  ^exts(%px: i64):
    %more3 = arith.cmpi ult, %px, %tbse : i64
    cf.cond_br %more3, ^exts2, ^end(%px : i64)
  ^exts2:
    %verx = func.call @x5_get(%c, %c2) : (!llvm.ptr, i64) -> i64
    %v3 = arith.cmpi eq, %verx, %c2 : i64
    cf.cond_br %v3, ^exts3, ^bad
  ^exts3:
    %xe = func.call @x5_exts(%der, %tbse, %px, %c) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %kxe = arith.cmpi sge, %xe, %c0 : i64
    cf.cond_br %kxe, ^end(%xe : i64), ^bad
  ^end(%pe: i64):
    %done = arith.cmpi eq, %pe, %tbse : i64
    cf.cond_br %done, ^good, ^bad
  ^good:
    return %c0 : i64
  ^bad:
    return %mal : i64
  }

  // out[3] = {key_alg, key ptr, key_len} of the parsed certificate c.
  func.func private @x5_key_out(%der: !llvm.ptr, %c: !llvm.ptr, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %alg = func.call @x5_get(%c, %c12) : (!llvm.ptr, i64) -> i64
    %ko = func.call @x5_get(%c, %c13) : (!llvm.ptr, i64) -> i64
    %kl = func.call @x5_get(%c, %c14) : (!llvm.ptr, i64) -> i64
    %kp = func.call @x5_at(%der, %ko) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @x5_set(%out, %c0, %alg) : (!llvm.ptr, i64, i64) -> ()
    %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %kp, %o1 : !llvm.ptr, !llvm.ptr
    func.call @x5_set(%out, %c2, %kl) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func @x509_spki(%der: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c25 = arith.constant 25 : i64
    %c = llvm.alloca %c25 x i64 : (i64) -> !llvm.ptr
    %rc = func.call @x509_cert_parse(%der, %len, %c) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %ok, ^fill, ^fail
  ^fill:
    func.call @x5_key_out(%der, %c, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return %c0 : i64
  ^fail:
    return %rc : i64
  }

  // A trust anchor's key is one x509_sig_verify can use: Ed25519 or
  // ML-DSA-65 (the parser checked their fixed sizes), an EC point on its curve (SEC 1 §3.2.2.1,
  // ecdsa_point_valid), or an RSA key whose modulus has 2048..4096 bits
  // (rsa_key_bits).  Cost: O(1) field operations / one DER walk.
  func.func private @x5_key_usable(%ka: i64, %key: !llvm.ptr, %klen: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c2048 = arith.constant 2048 : i64
    %c4096 = arith.constant 4096 : i64
    %false = arith.constant false
    %true = arith.constant true
    %c8 = arith.constant 8 : i64
    %ed0 = arith.cmpi eq, %ka, %c1 : i64
    %mldsa = arith.cmpi eq, %ka, %c8 : i64
    %ed = arith.ori %ed0, %mldsa : i1
    %p256 = arith.cmpi eq, %ka, %c2 : i64
    %p384 = arith.cmpi eq, %ka, %c4 : i64
    %p521 = arith.cmpi eq, %ka, %c5 : i64
    %rsa0 = arith.cmpi eq, %ka, %c3 : i64
    %pss = arith.cmpi eq, %ka, %c6 : i64
    %rsa = arith.ori %rsa0, %pss : i1
    %e0 = arith.ori %p256, %p384 : i1
    %ec = arith.ori %e0, %p521 : i1
    %r = scf.if %ed -> (i1) {
      scf.yield %true : i1
    } else {
      %r2 = scf.if %ec -> (i1) {
        %k384 = arith.select %p384, %c2, %c3 : i64
        %curve = arith.select %p256, %c1, %k384 : i64
        %v = func.call @ecdsa_point_valid(%curve, %key, %klen) : (i64, !llvm.ptr, i64) -> i64
        %ok = arith.cmpi eq, %v, %c1 : i64
        scf.yield %ok : i1
      } else {
        %r3 = scf.if %rsa -> (i1) {
          %bits = func.call @rsa_key_bits(%key, %klen) : (!llvm.ptr, i64) -> i64
          %lo = arith.cmpi sge, %bits, %c2048 : i64
          %hi = arith.cmpi sle, %bits, %c4096 : i64
          %ok = arith.andi %lo, %hi : i1
          scf.yield %ok : i1
        } else {
          scf.yield %false : i1
        }
        scf.yield %r3 : i1
      }
      scf.yield %r2 : i1
    }
    return %r : i1
  }

  func.func @x509_anchor_from_der(%entry: !llvm.ptr, %der: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c25 = arith.constant 25 : i64
    %c = llvm.alloca %c25 x i64 : (i64) -> !llvm.ptr
    %rc = func.call @x509_cert_parse(%der, %len, %c) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %ok, ^fill, ^fail
  ^fill:
    %so = func.call @x5_get(%c, %c10) : (!llvm.ptr, i64) -> i64
    %sl = func.call @x5_get(%c, %c11) : (!llvm.ptr, i64) -> i64
    %ka = func.call @x5_get(%c, %c12) : (!llvm.ptr, i64) -> i64
    %ko = func.call @x5_get(%c, %c13) : (!llvm.ptr, i64) -> i64
    %kl = func.call @x5_get(%c, %c14) : (!llvm.ptr, i64) -> i64
    %kp = llvm.getelementptr %der[%ko] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %usable = func.call @x5_key_usable(%ka, %kp, %kl) : (i64, !llvm.ptr, i64) -> i1
    cf.cond_br %usable, ^store, ^unsupported
  ^store:
    llvm.store %der, %entry : !llvm.ptr, !llvm.ptr
    func.call @x5_set(%entry, %c1, %len) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_set(%entry, %c2, %so) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_set(%entry, %c3, %sl) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_set(%entry, %c4, %ka) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_set(%entry, %c5, %ko) : (!llvm.ptr, i64, i64) -> ()
    func.call @x5_set(%entry, %c6, %kl) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  ^unsupported:
    %eu = arith.constant -520 : i64
    return %eu : i64
  ^fail:
    return %rc : i64
  }

  func.func @x509_sig_verify(%kalg: i64, %key: !llvm.ptr, %klen: i64, %salg: i64, %msg: !llvm.ptr, %mlen: i64, %sig: !llvm.ptr, %slen: i64) -> i64 {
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
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %badsig = arith.constant -515 : i64
    %unsup = arith.constant -520 : i64
    %h = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %sed = arith.cmpi eq, %salg, %c1 : i64
    %ked = arith.cmpi eq, %kalg, %c1 : i64
    %ed = arith.andi %sed, %ked : i1
    cf.cond_br %ed, ^ed, ^pq
  ^pq:
    %c11 = arith.constant 11 : i64
    %sml = arith.cmpi eq, %salg, %c11 : i64
    %kml = arith.cmpi eq, %kalg, %c8 : i64
    %ml = arith.andi %sml, %kml : i1
    cf.cond_br %ml, ^mldsa, ^family
  ^mldsa:
    %noctx = llvm.mlir.zero : !llvm.ptr
    %rm = func.call @mldsa65_verify(%key, %msg, %mlen, %noctx, %c0, %sig, %slen) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %okm = arith.cmpi eq, %rm, %c1 : i64
    cf.cond_br %okm, ^good, ^bad
  ^ed:
    %k32 = arith.cmpi eq, %klen, %c32 : i64
    %s64 = arith.cmpi eq, %slen, %c64 : i64
    %lens = arith.andi %k32, %s64 : i1
    cf.cond_br %lens, ^edv, ^bad
  ^edv:
    %re = func.call @ed25519_verify(%sig, %msg, %mlen, %key) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %oke = arith.cmpi eq, %re, %c1 : i64
    cf.cond_br %oke, ^good, ^bad
  ^family:
    // ECDSA: sig_alg 2..4 hash SHA-256/384/512; RSA PKCS#1 v1.5: 5..7;
    // RSASSA-PSS: 8..10.  hash_id 1..3 = (sig_alg - first) + 1.
    %ge2 = arith.cmpi sge, %salg, %c2 : i64
    %le4 = arith.cmpi sle, %salg, %c4 : i64
    %isec = arith.andi %ge2, %le4 : i1
    %ge5 = arith.cmpi sge, %salg, %c5 : i64
    %le7 = arith.cmpi sle, %salg, %c7 : i64
    %ispk = arith.andi %ge5, %le7 : i1
    %ge8 = arith.cmpi sge, %salg, %c8 : i64
    %le10 = arith.cmpi sle, %salg, %c10 : i64
    %ispss = arith.andi %ge8, %le10 : i1
    %b0 = arith.select %ispss, %c8, %c0 : i64
    %b1 = arith.select %ispk, %c5, %b0 : i64
    %base = arith.select %isec, %c2, %b1 : i64
    %d = arith.subi %salg, %base : i64
    %hid = arith.addi %d, %c1 : i64
    %known = arith.cmpi ne, %base, %c0 : i64
    cf.cond_br %known, ^hash, ^unsup
  ^hash:
    %is256 = arith.cmpi eq, %hid, %c1 : i64
    %is384 = arith.cmpi eq, %hid, %c2 : i64
    scf.if %is256 {
      func.call @sha256_digest(%h, %msg, %mlen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    } else {
      scf.if %is384 {
        func.call @sha384_digest(%h, %msg, %mlen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      } else {
        func.call @sha512_digest(%h, %msg, %mlen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      }
    }
    %hl0 = arith.select %is384, %c48, %c64 : i64
    %hl = arith.select %is256, %c32, %hl0 : i64
    cf.cond_br %isec, ^ecdsa, ^rsa
  ^ecdsa:
    // Key P-256 (2), P-384 (4) or P-521 (5) = curves 1, 2, 3.
    %kp256 = arith.cmpi eq, %kalg, %c2 : i64
    %kp384 = arith.cmpi eq, %kalg, %c4 : i64
    %kp521 = arith.cmpi eq, %kalg, %c5 : i64
    %cv0 = arith.select %kp521, %c3, %c0 : i64
    %cv1 = arith.select %kp384, %c2, %cv0 : i64
    %curve = arith.select %kp256, %c1, %cv1 : i64
    %eckey = arith.cmpi ne, %curve, %c0 : i64
    cf.cond_br %eckey, ^ecv, ^unsup
  ^ecv:
    %rp = func.call @ecdsa_verify_der(%curve, %h, %hl, %sig, %slen, %key, %klen) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %okp = arith.cmpi eq, %rp, %c1 : i64
    cf.cond_br %okp, ^good, ^bad
  ^rsa:
    // rsaEncryption keys take both paddings; RSASSA-PSS keys only PSS.
    %krsa = arith.cmpi eq, %kalg, %c3 : i64
    %kpss = arith.cmpi eq, %kalg, %c6 : i64
    %pkok = arith.andi %ispk, %krsa : i1
    %anyrsa = arith.ori %krsa, %kpss : i1
    %pssok = arith.andi %ispss, %anyrsa : i1
    cf.cond_br %pkok, ^pkcs1, ^trypss
  ^pkcs1:
    %r1 = func.call @rsa_pkcs1_verify(%key, %klen, %hid, %h, %hl, %sig, %slen) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^rsaverdict(%r1 : i64)
  ^trypss:
    cf.cond_br %pssok, ^pss, ^unsup
  ^pss:
    %r2 = func.call @rsa_pss_verify(%key, %klen, %hid, %h, %hl, %sig, %slen, %hl) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    cf.br ^rsaverdict(%r2 : i64)
  ^rsaverdict(%rv: i64):
    %rok = arith.cmpi eq, %rv, %c1 : i64
    %rkey = arith.cmpi slt, %rv, %c0 : i64
    cf.cond_br %rok, ^good, ^rsafail
  ^rsafail:
    cf.cond_br %rkey, ^unsup, ^bad
  ^good:
    return %c0 : i64
  ^bad:
    return %badsig : i64
  ^unsup:
    return %unsup : i64
  }

  // Signature of the parsed certificate (sder, sc) checked with the key
  // (kalg, kp, kl).
  func.func private @x5_check_sig(%sder: !llvm.ptr, %sc: !llvm.ptr, %kalg: i64, %kp: !llvm.ptr, %kl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %to = func.call @x5_get(%sc, %c0) : (!llvm.ptr, i64) -> i64
    %tl = func.call @x5_get(%sc, %c1) : (!llvm.ptr, i64) -> i64
    %salg = func.call @x5_get(%sc, %c5) : (!llvm.ptr, i64) -> i64
    %so = func.call @x5_get(%sc, %c15) : (!llvm.ptr, i64) -> i64
    %sl = func.call @x5_get(%sc, %c16) : (!llvm.ptr, i64) -> i64
    %tp = func.call @x5_at(%sder, %to) : (!llvm.ptr, i64) -> !llvm.ptr
    %sp = func.call @x5_at(%sder, %so) : (!llvm.ptr, i64) -> !llvm.ptr
    %r = func.call @x509_sig_verify(%kalg, %kp, %kl, %salg, %tp, %tl, %sp, %sl) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // certs[i].der / certs[i].len.
  func.func private @x5_cder(%certs: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %c2 = arith.constant 2 : i64
    %w = arith.muli %i, %c2 : i64
    %q = llvm.getelementptr %certs[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p = llvm.load %q : !llvm.ptr -> !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @x5_clen(%certs: !llvm.ptr, %i: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %w = arith.muli %i, %c2 : i64
    %w1 = arith.addi %w, %c1 : i64
    %l = func.call @x5_get(%certs, %w1) : (!llvm.ptr, i64) -> i64
    return %l : i64
  }

  // Parsed certificate i in the 25-word-per-entry array pc.
  func.func private @x5_pc(%pc: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %c25 = arith.constant 25 : i64
    %w = arith.muli %i, %c25 : i64
    %q = llvm.getelementptr %pc[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %q : !llvm.ptr
  }

  // Non-signature checks of path certificate i (see header); purpose 1
  // serverAuth, 2 clientAuth selects the leaf extKeyUsage requirement.
  func.func private @x5_link(%certs: !llvm.ptr, %pc: !llvm.ptr, %i: i64, %now: i64, %purpose: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %c20 = arith.constant 20 : i64
    %c32 = arith.constant 32 : i64
    %ds = arith.constant 32768 : i64
    %kcs = arith.constant 1024 : i64
    %expired = arith.constant -514 : i64
    %unknown = arith.constant -516 : i64
    %notca = arith.constant -517 : i64
    %kuerr = arith.constant -518 : i64
    %pathlen = arith.constant -521 : i64
    %c = func.call @x5_pc(%pc, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %nb = func.call @x5_get(%c, %c8) : (!llvm.ptr, i64) -> i64
    %na = func.call @x5_get(%c, %c9) : (!llvm.ptr, i64) -> i64
    %early = arith.cmpi slt, %now, %nb : i64
    %late = arith.cmpi sgt, %now, %na : i64
    %outside = arith.ori %early, %late : i1
    cf.cond_br %outside, ^fail(%expired : i64), ^crit
  ^crit:
    %flags = func.call @x5_get(%c, %c17) : (!llvm.ptr, i64) -> i64
    %ku = func.call @x5_get(%c, %c19) : (!llvm.ptr, i64) -> i64
    %ucb = arith.andi %flags, %c32 : i64
    %uc = arith.cmpi ne, %ucb, %c0 : i64
    %kub = arith.andi %flags, %c4 : i64
    %hasku = arith.cmpi ne, %kub, %c0 : i64
    cf.cond_br %uc, ^fail(%kuerr : i64), ^role
  ^role:
    %leaf = arith.cmpi eq, %i, %c0 : i64
    cf.cond_br %leaf, ^leaf, ^issuer
  ^leaf:
    %dsb = arith.andi %ku, %ds : i64
    %nods = arith.cmpi eq, %dsb, %c0 : i64
    %bad1 = arith.andi %hasku, %nods : i1
    %ekub = arith.andi %flags, %c8 : i64
    %haseku = arith.cmpi ne, %ekub, %c0 : i64
    %eku = func.call @x5_get(%c, %c20) : (!llvm.ptr, i64) -> i64
    // serverAuth (1) or clientAuth (4), each alongside anyExtendedKeyUsage (2)
    %isclient = arith.cmpi eq, %purpose, %c2 : i64
    %want = arith.select %isclient, %c6, %c3 : i64
    %ekuok = arith.andi %eku, %want : i64
    %noeku = arith.cmpi eq, %ekuok, %c0 : i64
    %bad2 = arith.andi %haseku, %noeku : i1
    %bad = arith.ori %bad1, %bad2 : i1
    cf.cond_br %bad, ^fail(%kuerr : i64), ^good
  ^issuer:
    %im1 = arith.subi %i, %c1 : i64
    %p = func.call @x5_pc(%pc, %im1) : (!llvm.ptr, i64) -> !llvm.ptr
    %pder = func.call @x5_cder(%certs, %im1) : (!llvm.ptr, i64) -> !llvm.ptr
    %der = func.call @x5_cder(%certs, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %io = func.call @x5_get(%p, %c6) : (!llvm.ptr, i64) -> i64
    %il = func.call @x5_get(%p, %c7) : (!llvm.ptr, i64) -> i64
    %so = func.call @x5_get(%c, %c10) : (!llvm.ptr, i64) -> i64
    %sl = func.call @x5_get(%c, %c11) : (!llvm.ptr, i64) -> i64
    %ip = func.call @x5_at(%pder, %io) : (!llvm.ptr, i64) -> !llvm.ptr
    %sp = func.call @x5_at(%der, %so) : (!llvm.ptr, i64) -> !llvm.ptr
    %linked = func.call @x5_eq(%ip, %il, %sp, %sl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    cf.cond_br %linked, ^ca, ^fail(%unknown : i64)
  ^ca:
    %cab = arith.andi %flags, %c2 : i64
    %isca = arith.cmpi ne, %cab, %c0 : i64
    cf.cond_br %isca, ^kcs, ^fail(%notca : i64)
  ^kcs:
    %kcsb = arith.andi %ku, %kcs : i64
    %nokcs = arith.cmpi eq, %kcsb, %c0 : i64
    %bad3 = arith.andi %hasku, %nokcs : i1
    cf.cond_br %bad3, ^fail(%kuerr : i64), ^plen
  ^plen:
    %pl = func.call @x5_get(%c, %c18) : (!llvm.ptr, i64) -> i64
    %haspl = arith.cmpi sge, %pl, %c0 : i64
    %over = arith.cmpi sgt, %im1, %pl : i64
    %bad4 = arith.andi %haspl, %over : i1
    cf.cond_br %bad4, ^fail(%pathlen : i64), ^good
  ^good:
    return %c0 : i64
  ^fail(%e: i64):
    return %e : i64
  }

  // ASCII lower case of byte b.
  func.func private @x5_lower(%b: i64) -> i64 {
    %c32 = arith.constant 32 : i64
    %ca = arith.constant 65 : i64
    %cz = arith.constant 90 : i64
    %ge = arith.cmpi uge, %b, %ca : i64
    %le = arith.cmpi ule, %b, %cz : i64
    %up = arith.andi %ge, %le : i1
    %l = arith.addi %b, %c32 : i64
    %r = arith.select %up, %l, %b : i64
    return %r : i64
  }

  // a[0..n) == b[0..n) ignoring ASCII case.
  func.func private @x5_ci_eq(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t = arith.constant true
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %t) -> (i1) : i64 {
      %x = func.call @x5_byte(%a, %i) : (!llvm.ptr, i64) -> i64
      %y = func.call @x5_byte(%b, %i) : (!llvm.ptr, i64) -> i64
      %lx = func.call @x5_lower(%x) : (i64) -> i64
      %ly = func.call @x5_lower(%y) : (i64) -> i64
      %e = arith.cmpi eq, %lx, %ly : i64
      %acc1 = arith.andi %acc, %e : i1
      scf.yield %acc1 : i1
    }
    return %r : i1
  }

  // Index of the first byte equal to ch in p[0..n), or n.
  func.func private @x5_find(%p: !llvm.ptr, %n: i64, %ch: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    cf.br ^loop(%c0 : i64)
  ^loop(%i: i64):
    %more = arith.cmpi ult, %i, %n : i64
    cf.cond_br %more, ^test, ^done(%n : i64)
  ^test:
    %b = func.call @x5_byte(%p, %i) : (!llvm.ptr, i64) -> i64
    %hit = arith.cmpi eq, %b, %ch : i64
    %i1 = arith.addi %i, %c1 : i64
    cf.cond_br %hit, ^done(%i : i64), ^loop(%i1 : i64)
  ^done(%r: i64):
    return %r : i64
  }

  // dNSName d[0..dl) matches host h[0..hl) (RFC 9525 §6.3): exact ASCII
  // case-insensitive equality, or d = "*." + suffix where h = label + "."
  // + suffix with a non-empty first label.  '*' anywhere else (in d or h)
  // never matches.
  func.func private @x5_dns_match(%d: !llvm.ptr, %dl: i64, %h: !llvm.ptr, %hl: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %star = arith.constant 42 : i64
    %dot = arith.constant 46 : i64
    %f = arith.constant false
    %hs = func.call @x5_find(%h, %hl, %star) : (!llvm.ptr, i64, i64) -> i64
    %hnostar = arith.cmpi eq, %hs, %hl : i64
    %hne = arith.cmpi ugt, %hl, %c0 : i64
    %dne = arith.cmpi ugt, %dl, %c0 : i64
    %k1 = arith.andi %hnostar, %hne : i1
    %k2 = arith.andi %k1, %dne : i1
    cf.cond_br %k2, ^kind, ^no
  ^kind:
    %b0 = func.call @x5_byte(%d, %c0) : (!llvm.ptr, i64) -> i64
    %isw = arith.cmpi eq, %b0, %star : i64
    %long = arith.cmpi uge, %dl, %c3 : i64
    %w0 = arith.andi %isw, %long : i1
    cf.cond_br %w0, ^wild, ^plain
  ^wild:
    %b1 = func.call @x5_byte(%d, %c1) : (!llvm.ptr, i64) -> i64
    %isdot = arith.cmpi eq, %b1, %dot : i64
    cf.cond_br %isdot, ^wild2, ^no
  ^wild2:
    %d1 = func.call @x5_at(%d, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %dl1 = arith.subi %dl, %c1 : i64
    %ds = func.call @x5_find(%d1, %dl1, %star) : (!llvm.ptr, i64, i64) -> i64
    %dnostar = arith.cmpi eq, %ds, %dl1 : i64
    %k = func.call @x5_find(%h, %hl, %dot) : (!llvm.ptr, i64, i64) -> i64
    %label = arith.cmpi ugt, %k, %c0 : i64
    %rl = arith.subi %hl, %k : i64
    %samelen = arith.cmpi eq, %rl, %dl1 : i64
    %w1 = arith.andi %dnostar, %label : i1
    %w2 = arith.andi %w1, %samelen : i1
    cf.cond_br %w2, ^wild3, ^no
  ^wild3:
    %hr = func.call @x5_at(%h, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %we = func.call @x5_ci_eq(%hr, %d1, %dl1) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    return %we : i1
  ^plain:
    %ps = func.call @x5_find(%d, %dl, %star) : (!llvm.ptr, i64, i64) -> i64
    %pnostar = arith.cmpi eq, %ps, %dl : i64
    %plen = arith.cmpi eq, %dl, %hl : i64
    %p1 = arith.andi %pnostar, %plen : i1
    cf.cond_br %p1, ^plain2, ^no
  ^plain2:
    %pe = func.call @x5_ci_eq(%d, %h, %dl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    return %pe : i1
  ^no:
    return %f : i1
  }

  // Leaf reference identity check (RFC 9525 §6.2-6.3): an IPv4 / IPv6
  // literal host (net/addrtext.mlir ipa_parse) against the subjectAltName
  // iPAddress ([7]) entries, 4 or 16 octets byte-equal; any other host
  // against the dNSName ([2]) entries.
  func.func private @x5_host_ok(%der: !llvm.ptr, %c: !llvm.ptr, %h: !llvm.ptr, %hl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c21 = arith.constant 21 : i64
    %c22 = arith.constant 22 : i64
    %c130 = arith.constant 130 : i64
    %hosterr = arith.constant -519 : i64
    %c12 = arith.constant 12 : i64
    %c135 = arith.constant 135 : i64
    %t = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %ip = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %pe = llvm.call @ipa_parse(%h, %hl, %ip) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %isip = arith.cmpi eq, %pe, %c0 : i64
    %is4 = llvm.call @ipa_is4(%ip) : (!llvm.ptr) -> i1
    %ip4 = llvm.getelementptr %ip[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ipp = arith.select %is4, %ip4, %ip : !llvm.ptr
    %ipl = arith.select %is4, %c4, %c16 : i64
    %flags = func.call @x5_get(%c, %c17) : (!llvm.ptr, i64) -> i64
    %sanb = arith.andi %flags, %c16 : i64
    %hassan = arith.cmpi ne, %sanb, %c0 : i64
    %so = func.call @x5_get(%c, %c21) : (!llvm.ptr, i64) -> i64
    %sl = func.call @x5_get(%c, %c22) : (!llvm.ptr, i64) -> i64
    %se = arith.addi %so, %sl : i64
    cf.cond_br %hassan, ^loop(%so : i64), ^no
  ^loop(%q: i64):
    %more = arith.cmpi ult, %q, %se : i64
    cf.cond_br %more, ^item, ^no
  ^item:
    %rc = func.call @x509_der_tlv(%der, %se, %q, %t) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %rc, %c0 : i64
    cf.cond_br %ok, ^item2, ^no
  ^item2:
    %tag = func.call @x5_get(%t, %c0) : (!llvm.ptr, i64) -> i64
    %v = func.call @x5_get(%t, %c1) : (!llvm.ptr, i64) -> i64
    %l = func.call @x5_get(%t, %c2) : (!llvm.ptr, i64) -> i64
    %qn = func.call @x5_get(%t, %c3) : (!llvm.ptr, i64) -> i64
    %isdns0 = arith.cmpi eq, %tag, %c130 : i64
    %isipe0 = arith.cmpi eq, %tag, %c135 : i64
    %true = arith.constant true
    %notip = arith.xori %isip, %true : i1
    %isdns = arith.andi %isdns0, %notip : i1
    %isipe = arith.andi %isipe0, %isip : i1
    cf.cond_br %isdns, ^dns, ^ipcheck
  ^ipcheck:
    cf.cond_br %isipe, ^ipe, ^loop(%qn : i64)
  ^ipe:
    %lok = arith.cmpi eq, %l, %ipl : i64
    cf.cond_br %lok, ^ipe2, ^loop(%qn : i64)
  ^ipe2:
    %ep = func.call @x5_at(%der, %v) : (!llvm.ptr, i64) -> !llvm.ptr
    %d = llvm.call @memcmp(%ep, %ipp, %ipl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z32 = arith.constant 0 : i32
    %same = arith.cmpi eq, %d, %z32 : i32
    cf.cond_br %same, ^yes, ^loop(%qn : i64)
  ^dns:
    %dp = func.call @x5_at(%der, %v) : (!llvm.ptr, i64) -> !llvm.ptr
    %m = func.call @x5_dns_match(%dp, %l, %h, %hl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    cf.cond_br %m, ^yes, ^loop(%qn : i64)
  ^yes:
    return %c0 : i64
  ^no:
    return %hosterr : i64
  }

  // The last path certificate (der, len, c) is byte-identical to an anchor,
  // or an anchor named by its issuer verifies its signature.
  func.func private @x5_anchor(%der: !llvm.ptr, %len: i64, %c: !llvm.ptr, %anchors: !llvm.ptr, %na: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %unknown = arith.constant -516 : i64
    %io = func.call @x5_get(%c, %c6) : (!llvm.ptr, i64) -> i64
    %il = func.call @x5_get(%c, %c7) : (!llvm.ptr, i64) -> i64
    %ip = func.call @x5_at(%der, %io) : (!llvm.ptr, i64) -> !llvm.ptr
    cf.br ^loop(%c0, %unknown : i64, i64)
  ^loop(%j: i64, %res: i64):
    %more = arith.cmpi slt, %j, %na : i64
    %j1 = arith.addi %j, %c1 : i64
    cf.cond_br %more, ^entry, ^done(%res : i64)
  ^entry:
    %w = arith.muli %j, %c7 : i64
    %e = llvm.getelementptr %anchors[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %ader = llvm.load %e : !llvm.ptr -> !llvm.ptr
    %alen = func.call @x5_get(%e, %c1) : (!llvm.ptr, i64) -> i64
    %same = func.call @x5_eq(%ader, %alen, %der, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    cf.cond_br %same, ^done(%c0 : i64), ^name
  ^name:
    %so = func.call @x5_get(%e, %c2) : (!llvm.ptr, i64) -> i64
    %sl = func.call @x5_get(%e, %c3) : (!llvm.ptr, i64) -> i64
    %sp = func.call @x5_at(%ader, %so) : (!llvm.ptr, i64) -> !llvm.ptr
    %named = func.call @x5_eq(%sp, %sl, %ip, %il) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    cf.cond_br %named, ^verify, ^loop(%j1, %res : i64, i64)
  ^verify:
    %ka = func.call @x5_get(%e, %c4) : (!llvm.ptr, i64) -> i64
    %ko = func.call @x5_get(%e, %c5) : (!llvm.ptr, i64) -> i64
    %kl = func.call @x5_get(%e, %c6) : (!llvm.ptr, i64) -> i64
    %kp = func.call @x5_at(%ader, %ko) : (!llvm.ptr, i64) -> !llvm.ptr
    %rv = func.call @x5_check_sig(%der, %c, %ka, %kp, %kl) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %rv, %c0 : i64
    cf.cond_br %ok, ^done(%c0 : i64), ^loop(%j1, %rv : i64, i64)
  ^done(%r: i64):
    return %r : i64
  }

  func.func @x509_verify_chain(%certs: !llvm.ptr, %n: i64, %anchors: !llvm.ptr, %na: i64, %host: !llvm.ptr, %hl: i64, %now: i64, %purpose: i64, %kout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c200 = arith.constant 200 : i64
    %mal = arith.constant -513 : i64
    %pathlen = arith.constant -521 : i64
    %pc = llvm.alloca %c200 x i64 : (i64) -> !llvm.ptr
    %empty = arith.cmpi slt, %n, %c1 : i64
    %deep = arith.cmpi sgt, %n, %c8 : i64
    cf.cond_br %empty, ^fail(%mal : i64), ^depth
  ^depth:
    cf.cond_br %deep, ^fail(%pathlen : i64), ^parse(%c0 : i64)
  ^parse(%i: i64):
    %pmore = arith.cmpi slt, %i, %n : i64
    cf.cond_br %pmore, ^parse1, ^links(%c0 : i64)
  ^parse1:
    %der = func.call @x5_cder(%certs, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %len = func.call @x5_clen(%certs, %i) : (!llvm.ptr, i64) -> i64
    %ci = func.call @x5_pc(%pc, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %rp = func.call @x509_cert_parse(%der, %len, %ci) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %okp = arith.cmpi eq, %rp, %c0 : i64
    %i1 = arith.addi %i, %c1 : i64
    cf.cond_br %okp, ^parse(%i1 : i64), ^fail(%rp : i64)
  ^links(%j: i64):
    %lmore = arith.cmpi slt, %j, %n : i64
    cf.cond_br %lmore, ^links1, ^host
  ^links1:
    %rl = func.call @x5_link(%certs, %pc, %j, %now, %purpose) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %okl = arith.cmpi eq, %rl, %c0 : i64
    %j1 = arith.addi %j, %c1 : i64
    cf.cond_br %okl, ^links(%j1 : i64), ^fail(%rl : i64)
  ^host:
    %der0 = func.call @x5_cder(%certs, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %leaf = func.call @x5_pc(%pc, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %skip = arith.cmpi eq, %hl, %c0 : i64
    cf.cond_br %skip, ^anchor, ^host1
  ^host1:
    %rh = func.call @x5_host_ok(%der0, %leaf, %host, %hl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %okh = arith.cmpi eq, %rh, %c0 : i64
    cf.cond_br %okh, ^anchor, ^fail(%rh : i64)
  ^anchor:
    // The anchor check (iteration 0) and the signature of certs[k] under
    // certs[k + 1]'s key (iteration k + 1) are independent: one
    // work.parallel_reduce over the n iterations with grain 1 (header),
    // each storing its status and yielding its index when it failed; the
    // minimum index is the error the serial order met first.
    %last = arith.subi %n, %c1 : i64
    %derl = func.call @x5_cder(%certs, %last) : (!llvm.ptr, i64) -> !llvm.ptr
    %lenl = func.call @x5_clen(%certs, %last) : (!llvm.ptr, i64) -> i64
    %cl = func.call @x5_pc(%pc, %last) : (!llvm.ptr, i64) -> !llvm.ptr
    %st = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    %none = arith.constant 9223372036854775807 : i64
    %first = work.parallel_reduce minsi %c0 to %n grain %c1 {
    ^bb0(%it: i64):
      %isanchor = arith.cmpi eq, %it, %c0 : i64
      %r = scf.if %isanchor -> (i64) {
        %ra = func.call @x5_anchor(%derl, %lenl, %cl, %anchors, %na) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %ra : i64
      } else {
        %k = arith.subi %it, %c1 : i64
        %sder = func.call @x5_cder(%certs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %sc = func.call @x5_pc(%pc, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %ider = func.call @x5_cder(%certs, %it) : (!llvm.ptr, i64) -> !llvm.ptr
        %ic = func.call @x5_pc(%pc, %it) : (!llvm.ptr, i64) -> !llvm.ptr
        %ka = func.call @x5_get(%ic, %c12) : (!llvm.ptr, i64) -> i64
        %ko = func.call @x5_get(%ic, %c13) : (!llvm.ptr, i64) -> i64
        %kl = func.call @x5_get(%ic, %c14) : (!llvm.ptr, i64) -> i64
        %kp = func.call @x5_at(%ider, %ko) : (!llvm.ptr, i64) -> !llvm.ptr
        %rs = func.call @x5_check_sig(%sder, %sc, %ka, %kp, %kl) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        scf.yield %rs : i64
      }
      %sp = llvm.getelementptr %st[%it] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %r, %sp : i64, !llvm.ptr
      %ok = arith.cmpi eq, %r, %c0 : i64
      %v = arith.select %ok, %none, %it : i64
      work.reduce_yield %v
    }
    %allok = arith.cmpi eq, %first, %none : i64
    cf.cond_br %allok, ^done, ^which
  ^which:
    %fp = llvm.getelementptr %st[%first] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %fe = llvm.load %fp : !llvm.ptr -> i64
    cf.br ^fail(%fe : i64)
  ^done:
    func.call @x5_key_out(%der0, %leaf, %kout) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return %c0 : i64
  ^fail(%e: i64):
    return %e : i64
  }
}
