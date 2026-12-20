// The TLS server identity: two credentials, an ECDSA P-256 key and an
// ML-DSA-65 key (FIPS 204), each with a self-signed X.509 v3 certificate
// (RFC 5280), generated on first boot and kept in the object store
// (net/sysobj.mlir, name "tls.identity"), so HTTPS (net/httpd.mlir:
// both, the client's signature_algorithms order picks one) and HTTP/3
// (net/quic/h3.mlir: ECDSA) present the same certificates across boots of
// one disk and different ones on another disk.
//
//   tls_identity_get(cert_pp, len_p, key_pp) -> 0 | -EAGAIN | err
//       *cert_pp = the ECDSA certificate DER, *len_p its length, *key_pp
//       the 32-byte big-endian private scalar (tls_config_set_cert key
//       type 2); both stay valid for the kernel's lifetime.  -EAGAIN: not
//       available yet (no store mounted, no wall clock or no usable
//       address for a first certificate, or another caller is loading
//       it); callers retry.
//   tls_identity_get_mldsa(cert_pp, len_p, key_pp) -> 0 | -EAGAIN | err
//       the same for the ML-DSA-65 certificate and its 4032-byte private
//       key (key type 3)
//   tls_identity_fingerprint(out32) -> 0 | err   SHA-256 of the ECDSA DER
//   tls_identity_pem(out, cap) -> length | -EMSGSIZE | err   RFC 7468
//       "CERTIFICATE" text of the ECDSA then the ML-DSA certificate:
//       base64 in 64-character lines
//
// Stored record: {P-256 scalar[32] || ML-DSA seed xi[32] || u64 length
// of the ECDSA DER || ECDSA DER || ML-DSA DER}.  First call: the record
// is loaded, the scalar checked (ecdsa_p256_pubkey) and the ML-DSA key
// re-derived from xi (ML-DSA.KeyGen_internal, FIPS 204 Algorithm 6) and
// checked against the stored certificate's public key.  Without a record
// a new identity is made: a P-256 key from ecdsa_p256_keygen (rng), xi
// from rng_bytes, and per key a certificate with
//   version 3, a random positive 128-bit serial, issuer = subject =
//   CN=ring0.test, validity from one hour before the current wall time
//   (civil_ns; clock skew allowance) to ten years (3652 days) after it
//   (UTCTime until 2049, GeneralizedTime after, RFC 5280 §4.1.2.5),
//   the public key (id-ecPublicKey / prime256v1, RFC 5480; id-ml-dsa-65
//   with the 1952-byte key, RFC 9881 §4), extensions basicConstraints
//   CA:TRUE (critical), subjectKeyIdentifier and authorityKeyIdentifier =
//   SHA-1 of the public key (RFC 5280 §4.2.1.2 method 1), subjectAltName
//   dNSName ring0.test and an iPAddress entry for every configured IPv4
//   and IPv6 address (net_addr_at), signed with ecdsa-with-SHA256 (RFC
//   5758 §3.2; RFC 6979 deterministic signature) or id-ml-dsa-65 (RFC 9881
//   §3: hedged ML-DSA.Sign over the DER TBSCertificate, empty context).
// A first certificate waits (returns -EAGAIN) until the wall clock is
// known and an IPv4 or non-link-local IPv6 address is configured (DHCP or
// SLAAC done), so the SAN covers the address clients reach.  The record is
// stored durably before the identity is used.  On success the console
// shows "tls: identity sha256 <64 hex digits>" (of the ECDSA DER) and
// "tls: identity mldsa65 sha256 <64 hex digits>" (of the ML-DSA DER).
// Cost: two key generations, two signatures and one store commit on first
// boot; one store read and one ML-DSA key derivation on later boots; O(1)
// afterwards.
// Forks (parallel audit A6; the shared fork rule of docs/SPEC.md §19.6):
// the two credentials are independent, so a first boot makes them (key
// generation and self-signed certificate each) as one work.parallel_for
// over the two with grain 1, and a later boot checks the P-256 scalar
// (ecdsa_p256_pubkey) while it re-derives the ML-DSA key; lazy splitting
// runs them inline on one CPU.  The record and the reported errors are
// the serial order's.  The console line "tls: identity keys in W us
// (forked; ecdsa E us, mldsa65 M us)" gives the wall time against the two
// halves (the serial time is E + M);
// the https case checks the certificates themselves.
module {
  llvm.func @tz_utc(!llvm.ptr)
  llvm.func @tz_local(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @time_fmt(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @ct_wipe(!llvm.ptr, i64)
  llvm.func @rng_bytes(!llvm.ptr, i64)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putc(i8)
  llvm.func @putu64(i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @civil_ns() -> i64
  llvm.func @net_addr_at(i64, !llvm.ptr) -> i64
  llvm.func @ipa_is4(!llvm.ptr) -> i1
  llvm.func @ipa_get4(!llvm.ptr) -> i64
  llvm.func @sysobj_get(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @sysobj_put(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @b64_encode(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @sha256_digest(!llvm.ptr, !llvm.ptr, i64)
  func.func private @sha1_digest(!llvm.ptr, !llvm.ptr, i64)
  func.func private @ecdsa_p256_keygen(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @ecdsa_p256_pubkey(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @ecdsa_p256_sign(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @ecdsa_sig_der(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @mldsa65_keypair_derand(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  func.func private @mldsa65_sign(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @x509_spki(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32

  llvm.mlir.global internal constant @s_utctime("%y%m%d%H%M%SZ\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @s_gentime("%Y%m%d%H%M%SZ\00") {alignment = 1 : i64}
  llvm.mlir.global internal constant @id_name("tls.identity")
  // DER pieces (constant parts of the certificate).
  llvm.mlir.global internal constant @d_version("\A0\03\02\01\02")
  llvm.mlir.global internal constant @d_sigalg("\30\0A\06\08\2A\86\48\CE\3D\04\03\02")
  llvm.mlir.global internal constant @d_name("\30\15\31\13\30\11\06\03\55\04\03\0C\0A\72\69\6E\67\30\2E\74\65\73\74")
  llvm.mlir.global internal constant @d_spki("\30\59\30\13\06\07\2A\86\48\CE\3D\02\01\06\08\2A\86\48\CE\3D\03\01\07\03\42\00")
  // id-ml-dsa-65 AlgorithmIdentifier (parameters absent) and the
  // SubjectPublicKeyInfo header for a 1952-byte key (RFC 9881 §2, §4).
  llvm.mlir.global internal constant @d_sigalg_ml("\30\0B\06\09\60\86\48\01\65\03\04\03\12")
  llvm.mlir.global internal constant @d_spki_ml("\30\82\07\B2\30\0B\06\09\60\86\48\01\65\03\04\03\12\03\82\07\A1\00")
  llvm.mlir.global internal constant @d_bc("\30\0F\06\03\55\1D\13\01\01\FF\04\05\30\03\01\01\FF")
  llvm.mlir.global internal constant @d_ski("\30\1D\06\03\55\1D\0E\04\16\04\14")
  llvm.mlir.global internal constant @d_aki("\30\1F\06\03\55\1D\23\04\18\30\16\80\14")
  llvm.mlir.global internal constant @d_san("\06\03\55\1D\11")
  llvm.mlir.global internal constant @d_dns("\82\0A\72\69\6E\67\30\2E\74\65\73\74")
  llvm.mlir.global internal constant @pem_begin("-----BEGIN CERTIFICATE-----\0A")
  llvm.mlir.global internal constant @pem_end("-----END CERTIFICATE-----\0A")
  llvm.mlir.global internal constant @m_id("tls: identity sha256 \00")
  llvm.mlir.global internal constant @m_idml("tls: identity mldsa65 sha256 \00")
  llvm.mlir.global internal constant @hexdig("0123456789abcdef")
  llvm.mlir.global internal constant @m_time("tls: identity keys in \00")
  llvm.mlir.global internal constant @m_time2(" us (forked; ecdsa \00")
  llvm.mlir.global internal constant @m_time3(" us, mldsa65 \00")
  llvm.mlir.global internal constant @m_time4(" us)\0A\00")

  // 1 once the identity below is loaded (release / acquire).
  llvm.mlir.global internal @id_ready(0 : i64) {alignment = 8 : i64} : i64
  // 1 while a caller loads or generates it.
  llvm.mlir.global internal @id_busy(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @id_key(dense<0> : tensor<32xi8>) {alignment = 8 : i64} : !llvm.array<32 x i8>
  llvm.mlir.global internal @id_cert() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  llvm.mlir.global internal @id_len(0 : i64) {alignment = 8 : i64} : i64
  // The ML-DSA-65 private key and certificate.
  llvm.mlir.global internal @id_mlsk(dense<0> : tensor<4032xi8>) {alignment = 8 : i64} : !llvm.array<4032 x i8>
  llvm.mlir.global internal @id_mlcert() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  llvm.mlir.global internal @id_mllen(0 : i64) {alignment = 8 : i64} : i64

  //===-- DER writing ---------------------------------------------------===//

  func.func private @put(%buf: !llvm.ptr, %pos: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %d = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %c = llvm.call @memcpy(%d, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %r = arith.addi %pos, %n : i64
    return %r : i64
  }

  func.func private @putb(%buf: !llvm.ptr, %pos: i64, %b: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %d = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %b : i64 to i8
    llvm.store %t, %d : i8, !llvm.ptr
    %r = arith.addi %pos, %c1 : i64
    return %r : i64
  }

  // Closes a constructed or primitive value opened at start (4 bytes were
  // reserved for its header): writes tag and the X.690 §8.1.3 definite
  // length (short form, 81 xx or 82 xx xx) and moves the content [start +
  // 4, end) down behind it.  Returns the new end.
  func.func private @close(%buf: !llvm.ptr, %start: i64, %end: i64, %tag: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c128 = arith.constant 128 : i64
    %c129 = arith.constant 129 : i64
    %c130 = arith.constant 130 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %cs = arith.addi %start, %c4 : i64
    %len = arith.subi %end, %cs : i64
    %short = arith.cmpi slt, %len, %c128 : i64
    %one = arith.cmpi slt, %len, %c256 : i64
    %p1 = func.call @putb(%buf, %start, %tag) : (!llvm.ptr, i64, i64) -> i64
    %hl = scf.if %short -> (i64) {
      %q = func.call @putb(%buf, %p1, %len) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %c2 : i64
    } else {
      %h = scf.if %one -> (i64) {
        %q = func.call @putb(%buf, %p1, %c129) : (!llvm.ptr, i64, i64) -> i64
        %q2 = func.call @putb(%buf, %q, %len) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %c3 : i64
      } else {
        %q = func.call @putb(%buf, %p1, %c130) : (!llvm.ptr, i64, i64) -> i64
        %hi = arith.shrui %len, %c8 : i64
        %lo = arith.andi %len, %c255 : i64
        %q2 = func.call @putb(%buf, %q, %hi) : (!llvm.ptr, i64, i64) -> i64
        %q3 = func.call @putb(%buf, %q2, %lo) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %c4 : i64
      }
      scf.yield %h : i64
    }
    %dst0 = arith.addi %start, %hl : i64
    %dst = llvm.getelementptr %buf[%dst0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %src = llvm.getelementptr %buf[%cs] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m = llvm.call @memmove(%dst, %src, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %r = arith.addi %dst0, %len : i64
    return %r : i64
  }

  // A Time (RFC 5280 §4.1.2.5) for unix seconds >= 0: UTCTime
  // "YYMMDDHHMMSSZ" for 1950..2049, else GeneralizedTime
  // "YYYYMMDDHHMMSSZ", through lib/time (tz_utc, tz_local, time_fmt; t is
  // far inside tz_local's range and the text fits, so neither fails).
  func.func private @time(%buf: !llvm.ptr, %pos: i64, %t: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c23 = arith.constant 23 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c2050 = arith.constant 2050 : i64
    %tzsz = layout.size @tz
    %tmsz = layout.size @tm_local
    %tz = llvm.alloca %tzsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tm = llvm.alloca %tmsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tmp = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    llvm.call @tz_utc(%tz) : (!llvm.ptr) -> ()
    %e = llvm.call @tz_local(%tz, %t, %tm) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %year = layout.load %tm, @tm_local::@year : !llvm.ptr -> i64
    %gen = arith.cmpi sge, %year, %c2050 : i64
    %tag = arith.select %gen, %c24, %c23 : i64
    %fg = llvm.mlir.addressof @s_gentime : !llvm.ptr
    %fu = llvm.mlir.addressof @s_utctime : !llvm.ptr
    %f = arith.select %gen, %fg, %fu : !llvm.ptr
    %n = llvm.call @time_fmt(%tmp, %c32, %f, %tm) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %open = arith.addi %pos, %c4 : i64
    %end = scf.for %k = %c0 to %n step %c1 iter_args(%p = %open) -> (i64) : i64 {
      %q = llvm.getelementptr %tmp[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %q : !llvm.ptr -> i8
      %v = arith.extui %b : i8 to i64
      %p1 = func.call @putb(%buf, %p, %v) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %p1 : i64
    }
    %r = func.call @close(%buf, %pos, %end, %tag) : (!llvm.ptr, i64, i64, i64) -> i64
    return %r : i64
  }

  // Whether a configured address may anchor a first certificate: IPv4,
  // or IPv6 outside fe80::/10.
  func.func private @usable(%a: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %v4 = llvm.call @ipa_is4(%a) : (!llvm.ptr) -> i1
    %b0p = llvm.load %a : !llvm.ptr -> i8
    %b1a = llvm.getelementptr %a[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b1p = llvm.load %b1a : !llvm.ptr -> i8
    %fe = arith.constant -2 : i8
    %mask = arith.constant -64 : i8
    %x80 = arith.constant -128 : i8
    %isfe = arith.cmpi eq, %b0p, %fe : i8
    %top = arith.andi %b1p, %mask : i8
    %is80 = arith.cmpi eq, %top, %x80 : i8
    %ll = arith.andi %isfe, %is80 : i1
    %true = arith.constant true
    %notll = arith.xori %ll, %true : i1
    %r = arith.ori %v4, %notll : i1
    return %r : i1
  }

  // subjectAltName entries: dNSName ring0.test, then one iPAddress per
  // configured address.  Returns (pos, usable addresses seen).
  func.func private @san(%buf: !llvm.ptr, %pos: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c135 = arith.constant 135 : i64
    %dns = llvm.mlir.addressof @d_dns : !llvm.ptr
    %p0 = func.call @put(%buf, %pos, %dns, %c12) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %na = layout.constant @ROUTE_ADDRS
    %r:2 = scf.for %i = %c0 to %na step %c1 iter_args(%p = %p0, %u = %c0) -> (i64, i64) : i64 {
      %pl = llvm.call @net_addr_at(%i, %a) : (i64, !llvm.ptr) -> i64
      %have = arith.cmpi sge, %pl, %c0 : i64
      %o:2 = scf.if %have -> (i64, i64) {
        %v4 = llvm.call @ipa_is4(%a) : (!llvm.ptr) -> i1
        %q0 = func.call @putb(%buf, %p, %c135) : (!llvm.ptr, i64, i64) -> i64
        %q = scf.if %v4 -> (i64) {
          %q1 = func.call @putb(%buf, %q0, %c4) : (!llvm.ptr, i64, i64) -> i64
          %v4p = llvm.getelementptr %a[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %q2 = func.call @put(%buf, %q1, %v4p, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          scf.yield %q2 : i64
        } else {
          %q1 = func.call @putb(%buf, %q0, %c16) : (!llvm.ptr, i64, i64) -> i64
          %q2 = func.call @put(%buf, %q1, %a, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          scf.yield %q2 : i64
        }
        %us = func.call @usable(%a) : (!llvm.ptr) -> i1
        %ui = arith.extui %us : i1 to i64
        %u1 = arith.addi %u, %ui : i64
        scf.yield %q, %u1 : i64, i64
      } else {
        scf.yield %p, %u : i64, i64
      }
      scf.yield %o#0, %o#1 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // Builds the self-signed certificate for key/pub at unix time now into
  // out (cap >= 8192): kind 2 an ECDSA P-256 scalar and 65-byte point,
  // kind 3 an ML-DSA-65 private key (4032 bytes) and public key (1952
  // bytes).  Returns its length | -EAGAIN (no usable address) | error.
  func.func private @make_cert(%kind: i64, %key: !llvm.ptr, %pub: !llvm.ptr, %now: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c20 = arith.constant 20 : i64
    %c22 = arith.constant 22 : i64
    %c23 = arith.constant 23 : i64
    %c26 = arith.constant 26 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c65 = arith.constant 65 : i64
    %c80 = arith.constant 80 : i64
    %c1952 = arith.constant 1952 : i64
    %c3309 = arith.constant 3309 : i64
    %c4096 = arith.constant 4096 : i64
    %tag_seq = arith.constant 48 : i64
    %tag_int = arith.constant 2 : i64
    %tag_bits = arith.constant 3 : i64
    %tag_oct = arith.constant 4 : i64
    %tag_ext = arith.constant 163 : i64
    %eagain = arith.constant -11 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ml = arith.cmpi eq, %kind, %c3 : i64
    %pubn = arith.select %ml, %c1952, %c65 : i64
    %ga_ec = llvm.mlir.addressof @d_sigalg : !llvm.ptr
    %ga_ml = llvm.mlir.addressof @d_sigalg_ml : !llvm.ptr
    %alg = llvm.select %ml, %ga_ml, %ga_ec : i1, !llvm.ptr
    %algn = arith.select %ml, %c13, %c12 : i64
    %gs_ec = llvm.mlir.addressof @d_spki : !llvm.ptr
    %gs_ml = llvm.mlir.addressof @d_spki_ml : !llvm.ptr
    %spki = llvm.select %ml, %gs_ml, %gs_ec : i1, !llvm.ptr
    %spkin = arith.select %ml, %c22, %c26 : i64
    %ki = llvm.alloca %c20 x i8 : (i64) -> !llvm.ptr
    %sn = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %h = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %rs = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %sd = llvm.alloca %c80 x i8 : (i64) -> !llvm.ptr
    %rnd = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %tbs = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %tn = llvm.icmp "eq" %tbs, %z : !llvm.ptr
    cf.cond_br %tn, ^ret(%enomem : i64), ^build
  ^build:
    func.call @sha1_digest(%ki, %pub, %pubn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %p0 = arith.constant 4 : i64
    %ver = llvm.mlir.addressof @d_version : !llvm.ptr
    %p1 = func.call @put(%tbs, %p0, %ver, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    // serialNumber: 16 random bytes, top byte 0x40..0x7f (positive,
    // minimal, never zero; RFC 5280 §4.1.2.2).
    llvm.call @rng_bytes(%sn, %c16) : (!llvm.ptr, i64) -> ()
    %b0 = llvm.load %sn : !llvm.ptr -> i8
    %m7f = arith.constant 63 : i8
    %m40 = arith.constant 64 : i8
    %b1 = arith.andi %b0, %m7f : i8
    %b2 = arith.ori %b1, %m40 : i8
    llvm.store %b2, %sn : i8, !llvm.ptr
    %s0 = func.call @putb(%tbs, %p1, %tag_int) : (!llvm.ptr, i64, i64) -> i64
    %s1 = func.call @putb(%tbs, %s0, %c16) : (!llvm.ptr, i64, i64) -> i64
    %p2 = func.call @put(%tbs, %s1, %sn, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %p3 = func.call @put(%tbs, %p2, %alg, %algn) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %nm = llvm.mlir.addressof @d_name : !llvm.ptr
    %p4 = func.call @put(%tbs, %p3, %nm, %c23) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    // validity: now - 1 h .. now + 3652 days
    %hour = arith.constant 3600 : i64
    %ten = arith.constant 315532800 : i64
    %nb0 = arith.subi %now, %hour : i64
    %nb = arith.maxsi %nb0, %c0 : i64
    %na = arith.addi %now, %ten : i64
    %v0 = arith.addi %p4, %c4 : i64
    %v1 = func.call @time(%tbs, %v0, %nb) : (!llvm.ptr, i64, i64) -> i64
    %v2 = func.call @time(%tbs, %v1, %na) : (!llvm.ptr, i64, i64) -> i64
    %p5 = func.call @close(%tbs, %p4, %v2, %tag_seq) : (!llvm.ptr, i64, i64, i64) -> i64
    %p6 = func.call @put(%tbs, %p5, %nm, %c23) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %p7 = func.call @put(%tbs, %p6, %spki, %spkin) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %p8 = func.call @put(%tbs, %p7, %pub, %pubn) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    // extensions [3] { SEQUENCE { bc, ski, aki, san } }
    %e0 = arith.addi %p8, %c4 : i64
    %e1 = arith.addi %e0, %c4 : i64
    %bc = llvm.mlir.addressof @d_bc : !llvm.ptr
    %e2 = func.call @put(%tbs, %e1, %bc, %c17) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %skp = llvm.mlir.addressof @d_ski : !llvm.ptr
    %e3 = func.call @put(%tbs, %e2, %skp, %c11) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e4 = func.call @put(%tbs, %e3, %ki, %c20) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %akp = llvm.mlir.addressof @d_aki : !llvm.ptr
    %e5 = func.call @put(%tbs, %e4, %akp, %c13) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e6 = func.call @put(%tbs, %e5, %ki, %c20) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %sa0 = arith.addi %e6, %c4 : i64
    %sanoid = llvm.mlir.addressof @d_san : !llvm.ptr
    %sa1 = func.call @put(%tbs, %sa0, %sanoid, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %so0 = arith.addi %sa1, %c4 : i64
    %sg0 = arith.addi %so0, %c4 : i64
    %sg:2 = func.call @san(%tbs, %sg0) : (!llvm.ptr, i64) -> (i64, i64)
    %nousable = arith.cmpi eq, %sg#1, %c0 : i64
    cf.cond_br %nousable, ^fail(%eagain : i64), ^finish
  ^finish:
    %sg1 = func.call @close(%tbs, %so0, %sg#0, %tag_seq) : (!llvm.ptr, i64, i64, i64) -> i64
    %so1 = func.call @close(%tbs, %sa1, %sg1, %tag_oct) : (!llvm.ptr, i64, i64, i64) -> i64
    %sa2 = func.call @close(%tbs, %e6, %so1, %tag_seq) : (!llvm.ptr, i64, i64, i64) -> i64
    %e7 = func.call @close(%tbs, %e0, %sa2, %tag_seq) : (!llvm.ptr, i64, i64, i64) -> i64
    %e8 = func.call @close(%tbs, %p8, %e7, %tag_ext) : (!llvm.ptr, i64, i64, i64) -> i64
    %tlen = func.call @close(%tbs, %c0, %e8, %tag_seq) : (!llvm.ptr, i64, i64, i64) -> i64
    cf.cond_br %ml, ^mlsign, ^ecsign
  ^mlsign:
    // ML-DSA-65 over the DER TBSCertificate, hedged, empty context; the
    // signature goes straight into its BIT STRING (written below).
    %mlsig = llvm.call @alloc(%c3309) : (i64) -> !llvm.ptr
    %mn = llvm.icmp "eq" %mlsig, %z : !llvm.ptr
    cf.cond_br %mn, ^fail(%enomem : i64), ^mldo
  ^mldo:
    llvm.call @rng_bytes(%rnd, %c32) : (!llvm.ptr, i64) -> ()
    %me = func.call @mldsa65_sign(%mlsig, %key, %tbs, %tlen, %z, %c0, %rnd) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @ct_wipe(%rnd, %c32) : (!llvm.ptr, i64) -> ()
    // A failed signature must not become a stored certificate.
    %mebad = arith.cmpi ne, %me, %c0 : i64
    cf.cond_br %mebad, ^mlfail, ^wrap(%mlsig, %c3309 : !llvm.ptr, i64)
  ^mlfail:
    llvm.call @free(%mlsig) : (!llvm.ptr) -> ()
    %eio = arith.constant -5 : i64
    %mer = arith.cmpi slt, %me, %c0 : i64
    %mcode = arith.select %mer, %me, %eio : i64
    cf.br ^fail(%mcode : i64)
  ^ecsign:
    // ECDSA over SHA-256 of the DER TBSCertificate, as a DER
    // ECDSA-Sig-Value.
    func.call @sha256_digest(%h, %tbs, %tlen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %se = func.call @ecdsa_p256_sign(%key, %h, %c32, %rs) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %sbad = arith.cmpi ne, %se, %c0 : i64
    cf.cond_br %sbad, ^fail(%se : i64), ^ecder
  ^ecder:
    %sl = func.call @ecdsa_sig_der(%rs, %sd, %c80) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %slbad = arith.cmpi slt, %sl, %c0 : i64
    cf.cond_br %slbad, ^fail(%sl : i64), ^wrap(%sd, %sl : !llvm.ptr, i64)
  ^wrap(%sig: !llvm.ptr, %siglen: i64):
    %o0 = arith.constant 4 : i64
    %o1 = func.call @put(%out, %o0, %tbs, %tlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %o2 = func.call @put(%out, %o1, %alg, %algn) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %bs0 = arith.addi %o2, %c4 : i64
    %bs1 = func.call @putb(%out, %bs0, %c0) : (!llvm.ptr, i64, i64) -> i64
    %bs2 = func.call @put(%out, %bs1, %sig, %siglen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %o3 = func.call @close(%out, %o2, %bs2, %tag_bits) : (!llvm.ptr, i64, i64, i64) -> i64
    %clen = func.call @close(%out, %c0, %o3, %tag_seq) : (!llvm.ptr, i64, i64, i64) -> i64
    scf.if %ml {
      llvm.call @free(%sig) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%tbs) : (!llvm.ptr) -> ()
    cf.br ^ret(%clen : i64)
  ^fail(%e: i64):
    llvm.call @free(%tbs) : (!llvm.ptr) -> ()
    cf.br ^ret(%e : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  //===-- the identity --------------------------------------------------===//

  // A heap copy of der[len] into *gp / *glen and "<msg><sha256 hex>\n" on
  // the console.  0 | -ENOMEM.
  func.func private @keep_cert(%gp: !llvm.ptr, %glen: !llvm.ptr, %der: !llvm.ptr, %len: i64, %msg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c32 = arith.constant 32 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %copy = llvm.call @alloc(%len) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %copy, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enomem : i64
    } else {
      %cp = llvm.call @memcpy(%copy, %der, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      llvm.store %copy, %gp : !llvm.ptr, !llvm.ptr
      llvm.store %len, %glen : i64, !llvm.ptr
      %h = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
      func.call @sha256_digest(%h, %copy, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      llvm.call @puts(%msg) : (!llvm.ptr) -> ()
      %hex = llvm.mlir.addressof @hexdig : !llvm.ptr
      scf.for %i = %c0 to %c32 step %c1 : i64 {
        %bp = llvm.getelementptr %h[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b8 = llvm.load %bp : !llvm.ptr -> i8
        %b = arith.extui %b8 : i8 to i64
        %hi = arith.shrui %b, %c4 : i64
        %lo = arith.andi %b, %c15 : i64
        %hp = llvm.getelementptr %hex[%hi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %lp = llvm.getelementptr %hex[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %hc = llvm.load %hp : !llvm.ptr -> i8
        %lc = llvm.load %lp : !llvm.ptr -> i8
        llvm.call @putc(%hc) : (i8) -> ()
        llvm.call @putc(%lc) : (i8) -> ()
      }
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Publishes the record at buf (n bytes, layout in the header) whose
  // ML-DSA private key is already in @id_mlsk: copies the key and both
  // certificates, prints the fingerprints.
  func.func private @publish(%buf: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c72 = arith.constant 72 : i64
    %lp = llvm.getelementptr %buf[%c64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %len1 = llvm.load %lp {alignment = 1 : i64} : !llvm.ptr -> i64
    %ec = llvm.getelementptr %buf[%c72] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %o2 = arith.addi %c72, %len1 : i64
    %mlc = llvm.getelementptr %buf[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %len2 = arith.subi %n, %o2 : i64
    %gc = llvm.mlir.addressof @id_cert : !llvm.ptr
    %gl = llvm.mlir.addressof @id_len : !llvm.ptr
    %m1 = llvm.mlir.addressof @m_id : !llvm.ptr
    %r1 = func.call @keep_cert(%gc, %gl, %ec, %len1, %m1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %gmc = llvm.mlir.addressof @id_mlcert : !llvm.ptr
    %gml = llvm.mlir.addressof @id_mllen : !llvm.ptr
    %m2 = llvm.mlir.addressof @m_idml : !llvm.ptr
    %r2 = func.call @keep_cert(%gmc, %gml, %mlc, %len2, %m2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %bad1 = arith.cmpi ne, %r1, %c0 : i64
    %r = arith.select %bad1, %r1, %r2 : i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    // Half a publication is none: a kept first copy goes again.
    %ok1 = arith.cmpi eq, %r1, %c0 : i64
    %bad2 = arith.cmpi ne, %r2, %c0 : i64
    %half = arith.andi %ok1, %bad2 : i1
    scf.if %half {
      %kept = llvm.load %gc : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%kept) : (!llvm.ptr) -> ()
      %zp = llvm.mlir.zero : !llvm.ptr
      llvm.store %zp, %gc : !llvm.ptr, !llvm.ptr
    }
    scf.if %ok {
      %gk = llvm.mlir.addressof @id_key : !llvm.ptr
      %ck = llvm.call @memcpy(%gk, %buf, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %g = llvm.mlir.addressof @id_ready : !llvm.ptr
      llvm.store %c1, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    }
    return %r : i64
  }

  // Times of the last load or generation (ns): wall, ECDSA half, ML-DSA
  // half; printed by @report_times.
  func.func private @report_times(%t: !llvm.ptr) {
    %c1000 = arith.constant 1000 : i64
    %m = llvm.mlir.addressof @m_time : !llvm.ptr
    %m2 = llvm.mlir.addressof @m_time2 : !llvm.ptr
    %m3 = llvm.mlir.addressof @m_time3 : !llvm.ptr
    %m4 = llvm.mlir.addressof @m_time4 : !llvm.ptr
    %t1p = llvm.getelementptr %t[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %t2p = llvm.getelementptr %t[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %w = llvm.load %t : !llvm.ptr -> i64
    %e = llvm.load %t1p : !llvm.ptr -> i64
    %l = llvm.load %t2p : !llvm.ptr -> i64
    %wu = arith.divui %w, %c1000 : i64
    %eu = arith.divui %e, %c1000 : i64
    %lu = arith.divui %l, %c1000 : i64
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%wu) : (i64) -> ()
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%eu) : (i64) -> ()
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    llvm.call @putu64(%lu) : (i64) -> ()
    llvm.call @puts(%m4) : (!llvm.ptr) -> ()
    return
  }

  // A new identity into buf (cap 16384): both keys, both certificates,
  // stored durably, published.  The two credentials are independent (key
  // generation and self-signature each): one work.parallel_for over the
  // two with grain 1 (header: forks); the ML-DSA certificate is made in
  // its own buffer and moved behind the ECDSA one after the join.  Errors
  // are reported in the serial order (ECDSA first).
  func.func private @generate(%buf: !llvm.ptr, %pk: !llvm.ptr, %times: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c12 = arith.constant 12 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c65 = arith.constant 65 : i64
    %c72 = arith.constant 72 : i64
    %c8192 = arith.constant 8192 : i64
    %ns = arith.constant 1000000000 : i64
    %eagain = arith.constant -11 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %now_ns = llvm.call @civil_ns() : () -> i64
    %noclock = arith.cmpi slt, %now_ns, %c0 : i64
    cf.cond_br %noclock, ^ret(%eagain : i64), ^alloc
  ^alloc:
    %mlbuf = llvm.call @alloc(%c8192) : (i64) -> !llvm.ptr
    %mn = llvm.icmp "eq" %mlbuf, %z : !llvm.ptr
    cf.cond_br %mn, ^ret(%enomem : i64), ^key
  ^key:
    %now = arith.divui %now_ns, %ns : i64
    %pub = llvm.alloca %c65 x i8 : (i64) -> !llvm.ptr
    %xi = llvm.getelementptr %buf[%c32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %sk = llvm.mlir.addressof @id_mlsk : !llvm.ptr
    %cert = llvm.getelementptr %buf[%c72] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    // res: ECDSA certificate length | error, ML-DSA likewise.
    %res = llvm.alloca %c2 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    work.parallel_for %c0 to %c2 grain %c1 {
    ^bb0(%j: i64):
      %ts = llvm.call @monotonic_ns() : () -> i64
      %isec = arith.cmpi eq, %j, %c0 : i64
      %v = scf.if %isec -> (i64) {
        %kg = func.call @ecdsa_p256_keygen(%buf, %pub) : (!llvm.ptr, !llvm.ptr) -> i64
        %kgok = arith.cmpi eq, %kg, %c0 : i64
        %cl = scf.if %kgok -> (i64) {
          %l = func.call @make_cert(%c2, %buf, %pub, %now, %cert) : (i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
          scf.yield %l : i64
        } else {
          scf.yield %kg : i64
        }
        scf.yield %cl : i64
      } else {
        llvm.call @rng_bytes(%xi, %c32) : (!llvm.ptr, i64) -> ()
        func.call @mldsa65_keypair_derand(%pk, %sk, %xi) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        %ml = func.call @make_cert(%c3, %sk, %pk, %now, %mlbuf) : (i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %ml : i64
      }
      %rp = llvm.getelementptr %res[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %rp : i64, !llvm.ptr
      %te = llvm.call @monotonic_ns() : () -> i64
      %dt = arith.subi %te, %ts : i64
      %j1 = arith.addi %j, %c1 : i64
      %tp = llvm.getelementptr %times[%j1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %dt, %tp : i64, !llvm.ptr
      work.parallel_yield
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %wall = arith.subi %t1, %t0 : i64
    llvm.store %wall, %times : i64, !llvm.ptr
    %r1p = llvm.getelementptr %res[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %clen = llvm.load %res : !llvm.ptr -> i64
    %mlen = llvm.load %r1p : !llvm.ptr -> i64
    %cbad = arith.cmpi slt, %clen, %c0 : i64
    cf.cond_br %cbad, ^out(%clen : i64), ^mlcert
  ^mlcert:
    %mbad = arith.cmpi slt, %mlen, %c0 : i64
    cf.cond_br %mbad, ^out(%mlen : i64), ^place
  ^place:
    %lp = llvm.getelementptr %buf[%c64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %clen, %lp {alignment = 1 : i64} : i64, !llvm.ptr
    %o2 = arith.addi %c72, %clen : i64
    %mc = llvm.getelementptr %buf[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cp = llvm.call @memcpy(%mc, %mlbuf, %mlen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %nm = llvm.mlir.addressof @id_name : !llvm.ptr
    %tot = arith.addi %o2, %mlen : i64
    %pe = llvm.call @sysobj_put(%nm, %c12, %buf, %tot) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %pbad = arith.cmpi ne, %pe, %c0 : i64
    cf.cond_br %pbad, ^out(%pe : i64), ^pub
  ^pub:
    %r = func.call @publish(%buf, %tot) : (!llvm.ptr, i64) -> i64
    cf.br ^out(%r : i64)
  ^out(%o: i64):
    llvm.call @free(%mlbuf) : (!llvm.ptr) -> ()
    cf.br ^ret(%o : i64)
  ^ret(%res2: i64):
    return %res2 : i64
  }

  // Loads the stored identity or makes one.  Runs with @id_busy held.
  func.func private @load() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c65 = arith.constant 65 : i64
    %c72 = arith.constant 72 : i64
    %c1952 = arith.constant 1952 : i64
    %c4032 = arith.constant 4032 : i64
    %cap = arith.constant 16384 : i64
    %enoent = arith.constant -2 : i64
    %eio = arith.constant -5 : i64
    %enomem = arith.constant -12 : i64
    %z32 = arith.constant 0 : i32
    %z8 = arith.constant 0 : i8
    %c24 = arith.constant 24 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %times = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    "llvm.intr.memset"(%times, %z8, %c24) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %pk = llvm.call @alloc(%c1952) : (i64) -> !llvm.ptr
    %bn = llvm.icmp "eq" %buf, %z : !llvm.ptr
    %pn = llvm.icmp "eq" %pk, %z : !llvm.ptr
    %nomem = arith.ori %bn, %pn : i1
    cf.cond_br %nomem, ^nomem, ^get
  ^nomem:
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%pk) : (!llvm.ptr) -> ()
    cf.br ^ret(%enomem : i64)
  ^get:
    %nm = llvm.mlir.addressof @id_name : !llvm.ptr
    %n = llvm.call @sysobj_get(%nm, %c12, %buf, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %absent = arith.cmpi eq, %n, %enoent : i64
    cf.cond_br %absent, ^make, ^stored
  ^make:
    %g = func.call @generate(%buf, %pk, %times) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    cf.br ^done(%g : i64)
  ^stored:
    %err = arith.cmpi slt, %n, %c0 : i64
    cf.cond_br %err, ^done(%n : i64), ^check
  ^check:
    // Header, ECDSA DER length inside the record, a valid scalar.
    %short = arith.cmpi slt, %n, %c72 : i64
    cf.cond_br %short, ^done(%eio : i64), ^lens
  ^lens:
    %lp = llvm.getelementptr %buf[%c64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %len1 = llvm.load %lp {alignment = 1 : i64} : !llvm.ptr -> i64
    %room = arith.subi %n, %c72 : i64
    %fits = arith.cmpi ult, %len1, %room : i64
    cf.cond_br %fits, ^keys, ^done(%eio : i64)
  ^keys:
    // The scalar's public key (a valid scalar) and the ML-DSA key
    // re-derived from xi (KeyGen_internal) are independent: one two-way
    // work.parallel_for with grain 1 (header: forks).
    %pub = llvm.alloca %c65 x i8 : (i64) -> !llvm.ptr
    %xi = llvm.getelementptr %buf[%c32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %sk = llvm.mlir.addressof @id_mlsk : !llvm.ptr
    %pkres = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    work.parallel_for %c0 to %c2 grain %c1 {
    ^bb0(%j: i64):
      %ts = llvm.call @monotonic_ns() : () -> i64
      %isec = arith.cmpi eq, %j, %c0 : i64
      scf.if %isec {
        %pke = func.call @ecdsa_p256_pubkey(%buf, %pub) : (!llvm.ptr, !llvm.ptr) -> i64
        llvm.store %pke, %pkres : i64, !llvm.ptr
      } else {
        func.call @mldsa65_keypair_derand(%pk, %sk, %xi) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      }
      %te = llvm.call @monotonic_ns() : () -> i64
      %dt = arith.subi %te, %ts : i64
      %j1 = arith.addi %j, %c1 : i64
      %tp = llvm.getelementptr %times[%j1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %dt, %tp : i64, !llvm.ptr
      work.parallel_yield
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %wall = arith.subi %t1, %t0 : i64
    llvm.store %wall, %times : i64, !llvm.ptr
    %pke2 = llvm.load %pkres : !llvm.ptr -> i64
    %pkok = arith.cmpi eq, %pke2, %c0 : i64
    cf.cond_br %pkok, ^mlkey, ^done(%eio : i64)
  ^mlkey:
    // The ML-DSA key from xi must be the stored certificate's.
    %o2 = arith.addi %c72, %len1 : i64
    %mc = llvm.getelementptr %buf[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %len2 = arith.subi %n, %o2 : i64
    %spki = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %sr = llvm.call @x509_spki(%mc, %len2, %spki) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %srok = arith.cmpi eq, %sr, %c0 : i64
    cf.cond_br %srok, ^mlmatch, ^done(%eio : i64)
  ^mlmatch:
    %kpp = llvm.getelementptr %spki[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %kp = llvm.load %kpp : !llvm.ptr -> !llvm.ptr
    %klp = llvm.getelementptr %spki[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %kl = llvm.load %klp : !llvm.ptr -> i64
    %klok = arith.cmpi eq, %kl, %c1952 : i64
    %d = llvm.call @memcmp(%kp, %pk, %c1952) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %same = arith.cmpi eq, %d, %z32 : i32
    %mok = arith.andi %klok, %same : i1
    cf.cond_br %mok, ^use, ^done(%eio : i64)
  ^use:
    %r = func.call @publish(%buf, %n) : (!llvm.ptr, i64) -> i64
    cf.br ^done(%r : i64)
  ^done(%res: i64):
    llvm.call @ct_wipe(%buf, %c64) : (!llvm.ptr, i64) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%pk) : (!llvm.ptr) -> ()
    // A failed load leaves no ML-DSA key behind.
    %failed = arith.cmpi ne, %res, %c0 : i64
    scf.if %failed {
      %skw = llvm.mlir.addressof @id_mlsk : !llvm.ptr
      llvm.call @ct_wipe(%skw, %c4032) : (!llvm.ptr, i64) -> ()
    } else {
      func.call @report_times(%times) : (!llvm.ptr) -> ()
    }
    cf.br ^ret(%res : i64)
  ^ret(%rr: i64):
    return %rr : i64
  }

  // 0 once the identity is loaded (loading it on the first call), -EAGAIN
  // while another caller loads it, or the load error.
  func.func private @ready() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %eagain = arith.constant -11 : i64
    %g = llvm.mlir.addressof @id_ready : !llvm.ptr
    %rd = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %isready = arith.cmpi ne, %rd, %c0 : i64
    %st = scf.if %isready -> (i64) {
      scf.yield %c0 : i64
    } else {
      %b = llvm.mlir.addressof @id_busy : !llvm.ptr
      %x = llvm.cmpxchg %b, %c0, %c1 acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
      %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
      %r = scf.if %won -> (i64) {
        // Loaded by the previous holder meanwhile?
        %rd2 = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %ready2 = arith.cmpi ne, %rd2, %c0 : i64
        %l = scf.if %ready2 -> (i64) {
          scf.yield %c0 : i64
        } else {
          %v = func.call @load() : () -> i64
          scf.yield %v : i64
        }
        llvm.store %c0, %b atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        scf.yield %l : i64
      } else {
        scf.yield %eagain : i64
      }
      scf.yield %r : i64
    }
    return %st : i64
  }

  func.func @tls_identity_get(%cert_pp: !llvm.ptr, %len_p: !llvm.ptr, %key_pp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %st = func.call @ready() : () -> i64
    %ok = arith.cmpi eq, %st, %c0 : i64
    scf.if %ok {
      %gc = llvm.mlir.addressof @id_cert : !llvm.ptr
      %cert = llvm.load %gc : !llvm.ptr -> !llvm.ptr
      llvm.store %cert, %cert_pp : !llvm.ptr, !llvm.ptr
      %gl = llvm.mlir.addressof @id_len : !llvm.ptr
      %len = llvm.load %gl : !llvm.ptr -> i64
      llvm.store %len, %len_p : i64, !llvm.ptr
      %gk = llvm.mlir.addressof @id_key : !llvm.ptr
      llvm.store %gk, %key_pp : !llvm.ptr, !llvm.ptr
    }
    return %st : i64
  }

  func.func @tls_identity_get_mldsa(%cert_pp: !llvm.ptr, %len_p: !llvm.ptr, %key_pp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %st = func.call @ready() : () -> i64
    %ok = arith.cmpi eq, %st, %c0 : i64
    scf.if %ok {
      %gc = llvm.mlir.addressof @id_mlcert : !llvm.ptr
      %cert = llvm.load %gc : !llvm.ptr -> !llvm.ptr
      llvm.store %cert, %cert_pp : !llvm.ptr, !llvm.ptr
      %gl = llvm.mlir.addressof @id_mllen : !llvm.ptr
      %len = llvm.load %gl : !llvm.ptr -> i64
      llvm.store %len, %len_p : i64, !llvm.ptr
      %gk = llvm.mlir.addressof @id_mlsk : !llvm.ptr
      llvm.store %gk, %key_pp : !llvm.ptr, !llvm.ptr
    }
    return %st : i64
  }

  func.func @tls_identity_fingerprint(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %lp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %kp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %r = func.call @tls_identity_get(%cp, %lp, %kp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      %cert = llvm.load %cp : !llvm.ptr -> !llvm.ptr
      %len = llvm.load %lp : !llvm.ptr -> i64
      func.call @sha256_digest(%out, %cert, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return %r : i64
  }

  // One RFC 7468 "CERTIFICATE" block of der[len] at out[pos..cap):
  // the new end | -EMSGSIZE | -ENOMEM.
  func.func private @pem_block(%out: !llvm.ptr, %pos: i64, %cap: i64, %cert: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c26 = arith.constant 26 : i64
    %c28 = arith.constant 28 : i64
    %c64 = arith.constant 64 : i64
    %c63 = arith.constant 63 : i64
    %enomem = arith.constant -12 : i64
    %emsgsize = arith.constant -90 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    // base64 length 4 * ceil(len / 3), lines of 64 plus newlines.
    %l2 = arith.addi %len, %c2 : i64
    %groups = arith.divui %l2, %c3 : i64
    %b64n = arith.muli %groups, %c4 : i64
    %b63 = arith.addi %b64n, %c63 : i64
    %lines = arith.divui %b63, %c64 : i64
    %body = arith.addi %b64n, %lines : i64
    %t0 = arith.addi %body, %c28 : i64
    %t1 = arith.addi %t0, %c26 : i64
    %total = arith.addi %t1, %pos : i64
    %big = arith.cmpi sgt, %total, %cap : i64
    cf.cond_br %big, ^ret(%emsgsize : i64), ^enc
  ^enc:
    %tmp = llvm.call @alloc(%b64n) : (i64) -> !llvm.ptr
    %tn = llvm.icmp "eq" %tmp, %z : !llvm.ptr
    cf.cond_br %tn, ^ret(%enomem : i64), ^write
  ^write:
    %e = llvm.call @b64_encode(%cert, %len, %tmp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %bg = llvm.mlir.addressof @pem_begin : !llvm.ptr
    %p0 = func.call @put(%out, %pos, %bg, %c28) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %pe = scf.for %i = %c0 to %lines step %c1 iter_args(%p = %p0) -> (i64) : i64 {
      %off = arith.muli %i, %c64 : i64
      %left = arith.subi %b64n, %off : i64
      %n = arith.minui %left, %c64 : i64
      %src = llvm.getelementptr %tmp[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %p1 = func.call @put(%out, %p, %src, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %nl = arith.constant 10 : i64
      %p2 = func.call @putb(%out, %p1, %nl) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %p2 : i64
    }
    %en = llvm.mlir.addressof @pem_end : !llvm.ptr
    %pf = func.call @put(%out, %pe, %en, %c26) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%tmp) : (!llvm.ptr) -> ()
    cf.br ^ret(%pf : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @tls_identity_pem(%out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %g = func.call @ready() : () -> i64
    %gbad = arith.cmpi ne, %g, %c0 : i64
    cf.cond_br %gbad, ^ret(%g : i64), ^ec
  ^ec:
    %gc = llvm.mlir.addressof @id_cert : !llvm.ptr
    %cert = llvm.load %gc : !llvm.ptr -> !llvm.ptr
    %gl = llvm.mlir.addressof @id_len : !llvm.ptr
    %len = llvm.load %gl : !llvm.ptr -> i64
    %p1 = func.call @pem_block(%out, %c0, %cap, %cert, %len) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %bad1 = arith.cmpi slt, %p1, %c0 : i64
    cf.cond_br %bad1, ^ret(%p1 : i64), ^ml
  ^ml:
    %gmc = llvm.mlir.addressof @id_mlcert : !llvm.ptr
    %mcert = llvm.load %gmc : !llvm.ptr -> !llvm.ptr
    %gml = llvm.mlir.addressof @id_mllen : !llvm.ptr
    %mlen = llvm.load %gml : !llvm.ptr -> i64
    %p2 = func.call @pem_block(%out, %p1, %cap, %mcert, %mlen) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    cf.br ^ret(%p2 : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
