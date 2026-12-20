// RSA signature verification: RSASSA-PKCS1-v1_5 and RSASSA-PSS (RFC 8017).
//
//   rsa_pkcs1_verify(key, klen, hash_id, hash, hlen, sig, slen) -> 1 | 0 | -1
//       RSASSA-PKCS1-V1_5-VERIFY (RFC 8017 §8.2.2): s = OS2IP(sig),
//       m = s^e mod n (RSAVP1 §5.2.2), EM = I2OSP(m, k) compared with
//       EMSA-PKCS1-v1_5 (§9.2) 00 01 FF..FF 00 || DigestInfo || hash, the
//       DigestInfo prefixes being those of §9.2 note 1 (NULL parameters).
//   rsa_pss_verify(key, klen, hash_id, mhash, hlen, sig, slen, salt_len)
//       -> 1 | 0 | -1
//       RSASSA-PSS-VERIFY (§8.1.2) with EMSA-PSS-VERIFY (§9.1.2) and MGF1
//       (§B.2.1) over the same hash; emBits = modBits - 1.  salt_len >= 0
//       must equal the recovered salt length; salt_len = -1 accepts any.
//   rsa_key_bits(key, klen) -> modulus bit length | -1
//
// key is the DER RSAPublicKey ::= SEQUENCE { modulus INTEGER,
// publicExponent INTEGER } (RFC 8017 §A.1.1), i.e. the content of an X.509
// rsaEncryption subjectPublicKey BIT STRING, in strict DER (X.690 §10:
// definite minimal lengths of at most two octets, minimal non-negative
// INTEGERs, no trailing bytes).  hash_id: 1 SHA-256, 2 SHA-384, 3 SHA-512
// (FIPS 180-4).  Results: 1 valid; 0 invalid signature, including a
// signature length other than k = modulus byte length, a hash length that
// does not match hash_id, s >= n (§5.2.2 step 1) and salt_len < -1; -1 for
// an unsupported hash_id or a malformed or unsupported key: DER errors, a
// modulus outside 2048..4096 bits or even, an exponent that is even, < 3
// or >= n.  The key is checked before hash_id, both before the lengths.
//
// Arithmetic: n is held in nl little-endian 64-bit limbs, ceil(k / 8)
// rounded up to 32, 48 or 64 (zero high limbs), and s^e mod n is computed
// in the Montgomery domain, R = 2^(64 nl), by rsa_exp, compiled once per nl
// (ring0.static) so every limb loop has a constant trip count:
// multiplications by the CIOS method and squarings by separated operand
// scanning (Koc, Acar, Kaliski, "Analyzing and comparing Montgomery
// multiplication algorithms", IEEE Micro 16(3), 1996), 2 nl^2 + nl and
// nl (nl + 1) / 2 + nl^2 64x64->128 products; -n^-1 mod 2^64 by
// Newton-Hensel lifting x <- x (2 - n_0 x).  R^2 mod n is reached without
// division: 2^(b-1) (b = modulus bits) is doubled modulo n
// 64 nl - b + 1 + nl times to give R 2^nl mod n, then six Montgomery
// squarings give R 2^(64 nl) = R^2 mod n.  The exponentiation is
// left-to-right square-and-multiply over the bits of e (HAC Alg. 14.79).
//
// Cost: 64 nl - b + 1 + nl modular doublings (O(nl) each; 33 for 2048-bit
// keys), bitlen(e) + 5 squarings and popcount(e) + 1 multiplications, i.e.
// O(nl^2 log e); for e = 65537 and a 2048-bit key 22 squarings and 3
// multiplications of 32 limbs (~41k limb products), plus hashing (O(k) for
// MGF1 and the encodings).  Every input is public, so the code is
// variable-time.  Stack only (3.1 KiB workspace), no heap.
module {
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32

  // DigestInfo DER prefixes (RFC 8017 §9.2 note 1), 19 bytes each, in
  // hash_id order SHA-256, SHA-384, SHA-512.
  llvm.mlir.global internal constant @rsa_di("\30\31\30\0D\06\09\60\86\48\01\65\03\04\02\01\05\00\04\20\30\41\30\0D\06\09\60\86\48\01\65\03\04\02\02\05\00\04\30\30\51\30\0D\06\09\60\86\48\01\65\03\04\02\03\05\00\04\40") {addr_space = 0 : i32}

  // Workspace: layout.struct @rsa_ws (guest/layout/rsa.mlir, 2640 bytes):
  // the parsed key and the limb arrays n, x, b, a (64 limbs) and t (66
  // limbs, CIOS accumulator).

  func.func private @byte(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a : !llvm.ptr -> i8
    %w = arith.extui %v : i8 to i64
    return %w : i64
  }

  func.func private @setbyte(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = arith.trunci %v : i64 to i8
    llvm.store %b, %a : i8, !llvm.ptr
    return
  }

  // Limb array s (0 n, 1 x, 2 b, 3 a, 4 t) of the workspace.
  // (lo, hi) = a b + c + d; at most (2^64 - 1)^2 + 2 (2^64 - 1) < 2^128.
  func.func private @mac(%a: i64, %b: i64, %c: i64, %d: i64) -> (i64, i64) {
    %s64 = arith.constant 64 : i128
    %x = arith.extui %a : i64 to i128
    %y = arith.extui %b : i64 to i128
    %z = arith.extui %c : i64 to i128
    %w = arith.extui %d : i64 to i128
    %m = arith.muli %x, %y : i128
    %t = arith.addi %m, %z : i128
    %u = arith.addi %t, %w : i128
    %lo = arith.trunci %u : i128 to i64
    %h = arith.shrui %u, %s64 : i128
    %hi = arith.trunci %h : i128 to i64
    return %lo, %hi : i64, i64
  }

  // (sum, carry) = a + b + c with c in {0, 1}.
  func.func private @adc(%a: i64, %b: i64, %c: i64) -> (i64, i64) {
    %s64 = arith.constant 64 : i128
    %x = arith.extui %a : i64 to i128
    %y = arith.extui %b : i64 to i128
    %z = arith.extui %c : i64 to i128
    %t = arith.addi %x, %y : i128
    %u = arith.addi %t, %z : i128
    %lo = arith.trunci %u : i128 to i64
    %h = arith.shrui %u, %s64 : i128
    %hi = arith.trunci %h : i128 to i64
    return %lo, %hi : i64, i64
  }

  // (diff, borrow) = a - b - c with c, borrow in {0, 1}.
  func.func private @sbb(%a: i64, %b: i64, %c: i64) -> (i64, i64) {
    %s64 = arith.constant 64 : i128
    %one = arith.constant 1 : i64
    %x = arith.extui %a : i64 to i128
    %y = arith.extui %b : i64 to i128
    %z = arith.extui %c : i64 to i128
    %t = arith.subi %x, %y : i128
    %u = arith.subi %t, %z : i128
    %lo = arith.trunci %u : i128 to i64
    %h = arith.shrui %u, %s64 : i128
    %hw = arith.trunci %h : i128 to i64
    %bo = arith.andi %hw, %one : i64
    return %lo, %bo : i64, i64
  }

  // Bit length of v in [0, 255].
  func.func private @bitlen8(%v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %n = scf.for %j = %c0 to %c8 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %s = arith.shrui %v, %j : i64
      %nz = arith.cmpi ne, %s, %c0 : i64
      %inc = arith.extui %nz : i1 to i64
      %a2 = arith.addi %acc, %inc : i64
      scf.yield %a2 : i64
    }
    return %n : i64
  }

  // a < b over nl limbs.
  func.func private @lt(%a: !llvm.ptr, %b: !llvm.ptr, %nl: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %bo = scf.for %j = %c0 to %nl step %c1 iter_args(%br = %c0) -> (i64) : i64 {
      %aj_p = llvm.getelementptr %a[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %aj = llvm.load %aj_p : !llvm.ptr -> i64
      %bj_p = llvm.getelementptr %b[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %bj = llvm.load %bj_p : !llvm.ptr -> i64
      %d:2 = func.call @sbb(%aj, %bj, %br) : (i64, i64, i64) -> (i64, i64)
      scf.yield %d#1 : i64
    }
    %r = arith.cmpi ne, %bo, %c0 : i64
    return %r : i1
  }

  // dst[0..nl) = OS2IP(src[0..len)) (RFC 8017 §4.2), len <= 8 nl.
  func.func private @os2ip(%dst: !llvm.ptr, %nl: i64, %src: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %z8 = arith.constant 0 : i8
    %bytes = arith.muli %nl, %c8 : i64
    "llvm.intr.memset"(%dst, %z8, %bytes) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %last = arith.subi %len, %c1 : i64
    scf.for %i = %c0 to %len step %c1 : i64 {
      %src_i = arith.subi %last, %i : i64
      %b = func.call @byte(%src, %src_i) : (!llvm.ptr, i64) -> i64
      %li = arith.shrui %i, %c3 : i64
      %bi = arith.andi %i, %c7 : i64
      %sh = arith.muli %bi, %c8 : i64
      %v = arith.shli %b, %sh : i64
      %old_p = llvm.getelementptr %dst[%li] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %old = llvm.load %old_p : !llvm.ptr -> i64
      %new = arith.ori %old, %v : i64
      %sp1 = llvm.getelementptr %dst[%li] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %new, %sp1 : i64, !llvm.ptr
    }
    return
  }

  // out[0..k) = I2OSP(src, k) (§4.1) for src < 2^(8k).
  func.func private @i2osp(%out: !llvm.ptr, %k: i64, %src: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %last = arith.subi %k, %c1 : i64
    scf.for %i = %c0 to %k step %c1 : i64 {
      %li = arith.shrui %i, %c3 : i64
      %bi = arith.andi %i, %c7 : i64
      %sh = arith.muli %bi, %c8 : i64
      %w_p = llvm.getelementptr %src[%li] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %w = llvm.load %w_p : !llvm.ptr -> i64
      %v = arith.shrui %w, %sh : i64
      %oi = arith.subi %last, %i : i64
      func.call @setbyte(%out, %oi, %v) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // -n0^-1 mod 2^64 for odd n0: x = n0 is n0^-1 mod 2^3 and each Newton
  // step x (2 - n0 x) doubles the correct low bits (3 -> 96 in 5 steps).
  func.func private @neg_inv64(%n0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %inv = scf.for %j = %c0 to %c5 step %c1 iter_args(%x = %n0) -> (i64) : i64 {
      %p = arith.muli %n0, %x : i64
      %d = arith.subi %c2, %p : i64
      %x2 = arith.muli %x, %d : i64
      scf.yield %x2 : i64
    }
    %r = arith.subi %c0, %inv : i64
    return %r : i64
  }

  // out = t - n when hi:t >= n, else t (nl limbs; hi:t < 2n, out != t).
  func.func private @reduce_once(%out: !llvm.ptr, %t: !llvm.ptr, %n: !llvm.ptr, %nl: i64 {ring0.static}, %hi: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %bo = scf.for %j = %c0 to %nl step %c1 iter_args(%br = %c0) -> (i64) : i64 {
      %tj_p = llvm.getelementptr %t[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %tj = llvm.load %tj_p : !llvm.ptr -> i64
      %nj_p = llvm.getelementptr %n[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %nj = llvm.load %nj_p : !llvm.ptr -> i64
      %d:2 = func.call @sbb(%tj, %nj, %br) : (i64, i64, i64) -> (i64, i64)
      %sp2 = llvm.getelementptr %out[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %d#0, %sp2 : i64, !llvm.ptr
      scf.yield %d#1 : i64
    }
    %h0 = arith.cmpi eq, %hi, %c0 : i64
    %under = arith.cmpi ne, %bo, %c0 : i64
    %keep = arith.andi %h0, %under : i1
    scf.if %keep {
      %bytes = arith.muli %nl, %c8 : i64
      "llvm.intr.memcpy"(%out, %t, %bytes) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }

  // out = a b R^-1 mod n (CIOS) for a, b < n; out may alias a or b;
  // t has nl + 2 words.
  func.func private @montmul(%out: !llvm.ptr, %a: !llvm.ptr, %b: !llvm.ptr, %n: !llvm.ptr, %nl: i64 {ring0.static}, %ninv: i64, %t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %z8 = arith.constant 0 : i8
    %tw = arith.addi %nl, %c2 : i64
    %tb = arith.muli %tw, %c8 : i64
    "llvm.intr.memset"(%t, %z8, %tb) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %nl1 = arith.addi %nl, %c1 : i64
    %nlm1 = arith.subi %nl, %c1 : i64
    %n0 = llvm.load %n : !llvm.ptr -> i64
    scf.for %i = %c0 to %nl step %c1 : i64 {
      // t += a b_i
      %bi_p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %bi = llvm.load %bi_p : !llvm.ptr -> i64
      %cy = scf.for %j = %c0 to %nl step %c1 iter_args(%ca = %c0) -> (i64) : i64 {
        %aj_p = llvm.getelementptr %a[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %aj = llvm.load %aj_p : !llvm.ptr -> i64
        %tj_p = llvm.getelementptr %t[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %tj = llvm.load %tj_p : !llvm.ptr -> i64
        %r:2 = func.call @mac(%aj, %bi, %tj, %ca) : (i64, i64, i64, i64) -> (i64, i64)
        %sp3 = llvm.getelementptr %t[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %r#0, %sp3 : i64, !llvm.ptr
        scf.yield %r#1 : i64
      }
      %ts_p = llvm.getelementptr %t[%nl] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %ts = llvm.load %ts_p : !llvm.ptr -> i64
      %u:2 = func.call @adc(%ts, %cy, %c0) : (i64, i64, i64) -> (i64, i64)
      %sp4 = llvm.getelementptr %t[%nl] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %u#0, %sp4 : i64, !llvm.ptr
      %sp5 = llvm.getelementptr %t[%nl1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %u#1, %sp5 : i64, !llvm.ptr
      // t = (t + m n) / 2^64 with m = t_0 (-n^-1) mod 2^64
      %t0 = llvm.load %t : !llvm.ptr -> i64
      %m = arith.muli %t0, %ninv : i64
      %f:2 = func.call @mac(%m, %n0, %t0, %c0) : (i64, i64, i64, i64) -> (i64, i64)
      %cz = scf.for %k = %c1 to %nl step %c1 iter_args(%cb = %f#1) -> (i64) : i64 {
        %nk_p = llvm.getelementptr %n[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %nk = llvm.load %nk_p : !llvm.ptr -> i64
        %tk_p = llvm.getelementptr %t[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %tk = llvm.load %tk_p : !llvm.ptr -> i64
        %r2:2 = func.call @mac(%m, %nk, %tk, %cb) : (i64, i64, i64, i64) -> (i64, i64)
        %km = arith.subi %k, %c1 : i64
        %sp6 = llvm.getelementptr %t[%km] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %r2#0, %sp6 : i64, !llvm.ptr
        scf.yield %r2#1 : i64
      }
      %ts2_p = llvm.getelementptr %t[%nl] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %ts2 = llvm.load %ts2_p : !llvm.ptr -> i64
      %v:2 = func.call @adc(%ts2, %cz, %c0) : (i64, i64, i64) -> (i64, i64)
      %sp7 = llvm.getelementptr %t[%nlm1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v#0, %sp7 : i64, !llvm.ptr
      %th_p = llvm.getelementptr %t[%nl1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %th = llvm.load %th_p : !llvm.ptr -> i64
      %w = arith.addi %th, %v#1 : i64
      %sp8 = llvm.getelementptr %t[%nl] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %w, %sp8 : i64, !llvm.ptr
    }
    %hi_p = llvm.getelementptr %t[%nl] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %hi = llvm.load %hi_p : !llvm.ptr -> i64
    func.call @reduce_once(%out, %t, %n, %nl, %hi) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    return
  }

  // out = a^2 R^-1 mod n for a < n by separated operand scanning (Koc,
  // Acar, Kaliski 1996, SOS): t[0, 2 nl) = a^2 from each cross product
  // a_i a_j (i < j) once, doubled by a shift, plus the squares a_i^2, then
  // nl reduction rows t += (t_i (-n^-1) mod 2^64) n 2^(64 i), the carry
  // out of row i carried into row i + 1's top word; the result is
  // t[nl, 2 nl) less n at most once.  nl (nl + 1) / 2 + nl^2 limb products
  // against 2 nl^2 for montmul.  out may alias a; t has 2 nl + 1 words.
  func.func private @montsqr(%out: !llvm.ptr, %a: !llvm.ptr, %n: !llvm.ptr, %nl: i64 {ring0.static}, %ninv: i64, %t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c63 = arith.constant 63 : i64
    %z8 = arith.constant 0 : i8
    %tw0 = arith.muli %nl, %c2 : i64
    %tw = arith.addi %tw0, %c1 : i64
    %tb = arith.muli %tw, %c8 : i64
    "llvm.intr.memset"(%t, %z8, %tb) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    // cross products
    scf.for %i = %c0 to %nl step %c1 : i64 {
      %ai_p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %ai = llvm.load %ai_p : !llvm.ptr -> i64
      %j0 = arith.addi %i, %c1 : i64
      %cy = scf.for %j = %j0 to %nl step %c1 iter_args(%ca = %c0) -> (i64) : i64 {
        %aj_p = llvm.getelementptr %a[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %aj = llvm.load %aj_p : !llvm.ptr -> i64
        %ij = arith.addi %i, %j : i64
        %tp = llvm.getelementptr %t[%ij] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %tv = llvm.load %tp : !llvm.ptr -> i64
        %r:2 = func.call @mac(%ai, %aj, %tv, %ca) : (i64, i64, i64, i64) -> (i64, i64)
        llvm.store %r#0, %tp : i64, !llvm.ptr
        scf.yield %r#1 : i64
      }
      %top = arith.addi %i, %nl : i64
      %tq = llvm.getelementptr %t[%top] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %cy, %tq : i64, !llvm.ptr
    }
    // double, then add the squares a_i^2 at word 2 i
    %dc = scf.for %k = %c0 to %tw0 step %c1 iter_args(%cin = %c0) -> (i64) : i64 {
      %tp = llvm.getelementptr %t[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %tp : !llvm.ptr -> i64
      %sh = arith.shli %v, %c1 : i64
      %nv = arith.ori %sh, %cin : i64
      llvm.store %nv, %tp : i64, !llvm.ptr
      %out1 = arith.shrui %v, %c63 : i64
      scf.yield %out1 : i64
    }
    %sq = scf.for %i = %c0 to %nl step %c1 iter_args(%cs = %c0) -> (i64) : i64 {
      %ai_p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %ai = llvm.load %ai_p : !llvm.ptr -> i64
      %p:2 = func.call @mac(%ai, %ai, %c0, %c0) : (i64, i64, i64, i64) -> (i64, i64)
      %w0 = arith.muli %i, %c2 : i64
      %w1 = arith.addi %w0, %c1 : i64
      %t0p = llvm.getelementptr %t[%w0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %t1p = llvm.getelementptr %t[%w1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %t0 = llvm.load %t0p : !llvm.ptr -> i64
      %t1 = llvm.load %t1p : !llvm.ptr -> i64
      %s0:2 = func.call @adc(%t0, %p#0, %cs) : (i64, i64, i64) -> (i64, i64)
      %s1:2 = func.call @adc(%t1, %p#1, %s0#1) : (i64, i64, i64) -> (i64, i64)
      llvm.store %s0#0, %t0p : i64, !llvm.ptr
      llvm.store %s1#0, %t1p : i64, !llvm.ptr
      scf.yield %s1#1 : i64
    }
    // reduction rows; %ov is the carry bit owed to word i + nl
    %n0 = llvm.load %n : !llvm.ptr -> i64
    %ovf = scf.for %i = %c0 to %nl step %c1 iter_args(%ov = %c0) -> (i64) : i64 {
      %tip = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %ti = llvm.load %tip : !llvm.ptr -> i64
      %m = arith.muli %ti, %ninv : i64
      %cr = scf.for %j = %c0 to %nl step %c1 iter_args(%ca = %c0) -> (i64) : i64 {
        %nj_p = llvm.getelementptr %n[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %nj = llvm.load %nj_p : !llvm.ptr -> i64
        %ij = arith.addi %i, %j : i64
        %tp = llvm.getelementptr %t[%ij] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %tv = llvm.load %tp : !llvm.ptr -> i64
        %r:2 = func.call @mac(%m, %nj, %tv, %ca) : (i64, i64, i64, i64) -> (i64, i64)
        llvm.store %r#0, %tp : i64, !llvm.ptr
        scf.yield %r#1 : i64
      }
      %hi = arith.addi %i, %nl : i64
      %thp = llvm.getelementptr %t[%hi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %th = llvm.load %thp : !llvm.ptr -> i64
      %s:2 = func.call @adc(%th, %cr, %ov) : (i64, i64, i64) -> (i64, i64)
      llvm.store %s#0, %thp : i64, !llvm.ptr
      scf.yield %s#1 : i64
    }
    %tn = llvm.getelementptr %t[%nl] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    func.call @reduce_once(%out, %tn, %n, %nl, %ovf) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    return
  }

  // x = 2 x mod n for x < n; t is scratch (nl words).
  func.func private @dbl_mod(%x: !llvm.ptr, %n: !llvm.ptr, %nl: i64 {ring0.static}, %t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c63 = arith.constant 63 : i64
    %cout = scf.for %j = %c0 to %nl step %c1 iter_args(%cin = %c0) -> (i64) : i64 {
      %v_p = llvm.getelementptr %x[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %v_p : !llvm.ptr -> i64
      %sh = arith.shli %v, %c1 : i64
      %nv = arith.ori %sh, %cin : i64
      %sp9 = llvm.getelementptr %t[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %nv, %sp9 : i64, !llvm.ptr
      %top = arith.shrui %v, %c63 : i64
      scf.yield %top : i64
    }
    func.call @reduce_once(%x, %t, %n, %nl, %cout) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    return
  }

  // DER definite length at key[off] inside key[0..end) (X.690 §8.1.3,
  // §10.1: short form, or 81 / 82 long form with no shorter encoding).
  // Returns (length, offset after the length octets); length -1 on error.
  func.func private @der_len(%key: !llvm.ptr, %off: i64, %end: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %x80 = arith.constant 128 : i64
    %x81 = arith.constant 129 : i64
    %x82 = arith.constant 130 : i64
    %x100 = arith.constant 256 : i64
    %in = arith.cmpi slt, %off, %end : i64
    cf.cond_br %in, ^first, ^bad
  ^first:
    %b = func.call @byte(%key, %off) : (!llvm.ptr, i64) -> i64
    %next1 = arith.addi %off, %c1 : i64
    %short = arith.cmpi ult, %b, %x80 : i64
    cf.cond_br %short, ^short_ok, ^long
  ^short_ok:
    return %b, %next1 : i64, i64
  ^long:
    %is81 = arith.cmpi eq, %b, %x81 : i64
    cf.cond_br %is81, ^l81, ^l82
  ^l81:
    %next2 = arith.addi %off, %c2 : i64
    %fit1 = arith.cmpi sle, %next2, %end : i64
    cf.cond_br %fit1, ^l81v, ^bad
  ^l81v:
    %v1 = func.call @byte(%key, %next1) : (!llvm.ptr, i64) -> i64
    %min1 = arith.cmpi uge, %v1, %x80 : i64
    cf.cond_br %min1, ^l81ok, ^bad
  ^l81ok:
    return %v1, %next2 : i64, i64
  ^l82:
    %is82 = arith.cmpi eq, %b, %x82 : i64
    %next3 = arith.addi %off, %c3 : i64
    %fit2 = arith.cmpi sle, %next3, %end : i64
    %ok82 = arith.andi %is82, %fit2 : i1
    cf.cond_br %ok82, ^l82v, ^bad
  ^l82v:
    %hb = func.call @byte(%key, %next1) : (!llvm.ptr, i64) -> i64
    %i2 = arith.addi %off, %c2 : i64
    %lb = func.call @byte(%key, %i2) : (!llvm.ptr, i64) -> i64
    %hs = arith.shli %hb, %c8 : i64
    %v2 = arith.ori %hs, %lb : i64
    %min2 = arith.cmpi uge, %v2, %x100 : i64
    cf.cond_br %min2, ^l82ok, ^bad
  ^l82ok:
    return %v2, %next3 : i64, i64
  ^bad:
    return %cm1, %c0 : i64, i64
  }

  // DER INTEGER at key[off] inside key[0..end) holding a non-negative value
  // in minimal form (X.690 §8.3).  Returns (magnitude offset, magnitude
  // length, offset after the TLV): the magnitude drops the sign octet 00 of
  // a value with its top bit set, so it starts with a nonzero octet unless
  // the value is 0 (one 00 octet).  Length -1 on error.
  func.func private @der_uint(%key: !llvm.ptr, %off: i64, %end: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %x80 = arith.constant 128 : i64
    %in = arith.cmpi slt, %off, %end : i64
    cf.cond_br %in, ^tag, ^bad
  ^tag:
    %t = func.call @byte(%key, %off) : (!llvm.ptr, i64) -> i64
    %is_int = arith.cmpi eq, %t, %c2 : i64
    cf.cond_br %is_int, ^len, ^bad
  ^len:
    %lo = arith.addi %off, %c1 : i64
    %l:2 = func.call @der_len(%key, %lo, %end) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %next = arith.addi %l#1, %l#0 : i64
    %nonempty = arith.cmpi sge, %l#0, %c1 : i64
    %fits = arith.cmpi sle, %next, %end : i64
    %lok = arith.andi %nonempty, %fits : i1
    cf.cond_br %lok, ^content, ^bad
  ^content:
    %v0 = func.call @byte(%key, %l#1) : (!llvm.ptr, i64) -> i64
    %neg = arith.cmpi uge, %v0, %x80 : i64
    cf.cond_br %neg, ^bad, ^sign
  ^sign:
    %lead0 = arith.cmpi eq, %v0, %c0 : i64
    %multi = arith.cmpi sge, %l#0, %c2 : i64
    %padded = arith.andi %lead0, %multi : i1
    cf.cond_br %padded, ^pad, ^plain
  ^pad:
    %o1 = arith.addi %l#1, %c1 : i64
    %v1 = func.call @byte(%key, %o1) : (!llvm.ptr, i64) -> i64
    %needed = arith.cmpi uge, %v1, %x80 : i64
    %len1 = arith.subi %l#0, %c1 : i64
    cf.cond_br %needed, ^padok, ^bad
  ^padok:
    return %o1, %len1, %next : i64, i64, i64
  ^plain:
    return %l#1, %l#0, %next : i64, i64, i64
  ^bad:
    return %c0, %cm1, %c0 : i64, i64, i64
  }

  // Parses and validates key into the workspace (layout above).  Returns
  // the modulus bit length or -1.
  func.func private @rsa_parse(%key: !llvm.ptr, %klen: i64, %ws: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %c48 = arith.constant 48 : i64
    %c256 = arith.constant 256 : i64
    %c512 = arith.constant 512 : i64
    %c2048 = arith.constant 2048 : i64
    %c4096 = arith.constant 4096 : i64
    %z32 = arith.constant 0 : i32
    %hdr = arith.cmpi sge, %klen, %c2 : i64
    cf.cond_br %hdr, ^seq, ^bad
  ^seq:
    %t = func.call @byte(%key, %c0) : (!llvm.ptr, i64) -> i64
    %is_seq = arith.cmpi eq, %t, %c48 : i64
    cf.cond_br %is_seq, ^seqlen, ^bad
  ^seqlen:
    %sl:2 = func.call @der_len(%key, %c1, %klen) : (!llvm.ptr, i64, i64) -> (i64, i64)
    %send = arith.addi %sl#1, %sl#0 : i64
    %sl_ok = arith.cmpi sge, %sl#0, %c0 : i64
    %whole = arith.cmpi eq, %send, %klen : i64
    %seq_ok = arith.andi %sl_ok, %whole : i1
    cf.cond_br %seq_ok, ^modulus, ^bad
  ^modulus:
    %nm:3 = func.call @der_uint(%key, %sl#1, %klen) : (!llvm.ptr, i64, i64) -> (i64, i64, i64)
    %nlo = arith.cmpi sge, %nm#1, %c256 : i64
    %nhi = arith.cmpi sle, %nm#1, %c512 : i64
    %nsize = arith.andi %nlo, %nhi : i1
    cf.cond_br %nsize, ^nbits, ^bad
  ^nbits:
    %top = func.call @byte(%key, %nm#0) : (!llvm.ptr, i64) -> i64
    %tb = func.call @bitlen8(%top) : (i64) -> i64
    %km1 = arith.subi %nm#1, %c1 : i64
    %kb = arith.muli %km1, %c8 : i64
    %bits = arith.addi %kb, %tb : i64
    %blo = arith.cmpi sge, %bits, %c2048 : i64
    %bhi = arith.cmpi sle, %bits, %c4096 : i64
    %brange = arith.andi %blo, %bhi : i1
    %nlast_i = arith.addi %nm#0, %km1 : i64
    %nlast = func.call @byte(%key, %nlast_i) : (!llvm.ptr, i64) -> i64
    %nodd_b = arith.andi %nlast, %c1 : i64
    %nodd = arith.cmpi eq, %nodd_b, %c1 : i64
    %n_ok = arith.andi %brange, %nodd : i1
    cf.cond_br %n_ok, ^exponent, ^bad
  ^exponent:
    %em:3 = func.call @der_uint(%key, %nm#2, %klen) : (!llvm.ptr, i64, i64) -> (i64, i64, i64)
    %e_some = arith.cmpi sge, %em#1, %c1 : i64
    %e_end = arith.cmpi eq, %em#2, %klen : i64
    %e_tlv = arith.andi %e_some, %e_end : i1
    cf.cond_br %e_tlv, ^evalue, ^bad
  ^evalue:
    // odd, not 1 (so >= 3), shorter than n or equal-length and smaller
    %elm1 = arith.subi %em#1, %c1 : i64
    %elast_i = arith.addi %em#0, %elm1 : i64
    %elast = func.call @byte(%key, %elast_i) : (!llvm.ptr, i64) -> i64
    %eodd_b = arith.andi %elast, %c1 : i64
    %eodd = arith.cmpi eq, %eodd_b, %c1 : i64
    %e0 = func.call @byte(%key, %em#0) : (!llvm.ptr, i64) -> i64
    %elong = arith.cmpi sge, %em#1, %c2 : i64
    %e0big = arith.cmpi uge, %e0, %c3 : i64
    %ege3 = arith.ori %elong, %e0big : i1
    %e_ok1 = arith.andi %eodd, %ege3 : i1
    %eshort = arith.cmpi slt, %em#1, %nm#1 : i64
    %esame = arith.cmpi eq, %em#1, %nm#1 : i64
    cf.cond_br %e_ok1, ^elt, ^bad
  ^elt:
    cf.cond_br %esame, ^ecmp, ^elt2
  ^ecmp:
    %ep = llvm.getelementptr %key[%em#0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %np = llvm.getelementptr %key[%nm#0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %d = llvm.call @memcmp(%ep, %np, %nm#1) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %below = arith.cmpi slt, %d, %z32 : i32
    cf.cond_br %below, ^good, ^bad
  ^elt2:
    cf.cond_br %eshort, ^good, ^bad
  ^good:
    // nl: the limbs of n rounded up to 32, 48 or 64 (rsa_exp is compiled
    // for those three; zero high limbs keep R = 2^(64 nl) > n).
    %k7 = arith.addi %nm#1, %c7 : i64
    %nlr = arith.shrui %k7, %c3 : i64
    %l32 = arith.constant 32 : i64
    %l48 = arith.constant 48 : i64
    %l64 = arith.constant 64 : i64
    %le32 = arith.cmpi ule, %nlr, %l32 : i64
    %le48 = arith.cmpi ule, %nlr, %l48 : i64
    %nl48 = arith.select %le48, %l48, %l64 : i64
    %nl = arith.select %le32, %l32, %nl48 : i64
    layout.store %nm#1, %ws, @rsa_ws::@k : i64, !llvm.ptr
    layout.store %nl, %ws, @rsa_ws::@nl : i64, !llvm.ptr
    layout.store %em#0, %ws, @rsa_ws::@exp_off : i64, !llvm.ptr
    layout.store %em#1, %ws, @rsa_ws::@exp_len : i64, !llvm.ptr
    layout.store %bits, %ws, @rsa_ws::@bits : i64, !llvm.ptr
    %np2 = llvm.getelementptr %key[%nm#0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %na = layout.addr %ws, @rsa_ws::@n : !llvm.ptr
    func.call @os2ip(%na, %nl, %np2, %nm#1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %n0 = llvm.load %na : !llvm.ptr -> i64
    %ninv = func.call @neg_inv64(%n0) : (i64) -> i64
    layout.store %ninv, %ws, @rsa_ws::@ninv : i64, !llvm.ptr
    return %bits : i64
  ^bad:
    return %cm1 : i64
  }

  // RSAVP1 (§5.2.2) for a parsed key and a k-byte signature: em[0..k) =
  // I2OSP(s^e mod n, k).  Returns 1, or 0 when s >= n.
  func.func private @rsa_public(%key: !llvm.ptr, %ws: !llvm.ptr, %sig: !llvm.ptr, %em: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %k = layout.load %ws, @rsa_ws::@k : !llvm.ptr -> i64
    %nl = layout.load %ws, @rsa_ws::@nl : !llvm.ptr -> i64
    %n = layout.addr %ws, @rsa_ws::@n : !llvm.ptr
    %b = layout.addr %ws, @rsa_ws::@b : !llvm.ptr
    func.call @os2ip(%b, %nl, %sig, %k) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %in_range = func.call @lt(%b, %n, %nl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r = scf.if %in_range -> (i64) {
      %is32 = arith.cmpi eq, %nl, %c32 : i64
      %is48 = arith.cmpi eq, %nl, %c48 : i64
      scf.if %is32 {
        func.call @rsa_exp(%key, %ws, %em, %c32) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      } else {
        scf.if %is48 {
          func.call @rsa_exp(%key, %ws, %em, %c48) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
        } else {
          func.call @rsa_exp(%key, %ws, %em, %c64) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
        }
      }
      scf.yield %c1 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // em = I2OSP(b^e mod n, k) for b < n in ws, nl (32, 48 or 64) static.
  // R^2 mod n without division: 2^(bits - 1) doubled modulo n
  // 64 nl - bits + 1 + nl times is R 2^nl mod n, six Montgomery squarings
  // make it R 2^(64 nl) = R^2.  Then b R = montmul(b, R^2), a = b R and,
  // left to right over the exponent bits below the top one (HAC 14.79),
  // a = a^2 R^-1 (montsqr) and a = a b R^-1 where the bit is set: e = 65537
  // costs 16 squarings and one multiplication; a 1 R^-1 leaves the domain.
  func.func private @rsa_exp(%key: !llvm.ptr, %ws: !llvm.ptr, %em: !llvm.ptr, %nl: i64 {ring0.static}) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %z8 = arith.constant 0 : i8
    %k = layout.load %ws, @rsa_ws::@k : !llvm.ptr -> i64
    %eo = layout.load %ws, @rsa_ws::@exp_off : !llvm.ptr -> i64
    %el = layout.load %ws, @rsa_ws::@exp_len : !llvm.ptr -> i64
    %bits = layout.load %ws, @rsa_ws::@bits : !llvm.ptr -> i64
    %ninv = layout.load %ws, @rsa_ws::@ninv : !llvm.ptr -> i64
    %n = layout.addr %ws, @rsa_ws::@n : !llvm.ptr
    %x = layout.addr %ws, @rsa_ws::@x : !llvm.ptr
    %b = layout.addr %ws, @rsa_ws::@b : !llvm.ptr
    %a = layout.addr %ws, @rsa_ws::@a : !llvm.ptr
    %t = layout.addr %ws, @rsa_ws::@t : !llvm.ptr
    %nbytes = arith.muli %nl, %c8 : i64
    "llvm.intr.memset"(%x, %z8, %nbytes) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %tbit = arith.subi %bits, %c1 : i64
    %tli = arith.shrui %tbit, %c6 : i64
    %tsh = arith.andi %tbit, %c63 : i64
    %tv = arith.shli %c1, %tsh : i64
    %xt = llvm.getelementptr %x[%tli] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %tv, %xt : i64, !llvm.ptr
    %rbits = arith.muli %nl, %c64 : i64
    %gap = arith.subi %rbits, %bits : i64
    %gap1 = arith.addi %gap, %c1 : i64
    %ndbl = arith.addi %gap1, %nl : i64
    scf.for %i = %c0 to %ndbl step %c1 : i64 {
      func.call @dbl_mod(%x, %n, %nl, %t) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    }
    scf.for %i2 = %c0 to %c6 step %c1 : i64 {
      func.call @montsqr(%x, %x, %n, %nl, %ninv, %t) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> ()
    }
    func.call @montmul(%b, %b, %x, %n, %nl, %ninv, %t) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> ()
    "llvm.intr.memcpy"(%a, %b, %nbytes) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %etop = func.call @byte(%key, %eo) : (!llvm.ptr, i64) -> i64
    %etb = func.call @bitlen8(%etop) : (i64) -> i64
    %elm1 = arith.subi %el, %c1 : i64
    %elb = arith.muli %elm1, %c8 : i64
    %ebits = arith.addi %elb, %etb : i64
    %steps = arith.subi %ebits, %c1 : i64
    %elast = arith.addi %eo, %elm1 : i64
    scf.for %j = %c0 to %steps step %c1 : i64 {
      func.call @montsqr(%a, %a, %n, %nl, %ninv, %t) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> ()
      %bi0 = arith.subi %steps, %c1 : i64
      %bi = arith.subi %bi0, %j : i64
      %byi = arith.shrui %bi, %c3 : i64
      %bo = arith.subi %elast, %byi : i64
      %ebyte = func.call @byte(%key, %bo) : (!llvm.ptr, i64) -> i64
      %bsh = arith.andi %bi, %c7 : i64
      %eb = arith.shrui %ebyte, %bsh : i64
      %ebit = arith.andi %eb, %c1 : i64
      %set = arith.cmpi ne, %ebit, %c0 : i64
      scf.if %set {
        func.call @montmul(%a, %a, %b, %n, %nl, %ninv, %t) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> ()
      }
    }
    "llvm.intr.memset"(%x, %z8, %nbytes) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    llvm.store %c1, %x : i64, !llvm.ptr
    func.call @montmul(%a, %a, %x, %n, %nl, %ninv, %t) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> ()
    func.call @i2osp(%em, %k, %a) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    return
  }

  // Digest length of hash_id, or -1.
  func.func private @hash_len(%id: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %cm1 = arith.constant -1 : i64
    %is1 = arith.cmpi eq, %id, %c1 : i64
    %is2 = arith.cmpi eq, %id, %c2 : i64
    %is3 = arith.cmpi eq, %id, %c3 : i64
    %v3 = arith.select %is3, %c64, %cm1 : i64
    %v2 = arith.select %is2, %c48, %v3 : i64
    %v1 = arith.select %is1, %c32, %v2 : i64
    return %v1 : i64
  }

  // out = Hash_id(data[0..n)) for a valid hash_id.
  func.func private @hash(%id: i64, %out: !llvm.ptr, %data: !llvm.ptr, %n: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %is1 = arith.cmpi eq, %id, %c1 : i64
    %is2 = arith.cmpi eq, %id, %c2 : i64
    scf.if %is1 {
      algo.hash sha256 %out, %data, %n
    } else {
      scf.if %is2 {
        algo.hash sha384 %out, %data, %n
      } else {
        algo.hash sha512 %out, %data, %n
      }
    }
    return
  }

  func.func @rsa_key_bits(%key: !llvm.ptr, %klen: i64) -> i64 {
    %wsz = layout.size @rsa_ws
    %ws = llvm.alloca %wsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %bits = func.call @rsa_parse(%key, %klen, %ws) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    return %bits : i64
  }

  func.func @rsa_pkcs1_verify(%key: !llvm.ptr, %klen: i64, %hash_id: i64, %hash: !llvm.ptr, %hlen: i64, %sig: !llvm.ptr, %slen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c19 = arith.constant 19 : i64
    %c255 = arith.constant 255 : i64
    %cm1 = arith.constant -1 : i64
    %z32 = arith.constant 0 : i32
    %n1 = arith.constant 1 : i32
    %wsz = layout.size @rsa_ws
    %ws = llvm.alloca %wsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %em = llvm.alloca %n1 x !llvm.array<512 x i8> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %bits = func.call @rsa_parse(%key, %klen, %ws) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %hl = func.call @hash_len(%hash_id) : (i64) -> i64
    %kok = arith.cmpi sge, %bits, %c0 : i64
    %hok = arith.cmpi sge, %hl, %c0 : i64
    %supported = arith.andi %kok, %hok : i1
    cf.cond_br %supported, ^lengths, ^unsupported
  ^lengths:
    %k = layout.load %ws, @rsa_ws::@k : !llvm.ptr -> i64
    %hmatch = arith.cmpi eq, %hlen, %hl : i64
    %smatch = arith.cmpi eq, %slen, %k : i64
    %lok = arith.andi %hmatch, %smatch : i1
    cf.cond_br %lok, ^public, ^invalid
  ^public:
    %pv = func.call @rsa_public(%key, %ws, %sig, %em) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %pok = arith.cmpi eq, %pv, %c1 : i64
    cf.cond_br %pok, ^encoding, ^invalid
  ^encoding:
    // EM = 00 01 PS 00 T, T = DigestInfo prefix || hash, PS = FF x (k - tLen - 3)
    %tlen = arith.addi %c19, %hl : i64
    %sep0 = arith.subi %k, %tlen : i64
    %sep = arith.subi %sep0, %c1 : i64
    %b0 = func.call @byte(%em, %c0) : (!llvm.ptr, i64) -> i64
    %b1 = func.call @byte(%em, %c1) : (!llvm.ptr, i64) -> i64
    %bs = func.call @byte(%em, %sep) : (!llvm.ptr, i64) -> i64
    %ps = scf.for %i = %c2 to %sep step %c1 iter_args(%ok = %c1) -> (i64) : i64 {
      %v = func.call @byte(%em, %i) : (!llvm.ptr, i64) -> i64
      %ff = arith.cmpi eq, %v, %c255 : i64
      %f = arith.extui %ff : i1 to i64
      %ok2 = arith.andi %ok, %f : i64
      scf.yield %ok2 : i64
    }
    %z0 = arith.cmpi eq, %b0, %c0 : i64
    %o1 = arith.cmpi eq, %b1, %c1 : i64
    %zs = arith.cmpi eq, %bs, %c0 : i64
    %psok = arith.cmpi eq, %ps, %c1 : i64
    %h1 = arith.andi %z0, %o1 : i1
    %h2 = arith.andi %h1, %zs : i1
    %h3 = arith.andi %h2, %psok : i1
    cf.cond_br %h3, ^digest_info, ^invalid
  ^digest_info:
    %di = llvm.mlir.addressof @rsa_di : !llvm.ptr
    %hm1 = arith.subi %hash_id, %c1 : i64
    %dio = arith.muli %hm1, %c19 : i64
    %dip = llvm.getelementptr %di[%dio] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %to = arith.addi %sep, %c1 : i64
    %tp = llvm.getelementptr %em[%to] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %hp = llvm.getelementptr %tp[19] : (!llvm.ptr) -> !llvm.ptr, i8
    %d1 = llvm.call @memcmp(%tp, %dip, %c19) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %d2 = llvm.call @memcmp(%hp, %hash, %hl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %e1 = arith.cmpi eq, %d1, %z32 : i32
    %e2 = arith.cmpi eq, %d2, %z32 : i32
    %match = arith.andi %e1, %e2 : i1
    %r = arith.extui %match : i1 to i64
    return %r : i64
  ^invalid:
    return %c0 : i64
  ^unsupported:
    return %cm1 : i64
  }

  // db[0..dblen) ^= MGF1(seed[0..hl), dblen) (RFC 8017 §B.2.1) with
  // hash_id; buf holds hl + 4 bytes, out hl.
  func.func private @mgf1_xor(%id: i64, %hl: i64, %seed: !llvm.ptr, %db: !llvm.ptr, %dblen: i64, %buf: !llvm.ptr, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    "llvm.intr.memcpy"(%buf, %seed, %hl) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %ctr = llvm.getelementptr %buf[%hl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %inlen = arith.addi %hl, %c4 : i64
    %hm1 = arith.subi %hl, %c1 : i64
    %up = arith.addi %dblen, %hm1 : i64
    %nblk = arith.divui %up, %hl : i64
    scf.for %c = %c0 to %nblk step %c1 : i64 {
      // C = I2OSP(counter, 4)
      %s3 = arith.shrui %c, %c24 : i64
      %s2 = arith.shrui %c, %c16 : i64
      %s1 = arith.shrui %c, %c8 : i64
      func.call @setbyte(%ctr, %c0, %s3) : (!llvm.ptr, i64, i64) -> ()
      func.call @setbyte(%ctr, %c1, %s2) : (!llvm.ptr, i64, i64) -> ()
      func.call @setbyte(%ctr, %c2, %s1) : (!llvm.ptr, i64, i64) -> ()
      func.call @setbyte(%ctr, %c3, %c) : (!llvm.ptr, i64, i64) -> ()
      func.call @hash(%id, %out, %buf, %inlen) : (i64, !llvm.ptr, !llvm.ptr, i64) -> ()
      %base = arith.muli %c, %hl : i64
      %left = arith.subi %dblen, %base : i64
      %short = arith.cmpi slt, %left, %hl : i64
      %cnt = arith.select %short, %left, %hl : i64
      scf.for %j = %c0 to %cnt step %c1 : i64 {
        %di = arith.addi %base, %j : i64
        %dv = func.call @byte(%db, %di) : (!llvm.ptr, i64) -> i64
        %mv = func.call @byte(%out, %j) : (!llvm.ptr, i64) -> i64
        %xv = arith.xori %dv, %mv : i64
        func.call @setbyte(%db, %di, %xv) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  func.func @rsa_pss_verify(%key: !llvm.ptr, %klen: i64, %hash_id: i64, %mhash: !llvm.ptr, %hlen: i64, %sig: !llvm.ptr, %slen: i64, %salt_len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %cbc = arith.constant 188 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %z8 = arith.constant 0 : i8
    %z32 = arith.constant 0 : i32
    %n1 = arith.constant 1 : i32
    %wsz = layout.size @rsa_ws
    %ws = llvm.alloca %wsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %em = llvm.alloca %n1 x !llvm.array<512 x i8> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %mp = llvm.alloca %n1 x !llvm.array<520 x i8> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %buf = llvm.alloca %n1 x !llvm.array<68 x i8> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %hout = llvm.alloca %n1 x !llvm.array<64 x i8> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %bits = func.call @rsa_parse(%key, %klen, %ws) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %hl = func.call @hash_len(%hash_id) : (i64) -> i64
    %kok = arith.cmpi sge, %bits, %c0 : i64
    %hok = arith.cmpi sge, %hl, %c0 : i64
    %supported = arith.andi %kok, %hok : i1
    cf.cond_br %supported, ^lengths, ^unsupported
  ^lengths:
    %k = layout.load %ws, @rsa_ws::@k : !llvm.ptr -> i64
    %hmatch = arith.cmpi eq, %hlen, %hl : i64
    %smatch = arith.cmpi eq, %slen, %k : i64
    %saltok = arith.cmpi sge, %salt_len, %cm1 : i64
    %l1 = arith.andi %hmatch, %smatch : i1
    %lok = arith.andi %l1, %saltok : i1
    cf.cond_br %lok, ^public, ^invalid
  ^public:
    %pv = func.call @rsa_public(%key, %ws, %sig, %em) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %pok = arith.cmpi eq, %pv, %c1 : i64
    cf.cond_br %pok, ^embits, ^invalid
  ^embits:
    // emBits = modBits - 1, emLen = ceil(emBits / 8): when emLen = k - 1
    // the leading octet of I2OSP(m, k) must be 0 (§8.1.2 step 2c)
    %embits = arith.subi %bits, %c1 : i64
    %eb7 = arith.addi %embits, %c7 : i64
    %emlen = arith.divui %eb7, %c8 : i64
    %off = arith.subi %k, %emlen : i64
    %lead = func.call @byte(%em, %c0) : (!llvm.ptr, i64) -> i64
    %lead_nz = arith.cmpi ne, %lead, %c0 : i64
    %has_off = arith.cmpi eq, %off, %c1 : i64
    %too_big = arith.andi %has_off, %lead_nz : i1
    %e = llvm.getelementptr %em[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    // §9.1.2 steps 3, 4 and 6
    %sl0 = arith.maxsi %salt_len, %c0 : i64
    %need0 = arith.addi %hl, %sl0 : i64
    %need = arith.addi %need0, %c2 : i64
    %short = arith.cmpi slt, %emlen, %need : i64
    %eml1 = arith.subi %emlen, %c1 : i64
    %trail = func.call @byte(%e, %eml1) : (!llvm.ptr, i64) -> i64
    %bc = arith.cmpi eq, %trail, %cbc : i64
    %zbits0 = arith.muli %emlen, %c8 : i64
    %zbits = arith.subi %zbits0, %embits : i64
    %msh = arith.subi %c8, %zbits : i64
    %top0 = arith.shli %c255, %msh : i64
    %topmask = arith.andi %top0, %c255 : i64
    %first = func.call @byte(%e, %c0) : (!llvm.ptr, i64) -> i64
    %topbits = arith.andi %first, %topmask : i64
    %topclear = arith.cmpi eq, %topbits, %c0 : i64
    %f1 = arith.ori %too_big, %short : i1
    %fits = arith.xori %f1, %true : i1
    %fmt1 = arith.andi %fits, %bc : i1
    %fmt = arith.andi %fmt1, %topclear : i1
    cf.cond_br %fmt, ^unmask, ^invalid
  ^unmask:
    // steps 5, 7-9: DB = maskedDB xor MGF1(H, dbLen), top bits cleared
    %dblen = arith.subi %eml1, %hl : i64
    %h = llvm.getelementptr %e[%dblen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @mgf1_xor(%hash_id, %hl, %h, %e, %dblen, %buf, %hout) : (i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
    %low = arith.shrui %c255, %zbits : i64
    %db0 = func.call @byte(%e, %c0) : (!llvm.ptr, i64) -> i64
    %db0m = arith.andi %db0, %low : i64
    func.call @setbyte(%e, %c0, %db0m) : (!llvm.ptr, i64, i64) -> ()
    // step 10: DB = 00..00 01 salt; p = index of the first nonzero octet
    %p = scf.for %i = %c0 to %dblen step %c1 iter_args(%pos = %dblen) -> (i64) : i64 {
      %v = func.call @byte(%e, %i) : (!llvm.ptr, i64) -> i64
      %nz = arith.cmpi ne, %v, %c0 : i64
      %unset = arith.cmpi eq, %pos, %dblen : i64
      %hit = arith.andi %nz, %unset : i1
      %np = arith.select %hit, %i, %pos : i64
      scf.yield %np : i64
    }
    %found = arith.cmpi slt, %p, %dblen : i64
    cf.cond_br %found, ^one, ^invalid
  ^one:
    %pv1 = func.call @byte(%e, %p) : (!llvm.ptr, i64) -> i64
    %is_one = arith.cmpi eq, %pv1, %c1 : i64
    %slt0 = arith.subi %dblen, %p : i64
    %sl = arith.subi %slt0, %c1 : i64
    %any = arith.cmpi eq, %salt_len, %cm1 : i64
    %exact = arith.cmpi eq, %salt_len, %sl : i64
    %slok = arith.ori %any, %exact : i1
    %ok10 = arith.andi %is_one, %slok : i1
    cf.cond_br %ok10, ^rehash, ^invalid
  ^rehash:
    // steps 11-14: H' = Hash(00 x 8 || mHash || salt) must equal H
    "llvm.intr.memset"(%mp, %z8, %c8) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %mph = llvm.getelementptr %mp[8] : (!llvm.ptr) -> !llvm.ptr, i8
    "llvm.intr.memcpy"(%mph, %mhash, %hl) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %mps = llvm.getelementptr %mph[%hl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %so = arith.addi %p, %c1 : i64
    %salt = llvm.getelementptr %e[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    "llvm.intr.memcpy"(%mps, %salt, %sl) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %mlen0 = arith.addi %c8, %hl : i64
    %mlen = arith.addi %mlen0, %sl : i64
    func.call @hash(%hash_id, %hout, %mp, %mlen) : (i64, !llvm.ptr, !llvm.ptr, i64) -> ()
    %d = llvm.call @memcmp(%hout, %h, %hl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %same = arith.cmpi eq, %d, %z32 : i32
    %r = arith.extui %same : i1 to i64
    return %r : i64
  ^invalid:
    return %c0 : i64
  ^unsupported:
    return %cm1 : i64
  }
}
