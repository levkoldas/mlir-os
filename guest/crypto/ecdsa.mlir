// ECDSA signature verification over the NIST prime curves P-256, P-384
// and P-521 (secp256r1, secp384r1, secp521r1) and the DER signature
// encoding.  P-256 verification and the P-256 private-key operations
// (ecdsa_p256_pubkey / draw / keygen / sign, ecdh_p256) are the dedicated
// 4 x 64-bit code of crypto/p256.mlir; this module serves P-384 and P-521
// with one generic routine and hands curve 1 to p256_verify.
//
//   curve: 1 P-256, 2 P-384, 3 P-521; L = 32 / 48 / 66 is the byte length of
//   scalars and coordinates.  Every function returns 0 for another curve.
//
//   ecdsa_verify(curve, hash, hlen, r[L], s[L], pub[1 + 2L]) -> 1 valid | 0
//       r, s: L-byte big-endian integers; pub: SEC 1 §2.3.3 uncompressed
//       point 04 || X || Y; hash: hlen >= 0 bytes (any digest length).
//   ecdsa_verify_der(curve, hash, hlen, sig, siglen, pub, publen) -> 1 | 0
//       sig: DER ECDSA-Sig-Value ::= SEQUENCE { r INTEGER, s INTEGER }
//       (SEC 1 §C.5, RFC 5480 §2.2) in strict X.690 §10 DER: the SEQUENCE
//       length in short form, or in the long form 81 xx only when it is
//       at least 128 (P-521); minimal non-negative INTEGERs of 1..L+1
//       content octets with short-form lengths; no trailing bytes; publen
//       must be 1 + 2L.
//   ecdsa_point_valid(curve, pub, publen) -> 1 | 0
//       SEC 1 §3.2.2.1 public key validation: publen = 1 + 2L, tag 04,
//       X, Y in [0, p), y^2 = x^3 - 3x + b; n Q = O is implied by the
//       cofactor h = 1.
//
//   ecdsa_sig_der(sig64, out, cap) -> length | -90 (EMSGSIZE: cap too small)
//       DER ECDSA-Sig-Value of the P-256 r || s with minimal INTEGERs
//       (leading zero octets dropped, a 00 sign octet before a high bit),
//       short-form lengths, at most 72 bytes: what ecdsa_verify_der accepts.
//
// Curves (SP 800-186 §3.2.1.3-3.2.1.5, SEC 2 v2 §2.4.2, §2.5.1, §2.6.1):
// y^2 = x^3 - 3x + b over GF(p) with p = 2^256 - 2^224 + 2^192 + 2^96 - 1,
// 2^384 - 2^128 - 2^96 + 2^32 - 1 and 2^521 - 1; base point G of prime
// order n, cofactor 1.  The tables below hold p, n, b, G and L per curve.
//
// Verification (FIPS 186-5 §6.4.2, SEC 1 v2 §4.1.4): r, s in [1, n-1]; Q
// validated as above; e = the leftmost min(8 hlen, bitlen(n)) bits of hash
// (SEC 1 §4.1.3 step 5) reduced mod n; w = s^-1 mod n, u1 = e w,
// u2 = r w; R = u1 G + u2 Q must not be the point at infinity; valid iff
// x_R mod n = r.
//
// Arithmetic: field elements and scalars are nl = 4 / 6 / 9 little-endian
// 64-bit limbs (stored in 9-limb slots) kept fully reduced in [0, m).
// Multiplication is Montgomery (R = 2^(64 nl)) by the CIOS method (Koc,
// Acar, Kaliski, "Analyzing and comparing Montgomery multiplication
// algorithms", IEEE Micro 1996): 2 nl^2 64x64->128 products per
// multiplication; one routine serves p and n through a modulus descriptor
// (P-521's p = 2^521 - 1 needs no special reduction; its -p^-1 mod 2^64
// is 1), and the curve's nl is a ring0.static argument from the public
// entry points down (verify_curve, point_valid_curve), so each curve gets
// its own copy with constant-trip limb loops that LLVM unrolls and whose
// limb arrays it keeps in registers.  Inversion is Fermat, a^(m-2) by
// left-to-right square-and-multiply.  Points are Jacobian (X:Y:Z) with
// x = X/Z^2, y = Y/Z^3 and infinity as Z = 0; doubling dbl-2001-b (a = -3,
// 3M + 5S) and addition add-2007-bl (11M + 5S) from the Explicit-Formulas
// Database (hyperelliptic.org/EFD/g1p/auto-shortw-jacobian-3.html), with
// P = O, Q = O, P = Q and P = -Q handled explicitly.  u1 G + u2 Q uses
// Shamir-Straus with a joint 2-bit window (ElGamal, IEEE Trans. IT 1985;
// HAC Alg. 14.88 with w = 2): the table i G + j Q (i, j < 4, 13 point
// operations), then per 2 bits two doublings and one addition unless both
// digits are 0.
//
// Cost per verification, with t = bitlen(n) = 384 / 521: t doublings (8
// field multiplications each), on average 15t/32 additions (16 each), the
// table and two Fermat inversions (s mod n, Z mod p; at most 2t
// multiplications each): about 7.6k / 10.3k Montgomery multiplications
// of 72 / 162 limb products, constant in the input sizes (O(1) beyond
// hashing, which the caller does).  Every input of verification is
// public, so that code is variable-time (the masked selects of sel_n go
// through native.value_barrier all the same).  Stack only (about 4 KiB at the
// deepest call), no heap.  P-256 (curve 1) is verified by p256_verify
// (crypto/p256.mlir); its table here serves ecdsa_point_valid.
module {
  llvm.func @p256_verify(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64

  // Curve tables, 70 i64 each, are layout.struct @ecdsa_curve records
  // holding two @ecdsa_mod descriptors (guest/layout/ecdsa.mlir):
  //   [0, 21)  descriptor of the field prime p
  //   [21, 42) descriptor of the group order n
  //   [42, 51) b, [51, 60) Gx, [60, 69) Gy (plain, little-endian limbs)
  //   [69]     L
  // A modulus descriptor m is: [0] the limb count nl, [1] -m^-1 mod 2^64,
  // [2] bitlen(m), [3, 12) m, [12, 21) R^2 mod m (R = 2^(64 nl)); limbs
  // beyond nl are zero.
  llvm.mlir.global internal constant @ec_p256(dense<[4, 1, 256, 0xFFFFFFFFFFFFFFFF, 0x00000000FFFFFFFF, 0, 0xFFFFFFFF00000001, 0, 0, 0, 0, 0, 3, 0xFFFFFFFBFFFFFFFF, 0xFFFFFFFFFFFFFFFE, 0x00000004FFFFFFFD, 0, 0, 0, 0, 0, 4, 0xCCD1C8AAEE00BC4F, 256, 0xF3B9CAC2FC632551, 0xBCE6FAADA7179E84, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFF00000000, 0, 0, 0, 0, 0, 0x83244C95BE79EEA2, 0x4699799C49BD6FA6, 0x2845B2392B6BEC59, 0x66E12D94F3D95620, 0, 0, 0, 0, 0, 0x3BCE3C3E27D2604B, 0x651D06B0CC53B0F6, 0xB3EBBD55769886BC, 0x5AC635D8AA3A93E7, 0, 0, 0, 0, 0, 0xF4A13945D898C296, 0x77037D812DEB33A0, 0xF8BCE6E563A440F2, 0x6B17D1F2E12C4247, 0, 0, 0, 0, 0, 0xCBB6406837BF51F5, 0x2BCE33576B315ECE, 0x8EE7EB4A7C0F9E16, 0x4FE342E2FE1A7F9B, 0, 0, 0, 0, 0, 32]> : tensor<70xi64>) : !llvm.array<70 x i64>
  llvm.mlir.global internal constant @ec_p384(dense<[6, 0x0000000100000001, 384, 0x00000000FFFFFFFF, 0xFFFFFFFF00000000, 0xFFFFFFFFFFFFFFFE, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 0, 0, 0, 0xFFFFFFFE00000001, 0x0000000200000000, 0xFFFFFFFE00000000, 0x0000000200000000, 1, 0, 0, 0, 0, 6, 0x6ED46089E88FDC45, 384, 0xECEC196ACCC52973, 0x581A0DB248B0A77A, 0xC7634D81F4372DDF, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 0, 0, 0, 0x2D319B2419B409A9, 0xFF3D81E5DF1AA419, 0xBC3E483AFCB82947, 0xD40D49174AAB1CC5, 0x3FB05B7A28266895, 0x0C84EE012B39BF21, 0, 0, 0, 0x2A85C8EDD3EC2AEF, 0xC656398D8A2ED19D, 0x0314088F5013875A, 0x181D9C6EFE814112, 0x988E056BE3F82D19, 0xB3312FA7E23EE7E4, 0, 0, 0, 0x3A545E3872760AB7, 0x5502F25DBF55296C, 0x59F741E082542A38, 0x6E1D3B628BA79B98, 0x8EB1C71EF320AD74, 0xAA87CA22BE8B0537, 0, 0, 0, 0x7A431D7C90EA0E5F, 0x0A60B1CE1D7E819D, 0xE9DA3113B5F0B8C0, 0xF8F41DBD289A147C, 0x5D9E98BF9292DC29, 0x3617DE4A96262C6F, 0, 0, 0, 48]> : tensor<70xi64>) : !llvm.array<70 x i64>
  llvm.mlir.global internal constant @ec_p521(dense<[9, 1, 521, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 511, 0, 0x0000400000000000, 0, 0, 0, 0, 0, 0, 0, 9, 0x1D2F5CCD79A995C7, 521, 0xBB6FB71E91386409, 0x3BB5C9B8899C47AE, 0x7FCC0148F709A5D0, 0x51868783BF2F966B, 0xFFFFFFFFFFFFFFFA, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 511, 0x137CD04DCF15DD04, 0xF707BADCE5547EA3, 0x12A78D38794573FF, 0xD3721EF557F75E06, 0xDD6E23D82E49C7DB, 0xCFF3D142B7756E3E, 0x5BCC6D61A8E567BC, 0x2D8E03D1492D0D45, 61, 0xEF451FD46B503F00, 0x3573DF883D2C34F1, 0x1652C0BD3BB1BF07, 0x56193951EC7E937B, 0xB8B489918EF109E1, 0xA2DA725B99B315F3, 0x929A21A0B68540EE, 0x953EB9618E1C9A1F, 81, 0xF97E7E31C2E5BD66, 0x3348B3C1856A429B, 0xFE1DC127A2FFA8DE, 0xA14B5E77EFE75928, 0xF828AF606B4D3DBA, 0x9C648139053FB521, 0x9E3ECB662395B442, 0x858E06B70404E9CD, 198, 0x88BE94769FD16650, 0x353C7086A272C240, 0xC550B9013FAD0761, 0x97EE72995EF42640, 0x17AFBD17273E662C, 0x98F54449579B4468, 0x5C8A5FB42C7D1BD9, 0x39296A789A3BC004, 280, 66]> : tensor<70xi64>) : !llvm.array<70 x i64>
  llvm.mlir.global internal constant @ec_one(dense<[1, 0, 0, 0, 0, 0, 0, 0, 0]> : tensor<9xi64>) : !llvm.array<9 x i64>
  llvm.mlir.global internal constant @ec_two(dense<[2, 0, 0, 0, 0, 0, 0, 0, 0]> : tensor<9xi64>) : !llvm.array<9 x i64>

  // Curve table for a curve id and whether the id is supported (the
  // pointer is always a valid table, P-256's for unknown ids).
  func.func private @curve_desc(%curve: i64) -> (!llvm.ptr, i1) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %t1 = llvm.mlir.addressof @ec_p256 : !llvm.ptr
    %t2 = llvm.mlir.addressof @ec_p384 : !llvm.ptr
    %t3 = llvm.mlir.addressof @ec_p521 : !llvm.ptr
    %is2 = arith.cmpi eq, %curve, %c2 : i64
    %is3 = arith.cmpi eq, %curve, %c3 : i64
    %s1 = arith.select %is2, %t2, %t1 : !llvm.ptr
    %s2 = arith.select %is3, %t3, %s1 : !llvm.ptr
    %lo = arith.cmpi sge, %curve, %c1 : i64
    %hi = arith.cmpi sle, %curve, %c3 : i64
    %ok = arith.andi %lo, %hi : i1
    return %s2, %ok : !llvm.ptr, i1
  }

  // Element k (a 9-limb slot) of a point or scratch array.
  func.func private @fe(%p: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %c9 = arith.constant 9 : i64
    %o = arith.muli %k, %c9 : i64
    %a = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %a : !llvm.ptr
  }

  // Point k (X, Y, Z: 27 limbs) of a point array.
  func.func private @pt(%p: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %c27 = arith.constant 27 : i64
    %o = arith.muli %k, %c27 : i64
    %a = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %a : !llvm.ptr
  }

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

  // (diff, borrow) = a - b - c with c, borrow in {0, 1}: the 128-bit
  // difference lies in (-2^64, 2^64), so its high word is 0 or all ones.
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

  // r = a + b over nl limbs; returns the carry.  r may alias a or b.
  func.func private @add_n(%r: !llvm.ptr, %a: !llvm.ptr, %b: !llvm.ptr, %nl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cy = scf.for %i = %c0 to %nl step %c1 iter_args(%c = %c0) -> (i64) : i64 {
      %x_p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %x = llvm.load %x_p : !llvm.ptr -> i64
      %y_p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %y = llvm.load %y_p : !llvm.ptr -> i64
      %s:2 = func.call @adc(%x, %y, %c) : (i64, i64, i64) -> (i64, i64)
      %sp1 = llvm.getelementptr %r[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %s#0, %sp1 : i64, !llvm.ptr
      scf.yield %s#1 : i64
    }
    return %cy : i64
  }

  // r = a - b over nl limbs; returns the borrow.  r may alias a or b.
  func.func private @sub_n(%r: !llvm.ptr, %a: !llvm.ptr, %b: !llvm.ptr, %nl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %bw = scf.for %i = %c0 to %nl step %c1 iter_args(%c = %c0) -> (i64) : i64 {
      %x_p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %x = llvm.load %x_p : !llvm.ptr -> i64
      %y_p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %y = llvm.load %y_p : !llvm.ptr -> i64
      %d:2 = func.call @sbb(%x, %y, %c) : (i64, i64, i64) -> (i64, i64)
      %sp2 = llvm.getelementptr %r[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %d#0, %sp2 : i64, !llvm.ptr
      scf.yield %d#1 : i64
    }
    return %bw : i64
  }

  // a < b as nl-limb integers.
  func.func private @lt_n(%a: !llvm.ptr, %b: !llvm.ptr, %nl: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %bw = scf.for %i = %c0 to %nl step %c1 iter_args(%c = %c0) -> (i64) : i64 {
      %x_p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %x = llvm.load %x_p : !llvm.ptr -> i64
      %y_p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %y = llvm.load %y_p : !llvm.ptr -> i64
      %d:2 = func.call @sbb(%x, %y, %c) : (i64, i64, i64) -> (i64, i64)
      scf.yield %d#1 : i64
    }
    %lt = arith.cmpi ne, %bw, %c0 : i64
    return %lt : i1
  }

  func.func private @is_zero_n(%a: !llvm.ptr, %nl: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %o = scf.for %i = %c0 to %nl step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %x_p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %x = llvm.load %x_p : !llvm.ptr -> i64
      %v = arith.ori %acc, %x : i64
      scf.yield %v : i64
    }
    %z = arith.cmpi eq, %o, %c0 : i64
    return %z : i1
  }

  func.func private @eq_n(%a: !llvm.ptr, %b: !llvm.ptr, %nl: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %o = scf.for %i = %c0 to %nl step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %x_p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %x = llvm.load %x_p : !llvm.ptr -> i64
      %y_p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %y = llvm.load %y_p : !llvm.ptr -> i64
      %d = arith.xori %x, %y : i64
      %v = arith.ori %acc, %d : i64
      scf.yield %v : i64
    }
    %z = arith.cmpi eq, %o, %c0 : i64
    return %z : i1
  }

  // r[0, nl) = c ? a : b, limb by limb under the mask -c: both inputs are
  // read in full and no branch or address depends on c.  r may alias a or
  // b.
  func.func private @sel_n(%r: !llvm.ptr, %c: i1, %a: !llvm.ptr, %b: !llvm.ptr, %nl: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cb0 = arith.extui %c : i1 to i64
    %cb = native.value_barrier %cb0 : i64
    %mask = arith.subi %c0, %cb : i64
    scf.for %i = %c0 to %nl step %c1 : i64 {
      %x_p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %x = llvm.load %x_p : !llvm.ptr -> i64
      %y_p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %y = llvm.load %y_p : !llvm.ptr -> i64
      %d = arith.xori %x, %y : i64
      %t = arith.andi %d, %mask : i64
      %v = arith.xori %y, %t : i64
      %r_p = llvm.getelementptr %r[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %r_p : i64, !llvm.ptr
    }
    return
  }

  // Bit i (0 = least significant) of a limb array.
  func.func private @bit(%p: !llvm.ptr, %i: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %w = arith.shrui %i, %c6 : i64
    %sh = arith.andi %i, %c63 : i64
    %v_p = llvm.getelementptr %p[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %v_p : !llvm.ptr -> i64
    %x = arith.shrui %v, %sh : i64
    %b = arith.andi %x, %c1 : i64
    return %b : i64
  }

  // r[0, nl) = the len-byte big-endian integer at s (0 <= len <= 8 nl).
  func.func private @be_load(%r: !llvm.ptr, %s: !llvm.ptr, %len: i64, %nl: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %z8 = arith.constant 0 : i8
    %nb = arith.muli %nl, %c8 : i64
    "llvm.intr.memset"(%r, %z8, %nb) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %last = arith.subi %len, %c1 : i64
    // byte k counted from the least significant end
    scf.for %k = %c0 to %len step %c1 : i64 {
      %idx = arith.subi %last, %k : i64
      %q = llvm.getelementptr %s[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %q : !llvm.ptr -> i8
      %bw = arith.extui %b : i8 to i64
      %w = arith.shrui %k, %c3 : i64
      %bi = arith.andi %k, %c7 : i64
      %sh = arith.muli %bi, %c8 : i64
      %v = arith.shli %bw, %sh : i64
      %old_p = llvm.getelementptr %r[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %old = llvm.load %old_p : !llvm.ptr -> i64
      %new = arith.ori %old, %v : i64
      %sp3 = llvm.getelementptr %r[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %new, %sp3 : i64, !llvm.ptr
    }
    return
  }

  // r = a + b mod m for a, b in [0, m) (m a modulus descriptor).  The sum
  // is below 2m, so one subtraction of m (taken when the sum carried out
  // or did not borrow) reduces it.  r may alias a or b.
  func.func private @mod_add(%r: !llvm.ptr, %a: !llvm.ptr, %b: !llvm.ptr, %m: !llvm.ptr, %nl: i64 {ring0.static}) {
    %c0 = arith.constant 0 : i64
    %n1 = arith.constant 1 : i32
    %s = llvm.alloca %n1 x !llvm.array<9 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %d = llvm.alloca %n1 x !llvm.array<9 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %mm = layout.addr %m, @ecdsa_mod::@m : !llvm.ptr
    %cy = func.call @add_n(%s, %a, %b, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %bw = func.call @sub_n(%d, %s, %mm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %hi = arith.cmpi ne, %cy, %c0 : i64
    %nb = arith.cmpi eq, %bw, %c0 : i64
    %ge = arith.ori %hi, %nb : i1
    func.call @sel_n(%r, %ge, %d, %s, %nl) : (!llvm.ptr, i1, !llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // r = a - b mod m for a, b in [0, m): add m back when the difference
  // borrowed (the carry of that addition is the borrow, dropped).  r may
  // alias a or b.
  func.func private @mod_sub(%r: !llvm.ptr, %a: !llvm.ptr, %b: !llvm.ptr, %m: !llvm.ptr, %nl: i64 {ring0.static}) {
    %c0 = arith.constant 0 : i64
    %n1 = arith.constant 1 : i32
    %s = llvm.alloca %n1 x !llvm.array<9 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %d = llvm.alloca %n1 x !llvm.array<9 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %mm = layout.addr %m, @ecdsa_mod::@m : !llvm.ptr
    %bw = func.call @sub_n(%d, %a, %b, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %cy = func.call @add_n(%s, %d, %mm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %neg = arith.cmpi ne, %bw, %c0 : i64
    func.call @sel_n(%r, %neg, %s, %d, %nl) : (!llvm.ptr, i1, !llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // r = a b R^-1 mod m (CIOS) for a < R and b < m: the running value t
  // (limbs t[0, nl) plus the bit t[nl]) stays below 2m, and one
  // conditional subtraction of m finishes.  r may alias a or b (a is read
  // limb by limb, r is written last).
  func.func private @mont_mul(%r: !llvm.ptr, %a: !llvm.ptr, %b: !llvm.ptr, %m: !llvm.ptr, %nl: i64 {ring0.static}) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c88 = arith.constant 88 : i64
    %z8 = arith.constant 0 : i8
    %n1 = arith.constant 1 : i32
    %t = llvm.alloca %n1 x !llvm.array<11 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %d = llvm.alloca %n1 x !llvm.array<9 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %minv = layout.load %m, @ecdsa_mod::@minv : !llvm.ptr -> i64
    %mm = layout.addr %m, @ecdsa_mod::@m : !llvm.ptr
    %nlm1 = arith.subi %nl, %c1 : i64
    %m0 = llvm.load %mm : !llvm.ptr -> i64
    "llvm.intr.memset"(%t, %z8, %c88) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    scf.for %i = %c0 to %nl step %c1 : i64 {
      %ai_p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %ai = llvm.load %ai_p : !llvm.ptr -> i64
      // t += a_i b
      %ca = scf.for %j = %c0 to %nl step %c1 iter_args(%cj = %c0) -> (i64) : i64 {
        %tj_p = llvm.getelementptr %t[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %tj = llvm.load %tj_p : !llvm.ptr -> i64
        %bj_p = llvm.getelementptr %b[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %bj = llvm.load %bj_p : !llvm.ptr -> i64
        %x:2 = func.call @mac(%ai, %bj, %tj, %cj) : (i64, i64, i64, i64) -> (i64, i64)
        %sp4 = llvm.getelementptr %t[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %x#0, %sp4 : i64, !llvm.ptr
        scf.yield %x#1 : i64
      }
      %tn_p = llvm.getelementptr %t[%nl] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %tn = llvm.load %tn_p : !llvm.ptr -> i64
      %y:2 = func.call @adc(%tn, %ca, %c0) : (i64, i64, i64) -> (i64, i64)
      // t = (t + u m) / 2^64 with u = t0 (-m^-1) mod 2^64
      %t0 = llvm.load %t : !llvm.ptr -> i64
      %u = arith.muli %t0, %minv : i64
      %z:2 = func.call @mac(%u, %m0, %t0, %c0) : (i64, i64, i64, i64) -> (i64, i64)
      %cb = scf.for %k = %c1 to %nl step %c1 iter_args(%ck = %z#1) -> (i64) : i64 {
        %tk_p = llvm.getelementptr %t[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %tk = llvm.load %tk_p : !llvm.ptr -> i64
        %mk_p = llvm.getelementptr %mm[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %mk = llvm.load %mk_p : !llvm.ptr -> i64
        %w:2 = func.call @mac(%u, %mk, %tk, %ck) : (i64, i64, i64, i64) -> (i64, i64)
        %km1 = arith.subi %k, %c1 : i64
        %sp5 = llvm.getelementptr %t[%km1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %w#0, %sp5 : i64, !llvm.ptr
        scf.yield %w#1 : i64
      }
      %v:2 = func.call @adc(%y#0, %cb, %c0) : (i64, i64, i64) -> (i64, i64)
      %sp6 = llvm.getelementptr %t[%nlm1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v#0, %sp6 : i64, !llvm.ptr
      %top = arith.addi %y#1, %v#1 : i64
      %sp7 = llvm.getelementptr %t[%nl] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %top, %sp7 : i64, !llvm.ptr
    }
    %bw = func.call @sub_n(%d, %t, %mm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %th_p = llvm.getelementptr %t[%nl] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %th = llvm.load %th_p : !llvm.ptr -> i64
    %hi = arith.cmpi ne, %th, %c0 : i64
    %nb = arith.cmpi eq, %bw, %c0 : i64
    %ge = arith.ori %hi, %nb : i1
    func.call @sel_n(%r, %ge, %d, %t, %nl) : (!llvm.ptr, i1, !llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // r = a R mod m (into the Montgomery domain) = mont_mul(a, R^2 mod m).
  func.func private @to_mont(%r: !llvm.ptr, %a: !llvm.ptr, %m: !llvm.ptr, %nl: i64 {ring0.static}) {
    %rr = layout.addr %m, @ecdsa_mod::@rr : !llvm.ptr
    func.call @mont_mul(%r, %a, %rr, %m, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // r = a R^-1 mod m (out of the Montgomery domain) = mont_mul(a, 1).
  func.func private @from_mont(%r: !llvm.ptr, %a: !llvm.ptr, %m: !llvm.ptr, %nl: i64 {ring0.static}) {
    %one = llvm.mlir.addressof @ec_one : !llvm.ptr
    func.call @mont_mul(%r, %a, %one, %m, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // r = a^-1 in the Montgomery domain for a != 0 (Fermat: a^(m-2) mod m,
  // m prime).  m - 2 keeps the top bit bitlen(m) - 1 of every modulus
  // here, so the accumulator starts at a and the loop covers the bits
  // below it.
  func.func private @mont_inv(%r: !llvm.ptr, %a: !llvm.ptr, %m: !llvm.ptr, %nl: i64 {ring0.static}) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %n1 = arith.constant 1 : i32
    %e = llvm.alloca %n1 x !llvm.array<9 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %base = llvm.alloca %n1 x !llvm.array<9 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %acc = llvm.alloca %n1 x !llvm.array<9 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %bits = layout.load %m, @ecdsa_mod::@bits : !llvm.ptr -> i64
    %mm = layout.addr %m, @ecdsa_mod::@m : !llvm.ptr
    %two = llvm.mlir.addressof @ec_two : !llvm.ptr
    %bw = func.call @sub_n(%e, %mm, %two, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %nb = arith.muli %nl, %c8 : i64
    "llvm.intr.memcpy"(%base, %a, %nb) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    "llvm.intr.memcpy"(%acc, %a, %nb) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %top = arith.subi %bits, %c1 : i64
    scf.for %j = %c1 to %bits step %c1 : i64 {
      %i = arith.subi %top, %j : i64
      func.call @mont_mul(%acc, %acc, %acc, %m, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      %bi = func.call @bit(%e, %i) : (!llvm.ptr, i64) -> i64
      %set = arith.cmpi ne, %bi, %c0 : i64
      scf.if %set {
        func.call @mont_mul(%acc, %acc, %base, %m, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      }
    }
    "llvm.intr.memcpy"(%r, %acc, %nb) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // GF(p) operations on Montgomery-domain elements (pm: p's descriptor).
  func.func private @fmul(%r: !llvm.ptr, %a: !llvm.ptr, %b: !llvm.ptr, %pm: !llvm.ptr, %nl: i64 {ring0.static}) {
    func.call @mont_mul(%r, %a, %b, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  func.func private @fsqr(%r: !llvm.ptr, %a: !llvm.ptr, %pm: !llvm.ptr, %nl: i64 {ring0.static}) {
    func.call @mont_mul(%r, %a, %a, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  func.func private @fadd(%r: !llvm.ptr, %a: !llvm.ptr, %b: !llvm.ptr, %pm: !llvm.ptr, %nl: i64 {ring0.static}) {
    func.call @mod_add(%r, %a, %b, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  func.func private @fsub(%r: !llvm.ptr, %a: !llvm.ptr, %b: !llvm.ptr, %pm: !llvm.ptr, %nl: i64 {ring0.static}) {
    func.call @mod_sub(%r, %a, %b, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // r = 2p, dbl-2001-b (a = -3).  Infinity (Z = 0) maps to Z3 = 0; no
  // point of the prime-order group has Y = 0.  r may alias p.
  func.func private @pt_dbl(%r: !llvm.ptr, %p: !llvm.ptr, %pm: !llvm.ptr, %nl: i64 {ring0.static}) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c216 = arith.constant 216 : i64
    %n1 = arith.constant 1 : i32
    %s = llvm.alloca %n1 x !llvm.array<72 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %delta = func.call @fe(%s, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %gamma = func.call @fe(%s, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %beta = func.call @fe(%s, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %alpha = func.call @fe(%s, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = func.call @fe(%s, %c4) : (!llvm.ptr, i64) -> !llvm.ptr
    %x3 = func.call @fe(%s, %c5) : (!llvm.ptr, i64) -> !llvm.ptr
    %y3 = func.call @fe(%s, %c6) : (!llvm.ptr, i64) -> !llvm.ptr
    %z3 = func.call @fe(%s, %c7) : (!llvm.ptr, i64) -> !llvm.ptr
    %x1 = func.call @fe(%p, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %y1 = func.call @fe(%p, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %z1 = func.call @fe(%p, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    // delta = Z1^2, gamma = Y1^2, beta = X1 gamma
    func.call @fsqr(%delta, %z1, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fsqr(%gamma, %y1, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fmul(%beta, %x1, %gamma, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    // alpha = 3 (X1 - delta)(X1 + delta)
    func.call @fsub(%t, %x1, %delta, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fadd(%alpha, %x1, %delta, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fmul(%alpha, %t, %alpha, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fadd(%t, %alpha, %alpha, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fadd(%alpha, %t, %alpha, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    // Z3 = (Y1 + Z1)^2 - gamma - delta
    func.call @fadd(%z3, %y1, %z1, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fsqr(%z3, %z3, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fsub(%z3, %z3, %gamma, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fsub(%z3, %z3, %delta, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    // X3 = alpha^2 - 8 beta (beta becomes 4 beta)
    func.call @fadd(%beta, %beta, %beta, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fadd(%beta, %beta, %beta, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fsqr(%x3, %alpha, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fsub(%x3, %x3, %beta, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fsub(%x3, %x3, %beta, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    // Y3 = alpha (4 beta - X3) - 8 gamma^2
    func.call @fsub(%y3, %beta, %x3, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fmul(%y3, %alpha, %y3, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fsqr(%gamma, %gamma, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fadd(%gamma, %gamma, %gamma, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fadd(%gamma, %gamma, %gamma, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fadd(%gamma, %gamma, %gamma, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fsub(%y3, %y3, %gamma, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    "llvm.intr.memcpy"(%r, %x3, %c216) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // r = p + q for finite p, q, add-2007-bl; H = 0 means x_p = x_q, so the
  // result is 2p (S1 = S2) or infinity (q = -p).  r may alias p or q.
  func.func private @pt_add_finite(%r: !llvm.ptr, %p: !llvm.ptr, %q: !llvm.ptr, %pm: !llvm.ptr, %nl: i64 {ring0.static}) {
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
    %c216 = arith.constant 216 : i64
    %z8 = arith.constant 0 : i8
    %n1 = arith.constant 1 : i32
    %s = llvm.alloca %n1 x !llvm.array<135 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %z1z1 = func.call @fe(%s, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %z2z2 = func.call @fe(%s, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %u1 = func.call @fe(%s, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %u2 = func.call @fe(%s, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
    %s1 = func.call @fe(%s, %c4) : (!llvm.ptr, i64) -> !llvm.ptr
    %s2 = func.call @fe(%s, %c5) : (!llvm.ptr, i64) -> !llvm.ptr
    %h = func.call @fe(%s, %c6) : (!llvm.ptr, i64) -> !llvm.ptr
    %rr = func.call @fe(%s, %c7) : (!llvm.ptr, i64) -> !llvm.ptr
    %ii = func.call @fe(%s, %c8) : (!llvm.ptr, i64) -> !llvm.ptr
    %jj = func.call @fe(%s, %c9) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = func.call @fe(%s, %c10) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = func.call @fe(%s, %c11) : (!llvm.ptr, i64) -> !llvm.ptr
    %x3 = func.call @fe(%s, %c12) : (!llvm.ptr, i64) -> !llvm.ptr
    %y3 = func.call @fe(%s, %c13) : (!llvm.ptr, i64) -> !llvm.ptr
    %z3 = func.call @fe(%s, %c14) : (!llvm.ptr, i64) -> !llvm.ptr
    %x1 = func.call @fe(%p, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %y1 = func.call @fe(%p, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %z1 = func.call @fe(%p, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %x2 = func.call @fe(%q, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %y2 = func.call @fe(%q, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %z2 = func.call @fe(%q, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    // U1 = X1 Z2^2, U2 = X2 Z1^2, S1 = Y1 Z2^3, S2 = Y2 Z1^3
    func.call @fsqr(%z1z1, %z1, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fsqr(%z2z2, %z2, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fmul(%u1, %x1, %z2z2, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fmul(%u2, %x2, %z1z1, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fmul(%s1, %y1, %z2, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fmul(%s1, %s1, %z2z2, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fmul(%s2, %y2, %z1, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fmul(%s2, %s2, %z1z1, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    // H = U2 - U1, rr = S2 - S1
    func.call @fsub(%h, %u2, %u1, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @fsub(%rr, %s2, %s1, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %hz = func.call @is_zero_n(%h, %nl) : (!llvm.ptr, i64) -> i1
    scf.if %hz {
      %rz = func.call @is_zero_n(%rr, %nl) : (!llvm.ptr, i64) -> i1
      scf.if %rz {
        func.call @pt_dbl(%r, %p, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      } else {
        "llvm.intr.memset"(%r, %z8, %c216) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      }
    } else {
      // I = (2H)^2, J = H I, r = 2 rr, V = U1 I
      func.call @fadd(%ii, %h, %h, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fsqr(%ii, %ii, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fmul(%jj, %h, %ii, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fadd(%rr, %rr, %rr, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fmul(%v, %u1, %ii, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      // X3 = r^2 - J - 2V
      func.call @fsqr(%x3, %rr, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fsub(%x3, %x3, %jj, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fsub(%x3, %x3, %v, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fsub(%x3, %x3, %v, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      // Y3 = r (V - X3) - 2 S1 J
      func.call @fsub(%y3, %v, %x3, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fmul(%y3, %rr, %y3, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fmul(%t, %s1, %jj, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fsub(%y3, %y3, %t, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fsub(%y3, %y3, %t, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      // Z3 = ((Z1 + Z2)^2 - Z1Z1 - Z2Z2) H
      func.call @fadd(%z3, %z1, %z2, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fsqr(%z3, %z3, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fsub(%z3, %z3, %z1z1, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fsub(%z3, %z3, %z2z2, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fmul(%z3, %z3, %h, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      "llvm.intr.memcpy"(%r, %x3, %c216) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }

  // r = p + q for any p, q (infinity is Z = 0).  r may alias p or q.
  func.func private @pt_add(%r: !llvm.ptr, %p: !llvm.ptr, %q: !llvm.ptr, %pm: !llvm.ptr, %nl: i64 {ring0.static}) {
    %c2 = arith.constant 2 : i64
    %c216 = arith.constant 216 : i64
    %z1 = func.call @fe(%p, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %z2 = func.call @fe(%q, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %pinf = func.call @is_zero_n(%z1, %nl) : (!llvm.ptr, i64) -> i1
    %qinf = func.call @is_zero_n(%z2, %nl) : (!llvm.ptr, i64) -> i1
    scf.if %pinf {
      "llvm.intr.memmove"(%r, %q, %c216) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    } else {
      scf.if %qinf {
        "llvm.intr.memmove"(%r, %p, %c216) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      } else {
        func.call @pt_add_finite(%r, %p, %q, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      }
    }
    return
  }

  // Decodes pub = 04 || X || Y (1 + 2L bytes) into plain limbs x, y and
  // checks the tag, X, Y < p and y^2 = x^3 - 3x + b (SEC 1 §2.3.4,
  // §3.2.2.1).  cd: the curve table.
  func.func private @point_decode(%x: !llvm.ptr, %y: !llvm.ptr, %pub: !llvm.ptr, %cd: !llvm.ptr, %nl: i64 {ring0.static}) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %b4 = arith.constant 4 : i8
    %false = arith.constant false
    %n1 = arith.constant 1 : i32
    %s = llvm.alloca %n1 x !llvm.array<36 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %pm = layout.addr %cd, @ecdsa_curve::@p : !llvm.ptr
    %len = layout.load %cd, @ecdsa_curve::@len : !llvm.ptr -> i64
    %pmod = layout.addr %pm, @ecdsa_mod::@m : !llvm.ptr
    %tag = llvm.load %pub : !llvm.ptr -> i8
    %tok = arith.cmpi eq, %tag, %b4 : i8
    %oy = arith.addi %len, %c1 : i64
    %px = llvm.getelementptr %pub[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %py = llvm.getelementptr %pub[%oy] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @be_load(%x, %px, %len, %nl) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    func.call @be_load(%y, %py, %len, %nl) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %xin = func.call @lt_n(%x, %pmod, %nl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %yin = func.call @lt_n(%y, %pmod, %nl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %rng = arith.andi %xin, %yin : i1
    %pre = arith.andi %tok, %rng : i1
    %ok = scf.if %pre -> (i1) {
      %xm = func.call @fe(%s, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
      %ym = func.call @fe(%s, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
      %lhs = func.call @fe(%s, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
      %rhs = func.call @fe(%s, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
      %bp = layout.addr %cd, @ecdsa_curve::@b : !llvm.ptr
      func.call @to_mont(%xm, %x, %cd, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @to_mont(%ym, %y, %cd, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fsqr(%lhs, %ym, %cd, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      // rhs = (x^2 x - 3x) + b
      func.call @fsqr(%rhs, %xm, %cd, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fmul(%rhs, %rhs, %xm, %cd, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fsub(%rhs, %rhs, %xm, %cd, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fsub(%rhs, %rhs, %xm, %cd, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fsub(%rhs, %rhs, %xm, %cd, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @to_mont(%ym, %bp, %cd, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fadd(%rhs, %rhs, %ym, %cd, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      %on = func.call @eq_n(%lhs, %rhs, %nl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      scf.yield %on : i1
    } else {
      scf.yield %false : i1
    }
    return %ok : i1
  }

  // 1 <= v < n (nm: n's descriptor).
  func.func private @scalar_ok(%v: !llvm.ptr, %nm: !llvm.ptr, %nl: i64 {ring0.static}) -> i1 {
    %true = arith.constant true
    %nmod = layout.addr %nm, @ecdsa_mod::@m : !llvm.ptr
    %z = func.call @is_zero_n(%v, %nl) : (!llvm.ptr, i64) -> i1
    %nz = arith.xori %z, %true : i1
    %lt = func.call @lt_n(%v, %nmod, %nl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %ok = arith.andi %nz, %lt : i1
    return %ok : i1
  }

  // e = the leftmost min(8 hlen, t) bits of hash as an integer (t =
  // bitlen(n)), reduced mod n: the first min(hlen, ceil(t / 8)) bytes,
  // shifted right by the excess over t bits (only when t is not a
  // multiple of 8, P-521); e < 2^t <= 2n, so one subtraction reduces it.
  // hlen >= 0.
  func.func private @hash_to_e(%e: !llvm.ptr, %hash: !llvm.ptr, %hlen: i64, %nm: !llvm.ptr, %nl: i64 {ring0.static}) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %n1 = arith.constant 1 : i32
    %d = llvm.alloca %n1 x !llvm.array<9 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %bits = layout.load %nm, @ecdsa_mod::@bits : !llvm.ptr -> i64
    %nmod = layout.addr %nm, @ecdsa_mod::@m : !llvm.ptr
    %b7 = arith.addi %bits, %c7 : i64
    %nbytes = arith.shrui %b7, %c3 : i64
    %short = arith.cmpi slt, %hlen, %nbytes : i64
    %take = arith.select %short, %hlen, %nbytes : i64
    func.call @be_load(%e, %hash, %take, %nl) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %tbits = arith.muli %take, %c8 : i64
    %over = arith.cmpi sgt, %tbits, %bits : i64
    scf.if %over {
      %sh = arith.subi %tbits, %bits : i64
      %inv = arith.subi %c64, %sh : i64
      %last = arith.subi %nl, %c1 : i64
      scf.for %i = %c0 to %nl step %c1 : i64 {
        %wi_p = llvm.getelementptr %e[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %wi = llvm.load %wi_p : !llvm.ptr -> i64
        %lo = arith.shrui %wi, %sh : i64
        %below = arith.cmpi ult, %i, %last : i64
        %hi = scf.if %below -> (i64) {
          %i1 = arith.addi %i, %c1 : i64
          %wn_p = llvm.getelementptr %e[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %wn = llvm.load %wn_p : !llvm.ptr -> i64
          %up = arith.shli %wn, %inv : i64
          scf.yield %up : i64
        } else {
          scf.yield %c0 : i64
        }
        %wv = arith.ori %lo, %hi : i64
        %sp8 = llvm.getelementptr %e[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %wv, %sp8 : i64, !llvm.ptr
      }
    }
    %lt = func.call @lt_n(%e, %nmod, %nl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %bw = func.call @sub_n(%d, %e, %nmod, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    func.call @sel_n(%e, %lt, %e, %d, %nl) : (!llvm.ptr, i1, !llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // SEC 1 §4.1.4 steps 4-8 for range-checked r, s, validated Q = (qx, qy)
  // and e < n (all plain limbs) on curve cd: 1 when x(u1 G + u2 Q) mod n
  // = r.
  func.func private @verify_core(%e: !llvm.ptr, %r: !llvm.ptr, %s: !llvm.ptr, %qx: !llvm.ptr, %qy: !llvm.ptr, %cd: !llvm.ptr, %nl: i64 {ring0.static}) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %z8 = arith.constant 0 : i8
    %c216 = arith.constant 216 : i64
    %n1 = arith.constant 1 : i32
    %pm = layout.addr %cd, @ecdsa_curve::@p : !llvm.ptr
    %nm = layout.addr %cd, @ecdsa_curve::@n : !llvm.ptr
    %nmod = layout.addr %nm, @ecdsa_mod::@m : !llvm.ptr
    %gx = layout.addr %cd, @ecdsa_curve::@gx : !llvm.ptr
    %gy = layout.addr %cd, @ecdsa_curve::@gy : !llvm.ptr
    %one = llvm.mlir.addressof @ec_one : !llvm.ptr
    %nbits = layout.load %nm, @ecdsa_mod::@bits : !llvm.ptr -> i64
    %sc = llvm.alloca %n1 x !llvm.array<54 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %tbl = llvm.alloca %n1 x !llvm.array<459 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %w = func.call @fe(%sc, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %u1 = func.call @fe(%sc, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %u2 = func.call @fe(%sc, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %zi = func.call @fe(%sc, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
    %xr = func.call @fe(%sc, %c4) : (!llvm.ptr, i64) -> !llvm.ptr
    %xd = func.call @fe(%sc, %c5) : (!llvm.ptr, i64) -> !llvm.ptr
    // w = s^-1 (Montgomery form); u1 = e w, u2 = r w (plain: one factor
    // carries R, mont_mul removes it)
    func.call @to_mont(%w, %s, %nm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @mont_inv(%w, %w, %nm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @mont_mul(%u1, %e, %w, %nm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @mont_mul(%u2, %r, %w, %nm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    // table T[i + 4 j] = i G + j Q for i, j < 4 (Montgomery-domain
    // Jacobian; T[1] = G and T[4] = Q with Z = 1, T[0] unused);
    // accumulator at 16
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %tg = func.call @pt(%tbl, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %tq = func.call @pt(%tbl, %c4) : (!llvm.ptr, i64) -> !llvm.ptr
    %acc = func.call @pt(%tbl, %c16) : (!llvm.ptr, i64) -> !llvm.ptr
    %gxm = func.call @fe(%tg, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %gym = func.call @fe(%tg, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %gzm = func.call @fe(%tg, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %qxm = func.call @fe(%tq, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %qym = func.call @fe(%tq, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %qzm = func.call @fe(%tq, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @to_mont(%gxm, %gx, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @to_mont(%gym, %gy, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @to_mont(%gzm, %one, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @to_mont(%qxm, %qx, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @to_mont(%qym, %qy, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @to_mont(%qzm, %one, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %t2 = func.call @pt(%tbl, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %t3 = func.call @pt(%tbl, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
    %t8 = func.call @pt(%tbl, %c8) : (!llvm.ptr, i64) -> !llvm.ptr
    %t12 = func.call @pt(%tbl, %c12) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @pt_dbl(%t2, %tg, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @pt_add(%t3, %t2, %tg, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @pt_dbl(%t8, %tq, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @pt_add(%t12, %t8, %tq, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    scf.for %jq = %c4 to %c16 step %c4 : i64 {
      %pq = func.call @pt(%tbl, %jq) : (!llvm.ptr, i64) -> !llvm.ptr
      scf.for %ig = %c1 to %c4 step %c1 : i64 {
        %pg = func.call @pt(%tbl, %ig) : (!llvm.ptr, i64) -> !llvm.ptr
        %ix = arith.addi %ig, %jq : i64
        %pr = func.call @pt(%tbl, %ix) : (!llvm.ptr, i64) -> !llvm.ptr
        func.call @pt_add(%pr, %pg, %pq, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      }
    }
    "llvm.intr.memset"(%acc, %z8, %c216) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    // Shamir-Straus with a joint 2-bit window (HAC Alg. 14.88, w = 2):
    // acc = 4 acc + T[d1 + 4 d2] for the 2-bit digits d1 of u1 and d2 of u2
    // from the top; t rounded up to even, so 2 doublings and at most one
    // addition (15 of 16 digit pairs) per 2 bits instead of 3 of 4 per bit.
    %nb1 = arith.addi %nbits, %c1 : i64
    %npairs = arith.shrui %nb1, %c1 : i64
    %ntop = arith.subi %npairs, %c1 : i64
    scf.for %j = %c0 to %npairs step %c1 : i64 {
      %pi = arith.subi %ntop, %j : i64
      %i0 = arith.shli %pi, %c1 : i64
      %i1 = arith.addi %i0, %c1 : i64
      func.call @pt_dbl(%acc, %acc, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @pt_dbl(%acc, %acc, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      %a0 = func.call @bit(%u1, %i0) : (!llvm.ptr, i64) -> i64
      %a1 = func.call @bit(%u1, %i1) : (!llvm.ptr, i64) -> i64
      %q0 = func.call @bit(%u2, %i0) : (!llvm.ptr, i64) -> i64
      %q1 = func.call @bit(%u2, %i1) : (!llvm.ptr, i64) -> i64
      %a1s = arith.shli %a1, %c1 : i64
      %d1 = arith.ori %a0, %a1s : i64
      %q1s = arith.shli %q1, %c1 : i64
      %d2 = arith.ori %q0, %q1s : i64
      %d2s = arith.shli %d2, %c2 : i64
      %idx = arith.ori %d1, %d2s : i64
      %any = arith.cmpi ne, %idx, %c0 : i64
      scf.if %any {
        %tp = func.call @pt(%tbl, %idx) : (!llvm.ptr, i64) -> !llvm.ptr
        func.call @pt_add(%acc, %acc, %tp, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      }
    }
    %ax = func.call @fe(%acc, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %az = func.call @fe(%acc, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %inf = func.call @is_zero_n(%az, %nl) : (!llvm.ptr, i64) -> i1
    %res = scf.if %inf -> (i64) {
      scf.yield %c0 : i64
    } else {
      // x = X / Z^2 (plain, < p < 2n), then x mod n = r
      func.call @mont_inv(%zi, %az, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fsqr(%zi, %zi, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @fmul(%xr, %ax, %zi, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @from_mont(%xr, %xr, %pm, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      %lt = func.call @lt_n(%xr, %nmod, %nl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %bw = func.call @sub_n(%xd, %xr, %nmod, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      func.call @sel_n(%xr, %lt, %xr, %xd, %nl) : (!llvm.ptr, i1, !llvm.ptr, !llvm.ptr, i64) -> ()
      %eq = func.call @eq_n(%xr, %r, %nl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %v = arith.extui %eq : i1 to i64
      scf.yield %v : i64
    }
    return %res : i64
  }

  // The limb count of curve 1..3 as a constant for the per-curve copies
  // (ring0.static): P-256 4, P-384 6, P-521 9.
  func.func @ecdsa_point_valid(%curve: i64, %pub: !llvm.ptr, %publen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %cd:2 = func.call @curve_desc(%curve) : (i64) -> (!llvm.ptr, i1)
    %len = layout.load %cd#0, @ecdsa_curve::@len : !llvm.ptr -> i64
    %l2 = arith.addi %len, %len : i64
    %want = arith.addi %l2, %c1 : i64
    %lok = arith.cmpi eq, %publen, %want : i64
    %go = arith.andi %cd#1, %lok : i1
    %v = scf.if %go -> (i64) {
      %is1 = arith.cmpi eq, %curve, %c1 : i64
      %is2 = arith.cmpi eq, %curve, %c2 : i64
      %w = scf.if %is1 -> (i64) {
        %r = func.call @point_valid_curve(%pub, %cd#0, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %r : i64
      } else {
        %w2 = scf.if %is2 -> (i64) {
          %r = func.call @point_valid_curve(%pub, %cd#0, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %r : i64
        } else {
          %r = func.call @point_valid_curve(%pub, %cd#0, %c9) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %r : i64
        }
        scf.yield %w2 : i64
      }
      scf.yield %w : i64
    } else {
      scf.yield %c0 : i64
    }
    return %v : i64
  }

  func.func private @point_valid_curve(%pub: !llvm.ptr, %cd: !llvm.ptr, %nl: i64 {ring0.static}) -> i64 {
    %n1 = arith.constant 1 : i32
    %qx = llvm.alloca %n1 x !llvm.array<9 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %qy = llvm.alloca %n1 x !llvm.array<9 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %ok = func.call @point_decode(%qx, %qy, %pub, %cd, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i1
    %ov = arith.extui %ok : i1 to i64
    return %ov : i64
  }

  func.func @ecdsa_verify(%curve: i64, %hash: !llvm.ptr, %hlen: i64, %r: !llvm.ptr, %s: !llvm.ptr, %pub: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %cd:2 = func.call @curve_desc(%curve) : (i64) -> (!llvm.ptr, i1)
    %is256 = arith.cmpi eq, %curve, %c1 : i64
    %is384 = arith.cmpi eq, %curve, %c2 : i64
    %is521 = arith.cmpi eq, %curve, %c3 : i64
    %v = scf.if %is256 -> (i64) {
      %p = llvm.call @p256_verify(%hash, %hlen, %r, %s, %pub) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %p : i64
    } else {
      %g = scf.if %is384 -> (i64) {
        %p = func.call @verify_curve(%hash, %hlen, %r, %s, %pub, %cd#0, %c6) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %p : i64
      } else {
        %h = scf.if %is521 -> (i64) {
          %p = func.call @verify_curve(%hash, %hlen, %r, %s, %pub, %cd#0, %c9) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %p : i64
        } else {
          scf.yield %c0 : i64
        }
        scf.yield %h : i64
      }
      scf.yield %g : i64
    }
    return %v : i64
  }

  // ecdsa_verify for P-384 (nl 6) or P-521 (nl 9), compiled per curve.
  func.func private @verify_curve(%hash: !llvm.ptr, %hlen: i64, %r: !llvm.ptr, %s: !llvm.ptr, %pub: !llvm.ptr, %cd: !llvm.ptr, %nl: i64 {ring0.static}) -> i64 {
    %c0 = arith.constant 0 : i64
    %n1 = arith.constant 1 : i32
    %rv = llvm.alloca %n1 x !llvm.array<9 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %sv = llvm.alloca %n1 x !llvm.array<9 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %ev = llvm.alloca %n1 x !llvm.array<9 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %qx = llvm.alloca %n1 x !llvm.array<9 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %qy = llvm.alloca %n1 x !llvm.array<9 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %len = layout.load %cd, @ecdsa_curve::@len : !llvm.ptr -> i64
    %nm = layout.addr %cd, @ecdsa_curve::@n : !llvm.ptr
    func.call @be_load(%rv, %r, %len, %nl) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    func.call @be_load(%sv, %s, %len, %nl) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %rok = func.call @scalar_ok(%rv, %nm, %nl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %sok = func.call @scalar_ok(%sv, %nm, %nl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %hok = arith.cmpi sge, %hlen, %c0 : i64
    %pok = func.call @point_decode(%qx, %qy, %pub, %cd, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i1
    %a1 = arith.andi %rok, %sok : i1
    %a2 = arith.andi %a1, %hok : i1
    %go = arith.andi %a2, %pok : i1
    %v = scf.if %go -> (i64) {
      func.call @hash_to_e(%ev, %hash, %hlen, %nm, %nl) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %ok = func.call @verify_core(%ev, %rv, %sv, %qx, %qy, %cd, %nl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %ok : i64
    } else {
      scf.yield %c0 : i64
    }
    return %v : i64
  }

  // One DER INTEGER at sig[off, end) into out[L] (big-endian, left
  // zero-padded): tag 02, short-form length 1..L+1, no redundant leading
  // 00, not negative, value < 2^(8L).  Returns the offset after it or -1.
  func.func private @der_int(%sig: !llvm.ptr, %off: i64, %end: i64, %out: !llvm.ptr, %len_l: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %b0 = arith.constant 0 : i8
    %b2 = arith.constant 2 : i8
    %c80 = arith.constant 128 : i64
    %lmax = arith.addi %len_l, %c1 : i64
    %h2 = arith.addi %off, %c2 : i64
    %hok = arith.cmpi sle, %h2, %end : i64
    %res = scf.if %hok -> (i64) {
      %tp = llvm.getelementptr %sig[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %lp = llvm.getelementptr %tp[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %tag = llvm.load %tp : !llvm.ptr -> i8
      %lb = llvm.load %lp : !llvm.ptr -> i8
      %len = arith.extui %lb : i8 to i64
      %next = arith.addi %h2, %len : i64
      %t_ok = arith.cmpi eq, %tag, %b2 : i8
      %l_lo = arith.cmpi uge, %len, %c1 : i64
      %l_hi = arith.cmpi ule, %len, %lmax : i64
      %fits = arith.cmpi sle, %next, %end : i64
      %k1 = arith.andi %t_ok, %l_lo : i1
      %k2 = arith.andi %k1, %l_hi : i1
      %k3 = arith.andi %k2, %fits : i1
      %r2 = scf.if %k3 -> (i64) {
        %cp = llvm.getelementptr %sig[%h2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v0b = llvm.load %cp : !llvm.ptr -> i8
        %v0 = arith.extui %v0b : i8 to i64
        %multi = arith.cmpi ugt, %len, %c1 : i64
        // second content octet, or 0x80 (never "redundant") when absent
        %v1 = scf.if %multi -> (i64) {
          %cp1 = llvm.getelementptr %cp[1] : (!llvm.ptr) -> !llvm.ptr, i8
          %v1b = llvm.load %cp1 : !llvm.ptr -> i8
          %v1w = arith.extui %v1b : i8 to i64
          scf.yield %v1w : i64
        } else {
          scf.yield %c80 : i64
        }
        %neg = arith.cmpi uge, %v0, %c80 : i64
        %lead0 = arith.cmpi eq, %v0b, %b0 : i8
        %v1small = arith.cmpi ult, %v1, %c80 : i64
        %redundant = arith.andi %lead0, %v1small : i1
        %full = arith.cmpi eq, %len, %lmax : i64
        %nonzero0 = arith.cmpi ne, %v0b, %b0 : i8
        %big = arith.andi %full, %nonzero0 : i1
        %e1 = arith.ori %neg, %redundant : i1
        %bad = arith.ori %e1, %big : i1
        %r3 = scf.if %bad -> (i64) {
          scf.yield %cm1 : i64
        } else {
          // drop the sign octet of an (L+1)-byte encoding
          %skip = arith.extui %full : i1 to i64
          %n = arith.subi %len, %skip : i64
          %src = llvm.getelementptr %cp[%skip] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %pad = arith.subi %len_l, %n : i64
          %dst = llvm.getelementptr %out[%pad] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          "llvm.intr.memset"(%out, %b0, %len_l) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
          "llvm.intr.memcpy"(%dst, %src, %n) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
          scf.yield %next : i64
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %res : i64
  }

  func.func @ecdsa_verify_der(%curve: i64, %hash: !llvm.ptr, %hlen: i64, %sig: !llvm.ptr, %siglen: i64, %pub: !llvm.ptr, %publen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c128 = arith.constant 128 : i64
    %c129 = arith.constant 129 : i64
    %b30 = arith.constant 48 : i8
    %n1 = arith.constant 1 : i32
    %rb = llvm.alloca %n1 x !llvm.array<66 x i8> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %sb = llvm.alloca %n1 x !llvm.array<66 x i8> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %cd:2 = func.call @curve_desc(%curve) : (i64) -> (!llvm.ptr, i1)
    %len_l = layout.load %cd#0, @ecdsa_curve::@len : !llvm.ptr -> i64
    %l2 = arith.addi %len_l, %len_l : i64
    %wantpub = arith.addi %l2, %c1 : i64
    // SEQUENCE header (2 or 3 bytes) + two INTEGERs of 1..L+1 octets:
    // 8..2L+9 bytes
    %maxsig = arith.addi %l2, %c9 : i64
    %pl = arith.cmpi eq, %publen, %wantpub : i64
    %lo = arith.cmpi sge, %siglen, %c8 : i64
    %hi = arith.cmpi sle, %siglen, %maxsig : i64
    %k0 = arith.andi %cd#1, %pl : i1
    %k1 = arith.andi %k0, %lo : i1
    %k2 = arith.andi %k1, %hi : i1
    %v = scf.if %k2 -> (i64) {
      %lp = llvm.getelementptr %sig[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %lp2 = llvm.getelementptr %sig[2] : (!llvm.ptr) -> !llvm.ptr, i8
      %tag = llvm.load %sig : !llvm.ptr -> i8
      %lb1 = llvm.load %lp : !llvm.ptr -> i8
      %lb2 = llvm.load %lp2 : !llvm.ptr -> i8
      %len1 = arith.extui %lb1 : i8 to i64
      %len2 = arith.extui %lb2 : i8 to i64
      // short form 00..7F, or 81 xx with xx >= 80 (minimal long form)
      %short = arith.cmpi ult, %len1, %c128 : i64
      %long1 = arith.cmpi eq, %len1, %c129 : i64
      %minimal = arith.cmpi uge, %len2, %c128 : i64
      %long_ok = arith.andi %long1, %minimal : i1
      %form_ok = arith.ori %short, %long_ok : i1
      %hdr = arith.select %short, %c2, %c3 : i64
      %len = arith.select %short, %len1, %len2 : i64
      %total = arith.addi %hdr, %len : i64
      %t_ok = arith.cmpi eq, %tag, %b30 : i8
      %l_ok = arith.cmpi eq, %total, %siglen : i64
      %f1 = arith.andi %t_ok, %form_ok : i1
      %h_ok = arith.andi %f1, %l_ok : i1
      %v2 = scf.if %h_ok -> (i64) {
        %o1 = func.call @der_int(%sig, %hdr, %siglen, %rb, %len_l) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %r_ok = arith.cmpi sge, %o1, %c0 : i64
        %v3 = scf.if %r_ok -> (i64) {
          %o2 = func.call @der_int(%sig, %o1, %siglen, %sb, %len_l) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
          %end_ok = arith.cmpi eq, %o2, %siglen : i64
          %v4 = scf.if %end_ok -> (i64) {
            %ok = func.call @ecdsa_verify(%curve, %hash, %hlen, %rb, %sb, %pub) : (i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
            scf.yield %ok : i64
          } else {
            scf.yield %c0 : i64
          }
          scf.yield %v4 : i64
        } else {
          scf.yield %c0 : i64
        }
        scf.yield %v3 : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %v2 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %v : i64
  }

  // Minimal DER INTEGER shape of the 32-byte unsigned big-endian v:
  // (leading zero octets dropped, keeping at least one; 1 when a 00 sign
  // octet must precede a set high bit).
  func.func private @der_shape(%v: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c31 = arith.constant 31 : i64
    %b0 = arith.constant 0 : i8
    %c128 = arith.constant 128 : i64
    cf.br ^scan(%c0 : i64)
  ^scan(%i: i64):
    %q = llvm.getelementptr %v[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    %zero = arith.cmpi eq, %b, %b0 : i8
    %more = arith.cmpi ult, %i, %c31 : i64
    %skip = arith.andi %zero, %more : i1
    %i1 = arith.addi %i, %c1 : i64
    cf.cond_br %skip, ^scan(%i1 : i64), ^done(%i, %b : i64, i8)
  ^done(%n: i64, %first: i8):
    %fw = arith.extui %first : i8 to i64
    %high = arith.cmpi uge, %fw, %c128 : i64
    %pad = arith.extui %high : i1 to i64
    return %n, %pad : i64, i64
  }

  // Writes 02 len [00] v[skip, 32) at out; returns its length.
  func.func private @der_put(%out: !llvm.ptr, %v: !llvm.ptr, %skip: i64, %pad: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %b0 = arith.constant 0 : i8
    %b2 = arith.constant 2 : i8
    %n = arith.subi %c32, %skip : i64
    %clen = arith.addi %n, %pad : i64
    %cl8 = arith.trunci %clen : i64 to i8
    %lp = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %pp = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %b2, %out : i8, !llvm.ptr
    llvm.store %cl8, %lp : i8, !llvm.ptr
    llvm.store %b0, %pp : i8, !llvm.ptr
    %o = arith.addi %c2, %pad : i64
    %dst = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %src = llvm.getelementptr %v[%skip] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    "llvm.intr.memcpy"(%dst, %src, %n) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %tot = arith.addi %c2, %clen : i64
    return %tot : i64
  }

  func.func @ecdsa_sig_der(%sig: !llvm.ptr, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %c34 = arith.constant 34 : i64
    %c68 = arith.constant 68 : i64
    %emsgsize = arith.constant -90 : i64
    %b30 = arith.constant 48 : i8
    %sp = llvm.getelementptr %sig[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %rs:2 = func.call @der_shape(%sig) : (!llvm.ptr) -> (i64, i64)
    %ss:2 = func.call @der_shape(%sp) : (!llvm.ptr) -> (i64, i64)
    // content = (34 - skip_r + pad_r) + (34 - skip_s + pad_s) <= 70
    %lr0 = arith.subi %c34, %rs#0 : i64
    %lr = arith.addi %lr0, %rs#1 : i64
    %ls0 = arith.subi %c34, %ss#0 : i64
    %ls = arith.addi %ls0, %ss#1 : i64
    %body = arith.addi %lr, %ls : i64
    %total = arith.addi %body, %c2 : i64
    %small = arith.cmpi sgt, %total, %cap : i64
    cf.cond_br %small, ^ret(%emsgsize : i64), ^put
  ^put:
    %lp = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %bl8 = arith.trunci %body : i64 to i8
    llvm.store %b30, %out : i8, !llvm.ptr
    llvm.store %bl8, %lp : i8, !llvm.ptr
    %o1 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %w1 = func.call @der_put(%o1, %sig, %rs#0, %rs#1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %o2 = llvm.getelementptr %o1[%w1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %w2 = func.call @der_put(%o2, %sp, %ss#0, %ss#1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    cf.br ^ret(%total : i64)
  ^ret(%v: i64):
    return %v : i64
  }
}
