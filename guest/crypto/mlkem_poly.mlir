// ML-KEM polynomial layer (FIPS 203 §4): arithmetic in R_q, q = 3329,
// n = 256.  A polynomial is 256 x i16 (512 bytes) of signed coefficients;
// a value only has to be congruent mod q, and each operation states the
// bound of what it returns, so reductions happen only where a bound would
// otherwise reach 2^15 (lazy reduction).
//
//   mlkem_ntt(f)                  Algorithm 9 in place: |f| < q in,
//                                 |f| <= (q + 1) / 2 out
//   mlkem_invntt(f)               Algorithm 10 times 2^16 (Montgomery
//                                 factor) in place: |f| < q in and out
//   mlkem_mulcache(bc, b)         bc[i] = b[2i + 1] gamma_i (128 x i16)
//   mlkem_basemul_acc(r, a, astride, b, bc, k)
//                                 Algorithm 11 fused with the sum over k:
//                                 r = 2^-16 sum_{j<k} a_j o b_j, a_j at
//                                 a + j astride bytes, b_j / bc_j at
//                                 b + 512 j / bc + 256 j; |r| < q
//   mlkem_poly_tomont_add(r, e)   r = 2^16 r + e
//   mlkem_poly_add / _sub         r = a +- b, no reduction
//   mlkem_sample_ntt(f, rho, i, j)
//   mlkem_sample_ntt_x4(f0..f3, rho, n0..n3)
//                                 Algorithm 7: SampleNTT(rho || j || i),
//                                 nX = j | i << 8; four streams on the
//                                 4-way Keccak; f in [0, q)
//   mlkem_sample_cbd2_x4(f0..f3, s, n0..n3)
//                                 Algorithm 8, eta = 2, over PRF(s, nX)
//                                 = SHAKE256(s || nX, 128) on the 4-way
//                                 Keccak; f in [-2, 2]
//   mlkem_encode12(out, f)        ByteEncode_12 of f mod q (any i16 input)
//   mlkem_decode12(f, in)         ByteDecode_12 (Algorithm 6, mod q)
//   mlkem_compress_encode(out, f, d)
//                                 ByteEncode_d(Compress_d(f mod q)), d < 12
//   mlkem_decode_decompress(f, in, d)
//                                 Decompress_d(ByteDecode_d(in))
//
// Arithmetic (Seiler, "Faster AVX2 optimized NTT multiplication for
// Ring-LWE lattice cryptography", IACR ePrint 2018/039; the pq-crystals
// Kyber reference and avx2 implementations): Montgomery multiplication by
// a constant z uses the precomputed z q^-1 mod 2^16 so a product costs
// three 16-bit multiplies (low, high, high), |result| < q for any i16
// input; Barrett reduction a - q round(20159 a / 2^26) maps any i16 into
// [-(q+1)/2, (q+1)/2].  Twiddles are stored as zeta 2^16 mod q, so the NTT
// leaves values in the normal domain.
//
// Bounds.  Forward NTT: each Cooley-Tukey layer adds at most q (|z hi| < q),
// so from |f| < q the seven layers stay below 8q = 26632 < 2^15 with no
// reduction; one Barrett reduction is fused into the last layer's stores.
// Inverse NTT: Gentleman-Sande sums double per layer while differences go
// through a Montgomery product (< q); from |f| < q the sums reach 8q after
// three layers and are Barrett-reduced there (end of the first pass), and
// again after the len-64 layer, so the len-128 sums stay below 2q; the
// scaling by 2^16 / 128 is folded into the last layer (sums times
// f = 2^32 / 128, differences times zeta_1 f).  Base multiplication: with
// the per-vector cache bc_i = b_{2i+1} gamma_i (< q), each output pair
// is sum_j (a0 b0 + a1 bc, a0 b1 + a1 b0) accumulated in 32 bits and
// Montgomery-reduced once: for |a|, |b|, |bc| < q the sum over k = 3 stays
// below 6 q^2 < q 2^15 (k <= 4 would too), so the k products of a matrix
// row cost one reduction instead of k (mlkem-native's mulcache layout).
//
// Vector form: 16 coefficients per vector<16xi16>.  The NTT runs as three
// passes over memory (layers 1-2 and 3-4 merged on four vectors with
// broadcast twiddles; layers 5-7 on 32-coefficient chunks of two vectors
// regrouped by shuffles before each layer, then restored to natural order),
// the inverse in the mirrored order.  Each kernel's body is one generic
// vector function inlined twice: into an AVX2 variant (llvm target features
// +avx2, VPMULHW on ymm) chosen when crypto_avx2() reports AVX2, and into
// the baseline x86-64 build (SSE2 PMULHW halves) otherwise.
//
// Encoding, compression and sampling are scalar: compression rounds with
// an exact multiply-shift (floor(x / q) = (x 161271) >> 29 for the ranges
// used), never a division instruction, and is fused with the bit packing;
// no operation on secret coefficients branches or indexes memory by value
// (rejection sampling only sees the public rho stream).
//
// Cost: NTT / inverse O(n log n) = 896 butterflies each, base
// multiplication O(k n), the rest O(n) per polynomial.
module {
  llvm.func @keccak_init(!llvm.ptr, i64, i64)
  llvm.func @shake128_init(!llvm.ptr)
  llvm.func @keccak_absorb(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @keccak_squeeze(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @keccak_x4_absorb_once(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64)
  llvm.func @keccak_x4_squeezeblocks(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64)
  llvm.func @ct_wipe(!llvm.ptr, i64)
  func.func private @crypto_avx2() -> i1


  // zeta^BitRev7(k) * 2^16 mod q, centred (FIPS 203 Appendix A, Montgomery form)
  llvm.mlir.global internal constant @mk_zm(dense<[-1044, -758, -359, -1517, 1493, 1422, 287, 202, -171, 622, 1577, 182, 962, -1202, -1474, 1468, 573, -1325, 264, 383, -829, 1458, -1602, -130, -681, 1017, 732, 608, -1542, 411, -205, -1571, 1223, 652, -552, 1015, -1293, 1491, -282, -1544, 516, -8, -320, -666, -1618, -1162, 126, 1469, -853, -90, -271, 830, 107, -1421, -247, -951, -398, 961, -1508, -725, 448, -1065, 677, -1275, -1103, 430, 555, 843, -1251, 871, 1550, 105, 422, 587, 177, -235, -291, -460, 1574, 1653, -246, 778, 1159, -147, -777, 1483, -602, 1119, -1590, 644, -872, 349, 418, 329, -156, -75, 817, 1097, 603, 610, 1322, -1285, -1465, 384, -1215, -136, 1218, -1335, -874, 220, -1187, -1659, -1185, -1530, -1278, 794, -1510, -854, -870, 478, -108, -308, 996, 991, 958, -1460, 1522, 1628]> : tensor<128xi16>) {alignment = 32 : i64} : !llvm.array<128 x i16>

  // mk_zm[k] * q^-1 mod 2^16 (the Montgomery low-half factor)
  llvm.mlir.global internal constant @mk_zq(dense<[-20, 31498, 14745, 787, 13525, -12402, 28191, -16694, -20907, 27758, -3799, -15690, 10690, 1358, -11202, 31164, -5827, 17363, -26360, -29057, 5571, -1102, 21438, -26242, -28073, 24313, -10532, 8800, 18426, 8859, 26675, -16163, -5689, -6516, 1496, 30967, -23565, 20179, 20710, 25080, -12796, 26616, 16064, -12442, 9134, -650, -25986, 27837, 19883, -28250, -15887, -8898, -28309, 9075, -30199, 18249, 13426, 14017, -29156, -12757, 16832, 4311, -24155, -17915, -335, 11182, -11477, 13387, -32227, -14233, 20494, -21655, -27738, 13131, 945, -4587, -14883, 23092, 6182, 5493, 32010, -32502, 10631, 30317, 29175, -18741, -28762, 12639, -18486, 20100, 17560, 18525, -14430, 19529, -5276, -12619, -31183, 20297, 25435, 2146, -7382, 15355, 24391, -32384, -20927, -6280, 10946, -14903, 24214, -11044, 16989, 14469, 10335, -21498, -7934, -20198, -22502, 23210, 10906, -17442, 31636, -23860, 28644, -20257, 23998, 7756, -17422, 23132]> : tensor<128xi16>) {alignment = 32 : i64} : !llvm.array<128 x i16>

  // gamma_i = zeta^(2 BitRev7(i) + 1) * 2^16 mod q, centred (MultiplyNTTs)
  llvm.mlir.global internal constant @mk_gm(dense<[-1103, 1103, 430, -430, 555, -555, 843, -843, -1251, 1251, 871, -871, 1550, -1550, 105, -105, 422, -422, 587, -587, 177, -177, -235, 235, -291, 291, -460, 460, 1574, -1574, 1653, -1653, -246, 246, 778, -778, 1159, -1159, -147, 147, -777, 777, 1483, -1483, -602, 602, 1119, -1119, -1590, 1590, 644, -644, -872, 872, 349, -349, 418, -418, 329, -329, -156, 156, -75, 75, 817, -817, 1097, -1097, 603, -603, 610, -610, 1322, -1322, -1285, 1285, -1465, 1465, 384, -384, -1215, 1215, -136, 136, 1218, -1218, -1335, 1335, -874, 874, 220, -220, -1187, 1187, -1659, 1659, -1185, 1185, -1530, 1530, -1278, 1278, 794, -794, -1510, 1510, -854, 854, -870, 870, 478, -478, -108, 108, -308, 308, 996, -996, 991, -991, 958, -958, -1460, 1460, 1522, -1522, 1628, -1628]> : tensor<128xi16>) {alignment = 32 : i64} : !llvm.array<128 x i16>

  // mk_gm[i] * q^-1 mod 2^16
  llvm.mlir.global internal constant @mk_gq(dense<[-335, 335, 11182, -11182, -11477, 11477, 13387, -13387, -32227, 32227, -14233, 14233, 20494, -20494, -21655, 21655, -27738, 27738, 13131, -13131, 945, -945, -4587, 4587, -14883, 14883, 23092, -23092, 6182, -6182, 5493, -5493, 32010, -32010, -32502, 32502, 10631, -10631, 30317, -30317, 29175, -29175, -18741, 18741, -28762, 28762, 12639, -12639, -18486, 18486, 20100, -20100, 17560, -17560, 18525, -18525, -14430, 14430, 19529, -19529, -5276, 5276, -12619, 12619, -31183, 31183, 20297, -20297, 25435, -25435, 2146, -2146, -7382, 7382, 15355, -15355, 24391, -24391, -32384, 32384, -20927, 20927, -6280, 6280, 10946, -10946, -14903, 14903, 24214, -24214, -11044, 11044, 16989, -16989, 14469, -14469, 10335, -10335, -21498, 21498, -7934, 7934, -20198, 20198, -22502, 22502, 23210, -23210, 10906, -10906, -17442, 17442, 31636, -31636, -23860, 23860, 28644, -28644, -20257, 20257, 23998, -23998, 7756, -7756, -17422, 17422, 23132, -23132]> : tensor<128xi16>) {alignment = 32 : i64} : !llvm.array<128 x i16>

  // NTT layers 5-7 per 32-coefficient chunk c: 16 lane zetas and their q^-1 products per layer (96 per chunk)
  llvm.mlir.global internal constant @mk_zc(dense<[573, 573, 573, 573, 573, 573, 573, 573, -1325, -1325, -1325, -1325, -1325, -1325, -1325, -1325, -5827, -5827, -5827, -5827, -5827, -5827, -5827, -5827, 17363, 17363, 17363, 17363, 17363, 17363, 17363, 17363, 1223, 1223, 1223, 1223, 652, 652, 652, 652, -552, -552, -552, -552, 1015, 1015, 1015, 1015, -5689, -5689, -5689, -5689, -6516, -6516, -6516, -6516, 1496, 1496, 1496, 1496, 30967, 30967, 30967, 30967, -1103, -1103, 430, 430, 555, 555, 843, 843, -1251, -1251, 871, 871, 1550, 1550, 105, 105, -335, -335, 11182, 11182, -11477, -11477, 13387, 13387, -32227, -32227, -14233, -14233, 20494, 20494, -21655, -21655, 264, 264, 264, 264, 264, 264, 264, 264, 383, 383, 383, 383, 383, 383, 383, 383, -26360, -26360, -26360, -26360, -26360, -26360, -26360, -26360, -29057, -29057, -29057, -29057, -29057, -29057, -29057, -29057, -1293, -1293, -1293, -1293, 1491, 1491, 1491, 1491, -282, -282, -282, -282, -1544, -1544, -1544, -1544, -23565, -23565, -23565, -23565, 20179, 20179, 20179, 20179, 20710, 20710, 20710, 20710, 25080, 25080, 25080, 25080, 422, 422, 587, 587, 177, 177, -235, -235, -291, -291, -460, -460, 1574, 1574, 1653, 1653, -27738, -27738, 13131, 13131, 945, 945, -4587, -4587, -14883, -14883, 23092, 23092, 6182, 6182, 5493, 5493, -829, -829, -829, -829, -829, -829, -829, -829, 1458, 1458, 1458, 1458, 1458, 1458, 1458, 1458, 5571, 5571, 5571, 5571, 5571, 5571, 5571, 5571, -1102, -1102, -1102, -1102, -1102, -1102, -1102, -1102, 516, 516, 516, 516, -8, -8, -8, -8, -320, -320, -320, -320, -666, -666, -666, -666, -12796, -12796, -12796, -12796, 26616, 26616, 26616, 26616, 16064, 16064, 16064, 16064, -12442, -12442, -12442, -12442, -246, -246, 778, 778, 1159, 1159, -147, -147, -777, -777, 1483, 1483, -602, -602, 1119, 1119, 32010, 32010, -32502, -32502, 10631, 10631, 30317, 30317, 29175, 29175, -18741, -18741, -28762, -28762, 12639, 12639, -1602, -1602, -1602, -1602, -1602, -1602, -1602, -1602, -130, -130, -130, -130, -130, -130, -130, -130, 21438, 21438, 21438, 21438, 21438, 21438, 21438, 21438, -26242, -26242, -26242, -26242, -26242, -26242, -26242, -26242, -1618, -1618, -1618, -1618, -1162, -1162, -1162, -1162, 126, 126, 126, 126, 1469, 1469, 1469, 1469, 9134, 9134, 9134, 9134, -650, -650, -650, -650, -25986, -25986, -25986, -25986, 27837, 27837, 27837, 27837, -1590, -1590, 644, 644, -872, -872, 349, 349, 418, 418, 329, 329, -156, -156, -75, -75, -18486, -18486, 20100, 20100, 17560, 17560, 18525, 18525, -14430, -14430, 19529, 19529, -5276, -5276, -12619, -12619, -681, -681, -681, -681, -681, -681, -681, -681, 1017, 1017, 1017, 1017, 1017, 1017, 1017, 1017, -28073, -28073, -28073, -28073, -28073, -28073, -28073, -28073, 24313, 24313, 24313, 24313, 24313, 24313, 24313, 24313, -853, -853, -853, -853, -90, -90, -90, -90, -271, -271, -271, -271, 830, 830, 830, 830, 19883, 19883, 19883, 19883, -28250, -28250, -28250, -28250, -15887, -15887, -15887, -15887, -8898, -8898, -8898, -8898, 817, 817, 1097, 1097, 603, 603, 610, 610, 1322, 1322, -1285, -1285, -1465, -1465, 384, 384, -31183, -31183, 20297, 20297, 25435, 25435, 2146, 2146, -7382, -7382, 15355, 15355, 24391, 24391, -32384, -32384, 732, 732, 732, 732, 732, 732, 732, 732, 608, 608, 608, 608, 608, 608, 608, 608, -10532, -10532, -10532, -10532, -10532, -10532, -10532, -10532, 8800, 8800, 8800, 8800, 8800, 8800, 8800, 8800, 107, 107, 107, 107, -1421, -1421, -1421, -1421, -247, -247, -247, -247, -951, -951, -951, -951, -28309, -28309, -28309, -28309, 9075, 9075, 9075, 9075, -30199, -30199, -30199, -30199, 18249, 18249, 18249, 18249, -1215, -1215, -136, -136, 1218, 1218, -1335, -1335, -874, -874, 220, 220, -1187, -1187, -1659, -1659, -20927, -20927, -6280, -6280, 10946, 10946, -14903, -14903, 24214, 24214, -11044, -11044, 16989, 16989, 14469, 14469, -1542, -1542, -1542, -1542, -1542, -1542, -1542, -1542, 411, 411, 411, 411, 411, 411, 411, 411, 18426, 18426, 18426, 18426, 18426, 18426, 18426, 18426, 8859, 8859, 8859, 8859, 8859, 8859, 8859, 8859, -398, -398, -398, -398, 961, 961, 961, 961, -1508, -1508, -1508, -1508, -725, -725, -725, -725, 13426, 13426, 13426, 13426, 14017, 14017, 14017, 14017, -29156, -29156, -29156, -29156, -12757, -12757, -12757, -12757, -1185, -1185, -1530, -1530, -1278, -1278, 794, 794, -1510, -1510, -854, -854, -870, -870, 478, 478, 10335, 10335, -21498, -21498, -7934, -7934, -20198, -20198, -22502, -22502, 23210, 23210, 10906, 10906, -17442, -17442, -205, -205, -205, -205, -205, -205, -205, -205, -1571, -1571, -1571, -1571, -1571, -1571, -1571, -1571, 26675, 26675, 26675, 26675, 26675, 26675, 26675, 26675, -16163, -16163, -16163, -16163, -16163, -16163, -16163, -16163, 448, 448, 448, 448, -1065, -1065, -1065, -1065, 677, 677, 677, 677, -1275, -1275, -1275, -1275, 16832, 16832, 16832, 16832, 4311, 4311, 4311, 4311, -24155, -24155, -24155, -24155, -17915, -17915, -17915, -17915, -108, -108, -308, -308, 996, 996, 991, 991, 958, 958, -1460, -1460, 1522, 1522, 1628, 1628, 31636, 31636, -23860, -23860, 28644, 28644, -20257, -20257, 23998, 23998, 7756, 7756, -17422, -17422, 23132, 23132]> : tensor<768xi16>) {alignment = 32 : i64} : !llvm.array<768 x i16>

  // inverse NTT layers 7-5 per chunk, same shape as @mk_zc
  llvm.mlir.global internal constant @mk_izc(dense<[1628, 1628, 1522, 1522, -1460, -1460, 958, 958, 991, 991, 996, 996, -308, -308, -108, -108, 23132, 23132, -17422, -17422, 7756, 7756, 23998, 23998, -20257, -20257, 28644, 28644, -23860, -23860, 31636, 31636, -1275, -1275, -1275, -1275, 677, 677, 677, 677, -1065, -1065, -1065, -1065, 448, 448, 448, 448, -17915, -17915, -17915, -17915, -24155, -24155, -24155, -24155, 4311, 4311, 4311, 4311, 16832, 16832, 16832, 16832, -1571, -1571, -1571, -1571, -1571, -1571, -1571, -1571, -205, -205, -205, -205, -205, -205, -205, -205, -16163, -16163, -16163, -16163, -16163, -16163, -16163, -16163, 26675, 26675, 26675, 26675, 26675, 26675, 26675, 26675, 478, 478, -870, -870, -854, -854, -1510, -1510, 794, 794, -1278, -1278, -1530, -1530, -1185, -1185, -17442, -17442, 10906, 10906, 23210, 23210, -22502, -22502, -20198, -20198, -7934, -7934, -21498, -21498, 10335, 10335, -725, -725, -725, -725, -1508, -1508, -1508, -1508, 961, 961, 961, 961, -398, -398, -398, -398, -12757, -12757, -12757, -12757, -29156, -29156, -29156, -29156, 14017, 14017, 14017, 14017, 13426, 13426, 13426, 13426, 411, 411, 411, 411, 411, 411, 411, 411, -1542, -1542, -1542, -1542, -1542, -1542, -1542, -1542, 8859, 8859, 8859, 8859, 8859, 8859, 8859, 8859, 18426, 18426, 18426, 18426, 18426, 18426, 18426, 18426, -1659, -1659, -1187, -1187, 220, 220, -874, -874, -1335, -1335, 1218, 1218, -136, -136, -1215, -1215, 14469, 14469, 16989, 16989, -11044, -11044, 24214, 24214, -14903, -14903, 10946, 10946, -6280, -6280, -20927, -20927, -951, -951, -951, -951, -247, -247, -247, -247, -1421, -1421, -1421, -1421, 107, 107, 107, 107, 18249, 18249, 18249, 18249, -30199, -30199, -30199, -30199, 9075, 9075, 9075, 9075, -28309, -28309, -28309, -28309, 608, 608, 608, 608, 608, 608, 608, 608, 732, 732, 732, 732, 732, 732, 732, 732, 8800, 8800, 8800, 8800, 8800, 8800, 8800, 8800, -10532, -10532, -10532, -10532, -10532, -10532, -10532, -10532, 384, 384, -1465, -1465, -1285, -1285, 1322, 1322, 610, 610, 603, 603, 1097, 1097, 817, 817, -32384, -32384, 24391, 24391, 15355, 15355, -7382, -7382, 2146, 2146, 25435, 25435, 20297, 20297, -31183, -31183, 830, 830, 830, 830, -271, -271, -271, -271, -90, -90, -90, -90, -853, -853, -853, -853, -8898, -8898, -8898, -8898, -15887, -15887, -15887, -15887, -28250, -28250, -28250, -28250, 19883, 19883, 19883, 19883, 1017, 1017, 1017, 1017, 1017, 1017, 1017, 1017, -681, -681, -681, -681, -681, -681, -681, -681, 24313, 24313, 24313, 24313, 24313, 24313, 24313, 24313, -28073, -28073, -28073, -28073, -28073, -28073, -28073, -28073, -75, -75, -156, -156, 329, 329, 418, 418, 349, 349, -872, -872, 644, 644, -1590, -1590, -12619, -12619, -5276, -5276, 19529, 19529, -14430, -14430, 18525, 18525, 17560, 17560, 20100, 20100, -18486, -18486, 1469, 1469, 1469, 1469, 126, 126, 126, 126, -1162, -1162, -1162, -1162, -1618, -1618, -1618, -1618, 27837, 27837, 27837, 27837, -25986, -25986, -25986, -25986, -650, -650, -650, -650, 9134, 9134, 9134, 9134, -130, -130, -130, -130, -130, -130, -130, -130, -1602, -1602, -1602, -1602, -1602, -1602, -1602, -1602, -26242, -26242, -26242, -26242, -26242, -26242, -26242, -26242, 21438, 21438, 21438, 21438, 21438, 21438, 21438, 21438, 1119, 1119, -602, -602, 1483, 1483, -777, -777, -147, -147, 1159, 1159, 778, 778, -246, -246, 12639, 12639, -28762, -28762, -18741, -18741, 29175, 29175, 30317, 30317, 10631, 10631, -32502, -32502, 32010, 32010, -666, -666, -666, -666, -320, -320, -320, -320, -8, -8, -8, -8, 516, 516, 516, 516, -12442, -12442, -12442, -12442, 16064, 16064, 16064, 16064, 26616, 26616, 26616, 26616, -12796, -12796, -12796, -12796, 1458, 1458, 1458, 1458, 1458, 1458, 1458, 1458, -829, -829, -829, -829, -829, -829, -829, -829, -1102, -1102, -1102, -1102, -1102, -1102, -1102, -1102, 5571, 5571, 5571, 5571, 5571, 5571, 5571, 5571, 1653, 1653, 1574, 1574, -460, -460, -291, -291, -235, -235, 177, 177, 587, 587, 422, 422, 5493, 5493, 6182, 6182, 23092, 23092, -14883, -14883, -4587, -4587, 945, 945, 13131, 13131, -27738, -27738, -1544, -1544, -1544, -1544, -282, -282, -282, -282, 1491, 1491, 1491, 1491, -1293, -1293, -1293, -1293, 25080, 25080, 25080, 25080, 20710, 20710, 20710, 20710, 20179, 20179, 20179, 20179, -23565, -23565, -23565, -23565, 383, 383, 383, 383, 383, 383, 383, 383, 264, 264, 264, 264, 264, 264, 264, 264, -29057, -29057, -29057, -29057, -29057, -29057, -29057, -29057, -26360, -26360, -26360, -26360, -26360, -26360, -26360, -26360, 105, 105, 1550, 1550, 871, 871, -1251, -1251, 843, 843, 555, 555, 430, 430, -1103, -1103, -21655, -21655, 20494, 20494, -14233, -14233, -32227, -32227, 13387, 13387, -11477, -11477, 11182, 11182, -335, -335, 1015, 1015, 1015, 1015, -552, -552, -552, -552, 652, 652, 652, 652, 1223, 1223, 1223, 1223, 30967, 30967, 30967, 30967, 1496, 1496, 1496, 1496, -6516, -6516, -6516, -6516, -5689, -5689, -5689, -5689, -1325, -1325, -1325, -1325, -1325, -1325, -1325, -1325, 573, 573, 573, 573, 573, 573, 573, 573, 17363, 17363, 17363, 17363, 17363, 17363, 17363, 17363, -5827, -5827, -5827, -5827, -5827, -5827, -5827, -5827]> : tensor<768xi16>) {alignment = 32 : i64} : !llvm.array<768 x i16>


  //===-- lane arithmetic (16 x i16 per vector) -------------------------===//

  // Signed high half of the 16 x 16-bit products (VPMULHW / PMULHW).
  func.func private @mulhi(%a: vector<16xi16>, %b: vector<16xi16>) -> vector<16xi16> attributes {llvm.passthrough = ["alwaysinline"]} {
    %s = arith.constant dense<16> : vector<16xi32>
    %a32 = arith.extsi %a : vector<16xi16> to vector<16xi32>
    %b32 = arith.extsi %b : vector<16xi16> to vector<16xi32>
    %p = arith.muli %a32, %b32 : vector<16xi32>
    %h = arith.shrsi %p, %s : vector<16xi32>
    %r = arith.trunci %h : vector<16xi32> to vector<16xi16>
    return %r : vector<16xi16>
  }

  // Montgomery product b * z * 2^-16 mod q with zq = z * q^-1 mod 2^16
  // (Seiler, Algorithm 3): |result| < q for any |b| < 2^15, |z| < q.
  func.func private @fqmul(%b: vector<16xi16>, %z: vector<16xi16>, %zq: vector<16xi16>) -> vector<16xi16> attributes {llvm.passthrough = ["alwaysinline"]} {
    %q = arith.constant dense<3329> : vector<16xi16>
    %lo = arith.muli %b, %zq : vector<16xi16>
    %hi = func.call @mulhi(%b, %z) : (vector<16xi16>, vector<16xi16>) -> vector<16xi16>
    %t = func.call @mulhi(%lo, %q) : (vector<16xi16>, vector<16xi16>) -> vector<16xi16>
    %r = arith.subi %hi, %t : vector<16xi16>
    return %r : vector<16xi16>
  }

  // Barrett reduction to |result| <= (q + 1) / 2 for any i16:
  // a - q * round(a * 20159 / 2^26), 20159 = round(2^26 / q).
  func.func private @barrett(%a: vector<16xi16>) -> vector<16xi16> attributes {llvm.passthrough = ["alwaysinline"]} {
    %v = arith.constant dense<20159> : vector<16xi16>
    %h = arith.constant dense<512> : vector<16xi16>
    %s = arith.constant dense<10> : vector<16xi16>
    %q = arith.constant dense<3329> : vector<16xi16>
    %t0 = func.call @mulhi(%a, %v) : (vector<16xi16>, vector<16xi16>) -> vector<16xi16>
    %t1 = arith.addi %t0, %h : vector<16xi16>
    %t = arith.shrsi %t1, %s : vector<16xi16>
    %tq = arith.muli %t, %q : vector<16xi16>
    %r = arith.subi %a, %tq : vector<16xi16>
    return %r : vector<16xi16>
  }

  // Cooley-Tukey butterfly (lo + z hi, lo - z hi).
  func.func private @bfly(%lo: vector<16xi16>, %hi: vector<16xi16>, %z: vector<16xi16>, %zq: vector<16xi16>) -> (vector<16xi16>, vector<16xi16>) attributes {llvm.passthrough = ["alwaysinline"]} {
    %t = func.call @fqmul(%hi, %z, %zq) : (vector<16xi16>, vector<16xi16>, vector<16xi16>) -> vector<16xi16>
    %a = arith.addi %lo, %t : vector<16xi16>
    %b = arith.subi %lo, %t : vector<16xi16>
    return %a, %b : vector<16xi16>, vector<16xi16>
  }

  // Gentleman-Sande butterfly (lo + hi, z (hi - lo)).
  func.func private @ibfly(%lo: vector<16xi16>, %hi: vector<16xi16>, %z: vector<16xi16>, %zq: vector<16xi16>) -> (vector<16xi16>, vector<16xi16>) attributes {llvm.passthrough = ["alwaysinline"]} {
    %a = arith.addi %lo, %hi : vector<16xi16>
    %d = arith.subi %hi, %lo : vector<16xi16>
    %b = func.call @fqmul(%d, %z, %zq) : (vector<16xi16>, vector<16xi16>, vector<16xi16>) -> vector<16xi16>
    return %a, %b : vector<16xi16>, vector<16xi16>
  }

  // Montgomery reduction of 32-bit lanes: x * 2^-16 mod q, |result| < q
  // for |x| < q 2^15.
  func.func private @mont32(%x: vector<16xi32>) -> vector<16xi16> attributes {llvm.passthrough = ["alwaysinline"]} {
    %qinv = arith.constant dense<-3327> : vector<16xi16>
    %q = arith.constant dense<3329> : vector<16xi32>
    %s = arith.constant dense<16> : vector<16xi32>
    %x16 = arith.trunci %x : vector<16xi32> to vector<16xi16>
    %t = arith.muli %x16, %qinv : vector<16xi16>
    %t32 = arith.extsi %t : vector<16xi16> to vector<16xi32>
    %tq = arith.muli %t32, %q : vector<16xi32>
    %d = arith.subi %x, %tq : vector<16xi32>
    %h = arith.shrsi %d, %s : vector<16xi32>
    %r = arith.trunci %h : vector<16xi32> to vector<16xi16>
    return %r : vector<16xi16>
  }

  func.func private @ld(%p: !llvm.ptr, %i: i64) -> vector<16xi16> attributes {llvm.passthrough = ["alwaysinline"]} {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %v = llvm.load %a {alignment = 2 : i64} : !llvm.ptr -> vector<16xi16>
    return %v : vector<16xi16>
  }

  func.func private @st(%v: vector<16xi16>, %p: !llvm.ptr, %i: i64) attributes {llvm.passthrough = ["alwaysinline"]} {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    llvm.store %v, %a {alignment = 2 : i64} : vector<16xi16>, !llvm.ptr
    return
  }

  // Broadcast of table entry k (zeta or its q^-1 product).
  func.func private @bc(%t: !llvm.ptr, %k: i64) -> vector<16xi16> attributes {llvm.passthrough = ["alwaysinline"]} {
    %a = llvm.getelementptr %t[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %s = llvm.load %a : !llvm.ptr -> i16
    %v = vector.broadcast %s : i16 to vector<16xi16>
    return %v : vector<16xi16>
  }

  //===-- NTT -----------------------------------------------------------===//

  func.func private @ntt_v(%f: !llvm.ptr) attributes {llvm.passthrough = ["alwaysinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %c96 = arith.constant 96 : i64
    %c128 = arith.constant 128 : i64
    %c192 = arith.constant 192 : i64
    %c256 = arith.constant 256 : i64
    %zm = llvm.mlir.addressof @mk_zm : !llvm.ptr
    %zq = llvm.mlir.addressof @mk_zq : !llvm.ptr
    %zc = llvm.mlir.addressof @mk_zc : !llvm.ptr
    // Layers 1-2 (len 128, 64): coefficients j, j + 64, j + 128, j + 192.
    %z1 = func.call @bc(%zm, %c1) : (!llvm.ptr, i64) -> vector<16xi16>
    %z1q = func.call @bc(%zq, %c1) : (!llvm.ptr, i64) -> vector<16xi16>
    %z2 = func.call @bc(%zm, %c2) : (!llvm.ptr, i64) -> vector<16xi16>
    %z2q = func.call @bc(%zq, %c2) : (!llvm.ptr, i64) -> vector<16xi16>
    %z3 = func.call @bc(%zm, %c3) : (!llvm.ptr, i64) -> vector<16xi16>
    %z3q = func.call @bc(%zq, %c3) : (!llvm.ptr, i64) -> vector<16xi16>
    scf.for %j = %c0 to %c64 step %c16 : i64 {
      %i1 = arith.addi %j, %c64 : i64
      %i2 = arith.addi %j, %c128 : i64
      %i3 = arith.addi %j, %c192 : i64
      %a0 = func.call @ld(%f, %j) : (!llvm.ptr, i64) -> vector<16xi16>
      %a1 = func.call @ld(%f, %i1) : (!llvm.ptr, i64) -> vector<16xi16>
      %a2 = func.call @ld(%f, %i2) : (!llvm.ptr, i64) -> vector<16xi16>
      %a3 = func.call @ld(%f, %i3) : (!llvm.ptr, i64) -> vector<16xi16>
      %b0, %b2 = func.call @bfly(%a0, %a2, %z1, %z1q) : (vector<16xi16>, vector<16xi16>, vector<16xi16>, vector<16xi16>) -> (vector<16xi16>, vector<16xi16>)
      %b1, %b3 = func.call @bfly(%a1, %a3, %z1, %z1q) : (vector<16xi16>, vector<16xi16>, vector<16xi16>, vector<16xi16>) -> (vector<16xi16>, vector<16xi16>)
      %d0, %d1 = func.call @bfly(%b0, %b1, %z2, %z2q) : (vector<16xi16>, vector<16xi16>, vector<16xi16>, vector<16xi16>) -> (vector<16xi16>, vector<16xi16>)
      %d2, %d3 = func.call @bfly(%b2, %b3, %z3, %z3q) : (vector<16xi16>, vector<16xi16>, vector<16xi16>, vector<16xi16>) -> (vector<16xi16>, vector<16xi16>)
      func.call @st(%d0, %f, %j) : (vector<16xi16>, !llvm.ptr, i64) -> ()
      func.call @st(%d1, %f, %i1) : (vector<16xi16>, !llvm.ptr, i64) -> ()
      func.call @st(%d2, %f, %i2) : (vector<16xi16>, !llvm.ptr, i64) -> ()
      func.call @st(%d3, %f, %i3) : (vector<16xi16>, !llvm.ptr, i64) -> ()
    }
    // Layers 3-4 (len 32, 16) per 64-coefficient block b.
    scf.for %b = %c0 to %c4 step %c1 : i64 {
      %s = arith.muli %b, %c64 : i64
      %i1 = arith.addi %s, %c16 : i64
      %i2 = arith.addi %s, %c32 : i64
      %i3 = arith.addi %s, %c48 : i64
      %k3 = arith.addi %b, %c4 : i64
      %b2 = arith.muli %b, %c2 : i64
      %k4 = arith.addi %b2, %c8 : i64
      %k5 = arith.addi %b2, %c9 : i64
      %y3 = func.call @bc(%zm, %k3) : (!llvm.ptr, i64) -> vector<16xi16>
      %y3q = func.call @bc(%zq, %k3) : (!llvm.ptr, i64) -> vector<16xi16>
      %y4 = func.call @bc(%zm, %k4) : (!llvm.ptr, i64) -> vector<16xi16>
      %y4q = func.call @bc(%zq, %k4) : (!llvm.ptr, i64) -> vector<16xi16>
      %y5 = func.call @bc(%zm, %k5) : (!llvm.ptr, i64) -> vector<16xi16>
      %y5q = func.call @bc(%zq, %k5) : (!llvm.ptr, i64) -> vector<16xi16>
      %a0 = func.call @ld(%f, %s) : (!llvm.ptr, i64) -> vector<16xi16>
      %a1 = func.call @ld(%f, %i1) : (!llvm.ptr, i64) -> vector<16xi16>
      %a2 = func.call @ld(%f, %i2) : (!llvm.ptr, i64) -> vector<16xi16>
      %a3 = func.call @ld(%f, %i3) : (!llvm.ptr, i64) -> vector<16xi16>
      %e0, %e2 = func.call @bfly(%a0, %a2, %y3, %y3q) : (vector<16xi16>, vector<16xi16>, vector<16xi16>, vector<16xi16>) -> (vector<16xi16>, vector<16xi16>)
      %e1, %e3 = func.call @bfly(%a1, %a3, %y3, %y3q) : (vector<16xi16>, vector<16xi16>, vector<16xi16>, vector<16xi16>) -> (vector<16xi16>, vector<16xi16>)
      %d0, %d1 = func.call @bfly(%e0, %e1, %y4, %y4q) : (vector<16xi16>, vector<16xi16>, vector<16xi16>, vector<16xi16>) -> (vector<16xi16>, vector<16xi16>)
      %d2, %d3 = func.call @bfly(%e2, %e3, %y5, %y5q) : (vector<16xi16>, vector<16xi16>, vector<16xi16>, vector<16xi16>) -> (vector<16xi16>, vector<16xi16>)
      func.call @st(%d0, %f, %s) : (vector<16xi16>, !llvm.ptr, i64) -> ()
      func.call @st(%d1, %f, %i1) : (vector<16xi16>, !llvm.ptr, i64) -> ()
      func.call @st(%d2, %f, %i2) : (vector<16xi16>, !llvm.ptr, i64) -> ()
      func.call @st(%d3, %f, %i3) : (vector<16xi16>, !llvm.ptr, i64) -> ()
    }
    // Layers 5-7 (len 8, 4, 2) per 32-coefficient chunk, regrouping the
    // two vectors before each layer, then one Barrett reduction.
    scf.for %c = %c0 to %c8 step %c1 : i64 {
      %s = arith.muli %c, %c32 : i64
      %s1 = arith.addi %s, %c16 : i64
      %t = arith.muli %c, %c96 : i64
      %v0 = func.call @ld(%f, %s) : (!llvm.ptr, i64) -> vector<16xi16>
      %v1 = func.call @ld(%f, %s1) : (!llvm.ptr, i64) -> vector<16xi16>
      %l0 = vector.shuffle %v0, %v1 [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23] : vector<16xi16>, vector<16xi16>
      %h0 = vector.shuffle %v0, %v1 [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31] : vector<16xi16>, vector<16xi16>
      %t0a = arith.addi %t, %c0 : i64
      %t0b = arith.addi %t0a, %c16 : i64
      %w0 = func.call @ld(%zc, %t0a) : (!llvm.ptr, i64) -> vector<16xi16>
      %w0q = func.call @ld(%zc, %t0b) : (!llvm.ptr, i64) -> vector<16xi16>
      %x0, %y0 = func.call @bfly(%l0, %h0, %w0, %w0q) : (vector<16xi16>, vector<16xi16>, vector<16xi16>, vector<16xi16>) -> (vector<16xi16>, vector<16xi16>)
      %l1 = vector.shuffle %x0, %y0 [0, 1, 2, 3, 16, 17, 18, 19, 8, 9, 10, 11, 24, 25, 26, 27] : vector<16xi16>, vector<16xi16>
      %h1 = vector.shuffle %x0, %y0 [4, 5, 6, 7, 20, 21, 22, 23, 12, 13, 14, 15, 28, 29, 30, 31] : vector<16xi16>, vector<16xi16>
      %t1a = arith.addi %t, %c32 : i64
      %t1b = arith.addi %t1a, %c16 : i64
      %w1 = func.call @ld(%zc, %t1a) : (!llvm.ptr, i64) -> vector<16xi16>
      %w1q = func.call @ld(%zc, %t1b) : (!llvm.ptr, i64) -> vector<16xi16>
      %x1, %y1 = func.call @bfly(%l1, %h1, %w1, %w1q) : (vector<16xi16>, vector<16xi16>, vector<16xi16>, vector<16xi16>) -> (vector<16xi16>, vector<16xi16>)
      %l2 = vector.shuffle %x1, %y1 [0, 1, 16, 17, 4, 5, 20, 21, 8, 9, 24, 25, 12, 13, 28, 29] : vector<16xi16>, vector<16xi16>
      %h2 = vector.shuffle %x1, %y1 [2, 3, 18, 19, 6, 7, 22, 23, 10, 11, 26, 27, 14, 15, 30, 31] : vector<16xi16>, vector<16xi16>
      %t2a = arith.addi %t, %c64 : i64
      %t2b = arith.addi %t2a, %c16 : i64
      %w2 = func.call @ld(%zc, %t2a) : (!llvm.ptr, i64) -> vector<16xi16>
      %w2q = func.call @ld(%zc, %t2b) : (!llvm.ptr, i64) -> vector<16xi16>
      %x2, %y2 = func.call @bfly(%l2, %h2, %w2, %w2q) : (vector<16xi16>, vector<16xi16>, vector<16xi16>, vector<16xi16>) -> (vector<16xi16>, vector<16xi16>)
      %u0 = vector.shuffle %x2, %y2 [0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23] : vector<16xi16>, vector<16xi16>
      %u1 = vector.shuffle %x2, %y2 [8, 9, 24, 25, 10, 11, 26, 27, 12, 13, 28, 29, 14, 15, 30, 31] : vector<16xi16>, vector<16xi16>
      %r0 = func.call @barrett(%u0) : (vector<16xi16>) -> vector<16xi16>
      %r1 = func.call @barrett(%u1) : (vector<16xi16>) -> vector<16xi16>
      func.call @st(%r0, %f, %s) : (vector<16xi16>, !llvm.ptr, i64) -> ()
      func.call @st(%r1, %f, %s1) : (vector<16xi16>, !llvm.ptr, i64) -> ()
    }
    return
  }

  func.func private @ntt_avx2(%f: !llvm.ptr) attributes {llvm.target_features = #llvm.target_features<["+avx", "+avx2"]>} {
    func.call @ntt_v(%f) : (!llvm.ptr) -> ()
    return
  }

  func.func @mlkem_ntt(%f: !llvm.ptr) {
    %hw = func.call @crypto_avx2() : () -> i1
    scf.if %hw {
      func.call @ntt_avx2(%f) : (!llvm.ptr) -> ()
    } else {
      func.call @ntt_v(%f) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func private @invntt_v(%f: !llvm.ptr) attributes {llvm.passthrough = ["alwaysinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %c96 = arith.constant 96 : i64
    %c128 = arith.constant 128 : i64
    %c192 = arith.constant 192 : i64
    %zm = llvm.mlir.addressof @mk_zm : !llvm.ptr
    %zq = llvm.mlir.addressof @mk_zq : !llvm.ptr
    %zc = llvm.mlir.addressof @mk_izc : !llvm.ptr
    // Layers 7-5 (len 2, 4, 8) per 32-coefficient chunk; the sums of the
    // len-8 layer are Barrett-reduced (they reach 8q).
    scf.for %c = %c0 to %c8 step %c1 : i64 {
      %s = arith.muli %c, %c32 : i64
      %s1 = arith.addi %s, %c16 : i64
      %t = arith.muli %c, %c96 : i64
      %v0 = func.call @ld(%f, %s) : (!llvm.ptr, i64) -> vector<16xi16>
      %v1 = func.call @ld(%f, %s1) : (!llvm.ptr, i64) -> vector<16xi16>
      %l0 = vector.shuffle %v0, %v1 [0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29] : vector<16xi16>, vector<16xi16>
      %h0 = vector.shuffle %v0, %v1 [2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31] : vector<16xi16>, vector<16xi16>
      %t0a = arith.addi %t, %c0 : i64
      %t0b = arith.addi %t0a, %c16 : i64
      %w0 = func.call @ld(%zc, %t0a) : (!llvm.ptr, i64) -> vector<16xi16>
      %w0q = func.call @ld(%zc, %t0b) : (!llvm.ptr, i64) -> vector<16xi16>
      %x0, %y0 = func.call @ibfly(%l0, %h0, %w0, %w0q) : (vector<16xi16>, vector<16xi16>, vector<16xi16>, vector<16xi16>) -> (vector<16xi16>, vector<16xi16>)
      %l1 = vector.shuffle %x0, %y0 [0, 1, 16, 17, 4, 5, 20, 21, 8, 9, 24, 25, 12, 13, 28, 29] : vector<16xi16>, vector<16xi16>
      %h1 = vector.shuffle %x0, %y0 [2, 3, 18, 19, 6, 7, 22, 23, 10, 11, 26, 27, 14, 15, 30, 31] : vector<16xi16>, vector<16xi16>
      %t1a = arith.addi %t, %c32 : i64
      %t1b = arith.addi %t1a, %c16 : i64
      %w1 = func.call @ld(%zc, %t1a) : (!llvm.ptr, i64) -> vector<16xi16>
      %w1q = func.call @ld(%zc, %t1b) : (!llvm.ptr, i64) -> vector<16xi16>
      %x1, %y1 = func.call @ibfly(%l1, %h1, %w1, %w1q) : (vector<16xi16>, vector<16xi16>, vector<16xi16>, vector<16xi16>) -> (vector<16xi16>, vector<16xi16>)
      %l2 = vector.shuffle %x1, %y1 [0, 1, 2, 3, 16, 17, 18, 19, 8, 9, 10, 11, 24, 25, 26, 27] : vector<16xi16>, vector<16xi16>
      %h2 = vector.shuffle %x1, %y1 [4, 5, 6, 7, 20, 21, 22, 23, 12, 13, 14, 15, 28, 29, 30, 31] : vector<16xi16>, vector<16xi16>
      %t2a = arith.addi %t, %c64 : i64
      %t2b = arith.addi %t2a, %c16 : i64
      %w2 = func.call @ld(%zc, %t2a) : (!llvm.ptr, i64) -> vector<16xi16>
      %w2q = func.call @ld(%zc, %t2b) : (!llvm.ptr, i64) -> vector<16xi16>
      %x2, %y2 = func.call @ibfly(%l2, %h2, %w2, %w2q) : (vector<16xi16>, vector<16xi16>, vector<16xi16>, vector<16xi16>) -> (vector<16xi16>, vector<16xi16>)
      %xr = func.call @barrett(%x2) : (vector<16xi16>) -> vector<16xi16>
      %u0 = vector.shuffle %xr, %y2 [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23] : vector<16xi16>, vector<16xi16>
      %u1 = vector.shuffle %xr, %y2 [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31] : vector<16xi16>, vector<16xi16>
      func.call @st(%u0, %f, %s) : (vector<16xi16>, !llvm.ptr, i64) -> ()
      func.call @st(%u1, %f, %s1) : (vector<16xi16>, !llvm.ptr, i64) -> ()
    }
    // Layers 4-3 (len 16, 32) per 64-coefficient block b.
    scf.for %b = %c0 to %c4 step %c1 : i64 {
      %s = arith.muli %b, %c64 : i64
      %i1 = arith.addi %s, %c16 : i64
      %i2 = arith.addi %s, %c32 : i64
      %i3 = arith.addi %s, %c48 : i64
      %b2 = arith.muli %b, %c2 : i64
      %k4 = arith.subi %c15, %b2 : i64
      %k5 = arith.subi %c14, %b2 : i64
      %k3 = arith.subi %c7, %b : i64
      %y3 = func.call @bc(%zm, %k3) : (!llvm.ptr, i64) -> vector<16xi16>
      %y3q = func.call @bc(%zq, %k3) : (!llvm.ptr, i64) -> vector<16xi16>
      %y4 = func.call @bc(%zm, %k4) : (!llvm.ptr, i64) -> vector<16xi16>
      %y4q = func.call @bc(%zq, %k4) : (!llvm.ptr, i64) -> vector<16xi16>
      %y5 = func.call @bc(%zm, %k5) : (!llvm.ptr, i64) -> vector<16xi16>
      %y5q = func.call @bc(%zq, %k5) : (!llvm.ptr, i64) -> vector<16xi16>
      %a0 = func.call @ld(%f, %s) : (!llvm.ptr, i64) -> vector<16xi16>
      %a1 = func.call @ld(%f, %i1) : (!llvm.ptr, i64) -> vector<16xi16>
      %a2 = func.call @ld(%f, %i2) : (!llvm.ptr, i64) -> vector<16xi16>
      %a3 = func.call @ld(%f, %i3) : (!llvm.ptr, i64) -> vector<16xi16>
      %e0, %e1 = func.call @ibfly(%a0, %a1, %y4, %y4q) : (vector<16xi16>, vector<16xi16>, vector<16xi16>, vector<16xi16>) -> (vector<16xi16>, vector<16xi16>)
      %e2, %e3 = func.call @ibfly(%a2, %a3, %y5, %y5q) : (vector<16xi16>, vector<16xi16>, vector<16xi16>, vector<16xi16>) -> (vector<16xi16>, vector<16xi16>)
      %d0, %d2 = func.call @ibfly(%e0, %e2, %y3, %y3q) : (vector<16xi16>, vector<16xi16>, vector<16xi16>, vector<16xi16>) -> (vector<16xi16>, vector<16xi16>)
      %d1, %d3 = func.call @ibfly(%e1, %e3, %y3, %y3q) : (vector<16xi16>, vector<16xi16>, vector<16xi16>, vector<16xi16>) -> (vector<16xi16>, vector<16xi16>)
      func.call @st(%d0, %f, %s) : (vector<16xi16>, !llvm.ptr, i64) -> ()
      func.call @st(%d1, %f, %i1) : (vector<16xi16>, !llvm.ptr, i64) -> ()
      func.call @st(%d2, %f, %i2) : (vector<16xi16>, !llvm.ptr, i64) -> ()
      func.call @st(%d3, %f, %i3) : (vector<16xi16>, !llvm.ptr, i64) -> ()
    }
    // Layers 2-1 (len 64, 128): the len-64 sums are reduced (they reach 8q,
    // and 16q would overflow at len 128); the scaling by 2^16 / 128 is folded
    // into the last layer: sums times f = 2^32 / 128 mod q, differences
    // times zeta_1 f (both Montgomery).
    %z2 = func.call @bc(%zm, %c2) : (!llvm.ptr, i64) -> vector<16xi16>
    %z2q = func.call @bc(%zq, %c2) : (!llvm.ptr, i64) -> vector<16xi16>
    %z3 = func.call @bc(%zm, %c3) : (!llvm.ptr, i64) -> vector<16xi16>
    %z3q = func.call @bc(%zq, %c3) : (!llvm.ptr, i64) -> vector<16xi16>
    %ff = arith.constant dense<1441> : vector<16xi16>
    %ffq = arith.constant dense<-10079> : vector<16xi16>
    %fz = arith.constant dense<1397> : vector<16xi16>
    %fzq = arith.constant dense<5237> : vector<16xi16>
    scf.for %j = %c0 to %c64 step %c16 : i64 {
      %i1 = arith.addi %j, %c64 : i64
      %i2 = arith.addi %j, %c128 : i64
      %i3 = arith.addi %j, %c192 : i64
      %a0 = func.call @ld(%f, %j) : (!llvm.ptr, i64) -> vector<16xi16>
      %a1 = func.call @ld(%f, %i1) : (!llvm.ptr, i64) -> vector<16xi16>
      %a2 = func.call @ld(%f, %i2) : (!llvm.ptr, i64) -> vector<16xi16>
      %a3 = func.call @ld(%f, %i3) : (!llvm.ptr, i64) -> vector<16xi16>
      %e0, %e1 = func.call @ibfly(%a0, %a1, %z3, %z3q) : (vector<16xi16>, vector<16xi16>, vector<16xi16>, vector<16xi16>) -> (vector<16xi16>, vector<16xi16>)
      %e2, %e3 = func.call @ibfly(%a2, %a3, %z2, %z2q) : (vector<16xi16>, vector<16xi16>, vector<16xi16>, vector<16xi16>) -> (vector<16xi16>, vector<16xi16>)
      %r0 = func.call @barrett(%e0) : (vector<16xi16>) -> vector<16xi16>
      %r2 = func.call @barrett(%e2) : (vector<16xi16>) -> vector<16xi16>
      %s0 = arith.addi %r0, %r2 : vector<16xi16>
      %t0 = arith.subi %r2, %r0 : vector<16xi16>
      %s1 = arith.addi %e1, %e3 : vector<16xi16>
      %t1 = arith.subi %e3, %e1 : vector<16xi16>
      %d0 = func.call @fqmul(%s0, %ff, %ffq) : (vector<16xi16>, vector<16xi16>, vector<16xi16>) -> vector<16xi16>
      %d2 = func.call @fqmul(%t0, %fz, %fzq) : (vector<16xi16>, vector<16xi16>, vector<16xi16>) -> vector<16xi16>
      %d1 = func.call @fqmul(%s1, %ff, %ffq) : (vector<16xi16>, vector<16xi16>, vector<16xi16>) -> vector<16xi16>
      %d3 = func.call @fqmul(%t1, %fz, %fzq) : (vector<16xi16>, vector<16xi16>, vector<16xi16>) -> vector<16xi16>
      func.call @st(%d0, %f, %j) : (vector<16xi16>, !llvm.ptr, i64) -> ()
      func.call @st(%d1, %f, %i1) : (vector<16xi16>, !llvm.ptr, i64) -> ()
      func.call @st(%d2, %f, %i2) : (vector<16xi16>, !llvm.ptr, i64) -> ()
      func.call @st(%d3, %f, %i3) : (vector<16xi16>, !llvm.ptr, i64) -> ()
    }
    return
  }

  func.func private @invntt_avx2(%f: !llvm.ptr) attributes {llvm.target_features = #llvm.target_features<["+avx", "+avx2"]>} {
    func.call @invntt_v(%f) : (!llvm.ptr) -> ()
    return
  }

  func.func @mlkem_invntt(%f: !llvm.ptr) {
    %hw = func.call @crypto_avx2() : () -> i1
    scf.if %hw {
      func.call @invntt_avx2(%f) : (!llvm.ptr) -> ()
    } else {
      func.call @invntt_v(%f) : (!llvm.ptr) -> ()
    }
    return
  }

  //===-- multiplication in T_q ------------------------------------------===//

  func.func private @mulcache_v(%bc: !llvm.ptr, %b: !llvm.ptr) attributes {llvm.passthrough = ["alwaysinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %gm = llvm.mlir.addressof @mk_gm : !llvm.ptr
    %gq = llvm.mlir.addressof @mk_gq : !llvm.ptr
    scf.for %c = %c0 to %c8 step %c1 : i64 {
      %s = arith.muli %c, %c32 : i64
      %s1 = arith.addi %s, %c16 : i64
      %o = arith.muli %c, %c16 : i64
      %b0 = func.call @ld(%b, %s) : (!llvm.ptr, i64) -> vector<16xi16>
      %b1 = func.call @ld(%b, %s1) : (!llvm.ptr, i64) -> vector<16xi16>
      %odd = vector.shuffle %b0, %b1 [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31] : vector<16xi16>, vector<16xi16>
      %g = func.call @ld(%gm, %o) : (!llvm.ptr, i64) -> vector<16xi16>
      %gqv = func.call @ld(%gq, %o) : (!llvm.ptr, i64) -> vector<16xi16>
      %m = func.call @fqmul(%odd, %g, %gqv) : (vector<16xi16>, vector<16xi16>, vector<16xi16>) -> vector<16xi16>
      func.call @st(%m, %bc, %o) : (vector<16xi16>, !llvm.ptr, i64) -> ()
    }
    return
  }

  func.func private @mulcache_avx2(%bc: !llvm.ptr, %b: !llvm.ptr) attributes {llvm.target_features = #llvm.target_features<["+avx", "+avx2"]>} {
    func.call @mulcache_v(%bc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  func.func @mlkem_mulcache(%bc: !llvm.ptr, %b: !llvm.ptr) {
    %hw = func.call @crypto_avx2() : () -> i1
    scf.if %hw {
      func.call @mulcache_avx2(%bc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      func.call @mulcache_v(%bc, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  func.func private @basemul_v(%r: !llvm.ptr, %a: !llvm.ptr, %astride: i64, %b: !llvm.ptr, %bc: !llvm.ptr, %k: i64) attributes {llvm.passthrough = ["alwaysinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c256 = arith.constant 256 : i64
    %c512 = arith.constant 512 : i64
    %zero = arith.constant dense<0> : vector<16xi32>
    scf.for %c = %c0 to %c8 step %c1 : i64 {
      %s = arith.muli %c, %c32 : i64
      %s1 = arith.addi %s, %c16 : i64
      %o = arith.muli %c, %c16 : i64
      %acc:2 = scf.for %j = %c0 to %k step %c1 iter_args(%e = %zero, %d = %zero) -> (vector<16xi32>, vector<16xi32>) : i64 {
        %ao = arith.muli %j, %astride : i64
        %bo = arith.muli %j, %c512 : i64
        %co = arith.muli %j, %c256 : i64
        %aj = llvm.getelementptr %a[%ao] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %bj = llvm.getelementptr %b[%bo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %cj = llvm.getelementptr %bc[%co] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %a0 = func.call @ld(%aj, %s) : (!llvm.ptr, i64) -> vector<16xi16>
        %a1 = func.call @ld(%aj, %s1) : (!llvm.ptr, i64) -> vector<16xi16>
        %b0 = func.call @ld(%bj, %s) : (!llvm.ptr, i64) -> vector<16xi16>
        %b1 = func.call @ld(%bj, %s1) : (!llvm.ptr, i64) -> vector<16xi16>
        %cc = func.call @ld(%cj, %o) : (!llvm.ptr, i64) -> vector<16xi16>
        %ae = vector.shuffle %a0, %a1 [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30] : vector<16xi16>, vector<16xi16>
        %ao2 = vector.shuffle %a0, %a1 [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31] : vector<16xi16>, vector<16xi16>
        %be = vector.shuffle %b0, %b1 [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30] : vector<16xi16>, vector<16xi16>
        %bo2 = vector.shuffle %b0, %b1 [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31] : vector<16xi16>, vector<16xi16>
        %xae = arith.extsi %ae : vector<16xi16> to vector<16xi32>
        %xao = arith.extsi %ao2 : vector<16xi16> to vector<16xi32>
        %xbe = arith.extsi %be : vector<16xi16> to vector<16xi32>
        %xbo = arith.extsi %bo2 : vector<16xi16> to vector<16xi32>
        %xc = arith.extsi %cc : vector<16xi16> to vector<16xi32>
        %p0 = arith.muli %xae, %xbe : vector<16xi32>
        %p1 = arith.muli %xao, %xc : vector<16xi32>
        %p2 = arith.muli %xae, %xbo : vector<16xi32>
        %p3 = arith.muli %xao, %xbe : vector<16xi32>
        %e1 = arith.addi %e, %p0 : vector<16xi32>
        %e2 = arith.addi %e1, %p1 : vector<16xi32>
        %d1 = arith.addi %d, %p2 : vector<16xi32>
        %d2 = arith.addi %d1, %p3 : vector<16xi32>
        scf.yield %e2, %d2 : vector<16xi32>, vector<16xi32>
      }
      %re = func.call @mont32(%acc#0) : (vector<16xi32>) -> vector<16xi16>
      %ro = func.call @mont32(%acc#1) : (vector<16xi32>) -> vector<16xi16>
      %r0 = vector.shuffle %re, %ro [0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23] : vector<16xi16>, vector<16xi16>
      %r1 = vector.shuffle %re, %ro [8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31] : vector<16xi16>, vector<16xi16>
      func.call @st(%r0, %r, %s) : (vector<16xi16>, !llvm.ptr, i64) -> ()
      func.call @st(%r1, %r, %s1) : (vector<16xi16>, !llvm.ptr, i64) -> ()
    }
    return
  }

  func.func private @basemul_avx2(%r: !llvm.ptr, %a: !llvm.ptr, %astride: i64, %b: !llvm.ptr, %bc: !llvm.ptr, %k: i64) attributes {llvm.target_features = #llvm.target_features<["+avx", "+avx2"]>} {
    func.call @basemul_v(%r, %a, %astride, %b, %bc, %k) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  func.func @mlkem_basemul_acc(%r: !llvm.ptr, %a: !llvm.ptr, %astride: i64, %b: !llvm.ptr, %bc: !llvm.ptr, %k: i64) {
    %hw = func.call @crypto_avx2() : () -> i1
    scf.if %hw {
      func.call @basemul_avx2(%r, %a, %astride, %b, %bc, %k) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> ()
    } else {
      func.call @basemul_v(%r, %a, %astride, %b, %bc, %k) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }

  //===-- coefficient-wise ------------------------------------------------===//

  // r = r * 2^16 + e (Montgomery multiplication by 2^32 mod q = 1353):
  // cancels the 2^-16 of mlkem_basemul_acc in t = A s + e; |r| < 3q / 2.
  func.func @mlkem_poly_tomont_add(%r: !llvm.ptr, %e: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %c256 = arith.constant 256 : i64
    %m = arith.constant dense<1353> : vector<16xi16>
    %mq = arith.constant dense<20553> : vector<16xi16>
    scf.for %i = %c0 to %c256 step %c16 : i64 {
      %x = func.call @ld(%r, %i) : (!llvm.ptr, i64) -> vector<16xi16>
      %y = func.call @ld(%e, %i) : (!llvm.ptr, i64) -> vector<16xi16>
      %t = func.call @fqmul(%x, %m, %mq) : (vector<16xi16>, vector<16xi16>, vector<16xi16>) -> vector<16xi16>
      %s = arith.addi %t, %y : vector<16xi16>
      func.call @st(%s, %r, %i) : (vector<16xi16>, !llvm.ptr, i64) -> ()
    }
    return
  }

  // r = a + b and r = a - b without reduction (callers keep |r| < 2^15).
  func.func @mlkem_poly_add(%r: !llvm.ptr, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %c256 = arith.constant 256 : i64
    scf.for %i = %c0 to %c256 step %c16 : i64 {
      %x = func.call @ld(%a, %i) : (!llvm.ptr, i64) -> vector<16xi16>
      %y = func.call @ld(%b, %i) : (!llvm.ptr, i64) -> vector<16xi16>
      %s = arith.addi %x, %y : vector<16xi16>
      func.call @st(%s, %r, %i) : (vector<16xi16>, !llvm.ptr, i64) -> ()
    }
    return
  }

  func.func @mlkem_poly_sub(%r: !llvm.ptr, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %c256 = arith.constant 256 : i64
    scf.for %i = %c0 to %c256 step %c16 : i64 {
      %x = func.call @ld(%a, %i) : (!llvm.ptr, i64) -> vector<16xi16>
      %y = func.call @ld(%b, %i) : (!llvm.ptr, i64) -> vector<16xi16>
      %s = arith.subi %x, %y : vector<16xi16>
      func.call @st(%s, %r, %i) : (vector<16xi16>, !llvm.ptr, i64) -> ()
    }
    return
  }

  //===-- sampling ----------------------------------------------------------===//

  // Rejection sampling (Algorithm 7 inner loop) of 12-bit candidates from
  // buf[0..len) into f[ctr..256); returns the new count.
  func.func private @rej(%f: !llvm.ptr, %ctr0: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c256 = arith.constant 256 : i64
    %q = arith.constant 3329 : i32
    %c4i = arith.constant 4 : i32
    %c8i = arith.constant 8 : i32
    %c15 = arith.constant 15 : i32
    %r:2 = scf.while (%pos = %c0, %ctr = %ctr0) : (i64, i64) -> (i64, i64) {
      %p3 = arith.addi %pos, %c3 : i64
      %fits = arith.cmpi ule, %p3, %len : i64
      %room = arith.cmpi ult, %ctr, %c256 : i64
      %go = arith.andi %fits, %room : i1
      scf.condition(%go) %pos, %ctr : i64, i64
    } do {
    ^bb0(%pos: i64, %ctr: i64):
      %q0 = llvm.getelementptr %buf[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x0 = llvm.load %q0 : !llvm.ptr -> i8
      %q1 = llvm.getelementptr %q0[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %x1 = llvm.load %q1 : !llvm.ptr -> i8
      %q2 = llvm.getelementptr %q0[2] : (!llvm.ptr) -> !llvm.ptr, i8
      %x2 = llvm.load %q2 : !llvm.ptr -> i8
      %y0 = arith.extui %x0 : i8 to i32
      %y1 = arith.extui %x1 : i8 to i32
      %y2 = arith.extui %x2 : i8 to i32
      %lo1 = arith.andi %y1, %c15 : i32
      %lo1s = arith.shli %lo1, %c8i : i32
      %d1 = arith.ori %y0, %lo1s : i32
      %hi1 = arith.shrui %y1, %c4i : i32
      %y2s = arith.shli %y2, %c4i : i32
      %d2 = arith.ori %hi1, %y2s : i32
      %ok1 = arith.cmpi ult, %d1, %q : i32
      scf.if %ok1 {
        %sp = llvm.getelementptr %f[%ctr] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %sv = arith.trunci %d1 : i32 to i16
        llvm.store %sv, %sp : i16, !llvm.ptr
      }
      %inc1 = arith.extui %ok1 : i1 to i64
      %ctr1 = arith.addi %ctr, %inc1 : i64
      %ok2a = arith.cmpi ult, %d2, %q : i32
      %room = arith.cmpi ult, %ctr1, %c256 : i64
      %ok2 = arith.andi %ok2a, %room : i1
      scf.if %ok2 {
        %sp = llvm.getelementptr %f[%ctr1] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %sv = arith.trunci %d2 : i32 to i16
        llvm.store %sv, %sp : i16, !llvm.ptr
      }
      %inc2 = arith.extui %ok2 : i1 to i64
      %ctr2 = arith.addi %ctr1, %inc2 : i64
      %pn = arith.addi %pos, %c3 : i64
      scf.yield %pn, %ctr2 : i64, i64
    }
    return %r#1 : i64
  }

  // SampleNTT over SHAKE128(rho[32] || j || i): three blocks first (336
  // candidates, 273 accepted on average; fewer than 256 with probability
  // 0.8 %), then one block at a time.  Public input (rho is part of the
  // public key).
  func.func @mlkem_sample_ntt(%f: !llvm.ptr, %rho: !llvm.ptr, %i: i64, %j: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %c168 = arith.constant 168 : i64
    %c256 = arith.constant 256 : i64
    %c504 = arith.constant 504 : i64
    %st = llvm.alloca %c1 x !llvm.array<28 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c1 x !llvm.array<504 x i8> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @shake128_init(%st) : (!llvm.ptr) -> ()
    llvm.call @keccak_absorb(%st, %rho, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %jb = arith.trunci %j : i64 to i8
    %ib = arith.trunci %i : i64 to i8
    llvm.store %jb, %buf : i8, !llvm.ptr
    %b1p = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %ib, %b1p : i8, !llvm.ptr
    llvm.call @keccak_absorb(%st, %buf, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @keccak_squeeze(%st, %buf, %c504) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %n0 = func.call @rej(%f, %c0, %buf, %c504) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %n = scf.while (%cnt = %n0) : (i64) -> i64 {
      %more = arith.cmpi ult, %cnt, %c256 : i64
      scf.condition(%more) %cnt : i64
    } do {
    ^bb0(%cnt: i64):
      llvm.call @keccak_squeeze(%st, %buf, %c168) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %c = func.call @rej(%f, %cnt, %buf, %c168) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %c : i64
    }
    return
  }

  // Four input strings seed || two nonce bytes (len = slen + 2) for the
  // 4-way sponge at in[0..4 * (slen + 2)).
  func.func private @x4_inputs(%in: !llvm.ptr, %seed: !llvm.ptr, %slen: i64, %n0: i64, %n1: i64, %n2: i64, %n3: i64, %nbytes: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %len = arith.addi %slen, %nbytes : i64
    %ns = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %n0, %ns : i64, !llvm.ptr
    %p1 = llvm.getelementptr %ns[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %n1, %p1 : i64, !llvm.ptr
    %p2 = llvm.getelementptr %ns[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %n2, %p2 : i64, !llvm.ptr
    %p3 = llvm.getelementptr %ns[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %n3, %p3 : i64, !llvm.ptr
    scf.for %k = %c0 to %c4 step %c1 : i64 {
      %o = arith.muli %k, %len : i64
      %d = llvm.getelementptr %in[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      "llvm.intr.memcpy"(%d, %seed, %slen) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %np = llvm.getelementptr %ns[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %n = llvm.load %np : !llvm.ptr -> i64
      %e = llvm.getelementptr %d[%slen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.for %b = %c0 to %nbytes step %c1 : i64 {
        %sh = arith.muli %b, %c8 : i64
        %v = arith.shrui %n, %sh : i64
        %v8 = arith.trunci %v : i64 to i8
        %bp = llvm.getelementptr %e[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %v8, %bp : i8, !llvm.ptr
      }
    }
    return
  }

  func.func @mlkem_sample_ntt_x4(%f0: !llvm.ptr, %f1: !llvm.ptr, %f2: !llvm.ptr, %f3: !llvm.ptr, %rho: !llvm.ptr, %n0: i64, %n1: i64, %n2: i64, %n3: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c32 = arith.constant 32 : i64
    %c34 = arith.constant 34 : i64
    %c68 = arith.constant 68 : i64
    %c102 = arith.constant 102 : i64
    %c168 = arith.constant 168 : i64
    %c256 = arith.constant 256 : i64
    %c504 = arith.constant 504 : i64
    %ds = arith.constant 31 : i64
    %in = llvm.alloca %c1 x !llvm.array<136 x i8> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %st = llvm.alloca %c1 x !llvm.array<100 x i64> {alignment = 32 : i64} : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c1 x !llvm.array<2016 x i8> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @x4_inputs(%in, %rho, %c32, %n0, %n1, %n2, %n3, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    %in1 = llvm.getelementptr %in[%c34] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %in2 = llvm.getelementptr %in[%c68] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %in3 = llvm.getelementptr %in[%c102] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b1 = llvm.getelementptr %buf[504] : (!llvm.ptr) -> !llvm.ptr, i8
    %b2 = llvm.getelementptr %buf[1008] : (!llvm.ptr) -> !llvm.ptr, i8
    %b3 = llvm.getelementptr %buf[1512] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @keccak_x4_absorb_once(%st, %in, %in1, %in2, %in3, %c34, %c168, %ds) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    llvm.call @keccak_x4_squeezeblocks(%st, %buf, %b1, %b2, %b3, %c3, %c168) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %k0 = func.call @rej(%f0, %c0, %buf, %c504) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k1 = func.call @rej(%f1, %c0, %b1, %c504) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k2 = func.call @rej(%f2, %c0, %b2, %c504) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k3 = func.call @rej(%f3, %c0, %b3, %c504) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r:4 = scf.while (%a0 = %k0, %a1 = %k1, %a2 = %k2, %a3 = %k3) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %m01 = arith.minui %a0, %a1 : i64
      %m23 = arith.minui %a2, %a3 : i64
      %m = arith.minui %m01, %m23 : i64
      %more = arith.cmpi ult, %m, %c256 : i64
      scf.condition(%more) %a0, %a1, %a2, %a3 : i64, i64, i64, i64
    } do {
    ^bb0(%a0: i64, %a1: i64, %a2: i64, %a3: i64):
      llvm.call @keccak_x4_squeezeblocks(%st, %buf, %b1, %b2, %b3, %c1, %c168) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %e0 = func.call @rej(%f0, %a0, %buf, %c168) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %e1 = func.call @rej(%f1, %a1, %b1, %c168) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %e2 = func.call @rej(%f2, %a2, %b2, %c168) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %e3 = func.call @rej(%f3, %a3, %b3, %c168) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %e0, %e1, %e2, %e3 : i64, i64, i64, i64
    }
    return
  }

  // SamplePolyCBD_2 of 128 bytes: per 32-bit little-endian word w, the
  // 2-bit fields of (w & 0x55555555) + ((w >> 1) & 0x55555555) hold the
  // pair sums, coefficient = field 2t - field 2t + 1.
  func.func private @cbd2(%f: !llvm.ptr, %buf: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %m55 = arith.constant 1431655765 : i32
    %c1i = arith.constant 1 : i32
    %c2i = arith.constant 2 : i32
    %c3i = arith.constant 3 : i32
    %c4i = arith.constant 4 : i32
    scf.for %i = %c0 to %c32 step %c1 : i64 {
      %wp = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %w = llvm.load %wp {alignment = 1 : i64} : !llvm.ptr -> i32
      %a = arith.andi %w, %m55 : i32
      %w1 = arith.shrui %w, %c1i : i32
      %b = arith.andi %w1, %m55 : i32
      %d = arith.addi %a, %b : i32
      %base = arith.muli %i, %c8 : i64
      scf.for %k = %c0 to %c8 step %c1 : i64 {
        %k32 = arith.trunci %k : i64 to i32
        %sh = arith.muli %k32, %c4i : i32
        %x0 = arith.shrui %d, %sh : i32
        %x = arith.andi %x0, %c3i : i32
        %y0 = arith.shrui %x0, %c2i : i32
        %y = arith.andi %y0, %c3i : i32
        %v = arith.subi %x, %y : i32
        %idx = arith.addi %base, %k : i64
        %sp = llvm.getelementptr %f[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %sv = arith.trunci %v : i32 to i16
        llvm.store %sv, %sp : i16, !llvm.ptr
      }
    }
    return
  }

  func.func @mlkem_sample_cbd2_x4(%f0: !llvm.ptr, %f1: !llvm.ptr, %f2: !llvm.ptr, %f3: !llvm.ptr, %s: !llvm.ptr, %n0: i64, %n1: i64, %n2: i64, %n3: i64) {
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %c33 = arith.constant 33 : i64
    %c66 = arith.constant 66 : i64
    %c99 = arith.constant 99 : i64
    %c136 = arith.constant 136 : i64
    %c132 = arith.constant 132 : i64
    %c544 = arith.constant 544 : i64
    %c800 = arith.constant 800 : i64
    %ds = arith.constant 31 : i64
    %in = llvm.alloca %c1 x !llvm.array<132 x i8> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %st = llvm.alloca %c1 x !llvm.array<100 x i64> {alignment = 32 : i64} : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c1 x !llvm.array<544 x i8> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @x4_inputs(%in, %s, %c32, %n0, %n1, %n2, %n3, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    %in1 = llvm.getelementptr %in[%c33] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %in2 = llvm.getelementptr %in[%c66] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %in3 = llvm.getelementptr %in[%c99] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b1 = llvm.getelementptr %buf[136] : (!llvm.ptr) -> !llvm.ptr, i8
    %b2 = llvm.getelementptr %buf[272] : (!llvm.ptr) -> !llvm.ptr, i8
    %b3 = llvm.getelementptr %buf[408] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @keccak_x4_absorb_once(%st, %in, %in1, %in2, %in3, %c33, %c136, %ds) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    llvm.call @keccak_x4_squeezeblocks(%st, %buf, %b1, %b2, %b3, %c1, %c136) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    func.call @cbd2(%f0, %buf) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @cbd2(%f1, %b1) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @cbd2(%f2, %b2) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @cbd2(%f3, %b3) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @ct_wipe(%in, %c132) : (!llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%st, %c800) : (!llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%buf, %c544) : (!llvm.ptr, i64) -> ()
    return
  }

  //===-- encoding --------------------------------------------------------===//

  // x mod q in [0, q) for |x| < 2^15: Barrett, then + q when negative.
  func.func private @canon(%x: i32) -> i32 {
    %v = arith.constant 20159 : i32
    %h = arith.constant 512 : i32
    %s10 = arith.constant 10 : i32
    %s16 = arith.constant 16 : i32
    %s31 = arith.constant 31 : i32
    %q = arith.constant 3329 : i32
    %p = arith.muli %x, %v : i32
    %t0 = arith.shrsi %p, %s16 : i32
    %t1 = arith.addi %t0, %h : i32
    %t = arith.shrsi %t1, %s10 : i32
    %tq = arith.muli %t, %q : i32
    %r = arith.subi %x, %tq : i32
    %neg = arith.shrsi %r, %s31 : i32
    %add = arith.andi %neg, %q : i32
    %c = arith.addi %r, %add : i32
    return %c : i32
  }

  func.func private @coef(%f: !llvm.ptr, %i: i64) -> i32 {
    %p = llvm.getelementptr %f[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %v = llvm.load %p : !llvm.ptr -> i16
    %x = arith.extsi %v : i16 to i32
    %c = func.call @canon(%x) : (i32) -> i32
    return %c : i32
  }

  // ByteEncode_12 of f mod q: two coefficients per three bytes.
  func.func @mlkem_encode12(%out: !llvm.ptr, %f: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c128 = arith.constant 128 : i64
    %c4i = arith.constant 4 : i32
    %c8i = arith.constant 8 : i32
    %c15 = arith.constant 15 : i32
    scf.for %i = %c0 to %c128 step %c1 : i64 {
      %e = arith.muli %i, %c2 : i64
      %o = arith.addi %e, %c1 : i64
      %x0 = func.call @coef(%f, %e) : (!llvm.ptr, i64) -> i32
      %x1 = func.call @coef(%f, %o) : (!llvm.ptr, i64) -> i32
      %b0 = arith.trunci %x0 : i32 to i8
      %h0 = arith.shrui %x0, %c8i : i32
      %l1 = arith.andi %x1, %c15 : i32
      %l1s = arith.shli %l1, %c4i : i32
      %m = arith.ori %h0, %l1s : i32
      %b1 = arith.trunci %m : i32 to i8
      %h1 = arith.shrui %x1, %c4i : i32
      %b2 = arith.trunci %h1 : i32 to i8
      %ob = arith.muli %i, %c3 : i64
      %p0 = llvm.getelementptr %out[%ob] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b0, %p0 : i8, !llvm.ptr
      %p1 = llvm.getelementptr %p0[1] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %b1, %p1 : i8, !llvm.ptr
      %p2 = llvm.getelementptr %p0[2] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %b2, %p2 : i8, !llvm.ptr
    }
    return
  }

  // ByteDecode_12 then mod q (a field >= q loses q; constant time).
  func.func @mlkem_decode12(%f: !llvm.ptr, %in: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c128 = arith.constant 128 : i64
    %c4i = arith.constant 4 : i32
    %c8i = arith.constant 8 : i32
    %c15 = arith.constant 15 : i32
    %q = arith.constant 3329 : i32
    %z = arith.constant 0 : i32
    scf.for %i = %c0 to %c128 step %c1 : i64 {
      %ib = arith.muli %i, %c3 : i64
      %p0 = llvm.getelementptr %in[%ib] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %p1 = llvm.getelementptr %p0[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %p2 = llvm.getelementptr %p0[2] : (!llvm.ptr) -> !llvm.ptr, i8
      %v0 = llvm.load %p0 : !llvm.ptr -> i8
      %v1 = llvm.load %p1 : !llvm.ptr -> i8
      %v2 = llvm.load %p2 : !llvm.ptr -> i8
      %y0 = arith.extui %v0 : i8 to i32
      %y1 = arith.extui %v1 : i8 to i32
      %y2 = arith.extui %v2 : i8 to i32
      %l1 = arith.andi %y1, %c15 : i32
      %l1s = arith.shli %l1, %c8i : i32
      %x0 = arith.ori %y0, %l1s : i32
      %h1 = arith.shrui %y1, %c4i : i32
      %y2s = arith.shli %y2, %c4i : i32
      %x1 = arith.ori %h1, %y2s : i32
      %g0 = arith.cmpi uge, %x0, %q : i32
      %g1 = arith.cmpi uge, %x1, %q : i32
      %s0 = arith.select %g0, %q, %z : i32
      %s1 = arith.select %g1, %q, %z : i32
      %r0 = arith.subi %x0, %s0 : i32
      %r1 = arith.subi %x1, %s1 : i32
      %e = arith.muli %i, %c2 : i64
      %o = arith.addi %e, %c1 : i64
      %q0 = llvm.getelementptr %f[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %t0 = arith.trunci %r0 : i32 to i16
      llvm.store %t0, %q0 : i16, !llvm.ptr
      %q1 = llvm.getelementptr %f[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %t1 = arith.trunci %r1 : i32 to i16
      llvm.store %t1, %q1 : i16, !llvm.ptr
    }
    return
  }

  // ByteEncode_d(Compress_d(f mod q)), 32 d bytes: Compress_d(x) =
  // round(2^d x / q) mod 2^d = ((2^d x + 1664) 161271) >> 29 mod 2^d
  // (exact for every x in [0, q) and d <= 11), packed little-endian as it
  // is computed.
  func.func @mlkem_compress_encode(%out: !llvm.ptr, %f: !llvm.ptr, %d: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c29 = arith.constant 29 : i64
    %c256 = arith.constant 256 : i64
    %half = arith.constant 1664 : i64
    %magic = arith.constant 161271 : i64
    %one = arith.shli %c1, %d : i64
    %mask = arith.subi %one, %c1 : i64
    %r:3 = scf.for %i = %c0 to %c256 step %c1 iter_args(%acc = %c0, %nb = %c0, %o = %c0) -> (i64, i64, i64) : i64 {
      %x32 = func.call @coef(%f, %i) : (!llvm.ptr, i64) -> i32
      %x = arith.extui %x32 : i32 to i64
      %xs = arith.shli %x, %d : i64
      %xr = arith.addi %xs, %half : i64
      %m = arith.muli %xr, %magic : i64
      %y0 = arith.shrui %m, %c29 : i64
      %y = arith.andi %y0, %mask : i64
      %vs = arith.shli %y, %nb : i64
      %acc1 = arith.ori %acc, %vs : i64
      %nb1 = arith.addi %nb, %d : i64
      %w:3 = scf.while (%a = %acc1, %n = %nb1, %oo = %o) : (i64, i64, i64) -> (i64, i64, i64) {
        %full = arith.cmpi uge, %n, %c8 : i64
        scf.condition(%full) %a, %n, %oo : i64, i64, i64
      } do {
      ^bb0(%a: i64, %n: i64, %oo: i64):
        %byte = arith.trunci %a : i64 to i8
        %p = llvm.getelementptr %out[%oo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %byte, %p : i8, !llvm.ptr
        %a2 = arith.shrui %a, %c8 : i64
        %n2 = arith.subi %n, %c8 : i64
        %o2 = arith.addi %oo, %c1 : i64
        scf.yield %a2, %n2, %o2 : i64, i64, i64
      }
      scf.yield %w#0, %w#1, %w#2 : i64, i64, i64
    }
    return
  }

  // Decompress_d(ByteDecode_d(in)): f = round(q y / 2^d), in [0, q).
  func.func @mlkem_decode_decompress(%f: !llvm.ptr, %in: !llvm.ptr, %d: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c256 = arith.constant 256 : i64
    %q = arith.constant 3329 : i64
    %one = arith.shli %c1, %d : i64
    %mask = arith.subi %one, %c1 : i64
    %dm1 = arith.subi %d, %c1 : i64
    %half = arith.shli %c1, %dm1 : i64
    %r:3 = scf.for %i = %c0 to %c256 step %c1 iter_args(%acc = %c0, %nb = %c0, %o = %c0) -> (i64, i64, i64) : i64 {
      %w:3 = scf.while (%a = %acc, %n = %nb, %oo = %o) : (i64, i64, i64) -> (i64, i64, i64) {
        %short = arith.cmpi ult, %n, %d : i64
        scf.condition(%short) %a, %n, %oo : i64, i64, i64
      } do {
      ^bb0(%a: i64, %n: i64, %oo: i64):
        %p = llvm.getelementptr %in[%oo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %byte = llvm.load %p : !llvm.ptr -> i8
        %b64 = arith.extui %byte : i8 to i64
        %bs = arith.shli %b64, %n : i64
        %a2 = arith.ori %a, %bs : i64
        %n2 = arith.addi %n, %c8 : i64
        %o2 = arith.addi %oo, %c1 : i64
        scf.yield %a2, %n2, %o2 : i64, i64, i64
      }
      %y = arith.andi %w#0, %mask : i64
      %m = arith.muli %y, %q : i64
      %mr = arith.addi %m, %half : i64
      %x = arith.shrui %mr, %d : i64
      %sp = llvm.getelementptr %f[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %sv = arith.trunci %x : i64 to i16
      llvm.store %sv, %sp : i16, !llvm.ptr
      %a3 = arith.shrui %w#0, %d : i64
      %n3 = arith.subi %w#1, %d : i64
      scf.yield %a3, %n3, %w#2 : i64, i64, i64
    }
    return
  }
}
