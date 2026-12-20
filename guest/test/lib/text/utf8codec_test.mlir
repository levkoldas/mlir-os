// utf8_next's U+FFFD substitution of maximal subparts (Unicode §3.9),
// utf8_prev, utf8_encode and utf8_valid; test_utf8codec_valid_random:
// 4000 buffers of 0..400 bytes, ASCII runs with multi-byte characters and
// occasional corrupted bytes at every offset, utf8_valid against a
// reference walk (every utf8_next step re-encodes to the bytes it
// consumed), so utf8_valid's 32-byte ASCII skip meets non-ASCII bytes at
// each position of a block and across block ends.
module {
  func.func private @utf8_next(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @utf8_prev(!llvm.ptr, i64, i64) -> i64
  func.func private @utf8_encode(i64, !llvm.ptr) -> i64
  func.func private @utf8_valid(!llvm.ptr, i64) -> i1
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.mlir.global internal constant @u8_t38("\61\F1\80\80\E1\80\C2\62\80\63\80\BF\64") {alignment = 1 : i64}
  llvm.mlir.global internal constant @u8_t38_cp(dense<[97, 65533, 65533, 65533, 98, 65533, 99, 65533, 65533, 100]> : tensor<10xi64>) : !llvm.array<10 x i64>
  llvm.mlir.global internal constant @u8_t38_st(dense<[0, 1, 4, 6, 7, 8, 9, 10, 11, 12, 13]> : tensor<11xi64>) : !llvm.array<11 x i64>
  llvm.mlir.global internal constant @u8_surr("\ED\A0\80") {alignment = 1 : i64}
  llvm.mlir.global internal constant @u8_surr_cp(dense<[65533, 65533, 65533]> : tensor<3xi64>) : !llvm.array<3 x i64>
  llvm.mlir.global internal constant @u8_surr_st(dense<[0, 1, 2, 3]> : tensor<4xi64>) : !llvm.array<4 x i64>
  llvm.mlir.global internal constant @u8_over("\C0\AF") {alignment = 1 : i64}
  llvm.mlir.global internal constant @u8_over_cp(dense<[65533, 65533]> : tensor<2xi64>) : !llvm.array<2 x i64>
  llvm.mlir.global internal constant @u8_over_st(dense<[0, 1, 2]> : tensor<3xi64>) : !llvm.array<3 x i64>
  llvm.mlir.global internal constant @u8_e0("\E0\80\80") {alignment = 1 : i64}
  llvm.mlir.global internal constant @u8_e0_cp(dense<[65533, 65533, 65533]> : tensor<3xi64>) : !llvm.array<3 x i64>
  llvm.mlir.global internal constant @u8_e0_st(dense<[0, 1, 2, 3]> : tensor<4xi64>) : !llvm.array<4 x i64>
  llvm.mlir.global internal constant @u8_big("\F4\90\80\80") {alignment = 1 : i64}
  llvm.mlir.global internal constant @u8_big_cp(dense<[65533, 65533, 65533, 65533]> : tensor<4xi64>) : !llvm.array<4 x i64>
  llvm.mlir.global internal constant @u8_big_st(dense<[0, 1, 2, 3, 4]> : tensor<5xi64>) : !llvm.array<5 x i64>
  llvm.mlir.global internal constant @u8_trunc("\41\E2\82") {alignment = 1 : i64}
  llvm.mlir.global internal constant @u8_trunc_cp(dense<[65, 65533]> : tensor<2xi64>) : !llvm.array<2 x i64>
  llvm.mlir.global internal constant @u8_trunc_st(dense<[0, 1, 3]> : tensor<3xi64>) : !llvm.array<3 x i64>
  llvm.mlir.global internal constant @u8_emoji("\F0\9F\98\80\C3\A9") {alignment = 1 : i64}
  llvm.mlir.global internal constant @u8_emoji_cp(dense<[128512, 233]> : tensor<2xi64>) : !llvm.array<2 x i64>
  llvm.mlir.global internal constant @u8_emoji_st(dense<[0, 4, 6]> : tensor<3xi64>) : !llvm.array<3 x i64>
  llvm.mlir.global internal constant @u8_enc0("\41") {alignment = 1 : i64}
  llvm.mlir.global internal constant @u8_enc1("\C3\A9") {alignment = 1 : i64}
  llvm.mlir.global internal constant @u8_enc2("\E2\82\AC") {alignment = 1 : i64}
  llvm.mlir.global internal constant @u8_enc3("\F0\9F\98\80") {alignment = 1 : i64}
  llvm.mlir.global internal constant @u8_enc4("\F4\8F\BF\BF") {alignment = 1 : i64}
  llvm.mlir.global internal constant @u8_enc5("\EF\BF\BD") {alignment = 1 : i64}
  llvm.mlir.global internal constant @u8_enc6("\EF\BF\BD") {alignment = 1 : i64}
  llvm.mlir.global internal constant @u8_enc7("\EF\BF\BD") {alignment = 1 : i64}

  // utf8_next from 0 yields cps[0..n) at the offsets sts[0..n] (sts[n] =
  // len), and utf8_prev from len steps back through the same offsets.
  func.func private @u8t_walk(%buf: !llvm.ptr, %len: i64, %cps: !llvm.ptr, %sts: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %f2:2 = scf.for %k1 = %c0 to %n step %c1 iter_args(%a3 = %c0, %a4 = %true) -> (i64, i1) : i64 {
      %q5 = llvm.getelementptr %sts[%k1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %l6 = llvm.load %q5 : !llvm.ptr -> i64
      %nx7 = func.call @utf8_next(%buf, %len, %a3, %slot) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %cp8 = llvm.load %slot : !llvm.ptr -> i64
      %q9 = llvm.getelementptr %cps[%k1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %l10 = llvm.load %q9 : !llvm.ptr -> i64
      %v11 = arith.addi %k1, %c1 : i64
      %q12 = llvm.getelementptr %sts[%v11] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %l13 = llvm.load %q12 : !llvm.ptr -> i64
      %b14 = arith.cmpi eq, %a3, %l6 : i64
      %b15 = arith.cmpi eq, %cp8, %l10 : i64
      %b16 = arith.cmpi eq, %nx7, %l13 : i64
      %b17 = arith.andi %a4, %b14 : i1
      %b18 = arith.andi %b17, %b15 : i1
      %b19 = arith.andi %b18, %b16 : i1
      scf.yield %nx7, %b19 : i64, i1
    }
    %b20 = arith.cmpi eq, %f2#0, %len : i64
    %b21 = arith.andi %f2#1, %b20 : i1
    %f23:2 = scf.for %k22 = %c0 to %n step %c1 iter_args(%a24 = %len, %a25 = %b21) -> (i64, i1) : i64 {
      %v26 = arith.addi %k22, %c1 : i64
      %v27 = arith.subi %n, %v26 : i64
      %q28 = llvm.getelementptr %sts[%v27] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %l29 = llvm.load %q28 : !llvm.ptr -> i64
      %pv30 = func.call @utf8_prev(%buf, %len, %a24) : (!llvm.ptr, i64, i64) -> i64
      %b31 = arith.cmpi eq, %pv30, %l29 : i64
      %b32 = arith.andi %a25, %b31 : i1
      scf.yield %pv30, %b32 : i64, i1
    }
    return %f23#1 : i1
  }

  // Unicode §3.9 Table 3-8 (61 F1 80 80 E1 80 C2 62 80 63 80 BF 64 decodes
  // to 61 FFFD FFFD FFFD 62 FFFD 63 FFFD FFFD 64: one U+FFFD per maximal
  // subpart), plus a surrogate, an overlong form, a too-short E0 form, a value
  // above U+10FFFF, a sequence truncated by the end and a valid 4-byte form;
  // utf8_prev walks back through the same units.
  func.func @test_utf8codec_maximal_subparts() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c13 = arith.constant 13 : i64
    %c10 = arith.constant 10 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %g1 = llvm.mlir.addressof @u8_t38 : !llvm.ptr
    %g2 = llvm.mlir.addressof @u8_t38_cp : !llvm.ptr
    %g3 = llvm.mlir.addressof @u8_t38_st : !llvm.ptr
    %ok4 = func.call @u8t_walk(%g1, %c13, %g2, %g3, %c10) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i1
    %acc5 = func.call @t_expect(%c0, %ok4, %c1) : (i64, i1, i64) -> i64
    %g6 = llvm.mlir.addressof @u8_surr : !llvm.ptr
    %g7 = llvm.mlir.addressof @u8_surr_cp : !llvm.ptr
    %g8 = llvm.mlir.addressof @u8_surr_st : !llvm.ptr
    %ok9 = func.call @u8t_walk(%g6, %c3, %g7, %g8, %c3) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i1
    %acc10 = func.call @t_expect(%acc5, %ok9, %c2) : (i64, i1, i64) -> i64
    %g11 = llvm.mlir.addressof @u8_over : !llvm.ptr
    %g12 = llvm.mlir.addressof @u8_over_cp : !llvm.ptr
    %g13 = llvm.mlir.addressof @u8_over_st : !llvm.ptr
    %ok14 = func.call @u8t_walk(%g11, %c2, %g12, %g13, %c2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i1
    %acc15 = func.call @t_expect(%acc10, %ok14, %c3) : (i64, i1, i64) -> i64
    %g16 = llvm.mlir.addressof @u8_e0 : !llvm.ptr
    %g17 = llvm.mlir.addressof @u8_e0_cp : !llvm.ptr
    %g18 = llvm.mlir.addressof @u8_e0_st : !llvm.ptr
    %ok19 = func.call @u8t_walk(%g16, %c3, %g17, %g18, %c3) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i1
    %acc20 = func.call @t_expect(%acc15, %ok19, %c4) : (i64, i1, i64) -> i64
    %g21 = llvm.mlir.addressof @u8_big : !llvm.ptr
    %g22 = llvm.mlir.addressof @u8_big_cp : !llvm.ptr
    %g23 = llvm.mlir.addressof @u8_big_st : !llvm.ptr
    %ok24 = func.call @u8t_walk(%g21, %c4, %g22, %g23, %c4) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i1
    %acc25 = func.call @t_expect(%acc20, %ok24, %c5) : (i64, i1, i64) -> i64
    %g26 = llvm.mlir.addressof @u8_trunc : !llvm.ptr
    %g27 = llvm.mlir.addressof @u8_trunc_cp : !llvm.ptr
    %g28 = llvm.mlir.addressof @u8_trunc_st : !llvm.ptr
    %ok29 = func.call @u8t_walk(%g26, %c3, %g27, %g28, %c2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i1
    %acc30 = func.call @t_expect(%acc25, %ok29, %c6) : (i64, i1, i64) -> i64
    %g31 = llvm.mlir.addressof @u8_emoji : !llvm.ptr
    %g32 = llvm.mlir.addressof @u8_emoji_cp : !llvm.ptr
    %g33 = llvm.mlir.addressof @u8_emoji_st : !llvm.ptr
    %ok34 = func.call @u8t_walk(%g31, %c6, %g32, %g33, %c2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i1
    %acc35 = func.call @t_expect(%acc30, %ok34, %c7) : (i64, i1, i64) -> i64
    return %acc35 : i64
  }

  // utf8_encode of 1- to 4-byte scalar values, U+10FFFF, and U+FFFD for a
  // surrogate, a value above U+10FFFF and a negative value.
  func.func @test_utf8codec_encode() -> i64 attributes {test.pure} {
    %c4 = arith.constant 4 : i64
    %c0 = arith.constant 0 : i64
    %c65 = arith.constant 65 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c233 = arith.constant 233 : i64
    %c3 = arith.constant 3 : i64
    %c8364 = arith.constant 8364 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c128512 = arith.constant 128512 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c1114111 = arith.constant 1114111 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c55296 = arith.constant 55296 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c1114112 = arith.constant 1114112 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %cm1 = arith.constant -1 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %out = llvm.alloca %c4 x i8 : (i64) -> !llvm.ptr
    %n1 = func.call @utf8_encode(%c65, %out) : (i64, !llvm.ptr) -> i64
    %acc2 = func.call @t_expect_eq(%c0, %n1, %c1, %c1) : (i64, i64, i64, i64) -> i64
    %g3 = llvm.mlir.addressof @u8_enc0 : !llvm.ptr
    %eq4 = func.call @t_memeq(%out, %g3, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %acc5 = func.call @t_expect(%acc2, %eq4, %c2) : (i64, i1, i64) -> i64
    %n6 = func.call @utf8_encode(%c233, %out) : (i64, !llvm.ptr) -> i64
    %acc7 = func.call @t_expect_eq(%acc5, %n6, %c2, %c3) : (i64, i64, i64, i64) -> i64
    %g8 = llvm.mlir.addressof @u8_enc1 : !llvm.ptr
    %eq9 = func.call @t_memeq(%out, %g8, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %acc10 = func.call @t_expect(%acc7, %eq9, %c4) : (i64, i1, i64) -> i64
    %n11 = func.call @utf8_encode(%c8364, %out) : (i64, !llvm.ptr) -> i64
    %acc12 = func.call @t_expect_eq(%acc10, %n11, %c3, %c5) : (i64, i64, i64, i64) -> i64
    %g13 = llvm.mlir.addressof @u8_enc2 : !llvm.ptr
    %eq14 = func.call @t_memeq(%out, %g13, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %acc15 = func.call @t_expect(%acc12, %eq14, %c6) : (i64, i1, i64) -> i64
    %n16 = func.call @utf8_encode(%c128512, %out) : (i64, !llvm.ptr) -> i64
    %acc17 = func.call @t_expect_eq(%acc15, %n16, %c4, %c7) : (i64, i64, i64, i64) -> i64
    %g18 = llvm.mlir.addressof @u8_enc3 : !llvm.ptr
    %eq19 = func.call @t_memeq(%out, %g18, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %acc20 = func.call @t_expect(%acc17, %eq19, %c8) : (i64, i1, i64) -> i64
    %n21 = func.call @utf8_encode(%c1114111, %out) : (i64, !llvm.ptr) -> i64
    %acc22 = func.call @t_expect_eq(%acc20, %n21, %c4, %c9) : (i64, i64, i64, i64) -> i64
    %g23 = llvm.mlir.addressof @u8_enc4 : !llvm.ptr
    %eq24 = func.call @t_memeq(%out, %g23, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %acc25 = func.call @t_expect(%acc22, %eq24, %c10) : (i64, i1, i64) -> i64
    %n26 = func.call @utf8_encode(%c55296, %out) : (i64, !llvm.ptr) -> i64
    %acc27 = func.call @t_expect_eq(%acc25, %n26, %c3, %c11) : (i64, i64, i64, i64) -> i64
    %g28 = llvm.mlir.addressof @u8_enc5 : !llvm.ptr
    %eq29 = func.call @t_memeq(%out, %g28, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %acc30 = func.call @t_expect(%acc27, %eq29, %c12) : (i64, i1, i64) -> i64
    %n31 = func.call @utf8_encode(%c1114112, %out) : (i64, !llvm.ptr) -> i64
    %acc32 = func.call @t_expect_eq(%acc30, %n31, %c3, %c13) : (i64, i64, i64, i64) -> i64
    %g33 = llvm.mlir.addressof @u8_enc6 : !llvm.ptr
    %eq34 = func.call @t_memeq(%out, %g33, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %acc35 = func.call @t_expect(%acc32, %eq34, %c14) : (i64, i1, i64) -> i64
    %n36 = func.call @utf8_encode(%cm1, %out) : (i64, !llvm.ptr) -> i64
    %acc37 = func.call @t_expect_eq(%acc35, %n36, %c3, %c15) : (i64, i64, i64, i64) -> i64
    %g38 = llvm.mlir.addressof @u8_enc7 : !llvm.ptr
    %eq39 = func.call @t_memeq(%out, %g38, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %acc40 = func.call @t_expect(%acc37, %eq39, %c16) : (i64, i1, i64) -> i64
    return %acc40 : i64
  }

  // utf8_valid accepts well-formed text and rejects each ill-formed case.
  func.func @test_utf8codec_valid() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c13 = arith.constant 13 : i64
    %true = arith.constant true
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %g1 = llvm.mlir.addressof @u8_t38 : !llvm.ptr
    %v2 = func.call @utf8_valid(%g1, %c13) : (!llvm.ptr, i64) -> i1
    %b3 = arith.xori %v2, %true : i1
    %acc4 = func.call @t_expect(%c0, %b3, %c1) : (i64, i1, i64) -> i64
    %g5 = llvm.mlir.addressof @u8_surr : !llvm.ptr
    %v6 = func.call @utf8_valid(%g5, %c3) : (!llvm.ptr, i64) -> i1
    %b7 = arith.xori %v6, %true : i1
    %acc8 = func.call @t_expect(%acc4, %b7, %c2) : (i64, i1, i64) -> i64
    %g9 = llvm.mlir.addressof @u8_over : !llvm.ptr
    %v10 = func.call @utf8_valid(%g9, %c2) : (!llvm.ptr, i64) -> i1
    %b11 = arith.xori %v10, %true : i1
    %acc12 = func.call @t_expect(%acc8, %b11, %c3) : (i64, i1, i64) -> i64
    %g13 = llvm.mlir.addressof @u8_e0 : !llvm.ptr
    %v14 = func.call @utf8_valid(%g13, %c3) : (!llvm.ptr, i64) -> i1
    %b15 = arith.xori %v14, %true : i1
    %acc16 = func.call @t_expect(%acc12, %b15, %c4) : (i64, i1, i64) -> i64
    %g17 = llvm.mlir.addressof @u8_big : !llvm.ptr
    %v18 = func.call @utf8_valid(%g17, %c4) : (!llvm.ptr, i64) -> i1
    %b19 = arith.xori %v18, %true : i1
    %acc20 = func.call @t_expect(%acc16, %b19, %c5) : (i64, i1, i64) -> i64
    %g21 = llvm.mlir.addressof @u8_trunc : !llvm.ptr
    %v22 = func.call @utf8_valid(%g21, %c3) : (!llvm.ptr, i64) -> i1
    %b23 = arith.xori %v22, %true : i1
    %acc24 = func.call @t_expect(%acc20, %b23, %c6) : (i64, i1, i64) -> i64
    %g25 = llvm.mlir.addressof @u8_emoji : !llvm.ptr
    %v26 = func.call @utf8_valid(%g25, %c6) : (!llvm.ptr, i64) -> i1
    %acc27 = func.call @t_expect(%acc24, %v26, %c7) : (i64, i1, i64) -> i64
    return %acc27 : i64
  }

  func.func private @u8r_xs(%x: i64) -> i64 {
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %c17 = arith.constant 17 : i64
    %a = arith.shli %x, %c13 : i64
    %x1 = arith.xori %x, %a : i64
    %b = arith.shrui %x1, %c7 : i64
    %x2 = arith.xori %x1, %b : i64
    %c = arith.shli %x2, %c17 : i64
    %x3 = arith.xori %x2, %c : i64
    return %x3 : i64
  }

  // Well-formedness by walking: each utf8_next step must re-encode to the
  // bytes it consumed (an ill-formed subpart decodes to U+FFFD, whose
  // encoding differs from it).
  func.func private @u8r_ref(%buf: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %true = arith.constant true
    %cp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %enc = llvm.alloca %c8 x i8 : (i64) -> !llvm.ptr
    %r:2 = scf.while (%i = %c0, %ok = %true) : (i64, i1) -> (i64, i1) {
      %more = arith.cmpi slt, %i, %n : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %i, %ok : i64, i1
    } do {
    ^bb0(%i1: i64, %ok1: i1):
      %nx = func.call @utf8_next(%buf, %n, %i1, %cp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %c = llvm.load %cp : !llvm.ptr -> i64
      %k = func.call @utf8_encode(%c, %enc) : (i64, !llvm.ptr) -> i64
      %used = arith.subi %nx, %i1 : i64
      %same_len = arith.cmpi eq, %k, %used : i64
      %src = llvm.getelementptr %buf[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %same = scf.if %same_len -> (i1) {
        %e = func.call @t_memeq(%src, %enc, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        scf.yield %e : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.yield %nx, %same : i64, i1
    }
    return %r#1 : i1
  }

  func.func @test_utf8codec_valid_random() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c63 = arith.constant 63 : i64
    %c401 = arith.constant 401 : i64
    %c512 = arith.constant 512 : i64
    %c255 = arith.constant 255 : i64
    %rounds = arith.constant 4000 : i64
    %seed = arith.constant 2862933555777941757 : i64
    %buf = llvm.alloca %c512 x i8 : (i64) -> !llvm.ptr
    // Characters to splice in: e9 (2 bytes), 20ac (3), 1f600 (4).
    %cps = arith.constant dense<[233, 8364, 128512, 1114111]> : vector<4xi64>
    %res:3 = scf.for %r = %c0 to %rounds step %c1 iter_args(%x = %seed, %e = %c0, %bad = %c0) -> (i64, i64, i64) : i64 {
      %x1 = func.call @u8r_xs(%x) : (i64) -> i64
      %n = arith.remui %x1, %c401 : i64
      // Fill: printable ASCII, a multi-byte character at about every 64th
      // position, about every 512th byte a random byte (mostly ill-formed).
      %fin:2 = scf.while (%i = %c0, %y = %x1) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi slt, %i, %n : i64
        scf.condition(%more) %i, %y : i64, i64
      } do {
      ^bb0(%i1: i64, %y1: i64):
        %y2 = func.call @u8r_xs(%y1) : (i64) -> i64
        %low = arith.andi %y2, %c63 : i64
        %multi = arith.cmpi eq, %low, %c0 : i64
        %rest = arith.subi %n, %i1 : i64
        %roomy = arith.cmpi uge, %rest, %c8 : i64
        %put = arith.andi %multi, %roomy : i1
        %adv = scf.if %put -> (i64) {
          %s8 = arith.shrui %y2, %c8 : i64
          %ci = arith.andi %s8, %c3 : i64
          %cx = arith.index_cast %ci : i64 to index
          %cp = vector.extract %cps[%cx] : i64 from vector<4xi64>
          %p = llvm.getelementptr %buf[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %k = func.call @utf8_encode(%cp, %p) : (i64, !llvm.ptr) -> i64
          scf.yield %k : i64
        } else {
          %s16 = arith.shrui %y2, %c16 : i64
          %b7 = arith.andi %s16, %c63 : i64
          %c32 = arith.constant 32 : i64
          %ch0 = arith.addi %b7, %c32 : i64
          %s24 = arith.constant 24 : i64
          %rb = arith.shrui %y2, %s24 : i64
          %c511 = arith.constant 511 : i64
          %lucky = arith.andi %rb, %c511 : i64
          %corrupt = arith.cmpi eq, %lucky, %c0 : i64
          %c40 = arith.constant 40 : i64
          %rnd0 = arith.shrui %y2, %c40 : i64
          %rnd = arith.andi %rnd0, %c255 : i64
          %ch = arith.select %corrupt, %rnd, %ch0 : i64
          %t = arith.trunci %ch : i64 to i8
          %p = llvm.getelementptr %buf[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %t, %p : i8, !llvm.ptr
          scf.yield %c1 : i64
        }
        %i2 = arith.addi %i1, %adv : i64
        scf.yield %i2, %y2 : i64, i64
      }
      %len = arith.minui %fin#0, %n : i64
      %got = func.call @utf8_valid(%buf, %len) : (!llvm.ptr, i64) -> i1
      %want = func.call @u8r_ref(%buf, %len) : (!llvm.ptr, i64) -> i1
      %ok = arith.cmpi eq, %got, %want : i1
      %e1 = func.call @t_expect(%e, %ok, %c1) : (i64, i1, i64) -> i64
      %true = arith.constant true
      %nw = arith.xori %want, %true : i1
      %bi = arith.extui %nw : i1 to i64
      %bad1 = arith.addi %bad, %bi : i64
      scf.yield %fin#1, %e1, %bad1 : i64, i64, i64
    }
    // Both kinds occur: some ill-formed, some well-formed buffers.
    %some = arith.cmpi ugt, %res#2, %c16 : i64
    %c3000 = arith.constant 3000 : i64
    %notall = arith.cmpi ult, %res#2, %c3000 : i64
    %both = arith.andi %some, %notall : i1
    %e2 = func.call @t_expect(%res#1, %both, %c2) : (i64, i1, i64) -> i64
    return %e2 : i64
  }
}
