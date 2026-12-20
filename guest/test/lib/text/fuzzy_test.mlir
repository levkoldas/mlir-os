// fuzzy_score (lib/text/fuzzy.mlir).  The expected scores
// and match positions are fzf's own (junegunn/fzf v0.76.0 src/algo,
// FuzzyMatchV2, or FuzzyMatchV1 where the window or matrix exceeds the
// optimal path's limits, its negative scores clamped at 0), run on the
// same inputs with the pattern's smart case; the first 22 are the cases of
// fzf's algo_test.go TestFuzzyMatch, positions converted to byte offsets.
// Rows of @fzt_cases: text offset, length, pattern offset, length, score
// (-1 no match), positions checked, 6 positions.
module {
  func.func private @fuzzy_score(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  llvm.mlir.global internal constant @fzt_blob(dense<[102, 111, 111, 66, 97, 114, 98, 97, 122, 49, 111, 98, 122, 102, 111, 111, 32, 98, 97, 114, 32, 98, 97, 122, 102, 98, 98, 47, 65, 117, 116, 111, 109, 97, 116, 111, 114, 68, 111, 99, 117, 109, 101, 110, 116, 46, 105, 99, 110, 115, 114, 100, 111, 99, 47, 109, 97, 110, 49, 47, 122, 115, 104, 99, 111, 109, 112, 99, 116, 108, 46, 49, 122, 115, 104, 99, 47, 46, 111, 104, 45, 109, 121, 45, 122, 115, 104, 47, 99, 97, 99, 104, 101, 122, 115, 104, 99, 46, 118, 105, 109, 114, 99, 46, 118, 105, 109, 114, 99, 47, 46, 118, 105, 109, 114, 99, 46, 118, 105, 109, 114, 99, 97, 46, 118, 105, 109, 114, 99, 46, 118, 105, 109, 114, 99, 97, 98, 48, 49, 50, 51, 32, 52, 53, 54, 49, 50, 51, 53, 54, 97, 98, 99, 49, 50, 51, 32, 52, 53, 54, 49, 50, 51, 53, 54, 102, 111, 111, 47, 98, 97, 114, 47, 98, 97, 122, 102, 98, 98, 102, 111, 111, 66, 97, 114, 66, 97, 122, 102, 98, 98, 102, 111, 111, 32, 98, 97, 114, 98, 97, 122, 102, 98, 98, 102, 111, 111, 66, 97, 114, 32, 66, 97, 122, 102, 111, 111, 98, 120, 70, 111, 111, 45, 66, 97, 114, 32, 66, 97, 122, 102, 111, 111, 45, 98, 102, 111, 111, 66, 97, 114, 98, 97, 122, 111, 66, 122, 70, 111, 111, 47, 66, 97, 114, 47, 66, 97, 122, 70, 66, 66, 70, 111, 111, 66, 97, 114, 66, 97, 122, 70, 66, 66, 70, 111, 111, 66, 97, 114, 32, 66, 97, 122, 70, 111, 111, 66, 102, 111, 111, 45, 98, 97, 114, 111, 45, 98, 97, 102, 111, 111, 66, 97, 114, 98, 97, 122, 111, 66, 90, 102, 111, 111, 66, 97, 114, 98, 97, 122, 102, 111, 111, 66, 97, 114, 98, 97, 122, 122, -61, -124, 114, 103, 101, 114, 32, -61, -68, 98, 101, 114, 32, -61, -106, 108, -61, -68, -61, -74, -61, -124, 114, 103, 101, 114, 32, -61, -68, 98, 101, 114, 32, -61, -106, 108, -61, -100, 98, -61, -124, 82, 71, 69, 82, -61, -92, 114, -61, -124, 114, 103, 101, 114, 32, -61, -68, 98, 101, 114, 32, -61, -106, 108, 98, 101, 114, -30, -124, -86, 101, 108, 118, 105, 110, 107, 101, 108, -26, -105, -91, -26, -100, -84, -24, -86, -98, -29, -127, -82, -29, -125, -122, -29, -126, -83, -29, -126, -71, -29, -125, -120, -26, -100, -84, -29, -125, -122, 97, 97, 98, 97, 97, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 98, 97, 98, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 120, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 122, 122, 122, 32, 97, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 98, 32, 97, 98, 97, 98]> : tensor<1254xi8>) : !llvm.array<1254 x i8>
  llvm.mlir.global internal constant @fzt_cases(dense<[0, 10, 10, 3, 49, 3, 2, 3, 8, -1, -1, -1, 13, 11, 24, 3, 78, 3, 0, 4, 8, -1, -1, -1, 27, 23, 50, 4, 79, 4, 9, 10, 11, 12, -1, -1, 54, 18, 72, 4, 109, 4, 6, 7, 8, 9, -1, -1, 76, 17, 93, 4, 102, 4, 8, 9, 10, 12, -1, -1, 97, 6, 103, 6, 166, 6, 0, 1, 2, 3, 4, 5, 109, 7, 116, 6, 159, 6, 1, 2, 3, 4, 5, 6, 122, 7, 129, 6, 152, 6, 1, 2, 3, 4, 5, 6, 135, 10, 145, 5, 88, 5, 3, 4, 5, 8, 9, -1, 150, 10, 160, 5, 108, 5, 3, 4, 5, 8, 9, -1, 165, 11, 176, 3, 76, 3, 0, 4, 8, -1, -1, -1, 179, 9, 188, 3, 74, 3, 0, 3, 6, -1, -1, -1, 191, 10, 201, 3, 69, 3, 0, 4, 7, -1, -1, -1, 204, 10, 214, 4, 114, 4, 0, 1, 2, 3, -1, -1, 218, 12, 230, 5, 124, 5, 1, 2, 3, 4, 5, -1, 235, 9, 244, 3, 49, 3, 2, 3, 8, -1, -1, -1, 247, 11, 258, 3, 76, 3, 0, 4, 8, -1, -1, -1, 261, 9, 270, 3, 74, 3, 0, 3, 6, -1, -1, -1, 273, 10, 283, 4, 114, 4, 0, 1, 2, 3, -1, -1, 287, 7, 294, 4, 88, 4, 2, 3, 4, 5, -1, -1, 298, 9, 307, 3, -1, 0, -1, -1, -1, -1, -1, -1, 310, 9, 319, 10, -1, 0, -1, -1, -1, -1, -1, -1, 329, 16, 345, 4, 56, 2, 7, 13, -1, -1, -1, -1, 349, 16, 365, 3, -1, 0, -1, -1, -1, -1, -1, -1, 368, 6, 374, 3, 62, 2, 0, 2, -1, -1, -1, -1, 377, 16, 393, 3, 56, 3, 9, 10, 11, -1, -1, -1, 396, 8, 404, 3, 88, 3, 0, 3, 4, -1, -1, -1, 407, 24, 431, 6, 28, 2, 3, 12, -1, -1, -1, -1, 437, 1, 438, 1, 36, 1, 0, -1, -1, -1, -1, -1, 439, 1, 440, 1, -1, 0, -1, -1, -1, -1, -1, -1, 441, 302, 743, 2, 0, 2, 0, 301, -1, -1, -1, -1, 745, 182, 927, 16, 426, 6, 0, 1, 2, 3, 4, 5, 943, 309, 1252, 2, 0, 2, 4, 305, -1, -1, -1, -1]> : tensor<396xi64>) : !llvm.array<396 x i64>
  llvm.mlir.global internal constant @fzt_rdoc_text("/AutomatorDocument.icns") {alignment = 1 : i64}
  llvm.mlir.global internal constant @fzt_rdoc("rdoc") {alignment = 1 : i64}

  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }

  // Every row of @fzt_cases: the score, then the positions.  Returns 0, or
  // 16 * row + 1 (score) / 16 * row + 2 + i (position i).
  func.func @test_fuzzy_fzf_cases() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %cm7 = arith.constant -7 : i64
    %n = arith.constant 33 : i64
    %blob = llvm.mlir.addressof @fzt_blob : !llvm.ptr
    %tab = llvm.mlir.addressof @fzt_cases : !llvm.ptr
    %pos = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %b = arith.muli %i, %c12 : i64
      %row = llvm.getelementptr %tab[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %toff = func.call @ld(%row, %c0) : (!llvm.ptr, i64) -> i64
      %tlen = func.call @ld(%row, %c1) : (!llvm.ptr, i64) -> i64
      %poff = func.call @ld(%row, %c2) : (!llvm.ptr, i64) -> i64
      %plen = func.call @ld(%row, %c3) : (!llvm.ptr, i64) -> i64
      %want = func.call @ld(%row, %c4) : (!llvm.ptr, i64) -> i64
      %np = func.call @ld(%row, %c5) : (!llvm.ptr, i64) -> i64
      %t = llvm.getelementptr %blob[%toff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %p = llvm.getelementptr %blob[%poff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.for %j = %c0 to %c6 step %c1 : i64 {
        %q = llvm.getelementptr %pos[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %cm7, %q : i64, !llvm.ptr
      }
      %got = func.call @fuzzy_score(%p, %plen, %t, %tlen, %pos, %c6) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %code = arith.muli %i, %c16 : i64
      %code1 = arith.addi %code, %c1 : i64
      %a1 = func.call @t_expect_eq(%acc, %got, %want, %code1) : (i64, i64, i64, i64) -> i64
      %pr = llvm.getelementptr %row[6] : (!llvm.ptr) -> !llvm.ptr, i64
      %a2 = scf.for %j = %c0 to %np step %c1 iter_args(%a = %a1) -> (i64) : i64 {
        %g = func.call @ld(%pos, %j) : (!llvm.ptr, i64) -> i64
        %w = func.call @ld(%pr, %j) : (!llvm.ptr, i64) -> i64
        %c0j = arith.addi %code, %c2 : i64
        %cj = arith.addi %c0j, %j : i64
        %a3 = func.call @t_expect_eq(%a, %g, %w, %cj) : (i64, i64, i64, i64) -> i64
        scf.yield %a3 : i64
      }
      scf.yield %a2 : i64
    }
    return %r : i64
  }

  // Empty pattern, null pos, a short cap, the longest pattern (64 code
  // points, matched greedily: 64 x 64 cells exceed the matrix), one code
  // point more and negative lengths (-EINVAL).
  func.func @test_fuzzy_edges() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c23 = arith.constant 23 : i64
    %c64 = arith.constant 64 : i64
    %c65 = arith.constant 65 : i64
    %c79 = arith.constant 79 : i64
    %c1674 = arith.constant 1674 : i64
    %cm7 = arith.constant -7 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %txt = llvm.mlir.addressof @fzt_rdoc_text : !llvm.ptr
    %pat = llvm.mlir.addressof @fzt_rdoc : !llvm.ptr
    %pos = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    scf.for %j = %c0 to %c4 step %c1 : i64 {
      %q = llvm.getelementptr %pos[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %cm7, %q : i64, !llvm.ptr
    }
    %e0 = func.call @fuzzy_score(%pat, %c0, %txt, %c23, %pos, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %e0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %p0 = func.call @ld(%pos, %c0) : (!llvm.ptr, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %p0, %cm7, %c2) : (i64, i64, i64, i64) -> i64
    %s1 = func.call @fuzzy_score(%pat, %c4, %txt, %c23, %null, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %c3 = arith.constant 3 : i64
    %a3 = func.call @t_expect_eq(%a2, %s1, %c79, %c3) : (i64, i64, i64, i64) -> i64
    %s2 = func.call @fuzzy_score(%pat, %c4, %txt, %c23, %pos, %c2) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %s2, %c79, %c4) : (i64, i64, i64, i64) -> i64
    %q0 = func.call @ld(%pos, %c0) : (!llvm.ptr, i64) -> i64
    %q1 = func.call @ld(%pos, %c1) : (!llvm.ptr, i64) -> i64
    %q2 = func.call @ld(%pos, %c2) : (!llvm.ptr, i64) -> i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %a5 = func.call @t_expect_eq(%a4, %q0, %c9, %c5) : (i64, i64, i64, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %q1, %c10, %c6) : (i64, i64, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %q2, %cm7, %c7) : (i64, i64, i64, i64) -> i64
    %buf = llvm.alloca %c65 x i8 : (i64) -> !llvm.ptr
    %ch = arith.constant 97 : i8
    scf.for %j = %c0 to %c65 step %c1 : i64 {
      %q = llvm.getelementptr %buf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %ch, %q : i8, !llvm.ptr
    }
    %s3 = func.call @fuzzy_score(%buf, %c64, %buf, %c64, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %c8 = arith.constant 8 : i64
    %a8 = func.call @t_expect_eq(%a7, %s3, %c1674, %c8) : (i64, i64, i64, i64) -> i64
    %s4 = func.call @fuzzy_score(%buf, %c65, %buf, %c65, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %s4, %einval, %c9) : (i64, i64, i64, i64) -> i64
    // Negative lengths.
    %cm1 = arith.constant -1 : i64
    %s5 = func.call @fuzzy_score(%pat, %cm1, %txt, %c23, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a10 = func.call @t_expect_eq(%a9, %s5, %einval, %c10) : (i64, i64, i64, i64) -> i64
    %s6 = func.call @fuzzy_score(%pat, %c4, %txt, %cm1, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %c11 = arith.constant 11 : i64
    %a11 = func.call @t_expect_eq(%a10, %s6, %einval, %c11) : (i64, i64, i64, i64) -> i64
    return %a11 : i64
  }
}
