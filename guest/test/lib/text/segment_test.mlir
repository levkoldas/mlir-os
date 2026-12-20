// Word segments and wb_is_word on mixed text; a combining sequence as one
// grapheme cluster.  (Full conformance: segment_conf_test.mlir.)
module {
  llvm.mlir.global internal constant @sg_text("Hello, \E4\B8\96\E7\95\8C 42!") {alignment = 1 : i64}
  llvm.mlir.global internal constant @sg_acute("e\CC\81x") {alignment = 1 : i64}
  func.func private @gc_next(!llvm.ptr, i64, i64) -> i64
  func.func private @gc_prev(!llvm.ptr, i64, i64) -> i64
  func.func private @wb_next(!llvm.ptr, i64, i64) -> i64
  func.func private @wb_prev(!llvm.ptr, i64, i64) -> i64
  func.func private @wb_is_word(!llvm.ptr, i64, i64, i64) -> i1
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  // wb_next splits "Hello, <U+4E16><U+754C> 42!" into Hello | , | space |
  // <U+4E16> | <U+754C> | space | 42 | ! (ideographs break by WB999), and
  // wb_is_word holds for the letter, ideograph and number segments only;
  // gc_next steps over e + U+0301 as one cluster.
  func.func @test_segment_word_is_word() -> i64 attributes {test.pure} {
    %c17 = arith.constant 17 : i64
    %c0 = arith.constant 0 : i64
    %c5 = arith.constant 5 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c4 = arith.constant 4 : i64
    %true = arith.constant true
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %c20 = arith.constant 20 : i64
    %c21 = arith.constant 21 : i64
    %c22 = arith.constant 22 : i64
    %c23 = arith.constant 23 : i64
    %c24 = arith.constant 24 : i64
    %c25 = arith.constant 25 : i64
    %c26 = arith.constant 26 : i64
    %g1 = llvm.mlir.addressof @sg_text : !llvm.ptr
    %nx2 = func.call @wb_next(%g1, %c17, %c0) : (!llvm.ptr, i64, i64) -> i64
    %acc3 = func.call @t_expect_eq(%c0, %nx2, %c5, %c1) : (i64, i64, i64, i64) -> i64
    %pv4 = func.call @wb_prev(%g1, %c17, %c5) : (!llvm.ptr, i64, i64) -> i64
    %acc5 = func.call @t_expect_eq(%acc3, %pv4, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %w6 = func.call @wb_is_word(%g1, %c17, %c0, %c5) : (!llvm.ptr, i64, i64, i64) -> i1
    %acc7 = func.call @t_expect(%acc5, %w6, %c3) : (i64, i1, i64) -> i64
    %nx8 = func.call @wb_next(%g1, %c17, %c5) : (!llvm.ptr, i64, i64) -> i64
    %acc9 = func.call @t_expect_eq(%acc7, %nx8, %c6, %c4) : (i64, i64, i64, i64) -> i64
    %pv10 = func.call @wb_prev(%g1, %c17, %c6) : (!llvm.ptr, i64, i64) -> i64
    %acc11 = func.call @t_expect_eq(%acc9, %pv10, %c5, %c5) : (i64, i64, i64, i64) -> i64
    %w12 = func.call @wb_is_word(%g1, %c17, %c5, %c6) : (!llvm.ptr, i64, i64, i64) -> i1
    %b13 = arith.xori %w12, %true : i1
    %acc14 = func.call @t_expect(%acc11, %b13, %c6) : (i64, i1, i64) -> i64
    %nx15 = func.call @wb_next(%g1, %c17, %c6) : (!llvm.ptr, i64, i64) -> i64
    %acc16 = func.call @t_expect_eq(%acc14, %nx15, %c7, %c7) : (i64, i64, i64, i64) -> i64
    %pv17 = func.call @wb_prev(%g1, %c17, %c7) : (!llvm.ptr, i64, i64) -> i64
    %acc18 = func.call @t_expect_eq(%acc16, %pv17, %c6, %c8) : (i64, i64, i64, i64) -> i64
    %w19 = func.call @wb_is_word(%g1, %c17, %c6, %c7) : (!llvm.ptr, i64, i64, i64) -> i1
    %b20 = arith.xori %w19, %true : i1
    %acc21 = func.call @t_expect(%acc18, %b20, %c9) : (i64, i1, i64) -> i64
    %nx22 = func.call @wb_next(%g1, %c17, %c7) : (!llvm.ptr, i64, i64) -> i64
    %acc23 = func.call @t_expect_eq(%acc21, %nx22, %c10, %c10) : (i64, i64, i64, i64) -> i64
    %pv24 = func.call @wb_prev(%g1, %c17, %c10) : (!llvm.ptr, i64, i64) -> i64
    %acc25 = func.call @t_expect_eq(%acc23, %pv24, %c7, %c11) : (i64, i64, i64, i64) -> i64
    %w26 = func.call @wb_is_word(%g1, %c17, %c7, %c10) : (!llvm.ptr, i64, i64, i64) -> i1
    %acc27 = func.call @t_expect(%acc25, %w26, %c12) : (i64, i1, i64) -> i64
    %nx28 = func.call @wb_next(%g1, %c17, %c10) : (!llvm.ptr, i64, i64) -> i64
    %acc29 = func.call @t_expect_eq(%acc27, %nx28, %c13, %c13) : (i64, i64, i64, i64) -> i64
    %pv30 = func.call @wb_prev(%g1, %c17, %c13) : (!llvm.ptr, i64, i64) -> i64
    %acc31 = func.call @t_expect_eq(%acc29, %pv30, %c10, %c14) : (i64, i64, i64, i64) -> i64
    %w32 = func.call @wb_is_word(%g1, %c17, %c10, %c13) : (!llvm.ptr, i64, i64, i64) -> i1
    %acc33 = func.call @t_expect(%acc31, %w32, %c15) : (i64, i1, i64) -> i64
    %nx34 = func.call @wb_next(%g1, %c17, %c13) : (!llvm.ptr, i64, i64) -> i64
    %acc35 = func.call @t_expect_eq(%acc33, %nx34, %c14, %c16) : (i64, i64, i64, i64) -> i64
    %pv36 = func.call @wb_prev(%g1, %c17, %c14) : (!llvm.ptr, i64, i64) -> i64
    %acc37 = func.call @t_expect_eq(%acc35, %pv36, %c13, %c17) : (i64, i64, i64, i64) -> i64
    %w38 = func.call @wb_is_word(%g1, %c17, %c13, %c14) : (!llvm.ptr, i64, i64, i64) -> i1
    %b39 = arith.xori %w38, %true : i1
    %acc40 = func.call @t_expect(%acc37, %b39, %c18) : (i64, i1, i64) -> i64
    %nx41 = func.call @wb_next(%g1, %c17, %c14) : (!llvm.ptr, i64, i64) -> i64
    %acc42 = func.call @t_expect_eq(%acc40, %nx41, %c16, %c19) : (i64, i64, i64, i64) -> i64
    %pv43 = func.call @wb_prev(%g1, %c17, %c16) : (!llvm.ptr, i64, i64) -> i64
    %acc44 = func.call @t_expect_eq(%acc42, %pv43, %c14, %c20) : (i64, i64, i64, i64) -> i64
    %w45 = func.call @wb_is_word(%g1, %c17, %c14, %c16) : (!llvm.ptr, i64, i64, i64) -> i1
    %acc46 = func.call @t_expect(%acc44, %w45, %c21) : (i64, i1, i64) -> i64
    %nx47 = func.call @wb_next(%g1, %c17, %c16) : (!llvm.ptr, i64, i64) -> i64
    %acc48 = func.call @t_expect_eq(%acc46, %nx47, %c17, %c22) : (i64, i64, i64, i64) -> i64
    %pv49 = func.call @wb_prev(%g1, %c17, %c17) : (!llvm.ptr, i64, i64) -> i64
    %acc50 = func.call @t_expect_eq(%acc48, %pv49, %c16, %c23) : (i64, i64, i64, i64) -> i64
    %w51 = func.call @wb_is_word(%g1, %c17, %c16, %c17) : (!llvm.ptr, i64, i64, i64) -> i1
    %b52 = arith.xori %w51, %true : i1
    %acc53 = func.call @t_expect(%acc50, %b52, %c24) : (i64, i1, i64) -> i64
    %g54 = llvm.mlir.addressof @sg_acute : !llvm.ptr
    %c55 = func.call @gc_next(%g54, %c4, %c0) : (!llvm.ptr, i64, i64) -> i64
    %acc56 = func.call @t_expect_eq(%acc53, %c55, %c3, %c25) : (i64, i64, i64, i64) -> i64
    %c57 = func.call @gc_prev(%g54, %c4, %c3) : (!llvm.ptr, i64, i64) -> i64
    %acc58 = func.call @t_expect_eq(%acc56, %c57, %c0, %c26) : (i64, i64, i64, i64) -> i64
    return %acc58 : i64
  }
}
