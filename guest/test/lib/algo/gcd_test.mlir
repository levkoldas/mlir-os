// gcd tests; expected values computed on the host with Python's math.gcd.
// test_gcd_gcd: Euclid on small, zero and full-width operands.
module {
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @gcd(i64, i64) -> i64

  func.func @test_gcd_gcd() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c21 = arith.constant 21 : i64
    %c462 = arith.constant 462 : i64
    %c1071 = arith.constant 1071 : i64
    %max = arith.constant -1 : i64
    %r32 = arith.constant 4294967295 : i64
    %top = arith.constant -9223372036854775808 : i64
    %hi = arith.constant -4294967296 : i64
    %p32 = arith.constant 4294967296 : i64
    %g1 = llvm.call @gcd(%c1071, %c462) : (i64, i64) -> i64
    %g2 = llvm.call @gcd(%c0, %c0) : (i64, i64) -> i64
    %g3 = llvm.call @gcd(%c0, %c5) : (i64, i64) -> i64
    %g4 = llvm.call @gcd(%max, %r32) : (i64, i64) -> i64
    %g5 = llvm.call @gcd(%top, %hi) : (i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %g1, %c21, %c1) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %g2, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %g3, %c5, %c3) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %g4, %r32, %c4) : (i64, i64, i64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %g5, %p32, %c5) : (i64, i64, i64, i64) -> i64
    return %a5 : i64
  }
}
