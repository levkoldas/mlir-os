// horner_eval tests: 2x^2 - 3x + 5 gives p(4) = 25 and p(0) = 5; zero
// coefficients are the zero polynomial; the Q24 line 30.5 x + 0.25 (the
// clock calibration's form) at x = 1000 is 30500.25 in Q24; x^3 at 2^40
// saturates to the i64 maximum and -x^3 to the minimum.
module {
  llvm.func @horner_eval(!llvm.ptr, i64, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global internal constant @hrn_coeffs(dense<[2, -3, 5]> : tensor<3xi64>) {alignment = 8 : i64} : !llvm.array<3 x i64>
  // 30.5 * 2^24, 0.25 * 2^24.
  llvm.mlir.global internal constant @hrn_q24(dense<[511705088, 4194304]> : tensor<2xi64>) {alignment = 8 : i64} : !llvm.array<2 x i64>
  llvm.mlir.global internal constant @hrn_cube(dense<[1, 0, 0, 0]> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  llvm.mlir.global internal constant @hrn_ncube(dense<[-1, 0, 0, 0]> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>

  func.func @test_horner_eval() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c25 = arith.constant 25 : i64
    %coef = llvm.mlir.addressof @hrn_coeffs : !llvm.ptr
    %p4 = llvm.call @horner_eval(%coef, %c3, %c4) : (!llvm.ptr, i64, i64) -> i64
    %e1 = llvm.call @t_expect_eq(%c0, %p4, %c25, %c1) : (i64, i64, i64, i64) -> i64
    %p0 = llvm.call @horner_eval(%coef, %c3, %c0) : (!llvm.ptr, i64, i64) -> i64
    %e2 = llvm.call @t_expect_eq(%e1, %p0, %c5, %c2) : (i64, i64, i64, i64) -> i64
    %none = llvm.call @horner_eval(%coef, %c0, %c4) : (!llvm.ptr, i64, i64) -> i64
    %e3 = llvm.call @t_expect_eq(%e2, %none, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %q = llvm.mlir.addressof @hrn_q24 : !llvm.ptr
    %x1000 = arith.constant 1000 : i64
    %pq = llvm.call @horner_eval(%q, %c2, %x1000) : (!llvm.ptr, i64, i64) -> i64
    // 30500.25 * 2^24.
    %want = arith.constant 511709282304 : i64
    %e4 = llvm.call @t_expect_eq(%e3, %pq, %want, %c4) : (i64, i64, i64, i64) -> i64
    %big = arith.constant 1099511627776 : i64
    %cube = llvm.mlir.addressof @hrn_cube : !llvm.ptr
    %pc = llvm.call @horner_eval(%cube, %c4, %big) : (!llvm.ptr, i64, i64) -> i64
    %max = arith.constant 9223372036854775807 : i64
    %e5 = llvm.call @t_expect_eq(%e4, %pc, %max, %c6) : (i64, i64, i64, i64) -> i64
    %ncube = llvm.mlir.addressof @hrn_ncube : !llvm.ptr
    %pn = llvm.call @horner_eval(%ncube, %c4, %big) : (!llvm.ptr, i64, i64) -> i64
    %min = arith.constant -9223372036854775808 : i64
    %e6 = llvm.call @t_expect_eq(%e5, %pn, %min, %c7) : (i64, i64, i64, i64) -> i64
    return %e6 : i64
  }
}
