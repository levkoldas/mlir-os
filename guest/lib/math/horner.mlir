// Polynomial evaluation by Horner's rule (Knuth, TAOCP vol. 2, 4.6.4):
// p(x) = (...((c[0] x + c[1]) x + c[2]) ...) x + c[n-1], highest degree
// first, with n - 1 multiplications and n - 1 additions, O(n).  Integer
// coefficients may be fixed point (Qk coefficients at an integer x give a
// Qk value); core/clock.mlir evaluates its Q24 TSC calibration line with
// it.
//
// Each partial sum q*x + c is formed exactly in i128 (|q|, |x|, |c| <=
// 2^63, so the product fits) and clamped to the i64 range before the next
// step: the result is exact whenever every partial sum fits i64; otherwise
// an out-of-range partial sum is replaced by the nearer i64 bound and the
// evaluation continues from it.  n = 0 is the zero polynomial.
//
//   horner_eval(coef: ptr to n x i64, n, x) -> p(x)
module {
  func.func @horner_eval(%coef: !llvm.ptr, %n: i64, %x: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = arith.constant 9223372036854775807 : i128
    %min = arith.constant -9223372036854775808 : i128
    %x128 = arith.extsi %x : i64 to i128
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%q = %c0) -> (i64) : i64 {
      %cp = llvm.getelementptr %coef[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %c = llvm.load %cp : !llvm.ptr -> i64
      %q128 = arith.extsi %q : i64 to i128
      %c128 = arith.extsi %c : i64 to i128
      %qx = arith.muli %q128, %x128 : i128
      %s = arith.addi %qx, %c128 : i128
      %hi = arith.minsi %s, %max : i128
      %cl = arith.maxsi %hi, %min : i128
      %q1 = arith.trunci %cl : i128 to i64
      scf.yield %q1 : i64
    }
    return %r : i64
  }
}
