// Euclid's greatest common divisor of two u64 (D. E. Knuth, TAOCP vol. 2,
// sec. 4.5.2, Algorithm A); media/audio.mlir reduces resampling ratios
// with it.
//
// API:
//   gcd(a, b) -> i64          gcd of a and b (gcd(0, 0) = 0)
//
// Complexity: O(log min(a, b)) divisions, O(1) space.
module {
  func.func @gcd(%a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %r:2 = scf.while (%x = %a, %y = %b) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ne, %y, %c0 : i64
      scf.condition(%more) %x, %y : i64, i64
    } do {
    ^bb0(%xa: i64, %ya: i64):
      %m = arith.remui %xa, %ya : i64
      scf.yield %ya, %m : i64, i64
    }
    return %r#0 : i64
  }
}
