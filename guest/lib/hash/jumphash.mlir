// Jump consistent hash (J. Lamping, E. Veach, "A Fast, Minimal Memory,
// Consistent Hash Algorithm", arXiv:1406.2294, 2014): maps a 64-bit key to
// a bucket in [0, n) such that growing n to n + 1 moves only a 1 / (n + 1)
// fraction of the keys, all to the new bucket.  The receive-steering
// table's initial owner map (net/steer.mlir).  The jump
// j = (b + 1) * 2^31 / ((key >> 33) + 1) is computed in integers (the
// paper's double division, floored), so no FPU state is touched.
//
//   jump_hash(key, n) -> bucket in [0, n)   (n >= 1)
//
// Complexity: O(ln n) expected iterations, O(1) space.
module {
  func.func @jump_hash(%key: i64, %n: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c31 = arith.constant 31 : i64
    %c33 = arith.constant 33 : i64
    %m1 = arith.constant -1 : i64
    %c0 = arith.constant 0 : i64
    %lcg = arith.constant 2862933555777941757 : i64
    %res:3 = scf.while (%b = %m1, %j = %c0, %k = %key) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi slt, %j, %n : i64
      scf.condition(%more) %b, %j, %k : i64, i64, i64
    } do {
    ^bb0(%b: i64, %j: i64, %k: i64):
      %km = arith.muli %k, %lcg : i64
      %k1 = arith.addi %km, %c1 : i64
      %b1 = arith.addi %j, %c1 : i64
      %num = arith.shli %b1, %c31 : i64
      %hi = arith.shrui %k1, %c33 : i64
      %den = arith.addi %hi, %c1 : i64
      %j1 = arith.divui %num, %den : i64
      scf.yield %j, %j1, %k1 : i64, i64, i64
    }
    return %res#0 : i64
  }
}
