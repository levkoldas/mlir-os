// Integer square root floor(sqrt(n)) for unsigned 64-bit n by Newton's
// (Heron's) iteration x' = (x + n / x) / 2.
//
// The start value is x0 = 2^ceil(b / 2) with b = 64 - ctlz(n) the bit
// length of n, so x0 >= sqrt(n) (n < 2^b) and x0 <= 2^32.  From any start
// above the root the iterates decrease strictly until they reach
// floor(sqrt(n)), and the first non-decreasing step marks it (H. S. Warren,
// Hacker's Delight, 2nd ed., sec. 11-1).  Every iterate x satisfies
// x >= floor(sqrt(n)) and x <= 2^32, so x + n / x <= 2^33: no overflow and
// no division by zero for any n, including 2^64 - 1.
//
// API:
//   isqrt(n) -> i64   floor(sqrt(n)) for unsigned n; n <= 1 returns n
//
// Complexity: x0 is within a factor 2 of the root, so convergence is
// quadratic from the first step: about 6 divisions for 64-bit n.  O(1)
// space.
module {
  func.func @isqrt(%n: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %small = arith.cmpi ule, %n, %c1 : i64
    %r = scf.if %small -> (i64) {
      scf.yield %n : i64
    } else {
      %lz = math.ctlz %n : i64
      %bits = arith.subi %c64, %lz : i64
      %b1 = arith.addi %bits, %c1 : i64
      %half = arith.shrui %b1, %c1 : i64
      %x0 = arith.shli %c1, %half : i64
      %q0 = arith.divui %n, %x0 : i64
      %s0 = arith.addi %x0, %q0 : i64
      %y0 = arith.shrui %s0, %c1 : i64
      %res:2 = scf.while (%x = %x0, %y = %y0) : (i64, i64) -> (i64, i64) {
        %down = arith.cmpi ult, %y, %x : i64
        scf.condition(%down) %x, %y : i64, i64
      } do {
      ^bb0(%xa: i64, %ya: i64):
        %q = arith.divui %n, %ya : i64
        %s = arith.addi %ya, %q : i64
        %yn = arith.shrui %s, %c1 : i64
        scf.yield %ya, %yn : i64, i64
      }
      scf.yield %res#0 : i64
    }
    return %r : i64
  }
}
