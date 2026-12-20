// isqrt tests:
// test_isqrt_fixed: 0..4, 15, 16, 10^6, (2^32 - 1)^2 and its neighbours,
// and 2^64 - 1 (used to wrap and divide by zero; answer 2^32 - 1).
// test_isqrt_random: xorshift values of every bit length 1..64 satisfy
// r^2 <= n < (r + 1)^2, checked with i128 products.
module {
  llvm.func @isqrt(i64) -> i64

  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  // code if isqrt(n) != want, else acc (first failure wins).
  func.func private @isqrt_case(%acc: i64, %code: i64, %n: i64, %want: i64) -> i64 {
    %r = llvm.call @isqrt(%n) : (i64) -> i64
    %out = func.call @t_expect_eq(%acc, %r, %want, %code) : (i64, i64, i64, i64) -> i64
    return %out : i64
  }

  func.func @test_isqrt_fixed() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c1000 = arith.constant 1000 : i64
    %c1000000 = arith.constant 1000000 : i64
    %r32 = arith.constant 4294967295 : i64
    %r32m1 = arith.constant 4294967294 : i64
    %sq = arith.constant -8589934591 : i64
    %sqm1 = arith.constant -8589934592 : i64
    %sqp1 = arith.constant -8589934590 : i64
    %max = arith.constant -1 : i64
    %a1 = func.call @isqrt_case(%c0, %c1, %c0, %c0) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @isqrt_case(%a1, %c2, %c1, %c1) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @isqrt_case(%a2, %c3, %c2, %c1) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @isqrt_case(%a3, %c4, %c3, %c1) : (i64, i64, i64, i64) -> i64
    %a5 = func.call @isqrt_case(%a4, %c5, %c4, %c2) : (i64, i64, i64, i64) -> i64
    %a6 = func.call @isqrt_case(%a5, %c6, %c15, %c3) : (i64, i64, i64, i64) -> i64
    %a7 = func.call @isqrt_case(%a6, %c7, %c16, %c4) : (i64, i64, i64, i64) -> i64
    %a8 = func.call @isqrt_case(%a7, %c8, %c1000000, %c1000) : (i64, i64, i64, i64) -> i64
    %a9 = func.call @isqrt_case(%a8, %c9, %sqm1, %r32m1) : (i64, i64, i64, i64) -> i64
    %a10 = func.call @isqrt_case(%a9, %c10, %sq, %r32) : (i64, i64, i64, i64) -> i64
    %a11 = func.call @isqrt_case(%a10, %c11, %sqp1, %r32) : (i64, i64, i64, i64) -> i64
    %a12 = func.call @isqrt_case(%a11, %c12, %max, %r32) : (i64, i64, i64, i64) -> i64
    return %a12 : i64
  }

  func.func @test_isqrt_random() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %c17 = arith.constant 17 : i64
    %c64 = arith.constant 64 : i64
    %c4096 = arith.constant 4096 : i64
    %seed = arith.constant 88172645463325252 : i64
    %res:2 = scf.for %i = %c0 to %c4096 step %c1 iter_args(%s = %seed, %acc = %c0) -> (i64, i64) : i64 {
      %a = arith.shli %s, %c13 : i64
      %s1 = arith.xori %s, %a : i64
      %b = arith.shrui %s1, %c7 : i64
      %s2 = arith.xori %s1, %b : i64
      %c = arith.shli %s2, %c17 : i64
      %x = arith.xori %s2, %c : i64
      // Keep the low 1..64 bits so every bit length is covered.
      %len0 = arith.remui %i, %c64 : i64
      %drop = arith.subi %c64, %len0 : i64
      %dropc = arith.subi %drop, %c1 : i64
      %n = arith.shrui %x, %dropc : i64
      %r = llvm.call @isqrt(%n) : (i64) -> i64
      %n128 = arith.extui %n : i64 to i128
      %r128 = arith.extui %r : i64 to i128
      %one128 = arith.constant 1 : i128
      %rp = arith.addi %r128, %one128 : i128
      %lo = arith.muli %r128, %r128 : i128
      %hi = arith.muli %rp, %rp : i128
      %okl = arith.cmpi ule, %lo, %n128 : i128
      %okh = arith.cmpi ult, %n128, %hi : i128
      %ok = arith.andi %okl, %okh : i1
      %first = arith.cmpi eq, %acc, %c0 : i64
      %true = arith.constant true
      %nok = arith.xori %ok, %true : i1
      %bad = arith.andi %nok, %first : i1
      %code = arith.addi %i, %c1 : i64
      %acc1 = arith.select %bad, %code, %acc : i64
      scf.yield %x, %acc1 : i64, i64
    }
    return %res#1 : i64
  }
}
