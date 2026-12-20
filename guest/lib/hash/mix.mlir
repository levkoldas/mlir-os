// Shared non-cryptographic hash mixers used by every container and table.
//
//   mix64(x)        splitmix64 output finaliser (Steele, Lea, Flood,
//                   "Fast Splittable Pseudorandom Number Generators",
//                   OOPSLA 2014; constants from Vigna's splitmix64.c):
//                   z ^= z >> 30; z *= 0xBF58476D1CE4E5B9;
//                   z ^= z >> 27; z *= 0x94D049BB133111EB; z ^= z >> 31.
//                   A bijection on u64 with full avalanche; O(1).
//   fnv1a64(p, n)   FNV-1a 64-bit (Fowler/Noll/Vo, IETF draft
//                   draft-eastlake-fnv): offset basis 0xCBF29CE484222325,
//                   prime 0x100000001B3; O(n) time, O(1) space.
module {
  func.func @mix64(%x: i64) -> i64 {
    %c27 = arith.constant 27 : i64
    %c30 = arith.constant 30 : i64
    %c31 = arith.constant 31 : i64
    %m1 = arith.constant -4658895280553007687 : i64
    %m2 = arith.constant -7723592293110705685 : i64
    %s1 = arith.shrui %x, %c30 : i64
    %a1 = arith.xori %x, %s1 : i64
    %b1 = arith.muli %a1, %m1 : i64
    %s2 = arith.shrui %b1, %c27 : i64
    %a2 = arith.xori %b1, %s2 : i64
    %b2 = arith.muli %a2, %m2 : i64
    %s3 = arith.shrui %b2, %c31 : i64
    %r = arith.xori %b2, %s3 : i64
    return %r : i64
  }

  func.func @fnv1a64(%p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %basis = arith.constant -3750763034362895579 : i64
    %prime = arith.constant 1099511628211 : i64
    %h = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %basis) -> (i64) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %q : !llvm.ptr -> i8
      %w = arith.extui %b : i8 to i64
      %x = arith.xori %acc, %w : i64
      %m = arith.muli %x, %prime : i64
      scf.yield %m : i64
    }
    return %h : i64
  }
}
