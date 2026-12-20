// MurmurHash3 x86_32 (A. Appleby, SMHasher MurmurHash3.cpp
// MurmurHash3_x86_32): 32-bit non-cryptographic hash.
//
//   murmur3_32(p, len, seed) -> i32   digest of p[0, len), little-endian
//                                     4-byte blocks, unaligned input allowed
//
// Each block k is mixed into the state as h = rotl(h ^ rotl(k * c1, 15) *
// c2, 13) * 5 + 0xE6546B64; the 1-3 tail bytes are mixed without the
// rotate-multiply-add, then h ^= len and the fmix32 avalanche.
// Time O(len), space O(1).
//
// Sequential by definition: block i's step reads the state block i - 1
// left, and the step (a xor, a rotation and a multiply-add modulo 2^32)
// is not affine over any one ring, so the composition of the steps of a
// span of blocks has no representation smaller than the function itself:
// there is no combine of two spans' results, unlike a CRC (linear over
// GF(2)) or Adler/Fletcher sums.  A split computation would be a different
// hash (as XXH3's and BLAKE3's tree modes are different functions), and
// the `hash murmur3` digest must match the reference.  Serial throughput
// (test_hash_seq_bench, guest/test/lib/hash/murmur3_test.mlir; 1 MiB, best
// of 3, 4 vCPUs pinned to E-cores 12-15 SCHED_RR, host under load and
// swapping, 2026-12-18, 3 boots): 43*, 902, 975 MB/s (* a host stall);
// one 4-byte block per 1.5 ns, a latency-bound chain of a multiply, a
// rotate and a multiply-add.
module {
  func.func private @mm_rotl(%x: i32, %r: i32) -> i32 {
    %c32 = arith.constant 32 : i32
    %hi = arith.shli %x, %r : i32
    %rr = arith.subi %c32, %r : i32
    %lo = arith.shrui %x, %rr : i32
    %v = arith.ori %hi, %lo : i32
    return %v : i32
  }

  // k * c1, rotl 15, * c2: the block scramble.
  func.func private @mm_scramble(%k: i32) -> i32 {
    %c1 = arith.constant -862048943 : i32 // 0xCC9E2D51
    %c2 = arith.constant 461845907 : i32 // 0x1B873593
    %c15 = arith.constant 15 : i32
    %a = arith.muli %k, %c1 : i32
    %b = func.call @mm_rotl(%a, %c15) : (i32, i32) -> i32
    %c = arith.muli %b, %c2 : i32
    return %c : i32
  }

  func.func @murmur3_32(%p: !llvm.ptr, %len: i64, %seed: i32) -> i32 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %m4 = arith.constant -4 : i64
    %c8 = arith.constant 8 : i64
    %z = arith.constant 0 : i32
    %c13 = arith.constant 13 : i32
    %c16 = arith.constant 16 : i32
    %c5 = arith.constant 5 : i32
    %add = arith.constant -430675100 : i32 // 0xE6546B64
    %f1 = arith.constant -2048144789 : i32 // 0x85EBCA6B
    %f2 = arith.constant -1028477387 : i32 // 0xC2B2AE35
    %nb = arith.andi %len, %m4 : i64
    %h = scf.for %i = %c0 to %nb step %c4 iter_args(%s = %seed) -> (i32) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %k = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> i32
      %ks = func.call @mm_scramble(%k) : (i32) -> i32
      %x = arith.xori %s, %ks : i32
      %r = func.call @mm_rotl(%x, %c13) : (i32, i32) -> i32
      %m = arith.muli %r, %c5 : i32
      %n = arith.addi %m, %add : i32
      scf.yield %n : i32
    }
    %tl = arith.subi %len, %nb : i64
    %tk = scf.for %j = %c0 to %tl step %c1 iter_args(%k = %z) -> (i32) : i64 {
      %o = arith.addi %nb, %j : i64
      %q = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b8 = llvm.load %q : !llvm.ptr -> i8
      %b = arith.extui %b8 : i8 to i32
      %sh64 = arith.muli %j, %c8 : i64
      %sh = arith.trunci %sh64 : i64 to i32
      %bs = arith.shli %b, %sh : i32
      %k2 = arith.ori %k, %bs : i32
      scf.yield %k2 : i32
    }
    %hast = arith.cmpi ne, %tl, %c0 : i64
    %ht = scf.if %hast -> (i32) {
      %ks = func.call @mm_scramble(%tk) : (i32) -> i32
      %x = arith.xori %h, %ks : i32
      scf.yield %x : i32
    } else {
      scf.yield %h : i32
    }
    %l32 = arith.trunci %len : i64 to i32
    %g0 = arith.xori %ht, %l32 : i32
    %s1 = arith.shrui %g0, %c16 : i32
    %g1 = arith.xori %g0, %s1 : i32
    %g2 = arith.muli %g1, %f1 : i32
    %s2 = arith.shrui %g2, %c13 : i32
    %g3 = arith.xori %g2, %s2 : i32
    %g4 = arith.muli %g3, %f2 : i32
    %s3 = arith.shrui %g4, %c16 : i32
    %g5 = arith.xori %g4, %s3 : i32
    return %g5 : i32
  }
}
