// PCG32 pseudo-random generator, variant PCG-XSH-RR 64/32 (M. E. O'Neill,
// "PCG: A Family of Simple Fast Space-Efficient Statistically Good
// Algorithms for Random Number Generation", HMC-CS-2014-0905, 2014), as in
// the minimal C implementation pcg-c-basic (pcg32_srandom_r /
// pcg32_random_r, https://www.pcg-random.org/download.html).
//
// State: rng[2] u64, caller-owned: rng[0] = LCG state, rng[1] = stream
// increment (always odd).  LCG multiplier 6364136223846793005.
//
// API:
//   pcg32_seed(rng, initstate, initseq)
//       rng = { 0, (initseq << 1) | 1 }, step, state += initstate, step
//       (pcg32_srandom_r); seed 42 / sequence 54 yields the reference
//       demo output 0xa15c02b7 0x7b47f409 0xba1d3330 ...
//   pcg32_step(rng) -> i64
//       advances rng[0] = rng[0] * mul + rng[1] and returns the 32-bit
//       output (zero-extended) of the OLD state s:
//       rotr32(((s >> 18) ^ s) >> 27, s >> 59), where
//       rotr32(x, r) = (x >> r) | (x << (-r & 31)) (no full-width shift).
//
// Period 2^64 per stream, 2^63 streams.  Complexity: O(1), 16 bytes of state.
module {
  func.func @pcg32_step(%rng: !llvm.ptr) -> i64 {
    %mul = arith.constant 6364136223846793005 : i64
    %c18 = arith.constant 18 : i64
    %c27 = arith.constant 27 : i64
    %c59 = arith.constant 59 : i64
    %c0_32 = arith.constant 0 : i32
    %c31_32 = arith.constant 31 : i32
    %pinc = llvm.getelementptr %rng[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %old = llvm.load %rng : !llvm.ptr -> i64
    %inc = llvm.load %pinc : !llvm.ptr -> i64
    %m = arith.muli %old, %mul : i64
    %new = arith.addi %m, %inc : i64
    llvm.store %new, %rng : i64, !llvm.ptr
    %s18 = arith.shrui %old, %c18 : i64
    %x = arith.xori %old, %s18 : i64
    %x27 = arith.shrui %x, %c27 : i64
    %xs = arith.trunci %x27 : i64 to i32
    %r64 = arith.shrui %old, %c59 : i64
    %rot = arith.trunci %r64 : i64 to i32
    %lo = arith.shrui %xs, %rot : i32
    %neg = arith.subi %c0_32, %rot : i32
    %lsh = arith.andi %neg, %c31_32 : i32
    %hi = arith.shli %xs, %lsh : i32
    %out = arith.ori %lo, %hi : i32
    %res = arith.extui %out : i32 to i64
    return %res : i64
  }

  func.func @pcg32_seed(%rng: !llvm.ptr, %initstate: i64, %initseq: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pinc = llvm.getelementptr %rng[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %sh = arith.shli %initseq, %c1 : i64
    %inc = arith.ori %sh, %c1 : i64
    llvm.store %c0, %rng : i64, !llvm.ptr
    llvm.store %inc, %pinc : i64, !llvm.ptr
    %a = func.call @pcg32_step(%rng) : (!llvm.ptr) -> i64
    %s = llvm.load %rng : !llvm.ptr -> i64
    %s1 = arith.addi %s, %initstate : i64
    llvm.store %s1, %rng : i64, !llvm.ptr
    %b = func.call @pcg32_step(%rng) : (!llvm.ptr) -> i64
    return
  }
}
