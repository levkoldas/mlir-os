// XXH32 non-cryptographic hash (Y. Collet, xxHash specification v0.1.1,
// https://github.com/Cyan4973/xxHash/blob/dev/doc/xxhash_spec.md).
//
// API:
//   xxh32(p, len, seed) -> i32   32-bit digest of p[0, len), little-endian
//                                lanes, unaligned input allowed
//
// Four accumulators consume 16-byte stripes; the tail is folded 4 bytes,
// then 1 byte at a time; the result is avalanched.  Complexity: O(len)
// time, O(1) space.
//
// Sequential by definition: each accumulator's round acc = rotl(acc +
// lane P2, 13) P1 is a multiply-rotate chain over Z/2^32 with no
// composition shortcut (the same argument as lib/hash/murmur3.mlir), so
// the digest of a split input cannot be combined from its parts; the
// four lanes already give the CPU's instruction-level parallelism.  XXH3's
// and XXH64's tree-free stripes are other functions, and `hash xxh32` must
// match the specification.  Serial throughput (test_hash_seq_bench, 1 MiB,
// same setup as murmur3.mlir, 3 boots): 2502, 1750, 2427 MB/s.
module {
  func.func private @x3_rotl(%x: i32, %r: i32) -> i32 {
    %c32 = arith.constant 32 : i32
    %hi = arith.shli %x, %r : i32
    %rr = arith.subi %c32, %r : i32
    %lo = arith.shrui %x, %rr : i32
    %v = arith.ori %hi, %lo : i32
    return %v : i32
  }

  // acc = rotl(acc + lane * P2, 13) * P1
  func.func private @x3_round(%acc: i32, %lane: i32) -> i32 {
    %p1 = arith.constant -1640531535 : i32
    %p2 = arith.constant -2048144777 : i32
    %c13 = arith.constant 13 : i32
    %m = arith.muli %lane, %p2 : i32
    %a = arith.addi %acc, %m : i32
    %r = func.call @x3_rotl(%a, %c13) : (i32, i32) -> i32
    %v = arith.muli %r, %p1 : i32
    return %v : i32
  }

  func.func private @x3_avalanche(%h0: i32) -> i32 {
    %p2 = arith.constant -2048144777 : i32
    %p3 = arith.constant -1028477379 : i32
    %c13 = arith.constant 13 : i32
    %c15 = arith.constant 15 : i32
    %c16 = arith.constant 16 : i32
    %s1 = arith.shrui %h0, %c15 : i32
    %h1 = arith.xori %h0, %s1 : i32
    %h2 = arith.muli %h1, %p2 : i32
    %s2 = arith.shrui %h2, %c13 : i32
    %h3 = arith.xori %h2, %s2 : i32
    %h4 = arith.muli %h3, %p3 : i32
    %s3 = arith.shrui %h4, %c16 : i32
    %h5 = arith.xori %h4, %s3 : i32
    return %h5 : i32
  }

  func.func private @x3_read32(%p: !llvm.ptr, %off: i64) -> i32 {
    %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> i32
    return %v : i32
  }

  func.func @xxh32(%p: !llvm.ptr, %len: i64, %seed: i32) -> i32 {
    %p1 = arith.constant -1640531535 : i32
    %p2 = arith.constant -2048144777 : i32
    %p3 = arith.constant -1028477379 : i32
    %p4 = arith.constant 668265263 : i32
    %p5 = arith.constant 374761393 : i32
    %c1_32 = arith.constant 1 : i32
    %c7_32 = arith.constant 7 : i32
    %c11_32 = arith.constant 11 : i32
    %c12_32 = arith.constant 12 : i32
    %c17_32 = arith.constant 17 : i32
    %c18_32 = arith.constant 18 : i32
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %len32 = arith.trunci %len : i64 to i32
    %big = arith.cmpi uge, %len, %c16 : i64
    %off0, %acc0 = scf.if %big -> (i64, i32) {
      %s1 = arith.addi %seed, %p1 : i32
      %v1 = arith.addi %s1, %p2 : i32
      %v2 = arith.addi %seed, %p2 : i32
      %v4 = arith.subi %seed, %p1 : i32
      %last = arith.subi %len, %c16 : i64
      %off, %a1, %a2, %a3, %a4 = scf.while (%o = %c0, %x1 = %v1, %x2 = %v2, %x3 = %seed, %x4 = %v4)
          : (i64, i32, i32, i32, i32) -> (i64, i32, i32, i32, i32) {
        %more = arith.cmpi ule, %o, %last : i64
        scf.condition(%more) %o, %x1, %x2, %x3, %x4 : i64, i32, i32, i32, i32
      } do {
      ^bb0(%o: i64, %x1: i32, %x2: i32, %x3: i32, %x4: i32):
        %o4 = arith.addi %o, %c4 : i64
        %o8 = arith.addi %o, %c8 : i64
        %o12 = arith.addi %o, %c12 : i64
        %l1 = func.call @x3_read32(%p, %o) : (!llvm.ptr, i64) -> i32
        %l2 = func.call @x3_read32(%p, %o4) : (!llvm.ptr, i64) -> i32
        %l3 = func.call @x3_read32(%p, %o8) : (!llvm.ptr, i64) -> i32
        %l4 = func.call @x3_read32(%p, %o12) : (!llvm.ptr, i64) -> i32
        %y1 = func.call @x3_round(%x1, %l1) : (i32, i32) -> i32
        %y2 = func.call @x3_round(%x2, %l2) : (i32, i32) -> i32
        %y3 = func.call @x3_round(%x3, %l3) : (i32, i32) -> i32
        %y4 = func.call @x3_round(%x4, %l4) : (i32, i32) -> i32
        %on = arith.addi %o, %c16 : i64
        scf.yield %on, %y1, %y2, %y3, %y4 : i64, i32, i32, i32, i32
      }
      %r1 = func.call @x3_rotl(%a1, %c1_32) : (i32, i32) -> i32
      %r2 = func.call @x3_rotl(%a2, %c7_32) : (i32, i32) -> i32
      %r3 = func.call @x3_rotl(%a3, %c12_32) : (i32, i32) -> i32
      %r4 = func.call @x3_rotl(%a4, %c18_32) : (i32, i32) -> i32
      %t1 = arith.addi %r1, %r2 : i32
      %t2 = arith.addi %t1, %r3 : i32
      %t3 = arith.addi %t2, %r4 : i32
      %h = arith.addi %t3, %len32 : i32
      scf.yield %off, %h : i64, i32
    } else {
      %s = arith.addi %seed, %p5 : i32
      %h = arith.addi %s, %len32 : i32
      scf.yield %c0, %h : i64, i32
    }
    // 4-byte tail lanes.
    %off1, %acc1 = scf.while (%o = %off0, %h = %acc0) : (i64, i32) -> (i64, i32) {
      %rem = arith.subi %len, %o : i64
      %more = arith.cmpi uge, %rem, %c4 : i64
      scf.condition(%more) %o, %h : i64, i32
    } do {
    ^bb0(%o: i64, %h: i32):
      %l = func.call @x3_read32(%p, %o) : (!llvm.ptr, i64) -> i32
      %m = arith.muli %l, %p3 : i32
      %a = arith.addi %h, %m : i32
      %r = func.call @x3_rotl(%a, %c17_32) : (i32, i32) -> i32
      %hn = arith.muli %r, %p4 : i32
      %on = arith.addi %o, %c4 : i64
      scf.yield %on, %hn : i64, i32
    }
    // Single-byte tail.
    %acc2 = scf.for %i = %off1 to %len step %c1 iter_args(%h = %acc1) -> (i32) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %q : !llvm.ptr -> i8
      %bw = arith.extui %b : i8 to i32
      %m = arith.muli %bw, %p5 : i32
      %a = arith.addi %h, %m : i32
      %r = func.call @x3_rotl(%a, %c11_32) : (i32, i32) -> i32
      %hn = arith.muli %r, %p1 : i32
      scf.yield %hn : i32
    }
    %res = func.call @x3_avalanche(%acc2) : (i32) -> i32
    return %res : i32
  }
}
