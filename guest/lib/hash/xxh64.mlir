// XXH64 non-cryptographic hash (Y. Collet, xxHash specification v0.1.1,
// https://github.com/Cyan4973/xxHash/blob/dev/doc/xxhash_spec.md).
//
// API:
//   xxh64(p, len, seed) -> i64   64-bit digest of p[0, len), little-endian
//                                lanes, unaligned input allowed
//
// Four accumulators consume 32-byte stripes and are merged; the tail is
// folded 8, then 4, then 1 byte at a time; the result is avalanched.
// Complexity: O(len) time, O(1) space.
//
// Sequential by definition, as XXH32 (lib/hash/xxh32.mlir): the lane
// rounds have no combine of split inputs; callers that hash large inputs
// for their own keys may hash pieces and then the pieces' digests (a
// different function, media/view.mlir's cache key).  Serial throughput
// (test_hash_seq_bench, 1 MiB, 3 boots): 4809, 3692, 3869 MB/s.
module {
  func.func private @le32_ld(!llvm.ptr) -> i64
  func.func private @le64_ld(!llvm.ptr) -> i64

  func.func private @x6_rotl(%x: i64, %r: i64) -> i64 {
    %c64 = arith.constant 64 : i64
    %hi = arith.shli %x, %r : i64
    %rr = arith.subi %c64, %r : i64
    %lo = arith.shrui %x, %rr : i64
    %v = arith.ori %hi, %lo : i64
    return %v : i64
  }

  // acc = rotl(acc + lane * P2, 31) * P1
  func.func private @x6_round(%acc: i64, %lane: i64) -> i64 {
    %p1 = arith.constant -7046029288634856825 : i64
    %p2 = arith.constant -4417276706812531889 : i64
    %c31 = arith.constant 31 : i64
    %m = arith.muli %lane, %p2 : i64
    %a = arith.addi %acc, %m : i64
    %r = func.call @x6_rotl(%a, %c31) : (i64, i64) -> i64
    %v = arith.muli %r, %p1 : i64
    return %v : i64
  }

  // h = (h ^ round(0, v)) * P1 + P4
  func.func private @x6_merge(%h: i64, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %p1 = arith.constant -7046029288634856825 : i64
    %p4 = arith.constant -8796714831421723037 : i64
    %r = func.call @x6_round(%c0, %v) : (i64, i64) -> i64
    %x = arith.xori %h, %r : i64
    %m = arith.muli %x, %p1 : i64
    %s = arith.addi %m, %p4 : i64
    return %s : i64
  }

  func.func @xxh64(%p: !llvm.ptr, %len: i64, %seed: i64) -> i64 {
    %p1 = arith.constant -7046029288634856825 : i64
    %p2 = arith.constant -4417276706812531889 : i64
    %p3 = arith.constant 1609587929392839161 : i64
    %p4 = arith.constant -8796714831421723037 : i64
    %p5 = arith.constant 2870177450012600261 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c18 = arith.constant 18 : i64
    %c23 = arith.constant 23 : i64
    %c27 = arith.constant 27 : i64
    %c29 = arith.constant 29 : i64
    %c32 = arith.constant 32 : i64
    %c33 = arith.constant 33 : i64
    %big = arith.cmpi uge, %len, %c32 : i64
    %h0, %off0 = scf.if %big -> (i64, i64) {
      %s1 = arith.addi %seed, %p1 : i64
      %v1 = arith.addi %s1, %p2 : i64
      %v2 = arith.addi %seed, %p2 : i64
      %v4 = arith.subi %seed, %p1 : i64
      %off, %a1, %a2, %a3, %a4 = scf.while (%o = %c0, %x1 = %v1, %x2 = %v2, %x3 = %seed, %x4 = %v4)
          : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64) {
        %end = arith.addi %o, %c32 : i64
        %more = arith.cmpi ule, %end, %len : i64
        scf.condition(%more) %o, %x1, %x2, %x3, %x4 : i64, i64, i64, i64, i64
      } do {
      ^bb0(%o: i64, %x1: i64, %x2: i64, %x3: i64, %x4: i64):
        %q1 = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %q2 = llvm.getelementptr %q1[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %q3 = llvm.getelementptr %q2[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %q4 = llvm.getelementptr %q3[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %l1 = func.call @le64_ld(%q1) : (!llvm.ptr) -> i64
        %l2 = func.call @le64_ld(%q2) : (!llvm.ptr) -> i64
        %l3 = func.call @le64_ld(%q3) : (!llvm.ptr) -> i64
        %l4 = func.call @le64_ld(%q4) : (!llvm.ptr) -> i64
        %y1 = func.call @x6_round(%x1, %l1) : (i64, i64) -> i64
        %y2 = func.call @x6_round(%x2, %l2) : (i64, i64) -> i64
        %y3 = func.call @x6_round(%x3, %l3) : (i64, i64) -> i64
        %y4 = func.call @x6_round(%x4, %l4) : (i64, i64) -> i64
        %on = arith.addi %o, %c32 : i64
        scf.yield %on, %y1, %y2, %y3, %y4 : i64, i64, i64, i64, i64
      }
      %r1 = func.call @x6_rotl(%a1, %c1) : (i64, i64) -> i64
      %r2 = func.call @x6_rotl(%a2, %c7) : (i64, i64) -> i64
      %r3 = func.call @x6_rotl(%a3, %c12) : (i64, i64) -> i64
      %r4 = func.call @x6_rotl(%a4, %c18) : (i64, i64) -> i64
      %t1 = arith.addi %r1, %r2 : i64
      %t2 = arith.addi %t1, %r3 : i64
      %t3 = arith.addi %t2, %r4 : i64
      %m1 = func.call @x6_merge(%t3, %a1) : (i64, i64) -> i64
      %m2 = func.call @x6_merge(%m1, %a2) : (i64, i64) -> i64
      %m3 = func.call @x6_merge(%m2, %a3) : (i64, i64) -> i64
      %m4 = func.call @x6_merge(%m3, %a4) : (i64, i64) -> i64
      scf.yield %m4, %off : i64, i64
    } else {
      %h = arith.addi %seed, %p5 : i64
      scf.yield %h, %c0 : i64, i64
    }
    %hl = arith.addi %h0, %len : i64
    // 8-byte tail lanes.
    %off1, %h1 = scf.while (%o = %off0, %h = %hl) : (i64, i64) -> (i64, i64) {
      %rem = arith.subi %len, %o : i64
      %more = arith.cmpi uge, %rem, %c8 : i64
      scf.condition(%more) %o, %h : i64, i64
    } do {
    ^bb0(%o: i64, %h: i64):
      %q = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %l = func.call @le64_ld(%q) : (!llvm.ptr) -> i64
      %k = func.call @x6_round(%c0, %l) : (i64, i64) -> i64
      %x = arith.xori %h, %k : i64
      %r = func.call @x6_rotl(%x, %c27) : (i64, i64) -> i64
      %m = arith.muli %r, %p1 : i64
      %hn = arith.addi %m, %p4 : i64
      %on = arith.addi %o, %c8 : i64
      scf.yield %on, %hn : i64, i64
    }
    // 4-byte tail lane.
    %off2, %h2 = scf.while (%o = %off1, %h = %h1) : (i64, i64) -> (i64, i64) {
      %rem = arith.subi %len, %o : i64
      %more = arith.cmpi uge, %rem, %c4 : i64
      scf.condition(%more) %o, %h : i64, i64
    } do {
    ^bb0(%o: i64, %h: i64):
      %q = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %l = func.call @le32_ld(%q) : (!llvm.ptr) -> i64
      %k = arith.muli %l, %p1 : i64
      %x = arith.xori %h, %k : i64
      %r = func.call @x6_rotl(%x, %c23) : (i64, i64) -> i64
      %m = arith.muli %r, %p2 : i64
      %hn = arith.addi %m, %p3 : i64
      %on = arith.addi %o, %c4 : i64
      scf.yield %on, %hn : i64, i64
    }
    // Single-byte tail.
    %h3 = scf.for %i = %off2 to %len step %c1 iter_args(%h = %h2) -> (i64) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %q : !llvm.ptr -> i8
      %bw = arith.extui %b : i8 to i64
      %k = arith.muli %bw, %p5 : i64
      %x = arith.xori %h, %k : i64
      %r = func.call @x6_rotl(%x, %c11) : (i64, i64) -> i64
      %hn = arith.muli %r, %p1 : i64
      scf.yield %hn : i64
    }
    // Avalanche.
    %s1 = arith.shrui %h3, %c33 : i64
    %a1 = arith.xori %h3, %s1 : i64
    %a2 = arith.muli %a1, %p2 : i64
    %s2 = arith.shrui %a2, %c29 : i64
    %a3 = arith.xori %a2, %s2 : i64
    %a4 = arith.muli %a3, %p3 : i64
    %s3 = arith.shrui %a4, %c32 : i64
    %a5 = arith.xori %a4, %s3 : i64
    return %a5 : i64
  }
}
