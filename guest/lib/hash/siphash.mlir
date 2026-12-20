// SipHash-c-d (Aumasson & Bernstein, "SipHash: a fast short-input PRF",
// INDOCRYPT 2012; reference github.com/veorq/SipHash).  One implementation
// parameterised by the compression (c) and finalisation (d) round counts:
// SipHash-2-4 is (2, 4), SipHash-1-3 is (1, 3).  64-bit output.
//
//   siphash(data, len, k0, k1, c, d) -> u64
//     k0/k1 are the little-endian halves of the 128-bit key.
//
// Time O(n * c + d), space O(1).  Sequential by definition (a keyed PRF
// whose state after block i feeds block i + 1 through ARX rounds, with no
// combine of split inputs); its callers hash short keys (flow tuples, TCP
// ISN/cookie inputs, sketch keys of at most a few hundred bytes).
module {
  func.func private @rotl(%x: i64, %n: i64) -> i64 {
    %r = llvm.intr.fshl(%x, %x, %n) : (i64, i64, i64) -> i64
    return %r : i64
  }

  // %rounds SipRounds over (v0, v1, v2, v3).
  func.func private @sip_rounds(%v0: i64, %v1: i64, %v2: i64, %v3: i64, %rounds: i64) -> (i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c13 = arith.constant 13 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c21 = arith.constant 21 : i64
    %c32 = arith.constant 32 : i64
    %r:4 = scf.for %i = %c0 to %rounds step %c1 iter_args(%a = %v0, %b = %v1, %c = %v2, %d = %v3) -> (i64, i64, i64, i64) : i64 {
      %a1 = arith.addi %a, %b : i64
      %b1 = func.call @rotl(%b, %c13) : (i64, i64) -> i64
      %b2 = arith.xori %b1, %a1 : i64
      %a2 = func.call @rotl(%a1, %c32) : (i64, i64) -> i64
      %c1v = arith.addi %c, %d : i64
      %d1 = func.call @rotl(%d, %c16) : (i64, i64) -> i64
      %d2 = arith.xori %d1, %c1v : i64
      %a3 = arith.addi %a2, %d2 : i64
      %d3 = func.call @rotl(%d2, %c21) : (i64, i64) -> i64
      %d4 = arith.xori %d3, %a3 : i64
      %c2v = arith.addi %c1v, %b2 : i64
      %b3 = func.call @rotl(%b2, %c17) : (i64, i64) -> i64
      %b4 = arith.xori %b3, %c2v : i64
      %c3v = func.call @rotl(%c2v, %c32) : (i64, i64) -> i64
      scf.yield %a3, %b4, %c3v, %d4 : i64, i64, i64, i64
    }
    return %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i64
  }

  func.func @siphash(%p: !llvm.ptr, %n: i64, %k0: i64, %k1: i64, %cr: i64, %dr: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c56 = arith.constant 56 : i64
    %ff = arith.constant 255 : i64
    %s0 = arith.constant 8317987319222330741 : i64
    %s1 = arith.constant 7237128888997146477 : i64
    %s2 = arith.constant 7816392313619706465 : i64
    %s3 = arith.constant 8387220255154660723 : i64
    %v0 = arith.xori %k0, %s0 : i64
    %v1 = arith.xori %k1, %s1 : i64
    %v2 = arith.xori %k0, %s2 : i64
    %v3 = arith.xori %k1, %s3 : i64
    %nw = arith.shrui %n, %c3 : i64
    %w:4 = scf.for %i = %c0 to %nw step %c1 iter_args(%a = %v0, %b = %v1, %c = %v2, %d = %v3) -> (i64, i64, i64, i64) : i64 {
      %off = arith.shli %i, %c3 : i64
      %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> i64
      %dm = arith.xori %d, %m : i64
      %r:4 = func.call @sip_rounds(%a, %b, %c, %dm, %cr) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %am = arith.xori %r#0, %m : i64
      scf.yield %am, %r#1, %r#2, %r#3 : i64, i64, i64, i64
    }
    // Last word: remaining bytes little-endian, length mod 256 in the top byte.
    %done = arith.shli %nw, %c3 : i64
    %lenb = arith.andi %n, %ff : i64
    %top = arith.shli %lenb, %c56 : i64
    %last = scf.for %i = %done to %n step %c1 iter_args(%acc = %top) -> (i64) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %q : !llvm.ptr -> i8
      %bz = arith.extui %b : i8 to i64
      %pos = arith.subi %i, %done : i64
      %sh = arith.shli %pos, %c3 : i64
      %bs = arith.shli %bz, %sh : i64
      %acc2 = arith.ori %acc, %bs : i64
      scf.yield %acc2 : i64
    }
    %d1 = arith.xori %w#3, %last : i64
    %r1:4 = func.call @sip_rounds(%w#0, %w#1, %w#2, %d1, %cr) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %a1 = arith.xori %r1#0, %last : i64
    %c2 = arith.xori %r1#2, %ff : i64
    %r2:4 = func.call @sip_rounds(%a1, %r1#1, %c2, %r1#3, %dr) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %x0 = arith.xori %r2#0, %r2#1 : i64
    %x1 = arith.xori %r2#2, %r2#3 : i64
    %h = arith.xori %x0, %x1 : i64
    return %h : i64
  }
}
