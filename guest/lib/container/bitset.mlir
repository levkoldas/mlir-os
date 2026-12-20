// Fixed 256-bit concurrent bitset (one bit per CPU for MAX_CPUS <= 256:
// the scheduler's idle mask).
//
// Set: u64 words[4], bit i at words[i >> 6] bit (i & 63); caller-owned and
// caller-zeroed.  Any CPU may update and read it concurrently: set and
// clear are single lock-prefixed RMWs (atomicrmw or / and, seq_cst, so an
// update is never lost and also orders the caller's surrounding accesses
// like a full fence), test and count read each word with a relaxed atomic
// load (count is a sum of per-word snapshots, exact when no update races
// it).
//
// API:
//   bset_set(s, i) -> i64       0, or -1 if i >= 256
//   bset_clear(s, i) -> i64     0, or -1 if i >= 256
//   bset_test(s, i) -> i64      1 set, 0 clear, -1 if i >= 256
//   bset_count(s) -> i64        population count (llvm.intr.ctpop per word)
//
// Complexity: set/clear/test O(1); count O(4) words.  Space 32 bytes.
module {
  // Word of bit i and the bit's mask within it.
  func.func private @word(%s: !llvm.ptr, %i: i64) -> (!llvm.ptr, i64) {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %w = arith.shrui %i, %c6 : i64
    %b = arith.andi %i, %c63 : i64
    %p = llvm.getelementptr %s[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %m = arith.shli %c1, %b : i64
    return %p, %m : !llvm.ptr, i64
  }

  func.func @bset_set(%s: !llvm.ptr, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %bad = arith.constant -1 : i64
    %n = arith.constant 256 : i64
    %in = arith.cmpi ult, %i, %n : i64
    %r = scf.if %in -> (i64) {
      %p, %m = func.call @word(%s, %i) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
      %old = llvm.atomicrmw _or %p, %m seq_cst : !llvm.ptr, i64
      scf.yield %c0 : i64
    } else {
      scf.yield %bad : i64
    }
    return %r : i64
  }

  func.func @bset_clear(%s: !llvm.ptr, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %bad = arith.constant -1 : i64
    %n = arith.constant 256 : i64
    %in = arith.cmpi ult, %i, %n : i64
    %r = scf.if %in -> (i64) {
      %p, %m = func.call @word(%s, %i) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
      %keep = arith.xori %m, %bad : i64
      %old = llvm.atomicrmw _and %p, %keep seq_cst : !llvm.ptr, i64
      scf.yield %c0 : i64
    } else {
      scf.yield %bad : i64
    }
    return %r : i64
  }

  func.func @bset_test(%s: !llvm.ptr, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %bad = arith.constant -1 : i64
    %n = arith.constant 256 : i64
    %in = arith.cmpi ult, %i, %n : i64
    %r = scf.if %in -> (i64) {
      %p, %m = func.call @word(%s, %i) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
      %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %b = arith.andi %v, %m : i64
      %on = arith.cmpi ne, %b, %c0 : i64
      %t = arith.extui %on : i1 to i64
      scf.yield %t : i64
    } else {
      scf.yield %bad : i64
    }
    return %r : i64
  }

  func.func @bset_count(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %n = scf.for %w = %c0 to %c4 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %s[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %k = llvm.intr.ctpop(%v) : (i64) -> i64
      %a = arith.addi %acc, %k : i64
      scf.yield %a : i64
    }
    return %n : i64
  }
}
