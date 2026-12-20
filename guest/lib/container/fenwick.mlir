// Fenwick tree (binary indexed tree) for prefix sums over i64 (P. M.
// Fenwick, "A New Data Structure for Cumulative Frequency Tables", SPE
// 24(3), 1994).  1-based: tree[0] is unused, tree[1..n] hold partial sums
// (tree[i] covers a(i - lowbit(i), i], lowbit(i) = i & -i); the caller
// zero-fills tree[0..n] to start from an all-zero array.  The core
// metrics' latency histogram (core/metrics.mlir) is its user.
//
// API (n: the array length, n >= 0):
//   bit_add(tree, n, i, delta) -> 0 | -1   a[i] += delta; -1 (tree
//                                          unchanged) unless 1 <= i <= n
//   bit_prefix(tree, n, i) -> i64          a[1] + ... + a[min(i, n)]; 0 for
//                                          i <= 0
//   bit_range(tree, n, l, r) -> i64        a[max(l, 1)] + ... + a[min(r,
//                                          n)]; 0 when that range is empty
// Indices outside [1, n] are clamped, so no call reads or writes outside
// tree[1..n].
//
// Complexity: O(log n) per operation, n + 1 words of space.
module {
  func.func @bit_add(%tree: !llvm.ptr, %n: i64, %i: i64, %delta: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %lo = arith.cmpi sge, %i, %c1 : i64
    %hi = arith.cmpi sle, %i, %n : i64
    %ok = arith.andi %lo, %hi : i1
    %r = scf.if %ok -> (i64) {
      %e = scf.while (%j = %i) : (i64) -> i64 {
        %in = arith.cmpi sle, %j, %n : i64
        scf.condition(%in) %j : i64
      } do {
      ^bb0(%j1: i64):
        %p = llvm.getelementptr inbounds %tree[%j1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %p {alignment = 8 : i64} : !llvm.ptr -> i64
        %v1 = arith.addi %v, %delta : i64
        llvm.store %v1, %p {alignment = 8 : i64} : i64, !llvm.ptr
        %neg = arith.subi %c0, %j1 : i64
        %low = arith.andi %j1, %neg : i64
        %j2 = arith.addi %j1, %low : i64
        scf.yield %j2 : i64
      }
      scf.yield %c0 : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  func.func @bit_prefix(%tree: !llvm.ptr, %n: i64, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %top = arith.minsi %i, %n : i64
    %start = arith.maxsi %top, %c0 : i64
    %r:2 = scf.while (%j = %start, %acc = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ne, %j, %c0 : i64
      scf.condition(%more) %j, %acc : i64, i64
    } do {
    ^bb0(%j1: i64, %a: i64):
      %p = llvm.getelementptr inbounds %tree[%j1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p {alignment = 8 : i64} : !llvm.ptr -> i64
      %a1 = arith.addi %a, %v : i64
      %neg = arith.subi %c0, %j1 : i64
      %low = arith.andi %j1, %neg : i64
      %j2 = arith.subi %j1, %low overflow<nsw, nuw> : i64
      scf.yield %j2, %a1 : i64, i64
    }
    return %r#1 : i64
  }

  func.func @bit_range(%tree: !llvm.ptr, %n: i64, %l: i64, %r: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lo = arith.maxsi %l, %c1 : i64
    %hi = arith.minsi %r, %n : i64
    %empty = arith.cmpi sgt, %lo, %hi : i64
    %res = scf.if %empty -> (i64) {
      scf.yield %c0 : i64
    } else {
      %b = func.call @bit_prefix(%tree, %n, %hi) : (!llvm.ptr, i64, i64) -> i64
      %lm = arith.subi %lo, %c1 : i64
      %a = func.call @bit_prefix(%tree, %n, %lm) : (!llvm.ptr, i64, i64) -> i64
      %s = arith.subi %b, %a : i64
      scf.yield %s : i64
    }
    return %res : i64
  }
}
