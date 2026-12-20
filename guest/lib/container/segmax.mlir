// Iterative (bottom-up) segment tree for range maximum over signed i64
// (the non-recursive layout of Bentley's segment tree, e.g. de Berg et
// al., "Computational Geometry", 3rd ed., section 10.3).  Leaves live at
// tree[n + i]; internal node j holds max(tree[2j], tree[2j+1]); tree[0] is
// unused.  Works for any n >= 1, not just powers of two.
//
// Tree (caller-owned): tree[2n] words.  A zero-filled tree is the tree of
// n zeros.  Production user: the audio meter's peak history in
// media/sink.mlir (audio_peak).
//
// API:
//   segmax_assign(tree, n, l, vals, k) -> 0 | -EINVAL   a[l + i] = vals[i]
//       for i < k; -EINVAL unless n >= 1, k >= 1 and l + k <= n
//   segmax_query(tree, n, l, r) -> max(a[l..r]) (inclusive), or -EINVAL
//       if not l <= r < n; callers whose values may be -22 validate the
//       bounds themselves
//
// assign writes the k leaves, then recomputes their ancestors level by
// level: the parents of the contiguous index range [lo, hi] are the
// contiguous range [lo / 2, hi / 2].  Each level runs from its high end
// down, and a node is recomputed again on every later level it appears
// on, so its final value is taken after all of its children's (a child c
// of j has c > j, and c on level t puts j on level t + 1).  Cost
// O(k + log n) per assign (k + k/2 + ... plus two nodes per level),
// against O(k log n) for k point updates; query O(log n).  Space 2n words.
module {
  // max(tree[2j], tree[2j + 1]) into tree[j].
  func.func private @sgm_pull(%tree: !llvm.ptr, %j: i64) {
    %c1 = arith.constant 1 : i64
    %left = arith.shli %j, %c1 : i64
    %right = arith.addi %left, %c1 : i64
    %pl = llvm.getelementptr %tree[%left] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %pr = llvm.getelementptr %tree[%right] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %vl = llvm.load %pl : !llvm.ptr -> i64
    %vr = llvm.load %pr : !llvm.ptr -> i64
    %m = arith.maxsi %vl, %vr : i64
    %pj = llvm.getelementptr %tree[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %m, %pj : i64, !llvm.ptr
    return
  }

  func.func @segmax_assign(%tree: !llvm.ptr, %n: i64, %l: i64, %vals: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %end = arith.addi %l, %k : i64
    %v0 = arith.cmpi sge, %n, %c1 : i64
    %v1 = arith.cmpi sge, %k, %c1 : i64
    %v2 = arith.cmpi sge, %l, %c0 : i64
    %v3 = arith.cmpi sle, %end, %n : i64
    %v01 = arith.andi %v0, %v1 : i1
    %v23 = arith.andi %v2, %v3 : i1
    %valid = arith.andi %v01, %v23 : i1
    %r = scf.if %valid -> (i64) {
      %leaf0 = arith.addi %n, %l : i64
      scf.for %i = %c0 to %k step %c1 : i64 {
        %src = llvm.getelementptr %vals[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %src : !llvm.ptr -> i64
        %leaf = arith.addi %leaf0, %i : i64
        %dst = llvm.getelementptr %tree[%leaf] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %v, %dst : i64, !llvm.ptr
      }
      %last = arith.addi %leaf0, %k : i64
      %leaf1 = arith.subi %last, %c1 : i64
      %lo0 = arith.shrui %leaf0, %c1 : i64
      %hi0 = arith.shrui %leaf1, %c1 : i64
      %w:2 = scf.while (%lo = %lo0, %hi = %hi0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi uge, %hi, %c1 : i64
        scf.condition(%more) %lo, %hi : i64, i64
      } do {
      ^bb0(%lo: i64, %hi: i64):
        %from = arith.maxui %lo, %c1 : i64
        %span = arith.subi %hi, %from : i64
        %cnt = arith.addi %span, %c1 : i64
        scf.for %t = %c0 to %cnt step %c1 : i64 {
          %j = arith.subi %hi, %t : i64
          func.call @sgm_pull(%tree, %j) : (!llvm.ptr, i64) -> ()
        }
        %lon = arith.shrui %lo, %c1 : i64
        %hin = arith.shrui %hi, %c1 : i64
        scf.yield %lon, %hin : i64, i64
      }
      scf.yield %c0 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @segmax_query(%tree: !llvm.ptr, %n: i64, %l: i64, %r: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %min = arith.constant -9223372036854775808 : i64
    %rin = arith.cmpi ult, %r, %n : i64
    %ordered = arith.cmpi ule, %l, %r : i64
    %valid = arith.andi %rin, %ordered : i1
    %res = scf.if %valid -> (i64) {
      %lo0 = arith.addi %n, %l : i64
      %hi0 = arith.addi %n, %r : i64
      // Climb from both leaves; a left boundary that is a right child (odd)
      // and a right boundary that is a left child (even) are folded in
      // before moving to the parents.
      %w:3 = scf.while (%lo = %lo0, %hi = %hi0, %acc = %min) : (i64, i64, i64) -> (i64, i64, i64) {
        %more = arith.cmpi ule, %lo, %hi : i64
        scf.condition(%more) %lo, %hi, %acc : i64, i64, i64
      } do {
      ^bb0(%lo: i64, %hi: i64, %acc: i64):
        %lbit = arith.andi %lo, %c1 : i64
        %lodd = arith.cmpi eq, %lbit, %c1 : i64
        %s1:2 = scf.if %lodd -> (i64, i64) {
          %p = llvm.getelementptr %tree[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %v = llvm.load %p : !llvm.ptr -> i64
          %m = arith.maxsi %acc, %v : i64
          %lo1 = arith.addi %lo, %c1 : i64
          scf.yield %lo1, %m : i64, i64
        } else {
          scf.yield %lo, %acc : i64, i64
        }
        %hbit = arith.andi %hi, %c1 : i64
        %heven = arith.cmpi eq, %hbit, %c0 : i64
        %s2:2 = scf.if %heven -> (i64, i64) {
          %p = llvm.getelementptr %tree[%hi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %v = llvm.load %p : !llvm.ptr -> i64
          %m = arith.maxsi %s1#1, %v : i64
          %hi1 = arith.subi %hi, %c1 : i64
          scf.yield %hi1, %m : i64, i64
        } else {
          scf.yield %hi, %s1#1 : i64, i64
        }
        %lon = arith.shrui %s1#0, %c1 : i64
        %hin = arith.shrui %s2#0, %c1 : i64
        scf.yield %lon, %hin, %s2#1 : i64, i64, i64
      }
      scf.yield %w#2 : i64
    } else {
      scf.yield %einval : i64
    }
    return %res : i64
  }
}
