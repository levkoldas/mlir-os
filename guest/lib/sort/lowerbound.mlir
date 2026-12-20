// Branch-free lower bound over an ascending array of signed i64: the
// branchless binary search of Khuong and Morin ("Array Layouts for
// Comparison-Based Searching", ACM JEA 22, 2017, §3.1): the window
// [base, base + len] holding the answer halves on every step by a
// conditional move instead of a branch, so the loop runs exactly
// ceil(log2 n) iterations and never mispredicts.  Its users are the
// rangetree range set (lib/container/rangetree.mlir, its lo and hi
// arrays), the UCD key tables (lib/text/ucd.mlir) and the store's view
// index (store/view.mlir).
//
// API:
//   lb_lower(a, n, key) -> i64   first index i in [0, n] with a[i] >= key
//                                (n if every element is < key)
//
// Complexity: floor(log2 n) + 1 comparisons for n >= 1, O(1) space.
module {
  func.func @lb_lower(%a: !llvm.ptr, %n: i64, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %empty = arith.cmpi eq, %n, %c0 : i64
    %r = scf.if %empty -> (i64) {
      scf.yield %c0 : i64
    } else {
      // Invariant: the answer lies in [base, base + len].
      %w:2 = scf.while (%base = %c0, %len = %n) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi ugt, %len, %c1 : i64
        scf.condition(%more) %base, %len : i64, i64
      } do {
      ^bb0(%b: i64, %l: i64):
        %half = arith.shrui %l, %c1 : i64
        %mid = arith.addi %b, %half : i64
        %p = llvm.getelementptr %a[%mid] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %p : !llvm.ptr -> i64
        %lt = arith.cmpi slt, %v, %key : i64
        %nb = arith.select %lt, %mid, %b : i64
        %nl = arith.subi %l, %half : i64
        scf.yield %nb, %nl : i64, i64
      }
      %p = llvm.getelementptr %a[%w#0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %lt = arith.cmpi slt, %v, %key : i64
      %inc = arith.extui %lt : i1 to i64
      %i = arith.addi %w#0, %inc : i64
      scf.yield %i : i64
    }
    return %r : i64
  }
}
