// Search of a sorted u64 table stored in Eytzinger (BFS / implicit heap)
// order (P.-V. Khuong, P. Morin, "Array Layouts for Comparison-Based
// Searching", ACM JEA 22, 2017).  1-based: node k has children 2k and
// 2k + 1; slot 0 is unused.  The tables come from the build:
// `r0-gen dnsblock` emits the resolver blocklist keys (@dns_block_key,
// searched by net/dnsblock.mlir) in this order.
//
// API:
//   ez_search(eyt, n, key) -> i64   Eytzinger index k (1..n) with
//                                   eyt[k] == key, or -1 (unsigned order)
//
// The descent is the paper's branch-free loop (§4.1): k = 2k + (eyt[k] <
// key) until k passes n, so the only branch is the loop exit; the node of
// the lower bound is then recovered by shifting out the trailing one bits
// and the one zero bit above them (the right turns after the last left
// turn): k >> (cttz(~k) + 1), 0 when every key is smaller.  The top levels
// of the tree share cache lines, so the first probes touch few lines; the
// paper's explicit prefetch is left out because the tables are small
// (17 KiB of keys for the blocklist).
// Complexity: floor(log2 n) + 1 or floor(log2 n) + 2 probes (the depth of
// the leaf reached), O(1) space.
module {
  func.func @ez_search(%eyt: !llvm.ptr, %n: i64, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %all = arith.constant -1 : i64
    %leaf = scf.while (%k = %c1) : (i64) -> i64 {
      %in = arith.cmpi ule, %k, %n : i64
      scf.condition(%in) %k : i64
    } do {
    ^bb0(%k: i64):
      %p = llvm.getelementptr %eyt[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %lt = arith.cmpi ult, %v, %key : i64
      %b = arith.extui %lt : i1 to i64
      %k2 = arith.shli %k, %c1 : i64
      %next = arith.addi %k2, %b : i64
      scf.yield %next : i64
    }
    %inv = arith.xori %leaf, %all : i64
    %tz = math.cttz %inv : i64
    %sh = arith.addi %tz, %c1 : i64
    %lb = arith.shrui %leaf, %sh : i64
    %some = arith.cmpi ne, %lb, %c0 : i64
    %r = scf.if %some -> (i64) {
      %p = llvm.getelementptr %eyt[%lb] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %eq = arith.cmpi eq, %v, %key : i64
      %res = arith.select %eq, %lb, %cm1 : i64
      scf.yield %res : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }
}
