// Delta decoding by prefix sum: a stream holding a little-endian i64 base
// followed by n little-endian i32 deltas expands to n + 1 values
//   out[0] = base,  out[i + 1] = out[i] + sext(delta[i])
// (wrapping i64 arithmetic).
//
// API:
//   delta_scan(src, n, out) -> i64
//       writes out[0..n]; returns the wrapping sum out[0] + ... + out[n]
//
// Complexity: O(n) time, O(1) extra space; src may be unaligned.
module {
  func.func private @le32_ld(!llvm.ptr) -> i64
  func.func private @le64_ld(!llvm.ptr) -> i64

  func.func @delta_scan(%src: !llvm.ptr, %n: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %base = func.call @le64_ld(%src) : (!llvm.ptr) -> i64
    llvm.store %base, %out : i64, !llvm.ptr
    %deltas = llvm.getelementptr %src[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %last = scf.for %i = %c0 to %n step %c1 iter_args(%prev = %base) -> (i64) : i64 {
      %off = arith.muli %i, %c4 : i64
      %pd = llvm.getelementptr %deltas[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %d32 = func.call @le32_ld(%pd) : (!llvm.ptr) -> i64
      %dt = arith.trunci %d32 : i64 to i32
      %d = arith.extsi %dt : i32 to i64
      %v = arith.addi %prev, %d : i64
      %i1 = arith.addi %i, %c1 : i64
      %po = llvm.getelementptr %out[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %po : i64, !llvm.ptr
      scf.yield %v : i64
    }
    %np1 = arith.addi %n, %c1 : i64
    %sum = scf.for %i = %c0 to %np1 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %po = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %po : !llvm.ptr -> i64
      %a = arith.addi %acc, %v : i64
      scf.yield %a : i64
    }
    return %sum : i64
  }
}
