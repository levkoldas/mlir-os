// In-place transpose of a 4x4 i64 matrix m[16] (row-major): the six
// element pairs above the diagonal swap with their mirror images below it.
//
// API:
//   mat4_transpose(m)     m[4 i + j] <-> m[4 j + i] for i < j
//
// Complexity: O(1) (6 swaps); no state.  Consumer: render/raster.mlir
// turns the triangle's edge rows into per-coefficient lane vectors.
module {
  func.func @mat4_transpose(%m: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      %j0 = arith.addi %i, %c1 : i64
      scf.for %j = %j0 to %c4 step %c1 : i64 {
        %ri = arith.muli %i, %c4 : i64
        %rj = arith.muli %j, %c4 : i64
        %ij = arith.addi %ri, %j : i64
        %ji = arith.addi %rj, %i : i64
        %pij = llvm.getelementptr %m[%ij] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pji = llvm.getelementptr %m[%ji] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %a = llvm.load %pij : !llvm.ptr -> i64
        %b = llvm.load %pji : !llvm.ptr -> i64
        llvm.store %b, %pij : i64, !llvm.ptr
        llvm.store %a, %pji : i64, !llvm.ptr
      }
    }
    return
  }
}
