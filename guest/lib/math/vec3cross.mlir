// Cross product of two i64 3-vectors, r = a x b:
//   r0 = a1 b2 - a2 b1,  r1 = a2 b0 - a0 b2,  r2 = a0 b1 - a1 b0
// Each component is computed exactly in i128 and clamped to
// [INT64_MIN, INT64_MAX].
//
// API:
//   vec3_cross(a, b, r)     writes r[3] (r may not alias a or b)
//
// Complexity: O(1); no state.  Consumer: render/raster.mlir (edge lines of
// a triangle as cross products of homogeneous vertices).
module {
  func.func private @v3x_clamp(%v: i128) -> i64 {
    %max = arith.constant 9223372036854775807 : i64
    %min = arith.constant -9223372036854775808 : i64
    %max128 = arith.extsi %max : i64 to i128
    %min128 = arith.extsi %min : i64 to i128
    %lo = arith.maxsi %v, %min128 : i128
    %c = arith.minsi %lo, %max128 : i128
    %r = arith.trunci %c : i128 to i64
    return %r : i64
  }

  func.func private @v3x_elem(%v: !llvm.ptr, %i: i64) -> i128 {
    %p = llvm.getelementptr %v[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %x = llvm.load %p : !llvm.ptr -> i64
    %w = arith.extsi %x : i64 to i128
    return %w : i128
  }

  // x * y - z * u in i128, clamped to i64.
  func.func private @v3x_det2(%x: i128, %y: i128, %z: i128, %u: i128) -> i64 {
    %xy = arith.muli %x, %y : i128
    %zu = arith.muli %z, %u : i128
    %d = arith.subi %xy, %zu : i128
    %r = func.call @v3x_clamp(%d) : (i128) -> i64
    return %r : i64
  }

  func.func @vec3_cross(%a: !llvm.ptr, %b: !llvm.ptr, %r: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %a0 = func.call @v3x_elem(%a, %c0) : (!llvm.ptr, i64) -> i128
    %a1 = func.call @v3x_elem(%a, %c1) : (!llvm.ptr, i64) -> i128
    %a2 = func.call @v3x_elem(%a, %c2) : (!llvm.ptr, i64) -> i128
    %b0 = func.call @v3x_elem(%b, %c0) : (!llvm.ptr, i64) -> i128
    %b1 = func.call @v3x_elem(%b, %c1) : (!llvm.ptr, i64) -> i128
    %b2 = func.call @v3x_elem(%b, %c2) : (!llvm.ptr, i64) -> i128
    %r0 = func.call @v3x_det2(%a1, %b2, %a2, %b1) : (i128, i128, i128, i128) -> i64
    %r1 = func.call @v3x_det2(%a2, %b0, %a0, %b2) : (i128, i128, i128, i128) -> i64
    %r2 = func.call @v3x_det2(%a0, %b1, %a1, %b0) : (i128, i128, i128, i128) -> i64
    %p1 = llvm.getelementptr %r[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %r[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %r0, %r : i64, !llvm.ptr
    llvm.store %r1, %p1 : i64, !llvm.ptr
    llvm.store %r2, %p2 : i64, !llvm.ptr
    return
  }
}
