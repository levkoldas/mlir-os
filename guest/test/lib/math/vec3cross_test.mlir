// vec3_cross test: x cross y = z, and the homogeneous line through (2, 4)
// and (10, 6), (4, 6, 1) x (20, 12, 1) = (-6, 16, -72), as render/raster
// uses it.  Returns 0 or the number of the first failed check.
module {
  func.func private @vec3_cross(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.mlir.global internal constant @v3x_a(dense<[1, 0, 0, 4, 6, 1]> : tensor<6xi64>) {alignment = 32 : i64} : !llvm.array<6 x i64>
  llvm.mlir.global internal constant @v3x_b(dense<[0, 1, 0, 20, 12, 1]> : tensor<6xi64>) {alignment = 32 : i64} : !llvm.array<6 x i64>
  llvm.mlir.global internal constant @v3x_expect(dense<[0, 0, 1, -6, 16, -72]> : tensor<6xi64>) {alignment = 32 : i64} : !llvm.array<6 x i64>

  func.func @test_vec3cross_known() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c24 = arith.constant 24 : i64
    %a = llvm.mlir.addressof @v3x_a : !llvm.ptr
    %b = llvm.mlir.addressof @v3x_b : !llvm.ptr
    %want = llvm.mlir.addressof @v3x_expect : !llvm.ptr
    %prod = llvm.alloca %c2 x !llvm.array<3 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %a2 = llvm.getelementptr %a[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %b2 = llvm.getelementptr %b[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %prod[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %w2 = llvm.getelementptr %want[3] : (!llvm.ptr) -> !llvm.ptr, i64
    func.call @vec3_cross(%a, %b, %prod) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    func.call @vec3_cross(%a2, %b2, %p2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %s1 = func.call @t_memeq(%prod, %want, %c24) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %s2 = func.call @t_memeq(%p2, %w2, %c24) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e1 = func.call @t_expect(%c0, %s1, %c1) : (i64, i1, i64) -> i64
    %e2 = func.call @t_expect(%e1, %s2, %c2) : (i64, i1, i64) -> i64
    return %e2 : i64
  }
}
