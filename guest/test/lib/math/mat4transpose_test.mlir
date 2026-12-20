// mat4_transpose test: transposing a copy of 1..16 (row-major) in place
// gives the known transpose.  Returns 0 or the number of the failed check.
module {
  func.func private @mat4_transpose(!llvm.ptr)
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.mlir.global internal constant @m4t_input(dense<[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]> : tensor<16xi64>) {alignment = 64 : i64} : !llvm.array<16 x i64>
  llvm.mlir.global internal constant @m4t_expect(dense<[1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 4, 8, 12, 16]> : tensor<16xi64>) {alignment = 64 : i64} : !llvm.array<16 x i64>

  func.func @test_mat4transpose_known() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %input = llvm.mlir.addressof @m4t_input : !llvm.ptr
    %want = llvm.mlir.addressof @m4t_expect : !llvm.ptr
    %m = llvm.alloca %c1 x !llvm.array<16 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    "llvm.intr.memcpy"(%m, %input, %c128) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @mat4_transpose(%m) : (!llvm.ptr) -> ()
    %same = func.call @t_memeq(%m, %want, %c128) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r = func.call @t_expect(%c0, %same, %c1) : (i64, i1, i64) -> i64
    return %r : i64
  }
}
