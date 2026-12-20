// integral_image / integral_rect_sum tests on a 3x3 image of ones: the
// table, the 2x2 sum over [1, 2] x [1, 2], the single cell (0, 0), a
// rectangle clamped to the corner (2, 2), and an empty rectangle (x0 > x1).
module {
  llvm.func @integral_image(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @integral_rect_sum(!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.mlir.global internal constant @intg_ok("integral: ok\0A\00")
  llvm.mlir.global internal constant @intg_bad("integral: BAD\0A\00")
  llvm.mlir.global internal constant @intg_in("\01\01\01\01\01\01\01\01\01") {alignment = 16 : i64}
  llvm.mlir.global internal constant @intg_expect(dense<[1, 2, 3, 2, 4, 6, 3, 6, 9]> : tensor<9xi64>) {alignment = 64 : i64} : !llvm.array<9 x i64>

  func.func @test_integral_rect() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail = arith.constant -1 : i64
    %okm = llvm.mlir.addressof @intg_ok : !llvm.ptr
    %badm = llvm.mlir.addressof @intg_bad : !llvm.ptr
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c72 = arith.constant 72 : i64
    %z = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %img = llvm.mlir.addressof @intg_in : !llvm.ptr
    %want = llvm.mlir.addressof @intg_expect : !llvm.ptr
    %ii = llvm.alloca %one x !llvm.array<9 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %rc = llvm.call @integral_image(%img, %ii, %c3, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %d = llvm.call @memcmp(%ii, %want, %c72) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %s22 = llvm.call @integral_rect_sum(%ii, %c3, %c3, %c1, %c1, %c2, %c2) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %s00 = llvm.call @integral_rect_sum(%ii, %c3, %c3, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %sclamp = llvm.call @integral_rect_sum(%ii, %c3, %c3, %c2, %c2, %c5, %c5) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %sempty = llvm.call @integral_rect_sum(%ii, %c3, %c3, %c2, %c0, %c1, %c2) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %e1 = arith.cmpi eq, %rc, %c0 : i64
    %e2 = arith.cmpi eq, %d, %z : i32
    %e3 = arith.cmpi eq, %s22, %c4 : i64
    %e4 = arith.cmpi eq, %s00, %c1 : i64
    %e5 = arith.cmpi eq, %sclamp, %c1 : i64
    %e6 = arith.cmpi eq, %sempty, %c0 : i64
    %a1 = arith.andi %e1, %e2 : i1
    %a2 = arith.andi %a1, %e3 : i1
    %a3 = arith.andi %a2, %e4 : i1
    %a4 = arith.andi %a3, %e5 : i1
    %ok = arith.andi %a4, %e6 : i1
    %msg = arith.select %ok, %okm, %badm : !llvm.ptr
    llvm.call @puts(%msg) : (!llvm.ptr) -> ()
    %r = arith.select %ok, %c0, %fail : i64
    return %r : i64
  }
}
