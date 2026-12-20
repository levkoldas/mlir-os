// mat3_det tests: identity 1, singular 0, diag(2, 3, 4) 24, and the
// overflow clamps: MAX^3 -> INT64_MAX, MIN * MAX^2 -> INT64_MIN,
// MIN^2 * MAX -> INT64_MAX.
module {
  llvm.func @mat3_det(!llvm.ptr) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.mlir.global internal constant @d3_ok("det3: ok\0A\00")
  llvm.mlir.global internal constant @d3_bad("det3: BAD\0A\00")
  llvm.mlir.global internal constant @d3_identity(dense<[1, 0, 0, 0, 1, 0, 0, 0, 1]> : tensor<9xi64>) {alignment = 64 : i64} : !llvm.array<9 x i64>
  llvm.mlir.global internal constant @d3_singular(dense<[1, 2, 3, 4, 5, 6, 7, 8, 9]> : tensor<9xi64>) {alignment = 64 : i64} : !llvm.array<9 x i64>
  llvm.mlir.global internal constant @d3_diagonal(dense<[2, 0, 0, 0, 3, 0, 0, 0, 4]> : tensor<9xi64>) {alignment = 64 : i64} : !llvm.array<9 x i64>
  llvm.mlir.global internal constant @d3_bigpos(dense<[9223372036854775807, 0, 0, 0, 9223372036854775807, 0, 0, 0, 9223372036854775807]> : tensor<9xi64>) {alignment = 64 : i64} : !llvm.array<9 x i64>
  llvm.mlir.global internal constant @d3_bigneg(dense<[-9223372036854775808, 0, 0, 0, 9223372036854775807, 0, 0, 0, 9223372036854775807]> : tensor<9xi64>) {alignment = 64 : i64} : !llvm.array<9 x i64>
  llvm.mlir.global internal constant @d3_bigpos2(dense<[-9223372036854775808, 0, 0, 0, -9223372036854775808, 0, 0, 0, 9223372036854775807]> : tensor<9xi64>) {alignment = 64 : i64} : !llvm.array<9 x i64>

  func.func @test_mat3det_known() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail = arith.constant -1 : i64
    %okm = llvm.mlir.addressof @d3_ok : !llvm.ptr
    %badm = llvm.mlir.addressof @d3_bad : !llvm.ptr
    %c1 = arith.constant 1 : i64
    %c24 = arith.constant 24 : i64
    %max = arith.constant 9223372036854775807 : i64
    %min = arith.constant -9223372036854775808 : i64
    %ident = llvm.mlir.addressof @d3_identity : !llvm.ptr
    %sing = llvm.mlir.addressof @d3_singular : !llvm.ptr
    %diag = llvm.mlir.addressof @d3_diagonal : !llvm.ptr
    %bigpos = llvm.mlir.addressof @d3_bigpos : !llvm.ptr
    %bigneg = llvm.mlir.addressof @d3_bigneg : !llvm.ptr
    %bigpos2 = llvm.mlir.addressof @d3_bigpos2 : !llvm.ptr
    %d1 = llvm.call @mat3_det(%ident) : (!llvm.ptr) -> i64
    %d2 = llvm.call @mat3_det(%sing) : (!llvm.ptr) -> i64
    %d3 = llvm.call @mat3_det(%diag) : (!llvm.ptr) -> i64
    %d4 = llvm.call @mat3_det(%bigpos) : (!llvm.ptr) -> i64
    %d5 = llvm.call @mat3_det(%bigneg) : (!llvm.ptr) -> i64
    %d6 = llvm.call @mat3_det(%bigpos2) : (!llvm.ptr) -> i64
    %e1 = arith.cmpi eq, %d1, %c1 : i64
    %e2 = arith.cmpi eq, %d2, %c0 : i64
    %e3 = arith.cmpi eq, %d3, %c24 : i64
    %e4 = arith.cmpi eq, %d4, %max : i64
    %e5 = arith.cmpi eq, %d5, %min : i64
    %e6 = arith.cmpi eq, %d6, %max : i64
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
