// lowerbound tests: first index >= key in a sorted vector with duplicates,
// past-the-end and empty-vector cases.
module {
  llvm.func @lb_lower(!llvm.ptr, i64, i64) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.mlir.global internal constant @lb_ok("lbnd: ok\0A\00")
  llvm.mlir.global internal constant @lb_bad("lbnd: BAD\0A\00")
  llvm.mlir.global internal constant @lb_vec(dense<[1, 3, 3, 5, 7, 9, 11, 13]> : tensor<8xi64>) {alignment = 64 : i64} : !llvm.array<8 x i64>

  func.func @test_lowerbound_lb() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c14 = arith.constant 14 : i64
    %cm1 = arith.constant -1 : i64
    %vec = llvm.mlir.addressof @lb_vec : !llvm.ptr
    %i0 = llvm.call @lb_lower(%vec, %c8, %c3) : (!llvm.ptr, i64, i64) -> i64
    %i1 = llvm.call @lb_lower(%vec, %c8, %c4) : (!llvm.ptr, i64, i64) -> i64
    %i2 = llvm.call @lb_lower(%vec, %c8, %c14) : (!llvm.ptr, i64, i64) -> i64
    %i3 = llvm.call @lb_lower(%vec, %c0, %c3) : (!llvm.ptr, i64, i64) -> i64
    %ok0 = arith.cmpi eq, %i0, %c1 : i64
    %ok1 = arith.cmpi eq, %i1, %c3 : i64
    %ok2 = arith.cmpi eq, %i2, %c8 : i64
    %ok3 = arith.cmpi eq, %i3, %c0 : i64
    %all1 = arith.andi %ok0, %ok1 : i1
    %all2 = arith.andi %all1, %ok2 : i1
    %all3 = arith.andi %all2, %ok3 : i1
    %res = scf.if %all3 -> (i64) {
      %msg = llvm.mlir.addressof @lb_ok : !llvm.ptr
      llvm.call @puts(%msg) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %msg = llvm.mlir.addressof @lb_bad : !llvm.ptr
      llvm.call @puts(%msg) : (!llvm.ptr) -> ()
      scf.yield %cm1 : i64
    }
    return %res : i64
  }
}
