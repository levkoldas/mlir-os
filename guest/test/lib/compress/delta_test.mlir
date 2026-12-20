// delta_scan test: base 1000 with deltas 5, -2, 7 expands to
// [1000, 1005, 1003, 1010]; the returned sum is 4018.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @delta_scan(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.mlir.global internal constant @delta_encoded("\E8\03\00\00\00\00\00\00\05\00\00\00\FE\FF\FF\FF\07\00\00\00")
  llvm.mlir.global internal constant @delta_expect(dense<[1000, 1005, 1003, 1010]> : tensor<4xi64>) : !llvm.array<4 x i64>
  llvm.mlir.global internal constant @delta_sum("\B2\0F\00\00\00\00\00\00")
  llvm.mlir.global internal constant @delta_ok("delta: ok\0A\00")
  llvm.mlir.global internal constant @delta_bad("delta: BAD\0A\00")

  func.func @test_delta() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail = arith.constant -1 : i64
    %okm = llvm.mlir.addressof @delta_ok : !llvm.ptr
    %badm = llvm.mlir.addressof @delta_bad : !llvm.ptr
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %z = arith.constant 0 : i32
    %enc = llvm.mlir.addressof @delta_encoded : !llvm.ptr
    %want = llvm.mlir.addressof @delta_expect : !llvm.ptr
    %want_sum = llvm.mlir.addressof @delta_sum : !llvm.ptr
    %vals = llvm.call @alloc_zeroed(%c40) : (i64) -> !llvm.ptr
    %sum = llvm.call @delta_scan(%enc, %c3, %vals) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %d1 = llvm.call @memcmp(%vals, %want, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %sum_buf = llvm.call @alloc_zeroed(%c8) : (i64) -> !llvm.ptr
    llvm.store %sum, %sum_buf : i64, !llvm.ptr
    %d2 = llvm.call @memcmp(%sum_buf, %want_sum, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %e1 = arith.cmpi eq, %d1, %z : i32
    %e2 = arith.cmpi eq, %d2, %z : i32
    %ok = arith.andi %e1, %e2 : i1
    %msg = arith.select %ok, %okm, %badm : !llvm.ptr
    llvm.call @puts(%msg) : (!llvm.ptr) -> ()
    %r = arith.select %ok, %c0, %fail : i64
    return %r : i64
  }
}
