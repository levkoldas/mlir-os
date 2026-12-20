// run-length aggregate tests on runs (2 x3, 5 x2, 9 x4): total 9, sum 52,
// 6 rows with value in [5, 10], row 5 holds 9 and row 0 holds 2.
module {
  llvm.func @puts(!llvm.ptr)
  llvm.func @run_pick(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @run_range_count(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @run_sum(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @run_total(!llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @ra_ok("runagg: ok\0A\00")
  llvm.mlir.global internal constant @ra_bad("runagg: BAD\0A\00")
  llvm.mlir.global internal constant @ra_vals(dense<[2, 5, 9]> : tensor<3xi64>) {alignment = 32 : i64} : !llvm.array<3 x i64>
  llvm.mlir.global internal constant @ra_counts(dense<[3, 2, 4]> : tensor<3xi64>) {alignment = 32 : i64} : !llvm.array<3 x i64>

  func.func @test_runagg() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail = arith.constant -1 : i64
    %okm = llvm.mlir.addressof @ra_ok : !llvm.ptr
    %badm = llvm.mlir.addressof @ra_bad : !llvm.ptr
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c52 = arith.constant 52 : i64
    %one = arith.constant 1 : i32
    %counts = llvm.mlir.addressof @ra_counts : !llvm.ptr
    %vals = llvm.mlir.addressof @ra_vals : !llvm.ptr
    %slot = llvm.alloca %one x i64 {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %total = llvm.call @run_total(%counts, %c3) : (!llvm.ptr, i64) -> i64
    %sum = llvm.call @run_sum(%vals, %counts, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %inrange = llvm.call @run_range_count(%vals, %counts, %c3, %c5, %c10) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %rc5 = llvm.call @run_pick(%vals, %counts, %c3, %c5, %slot) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %v5 = llvm.load %slot : !llvm.ptr -> i64
    %rc0 = llvm.call @run_pick(%vals, %counts, %c3, %c0, %slot) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %v0 = llvm.load %slot : !llvm.ptr -> i64
    %e1 = arith.cmpi eq, %total, %c9 : i64
    %e2 = arith.cmpi eq, %sum, %c52 : i64
    %e3 = arith.cmpi eq, %inrange, %c6 : i64
    %e4 = arith.cmpi eq, %rc5, %c0 : i64
    %e5 = arith.cmpi eq, %v5, %c9 : i64
    %e6 = arith.cmpi eq, %rc0, %c0 : i64
    %e7 = arith.cmpi eq, %v0, %c2 : i64
    %a1 = arith.andi %e1, %e2 : i1
    %a2 = arith.andi %a1, %e3 : i1
    %a3 = arith.andi %a2, %e4 : i1
    %a4 = arith.andi %a3, %e5 : i1
    %a5 = arith.andi %a4, %e6 : i1
    %ok = arith.andi %a5, %e7 : i1
    %msg = arith.select %ok, %okm, %badm : !llvm.ptr
    llvm.call @puts(%msg) : (!llvm.ptr) -> ()
    %r = arith.select %ok, %c0, %fail : i64
    return %r : i64
  }
}
