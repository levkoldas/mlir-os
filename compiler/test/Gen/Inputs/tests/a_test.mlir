module {
  llvm.func @test_b() -> i64 attributes {test.timeout_ms = 120000 : i64, test.pure, test.exclusive} {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
  llvm.func @helper_test_c() -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
}
