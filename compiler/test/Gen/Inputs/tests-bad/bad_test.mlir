module {
  func.func @test_args(%x: i64) -> i64 {
    return %x : i64
  }
  func.func @test_slow() -> i64 attributes {test.timeout_ms = 0 : i64} {
    %0 = arith.constant 0 : i64
    return %0 : i64
  }
  func.func @test_late() -> i64 attributes {test.timeout_ms = "1s"} {
    %0 = arith.constant 0 : i64
    return %0 : i64
  }
  func.func @test_shared() -> i64 attributes {test.exclusive = 1 : i64} {
    %0 = arith.constant 0 : i64
    return %0 : i64
  }
  func.func @test_impure() -> i64 attributes {test.pure = true} {
    %0 = arith.constant 0 : i64
    return %0 : i64
  }
  func.func private @test_hidden() -> i64 {
    %0 = arith.constant 0 : i64
    return %0 : i64
  }
}
