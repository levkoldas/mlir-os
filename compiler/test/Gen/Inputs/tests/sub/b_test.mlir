module {
  func.func @test_a() -> i64 attributes {test.cases = "net,smp", test.exclusive} {
    %0 = arith.constant 0 : i64
    return %0 : i64
  }
}
