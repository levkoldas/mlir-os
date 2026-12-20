module {
  func.func @two(%x: i64) -> i64 {
    %c = arith.constant 2 : i64
    %r = arith.muli %x, %c : i64
    return %r : i64
  }
}
