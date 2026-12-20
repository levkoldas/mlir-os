// media/codec/rgb565: R5G6B5 expansion of pure red, green, blue, black and
// white, and X1R5G5B5 expansion of red, green and blue with the X bit set.
// Returns 0 or the number of the first failed check.
module {
  llvm.func @rgb565_to_rgba(i16) -> i64
  llvm.func @rgb555_to_rgba(i16) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  func.func @test_rgb565() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %red = arith.constant -2048 : i16
    %green = arith.constant 2016 : i16
    %blue = arith.constant 31 : i16
    %black = arith.constant 0 : i16
    %white = arith.constant -1 : i16
    %v1 = llvm.call @rgb565_to_rgba(%red) : (i16) -> i64
    %w1 = arith.constant 4278190335 : i64
    %k1 = arith.constant 1 : i64
    %a1 = func.call @t_expect_eq(%c0, %v1, %w1, %k1) : (i64, i64, i64, i64) -> i64
    %v2 = llvm.call @rgb565_to_rgba(%green) : (i16) -> i64
    %w2 = arith.constant 16711935 : i64
    %k2 = arith.constant 2 : i64
    %a2 = func.call @t_expect_eq(%a1, %v2, %w2, %k2) : (i64, i64, i64, i64) -> i64
    %v3 = llvm.call @rgb565_to_rgba(%blue) : (i16) -> i64
    %w3 = arith.constant 65535 : i64
    %k3 = arith.constant 3 : i64
    %a3 = func.call @t_expect_eq(%a2, %v3, %w3, %k3) : (i64, i64, i64, i64) -> i64
    %v4 = llvm.call @rgb565_to_rgba(%black) : (i16) -> i64
    %w4 = arith.constant 255 : i64
    %k4 = arith.constant 4 : i64
    %a4 = func.call @t_expect_eq(%a3, %v4, %w4, %k4) : (i64, i64, i64, i64) -> i64
    %v5 = llvm.call @rgb565_to_rgba(%white) : (i16) -> i64
    %w5 = arith.constant 4294967295 : i64
    %k5 = arith.constant 5 : i64
    %a5 = func.call @t_expect_eq(%a4, %v5, %w5, %k5) : (i64, i64, i64, i64) -> i64
    // X1R5G5B5 with bit 15 set: 0xFC00 red, 0x83E0 green, 0x801F blue.
    %xr = arith.constant -1024 : i16
    %xg = arith.constant -31776 : i16
    %xb = arith.constant -32737 : i16
    %v6 = llvm.call @rgb555_to_rgba(%xr) : (i16) -> i64
    %k6 = arith.constant 6 : i64
    %a6 = func.call @t_expect_eq(%a5, %v6, %w1, %k6) : (i64, i64, i64, i64) -> i64
    %v7 = llvm.call @rgb555_to_rgba(%xg) : (i16) -> i64
    %k7 = arith.constant 7 : i64
    %a7 = func.call @t_expect_eq(%a6, %v7, %w2, %k7) : (i64, i64, i64, i64) -> i64
    %v8 = llvm.call @rgb555_to_rgba(%xb) : (i16) -> i64
    %k8 = arith.constant 8 : i64
    %a8 = func.call @t_expect_eq(%a7, %v8, %w3, %k8) : (i64, i64, i64, i64) -> i64
    return %a8 : i64
  }
}
