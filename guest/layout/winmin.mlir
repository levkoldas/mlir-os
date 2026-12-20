// Windowed running-minimum filter state (lib/algo/slidmax.mlir).
module {
  layout.struct @winmin_sample expect_size 16 {
    layout.field @t : i64
    layout.field @v : i64
  }
  // s[0] best, s[1] second best, s[2] third best; times non-decreasing.
  layout.struct @winmin expect_size 48 {
    layout.field @s : @winmin_sample count 3
  }
}
