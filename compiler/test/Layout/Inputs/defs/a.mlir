module {
  layout.const @N = 3
  // offsets: tag 0, v 8 (aligned past i8), w 16, h 20 (i16 x 3 = 6), end 26 -> size 32
  layout.struct @inner expect_size 32 {
    layout.field @tag : i8
    layout.field @v : i64
    layout.field @w : i32
    layout.field @h : i16 count @N
  }
}
