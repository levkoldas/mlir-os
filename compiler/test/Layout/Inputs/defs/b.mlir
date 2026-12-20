module {
  // flag 0, in 8 (inner align 8), arr 40 (2 x 32), p 104, f 112, end 116 -> 128 (align 64)
  layout.struct @outer align 64 expect_size 128 {
    layout.field @flag : i8
    layout.field @in : @inner
    layout.field @arr : @inner count 2
    layout.field @p : !llvm.ptr
    layout.field @f : f32
  }
}
