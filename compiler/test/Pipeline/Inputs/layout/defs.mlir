module {
  layout.const @MAX_CPUS = 2
  layout.struct @percpu expect_size 16 {
    layout.field @self : !llvm.ptr
    layout.field @count : i64
  }
  layout.struct @rec {
    layout.field @a : i32
    layout.field @b : i64
  }
}
