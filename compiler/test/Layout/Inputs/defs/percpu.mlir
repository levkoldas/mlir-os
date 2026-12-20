module {
  layout.const @MAX_CPUS = 4
  // self 0, count 8, node 16, buf 24 (16 bytes) -> 40, align 64 -> 64
  layout.struct @percpu align 64 expect_size 64 {
    layout.field @self : !llvm.ptr
    layout.field @count : i64
    layout.field @node : i64
    layout.field @buf : i8 count 16
  }
}
