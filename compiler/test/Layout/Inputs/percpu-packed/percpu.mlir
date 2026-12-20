module {
  layout.const @MAX_CPUS = 4
  // packed: self 0, flag 8, count 9 (aligned to 1 only)
  layout.struct @percpu repr "packed" {
    layout.field @self : !llvm.ptr
    layout.field @flag : i8
    layout.field @count : i64
  }
}
