func.func @atomic(%p: !llvm.ptr) -> i64 {
  %v = layout.load %p, @pk::@b atomic acquire : !llvm.ptr -> i64
  return %v : i64
}
