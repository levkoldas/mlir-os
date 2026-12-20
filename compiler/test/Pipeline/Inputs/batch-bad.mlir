module {
  func.func @bad(%p: !llvm.ptr) -> i64 {
    %v = layout.load %p, @rec::@nope : !llvm.ptr -> i64
    return %v : i64
  }
}
