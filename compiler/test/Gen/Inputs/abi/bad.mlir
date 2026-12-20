module attributes {ring0.source = "guest/bad.mlir"} {
  llvm.func @used(i32) -> i64
  llvm.func @missing()
  llvm.func @nobody() {
    llvm.return
  }
  llvm.mlir.global external constant @table() : !llvm.array<0 x i32>
}
