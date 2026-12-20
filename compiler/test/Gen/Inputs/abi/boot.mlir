module attributes {ring0.source = "guest/boot.mlir"} {
  llvm.func @main() -> i64
  llvm.func @boot() {
    %r = llvm.call @main() : () -> i64
    llvm.return
  }
}
