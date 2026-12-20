module attributes {ring0.source = "guest/test/t.mlir"} {
  llvm.func @only_test()
  llvm.func @t() {
    llvm.call @only_test() : () -> ()
    llvm.return
  }
}
