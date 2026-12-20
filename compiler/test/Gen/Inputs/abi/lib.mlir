module attributes {ring0.source = "guest/lib.mlir"} {
  llvm.func @used(%a: i64) -> i64 {
    llvm.return %a : i64
  }
  llvm.func @only_test() {
    llvm.return
  }
  llvm.func @nobody() {
    llvm.return
  }
  llvm.func internal @local() {
    llvm.return
  }
  llvm.func linkonce_odr @helper() {
    llvm.return
  }
  llvm.mlir.global external constant @table(dense<[1, 2, 3]> : tensor<3xi64>) : !llvm.array<3 x i64>
  llvm.func @asm_user() attributes {} {
    llvm.return
  }
}
