module attributes {ring0.source = "guest/app.mlir", llvm.module_asm = ["asm_entry:", "ret"]} {
  llvm.func @used(i64) -> i64
  llvm.func linkonce_odr @helper() {
    llvm.return
  }
  llvm.mlir.global external constant @table() : !llvm.array<0 x i64>
  llvm.func @asm_entry()
  llvm.func @__start_r0_isr()
  llvm.func @image_end()
  llvm.func @llvm.x86.rdtsc() -> i64
  llvm.func @main() -> i64 {
    %c = llvm.mlir.constant(1 : i64) : i64
    %r = llvm.call @used(%c) : (i64) -> i64
    llvm.call @helper() : () -> ()
    llvm.return %r : i64
  }
}
