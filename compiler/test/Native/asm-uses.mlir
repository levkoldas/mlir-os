// Symbols named only by native module assembly survive IR optimisation via
// @llvm.compiler.used.
// RUN: r0-opt %s --ring0-lower-native --convert-func-to-llvm --ring0-keep-asm-uses | FileCheck %s
// RUN: r0-opt %s --ring0-lower-native --convert-func-to-llvm --ring0-keep-asm-uses | mlir-translate --mlir-to-llvmir | opt -passes='internalize,default<O2>' -S | FileCheck %s --check-prefix=OPT

// CHECK-NOT: ring0.asm_uses
// CHECK-DAG: llvm.mlir.global external @r0_xsave_kind()
// CHECK-DAG: llvm.mlir.global external @r0_xsavec_size()
// CHECK: llvm.mlir.global appending @llvm.compiler.used() {addr_space = 0 : i32, section = "llvm.metadata"} : !llvm.array<5 x ptr>
// CHECK-DAG: llvm.mlir.addressof @handler
// CHECK-DAG: llvm.mlir.addressof @r0_xsave_kind
// CHECK-DAG: llvm.mlir.addressof @r0_xsavec_size
// CHECK-DAG: llvm.mlir.addressof @kmain
// CHECK-DAG: llvm.mlir.addressof @ap_entry
// OPT: @llvm.compiler.used = appending global [5 x ptr] [ptr @ap_entry, ptr @handler, ptr @kmain, ptr @r0_xsave_kind, ptr @r0_xsavec_size], section "llvm.metadata"
// OPT: define internal void @handler(
module {
  func.func @handler(%f: !llvm.ptr, %v: i64) attributes {native.interrupt_entry = [{first = 32 : i64, last = 32 : i64, ist = 0 : i64}]} {
    return
  }
  llvm.func @kmain(i64)
  llvm.func @ap_entry()
  native.boot_entry @kmain stack 4096
  native.ap_trampoline @ap_entry at 28672
}
