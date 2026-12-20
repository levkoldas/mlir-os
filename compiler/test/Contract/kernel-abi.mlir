// RUN: r0-opt %s --ring0-kernel-abi | FileCheck %s
// RUN: r0-opt %s --ring0-kernel-abi --convert-func-to-llvm | mlir-translate --mlir-to-llvmir | FileCheck %s --check-prefix=IR
// RUN: r0-opt %s --ring0-kernel-abi=max-frame=512 | FileCheck %s --check-prefix=BUDGET

// CHECK-LABEL: func.func private @helper
// CHECK-SAME: llvm.linkage = #llvm.linkage<internal>
// CHECK-SAME: llvm.passthrough = ["noredzone", "nounwind", ["probe-stack", "inline-asm"], ["ring0-max-frame", "8192"], ["frame-pointer", "all"]]
// BUDGET: llvm.passthrough = ["noredzone", "nounwind", ["probe-stack", "inline-asm"], ["ring0-max-frame", "512"], ["frame-pointer", "all"]]
func.func private @helper() {
  return
}
// CHECK-LABEL: func.func @public_fn
// CHECK-NOT: llvm.linkage
// CHECK-SAME: llvm.passthrough = ["no-builtins", "noredzone", "nounwind", ["probe-stack", "inline-asm"], ["ring0-max-frame", "8192"], ["frame-pointer", "all"]]
func.func @public_fn() attributes {llvm.passthrough = ["no-builtins"]} {
  return
}
// Declarations are untouched.
// CHECK: func.func private @decl()
// CHECK-NOT: noredzone
func.func private @decl()
// CHECK: llvm.func @llvm_fn() attributes {passthrough = ["noredzone", "nounwind", ["probe-stack", "inline-asm"], ["ring0-max-frame", "8192"], ["frame-pointer", "all"]]}
llvm.func @llvm_fn() {
  llvm.return
}

// IR: define internal void @helper() #[[A:[0-9]+]]
// IR: define void @public_fn() #[[B:[0-9]+]]
// IR: attributes #[[A]] = { noredzone nounwind "frame-pointer"="all" "probe-stack"="inline-asm" "ring0-max-frame"="8192" }
// IR: attributes #[[B]] = { noredzone nounwind "frame-pointer"="all" "no-builtins" "probe-stack"="inline-asm" "ring0-max-frame"="8192" }
