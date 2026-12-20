// An MMIO read whose value feeds a shift stays one plain `movl` from the
// register address even on x86-64-v3, where a folded volatile load would
// become a VEX `shrx` with a memory operand, which KVM cannot emulate on a
// trapped MMIO page (ring0-lower-native, MmioLoadOp).
// RUN: r0-opt %s --ring0-lower-native --convert-func-to-llvm | mlir-translate --mlir-to-llvmir | llc -O2 -mtriple=x86_64-unknown-none -mcpu=x86-64-v3 -o - | FileCheck %s

// CHECK-LABEL: field:
// CHECK: movl (%rdi), %[[R:[a-z0-9]+]]
// CHECK-NOT: shrxl {{.*}}(%
// CHECK: shrx
module {
  llvm.func @field(%a: !llvm.ptr, %s: i32) -> i32 {
    %v = native.mmio_load %a : i32
    %r = llvm.lshr %v, %s : i32
    llvm.return %r : i32
  }
}
