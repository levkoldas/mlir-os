// RUN: r0-opt %s --ring0-guest-lowering="defs=%S/Inputs/layout" | mlir-translate --mlir-to-llvmir | FileCheck %s

// arith overflow flags reach LLVM IR through the whole guest pipeline
// (ring0-eqsat keeps an operation it does not rebuild, flags included; a
// term it rematerialises drops them, a refinement).
// CHECK-LABEL: define i64 @f(
// CHECK: add nuw nsw i64
// CHECK: mul nsw i64
// CHECK: shl nuw i64
// CHECK: sub nsw i64
func.func @f(%a: i64, %b: i64) -> i64 {
  %x = arith.addi %a, %b overflow<nsw, nuw> : i64
  %y = arith.muli %x, %b overflow<nsw> : i64
  %z = arith.shli %y, %a overflow<nuw> : i64
  %s = arith.subi %z, %a overflow<nsw> : i64
  return %s : i64
}
