// Wide shifts in minsize code (build/llvm-patches/0003): on a freestanding
// target the X86 backend expands them inline; the kernel links no compiler
// runtime, so a call to __lshrti3 would not link.  Hot/cold splitting marks
// the regions it outlines minsize.
// RUN: mlir-translate --mlir-to-llvmir %s | llc -O2 -mtriple=x86_64-unknown-none | FileCheck %s
// RUN: mlir-translate --mlir-to-llvmir %s | llc -O2 -mtriple=x86_64-unknown-linux-gnu | FileCheck %s --check-prefix=HOSTED

// CHECK-LABEL: shr128:
// CHECK-NOT: call
// CHECK: shrdq
// HOSTED-LABEL: shr128:
// HOSTED: __lshrti3
module {
  llvm.func @shr128(%x: i128, %n: i128) -> i128 attributes {passthrough = ["minsize", "optsize"]} {
    %r = llvm.lshr %x, %n : i128
    llvm.return %r : i128
  }
}
