// The patched X86 backend (build/llvm-patches/0002) rejects a function whose
// final frame exceeds its "ring0-max-frame" budget (ring0-kernel-abi: 8 KiB
// by default); a function within budget compiles, and one larger than the
// 4 KiB guard page probes every page of its frame (stack-clash protection).
// RUN: r0-opt %s --ring0-kernel-abi --convert-func-to-llvm | mlir-translate --mlir-to-llvmir | not llc -mtriple=x86_64-unknown-none -o /dev/null 2>&1 | FileCheck %s
// RUN: r0-opt %s --ring0-kernel-abi=max-frame=65536 --convert-func-to-llvm | mlir-translate --mlir-to-llvmir | llc -mtriple=x86_64-unknown-none -o - | FileCheck %s --check-prefix=PROBE
// CHECK: stack frame size ({{[0-9]+}}) exceeds limit (8192) in function 'big'
// CHECK-NOT: function 'small'
// PROBE-LABEL: big:
// PROBE: subq $4096, %rsp
// PROBE: movq $0, (%rsp)
// PROBE: subq $4096, %rsp
// PROBE: movq $0, (%rsp)

func.func @big(%i: i64) -> i8 {
  %c = llvm.mlir.constant(32768 : i64) : i64
  %p = llvm.alloca %c x i8 : (i64) -> !llvm.ptr
  %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  %v = llvm.load volatile %q : !llvm.ptr -> i8
  return %v : i8
}

func.func @small(%i: i64) -> i8 {
  %c = llvm.mlir.constant(6000 : i64) : i64
  %p = llvm.alloca %c x i8 : (i64) -> !llvm.ptr
  %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  %v = llvm.load volatile %q : !llvm.ptr -> i8
  return %v : i8
}
