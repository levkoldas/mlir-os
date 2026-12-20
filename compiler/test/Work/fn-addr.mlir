// RUN: r0-opt %s --ring0-lower-work --convert-func-to-llvm --reconcile-unrealized-casts | FileCheck %s

func.func private @cb(%a: !llvm.ptr) -> i64
llvm.func @ext(i64)

// CHECK-LABEL: llvm.func @addrs
func.func @addrs() -> (!llvm.ptr, !llvm.ptr) {
  // CHECK-DAG: llvm.mlir.addressof @cb : !llvm.ptr
  // CHECK-DAG: llvm.mlir.addressof @ext : !llvm.ptr
  %a = work.fn_addr @cb
  %b = work.fn_addr @ext
  return %a, %b : !llvm.ptr, !llvm.ptr
}
