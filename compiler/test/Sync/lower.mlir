// RUN: r0-opt %s -split-input-file --ring0-lower-sync | FileCheck %s

// Hazard pointers: one global domain.
// CHECK-LABEL: func.func @hazard
// CHECK: %[[R:.*]] = llvm.call @hp_acquire() : () -> !llvm.ptr
// CHECK: %[[P:.*]] = llvm.call @hp_protect(%[[R]], %[[S:.*]], %arg0) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
// CHECK: llvm.load %[[P]]
// CHECK: llvm.call @hp_clear(%[[R]], %[[S]]) : (!llvm.ptr, i64) -> ()
// CHECK: llvm.call @hp_release(%[[R]]) : (!llvm.ptr) -> ()
// CHECK: llvm.call @hp_retire(%arg1, %arg2, %arg3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
func.func @hazard(%src: !llvm.ptr, %obj: !llvm.ptr, %node: !llvm.ptr, %fn: !llvm.ptr) -> i64 {
  %c0 = arith.constant 0 : i64
  %r = sync.acquire hazard
  %p = sync.protect hazard %r[%c0], %src
  %v = llvm.load %p : !llvm.ptr -> i64
  sync.clear hazard %r[%c0]
  sync.release hazard %r
  sync.retire hazard %node object %obj fn %fn
  return %v : i64
}

// Crystalline: the domain is the first argument; a single retirement
// passes a one-entry buffer from the entry block.
// CHECK-LABEL: func.func @crystal
// CHECK: %[[ONE:.*]] = arith.constant 1 : i64
// CHECK: %[[BUF:.*]] = llvm.alloca %[[ONE]] x !llvm.ptr {alignment = 8 : i64}
// CHECK: %[[R:.*]] = llvm.call @cr_acquire(%arg0) : (!llvm.ptr) -> !llvm.ptr
// CHECK: %[[P:.*]] = llvm.call @cr_protect(%arg0, %[[R]], %[[S0:.*]], %arg1) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
// CHECK: llvm.call @cr_dup(%arg0, %[[R]], %[[S0]], %[[S1:.*]]) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
// CHECK: llvm.call @cr_release(%arg0, %[[R]]) : (!llvm.ptr, !llvm.ptr) -> ()
// CHECK: %[[E:.*]] = llvm.getelementptr %[[BUF]][0]
// CHECK: llvm.store %arg2, %[[E]]
// CHECK: %[[N:.*]] = arith.constant 1 : i64
// CHECK: llvm.call @cr_retire(%arg0, %[[BUF]], %[[N]], %arg3) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
func.func @crystal(%d: !llvm.ptr, %src: !llvm.ptr, %node: !llvm.ptr, %fn: !llvm.ptr) -> i64 {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %r = sync.acquire crystal(%d)
  %p = sync.protect crystal(%d) %r[%c0], %src
  sync.dup crystal(%d) %r[%c0] to [%c1]
  %v = llvm.load %p : !llvm.ptr -> i64
  sync.release crystal(%d) %r
  sync.retire crystal(%d) %node fn %fn
  return %v : i64
}

// -----

// A module that defines the runtime function calls it directly.
// CHECK-LABEL: func.func @own_runtime
// CHECK: call @hp_acquire() : () -> !llvm.ptr
// CHECK-NOT: llvm.func @hp_acquire
func.func @hp_acquire() -> !llvm.ptr {
  %z = llvm.mlir.zero : !llvm.ptr
  return %z : !llvm.ptr
}
func.func @own_runtime() -> !llvm.ptr {
  %r = sync.acquire hazard
  return %r : !llvm.ptr
}
