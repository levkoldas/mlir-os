// RUN: r0-opt %s | r0-opt | FileCheck %s

// CHECK-LABEL: func.func @hazard
// CHECK: %[[R:.*]] = sync.acquire hazard
// CHECK: sync.protect hazard %[[R]][%{{.*}}], %{{.*}}
// CHECK: sync.clear hazard %[[R]][%{{.*}}]
// CHECK: sync.release hazard %[[R]]
// CHECK: sync.retire hazard %{{.*}} object %{{.*}} fn %{{.*}}
func.func @hazard(%src: !llvm.ptr, %obj: !llvm.ptr, %node: !llvm.ptr, %fn: !llvm.ptr) -> !llvm.ptr {
  %c0 = arith.constant 0 : i64
  %r = sync.acquire hazard
  %p = sync.protect hazard %r[%c0], %src
  sync.clear hazard %r[%c0]
  sync.release hazard %r
  sync.retire hazard %node object %obj fn %fn
  return %p : !llvm.ptr
}

// CHECK-LABEL: func.func @crystal
// CHECK: %[[R:.*]] = sync.acquire crystal(%[[D:.*]])
// CHECK: sync.protect crystal(%[[D]]) %[[R]][%{{.*}}], %{{.*}}
// CHECK: sync.dup crystal(%[[D]]) %[[R]][%{{.*}}] to [%{{.*}}]
// CHECK: sync.release crystal(%[[D]]) %[[R]]
// CHECK: sync.retire crystal(%[[D]]) %{{.*}} fn %{{.*}}
func.func @crystal(%d: !llvm.ptr, %src: !llvm.ptr, %node: !llvm.ptr, %fn: !llvm.ptr) -> !llvm.ptr {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %r = sync.acquire crystal(%d)
  %p = sync.protect crystal(%d) %r[%c0], %src
  sync.dup crystal(%d) %r[%c0] to [%c1]
  sync.release crystal(%d) %r
  sync.retire crystal(%d) %node fn %fn
  return %p : !llvm.ptr
}
