// RUN: r0-opt %s --ring0-lower-sync | FileCheck %s
// RUN: r0-opt %s --ring0-lower-sync --mlir-pass-statistics 2>&1 | FileCheck %s --check-prefix=STAT

// STAT: (S) 7 batched

llvm.func @use(!llvm.ptr)

// Adjacent retirements of one domain and function in a block: one call
// with all their nodes, at the last of them.
// CHECK-LABEL: func.func @adjacent
// CHECK: %[[TWO:.*]] = arith.constant 2 : i64
// CHECK: %[[BUF:.*]] = llvm.alloca %[[TWO]] x !llvm.ptr
// CHECK: llvm.atomicrmw sub
// CHECK: %[[E0:.*]] = llvm.getelementptr %[[BUF]][0]
// CHECK: llvm.store %arg1, %[[E0]]
// CHECK: %[[E1:.*]] = llvm.getelementptr %[[BUF]][1]
// CHECK: llvm.store %arg2, %[[E1]]
// CHECK: %[[N:.*]] = arith.constant 2 : i64
// CHECK: llvm.call @cr_retire(%arg0, %[[BUF]], %[[N]], %arg3)
// CHECK-NOT: cr_retire
func.func @adjacent(%d: !llvm.ptr, %a: !llvm.ptr, %b: !llvm.ptr, %fn: !llvm.ptr, %cnt: !llvm.ptr) {
  %c1 = arith.constant 1 : i64
  sync.retire crystal(%d) %a fn %fn
  %o = llvm.atomicrmw sub %cnt, %c1 monotonic : !llvm.ptr, i64
  sync.retire crystal(%d) %b fn %fn
  return
}

// A call between them may observe reclamation: two calls.
// CHECK-LABEL: func.func @separated
// CHECK: llvm.call @cr_retire
// CHECK: llvm.call @use
// CHECK: llvm.call @cr_retire
func.func @separated(%d: !llvm.ptr, %a: !llvm.ptr, %b: !llvm.ptr, %fn: !llvm.ptr) {
  sync.retire crystal(%d) %a fn %fn
  llvm.call @use(%a) : (!llvm.ptr) -> ()
  sync.retire crystal(%d) %b fn %fn
  return
}

// Another domain or function is another batch.
// CHECK-LABEL: func.func @two_domains
// CHECK: llvm.call @cr_retire(%arg0, %{{.*}}, %[[N0:.*]], %arg3)
// CHECK: llvm.call @cr_retire(%arg1, %{{.*}}, %[[N1:.*]], %arg3)
func.func @two_domains(%d: !llvm.ptr, %e: !llvm.ptr, %a: !llvm.ptr, %fn: !llvm.ptr) {
  sync.retire crystal(%d) %a fn %fn
  sync.retire crystal(%e) %a fn %fn
  sync.retire crystal(%d) %a fn %fn
  sync.retire crystal(%e) %a fn %fn
  return
}

// A retirement in a loop appends to a 16-entry stack buffer sent when full
// and after the loop.
// CHECK-LABEL: func.func @chain
// CHECK-DAG: %[[CAP:.*]] = arith.constant 16 : i64
// CHECK-DAG: %[[ONE:.*]] = arith.constant 1 : i64
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : i64
// CHECK: %[[BUF:.*]] = llvm.alloca %[[CAP]] x !llvm.ptr
// CHECK: %[[CNT:.*]] = llvm.alloca %[[ONE]] x i64
// CHECK: llvm.store %[[ZERO]], %[[CNT]]
// CHECK: scf.while
// CHECK: } do {
// CHECK: %[[I:.*]] = llvm.load %[[CNT]]
// CHECK: %[[E:.*]] = llvm.getelementptr %[[BUF]][%[[I]]]
// CHECK: llvm.store %{{.*}}, %[[E]]
// CHECK: %[[I1:.*]] = arith.addi %[[I]], %[[ONE]]
// CHECK: %[[FULL:.*]] = arith.cmpi eq, %[[I1]], %[[CAP]]
// CHECK: scf.if %[[FULL]] {
// CHECK: llvm.call @cr_retire(%arg0, %[[BUF]], %[[CAP]], %arg2)
// CHECK: llvm.store %[[ZERO]], %[[CNT]]
// CHECK: } else {
// CHECK: llvm.store %[[I1]], %[[CNT]]
// CHECK: }
// CHECK: scf.yield
// CHECK: }
// CHECK: %[[K:.*]] = llvm.load %[[CNT]]
// CHECK: %[[SOME:.*]] = arith.cmpi ne, %[[K]], %[[ZERO]]
// CHECK: scf.if %[[SOME]] {
// CHECK: llvm.call @cr_retire(%arg0, %[[BUF]], %[[K]], %arg2)
func.func @chain(%d: !llvm.ptr, %from: !llvm.ptr, %fn: !llvm.ptr, %to: !llvm.ptr) {
  %e = scf.while (%n = %from) : (!llvm.ptr) -> !llvm.ptr {
    %more = llvm.icmp "ne" %n, %to : !llvm.ptr
    scf.condition(%more) %n : !llvm.ptr
  } do {
  ^bb0(%n: !llvm.ptr):
    %nx = llvm.load %n atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    sync.retire crystal(%d) %n fn %fn
    scf.yield %nx : !llvm.ptr
  }
  return
}

// A loop that suspends, or whose domain varies, retires one at a time.
// CHECK-LABEL: func.func @not_buffered
// CHECK: scf.for
// CHECK: work.yield
// CHECK: llvm.call @cr_retire(%arg0, %{{.*}}, %[[N:.*]], %arg2)
// CHECK: scf.for
// CHECK: llvm.load
// CHECK: llvm.call @cr_retire(%{{.*}}, %{{.*}}, %{{.*}}, %arg2)
func.func @not_buffered(%d: !llvm.ptr, %a: !llvm.ptr, %fn: !llvm.ptr, %n: index, %doms: !llvm.ptr) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    work.yield
    sync.retire crystal(%d) %a fn %fn
  }
  scf.for %i = %c0 to %n step %c1 {
    %di = llvm.load %doms : !llvm.ptr -> !llvm.ptr
    sync.retire crystal(%di) %a fn %fn
  }
  return
}
