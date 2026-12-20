// RUN: r0-opt %s --ring0-lower-span -split-input-file -verify-diagnostics | FileCheck %s

// One element: one plain @sg on the stack, no count, no call.
// CHECK-LABEL: func.func @single
// CHECK: %[[SZ:.*]] = layout.size @sg
// CHECK: %[[E:.*]] = llvm.alloca %[[SZ]] x i8
// CHECK: layout.store %{{.*}}, %[[E]], @sg::@addr
// CHECK: layout.store %arg1, %[[E]], @sg::@len
// CHECK-NOT: llvm.alloca
// CHECK: return %[[E]], %c1
func.func @single(%a: !llvm.ptr, %l: i64) -> (!llvm.ptr, i64) {
  %s0 = io.sg_new : !io.sg<1>
  %s1 = io.sg_push %s0, %a, %l : !io.sg<1>
  %p = io.sg_data %s1 : !io.sg<1>
  %n = io.sg_len %s1 : !io.sg<1>
  return %p, %n : !llvm.ptr, i64
}

// -----

// Pushes in the branches of scf.if (each branch consumes the span once) and
// no loop: three push sites run at most once each, so three elements
// provably suffice.  Each push stores element n and n + 1 into the count;
// the data is the array: no call, no capacity check.
// CHECK-LABEL: func.func @bounded
// CHECK: %[[EL:.*]] = llvm.alloca %{{.*}} x i8
// CHECK: %[[H:.*]] = llvm.alloca %{{.*}} x i64
// CHECK: llvm.store %{{.*}}, %[[H]] : i64, !llvm.ptr
// CHECK: scf.if %arg3 -> (!llvm.ptr)
// CHECK: %[[N:.*]] = llvm.load %[[H]] : !llvm.ptr -> i64
// CHECK: arith.muli %[[N]]
// CHECK: layout.store %{{.*}}, @sg::@addr
// CHECK: scf.yield %[[H]] : !llvm.ptr
// CHECK: } else {
// CHECK: scf.yield %[[H]] : !llvm.ptr
// CHECK: llvm.store %{{.*}}, %[[R:.*]] : i64, !llvm.ptr
// CHECK: %[[C:.*]] = llvm.load %[[R]] : !llvm.ptr -> i64
// CHECK: return %[[EL]], %[[C]]
// CHECK-NOT: llvm.call
func.func @bounded(%a: !llvm.ptr, %l: i64, %b: !llvm.ptr, %has: i1) -> (!llvm.ptr, i64) {
  %s0 = io.sg_new : !io.sg<3>
  %s1 = io.sg_push %s0, %a, %l : !io.sg<3>
  %s2 = scf.if %has -> (!io.sg<3>) {
    %t = io.sg_push %s1, %b, %l : !io.sg<3>
    scf.yield %t : !io.sg<3>
  } else {
    scf.yield %s1 : !io.sg<3>
  }
  %s3 = io.sg_push %s2, %a, %l : !io.sg<3>
  %p = io.sg_data %s3 : !io.sg<3>
  %n = io.sg_len %s3 : !io.sg<3>
  return %p, %n : !llvm.ptr, i64
}

// -----

func.func @over(%a: !llvm.ptr, %l: i64, %has: i1) -> i64 {
  // expected-error@+1 {{span has 3 push sites but room for 2 elements}}
  %s0 = io.sg_new : !io.sg<2>
  %s1 = io.sg_push %s0, %a, %l : !io.sg<2>
  %s2 = scf.if %has -> (!io.sg<2>) {
    %t = io.sg_push %s1, %a, %l : !io.sg<2>
    scf.yield %t : !io.sg<2>
  } else {
    scf.yield %s1 : !io.sg<2>
  }
  %s3 = io.sg_push %s2, %a, %l : !io.sg<2>
  %n = io.sg_len %s3 : !io.sg<2>
  return %n : i64
}

// -----

func.func @carried(%a: !llvm.ptr, %l: i64, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %s0 = io.sg_new : !io.sg<2>
  // expected-error@+1 {{may not take an !io.sg span (spans flow only through io.sg_* ops and scf.if)}}
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%s = %s0) -> (!io.sg<2>) {
    %t = io.sg_push %s, %a, %l : !io.sg<2>
    scf.yield %t : !io.sg<2>
  }
  return
}

// -----

func.func @stale(%a: !llvm.ptr, %l: i64) -> i64 {
  %s0 = io.sg_new : !io.sg<2>
  %s1 = io.sg_push %s0, %a, %l : !io.sg<2>
  %s2 = io.sg_push %s1, %a, %l : !io.sg<2>
  // expected-error@+1 {{reads a span after it was consumed}}
  %n = io.sg_len %s1 : !io.sg<2>
  return %n : i64
}

// -----

func.func @loop_consume(%a: !llvm.ptr, %l: i64, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %s0 = io.sg_new : !io.sg<2>
  scf.for %i = %c0 to %n step %c1 {
    // expected-error@+1 {{consumes a span inside a region that may run more than once}}
    %s1 = io.sg_push %s0, %a, %l : !io.sg<2>
  }
  return
}
