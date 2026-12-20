// RUN: r0-opt %s --ring0-loop-hints | FileCheck %s
// RUN: r0-opt %s --ring0-loop-hints --convert-scf-to-cf --convert-cf-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts | mlir-translate --mlir-to-llvmir | FileCheck %s --check-prefix=IR
// RUN: r0-opt %s --ring0-loop-hints --convert-scf-to-cf --convert-cf-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts | mlir-translate --mlir-to-llvmir | opt -O2 -mcpu=x86-64-v3 -S | FileCheck %s --check-prefix=VEC

// CHECK-DAG: #[[V8:.*]] = #llvm.loop_vectorize<disable = false, width = 8 : i32>
// CHECK-DAG: #[[V4:.*]] = #llvm.loop_vectorize<disable = false, width = 4 : i32>
// CHECK-DAG: #[[V32:.*]] = #llvm.loop_vectorize<disable = false, width = 32 : i32>
// CHECK-DAG: #[[I8:.*]] = #llvm.loop_interleave<count = 8 : i32>
// CHECK-DAG: #[[SUM32:.*]] = #llvm.loop_annotation<vectorize = #[[V8]], interleave = #[[I8]]>
// CHECK-DAG: #[[SUM64:.*]] = #llvm.loop_annotation<vectorize = #[[V4]], interleave = #[[I8]]>
// CHECK-DAG: #[[COPY:.*]] = #llvm.loop_annotation<vectorize = #[[V32]]>

// An f32 sum: 8 lanes, 8 accumulators; the explicit width lets the
// vectorizer reassociate it.
// CHECK-LABEL: func.func @sum_f32
// CHECK: } {loop_annotation = #[[SUM32]]}
// IR-LABEL: define float @sum_f32
// IR: br label %{{.*}}, !llvm.loop ![[L:[0-9]+]]
// VEC-LABEL: define float @sum_f32
// VEC: fadd <8 x float>
func.func @sum_f32(%p: !llvm.ptr, %n: i64) -> f32 {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %z = arith.constant 0.0 : f32
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %z) -> (f32) : i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %x = llvm.load %q : !llvm.ptr -> f32
    %a1 = arith.addf %a, %x : f32
    scf.yield %a1 : f32
  } {ring0.vectorize}
  return %r : f32
}

// The same loop unmarked stays scalar: no reassociation without consent.
// CHECK-LABEL: func.func @sum_plain
// CHECK-NOT: loop_annotation
// VEC-LABEL: define float @sum_plain
// VEC-NOT: <8 x float>
// VEC: ret float
func.func @sum_plain(%p: !llvm.ptr, %n: i64) -> f32 {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %z = arith.constant 0.0 : f32
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %z) -> (f32) : i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %x = llvm.load %q : !llvm.ptr -> f32
    %a1 = arith.addf %a, %x : f32
    scf.yield %a1 : f32
  }
  return %r : f32
}

// An f64 dot product: 4 lanes (the widest scalar), 8 accumulators.
// CHECK-LABEL: func.func @dot_f64
// CHECK: } {loop_annotation = #[[SUM64]]}
func.func @dot_f64(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> f64 {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %z = arith.constant 0.0 : f64
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%s = %z) -> (f64) : i64 {
    %pa = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %pb = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %x = llvm.load %pa : !llvm.ptr -> f64
    %y = llvm.load %pb : !llvm.ptr -> f64
    %p = arith.mulf %x, %y : f64
    %s1 = arith.addf %s, %p : f64
    scf.yield %s1 : f64
  } {ring0.vectorize}
  return %r : f64
}

// A byte loop without a reduction: 32 lanes, interleave left to LLVM.
// CHECK-LABEL: func.func @copy_u8
// CHECK: } {loop_annotation = #[[COPY]]}
// IR: ![[L]] = distinct !{![[L]], ![[E:[0-9]+]], ![[W:[0-9]+]], ![[IC:[0-9]+]]}
// IR: ![[E]] = !{!"llvm.loop.vectorize.enable", i1 true}
// IR: ![[W]] = !{!"llvm.loop.vectorize.width", i32 8}
// IR: ![[IC]] = !{!"llvm.loop.interleave.count", i32 8}
func.func @copy_u8(%d: !llvm.ptr, %s: !llvm.ptr, %n: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  scf.for %i = %c0 to %n step %c1 : i64 {
    %ps = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %pd = llvm.getelementptr %d[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x = llvm.load %ps : !llvm.ptr -> i8
    llvm.store %x, %pd : i8, !llvm.ptr
  } {ring0.vectorize}
  return
}
