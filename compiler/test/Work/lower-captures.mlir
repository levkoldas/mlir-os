// RUN: r0-opt %s --ring0-lower-work | FileCheck %s
// RUN: r0-opt %s --ring0-lower-work --finalize-memref-to-llvm --convert-func-to-llvm --convert-arith-to-llvm --reconcile-unrealized-casts | FileCheck %s --check-prefix=LLVM

// An index is passed as i64, a memref as its LLVM descriptor.
// CHECK-LABEL: func.func @pfor_memref(
// CHECK-SAME: %[[M:[^:]+]]: memref<?xf32>, %{{[^:]+}}: i64, %[[X:[^:]+]]: index)
// CHECK: %[[ENV:[^ ]+]] = llvm.alloca %{{.*}} x !llvm.struct<(struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>, i64)>
// CHECK: %[[D:[^ ]+]] = builtin.unrealized_conversion_cast %[[M]] : memref<?xf32> to !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
// CHECK: llvm.store %[[D]]
// CHECK: %[[X64:[^ ]+]] = arith.index_cast %[[X]] : index to i64
// CHECK: llvm.store %[[X64]]
// CHECK-LABEL: func.func private @pfor_memref__pfor(
// CHECK: %[[LD:[^ ]+]] = llvm.load %{{.*}} : !llvm.ptr -> !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
// CHECK: %[[MV:[^ ]+]] = builtin.unrealized_conversion_cast %[[LD]] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)> to memref<?xf32>
// CHECK: %[[LX:[^ ]+]] = llvm.load %{{.*}} : !llvm.ptr -> i64
// CHECK: %[[XI:[^ ]+]] = arith.index_cast %[[LX]] : i64 to index
// CHECK: memref.store %{{.*}}, %[[MV]][%[[XI]]]
func.func @pfor_memref(%m: memref<?xf32>, %n: i64, %x: index) {
  %c0 = arith.constant 0 : i64
  %v = arith.constant 1.0 : f32
  work.parallel_for %c0 to %n {
  ^bb0(%i: i64):
    memref.store %v, %m[%x] : memref<?xf32>
    work.parallel_yield
  }
  return
}

// After the memref lowering the descriptor casts fold away.
// LLVM-LABEL: llvm.func @pfor_memref(
// LLVM-NOT: unrealized_conversion_cast
// LLVM: llvm.call @work_parallel_for
// LLVM-LABEL: llvm.func @pfor_memref__pfor(
// LLVM-NOT: unrealized_conversion_cast
// LLVM: llvm.store
