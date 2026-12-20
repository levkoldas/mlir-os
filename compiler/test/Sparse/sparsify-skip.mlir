// Modules without a sparse type are not touched: the loop-invariant
// constant the sparsifier's pipeline would hoist stays in the loop.
// RUN: r0-opt %s --ring0-sparsify | FileCheck %s
// CHECK-LABEL: func.func @dense
// CHECK: scf.for
// CHECK-NEXT: arith.constant 2.000000e+00
func.func @dense(%m: memref<?xf32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %two = arith.constant 2.0 : f32
    memref.store %two, %m[%i] : memref<?xf32>
  }
  return
}
