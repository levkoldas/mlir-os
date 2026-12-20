// RUN: r0-opt %s --transform-preload-library="transform-library-paths=%S/../../transforms/gemm.mlir" --transform-interpreter --canonicalize --cse | FileCheck %s
// RUN: r0-opt %s --transform-preload-library="transform-library-paths=%S/../../transforms/gemm.mlir" --transform-interpreter --canonicalize --cse --ring0-guest-lowering="defs=%S/../../../guest/layout" | mlir-translate --mlir-to-llvmir | llc -O2 -mtriple=x86_64-unknown-none | FileCheck %s --check-prefix=ASM

// The workspace size function, from the schedule's default tile bounds.
// CHECK-LABEL: func.func private @gemm_workspace(
// CHECK-SAME: attributes {ring0.pack_bounds = [64, 64, 256]}
// CHECK: arith.ceildivui %{{.*}}, %c64_i64
// Row bands of 64 as tasks on the function's (interactive) queue; in a
// band, k blocks of 256 (A block packed once), j blocks of 64 (B panel
// packed), register tiles of 4 x 8 whose C accumulator stays in registers
// across k.
// CHECK-LABEL: func.func @mm(
// CHECK-SAME: %[[WS:[^ ]+]]: memref<?xf32>)
// CHECK: work.parallel_for %{{.*}} to %{{.*}} grain %{{.*}} class interactive {
// CHECK: scf.for {{.*}} step %c256
// CHECK: %[[PA:[^ ]+]] = memref.reinterpret_cast %[[WS]]
// CHECK: memref.store %{{.*}}, %[[PA]]
// CHECK: scf.for {{.*}} step %c64
// CHECK: %[[PB:[^ ]+]] = memref.reinterpret_cast %[[WS]]
// CHECK: memref.store %{{.*}}, %[[PB]]
// CHECK: scf.for {{.*}} step %c4
// CHECK: scf.for {{.*}} step %c8
// CHECK: %[[ACC:[^ ]+]] = vector.transfer_read {{.*}} vector<4x8xf32>
// CHECK: scf.for {{.*}} iter_args(%{{.*}} = %[[ACC]]) -> (vector<4x8xf32>)
// CHECK: vector.transfer_read %[[PA]]
// CHECK: vector.transfer_read %[[PB]]
// CHECK: arith.mulf {{.*}} : vector<4x8xf32>
// CHECK: vector.transfer_write {{.*}} : vector<4x8xf32>
// CHECK: } {ring0.full_tile}
// Partial edge tiles become scalar loops.
// CHECK: memref.load
// CHECK: arith.mulf {{.*}} : f32
// CHECK: work.parallel_yield
// CHECK-NOT: linalg.matmul
// CHECK-NOT: linalg.copy
// CHECK-NOT: scf.forall

// The kernel runs in the outlined band body; the caller only starts the
// parallel loop (interactive class 0).
// ASM-LABEL: mm:
// ASM: callq work_parallel_for
// ASM-LABEL: mm__pfor:
// ASM: mulps
// ASM-NOT: call
// ASM: retq
func.func private @gemm_workspace(i64, i64, i64) -> i64
func.func @mm(%a: memref<?x?xf32, strided<[?, 1]>>, %b: memref<?x?xf32, strided<[?, 1]>>, %c: memref<?x?xf32, strided<[?, 1]>>, %ws: memref<?xf32>) attributes {ring0.latency = "interactive"} {
  linalg.matmul ins(%a, %b : memref<?x?xf32, strided<[?, 1]>>, memref<?x?xf32, strided<[?, 1]>>) outs(%c : memref<?x?xf32, strided<[?, 1]>>)
  return
}

// A region marked cold is outlined (PDL match + ring0.outline_cold).
// CHECK-LABEL: func.func private @rare__cold0(
// CHECK-SAME: llvm.passthrough = ["cold", "noinline"]
// CHECK-LABEL: func.func @rare(
// CHECK: func.call @rare__cold0
func.func @rare(%p: !llvm.ptr, %x: i1) {
  scf.if %x {
    %v = llvm.load %p : !llvm.ptr -> i64
    %w = arith.muli %v, %v : i64
    llvm.store %w, %p : i64, !llvm.ptr
  } {ring0.cold}
  return
}
