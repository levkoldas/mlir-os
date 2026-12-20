// ring0-sparsify: a sparse correlation (au_fir's sparse form) becomes
// memref loops over the assembled storage with no allocation, no sparse
// runtime call and no tensor left, and the full guest pipeline takes it to
// LLVM IR that declares no external function: the code is libc-free.
// RUN: r0-opt %s --ring0-sparsify | FileCheck %s
// RUN: r0-opt %s --ring0-guest-lowering="defs=%S/../Pipeline/Inputs/layout" | mlir-translate --mlir-to-llvmir | FileCheck %s --check-prefix=IR

// The outer loop runs over the outputs, the inner one over the stored
// entries between pos[0] and pos[1] with a register accumulator; the
// window is read at s + crd[e].
// CHECK-LABEL: func.func private @kernel(
// CHECK-NOT: sparse_tensor.
// CHECK-NOT: bufferization.
// CHECK-NOT: linalg.
// CHECK-NOT: memref.alloc
// CHECK: %[[ACC:.*]] = scf.for %[[E:.*]] = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%{{.*}} = %{{.*}}) -> (f32)
// CHECK: memref.load %{{.*}}[%[[E]]] : memref<?xi32>
// CHECK: memref.load %{{.*}}[%[[E]]] : memref<?xf32>
// CHECK: arith.addi %[[S:.*]], %{{.*}} : index
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK: memref.store %[[ACC]], %arg4[%[[S]]] : memref<?xf32>
// CHECK-NOT: memref.copy
// CHECK: return

// IR-NOT: declare
// IR: define void @run(
// IR-NOT: declare
#SparseVec = #sparse_tensor.encoding<{ map = (m) -> (m : compressed), posWidth = 32, crdWidth = 32 }>
#corr = {
  indexing_maps = [
    affine_map<(s, m) -> (m)>,
    affine_map<(s, m) -> (s + m)>,
    affine_map<(s, m) -> (s)>
  ],
  iterator_types = ["parallel", "reduction"]
}
module {
  func.func private @kernel(%pos: memref<?xi32>, %crd: memref<?xi32>, %val: memref<?xf32>, %w: memref<?xf32>, %y: memref<?xf32>) {
    %zero = arith.constant 0.0 : f32
    %p = bufferization.to_tensor %pos restrict : memref<?xi32> to tensor<?xi32>
    %c = bufferization.to_tensor %crd restrict : memref<?xi32> to tensor<?xi32>
    %v = bufferization.to_tensor %val restrict : memref<?xf32> to tensor<?xf32>
    %g = sparse_tensor.assemble (%p, %c), %v : (tensor<?xi32>, tensor<?xi32>), tensor<?xf32> to tensor<1048576xf32, #SparseVec>
    %wt = bufferization.to_tensor %w restrict : memref<?xf32> to tensor<?xf32>
    %yt = bufferization.to_tensor %y restrict writable : memref<?xf32> to tensor<?xf32>
    %y0 = linalg.fill ins(%zero : f32) outs(%yt : tensor<?xf32>) -> tensor<?xf32>
    %r = linalg.generic #corr ins(%g, %wt : tensor<1048576xf32, #SparseVec>, tensor<?xf32>) outs(%y0 : tensor<?xf32>) {
    ^bb0(%gv: f32, %wv: f32, %acc: f32):
      %t = arith.mulf %gv, %wv : f32
      %a = arith.addf %acc, %t : f32
      linalg.yield %a : f32
    } -> tensor<?xf32>
    bufferization.materialize_in_destination %r in restrict writable %y : (tensor<?xf32>, memref<?xf32>) -> ()
    return
  }
  func.func @run(%pp: !llvm.ptr, %cp: !llvm.ptr, %vp: !llvm.ptr, %nz: i64, %wp: !llvm.ptr, %wn: i64, %yp: !llvm.ptr, %n: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %pos = layout.view %pp sizes(%c2) strides(%c1) : memref<?xi32>
    %crd = layout.view %cp sizes(%nz) strides(%c1) : memref<?xi32>
    %val = layout.view %vp sizes(%nz) strides(%c1) : memref<?xf32>
    %w = layout.view %wp sizes(%wn) strides(%c1) : memref<?xf32>
    %y = layout.view %yp sizes(%n) strides(%c1) : memref<?xf32>
    func.call @kernel(%pos, %crd, %val, %w, %y) : (memref<?xi32>, memref<?xi32>, memref<?xf32>, memref<?xf32>, memref<?xf32>) -> ()
    return
  }
}
