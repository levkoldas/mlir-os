// RUN: r0-opt %s --transform-preload-library="transform-library-paths=%S/../../transforms/audio.mlir" --transform-interpreter --canonicalize --cse | FileCheck %s
// RUN: r0-opt %s --transform-preload-library="transform-library-paths=%S/../../transforms/audio.mlir" --transform-interpreter --canonicalize --cse --convert-vector-to-scf=full-unroll=true --expand-strided-metadata --lower-affine --convert-scf-to-cf --convert-vector-to-llvm --finalize-memref-to-llvm --convert-arith-to-llvm --convert-ub-to-llvm --convert-cf-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts | mlir-translate --mlir-to-llvmir | llc -O2 -mtriple=x86_64-unknown-none | FileCheck %s --check-prefix=ASM

// Full tiles of 8 outputs: the y accumulator is read once, carried in a
// register across the taps (one broadcast tap times one row of a, then an
// add per tap: no fused multiply-add) and written once.
// CHECK-LABEL: func.func @fir_body
// CHECK: scf.for {{.*}} step %c8
// CHECK: %[[ACC:.*]] = vector.transfer_read {{.*}} vector<8xf32>
// CHECK: scf.for {{.*}} iter_args(%{{.*}} = %[[ACC]]) -> (vector<8xf32>)
// CHECK: vector.broadcast
// CHECK: %[[P:.*]] = arith.mulf {{.*}} : vector<8xf32>
// CHECK: arith.addf {{.*}}, %[[P]] : vector<8xf32>
// CHECK: vector.transfer_write {{.*}} : vector<8xf32>
// CHECK: } {ring0.full_tile}
// The last outputs (fewer than 8) are scalar loops.
// CHECK: memref.load
// CHECK: arith.mulf {{.*}} : f32
// CHECK-NOT: linalg.contract
// CHECK-NOT: vector.fma

// ASM: mulps
// ASM: addps
// ASM-NOT: call
func.func @fir_body(%taps: memref<?xf32>, %a: memref<?x?xf32, strided<[?, 1]>>, %y: memref<?xf32>) {
  linalg.contract
    indexing_maps = [affine_map<(s, k) -> (k)>, affine_map<(s, k) -> (k, s)>,
                     affine_map<(s, k) -> (s)>]
    ins(%taps, %a : memref<?xf32>, memref<?x?xf32, strided<[?, 1]>>) outs(%y : memref<?xf32>)
  return
}
