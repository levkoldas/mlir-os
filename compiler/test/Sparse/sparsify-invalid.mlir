// RUN: r0-opt %s --ring0-sparsify -split-input-file -verify-diagnostics

// A sparse result needs storage the sparsifier would allocate (malloc);
// the first allocation is reported.
#SparseVec = #sparse_tensor.encoding<{ map = (m) -> (m : compressed) }>
func.func @scale(%x: tensor<64xf32, #SparseVec>) -> tensor<64xf32, #SparseVec> {
  %c = arith.constant 2.0 : f32
  %e = tensor.empty() : tensor<64xf32, #SparseVec>
  // expected-error@+1 {{sparse kernel allocates; the guest has no malloc}}
  %r = linalg.generic {indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>], iterator_types = ["parallel"]} ins(%x : tensor<64xf32, #SparseVec>) outs(%e : tensor<64xf32, #SparseVec>) {
  ^bb0(%a: f32, %b: f32):
    %m = arith.mulf %a, %c : f32
    linalg.yield %m : f32
  } -> tensor<64xf32, #SparseVec>
  return %r : tensor<64xf32, #SparseVec>
}
