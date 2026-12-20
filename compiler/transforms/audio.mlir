// Transform-dialect schedule for every linalg.contract in a guest module
// that carries `ring0.schedule = "audio"` (guest/media/audio.mlir: the FIR
// body, y[s] += sum_k taps[k] a[k][s], the contraction (s, k) -> (k), (k, s),
// (s) whose reduction dimension k is the one absent from the output map).  build.sh preloads this library and runs
// the transform interpreter on such modules before lowering.  The tile width
// marked `// tune:` is the default; compiler/tools/autotune.py searches it
// (audio.bench.mlir) and build.sh uses audio.tuned when present.
//
//  1. Register tiles of 8 outputs along s.  The tile loop is peeled, so the
//     full tiles have a static 8 x ntaps shape; the last s mod 8 outputs
//     become scalar loops.
//  2. Each full tile is tiled by 1 along k and vectorised: per tap, one
//     broadcast of taps[k], one contiguous 8-lane load of row k of a and a
//     multiply-add into the vector<8xf32> accumulator, which is hoisted out
//     of the k loop into a loop-carried register (no load or store of y
//     inside it).  Cost: ntaps vector multiply-adds per 8 outputs.
//
// Every output keeps its own accumulator lane and adds its products in
// increasing k, one at a time (vectorised across outputs, never across
// taps), so the result is bitwise the sequential direct form.  The hoisting
// treats taps, a and y as distinct buffers: y must overlap neither.
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %root: !transform.any_op {transform.readonly}) {
    %vm = transform.structured.match ops{["linalg.contract"]} in %root
      : (!transform.any_op) -> !transform.any_op
    %tile, %loop = transform.structured.tile_using_for %vm
      tile_sizes [8, 0] // tune: W _
      : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %loopc = transform.cast %loop : !transform.any_op to !transform.op<"scf.for">
    %full_loop, %rest = transform.loop.peel %loopc
      : (!transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    transform.annotate %full_loop "ring0.full_tile" : !transform.any_op
    %funcs = transform.structured.match ops{["func.func"]} in %root
      : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %funcs {
      transform.apply_patterns.canonicalization
    } : !transform.any_op

    %full_loops = transform.structured.match attributes{ring0.full_tile} in %root
      : (!transform.any_op) -> !transform.any_op
    %full = transform.structured.match ops{["linalg.contract"]} in %full_loops
      : (!transform.any_op) -> !transform.any_op
    %step, %kloop = transform.structured.tile_using_for %full
      tile_sizes [0, 1]
      : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.structured.vectorize %step : !transform.any_op

    %edges = transform.structured.match ops{["linalg.contract"]} in %root
      : (!transform.any_op) -> !transform.any_op
    %scalar = transform.structured.convert_to_loops %edges
      : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %funcs {
      transform.apply_patterns.vector.lower_contraction
        lowering_strategy = "outerproduct"
      transform.apply_patterns.vector.transfer_permutation_patterns
      transform.apply_patterns.vector.drop_unit_dims_with_shape_cast
      transform.apply_patterns.memref.fold_memref_alias_ops
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.apply_cse to %funcs : !transform.any_op
    %hoisted = transform.structured.hoist_redundant_vector_transfers %funcs
      : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
