// Transform-dialect schedule for every linalg.matmul in a guest module that
// carries `ring0.schedule = "gemm"` (build.sh preloads this library and runs
// the transform interpreter on such modules before lowering).  The tile
// sizes marked `// tune:` are the defaults; compiler/tools/autotune.py
// searches them (gemm.bench.mlir) and build.sh uses gemm.tuned when present.
//
// The matmul must sit in a function (A, B, C, workspace) whose fourth
// argument is a memref<?xT> of at least gemm_workspace(M, N, K) elements
// (a function the module declares private; step 3 defines it).  The
// layered blocking follows Goto and van de Geijn ("Anatomy of
// High-Performance Matrix Multiplication", ACM TOMS 34(3), 2008) and BLIS
// (Van Zee and van de Geijn, ACM TOMS 41(3), 2015):
//
//  0. Cold regions: every scf.if the module marks `ring0.cold` (matched by
//     a PDL pattern with the ring0_cold_region constraint) is outlined into
//     a `cold noinline` function (transform.ring0.outline_cold).
//  1. Row bands of TM rows: an scf.forall whose bands become tasks in
//     step 5, so independent output bands run on idle CPUs.
//  2. Inside a band, k blocks of TK, then j blocks of TN (loop order k, j:
//     the band's A block is reused across all j blocks).
//  3. Packing (transform.ring0.pack_panels): the A block (TM x TK) is
//     copied once per k block, the B panel (TK x TN) once per (k, j) block,
//     into contiguous row-major buffers in the band's own workspace region,
//     so the register kernel streams unit-stride rows from L2/L1-resident
//     panels whatever the caller's strides.
//  4. Register tile RM x RN.  Both register loops are peeled, so the main
//     tiles have static shapes; partial edge tiles are rewritten to scalar
//     loops.  Each full tile is tiled by 1 along k and vectorised; the C
//     accumulator (RM x vector<RNxf32>) is hoisted out of the k loop into
//     loop-carried registers, leaving one broadcast A element and one B row
//     load per k and row.  The packing copies become loops (vectorised by
//     LLVM: both sides unit stride).
//  5. Tiles to tasks: each band loop becomes a work.parallel_for
//     (transform.ring0.tiles_to_tasks), split lazily by the runtime.
//  6. Queue choice: the tasks go to the run queue of their function's
//     `ring0.latency` class, e.g. interactive for the audio period's
//     kernels (transform.ring0.choose_queue).
//
// The hoisting treats A, B, C and the workspace as distinct buffers: C must
// overlap none of the others.
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %root: !transform.any_op {transform.readonly}) {
    transform.with_pdl_patterns %root : !transform.any_op {
    ^bb0(%r: !transform.any_op):
      pdl.pattern @cold_if : benefit(1) {
        %cond = pdl.operands
        %types = pdl.types
        %mark = pdl.attribute
        %op = pdl.operation "scf.if"(%cond : !pdl.range<value>)
          {"ring0.cold" = %mark} -> (%types : !pdl.range<type>)
        pdl.apply_native_constraint "ring0_cold_region"(%op : !pdl.operation)
        pdl.rewrite %op with "transform.dialect"
      }
      transform.sequence %r : !transform.any_op failures(propagate) {
      ^bb1(%s: !transform.any_op):
        %cold = transform.pdl_match @cold_if in %s
          : (!transform.any_op) -> !transform.any_op
        %cold_fns, %cold_calls = transform.ring0.outline_cold %cold
          : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      }
    }

    %mm = transform.structured.match ops{["linalg.matmul"]} in %root
      : (!transform.any_op) -> !transform.any_op
    %band, %bands = transform.structured.tile_using_forall %mm
      tile_sizes [64, 0, 0] // tune: TM _ _
      : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.annotate %bands "ring0.gemm_bands" : !transform.any_op
    %block, %bloops:2 = transform.structured.tile_using_for %band
      tile_sizes [0, 64, 256] // tune: _ TN TK
      interchange = [0, 2, 1]
      : (!transform.any_op)
      -> (!transform.any_op, !transform.any_op, !transform.any_op)
    transform.apply_licm to %bloops#1 : !transform.any_op
    %copies = transform.ring0.pack_panels %block in %bands workspace(3)
      size_fn(@gemm_workspace)
      : (!transform.any_op, !transform.any_op) -> !transform.any_op

    %reg, %rloops:2 = transform.structured.tile_using_for %block
      tile_sizes [4, 8, 0] // tune: RM RN _
      : (!transform.any_op)
      -> (!transform.any_op, !transform.any_op, !transform.any_op)

    // Peel j, mark its full-tile loop, then peel i: the marked loop inside
    // the full i loop holds the static RM x RN tiles.
    %lj = transform.cast %rloops#1 : !transform.any_op to !transform.op<"scf.for">
    %lj_full, %lj_rest = transform.loop.peel %lj
      : (!transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    transform.annotate %lj_full "ring0.full_tile" : !transform.any_op
    %li = transform.cast %rloops#0 : !transform.any_op to !transform.op<"scf.for">
    %li_full, %li_rest = transform.loop.peel %li
      : (!transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %funcs = transform.structured.match ops{["func.func"]} in %root
      : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %funcs {
      transform.apply_patterns.canonicalization
    } : !transform.any_op

    %full_j = transform.structured.match attributes{ring0.full_tile} in %li_full
      : (!transform.any_op) -> !transform.any_op
    %full = transform.structured.match ops{["linalg.matmul"]} in %full_j
      : (!transform.any_op) -> !transform.any_op
    %step, %kloop = transform.structured.tile_using_for %full
      tile_sizes [0, 0, 1]
      : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.structured.vectorize %step : !transform.any_op

    %edges = transform.structured.match ops{["linalg.matmul"]} in %root
      : (!transform.any_op) -> !transform.any_op
    %scalar = transform.structured.convert_to_loops %edges
      : (!transform.any_op) -> !transform.any_op
    %packs = transform.structured.match ops{["linalg.copy"]} in %root
      : (!transform.any_op) -> !transform.any_op
    %pack_loops = transform.structured.convert_to_loops %packs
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

    %band_loops = transform.structured.match attributes{ring0.gemm_bands} in %root
      : (!transform.any_op) -> !transform.any_op
    %tasks = transform.ring0.tiles_to_tasks %band_loops
      : (!transform.any_op) -> !transform.any_op
    transform.ring0.choose_queue %tasks : !transform.any_op
    transform.yield
  }
}
