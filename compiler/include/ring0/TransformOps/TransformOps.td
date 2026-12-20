// ring0 extension of the Transform dialect: the schedule-level operations
// the guest's Transform schedules (compiler/transforms/*.mlir) use beyond
// the upstream ones.  Implementation: lib/Transforms/TransformOps.cpp.
#ifndef RING0_TRANSFORM_OPS
#define RING0_TRANSFORM_OPS

include "mlir/Dialect/Transform/IR/TransformDialect.td"
include "mlir/Dialect/Transform/Interfaces/TransformInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/IR/OpBase.td"

def Ring0_PackPanelsOp : Op<Transform_Dialect, "ring0.pack_panels",
    [DeclareOpInterfaceMethods<TransformOpInterface>,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "pack the A block and B panel of a cache-blocked matmul";
  let description = [{
    Packing after Goto and van de Geijn ("Anatomy of High-Performance
    Matrix Multiplication", ACM TOMS 34(3), 2008) and BLIS (Van Zee and
    van de Geijn, ACM TOMS 41(3), 2015): every `linalg.matmul` in `target`
    must be the cache block of a matmul tiled into row bands by `bands`
    (a normalised one-dimensional `scf.forall`, one band per iteration)
    and then along k and j.  Its A operand (the band's rows x one k block)
    and B operand (one k block x one j block) are copied (`linalg.copy`,
    returned in `copies`) into contiguous row-major buffers carved from a
    caller-provided workspace, the function argument number `workspace`
    (a `memref<?xT>` of the element type), and the matmul reads the copies.
    Each copy sits right after the subview it packs, so with the
    loop-invariant subviews hoisted first (`transform.apply_licm`) the A
    block is packed once per k block and reused across every j block, and
    the B panel once per (k, j) block and reused across every register tile
    of the band.

    Band t owns the workspace region [t R, (t + 1) R) with
      R = min(M, TM) min(K, TK) + min(K, TK) min(N, TN),
    the tile bounds TM, TK (rows and columns of the A tile) and TN (columns
    of the B tile) taken as constant upper bounds of the tile sizes, so
    bands never share packing memory and may run concurrently.  The op
    defines `size_fn(M, N, K) -> i64` (i64 arguments), the workspace
    elements a call needs, ceil(M / TM) R, in the payload module: a private
    declaration of that name is given the body, a definition must have been
    made by this op for the same bounds.  Packing adds O(MK + ceil(M/TM) KN)
    copies to the O(MNK) product.

    Fails silenceably when a payload op is not such a matmul.
  }];
  let arguments = (ins TransformHandleTypeInterface:$target,
                   TransformHandleTypeInterface:$bands,
                   I64Attr:$workspace, FlatSymbolRefAttr:$size_fn);
  let results = (outs TransformHandleTypeInterface:$copies);
  let assemblyFormat = [{
    $target `in` $bands `workspace` `(` $workspace `)` `size_fn` `(` $size_fn `)`
    attr-dict `:` functional-type(operands, results)
  }];
}

def Ring0_TilesToTasksOp : Op<Transform_Dialect, "ring0.tiles_to_tasks",
    [DeclareOpInterfaceMethods<TransformOpInterface>,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "turn a loop of independent tiles into a work.parallel_for";
  let description = [{
    Every payload op must be a one-dimensional `scf.forall` with lower bound
    0, step 1 and no shared outputs (tiles on buffers, e.g. from
    `transform.structured.tile_using_forall`).  It is replaced by
    `work.parallel_for 0 to n grain 1` whose iterations are the tiles: one
    tile per stealable unit, split lazily by the runtime (sched/pfor.mlir),
    which runs them inline when no CPU is idle.  The tile body moves into
    the loop unchanged (handles to its ops stay valid); ring0-lower-work
    passes the values it uses from above, memrefs included, in the loop's
    environment.  O(body).  Returns the parallel loops.
  }];
  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$tasks);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

def Ring0_ChooseQueueOp : Op<Transform_Dialect, "ring0.choose_queue",
    [DeclareOpInterfaceMethods<TransformOpInterface>,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "choose the run queue (task class) of a parallel loop's tasks";
  let description = [{
    Sets `class` of every `work.parallel_for` in `target` to its enclosing
    function's latency class, the string attribute `ring0.latency`
    ("interactive", "io" or "batch"): the scheduler queue its split-off
    tasks are spawned on (sched/pfor.mlir).  A loop in a function without
    the attribute keeps the runtime's choice (I/O class, batch under a
    batch caller).  So a kernel called from the audio period, marked
    interactive, puts its tiles on the interactive queue instead of behind
    bulk I/O work.  Fails definitely on another attribute value.
  }];
  let arguments = (ins TransformHandleTypeInterface:$target);
  let assemblyFormat = "$target attr-dict `:` type($target)";
}

def Ring0_OutlineColdOp : Op<Transform_Dialect, "ring0.outline_cold",
    [DeclareOpInterfaceMethods<TransformOpInterface>,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "outline the cold region of scf.if ops into cold functions";
  let description = [{
    For every `scf.if` in `target`, the then-region (the region a guest
    marks cold with `ring0.cold`, or the panic path) becomes a private
    function `<enclosing function>__cold<k>` with LLVM attributes `cold`
    and `noinline`, and the region a call of it: the hot function keeps
    only the call, so its body stays compact in the instruction cache, and
    LLVM's branch probabilities treat the call as cold (Pettis and Hansen,
    "Profile guided code positioning", PLDI 1990: separate rarely executed
    code from the hot path).  Constants used by the region are cloned into
    it; other values from above become arguments and the region's results
    the function's results.  Fails definitely on an `scf.if` in a
    `work.continuation` function or whose region holds `work` operations
    (suspension points must stay in the coroutine).  Returns the functions
    and the calls.
  }];
  let arguments = (ins TransformHandleTypeInterface:$target);
  let results = (outs TransformHandleTypeInterface:$functions,
                      TransformHandleTypeInterface:$calls);
  let assemblyFormat = "$target attr-dict `:` functional-type(operands, results)";
}

#endif
