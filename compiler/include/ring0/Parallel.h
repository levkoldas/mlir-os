// Function-level parallelism inside ring0's module passes.
//
// A ring0 pass that rewrites function bodies but also needs the module
// (a symbol table to read, declarations or globals to create) stays anchored
// on the module and runs its per-function work through forEachTopLevelOp:
// one task per operation directly in the module body (functions and
// globals) on the context's thread pool (MLIR's failable parallel-for:
// workers take the next index from a shared counter, so the cost per
// operation is one atomic increment and no grain cutoff is needed; with
// threading disabled, or one operation, it runs in order on the calling
// thread).  Those operations are IsolatedFromAbove, so their bodies are
// disjoint IR and the tasks need no locking among themselves; they may read
// the module (symbol lookups in a table built before the parallel region)
// but must not change it.  Diagnostics come out in operation order
// (ParallelDiagnosticHandler).  This is MLIR's own function-parallel pass
// scheduling (OpToOpPassAdaptor) applied inside one pass, for passes whose
// module-level steps (before or after the region) keep them from being
// anchored on the function.
#ifndef RING0_PARALLEL_H
#define RING0_PARALLEL_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Threading.h"

#include <atomic>

namespace ring0 {

/// Runs `fn(Operation *)` concurrently on every operation directly in
/// `module`'s body; fails when any call failed (after all ran).
template <typename Fn>
mlir::LogicalResult forEachTopLevelOp(mlir::ModuleOp module, Fn &&fn) {
  llvm::SmallVector<mlir::Operation *> ops;
  for (mlir::Operation &op : *module.getBody())
    ops.push_back(&op);
  std::atomic<bool> ok{true};
  mlir::parallelForEach(module.getContext(), ops, [&](mlir::Operation *op) {
    if (mlir::failed(fn(op)))
      ok = false;
  });
  return mlir::success(ok.load());
}

} // namespace ring0

#endif
