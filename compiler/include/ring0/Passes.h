#ifndef RING0_PASSES_H
#define RING0_PASSES_H

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "ring0/Dialects.h"

namespace ring0 {
#define GEN_PASS_DECL
#include "ring0/Passes.h.inc"
#define GEN_PASS_REGISTRATION
#include "ring0/Passes.h.inc"

/// Registers `ring0-guest-lowering{defs=<dir> plan=<file>}`, the full guest
/// pipeline.
void registerPipelines();

/// Appends the full guest lowering pipeline (layout definitions from the
/// directory `defs`, field access plan `plan`, may be empty) to `pm`.
mlir::LogicalResult buildGuestLowering(mlir::OpPassManager &pm,
                                       llvm::StringRef defs,
                                       llvm::StringRef plan);
} // namespace ring0

#endif
