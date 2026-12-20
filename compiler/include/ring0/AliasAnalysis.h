// ring0's alias analysis, an implementation of mlir::AliasAnalysis
// (registered with AliasAnalysis::addAnalysisImplementation after the
// upstream LocalAliasAnalysis; compiler/lib/Analysis/AliasAnalysis.cpp).
#ifndef RING0_ALIASANALYSIS_H
#define RING0_ALIASANALYSIS_H

#include "mlir/Analysis/AliasAnalysis.h"

namespace ring0 {

/// Provenance-based disambiguation of LLVM-dialect pointers: distinct
/// identified objects (allocas, globals) never alias, an alloca never
/// aliases a parameter of its function, and nothing writes a constant
/// global.  Stateless; O(GEP depth) per query.
class AliasAnalysis {
public:
  mlir::AliasResult alias(mlir::Value lhs, mlir::Value rhs);
  mlir::ModRefResult getModRef(mlir::Operation *op, mlir::Value location);
};

/// mlir::AliasAnalysis over `op` with LocalAliasAnalysis and then
/// ring0::AliasAnalysis registered.
mlir::AliasAnalysis makeAliasAnalysis(mlir::Operation *op);

} // namespace ring0

#endif
