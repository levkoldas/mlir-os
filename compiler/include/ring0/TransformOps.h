#ifndef RING0_TRANSFORM_OPS_H
#define RING0_TRANSFORM_OPS_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Transform/IR/TransformDialect.h"
#include "mlir/Dialect/Transform/Interfaces/TransformInterfaces.h"
#include "ring0/Dialects.h"

#define GET_OP_CLASSES
#include "ring0/TransformOps/TransformOps.h.inc"

namespace ring0 {
/// Registers the ring0 Transform-dialect extension (transform.ring0.* ops
/// and the PDL match constraint `ring0_cold_region`).
void registerTransformExtension(mlir::DialectRegistry &registry);
} // namespace ring0

#endif
