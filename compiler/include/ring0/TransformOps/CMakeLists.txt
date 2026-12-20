set(LLVM_TARGET_DEFINITIONS TransformOps.td)
mlir_tablegen(TransformOps.h.inc -gen-op-decls "--op-include-regex=^transform\\.ring0\\.")
mlir_tablegen(TransformOps.cpp.inc -gen-op-defs "--op-include-regex=^transform\\.ring0\\.")
add_public_tablegen_target(Ring0TransformOpsIncGen)
