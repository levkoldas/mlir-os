// r0-gen spirv: SPIR-V shader modules as guest data (see Spirv.cpp).
#ifndef RING0_GEN_SPIRV_H
#define RING0_GEN_SPIRV_H

#include "Gen.h"

#include "llvm/ADT/StringRef.h"

namespace ring0::gen {

/// Compiles every `spirv.module @name` of the MLIR file `path` into the
/// SPIR-V words @spv_<name> and their count @spv_<name>_words; with a
/// non-empty `spvDir` also writes each binary to spvDir/<name>.spv.
/// Returns 0, or 1 after printing the error.
int genSpirv(llvm::StringRef path, llvm::StringRef spvDir, Gen &g);

} // namespace ring0::gen

#endif
