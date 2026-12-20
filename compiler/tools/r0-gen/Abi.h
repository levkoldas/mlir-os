// r0-gen abi: cross-module declaration/definition checks (see Abi.cpp).
#ifndef RING0_GEN_ABI_H
#define RING0_GEN_ABI_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <string>
#include <vector>

namespace ring0::gen {

/// One image's lowered (LLVM-dialect) modules, checked together.
struct AbiSet {
  std::string name;
  std::vector<std::string> files;
};

/// Checks each set on its own, accepting symbols the linker script `lds`
/// assigns; with `unused`, lists the public symbols defined outside
/// `testDirs` that only modules under `testDirs` reference (over the union
/// of the sets).  Returns the process exit code.
int runAbi(llvm::ArrayRef<AbiSet> sets, llvm::ArrayRef<std::string> testDirs,
           llvm::StringRef lds, bool unused, llvm::raw_ostream &os);

} // namespace ring0::gen

#endif
