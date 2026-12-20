// The guest target: freestanding x86-64 with the kernel data layout.  Every
// guest module is compiled for exactly this target; ring0-contract sets it
// on modules that do not name one and rejects any other.
#ifndef RING0_TARGET_H
#define RING0_TARGET_H

#include "llvm/ADT/StringRef.h"

namespace ring0 {

constexpr llvm::StringLiteral kTargetTriple = "x86_64-unknown-none";
constexpr llvm::StringLiteral kDataLayout =
    "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:"
    "32:64-S128";

} // namespace ring0

#endif
