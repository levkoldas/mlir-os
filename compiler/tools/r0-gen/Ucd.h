// r0-gen ucd / ucdtest: Unicode property tables and conformance vectors
// (see Ucd.cpp).
#ifndef RING0_GEN_UCD_H
#define RING0_GEN_UCD_H

#include "Gen.h"

namespace ring0::gen {

/// Property tables of the guest's text layer from the UCD files in `dir`,
/// with the record fields and value numbers of the layout module `layout`.
int genUcd(llvm::StringRef dir, llvm::StringRef layout, Gen &g);

/// Conformance vectors of the UCD test files in `dir` for the test image.
int genUcdTest(llvm::StringRef dir, Gen &g);

} // namespace ring0::gen

#endif
