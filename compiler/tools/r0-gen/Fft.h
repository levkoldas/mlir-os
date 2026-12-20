// r0-gen fft: mixed-radix FFT plans and twiddle tables (see Fft.cpp).
#ifndef RING0_GEN_FFT_H
#define RING0_GEN_FFT_H

#include "mlir/IR/Builders.h"
#include "llvm/ADT/StringRef.h"

#include <string>

namespace ring0::gen {

/// Emits the plans and f32 twiddle tables for the comma-separated complex
/// transform sizes `sizes` into the module `b` inserts into; appends a
/// header to `comment`.  Returns 0, or 1 after printing the error.
int genFft(llvm::StringRef sizes, mlir::OpBuilder &b, mlir::Location loc,
           std::string &comment);

} // namespace ring0::gen

#endif
