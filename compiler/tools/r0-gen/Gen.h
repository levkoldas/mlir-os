// r0-gen: the module builder every generator emits through (r0-gen.cpp,
// Ucd.cpp).
#ifndef RING0_GEN_GEN_H
#define RING0_GEN_GEN_H

#include "ring0/Target.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Support/FileUtilities.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Parallel.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ring0::gen {

using namespace mlir;
using llvm::errs;
using llvm::StringRef;

/// The module a generator builds, with the helpers every generator uses.
/// Output is verified before it is written.
class Gen {
public:
  explicit Gen(MLIRContext &ctx)
      : b(&ctx), loc(UnknownLoc::get(&ctx)), module(ModuleOp::create(loc)),
        i8(b.getI8Type()), i16(b.getI16Type()), i32(b.getI32Type()),
        i64(b.getI64Type()),
        ptr(LLVM::LLVMPointerType::get(&ctx)) {
    (*module)->setAttr(LLVM::LLVMDialect::getTargetTripleAttrName(),
                    b.getStringAttr(ring0::kTargetTriple));
    (*module)->setAttr(LLVM::LLVMDialect::getDataLayoutAttrName(),
                    b.getStringAttr(ring0::kDataLayout));
    b.setInsertionPointToEnd(module->getBody());
  }

  OpBuilder b;
  Location loc;
  OwningOpRef<ModuleOp> module;
  Type i8, i16, i32, i64, ptr;
  /// Comment lines printed above the module.
  std::string comment;

  LLVM::GlobalOp global(StringRef name, Type type, Attribute value,
                        bool external, uint64_t align = 0) {
    return LLVM::GlobalOp::create(
        b, loc, type, /*isConstant=*/true,
        external ? LLVM::Linkage::External : LLVM::Linkage::Internal, name,
        value, align);
  }
  /// External constant array of `elem` integers, 16-byte aligned.
  void array(StringRef name, Type elem, ArrayRef<int64_t> values) {
    unsigned w = elem.getIntOrFloatBitWidth();
    SmallVector<APInt> v;
    for (int64_t x : values)
      v.push_back(APInt(w, static_cast<uint64_t>(x), /*isSigned=*/true,
                        /*implicitTrunc=*/true));
    auto t = RankedTensorType::get({static_cast<int64_t>(values.size())}, elem);
    global(name, LLVM::LLVMArrayType::get(elem, values.size()),
           DenseElementsAttr::get(t, v), /*external=*/true, 16);
  }
  void scalar(StringRef name, int64_t v) {
    global(name, i64, b.getI64IntegerAttr(v), /*external=*/true);
  }
  /// Byte string (callers append the NUL they need).
  void bytes(StringRef name, StringRef data, bool external) {
    global(name, LLVM::LLVMArrayType::get(i8, data.size()),
           b.getStringAttr(data), external);
  }
  void declare(StringRef name, Type result, ArrayRef<Type> args) {
    if (SymbolTable::lookupSymbolIn(*module, name))
      return;
    LLVM::LLVMFuncOp::create(b, loc, name,
                             LLVM::LLVMFunctionType::get(result, args));
  }
  /// External constant whose value `body` computes in its initializer.
  void initialized(StringRef name, Type type, uint64_t align,
                   function_ref<Value(OpBuilder &)> body) {
    auto g = global(name, type, Attribute(), /*external=*/true, align);
    OpBuilder ib(b.getContext());
    ib.setInsertionPointToStart(ib.createBlock(&g.getInitializerRegion()));
    LLVM::ReturnOp::create(ib, loc, body(ib));
  }
  /// External array of `n` structs whose element `i` has the given fields.
  void structTable(StringRef name, LLVM::LLVMStructType elem, size_t n,
                   function_ref<SmallVector<Value>(OpBuilder &, size_t)> f) {
    auto ty = LLVM::LLVMArrayType::get(elem, n);
    initialized(name, ty, 8, [&](OpBuilder &ib) {
      Value t = LLVM::UndefOp::create(ib, loc, ty);
      for (size_t i = 0; i < n; ++i)
        for (auto [k, v] : llvm::enumerate(f(ib, i)))
          t = LLVM::InsertValueOp::create(
              ib, loc, t, v,
              ArrayRef<int64_t>{static_cast<int64_t>(i),
                                static_cast<int64_t>(k)});
      return t;
    });
  }
  Value addr(OpBuilder &ib, StringRef sym) {
    return LLVM::AddressOfOp::create(ib, loc, ptr, sym);
  }
  Value c64(OpBuilder &ib, int64_t v) {
    return LLVM::ConstantOp::create(ib, loc, i64, v);
  }
  Value null(OpBuilder &ib) { return LLVM::ZeroOp::create(ib, loc, ptr); }

  /// Verifies the module and writes it; the file is kept only on success.
  int write(StringRef out) {
    if (failed(verify(*module)))
      return 1;
    std::string err;
    auto file = openOutputFile(out, &err);
    if (!file) {
      errs() << "r0-gen: " << err << "\n";
      return 1;
    }
    file->os() << comment;
    // Decimal elements (never the hex blob form) keep the output reviewable.
    module->print(file->os(),
                  OpPrintingFlags().printLargeElementsAttrWithHex(-1));
    file->os() << "\n";
    file->keep();
    return 0;
  }
};

/// A three-stage lookup table with shared blocks (Unicode Standard 18.0
/// section 5.1, "Data Structures for Character Conversion": multistage
/// tables) of values[i], all in [0, 2^16):
///   v = s3[(s2[(s1[i >> hi] << (hi - lo)) | ((i >> lo) & (2^(hi-lo) - 1))]
///           << lo) | (i & (2^lo - 1))]
/// with u16 stage entries.  `bytes` is 2 (|s1| + |s2| + |s3|).
struct Stages {
  unsigned hi = 0, lo = 0;
  std::vector<int64_t> s1, s2, s3;
  size_t bytes = SIZE_MAX;
};

/// Deduplicates consecutive blocks of 2^shift entries of `in`: `table`
/// receives the distinct blocks (in first-seen order), `index` one block
/// number per block.  Blocks are hashed in place (a hash map keyed by the
/// slice of `in`), O(|in|) expected.
inline void dedupBlocks(const std::vector<int64_t> &in, unsigned shift,
                        std::vector<int64_t> &table,
                        std::vector<int64_t> &index) {
  size_t bs = size_t(1) << shift;
  llvm::DenseMap<llvm::ArrayRef<int64_t>, int64_t> seen;
  table.clear();
  index.clear();
  llvm::ArrayRef<int64_t> all(in);
  for (size_t i = 0; i < in.size(); i += bs) {
    llvm::ArrayRef<int64_t> block = all.slice(i, bs);
    auto [it, fresh] = seen.try_emplace(block, int64_t(seen.size()));
    if (fresh)
      table.insert(table.end(), block.begin(), block.end());
    index.push_back(it->second);
  }
}

/// The split of `values` (a size that is a multiple of 2^16) with the
/// fewest bytes, by exhaustive search over 3 <= lo < hi <= 16 whose block
/// numbers fit u16 (the multistage-table construction of the Unicode
/// Standard section 5.1): O(13 * 14 * |values|) expected construction.
/// Two parallel phases (fork-join, Cilk-style divide into independent
/// tasks): first one task per lo builds the stage-3 blocks of `values`
/// (each O(|values|) hashing, so the 13 tasks are equal), then one task
/// per (lo, hi) pair, 91 in all, deduplicates lo's block index (|values| /
/// 2^lo entries) into stages 1 and 2.  A single task per lo running its
/// own hi loop instead did 1 + 13 dedups for lo = 3 against 1 + 0 for
/// lo = 15, which capped the speedup near 5.8x.  The pairs reduce in
/// (lo, hi) order with the same strict comparison as a sequential scan, so
/// ties resolve to the first split in that order and the result is
/// identical.  hi == 0 when no split fits.  Measured (2026-12-18,
/// SCHED_RR, pinned, steady-state runs 3-5 of 5) on 0x110000 run-structured
/// values against the one-phase search, identical results: 4 threads on
/// host CPUs 16-19 167-204 ms against 270-278 ms, 12 threads on 8-19
/// 69-81 ms against 171-230 ms; `r0-gen ucd` and `tables` print the same
/// bytes as before.
inline Stages multistage(const std::vector<int64_t> &values) {
  constexpr unsigned kMinLo = 3, kMaxHi = 16;
  struct Level {
    std::vector<int64_t> s3, idx3;
  };
  std::vector<Level> levels(kMaxHi - kMinLo);
  llvm::parallelFor(kMinLo, kMaxHi, [&](size_t lo) {
    Level &l = levels[lo - kMinLo];
    dedupBlocks(values, lo, l.s3, l.idx3);
  });
  std::vector<std::pair<unsigned, unsigned>> pairs;
  for (unsigned lo = kMinLo; lo < kMaxHi; ++lo)
    for (unsigned hi = lo + 1; hi <= kMaxHi; ++hi)
      pairs.push_back({lo, hi});
  std::vector<Stages> perPair(pairs.size());
  llvm::parallelFor(0, pairs.size(), [&](size_t k) {
    auto [lo, hi] = pairs[k];
    const Level &l = levels[lo - kMinLo];
    Stages &st = perPair[k];
    dedupBlocks(l.idx3, hi - lo, st.s2, st.s1);
    if (l.s3.size() >> lo <= 65536 && st.s2.size() >> (hi - lo) <= 65536) {
      st.hi = hi;
      st.lo = lo;
      st.bytes = 2 * (st.s1.size() + st.s2.size() + l.s3.size());
    }
  });
  size_t win = pairs.size(), bytes = SIZE_MAX;
  for (size_t k = 0; k < pairs.size(); ++k)
    if (perPair[k].bytes < bytes) {
      bytes = perPair[k].bytes;
      win = k;
    }
  if (win == pairs.size())
    return Stages();
  Stages best = std::move(perPair[win]);
  best.s3 = std::move(levels[best.lo - kMinLo].s3);
  return best;
}

} // namespace ring0::gen

#endif
