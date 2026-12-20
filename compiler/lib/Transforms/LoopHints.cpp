// ring0-loop-hints: per-loop vectorization decisions from MLIR.
//
// LLVM's loop vectorizer plans each loop with VPlan and picks the
// vectorization factor and interleave count from its own cost model, but it
// may not reassociate a floating-point reduction unless the IR permits it
// (fast-math reassoc, which the guest never uses) or the loop's metadata
// asks for vectorization with an explicit width (LoopVectorizeHints::
// allowReordering; LLVM Language Reference, "llvm.loop.vectorize.width" and
// "llvm.loop.interleave.count").  A guest loop marked `ring0.vectorize` gets
// that metadata (as the `llvm.loop_annotation` convert-scf-to-cf moves onto
// the latch branch) with the decisions computed here:
//
//   width       256 / w lanes, w the widest scalar the body loads, stores
//               or carries as a reduction: one AVX2 register per vector
//               (the x86-64-v3 copy of the fat image; the baseline copy's
//               legalisation splits it into two SSE halves, an implicit
//               interleave of 2).  The widest type, as LLVM's own default
//               (getSmallestAndWidestTypes), so no access needs more than
//               one register per lane group.
//   interleave  for a loop-carried floating-point reduction, latency x
//               throughput of the vector FP add/FMA, 4 cycles x 2 ports
//               on every x86-64-v3 core since Skylake (Intel 64 and IA-32
//               Architectures Optimization Reference Manual, 2024, and
//               A. Fog, "Instruction tables"), i.e. 8 independent vector
//               accumulators, using 8 of the 16 registers; otherwise left
//               to LLVM.
//
// The mark is the author's consent to the reassociation (the reduction's
// result changes within the usual pairwise-summation error bound).
// O(body) per loop.
#include "ring0/Parallel.h"
#include "ring0/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

using namespace mlir;

namespace ring0 {
#define GEN_PASS_DEF_LOOPHINTS
#include "ring0/Passes.h.inc"
} // namespace ring0

namespace {

constexpr StringLiteral kVectorize = "ring0.vectorize";
// The name convert-scf-to-cf carries to the latch cf.br, whose LLVM
// lowering copies it onto llvm.br's loop_annotation.
constexpr StringLiteral kAnnotation = "loop_annotation";
constexpr unsigned kRegisterBits = 256;
constexpr unsigned kFpAccumulators = 8;

/// Bits of a scalar int/float type, 0 for anything else.
unsigned scalarBits(Type t) {
  if (isa<FloatType, IntegerType>(t))
    return t.getIntOrFloatBitWidth();
  return 0;
}

/// True when the value yielded for an iter_arg folds it with a
/// reassociable floating-point operation.
bool isFpReduction(BlockArgument acc, Value yielded) {
  Operation *def = yielded.getDefiningOp();
  if (!def || !isa<FloatType>(acc.getType()))
    return false;
  if (!isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::MaximumFOp,
           arith::MinimumFOp, arith::MaxNumFOp, arith::MinNumFOp,
           math::FmaOp>(def))
    return false;
  return llvm::is_contained(def->getOperands(), Value(acc));
}

struct LoopHintsPass : ring0::impl::LoopHintsBase<LoopHintsPass> {
  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    // Loops annotate independently: the functions run concurrently.
    if (failed(ring0::forEachTopLevelOp(getOperation(), [&](Operation *top) -> LogicalResult {
    WalkResult r = top->walk([&](scf::ForOp loop) -> WalkResult {
      if (!loop->hasAttr(kVectorize))
        return WalkResult::advance();
      if (!isa<UnitAttr>(loop->getAttr(kVectorize)))
        return loop.emitOpError(kVectorize) << " must be a unit attribute";
      unsigned widest = 0;
      bool vectorOps = false;
      loop.getBody()->walk([&](Operation *op) {
        Type t;
        if (auto ld = dyn_cast<LLVM::LoadOp>(op))
          t = ld.getType();
        else if (auto st = dyn_cast<LLVM::StoreOp>(op))
          t = st.getValue().getType();
        else if (auto ld = dyn_cast<memref::LoadOp>(op))
          t = ld.getType();
        else if (auto st = dyn_cast<memref::StoreOp>(op))
          t = st.getValueToStore().getType();
        if (t)
          widest = std::max(widest, scalarBits(t));
        for (Type rt : op->getResultTypes())
          vectorOps |= isa<VectorType>(rt);
      });
      if (vectorOps)
        return loop.emitOpError(kVectorize)
               << " on a loop that already uses vector values";
      bool fpReduction = false;
      auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
      for (auto [acc, v] :
           llvm::zip(loop.getRegionIterArgs(), yield.getOperands())) {
        if (isFpReduction(acc, v)) {
          fpReduction = true;
          widest = std::max(widest, scalarBits(acc.getType()));
        }
      }
      if (widest == 0)
        return loop.emitOpError(kVectorize)
               << " on a loop without scalar loads, stores or reductions";
      unsigned width = std::max(2u, kRegisterBits / widest);
      auto vec = LLVM::LoopVectorizeAttr::get(
          ctx, /*disable=*/BoolAttr::get(ctx, false),
          /*predicateEnable=*/nullptr, /*scalableEnable=*/nullptr,
          /*width=*/IntegerAttr::get(IntegerType::get(ctx, 32), width),
          /*followupVectorized=*/nullptr, /*followupEpilogue=*/nullptr,
          /*followupAll=*/nullptr);
      LLVM::LoopInterleaveAttr inter;
      if (fpReduction)
        inter = LLVM::LoopInterleaveAttr::get(
            ctx, IntegerAttr::get(IntegerType::get(ctx, 32), kFpAccumulators));
      auto annotation = LLVM::LoopAnnotationAttr::get(
          ctx, /*disableNonforced=*/nullptr, vec, inter, /*unroll=*/nullptr,
          /*unrollAndJam=*/nullptr, /*licm=*/nullptr, /*distribute=*/nullptr,
          /*pipeline=*/nullptr, /*peeled=*/nullptr, /*unswitch=*/nullptr,
          /*mustProgress=*/nullptr, /*isVectorized=*/nullptr,
          /*startLoc=*/nullptr, /*endLoc=*/nullptr, /*parallelAccesses=*/{});
      loop->removeAttr(kVectorize);
      loop->setAttr(kAnnotation, annotation);
      return WalkResult::advance();
    });
    return failure(r.wasInterrupted());
        })))
      signalPassFailure();
  }
};

} // namespace
