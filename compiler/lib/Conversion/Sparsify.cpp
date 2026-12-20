// ring0-sparsify: MLIR's sparsifier for the modules that use sparse tensor
// types, constrained to code the libc-free guest can link.
//
// The sparsification-and-bufferization mini-pipeline (Bik et al., "Compiler
// Support for Sparse Tensor Computations in MLIR", ACM TACO 2022) with its
// default options: One-Shot Bufferize (Springer et al.) of the dense tensors
// with function boundaries, sparse_tensor.assemble of caller storage
// buffers, sparsification of linalg.generic over the merge lattices of
// Kjolstad et al. (TACO, OOPSLA 2017) and the direct codegen path (the
// storage buffers are memrefs; no sparse runtime library).  The kernel's
// loops cost O(nnz) of the sparse operands times the dense extents, as the
// lattice dictates.  Afterwards the module must not allocate (the guest has
// no malloc) nor copy through the runtime's memrefCopy; both are reported
// at the op.  Remaining dense linalg ops on buffers become loops.  Modules
// without a sparse type are left untouched, so the
// pass costs one walk for them.
//
// Serial: MLIR's sparsification mini-pipeline bufferizes across function
// boundaries (One-Shot Bufferize over the whole module); a module without a
// sparse type costs one walk.  Measured over the 878 guest modules of both
// images (r0-opt --ring0-guest-lowering --mlir-timing, 4 modules at a time,
// 2026-12-18): ring0-sparsify took 1.56 s in all, against 1.67 s for
// ring0-keep-asm-uses (which reads one attribute: the per-pass floor of pass
// bookkeeping and the verifier), so its own work is within that floor, against
// 390 ms of r0-lower per module (346.8 s over 890): running it per function
// cannot shorten a build measurably.
#include "ring0/Passes.h"

#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SparseTensor/IR/SparseTensor.h"
#include "mlir/Dialect/SparseTensor/Transforms/Passes.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

using namespace mlir;

namespace ring0 {
#define GEN_PASS_DEF_SPARSIFY
#include "ring0/Passes.h.inc"
} // namespace ring0

namespace {

bool isSparse(Type t) {
  return static_cast<bool>(sparse_tensor::getSparseTensorEncoding(t));
}

bool usesSparseTypes(ModuleOp module) {
  return module
      .walk([](Operation *op) {
        if (llvm::any_of(op->getOperandTypes(), isSparse) ||
            llvm::any_of(op->getResultTypes(), isSparse))
          return WalkResult::interrupt();
        if (auto fn = dyn_cast<FunctionOpInterface>(op))
          if (llvm::any_of(fn.getArgumentTypes(), isSparse) ||
              llvm::any_of(fn.getResultTypes(), isSparse))
            return WalkResult::interrupt();
        return WalkResult::advance();
      })
      .wasInterrupted();
}

bool identityLayout(Type t) {
  auto m = dyn_cast<MemRefType>(t);
  return m && m.getLayout().isIdentity();
}

struct SparsifyPass : ring0::impl::SparsifyBase<SparsifyPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (!usesSparseTypes(module))
      return;
    OpPassManager pm(ModuleOp::getOperationName());
    pm.addPass(createSparsificationAndBufferizationPass());
    // Dense linalg ops the kernel kept on buffers (e.g. linalg.fill of the
    // output) become loops; the guest pipeline lowers no linalg itself.
    pm.addNestedPass<func::FuncOp>(createConvertLinalgToLoopsPass());
    pm.addPass(createCanonicalizerPass());
    if (failed(runPipeline(pm, module)))
      return signalPassFailure();
    // The first offending op is reported; the rest follow from it.
    WalkResult r = module.walk([&](Operation *op) {
      if (isa<memref::AllocOp, memref::ReallocOp, memref::DeallocOp>(op)) {
        op->emitError("sparse kernel allocates; the guest has no malloc: "
                      "assemble the sparse operands from caller buffers and "
                      "write the result in place");
        return WalkResult::interrupt();
      }
      if (auto copy = dyn_cast<memref::CopyOp>(op);
          copy && !(identityLayout(copy.getSource().getType()) &&
                    identityLayout(copy.getTarget().getType()))) {
        op->emitError("memref.copy between non-identity layouts lowers to "
                      "the runtime's memrefCopy, which the guest lacks");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (r.wasInterrupted())
      signalPassFailure();
  }
};

} // namespace
