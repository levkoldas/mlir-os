// ring0-distinct-successors: deterministic preparation of LLVM-dialect
// control flow for translation to LLVM IR.
//
// An LLVM IR phi takes one value per predecessor block, so a terminator
// that branches to the same block twice with different arguments (an
// llvm.switch whose cases share a destination, a cond_br with equal
// targets) cannot be translated as is: each repeated edge needs its own
// forwarding block.  mlir-translate makes them itself
// (LLVM::ensureDistinctSuccessors in LegalizeForExport.cpp), but it creates
// them while iterating a DenseMap keyed by Block pointers, so the order of
// the new blocks - and with it the numbering, the layout of the emitted IR
// and the CFG hash IR PGO records per function - depends on heap addresses
// and changes between runs on the same input.  That broke reproducible
// builds and made `build.sh pgo` discard the profile of every function with
// such a switch (hash mismatch between the instrumented and the
// profile-use compile).
//
// This pass does the same rewrite in successor order: for each terminator,
// every occurrence after the first of a successor block that has arguments
// is redirected to a new block, inserted right after the terminator's block
// in position order, that branches on to the original destination with the
// original arguments (the new block is dominated by the terminator's block,
// so it may use any value the original edge used).  Afterwards
// mlir-translate finds nothing to legalize.  Runs last in
// ring0-guest-lowering.  O(successors) per block.
#include "ring0/Parallel.h"
#include "ring0/Passes.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/SmallPtrSet.h"

using namespace mlir;

namespace ring0 {
#define GEN_PASS_DEF_DISTINCTSUCCESSORS
#include "ring0/Passes.h.inc"
} // namespace ring0

namespace {

void distinctSuccessors(Block &bb) {
  if (bb.empty() || !bb.back().mightHaveTrait<OpTrait::IsTerminator>())
    return;
  Operation *term = &bb.back();
  llvm::SmallPtrSet<Block *, 8> seen;
  Block *after = &bb;
  for (unsigned i = 0, e = term->getNumSuccessors(); i < e; ++i) {
    Block *succ = term->getSuccessor(i);
    if (succ->getNumArguments() == 0 || seen.insert(succ).second)
      continue;
    // Arguments stay on the original edge's operands: the forwarding
    // block takes none and passes the terminator's operands for this
    // position on (they dominate it).
    auto br = cast<BranchOpInterface>(term);
    SmallVector<Value> args(br.getSuccessorOperands(i).getForwardedOperands());
    Block *fwd = new Block();
    bb.getParent()->getBlocks().insertAfter(Region::iterator(after), fwd);
    after = fwd;
    OpBuilder b = OpBuilder::atBlockEnd(fwd);
    LLVM::BrOp::create(b, term->getLoc(), args, succ);
    br.getSuccessorOperands(i).erase(0, args.size());
    term->setSuccessor(fwd, i);
  }
}

struct DistinctSuccessorsPass
    : ring0::impl::DistinctSuccessorsBase<DistinctSuccessorsPass> {
  void runOnOperation() override {
    // Forwarding blocks go into the function that owns the edge: the
    // functions run concurrently, each in its own fixed block order.
    (void)ring0::forEachTopLevelOp(getOperation(), [](Operation *top) -> LogicalResult {
      SmallVector<Block *> blocks;
      top->walk([&](Block *b) { blocks.push_back(b); });
      for (Block *b : blocks)
        distinctSuccessors(*b);
      return success();
    });
  }
};

} // namespace
