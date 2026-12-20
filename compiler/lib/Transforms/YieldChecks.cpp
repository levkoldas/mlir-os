// ring0-insert-yield-checks: compiler-inserted scheduling points in
// continuations.
//
// Continuations share their executor (one task per CPU and class,
// guest/sched/continuation.mlir), which resumes queued frames in FIFO
// order.  A frame running a long loop without a suspension point holds up
// every frame queued behind it; the scheduler tick preempts the executor
// task but not the frame within it.  So, as compilers for cooperative
// runtimes insert preemption polls on loop back edges (Go's back-edge
// checks before asynchronous preemption, Go 1.14; HotSpot's safepoint
// polls with loop strip mining, JDK-8186027, which polls once per strip of
// iterations rather than per iteration), each natural loop of a
// continuation without a scheduling point gets a `work.yield_check` at its
// header: the frame yields there when other work waits for its executor.
//
// Loops: a back edge B -> H where H dominates B (Aho, Lam, Sethi and
// Ullman, natural loops); the loop is H plus every block that reaches B
// without passing H (reverse walk from B).  A back edge whose loop
// contains an op of ring0::SchedulingOpInterface kind other than none
// already yields; a header gets a check when any of its back edges' loops
// does not (a header closing a progress cycle and a waiting cycle, as in
// the HTTP connection loop of guest/net/httpd.mlir, gets one).  Cost of one iteration: one per op, 32 per call (the cost model
// of ring0-lower-work's parallel loops).  A loop with a call checks every
// iteration (the callee's work is unknown and the check, one call, is
// small beside it); a call-free loop of cost c checks every K-th
// iteration, K the power of two nearest budget / c (at most 1024), so a
// check costs well under one per budget of work.  Only continuation
// functions are instrumented: stackful tasks are preempted by the tick.
// O(blocks + edges) per loop for the dominance-based detection.
#include "ring0/Dialects.h"
#include "ring0/Parallel.h"
#include "ring0/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Dominance.h"
#include "llvm/ADT/SetVector.h"

using namespace mlir;
namespace work = ring0::work;

namespace ring0 {
#define GEN_PASS_DEF_INSERTYIELDCHECKS
#include "ring0/Passes.h.inc"
} // namespace ring0

namespace {

struct InsertYieldChecksPass
    : ring0::impl::InsertYieldChecksBase<InsertYieldChecksPass> {
  using Base::Base;
  void runOnOperation() override;
};

/// Blocks of the natural loop of back edge latch -> header.
llvm::SetVector<Block *> loopBlocks(Block *header, Block *latch) {
  llvm::SetVector<Block *> blocks;
  blocks.insert(header);
  SmallVector<Block *> work;
  if (blocks.insert(latch))
    work.push_back(latch);
  while (!work.empty()) {
    Block *b = work.pop_back_val();
    for (Block *p : b->getPredecessors())
      if (blocks.insert(p))
        work.push_back(p);
  }
  return blocks;
}

uint64_t powerOfTwoNear(uint64_t x) {
  if (x <= 1)
    return 1;
  uint64_t lo = llvm::bit_floor(x), hi = lo << 1;
  return x - lo <= hi - x ? lo : hi;
}

void InsertYieldChecksPass::runOnOperation() {
  // Each continuation's checks go into its own body: the functions run
  // concurrently.
  (void)ring0::forEachTopLevelOp(getOperation(), [&](Operation *op) -> LogicalResult {
    auto fn = dyn_cast<func::FuncOp>(op);
    if (!fn || !fn->hasAttr("work.continuation") || fn.isExternal())
      return success();
    Region &body = fn.getBody();
    DominanceInfo dom(fn);
    // Per back edge: its natural loop needs a check when it has no
    // scheduling point (a header may close several loops, e.g. a progress
    // cycle and a waiting cycle); one check per header, its period set by
    // the cheapest such loop.
    llvm::MapVector<Block *, uint64_t> checks;
    for (Block &b : body)
      for (Block *header : b.getSuccessors()) {
        if (!dom.dominates(header, &b))
          continue;
        bool schedules = false, calls = false;
        int64_t cost = 0;
        for (Block *lb : loopBlocks(header, &b))
          lb->walk([&](Operation *op) {
            if (auto s = dyn_cast<ring0::SchedulingOpInterface>(op))
              schedules |= s.getSchedulingKind() != 0;
            bool call = isa<CallOpInterface>(op);
            calls |= call;
            cost += call ? 32 : 1;
          });
        if (schedules)
          continue;
        uint64_t every = 1;
        if (!calls)
          every = std::min<uint64_t>(
              1024, powerOfTwoNear(static_cast<uint64_t>(budget) /
                                   static_cast<uint64_t>(
                                       std::max<int64_t>(cost, 1))));
        auto [it, fresh] = checks.try_emplace(header, every);
        if (!fresh)
          it->second = std::min(it->second, every);
      }
    for (auto [header, every] : checks) {
      OpBuilder b = OpBuilder::atBlockBegin(header);
      work::YieldCheckOp::create(b, fn.getLoc(),
                                 b.getI64IntegerAttr(static_cast<int64_t>(every)));
      ++inserted;
    }
    return success();
  });
}

} // namespace
