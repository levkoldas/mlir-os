// ring0-stack-lifetimes: llvm.lifetime.start / llvm.lifetime.end markers
// for every function's stack objects.
//
// MLIR-generated allocas carry no lifetime markers, so LLVM keeps every
// stack object alive for the whole function: SROA still promotes what it
// can, but the backend's stack colouring cannot overlap the slots that
// remain, and CoroSplit keeps in a continuation's frame every alloca used
// on both sides of a suspension.  Clang solves this by marking each local's
// scope; the guest has no scopes, so the markers come from liveness on the
// CFG:
//
//  1. Capture analysis, module-wide: a pointer parameter of a defined
//     function is non-capturing when every use of it (through GEPs) is the
//     address of a load or store, an operand of memcpy/memmove/memset, a
//     comparison, or a non-capturing parameter of a directly called defined
//     function.  Greatest fixpoint over the call graph (recursion
//     included), computed sparsely: one local pass per parameter finds the
//     parameters that escape by themselves and records, for every pass of
//     the parameter to a callee parameter q, the edge "q captures => this
//     captures"; a worklist then spreads capture along those edges, each
//     parameter entering it at most once (Wegman and Zadeck, TOPLAS 13(2),
//     1991).  O(U + E) for U uses and E parameter edges.
//  2. Marked objects: entry-block allocas of constant size whose address
//     only flows to such uses (an address stored, returned, converted to an
//     integer or merged at a block argument stays unmarked: alive for the
//     whole function, as before).
//  3. Liveness: a point is live when it is reached from a use and reaches a
//     use (forward and backward reachability over the CFG, one worklist
//     traversal each, O(B + E) per object).  At a block's entry that is
//       in(B)  = reachedFromUse(B) and (B uses it or B's exit reaches a use)
//     and at its exit
//       out(B) = (B uses it or reachedFromUse(B)) and B's exit reaches a use.
//  4. Markers, all at points no use reaches (so none clobbers a value a
//     later use reads) and covering every use on every path:
//       - lifetime.start before the first use of a block no use reaches;
//       - lifetime.start before the terminator of a block P with !out(P)
//         that has a successor S with in(S) (a loop entered with the
//         object live from the back edge, or a merge with a live path);
//       - lifetime.end after the last use of a block whose exit reaches no
//         use, and at the start of a block S with !in(S) entered from a
//         block P with out(P).
//     Within a block the object is live from its first to its last use.
//
// LLVM then does the slot assignment on the final code, after ThinLTO
// inlining (whose inlined allocas get markers of their own): SROA promotes
// marked objects as it would unmarked ones and drops their markers, the
// backend's stack colouring (StackColoring) overlaps the slots whose marked
// ranges are disjoint, and CoroSplit keeps a continuation's object in its
// frame only when its range spans a suspension.  The pass this replaces
// merged objects into one byte array before LLVM ran, which hid them from
// SROA whenever a promotable object shared bytes with an escaping one.
#include "ring0/Parallel.h"
#include "ring0/Passes.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

#include <vector>

namespace ring0 {
#define GEN_PASS_DEF_STACKLIFETIMES
#include "ring0/Passes.h.inc"
} // namespace ring0

using namespace mlir;

namespace {

/// A pointer parameter: (function, argument number).
using Param = std::pair<Operation *, unsigned>;

/// Parameter -> may capture.
using CaptureMap = llvm::DenseMap<Param, bool>;

/// Whether every transitive use of `root` (through GEPs) keeps the address
/// from escaping; collects the operations that use the address.  With
/// `deps`, a pass to a parameter of a defined function counts as
/// non-capturing whatever `captures` says, and the parameter is appended
/// to *deps (root captures if it does).
bool nonCapturing(Value root, SymbolTable &symbols, const CaptureMap &captures,
                  SmallVectorImpl<Operation *> *users,
                  SmallVectorImpl<Param> *deps = nullptr) {
  SmallVector<Value> work{root};
  llvm::DenseSet<Value> seen{root};
  while (!work.empty()) {
    Value v = work.pop_back_val();
    for (OpOperand &use : v.getUses()) {
      Operation *op = use.getOwner();
      unsigned idx = use.getOperandNumber();
      bool ok = false;
      if (auto load = dyn_cast<LLVM::LoadOp>(op))
        ok = true;
      else if (auto store = dyn_cast<LLVM::StoreOp>(op))
        ok = use.get() == store.getAddr() && store.getValue() != use.get();
      else if (isa<LLVM::MemcpyOp, LLVM::MemmoveOp, LLVM::MemcpyInlineOp>(op))
        ok = idx < 2;
      else if (isa<LLVM::MemsetOp, LLVM::MemsetInlineOp>(op))
        ok = idx == 0;
      else if (isa<LLVM::ICmpOp>(op))
        ok = true;
      else if (auto gep = dyn_cast<LLVM::GEPOp>(op)) {
        ok = use.get() == gep.getBase();
        if (ok && seen.insert(gep.getResult()).second)
          work.push_back(gep.getResult());
      } else if (auto call = dyn_cast<LLVM::CallOp>(op)) {
        if (FlatSymbolRefAttr callee = call.getCalleeAttr()) {
          unsigned first = call.getArgOperands().getBeginOperandIndex();
          auto fn = symbols.lookup<LLVM::LLVMFuncOp>(callee.getValue());
          if (fn && !fn.isExternal() && idx >= first) {
            Param p{fn.getOperation(), idx - first};
            auto it = captures.find(p);
            ok = it != captures.end() && (deps || !it->second);
            if (ok && deps)
              deps->push_back(p);
          }
        }
      }
      if (!ok)
        return false;
      if (users)
        users->push_back(op);
    }
  }
  return true;
}

/// Linkages whose definition in this module is the one that runs.
bool strongDefinition(LLVM::LLVMFuncOp fn) {
  if (fn.isExternal())
    return false;
  switch (fn.getLinkage()) {
  case LLVM::Linkage::External:
  case LLVM::Linkage::Internal:
  case LLVM::Linkage::Private:
    return true;
  default:
    return false;
  }
}

CaptureMap inferCaptures(ModuleOp module, SymbolTable &symbols) {
  CaptureMap captures;
  SmallVector<std::pair<LLVM::LLVMFuncOp, unsigned>> params;
  module.walk([&](LLVM::LLVMFuncOp fn) {
    if (!strongDefinition(fn))
      return;
    for (BlockArgument a : fn.getArguments())
      if (isa<LLVM::LLVMPointerType>(a.getType())) {
        captures[{fn.getOperation(), a.getArgNumber()}] = false;
        params.push_back({fn, a.getArgNumber()});
      }
  });
  // One local pass per parameter: a use that escapes by itself captures;
  // a pass to another parameter q only makes this one capture if q does
  // (edge q -> this).  Capture then spreads along those edges from the
  // locally capturing parameters (sparse worklist).
  llvm::DenseMap<Param, SmallVector<Param, 2>> dependents;
  SmallVector<Param> work, deps;
  for (auto [fn, i] : params) {
    Param self{fn.getOperation(), i};
    deps.clear();
    if (!nonCapturing(fn.getArgument(i), symbols, captures, nullptr, &deps)) {
      captures[self] = true;
      work.push_back(self);
      continue;
    }
    for (Param d : deps)
      dependents[d].push_back(self);
  }
  while (!work.empty()) {
    Param p = work.pop_back_val();
    auto it = dependents.find(p);
    if (it == dependents.end())
      continue;
    for (Param q : it->second) {
      bool &cap = captures[q];
      if (!cap) {
        cap = true;
        work.push_back(q);
      }
    }
  }
  return captures;
}

/// Places the markers of one function's non-capturing entry-block allocas.
class LifetimeMarker {
public:
  LifetimeMarker(LLVM::LLVMFuncOp fn, SymbolTable &symbols,
                 const CaptureMap &captures)
      : fn(fn), symbols(symbols), captures(captures) {}

  /// Returns the number of objects marked.
  unsigned run() {
    Block &entry = fn.getBody().front();
    unsigned marked = 0;
    for (auto alloca : entry.getOps<LLVM::AllocaOp>()) {
      APInt count;
      if (!matchPattern(alloca.getArraySize(), m_ConstantInt(&count)) ||
          count.isNegative() || count.isZero())
        continue;
      SmallVector<Operation *> users;
      if (!nonCapturing(alloca.getResult(), symbols, captures, &users) ||
          users.empty())
        continue;
      if (blocks.empty()) {
        for (Block &b : fn.getBody()) {
          blockIndex[&b] = blocks.size();
          blocks.push_back(&b);
          unsigned i = 0;
          for (Operation &op : b)
            position[&op] = i++;
        }
      }
      mark(alloca, users);
      ++marked;
    }
    return marked;
  }

private:
  LLVM::LLVMFuncOp fn;
  SymbolTable &symbols;
  const CaptureMap &captures;
  std::vector<Block *> blocks;
  llvm::DenseMap<Block *, unsigned> blockIndex;
  llvm::DenseMap<Operation *, unsigned> position;

  void mark(LLVM::AllocaOp alloca, ArrayRef<Operation *> users) {
    size_t n = blocks.size();
    llvm::BitVector used(n), fwdIn(n), bwdOut(n);
    // First and last use per block.
    llvm::DenseMap<Block *, std::pair<Operation *, Operation *>> span;
    for (Operation *u : users) {
      Block *b = u->getBlock();
      auto [it, fresh] = span.try_emplace(b, u, u);
      if (!fresh) {
        if (position[u] < position[it->second.first])
          it->second.first = u;
        if (position[u] > position[it->second.second])
          it->second.second = u;
      }
      used.set(blockIndex[b]);
    }
    // fwdIn(B): a use reaches B's entry; bwdOut(B): B's exit reaches a use.
    SmallVector<Block *> work;
    for (int i = used.find_first(); i >= 0; i = used.find_next(i))
      work.push_back(blocks[i]);
    while (!work.empty())
      for (Block *s : work.pop_back_val()->getSuccessors()) {
        unsigned j = blockIndex[s];
        if (!fwdIn[j]) {
          fwdIn.set(j);
          work.push_back(s);
        }
      }
    for (int i = used.find_first(); i >= 0; i = used.find_next(i))
      work.push_back(blocks[i]);
    while (!work.empty())
      for (Block *p : work.pop_back_val()->getPredecessors()) {
        unsigned j = blockIndex[p];
        if (!bwdOut[j]) {
          bwdOut.set(j);
          work.push_back(p);
        }
      }
    auto liveIn = [&](unsigned i) {
      return fwdIn[i] && (used[i] || bwdOut[i]);
    };
    auto liveOut = [&](unsigned i) {
      return (used[i] || fwdIn[i]) && bwdOut[i];
    };

    Value ptr = alloca.getResult();
    Location loc = alloca.getLoc();
    auto start = [&](OpBuilder &b) { LLVM::LifetimeStartOp::create(b, loc, ptr); };
    auto end = [&](OpBuilder &b) { LLVM::LifetimeEndOp::create(b, loc, ptr); };
    for (Block *b : blocks) {
      unsigned i = blockIndex[b];
      if (used[i]) {
        auto [first, last] = span.find(b)->second;
        if (!fwdIn[i]) {
          OpBuilder ob(first);
          start(ob);
        }
        // A terminator never uses a non-capturing object (it would pass
        // its address on), so the last use has a successor operation.
        if (!bwdOut[i] && !last->hasTrait<OpTrait::IsTerminator>()) {
          OpBuilder ob(last->getBlock(), std::next(last->getIterator()));
          end(ob);
        }
      }
      bool startHere = false;
      for (Block *s : b->getSuccessors())
        startHere |= !liveOut(i) && liveIn(blockIndex[s]);
      if (startHere) {
        OpBuilder ob(b->getTerminator());
        start(ob);
      }
      if (!liveIn(i) && !b->isEntryBlock() &&
          llvm::any_of(b->getPredecessors(),
                       [&](Block *p) { return liveOut(blockIndex[p]); })) {
        OpBuilder ob(b, b->begin());
        end(ob);
      }
    }
  }
};

struct StackLifetimesPass
    : ring0::impl::StackLifetimesBase<StackLifetimesPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    SymbolTable symbols(module);
    CaptureMap captures = inferCaptures(module, symbols);
    // The capture fixpoint is whole-module and runs first; the markers of
    // each function only read it and the symbol table, so the functions
    // are marked concurrently.
    std::atomic<uint64_t> objects{0};
    (void)ring0::forEachTopLevelOp(module, [&](Operation *op) -> LogicalResult {
      auto fn = dyn_cast<LLVM::LLVMFuncOp>(op);
      if (fn && !fn.isExternal())
        objects += LifetimeMarker(fn, symbols, captures).run();
      return success();
    });
    marked += objects.load();
  }
};

} // namespace
