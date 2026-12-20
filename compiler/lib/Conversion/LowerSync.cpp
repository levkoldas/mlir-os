// ring0-lower-sync: the `sync` reclamation ops (compiler/include/ring0/Sync/
// SyncOps.td) to the guest runtime, after the optimisations that are the
// reason they are ops rather than calls (spec 39.4).
//
// Schemes.  `hazard`: M. M. Michael, "Hazard Pointers: Safe Memory
// Reclamation for Lock-Free Objects", IEEE TPDS 15(6), 2004
// (guest/sync/hazard.mlir).  `crystal`: Crystalline-L of R. Nikolaev and
// B. Ravindran, "A Family of Fast and Memory Efficient Lock- and Wait-Free
// Reclamation", PLDI 2024 (guest/sync/crystal.mlir), one domain per pool.
//
// Prior art on the compiler side.  Automatic schemes protect every shared
// dereference (N. Cohen and E. Petrank, "Automatic Memory Reclamation for
// Lock-Free Data Structures", OOPSLA 2015; A. Correia, P. Ramalhete and
// P. Felber, "OrcGC: Automatic Lock-Free Memory Reclamation", PPoPP 2021),
// which is the per-pointer cost this design avoids: protection is written
// only where the program reads a shared link, and a protected pointer's
// validity is the lexical span between its protection and the slot's next
// change, as Rust's crossbeam-epoch ties a `Shared<'g, T>` to its guard's
// lifetime (region typing after D. Grossman et al., "Region-Based Memory
// Management in Cyclone", PLDI 2002).  Making the span's ends operations
// lets the compiler see through it; which sources need no protection is an
// escape question (J.-D. Choi et al., "Escape Analysis for Java", OOPSLA
// 1999), restricted here to stack slots of the function.
//
// Per function, in this order:
//  1. Adjacent scopes.  `sync.release %r` followed, across operations
//     without memory effects, by `sync.acquire` of the same scheme and
//     domain keeps %r: both go.  The record's slots keep their pointers
//     until overwritten (only retention, see below).
//  2. Elision.  A protection whose source cannot hold a retirable pointer
//     becomes a plain load:
//       - the source lies in a constant global: the link never changes, so
//         what it names is never unlinked, and only unlinked objects are
//         retired;
//       - the source lies in an `llvm.alloca` of the function whose address
//         never escapes (every use, through GEPs and `layout.addr`, is the
//         address of a load or store or the source of a protection) and
//         every store into it writes null or the address of a global or of
//         an alloca: the loaded pointer names no heap object at all.
//     For hazard pointers the slot's next `sync.clear` in the block goes
//     too when the slot is known empty before the protection (the
//     preceding operation on it in the block is its clear, or the record's
//     acquire, and the record is used only by sync ops): the slot is then
//     empty at the clear either way.
//  3. Redundant protections.  A protection whose result is unused protects
//     nothing reachable (the op's contract) and is removed as in 2; a
//     `sync.clear` followed, across operations without memory effects, by
//     a protection of the same slot of the same record goes (the store
//     the protection makes replaces the slot anyway).
//  4. Batched retirement (crystal; the hazard scheme's one retire site,
//     task release, retires one object at a time).  Retirements of one
//     domain and release function directly in the body of an scf.for /
//     scf.while whose domain and function are loop-invariant, in a loop
//     without `work` operations, append their node to a stack buffer of
//     kRetireBuffer entries sent with one `cr_retire(dom, nodes, n, fn)`
//     when full and once after the loop; then maximal runs of two or more
//     retirements in one block, separated only by loads, stores, atomics
//     and operations without memory effects, become one call at the last
//     of them.  `cr_retire` takes the CPU's batch once (one interrupt
//     save, one CPU lookup, one count update) for the n nodes.
//  5. Lowering of what remains: hp_acquire / hp_protect / hp_clear /
//     hp_release / hp_retire and cr_acquire / cr_protect / cr_dup /
//     cr_release / cr_retire (a single crystal retirement passes a
//     one-entry buffer), declared through GuestCalls.
//
// Soundness.  Every rewrite only (a) removes a protection of a pointer no
// reclaimer can free (2), or one the program never dereferences (3), or
// (b) keeps a slot's previous protection longer, or (c) retires later:
// none frees an object earlier than the source program, and the extra
// retention is bounded (a slot keeps one stale pointer until its next
// protection or release; a loop holds at most kRetireBuffer retired nodes
// until it ends).  Records belong to tasks, not CPUs: a task may be
// preempted or migrate inside a scope, so locality here is the task's own
// stack frame, which moves with it; the coalesced record of 1 stays the
// same task's; a buffered node is sent from whichever CPU the task runs on
// at the flush (per-CPU retire batches accept any node of the domain).
// No sync op is moved, so the seq_cst publication of a protection keeps its
// order with every other memory access: each op reads and writes memory
// as a whole.
//
// Cost: O(n) operations per function for 1 and 3-5; each protection
// examined in 2 walks its block (O(b)) and each candidate alloca's uses
// once (cached).
#include "Common.h"
#include "ring0/Dialects.h"
#include "ring0/Parallel.h"
#include "ring0/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
namespace sync = ring0::sync;
namespace layout = ring0::layout;
namespace work = ring0::work;

namespace ring0 {
#define GEN_PASS_DEF_LOWERSYNC
#include "ring0/Passes.h.inc"
} // namespace ring0

namespace {

/// Nodes a loop buffers before it sends them (16 x 8 bytes of stack).
constexpr int64_t kRetireBuffer = 16;

/// One value: the same SSA value, or results of two equivalent operand-free
/// operations without memory effects (constants, `layout.constant`).
bool sameValue(Value a, Value b) {
  if (a == b)
    return true;
  if (!a || !b)
    return false;
  Operation *x = a.getDefiningOp(), *y = b.getDefiningOp();
  if (!x || !y || x->getNumOperands() || y->getNumOperands() ||
      x->getNumRegions() || y->getNumRegions() || !isMemoryEffectFree(x) ||
      !isMemoryEffectFree(y) ||
      cast<OpResult>(a).getResultNumber() != cast<OpResult>(b).getResultNumber())
    return false;
  return OperationEquivalence::isEquivalentTo(
      x, y, OperationEquivalence::IgnoreLocations);
}

/// False only when both are constants with different values.
bool maySame(Value a, Value b) {
  APInt x, y;
  if (matchPattern(a, m_ConstantInt(&x)) && matchPattern(b, m_ConstantInt(&y)))
    return x == y;
  return true;
}

/// The object a pointer is based on (GEPs and layout field addresses
/// stripped).
Value underlying(Value v) {
  while (true) {
    if (auto g = v.getDefiningOp<LLVM::GEPOp>())
      v = g.getBase();
    else if (auto a = v.getDefiningOp<layout::AddrOp>())
      v = a.getBase();
    else
      return v;
  }
}

/// Null, or the address of a global, a function or a stack object: never a
/// retired heap object.
bool staticOrStack(Value v) {
  if (!isa<LLVM::LLVMPointerType>(v.getType()))
    return false;
  Value b = underlying(v);
  return b.getDefiningOp<LLVM::ZeroOp>() || b.getDefiningOp<LLVM::AllocaOp>() ||
         b.getDefiningOp<LLVM::AddressOfOp>();
}

/// The `record` operand of a sync op that has one.
OpOperand *recordOperand(Operation *op) {
  return llvm::TypeSwitch<Operation *, OpOperand *>(op)
      .Case([](sync::ProtectOp o) { return &o.getRecordMutable(); })
      .Case([](sync::ClearOp o) { return &o.getRecordMutable(); })
      .Case([](sync::DupOp o) { return &o.getRecordMutable(); })
      .Case([](sync::ReleaseOp o) { return &o.getRecordMutable(); })
      .Default([](Operation *) { return nullptr; });
}

/// No operation with memory effects (or regions) in between.
bool inert(Operation *op) {
  return op->getNumRegions() == 0 && isMemoryEffectFree(op);
}

/// The first operation after `op` in its block that is not inert.
Operation *nextEffect(Operation *op) {
  Operation *n = op->getNextNode();
  while (n && inert(n))
    n = n->getNextNode();
  return n;
}

struct SyncOptimizer {
  llvm::DenseMap<Operation *, bool> privateAllocas;
  uint64_t elided = 0, coalesced = 0;

  /// The alloca's address never escapes and every store into it writes a
  /// static or stack address.
  bool privateAlloca(LLVM::AllocaOp alloca) {
    auto [it, fresh] = privateAllocas.try_emplace(alloca, false);
    if (!fresh)
      return it->second;
    SmallVector<Value> work{alloca.getResult()};
    bool ok = true;
    while (ok && !work.empty()) {
      Value v = work.pop_back_val();
      for (OpOperand &use : v.getUses()) {
        Operation *u = use.getOwner();
        if (auto g = dyn_cast<LLVM::GEPOp>(u)) {
          ok = g.getBase() == v;
          work.push_back(g.getResult());
        } else if (auto a = dyn_cast<layout::AddrOp>(u)) {
          work.push_back(a.getResult());
        } else if (isa<LLVM::LoadOp, layout::LoadOp>(u)) {
        } else if (auto s = dyn_cast<LLVM::StoreOp>(u)) {
          ok = &use == &s.getAddrMutable() && staticOrStack(s.getValue());
        } else if (auto s = dyn_cast<layout::StoreOp>(u)) {
          ok = &use == &s.getBaseMutable() && staticOrStack(s.getValue());
        } else if (auto p = dyn_cast<sync::ProtectOp>(u)) {
          ok = &use == &p.getSrcMutable();
        } else {
          ok = false;
        }
        if (!ok)
          break;
      }
    }
    privateAllocas[alloca] = ok;
    return ok;
  }

  /// *src never holds a pointer a reclaimer may free.
  bool needsNoProtection(Value src) {
    Value b = underlying(src);
    if (auto addr = b.getDefiningOp<LLVM::AddressOfOp>()) {
      auto g = SymbolTable::lookupNearestSymbolFrom<LLVM::GlobalOp>(
          addr, addr.getGlobalNameAttr());
      return g && g.getConstant();
    }
    if (auto alloca = b.getDefiningOp<LLVM::AllocaOp>())
      return privateAlloca(alloca);
    return false;
  }

  /// The record comes from a sync.acquire and only sync ops use it as their
  /// record, so no other operation changes its slots.
  static bool privateRecord(Value rec) {
    if (!rec.getDefiningOp<sync::AcquireOp>())
      return false;
    return llvm::all_of(rec.getUses(), [](OpOperand &use) {
      return recordOperand(use.getOwner()) == &use;
    });
  }

  enum class Touch { None, Empties, Changes };

  /// What `op` (with the operations nested in it) does to slot `slot` of
  /// record `rec`.
  static Touch touch(Operation *op, Value rec, Value slot) {
    if (op->getNumRegions()) {
      bool any = false;
      op->walk([&](Operation *inner) {
        if (inner != op && touch(inner, rec, slot) != Touch::None)
          any = true;
      });
      return any ? Touch::Changes : Touch::None;
    }
    OpOperand *r = recordOperand(op);
    if (!r || r->get() != rec)
      return Touch::None;
    return llvm::TypeSwitch<Operation *, Touch>(op)
        .Case([&](sync::ClearOp c) {
          if (sameValue(c.getSlot(), slot))
            return Touch::Empties;
          return maySame(c.getSlot(), slot) ? Touch::Changes : Touch::None;
        })
        .Case([&](sync::ProtectOp p) {
          return maySame(p.getSlot(), slot) ? Touch::Changes : Touch::None;
        })
        .Case([&](sync::DupOp d) {
          return maySame(d.getTo(), slot) ? Touch::Changes : Touch::None;
        })
        .Default([](Operation *) { return Touch::Changes; });
  }

  /// The slot is empty just before `p`.
  static bool emptyBefore(sync::ProtectOp p) {
    Value rec = p.getRecord();
    if (!privateRecord(rec))
      return false;
    Operation *def = rec.getDefiningOp();
    for (Operation *o = p->getPrevNode(); o; o = o->getPrevNode()) {
      if (o == def)
        return true;
      switch (touch(o, rec, p.getSlot())) {
      case Touch::None:
        continue;
      case Touch::Empties:
        return true;
      case Touch::Changes:
        return false;
      }
    }
    return false;
  }

  /// The clear of `p`'s slot that next changes it in the block, if any.
  static sync::ClearOp clearAfter(sync::ProtectOp p) {
    for (Operation *o = p->getNextNode(); o; o = o->getNextNode()) {
      Touch t = touch(o, p.getRecord(), p.getSlot());
      if (t == Touch::None)
        continue;
      return t == Touch::Empties ? dyn_cast<sync::ClearOp>(o) : sync::ClearOp();
    }
    return {};
  }

  /// Removes `p` (its uses take `replacement`) and, for a hazard slot known
  /// empty before it, the slot's following clear.
  void removeProtect(sync::ProtectOp p, Value replacement) {
    sync::ClearOp clear;
    if (p.getScheme() == sync::Scheme::hazard && emptyBefore(p))
      clear = clearAfter(p);
    if (replacement)
      p.getResult().replaceAllUsesWith(replacement);
    p.erase();
    if (clear) {
      clear.erase();
      ++coalesced;
    }
  }

  void coalesceScopes(FunctionOpInterface fn) {
    SmallVector<sync::ReleaseOp> releases;
    fn->walk([&](sync::ReleaseOp r) { releases.push_back(r); });
    for (sync::ReleaseOp r : releases) {
      auto a = dyn_cast_or_null<sync::AcquireOp>(nextEffect(r));
      if (!a || a.getScheme() != r.getScheme() ||
          !sameValue(a.getDomain(), r.getDomain()))
        continue;
      a.getRecord().replaceAllUsesWith(r.getRecord());
      a.erase();
      r.erase();
      ++coalesced;
    }
  }

  void elide(FunctionOpInterface fn) {
    SmallVector<sync::ProtectOp> protects;
    fn->walk([&](sync::ProtectOp p) { protects.push_back(p); });
    Type ptr = LLVM::LLVMPointerType::get(fn.getContext());
    for (sync::ProtectOp p : protects) {
      if (!needsNoProtection(p.getSrc()))
        continue;
      OpBuilder b(p);
      Value v = LLVM::LoadOp::create(b, p.getLoc(), ptr, p.getSrc(), 8);
      removeProtect(p, v);
      ++elided;
    }
  }

  void dropRedundant(FunctionOpInterface fn) {
    SmallVector<sync::ProtectOp> unused;
    fn->walk([&](sync::ProtectOp p) {
      if (p.getResult().use_empty())
        unused.push_back(p);
    });
    for (sync::ProtectOp p : unused) {
      removeProtect(p, Value());
      ++coalesced;
    }
    SmallVector<sync::ClearOp> clears;
    fn->walk([&](sync::ClearOp c) { clears.push_back(c); });
    for (sync::ClearOp c : clears) {
      auto p = dyn_cast_or_null<sync::ProtectOp>(nextEffect(c));
      if (p && p.getRecord() == c.getRecord() &&
          sameValue(p.getSlot(), c.getSlot())) {
        c.erase();
        ++coalesced;
      }
    }
  }
};

/// Emits sync ops as runtime calls.
struct SyncLowering {
  ring0::GuestCalls &calls;
  Type ptr, i64;

  /// An array of `n` pointers in the entry block of `op`'s function.
  Value entryBuffer(Operation *op, int64_t n) {
    auto fn = op->getParentOfType<FunctionOpInterface>();
    OpBuilder eb = OpBuilder::atBlockBegin(&fn.getFunctionBody().front());
    Value c = arith::ConstantIntOp::create(eb, op->getLoc(), i64, n);
    return LLVM::AllocaOp::create(eb, op->getLoc(), ptr, ptr, c, 8);
  }

  /// cr_retire(dom, nodes, n, fn) with nodes in a fresh buffer, at `at`.
  void retireNow(Operation *at, Value dom, ArrayRef<Value> nodes, Value fn) {
    Location loc = at->getLoc();
    Value buf = entryBuffer(at, nodes.size());
    OpBuilder b(at);
    for (auto [i, node] : llvm::enumerate(nodes)) {
      Value slot = LLVM::GEPOp::create(
          b, loc, ptr, ptr, buf,
          ArrayRef<LLVM::GEPArg>{static_cast<int32_t>(i)});
      LLVM::StoreOp::create(b, loc, node, slot, 8);
    }
    Value n = arith::ConstantIntOp::create(b, loc, i64, nodes.size());
    calls.call(b, loc, "cr_retire", Type(), {dom, buf, n, fn});
  }

  /// The retirements `group` (same loop, domain and function) append to a
  /// buffer sent when full and after `loop`.
  void bufferInLoop(Operation *loop, ArrayRef<sync::RetireOp> group) {
    sync::RetireOp first = group.front();
    Value dom = first.getDomain(), fn = first.getFn();
    Location loc = loop->getLoc();
    auto func = loop->getParentOfType<FunctionOpInterface>();
    OpBuilder eb = OpBuilder::atBlockBegin(&func.getFunctionBody().front());
    Value cap = arith::ConstantIntOp::create(eb, loc, i64, kRetireBuffer);
    Value one = arith::ConstantIntOp::create(eb, loc, i64, 1);
    Value zero = arith::ConstantIntOp::create(eb, loc, i64, 0);
    Value buf = LLVM::AllocaOp::create(eb, loc, ptr, ptr, cap, 8);
    Value cnt = LLVM::AllocaOp::create(eb, loc, ptr, i64, one, 8);
    OpBuilder b(loop);
    LLVM::StoreOp::create(b, loc, zero, cnt, 8);
    for (sync::RetireOp r : group) {
      Location rl = r.getLoc();
      b.setInsertionPoint(r);
      Value i = LLVM::LoadOp::create(b, rl, i64, cnt, 8);
      Value slot = LLVM::GEPOp::create(b, rl, ptr, ptr, buf, ValueRange{i});
      LLVM::StoreOp::create(b, rl, r.getNode(), slot, 8);
      Value i1 = arith::AddIOp::create(b, rl, i, one);
      Value full =
          arith::CmpIOp::create(b, rl, arith::CmpIPredicate::eq, i1, cap);
      scf::IfOp::create(
          b, rl, full,
          [&](OpBuilder &tb, Location l) {
            calls.call(tb, l, "cr_retire", Type(), {dom, buf, cap, fn});
            LLVM::StoreOp::create(tb, l, zero, cnt, 8);
            scf::YieldOp::create(tb, l);
          },
          [&](OpBuilder &fb, Location l) {
            LLVM::StoreOp::create(fb, l, i1, cnt, 8);
            scf::YieldOp::create(fb, l);
          });
      r.erase();
    }
    b.setInsertionPointAfter(loop);
    Value k = LLVM::LoadOp::create(b, loc, i64, cnt, 8);
    Value some = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne, k, zero);
    scf::IfOp::create(b, loc, some, [&](OpBuilder &tb, Location l) {
      calls.call(tb, l, "cr_retire", Type(), {dom, buf, k, fn});
      scf::YieldOp::create(tb, l);
    });
  }

  void lower(Operation *op) {
    OpBuilder b(op);
    Location loc = op->getLoc();
    llvm::TypeSwitch<Operation *>(op)
        .Case([&](sync::AcquireOp o) {
          Value r = o.getScheme() == sync::Scheme::hazard
                        ? calls.call(b, loc, "hp_acquire", ptr, {})
                        : calls.call(b, loc, "cr_acquire", ptr, {o.getDomain()});
          o.getRecord().replaceAllUsesWith(r);
        })
        .Case([&](sync::ProtectOp o) {
          Value r =
              o.getScheme() == sync::Scheme::hazard
                  ? calls.call(b, loc, "hp_protect", ptr,
                               {o.getRecord(), o.getSlot(), o.getSrc()})
                  : calls.call(b, loc, "cr_protect", ptr,
                               {o.getDomain(), o.getRecord(), o.getSlot(),
                                o.getSrc()});
          o.getResult().replaceAllUsesWith(r);
        })
        .Case([&](sync::ClearOp o) {
          calls.call(b, loc, "hp_clear", Type(), {o.getRecord(), o.getSlot()});
        })
        .Case([&](sync::DupOp o) {
          calls.call(b, loc, "cr_dup", Type(),
                     {o.getDomain(), o.getRecord(), o.getFrom(), o.getTo()});
        })
        .Case([&](sync::ReleaseOp o) {
          if (o.getScheme() == sync::Scheme::hazard)
            calls.call(b, loc, "hp_release", Type(), {o.getRecord()});
          else
            calls.call(b, loc, "cr_release", Type(),
                       {o.getDomain(), o.getRecord()});
        })
        .Case([&](sync::RetireOp o) {
          if (o.getScheme() == sync::Scheme::hazard)
            calls.call(b, loc, "hp_retire", Type(),
                       {o.getObject(), o.getNode(), o.getFn()});
          else
            retireNow(o, o.getDomain(), {o.getNode()}, o.getFn());
        });
    op->erase();
  }
};

/// Delaying a retirement past `op` cannot change what the program observes
/// of reclamation (no call, no suspension, no region).
bool transparent(Operation *op) {
  if (op->getNumRegions())
    return false;
  if (isa<sync::RetireOp>(op))
    return true;
  if (isa<CallOpInterface>(op) || isa<work::WorkDialect>(op->getDialect()))
    return false;
  if (isMemoryEffectFree(op))
    return true;
  return isa<LLVM::LoadOp, LLVM::StoreOp, LLVM::AtomicRMWOp,
             LLVM::AtomicCmpXchgOp, LLVM::FenceOp, layout::LoadOp,
             layout::StoreOp>(op);
}

bool crystal(sync::RetireOp r) {
  return r.getScheme() == sync::Scheme::crystal;
}

bool sameBatch(sync::RetireOp a, sync::RetireOp b) {
  return sameValue(a.getDomain(), b.getDomain()) &&
         sameValue(a.getFn(), b.getFn());
}

struct LowerSyncPass : ring0::impl::LowerSyncBase<LowerSyncPass> {
  /// Loop-invariant crystal retirements of loops without suspension.
  void batchLoops(FunctionOpInterface fn, SyncLowering &low) {
    // loop -> groups of one domain and function, in program order.
    llvm::MapVector<Operation *, SmallVector<SmallVector<sync::RetireOp>>>
        loops;
    fn->walk([&](sync::RetireOp r) {
      if (!crystal(r))
        return;
      Operation *loop = r->getParentOp();
      auto w = dyn_cast<scf::WhileOp>(loop);
      if (!isa<scf::ForOp>(loop) && !(w && r->getParentRegion() == &w.getAfter()))
        return;
      auto ll = cast<LoopLikeOpInterface>(loop);
      if (!ll.isDefinedOutsideOfLoop(r.getDomain()) ||
          !ll.isDefinedOutsideOfLoop(r.getFn()))
        return;
      auto &groups = loops[loop];
      for (auto &g : groups)
        if (sameBatch(g.front(), r)) {
          g.push_back(r);
          return;
        }
      groups.push_back({r});
    });
    for (auto &[loop, groups] : loops) {
      WalkResult suspends = loop->walk([](Operation *o) {
        return isa<work::WorkDialect>(o->getDialect()) ? WalkResult::interrupt()
                                                       : WalkResult::advance();
      });
      if (suspends.wasInterrupted())
        continue;
      for (auto &g : groups) {
        low.bufferInLoop(loop, g);
        batched += g.size();
      }
    }
  }

  /// Runs of crystal retirements of one domain and function in a block.
  void batchBlocks(FunctionOpInterface fn, SyncLowering &low) {
    SmallVector<SmallVector<sync::RetireOp>> runs;
    fn->walk([&](Block *block) {
      SmallVector<SmallVector<sync::RetireOp>> open;
      auto close = [&] {
        for (auto &r : open)
          if (r.size() > 1)
            runs.push_back(std::move(r));
        open.clear();
      };
      for (Operation &op : *block) {
        auto r = dyn_cast<sync::RetireOp>(op);
        if (r && crystal(r)) {
          auto it = llvm::find_if(
              open, [&](auto &run) { return sameBatch(run.front(), r); });
          if (it != open.end())
            it->push_back(r);
          else
            open.push_back({r});
        } else if (!transparent(&op)) {
          close();
        }
      }
      close();
    });
    for (auto &run : runs) {
      SmallVector<Value> nodes;
      for (sync::RetireOp r : run)
        nodes.push_back(r.getNode());
      low.retireNow(run.back(), run.front().getDomain(), nodes,
                    run.front().getFn());
      for (sync::RetireOp r : run)
        r.erase();
      batched += run.size();
    }
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = &getContext();
    SymbolTable table(module);
    ring0::GuestCalls calls(table);
    SyncLowering low{calls, LLVM::LLVMPointerType::get(ctx),
                     IntegerType::get(ctx, 64)};
    // Optimisation and lowering stay inside each function: the functions
    // run concurrently, the runtime declarations they need are inserted
    // afterwards (GuestCalls::flush, in name order).
    calls.beginConcurrent();
    (void)ring0::forEachTopLevelOp(module, [&](Operation *top) -> LogicalResult {
      auto fn = dyn_cast<FunctionOpInterface>(top);
      if (fn && !fn.isExternal()) {
        SyncOptimizer opt;
        opt.coalesceScopes(fn);
        opt.elide(fn);
        opt.dropRedundant(fn);
        batchLoops(fn, low);
        batchBlocks(fn, low);
        elided += opt.elided;
        coalesced += opt.coalesced;
      }
      SmallVector<Operation *> ops;
      top->walk([&](Operation *op) {
        if (isa<sync::SyncDialect>(op->getDialect()))
          ops.push_back(op);
      });
      for (Operation *op : ops)
        low.lower(op);
      return success();
    });
    calls.flush();
    if (calls.failed())
      signalPassFailure();
  }
};

} // namespace
