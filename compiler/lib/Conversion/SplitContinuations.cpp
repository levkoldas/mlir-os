// ring0-split-continuations: lazy frames for continuations run by work.run
// (spec 4.1: "allocate suspended state only on the path that actually
// suspends").
//
// A coroutine ramp allocates its frame before the body runs, because
// values live across a suspension are spilled to the frame from the first
// instruction on.  C++ coroutines avoid the allocation only when the
// whole lifetime is visible to the caller (HALO: R. Smith & G. Nishanov,
// P0981R0 "Halo: coroutine Heap Allocation eLision Optimization: the joint
// response", 2018; LLVM's CoroElide); Rust's async state machines are
// values the caller
// places, so the "frame" is wherever the future lives.  A work.run
// continuation escapes to its waker as soon as it suspends, so neither
// applies.  Instead the continuation is split into two clones (the
// "eager start" of Kotlin's suspend functions and of Folly/cppcoro's
// eagerly started tasks, generalised to the first real suspension):
//
//   @F__run_<class>(arg)        an ordinary function: the body on the
//       caller's stack.  At every suspension point it first asks whether
//       the point would suspend (work.wait / work.await: wait_signalled;
//       work.yield, work.group_wait and work.periodic always do); if not it
//       continues with the point's result (wait_value).  If so it stores
//       the values live there into a stack record and executes
//         work.handoff @F__resume(spill, k)
//       which allocates the frame, copies the record and enters the resume
//       form at point k on this task until it suspends; then it returns.
//       Without memory for the frame it performs the point itself
//       (stackful: blocks) and carries on, so work.run cannot fail.
//   @F__resume(spill, k)        the continuation (work.continuation,
//       work.resume_points = n): entry copies the record into a frame-
//       resident area and switches on k to the block that starts with
//       suspension point k; every value that crosses a block boundary is
//       demoted to a slot of that area (stored at its definition, loaded at
//       each use in another block; LLVM's SROA promotes them again before
//       CoroSplit, which then keeps in the frame only those live across a
//       suspension).  Operand-free, effect-free definitions (constants,
//       symbol addresses, layout sizes) are rematerialised instead.
//
// A body that never suspends allocates nothing; one that suspends pays one
// frame allocation, as with work.start, plus copying its live values once.
// Soundness: the record holds every demoted value that dominates the
// point, a superset of those live there (in strict SSA a value live at a
// point dominates it); a stack address cannot move into the frame, so a
// continuation with a stack allocation (an op allocating on
// AutomaticAllocationScopeResource) is rejected, as are crossing values
// of types without an 8-byte slot form (integers up to 64 bits, index,
// f16/f32/f64, !llvm.ptr are accepted).
//
// Runs after convert-scf-to-cf (points are then directly in the function
// body; a work.periodic op is a point as a whole) and before
// ring0-expand-work, so work.await is still one op.  O(ops + uses) per
// continuation plus O(points x demoted values) stores in the inline clone.
//
// Serial: each work.run continuation is cloned into its run and resume
// functions, which are inserted into the module and referenced from each
// other.  Measured over the 878 guest modules of both images (r0-opt
// --ring0-guest-lowering --mlir-timing, 4 modules at a time, 2026-12-18):
// ring0-split-continuations took 1.56 s in all, against 1.67 s for ring0-keep-
// asm-uses (which reads one attribute: the per-pass floor of pass bookkeeping
// and the verifier), so its own work is within that floor, against 390 ms of
// r0-lower per module (346.8 s over 890): running it per function cannot
// shorten a build measurably.
#include "Common.h"
#include "ring0/Dialects.h"
#include "ring0/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"

using namespace mlir;
namespace work = ring0::work;

namespace ring0 {
#define GEN_PASS_DEF_SPLITCONTINUATIONS
#include "ring0/Passes.h.inc"
} // namespace ring0

namespace {

constexpr StringLiteral kContinuation = "work.continuation";
constexpr StringLiteral kResumePoints = "work.resume_points";
constexpr int64_t kSlot = 8;

struct SplitContinuationsPass
    : ring0::impl::SplitContinuationsBase<SplitContinuationsPass> {
  void runOnOperation() override;
};

/// The op of `fn`'s body (a top-level op) that contains `op`.
Operation *topLevel(Operation *op, func::FuncOp fn) {
  while (op->getParentOp() != fn.getOperation())
    op = op->getParentOp();
  return op;
}

/// Definitions recomputed at each use instead of being stored.
bool rematerializable(Operation *op) {
  return op && op->getNumOperands() == 0 && op->getNumRegions() == 0 &&
         op->getNumResults() == 1 && isMemoryEffectFree(op);
}

bool slotType(Type t) {
  if (auto it = dyn_cast<IntegerType>(t))
    return it.getWidth() <= 64;
  return isa<IndexType, LLVM::LLVMPointerType, Float16Type, Float32Type,
             Float64Type>(t);
}

bool allocatesStack(Operation *op) {
  auto iface = dyn_cast<MemoryEffectOpInterface>(op);
  if (!iface)
    return false;
  SmallVector<MemoryEffects::EffectInstance> effects;
  iface.getEffects(effects);
  return llvm::any_of(effects, [](const MemoryEffects::EffectInstance &e) {
    return isa<MemoryEffects::Allocate>(e.getEffect()) &&
           e.getResource() ==
               SideEffects::AutomaticAllocationScopeResource::get();
  });
}

/// The shape of one continuation: its points (each the first op of its
/// block, in order) and the demoted values (slot i = index i).
struct Shape {
  SmallVector<Operation *> points;
  llvm::SetVector<Value> demoted;
};

/// Validates `fn`, splits its blocks so each suspension point starts a
/// block and collects the values that cross a block boundary.
FailureOr<Shape> analyse(func::FuncOp fn) {
  Shape shape;
  WalkResult walk = fn.getBody().walk([&](Operation *op) {
    if (allocatesStack(op)) {
      op->emitOpError("in a continuation run by work.run: a stack address "
                      "cannot move into its frame");
      return WalkResult::interrupt();
    }
    auto s = dyn_cast<ring0::SchedulingOpInterface>(op);
    if (!s || s.getSchedulingKind() == ring0::SchedulingOpInterface::kNone)
      return WalkResult::advance();
    if (s.getSchedulingKind() == ring0::SchedulingOpInterface::kBlocks) {
      op->emitOpError("in a continuation would block its executor; wait on "
                      "a wait object instead");
      return WalkResult::interrupt();
    }
    Operation *top = topLevel(op, fn);
    if (top != op && !isa<work::PeriodicOp>(top)) {
      op->emitOpError("in a continuation must be in CFG form (run "
                      "convert-scf-to-cf first)");
      return WalkResult::interrupt();
    }
    if (top == op)
      shape.points.push_back(op);
    return WalkResult::advance();
  });
  if (walk.wasInterrupted())
    return failure();
  // Each point starts a block without arguments: the resume form's
  // dispatch enters there with no operands (a block's arguments are values
  // crossing into the split-off rest and are demoted like any other).
  for (Operation *p : shape.points) {
    Block *b = p->getBlock();
    if (p == &b->front() && b->getNumArguments() == 0)
      continue;
    Block *rest = b->splitBlock(p);
    OpBuilder ob = OpBuilder::atBlockEnd(b);
    cf::BranchOp::create(ob, p->getLoc(), rest);
  }

  auto consider = [&](Value v, Block *home) -> LogicalResult {
    if (rematerializable(v.getDefiningOp()))
      return success();
    bool crosses = llvm::any_of(v.getUses(), [&](OpOperand &u) {
      return topLevel(u.getOwner(), fn)->getBlock() != home;
    });
    if (!crosses)
      return success();
    if (!slotType(v.getType()))
      return emitError(v.getLoc())
             << "value of type " << v.getType()
             << " crosses a suspension block of a continuation run by "
                "work.run; only integers, index, floats and !llvm.ptr "
                "have a spill slot";
    shape.demoted.insert(v);
    return success();
  };
  for (Block &b : fn.getBody()) {
    for (BlockArgument a : b.getArguments())
      if (failed(consider(a, &b)))
        return failure();
    for (Operation &op : b)
      for (Value r : op.getResults())
        if (failed(consider(r, &b)))
          return failure();
  }
  return shape;
}

Value slotAddr(OpBuilder &b, Location loc, Value base, unsigned i) {
  Type ptr = LLVM::LLVMPointerType::get(b.getContext());
  return LLVM::GEPOp::create(b, loc, ptr, b.getI8Type(), base,
                             ArrayRef<LLVM::GEPArg>{int32_t(i * kSlot)},
                             LLVM::GEPNoWrapFlags::inbounds);
}

void storeSlot(OpBuilder &b, Location loc, Value base, unsigned i, Value v) {
  if (isa<IndexType>(v.getType()))
    v = arith::IndexCastOp::create(b, loc, b.getI64Type(), v);
  LLVM::StoreOp::create(b, loc, v, slotAddr(b, loc, base, i));
}

Value loadSlot(OpBuilder &b, Location loc, Value base, unsigned i, Type t) {
  Type st = isa<IndexType>(t) ? b.getI64Type() : t;
  Value v = LLVM::LoadOp::create(b, loc, st, slotAddr(b, loc, base, i));
  if (isa<IndexType>(t))
    v = arith::IndexCastOp::create(b, loc, t, v);
  return v;
}

/// The resume form: a continuation (spill, k) entering at point k.
func::FuncOp buildResume(func::FuncOp fn, const Shape &shape,
                         SymbolTable &table) {
  MLIRContext *ctx = fn.getContext();
  Location loc = fn.getLoc();
  Type ptr = LLVM::LLVMPointerType::get(ctx);
  Type i64 = IntegerType::get(ctx, 64);
  IRMapping map;
  func::FuncOp g = fn.clone(map);
  g.setSymName((fn.getSymName() + "__resume").str());
  g.setPrivate();
  g.setType(FunctionType::get(ctx, {ptr, i64}, {}));
  g->setAttr(kResumePoints,
             IntegerAttr::get(i64, static_cast<int64_t>(shape.points.size())));
  g.removeArgAttrsAttr();
  table.insert(g);

  Region &body = g.getBody();
  Block *disp = new Block();
  body.getBlocks().push_front(disp);
  Value spill = disp->addArgument(ptr, loc);
  Value point = disp->addArgument(i64, loc);
  OpBuilder b = OpBuilder::atBlockEnd(disp);
  Value area;
  if (!shape.demoted.empty()) {
    int64_t bytes = kSlot * static_cast<int64_t>(shape.demoted.size());
    Value len = LLVM::ConstantOp::create(b, loc, i64, bytes);
    area = LLVM::AllocaOp::create(b, loc, ptr, b.getI8Type(), len, kSlot);
    LLVM::MemcpyOp::create(b, loc, area, spill, len, /*isVolatile=*/false);
  }

  // Rematerialised definitions used in other blocks: one copy in the entry.
  SmallVector<Operation *> remat;
  for (Block &blk : llvm::drop_begin(body))
    for (Operation &op : blk)
      if (rematerializable(&op))
        remat.push_back(&op);
  for (Operation *op : remat) {
    Value r = op->getResult(0);
    Block *home = op->getBlock();
    SmallVector<OpOperand *> far;
    for (OpOperand &u : r.getUses())
      if (topLevel(u.getOwner(), g)->getBlock() != home)
        far.push_back(&u);
    if (far.empty())
      continue;
    Value copy = b.clone(*op)->getResult(0);
    for (OpOperand *u : far)
      u->set(copy);
  }

  // Demoted values: stored at their definition, loaded where used in
  // another block.
  for (auto [i, orig] : llvm::enumerate(shape.demoted)) {
    Value v = map.lookup(orig);
    Block *home = isa<BlockArgument>(v) ? cast<BlockArgument>(v).getOwner()
                                        : v.getDefiningOp()->getBlock();
    SmallVector<OpOperand *> far;
    for (OpOperand &u : v.getUses())
      if (topLevel(u.getOwner(), g)->getBlock() != home)
        far.push_back(&u);
    OpBuilder sb(ctx);
    if (auto a = dyn_cast<BlockArgument>(v))
      sb.setInsertionPointToStart(a.getOwner());
    else
      sb.setInsertionPointAfter(v.getDefiningOp());
    storeSlot(sb, v.getLoc(), area, i, v);
    for (OpOperand *u : far) {
      OpBuilder lb(topLevel(u->getOwner(), g));
      u->set(loadSlot(lb, v.getLoc(), area, i, v.getType()));
    }
  }

  Block *trap = new Block();
  body.push_back(trap);
  OpBuilder tb = OpBuilder::atBlockEnd(trap);
  LLVM::UnreachableOp::create(tb, loc);
  SmallVector<APInt> cases;
  SmallVector<Block *> dests;
  for (auto [k, p] : llvm::enumerate(shape.points)) {
    cases.push_back(APInt(64, k + 1));
    dests.push_back(map.lookup(p)->getBlock());
  }
  cf::SwitchOp::create(b, loc, point, trap, ValueRange{},
                       ArrayRef<APInt>(cases), BlockRange(dests),
                       SmallVector<ValueRange>(dests.size(), ValueRange{}));
  IRRewriter rewriter(ctx);
  (void)eraseUnreachableBlocks(rewriter, body);
  return g;
}

/// The inline form run by work.run with class `cls`.
func::FuncOp buildRun(func::FuncOp fn, const Shape &shape, func::FuncOp resume,
                      work::TaskClass cls, SymbolTable &table,
                      ring0::GuestCalls &calls) {
  MLIRContext *ctx = fn.getContext();
  Location loc = fn.getLoc();
  Type ptr = LLVM::LLVMPointerType::get(ctx);
  Type i1 = IntegerType::get(ctx, 1), i64 = IntegerType::get(ctx, 64);
  IRMapping map;
  func::FuncOp e = fn.clone(map);
  e.setSymName(
      (fn.getSymName() + "__run_" + work::stringifyTaskClass(cls)).str());
  e.setPrivate();
  e->removeAttr(kContinuation);
  table.insert(e);
  if (shape.points.empty())
    return e;

  Block *entry = &e.getBody().front();
  OpBuilder eb = OpBuilder::atBlockBegin(entry);
  Value spill;
  if (!shape.demoted.empty()) {
    int64_t bytes = kSlot * static_cast<int64_t>(shape.demoted.size());
    Value len = LLVM::ConstantOp::create(eb, loc, i64, bytes);
    spill = LLVM::AllocaOp::create(eb, loc, ptr, eb.getI8Type(), len, kSlot);
  } else {
    spill = LLVM::ZeroOp::create(eb, loc, ptr);
  }

  // The values each point stores: the demoted ones that dominate it.
  DominanceInfo dom(e);
  SmallVector<SmallVector<std::pair<unsigned, Value>>> live;
  for (Operation *p : shape.points) {
    Operation *ep = map.lookup(p);
    auto &l = live.emplace_back();
    for (auto [i, orig] : llvm::enumerate(shape.demoted)) {
      Value v = map.lookup(orig);
      if (dom.properlyDominates(v, ep))
        l.push_back({static_cast<unsigned>(i), v});
    }
  }

  DenseMap<Value, Value> renamed;
  for (auto [k, p] : llvm::enumerate(shape.points)) {
    Operation *ep = map.lookup(p);
    Location l = ep->getLoc();
    Block *head = ep->getBlock();
    Block *slow = head->splitBlock(ep); // starts with the point
    Block *tryB = new Block();
    tryB->insertBefore(slow);
    Block *done = new Block();
    done->insertBefore(slow);

    OpBuilder hb = OpBuilder::atBlockEnd(head);
    Value obj;
    if (auto w = dyn_cast<work::WaitOp>(ep))
      obj = w.getObject();
    else if (auto a = dyn_cast<work::AwaitOp>(ep))
      obj = a.getObject();
    if (obj) {
      // Not suspending: the point's results without the point.
      Block *after = slow->splitBlock(ep->getNextNode());
      SmallVector<Value> args;
      for (Value r : ep->getResults())
        args.push_back(after->addArgument(r.getType(), r.getLoc()));
      for (auto [r, a] : llvm::zip(ep->getResults(), args)) {
        r.replaceAllUsesWith(a);
        renamed[r] = a; // later points store the merged value
      }
      OpBuilder sb = OpBuilder::atBlockEnd(slow);
      cf::BranchOp::create(sb, l, after, ep->getResults());
      Block *fast = new Block();
      fast->insertBefore(slow);
      OpBuilder fb = OpBuilder::atBlockEnd(fast);
      SmallVector<Value> res{calls.call(fb, l, "wait_value", i64, {obj})};
      if (isa<work::AwaitOp>(ep))
        res.push_back(arith::ConstantOp::create(fb, l, fb.getBoolAttr(false)));
      cf::BranchOp::create(fb, l, after, res);
      Value ready = calls.call(hb, l, "wait_signalled", i1, {obj});
      cf::CondBranchOp::create(hb, l, ready, fast, tryB);
    } else {
      cf::BranchOp::create(hb, l, tryB);
    }

    OpBuilder tb = OpBuilder::atBlockEnd(tryB);
    for (auto [i, v] : live[k])
      storeSlot(tb, l, spill, i, renamed.lookup_or(v, v));
    Value kv = arith::ConstantOp::create(
        tb, l, tb.getI64IntegerAttr(static_cast<int64_t>(k + 1)));
    Value entered = work::HandoffOp::create(
        tb, l, i1, FlatSymbolRefAttr::get(resume.getSymNameAttr()), spill, kv,
        work::TaskClassAttr::get(ctx, cls));
    cf::CondBranchOp::create(tb, l, entered, done, slow);
    OpBuilder db = OpBuilder::atBlockEnd(done);
    func::ReturnOp::create(db, l);
  }
  return e;
}

void SplitContinuationsPass::runOnOperation() {
  ModuleOp module = getOperation();
  SymbolTable table(module);
  ring0::GuestCalls calls(table);

  // work.run sites grouped by continuation, in module order.
  llvm::MapVector<func::FuncOp, SmallVector<work::RunOp>> runs;
  WalkResult walk = module.walk([&](work::RunOp op) {
    auto parent = op->getParentOfType<func::FuncOp>();
    if (parent && parent->hasAttr(kContinuation)) {
      op->emitOpError("in a continuation would block its executor; use "
                      "work.start");
      return WalkResult::interrupt();
    }
    runs[table.lookup<func::FuncOp>(op.getFn())].push_back(op);
    return WalkResult::advance();
  });
  if (walk.wasInterrupted())
    return signalPassFailure();

  for (auto &[fn, sites] : runs) {
    if (fn.isExternal()) {
      sites.front()->emitOpError("needs the body of '")
          << fn.getSymName() << "' in this module";
      return signalPassFailure();
    }
    FailureOr<Shape> shape = analyse(fn);
    if (failed(shape))
      return signalPassFailure();
    func::FuncOp resume;
    if (!shape->points.empty())
      resume = buildResume(fn, *shape, table);
    llvm::SmallDenseMap<unsigned, func::FuncOp> byClass;
    for (work::RunOp op : sites) {
      work::TaskClass cls = op.getTaskClass();
      func::FuncOp &e = byClass[static_cast<unsigned>(cls)];
      if (!e)
        e = buildRun(fn, *shape, resume, cls, table, calls);
      OpBuilder b(op);
      func::CallOp::create(b, op.getLoc(), e, ValueRange{op.getArg()});
      op.erase();
    }
    numRuns += sites.size();
    numPoints += shape->points.size();
    numSpilled += shape->demoted.size();
    if (SymbolTable::symbolKnownUseEmpty(fn, module))
      table.erase(fn);
  }
  if (calls.failed())
    signalPassFailure();
}

} // namespace
