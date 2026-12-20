// Lowering of the `work` dialect.
//
// Stackful code: every op becomes a direct call into guest/sched.
// Continuation functions (`work.continuation`) become LLVM switched-resume
// coroutines:
//   ramp:   frame = work_frame_alloc(coro.size); null -> return null;
//           coro.begin; suspend (the body first runs on the executor)
//   handoff (the resume form of a work.run continuation, built by
//           ring0-split-continuations): work_frame_enter(ramp, spill,
//           point, class) calls ramp(spill, point) and resumes the new
//           frame on the calling task (the body copies the live values
//           from spill and enters at the suspension point)
//   wait:   save; if (!wait_register(obj, frame)) suspend; wait_value(obj)
//   yield:  save; work_frame_ready(frame); suspend
//   return: final suspend; the executor destroys the frame, which runs
//           work_frame_free(coro.free).
// LLVM's CoroSplit (in the default O2 pipeline) then computes suspension
// liveness and places only the values live across a suspension in the
// frame (spec 23.5).
//
// Fork/join groups: group_new / group_spawn / group_wait become
// work_group_* calls; in a continuation group_wait is a suspension point:
//   save; if (!work_group_seal(g) && !wait_register(waitobj(g), frame))
//   suspend; work_group_free(g)
//
// Parallel loops (Tapir's argument, Schardl, Moses & Leiserson, PPoPP
// 2017: keep the parallel loop in the IR through optimisation and outline
// late): each work.parallel_for, outermost first, is outlined into
//   func.func private @<fn>__pfor<k>(%env: !llvm.ptr, %lo: i64, %hi: i64)
// which loads the loop's captured values from %env (an LLVM struct in the
// enclosing function's entry-block alloca, filled before the call; an index
// is stored as i64 and a memref as its LLVM descriptor; constants are
// cloned into the body instead) and runs iterations
// [lo, hi) in a CFG loop; the op becomes
//   work_parallel_for(@body, env, lower, upper, grain | 0, cost, class | -1)
// or, for a `blocking` loop (eager fork, see WorkOps.td),
//   work_parallel_for_blocking(@body, env, lower, upper, grain | 0, class | -1)
// where cost is the body's static size (operations, calls weighted 32), the
// runtime's first estimate of the time per iteration, and class the
// op's task class (-1: derived from the caller).  Processing the
// outermost loop first puts a nested loop's environment in the outlined
// function's frame, one per running chunk.  O(body size) per loop.
//
// Parallel reductions (work.parallel_reduce) outline to
//   body(env, lo, hi) -> partial   (the chunk folded from the identity)
// and call work_parallel_reduce(body, env, lb, ub, grain, cost, kind).
// LLVM 23 has no Tapir detach/reattach/sync (Schardl et al.'s Tapir lives
// in the OpenCilk fork), so the fork/join structure reaches LLVM as the
// outlined chunk loop marked parallel: every memory access of the body
// joins one access group named by the latch's llvm.loop
// parallel_accesses (plus mustprogress), the LangRef's statement that
// iterations carry no dependence - true by the op's contract - which
// LoopAccessAnalysis uses to vectorise without runtime alias checks.  The
// spawn/sync points themselves stay runtime calls (lazy binary splitting).
//
// Granularity at compile time: a loop or reduction with constant bounds
// whose static work (trip count x iteration cost) is within
// `serial-budget`, that is not `blocking` and has no `grain`, runs inline
// as a plain loop - no environment, task or group, and so also valid in a
// continuation without suspending its frame (a static cut-off below which
// parallel execution cannot pay for its spawns, as in Cilk's coarsening
// and Acar et al.'s granularity control).  An explicit grain is the
// author's statement of the stealable unit, which the static estimate
// cannot overrule: it counts a call as 32 whatever the callee does, so the
// two-way fork of tls_hs_peer_chain (two public-key checks of about 1 ms,
// static cost under 100) and the eight LZW frame decodes of a GIF ran
// inline; such loops reach the runtime, which splits them lazily.
//
// Scheduling points come from ring0::SchedulingOpInterface: in a
// continuation every `suspends` op is a suspension (work.wait, work.yield,
// work.group_wait, work.yield_check: every K-th pass asks
// work_frame_yield_wanted(frame) and then yields) and every `blocks` op an
// error; constant-size allocas stay in the coroutine's entry block so
// CoroSplit places those live across a suspension in the frame.
// work.fire / work.mode_dispatch (r0-gen sdf) become the kernel call and
// one llvm.switch.
//
// Serial: it outlines each parallel loop into a new function of the module,
// outermost first, and lowers the loops nested in the outlined function after
// it exists (and continuations into coroutines whose ramps and handoffs are
// new module functions); the module changes throughout.  Measured over the 878
// guest modules of both images (r0-opt --ring0-guest-lowering --mlir-timing, 4
// modules at a time, 2026-12-18): ring0-lower-work took 1.87 s in all, against
// 1.67 s for ring0-keep-asm-uses (which reads one attribute: the per-pass
// floor of pass bookkeeping and the verifier), so its own work is about 0.22
// ms per module against 390 ms of r0-lower per module (346.8 s over 890):
// running it per function cannot shorten a build measurably.
#include "ring0/Dialects.h"
#include "ring0/Passes.h"
#include "Common.h"

#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
namespace work = ring0::work;

namespace ring0 {
#define GEN_PASS_DEF_LOWERWORK
#include "ring0/Passes.h.inc"
} // namespace ring0

namespace {

constexpr StringLiteral kContinuation = "work.continuation";

struct LowerWorkPass : ring0::impl::LowerWorkBase<LowerWorkPass> {
  using Base::Base;
  void runOnOperation() override;
  LogicalResult lowerContinuation(func::FuncOp fn, ring0::GuestCalls &calls);
  LogicalResult outlineLoop(Operation *op, SymbolTable &table,
                            ring0::GuestCalls &calls);
  void serialize(Operation *op);
};

/// Static size of one iteration: operations, a call counted as 32.
int64_t iterationCost(Region &body) {
  int64_t cost = 0;
  body.walk([&](Operation *op) {
    cost += isa<func::CallOp, LLVM::CallOp>(op) ? 32 : 1;
  });
  return cost;
}

/// The reduction kind of a work.parallel_reduce (none for parallel_for).
std::optional<work::ReduceKind> reduceKind(Operation *op) {
  if (auto r = dyn_cast<work::ParallelReduceOp>(op))
    return r.getKind();
  return std::nullopt;
}

int64_t identity(work::ReduceKind k) {
  switch (k) {
  case work::ReduceKind::addi:
  case work::ReduceKind::ori:
  case work::ReduceKind::xori:
  case work::ReduceKind::maxui:
    return 0;
  case work::ReduceKind::muli:
    return 1;
  case work::ReduceKind::andi:
  case work::ReduceKind::minui:
    return -1;
  case work::ReduceKind::minsi:
    return INT64_MAX;
  case work::ReduceKind::maxsi:
    return INT64_MIN;
  }
  llvm_unreachable("reduce kind");
}

Value combine(OpBuilder &b, Location loc, work::ReduceKind k, Value x,
              Value y) {
  switch (k) {
  case work::ReduceKind::addi:
    return LLVM::AddOp::create(b, loc, x, y);
  case work::ReduceKind::muli:
    return LLVM::MulOp::create(b, loc, x, y);
  case work::ReduceKind::andi:
    return LLVM::AndOp::create(b, loc, x, y);
  case work::ReduceKind::ori:
    return LLVM::OrOp::create(b, loc, x, y);
  case work::ReduceKind::xori:
    return LLVM::XOrOp::create(b, loc, x, y);
  case work::ReduceKind::minsi:
    return LLVM::SMinOp::create(b, loc, x, y);
  case work::ReduceKind::maxsi:
    return LLVM::SMaxOp::create(b, loc, x, y);
  case work::ReduceKind::minui:
    return LLVM::UMinOp::create(b, loc, x, y);
  case work::ReduceKind::maxui:
    return LLVM::UMaxOp::create(b, loc, x, y);
  }
  llvm_unreachable("reduce kind");
}

/// Builds the sequential loop over iterations [lo, hi) of a parallel loop
/// body in `dst` before `before`, entered from `pred` (whose terminator the
/// caller creates: a branch to the returned header with (lo, identity)).
/// The body's blocks move (`map` null) or are cloned (`map` given).
/// Returns (header, exit); the exit block takes the reduction result
/// (reductions only).  With `parallel`, the loop is marked as LLVM parallel
/// loop: every memory access of the body joins one access group named by
/// the latch's llvm.loop parallel_accesses (iterations of a parallel loop
/// carry no dependence, the contract of the op).
std::pair<Block *, Block *> buildChunkLoop(Operation *op, Region &dst,
                                           Region::iterator before,
                                           Value hi, IRMapping *map,
                                           bool parallel) {
  MLIRContext *ctx = op->getContext();
  Location loc = op->getLoc();
  Type i64 = IntegerType::get(ctx, 64);
  std::optional<work::ReduceKind> kind = reduceKind(op);
  Region &body = op->getRegion(0);
  Block *header = new Block();
  header->addArgument(i64, loc);
  Value acc = kind ? header->addArgument(i64, loc) : Value();
  Block *latch = new Block();
  latch->addArgument(i64, loc);
  if (kind)
    latch->addArgument(i64, loc);
  Block *exit = new Block();
  Value result = kind ? exit->addArgument(i64, loc) : Value();
  (void)result;
  dst.getBlocks().insert(before, header);

  // Body after the header; its entry block takes the iteration.
  Block *first;
  SmallVector<Block *> bodyBlocks;
  if (map) {
    body.cloneInto(&dst, before, *map);
    first = map->lookup(&body.front());
    for (Block &b : body)
      bodyBlocks.push_back(map->lookup(&b));
  } else {
    first = &body.front();
    for (Block &b : body)
      bodyBlocks.push_back(&b);
    dst.getBlocks().splice(before, body.getBlocks());
  }
  dst.getBlocks().insert(before, latch);
  dst.getBlocks().insert(before, exit);

  OpBuilder hb = OpBuilder::atBlockEnd(header);
  Value iv = header->getArgument(0);
  Value more = LLVM::ICmpOp::create(hb, loc, LLVM::ICmpPredicate::slt, iv, hi);
  SmallVector<Value> exitArgs;
  if (kind)
    exitArgs.push_back(acc);
  LLVM::CondBrOp::create(hb, loc, more, first, ValueRange{iv}, exit,
                         ValueRange(exitArgs));
  OpBuilder lb = OpBuilder::atBlockEnd(latch);
  Value one = LLVM::ConstantOp::create(lb, loc, i64, 1);
  Value next = LLVM::AddOp::create(lb, loc, latch->getArgument(0), one);
  SmallVector<Value> back{next};
  if (kind)
    back.push_back(combine(lb, loc, *kind, acc, latch->getArgument(1)));
  auto br = LLVM::BrOp::create(lb, loc, ValueRange(back), header);

  // Each iteration's end continues at the latch with its own number (and,
  // for a reduction, its value); only this loop's terminators: a nested
  // loop's stay with it.
  Value firstIv = first->getArgument(0);
  for (Block *b : bodyBlocks) {
    Operation *t = b->getTerminator();
    if (!isa<work::ParallelYieldOp, work::ReduceYieldOp>(t))
      continue;
    OpBuilder yb(t);
    SmallVector<Value> args{firstIv};
    if (auto ry = dyn_cast<work::ReduceYieldOp>(t))
      args.push_back(ry.getValue());
    LLVM::BrOp::create(yb, t->getLoc(), ValueRange(args), latch);
    t->erase();
  }

  if (parallel) {
    auto group = LLVM::AccessGroupAttr::get(ctx);
    auto groups = ArrayAttr::get(ctx, {group});
    for (Block *b : bodyBlocks)
      b->walk([&](LLVM::AccessGroupOpInterface a) { a.setAccessGroups(groups); });
    br.setLoopAnnotationAttr(LLVM::LoopAnnotationAttr::get(
        ctx, {}, {}, {}, {}, {}, {}, {}, {}, {}, {},
        /*mustProgress=*/BoolAttr::get(ctx, true), {}, {}, {},
        ArrayRef<LLVM::AccessGroupAttr>{group}));
  }
  return {header, exit};
}

/// Runs a parallel loop or reduction inline as a sequential loop in its
/// own function (static work within the budget, see the header).
void LowerWorkPass::serialize(Operation *op) {
  MLIRContext *ctx = &getContext();
  Location loc = op->getLoc();
  Type i64 = IntegerType::get(ctx, 64);
  Block *head = op->getBlock();
  Block *tail = head->splitBlock(op);
  Region &dst = *head->getParent();
  Value lower = op->getOperand(0), upper = op->getOperand(1);
  std::optional<work::ReduceKind> kind = reduceKind(op);
  auto [header, exit] = buildChunkLoop(op, dst, Region::iterator(tail), upper,
                                       /*map=*/nullptr, /*parallel=*/false);
  OpBuilder b = OpBuilder::atBlockEnd(head);
  SmallVector<Value> init{lower};
  if (kind)
    init.push_back(LLVM::ConstantOp::create(b, loc, i64, identity(*kind)));
  LLVM::BrOp::create(b, loc, ValueRange(init), header);
  OpBuilder eb = OpBuilder::atBlockEnd(exit);
  LLVM::BrOp::create(eb, loc, ValueRange{}, tail);
  if (kind)
    op->getResult(0).replaceAllUsesWith(exit->getArgument(0));
  op->erase();
  ++serialized;
}

LogicalResult LowerWorkPass::outlineLoop(Operation *op, SymbolTable &table,
                                         ring0::GuestCalls &calls) {
  MLIRContext *ctx = &getContext();
  Location loc = op->getLoc();
  Type ptr = LLVM::LLVMPointerType::get(ctx);
  Type i32 = IntegerType::get(ctx, 32), i64 = IntegerType::get(ctx, 64);
  Region &body = op->getRegion(0);
  std::optional<work::ReduceKind> kind = reduceKind(op);
  auto parent = op->getParentOfType<func::FuncOp>();
  if (!parent)
    return op->emitOpError("must be inside a func.func");

  // Values from above: constants are cloned, the rest captured.
  llvm::SetVector<Value> above;
  getUsedValuesDefinedAbove(body, above);
  SmallVector<Value> captures;
  SmallVector<Operation *> constants;
  for (Value v : above) {
    Operation *def = v.getDefiningOp();
    if (def && def->hasTrait<OpTrait::ConstantLike>() &&
        def->getNumResults() == 1) {
      constants.push_back(def);
      continue;
    }
    if (!LLVM::isCompatibleType(v.getType()) && !v.getType().isIndex() &&
        !isa<MemRefType>(v.getType()))
      return op->emitOpError("captures a value of type ")
             << v.getType() << ", which has no LLVM layout";
    captures.push_back(v);
  }
  // An index travels as i64, a memref as its LLVM descriptor (the struct
  // finalize-memref-to-llvm gives it; the casts around it fold away).
  LLVMTypeConverter converter(ctx);
  auto fieldType = [&](Type t) -> Type {
    if (t.isIndex())
      return i64;
    if (isa<MemRefType>(t))
      return converter.convertType(t);
    return t;
  };
  auto toField = [&](OpBuilder &b, Value v) -> Value {
    Type f = fieldType(v.getType());
    if (f == v.getType())
      return v;
    if (v.getType().isIndex())
      return arith::IndexCastOp::create(b, loc, i64, v);
    return UnrealizedConversionCastOp::create(b, loc, f, v).getResult(0);
  };
  auto fromField = [&](OpBuilder &b, Value f, Type t) -> Value {
    if (f.getType() == t)
      return f;
    if (t.isIndex())
      return arith::IndexCastOp::create(b, loc, t, f);
    return UnrealizedConversionCastOp::create(b, loc, t, f).getResult(0);
  };
  SmallVector<Type> fieldTypes;
  for (Value v : captures) {
    Type f = fieldType(v.getType());
    if (!f)
      return op->emitOpError("captures a memref of type ")
             << v.getType() << " without an LLVM descriptor";
    fieldTypes.push_back(f);
  }
  auto envType = LLVM::LLVMStructType::getLiteral(ctx, fieldTypes);

  // The outlined body: (env, lo, hi) [-> partial result].
  OpBuilder mb(ctx);
  mb.setInsertionPointAfter(parent);
  auto fn = func::FuncOp::create(
      mb, loc, (parent.getSymName() + (kind ? "__preduce" : "__pfor")).str(),
      FunctionType::get(ctx, {ptr, i64, i64},
                        kind ? TypeRange{i64} : TypeRange{}));
  fn.setPrivate();
  table.insert(fn); // renames on a clash
  Block *entry = fn.addEntryBlock();
  Value env = entry->getArgument(0), lo = entry->getArgument(1),
        hi = entry->getArgument(2);
  OpBuilder fb = OpBuilder::atBlockEnd(entry);
  IRMapping map;
  for (Operation *c : constants)
    map.map(c->getResult(0), fb.clone(*c)->getResult(0));
  for (auto [k, v] : llvm::enumerate(captures)) {
    Value addr = LLVM::GEPOp::create(
        fb, loc, ptr, envType, env,
        ArrayRef<LLVM::GEPArg>{0, static_cast<int32_t>(k)});
    Value f = LLVM::LoadOp::create(fb, loc, fieldTypes[k], addr);
    map.map(v, fromField(fb, f, v.getType()));
  }
  auto [header, exit] = buildChunkLoop(op, fn.getBody(), fn.getBody().end(),
                                       hi, &map, /*parallel=*/true);
  SmallVector<Value> init{lo};
  if (kind)
    init.push_back(LLVM::ConstantOp::create(fb, loc, i64, identity(*kind)));
  LLVM::BrOp::create(fb, loc, ValueRange(init), header);
  OpBuilder eb = OpBuilder::atBlockEnd(exit);
  func::ReturnOp::create(eb, loc, exit->getArguments());

  // The call site: environment in the parent's entry block, filled here.
  OpBuilder ab = OpBuilder::atBlockBegin(&parent.getBody().front());
  Value count = LLVM::ConstantOp::create(ab, loc, i32, 1);
  Value envMem = LLVM::AllocaOp::create(ab, loc, ptr, envType, count);
  OpBuilder b(op);
  for (auto [k, v] : llvm::enumerate(captures)) {
    Value addr = LLVM::GEPOp::create(
        b, loc, ptr, envType, envMem,
        ArrayRef<LLVM::GEPArg>{0, static_cast<int32_t>(k)});
    LLVM::StoreOp::create(b, loc, toField(b, v), addr);
  }
  Value bodyAddr = ring0::symbolAddress(b, loc, table, fn.getSymName());
  Value grain = op->getNumOperands() > 2 ? op->getOperand(2) : Value();
  if (!grain)
    grain = LLVM::ConstantOp::create(b, loc, i64, 0);
  Value cost = LLVM::ConstantOp::create(b, loc, i64, iterationCost(body));
  Value lower = op->getOperand(0), upper = op->getOperand(1);
  if (kind) {
    Value k = LLVM::ConstantOp::create(b, loc, i64,
                                       static_cast<int64_t>(*kind));
    op->getResult(0).replaceAllUsesWith(
        calls.call(b, loc, "work_parallel_reduce", i64,
                   {bodyAddr, envMem, lower, upper, grain, cost, k}));
  } else {
    // The split-off tasks' class; -1 lets the runtime derive it.
    auto pfor = cast<work::ParallelForOp>(op);
    std::optional<work::TaskClass> cls = pfor.getTaskClass();
    Value taskClass = LLVM::ConstantOp::create(
        b, loc, i64, cls ? static_cast<int64_t>(*cls) : int64_t{-1});
    if (pfor.getBlocking())
      calls.call(b, loc, "work_parallel_for_blocking", Type(),
                 {bodyAddr, envMem, lower, upper, grain, taskClass});
    else
      calls.call(b, loc, "work_parallel_for", Type(),
                 {bodyAddr, envMem, lower, upper, grain, cost, taskClass});
  }
  op->erase();
  return success();
}

LogicalResult LowerWorkPass::lowerContinuation(func::FuncOp fn,
                                               ring0::GuestCalls &calls) {
  ModuleOp module = getOperation();
  MLIRContext *ctx = &getContext();
  Type ptr = LLVM::LLVMPointerType::get(ctx);
  Type i1 = IntegerType::get(ctx, 1), i8 = IntegerType::get(ctx, 8),
       i32 = IntegerType::get(ctx, 32), i64 = IntegerType::get(ctx, 64);
  Type tokenTy = TokenType::get(ctx);
  Location loc = fn.getLoc();

  if (fn.getNumResults() != 0)
    return fn.emitError("work.continuation functions must return nothing");
  // The ramp is the only callable entry; work.start (or, for the resume
  // form, work.handoff) takes its address.
  if (auto uses = SymbolTable::getSymbolUses(fn, module))
    for (const SymbolTable::SymbolUse &use : *uses)
      if (!isa<work::StartOp, work::HandoffOp>(use.getUser()))
        return use.getUser()->emitOpError(
            "may reference a work.continuation function only via work.start "
            "(work.run is lowered by ring0-split-continuations)");
  fn.setType(FunctionType::get(ctx, fn.getArgumentTypes(), {ptr}));
  fn->removeAttr(kContinuation);
  if (fn.isExternal())
    return success();

  Region &body = fn.getBody();
  SmallVector<func::ReturnOp> returns;
  SmallVector<Operation *> suspensions; // scheduling points (interface)
  WalkResult walk = body.walk([&](Operation *op) {
    auto sched = dyn_cast<ring0::SchedulingOpInterface>(op);
    unsigned kind = sched ? sched.getSchedulingKind()
                          : ring0::SchedulingOpInterface::kNone;
    if (kind == ring0::SchedulingOpInterface::kBlocks) {
      op->emitOpError("in a continuation would block its executor; wait on "
                      "a wait object instead");
      return WalkResult::interrupt();
    }
    if (kind == ring0::SchedulingOpInterface::kNone) {
      if (auto r = dyn_cast<func::ReturnOp>(op))
        returns.push_back(r);
      return WalkResult::advance();
    }
    if (!isa<work::WaitOp, work::YieldOp, work::GroupWaitOp,
             work::YieldCheckOp>(op)) {
      op->emitOpError("must be expanded by ring0-expand-work first");
      return WalkResult::interrupt();
    }
    // Suspension points nested in structured regions cannot be split; the
    // pipeline runs convert-scf-to-cf first.
    if (op->getParentOp() != fn.getOperation()) {
      op->emitOpError("in a continuation must be in CFG form (run "
                      "convert-scf-to-cf first)");
      return WalkResult::interrupt();
    }
    suspensions.push_back(op);
    return WalkResult::advance();
  });
  if (walk.wasInterrupted())
    return failure();

  fn->setAttr("llvm.passthrough",
              ArrayAttr::get(ctx, {StringAttr::get(ctx, "presplitcoroutine")}));

  // entry: coro.id, frame allocation; the body moves to `first`.
  Block *entry = &body.front();
  Block *first = entry->splitBlock(entry->begin());
  // Constant-size allocas stay in the entry block, where LLVM treats them
  // as static: CoroSplit then places those live across a suspension in
  // the frame (a deadline timer, a yield-check counter).
  for (Operation &op : llvm::make_early_inc_range(*first)) {
    auto a = dyn_cast<LLVM::AllocaOp>(op);
    if (!a)
      continue;
    Operation *def = a.getArraySize().getDefiningOp();
    if (!def || !def->hasTrait<OpTrait::ConstantLike>())
      continue;
    if (def->getBlock() == first)
      def->moveBefore(entry, entry->end());
    a->moveBefore(entry, entry->end());
  }
  Block *fail = new Block();
  Block *begin = new Block();
  Block *cleanup = new Block();
  Block *suspend = new Block();
  Block *trap = new Block();
  body.getBlocks().insert(Region::iterator(first), fail);
  body.getBlocks().insert(Region::iterator(first), begin);
  body.push_back(cleanup);
  body.push_back(suspend);
  body.push_back(trap);

  OpBuilder b(ctx);
  b.setInsertionPointToEnd(entry);
  Value zero32 = LLVM::ConstantOp::create(b, loc, i32, 0);
  Value null = LLVM::ZeroOp::create(b, loc, ptr);
  Value id = LLVM::CoroIdOp::create(b, loc, tokenTy,
                                    ValueRange{zero32, null, null, null});
  Value size = LLVM::CoroSizeOp::create(b, loc, i64);
  Value mem = calls.call(b, loc, "work_frame_alloc", ptr, {size});
  Value oom = LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::eq, mem, null);
  LLVM::CondBrOp::create(b, loc, oom, fail, begin);

  b.setInsertionPointToEnd(fail);
  func::ReturnOp::create(b, loc, ValueRange{null});

  b.setInsertionPointToEnd(begin);
  Value hdl = LLVM::CoroBeginOp::create(b, loc, ptr, ValueRange{id, mem});

  b.setInsertionPointToEnd(cleanup);
  Value freeMem = LLVM::CoroFreeOp::create(b, loc, ptr, ValueRange{id, hdl});
  calls.call(b, loc, "work_frame_free", Type(), {freeMem});
  LLVM::BrOp::create(b, loc, ValueRange{}, suspend);

  b.setInsertionPointToEnd(suspend);
  Value f = LLVM::ConstantOp::create(b, loc, i1, 0);
  Value none = LLVM::NoneTokenOp::create(b, loc);
  LLVM::CoroEndOp::create(b, loc, i1, ValueRange{hdl, f, none});
  func::ReturnOp::create(b, loc, hdl);

  b.setInsertionPointToEnd(trap);
  LLVM::UnreachableOp::create(b, loc);

  // suspend(save, final) then dispatch: 0 resume, 1 destroy, else return.
  auto emitSuspend = [&](OpBuilder &ob, Location l, Value save, bool final,
                         Block *resume) {
    Value fin = LLVM::ConstantOp::create(ob, l, i1, final ? 1 : 0);
    Value s = LLVM::CoroSuspendOp::create(ob, l, i8, ValueRange{save, fin});
    SmallVector<APInt> cases = {APInt(8, 0), APInt(8, 1)};
    LLVM::SwitchOp::create(ob, l, s, suspend, ValueRange{},
                           ArrayRef<APInt>(cases),
                           BlockRange{resume, cleanup},
                           ArrayRef<ValueRange>{ValueRange{}, ValueRange{}});
  };

  // Initial suspension: the ramp returns the frame without running the body.
  b.setInsertionPointToEnd(begin);
  emitSuspend(b, loc, LLVM::NoneTokenOp::create(b, loc), /*final=*/false,
              first);

  for (func::ReturnOp r : returns) {
    OpBuilder rb(r);
    Value save = LLVM::CoroSaveOp::create(rb, r.getLoc(), tokenTy, hdl);
    emitSuspend(rb, r.getLoc(), save, /*final=*/true, trap);
    r.erase();
  }

  for (Operation *op : suspensions) {
    Location l = op->getLoc();
    Block *cont = op->getBlock()->splitBlock(op->getNextNode());
    OpBuilder wb(op);
    Value save = LLVM::CoroSaveOp::create(wb, l, tokenTy, hdl);
    if (auto w = dyn_cast<work::WaitOp>(op)) {
      // Registered as a waiter: suspend until wait_wake queues the frame.
      // Already signalled: continue without suspending.
      Value ready =
          calls.call(wb, l, "wait_register", i1, {w.getObject(), hdl});
      Block *park = new Block();
      park->insertBefore(cont);
      LLVM::CondBrOp::create(wb, l, ready, cont, park);
      OpBuilder pb(ctx);
      pb.setInsertionPointToStart(park);
      emitSuspend(pb, l, save, /*final=*/false, cont);
      OpBuilder cb(ctx);
      cb.setInsertionPointToStart(cont);
      w.getValue().replaceAllUsesWith(
          calls.call(cb, l, "wait_value", i64, {w.getObject()}));
    } else if (auto gw = dyn_cast<work::GroupWaitOp>(op)) {
      // Children left after the seal: register the frame on the group's
      // wait object (the last child wakes it), unless already signalled.
      Value g = gw.getGroup();
      Value done = calls.call(wb, l, "work_group_seal", i1, {g});
      Block *reg = new Block();
      reg->insertBefore(cont);
      Block *park = new Block();
      park->insertBefore(cont);
      LLVM::CondBrOp::create(wb, l, done, cont, reg);
      OpBuilder rb(ctx);
      rb.setInsertionPointToStart(reg);
      Value obj = calls.call(rb, l, "work_group_waitobj", ptr, {g});
      Value ready = calls.call(rb, l, "wait_register", i1, {obj, hdl});
      LLVM::CondBrOp::create(rb, l, ready, cont, park);
      OpBuilder pb(ctx);
      pb.setInsertionPointToStart(park);
      emitSuspend(pb, l, save, /*final=*/false, cont);
      OpBuilder cb(ctx);
      cb.setInsertionPointToStart(cont);
      calls.call(cb, l, "work_group_free", Type(), {g});
    } else if (auto yc = dyn_cast<work::YieldCheckOp>(op)) {
      // Every `every`-th pass asks whether other work waits; then yields.
      save.getDefiningOp()->erase();
      Block *ask = new Block();
      ask->insertBefore(cont);
      Block *yield = new Block();
      yield->insertBefore(cont);
      int64_t every = static_cast<int64_t>(yc.getEvery());
      if (every > 1) {
        OpBuilder cb = OpBuilder::atBlockBegin(entry);
        Value one32 = LLVM::ConstantOp::create(cb, l, i32, 1);
        Value slot = LLVM::AllocaOp::create(cb, l, ptr, i64, one32, 8);
        OpBuilder zb = OpBuilder::atBlockBegin(first);
        LLVM::StoreOp::create(zb, l, LLVM::ConstantOp::create(zb, l, i64, 0),
                              slot);
        Value c = LLVM::LoadOp::create(wb, l, i64, slot);
        Value c1 = LLVM::AddOp::create(
            wb, l, c, LLVM::ConstantOp::create(wb, l, i64, 1));
        LLVM::StoreOp::create(wb, l, c1, slot);
        Value m = LLVM::AndOp::create(
            wb, l, c1, LLVM::ConstantOp::create(wb, l, i64, every - 1));
        Value hit = LLVM::ICmpOp::create(
            wb, l, LLVM::ICmpPredicate::eq, m,
            LLVM::ConstantOp::create(wb, l, i64, 0));
        LLVM::CondBrOp::create(wb, l, hit, ask, cont);
      } else {
        LLVM::BrOp::create(wb, l, ValueRange{}, ask);
      }
      OpBuilder ab = OpBuilder::atBlockEnd(ask);
      Value wanted =
          calls.call(ab, l, "work_frame_yield_wanted", i1, {hdl});
      LLVM::CondBrOp::create(ab, l, wanted, yield, cont);
      OpBuilder yb = OpBuilder::atBlockEnd(yield);
      Value ysave = LLVM::CoroSaveOp::create(yb, l, tokenTy, hdl);
      calls.call(yb, l, "work_frame_ready", Type(), {hdl});
      emitSuspend(yb, l, ysave, /*final=*/false, cont);
    } else {
      calls.call(wb, l, "work_frame_ready", Type(), {hdl});
      emitSuspend(wb, l, save, /*final=*/false, cont);
    }
    op->erase();
  }
  return success();
}

void LowerWorkPass::runOnOperation() {
  ModuleOp module = getOperation();
  MLIRContext *ctx = &getContext();
  Type ptr = LLVM::LLVMPointerType::get(ctx);
  Type i1 = IntegerType::get(ctx, 1), i32 = IntegerType::get(ctx, 32),
       i64 = IntegerType::get(ctx, 64);

  // Parallel loops whose static work is within the budget run inline,
  // outermost first (an inner loop then sits in its parent's function).
  SmallVector<Operation *> small;
  module.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (!isa<work::ParallelForOp, work::ParallelReduceOp>(op))
      return;
    // Blocking iterations wait, they do not compute, and a grain is the
    // author's unit of stealable work: never inline either.
    if (auto pfor = dyn_cast<work::ParallelForOp>(op);
        pfor && (pfor.getBlocking() || pfor.getGrain()))
      return;
    if (auto red = dyn_cast<work::ParallelReduceOp>(op); red && red.getGrain())
      return;
    APInt lo, hi;
    if (!matchPattern(op->getOperand(0), m_ConstantInt(&lo)) ||
        !matchPattern(op->getOperand(1), m_ConstantInt(&hi)))
      return;
    // The trip count in 65 bits: hi - lo of two i64 bounds cannot wrap.
    APInt trips = hi.sext(65) - lo.sext(65);
    int64_t cost = iterationCost(op->getRegion(0));
    if (trips.isNonPositive() ||
        trips.sle(serialBudget / std::max<int64_t>(cost, 1)))
      small.push_back(op);
  });
  for (Operation *op : small)
    serialize(op);

  SmallVector<func::FuncOp> continuations;
  for (auto fn : module.getOps<func::FuncOp>())
    if (fn->hasAttr(kContinuation))
      continuations.push_back(fn);
  SymbolTable table(module);
  ring0::GuestCalls calls(table);
  for (func::FuncOp fn : continuations)
    if (failed(lowerContinuation(fn, calls)))
      return signalPassFailure();

  // Parallel loops and reductions, outermost first (see the header).
  while (true) {
    Operation *outer = nullptr;
    module.walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (!isa<work::ParallelForOp, work::ParallelReduceOp>(op))
        return WalkResult::advance();
      outer = op;
      return WalkResult::interrupt();
    });
    if (!outer)
      break;
    if (failed(outlineLoop(outer, table, calls)))
      return signalPassFailure();
  }

  SmallVector<Operation *> ops;
  module.walk([&](Operation *op) {
    if (isa<work::WorkDialect>(op->getDialect()))
      ops.push_back(op);
  });
  for (Operation *op : ops)
    if (isa<work::PercpuRefOp, work::PercpuRefOfOp, work::PercpuAddOp>(op)) {
      op->emitOpError("must be lowered by ring0-lower-layout first");
      return signalPassFailure();
    }
  bool unexpanded = false;
  for (Operation *op : ops) {
    OpBuilder b(op);
    Location loc = op->getLoc();
    auto entryCall = [&](StringRef callee, Type result, StringRef target,
                         Value arg, work::TaskClass cls, Value cpu = {}) {
      Value addr = ring0::symbolAddress(b, loc, table, target);
      Value c = LLVM::ConstantOp::create(b, loc, i32,
                                         static_cast<int64_t>(cls));
      if (cpu)
        return calls.call(b, loc, callee, result, {addr, arg, c, cpu});
      return calls.call(b, loc, callee, result, {addr, arg, c});
    };
    llvm::TypeSwitch<Operation *>(op)
        .Case([&](work::SpawnOp o) {
          Value cpu = o.getCpu(), home = o.getHome();
          StringRef callee = cpu    ? "sched_spawn_on"
                             : home ? "sched_spawn_near"
                                    : "sched_spawn";
          o.getTask().replaceAllUsesWith(
              entryCall(callee, ptr, o.getFn(), o.getArg(), o.getTaskClass(),
                        cpu ? cpu : home));
        })
        .Case([&](work::StartOp o) {
          o.getStarted().replaceAllUsesWith(
              entryCall("sched_spawn_continuation", i1, o.getFn(), o.getArg(),
                        o.getTaskClass()));
        })
        .Case([&](work::HandoffOp o) {
          Value ramp = ring0::symbolAddress(b, loc, table, o.getFn());
          Value c = LLVM::ConstantOp::create(
              b, loc, i32, static_cast<int64_t>(o.getTaskClass()));
          o.getEntered().replaceAllUsesWith(
              calls.call(b, loc, "work_frame_enter", i1,
                         {ramp, o.getSpill(), o.getPoint(), c}));
        })
        .Case([&](work::JoinOp o) {
          o.getResult().replaceAllUsesWith(
              calls.call(b, loc, "sched_join", i64, {o.getTask()}));
        })
        .Case([&](work::WaitOp o) {
          o.getValue().replaceAllUsesWith(
              calls.call(b, loc, "wait_block", i64, {o.getObject()}));
        })
        .Case([&](work::WakeOp o) {
          calls.call(b, loc, "wait_wake", Type(),
                     {o.getObject(), o.getValue()});
        })
        .Case([&](work::YieldOp) {
          calls.call(b, loc, "sched_yield", Type(), {});
        })
        .Case([&](work::GroupNewOp o) {
          o.getGroup().replaceAllUsesWith(
              calls.call(b, loc, "work_group_new", ptr, {}));
        })
        .Case([&](work::GroupSpawnOp o) {
          Value addr = ring0::symbolAddress(b, loc, table, o.getFn());
          Value c = LLVM::ConstantOp::create(
              b, loc, i32, static_cast<int64_t>(o.getTaskClass()));
          calls.call(b, loc, "work_group_spawn", Type(),
                     {o.getGroup(), addr, o.getArg(), c});
        })
        .Case([&](work::GroupWaitOp o) {
          calls.call(b, loc, "work_group_wait", Type(), {o.getGroup()});
        })
        .Case([&](work::FnAddrOp o) {
          o.getAddr().replaceAllUsesWith(
              ring0::symbolAddress(b, loc, table, o.getFn()));
        })
        .Case([&](work::ResumeOp o) {
          LLVM::CoroResumeOp::create(b, loc, o.getFrame());
        })
        .Case([&](work::IsDoneOp o) {
          Value d = LLVM::CallIntrinsicOp::create(
                        b, loc, i1, b.getStringAttr("llvm.coro.done"),
                        ValueRange{o.getFrame()})
                        .getResult(0);
          o.getDone().replaceAllUsesWith(d);
        })
        .Case([&](work::DestroyOp o) {
          LLVM::CallIntrinsicOp::create(b, loc,
                                        b.getStringAttr("llvm.coro.destroy"),
                                        ValueRange{o.getFrame()});
        })
        .Case([&](work::FireOp o) {
          SmallVector<Value> args{o.getCtx()};
          llvm::append_range(args, o.getPorts());
          calls.call(b, loc, o.getKernel(), i64, args);
        })
        .Case([&](work::ModeDispatchOp o) {
          // switch mode { case i: r = modes[i](args) } default: -EINVAL
          Block *head = o->getBlock();
          Block *tail = head->splitBlock(o);
          Value res = tail->addArgument(i64, loc);
          OpBuilder bb(ctx);
          Block *bad = bb.createBlock(tail);
          Value einval = LLVM::ConstantOp::create(bb, loc, i64, -22);
          LLVM::BrOp::create(bb, loc, ValueRange{einval}, tail);
          SmallVector<APInt> cases;
          SmallVector<Block *> dests;
          for (auto [i, m] : llvm::enumerate(o.getModes())) {
            Block *arm = bb.createBlock(tail);
            Value r = calls.call(bb, loc, cast<FlatSymbolRefAttr>(m).getValue(),
                                 i64, o.getArgs());
            LLVM::BrOp::create(bb, loc, ValueRange{r}, tail);
            cases.push_back(APInt(64, i));
            dests.push_back(arm);
          }
          bb.setInsertionPointToEnd(head);
          LLVM::SwitchOp::create(bb, loc, o.getMode(), bad, ValueRange{},
                                 ArrayRef<APInt>(cases), BlockRange(dests),
                                 SmallVector<ValueRange>(dests.size(),
                                                         ValueRange{}));
          o.getResult().replaceAllUsesWith(res);
        })
        .Case([&](work::RunOp o) {
          o->emitOpError("must be lowered by ring0-split-continuations first");
          unexpanded = true;
        })
        .Default([&](Operation *o) {
          o->emitOpError("must be expanded by ring0-expand-work first");
          unexpanded = true;
        });
    if (unexpanded)
      return signalPassFailure();
    op->erase();
  }
  if (calls.failed())
    signalPassFailure();
}

} // namespace
