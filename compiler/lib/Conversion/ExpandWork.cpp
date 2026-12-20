// ring0-expand-work: work.await and work.periodic in terms of the primitive
// work ops (work.wait, work.yield) and the guest's deadline timer, so that
// ring0-lower-work lowers them in a task (blocking calls) and in a
// continuation (coroutine suspensions) alike.  Runs after
// convert-scf-to-cf (the expansions are CFG) and before ring0-lower-layout
// (they address @wait_deadline / @wait records by field).  Every expansion
// rewrites only the function holding the op, so the module's top-level ops
// expand concurrently (ring0::forEachTopLevelOp).
//
// work.await %obj until %deadline -> (value, timed_out):
//   rec: an entry-block @wait_deadline record (in a continuation CoroSplit
//        places it in the frame, live across the suspension)
//   st = wait_deadline_arm(rec, obj, deadline)  0 armed, 1 deadline passed,
//                                               2 no timer (no memory)
//   armed:  v = work.wait obj; fired = wait_deadline_disarm(rec)
//           -> (fired ? 0 : v, fired)
//   passed: s = wait_signalled(obj) -> (s ? wait_value(obj) : 0, !s)
//   polled: loop { wait_signalled(obj) -> (wait_value(obj), false);
//                  monotonic_ns() >= deadline -> (0, true); work.yield }
// The deadline timer wakes the object, so the wait ends at the deadline;
// disarming waits for a callback already running to finish with the
// record before the record's storage may be reused.
//
// work.periodic every %period { ^(k, late): ... work.periodic_next %more }:
//   t0 = monotonic_ns(); k = 1
//   head(k): deadline = t0 + k * period
//            sleep until deadline (task: sleep_ns(deadline - now), the
//            exact timer heap; continuation: work.await on an entry-block
//            @wait object, reset first, which nobody else signals, until
//            the deadline)
//   run:     now = monotonic_ns(); body(k, max(now - deadline, 0))
//   next:    more ? head(max(k + 1, (now - t0) / period + 1)) : exit
// so a late run skips the grid points it missed.  O(1) per op.
//
// algo.crc / algo.sort / algo.hash blake3 in a continuation (which must not block its
// executor on the parallel library's tasks, yet should not give up the
// parallel kernel either):
//   worth = crc_par_chunks(len) > 1     (crc: the library's own cutoff)
//         | n >= 2 * @IPS_STRIPE_MIN     (sort: IPS4o's own cutoff)
//         | len > @B3_PAR_MIN << 10     (blake3: its own cutoff)
//   worth:  rec = entry-block record {args..., result} (in the frame)
//           g = work.group_new; work.group_spawn g, @<entry>__task(rec) io
//           work.group_wait g             (a suspension point: the frame is
//           result = rec[n]                resumed by the finished child)
//   else:   result = <sequential entry>(args)   (crc32*_seq, sort_u64,
//                                                 blake3_digest_seq)
// <entry>__task is a private helper (one per module and entry) that calls
// the parallel entry (crc32 / crc32c / sort_u64_par / blake3_digest) on the record's
// arguments, as a task that may block on its own children.  So a
// continuation keeps the library's parallel speed-up above the cutoff and
// its executor runs other frames meanwhile; below it the sequential kernel
// runs inline.  ring0-lower-library then lowers the ops outside
// continuations only.  O(1) per op.
#include "Common.h"
#include "ring0/Dialects.h"
#include "ring0/Parallel.h"
#include "ring0/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

using namespace mlir;
namespace work = ring0::work;
namespace layout = ring0::layout;
namespace algo = ring0::algo;

namespace ring0 {
#define GEN_PASS_DEF_EXPANDWORK
#include "ring0/Passes.h.inc"
} // namespace ring0

namespace {

struct ExpandWorkPass : ring0::impl::ExpandWorkBase<ExpandWorkPass> {
  void runOnOperation() override;
  LogicalResult expandAwait(work::AwaitOp op, ring0::GuestCalls &calls);
  LogicalResult expandPeriodic(work::PeriodicOp op, ring0::GuestCalls &calls);
  LogicalResult expandLibraryCall(Operation *op, SymbolTable &table,
                                  ring0::GuestCalls &calls);
};

/// The function whose CFG body directly holds `op`, or a diagnostic.
FailureOr<FunctionOpInterface> cfgFunction(Operation *op) {
  auto fn = dyn_cast_or_null<FunctionOpInterface>(op->getParentOp());
  if (!fn)
    return op->emitOpError("must be in CFG form directly in a function body "
                           "(run convert-scf-to-cf first)");
  return fn;
}

/// An entry-block stack record of the layout struct `name`.
Value entryRecord(FunctionOpInterface fn, Location loc, StringRef name) {
  MLIRContext *ctx = fn->getContext();
  OpBuilder eb = OpBuilder::atBlockBegin(&fn.getFunctionBody().front());
  Value size = layout::SizeOp::create(eb, loc, eb.getI64Type(),
                                      FlatSymbolRefAttr::get(ctx, name));
  return LLVM::AllocaOp::create(eb, loc, LLVM::LLVMPointerType::get(ctx),
                                eb.getI8Type(), size, 8);
}

LogicalResult ExpandWorkPass::expandAwait(work::AwaitOp op,
                                          ring0::GuestCalls &calls) {
  auto fn = cfgFunction(op);
  if (failed(fn))
    return failure();
  MLIRContext *ctx = &getContext();
  Location loc = op.getLoc();
  Type i1 = IntegerType::get(ctx, 1), i64 = IntegerType::get(ctx, 64);
  Value obj = op.getObject(), deadline = op.getDeadline();
  Value rec = entryRecord(*fn, loc, "wait_deadline");

  Block *head = op->getBlock();
  Block *done = head->splitBlock(op);
  Value value = done->addArgument(i64, loc);
  Value timedOut = done->addArgument(i1, loc);
  auto block = [&] {
    Block *b = new Block();
    b->insertBefore(done);
    return b;
  };
  Block *notArmed = block(), *armed = block(), *passed = block(),
        *poll = block(), *got = block(), *check = block(), *spin = block();

  OpBuilder b = OpBuilder::atBlockEnd(head);
  auto cst = [&](Type t, int64_t v) -> Value {
    return arith::ConstantOp::create(b, loc, IntegerAttr::get(t, v));
  };
  Value st = calls.call(b, loc, "wait_deadline_arm", i64, {rec, obj, deadline});
  Value isArmed = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, st,
                                        cst(i64, 0));
  cf::CondBranchOp::create(b, loc, isArmed, armed, notArmed);

  b.setInsertionPointToEnd(notArmed);
  Value isPassed = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, st,
                                         cst(i64, 1));
  cf::CondBranchOp::create(b, loc, isPassed, passed, poll);

  b.setInsertionPointToEnd(armed);
  Value v = work::WaitOp::create(b, loc, i64, obj).getValue();
  Value fired = calls.call(b, loc, "wait_deadline_disarm", i1, {rec});
  Value av = arith::SelectOp::create(b, loc, fired, cst(i64, 0), v);
  cf::BranchOp::create(b, loc, done, ValueRange{av, fired});

  b.setInsertionPointToEnd(passed);
  Value s = calls.call(b, loc, "wait_signalled", i1, {obj});
  Value sv = calls.call(b, loc, "wait_value", i64, {obj});
  Value pv = arith::SelectOp::create(b, loc, s, sv, cst(i64, 0));
  Value ns = arith::XOrIOp::create(b, loc, s, cst(i1, 1));
  cf::BranchOp::create(b, loc, done, ValueRange{pv, ns});

  b.setInsertionPointToEnd(poll);
  Value s2 = calls.call(b, loc, "wait_signalled", i1, {obj});
  cf::CondBranchOp::create(b, loc, s2, got, check);

  b.setInsertionPointToEnd(got);
  Value gv = calls.call(b, loc, "wait_value", i64, {obj});
  cf::BranchOp::create(b, loc, done, ValueRange{gv, cst(i1, 0)});

  b.setInsertionPointToEnd(check);
  Value now = calls.call(b, loc, "monotonic_ns", i64, {});
  Value late = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sge, now,
                                     deadline);
  cf::CondBranchOp::create(b, loc, late, done,
                           ValueRange{cst(i64, 0), cst(i1, 1)}, spin,
                           ValueRange{});

  b.setInsertionPointToEnd(spin);
  work::YieldOp::create(b, loc);
  cf::BranchOp::create(b, loc, poll);

  op.getValue().replaceAllUsesWith(value);
  op.getTimedOut().replaceAllUsesWith(timedOut);
  op.erase();
  return success();
}

LogicalResult ExpandWorkPass::expandPeriodic(work::PeriodicOp op,
                                             ring0::GuestCalls &calls) {
  auto fn = cfgFunction(op);
  if (failed(fn))
    return failure();
  MLIRContext *ctx = &getContext();
  Location loc = op.getLoc();
  Type i1 = IntegerType::get(ctx, 1), i64 = IntegerType::get(ctx, 64);
  bool continuation = (*fn)->hasAttr("work.continuation");
  Value period = op.getPeriod();
  Value sleepObj = continuation ? entryRecord(*fn, loc, "wait") : Value();
  if (sleepObj) {
    OpBuilder ib(ctx);
    ib.setInsertionPointAfterValue(sleepObj);
    calls.call(ib, loc, "wait_init", Type(), {sleepObj});
  }

  Block *headBlock = op->getBlock();
  Block *exit = headBlock->splitBlock(op);
  Block *hdr = new Block();
  hdr->insertBefore(exit);
  Value k = hdr->addArgument(i64, loc);
  Block *sleep = new Block();
  sleep->insertBefore(exit);
  Block *run = new Block();
  run->insertBefore(exit);

  OpBuilder b = OpBuilder::atBlockEnd(headBlock);
  auto cst = [&](int64_t v) -> Value {
    return arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(v));
  };
  Value t0 = calls.call(b, loc, "monotonic_ns", i64, {});
  cf::BranchOp::create(b, loc, hdr, ValueRange{cst(1)});

  b.setInsertionPointToEnd(hdr);
  Value ko = arith::MulIOp::create(b, loc, k, period);
  Value deadline = arith::AddIOp::create(b, loc, t0, ko);
  Value now0 = calls.call(b, loc, "monotonic_ns", i64, {});
  Value wait = arith::SubIOp::create(b, loc, deadline, now0);
  Value ahead =
      arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sgt, wait, cst(0));
  cf::CondBranchOp::create(b, loc, ahead, sleep, run);

  b.setInsertionPointToEnd(sleep);
  if (continuation) {
    calls.call(b, loc, "wait_reset", Type(), {sleepObj});
    work::AwaitOp::create(b, loc, i64, i1, sleepObj, deadline);
  } else {
    calls.call(b, loc, "sleep_ns", i1, {wait});
  }
  cf::BranchOp::create(b, loc, run);

  b.setInsertionPointToEnd(run);
  Value now = calls.call(b, loc, "monotonic_ns", i64, {});
  Value late0 = arith::SubIOp::create(b, loc, now, deadline);
  Value late = arith::MaxSIOp::create(b, loc, late0, cst(0));
  Region &body = op.getBody();
  Block *bodyEntry = &body.front();
  SmallVector<work::PeriodicNextOp> nexts;
  body.walk([&](work::PeriodicNextOp n) {
    if (n->getParentOp() == op.getOperation())
      nexts.push_back(n);
  });
  cf::BranchOp::create(b, loc, bodyEntry, ValueRange{k, late});
  // The body's blocks move into the function, before the exit.
  exit->getParent()->getBlocks().splice(Region::iterator(exit),
                                        body.getBlocks());
  for (work::PeriodicNextOp n : nexts) {
    OpBuilder nb(n);
    Location l = n.getLoc();
    Value since = arith::SubIOp::create(nb, l, now, t0);
    Value q = arith::DivSIOp::create(nb, l, since, period);
    Value one = arith::ConstantOp::create(nb, l, nb.getI64IntegerAttr(1));
    Value kn = arith::AddIOp::create(nb, l, q, one);
    Value k1 = arith::AddIOp::create(nb, l, k, one);
    Value knext = arith::MaxSIOp::create(nb, l, kn, k1);
    cf::CondBranchOp::create(nb, l, n.getMore(), hdr, ValueRange{knext}, exit,
                             ValueRange{});
    n.erase();
  }
  op.erase();
  return success();
}

/// The private task helper `<entry>__task(rec) -> i64` of a parallel
/// library entry called from a continuation: loads the entry's arguments
/// from the 8-byte slots 0 .. n-1 of rec, calls it and stores its result
/// (if any) in slot n.  Created once per module.
func::FuncOp taskHelper(ModuleOp module, SymbolTable &table,
                        ring0::GuestCalls &calls, StringRef entry,
                        TypeRange args, Type result) {
  std::string name = (entry + "__task").str();
  if (auto fn = table.lookup<func::FuncOp>(name))
    return fn;
  MLIRContext *ctx = module.getContext();
  Type ptr = LLVM::LLVMPointerType::get(ctx), i64 = IntegerType::get(ctx, 64);
  Location loc = module.getLoc();
  OpBuilder mb(ctx);
  auto fn = func::FuncOp::create(mb, loc, name,
                                 FunctionType::get(ctx, {ptr}, {i64}));
  fn.setPrivate();
  table.insert(fn);
  Block *body = fn.addEntryBlock();
  OpBuilder b = OpBuilder::atBlockEnd(body);
  Value rec = body->getArgument(0);
  auto slot = [&](int32_t i) -> Value {
    return LLVM::GEPOp::create(b, loc, ptr, i64, rec,
                               ArrayRef<LLVM::GEPArg>{i});
  };
  SmallVector<Value> vals;
  for (auto [i, t] : llvm::enumerate(args))
    vals.push_back(LLVM::LoadOp::create(b, loc, t, slot(i)));
  if (Value r = calls.call(b, loc, entry, result, vals))
    LLVM::StoreOp::create(b, loc, r, slot(args.size()));
  Value zero = arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(0));
  func::ReturnOp::create(b, loc, zero);
  return fn;
}

LogicalResult ExpandWorkPass::expandLibraryCall(Operation *op,
                                                SymbolTable &table,
                                                ring0::GuestCalls &calls) {
  auto fn = cfgFunction(op);
  if (failed(fn))
    return failure();
  MLIRContext *ctx = &getContext();
  Location loc = op->getLoc();
  Type i32 = IntegerType::get(ctx, 32), i64 = IntegerType::get(ctx, 64);
  Type ptr = LLVM::LLVMPointerType::get(ctx);
  OpBuilder hb(op);
  auto cst = [&](OpBuilder &b, int64_t v) -> Value {
    return arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(v));
  };
  // The library's own cutoff decides between the parallel entry (as a
  // child task) and the sequential kernel inline.
  std::string parallel, serial;
  SmallVector<Value> args;
  Type result;
  Value worth;
  if (auto crc = dyn_cast<algo::CrcOp>(op)) {
    parallel = algo::stringifyCrcKind(crc.getKind()).str();
    serial = parallel + "_seq";
    args = {crc.getSeed(), crc.getData(), crc.getLen()};
    result = i32;
    Value t = calls.call(hb, loc, "crc_par_chunks", i64, {crc.getLen()});
    worth = arith::CmpIOp::create(hb, loc, arith::CmpIPredicate::ugt, t,
                                  cst(hb, 1));
  } else if (auto hash = dyn_cast<algo::HashOp>(op)) {
    parallel = "blake3_digest";
    serial = "blake3_digest_seq";
    args = {hash.getOut(), hash.getData(), hash.getLen()};
    Value chunks = layout::ConstantOp::create(
        hb, loc, i64, FlatSymbolRefAttr::get(ctx, "B3_PAR_MIN"));
    Value min = arith::ShLIOp::create(hb, loc, chunks, cst(hb, 10));
    worth = arith::CmpIOp::create(hb, loc, arith::CmpIPredicate::ugt,
                                  hash.getLen(), min);
  } else {
    auto sort = cast<algo::SortOp>(op);
    parallel = "sort_u64_par";
    serial = "sort_u64";
    args = {sort.getData(), sort.getN()};
    Value stripe = layout::ConstantOp::create(
        hb, loc, i64, FlatSymbolRefAttr::get(ctx, "IPS_STRIPE_MIN"));
    Value min = arith::MulIOp::create(hb, loc, stripe, cst(hb, 2));
    worth = arith::CmpIOp::create(hb, loc, arith::CmpIPredicate::uge,
                                  sort.getN(), min);
  }
  SmallVector<Type> argTypes(ValueRange(args).getTypes());
  func::FuncOp helper = taskHelper(op->getParentOfType<ModuleOp>(), table,
                                   calls, parallel, argTypes, result);

  Block *head = op->getBlock();
  Block *done = head->splitBlock(op);
  Value merged = result ? done->addArgument(result, loc) : Value();
  Block *par = new Block();
  par->insertBefore(done);
  Block *seq = new Block();
  seq->insertBefore(done);
  OpBuilder b = OpBuilder::atBlockEnd(head);
  cf::CondBranchOp::create(b, loc, worth, par, seq);

  // The record lives in the entry block, so in the frame across the wait.
  OpBuilder eb = OpBuilder::atBlockBegin(&fn->getFunctionBody().front());
  Value slots = LLVM::ConstantOp::create(eb, loc, i64,
                                         eb.getI64IntegerAttr(args.size() + 1));
  Value rec = LLVM::AllocaOp::create(eb, loc, ptr, i64, slots, 8);
  b.setInsertionPointToEnd(par);
  auto slot = [&](int32_t i) -> Value {
    return LLVM::GEPOp::create(b, loc, ptr, i64, rec,
                               ArrayRef<LLVM::GEPArg>{i});
  };
  for (auto [i, v] : llvm::enumerate(args))
    LLVM::StoreOp::create(b, loc, v, slot(i));
  Value g = work::GroupNewOp::create(b, loc, ptr);
  work::GroupSpawnOp::create(
      b, loc, g, FlatSymbolRefAttr::get(helper.getSymNameAttr()), rec,
      work::TaskClassAttr::get(ctx, work::TaskClass::io));
  work::GroupWaitOp::create(b, loc, g);
  SmallVector<Value> parOut;
  if (result)
    parOut.push_back(LLVM::LoadOp::create(b, loc, result, slot(args.size())));
  cf::BranchOp::create(b, loc, done, parOut);

  b.setInsertionPointToEnd(seq);
  SmallVector<Value> seqOut;
  if (Value r = calls.call(b, loc, serial, result, args))
    seqOut.push_back(r);
  cf::BranchOp::create(b, loc, done, seqOut);

  if (merged)
    op->getResult(0).replaceAllUsesWith(merged);
  op->erase();
  return success();
}

void ExpandWorkPass::runOnOperation() {
  ModuleOp module = getOperation();
  SymbolTable table(module);
  ring0::GuestCalls calls(table);
  // Each expansion stays inside the function holding the op: the top-level
  // ops expand concurrently, and the guest declarations they call are
  // inserted afterwards (GuestCalls::flush, in name order).
  calls.beginConcurrent();
  LogicalResult expanded =
      ring0::forEachTopLevelOp(module, [&](Operation *top) -> LogicalResult {
        SmallVector<work::PeriodicOp> periodic;
        // Outermost first: a nested loop's parent is a function once its
        // enclosing loop is expanded.
        top->walk<WalkOrder::PreOrder>(
            [&](work::PeriodicOp op) { periodic.push_back(op); });
        for (work::PeriodicOp op : periodic)
          if (failed(expandPeriodic(op, calls)))
            return failure();
        SmallVector<work::AwaitOp> awaits;
        top->walk([&](work::AwaitOp op) { awaits.push_back(op); });
        for (work::AwaitOp op : awaits)
          if (failed(expandAwait(op, calls)))
            return failure();
        return success();
      });
  calls.flush();
  if (failed(expanded))
    return signalPassFailure();
  SmallVector<Operation *> libraryCalls;
  module.walk([&](Operation *op) {
    auto hash = dyn_cast<algo::HashOp>(op);
    if (!isa<algo::CrcOp, algo::SortOp>(op) &&
        !(hash && hash.getKind() == algo::HashKind::blake3))
      return;
    auto fn = op->getParentOfType<FunctionOpInterface>();
    if (fn && fn->hasAttr("work.continuation"))
      libraryCalls.push_back(op);
  });
  // Serial: each expansion may add a private helper to the module.
  for (Operation *op : libraryCalls)
    if (failed(expandLibraryCall(op, table, calls)))
      return signalPassFailure();
  if (calls.failed())
    signalPassFailure();
}

} // namespace
