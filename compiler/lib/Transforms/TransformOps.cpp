// The ring0 Transform-dialect extension (include/ring0/TransformOps/
// TransformOps.td): schedule operations for the guest's Transform schedules
// (compiler/transforms/*.mlir).
//
//   transform.ring0.pack_panels     GEMM operand packing into a caller
//       workspace (Goto and van de Geijn, ACM TOMS 34(3) 2008; BLIS, Van
//       Zee and van de Geijn, ACM TOMS 41(3) 2015).  O(MK + bands KN)
//       copies for an M x N x K product.
//   transform.ring0.tiles_to_tasks  scf.forall of independent tiles ->
//       work.parallel_for (lazy binary splitting at run time, Tzannes et
//       al. PPoPP 2010; outlined late by ring0-lower-work after Tapir,
//       Schardl et al. PPoPP 2017).  O(body + captures).
//   transform.ring0.choose_queue    task class (run queue) of the split-off
//       tasks from the enclosing function's latency class.  O(1) per loop.
//   transform.ring0.outline_cold    cold region -> `cold noinline` function
//       (hot/cold separation, Pettis and Hansen, PLDI 1990).  O(region).
//   PDL constraint `ring0_cold_region(op)`: op is an scf.if marked
//       `ring0.cold` whose then-region may be outlined (not in a
//       continuation, no work ops), for `transform.pdl_match` in schedules.
#include "ring0/TransformOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/PDL/IR/PDL.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Transform/IR/TransformDialect.h"
#include "mlir/Dialect/Transform/PDLExtension/PDLExtensionOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"

using namespace mlir;
namespace work = ring0::work;

#define GET_OP_CLASSES
#include "ring0/TransformOps/TransformOps.cpp.inc"

namespace {

constexpr StringLiteral kContinuation = "work.continuation";
constexpr StringLiteral kCold = "ring0.cold";
constexpr StringLiteral kPackBounds = "ring0.pack_bounds";
constexpr StringLiteral kLatency = "ring0.latency";

/// A normalised one-dimensional forall without shared outputs: lower bound
/// 0, step 1, so its induction variable numbers the tiles.
bool isNormalisedTileLoop(scf::ForallOp loop) {
  if (loop.getRank() != 1 || !loop.getOutputs().empty())
    return false;
  std::optional<int64_t> lb = getConstantIntValue(loop.getMixedLowerBound()[0]);
  std::optional<int64_t> st = getConstantIntValue(loop.getMixedStep()[0]);
  return lb == 0 && st == 1;
}

/// Constant closed upper bound of dimension `dim` of the shaped value `v`.
FailureOr<int64_t> constantSizeBound(Value v, int64_t dim) {
  ValueBoundsOptions options;
  options.closedUB = true;
  return ValueBoundsConstraintSet::computeConstantBound(
      presburger::BoundType::UB, ValueBoundsConstraintSet::Variable(v, dim),
      /*stopCondition=*/nullptr, options);
}

/// The memref a chain of non-rank-reducing 2-D subviews inside `loop` starts
/// from (defined outside `loop`), or failure.
FailureOr<Value> subviewRoot(Value v, scf::ForallOp loop) {
  while (!loop.isDefinedOutsideOfLoop(v)) {
    auto sv = v.getDefiningOp<memref::SubViewOp>();
    if (!sv || sv.getSourceType().getRank() != 2 || sv.getType().getRank() != 2)
      return failure();
    v = sv.getSource();
  }
  return v;
}

/// True when `region` may move into another function: its function is not
/// a coroutine and it holds no work op (suspension points, task creation
/// tied to the frame).
bool outlinable(Region &region) {
  auto fn = region.getParentOp()->getParentOfType<func::FuncOp>();
  if (!fn || fn->hasAttr(kContinuation))
    return false;
  bool clean = true;
  region.walk([&](Operation *op) {
    if (isa<work::WorkDialect>(op->getDialect())) {
      clean = false;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return clean;
}

bool isColdRegion(Operation *op) {
  auto ifOp = dyn_cast<scf::IfOp>(op);
  return ifOp && ifOp->hasAttr(kCold) && outlinable(ifOp.getThenRegion());
}

/// Defines (or checks) `size_fn(M, N, K) -> i64` = ceil(M / TM) R with
/// R = min(M, TM) min(K, TK) + min(K, TK) min(N, TN).
LogicalResult defineSizeFn(RewriterBase &rewriter, Operation *anchor,
                           StringRef name, int64_t tm, int64_t tn, int64_t tk) {
  Operation *symTableOp = SymbolTable::getNearestSymbolTable(anchor);
  SymbolTable table(symTableOp);
  MLIRContext *ctx = rewriter.getContext();
  Type i64 = IntegerType::get(ctx, 64);
  auto type = FunctionType::get(ctx, {i64, i64, i64}, {i64});
  Attribute bounds = rewriter.getI64ArrayAttr({tm, tn, tk});
  auto fn = table.lookup<func::FuncOp>(name);
  if (fn && !fn.isDeclaration()) {
    if (fn->getAttr(kPackBounds) != bounds)
      return anchor->emitError("size function @")
             << name << " already defined for other tile bounds";
    return success();
  }
  if (fn && fn.getFunctionType() != type)
    return fn.emitError("pack size function must be (i64, i64, i64) -> i64");
  OpBuilder::InsertionGuard guard(rewriter);
  if (!fn) {
    rewriter.setInsertionPointToEnd(&symTableOp->getRegion(0).front());
    fn = func::FuncOp::create(rewriter, anchor->getLoc(), name, type);
  }
  fn->setAttr(kPackBounds, bounds);
  Block *entry = fn.addEntryBlock();
  rewriter.setInsertionPointToStart(entry);
  Location loc = fn.getLoc();
  auto cst = [&](int64_t v) {
    return arith::ConstantIntOp::create(rewriter, loc, i64, v).getResult();
  };
  Value m = entry->getArgument(0), n = entry->getArgument(1),
        k = entry->getArgument(2);
  Value tmb = arith::MinUIOp::create(rewriter, loc, m, cst(tm));
  Value tnb = arith::MinUIOp::create(rewriter, loc, n, cst(tn));
  Value tkb = arith::MinUIOp::create(rewriter, loc, k, cst(tk));
  Value a = arith::MulIOp::create(rewriter, loc, tmb, tkb);
  Value b = arith::MulIOp::create(rewriter, loc, tkb, tnb);
  Value r = arith::AddIOp::create(rewriter, loc, a, b);
  Value bands = arith::CeilDivUIOp::create(rewriter, loc, m, cst(tm));
  Value total = arith::MulIOp::create(rewriter, loc, bands, r);
  func::ReturnOp::create(rewriter, loc, total);
  return success();
}

/// A contiguous rows x cols row-major view of `ws` at element `offset`.
Value packedView(RewriterBase &rewriter, Location loc, Value ws, Value offset,
                 Value rows, Value cols) {
  auto wsType = cast<MemRefType>(ws.getType());
  int64_t dyn = ShapedType::kDynamic;
  auto type = MemRefType::get(
      {dyn, dyn}, wsType.getElementType(),
      StridedLayoutAttr::get(rewriter.getContext(), dyn, {dyn, 1}));
  SmallVector<OpFoldResult> sizes = {rows, cols};
  SmallVector<OpFoldResult> strides = {cols, rewriter.getIndexAttr(1)};
  return memref::ReinterpretCastOp::create(rewriter, loc, type, ws, offset,
                                           sizes, strides);
}

} // namespace

//===-- pack_panels -------------------------------------------------------===//

DiagnosedSilenceableFailure
transform::PackPanelsOp::apply(transform::TransformRewriter &rewriter,
                               transform::TransformResults &results,
                               transform::TransformState &state) {
  llvm::SmallPtrSet<Operation *, 4> bands;
  for (Operation *op : state.getPayloadOps(getBands()))
    bands.insert(op);
  SmallVector<Operation *> copies;
  for (Operation *op : state.getPayloadOps(getTarget())) {
    auto mm = dyn_cast<linalg::MatmulOp>(op);
    if (!mm || !mm.hasPureBufferSemantics())
      return emitSilenceableError() << "expects linalg.matmul on buffers";
    auto loop = mm->getParentOfType<scf::ForallOp>();
    if (!loop || !bands.contains(loop) || !isNormalisedTileLoop(loop))
      return emitSilenceableError()
             << "matmul is not inside a normalised band loop of `bands`";
    auto fn = mm->getParentOfType<func::FuncOp>();
    int64_t wsArg = getWorkspace();
    if (!fn || wsArg < 0 || wsArg >= static_cast<int64_t>(fn.getNumArguments()))
      return emitSilenceableError() << "no function argument " << wsArg;
    Value ws = fn.getArgument(wsArg);
    Value a = mm.getDpsInputOperand(0)->get();
    Value b = mm.getDpsInputOperand(1)->get();
    auto aType = cast<MemRefType>(a.getType());
    auto wsType = dyn_cast<MemRefType>(ws.getType());
    if (!wsType || wsType.getRank() != 1 || !wsType.getLayout().isIdentity() ||
        wsType.getElementType() != aType.getElementType() ||
        cast<MemRefType>(b.getType()).getElementType() !=
            aType.getElementType())
      return emitSilenceableError()
             << "workspace must be a memref<?xT> of the operands' type";
    FailureOr<int64_t> tm = constantSizeBound(a, 0);
    FailureOr<int64_t> tk = constantSizeBound(a, 1);
    FailureOr<int64_t> tn = constantSizeBound(b, 1);
    if (failed(tm) || failed(tk) || failed(tn))
      return emitSilenceableError() << "tile sizes have no constant bound";
    FailureOr<Value> aRoot = subviewRoot(a, loop);
    FailureOr<Value> bRoot = subviewRoot(b, loop);
    if (failed(aRoot) || failed(bRoot))
      return emitSilenceableError()
             << "operands are not 2-D subviews of memrefs from above the band";

    Location loc = mm.getLoc();
    // Per-band region size R, computed once in front of the band loop.
    rewriter.setInsertionPoint(loop);
    auto idx = [&](int64_t v) {
      return arith::ConstantIndexOp::create(rewriter, loc, v).getResult();
    };
    Value m = memref::DimOp::create(rewriter, loc, *aRoot, 0);
    Value k = memref::DimOp::create(rewriter, loc, *aRoot, 1);
    Value n = memref::DimOp::create(rewriter, loc, *bRoot, 1);
    Value tmb = arith::MinUIOp::create(rewriter, loc, m, idx(*tm));
    Value tkb = arith::MinUIOp::create(rewriter, loc, k, idx(*tk));
    Value tnb = arith::MinUIOp::create(rewriter, loc, n, idx(*tn));
    Value aElems = arith::MulIOp::create(rewriter, loc, tmb, tkb);
    Value bElems = arith::MulIOp::create(rewriter, loc, tkb, tnb);
    Value region = arith::AddIOp::create(rewriter, loc, aElems, bElems);
    // The band's base at the top of its body.
    rewriter.setInsertionPointToStart(loop.getBody());
    Value base = arith::MulIOp::create(rewriter, loc,
                                       loop.getInductionVars()[0], region);
    Value bBase = arith::AddIOp::create(rewriter, loc, base, aElems);

    auto pack = [&](Value src, Value offset) -> Value {
      rewriter.setInsertionPointAfterValue(src);
      Value rows = memref::DimOp::create(rewriter, loc, src, 0);
      Value cols = memref::DimOp::create(rewriter, loc, src, 1);
      Value dst = packedView(rewriter, loc, ws, offset, rows, cols);
      copies.push_back(
          linalg::CopyOp::create(rewriter, loc, ValueRange{src}, ValueRange{dst}));
      return dst;
    };
    Value pa = pack(a, base);
    Value pb = pack(b, bBase);
    rewriter.modifyOpInPlace(mm, [&] {
      mm.getDpsInputOperand(0)->set(pa);
      mm.getDpsInputOperand(1)->set(pb);
    });
    if (failed(defineSizeFn(rewriter, fn, getSizeFn(), *tm, *tn, *tk)))
      return DiagnosedSilenceableFailure::definiteFailure();
  }
  results.set(cast<OpResult>(getCopies()), copies);
  return DiagnosedSilenceableFailure::success();
}

void transform::PackPanelsOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  onlyReadsHandle(getTargetMutable(), effects);
  onlyReadsHandle(getBandsMutable(), effects);
  producesHandle(getOperation()->getOpResults(), effects);
  modifiesPayload(effects);
}

//===-- tiles_to_tasks ----------------------------------------------------===//

DiagnosedSilenceableFailure
transform::TilesToTasksOp::apply(transform::TransformRewriter &rewriter,
                                 transform::TransformResults &results,
                                 transform::TransformState &state) {
  SmallVector<Operation *> tasks;
  for (Operation *op : state.getPayloadOps(getTarget())) {
    auto loop = dyn_cast<scf::ForallOp>(op);
    if (!loop || !isNormalisedTileLoop(loop))
      return emitSilenceableError()
             << "expects a 1-D scf.forall from 0 step 1 without outputs";
    if (!outlinable(loop.getRegion()))
      return emitDefiniteFailure()
             << "tile loop in a continuation or holding work ops";
    Location loc = loop.getLoc();
    Type i64 = rewriter.getI64Type();
    Type idx = rewriter.getIndexType();

    rewriter.setInsertionPoint(loop);
    Value ub = getValueOrCreateConstantIndexOp(rewriter, loc,
                                               loop.getMixedUpperBound()[0]);
    Value ub64 = arith::IndexCastOp::create(rewriter, loc, i64, ub);
    Value zero = arith::ConstantIntOp::create(rewriter, loc, i64, 0);
    Value one = arith::ConstantIntOp::create(rewriter, loc, i64, 1);

    auto pfor = work::ParallelForOp::create(rewriter, loc, zero, ub64, one,
                                            /*task_class=*/nullptr,
                                            /*blocking=*/nullptr);
    Block *body = rewriter.createBlock(&pfor.getBody(), {}, {i64}, {loc});
    rewriter.setInsertionPointToStart(body);
    Value tile = arith::IndexCastOp::create(rewriter, loc, idx,
                                            body->getArgument(0));
    Block *src = loop.getBody();
    rewriter.eraseOp(src->getTerminator());
    rewriter.mergeBlocks(src, body, ValueRange{tile});
    rewriter.setInsertionPointToEnd(body);
    work::ParallelYieldOp::create(rewriter, loc);
    rewriter.eraseOp(loop);
    tasks.push_back(pfor);
  }
  results.set(cast<OpResult>(getTasks()), tasks);
  return DiagnosedSilenceableFailure::success();
}

void transform::TilesToTasksOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  consumesHandle(getTargetMutable(), effects);
  producesHandle(getOperation()->getOpResults(), effects);
  modifiesPayload(effects);
}

//===-- choose_queue ------------------------------------------------------===//

DiagnosedSilenceableFailure
transform::ChooseQueueOp::apply(transform::TransformRewriter &rewriter,
                                transform::TransformResults &,
                                transform::TransformState &state) {
  for (Operation *op : state.getPayloadOps(getTarget())) {
    auto pfor = dyn_cast<work::ParallelForOp>(op);
    if (!pfor)
      return emitSilenceableError() << "expects work.parallel_for";
    auto fn = pfor->getParentOfType<func::FuncOp>();
    auto latency = fn ? fn->getAttrOfType<StringAttr>(kLatency) : StringAttr();
    if (!latency)
      continue;
    std::optional<work::TaskClass> cls =
        work::symbolizeTaskClass(latency.getValue());
    if (!cls)
      return emitDefiniteFailure()
             << "unknown " << kLatency << " \"" << latency.getValue() << "\"";
    rewriter.modifyOpInPlace(pfor, [&] { pfor.setTaskClass(*cls); });
  }
  return DiagnosedSilenceableFailure::success();
}

void transform::ChooseQueueOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  onlyReadsHandle(getTargetMutable(), effects);
  modifiesPayload(effects);
}

//===-- outline_cold ------------------------------------------------------===//

DiagnosedSilenceableFailure
transform::OutlineColdOp::apply(transform::TransformRewriter &rewriter,
                                transform::TransformResults &results,
                                transform::TransformState &state) {
  SmallVector<Operation *> functions, calls;
  for (Operation *op : state.getPayloadOps(getTarget())) {
    auto ifOp = dyn_cast<scf::IfOp>(op);
    if (!ifOp)
      return emitSilenceableError() << "expects scf.if";
    Region &cold = ifOp.getThenRegion();
    if (!outlinable(cold))
      return emitDefiniteFailure()
             << "cold region in a continuation or holding work ops";
    auto parent = ifOp->getParentOfType<func::FuncOp>();
    // Constants stay with their uses instead of becoming arguments.
    llvm::SetVector<Value> above;
    getUsedValuesDefinedAbove(cold, above);
    for (Value v : above) {
      Operation *def = v.getDefiningOp();
      if (!def || !def->hasTrait<OpTrait::ConstantLike>())
        continue;
      rewriter.setInsertionPointToStart(&cold.front());
      Value c = rewriter.clone(*def)->getResult(0);
      rewriter.replaceUsesWithIf(v, c, [&](OpOperand &use) {
        return cold.isAncestor(use.getOwner()->getParentRegion());
      });
    }
    SymbolTable table(SymbolTable::getNearestSymbolTable(parent));
    std::string name;
    for (unsigned k = 0;; ++k) {
      name = (parent.getSymName() + "__cold" + Twine(k)).str();
      if (!table.lookup(name))
        break;
    }
    func::CallOp call;
    FailureOr<func::FuncOp> fn =
        outlineSingleBlockRegion(rewriter, ifOp.getLoc(), cold, name, &call);
    if (failed(fn))
      return emitDefiniteFailure() << "cannot outline the cold region";
    fn->setPrivate();
    (*fn)->setAttr("llvm.passthrough",
                   rewriter.getStrArrayAttr({"cold", "noinline"}));
    rewriter.modifyOpInPlace(ifOp, [&] { ifOp->removeAttr(kCold); });
    functions.push_back(*fn);
    calls.push_back(call);
  }
  results.set(cast<OpResult>(getFunctions()), functions);
  results.set(cast<OpResult>(getCalls()), calls);
  return DiagnosedSilenceableFailure::success();
}

void transform::OutlineColdOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  onlyReadsHandle(getTargetMutable(), effects);
  producesHandle(getOperation()->getOpResults(), effects);
  modifiesPayload(effects);
}

//===-- registration ------------------------------------------------------===//

namespace {
class Ring0TransformExtension
    : public transform::TransformDialectExtension<Ring0TransformExtension> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Ring0TransformExtension)
  using Base::Base;

  void init() {
    declareDependentDialect<pdl::PDLDialect>();
    declareDependentDialect<work::WorkDialect>();
    declareGeneratedDialect<arith::ArithDialect>();
    declareGeneratedDialect<func::FuncDialect>();
    declareGeneratedDialect<linalg::LinalgDialect>();
    declareGeneratedDialect<memref::MemRefDialect>();
    registerTransformOps<
#define GET_OP_LIST
#include "ring0/TransformOps/TransformOps.cpp.inc"
        >();
    addDialectDataInitializer<transform::PDLMatchHooks>(
        [](transform::PDLMatchHooks &hooks) {
          llvm::StringMap<PDLConstraintFunction> constraints;
          constraints.try_emplace(
              "ring0_cold_region",
              [](PatternRewriter &, PDLResultList &,
                 ArrayRef<PDLValue> values) -> LogicalResult {
                if (values.size() != 1)
                  return failure();
                auto *op = values[0].dyn_cast<Operation *>();
                return success(op && isColdRegion(op));
              });
          hooks.mergeInPDLMatchHooks(std::move(constraints));
        });
  }
};
} // namespace

void ring0::registerTransformExtension(DialectRegistry &registry) {
  registry.addExtensions<Ring0TransformExtension>();
}
