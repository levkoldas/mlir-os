#include "ring0/Dialects.h"
#include "ring0/TransformOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

using namespace mlir;

#include "ring0/Interfaces.cpp.inc"

//===-- native -------------------------------------------------------------===//

#include "ring0/Native/NativeOpsDialect.cpp.inc"
#include "ring0/Native/NativeOpsEnums.cpp.inc"
#define GET_OP_CLASSES
#include "ring0/Native/NativeOps.cpp.inc"

void ring0::native::NativeDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "ring0/Native/NativeOps.cpp.inc"
      >();
}

/// Verifies one `{first, last, ist}` entry; returns the vector range.
static FailureOr<std::pair<int64_t, int64_t>>
verifyInterruptEntry(Operation *op, Attribute entry) {
  auto dict = dyn_cast<DictionaryAttr>(entry);
  if (!dict)
    return op->emitError("native.interrupt_entry entries must be dictionaries");
  auto first = dict.getAs<IntegerAttr>("first");
  auto last = dict.getAs<IntegerAttr>("last");
  auto ist = dict.getAs<IntegerAttr>("ist");
  if (!first || !last || !ist || dict.size() != 3)
    return op->emitError("native.interrupt_entry entries are {first, last, ist}");
  int64_t f = first.getInt(), l = last.getInt();
  if (f < 0 || l > 255 || f > l)
    return op->emitError("interrupt vector range out of [0, 255]");
  if (ist.getInt() < 0 || ist.getInt() > 7)
    return op->emitError("IST index out of [0, 7]");
  return std::make_pair(f, l);
}

/// Vector ranges of every interrupt handler attribute on `fn`, or failure.
static FailureOr<SmallVector<std::pair<int64_t, int64_t>>>
interruptRanges(Operation *fn, ArrayAttr list) {
  SmallVector<std::pair<int64_t, int64_t>> ranges;
  for (Attribute entry : list) {
    auto r = verifyInterruptEntry(fn, entry);
    if (failed(r))
      return failure();
    ranges.push_back(*r);
  }
  return ranges;
}

LogicalResult
ring0::native::NativeDialect::verifyOperationAttribute(Operation *op,
                                                       NamedAttribute attr) {
  if (attr.getName() != kInterruptEntry)
    return op->emitError("unknown native attribute ") << attr.getName();
  auto fn = dyn_cast<FunctionOpInterface>(op);
  if (!fn)
    return op->emitError("native.interrupt_entry must be on a function");
  auto list = dyn_cast<ArrayAttr>(attr.getValue());
  if (!list || list.empty())
    return op->emitError(
        "native.interrupt_entry must be a non-empty array of entries");
  auto mine = interruptRanges(op, list);
  if (failed(mine))
    return failure();
  ArrayRef<Type> in = fn.getArgumentTypes();
  if (in.size() != 2 || !isa<LLVM::LLVMPointerType>(in[0]) ||
      !in[1].isInteger(64) || !fn.getResultTypes().empty())
    return op->emitError("interrupt handler must be (!llvm.ptr, i64) -> ()");
  // The generated stubs call the handler by name from module assembly.
  if (!cast<SymbolOpInterface>(op).isPublic())
    return op->emitError("interrupt handler must be public");
  if (auto lf = dyn_cast<LLVM::LLVMFuncOp>(op);
      lf && (lf.getLinkage() == LLVM::Linkage::Internal ||
             lf.getLinkage() == LLVM::Linkage::Private))
    return op->emitError("interrupt handler must be public");
  // No vector may have two stubs: compare with the handlers before this one
  // (each pair is reported once, at the later handler).
  SmallVector<std::pair<int64_t, int64_t>> sorted(*mine);
  llvm::sort(sorted);
  for (size_t i = 1; i < sorted.size(); ++i)
    if (sorted[i].first <= sorted[i - 1].second)
      return op->emitError("interrupt vector ")
             << sorted[i].first << " appears in two entries";
  if (Block *block = op->getBlock())
    for (Operation &other : *block) {
      if (&other == op)
        break;
      auto olist = other.getAttrOfType<ArrayAttr>(kInterruptEntry);
      if (!olist)
        continue;
      auto theirs = interruptRanges(&other, olist);
      if (failed(theirs))
        continue; // reported at that handler
      for (auto [f, l] : *mine)
        for (auto [of, ol] : *theirs)
          if (f <= ol && of <= l)
            return op->emitError("interrupt vectors ")
                   << std::max(f, of) << ".." << std::min(l, ol)
                   << " are also handled by '"
                   << cast<SymbolOpInterface>(other).getName() << "'";
    }
  return success();
}

LogicalResult ring0::native::ApTrampolineOp::verify() {
  uint64_t base = getBase();
  if (base % 4096 || base >= 0xF000)
    return emitOpError("trampoline base must be page aligned below 0xF000");
  return success();
}

LogicalResult ring0::native::BootEntryOp::verify() {
  uint64_t n = getStackSize();
  if (n == 0 || n % 16)
    return emitOpError("stack size must be a nonzero multiple of 16");
  return success();
}

//===-- work ---------------------------------------------------------------===//

#include "ring0/Work/WorkOpsDialect.cpp.inc"
#include "ring0/Work/WorkOpsEnums.cpp.inc"
#define GET_OP_CLASSES
#include "ring0/Work/WorkOps.cpp.inc"

void ring0::work::WorkDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "ring0/Work/WorkOps.cpp.inc"
      >();
}

/// Spawn and start targets: a func.func of type (!llvm.ptr) -> i64 (task)
/// or (!llvm.ptr) -> () carrying `work.continuation` (continuation).
static LogicalResult verifyEntry(Operation *op, SymbolTableCollection &tables,
                                 FlatSymbolRefAttr name, bool continuation) {
  auto fn = tables.lookupNearestSymbolFrom<func::FuncOp>(op, name);
  if (!fn)
    return op->emitOpError("'") << name.getValue()
                                << "' does not name a func.func";
  if (fn->hasAttr("work.continuation") != continuation)
    return op->emitOpError("'")
           << name.getValue()
           << (continuation ? "' is not a work.continuation function"
                            : "' is a work.continuation function; use work.start");
  FunctionType ty = fn.getFunctionType();
  bool argOk = ty.getNumInputs() == 1 &&
               isa<LLVM::LLVMPointerType>(ty.getInput(0));
  bool resOk = continuation ? ty.getNumResults() == 0
                            : ty.getNumResults() == 1 &&
                                  ty.getResult(0).isInteger(64);
  if (!argOk || !resOk)
    return op->emitOpError("'")
           << name.getValue() << "' must have type "
           << (continuation ? "(!llvm.ptr) -> ()" : "(!llvm.ptr) -> i64");
  return success();
}

LogicalResult ring0::work::SpawnOp::verify() {
  if (getCpu() && getHome())
    return emitOpError("takes either 'on' (pinned) or 'near' (preferred), "
                       "not both");
  return success();
}

LogicalResult
ring0::work::SpawnOp::verifySymbolUses(SymbolTableCollection &tables) {
  return verifyEntry(*this, tables, getFnAttr(), /*continuation=*/false);
}

LogicalResult
ring0::work::StartOp::verifySymbolUses(SymbolTableCollection &tables) {
  return verifyEntry(*this, tables, getFnAttr(), /*continuation=*/true);
}

LogicalResult
ring0::work::RunOp::verifySymbolUses(SymbolTableCollection &tables) {
  return verifyEntry(*this, tables, getFnAttr(), /*continuation=*/true);
}

/// The resume form of a continuation (ring0-split-continuations):
/// (!llvm.ptr spill, i64 point) -> (), `work.resume_points` = n >= point.
LogicalResult
ring0::work::HandoffOp::verifySymbolUses(SymbolTableCollection &tables) {
  auto fn = tables.lookupNearestSymbolFrom<func::FuncOp>(*this, getFnAttr());
  if (!fn)
    return emitOpError("'") << getFn() << "' does not name a func.func";
  auto points = fn->getAttrOfType<IntegerAttr>("work.resume_points");
  if (!fn->hasAttr("work.continuation") || !points)
    return emitOpError("'") << getFn()
                            << "' is not the resume form of a continuation";
  FunctionType ty = fn.getFunctionType();
  if (ty.getNumInputs() != 2 || !isa<LLVM::LLVMPointerType>(ty.getInput(0)) ||
      !ty.getInput(1).isInteger(64) || ty.getNumResults() != 0)
    return emitOpError("'") << getFn()
                            << "' must have type (!llvm.ptr, i64) -> ()";
  APInt k;
  if (matchPattern(getPoint(), m_ConstantInt(&k)) &&
      (k.getSExtValue() < 1 || k.getSExtValue() > points.getInt()))
    return emitOpError("point ") << k.getSExtValue() << " is not in 1.."
                                 << points.getInt();
  return success();
}

LogicalResult
ring0::work::GroupSpawnOp::verifySymbolUses(SymbolTableCollection &tables) {
  return verifyEntry(*this, tables, getFnAttr(), /*continuation=*/false);
}

LogicalResult ring0::work::ParallelForOp::verify() {
  Region &body = getBody();
  if (body.empty())
    return emitOpError("needs a body");
  Block &entry = body.front();
  if (entry.getNumArguments() != 1 ||
      !entry.getArgument(0).getType().isInteger(64))
    return emitOpError("body must take the iteration number as one i64 "
                       "argument");
  return success();
}

// Region branches of the parallel loops (RegionBranchOpInterface): the body
// runs zero or more times (each iteration on some task) and control returns
// to the op; no values flow along the edges (the iteration number is the
// body's own argument, a reduction's values are combined by the op).
static void loopSuccessors(Operation *op, Region &body, RegionBranchPoint point,
                           SmallVectorImpl<RegionSuccessor> &regions) {
  (void)point;
  regions.push_back(RegionSuccessor(&body));
  regions.push_back(RegionSuccessor(op));
}

void ring0::work::ParallelForOp::getSuccessorRegions(
    RegionBranchPoint point, SmallVectorImpl<RegionSuccessor> &regions) {
  loopSuccessors(*this, getBody(), point, regions);
}

void ring0::work::ParallelReduceOp::getSuccessorRegions(
    RegionBranchPoint point, SmallVectorImpl<RegionSuccessor> &regions) {
  loopSuccessors(*this, getBody(), point, regions);
}

void ring0::work::PeriodicOp::getSuccessorRegions(
    RegionBranchPoint point, SmallVectorImpl<RegionSuccessor> &regions) {
  loopSuccessors(*this, getBody(), point, regions);
}

MutableOperandRange
ring0::work::ReduceYieldOp::getMutableSuccessorOperands(RegionSuccessor) {
  return MutableOperandRange(getOperation(), 0, 0);
}

MutableOperandRange
ring0::work::PeriodicNextOp::getMutableSuccessorOperands(RegionSuccessor) {
  return MutableOperandRange(getOperation(), 0, 0);
}

/// The body's entry block takes exactly `types`.
static LogicalResult verifyBodyArgs(Operation *op, Region &body,
                                    ArrayRef<Type> types, StringRef what) {
  if (body.empty())
    return op->emitOpError("needs a body");
  if (TypeRange(body.front().getArgumentTypes()) != TypeRange(types))
    return op->emitOpError("body must take ") << what;
  return success();
}

LogicalResult ring0::work::ParallelReduceOp::verify() {
  Type i64 = IntegerType::get(getContext(), 64);
  return verifyBodyArgs(*this, getBody(), {i64},
                        "the iteration number as one i64 argument");
}

LogicalResult ring0::work::PeriodicOp::verify() {
  Type i64 = IntegerType::get(getContext(), 64);
  APInt c;
  if (matchPattern(getPeriod(), m_ConstantInt(&c)) && !c.isStrictlyPositive())
    return emitOpError("period must be positive");
  return verifyBodyArgs(*this, getBody(), {i64, i64},
                        "the tick and its lateness as two i64 arguments");
}

LogicalResult ring0::work::YieldCheckOp::verify() {
  auto fn = (*this)->getParentOfType<FunctionOpInterface>();
  if (!fn || !fn->hasAttr("work.continuation"))
    return emitOpError("is only valid in a work.continuation function (tasks "
                       "are preempted by the scheduler tick)");
  return success();
}

LogicalResult ring0::work::FireOp::verify() {
  size_t rates = getConsume().size() + getProduce().size();
  if (getPorts().size() != rates)
    return emitOpError("has ")
           << getPorts().size() << " ports but " << rates << " rates";
  for (int64_t r : getConsume())
    if (r <= 0)
      return emitOpError("consumption rates must be positive");
  for (int64_t r : getProduce())
    if (r <= 0)
      return emitOpError("production rates must be positive");
  return success();
}

/// The function `name` as (argument types, result types), from a func.func
/// or an llvm.func; failure when it names neither.
static FailureOr<std::pair<SmallVector<Type>, SmallVector<Type>>>
signatureOf(Operation *op, SymbolTableCollection &tables,
            FlatSymbolRefAttr name) {
  Operation *target = tables.lookupNearestSymbolFrom(op, name);
  if (auto f = dyn_cast_or_null<func::FuncOp>(target))
    return std::make_pair(SmallVector<Type>(f.getArgumentTypes()),
                          SmallVector<Type>(f.getResultTypes()));
  if (auto f = dyn_cast_or_null<LLVM::LLVMFuncOp>(target)) {
    LLVM::LLVMFunctionType t = f.getFunctionType();
    SmallVector<Type> res;
    if (!isa<LLVM::LLVMVoidType>(t.getReturnType()))
      res.push_back(t.getReturnType());
    return std::make_pair(SmallVector<Type>(t.getParams()), res);
  }
  return failure();
}

LogicalResult
ring0::work::FireOp::verifySymbolUses(SymbolTableCollection &tables) {
  auto sig = signatureOf(*this, tables, getKernelAttr());
  if (failed(sig))
    return emitOpError("'") << getKernel()
                            << "' does not name a func.func or llvm.func";
  Type ptr = LLVM::LLVMPointerType::get(getContext());
  Type i64 = IntegerType::get(getContext(), 64);
  auto &[args, res] = *sig;
  if (args.size() != getPorts().size() + 1 ||
      !llvm::all_of(args, [&](Type t) { return t == ptr; }) ||
      res.size() != 1 || res[0] != i64)
    return emitOpError("kernel '")
           << getKernel() << "' must take " << getPorts().size() + 1
           << " pointers (ctx, ports) and return i64";
  return success();
}

LogicalResult ring0::work::ModeDispatchOp::verify() {
  if (getModes().empty())
    return emitOpError("needs at least one mode");
  return success();
}

LogicalResult
ring0::work::ModeDispatchOp::verifySymbolUses(SymbolTableCollection &tables) {
  SmallVector<Type> want(getArgs().getTypes());
  for (Attribute a : getModes()) {
    auto name = cast<FlatSymbolRefAttr>(a);
    auto sig = signatureOf(*this, tables, name);
    if (failed(sig))
      return emitOpError("'") << name.getValue()
                              << "' does not name a func.func or llvm.func";
    if (TypeRange(sig->first) != TypeRange(want) || sig->second.size() != 1 ||
        !sig->second[0].isInteger(64))
      return emitOpError("mode '")
             << name.getValue() << "' must have the type of the arguments "
             << "and return i64";
  }
  return success();
}

LogicalResult
ring0::work::FnAddrOp::verifySymbolUses(SymbolTableCollection &tables) {
  Operation *target = tables.lookupNearestSymbolFrom(*this, getFnAttr());
  if (!isa_and_nonnull<func::FuncOp, LLVM::LLVMFuncOp>(target))
    return emitOpError("'") << getFn()
                            << "' does not name a func.func or llvm.func";
  return success();
}

static LogicalResult verifyPercpuField(Operation *op, SymbolRefAttr field) {
  if (field.getRootReference().getValue() != "percpu" ||
      field.getNestedReferences().size() != 1)
    return op->emitOpError("field must be @percpu::@<field>, got ") << field;
  return success();
}
LogicalResult ring0::work::PercpuRefOp::verify() {
  return verifyPercpuField(*this, getField());
}
LogicalResult ring0::work::PercpuRefOfOp::verify() {
  return verifyPercpuField(*this, getField());
}
LogicalResult ring0::work::PercpuAddOp::verify() {
  return verifyPercpuField(*this, getField());
}

//===-- io -----------------------------------------------------------------===//

#include "ring0/IO/IOOpsDialect.cpp.inc"
#include "ring0/IO/IOOpsEnums.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "ring0/IO/IOOpsTypes.cpp.inc"
#define GET_OP_CLASSES
#include "ring0/IO/IOOps.cpp.inc"

void ring0::io::IODialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "ring0/IO/IOOpsTypes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "ring0/IO/IOOps.cpp.inc"
      >();
}

LogicalResult ring0::io::SgType::verify(
    function_ref<InFlightDiagnostic()> emitError, unsigned inlineCount) {
  if (inlineCount < 1 || inlineCount > 64)
    return emitError() << "inline element count must be in [1, 64], got "
                       << inlineCount;
  return success();
}

LogicalResult ring0::io::DeviceFenceOp::verify() {
  if (getDomain() == Domain::persistent && getOrder() != Order::store_store)
    return emitOpError("persistence orders stores only (store_store)");
  return success();
}

/// True when `v` is a constant integer below `min`.
static bool constantBelow(Value v, int64_t min) {
  APInt c;
  return matchPattern(v, m_ConstantInt(&c)) && c.getSExtValue() < min;
}
/// True when `v` is the constant 0 (or absent).
static bool zeroOrAbsent(Value v) {
  APInt c;
  return !v || (matchPattern(v, m_ConstantInt(&c)) && c.isZero());
}

LogicalResult ring0::io::DmaMapSgOp::verify() {
  if (constantBelow(getToDevice(), 0) ||
      (getFromDevice() && constantBelow(getFromDevice(), 0)))
    return emitOpError("element counts must not be negative");
  if (zeroOrAbsent(getToDevice()) && zeroOrAbsent(getFromDevice()))
    return emitOpError("maps no element");
  return success();
}

LogicalResult ring0::io::SubmitOp::verify() {
  if (constantBelow(getOut(), 0) || constantBelow(getIn(), 0))
    return emitOpError("element counts must not be negative");
  if (zeroOrAbsent(getOut()) && zeroOrAbsent(getIn()))
    return emitOpError("request has no element");
  return success();
}

/// Span values are linear: at most one use consumes each on every path
/// (sg_push or a structured control-flow op passing it on; uses in mutually
/// exclusive branches of an scf.if are alternatives); sg_len and sg_data
/// only read it.
static LogicalResult verifyLinear(Operation *op, Value span) {
  SmallVector<Operation *> consumers;
  for (OpOperand &use : span.getUses())
    if (!isa<ring0::io::SgLenOp, ring0::io::SgDataOp>(use.getOwner()))
      consumers.push_back(use.getOwner());
  for (size_t i = 0; i < consumers.size(); ++i)
    for (size_t j = i + 1; j < consumers.size(); ++j)
      if (consumers[i] == consumers[j] ||
          !insideMutuallyExclusiveRegions(consumers[i], consumers[j]))
        return op->emitOpError("span operand must be consumed at most once "
                               "on every path, found ")
               << consumers.size() << " consumers that may both run";
  return success();
}

LogicalResult ring0::io::SgPushOp::verify() {
  return verifyLinear(*this, getSpan());
}


//===-- data ---------------------------------------------------------------===//

#include "ring0/Data/DataOpsDialect.cpp.inc"
#include "ring0/Data/DataOpsEnums.cpp.inc"
#define GET_OP_CLASSES
#include "ring0/Data/DataOps.cpp.inc"

void ring0::data::DataDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "ring0/Data/DataOps.cpp.inc"
      >();
}

LogicalResult ring0::data::EditOp::verify() {
  if (constantBelow(getN(), 0))
    return emitOpError("record count must not be negative");
  return success();
}

LogicalResult ring0::data::ViewDeltaOp::verify() {
  if (constantBelow(getMax(), 1))
    return emitOpError("max must be positive");
  APInt a, b;
  if (matchPattern(getSince(), m_ConstantInt(&a)) &&
      matchPattern(getUntil(), m_ConstantInt(&b)) && a.ugt(b))
    return emitOpError("empty time range");
  return success();
}

LogicalResult ring0::data::ExtentEncodeOp::verify() {
  if (!getLevel())
    return success();
  if (getCodec() == Codec::raw)
    return emitOpError("'level' is only valid with the lz4 and zstd codecs");
  if (getCodec() == Codec::lz4 && *getLevel() > 9)
    return emitOpError("lz4 levels are 1..9");
  return success();
}

//===-- algo ---------------------------------------------------------------===//

#include "ring0/Algo/AlgoOpsDialect.cpp.inc"
#include "ring0/Algo/AlgoOpsEnums.cpp.inc"
#define GET_OP_CLASSES
#include "ring0/Algo/AlgoOps.cpp.inc"

void ring0::algo::AlgoDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "ring0/Algo/AlgoOps.cpp.inc"
      >();
}

LogicalResult ring0::algo::BlockTransformOp::verify() {
  if (constantBelow(getStride(), 8))
    return emitOpError("stride must be at least 8 bytes");
  return success();
}

LogicalResult ring0::algo::ColorConvertOp::verify() {
  if (constantBelow(getN(), 0))
    return emitOpError("pixel count must not be negative");
  return success();
}

LogicalResult ring0::algo::SwizzleOp::verify() {
  if (constantBelow(getN(), 0))
    return emitOpError("pixel count must not be negative");
  return success();
}

LogicalResult ring0::algo::HuffmanDecodeOp::verify() {
  if (getDc() == getAc())
    return emitOpError("DC and AC tables must be different values");
  return success();
}

//===-- render -------------------------------------------------------------===//

#include "ring0/Render/RenderOpsDialect.cpp.inc"
#include "ring0/Render/RenderOpsEnums.cpp.inc"
#define GET_OP_CLASSES
#include "ring0/Render/RenderOps.cpp.inc"

void ring0::render::RenderDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "ring0/Render/RenderOps.cpp.inc"
      >();
}

//===-- approx -------------------------------------------------------------===//

#include "ring0/Approx/ApproxOpsDialect.cpp.inc"
#define GET_OP_CLASSES
#include "ring0/Approx/ApproxOps.cpp.inc"

void ring0::approx::ApproxDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "ring0/Approx/ApproxOps.cpp.inc"
      >();
}

/// The largest |x| musl's two-part f64 reduction modulo pi/2 is exact for.
static constexpr double kMaxPeriodicBound = 421657428.2663131; // 2^28 pi/2

static LogicalResult verifyBound(Operation *op, float bound) {
  if (!(bound > 0.0f) || bound > kMaxPeriodicBound)
    return op->emitOpError("bound must be in (0, 2^28 pi/2]");
  return success();
}

LogicalResult ring0::approx::SinOp::verify() {
  return verifyBound(*this, getBound().convertToFloat());
}

LogicalResult ring0::approx::CosOp::verify() {
  return verifyBound(*this, getBound().convertToFloat());
}

//===-- sync ---------------------------------------------------------------===//

#include "ring0/Sync/SyncOpsDialect.cpp.inc"
#include "ring0/Sync/SyncOpsEnums.cpp.inc"
#define GET_OP_CLASSES
#include "ring0/Sync/SyncOps.cpp.inc"

void ring0::sync::SyncDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "ring0/Sync/SyncOps.cpp.inc"
      >();
}

/// A crystal op names its domain; hazard pointers have one global domain.
static LogicalResult verifyDomain(Operation *op, ring0::sync::Scheme scheme,
                                  Value domain) {
  bool crystal = scheme == ring0::sync::Scheme::crystal;
  if (crystal && !domain)
    return op->emitOpError("crystal needs its domain: crystal(%dom)");
  if (!crystal && domain)
    return op->emitOpError("hazard pointers have no domain operand");
  return success();
}

LogicalResult ring0::sync::AcquireOp::verify() {
  return verifyDomain(*this, getScheme(), getDomain());
}

LogicalResult ring0::sync::ProtectOp::verify() {
  return verifyDomain(*this, getScheme(), getDomain());
}

LogicalResult ring0::sync::ClearOp::verify() {
  if (getScheme() != Scheme::hazard)
    return emitOpError("only hazard slots are cleared; an era reservation "
                       "ends with the next protection or the release");
  return verifyDomain(*this, getScheme(), getDomain());
}

LogicalResult ring0::sync::DupOp::verify() {
  if (getScheme() != Scheme::crystal)
    return emitOpError("only era reservations (crystal) are duplicated");
  return verifyDomain(*this, getScheme(), getDomain());
}

LogicalResult ring0::sync::ReleaseOp::verify() {
  return verifyDomain(*this, getScheme(), getDomain());
}

LogicalResult ring0::sync::RetireOp::verify() {
  if (getScheme() == Scheme::hazard && !getObject())
    return emitOpError("hazard retirement names the object: object %obj");
  if (getScheme() == Scheme::crystal && getObject())
    return emitOpError("crystal takes the object from cr_birth's node; "
                       "no object operand");
  return verifyDomain(*this, getScheme(), getDomain());
}

//===-- layout -------------------------------------------------------------===//

#include "ring0/Layout/LayoutOpsDialect.cpp.inc"
#define GET_OP_CLASSES
#include "ring0/Layout/LayoutOps.cpp.inc"

void ring0::layout::LayoutDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "ring0/Layout/LayoutOps.cpp.inc"
      >();
}

std::shared_ptr<ring0::LayoutDefs> ring0::layout::LayoutDialect::getOrLoadDefs(
    StringRef defs, StringRef plan,
    llvm::function_ref<std::shared_ptr<ring0::LayoutDefs>()> load) {
  llvm::sys::SmartScopedLock<true> guard(defsMutex);
  std::shared_ptr<ring0::LayoutDefs> &slot =
      defsCache[{defs.str(), plan.str()}];
  if (!slot)
    slot = load();
  return slot;
}

LogicalResult ring0::layout::StructOp::verify() {
  if (std::optional<StringRef> r = getRepr()) {
    if (!llvm::is_contained({"natural", "reordered", "packed", "auto"}, *r))
      return emitOpError("repr must be natural, reordered, packed or auto, got '")
             << *r << "'";
    if (*r == "auto" && getExpectSize())
      return emitOpError("repr \"auto\" may change the size that expect_size "
                         "pins");
  }
  if (auto a = getAlign()) {
    uint64_t v = *a;
    if (v == 0 || (v & (v - 1)) != 0)
      return emitOpError("align ") << v << " is not a power of two";
  }
  for (Operation &op : getBody().front())
    if (!isa<FieldOp>(op))
      return op.emitOpError("only layout.field may appear in a layout.struct");
  return success();
}

/// Field types with a fixed natural layout: i8/i16/i32/i64, f32/f64 and the
/// default-address-space !llvm.ptr.
static bool isLayoutScalar(Type t) {
  if (auto i = dyn_cast<IntegerType>(t))
    return llvm::is_contained({8u, 16u, 32u, 64u}, i.getWidth());
  if (t.isF32() || t.isF64())
    return true;
  auto p = dyn_cast<LLVM::LLVMPointerType>(t);
  return p && p.getAddressSpace() == 0;
}

LogicalResult ring0::layout::FieldOp::verify() {
  if (static_cast<bool>(getType()) == static_cast<bool>(getRecordAttr()))
    return emitOpError("needs exactly one of a scalar type or a struct name");
  if (auto t = getType(); t && !isLayoutScalar(*t))
    return emitOpError("field type must be i8, i16, i32, i64, f32, f64 or "
                       "!llvm.ptr, got ")
           << *t;
  if (auto c = dyn_cast_or_null<IntegerAttr>(getCountAttr());
      c && c.getInt() <= 0)
    return emitOpError("count must be positive");
  return success();
}

LogicalResult ring0::layout::ViewOp::verify() {
  auto ty = getType();
  if (getSizes().size() != static_cast<size_t>(ty.getRank()) ||
      getStrides().size() != static_cast<size_t>(ty.getRank()))
    return emitOpError("needs one size and one stride per dimension");
  int64_t offset;
  SmallVector<int64_t> strides;
  if (failed(ty.getStridesAndOffset(strides, offset)) || offset != 0)
    return emitOpError("result layout must be strided with offset 0");
  return success();
}

// `@f : i64 [count (N | @CONST)]` or `@f : @struct [count ...]`.
ParseResult ring0::layout::FieldOp::parse(OpAsmParser &parser,
                                          OperationState &result) {
  StringAttr name;
  if (parser.parseSymbolName(name, getSymNameAttrName(result.name),
                             result.attributes) ||
      parser.parseColon())
    return failure();
  StringAttr ref;
  if (succeeded(parser.parseOptionalSymbolName(ref))) {
    result.addAttribute(getRecordAttrName(result.name),
                        FlatSymbolRefAttr::get(ref));
  } else {
    Type t;
    if (parser.parseType(t))
      return failure();
    result.addAttribute(getTypeAttrName(result.name), TypeAttr::get(t));
  }
  if (succeeded(parser.parseOptionalKeyword("count"))) {
    StringAttr cref;
    if (succeeded(parser.parseOptionalSymbolName(cref))) {
      result.addAttribute(getCountAttrName(result.name),
                          FlatSymbolRefAttr::get(cref));
    } else {
      int64_t n;
      if (parser.parseInteger(n))
        return failure();
      result.addAttribute(getCountAttrName(result.name),
                          parser.getBuilder().getI64IntegerAttr(n));
    }
  }
  return parser.parseOptionalAttrDict(result.attributes);
}

void ring0::layout::FieldOp::print(OpAsmPrinter &p) {
  p << ' ';
  p.printSymbolName(getSymName());
  p << " : ";
  if (auto t = getType())
    p << *t;
  else
    p.printAttributeWithoutType(getRecordAttr());
  if (Attribute c = getCountAttr()) {
    p << " count ";
    if (auto i = dyn_cast<IntegerAttr>(c))
      p << i.getInt();
    else
      p.printAttributeWithoutType(c);
  }
  p.printOptionalAttrDict((*this)->getAttrs(),
                          {getSymNameAttrName(), getTypeAttrName(),
                           getRecordAttrName(), getCountAttrName()});
}

void ring0::registerDialects(DialectRegistry &registry) {
  registry.insert<native::NativeDialect, work::WorkDialect, io::IODialect,
                  data::DataDialect, algo::AlgoDialect,
                  render::RenderDialect, approx::ApproxDialect,
                  sync::SyncDialect, layout::LayoutDialect>();
  registerTransformExtension(registry);
}
