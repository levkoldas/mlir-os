// ring0-lower-layout: resolve `layout` references to constant byte offsets.
//
// Definitions: every `*.mlir` in the `defs` directory is parsed once per
// MLIR context and (defs, plan) pair into one table: struct name -> fields
// and const name -> value.  The table is memoised in the context's layout
// dialect (LayoutDialect::getOrLoadDefs), so the pass managers of all
// modules one r0-lower run lowers concurrently share a single parse; after
// it is resolved the table is only read (O(1) lookups), so concurrent
// lowerings need no further synchronisation.  Struct layouts follow the natural C rules:
//   field offset = round_up(previous end, field alignment)
//   struct align = max(field alignments, `align`)
//   struct size  = round_up(end of last field, struct align)
//   array field  = count x element size (element stride = element size)
// in the representation `repr` selects (layout.struct): declaration order
// ("natural"), decreasing alignment ("reordered"), or back to back with
// struct alignment 1 ("packed").
//
// Lowering (one walk per function, the functions concurrently: the table
// is read-only and the per-CPU block array is declared before):
//   layout.addr  -> llvm.getelementptr i8 %p[offset] (+ index x stride)
//   layout.load  -> llvm.load  of the field at the alignment its
//                   representation guarantees (atomic: must be natural)
//   layout.store -> llvm.store of the field, likewise
//   layout.size / offset / constant -> llvm.mlir.constant
//   layout.view  -> memref descriptor {p, p, 0, sizes, strides}, bridged to
//                   the memref type until finalize-memref-to-llvm
//   work.percpu_ref @percpu::@f     -> load gs:0 (block base) + offset
//   work.percpu_ref_of %cpu, @percpu::@f
//                    -> @percpu_blocks + cpu * size(@percpu) + offset
//   work.percpu_add @percpu::@f, %n -> `add $n, %gs:offset`, one
//                                      unlocked instruction (owner-only
//                                      writes; inline assembly, memory
//                                      and flags clobbered)
// Every reference is checked: unknown struct/field/const, load/store type
// != field type, an index on a non-array field, a missing index on an
// array field, and a load/store of a struct-typed field.  A module being
// lowered may not define layout.struct or layout.const itself: definitions
// live only in the defs directory.
#include "ring0/Dialects.h"
#include "ring0/Parallel.h"
#include "ring0/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SourceMgr.h"

#include <algorithm>
#include <map>
#include <string>

using namespace mlir;
namespace layout = ring0::layout;
namespace work = ring0::work;

namespace ring0 {
#define GEN_PASS_DEF_LOWERLAYOUT
#include "ring0/Passes.h.inc"
} // namespace ring0

namespace {

struct FieldInfo {
  uint64_t offset = 0;
  uint64_t elemSize = 0;  // size of one element
  uint64_t align = 1;     // natural alignment of the element
  uint64_t access = 1;    // alignment guaranteed at access (repr-dependent)
  int64_t count = 0;      // 0: not an array
  Type type;              // null for a struct-typed field
};

struct StructInfo {
  layout::StructOp op;
  enum { Unvisited, Visiting, Done } state = Unvisited;
  uint64_t size = 0, align = 1;
  llvm::StringMap<FieldInfo> fields;
};

/// Whole-program access facts of one field (r0-gen layoutplan).
struct FieldUse {
  double weight = 0; // static frequency estimate of its accesses
  bool pinned = false; // atomic access or address taken: keep it aligned
};

uint64_t scalarSize(Type t) {
  if (isa<LLVM::LLVMPointerType>(t))
    return 8;
  return t.getIntOrFloatBitWidth() / 8;
}

} // namespace

namespace ring0 {

/// The resolved definition table.
class LayoutTable {
public:
  /// Adds the definitions of `module`; diagnoses duplicates.
  LogicalResult add(ModuleOp module) {
    for (Operation &op : *module.getBody()) {
      if (auto s = dyn_cast<layout::StructOp>(op)) {
        if (!symbols.insert({s.getSymName(), &op}).second)
          return s.emitOpError("redefines '") << s.getSymName() << "'";
        structs[s.getSymName()].op = s;
      } else if (auto c = dyn_cast<layout::ConstOp>(op)) {
        if (!symbols.insert({c.getSymName(), &op}).second)
          return c.emitOpError("redefines '") << c.getSymName() << "'";
        consts[c.getSymName()] = c.getValue();
      } else {
        return op.emitError("layout definition modules may hold only "
                            "layout.struct and layout.const");
      }
    }
    return success();
  }

  /// Reads the field access plan: lines "<struct> <field> <weight>
  /// <atomic|addr|->".
  LogicalResult readPlan(StringRef text, Location loc) {
    SmallVector<StringRef> lines;
    text.split(lines, '\n', -1, /*KeepEmpty=*/false);
    for (StringRef line : lines) {
      SmallVector<StringRef, 4> w;
      line.split(w, ' ', -1, /*KeepEmpty=*/false);
      double weight;
      if (w.size() != 4 || w[2].getAsDouble(weight))
        return emitError(loc) << "ring0-lower-layout: bad plan line '" << line
                              << "'";
      FieldUse &u = plan[(w[0] + "::" + w[1]).str()];
      u.weight = weight;
      u.pinned = w[3] != "-";
    }
    havePlan = true;
    return success();
  }

  /// Computes every layout and checks `expect_size`.  A struct an
  /// `expect_size` struct embeds (transitively) keeps its declared layout:
  /// the pinned size depends on it, so any other representation would need
  /// a conversion at every access through the outer struct, priced as
  /// unaffordable.
  LogicalResult resolve() {
    SmallVector<StringRef> work;
    for (auto &e : structs)
      if (e.second.op.getExpectSize())
        work.push_back(e.first());
    while (!work.empty()) {
      StringRef name = work.pop_back_val();
      if (!pinned.insert(name).second)
        continue;
      StructInfo &s = structs[name];
      for (auto f : s.op.getBody().front().getOps<layout::FieldOp>())
        if (auto r = f.getRecordAttr())
          if (structs.count(r.getValue()))
            work.push_back(r.getValue());
    }
    for (auto &e : structs)
      if (failed(compute(e.second)))
        return failure();
    return success();
  }

  StructInfo *getStruct(StringRef name) {
    auto it = structs.find(name);
    return it == structs.end() ? nullptr : &it->second;
  }
  std::optional<int64_t> getConst(StringRef name) const {
    auto it = consts.find(name);
    if (it == consts.end())
      return std::nullopt;
    return it->second;
  }

private:
  /// One field before placement.
  struct Pending {
    StringRef name;
    FieldInfo info;
    uint64_t n = 1;    // elements
    double weight = 1; // plan weight (1 without a plan)
    bool keepAligned = false;
  };

  /// Places `fields` in `order`, packed or at natural alignment; returns
  /// the struct size and alignment.
  static std::pair<uint64_t, uint64_t>
  place(std::vector<Pending> &fields, ArrayRef<size_t> order, bool packed,
        uint64_t minAlign) {
    uint64_t end = 0, align = minAlign;
    for (size_t i : order) {
      FieldInfo &f = fields[i].info;
      f.offset = packed ? end : llvm::alignTo(end, f.align);
      end = f.offset + fields[i].n * f.elemSize;
      if (!packed)
        align = std::max(align, f.align);
    }
    uint64_t size = llvm::alignTo(end, align);
    for (Pending &p : fields) {
      // Guaranteed alignment: the base is aligned to the struct, the field
      // to the largest power of two dividing its offset.
      uint64_t offAlign = p.info.offset ? (p.info.offset & -p.info.offset)
                                        : align;
      p.info.access = std::min({p.info.align, offAlign, align});
    }
    return {size, align};
  }

  /// Cost of a placement (scaled; lower is better): every access costs 640,
  /// a misaligned one 64 + 10 (size - 1) more (the expected cache-line
  /// split for a uniformly placed base), and every 64-byte line the struct
  /// spans costs 640 times the weight of its hottest field (lines fetched).
  static double cost(ArrayRef<Pending> fields, ArrayRef<size_t> order) {
    double c = 0, hottest = 0;
    uint64_t last = 0;
    for (size_t i : order) {
      const Pending &p = fields[i];
      const FieldInfo &f = p.info;
      double access = 640;
      if (f.access < f.align)
        access += 64 + 10.0 * (f.elemSize - 1);
      c += p.weight * access;
      uint64_t lo = f.offset / 64, hi = (f.offset + p.n * f.elemSize - 1) / 64;
      if (lo != last)
        hottest = 0;
      c += 640 * (std::max(0.0, p.weight - hottest) + (hi - lo) * p.weight);
      hottest = hi == lo ? std::max(hottest, p.weight) : p.weight;
      last = hi;
    }
    return c;
  }

  LogicalResult compute(StructInfo &s) {
    if (s.state == StructInfo::Done)
      return success();
    if (s.state == StructInfo::Visiting)
      return s.op.emitOpError("contains itself");
    s.state = StructInfo::Visiting;
    std::vector<Pending> fields;
    for (auto f : s.op.getBody().front().getOps<layout::FieldOp>()) {
      Pending p;
      p.name = f.getSymName();
      FieldInfo &info = p.info;
      if (auto t = f.getType()) {
        info.type = *t;
        info.elemSize = info.align = scalarSize(*t);
      } else {
        StructInfo *inner = getStruct(f.getRecordAttr().getValue());
        if (!inner)
          return f.emitOpError("unknown struct '")
                 << f.getRecordAttr().getValue() << "'";
        if (failed(compute(*inner)))
          return failure();
        info.elemSize = inner->size;
        info.align = inner->align;
      }
      if (Attribute c = f.getCountAttr()) {
        if (auto i = dyn_cast<IntegerAttr>(c)) {
          info.count = i.getInt();
        } else {
          StringRef cname = cast<FlatSymbolRefAttr>(c).getValue();
          std::optional<int64_t> v = getConst(cname);
          if (!v)
            return f.emitOpError("unknown constant '") << cname << "'";
          if (*v <= 0)
            return f.emitOpError("count '") << cname << "' = " << *v
                                            << " is not positive";
          info.count = *v;
        }
        p.n = info.count;
      }
      if (havePlan) {
        auto it = plan.find((s.op.getSymName() + "::" + p.name).str());
        p.weight = it == plan.end() ? 0 : it->second.weight;
        p.keepAligned = it != plan.end() && it->second.pinned;
      }
      fields.push_back(std::move(p));
    }
    uint64_t minAlign = s.op.getAlign().value_or(1);
    SmallVector<size_t> declared;
    for (size_t i = 0; i < fields.size(); ++i)
      declared.push_back(i);
    StringRef repr = s.op.getRepr().value_or("natural");
    if (repr == "auto" && pinned.contains(s.op.getSymName()))
      repr = "natural";
    bool packed = repr == "packed";
    SmallVector<size_t> order = declared;
    auto alignFirst = [&](size_t a, size_t b) {
      return fields[a].info.align > fields[b].info.align;
    };
    if (repr == "reordered") {
      llvm::stable_sort(order, alignFirst);
    } else if (repr == "auto") {
      uint64_t bestSize = place(fields, order, false, minAlign).first;
      double best = cost(fields, order);
      auto consider = [&](ArrayRef<size_t> candidate, bool pack) {
        uint64_t size = place(fields, candidate, pack, minAlign).first;
        if (pack && llvm::any_of(fields, [](const Pending &p) {
              return p.keepAligned && p.info.access < p.info.align;
            }))
          return;
        double score = cost(fields, candidate);
        if (score < best || (score == best && size < bestSize)) {
          best = score;
          bestSize = size;
          order.assign(candidate.begin(), candidate.end());
          packed = pack;
        }
      };
      auto candidate = declared;
      llvm::stable_sort(candidate, alignFirst);
      consider(candidate, false);
      if (havePlan) {
        candidate = declared;
        llvm::stable_sort(candidate, [&](size_t a, size_t b) {
          return fields[a].weight > fields[b].weight;
        });
        consider(candidate, false);
        llvm::stable_sort(candidate, [&](size_t a, size_t b) {
          const Pending &x = fields[a], &y = fields[b];
          return x.weight * (y.n * y.info.elemSize) >
                 y.weight * (x.n * x.info.elemSize);
        });
        consider(candidate, false);
        consider(declared, true);
      }
    }
    auto [size, align] = place(fields, order, packed, minAlign);
    for (Pending &p : fields)
      if (!s.fields.insert({p.name, p.info}).second)
        return s.op.emitOpError("duplicate field '") << p.name << "'";
    s.align = align;
    s.size = size;
    if (auto want = s.op.getExpectSize(); want && *want != s.size)
      return s.op.emitOpError("computed size ")
             << s.size << " differs from expect_size " << *want;
    s.state = StructInfo::Done;
    return success();
  }

  llvm::StringMap<Operation *> symbols;
  llvm::StringMap<StructInfo> structs;
  llvm::StringMap<int64_t> consts;
  llvm::StringSet<> pinned;
  std::map<std::string, FieldUse> plan;
  bool havePlan = false;
};

/// The loaded definitions: the resolved table and the definition modules
/// its ops point into.
class LayoutDefs {
public:
  LayoutTable table;
  std::vector<OwningOpRef<ModuleOp>> modules;
};

} // namespace ring0

namespace {

/// Parses every definition module of `defs` and the plan into a resolved
/// table; null after a diagnosed failure.
std::shared_ptr<ring0::LayoutDefs> loadDefs(MLIRContext *ctx, StringRef defs,
                                            StringRef plan) {
  auto loaded = std::make_shared<ring0::LayoutDefs>();
  if (defs.empty())
    return loaded;
  std::error_code ec;
  SmallVector<std::string> files;
  for (llvm::sys::fs::directory_iterator it(defs, ec), end;
       it != end && !ec; it.increment(ec))
    if (llvm::sys::path::extension(it->path()) == ".mlir")
      files.push_back(it->path());
  if (ec) {
    emitError(UnknownLoc::get(ctx))
        << "ring0-lower-layout: cannot read defs directory '" << defs
        << "': " << ec.message();
    return nullptr;
  }
  llvm::sort(files); // deterministic diagnostics
  ParserConfig config(ctx);
  for (const std::string &file : files) {
    OwningOpRef<ModuleOp> m = parseSourceFile<ModuleOp>(file, config);
    if (!m || failed(loaded->table.add(*m)))
      return nullptr;
    loaded->modules.push_back(std::move(m));
  }
  if (!plan.empty()) {
    auto buf = llvm::MemoryBuffer::getFile(plan);
    if (!buf) {
      emitError(UnknownLoc::get(ctx))
          << "ring0-lower-layout: cannot read plan '" << plan
          << "': " << buf.getError().message();
      return nullptr;
    }
    if (failed(loaded->table.readPlan((*buf)->getBuffer(),
                                      UnknownLoc::get(ctx))))
      return nullptr;
  }
  if (failed(loaded->table.resolve()))
    return nullptr;
  return loaded;
}

struct LowerLayoutPass : ring0::impl::LowerLayoutBase<LowerLayoutPass> {
  using LowerLayoutBase::LowerLayoutBase;

  LogicalResult initialize(MLIRContext *ctx) override {
    defsLoaded = ctx->getOrLoadDialect<layout::LayoutDialect>()->getOrLoadDefs(
        defs, plan, [&] { return loadDefs(ctx, defs, plan); });
    return success(defsLoaded != nullptr);
  }

  void runOnOperation() override;

  std::shared_ptr<ring0::LayoutDefs> defsLoaded;
};

/// Resolves `@S::f`; diagnoses at `op`.
FailureOr<const FieldInfo *> lookupField(ring0::LayoutTable &t, Operation *op,
                                         SymbolRefAttr ref) {
  if (ref.getNestedReferences().size() != 1)
    return op->emitOpError("field reference must be @struct::field, got ")
           << ref;
  StructInfo *s = t.getStruct(ref.getRootReference());
  if (!s)
    return op->emitOpError("unknown struct '")
           << ref.getRootReference().getValue() << "'";
  auto it = s->fields.find(ref.getLeafReference());
  if (it == s->fields.end())
    return op->emitOpError("struct '")
           << ref.getRootReference().getValue() << "' has no field '"
           << ref.getLeafReference().getValue() << "'";
  return &it->second;
}

struct GlobalBackings {
  explicit GlobalBackings(const SymbolTable &symbols) : symbols(symbols) {}

  void addAccessor(StringRef name, Region &body) {
    if (!body.hasOneBlock())
      return;
    Operation *ret = body.front().getTerminator();
    if (!isa<func::ReturnOp, LLVM::ReturnOp>(ret) || ret->getNumOperands() != 1)
      return;
    if (auto addr = ret->getOperand(0).getDefiningOp<LLVM::AddressOfOp>())
      if (auto global = symbols.lookup<LLVM::GlobalOp>(addr.getGlobalName()))
        accessors.try_emplace(name, global);
  }

  LLVM::GlobalOp lookup(Value base) const {
    LLVM::GlobalOp global;
    if (auto addr = base.getDefiningOp<LLVM::AddressOfOp>())
      global = symbols.lookup<LLVM::GlobalOp>(addr.getGlobalName());
    else if (auto call = base.getDefiningOp<func::CallOp>())
      global = accessors.lookup(call.getCallee());
    else if (auto call = base.getDefiningOp<LLVM::CallOp>()) {
      if (auto callee = call.getCalleeAttr())
        global = accessors.lookup(callee.getValue());
    }
    if (global && SymbolTable::getNearestSymbolTable(base.getDefiningOp()) !=
                      symbols.getOp())
      return {};
    return global;
  }

  const SymbolTable &symbols;
  llvm::DenseMap<StringRef, LLVM::GlobalOp> accessors;
};

std::optional<uint64_t> globalSize(LLVM::GlobalOp global) {
  auto linkage = global.getLinkage();
  if ((linkage != LLVM::Linkage::Internal && linkage != LLVM::Linkage::Private &&
       linkage != LLVM::Linkage::External) ||
      (!global.getValueOrNull() && !global.getInitializerBlock()))
    return std::nullopt;
  Type type = global.getGlobalType();
  uint64_t count = 1;
  while (auto array = dyn_cast<LLVM::LLVMArrayType>(type)) {
    count = llvm::SaturatingMultiply(count, array.getNumElements());
    type = array.getElementType();
  }
  if (auto ptr = dyn_cast<LLVM::LLVMPointerType>(type)) {
    if (ptr.getAddressSpace() != 0)
      return std::nullopt;
  } else if (!type.isIntOrFloat() ||
             !llvm::is_contained({8u, 16u, 32u, 64u}, type.getIntOrFloatBitWidth())) {
    return std::nullopt;
  }
  return llvm::SaturatingMultiply(count, scalarSize(type));
}

/// Field address, checking the index against the field's arity.
FailureOr<Value> fieldAddress(OpBuilder &b, ring0::LayoutTable &t,
                              const GlobalBackings &globals, Operation *op,
                              Value base, SymbolRefAttr ref, Value index,
                              const FieldInfo **out) {
  FailureOr<const FieldInfo *> f = lookupField(t, op, ref);
  if (failed(f))
    return failure();
  if (auto global = globals.lookup(base)) {
    if (auto bytes = globalSize(global)) {
      StringRef name = ref.getRootReference().getValue();
      uint64_t required = t.getStruct(name)->size;
      if (*bytes < required)
        return op->emitOpError("global @")
               << global.getSymName() << " has " << *bytes << " bytes, but @"
               << name << " requires " << required;
    }
  }
  *out = *f;
  Location loc = op->getLoc();
  Type i8 = b.getI8Type();
  if (index && (*f)->count == 0)
    return op->emitOpError("index on non-array field ") << ref;
  Value p = base;
  if ((*f)->offset != 0)
    p = LLVM::GEPOp::create(b, loc, base.getType(), i8, base,
                            ArrayRef<LLVM::GEPArg>{
                                static_cast<int32_t>((*f)->offset)},
                            LLVM::GEPNoWrapFlags::inbounds);
  if (index) {
    Type elem = (*f)->type ? (*f)->type
                           : LLVM::LLVMArrayType::get(i8, (*f)->elemSize);
    p = LLVM::GEPOp::create(b, loc, base.getType(), elem, p,
                            ArrayRef<LLVM::GEPArg>{index});
  }
  return p;
}

/// The per-CPU block is at most 512 bytes; blocks are 512-byte aligned in
/// the `@percpu_blocks` array of `@MAX_CPUS` entries (guest/core/percpu).
constexpr uint64_t kPercpuMax = 512;
constexpr StringLiteral kPercpuBlocks = "percpu_blocks";

/// Resolves a `@percpu::@f` field and checks the block bound.
FailureOr<const FieldInfo *> percpuField(ring0::LayoutTable &t, Operation *op,
                                         SymbolRefAttr ref) {
  FailureOr<const FieldInfo *> f = lookupField(t, op, ref);
  if (failed(f))
    return failure();
  StructInfo *s = t.getStruct("percpu");
  if (s->size > kPercpuMax)
    return op->emitOpError("per-CPU block is ")
           << s->size << " bytes, more than " << kPercpuMax;
  return f;
}

/// Checks a load/store type against the field.
LogicalResult checkAccess(Operation *op, SymbolRefAttr ref, const FieldInfo &f,
                          Value index, Type accessed) {
  if (f.count != 0 && !index)
    return op->emitOpError("array field ") << ref << " needs an index";
  if (!f.type)
    return op->emitOpError("cannot load or store struct-typed field ") << ref
           << "; use layout.addr";
  if (f.type != accessed)
    return op->emitOpError("type ")
           << accessed << " does not match field " << ref << " of type "
           << f.type;
  return success();
}

LogicalResult lowerReferences(Operation *top, ring0::LayoutTable &t,
                              const GlobalBackings &globals);

void LowerLayoutPass::runOnOperation() {
  ModuleOp module = getOperation();
  SymbolTable symbols(module);
  ring0::LayoutTable &t = defsLoaded->table;
  GlobalBackings globals(symbols);
  bool bad = false;
  for (Operation &op : *module.getBody()) {
    if (auto fn = dyn_cast<func::FuncOp>(op)) {
      if (fn.isPrivate())
        globals.addAccessor(fn.getSymName(), fn.getBody());
    } else if (auto fn = dyn_cast<LLVM::LLVMFuncOp>(op)) {
      if (fn.getLinkage() == LLVM::Linkage::Private ||
          fn.getLinkage() == LLVM::Linkage::Internal)
        globals.addAccessor(fn.getSymName(), fn.getBody());
    } else if (isa<layout::StructOp, layout::ConstOp>(op)) {
      op.emitOpError("layout definitions belong in the defs directory (")
          << (defs.empty() ? std::string("unset") : std::string(defs)) << ")";
      bad = true;
    }
  }
  if (bad)
    return signalPassFailure();

  // The per-CPU block array a remote per-CPU reference indexes is the
  // pass's only module-level change: it is declared up front, then the
  // functions (and globals) lower concurrently, each task rewriting only
  // its own body against the read-only table.
  bool remote = false;
  module.walk([&](work::PercpuRefOfOp) {
    remote = true;
    return WalkResult::interrupt();
  });
  std::optional<int64_t> ncpu = t.getConst("MAX_CPUS");
  StructInfo *percpu = t.getStruct("percpu");
  if (remote && ncpu && percpu && !symbols.lookup(kPercpuBlocks)) {
    OpBuilder mb(module.getContext());
    auto g = LLVM::GlobalOp::create(
        mb, module.getLoc(),
        LLVM::LLVMArrayType::get(mb.getI8Type(), *ncpu * percpu->size),
        /*isConstant=*/false, LLVM::Linkage::External, kPercpuBlocks,
        Attribute(), /*alignment=*/kPercpuMax);
    symbols.insert(g, module.getBody()->begin());
  }

  if (failed(ring0::forEachTopLevelOp(module, [&](Operation *top) -> LogicalResult {
        return lowerReferences(top, t, globals);
      })))
    signalPassFailure();
}

/// Lowers every layout reference inside `top`.
LogicalResult lowerReferences(Operation *top, ring0::LayoutTable &t,
                              const GlobalBackings &globals) {
  bool bad = false;
  SmallVector<Operation *> ops;
  top->walk([&](Operation *op) {
    if (isa<layout::AddrOp, layout::LoadOp, layout::StoreOp, layout::SizeOp,
            layout::OffsetOp, layout::ConstantOp, layout::ViewOp,
            work::PercpuRefOp, work::PercpuRefOfOp, work::PercpuAddOp>(op))
      ops.push_back(op);
  });
  for (Operation *op : ops) {
    OpBuilder b(op);
    Location loc = op->getLoc();
    Type i64 = b.getI64Type();
    auto constant = [&](int64_t v) {
      return LLVM::ConstantOp::create(b, loc, i64, b.getI64IntegerAttr(v))
          .getResult();
    };
    LogicalResult r =
        llvm::TypeSwitch<Operation *, LogicalResult>(op)
            .Case([&](layout::AddrOp o) -> LogicalResult {
              const FieldInfo *f;
              FailureOr<Value> p = fieldAddress(
                  b, t, globals, o, o.getBase(), o.getField(), o.getIndex(), &f);
              if (failed(p))
                return failure();
              o.replaceAllUsesWith(*p);
              return success();
            })
            .Case([&](layout::LoadOp o) -> LogicalResult {
              const FieldInfo *f;
              FailureOr<Value> p = fieldAddress(
                  b, t, globals, o, o.getBase(), o.getField(), o.getIndex(), &f);
              if (failed(p) || failed(checkAccess(o, o.getField(), *f,
                                                  o.getIndex(), o.getType())))
                return failure();
              if (o.getOrdering() && f->access < f->elemSize)
                return o.emitOpError("atomic access to field ")
                       << o.getField() << " aligned to only " << f->access;
              auto ld = LLVM::LoadOp::create(
                  b, loc, o.getType(), *p, f->access, /*isVolatile=*/false,
                  /*isNonTemporal=*/false, /*isInvariant=*/false,
                  /*isInvariantGroup=*/false,
                  o.getOrdering().value_or(LLVM::AtomicOrdering::not_atomic));
              o.replaceAllUsesWith(ld.getResult());
              return success();
            })
            .Case([&](layout::StoreOp o) -> LogicalResult {
              const FieldInfo *f;
              FailureOr<Value> p = fieldAddress(
                  b, t, globals, o, o.getBase(), o.getField(), o.getIndex(), &f);
              if (failed(p) ||
                  failed(checkAccess(o, o.getField(), *f, o.getIndex(),
                                     o.getValue().getType())))
                return failure();
              if (o.getOrdering() && f->access < f->elemSize)
                return o.emitOpError("atomic access to field ")
                       << o.getField() << " aligned to only " << f->access;
              LLVM::StoreOp::create(
                  b, loc, o.getValue(), *p, f->access, /*isVolatile=*/false,
                  /*isNonTemporal=*/false, /*isInvariantGroup=*/false,
                  o.getOrdering().value_or(LLVM::AtomicOrdering::not_atomic));
              return success();
            })
            .Case([&](layout::SizeOp o) -> LogicalResult {
              StructInfo *s = t.getStruct(o.getRecord());
              if (!s)
                return o.emitOpError("unknown struct '") << o.getRecord()
                                                         << "'";
              o.replaceAllUsesWith(constant(s->size));
              return success();
            })
            .Case([&](layout::OffsetOp o) -> LogicalResult {
              FailureOr<const FieldInfo *> f = lookupField(t, o, o.getField());
              if (failed(f))
                return failure();
              o.replaceAllUsesWith(constant((*f)->offset));
              return success();
            })
            .Case([&](layout::ViewOp o) -> LogicalResult {
              MLIRContext *ctx = o.getContext();
              Type ptr = LLVM::LLVMPointerType::get(ctx);
              auto arr = LLVM::LLVMArrayType::get(i64, o.getType().getRank());
              auto descTy = LLVM::LLVMStructType::getLiteral(
                  ctx, {ptr, ptr, i64, arr, arr});
              Value d = LLVM::PoisonOp::create(b, loc, descTy);
              d = LLVM::InsertValueOp::create(b, loc, d, o.getBase(), ArrayRef<int64_t>{0});
              d = LLVM::InsertValueOp::create(b, loc, d, o.getBase(), ArrayRef<int64_t>{1});
              d = LLVM::InsertValueOp::create(b, loc, d, constant(0), ArrayRef<int64_t>{2});
              for (auto [i, v] : llvm::enumerate(o.getSizes()))
                d = LLVM::InsertValueOp::create(
                    b, loc, d, v, ArrayRef<int64_t>{3, (int64_t)i});
              for (auto [i, v] : llvm::enumerate(o.getStrides()))
                d = LLVM::InsertValueOp::create(
                    b, loc, d, v, ArrayRef<int64_t>{4, (int64_t)i});
              o.replaceAllUsesWith(
                  UnrealizedConversionCastOp::create(b, loc, o.getType(), d)
                      .getResult(0));
              return success();
            })
            .Case([&](work::PercpuRefOp o) -> LogicalResult {
              FailureOr<const FieldInfo *> f = percpuField(t, o, o.getField());
              if (failed(f))
                return failure();
              MLIRContext *ctx = o.getContext();
              Type ptr = LLVM::LLVMPointerType::get(ctx);
              auto gs = LLVM::LLVMPointerType::get(ctx, 256);
              Value zero = LLVM::ZeroOp::create(b, loc, gs);
              Value base = LLVM::LoadOp::create(b, loc, ptr, zero, 8);
              Value addr = LLVM::GEPOp::create(
                  b, loc, ptr, b.getI8Type(), base,
                  ArrayRef<LLVM::GEPArg>{static_cast<int32_t>((*f)->offset)},
                  LLVM::GEPNoWrapFlags::inbounds);
              o.getAddr().replaceAllUsesWith(addr);
              return success();
            })
            .Case([&](work::PercpuRefOfOp o) -> LogicalResult {
              FailureOr<const FieldInfo *> f = percpuField(t, o, o.getField());
              if (failed(f))
                return failure();
              if (!t.getConst("MAX_CPUS"))
                return o.emitOpError("needs layout.const @MAX_CPUS");
              MLIRContext *ctx = o.getContext();
              Type ptr = LLVM::LLVMPointerType::get(ctx);
              uint64_t size = t.getStruct("percpu")->size;
              Value blocks =
                  LLVM::AddressOfOp::create(b, loc, ptr, kPercpuBlocks);
              Value idx = LLVM::AddOp::create(
                  b, loc,
                  LLVM::MulOp::create(b, loc, o.getCpu(), constant(size)),
                  constant((*f)->offset));
              Value addr = LLVM::GEPOp::create(
                  b, loc, ptr, b.getI8Type(), blocks,
                  ArrayRef<LLVM::GEPArg>{idx}, LLVM::GEPNoWrapFlags::inbounds);
              o.getAddr().replaceAllUsesWith(addr);
              return success();
            })
            .Case([&](work::PercpuAddOp o) -> LogicalResult {
              FailureOr<const FieldInfo *> f = percpuField(t, o, o.getField());
              if (failed(f) ||
                  failed(checkAccess(o, o.getField(), **f, Value(),
                                     o.getValue().getType())))
                return failure();
              // One RMW instruction on gs:offset, without a lock prefix: an
              // interrupt or a migration cannot split it, and only the
              // owning CPU writes its per-CPU block (other CPUs only read
              // it), so no other writer needs the bus lock (Linux's
              // this_cpu_add).  The field must be naturally aligned, as
              // for an atomic layout.load/store.  The assembly reads and
              // writes memory (clobber), so no access moves across it.
              if ((*f)->access < (*f)->elemSize)
                return o.emitOpError("atomic access to field ")
                       << o.getField() << " aligned to only " << (*f)->access;
              unsigned bits = o.getValue().getType().getIntOrFloatBitWidth();
              char suffix = "bwlq"[llvm::Log2_32(bits / 8)];
              std::string text = (llvm::Twine("add") + Twine(suffix) +
                                  " $0, %gs:" + Twine((*f)->offset))
                                     .str();
              LLVM::InlineAsmOp::create(
                  b, loc, TypeRange(), ValueRange{o.getValue()}, text,
                  "ir,~{memory},~{flags}", /*has_side_effects=*/true,
                  /*is_align_stack=*/false, LLVM::TailCallKind::None,
                  LLVM::AsmDialectAttr(), ArrayAttr());
              return success();
            })
            .Case([&](layout::ConstantOp o) -> LogicalResult {
              std::optional<int64_t> v = t.getConst(o.getName());
              if (!v)
                return o.emitOpError("unknown constant '") << o.getName()
                                                           << "'";
              o.replaceAllUsesWith(constant(*v));
              return success();
            });
    if (failed(r)) {
      bad = true;
      continue;
    }
    op->erase();
  }
  return failure(bad);
}

} // namespace
