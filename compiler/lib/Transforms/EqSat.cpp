// ring0-eqsat: equality saturation over the integer, address and memory
// operations of every basic block, with effect-aware extraction.
//
// Algorithm.  Per block, the pure integer/address operations (arith integer
// ops and constants, llvm.getelementptr, llvm.mlir.addressof) become e-nodes
// of an e-graph (Tate et al., "Equality Saturation: A New Approach to
// Optimization", POPL 2009) kept in egg's form: union-find over e-classes, a
// hash-cons of canonical e-nodes and deferred congruence-closure rebuilding
// (Willsey et al., "egg: Fast and Extensible Equality Saturation", POPL
// 2021), with egg's e-class analysis carrying a constant per class (constant
// folding).  Rewrites (identities, commutativity, constant reassociation,
// strength reduction, GEP offset folding, store-to-load forwarding) are
// searched and applied in rounds until saturation or the node/round budget.
//
// Effects.  Side effects are threaded through per-resource state tokens, the
// state edges of PEGs/RVSDG as used by eggcc: every MLIR memory-effect
// resource (the default memory resource, native.cpuid_state, ...) has its own
// current state e-class; an operation that writes a resource gives it a new
// state (a Store node for a plain llvm.store, an opaque Effect leaf
// otherwise; an operation with unknown effects renews every state), and an
// operation that only reads is a Reader/Load node whose children include the
// states of the resources it reads.  Two reads of the same resource state
// with equal operands are therefore one e-class (redundant-load elimination
// and, e.g., CPUID CSE across plain stores), a load through a Store of the
// same address is the stored value, and a load past a Store to a provably
// disjoint address (same base, non-overlapping constant byte ranges; distinct
// globals or allocas) reads the previous state, as does a load past a Store
// that the registered alias analyses (mlir::AliasAnalysis: upstream
// LocalAliasAnalysis, then ring0::AliasAnalysis, compiler/lib/Analysis/
// AliasAnalysis.cpp) prove does not modify the loaded location: an alloca
// against a store through a parameter, a constant global against any store.
//
// Extraction.  Effectful operations are never extracted: they stay where
// they are, in their original order, so the state walk of every resource is
// the original one and effect-safe extraction reduces to a dominance check
// (the width-1 case of Flatt et al.'s Statewalk DP, "Efficient Extraction
// for Effectful E-Graphs", eggcc, arXiv:2609.31887, 2026, which shows the
// general problem NP-complete).  Each e-class gets the greedy bottom-up
// tree-cost choice (egg's Extractor; latency-weighted costs, loads 4,
// multiplies 3, divisions 20).  Every operand of a kept operation whose
// e-class has a cheaper term than the original one is rematerialised before
// that operation: loads and readers only by reusing an original operation
// that precedes it, divisions only when the original executed earlier or
// the divisor is a safe constant (no speculation of traps), and reused or
// cloned arithmetic drops poison-generating flags (nsw/nuw/exact/inbounds/
// nneg), so the rewrite is a refinement.  Dead pure operations and dead
// non-volatile loads are then erased.
//
// Cost: rebuilding is near-linear in the merges (amortised inverse
// Ackermann per find); each round is O(N * R) matches for N e-nodes and R
// rules, bounded by kMaxRounds rounds and kMaxNodes nodes per block;
// extraction is a fixpoint of at most N relaxations per pass, O(N^2) worst
// case, linear in practice.
#include "ring0/AliasAnalysis.h"
#include "ring0/Parallel.h"
#include "ring0/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/TypeSwitch.h"

#include <functional>
#include <optional>
#include <unordered_map>
#include <vector>

namespace ring0 {
#define GEN_PASS_DEF_EQSAT
#include "ring0/Passes.h.inc"
} // namespace ring0

using namespace mlir;

namespace {

constexpr unsigned kMaxRounds = 8;
constexpr size_t kMaxNodes = 20000;
constexpr int64_t kInf = INT64_MAX / 4;

enum class Opc : uint8_t {
  Leaf, Const, Add, Sub, Mul, And, Or, Xor, Shl, ShrU, ShrS,
  DivU, DivS, RemU, RemS, Cmp, Select, ExtU, ExtS, Trunc, IdxCast, IdxCastU,
  Gep, AddrOf,
  Load, Reader, Proj, // readers of a state
  Store, Effect,      // states
};

bool isCommutative(Opc o) {
  return o == Opc::Add || o == Opc::Mul || o == Opc::And || o == Opc::Or ||
         o == Opc::Xor;
}
bool isDivRem(Opc o) {
  return o == Opc::DivU || o == Opc::DivS || o == Opc::RemU || o == Opc::RemS;
}

using ClassId = unsigned;
using NodeId = unsigned;

struct Node {
  Opc opc;
  Type type;         // result type; null for states and reader tuples
  Attribute payload; // Const: IntegerAttr; Cmp: predicate; Gep: indices;
                     // AddrOf: global; Proj: index; Reader: op identity
  SmallVector<ClassId, 3> kids;
  Operation *origin = nullptr; // earliest operation computing the node
  Value leaf = {};             // Leaf
  const void *tag[2] = {nullptr, nullptr}; // Effect: (operation, resource)
};

using Key = std::vector<uintptr_t>;
struct KeyHash {
  size_t operator()(const Key &k) const {
    return llvm::hash_combine_range(k.begin(), k.end());
  }
};

struct EClass {
  SmallVector<NodeId, 2> nodes;
  SmallVector<NodeId, 4> parents;
  std::optional<APInt> cst;
  Type type;
};

unsigned widthOf(Type t) {
  if (auto it = dyn_cast<IntegerType>(t))
    return it.getWidth();
  if (isa<IndexType>(t))
    return IndexType::kInternalStorageBitWidth;
  return 0;
}

std::optional<int64_t> byteSize(Type t) {
  if (auto it = dyn_cast<IntegerType>(t))
    return (it.getWidth() + 7) / 8;
  if (isa<IndexType, LLVM::LLVMPointerType>(t))
    return 8;
  if (t.isF32())
    return 4;
  if (t.isF64())
    return 8;
  return std::nullopt;
}

class EGraph {
public:
  std::vector<Node> nodes;
  std::vector<ClassId> nodeClass;
  std::vector<ClassId> uf;
  std::vector<EClass> classes;
  bool conflict = false;
  unsigned merges = 0;

  ClassId find(ClassId c) {
    while (uf[c] != c) {
      uf[c] = uf[uf[c]];
      c = uf[c];
    }
    return c;
  }
  ClassId classOfNode(NodeId n) { return find(nodeClass[n]); }
  const std::optional<APInt> &cst(ClassId c) { return classes[find(c)].cst; }
  Type typeOf(ClassId c) { return classes[find(c)].type; }

  ClassId add(Node n) {
    for (ClassId &k : n.kids)
      k = find(k);
    Key key = keyOf(n);
    if (auto it = memo.find(key); it != memo.end()) {
      Node &old = nodes[it->second];
      if (!old.origin && n.origin)
        old.origin = n.origin;
      return classOfNode(it->second);
    }
    NodeId id = nodes.size();
    ClassId c = classes.size();
    std::optional<APInt> folded = fold(n);
    for (ClassId k : n.kids)
      classes[k].parents.push_back(id);
    Type t = n.type;
    bool isConst = n.opc == Opc::Const;
    nodes.push_back(std::move(n));
    nodeClass.push_back(c);
    uf.push_back(c);
    classes.emplace_back();
    classes[c].nodes.push_back(id);
    classes[c].type = t;
    memo.emplace(std::move(key), id);
    if (isConst)
      classes[c].cst = cast<IntegerAttr>(nodes[id].payload).getValue();
    else if (folded)
      merge(c, addConst(t, *folded));
    return find(c);
  }

  ClassId addConst(Type t, const APInt &v) {
    Node n{Opc::Const, t, IntegerAttr::get(t, v), {}};
    return add(std::move(n));
  }

  bool merge(ClassId a, ClassId b) {
    a = find(a);
    b = find(b);
    if (a == b)
      return false;
    if (classes[a].nodes.size() + classes[a].parents.size() <
        classes[b].nodes.size() + classes[b].parents.size())
      std::swap(a, b);
    uf[b] = a;
    ++merges;
    EClass &A = classes[a], &B = classes[b];
    A.nodes.append(B.nodes.begin(), B.nodes.end());
    A.parents.append(B.parents.begin(), B.parents.end());
    if (B.cst) {
      if (A.cst && *A.cst != *B.cst)
        conflict = true;
      else
        A.cst = B.cst;
    }
    B.nodes.clear();
    B.parents.clear();
    dirty.push_back(a);
    return true;
  }

  /// Restores the hash-cons and congruence invariants (egg's rebuild).
  void rebuild() {
    while (!dirty.empty()) {
      std::vector<ClassId> todo;
      todo.swap(dirty);
      llvm::DenseSet<ClassId> seen;
      for (ClassId c : todo) {
        c = find(c);
        if (seen.insert(c).second)
          repair(c);
      }
    }
  }

private:
  std::unordered_map<Key, NodeId, KeyHash> memo;
  std::vector<ClassId> dirty;

  Key keyOf(const Node &n) {
    Key k{static_cast<uintptr_t>(n.opc),
          reinterpret_cast<uintptr_t>(n.type.getAsOpaquePointer()),
          reinterpret_cast<uintptr_t>(n.payload.getAsOpaquePointer()),
          reinterpret_cast<uintptr_t>(n.leaf.getAsOpaquePointer()),
          reinterpret_cast<uintptr_t>(n.tag[0]),
          reinterpret_cast<uintptr_t>(n.tag[1])};
    for (ClassId c : n.kids)
      k.push_back(c);
    return k;
  }

  void repair(ClassId c) {
    SmallVector<NodeId, 8> parents(classes[c].parents.begin(),
                                   classes[c].parents.end());
    for (NodeId p : parents) {
      Node &n = nodes[p];
      for (ClassId &k : n.kids)
        k = find(k);
      auto [it, inserted] = memo.emplace(keyOf(n), p);
      if (!inserted && it->second != p)
        merge(nodeClass[p], nodeClass[it->second]);
      // The analysis of a parent may now fold.
      ClassId pc = classOfNode(p);
      if (!classes[pc].cst)
        if (std::optional<APInt> v = fold(nodes[p]))
          merge(pc, addConst(nodes[p].type, *v));
    }
    // Merges above may have appended parents; drop repeated entries only.
    auto &list = classes[find(c)].parents;
    llvm::DenseSet<NodeId> seen;
    llvm::erase_if(list, [&](NodeId p) { return !seen.insert(p).second; });
  }

  /// e-class analysis: the constant value of a node whose children are
  /// constants.
  std::optional<APInt> fold(const Node &n) {
    unsigned w = n.type ? widthOf(n.type) : 0;
    if (!w || n.kids.empty())
      return std::nullopt;
    SmallVector<APInt, 3> v;
    for (ClassId k : n.kids) {
      const std::optional<APInt> &c = classes[find(k)].cst;
      if (!c)
        return std::nullopt;
      v.push_back(*c);
    }
    switch (n.opc) {
    case Opc::Add: return v[0] + v[1];
    case Opc::Sub: return v[0] - v[1];
    case Opc::Mul: return v[0] * v[1];
    case Opc::And: return v[0] & v[1];
    case Opc::Or: return v[0] | v[1];
    case Opc::Xor: return v[0] ^ v[1];
    case Opc::Shl:
      if (v[1].uge(w)) return std::nullopt;
      return v[0].shl(v[1]);
    case Opc::ShrU:
      if (v[1].uge(w)) return std::nullopt;
      return v[0].lshr(v[1]);
    case Opc::ShrS:
      if (v[1].uge(w)) return std::nullopt;
      return v[0].ashr(v[1]);
    case Opc::DivU:
      if (v[1].isZero()) return std::nullopt;
      return v[0].udiv(v[1]);
    case Opc::RemU:
      if (v[1].isZero()) return std::nullopt;
      return v[0].urem(v[1]);
    case Opc::DivS:
      if (v[1].isZero() || (v[0].isMinSignedValue() && v[1].isAllOnes()))
        return std::nullopt;
      return v[0].sdiv(v[1]);
    case Opc::RemS:
      if (v[1].isZero() || (v[0].isMinSignedValue() && v[1].isAllOnes()))
        return std::nullopt;
      return v[0].srem(v[1]);
    case Opc::Cmp:
      return APInt(1, arith::applyCmpPredicate(
                          static_cast<arith::CmpIPredicate>(
                              cast<IntegerAttr>(n.payload).getInt()),
                          v[0], v[1]));
    case Opc::Select:
      return v[0].isOne() ? v[1] : v[2];
    case Opc::ExtU: return v[0].zext(w);
    case Opc::ExtS: return v[0].sext(w);
    case Opc::Trunc: return v[0].trunc(w);
    case Opc::IdxCast: return v[0].sextOrTrunc(w);
    case Opc::IdxCastU: return v[0].zextOrTrunc(w);
    default:
      return std::nullopt;
    }
  }
};

/// Latency-weighted cost of one node, children excluded; kInf when the node
/// can never be materialised.
int64_t nodeCost(const Node &n) {
  switch (n.opc) {
  case Opc::Leaf:
  case Opc::Const:
  case Opc::Proj:
    return 0;
  case Opc::Mul:
    return 3;
  case Opc::DivU:
  case Opc::DivS:
  case Opc::RemU:
  case Opc::RemS:
    return 20;
  case Opc::Load:
    return n.origin ? 4 : kInf;
  case Opc::Reader:
    return n.origin ? 50 : kInf;
  case Opc::Store:
  case Opc::Effect:
    return kInf;
  default:
    return 1;
  }
}

/// Loads, readers and projections are reused, never rebuilt: their cost
/// does not include their children (address and state).
bool isAtomic(Opc o) {
  return o == Opc::Leaf || o == Opc::Load || o == Opc::Reader ||
         o == Opc::Proj || o == Opc::Store || o == Opc::Effect;
}

bool poisonFlags(Operation *op) {
  if (auto f = op->getAttrOfType<arith::IntegerOverflowFlagsAttr>(
          "overflowFlags"))
    if (f.getValue() != arith::IntegerOverflowFlags::none)
      return true;
  if (op->hasAttr("isExact") || op->hasAttr("nonNeg"))
    return true;
  if (auto gep = dyn_cast<LLVM::GEPOp>(op))
    return gep.getNoWrapFlags() != LLVM::GEPNoWrapFlags::none;
  return false;
}

void stripPoisonFlags(Operation *op) {
  if (op->getAttrOfType<arith::IntegerOverflowFlagsAttr>("overflowFlags"))
    op->setAttr("overflowFlags",
                arith::IntegerOverflowFlagsAttr::get(
                    op->getContext(), arith::IntegerOverflowFlags::none));
  op->removeAttr("isExact");
  op->removeAttr("nonNeg");
  if (auto gep = dyn_cast<LLVM::GEPOp>(op))
    gep.setNoWrapFlags(LLVM::GEPNoWrapFlags::none);
}

bool scalarInt(Type t) { return isa<IntegerType, IndexType>(t); }

/// The e-node opcode of a pure operation the e-graph models.
std::optional<Opc> pureOpc(Operation *op) {
  if (op->getNumResults() != 1 || op->getNumRegions())
    return std::nullopt;
  Type rt = op->getResult(0).getType();
  if (auto gep = dyn_cast<LLVM::GEPOp>(op))
    return isa<LLVM::LLVMPointerType>(rt) &&
                   isa<LLVM::LLVMPointerType>(gep.getBase().getType())
               ? std::optional(Opc::Gep)
               : std::nullopt;
  if (isa<LLVM::AddressOfOp>(op))
    return Opc::AddrOf;
  if (!scalarInt(rt) || !llvm::all_of(op->getOperandTypes(), scalarInt))
    return std::nullopt;
  Attribute value;
  if (op->hasTrait<OpTrait::ConstantLike>() && matchPattern(op, m_Constant(&value)))
    return isa<IntegerAttr>(value) ? std::optional(Opc::Const) : std::nullopt;
  return llvm::TypeSwitch<Operation *, std::optional<Opc>>(op)
      .Case([](arith::AddIOp) { return Opc::Add; })
      .Case([](arith::SubIOp) { return Opc::Sub; })
      .Case([](arith::MulIOp) { return Opc::Mul; })
      .Case([](arith::AndIOp) { return Opc::And; })
      .Case([](arith::OrIOp) { return Opc::Or; })
      .Case([](arith::XOrIOp) { return Opc::Xor; })
      .Case([](arith::ShLIOp) { return Opc::Shl; })
      .Case([](arith::ShRUIOp) { return Opc::ShrU; })
      .Case([](arith::ShRSIOp) { return Opc::ShrS; })
      .Case([](arith::DivUIOp) { return Opc::DivU; })
      .Case([](arith::DivSIOp) { return Opc::DivS; })
      .Case([](arith::RemUIOp) { return Opc::RemU; })
      .Case([](arith::RemSIOp) { return Opc::RemS; })
      .Case([](arith::CmpIOp) { return Opc::Cmp; })
      .Case([](arith::SelectOp) { return Opc::Select; })
      .Case([](arith::ExtUIOp) { return Opc::ExtU; })
      .Case([](arith::ExtSIOp) { return Opc::ExtS; })
      .Case([](arith::TruncIOp) { return Opc::Trunc; })
      .Case([](arith::IndexCastOp) { return Opc::IdxCast; })
      .Case([](arith::IndexCastUIOp) { return Opc::IdxCastU; })
      .Default([](Operation *) { return std::nullopt; });
}

/// Constant byte offset of an i8 GEP node with one constant index.
std::optional<int64_t> gepOffset(const Node &n) {
  if (n.opc != Opc::Gep || n.kids.size() != 1)
    return std::nullopt;
  auto parts = cast<ArrayAttr>(n.payload);
  if (!cast<TypeAttr>(parts[0]).getValue().isInteger(8))
    return std::nullopt;
  ArrayRef<int32_t> idx = cast<DenseI32ArrayAttr>(parts[1]).asArrayRef();
  if (idx.size() != 1 || idx[0] == LLVM::GEPOp::kDynamicIndex)
    return std::nullopt;
  return idx[0];
}

class BlockSaturator {
public:
  BlockSaturator(Block &block, mlir::AliasAnalysis &aa) : block(block), aa(aa) {}

  /// Returns the number of operands rewritten.
  unsigned run() {
    build();
    saturate();
    if (g.conflict)
      return 0;
    extract();
    unsigned n = rewrite();
    eraseDead();
    return n;
  }

private:
  Block &block;
  mlir::AliasAnalysis &aa;
  EGraph g;
  llvm::DenseMap<Value, ClassId> valueClass;
  llvm::DenseMap<TypeID, ClassId> state;
  ClassId everyState = 0;
  llvm::DenseSet<Operation *> pure;    // modelled pure ops (internal)
  llvm::DenseSet<Operation *> readers; // modelled read-only ops (kept)
  std::vector<int64_t> best;
  std::vector<NodeId> choice;
  llvm::DenseMap<Value, int64_t> origCost;
  llvm::DenseMap<ClassId, Value> built;
  std::vector<Operation *> created;

  ClassId classOf(Value v) {
    if (auto it = valueClass.find(v); it != valueClass.end())
      return g.find(it->second);
    Node n{Opc::Leaf, v.getType(), {}, {}};
    n.leaf = v;
    ClassId c = g.add(std::move(n));
    valueClass[v] = c;
    return c;
  }

  /// State tokens are per root of the resource hierarchy: an effect on a
  /// resource may touch any resource below the same root (MLIR resources
  /// nest under DefaultResource unless they declare their own root).
  static SideEffects::Resource *root(SideEffects::Resource *r) {
    while (SideEffects::Resource *p = r->getParent())
      r = p;
    return r;
  }
  static bool isMemory(SideEffects::Resource *r) {
    return root(r) == SideEffects::DefaultResource::get();
  }

  ClassId stateOf(SideEffects::Resource *r) {
    r = root(r);
    auto it = state.find(r->getResourceID());
    return it == state.end() ? everyState : g.find(it->second);
  }

  /// A fresh opaque state: the effect of `op` (null: block entry) on
  /// `resource` (null: every resource).
  ClassId effect(Operation *op, const void *resource) {
    Node n{Opc::Effect, Type(), {}, {}};
    n.origin = op;
    n.tag[0] = op ? static_cast<const void *>(op) : &block;
    n.tag[1] = resource;
    return g.add(std::move(n));
  }

  void build() {
    everyState = effect(nullptr, &block);
    for (Operation &op : block) {
      if (std::optional<Opc> opc = pureOpc(&op)) {
        Node n{*opc, op.getResult(0).getType(), {}, {}};
        n.origin = &op;
        if (*opc == Opc::Const) {
          Attribute value;
          matchPattern(&op, m_Constant(&value));
          n.payload = value;
        } else if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
          n.payload = IntegerAttr::get(IntegerType::get(op.getContext(), 64),
                                       static_cast<int64_t>(cmp.getPredicate()));
        } else if (auto gep = dyn_cast<LLVM::GEPOp>(op)) {
          n.payload = ArrayAttr::get(
              op.getContext(), {TypeAttr::get(gep.getElemType()),
                                gep.getRawConstantIndicesAttr()});
        } else if (auto addr = dyn_cast<LLVM::AddressOfOp>(op)) {
          n.payload = addr.getGlobalNameAttr();
        }
        if (*opc != Opc::Const)
          for (Value v : op.getOperands())
            n.kids.push_back(classOf(v));
        valueClass[op.getResult(0)] = g.add(std::move(n));
        pure.insert(&op);
        continue;
      }
      std::optional<SmallVector<MemoryEffects::EffectInstance>> effects =
          getEffectsRecursively(&op);
      if (!effects) {
        state.clear();
        everyState = effect(&op, nullptr);
        continue;
      }
      SmallVector<SideEffects::Resource *> reads, writes;
      for (const MemoryEffects::EffectInstance &e : *effects) {
        auto &list = isa<MemoryEffects::Read>(e.getEffect()) ? reads : writes;
        SideEffects::Resource *r = root(e.getResource());
        if (!llvm::is_contained(list, r))
          list.push_back(r);
      }
      if (writes.empty() && !reads.empty() && !op.getNumRegions() &&
          op.getNumResults()) {
        addReader(op, reads);
        continue;
      }
      for (SideEffects::Resource *r : writes) {
        auto store = dyn_cast<LLVM::StoreOp>(op);
        if (store && !store.getVolatile_() &&
            store.getOrdering() == LLVM::AtomicOrdering::not_atomic &&
            isMemory(r)) {
          Node n{Opc::Store, Type(), {}, {}};
          n.origin = &op;
          n.kids = {classOf(store.getValue()), classOf(store.getAddr()),
                    stateOf(r)};
          state[r->getResourceID()] = g.add(std::move(n));
        } else {
          state[r->getResourceID()] = effect(&op, r);
        }
      }
    }
  }

  void addReader(Operation &op, ArrayRef<SideEffects::Resource *> reads) {
    auto load = dyn_cast<LLVM::LoadOp>(op);
    if (load) {
      if (load.getVolatile_() ||
          load.getOrdering() != LLVM::AtomicOrdering::not_atomic ||
          reads.size() != 1 || !isMemory(reads[0]) ||
          !byteSize(load.getType()))
        return;
      Node n{Opc::Load, load.getType(), {}, {}};
      n.origin = &op;
      n.kids = {classOf(load.getAddr()), stateOf(reads[0])};
      valueClass[load.getResult()] = g.add(std::move(n));
      readers.insert(&op);
      return;
    }
    // A generic read-only op: identity is its name, properties and
    // attributes; results are projections of the tuple.
    MLIRContext *ctx = op.getContext();
    Attribute props = op.getPropertiesAsAttribute();
    Node n{Opc::Reader, Type(),
           ArrayAttr::get(ctx, {StringAttr::get(ctx, op.getName().getStringRef()),
                                props ? props : UnitAttr::get(ctx),
                                op.getDiscardableAttrDictionary()}),
           {}};
    n.origin = &op;
    for (Value v : op.getOperands())
      n.kids.push_back(classOf(v));
    for (SideEffects::Resource *r : reads)
      n.kids.push_back(stateOf(r));
    ClassId tuple = g.add(std::move(n));
    for (OpResult r : op.getResults()) {
      Node p{Opc::Proj, r.getType(),
             IntegerAttr::get(IntegerType::get(ctx, 64), r.getResultNumber()),
             {tuple}};
      p.origin = &op;
      valueClass[r] = g.add(std::move(p));
    }
    readers.insert(&op);
  }

  // ---------------------------------------------------------------------
  // Rewrites.

  using Action = std::function<void()>;

  std::optional<int64_t> cstInt(ClassId c) {
    const std::optional<APInt> &v = g.cst(c);
    if (!v || v->getBitWidth() > 64)
      return std::nullopt;
    return v->getSExtValue();
  }

  ClassId mk(Opc opc, Type t, ArrayRef<ClassId> kids, Attribute payload = {}) {
    Node n{opc, t, payload, SmallVector<ClassId, 3>(kids)};
    return g.add(std::move(n));
  }

  /// (base class, constant byte offset) of an address class.
  std::pair<ClassId, int64_t> decompose(ClassId a) {
    a = g.find(a);
    for (NodeId id : g.classes[a].nodes)
      if (std::optional<int64_t> off = gepOffset(g.nodes[id]))
        return {g.find(g.nodes[id].kids[0]), *off};
    return {a, 0};
  }

  /// A distinct object: a global variable (by name; never an alias) or an
  /// alloca.
  const void *object(ClassId c) {
    for (NodeId id : g.classes[g.find(c)].nodes) {
      const Node &n = g.nodes[id];
      if (n.opc == Opc::AddrOf && n.origin &&
          isa_and_nonnull<LLVM::GlobalOp>(SymbolTable::lookupNearestSymbolFrom(
              n.origin, cast<FlatSymbolRefAttr>(n.payload))))
        return n.payload.getAsOpaquePointer();
      if (n.opc == Opc::Leaf)
        if (auto alloca = n.leaf.getDefiningOp<LLVM::AllocaOp>())
          return alloca.getOperation();
    }
    return nullptr;
  }

  /// A value computing class c: a leaf, or the result of the operation a
  /// value node was built from (null when the class has neither).
  Value valueOf(ClassId c) {
    for (NodeId id : g.classes[g.find(c)].nodes) {
      const Node &n = g.nodes[id];
      if (n.opc == Opc::Leaf)
        return n.leaf;
      if (n.origin && n.opc != Opc::Store && n.opc != Opc::Effect &&
          n.opc != Opc::Reader && n.opc != Opc::Proj &&
          n.origin->getNumResults() == 1)
        return n.origin->getResult(0);
    }
    return {};
  }

  /// The alias analyses prove that `store` leaves the location at address
  /// class `a` unchanged.
  bool unmodified(Operation *store, ClassId a) {
    Value v = valueOf(a);
    return store && v && !aa.getModRef(store, v).isMod();
  }

  bool disjoint(ClassId a, int64_t sa, ClassId b, int64_t sb) {
    auto [ba, oa] = decompose(a);
    auto [bb, ob] = decompose(b);
    if (ba == bb)
      return oa + sa <= ob || ob + sb <= oa;
    const void *x = object(ba), *y = object(bb);
    return x && y && x != y;
  }

  void search(NodeId id, std::vector<Action> &acts) {
    const Node n = g.nodes[id];
    ClassId c = g.classOfNode(id);
    auto same = [&](ClassId other) {
      acts.push_back([this, c, other] { g.merge(c, other); });
    };
    auto equal = [&](std::function<ClassId()> make) {
      acts.push_back([this, c, make] { g.merge(c, make()); });
    };
    Type t = n.type;
    unsigned w = t ? widthOf(t) : 0;
    auto k = [&](unsigned i) { return g.find(n.kids[i]); };
    auto ci = [&](unsigned i) { return cstInt(n.kids[i]); };
    auto konst = [this, t](int64_t v) {
      return g.addConst(t, APInt(widthOf(t), v, /*isSigned=*/true,
                                 /*implicitTrunc=*/true));
    };

    if (isCommutative(n.opc) && k(0) != k(1)) {
      Opc o = n.opc;
      ClassId a = k(0), b = k(1);
      equal([=] { return mk(o, t, {b, a}); });
    }
    switch (n.opc) {
    case Opc::Add:
      if (ci(1) == 0)
        same(k(0));
      break;
    case Opc::Or:
      if (k(0) == k(1) || ci(1) == 0)
        same(k(0));
      break;
    case Opc::Xor:
      if (k(0) == k(1))
        equal([=] { return konst(0); });
      else if (ci(1) == 0)
        same(k(0));
      break;
    case Opc::Sub:
      if (k(0) == k(1))
        equal([=] { return konst(0); });
      else if (std::optional<int64_t> v = ci(1)) {
        ClassId a = k(0);
        int64_t neg = -static_cast<uint64_t>(*v);
        equal([=] { return mk(Opc::Add, t, {a, konst(neg)}); });
      }
      break;
    case Opc::Mul:
      if (std::optional<int64_t> v = ci(1)) {
        if (*v == 0)
          equal([=] { return konst(0); });
        else if (*v == 1)
          same(k(0));
        else if (*v > 0 && llvm::isPowerOf2_64(*v)) {
          ClassId a = k(0);
          int64_t sh = llvm::Log2_64(*v);
          equal([=] { return mk(Opc::Shl, t, {a, konst(sh)}); });
        }
      }
      break;
    case Opc::DivU:
      if (std::optional<int64_t> v = ci(1)) {
        if (*v == 1)
          same(k(0));
        else if (*v > 0 && llvm::isPowerOf2_64(*v)) {
          ClassId a = k(0);
          int64_t sh = llvm::Log2_64(*v);
          equal([=] { return mk(Opc::ShrU, t, {a, konst(sh)}); });
        }
      }
      break;
    case Opc::RemU:
      if (std::optional<int64_t> v = ci(1))
        if (*v > 0 && llvm::isPowerOf2_64(*v)) {
          ClassId a = k(0);
          int64_t m = *v - 1;
          equal([=] { return mk(Opc::And, t, {a, konst(m)}); });
        }
      break;
    case Opc::Shl:
    case Opc::ShrU:
    case Opc::ShrS:
      if (std::optional<int64_t> v = ci(1)) {
        if (*v == 0)
          same(k(0));
        else if (n.opc != Opc::ShrS && *v > 0 && *v < w)
          for (NodeId inner : g.classes[k(0)].nodes) {
            const Node &m = g.nodes[inner];
            std::optional<int64_t> u;
            if (m.opc == n.opc && (u = cstInt(m.kids[1])) && *u > 0 &&
                *u + *v < w) {
              Opc o = n.opc;
              ClassId z = g.find(m.kids[0]);
              int64_t total = *u + *v;
              equal([=] { return mk(o, t, {z, konst(total)}); });
            }
          }
      }
      break;
    case Opc::And:
      if (k(0) == k(1))
        same(k(0));
      else if (std::optional<int64_t> v = ci(1)) {
        if (*v == 0)
          equal([=] { return konst(0); });
        else if (*v == -1)
          same(k(0));
      }
      break;
    case Opc::Select:
      if (k(1) == k(2))
        same(k(1));
      else if (std::optional<int64_t> v = ci(0))
        same(*v ? k(1) : k(2));
      break;
    case Opc::Gep:
      if (std::optional<int64_t> off = gepOffset(n)) {
        if (*off == 0 && g.typeOf(k(0)) == t)
          same(k(0));
        for (NodeId inner : g.classes[k(0)].nodes) {
          const Node &m = g.nodes[inner];
          std::optional<int64_t> o2 = gepOffset(m);
          if (!o2 || m.type != t)
            continue;
          int64_t total = *off + *o2;
          if (total < INT32_MIN || total >= INT32_MAX)
            continue;
          ClassId base = g.find(m.kids[0]);
          Attribute payload = ArrayAttr::get(
              t.getContext(),
              {cast<ArrayAttr>(n.payload)[0],
               DenseI32ArrayAttr::get(t.getContext(),
                                      {static_cast<int32_t>(total)})});
          equal([=] { return mk(Opc::Gep, t, {base}, payload); });
        }
      }
      break;
    case Opc::Load: {
      ClassId addr = k(0);
      std::optional<int64_t> size = byteSize(t);
      for (NodeId sid : g.classes[k(1)].nodes) {
        const Node &s = g.nodes[sid];
        if (s.opc != Opc::Store)
          continue;
        ClassId v = g.find(s.kids[0]), a2 = g.find(s.kids[1]),
                prev = g.find(s.kids[2]);
        std::optional<int64_t> vsize = byteSize(g.typeOf(v));
        if (a2 == addr && g.typeOf(v) == t)
          same(v);
        else if (size && vsize &&
                 (disjoint(addr, *size, a2, *vsize) || unmodified(s.origin, addr)))
          equal([=] { return mk(Opc::Load, t, {addr, prev}); });
      }
      break;
    }
    default:
      break;
    }

    // Constant reassociation: (z op c1) op c2 = z op (c1 op c2).
    if ((n.opc == Opc::Add || n.opc == Opc::Mul || n.opc == Opc::And ||
         n.opc == Opc::Or || n.opc == Opc::Xor) &&
        g.cst(n.kids[1]) && !g.cst(n.kids[0])) {
      APInt c2 = *g.cst(n.kids[1]);
      for (NodeId inner : g.classes[k(0)].nodes) {
        const Node &m = g.nodes[inner];
        if (m.opc != n.opc || !g.cst(m.kids[1]) || g.cst(m.kids[0]))
          continue;
        APInt c1 = *g.cst(m.kids[1]);
        APInt r = n.opc == Opc::Add   ? c1 + c2
                  : n.opc == Opc::Mul ? c1 * c2
                  : n.opc == Opc::And ? (c1 & c2)
                  : n.opc == Opc::Or  ? (c1 | c2)
                                      : (c1 ^ c2);
        Opc o = n.opc;
        ClassId z = g.find(m.kids[0]);
        equal([=] { return mk(o, t, {z, g.addConst(t, r)}); });
      }
    }
  }

  void saturate() {
    for (unsigned round = 0; round < kMaxRounds; ++round) {
      size_t nodesBefore = g.nodes.size();
      unsigned mergesBefore = g.merges;
      std::vector<Action> acts;
      for (NodeId id = 0, e = g.nodes.size(); id < e; ++id)
        search(id, acts);
      for (Action &a : acts) {
        a();
        if (g.nodes.size() > kMaxNodes)
          break;
      }
      g.rebuild();
      if (g.conflict || g.nodes.size() > kMaxNodes)
        return;
      if (g.nodes.size() == nodesBefore && g.merges == mergesBefore)
        return;
    }
  }

  // ---------------------------------------------------------------------
  // Extraction.

  void extract() {
    best.assign(g.classes.size(), kInf);
    choice.assign(g.classes.size(), ~0u);
    for (bool changed = true; changed;) {
      changed = false;
      for (NodeId id = 0, e = g.nodes.size(); id < e; ++id) {
        const Node &n = g.nodes[id];
        int64_t cost = nodeCost(n);
        if (cost >= kInf)
          continue;
        if (!isAtomic(n.opc))
          for (ClassId k : n.kids) {
            cost += best[g.find(k)];
            if (cost >= kInf)
              break;
          }
        ClassId c = g.classOfNode(id);
        if (cost < best[c]) {
          best[c] = cost;
          choice[c] = id;
          changed = true;
        }
      }
    }
  }

  /// Cost of the original term computing `v` inside this block.
  int64_t originalCost(Value v) {
    if (auto it = origCost.find(v); it != origCost.end())
      return it->second;
    Operation *def = v.getDefiningOp();
    int64_t cost = 0;
    if (def && def->getBlock() == &block) {
      if (readers.contains(def))
        cost = isa<LLVM::LoadOp>(def) ? 4 : 50;
      else if (pure.contains(def)) {
        Node probe{*pureOpc(def), v.getType(), {}, {}};
        cost = nodeCost(probe);
        for (Value o : def->getOperands())
          cost += originalCost(o);
      }
    }
    origCost[v] = cost;
    return cost;
  }

  bool before(Operation *def, Operation *at) {
    return def->getBlock() != &block || def->isBeforeInBlock(at);
  }

  Value materialize(ClassId c, Operation *at) {
    c = g.find(c);
    if (auto it = built.find(c); it != built.end())
      return it->second;
    if (choice[c] == ~0u)
      return {};
    const Node n = g.nodes[choice[c]];
    Value v;
    switch (n.opc) {
    case Opc::Leaf:
      if (Operation *def = n.leaf.getDefiningOp())
        if (!before(def, at))
          return {};
      v = n.leaf;
      break;
    case Opc::Load:
    case Opc::Proj:
      if (!n.origin || !before(n.origin, at))
        return {};
      v = n.opc == Opc::Load
              ? n.origin->getResult(0)
              : n.origin->getResult(cast<IntegerAttr>(n.payload).getInt());
      break;
    case Opc::Reader:
    case Opc::Store:
    case Opc::Effect:
      return {};
    default: {
      bool executed = n.origin && before(n.origin, at);
      if (n.opc == Opc::Const) {
        if (executed) {
          v = n.origin->getResult(0);
          break;
        }
        OpBuilder b(at);
        v = arith::ConstantOp::create(b, at->getLoc(), n.type,
                                      cast<IntegerAttr>(n.payload))
                .getResult();
        created.push_back(v.getDefiningOp());
        break;
      }
      if (isDivRem(n.opc) && !executed) {
        // Never speculate a trap: only a divisor known non-zero (and not
        // -1 for signed division) may be computed where it was not.
        std::optional<int64_t> d = cstInt(n.kids[1]);
        bool safe = d && *d != 0 &&
                    !((n.opc == Opc::DivS || n.opc == Opc::RemS) && *d == -1);
        if (!safe)
          return {};
      }
      SmallVector<Value, 3> kids;
      for (ClassId k : n.kids) {
        Value kv = materialize(k, at);
        if (!kv)
          return {};
        kids.push_back(kv);
      }
      // The original operation computes exactly this term when its operands
      // are the chosen children.
      if (executed && !poisonFlags(n.origin) &&
          llvm::equal(n.origin->getOperands(), kids)) {
        v = n.origin->getResult(0);
        break;
      }
      OpBuilder b(at);
      Location loc = n.origin ? n.origin->getLoc() : at->getLoc();
      if (n.origin) {
        Operation *clone = b.clone(*n.origin);
        clone->setOperands(kids);
        stripPoisonFlags(clone);
        v = clone->getResult(0);
      } else {
        v = synthesize(b, loc, n, kids);
      }
      if (!v)
        return {};
      created.push_back(v.getDefiningOp());
    }
    }
    built[c] = v;
    return v;
  }

  Value synthesize(OpBuilder &b, Location loc, const Node &n,
                   ArrayRef<Value> k) {
    switch (n.opc) {
    case Opc::Add: return arith::AddIOp::create(b, loc, k[0], k[1]);
    case Opc::Mul: return arith::MulIOp::create(b, loc, k[0], k[1]);
    case Opc::And: return arith::AndIOp::create(b, loc, k[0], k[1]);
    case Opc::Or: return arith::OrIOp::create(b, loc, k[0], k[1]);
    case Opc::Xor: return arith::XOrIOp::create(b, loc, k[0], k[1]);
    case Opc::Shl: return arith::ShLIOp::create(b, loc, k[0], k[1]);
    case Opc::ShrU: return arith::ShRUIOp::create(b, loc, k[0], k[1]);
    case Opc::ShrS: return arith::ShRSIOp::create(b, loc, k[0], k[1]);
    case Opc::Gep: {
      auto parts = cast<ArrayAttr>(n.payload);
      int32_t off = cast<DenseI32ArrayAttr>(parts[1]).asArrayRef()[0];
      return LLVM::GEPOp::create(b, loc, n.type,
                                 cast<TypeAttr>(parts[0]).getValue(), k[0],
                                 ArrayRef<LLVM::GEPArg>{off});
    }
    default:
      return {};
    }
  }

  unsigned rewrite() {
    unsigned count = 0;
    SmallVector<Operation *> kept;
    for (Operation &op : block)
      if (!pure.contains(&op))
        kept.push_back(&op);
    for (Operation *op : kept) {
      for (OpOperand &use : op->getOpOperands()) {
        Value v = use.get();
        Operation *def = v.getDefiningOp();
        if (!def || def->getBlock() != &block ||
            (!pure.contains(def) && !readers.contains(def)))
          continue;
        ClassId c = g.find(valueClass[v]);
        if (choice[c] == ~0u)
          continue;
        // Cheaper, or the same value computed by an earlier operation.
        Operation *o = g.nodes[choice[c]].origin;
        if (best[c] >= originalCost(v) &&
            !(o && o != def && before(o, def) && !poisonFlags(o)))
          continue;
        if (Value nv = materialize(c, op); nv && nv != v) {
          use.set(nv);
          ++count;
        }
      }
    }
    return count;
  }

  /// Erases modelled and rematerialised operations left without uses
  /// (pure, or read-only: dropping them removes no effect).
  void eraseDead() {
    llvm::DenseSet<Operation *> mine(created.begin(), created.end());
    SmallVector<Operation *> ops;
    for (Operation &op : block)
      ops.push_back(&op);
    for (Operation *op : llvm::reverse(ops))
      if ((pure.contains(op) || readers.contains(op) || mine.contains(op)) &&
          op->use_empty())
        op->erase();
  }
};

struct EqSatPass : ring0::impl::EqSatBase<EqSatPass> {
  void runOnOperation() override {
    // Blocks saturate independently and the alias analysis keeps no
    // state: the functions (and globals) run concurrently, the module's
    // own block last, as in a post-order walk.
    std::atomic<unsigned> total{0};
    mlir::AliasAnalysis aa = ring0::makeAliasAnalysis(getOperation());
    (void)ring0::forEachTopLevelOp(getOperation(), [&](Operation *top) -> LogicalResult {
      unsigned n = 0;
      top->walk([&](Block *block) { n += BlockSaturator(*block, aa).run(); });
      total += n;
      return success();
    });
    total += BlockSaturator(*getOperation().getBody(), aa).run();
    rewrites += total.load();
  }
};

} // namespace
