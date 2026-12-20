// ring0::AliasAnalysis: alias and mod/ref answers for LLVM-dialect pointers
// from their provenance, registered into mlir::AliasAnalysis behind the
// upstream LocalAliasAnalysis (which answers MayAlias for most LLVM-dialect
// pairs: llvm.alloca and llvm.getelementptr are not view-like or allocation
// effects to it).  Consumer: ring0-eqsat's store-to-load forwarding, where
// it decides whether a store may change the location a later load reads.
//
// Algorithm.  A pointer's underlying object is found by stripping
// llvm.getelementptr to its base: under LLVM's provenance rules a GEP
// result may only access its base's allocated object (LangRef, "Pointer
// Aliasing Rules"), so two pointers based on different objects never
// access the same bytes.  Objects are classified as in LLVM's BasicAA
// (isIdentifiedObject, isIdentifiedFunctionLocal):
//   alloca     an llvm.alloca of the function
//   global     an llvm.mlir.addressof of an llvm.mlir.global (by symbol;
//              llvm.func addresses are no data object)
//   parameter  an argument of the function's entry block
//   other      anything else (loaded, called, inttoptr, block arguments
//              merging several pointers): no claim
// and disambiguated by three rules:
//   1. two different identified objects (allocas, globals) never alias;
//   2. an alloca never aliases a parameter: the parameter's value exists
//      before the function created the alloca, so it cannot be based on it
//      (BasicAA's argument / function-local rule);
//   3. no operation modifies a constant global (a store to it is undefined
//      behaviour), so a store, a call or any other write leaves a location
//      in one unchanged: getModRef answers at most Ref.
// Loads and stores additionally get NoModRef when their address does not
// alias the location.  Field-level separation inside one object (same
// base, disjoint constant offsets) is ring0-eqsat's own decomposition and
// is not repeated here.  Escape-based rules (an alloca whose address never
// escapes vs. a pointer of unknown origin) are not made: at ring0-eqsat's
// point the guest passes most stack objects to calls, and without
// interprocedural capture facts the rule would rarely apply.
//
// Cost: O(d) per query for GEP chains of depth d, plus one symbol lookup
// per llvm.mlir.addressof; no state, no precomputation.
#include "ring0/AliasAnalysis.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

using namespace mlir;

namespace {

struct Object {
  enum Kind { Alloca, Global, Parameter, Other } kind = Other;
  Value base;               // Alloca: the alloca's result
  LLVM::GlobalOp global;    // Global
};

Object objectOf(Value v) {
  while (auto gep = v.getDefiningOp<LLVM::GEPOp>())
    v = gep.getBase();
  Object o;
  o.base = v;
  if (v.getDefiningOp<LLVM::AllocaOp>()) {
    o.kind = Object::Alloca;
  } else if (auto addr = v.getDefiningOp<LLVM::AddressOfOp>()) {
    if (auto g = SymbolTable::lookupNearestSymbolFrom<LLVM::GlobalOp>(
            addr, addr.getGlobalNameAttr())) {
      o.kind = Object::Global;
      o.global = g;
    }
  } else if (auto arg = dyn_cast<BlockArgument>(v)) {
    Block *b = arg.getOwner();
    if (b->isEntryBlock() && isa<FunctionOpInterface>(b->getParentOp()))
      o.kind = Object::Parameter;
  }
  return o;
}

bool identified(const Object &o) {
  return o.kind == Object::Alloca || o.kind == Object::Global;
}

bool sameObject(const Object &a, const Object &b) {
  if (a.kind != b.kind)
    return false;
  return a.kind == Object::Global ? a.global == b.global : a.base == b.base;
}

AliasResult aliasObjects(const Object &a, const Object &b) {
  if (identified(a) && identified(b) && !sameObject(a, b))
    return AliasResult::NoAlias;
  if ((a.kind == Object::Alloca && b.kind == Object::Parameter) ||
      (a.kind == Object::Parameter && b.kind == Object::Alloca))
    return AliasResult::NoAlias;
  return AliasResult::MayAlias;
}

} // namespace

AliasResult ring0::AliasAnalysis::alias(Value lhs, Value rhs) {
  if (!isa<LLVM::LLVMPointerType>(lhs.getType()) ||
      !isa<LLVM::LLVMPointerType>(rhs.getType()))
    return AliasResult::MayAlias;
  return aliasObjects(objectOf(lhs), objectOf(rhs));
}

ModRefResult ring0::AliasAnalysis::getModRef(Operation *op, Value location) {
  if (!isa<LLVM::LLVMPointerType>(location.getType()))
    return ModRefResult::getModAndRef();
  Object loc = objectOf(location);
  bool constant = loc.kind == Object::Global && loc.global.getConstant();
  if (auto store = dyn_cast<LLVM::StoreOp>(op)) {
    if (constant ||
        aliasObjects(objectOf(store.getAddr()), loc).isNo())
      return ModRefResult::getNoModRef();
    return ModRefResult::getMod();
  }
  if (auto load = dyn_cast<LLVM::LoadOp>(op))
    return aliasObjects(objectOf(load.getAddr()), loc).isNo()
               ? ModRefResult::getNoModRef()
               : ModRefResult::getRef();
  return constant ? ModRefResult::getRef() : ModRefResult::getModAndRef();
}

mlir::AliasAnalysis ring0::makeAliasAnalysis(Operation *op) {
  mlir::AliasAnalysis aa(op);
  aa.addAnalysisImplementation(ring0::AliasAnalysis());
  return aa;
}
