// ring0-lower-span: scatter-gather span values (!io.sg<N>) to stack storage.
//
// A span is a list of @sg {addr, len} elements with storage for N of them
// in the function's frame.  Span values are linear (each consumed at most
// once on every path, io dialect verifier), so every value of a chain -
// the io.sg_new result, each io.sg_push result and the values scf.if
// passes it through - denotes the same list, and the chain needs one set of
// storage.  A push may sit only in scf.if regions below the value it
// consumes, never in a loop or other region that could run it twice
// (checked), so every push site runs at most once per io.sg_new and the
// number of push sites bounds the length: a chain with more push sites
// than N is rejected here, and the storage provably suffices.  Two forms:
//
//   single   io.sg_new, exactly one io.sg_push, then only io.sg_len /
//            io.sg_data: one @sg on the stack.  The push stores
//            {addr, len} into it, io.sg_data is its address, io.sg_len the
//            constant 1: exactly what a hand-written single-buffer request
//            costs.
//   bounded  an entry-block array of N @sg and an i64 count: a push stores
//            element n and n + 1, io.sg_data is the array, io.sg_len the
//            count.  No call, no capacity check, no heap.
//
// The count's alloca never escapes, so SROA promotes it to a register.
// Every chain value is retyped to !llvm.ptr in place (scf.if is
// type-generic) and stands for the count; storage is allocated once per
// io.sg_new in the entry block, which is sound because a chain never
// outlives one execution of its io.sg_new (a span flows only through
// io.sg_* ops and scf.if, never into a loop's iteration arguments).  Reads
// of a value must happen before it is consumed (checked with dominance;
// consumers in mutually exclusive scf.if branches are one consumption
// each).  Spans may not cross CFG branches, calls or returns: the pass runs
// before convert-scf-to-cf.  O(uses) per chain, plus O(consumers^2) for the
// exclusivity check (consumers of one value are the branches of its scf.if
// nest, a handful).
#include "ring0/Dialects.h"
#include "ring0/Parallel.h"
#include "ring0/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "llvm/ADT/SetVector.h"

using namespace mlir;
namespace io = ring0::io;
namespace layout = ring0::layout;

namespace ring0 {
#define GEN_PASS_DEF_LOWERSPAN
#include "ring0/Passes.h.inc"
} // namespace ring0

namespace {

struct Chain {
  io::SgNewOp root;
  llvm::SetVector<Value> values; // every value denoting the span
  SmallVector<io::SgPushOp> pushes;
};

bool isRead(Operation *op) { return isa<io::SgLenOp, io::SgDataOp>(op); }

/// Follows the span from io.sg_new through pushes and scf.if.
LogicalResult collectChain(Chain &c) {
  SmallVector<Value> work{c.root.getSpan()};
  c.values.insert(c.root.getSpan());
  auto add = [&](Value v) {
    if (c.values.insert(v))
      work.push_back(v);
  };
  while (!work.empty()) {
    Value v = work.pop_back_val();
    for (OpOperand &use : v.getUses()) {
      Operation *user = use.getOwner();
      if (isa<io::SgLenOp, io::SgDataOp>(user))
        continue;
      if (auto push = dyn_cast<io::SgPushOp>(user)) {
        c.pushes.push_back(push);
        add(push.getResult());
        continue;
      }
      if (auto y = dyn_cast<scf::YieldOp>(user);
          y && isa<scf::IfOp>(y->getParentOp())) {
        add(y->getParentOp()->getResult(use.getOperandNumber()));
        continue;
      }
      return user->emitOpError("may not take an !io.sg span (spans flow only "
                               "through io.sg_* ops and scf.if)");
    }
  }
  return success();
}

/// Each value is consumed at most once per execution of its definition:
/// only scf.if regions lie between a consumer and the value's region, and
/// two consumers sit in mutually exclusive branches.  Reads come before the
/// consumer of their path.
LogicalResult checkUses(Chain &c, DominanceInfo &dom) {
  for (Value v : c.values) {
    Region *home = v.getParentRegion();
    SmallVector<Operation *> consumers, reads;
    for (OpOperand &use : v.getUses()) {
      Operation *u = use.getOwner();
      if (isRead(u)) {
        reads.push_back(u);
        continue;
      }
      for (Operation *p = u; p->getParentRegion() != home;) {
        p = p->getParentOp();
        if (!isa<scf::IfOp>(p))
          return u->emitOpError("consumes a span inside a region that may "
                                "run more than once (only scf.if branches "
                                "may lie between a span and its consumer)");
      }
      consumers.push_back(u);
    }
    for (size_t i = 0; i < consumers.size(); ++i)
      for (size_t j = i + 1; j < consumers.size(); ++j)
        if (consumers[i] == consumers[j] ||
            !insideMutuallyExclusiveRegions(consumers[i], consumers[j]))
          return consumers[j]->emitOpError(
              "consumes a span value consumed before");
    for (Operation *r : reads)
      for (Operation *u : consumers)
        if (!insideMutuallyExclusiveRegions(r, u) && !dom.properlyDominates(r, u))
          return r->emitOpError("reads a span after it was consumed");
  }
  return success();
}

/// Exactly one push, then only reads.
bool isSingle(Chain &c) {
  Value v0 = c.root.getSpan();
  if (!v0.hasOneUse())
    return false;
  auto push = dyn_cast<io::SgPushOp>(*v0.getUsers().begin());
  if (!push)
    return false;
  for (Operation *u : push.getResult().getUsers())
    if (!isa<io::SgLenOp, io::SgDataOp>(u))
      return false;
  return c.values.size() == 2;
}

struct LowerSpanPass : ring0::impl::LowerSpanBase<LowerSpanPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = &getContext();
    Type ptr = LLVM::LLVMPointerType::get(ctx);
    Type i64 = IntegerType::get(ctx, 64);
    auto field = [&](StringRef f) {
      return SymbolRefAttr::get(ctx, "sg", {FlatSymbolRefAttr::get(ctx, f)});
    };
    auto cst = [](OpBuilder &b, Location l, int64_t v) -> Value {
      return arith::ConstantOp::create(b, l, b.getI64IntegerAttr(v));
    };
    auto setElem = [&](OpBuilder &b, Location l, Value e, Value addr,
                       Value len) {
      layout::StoreOp::create(b, l, LLVM::PtrToIntOp::create(b, l, i64, addr),
                              e, field("addr"), Value(),
                              LLVM::AtomicOrderingAttr());
      layout::StoreOp::create(b, l, len, e, field("len"), Value(),
                              LLVM::AtomicOrderingAttr());
    };

    // Every chain is checked before any is lowered.  A chain lives in one
    // function: both phases run the functions concurrently (each task
    // touches only its own function's chains).
    llvm::DenseMap<Operation *, SmallVector<Chain>> perTop;
    for (Operation &top : *module.getBody())
      perTop[&top];
    if (failed(ring0::forEachTopLevelOp(module, [&](Operation *top) -> LogicalResult {
          SmallVector<Chain> &chains = perTop.find(top)->second;
          top->walk(
              [&](io::SgNewOp op) { chains.push_back(Chain{op, {}, {}}); });
          for (Chain &c : chains) {
            auto fn = c.root->getParentOfType<FunctionOpInterface>();
            if (!fn || fn.isExternal())
              return c.root.emitOpError("must be in a function body");
            DominanceInfo dom(fn);
            if (failed(collectChain(c)) || failed(checkUses(c, dom)))
              return failure();
            unsigned cap = cast<io::SgType>(c.root.getType()).getCapacity();
            if (c.pushes.size() > cap)
              return c.root.emitOpError("span has ")
                     << c.pushes.size() << " push sites but room for " << cap
                     << " elements";
          }
          return success();
        })))
      return signalPassFailure();
    (void)ring0::forEachTopLevelOp(module, [&](Operation *top) -> LogicalResult {
      for (Chain &c : perTop.find(top)->second) {
        io::SgNewOp root = c.root;
        auto fn = root->getParentOfType<FunctionOpInterface>();
        unsigned cap = cast<io::SgType>(root.getType()).getCapacity();
        Location loc = root.getLoc();
        Block &entry = fn.getFunctionBody().front();
        OpBuilder eb = OpBuilder::atBlockBegin(&entry);
        Value esz = layout::SizeOp::create(eb, loc, i64, FlatSymbolRefAttr::get(ctx, "sg"));

        if (isSingle(c)) {
          ++single;
          Value elem = LLVM::AllocaOp::create(eb, loc, ptr, eb.getI8Type(), esz, 8);
          io::SgPushOp push = c.pushes.front();
          OpBuilder b(push);
          setElem(b, loc, elem, push.getAddr(), push.getLen());
          for (Operation *u : llvm::make_early_inc_range(push.getResult().getUsers())) {
            OpBuilder ub(u);
            if (auto len = dyn_cast<io::SgLenOp>(u))
              len.getLen().replaceAllUsesWith(cst(ub, loc, 1));
            else
              cast<io::SgDataOp>(u).getElems().replaceAllUsesWith(elem);
            u->erase();
          }
          push.erase();
          root.erase();
          continue;
        }

        ++bounded;
        Value isz = arith::MulIOp::create(eb, loc, esz, cst(eb, loc, cap));
        Value elems = LLVM::AllocaOp::create(eb, loc, ptr, eb.getI8Type(), isz, 8);
        Value one = cst(eb, loc, 1);
        Value count = LLVM::AllocaOp::create(eb, loc, ptr, i64, one, 8);
        OpBuilder rb(root);
        LLVM::StoreOp::create(rb, loc, cst(rb, loc, 0), count);

        // Retype the chain, then lower each span op on the count.
        SmallVector<Operation *> ops;
        for (Value v : c.values) {
          v.setType(ptr);
          for (Operation *u : v.getUsers())
            if (isa<io::IODialect>(u->getDialect()))
              ops.push_back(u);
        }
        // Accessors check the span type, which the chain no longer has:
        // operands and results by position from here on.
        root->getResult(0).replaceAllUsesWith(count);
        root.erase();
        llvm::SmallPtrSet<Operation *, 8> done;
        for (Operation *u : ops) {
          if (!done.insert(u).second)
            continue;
          OpBuilder b(u);
          Location l = u->getLoc();
          Value span = u->getOperand(0);
          if (isa<io::SgPushOp>(u)) {
            Value n = LLVM::LoadOp::create(b, l, i64, span);
            Value off = arith::MulIOp::create(b, l, n, esz);
            Value e = LLVM::GEPOp::create(b, l, ptr, b.getI8Type(), elems,
                                          ArrayRef<LLVM::GEPArg>{off});
            setElem(b, l, e, u->getOperand(1), u->getOperand(2));
            LLVM::StoreOp::create(b, l, arith::AddIOp::create(b, l, n, cst(b, l, 1)),
                                  span);
            u->getResult(0).replaceAllUsesWith(span);
          } else if (isa<io::SgLenOp>(u)) {
            u->getResult(0).replaceAllUsesWith(LLVM::LoadOp::create(b, l, i64, span));
          } else {
            u->getResult(0).replaceAllUsesWith(elems);
          }
          u->erase();
        }
      }
      return success();
    });
  }
};

} // namespace
