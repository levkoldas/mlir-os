// ring0-specialize: compile-time partial evaluation of functions on their
// static arguments.
//
// An argument of a private func.func marked `ring0.static` is a
// compile-time property of every call: each func.call of the function
// must pass an integer constant there.  The pass gives every distinct
// tuple of static values its own copy of the function (the polyvariant
// specialisation of partial evaluation: Jones, Gomard & Sestoft, "Partial
// Evaluation and Automatic Program Generation", 1993, ch. 4; Futamura's
// first projection applied per call site), with the static arguments
// replaced by those constants and removed from the signature, and
// simplifies the copy:
//   - every op whose operands became constant folds (arith comparisons
//     and bit tests of the static values),
//   - scf.if / scf.index_switch with a constant condition or selector
//     inline the region taken (RegionBranchOpInterface inlining), and
//     cf.cond_br / cf.switch on a constant branch to their one successor
//     (and a cf.br to a block of one predecessor merges with it),
//   - ops left without uses are erased.
// Only those rewrites run, so loops and attributes the author wrote (e.g.
// `ring0.vectorize`) stay as they are.  Calls inside a copy whose static
// arguments became constant are specialised the same way, so a chain of
// static functions (an entry point's mode reaching its per-pixel kernel)
// is specialised end to end; the copies are memoized by (function, static
// values), which also bounds recursion.  The copy of f for values v1, v2
// is the private function `f.s<v1>_<v2>` (a negative value as m<|v|>).
// The general functions are deleted afterwards: nothing outside them may
// call them or take their address.
//
// So one source implements a family of loops (e.g. guest/render/canvas's
// blend kernels over their mode bits) and each caller gets the loop of its
// mode with no run-time dispatch on it; the image holds one copy per
// combination actually called, not per combination possible.
//
// Errors: a static argument on a public or declaration-only function, a
// call passing a non-constant (or non-integer) static value, any other use
// of a function with static arguments.  O(copies x copy size) plus the
// greedy rewrite of each copy.
//
// Serial: one FIFO worklist of (function, static values) copies, memoized
// across the module, creates the copies as new module functions and
// specialises the calls inside each copy in turn.  Measured over the 878 guest
// modules of both images (r0-opt --ring0-guest-lowering --mlir-timing, 4
// modules at a time, 2026-12-18): ring0-specialize took 1.57 s in all, against
// 1.67 s for ring0-keep-asm-uses (which reads one attribute: the per-pass
// floor of pass bookkeeping and the verifier), so its own work is within that
// floor, against 390 ms of r0-lower per module (346.8 s over 890): running it
// per function cannot shorten a build measurably.
#include "ring0/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/MapVector.h"

#include <map>

using namespace mlir;

namespace ring0 {
#define GEN_PASS_DEF_SPECIALIZE
#include "ring0/Passes.h.inc"
} // namespace ring0

namespace {

constexpr StringLiteral kStatic = "ring0.static";

/// Indices of the static arguments of `f` (empty: not a template).
llvm::BitVector staticArgs(func::FuncOp f) {
  llvm::BitVector bits(f.getNumArguments());
  for (unsigned i = 0, e = f.getNumArguments(); i < e; ++i)
    if (f.getArgAttr(i, kStatic))
      bits.set(i);
  return bits;
}

struct SpecializePass : ring0::impl::SpecializeBase<SpecializePass> {
  FrozenRewritePatternSet patterns;

  LogicalResult initialize(MLIRContext *ctx) override {
    RewritePatternSet set(ctx);
    scf::IfOp::getCanonicalizationPatterns(set, ctx);
    scf::IndexSwitchOp::getCanonicalizationPatterns(set, ctx);
    cf::CondBranchOp::getCanonicalizationPatterns(set, ctx);
    cf::SwitchOp::getCanonicalizationPatterns(set, ctx);
    cf::BranchOp::getCanonicalizationPatterns(set, ctx);
    patterns = FrozenRewritePatternSet(std::move(set));
    return success();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SymbolTable table(module);
    // Templates and their static argument masks, in module order.
    llvm::MapVector<Operation *, llvm::BitVector> templates;
    bool bad = false;
    for (auto f : module.getOps<func::FuncOp>()) {
      llvm::BitVector bits = staticArgs(f);
      if (bits.none())
        continue;
      if (!f.isPrivate() || f.isExternal()) {
        f.emitError("a function with `") << kStatic
                                         << "` arguments must be a private "
                                            "definition";
        bad = true;
        continue;
      }
      for (unsigned i : bits.set_bits())
        if (!f.getArgument(i).getType().isIntOrIndex()) {
          f.emitError("static argument #") << i << " is not an integer";
          bad = true;
        }
      templates[f] = bits;
    }
    if (bad)
      return signalPassFailure();
    if (templates.empty())
      return;

    auto isTemplateBody = [&](Operation *op) {
      auto f = op->getParentOfType<func::FuncOp>();
      return f && templates.count(f);
    };
    // Every use of a template outside the templates is a call.
    for (auto &[op, bits] : templates) {
      auto uses = SymbolTable::getSymbolUses(op, module);
      for (const SymbolTable::SymbolUse &u : *uses) {
        Operation *user = u.getUser();
        if (isa<func::CallOp>(user) || isTemplateBody(user))
          continue;
        user->emitError("only func.call may use @")
            << cast<func::FuncOp>(op).getSymName()
            << ", which has static arguments";
        bad = true;
      }
    }
    if (bad)
      return signalPassFailure();

    SmallVector<func::CallOp> work;
    auto collectCalls = [&](Operation *root, bool skipTemplates) {
      root->walk([&](func::CallOp call) {
        if (skipTemplates && isTemplateBody(call))
          return;
        if (Operation *callee = table.lookup(call.getCallee()))
          if (templates.count(callee))
            work.push_back(call);
      });
    };
    collectCalls(module, /*skipTemplates=*/true);

    std::map<std::pair<Operation *, SmallVector<int64_t>>, func::FuncOp> copies;
    // In call order (first-in first-out), so copies appear in the order
    // their first calls do.
    for (size_t next = 0; next < work.size(); ++next) {
      func::CallOp call = work[next];
      Operation *callee = table.lookup(call.getCallee());
      const llvm::BitVector &bits = templates[callee];
      auto tmpl = cast<func::FuncOp>(callee);
      SmallVector<int64_t> values;
      SmallVector<IntegerAttr> attrs;
      for (unsigned i : bits.set_bits()) {
        IntegerAttr attr;
        if (!matchPattern(call.getOperand(i), m_Constant(&attr))) {
          call.emitError("static argument #")
              << i << " of @" << tmpl.getSymName()
              << " is not a compile-time integer constant";
          return signalPassFailure();
        }
        attrs.push_back(attr);
        // i1 true is 1, other widths are signed.
        values.push_back(attr.getType().isInteger(1)
                             ? (int64_t)attr.getValue().getZExtValue()
                             : attr.getValue().getSExtValue());
      }
      func::FuncOp &copy = copies[{callee, values}];
      if (!copy) {
        std::string name = (tmpl.getSymName() + ".s").str();
        for (auto [k, v] : llvm::enumerate(values)) {
          if (k)
            name += '_';
          name += v < 0 ? "m" + std::to_string(-(uint64_t)v)
                        : std::to_string(v);
        }
        copy = tmpl.clone();
        copy.setSymName(name);
        table.insert(copy, tmpl->getIterator());
        ++numCopies;
        OpBuilder b = OpBuilder::atBlockBegin(&copy.front());
        unsigned k = 0;
        for (unsigned i : bits.set_bits()) {
          BlockArgument arg = copy.getArgument(i);
          Value c = arith::ConstantOp::create(
              b, copy.getLoc(), arg.getType(),
              IntegerAttr::get(arg.getType(), attrs[k++].getValue()));
          arg.replaceAllUsesWith(c);
        }
        if (failed(copy.eraseArguments(bits))) {
          copy.emitError("cannot remove the static arguments");
          return signalPassFailure();
        }
        // Folding and branch simplification only; reaching a fixpoint is
        // not required (what remains is still correct code).
        (void)applyPatternsGreedily(copy.getOperation(), patterns);
        collectCalls(copy, /*skipTemplates=*/false);
      }
      SmallVector<Value> operands;
      for (auto [i, v] : llvm::enumerate(call.getOperands()))
        if (!bits.test(i))
          operands.push_back(v);
      OpBuilder b(call);
      auto repl = func::CallOp::create(b, call.getLoc(), copy, operands);
      repl->setDiscardableAttrs(call->getDiscardableAttrDictionary());
      call.replaceAllUsesWith(repl.getResults());
      call.erase();
    }
    for (auto &[op, bits] : templates)
      op->erase();
  }
};

} // namespace
