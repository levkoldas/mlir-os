// ring0-contract: structural rules for authored guest sources.  The
// module-level rules (target attributes, no module assembly) are checked
// once; the per-op rules (no inline assembly, no bridging casts, no direct
// scheduler calls outside guest/sched and guest/core) in one read-only
// walk per top-level op, the walks running concurrently
// (ring0::forEachTopLevelOp).  O(ops).
#include "ring0/Parallel.h"
#include "ring0/Passes.h"
#include "ring0/Target.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

using namespace mlir;

namespace ring0 {
#define GEN_PASS_DEF_CONTRACT
#include "ring0/Passes.h.inc"
} // namespace ring0

namespace {

/// Directory of a guest source below guest/ (guest/test/<dir> counts as
/// <dir>): "sched" for guest/sched/x.mlir and guest/test/sched/x_test.mlir.
StringRef guestDir(StringRef path) {
  size_t at = path.rfind("guest/");
  if (at == StringRef::npos)
    return {};
  StringRef rest = path.substr(at + 6);
  rest.consume_front("test/");
  return rest.take_until([](char c) { return c == '/'; });
}

struct ContractPass : ring0::impl::ContractBase<ContractPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    bool bad = false;
    // The target is implied: set it when absent, reject any other.
    auto check = [&](StringRef name, StringRef want) {
      auto have = module->getAttrOfType<StringAttr>(name);
      if (!have) {
        module->setAttr(name, StringAttr::get(&getContext(), want));
      } else if (have.getValue() != want) {
        module.emitError("guest module sets ") << name << " = \""
                                               << have.getValue()
                                               << "\"; the guest target is \""
                                               << want << "\"";
        bad = true;
      }
    };
    check(LLVM::LLVMDialect::getTargetTripleAttrName(), ring0::kTargetTriple);
    check(LLVM::LLVMDialect::getDataLayoutAttrName(), ring0::kDataLayout);
    if (module->hasAttr(LLVM::LLVMDialect::getModuleLevelAsmAttrName())) {
      module.emitError("authored module-level assembly; use native ops");
      bad = true;
    }
    // Tasks and wait objects outside the scheduler go through the work
    // dialect (work.spawn/join/wait/wake), which also covers continuations.
    StringRef path;
    if (auto file = dyn_cast<FileLineColLoc>(module.getLoc()))
      path = file.getFilename();
    StringRef dir = guestDir(path);
    bool workOnly = !dir.empty() && dir != "sched" && dir != "core";
    // The op rules read one top-level op each: one read-only walk per
    // top-level op, concurrently (diagnostics in op order).
    if (failed(ring0::forEachTopLevelOp(module, [&](Operation *top) {
          bool ok = true;
          top->walk([&](Operation *op) {
            if (isa<LLVM::InlineAsmOp>(op)) {
              op->emitError("authored inline assembly; use native ops");
              ok = false;
            } else if (isa<UnrealizedConversionCastOp>(op)) {
              op->emitError(
                  "use work.fn_addr instead of unrealized_conversion_cast");
              ok = false;
            }
            if (!workOnly)
              return;
            auto callee = op->getAttrOfType<FlatSymbolRefAttr>("callee");
            if (!callee)
              return;
            StringRef name = callee.getValue();
            if (name == "sched_spawn" || name == "sched_join" ||
                name == "wait_block" || name == "wait_wake") {
              op->emitError("direct call to @")
                  << name << " outside guest/sched and guest/core; use "
                  << "work.spawn/work.join/work.wait/work.wake";
              ok = false;
            }
          });
          return success(ok);
        })))
      bad = true;
    if (bad)
      return signalPassFailure();
    // Source path for cross-module diagnostics (r0-gen abi).
    if (auto file = dyn_cast<FileLineColLoc>(module.getLoc()))
      module->setAttr("ring0.source", file.getFilename());
  }
};

} // namespace
