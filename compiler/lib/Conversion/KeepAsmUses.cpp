// ring0-keep-asm-uses: turns the module attribute ring0.asm_uses (symbols
// named only from compiler-generated module assembly) into an appending
// @llvm.compiler.used, so no IR pass deletes them and the link step needs no
// keep-list.  llvm-link concatenates the per-module arrays.  Runs after
// convert-func-to-llvm, when every referenced function is an llvm.func.
// One module attribute becomes one global: O(1) work, nothing to split.
#include "Common.h"
#include "ring0/Passes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/SymbolTable.h"

using namespace mlir;

namespace ring0 {
#define GEN_PASS_DEF_KEEPASMUSES
#include "ring0/Passes.h.inc"
} // namespace ring0

namespace {

struct KeepAsmUsesPass : ring0::impl::KeepAsmUsesBase<KeepAsmUsesPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto uses = module->getAttrOfType<ArrayAttr>(ring0::kAsmUsesAttr);
    if (!uses)
      return;
    module->removeAttr(ring0::kAsmUsesAttr);
    MLIRContext *ctx = &getContext();
    SymbolTable table(module);
    if (table.lookup("llvm.compiler.used")) {
      module.emitError("authored @llvm.compiler.used; ring0-keep-asm-uses "
                       "owns it");
      return signalPassFailure();
    }
    Location loc = module.getLoc();
    OpBuilder b(ctx);
    Type ptr = LLVM::LLVMPointerType::get(ctx);
    auto arrTy = LLVM::LLVMArrayType::get(ptr, uses.size());
    auto used = LLVM::GlobalOp::create(b, loc, arrTy, /*isConstant=*/false,
                                       LLVM::Linkage::Appending,
                                       "llvm.compiler.used", Attribute());
    used.setSectionAttr(b.getStringAttr("llvm.metadata"));
    table.insert(used);
    b.setInsertionPointToStart(b.createBlock(&used.getInitializerRegion()));
    Value arr = LLVM::UndefOp::create(b, loc, arrTy);
    for (auto [i, ref] : llvm::enumerate(uses.getAsRange<FlatSymbolRefAttr>())) {
      Value a = LLVM::AddressOfOp::create(b, loc, ptr, ref.getValue());
      arr = LLVM::InsertValueOp::create(b, loc, arr, a,
                                        ArrayRef<int64_t>{(int64_t)i});
    }
    LLVM::ReturnOp::create(b, loc, arr);
  }
};

} // namespace
