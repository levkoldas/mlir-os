// ring0-kernel-abi: noredzone, nounwind, inline stack probes, the frame
// budget and frame pointers everywhere, internal linkage for private funcs.
#include "ring0/Parallel.h"
#include "ring0/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

using namespace mlir;

namespace ring0 {
#define GEN_PASS_DEF_KERNELABI
#include "ring0/Passes.h.inc"
} // namespace ring0

namespace {

constexpr StringLiteral kNoRedZone = "noredzone";
constexpr StringLiteral kNoUnwind = "nounwind";
constexpr StringLiteral kMaxFrame = "ring0-max-frame";
constexpr StringLiteral kProbeStack = "probe-stack";
constexpr StringLiteral kFramePointer = "frame-pointer";

/// Returns `list` with "noredzone", "nounwind", ["probe-stack",
/// "inline-asm"], ["ring0-max-frame", "<bytes>"] and ["frame-pointer",
/// "all"] present (existing values are kept).  Frame pointers in every
/// function let the panic report's stack walk (core/idt.mlir) find every
/// frame, also after LTO, where they must be function attributes rather
/// than llc options.  Nothing in the guest unwinds (no exceptions; a panic
/// halts), so no function carries CFI: the code generator emits no
/// .eh_frame for the image to discard (build/linker.ld) and needs no
/// unwind-safe ordering of prologues and epilogues.
ArrayAttr withKernelAbi(MLIRContext *ctx, ArrayAttr list, uint64_t maxFrame) {
  SmallVector<Attribute> items;
  bool redZone = false, noUnwind = false, frame = false, probe = false,
       fp = false;
  if (list) {
    for (Attribute a : list) {
      if (auto s = dyn_cast<StringAttr>(a)) {
        redZone |= s.getValue() == kNoRedZone;
        noUnwind |= s.getValue() == kNoUnwind;
      }
      if (auto kv = dyn_cast<ArrayAttr>(a); kv && kv.size() == 2)
        if (auto k = dyn_cast<StringAttr>(kv[0])) {
          frame |= k.getValue() == kMaxFrame;
          probe |= k.getValue() == kProbeStack;
          fp |= k.getValue() == kFramePointer;
        }
      items.push_back(a);
    }
  }
  auto kv = [&](StringRef k, StringRef v) {
    return ArrayAttr::get(ctx, {StringAttr::get(ctx, k), StringAttr::get(ctx, v)});
  };
  if (!redZone)
    items.push_back(StringAttr::get(ctx, kNoRedZone));
  if (!noUnwind)
    items.push_back(StringAttr::get(ctx, kNoUnwind));
  if (!probe)
    items.push_back(kv(kProbeStack, "inline-asm"));
  if (!frame)
    items.push_back(kv(kMaxFrame, std::to_string(maxFrame)));
  if (!fp)
    items.push_back(kv(kFramePointer, "all"));
  return ArrayAttr::get(ctx, items);
}

struct KernelAbiPass : ring0::impl::KernelAbiBase<KernelAbiPass> {
  using KernelAbiBase::KernelAbiBase;

  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    // Each function's attributes are its own: the functions run
    // concurrently (attribute uniquing in the context is thread-safe).
    (void)ring0::forEachTopLevelOp(getOperation(), [&](Operation *op) -> LogicalResult {
      if (auto fn = dyn_cast<func::FuncOp>(op)) {
        if (fn.isExternal())
          return success();
        fn->setAttr("llvm.passthrough",
                    withKernelAbi(ctx,
                                  fn->getAttrOfType<ArrayAttr>(
                                      "llvm.passthrough"),
                                  maxFrame));
        if (fn.isPrivate())
          fn->setAttr("llvm.linkage",
                      LLVM::LinkageAttr::get(ctx, LLVM::Linkage::Internal));
      } else if (auto fn = dyn_cast<LLVM::LLVMFuncOp>(op)) {
        if (!fn.isExternal())
          fn.setPassthroughAttr(
              withKernelAbi(ctx, fn.getPassthroughAttr(), maxFrame));
      }
      return success();
    });
  }
};

} // namespace
