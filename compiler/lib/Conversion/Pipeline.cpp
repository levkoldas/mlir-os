// ring0-guest-lowering: the full ordered pipeline that lowers one guest
// module to the LLVM dialect.  r0-lower (build/build.sh lower_sets) builds it
// once per module through ring0::buildGuestLowering, after the module's
// Transform schedule when it names one; r0-opt exposes it as the
// registered pipeline `ring0-guest-lowering{defs=... plan=...}`.
#include "ring0/Passes.h"

#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/Support/FormatVariadic.h"

using namespace mlir;

namespace {

struct GuestLoweringOptions : PassPipelineOptions<GuestLoweringOptions> {
  Option<std::string> defs{*this, "defs",
                           llvm::cl::desc("directory of layout definition "
                                          "modules (guest/layout)")};
  Option<std::string> plan{*this, "plan",
                           llvm::cl::desc("whole-program field access plan "
                                          "(r0-gen layoutplan)")};
};

} // namespace

LogicalResult ring0::buildGuestLowering(OpPassManager &pm, StringRef defs,
                                        StringRef plan) {
  // ring0-sparsify compiles sparse tensor kernels into memref loops first,
  // so everything after sees plain memrefs.
  // Spans lower first, on structured control flow; scf
  // becomes cf before ring0-expand-work and ring0-lower-work so
  // continuation suspension points may sit inside loops; work.run splits
  // its continuation (ring0-split-continuations) while work.await is still
  // one op; compiler-inserted
  // yield checks go into the expanded CFG loops of continuations; layout
  // references (also those the expansions create) resolve before any
  // lowering that creates calls or coroutines.  ring0-loop-hints turns
  // ring0.vectorize into llvm.loop metadata while loops are still scf.
  // ring0-eqsat runs on the flat blocks once
  // layout fields are byte-offset GEPs and while native ops still carry
  // their per-resource effects; canonicalization and CSE then run again
  // (a module with a Transform schedule had them once before), on the
  // constants layout lowering and the e-graph exposed.  Measured over the
  // 445 lowered guest modules (LLVM IR instructions after
  // thinlto-pre-link<O2>): one re-run 324655 -> 323666 (jpeg -20 %, regex
  // -5 %); iterating {eqsat, canonicalize, cse} to a fixed point (at most
  // 4 rounds) changes 4 modules further and adds 12 instructions; a second
  // fixed point after ring0-lower-library changes none.  So the re-run is
  // one round, not a loop (docs/SPEC.md 23.8).  ring0-kernel-abi runs after every pass
  // that creates functions (helpers, outlined parallel-loop bodies), so
  // they get its attributes too.  ring0-stack-lifetimes sees the final LLVM
  // functions, calls and allocas.  ring0-distinct-successors gives repeated
  // branch edges their forwarding blocks in a fixed order, so translation
  // to LLVM IR is reproducible.
  // The upstream passes that work function by function (canonicalize,
  // cse, the op-agnostic conversions) are nested in `any(...)`: the pass
  // manager runs them on every isolated top-level op (func.func, llvm.func,
  // llvm.mlir.global) concurrently on the context's thread pool, as the
  // ring0 passes do through ring0::forEachTopLevelOp.  Module-anchored
  // upstream passes (finalize-memref-to-llvm, convert-cf-to-llvm,
  // convert-func-to-llvm) create declarations or rewrite signatures across
  // the module and stay at module level.
  std::string pipeline = llvm::formatv(
      "ring0-contract,ring0-specialize,ring0-sparsify,ring0-lower-math,ring0-lower-span,ring0-lower-sync,"
      "any(convert-vector-to-scf{{full-unroll=true},expand-strided-metadata,"
      "lower-affine),ring0-loop-hints,any(convert-scf-to-cf),ring0-split-continuations,"
      "ring0-expand-work,"
      "ring0-insert-yield-checks,ring0-lower-layout{{defs={0}{1}},"
      "ring0-eqsat,any(canonicalize,cse),ring0-lower-native,ring0-lower-work,ring0-lower-library,"
      "ring0-kernel-abi,any(convert-math-to-llvm,convert-vector-to-llvm),finalize-memref-to-llvm,"
      "any(convert-arith-to-llvm,convert-ub-to-llvm),convert-cf-to-llvm,"
      "convert-func-to-llvm,ring0-keep-asm-uses,ring0-stack-lifetimes,"
      "any(reconcile-unrealized-casts),ring0-distinct-successors",
      defs, plan.empty() ? std::string() : " plan=" + plan.str());
  return parsePassPipeline(pipeline, pm, llvm::errs());
}

void ring0::registerPipelines() {
  PassPipelineRegistration<GuestLoweringOptions>(
      "ring0-guest-lowering",
      "Lower a guest module to the LLVM dialect (full ring0 pipeline)",
      [](OpPassManager &pm, const GuestLoweringOptions &options) {
        if (failed(ring0::buildGuestLowering(pm, options.defs, options.plan)))
          llvm::report_fatal_error("ring0-guest-lowering: invalid pipeline");
      });
}
