#ifndef RING0_PASSES
#define RING0_PASSES

include "mlir/Pass/PassBase.td"

def LowerNative : Pass<"ring0-lower-native", "::mlir::ModuleOp"> {
  let summary = "Lower native ops and entry attributes to LLVM dialect";
  let description = [{
    Port I/O, MSRs, control registers and barriers become
    LLVM intrinsics or compiler-owned inline assembly.  `native.boot_entry`,
    `native.ap_trampoline` and functions carrying `native.interrupt_entry`
    produce module-level code; context switching uses compiler-owned naked
    linkonce_odr functions.
  }];
  let dependentDialects = ["::mlir::LLVM::LLVMDialect"];
}
def LowerLayout : Pass<"ring0-lower-layout", "::mlir::ModuleOp"> {
  let summary = "Resolve layout struct/field/const references to byte offsets";
  let description = [{
    Loads every layout definition module in `defs`, computes each struct's
    layout in its representation (natural C layout by default; "auto"
    structs priced against the field access plan `plan`, written by
    `r0-gen layoutplan`) and lowers layout.addr/load/store/size/offset/
    constant to LLVM GEPs, loads, stores and constants.  Runs before
    ring0-lower-work.
  }];
  let options = [Option<"defs", "defs", "std::string", "",
                        "directory of layout definition modules">,
                 Option<"plan", "plan", "std::string", "",
                        "whole-program field access plan (r0-gen layoutplan)">];
  let dependentDialects = ["::mlir::LLVM::LLVMDialect",
                           "::ring0::layout::LayoutDialect"];
}
def LowerWork : Pass<"ring0-lower-work", "::mlir::ModuleOp"> {
  let summary = "Lower work ops to scheduler calls and coroutine suspension";
  let description = [{
    A parallel loop or reduction with constant bounds whose static work
    (trip count times the per-iteration cost) is at most `serial-budget`,
    and that is neither `blocking` nor given a `grain`, runs inline as a
    plain loop: no environment, task, group or wait, so it is also valid in a continuation (no frame is created for it).  Larger
    loops are outlined with LLVM parallel-loop metadata on the chunk loop.
    See compiler/lib/Conversion/LowerWork.cpp.
  }];
  let options = [Option<"serialBudget", "serial-budget", "int64_t", "4096",
                        "largest static work run inline instead of in "
                        "parallel (cost units, about ns)">];
  let statistics = [
    Statistic<"serialized", "serialized",
              "parallel loops and reductions run inline within the budget">
  ];
  let dependentDialects = ["::mlir::LLVM::LLVMDialect"];
}
def LowerSpan : Pass<"ring0-lower-span", "::mlir::ModuleOp"> {
  let summary = "Lower !io.sg span values to stack storage (no runtime calls)";
  let description = [{
    Runs before convert-scf-to-cf.  Each io.sg_new chain gets entry-block
    storage: one @sg when it holds exactly one element, otherwise N @sg and
    a count.  Every push site runs at most once per io.sg_new, so a chain
    with more push sites than N is an error and no push needs a capacity
    check.  See compiler/lib/Conversion/LowerSpan.cpp.
  }];
  let statistics = [
    Statistic<"single", "single-element", "spans lowered to one plain @sg">,
    Statistic<"bounded", "bounded", "spans lowered to an @sg array and a count">
  ];
  let dependentDialects = ["::mlir::LLVM::LLVMDialect",
                           "::mlir::arith::ArithDialect",
                           "::ring0::layout::LayoutDialect"];
}
def Specialize : Pass<"ring0-specialize", "::mlir::ModuleOp"> {
  let summary = "Copy functions per value of their static arguments";
  let description = [{
    Compile-time partial evaluation: an argument of a private func.func
    marked `ring0.static` must be an integer constant at every func.call;
    each distinct tuple of static values gets a copy of the function with
    those constants substituted and the arguments removed (`f.s<v>`),
    folded and with the branches they decide removed (scf.if,
    scf.index_switch, cf.cond_br, cf.switch, cf.br); calls in a copy are
    specialised in turn, and the general functions are deleted.  Runs
    first after ring0-contract.  See compiler/lib/Transforms/Specialize.cpp.
  }];
  let statistics = [
    Statistic<"numCopies", "copies", "specialised function copies made">
  ];
  let dependentDialects = ["::mlir::arith::ArithDialect",
                           "::mlir::cf::ControlFlowDialect",
                           "::mlir::func::FuncDialect",
                           "::mlir::scf::SCFDialect"];
}
def SplitContinuations : Pass<"ring0-split-continuations", "::mlir::ModuleOp"> {
  let summary = "Lower work.run: continuations whose frame is allocated at the first real suspension";
  let description = [{
    Each continuation run by `work.run` gets an inline clone (an ordinary
    function on the caller's stack that, at a suspension point which would
    suspend, stores its live values and executes `work.handoff`) and a
    resume form (a continuation entered at that point with those values).
    Runs after convert-scf-to-cf and before ring0-expand-work.  See
    compiler/lib/Conversion/SplitContinuations.cpp.
  }];
  let statistics = [
    Statistic<"numRuns", "runs", "work.run sites lowered">,
    Statistic<"numPoints", "points", "suspension points with a handoff">,
    Statistic<"numSpilled", "spilled",
              "values moved through the spill record">
  ];
  let dependentDialects = ["::mlir::LLVM::LLVMDialect",
                           "::mlir::arith::ArithDialect",
                           "::mlir::cf::ControlFlowDialect",
                           "::mlir::func::FuncDialect",
                           "::ring0::work::WorkDialect"];
}
def LowerSync : Pass<"ring0-lower-sync", "::mlir::ModuleOp"> {
  let summary = "Optimise and lower sync reclamation ops to the guest runtime";
  let description = [{
    Per function: protections whose source cannot hold a retirable object
    become plain loads (and their slot's clear goes), adjacent scopes and
    a clear followed by a re-protection of its slot coalesce, unused
    protections go, and crystal retirements are batched (adjacent ones in
    a block, and those of a loop through a stack buffer flushed when full
    and after the loop) into one `cr_retire` call; the rest lower to
    hp_* / cr_* calls.  Runs on structured control flow, before
    convert-scf-to-cf.  See compiler/lib/Conversion/LowerSync.cpp.
  }];
  let statistics = [
    Statistic<"elided", "elided", "protections lowered to plain loads">,
    Statistic<"coalesced", "coalesced", "clears, unused protections and release/acquire pairs removed">,
    Statistic<"batched", "batched", "crystal retirements batched (adjacent in a block or buffered in a loop)">
  ];
  let dependentDialects = ["::mlir::LLVM::LLVMDialect",
                           "::mlir::arith::ArithDialect",
                           "::mlir::scf::SCFDialect",
                           "::mlir::func::FuncDialect"];
}
def ExpandWork : Pass<"ring0-expand-work", "::mlir::ModuleOp"> {
  let summary = "Expand work.await, work.periodic and continuation library calls into primitive work ops";
  let description = [{
    Runs after convert-scf-to-cf and before ring0-lower-layout: deadlines
    become the guest deadline timer (`@wait_deadline` records in the
    frame), `work.wait` and `work.yield`; periodic loops become CFG loops
    over the monotonic clock; `algo.crc` / `algo.sort` in a continuation
    run the parallel library entry as a group child above the library's
    cutoff (`work.group_wait` suspends the frame) and the sequential
    kernel below it.  See compiler/lib/Conversion/ExpandWork.cpp.
  }];
  let dependentDialects = ["::mlir::LLVM::LLVMDialect",
                           "::mlir::arith::ArithDialect",
                           "::mlir::cf::ControlFlowDialect",
                           "::mlir::func::FuncDialect",
                           "::ring0::layout::LayoutDialect",
                           "::ring0::work::WorkDialect"];
}
def InsertYieldChecks : Pass<"ring0-insert-yield-checks", "::mlir::ModuleOp"> {
  let summary = "Insert work.yield_check into continuation loops without a scheduling point";
  let description = [{
    Continuations share their executor: a loop that never suspends keeps
    every other frame of the executor waiting (tasks are preempted by the
    tick instead).  Each natural loop of a continuation (a back edge to a
    dominating header) with no scheduling point gets a check at its header,
    every iteration when the loop calls a function, otherwise every K-th,
    K the power of two nearest `budget` / (static cost of one iteration).
    See compiler/lib/Transforms/YieldChecks.cpp.
  }];
  let options = [Option<"budget", "budget", "int64_t", "4096",
                        "static work between two checks (cost units)">];
  let statistics = [
    Statistic<"inserted", "inserted", "yield checks inserted">
  ];
  let dependentDialects = ["::ring0::work::WorkDialect"];
}
def LowerLibrary : Pass<"ring0-lower-library", "::mlir::ModuleOp"> {
  let summary = "Lower io, data, algo and render ops to guest library calls";
  let description = [{
    Each op becomes a call of the single guest implementation selected by
    its attributes (codec, CRC variant, digest, cipher, sort); virtqueue ops
    branch on their ring-layout operand.
  }];
  let dependentDialects = ["::mlir::LLVM::LLVMDialect"];
}
def Sparsify : Pass<"ring0-sparsify", "::mlir::ModuleOp"> {
  let summary = "Compile sparse tensor kernels to libc-free memref code";
  let description = [{
    A module that uses a type with a #sparse_tensor.encoding runs MLIR's
    sparsifier (Bik, Koanantakool, Shpeisman, Vasilache, Zheng and Kjolstad,
    "Compiler Support for Sparse Tensor Computations in MLIR", ACM TACO
    2022; the sparse iteration lattices of Kjolstad et al., "The Tensor
    Algebra Compiler", OOPSLA 2017) as the sparsification-and-bufferization
    mini-pipeline: One-Shot Bufferize with the sparse codegen path (direct
    code on the storage buffers, no sparse runtime library), then
    canonicalisation.  Other modules are not touched.  The guest has no
    malloc and no sparse runtime, so a kernel must take its sparse operands
    through sparse_tensor.assemble of caller buffers and write its result
    in place (bufferization.materialize_in_destination): a memref.alloc,
    realloc or dealloc left afterwards (malloc, free) or a memref.copy that
    is not between identity layouts (the runtime's memrefCopy) is an error.
  }];
  let dependentDialects = ["::mlir::bufferization::BufferizationDialect",
                           "::mlir::memref::MemRefDialect",
                           "::mlir::scf::SCFDialect",
                           "::mlir::sparse_tensor::SparseTensorDialect"];
}
def LowerMath : Pass<"ring0-lower-math", "::mlir::ModuleOp"> {
  let summary = "Lower math dialect functions to libm-free arithmetic";
  let description = [{
    Scalar f64 exp, exp2, log, log2, sin, cos and tanh become range
    reduction plus polynomial/rational approximation in arith (fdlibm and
    Cephes algorithms, sin/cos with exact Payne-Hanek reduction); f32 uses
    the upstream polynomial approximations and the remaining functions the
    upstream algebraic expansions onto these; floor and trunc go through
    integer conversion.  math.fma becomes
    llvm.intr.fmuladd.  approx dialect ops (f32 scalar or vector) become
    the shortest minimax polynomial of compiler/lib/Conversion/
    ApproxTables.inc whose measured error meets their `ulp` contract; a
    contract no table entry meets is an error.  Any math op left that would
    lower to a libm call is an error, so the guest never references libm.
  }];
  let dependentDialects = ["::mlir::LLVM::LLVMDialect",
                           "::mlir::arith::ArithDialect",
                           "::mlir::scf::SCFDialect",
                           "::mlir::math::MathDialect"];
}
def LoopHints : Pass<"ring0-loop-hints", "::mlir::ModuleOp"> {
  let summary = "Vectorizer width and interleave decisions for marked loops";
  let description = [{
    Every `scf.for` carrying the unit attribute `ring0.vectorize` gets an
    LLVM loop annotation (llvm.loop.vectorize.enable/width,
    llvm.loop.interleave.count) computed from its body: the width fills a
    256-bit vector register with the widest scalar the loop loads, stores
    or reduces, and a floating-point reduction is interleaved to cover the
    add latency.  An explicit width also lets LLVM's loop vectorizer
    reassociate the loop's floating-point reductions: the attribute is the
    author's consent to that.  Runs before convert-scf-to-cf, which moves
    the annotation onto the latch branch.  See
    compiler/lib/Transforms/LoopHints.cpp.
  }];
  let dependentDialects = ["::mlir::LLVM::LLVMDialect"];
}
def DistinctSuccessors : Pass<"ring0-distinct-successors", "::mlir::ModuleOp"> {
  let summary = "Forwarding blocks for repeated successors, in successor order";
  let description = [{
    A terminator branching to the same block twice with arguments gets a
    forwarding block per repeated edge, created in successor order, so
    mlir-translate (whose own legalization orders them by block address)
    emits the same IR on every run.  Runs last in ring0-guest-lowering.
    See compiler/lib/Transforms/DistinctSuccessors.cpp.
  }];
  let dependentDialects = ["::mlir::LLVM::LLVMDialect"];
}
def KeepAsmUses : Pass<"ring0-keep-asm-uses", "::mlir::ModuleOp"> {
  let summary = "Keep symbols named by native module assembly in @llvm.compiler.used";
  let description = [{
    Consumes the `ring0.asm_uses` module attribute written by
    ring0-lower-native.  Runs after convert-func-to-llvm.
  }];
  let dependentDialects = ["::mlir::LLVM::LLVMDialect"];
}
def KernelAbi : Pass<"ring0-kernel-abi", "::mlir::ModuleOp"> {
  let summary = "Apply the kernel code-generation ABI to every function";
  let description = [{
    Every function definition gets `noredzone`: interrupt stubs and the
    compiler-owned flag-saving sequences push below the stack pointer, so no
    code may keep live data there (spec 24.2).  Private `func.func`
    definitions get internal LLVM linkage so module-local helpers never
    collide when modules are linked.  A kernel stack sits above one
    unmapped 4 KiB guard page, so every definition gets
    `"probe-stack"="inline-asm"` (stack-clash protection: a frame larger
    than a page touches each page as it grows and faults on the guard
    instead of stepping over it) and `"ring0-max-frame"="<max-frame>"`, a
    hard budget per frame (by default half of the smallest kernel stack,
    the 16 KiB interrupt stacks) that the patched X86 backend
    (build/llvm-patches/0002) enforces; and `"frame-pointer"="all"`, so the
    panic report's stack walk finds every frame (an attribute, so LTO keeps
    it).  Runs after every pass that creates functions (ring0-lower-native,
    ring0-lower-work, ring0-lower-library) and before func-to-llvm, which
    carries `llvm.*` attributes over to the LLVM functions.
  }];
  let options = [Option<"maxFrame", "max-frame", "uint64_t", "8192",
                        "largest stack frame in bytes">];
  let dependentDialects = ["::mlir::LLVM::LLVMDialect"];
}
def EqSat : Pass<"ring0-eqsat", "::mlir::ModuleOp"> {
  let summary = "Equality saturation with effect-aware extraction, per block";
  let description = [{
    Builds an e-graph (egg: hash-consing, union-find, deferred rebuilding,
    constant-folding analysis) of the pure integer and address operations of
    every block, threads every memory-effect resource through its own state
    token so loads and other read-only operations are e-nodes over the
    state they read, saturates identity, commutativity, reassociation,
    strength-reduction, GEP-folding and store-to-load-forwarding rewrites
    (a store the registered alias analyses, LocalAliasAnalysis and
    ring0::AliasAnalysis, prove leaves a location alone is skipped), and
    extracts the cheapest term per operand of every kept operation.
    Effectful operations keep their place and order (eggcc's effect-safe
    extraction with a fixed state walk); loads are only reused, never moved.
    See compiler/lib/Transforms/EqSat.cpp.
  }];
  let statistics = [
    Statistic<"rewrites", "rewrites",
              "operands replaced by a cheaper or earlier equal value">
  ];
  let dependentDialects = ["::mlir::arith::ArithDialect",
                           "::mlir::LLVM::LLVMDialect"];
}
def StackLifetimes : Pass<"ring0-stack-lifetimes", "::mlir::ModuleOp"> {
  let summary = "Lifetime markers for every function's stack objects";
  let description = [{
    Infers non-capturing pointer parameters module-wide, computes the CFG
    liveness of every entry-block alloca whose address does not escape and
    brackets it with llvm.lifetime.start / llvm.lifetime.end, so SROA,
    CoroSplit and the backend's stack colouring see each object's range.
    See compiler/lib/Transforms/StackLifetimes.cpp.
  }];
  let statistics = [
    Statistic<"marked", "marked", "stack objects given lifetime markers">
  ];
  let dependentDialects = ["::mlir::LLVM::LLVMDialect"];
}
def Contract : Pass<"ring0-contract", "::mlir::ModuleOp"> {
  let summary = "Check target triple/data layout; forbid authored asm and casts";
  let description = [{
    Run on guest sources before lowering.  Rejects `llvm.inline_asm` and
    `llvm.module_asm` in authored code (machine code comes only from native
    lowering) and `builtin.unrealized_conversion_cast` (function addresses
    come from `work.fn_addr`).  Sets the freestanding x86-64 triple and the
    kernel data layout (ring0/Target.h) on modules that do not name them and
    rejects any other target.
  }];
}

#endif
