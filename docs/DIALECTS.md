# ring0 dialects and guest module API

[Build pipeline](#build-pipeline) · [Passes](#passes) · [Generated inputs](#generated-inputs-and-abi-checks) · [Guest APIs](#guest-module-api-by-directory)

[`layout`](#layout--named-records-and-shared-constants) · [`native`](#native--privileged-x86-64-machine-operations) · [`work`](#work--tasks-continuations-waitwake-per-cpu-state) · [`io`](#io--virtqueues) · [`data`](#data--store-commits-and-extent-codecs) · [`algo`](#algo--checksums-digests-aead-sorting-and-media) · [`approx`](#approx--elementary-functions-with-accuracy-contracts) · [`sync`](#sync--reclamation-scopes-protections-and-retirement) · [`render`](#render--tiles-and-blits)

The guest uses upstream MLIR dialects and nine ring0 dialects defined in
`compiler/include/ring0/`. `r0-opt` registers these dialects, their passes
and the ring0 extension to the Transform dialect. The tables below use
`ptr` for `!llvm.ptr`; operation forms are schematic, with optional groups
in brackets or marked `?`. For background see the [specification](SPEC.md).

When an operation calls the runtime, `compiler/lib/Conversion/Common.h`
uses a matching local `func.func` declaration or definition directly;
otherwise it uses or declares an `llvm.func`. A mismatched signature is a
compile error. `r0-gen abi` checks symbols across modules.

## Build pipeline

`build/build.sh` generates inputs, then `lower_sets` passes the union of
requested image sources to `r0-lower`. It lowers shared modules once, using
a common MLIR context, thread pool and layout definitions. Outputs are
cached by content under `build/out/cache/` by default. Modules marked
`ring0.schedule` first run their Transform schedule (for example `audio`
in `guest/media/audio.mlir` or `gemm` in `guest/media/iir.mlir`).

`ring0::buildGuestLowering` in `compiler/lib/Conversion/Pipeline.cpp` builds
this pipeline, also registered as `ring0-guest-lowering` in `r0-opt`.
`any(...)` nests passes on isolated top-level operations, which can run in
parallel. The build supplies both `defs` and `plan`; `plan` is optional.

```text
ring0-contract,ring0-specialize,ring0-sparsify,ring0-lower-math,
ring0-lower-span,ring0-lower-sync,
any(convert-vector-to-scf{full-unroll=true},expand-strided-metadata,lower-affine),
ring0-loop-hints,any(convert-scf-to-cf),ring0-split-continuations,
ring0-expand-work,ring0-insert-yield-checks,
ring0-lower-layout{defs=guest/layout plan=build/out/gen/layout.plan},
ring0-eqsat,any(canonicalize,cse),ring0-lower-native,ring0-lower-work,
ring0-lower-library,ring0-kernel-abi,
any(convert-math-to-llvm,convert-vector-to-llvm),finalize-memref-to-llvm,
any(convert-arith-to-llvm,convert-ub-to-llvm),convert-cf-to-llvm,
convert-func-to-llvm,ring0-keep-asm-uses,ring0-stack-lifetimes,
any(reconcile-unrealized-casts),ring0-distinct-successors
```

Span and reclamation rewrites need structured control flow. Splitting
`work.run` needs a flat CFG but must still recognise `work.await` as one op.
Yield checks then see expanded loops, and layout lowering resolves fields
introduced by the expansions. The ABI pass also covers outlined helpers.

`r0-lower` translates to LLVM IR and runs `thinlto-pre-link<O2>` in process.
The build checks each image's ABI against `build/linker.ld` and runs LLVM
lint on shards of the lowered modules alongside the links. `ld.lld` links
x86-64 and x86-64-v3 variants separately with the kernel code model,
ThinLTO at O2, safe identical-code folding and hot/cold splitting. Each
link reserves `.ksyms`; `r0-gen ksyms` reads the linked symbols and
`llvm-objcopy` fills the section without relinking. `build/fatelf.py` merges
the variants. The PVH boot code selects the variant at startup.

## Passes

| Pass | Effect |
|---|---|
| `ring0-contract` | Supplies the `x86_64-unknown-none` triple and kernel data layout if absent, rejects conflicting values, authored assembly and `builtin.unrealized_conversion_cast` (use `work.fn_addr`), and records the source path as `ring0.source` when available. Outside `guest/sched/` and `guest/core/`, use `work.spawn`, `work.join`, `work.wait`, `work.wake` rather than direct calls to `sched_spawn`, `sched_join`, `wait_block`, `wait_wake`. The same directory rule applies under `guest/test/`. |
| `ring0-specialize` | (`compiler/lib/Transforms/Specialize.cpp`) Compile-time partial evaluation: an argument of a private `func.func` marked `ring0.static` must be an integer constant at every `func.call`; each distinct tuple of static values gets a copy such as `f.s1_2` with the constants substituted and the arguments removed, folded, with the branches they decide removed (`scf.if`, `scf.index_switch`, `cf.cond_br`, `cf.switch`, `cf.br` merging); calls in a copy are specialised in turn and the general functions deleted.  Errors: static arguments on a public or bodiless function or of non-integer type, a non-constant static value, any use other than `func.call`.  Guest use: the CPU canvas's blend-mode loops (`guest/render/canvas.mlir`). |
| `ring0-kernel-abi` | Gives every function definition `noredzone` (interrupt stubs and flag-saving sequences push below RSP, spec 24.2), `nounwind` (nothing unwinds: no CFI, no `.eh_frame`), `"probe-stack"="inline-asm"` (a frame over a page touches every page, so it faults on the stack's guard page), `"ring0-max-frame"="8192"` (the frame budget the patched backend enforces, `build/llvm-patches/0002-x86-ring0-frame-limit-pass.patch`) and `"frame-pointer"="all"` (the panic report's stack walk), and private `func.func` definitions internal linkage, so module-local helpers never collide at link time. |
| `ring0-sparsify` | Modules that use a `#sparse_tensor.encoding` type run MLIR's sparsifier (`sparsification-and-bufferization`: One-Shot Bufferize plus the direct codegen path, no sparse runtime library) and canonicalisation (`compiler/lib/Conversion/Sparsify.cpp`); other modules are untouched.  A `memref.alloc`/`realloc`/`dealloc` left afterwards (the guest has no malloc) or a `memref.copy` between non-identity layouts (the runtime's `memrefCopy`) is an error, so kernels assemble their sparse operands from caller buffers (`sparse_tensor.assemble`) and write results in place (`bufferization.materialize_in_destination`).  Guest use: `guest/media/sparsefir.mlir`. |
| `ring0-lower-math` | Lowers `math` ops without libm: f64 exp, exp2, log, log2, sin, cos, tanh by range reduction and polynomial/rational approximation (fdlibm and Cephes algorithms, Payne-Hanek reduction for sin/cos), on scalars and 1-D vectors of f64 with the same code and coefficients (vector sin/cos lane by lane); `fastmath<afn>` on f64 exp, exp2, log, log2 selects division-free approximations with stated bounds (log2 absolute error <= 1.4e-8, exp2 relative error <= 6e-11); f32/f16/bf16 by the upstream polynomial approximations, the remaining functions by the upstream algebraic expansions onto these; `math.fma` becomes `llvm.intr.fmuladd`.  `approx` ops become the shortest table polynomial that meets their contract (below).  A math op that would still need a libm call is an error. |
| `ring0-lower-layout` | Loads the definition modules in `defs` (`guest/layout`), selects record representations, resolves field references to byte offsets with guaranteed alignments and constructs `layout.view` descriptors; diagnoses unknown names, type mismatches and index misuse, and rejects layout definitions outside `defs`. |
| `ring0-loop-hints` | Gives every `scf.for` marked `ring0.vectorize` an LLVM loop annotation (`compiler/lib/Transforms/LoopHints.cpp`): vectorize width = 256 bits over the widest scalar the body loads, stores or reduces; interleave 8 for a floating-point reduction (FP add latency 4 x 2 ports).  The explicit width also lets LLVM reassociate the reduction (the mark is the author's consent).  Errors: a non-unit mark, a body with vector values, a body without scalar memory accesses or reductions.  Guest use: `flacenc`'s autocorrelation `dot64`. |
| `ring0-distinct-successors` | (`compiler/lib/Transforms/DistinctSuccessors.cpp`, last) A terminator that branches to one block twice with arguments gets a forwarding block per repeated edge, created in successor order right after its block.  mlir-translate would create them itself, ordered by block address, so the same module translated twice could differ (block order, numbering and the CFG hash IR PGO matches profiles by); with this pass translation is reproducible. |
| `ring0-keep-asm-uses` | Turns the symbols `ring0-lower-native` records as named by module assembly (interrupt handlers, `r0_xsave_kind`, `r0_xsavec_size`, the boot kernel and AP entry) into `@llvm.compiler.used`, so no IR pass deletes them. |
| `ring0-stack-lifetimes` | (`compiler/lib/Transforms/StackLifetimes.cpp`, after convert-func-to-llvm) infers the non-capturing pointer parameters of the module's functions (sparse fixpoint over the call graph) and brackets every entry-block alloca whose address does not escape with `llvm.intr.lifetime.start` / `llvm.intr.lifetime.end` from its CFG liveness (live where reached from a use and reaching a use; markers only at points no use reaches, covering every use on every path), so SROA, CoroSplit and the backend's stack colouring see each object's range.  Statistic `marked`. |
| `ring0-eqsat` | (`compiler/lib/Transforms/EqSat.cpp`) per-block equality saturation of integer and address operations with one state token per effect resource: identities, reassociation, strength reduction, GEP folding, redundant-load elimination and store-to-load forwarding; a load skips a store to a disjoint constant field range, a distinct global or alloca, or a location the registered alias analyses (`mlir::AliasAnalysis` with `LocalAliasAnalysis` and `ring0::AliasAnalysis`, `compiler/lib/Analysis/AliasAnalysis.cpp`: allocas never alias parameters, nothing writes a constant global) prove the store leaves alone.  Effectful operations keep their order. |
| `ring0-lower-native` | Lowers `native` ops to LLVM intrinsics or compiler-owned inline assembly with instruction-specific register constraints and clobbers, and turns `native.boot_entry`, `native.ap_trampoline` and the `native.interrupt_entry` attribute into module-level assembly. |
| `ring0-lower-work` | Lowers `work` ops to scheduler calls and `work.continuation` functions to LLVM switched-resume coroutines. |
| `ring0-lower-library` | Library lowerings (`compiler/lib/Conversion/LowerLibrary.cpp`) of `io`, `data`, `algo` and `render`: selects guest implementations by attribute, dispatches split/packed queues, emits barriers and raw copies, and derives frame-graph dependencies. |
| `ring0-lower-span` | (`compiler/lib/Conversion/LowerSpan.cpp`, before scf-to-cf) `!io.sg<N>` spans to entry-block stack storage, entirely inline (no runtime function): a direct chain with one push followed only by reads is one plain @sg (pointer + len, no count); any other is N @sg plus a count.  A push may sit only in `scf.if` branches below the value it consumes, never in a loop, so each push site runs at most once and a chain with more push sites than N is rejected: the capacity is proven, with no run-time check and no heap. |
| `ring0-split-continuations` | (`compiler/lib/Conversion/SplitContinuations.cpp`, after scf-to-cf) each continuation named by `work.run` gets an inline clone `@F__run_<class>` (the body on the caller's stack; at a suspension point that would suspend it stores the values that dominate the point into a stack record and executes `work.handoff`, otherwise it takes the point's result directly: `wait_signalled`/`wait_value`) and a resume form `@F__resume(spill, point)` (a continuation whose entry copies the record into a frame-resident area and switches to the point; values crossing blocks are demoted to that area's 8-byte slots and promoted again by SROA, operand-free pure definitions are rematerialised).  `work.run` becomes a call of the inline clone; the original continuation stays only while `work.start` names it.  Errors: `work.run` in a continuation, a stack allocation in the continuation, a crossing value without a slot type. |
| `ring0-lower-sync` | (`compiler/lib/Conversion/LowerSync.cpp`, before scf-to-cf) optimises and lowers the `sync` reclamation ops (below): protections whose source cannot hold a retirable pointer (a constant global, or a non-escaping stack slot that only holds static or stack addresses) become plain loads, adjacent release/acquire scopes merge, unused protections and a clear directly before a re-protection of its slot go, crystal retirements in a loop (through a 16-entry stack buffer) or adjacent in a block are sent with one `cr_retire`; the rest become `hp_*` / `cr_*` calls. |
| `ring0-expand-work` | (`compiler/lib/Conversion/ExpandWork.cpp`, after scf-to-cf) `work.await` into the deadline timer (`wait_deadline_arm`, `wait_deadline_disarm`), `work.wait` and a yielding poll fallback; `work.periodic` into a CFG loop on an absolute grid (`sleep_ns` in a task, a deadline await in a continuation). Expands CRC, BLAKE3 and sorting in continuations into inline sequential kernels or child tasks (see `algo`). |
| `ring0-insert-yield-checks` | (`compiler/lib/Transforms/YieldChecks.cpp`) a `work.yield_check` at the header of every natural loop of a continuation without a scheduling point (`ring0::SchedulingOpInterface`): every iteration when the loop calls, else every K-th (K ~ budget / static cost, power of two, <= 1024). |

## Generated inputs and ABI checks

`r0-gen` (`compiler/tools/r0-gen/`) writes generated inputs under
`build/out/gen/` in the default build. `layoutplan` analyses production
sources (excluding `guest/test/`) so both images agree on field offsets.
`fft` emits plans for the sizes requested by `build/build.sh`, `profdump`
emits profile support, and `spirv` processes the compositor and text-colour
shaders in `guest/render/shaders/` separately from the CPU pipeline.
Other generators include
`tables` (CRC-32C and CRC-32/IEEE slicing-by-8 tables, IMA ADPCM tables,
the canvas's sRGB decode and encode tables; zstd's code baselines and the
FSE decoding tables of its predefined distributions, `@ZSTD_PREDEF_LL/OF/ML`,
which `zstd_decode` points at for Predefined mode; the
transmit header templates `@IP4_HDR_T` and `@IP4_RA_HDR_T` with their
precomputed one's-complement sums and the 8 TCP SYN option layouts
`@TCP_SYN_OPT_T`; the text renderer's TrueType fonts as `@FONT_TTF_<i>` byte
tables in font id order (`guest/layout/text.mlir` `@FONT_*`) and their glyph-index table `@FONT_CMAP_S1/S2/S3`,
every font's cmap evaluated for every code point as one three-stage table
keyed font << 21 | cp, so `font_glyph_index` is three loads),
`dnsblock` (the resolver blocklist `guest/net/dns_blocklist.txt`: an Xor8
filter over reversed-name FNV-1a keys plus the key and name tables in
Eytzinger order),
`sdf` (static schedule of `guest/media/audio.sdf`), `mph` (shell command
table and perfect hash from `guest/apps/commands.txt`), `tests` (the test
registry), `certs` (X.509 trust store from a PEM bundle), `ucd` (Unicode
property tables, canonical decompositions and primary composites from the
UCD files in `guest/lib/text/ucd/` with the record layout
`guest/layout/ucd.mlir`) and `ucdtest` (the Unicode conformance
vectors, test image only).
`r0-gen abi --lds build/linker.ld` checks declarations against definitions
in each image (`--set`). A zero-length array declaration may match a
sized array of the same element type. Multiple definitions require compatible
linkonce or weak linkage and matching types. LLVM intrinsics, assembly
labels, linker assignments and generated section bounds need no IR body.
`--unused DIR` instead reports public symbols defined outside the selected
directories with no references from outside them, counting a source shared
by both images once.

## Transform extension — `transform.ring0.*`

Schedule operations registered with the Transform dialect
(`compiler/include/ring0/TransformOps/TransformOps.td`,
`compiler/lib/Transforms/TransformOps.cpp`), used by
`compiler/transforms/gemm.mlir`:

| Op | Operands -> results | Semantics |
|---|---|---|
| `transform.ring0.pack_panels %mm in %bands workspace(n) size_fn(@f)` | matmul handle, band-loop handle -> copies | Packs the A block and B panel of each cache-blocked `linalg.matmul` (inside a normalised 1-D `scf.forall` of row bands from `%bands`) with `linalg.copy` into contiguous row-major buffers in the band's region of the workspace argument `n` (`memref<?xT>`), right after the subviews they copy (so A once per k block, B once per (k, j) block after LICM); defines `@f(M, N, K) -> i64` = ceil(M/TM) (min(M,TM) min(K,TK) + min(K,TK) min(N,TN)) from the tiles' constant bounds (a private declaration of `@f` gets the body).  Silenceable errors: not a buffer matmul, not in a band of `%bands`, bad workspace type, no constant tile bound, operands not 2-D subviews from above the band. |
| `transform.ring0.tiles_to_tasks %forall` | `scf.forall` handle -> `work.parallel_for` handle | A 1-D `scf.forall` from 0 step 1 without outputs becomes `work.parallel_for 0 to n grain 1` with the body moved in (the tile index as `index`).  Definite error in a continuation or with `work` ops in the body. |
| `transform.ring0.choose_queue %pfor` | `work.parallel_for` handle | Sets each loop's `class` from its function's `ring0.latency` (`"interactive"`, `"io"`, `"batch"`); unmarked functions keep the runtime's choice.  Definite error on another value. |
| `transform.ring0.outline_cold %if` | `scf.if` handle -> functions, calls | Outlines each then-region into a private `<fn>__cold<k>` with `llvm.passthrough = ["cold", "noinline"]` (constants cloned, other values as arguments, results returned).  Definite error in a continuation or with `work` ops in the region. |

PDL constraint `ring0_cold_region(op)`: `op` is an `scf.if` marked
`ring0.cold` whose then-region is outlinable; the `gemm` schedule matches
cold regions with `transform.with_pdl_patterns` + `pdl.pattern` over
`scf.if {ring0.cold}` and this constraint, then outlines them.

## `layout` — named records and shared constants

Definition modules in `guest/layout/` hold only `layout.struct` and
`layout.const`; they are inputs of `ring0-lower-layout`, not lowered.

```mlir
layout.const @SLOTS = 16
layout.struct @other {
  layout.field @value : i64
}
layout.struct @rec align 64 expect_size 128 {
  layout.field @lock : i64
  layout.field @owner : !llvm.ptr
  layout.field @slots : i32 count @SLOTS     // inline array
  layout.field @inner : @other                  // nested struct
}
```

| Op | Operands -> results | Meaning |
|---|---|---|
| `layout.addr %p, @S::@f[%i]? : T` | `!llvm.ptr<as>`, `i64`? -> same pointer type | field (element) address |
| `layout.load %p, @S::@f[%i]? (atomic ord)? : T -> V` | | load with the guaranteed field alignment |
| `layout.store %v, %p, @S::@f[%i]? (atomic ord)? : V, T` | | store with the guaranteed field alignment |
| `layout.size @S` | -> `i64` | struct size |
| `layout.offset @S::@f` | -> `i64` | field offset |
| `layout.constant @C` | -> `i64` | value of `layout.const` |

Fields may be `i8`, `i16`, `i32`, `i64`, `f32`, `f64`, `!llvm.ptr` or a
nested record. An inline array's `count` is a literal or a named constant.
`align` raises the record alignment to a power of two; the final size is
rounded up to this alignment and checked against `expect_size` if present.

| Representation after the record name | Placement |
|---|---|
| `repr "natural"` (default) | Declaration order, each field naturally aligned, record alignment at least the largest field alignment. |
| `repr "reordered"` | Decreasing alignment, retaining natural field alignment. |
| `repr "packed"` | No inter-field padding; record alignment defaults to one. Under-aligned atomic accesses are rejected. |
| `repr "auto"` | Compare natural and reordered layouts. A plan adds hot-first, access-weight-per-byte and packed candidates, pricing access frequency, cache lines and misalignment. Atomic and address-taken fields must remain aligned. `expect_size` pins layout, including nested automatic records. |

`layout.view %p sizes(%n) strides(%one) : memref<?xf32>`
builds a zero-offset descriptor over existing storage, without allocation.
Supply one `i64` size and stride per dimension, in elements.

When a field access uses a global's address directly or through a private
accessor returning that address, the global must fit the entire record,
including padding, even if the accessed field fits. Lowering checks known
sizes of scalar and array definitions, not declarations, replaceable
symbols or pointers loaded from globals.

Layout accesses carry no type-based alias metadata (no `!tbaa`, as Linux
builds with `-fno-strict-aliasing`): the guest's own allocators (slab,
magazines, arenas), which ThinLTO inlines into their callers, hand the
same bytes to records of different structs, and struct-path TBAA would let
LLVM move a store through the new record's field above a load through the
old one (the allocator's free-list accesses between them touch other
bytes, so nothing else orders them).  Alias facts come from LLVM's own
analyses and `ring0-eqsat`'s field disjointness.

## `native` — privileged x86-64 machine operations

`compiler/include/ring0/Native/NativeOps.td` distinguishes ordered operations
(interrupt control, fences, MSRs, control registers and descriptor tables)
from operations on specific resources. Port and MMIO reads may change the
device state; writes may also cause the device to read memory. TSC and
entropy reads update their own resources. `native.cpuid` reads CPUID state;
`xsetbv`, `cr_write` and `wrmsr` write it. Thus `ring0-eqsat` can merge
identical CPUID queries across ordinary memory accesses, but not across a
change to that state. `native.udiv128` and `native.value_barrier` have no
memory effects. Assembly belongs to `compiler/lib/Conversion/LowerNative.cpp`;
several instructions use the patched backend's `llvm.x86.ring0.*` intrinsics.

| Op | Operands -> results | Semantics | Lowering |
|---|---|---|---|
| `native.inb` | `i16 port` -> `i8` | port input | `inb %dx, %al` |
| `native.outb` / `native.outw` / `native.outl` | `i16 port, iN value` | port output | `outb %al, %dx` / `outw %ax, %dx` / `outl %eax, %dx` |
| `native.mmio_load %addr : iN` | `ptr addr` -> `iN` | device register load (memory type comes from the mapping) | one `mov (r), r` as side-effecting inline assembly with a memory clobber (never a volatile `llvm.load`: instruction selection could fold it into a VEX-encoded instruction, which KVM cannot emulate on a trapped access) |
| `native.mmio_store %addr, %value : iN` | `ptr addr, iN value` | device register store | one `mov r, (r)`, likewise |
| `native.fence <kind>` | `compiler`, `full`, `load`, `store` | memory barrier | `fence syncscope("singlethread") seq_cst` / `mfence` / `lfence` / `sfence` |
| `native.cpuid` | `i32 leaf, i32 subleaf` -> `i32 eax, ebx, ecx, edx` | CPU identification | `cpuid` |
| `native.rdmsr` / `native.wrmsr` | `i32 msr` -> `i64` / `i32 msr, i64 value` | model-specific registers | `rdmsr` / `wrmsr` (EDX:EAX split and joined) |
| `native.rdtsc` | -> `i64` | time-stamp counter | `llvm.x86.rdtsc` |
| `native.xsetbv` | `i32 index, i64 value` | write an extended control register (XCR0) | `xsetbv` |
| `native.rdseed` | -> `i64 value, i1 ok` | hardware seed; `ok` false when the source is busy | `rdseed; setc` |
| `native.udiv128 %hi, %lo by %d` | `i64, i64, i64` -> `i64 q, i64 r` | (hi:lo) / d and remainder; the caller guarantees hi < d (else #DE); no memory effect, not speculatable (an `i128` udiv would call `__udivti3`, which the guest does not link) | `divq` (RDX:RAX by r64) |
| `native.value_barrier %x : iN` | `iN` (i8/i16/i32/i64) -> same | identity opaque to the optimiser, used to preserve mask operations (BoringSSL’s value barrier) | empty inline assembly `"=r,0"`, no side effect, no memory clobber: no instruction |
| `native.cli` / `native.sti` / `native.hlt` / `native.pause` | none | interrupt flag, halt, spin hint | the instruction |
| `native.sti_hlt` | none | enable interrupts and halt in the STI shadow (no lost wake-up) | `sti; hlt` |
| `native.save_flags` | -> `i64` | read RFLAGS | `pushfq; popq` |
| `native.irq_save` | -> `i64` | read RFLAGS, then disable interrupts | `pushfq; popq; cli` |
| `native.irq_restore` | `i64 flags` | enable interrupts only when IF (bit 9) is set in `flags` | `btq $9; jnc; sti`, inline |
| `native.lgdt` / `native.lidt` | `ptr desc` | load descriptor table register | `lgdt (r)` / `lidt (r)` |
| `native.ltr` | `i16 selector` | load task register | `ltr` |
| `native.reload_segments` | `i16 code, i16 data` | reload CS (far return), DS, ES, SS; FS/GS untouched (GS_BASE holds the per-CPU block) | `movw` to DS/ES/SS, `pushq; lretq` |
| `native.cr_read <reg>` | reg in {0,2,3,4,8} -> `i64` | read a control register | `movq %crN, r` |
| `native.cr_write <reg>, %value` | reg in {0,3,4,8}, `i64` | write a control register | `movq r, %crN` |
| `native.invlpg` | `ptr addr` | invalidate one TLB entry | `invlpg` |
| `native.clwb` | `ptr addr` | write back one cache line (persistent memory) | `clwb` |
| `native.clflush` | `ptr addr` | write back and invalidate one cache line (tables read by a non-snooping IOMMU) | `clflush` |
| `native.rep_movsb` | `ptr dst, ptr src, i64 n` | copy `n` bytes upward with the fast-string instruction (ERMS/FSRM; no overlapping destination above the source) | `rep movsb` (rdi, rsi, rcx consumed) |
| `native.rep_stosb` | `ptr dst, i8 value, i64 n` | store `value` `n` times | `rep stosb` (rdi, rcx consumed) |
| `native.context_switch` | `ptr from, ptr to` | save rsp, rbx, rbp, r12-r15 at `from` (56-byte context `[rsp, rbx, rbp, r12, r13, r14, r15]`), resume the thread saved at `to`; returns when switched back to | call of the naked `linkonce_odr` helper `__r0_context_switch` |
| `native.context_init` | `ptr ctx, ptr stack_top, ptr entry, i64 arg` | prepare a context that starts `entry(arg)` on `stack_top` with SysV alignment | stores into the context; the first switch returns into the naked helper `__r0_task_start` (`movq %r13, %rdi; callq *%r12; ud2`) |
| `native.boot_entry @kernel stack N` | symbol, positive multiple of 16 | Xen PVH ELF note and 32-bit `pvh_entry`: 4 GiB 2 MiB-page identity map, boot GDT, long mode, `kernel(start_info)` on an N-byte stack | module assembly |
| `native.ap_trampoline @entry at B` | symbol, page-aligned base below 0xF000 | 16-bit SIPI trampoline copied to B; the BSP stores CR3 at B+0x7F0 and each AP's stack top at B+0x800+8*(initial xAPIC id); every AP may run it at once and calls `entry()` in long mode on its own stack | module assembly (`ap_trampoline` .. `ap_trampoline_end`) |

Function attribute `native.interrupt_entry = [{first, last, ist}, ...]` on a
public handler of type `(!llvm.ptr frame, i64 vector) -> ()` generates one
stub per vector (no vector may appear twice in a module): push a zero error
code when the CPU does not (it does for vectors 8, 10-14, 17, 21, 29, 30),
save every general register, then rbp as the frame pointer, save the
interrupted extended state into a 64-byte aligned area of `r0_xsavec_size`
bytes on the stack (XSAVEC, compacted with the init optimisation, when
`r0_xsave_kind` is 2, else XSAVE; never XSAVEOPT, whose modified
optimisation trusts stack memory the interrupted code reuses; both from
`guest/core/xstate.mlir`), call the handler with the frame (`r15 r14 r13 r12 rbx
r11 r10 r9 r8 rdi rsi rdx rcx rax error rip cs rflags rsp ss`; the
interrupted rbp just below it) and the vector, XRSTOR, restore and `iretq`.  Each stub gets
a `{vector, stub, ist}` descriptor in section `r0_isr`, from which
`guest/core/idt.mlir` builds the IDT.

## `work` — tasks, continuations, wait/wake, per-CPU state

Two kinds of concurrent activity exist (spec 4, 23.5):

- **Stackful tasks** (`guest/sched/task.mlir`) have 64 KiB stacks and are
  scheduled by EEVDF (interactive, I/O, batch classes) and EDF/CBS
  (deadline, started with `sched_spawn_deadline`, not through `work`).
- **Continuations** (`guest/sched/continuation.mlir`): a `func.func` with the
  unit attribute `work.continuation` and type `(!llvm.ptr) -> ()`.  It is
  lowered to an LLVM switched-resume coroutine; its ramp
  `(!llvm.ptr) -> !llvm.ptr` allocates the frame with `work_frame_alloc`
  (returning null when that fails) and suspends before the body runs.
  `work.wait`, `work.group_wait` and `work.yield` can suspend; the
  return is the final suspension; LLVM's CoroSplit computes suspension
  liveness and keeps only values live across a suspension in the frame.
  A continuation may be referenced only by `work.start` and `work.run`
  (and its resume form only by `work.handoff`), may not contain
  blocking work ops such as `work.join` (they would block its executor), and a declaration of a
  continuation defined in another module is retyped to the ramp as well.

Continuation runtime design.  Frames run on executors: one per (CPU, class),
created on first use, each an ordinary stackful task of that class that
resumes the frames queued on it in FIFO order (`work.resume`), destroys the
finished ones (`work.is_done`, `work.destroy`) and sleeps on a wait object
when its queue is empty.  A ready I/O or batch frame is published on the
scheduler's work-stealing deque of the CPU that readied it, so an idle CPU
can steal it onto its own executor; interactive frames stay with the
executor they last ran on.  A frame is the coroutine frame preceded by a
48-byte `@frame_hdr` (`guest/layout/task.mlir`): queue link, control word
(`executor | class << 2 | state`), intrusive waiter and job reference. A
resume charges the creating job. The states are idle, queued, running and
notified. A wake between `wait_register` and suspension changes running to
notified; the executor requeues that frame only after the resume returns,
so two CPUs cannot resume it concurrently. `wait_wake` distinguishes a
frame from a task by bit 0 of the waiter's `who` field. The wait object
itself is 32 bytes; total continuation storage depends on live values.

| Op | Operands -> results | Semantics | Lowering |
|---|---|---|---|
| `work.spawn @fn(%arg) <class>` | `ptr arg`, class `interactive`/`io`/`batch` -> `ptr task` | start `fn: (!llvm.ptr) -> i64` as a stackful task from this CPU (I/O and batch tasks go onto its work-stealing deque, interactive ones onto its run queue); null when memory runs out; join the handle once or detach it with `sched_detach` | `sched_spawn(ptr fn, ptr arg, i32 class) -> ptr` |
| `work.spawn @fn(%arg) <class> on %cpu` | `ptr arg`, class, `i64 cpu` -> `ptr task` | as above, pinned to CPU `cpu`: queued directly and excluded from stealing and balancing while online. An offline target returns null; offlining can unpin existing tasks. An out-of-range CPU panics | `sched_spawn_on(ptr fn, ptr arg, i32 class, i64 cpu) -> ptr` |
| `work.spawn @fn(%arg) <class> near %cpu` | `ptr arg`, class, `i64 cpu` -> `ptr task` | as above, preferring CPU `cpu`: queue there on spawn and wake if online, with fallback if offline; an idle CPU may steal the task. An out-of-range CPU panics. `on` and `near` are exclusive | `sched_spawn_near(ptr fn, ptr arg, i32 class, i64 cpu) -> ptr` |
| `work.start @fn(%arg) <class>` | `ptr arg`, class -> `i1 started` | start continuation `fn` detached from this CPU for `class` (an I/O or batch frame onto its deque, an interactive one onto its executor); false when memory runs out; `arg` must outlive its use by the body | `sched_spawn_continuation(ptr ramp, ptr arg, i32 class) -> i1` |
| `work.run @fn(%arg) <class>` | `ptr arg`, class | run on the calling task, handing off at a potential suspension (`wait` and `await` can bypass handoff when already signalled). Later resumptions use the class executor; if frame allocation fails, the task performs the operation itself. Stackful callers only; `arg` must remain valid across resumptions | `ring0-split-continuations`: a call of `@fn__run_<class>(arg)` |
| `work.handoff @fn(%spill, %point) <class>` | `ptr spill, i64 point`, class -> `i1 entered` | (created by `ring0-split-continuations`) allocate the frame of resume form `fn`, copy the live values from `spill`, enter at suspension `point` and run on this task until it suspends; false, with nothing run, when out of memory | `work_frame_enter(ptr ramp, ptr spill, i64 point, i32 class) -> i1` |
| `work.join %task` | `ptr` -> `i64` | wait for a spawned task, release it, return its result; an unpinned joiner can hand off directly to its child if still newest on this CPU’s deque | `sched_join(ptr) -> i64` |
| `work.wait %obj` | `ptr` -> `i64` | wait until the wait object is signalled; returns its value | task: `wait_block(ptr) -> i64`; continuation: `coro.save`, `wait_register(ptr obj, ptr frame) -> i1` (true = already signalled, no suspension), `coro.suspend`, then `wait_value(ptr) -> i64` |
| `work.wake %obj, %v` | `ptr, i64` | signal a wait object with `v`, waking every task and continuation waiting on it | `wait_wake(ptr, i64)` |
| `work.yield` | none | let other runnable work go first | task: `sched_yield()`; continuation: `coro.save`, `work_frame_ready(ptr frame)` (requeue at the tail of its executor), `coro.suspend` |
| `work.group_new` | -> `ptr group` | create a fork/join group; null selects sequential execution | `work_group_new() -> ptr` |
| `work.group_spawn %g, @fn(%arg) <class>` | `ptr group, ptr arg`, class | run `fn(arg) -> i64` as a detached child, discarding its result; run inline for a null group or failed spawn | `work_group_spawn(ptr group, ptr fn, ptr arg, i32 class)` |
| `work.group_wait %g` | `ptr group` | seal the group, wait for all children and release it; immediate for null | task: `work_group_wait(ptr)`; continuation: `work_group_seal`, register on `work_group_waitobj` if needed, suspend if registered, then `work_group_free` |
| `work.percpu_ref @percpu::@f` | -> `ptr` | address of field `f` of the current CPU's per-CPU block (base stored at gs:0); a memory read, so it is not reused across a scheduling point | `ring0-lower-layout`: `load gs:0` + offset |
| `work.percpu_ref_of %cpu, @percpu::@f` | `i64` -> `ptr` | address of field `f` of CPU `cpu`'s block in `@percpu_blocks` | `ring0-lower-layout`: `@percpu_blocks + cpu * size + offset` |
| `work.percpu_add @percpu::@f, %n : iN` | `iN` | one gs-relative `add` without lock prefix to field `f` (atomic against interrupts and migration; only the owning CPU writes its block; a compiler barrier) | `ring0-lower-layout`: `atomicrmw add` on `addrspace(256)` offset |
| `work.parallel_for %lb to %ub [grain %g] [class c] [blocking] { ^bb0(%i: i64): ... work.parallel_yield }` | `i64, i64[, i64]` | run independent iterations; `class` is the run queue of split-off tasks (default: I/O, batch under a batch caller); `blocking`: iterations wait rather than compute, so the runtime forks eagerly (up to PFOR_BLOCKING_WORKERS workers claiming grains from a shared counter) and the static serial budget never inlines the loop, nor one with a `grain`; values from above are captured (index as i64, memref as its descriptor, constants cloned) | body outlined to `<fn>__pfor(env, lo, hi)`; `work_parallel_for(body, env, lb, ub, grain or 0, cost, class or -1)`, or `work_parallel_for_blocking(body, env, lb, ub, grain or 0, class or -1)` |
| `work.fn_addr @f` | -> `ptr` | address of a `func.func` or `llvm.func` (callbacks) | `llvm.mlir.addressof` |
| `work.resume %frame` | `ptr` | run a suspended continuation to its next suspension (executor only) | `llvm.coro.resume` |
| `work.is_done %frame` | `ptr` -> `i1` | the frame reached its final suspension | `llvm.coro.done` |
| `work.destroy %frame` | `ptr` | release a suspended frame: runs the destroy path, which calls `work_frame_free(ptr)` | `llvm.coro.destroy` |
| `work.await %obj until %deadline` | `ptr, i64` -> `i64 value, i1 timed_out` | return `(value, false)` on signal or `(0, true)` on timeout at the monotonic deadline in ns; a suspension point in a continuation (the timer in the frame) | `ring0-expand-work`: `wait_deadline_arm(rec, obj, dl) -> i64` (0 armed, 1 passed, 2 no timer), `work.wait`, `wait_deadline_disarm(rec) -> i1`; passed: `wait_signalled`/`wait_value`; no timer: poll with `work.yield` |
| `work.periodic every %period { ^(k, late): ... work.periodic_next %more }` | `i64` | body at t0 + k period, k = 1, 2, ...; `late` is lateness in ns, missed points are skipped, false `more` stops | CFG loop over `monotonic_ns`; task `sleep_ns`, continuation deadline await on a private `@wait` |
| `work.parallel_reduce <kind> %lb to %ub (grain %g)? { ^(i): work.reduce_yield %v }` | `i64, i64[, i64]` -> `i64` | associative, commutative combination (`addi muli andi ori xori minsi maxsi minui maxui`) of one i64 per iteration | constant bounds with trip x cost <= `serial-budget` (4096) and no `grain`: inline loop; else outlined `body(env, lo, hi) -> partial` with LLVM `llvm.loop.parallel_accesses` metadata, `work_parallel_reduce(body, env, lb, ub, grain, cost, kind) -> i64` (`guest/sched/pfor.mlir`) |
| `work.yield_check every K` | | (inserted) yield the continuation when other frames wait for its executor; continuation only | counter in the frame, `work_frame_yield_wanted(frame) -> i1`, then the `work.yield` suspension |
| `work.fire @k(%ctx) ports(...) consume [..] produce [..]` | no result | one SDF actor firing with its rates (emitted by `r0-gen sdf`); ports = rates checked against the kernel | call of `k(ctx, ports...) -> i64`, result discarded |
| `work.mode_dispatch %mode [@m...] (args) : (types) -> i64` | -> `i64` | the step of the current finite mode, -EINVAL beyond the modes | `llvm.switch` over calls |

`work.parallel_for` and `work.parallel_reduce` within the serial budget and
without a `grain` or `blocking` are also valid in a continuation (they run inline).  Scheduling effects are
declared by `ring0::SchedulingOpInterface` (`compiler/include/ring0/Interfaces.td`:
none, suspends, blocks); `parallel_for`, `parallel_reduce` and `periodic`
implement `RegionBranchOpInterface`.

Runtime symbols used by the coroutine lowering: `work_frame_alloc(i64 size)
-> ptr` and `work_frame_free(ptr)` (heap allocation with the `@frame_hdr` prefix),
`wait_register`, `wait_value` (`guest/sched/wait.mlir`), `work_frame_ready`
(`guest/sched/continuation.mlir`).

## `io` — virtqueues

Queue ops take the negotiated ring layout as an `i1` operand (`packed`); the
lowering emits one conditional branch per op to the split or packed code.
The implementations are in `guest/io/vring.mlir`; `guest/io/virtio.mlir`
(transport, queue locking, in-flight table) is the user.

| Op | Operands -> results | Semantics | Lowering |
|---|---|---|---|
| `io.vq_publish %q, %head, %packed` | `ptr queue, i16 head, i1 packed` | make the descriptor chain starting at `head` available; every prior store to descriptors and buffers is ordered before the available index (split) or the first descriptor's flags (packed) | `vq_split_publish` / `vq_packed_publish(ptr, i16)` |
| `io.vq_kick %q, %packed` | `ptr queue, i1 packed` -> `i1 notify` | whether the device's event suppression (EVENT_IDX or the no-notify flag) asks to be notified of the chains published since the last kick; the caller rings the doorbell, so it can do so after dropping the queue lock | `vq_split_kick` / `vq_packed_kick(ptr) -> i1` |
| `io.vq_reap %q, %packed` | `ptr queue, i1 packed` -> `i16 head, i32 len, i1 ok` | consume one used element; `ok` false when none is pending | `vq_split_reap` / `vq_packed_reap(ptr) -> i64` (-1 or `len << 16 \| head`), unpacked with `icmp`, `trunc`, `lshr` |
| `io.device_fence <order> <domain>` | order `store_store`/`load_load`/`store_load`, domain `coherent`/`write_combining`/`uncached`/`persistent` | device-observed ordering (spec 40.2); `persistent` stores only | store_load: `fence seq_cst` (MFENCE); coherent/uncached: `fence release`/`acquire` (no instruction); WC: SFENCE / LFENCE; persistent: SFENCE |
| `io.dma_map_sg %dev, %sg to_device %o (from_device %i)? into %dsg` | -> `i64` | map o device-read then i device-written elements | `dma_map_sg(dev, sg, o + i, o, dsg)` |
| `io.submit %vq, %sg out %o in %i token %t (notify)?` | -> `i64` | post a request with its completion token; `notify` rings the doorbell once posted | `vq_submit`, then `vq_kick` when it returned 0 |
| `io.notify %vq` / `io.complete %waiter, %r` | | doorbell / completion delivery to a `@vq_waiter` | `vq_kick` / `vq_waiter_complete` |
| `io.sg_new : !io.sg<N>` | -> `!io.sg<N>` | empty stack-backed scatter list of capacity N | `ring0-lower-span` |
| `io.sg_push %s, %addr, %len : !io.sg<N>` | span, `ptr`, `i64` -> updated span | append one element; consume the old span at most once per path, not across a loop | inline stores |
| `io.sg_len %s : !io.sg<N>` / `io.sg_data %s : !io.sg<N>` | span -> `i64` / `ptr` | element count / pointer to the underlying elements | inline |

Read a span before consuming it. A chain may flow through `scf.if` but
not through CFG branches, calls or returns. See `guest/io/vring.mlir` for DMA mapping and fences, `guest/io/blk.mlir`
for single-element spans and submission, `guest/virtio/pmem.mlir` for
persistence, and `guest/render/` for write-combining fences before GPU work.

## `data` — store commits and extent codecs

Codec ids are those of the store's extent descriptors
(`guest/store/extent.mlir`): 0 `raw`, 1 `lz4`, 2 `zstd` (Zstandard, RFC
8878).

| Op | Operands -> results | Semantics | Lowering |
|---|---|---|---|
| `data.cow_commit %store, %shard` | `ptr store, i64 shard` -> `i64` | make every change staged on the shard durable with the store's ordered commit (data and copy-on-write B+tree nodes, FLUSH, commit record, FLUSH); 0 or -errno | `store_commit(ptr, i64) -> i64` |
| `data.extent_encode <codec> [level L] %dst, %cap, %src, %len` | `ptr, i64, ptr, i64` -> `i64` | encode `len` bytes into at most `cap` bytes; stored length, -1 when it does not fit, other negative codec errors (zstd -7: no work memory).  `level` is the LZ4 level (1..9, default 1: the fast matcher; 2..9 hash chains) or the Zstandard level (1..22, default 3); the verifier rejects it on raw and LZ4 levels above 9 | `lz4_encode(ptr dst, i64 cap, ptr src, i64 len, i64 level) -> i64` / `zstd_encode(ptr dst, i64 cap, ptr src, i64 len, i64 level) -> i64` (level as a constant); `raw`: inline `n = len <= cap ? len : -1`, `llvm.intr.memcpy` of `len` or 0 bytes |
| `data.extent_decode <codec> %dst, %cap, %src, %len` | `ptr, i64, ptr, i64` -> `i64` | decode `len` stored bytes into at most `cap` bytes; logical length or negative error | `lz4_decode` / `zstd_decode(ptr, i64, ptr, i64) -> i64`; `raw` as above |
| `data.edit %tree, %recs, %n` | `ptr, ptr, i64` -> `i64` | apply a sorted batch of B+tree edits | `bpt_put_batch` |
| `data.publish %store` | `ptr` -> `i64` | quiesce shard commit queues and checkpoint the current roots | `store_checkpoint` |
| `data.durable %store` | `ptr` -> `i64` | commit all shards, then checkpoint; return 0 or the first negative error | `store_sync` |
| `data.view_delta %st, %since to %until into %oids, %times max %m` | `ptr, i64, i64, ptr, ptr, i64` -> `i64` | list up to `m` live objects changed in the inclusive interval, oldest first; return count or negative error | `view_by_time` |
| `data.encoded_match attr_blob %b, %n key %k in %lo, %hi into %out` | `ptr, i64, i64, ptr, ptr, ptr` -> `i64` | compare a string in place or decode one integer for a range test; 1 match, 0 absent/no match, 2 decimal requiring separate decoding, `-EBADMSG` malformed | `attr_blob_match` |

`data.encoded_match` implements `ring0::EncodedAccessOpInterface`. A null
upper bound requests equality; a null lower bound accepts any value. A
matched string in `@attr_val` points into the source blob.

## `algo` — checksums, digests, AEAD, sorting and media

| Op | Operands -> results | Semantics | Lowering |
|---|---|---|---|
| `algo.crc <kind> %seed, %p, %n` | `i32 seed, ptr, i64` -> `i32` | `crc32`: CRC-32/IEEE (reflected 0xEDB88320; Ethernet, gzip, PNG), PCLMULQDQ folding or slicing-by-8; `crc32c`: CRC-32C (Castagnoli), three interleaved SSE4.2 `crc32` streams combined with PCLMULQDQ, one stream, or slicing-by-8.  `seed` is the CRC of the preceding bytes (0 to start).  From 1 MiB on, where the caller may block and the parallel width of the moment is at least 2 (`crc_par_chunks`, `sched_parallel_width`), chunks are checksummed in parallel tasks and combined (GF(2) multiplication by x^(8 len), `crc_combine`) | `crc32` / `crc32c(i32, ptr, i64) -> i32` (`guest/lib/crc`) |
| `algo.hash <kind> %out, %p, %n` | `ptr out, ptr, i64` | one-shot digest: `sha256` (32 B), `sha384` (48 B), `sha512` (64 B), `blake3` (32 B), `sha3_256` (32 B) | `sha256_digest`, `sha384_digest`, `sha512_digest`, `blake3_digest`, `sha3_256(ptr out, ptr data, i64 len)` (`guest/crypto`) |
| `algo.aead_init <kind> %key` | `ptr` -> `ptr ctx` | expand the key once (`aes128gcm`, `aes256gcm` or `chacha20poly1305`) into a heap context recording its kind; null when out of memory | `aead_new(i64 kind, key) -> ptr` |
| `algo.aead_seal %ctx, %nonce, %aad, %aad_len, %in, %len, %out` | `ptr, ptr, ptr, i64, ptr, i64, ptr` -> `i1 ok` | encrypt `len` bytes into `out` and append the 16-byte tag; false when `len` exceeds the cipher's limit | `aead_seal(...) -> i32`, `ok = (r == 0)` |
| `algo.aead_open %ctx, ...` | same -> `i1 ok` | `in` = ciphertext and tag, `len` includes the tag; the tag is checked in constant time, then `len - 16` bytes are decrypted into `out`; on failure `out` is not written | `aead_open(...) -> i32`, `ok = (r == 0)` |
| `algo.aead_free %ctx` | `ptr` | wipe and free the context (null ignored) | `aead_free(ctx)` |
| `algo.sort %p, %n` | `ptr, i64` | sort `n` u64 keys ascending in place by in-place parallel samplesort (IPS4o) over batch tasks, as many as the parallel width of the moment allows (`sched_parallel_width`: the calling CPU plus the idle or searching CPUs, 1 while the host steals at least 20 % of the vCPUs' time); below its threshold, with a width of 1, or where the caller may not block, its sequential base case on this CPU, chosen by size (16-input sorting network, pdqsort, LSD radix sort from `@SORT_RADIX_MIN`) | `sort_u64_par(ptr, i64)` (`guest/lib/sort`) |
| `algo.block_transform idct8x8_islow %coef, %quant, %out, %stride` | `ptr, ptr, ptr, i64` | dequantise 64 natural-order i16 coefficients with i32 steps; IJG integer inverse DCT, level shift and clamp to eight rows of bytes, stride at least 8 | `idct8x8_islow` |
| `algo.color_convert ycc_to_rgb %y, %cb, %cr, %out, %n` | `ptr, ptr, ptr, ptr, i64` | full-range Y′CbCr rows to opaque `0xFFRRGGBB` pixels (BT.601 coefficients) | `ycc_to_rgb_row` |
| `algo.swizzle rgba_to_bgra %src, %dst, %n` | `ptr, ptr, i64` | swap bytes 0 and 2 in each four-byte pixel; may run in place | `swizzle_rgba_to_bgra` |
| `algo.huffman_decode jpeg_block %reader, %dc, %ac, %blk` | four pointers -> `i64` | decode a sequential JPEG block using distinct DC and AC tables; 64 natural-order i16 coefficients, DC still a difference; 0 or `-EINVAL` | `jpeg_huff_block` |

In a continuation, `ring0-expand-work` uses a fork/join group and an I/O
child for CRC when `crc_par_chunks(len) > 1`, BLAKE3 when
`len > (B3_PAR_MIN << 10)`, and sorting when `n >= 2 * IPS_STRIPE_MIN`.
The child calls the ordinary library entry; the parent can suspend on the
group. Below these cutoffs the continuation calls `crc32_seq`, `crc32c_seq`,
`blake3_digest_seq` or `sort_u64` directly. See `guest/media/codec/jpeg.mlir`
and `guest/media/view.mlir` for the media operations.

Users include the store (CRC-32C of blocks and extents, BLAKE3 fingerprints),
PNG chunks (CRC-32), RSA (SHA-2 digests), ML-KEM (SHA3-256) and the
AES-GCM and ChaCha20-Poly1305 known-answer tests.

## `approx` — elementary functions with accuracy contracts

`compiler/include/ring0/Approx/ApproxOps.td`.  Operands and results are
`f32` or a vector of `f32`; every op is pure.  `ulp` (a positive `i32`) is the
contract: the result is within that many units in the last place of the f32
result.  `ring0-lower-math` selects the shortest polynomial of
`compiler/lib/Conversion/ApproxTables.inc` whose measured error meets it;
the table is generated by `compiler/tools/minimax.py` (Remez exchange for
the relative error, greedy f32 coefficient rounding after Brisebarre,
Muller and Tisserand, then the emitted f32 evaluation measured exhaustively
where the error peaks).  A contract no entry meets is an error at lowering
(`no polynomial meets N ulp; the best reaches M ulp`).  Evaluation is plain
multiply and add, so both x86-64 levels give the same bits.

| Op | Contract | Lowering (terms t; rounded-up ulp bounds used for selection) |
|---|---|---|
| `approx.sin %x ulp U bound B : T` | within U ulp for \|x\| <= B, B in (0, 2^28 pi/2] (verifier) | B <= pi/4: r + r^3 P(r^2) on x; otherwise f64 reduction modulo pi/2 (musl `__rem_pio2f`: rint by the 2^52 + 2^51 shift, whose low bits give the quadrant, two-part pi/2), r rounded to f32 (at most 1 ulp, so the kernels must meet U - 1), quadrant select between the sine and cosine kernels.  Sine kernel: t = 1..4 at 9485, 26, 1, 1 ulp |
| `approx.cos %x ulp U bound B : T` | as `approx.sin` | 1 + r^2 Q(r^2); cosine kernel t = 1..4 at 46884, 232, 2, 2 ulp |
| `approx.log2 %x ulp U : T` | within U ulp for every positive finite x; NaN and x < 0 give NaN, +-0 gives -inf, +inf gives +inf | x = 2^k (1 + f), sqrt(1/2) <= 1 + f < sqrt(2) from the bits (musl `logf`), subnormals scaled by 2^23; k + f P(f), t = 3..11 at 42822, 5886, 844, 126, 21, 5, 3, 2, 2 ulp |

Users: `au_sine_run` (`guest/media/audio.mlir`, sine within 4 ulp of the
f32 phase), the audio meter (`guest/render/meter.mlir`: spectrum bands on a
continuous log scale through `approx.log2` within 8 ulp, the Hann window's
cosine within 4 ulp).

## `sync` — reclamation scopes, protections and retirement

`compiler/include/ring0/Sync/SyncOps.td`, spec 39.4.  `scheme` is `hazard`
(M. M. Michael, IEEE TPDS 2004, hazard pointers, `guest/sync/hazard.mlir`, one global domain) or
`crystal` (Crystalline-L, Nikolaev and Ravindran, PLDI 2024, `guest/sync/crystal.mlir`, the pool's domain
`%dom` written `crystal(%dom)`; the verifier requires it for `crystal` and
rejects it for `hazard`).  A record belongs to the task that acquired it.
Every op reads and writes memory as a whole, so no access moves across a
protection's seq_cst publication.  All operands are `!llvm.ptr` except
the `i64` slots.

| Op | Operands -> results | Semantics | Lowering |
|---|---|---|---|
| `sync.acquire <scheme>[(%dom)]` | -> `ptr rec` | a record with empty slots; null when the scheme's record limit is reached | `hp_acquire() -> ptr`, `cr_acquire(dom) -> ptr` |
| `sync.protect <scheme>[(%dom)] %rec[%slot], %src` | -> `ptr` | *src, protected in the slot: not reclaimed while the slot keeps it; the protection covers exactly the result | `hp_protect(rec, slot, src) -> ptr`, `cr_protect(dom, rec, slot, src) -> ptr` |
| `sync.clear hazard %rec[%slot]` | | the slot stops naming its pointer (hazard only) | `hp_clear(rec, slot)` |
| `sync.dup crystal(%dom) %rec[%from] to [%to]` | | `to` protects what `from` does (SCOT's dup; crystal only) | `cr_dup(dom, rec, from, to)` |
| `sync.release <scheme>[(%dom)] %rec` | | ends every protection; the record is reused | `hp_release(rec)`, `cr_release(dom, rec)` |
| `sync.retire hazard %node object %obj fn %fn` | | `obj` is unlinked; `fn(obj)` frees it once no slot names it; `node` its `@hp_node` | `hp_retire(obj, node, fn)` |
| `sync.retire crystal(%dom) %node fn %fn` | | as above, the object from `cr_birth`'s `@cr_node`; may be delayed, never advanced | `cr_retire(dom, nodes, n, fn)` with a one-entry stack buffer, or batched (below) |

`ring0-lower-sync` first (per function) merges a `sync.release` followed,
across operations without memory effects, by a `sync.acquire` of the same
scheme and domain into one scope; turns a protection whose source is in a
constant global, or in an `llvm.alloca` whose address never escapes and
into which only null or global or stack addresses are stored, into a plain
`llvm.load` (for `hazard`, the slot's next `sync.clear` in the block goes
too when the slot was empty before: the preceding op on it is its clear or
the record's acquire, and only sync ops use the record); removes
protections without uses the same way and a `sync.clear` directly followed
by a protection of the same slot.  Crystal retirements of one domain and
function in the body of an `scf.for` / `scf.while` without `work` ops, both
loop-invariant, append to a 16-entry stack buffer sent with
`cr_retire(dom, buf, 16, fn)` when full and with the remainder after the
loop; two or more in one block separated only by loads, stores, atomics and
effect-free ops become one `cr_retire` at the last.  Statistics: `elided`,
`coalesced`, `batched`.

Users: `guest/lib/container/lfhash.mlir` (SCOT traversal protections and dups;
`retire_chain`'s loop retirements, buffered), `guest/media/imgcache.mlir`
(lookup and insertion scopes), `guest/sched/task.mlir` (task retirement),
`guest/core/delegate.mlir` and `guest/sync/mutex.mlir` (reading a lock holder through
a hazard); `test_hp_clear`, `test_hp_stalled_reader`, `test_cr_pools`,
`test_lfh_concurrent`.

## `render` — tiles and blits

A canvas (`guest/render/canvas.mlir`) starts with the surface words
`{pixels ptr, width, height, stride}`; a scene is `guest/render/scene.mlir`'s
retained command list.

| Op | Operands -> results | Semantics | Lowering |
|---|---|---|---|
| `render.tile %scene, %canvas, %tx, %ty size N` | `ptr, ptr, i64, i64`, `i64` attribute | rasterise background and every command intersecting tile (tx, ty) of N x N pixels, in draw order, within the canvas clip | `render_tile(ptr, ptr, i64, i64, i64 size)` |
| `render.blit %dst, %src, %x, %y, %w, %h` | `ptr, ptr, i64 x4` | copy the rectangle at (x, y) of `src` to the same place in `dst`, clipped | `render_blit(ptr, ptr, i64, i64, i64, i64)` |
| `render.use %g, %pass reads\|writes %res : T` | -> `i64` | frame-graph resource use; dependencies derived per block (RAW, WAR, WAW) by SSA identity, excluding self-edges | `rg_dep(g, before, after)` per edge, first nonzero status |
| `render.present %surf size %w x %h fence %f` | -> `i64, i1 shown` | damaged pixels must already be on the host; set scanout 0 then issue a fenced flush only if scanout succeeded | `gpu_surface_scanout`, then `gpu_surface_id`, `gpu_resource_flush`, `gpu_status` |

Users: `render_frame` (`guest/render/frame.mlir`) tiles frames across CPUs,
the compositor (`guest/render/compositor.mlir`) presents them through the
virtio-gpu transfer, scanout and flush commands.

## Coverage

These are entry points into the lit suite and guest tests, not a promise
that every image exercises every device or CPU feature.

| Area | Compiler test | Guest example or test |
|---|---|---|
| Pipeline and source restrictions | `compiler/test/Pipeline/full.mlir`, `compiler/test/Contract/sched-calls.mlir` | `guest/core/kernel.mlir` |
| Layout and per-CPU addressing | `compiler/test/Layout/repr.mlir`, `compiler/test/Layout/percpu.mlir` | `guest/core/percpu.mlir` |
| Native instructions and entries | `compiler/test/Native/lower.mlir`, `compiler/test/Native/invalid.mlir`, `compiler/test/Native/mmio-fold.mlir` | `guest/core/idt.mlir`, `guest/io/pci.mlir` |
| Tasks, groups, continuations | `compiler/test/Work/lower.mlir`, `compiler/test/Work/split.mlir`, `compiler/test/Work/expand.mlir` | `test_work_tasks`, `test_work_group`, `test_work_run_lazy`, `test_work_continuation_library` |
| Parallel loops and reductions | `compiler/test/Work/lower-captures.mlir`, `compiler/test/Work/reduce.mlir` | `guest/test/sched/pfor_test.mlir` |
| Queues, DMA and spans | `compiler/test/IO/lower.mlir`, `compiler/test/IO/device.mlir`, `compiler/test/IO/span.mlir` | `guest/io/virtio.mlir`, `guest/io/blk.mlir` |
| Store and codecs | `compiler/test/Data/batch.mlir`, `compiler/test/Data/lower.mlir` | `test_extent_codecs`, `test_data_raw` |
| Algorithms and media | `compiler/test/Algo/lower.mlir`, `compiler/test/Algo/callee.mlir`, `compiler/test/Algo/media.mlir` | `test_sort_algo_op`, `guest/media/codec/jpeg.mlir` |
| Transform schedules | `compiler/test/Transforms/gemm.mlir`, `compiler/test/Transforms/audio.mlir` | `test_gemm_packed`, `guest/media/audio.mlir` |
| Static arguments and loop hints | `compiler/test/Transforms/specialize.mlir`, `compiler/test/Transforms/loop-hints.mlir` | `guest/render/canvas.mlir`, `test_loop_hints_dot` |
| Rendering | `compiler/test/Render/lower.mlir` | `guest/render/frame.mlir` |
| Accuracy contracts | `compiler/test/Math/approx.mlir`, `compiler/test/Math/approx-contract.mlir` | `test_approx_sin_cos`, `test_approx_log2`, `test_approx_vector` |
| Reclamation | `compiler/test/Sync/elide.mlir`, `compiler/test/Sync/batch.mlir` | `test_hp_clear`, `test_cr_pools`, `test_lfh_concurrent` |
| Sparse kernels | `compiler/test/Sparse/sparsify.mlir`, `compiler/test/Sparse/sparsify-invalid.mlir` | `test_fir_sparse` |

## Guest module API by directory

[`boot`](#guestboot) · [`core`](#guestcore) · [`acpi`](#guestacpi) · [`mm`](#guestmm) · [`sched`](#guestsched) · [`sync`](#guestsync) · [`io`](#guestio) · [`virtio`](#guestvirtio) · [`net`](#guestnet) · [`net/quic`](#guestnetquic) · [`net/tls`](#guestnettls) · [`store`](#gueststore) · [`crypto`](#guestcrypto) · [`lib/algo`](#guestlibalgo) · [`lib/compress`](#guestlibcompress) · [`lib/container`](#guestlibcontainer) · [`lib/crc`](#guestlibcrc) · [`lib/format`](#guestlibformat) · [`lib/hash`](#guestlibhash) · [`lib/math`](#guestlibmath) · [`lib/parse`](#guestlibparse) · [`lib/plot`](#guestlibplot) · [`lib/sketch`](#guestlibsketch) · [`lib/sort`](#guestlibsort) · [`lib/text`](#guestlibtext) · [`lib/time`](#guestlibtime) · [`media`](#guestmedia) · [`media/codec`](#guestmediacodec) · [`render`](#guestrender) · [`desktop`](#guestdesktop) · [`apps`](#guestapps) · [`test`](#guesttest)

Module names below refer to `.mlir` files in the named directory. The
summaries highlight entry points and ownership rules; consult the source
for parameter types and complete error contracts. A private `func.func`
**definition** gets internal linkage. A private declaration may refer to a
function defined in another module.

### `guest/boot`

Two entry modules that define no functions; each uses a `native` op that the
native lowering expands into startup code.  `boot` is the PVH entry of the
production image: `native.boot_entry @kmain stack 65536` builds a 4 GiB
identity map with 2 MiB pages, enters long mode and calls
`kmain(start_info_paddr)` on a 64 KiB boot stack.  `ap` is the
application-processor trampoline: `native.ap_trampoline @ap_entry at 28672`
places it at 0x7000 (SIPI vector 0x07), where `cpu_init` copies it.  Both
targets live in `guest/core`: `kmain(start_info)` in `kernel`,
`ap_entry()` in `cpu`.

### `guest/core`

`kernel` splits bring-up into two phases shared by `kmain` and the test
entry `kmain_test` (`guest/test/runner.mlir`). `system_init(start_info)`
runs on the BSP before tasks: console, per-CPU state, firmware and memory,
interrupts and clocks, PCI enumeration, parallel AP startup, topology and
RCU. `system_start` runs in the main task: UART output, device probes,
entropy, then a group for the store, resource controller, NMI watchdog and
network. `cmdline` preserves the PVH command line before memory reuse
(`boot_arg`, `boot_arg_num`); `cpufeat` publishes `cpu_features()` after
XCR0 setup.

`cpu` provides `boot_info_parse(si)` and `cpu_init()` (starts the APs).  `percpu`
manages the GS-based per-CPU blocks (`layout.struct @percpu`, spec 4.2):
`percpu_bsp_init()`, `percpu_ap_init(cpu)`, `cpu_id()`, `cpu_apic_id(cpu)`
and `percpu_set_node(cpu, node)`.  `idt` sets up the IDT,
GDT/TSS and IST stacks (`idt_init()`, `gdt_cpu_init()`) and holds the
`native.interrupt_entry` handlers `r0_exception` and `r0_irq`.  `lapic`
(`lapic_init(vec)`, `lapic_eoi()`, `lapic_timer_arm_ns(vec, ns)`) and `clock`
(spec 20.1-20.2: `clock_init()`, `monotonic_ns()`, `clock_tsc_hz()`) handle
the local APIC and pvclock/TSC time (KVM_FEATURE_CLOCKSOURCE2 only; an
unstable pvclock is kept monotonic across CPUs by a global last value; TSC
frequency from pvclock, else CPUID leaf 0x16, else measured against the
ACPI HPET: `acpi_hpet_base`); `xstate` enables XSAVE (spec 24.2).

`lib` has `memcpy`, `memmove`, `memset`, `memcmp` and `strlen`: `memcpy`
and `memset` by size class (vectors, REP MOVSB/STOSB, streaming stores),
`memmove` through `memcpy` unless the buffers overlap, the rest
word-at-a-time (`strlen` with the SWAR zero-byte test of
`guest/lib/text/swarscan.mlir`), and port I/O helpers.

`delegate` implements flat combining (spec 6.5: `fc_init(fc, fn, ctx)`,
`fc_apply(fc, rec)`, `fc_lock`, `fc_unlock`); `pressure` (spec 7.5) provides
`pressure_level()`, `pressure_register(fn, ctx)` and
`pressure_unregister(fn, ctx)`; `qdelay` provides CoDel
(`codel_init`, `codel_should_drop(c, sojourn, now, backlog, mtu)`).

`atomic` has the test-and-test-and-set spinlock (`spin_lock`,
`spin_unlock`, `spin_trylock`, `spin_lock_irqsave`,
`spin_unlock_irqrestore`), the ticket lock (`ticket_lock`,
`ticket_unlock`) and the preempt count (`preempt_disable`,
`preempt_enable`).  `queue` has the batched SPSC ring
(`spsc_create`, `spsc_fits`, `spsc_put`, `spsc_publish`, `spsc_peek`,
`spsc_pop_batch`, `spsc_count`; the console output rings) and Vyukov's bounded MPSC ring (`mpsc_create`,
`mpsc_push`, `mpsc_pop`, `mpsc_destroy`; the `msg` mailboxes).
`sync` has the MCS queue lock (`mcs_lock(lock, node)`, `mcs_unlock`; the
`phys` node locks and the `wheel` locks) and the seqlock
(`seq_write_begin`, `seq_write_end`, `seq_read_begin`, `seq_read_retry` over a 32-bit counter with
Boehm's fences; KVM pvclock records and the virtio-rtc wall clock).  `scq` provides a bounded lock-free MPMC queue of indices (`scq_enqueue`, `scq_dequeue`; Nikolaev, DISC 2019).

`evbus` is the system event bus of the desktop's notification centre: a
256-slot multi-producer, multi-consumer broadcast ring (the LMAX
Disruptor's ring with per-subscriber cursors; producers never wait, as in
Linux's lockless printk ring: a lagging subscriber loses the oldest events
and is told how many) whose producers may run in interrupt context:
`evbus_post(kind, a, b, text, tlen)` -> seq | -EINVAL | -EAGAIN,
`evbus_subscribe()` -> sub | null, `evbus_next(sub, out, timeout_ns)` ->
lost | -ETIMEDOUT (blocks on the subscriber's wait object; 0 polls, < 0
waits without limit), `evbus_unsubscribe(sub)`, `evbus_dropped()`; the
record is `layout.struct @evbus_event` and the kinds `EV_*` (`guest/layout/evbus.mlir`:
devices, PCIe slots, displays, link, DHCP, NTP, store damage, audio
devices, notices, volume).  `metrics` keeps the per-second history of
`stats --history`: time, switches, interrupts, NIC bytes received and
sent, free memory and the CPU busy permille (`metrics_history(out, max)`,
`metrics_rate_summary(col, out)`).

`pcpuctr` aggregates per-CPU event counters (`pcpu_ctr_add`, `pcpu_ctr_sum`).
`resctl` combines CPU, memory and I/O observations into limits for fast
paths (`resctl_level`, `resctl_ra_shift`). `trace` records opt-in events
and sampled latency; `ksyms` resolves addresses and walks frame pointers
(`ksym_lookup`, `ksym_walk`). `nmiwd` detects stalled task execution when
the NMI watchdog is available.

### `guest/acpi`

The single module `acpi` parses the static ACPI tables (spec 3.2): RSDP ->
XSDT/RSDT -> MADT, MCFG, FADT, SRAT, SLIT, DMAR and HPET; there is no AML
interpreter, and the only DSDT value used is the S5 sleep type (0 on QEMU
Q35).  From the MADT it takes enabled local APIC and x2APIC entries, the
LAPIC address (including the type-5 override), up to 8 I/O APICs and the ISA
interrupt source overrides (`acpi_isa_gsi[irq]`, `acpi_isa_flags[irq]` for
`guest/io/ioapic.mlir`).  SRAT affinity is collected whatever the table order and
resolved after the last table: proximity domains become dense node ids
`0..MAX_NODES-1` in first-seen order (more domains panic), each MADT CPU gets
the node of its SRAT entry, and the SLIT is re-indexed by node id.  Entry
points: `acpi_init()`, `acpi_apic_id(i)` (APIC id of logical CPU `i`),
`acpi_mem_node(pa)` (node of an address), `acpi_numa_parse` (the NUMA parse
over a caller's table list, for tests) and `q35_shutdown()`; the DMAR table is recorded (`acpi_dmar_ptr`,
`acpi_dmar_flags`) for `guest/io/vtd_unit.mlir`, which parses its remapping structures.

### `guest/mm`

Memory management on the identity map.  `phys` is the physical page
allocator (spec 7.1): one binary buddy allocator per NUMA node over 4 KiB
pages, orders 0..18, with a u32 descriptor per page that also holds the
page's NUMA node, so `phys_node_of(pa)` is one load (`phys_init()`,
`phys_alloc(order, node)`, `phys_free(p)`, `phys_alloc_batch(node, order, out, n)`,
`phys_free_pages()`, `phys_block_of(pa)` the allocated block containing an
address in O(1), `phys_limit()`). Blocks of 16 pages or more record their
order in the last descriptor of each 16-page group; smaller blocks mark
each tail. Lookup checks the local descriptor, the group marker if needed,
and the aligned head. Freeing a block
whose descriptor carries the DMA bit first runs the DMA layer's release
(`dma_page_release`, see `guest/io`).  Free blocks of order >= 9 can be
isolated for free page reporting and hinting (`phys_report_take(out, max,
all)`, `phys_report_put(sg, n, reported)`, `phys_report_register(cb, ctx)`
notified when a free creates such a block; Linux `mm/page_reporting.c`).

`pagecache` keeps up to 64 local single pages per CPU; remote and hot-added pages bypass it
(`page_alloc()`, `page_free(p)`, `page_cache_drain()`).  `magazine` is
the per-CPU magazine and depot layer of Bonwick & Adams over a backing
allocator given as callbacks (`mag_depot_init(d, rounds, max_full,
refill_n, ctx, arg, refill, spill, mnew, mfree)`, `mag_get(d, pair, out)`,
`mag_put(d, pair, round)`, `mag_pair_drain`, `mag_depot_drain`), shared by
`slab` and `iova`.  `slab` is a size-class allocator, 24 classes from 16 B
to 2 KiB, with 30-round magazines (`slab_init()`, `slab_alloc(class)`,
`slab_free(obj, class)`, `sc_for_size(n)` by table lookup,
`slab_reclaim()`). Typed caches serve tasks and TCP connections. Depots
and slab lists are per NUMA node; remote frees bypass local magazines.

`heap` is the
general-purpose allocator (spec 7.2): `alloc(size)`, `alloc_zeroed(size)`,
`free(p)`, `heap_drain_all()` (every CPU returns its magazines, page cache,
cached stacks and hazard-pointer retire list; an allocation that fails where
it may block drains this way and retries once). `alloc_var` uses the
Two-Level Segregated Fit pool (`tlsf`, Masmano et al., ECRTS 2004) for
variable-sized buffers up to `VAR_MAX`. These buffers are not guaranteed
page alignment. `group` separates lifetimes into distinct pools (`grp_alloc`).
`mesh` compacts cold small objects by sharing physical backing without
changing visible pointers (`mesh_alloc`, `mesh_compact`; Powers et al.,
PLDI 2019).

`paging` builds the kernel identity map from
the PVH memory map. RAM uses write-back 2 MiB pages for whole frames and
4 KiB pages at partial ends. Non-RAM below 4 GiB starts uncached. Use `paging_init()`, `paging_map(pa, len,
memtype)` with `MEMTYPE_WB`/`WC`/`UC`/`WT` from `guest/layout/x86.mlir`, `paging_unmap(pa, len)` (with a TLB shootdown), `paging_translate(va)`. `tlb_shootdown()` synchronises translation changes
across CPUs. Above the identity map lies the kernel-stack region
(`guest/layout/kstack.mlir`): `kstack_alloc(size)` maps a stack of up to
64 KiB with unmapped guard pages below, `kstack_free(p)` unmaps it and
recycles it only after all online CPUs have flushed the relevant generation
(`kstack_tick(cpu)`; tick-stopped CPUs are interrupted),
`kstack_overflow(va)` tells a guard-page fault apart.

`arena` is a region arena object (Hanson 1990) with scoped release:
`arena_new(min_chunk)`, `arena_alloc(a, size, align)`, `arena_mark(a)`,
`arena_release(a, mark)`, `arena_destroy(a)`; every task has one as its
scratch arena (`sched_scratch()`), used by the TLS handshake flights and
HTTP/3 request-header decoding. `aarena` instead plans scratch for
asynchronous work: disjoint live intervals can reuse storage, `aa_acquire`
blocks when all instances are busy, and any task can return an instance
with `aa_drop`. `aa_cancel` stops acquisitions without invalidating live
instances.

`iova` allocates I/O virtual
address ranges for DMA domains: a vmem arena (Bonwick & Adams: boundary
tags, power-of-two instant-fit free lists, hash of allocated segments,
first-fit fallback when instant fit fails) with alignment and phase, reservations, and per-CPU caches
(63-range magazines, a depot of 32) for ranges up to 32 granules (`iova_create(base, end)`,
`iova_alloc(a, n, align, phase)`, `iova_free(a, start, n)`,
`iova_reserve(a, start, n)`, `iova_alloc_fast(a, n)`,
`iova_free_fast(a, start, n)`, `iova_drain(a)`, `iova_free_segments(a)`
`iova_destroy(a)` and `iova_live()`, with segment and live counts reported through `dma_stat` keys 17 and 18).

### `guest/sched`

Scheduler, continuations, timers and wait objects (spec 4, 5).  `task` runs
stackful tasks with 64 KiB stacks on per-CPU EEVDF run queues plus EDF
deadline tasks under a constant-bandwidth server. `idle` runs the 1 ms tick only when
needed (including contention, budget enforcement, sampling or housekeeping);
otherwise the local timer tracks the next event. The scheduler API includes
`sched_spawn(fn, arg, class)` -> task or null, `sched_spawn_on(fn, arg,
class, cpu)` (pinned while online), `sched_spawn_near(fn, arg, class, cpu)`
(soft affinity),
`sched_spawn_deadline(fn, arg, runtime, period)` (null unless 0 <
runtime <= period), `sched_join(t)` -> result, `sched_detach(t)`
(instead of a join: the task is freed when it exits), `sched_yield()`,
`sched_wake(t)` (a wake-up that should preempt the target CPU's current
task, `sched_wake_preempts`, sends the reschedule IPI even while that CPU
ticks), `schedule()`, `sched_scratch()` (the task's scratch arena).

Lag
(`eevdf`, Linux 6.6 place_entity): `sched_lag_in(rq, cur, t)` and
`sched_lag_out(rq, cur, t)` give t's lag on rq with t queued or not,
clamped; `sched_place_v(rq, cur, t, lag)` is the vruntime that keeps that
lag once t is added (V + lag (W + w) / W).  CBS: `sched_dl_wake_rule(t)`
(restart on deadline passed or bandwidth overflow),
`sched_dl_replenish(t)` (overrun paid back, restart when lagging).  Treap priorities come from a PCG32 stream per run queue
(`guest/lib/math/pcg32.mlir`); the idle-CPU mask is a `guest/lib/container/bitset.mlir`.

`distribute` manages placement. New and woken I/O and batch tasks without
explicit affinity and ready
I/O and batch continuation frames are pushed onto the spawning or waking
CPU's work-stealing deque (`deque`: Chase & Lev, SPAA 2005, in the C11
formulation of Le et al., PPoPP 2013; growable circular array, old arrays
freed through RCU; an all-zero deque is empty): `deque_push`,
`deque_take`, `deque_take_if`, `deque_steal`, `deque_size`.  The owner admits its deque into its EEVDF queue (all of
it on a requested reschedule or preemption, which the tick requests while
the deque is non-empty; the newest
item when the queue would otherwise idle); idle CPUs steal the oldest item
in topology order, first from the CPU running the child their last joiner
waits for, before taking a task from a run queue; the tick's balance pull
handles persistent imbalance.  Spawning is help-first; an unpinned task’s `sched_join` of a
child that is still newest on the joiner's deque switches to it directly
(handoff, the work-first principle of Cilk-5 applied to the join), and the
child's exit requeues the joiner.  Idle CPUs are woken one at a time: a
publisher (of a wake-up, a fork/join group's child, or a spawn that leaves
two items on its deque) wakes the nearest idle CPU only when no CPU is
searching, and a thief that found work while work is left to steal (the
victim's deque or any listed deque) wakes the next one.

`hotplug` tracks online CPUs (`sched_cpu_online`, `sched_online_count`).
`sched_cpu_offline` drains the deque, moves queued tasks and timers,
returns allocator caches and redirects virtio interrupt affinity.
`sched_cpu_online_up` brings a CPU back into service. `registry` tracks
spawned tasks (`sched_tasks`, `sched_task_count`). `job` accounts service
and progress across descendants (`sched_job_current`, `sched_job_progress`);
`urgency` lends weight along dependencies (`sched_donate`, `sched_unboost`).
`membw` tracks bandwidth pressure for placement. `width` estimates available
parallelism from idle/searching CPUs and recent host steal time;
`sched_parallel_ok()` also checks that the caller may block.

`group` implements `work.group_new`, `work.group_spawn` and `work.group_wait`.
The parent seals a biased counter at the wait; the last outstanding child
signals the parent's wait object. `pfor` uses groups to run outlined chunks
of `work.parallel_for` and implements `work.parallel_reduce`.

`continuation` is the executor runtime of `work` continuations (spec 23.5):
one executor task per CPU and class resumes queued coroutine frames in FIFO
order (`work_frame_alloc(size)`, `work_frame_free(frame)`,
`work_frame_ready(frame)`, `work_frame_run_local(frame)`,
`sched_spawn_continuation(ramp, arg, class)` -> i1; the scheduler publishes
frames with `sched_publish_frame(frame, resched)`).  `wait` holds one-shot
wait objects (spec 4.4) whose waiters, tasks or continuation frames, queue
FIFO on an intrusive list:
`wait_init`, `wait_reset`, `wait_signalled`, `wait_block(obj)` -> value, `wait_wake(obj, value)`,
`wait_register(obj, frame)` -> i1, `wait_value(obj)`.

`timer` is the
per-CPU four-way min-heap of {deadline, timer} pairs that grows by doubling
(spec 4.3: `timer_add(t, deadline)`, `timer_cancel(t)`, `sleep_ns(ns)`),
`wheel` the hierarchical timing wheel for coarse timers (`wheel_add(t,
delay_ms)`, `wheel_cancel(t)`); both follow the running-callback protocol
of `timerfire` (`timer_fire_begin`, `timer_fire_end`, `timer_fire_wait`).

`topology` derives the CPU hierarchy SMT sibling -> last-level cache -> package ->
NUMA node from CPUID leaves 0x1F/0xB, 4 or 0x8000001D and ACPI SRAT/SLIT:
`topology_init()`, `steal_order(me, i)` (other CPUs by SLIT distance, then
level), `topology_level(a, b)` (0 SMT sibling .. 4 other node),
`topology_shift(level)`, `topology_build(desc, order)`; `topology_init`
prints the detected shifts and node count on the console.

`account` keeps
the per-CPU time accounting: the task clock (monotonic less interrupt and
steal time), and idle and busy time since the CPU entered the scheduler,
exact from timestamps at the two idle transitions of a switch (Linux's
NO_HZ idle accounting, one word per CPU): `sched_cpu_stat(cpu, key)` with
keys 0 interrupt ns, 1 steal ns (`-EOPNOTSUPP` without KVM steal time),
2 queue-delay EWMA ns, 3–6 work-stealing counters, 7 continuation frames
allocated, 8 idle ns, 9 busy ns.

### `guest/sync`

`hazard` (hazard pointers) and `crystal` (Crystalline-L domains) are the
runtimes of the `sync` ops (above): callers write `sync.acquire` /
`protect` / `clear` / `dup` / `release` / `retire`, which lower to their
`hp_*` / `cr_*` functions; `hp_reclaim()` (idle loop, heap drain),
`cr_new()`, `cr_birth(dom, node, obj)`, `cr_flush(dom)` and
`cr_stat(dom, k)` are called directly.  The module `rcu` implements quiescent-state-based RCU (spec 4.5;
McKenney & Slingwine, QSBR variant).  `rcu_read_lock()` and
`rcu_read_unlock()` only disable and re-enable preemption through the
per-CPU preempt count, and readers must not block inside the section.
Context switches, idle-loop passes and idle ticks are quiescent states,
reported through `rcu_quiescent(cpu)`; `synchronize_rcu()` waits until every
other online CPU has passed one.  A halted idle CPU is in an extended quiescent state. `call_rcu(fn, arg)`
queues a callback on the current CPU. Per-CPU callback tasks detach batches
and request grace periods from one sequencer. Each task invokes its own
callbacks after the required grace period; a migrated task still serves
its original list.

`mutex_lock` and `mutex_unlock` operate on a zero-initialised `@mutex`.
Contended acquisition combines bounded spinning, parking and urgency
donation. `pipe` connects one writer to one reader through a bounded ring,
with separate waits for space and data. Use `pipe_write`/`pipe_read` for
bytes, `pipe_put`/`pipe_get` for records, `pipe_close_write` and
`pipe_close_read` for half-closes and `pipe_cancel` to cancel the pipe.

### `guest/io`

Device and interrupt layer.  `pci` enumerates virtio functions over ECAM on
bus 0 and behind bridges and programs MSI-X and MSI (`pci_dev_at(i)`,
`pci_present(record)`, `pci_bus_master(record, on)`,
`pci_msix_set(record, entry, apic, vector)`, `pci_msi_set(record, apic,
vector)`); `pciehp` drives the native PCIe hot-plug slots from their
interrupts, a worker task adding and removing functions after boot
(`pciehp_start()`, `pci_slot_status(record)`,
`pci_slot_power_off(record)`); `device` binds each function to its driver
and releases it when the function leaves its slot (`device_probe(record)`,
`device_remove(record)`, `virtio_type_name(id)`), posting EV_DEVICE_ADDED /
EV_DEVICE_REMOVED (and EV_AUDIO_* for sound) on `guest/core/evbus.mlir`, as `pciehp`
posts EV_HOTPLUG for its slots; `msix` manages per-CPU device
vectors (spec 8.3: `irq_vector_alloc(cpu)`, `irq_register(cpu, vector, fn,
ctx)`); `ioapic` routes legacy interrupts (`ioapic_route_isa(irq, cpu,
vector)`). `drvusers` lets removal wait for calls that entered a driver
before it was unpublished (`drv_enter`, `drv_exit`, `drv_drain`).

`dma` is the DMA mapping API drivers get device addresses
from (spec 7.4, Linux dma-mapping semantics): `dma_attach(pci)` puts a
translated device into its IOMMU group's domain (one per requester id, or
per multi-function device without ACS), `dma_detach(pci)` takes it out
(the last device frees the domain: page tables, domain id, IOVA arena), and
`dma_map(pci, ptr, len, dir)`, `dma_unmap(pci, iova, len)`,
`dma_map_sg(pci, sg, n, n_out, out)`, `dma_unmap_sg`,
`dma_alloc_coherent(pci, len, out)`, `dma_free_coherent` map through VT-d
or virtio-iommu (physical addresses for untranslated devices).

A buffer that
starts an allocated buddy block, or lies in a block designated a DMA pool
(`dma_pool_mark(block)`: the network packet pool), is served by the
per-domain mapping cache: the whole block is mapped once at its physical
address (superpage leaves where supported) and stays mapped across unmaps (per-CPU idle LRUs share a target of 1,024 entries / 16,384 pages
per domain, with per-CPU minima of 64 entries / 1,024 pages) until it is evicted or freed; freeing a block
(`phys_free_order`/`page_free` see its DMA descriptor bit and call
`dma_page_release`) removes it from every domain, and under VT-d lazy
invalidation the block is held on a per-CPU flush queue and freed only
after the IOTLB flush (`dma_set_strict(pci, on)` invalidates before the
free instead).  Other buffers of up to 2 KiB (slab objects, stack frames,
fields of larger objects) are copied through a per-domain bounce pool of
2 KiB slots when available. The map copies in even for device writes;
unmap copies device-written data back. Other memory gets transient
mappings in the IOVA arena above the identity window, invalidated before
`dma_unmap` returns (batched by `dma_unmap_gather` / `dma_gather_sync`).
`dma_bypass(pci)` puts a device
that addresses memory physically into the virtio-iommu bypass domain so its
MSI writes still pass.

`vtd_unit` discovers Intel VT-d units from DMAR and handles faults.
`vtd_pt` manages DMA translation (spec 7.4, VT-d rev 4.1): domains with their
own domain ids and second-stage (legacy) or first-stage (scalable) tables
using 4 KiB/2 MiB/1 GiB leaves (`vtd_domain_new(rid, out)`,
`vtd_domain_attach(dom, rid)`, `vtd_map(dom, iova, pa, len, prot)`,
`vtd_unmap`, `vtd_flush(dom, iova, len)`, `vtd_translate(rid, iova)`),
with invalidation in `vtd_inv` (queued or register-based). `vtd_faults()`
reports faults. When DMAR permits interrupt remapping and all enabled units
support it and queued invalidation, `vtd_ir` manages the remapping table;
then MSI-X messages and I/O APIC entries are programmed in
remappable format (`vtd_irte_set(index, sid, apic, vector, mode)`);
`device` provides `device_init()`, which stops bus mastering everywhere,
brings up VT-d, binds the IOMMUs and then every other virtio function to its
driver. Probes run in parallel lanes after AP startup.

`virtio` is the modern virtio 1.2 PCI transport and virtqueue API
(`virtio_open(pci, wanted, out)`, `vq_create(vdev, index, cpu, cb, ctx)`,
`vq_submit`, `vq_call(vq, sg, n_out, n_in, timeout_ns)` (the timeout counts
time the host did not steal: `vq_wait_unstolen(vq, waiter, timeout_ns)`,
with a wall limit of `max(timeout_ns, 60 s)`),
`vq_call_dma(vq, dsg, n_out, n_in, timeout_ns, release, rctx)` for
premapped buffers (with a release callback, `vq_cancel` can detach a
request on timeout; retain the buffers until release),
`vq_reset` (per-queue reset when negotiated), `virtio_reset`, `virtio_set_config_cb(vdev, cb, ctx)`),
written with the `io` dialect; MSI-X entry 0 is the configuration-change
vector and queues get their own entries or share entries 1.. through
per-entry queue lists (Linux `vp_find_vqs_msix`); `vring`
implements the split and packed ring layouts that `io.vq_*` lower to and maps
non-premapped chains through the DMA API. `haltpoll` coordinates guest idle
polling with KVM and queue-completion polling. `vqset` holds a device's per-CPU request queues
(`vqset_new(vdev, first, want, cb, ctxs)`, `vqset_pick(set)`: the calling
CPU's queue, cpu mod n, as blk-mq maps CPUs), used by `blk`, `scsi`, `fs`
and `crypto`.

`blk` supports multiple devices (`blk_count`, `blk_at`, `blk_find`) and
caller-owned requests (`blk_req_init`, `blk_submit(dev, req)`, `blk_sync`, `blk_dev_rw(dev, op, sector, buf, len)`, with `blkfair`,
`blkqueue` and `readahead`, spec 15). Other drivers include `cons` (`cons_port_write`,
`cons_port_read`), `rng` (`rng_dev_read(buf, len)` through a premapped
buffer, `vq_call_dma`) and `vsock` (stream and SEQPACKET sockets:
`vsock_connect(cid, port, type, ms)`, `vsock_listen(port, type)`,
`vsock_send`, `vsock_recv`, `vsock_sendmsg`, `vsock_recvmsg`).

`serial` drives the 16550 console
(`putc`, `puts`, `serial_rx_start()`; task-local line buffers, then per-CPU rings to the
UART task after `serial_tx_start()`, in global ticket order;
`serial_flush()` before anything the host observes that expects the
output in the log, and before power-off).

`input` is the unified character
queue (spec 17.3: `input_push(byte, source)`, `input_push_text(buf, n,
source)` for one UTF-8 character atomically, `input_read_char(timeout_ns)`),
`uidev` the per-device evdev state and frame assembly (`uidev_event(st,
type, code, value)` -> the frame's lock report, `uidev_key`,
`uidev_axis`), `ui` the native UI event model (focus targets
`ui_target_open()`, `ui_focus(id)`, `ui_text_input(id, on)`,
`ui_event_next(id, out, timeout_ns)`, `ui_wake(id)`: a coalesced
`UI_EV_WAKE` for a target's reader from another task; the seat's modifiers `ui_mods()`
(`UI_MOD_*`: Shift, Control, Alt, AltGr, Meta, CapsLock, NumLock) and
software key repeat (`UI_REPEAT_DELAY_NS`, `UI_REPEAT_PERIOD_NS`); the
producers `ui_key(dev, code, value)` -> lock report, `ui_button`,
`ui_pointer_rel`, `ui_pointer_abs`, `ui_wheel`; the pointer
`ui_pointer(out)`, `ui_pointer_listen(fn, ctx)`, `ui_display(w, h)`),
`uikeymap` its US keymap with the keypad and AltGr dead keys
(`ui_keymap(code, mods)`, `ui_key_nav(code, mods)`, `ui_key_mod(code)`,
`ui_compose(accent, cp)`) and key names (`ui_key_name(code)` -> xkb
keysym name, `ui_key_lookup(name, len)` -> code or `-ENOENT`). `compq` provides
the completion-record queue for virtqueue callbacks.

### `guest/virtio`

`guest/io/virtio.mlir` supplies the transport. Driver probes return 0 or a
negative errno. Single-instance drivers return `-EBUSY` for an additional
device; `vinputio` accepts up to four. Features depend on the device and
negotiated capabilities.

**Storage and memory.** `scsi` (`scsi_read(addr, lba, buf, nblocks)`,
`scsi_write(addr, lba, buf, nblocks)`, `scsi_reset()`; its event buffers
are reposted after a device reset, `scsi_events_posted()`), `fs`, a virtio-fs FUSE client
(`fs_lookup(parent, name)`, `fs_read(nodeid, fh, off, buf, len)`), `p9`, a
9P2000.L client (`p9_walk(path)`, `p9_read(fid, off, buf, len)`), `pmem` (`pmem_get(off,
len)` / `pmem_put()`, `pmem_writeback(p, len)`, `pmem_flush()`), `mem` (`vmem_plug(addr,
nb)`, `vmem_resize()`), `balloon` (inflate/deflate on configuration
interrupts, free page reporting and hinting over `phys_report_take` /
`phys_report_put`), and `iommu`, whose requests back the
virtio-iommu DMA domains (`viommu_attach(domain, ep, flags)`,
`viommu_map(domain, iova, pa, len, flags)`, `viommu_unmap`).

**Display, sound and input.** `gpu` (`gpu_surface_create(w, h, out)`,
`gpu_transfer_to_host_2d`, `gpu_resource_flush`; display connections and
resizes go on `guest/core/evbus.mlir`), `snd` (`snd_play_open(rate_hz, channels,
format, periods)` with a queue of 2 .. `SND_PLAY_MAX_PERIODS` 20 ms
periods, `snd_play_write(buf, frames)`, which
copies through the master gain of `guest/media/volume.mlir`,
`snd_capture_read(buf, frames, timeout_ns)`, `snd_pcm_format(fmt)`: the
one table of a format's container bytes, valid bits and kind, packed)
and `vinputio`
(`input_key_down(i, code)`, `input_axis(i, type, code, out)`,
`input_dev_stats(i, out)`).

**Bus and platform.** `i2c`
(`i2c_transfer(msgs, n)`: one FAIL_NEXT group per transfer), `spi`
(`spi_transfer(head, tx, rx, len)`, the head verified by the device;
`spi_head_check(cfg, head)` checks one against the configuration), `gpio`
(`gpio_get(line)`, `gpio_set(line, value)`, interrupts with
`gpio_irq_type(line, type)`, `gpio_irq_arm(line)` and
`gpio_irq_wait(line, count, timeout_ns)`), `scmi` (`scmi_call(proto, msg,
params, plen, ret, rcap)`; Base `scmi_vendor(sub, out)`,
`scmi_protocols(out, cap)`, `scmi_message_supported(proto, msg)`; Power
domain `scmi_power_state_set(domain, state, async)`,
`scmi_power_state_get(domain)`, `scmi_power_notify(domain, on)`; Sensor
`scmi_sensor_list(out, cap)`, `scmi_sensor_read(id, out)`,
`scmi_sensor_config_set(id, config)`, `scmi_sensor_trip_config(id, tp,
ctrl, value)`, `scmi_sensor_trip_notify(id, on)`; notifications with their
payloads from `scmi_event_pop(out, payload, cap)` /
`scmi_event_wait(out, payload, cap, timeout_ns)`). `scmi_ext` adds system
power (`scmi_system_power_get`, `scmi_system_power_set`) and pin control
(`scmi_pinctrl_request`, `scmi_pinctrl_configure`, `scmi_pinctrl_release`)
when the platform advertises those protocols.

**Clock and device services.** `rtcio` supplies the virtio-rtc
wall clock (`rtc_wall_ns()`, slewed at most 500 ppm on each 60 s resync;
`rtc_set_alarm(ns, cb, ctx)` with VIRTIO_RTC_F_ALARM; an OK response
shorter than its message's, `rtc_resp_need(type)`, is -EIO:
`rtc_resp_errno(status, got, need)`). `crypto` provides (`vcrypto_cipher`,
`vcrypto_aead(id, algo, op, iv, ivlen, aad, aadlen, src, srclen, dst,
dstlen, taglen)` on device sessions). `nsm` sends CBOR requests with
`vnsm_call(req, rlen, resp, cap)`, including DescribeNSM, GetRandom,
DescribePCR, ExtendPCR, LockPCR, LockPCRs and Attestation.

### `guest/net`

The stack uses 16-byte network-order addresses, with IPv4 mapped to
`::ffff:a.b.c.d` (RFC 4291). `addrtext` parses and formats literals
(`ipa_parse`, `ipa_format`). `stack` initializes protocols even without a
NIC. `net_attach()` and `net_detach()` handle binding and removal after
`net_init()`. Receive tasks survive removal; DHCP and IPv6 restart on the
new link. Detach removes learned configuration and flushes ARP, not static
addresses and routes.

**Device and packets.** `netdrv` provides `net_probe(pci)`,
`net_rx_poll(k, out, max)`, `net_xmit(pkt)`, `pkt_alloc()`,
`pkt_alloc_cap(bytes)`, `pkt_linear_len(pkt)`, `pkt_pullup(pkt)` and
`pkt_free(pkt)`. Multiqueue, RSS, hash reports, checksums, segmentation
offload and merged receive buffers depend on negotiated virtio-net features.
Do not assume a packet is contiguous: `pktring` supports attached ring
storage, scatter/gather views (`pkt_nsg`, `pkt_sg`), checksums and
linearization. `net_stat(k)` includes frame, drop and offload counters;
12/13 count RX/TX frame bytes. `net_pair_stat(k, kind)` uses 4/5 for the
pair's byte counters. `net_link_up()` uses device status when available;
otherwise an attached NIC counts as up. Changes post `EV_LINK_UP` or
`EV_LINK_DOWN` on the event bus.

- `steer` assigns flow groups to receive workers. With RSS and hash
  reports it uses the accepted indirection table (`net_rss_entries()`,
  `net_rss_entry(i)`). On a single queue pair with multiple CPUs, software
  steering uses `net_flow_hash(frame, len)` and jump consistent hashing.
  Multiqueue without usable hash reports processes frames where they arrive.
- `netcoal` tunes RX notification coalescing when supported; per-queue
  settings require `VQ_NOTF_COAL`. With just `NOTF_COAL` the setting is
  device-wide. `net_coal_set` overrides adaptive tuning; `net_coal_get`
  reads the parameters.
- `txsched` combines Deficit Round Robin, token buckets, pacing and CoDel:
  `txs_create(quantum, perturb)`, `txs_set_class(ts, class, weight, rate, burst)`,
  `txs_enqueue(ts, pkt, class, flow, now)`, `txs_dequeue(ts, now)`,
  `txs_next_ns(ts, now)`, `txs_destroy(ts)`.

**IP.** `net_input(pkt)` demultiplexes Ethernet into `arp`, `ip4` and
`ip6`; it drops VLAN-tagged frames. IP reassembles fragments before
protocol dispatch (`ip_register_proto`, `ip_register_proto_sg`).
`ip_output(pkt, src16, dst16, proto, csum_off)` sends a transport packet.
For RFC 1071 checksums use `inet_csum_add(sum, p, len)` for even-aligned
pieces or `inet_csum_add_at(sum, p, len, odd)` across arbitrary boundaries,
then `inet_csum_fold`. `icmp_quote_len(pkt, room)` bounds an ICMP error's
quote to the head buffer starting at the IP header.

`icmp4` and `ip6` implement ICMPv4 and ICMPv6. IPv6 includes Neighbor
Discovery, SLAAC and `ip6_wait_ll(timeout_ns)` for the link-local address.
`igmp` manages host memberships and reports (IGMPv3 and MLDv2). `route`
owns addresses, routes and path MTU: `route_add(dst16, plen, gw16, metric)`,
`route_lookup(dst16, nexthop16, src16)`, `pmtu_get`, `pmtu_update`.
`net_addr_class(a16)` returns a bit mask: 1 local address, 2 broadcast,
4 some IPv4 address configured.

**UDP.** Use `udp_open()`, `udp_bind(sock, a16, port)`, optionally
`udp_connect`, then `udp_sendto(sock, a16, port, buf, len)` and
`udp_recvfrom(sock, buf, cap, from16, port_ptr, timeout_ns)`, followed by
`udp_close`. Receive has one reader per socket, truncates to `cap`, polls
at timeout zero and waits indefinitely at a negative timeout.
`udp_set_notify(sock, wait)` lets several sockets wake a common waiter.
`udp_set_reuse` must precede bind for shared ports. `udp_join_group` and
`udp_leave_group` take `(sock, group, source)` for multicast. DF is a socket
option (`udp_set_dontfrag`); ECN is per datagram: ordinary sends are
Not-ECT, `udp_sendto_ecn(sock, a16, port, buf, len, cp)` overrides this,
and `udp_set_pkt_callback` delivers incoming ECN. Receive callbacks must
not block.

**Configuration and name service.**

- `dhcp_start()` and `dhcp_wait(timeout_ns)` use the event bus for lease
  acquisition. `sntp_sync(server16, port, timeout_ns)` maps Kiss-o'-Death
  DENY/RSTR to `-EACCES` and RATE to `-EBUSY`. `civil_ns()` returns UTC
  nanoseconds since 1970, using the RTC before synchronization or returning
  `-ENODATA` if neither time source is available.
- `dns_resolve(name, namelen, qtype, out16, timeout_ns)` resolves A or
  AAAA. `dns_resolve_all(name, namelen, family_mask, out, max, timeout_ns)`
  can query both concurrently (mask 1 A, 2 AAAA) and writes at most `max`
  addresses. The resolver supports EDNS(0), randomized case on UDP, TCP
  retry on truncation (RFC 7766), and positive and negative caching.
  `dns_set_tls(addr16, port, auth_name, len)` enables DNS over TLS (RFCs
  7858 and 8310): strict authentication with a name, opportunistic without
  one. A null address disables it.
- `dns_blocked(name, namelen)` checks the name and its parent domains
  before cache lookup or transmission. The resolver returns `-EACCES` on
  a match. `dnsblock` scans right to left, probing an Xor8 filter per label
  and confirming hits by Eytzinger search. `r0-gen dnsblock` reads
  `guest/net/dns_blocklist.txt`. `dnstop` tracks suffixes for `net dns --top`.

**TCP.** `tcp_timer` initializes the protocol (`tcp_init`) and handles
its timers. `tcp_in` processes `tcp_input(pkt)`, `tcp_rbuf` reassembles
and detects duplicates, and `tcp_conn` owns connection state, accept
queues and `tcp_stat(k)`. `tcp_out` implements SACK, D-SACK detection of
spurious retransmits (RFC 3708), the Eifel response (RFC 4015), RACK-TLP
(RFC 8985), PRR (RFC 9937), NewReno recovery without SACK, RTO and, on
eligible paths, TCP segmentation offload (`HOST_TSO4` or `HOST_TSO6`).
`tcp_cc` supplies RTT estimation and TCP pacing. TCP and QUIC share `cc`:
CUBIC (initial default), NewReno, BBR, Vegas and LEDBAT. `cc_by_name`,
`cc_set_default`, `cc_on_ack`, `cc_on_congestion`, `cc_on_ecn`,
`cc_on_lost` and `cc_on_persistent` are common entry points.

`socket` wraps the blocking operations; nonblocking operations live in
`tcp_conn`:

- `tcp_listen(a16, port, backlog)`, `tcp_accept_queues(listener)`,
  `tcp_accept(listener, q, timeout_ns)` and `tcp_connect(a16, port, timeout_ns)`.
  Use `q = -1` for a general acceptor or one acceptor per numbered subqueue.
  `net_connect_name(name, namelen, port, timeout_ns)` in `connect` handles
  literals and Happy Eyeballs v2 (RFC 8305).
- `tcp_send(sock, buf, len, timeout_ns)` and `tcp_recv(sock, buf, cap, timeout_ns)`
  copy bytes. `tcp_recv_view(sock, sg, timeout_ns)` exposes readable ring
  bytes through two `@sg` entries; release them with `tcp_recv_consume(sock, n)`.
  `tcp_send_urgent` sets the urgent pointer after the data (RFC 9293
  §3.8.5). Receive stops at the mark; `tcp_urgent_mark` counts bytes before
  it and `tcp_recv_oob` reads the out-of-band byte unless OOBINLINE is set.
- `tcp_setopt(sock, opt, val)` controls NODELAY, keepalive, TLS transport
  timeout, OOBINLINE and congestion control. `tcp_peer` and
  `tcp_info(sock, out)` (`TCP_INFO_WORDS` words) inspect a socket.
  `tcp_shutdown(sock, how)` closes read (0), write (1) or both (2);
  `tcp_close(sock)` releases the socket.

**HTTP and WebSocket.** `http` and `ws` handle HTTP/1.1 messages and
WebSocket framing. `httpd_start(http_port, https_port)` skips zero ports;
HTTPS waits for the persistent TLS identity. Each accept subqueue has an
acceptor; connections run as continuations. `httproute` shares handlers
with HTTP/3: `http_route_add(methods, path, plen, match, handler)`,
`http_dispatch(req, resp)`, `http_resp_body(resp, off, out, n)` and
`http_resp_release(resp)`. GET and HEAD on `/` serve status. GET on `/ws`
upgrades a valid HTTP/1.1 request to WebSocket echo; HTTP/3 returns 501
(no extended CONNECT). `/echo` and `/bytes/` are test routes only.

`http_get(host, port, path, out, cap, timeout_ns, tls_cfg, info)` uses
`net_connect_name` except for plain HTTP to the local listener by local
address or `localhost`, which calls `http_call` directly. A TLS client
configuration selects HTTPS. Optional `info` is eight i64 words: suite,
group, resumption flag, certificate length and the 32-byte certificate digest.

**Private messages (§11.1).** `noise` implements the IK handshake for
`Noise_IK_25519_ChaChaPoly_SHA256` (Noise revision 34): `noise_ik_init`,
`noise_ik_write1`, `noise_ik_read1`, `noise_ik_write2`, `noise_ik_read2`,
`noise_split`. Cipher states use `noise_cs_init`, `noise_cs_encrypt`,
`noise_cs_decrypt` and `noise_cs_clear`. `noise_cs_take_aead` transfers
ownership for explicit-counter `noise_aead_seal` and `noise_aead_open`.

`msg_init(priv32, port)` and `msg_add_peer(ep, pub32, a16, port)` set up
reliable messages over UDP between configured peers. `msg_send(ep, pub32,
buf, len, timeout_ns)` accepts up to 1 MiB. Success means the peer
acknowledged delivery; a timeout does **not** rule out delivery. One
receiver per endpoint calls `msg_recv_view(ep, from32, &ptr, timeout_ns)`
and returns the reassembly buffer with `msg_release(ptr)`. Finish with
`msg_close(ep)`. The transport combines fragment SACK, Homa-style grants
(Montazeri et al., SIGCOMM 2018), SIRD-style credit (Prasopoulos et al.,
NSDI 2025), a sender congestion window, RACK/DupThresh and RTO. It uses an
RFC 6479 replay window and a new handshake after 120 s or 2^60 packets.

### `guest/net/quic`

QUIC v1 (RFCs 9000, 9001 and 9002) supports client and server endpoints,
optional DATAGRAM frames (RFC 9221) and HTTP/3 (RFC 9114).

**Endpoint and ownership.** Create an endpoint with
`quic_ep_new(port, is_server, tls_cfg, app)`. Either drive shard 0 yourself
with `quic_ep_poll(ep, limit)` or call `quic_ep_start(ep)` to run up to
64 shards, one per CPU. Each shard owns its connections, timers and
callbacks. The UDP callback routes packets to shard mailboxes by destination
connection ID. Client connections (`quic_ep_connect(ep, addr16, port)`)
go to a least-loaded shard on a started endpoint.

- Configure new connections with `quic_ep_set_limits(ep, win, stream_win, bidi, uni)`,
  `quic_ep_set_idle(ep, ms)`, `quic_ep_set_cc(ep, id)` and
  `quic_ep_set_early_data(ep, enable, ctx, len)`. Stream windows are powers
  of two from 4 KiB through 16 MiB; `bidi + uni` cannot exceed 256.
  `quic_ep_set_retry(ep, policy)` selects never (0), always (1) or under
  load (2). A server can set a second, preferred IPv4 port with
  `quic_ep_set_preferred(ep, port)` before starting.
- Application calls belong on the owning shard: in `on_established`,
  `on_readable`, `on_writable`, a posted call, or between polls if driving
  the endpoint yourself. Do not use a connection after `on_closed`.
  `quic_ep_post(ep, fn, ctx)` schedules `fn(ctx, shard)` **once per shard**
  and returns `-EBUSY` if a call is pending. From there,
  `quic_ep_each(shard, fn, ctx)` visits that shard's nonclosing connections.
- `quic_ep_stat(ep, k)` and `quic_ep_shard_stat(ep, i, k)` expose aggregate
  and worker counters. `quic_ep_stop(ep)` stops workers, reports remaining
  closures and frees sockets and endpoint, not the caller's TLS template.
  `quic_ep_tls_cfg` references a snapshot renewed on `tls_config_gen` changes.

**Streams and datagrams.** `api` exposes `quic_stream_open(conn, bidi)`,
`quic_stream_send(conn, sid, data, len, fin)` and
`quic_stream_recv(conn, sid, buf, cap, fin_out)`. A short send has not
committed FIN. `quic_stream_send_span(conn, sid, &ptr)` and
`quic_stream_send_commit(conn, sid, k, fin)` let a producer fill the send
ring directly. `quic_stream_unacked(conn, sid)` arms `on_writable` for
acknowledgment progress while bytes remain. `quic_stream_reset`,
`quic_stream_stop_sending` and `quic_stream_reset_code` handle cancellation.
`quic_conn_key_update`, `quic_conn_migrate`, `quic_conn_close(conn, code,
reason, len)` and `quic_conn_abort` operate on the connection.

`quic_ep_set_datagram(ep, max)` advertises a maximum **frame** size on
new connections (0 disables it, the default). The receiver rejects frames
0x30/0x31 above that limit or without negotiation. `quic_conn_datagram_send(conn,
data, len)` also caps payloads at 1100 bytes and queues at most eight;
1-RTT packets containing them are ack-eliciting and congestion controlled
but the data is never retransmitted. The eight-entry receive queue drops
the oldest on overflow. `quic_conn_datagram_recv(conn, buf, cap)` returns
`-EAGAIN` when empty or `-EMSGSIZE` and discards a payload larger than `cap`.

**Wire and transport internals.**

- `varint` and `packet` implement `quic_varint_get`, `quic_varint_put`,
  `quic_parse_header(p, len, short_dcid_len, hdr)`, `quic_write_long`,
  `quic_write_short`, `quic_write_vn`, `quic_pn_len` and `quic_pn_decode`.
  `quic_initial_keys`, `quic_keys_init` and `quic_keys_next` supply packet
  keys. `quic_seal_packet` or `quic_sealq_add` / `quic_sealq_flush` seal
  packets; `quic_hp_remove` and `quic_open_job` prepare received packets
  for batch opening. AES-GCM and ChaCha20-Poly1305 use AES and ChaCha20
  header masks respectively. `quic_write_retry`, `quic_retry_tag` and
  `quic_retry_verify` implement Retry integrity (RFC 9001 §5.8).
- `token` implements `quic_token_seal` and `quic_token_open`. Retry binds
  address, port, original DCID and Retry SCID. NEW_TOKEN binds the IP, not
  the port; the endpoint accepts it once within 24 hours. `quic_reset_token`
  derives a 16-byte reset token from a connection ID. Unknown short-header
  traffic goes through reset detection before a rate-limited, shorter
  stateless reset can be sent (`quic_reset_match`, `quic_stateless_reset`).
- `conn` drives TLS per encryption level, validates transport parameters
  and handles Retry, 0-RTT, idle timeouts, closing and draining.
  `quic_conn_session`, `quic_conn_early` and `quic_stream_early` expose
  resumption and early-data state. On rejection the sender rewinds streams
  and resends under 1-RTT limits without a congestion penalty. Excess
  streams wait for MAX_STREAMS and signal STREAMS_BLOCKED.
- `conn_frames` manages DATAGRAM queues, the stream map and frame ACK/loss
  callbacks. `stream` tracks send, acknowledgment and retransmission ranges,
  receive reassembly, final size and flow control using `rangetree`.
  `qc_stream_consumed` accounts for discarded data as well as reads.
- `conn_paths` manages NEW/RETIRE_CONNECTION_ID, shard CID mappings,
  validation by PATH_CHALLENGE / PATH_RESPONSE, NAT rebinding, migration
  and preferred addresses. DPLPMTUD (RFC 8899) starts at 1200 bytes,
  probes with PING and PADDING, narrows a failed size by binary search to
  within 16 bytes and retries the search after 600 s. Three consecutive
  losses of larger ack-eliciting packets without an intervening large ACK
  reset the size to 1200. `quic_conn_stat(conn, k)` includes 0-RTT state
  (25), shard (38), validated datagram size (39) and black holes (40).
- `recv` and `send` handle coalescing, padding, packet-number ranges
  (`quic_pn_seen`, `quic_pn_record`), ACK decoding (`quic_ack_parse`), ECN,
  key phases, probes and the per-path threefold anti-amplification limit.
  `qc_recv_batch` opens consecutive packets with common keys together,
  then processes results in order. `recovery` tracks ack-eliciting or
  in-flight packets in per-space rings, estimates RTT, schedules PTO and
  validates ECN. A lost PMTU probe is not a congestion signal. The pacer
  (`qr_pace_release`) uses the controller rate or 1.25 × cwnd / smoothed RTT,
  with a burst capped at the initial window.

**QPACK (RFC 9204).** `qpack` implements both directions, RFC 7541 Huffman
coding, `qpack_static_find`, dynamic insertions, duplicates, Known Received
Count and blocked-stream limits. The encoder evicts only acknowledged,
unreferenced entries.

- `qpack_dec_new(max_capacity, max_blocked)`, `qpack_dec_encoder_input`,
  `qpack_dec_section(dec, sid, block, len, cb, ctx)`: on result 1 retain
  the block and retry when `qpack_dec_unblocked` names the stream, or use
  `qpack_dec_cancel`. Drain `qpack_dec_out` and release with `qpack_dec_free`.
- `qpack_enc_new(flags)`, `qpack_enc_settings(enc, peer_capacity, peer_blocked)`,
  `qpack_enc_decoder_input`, `qpack_enc_section(enc, sid, fields, n, out, cap)`,
  `qpack_enc_out` and `qpack_enc_free` are the encoder counterparts.

**HTTP/3.** `h3_start(port, cfg)` takes ownership of a supplied server
configuration. A null configuration starts asynchronously with the persistent
ECDSA identity. The server advertises a 4096-byte QPACK table and 16 blocked
streams, rejects connection-specific headers and writes `httproute` bodies
directly into stream buffers. `h3_early(policy)` controls 0-RTT; tickets bind
SETTINGS and the server only serves GET and HEAD early, returning 425 for
other early methods (RFC 8470). `h3_endpoint()` and `h3_stat(k)` expose
configuration and counters. `h3_shutdown()` sends GOAWAY on current
connections, rejects later request streams there with `H3_REQUEST_REJECTED`
and closes with `H3_NO_ERROR` after requests finish and GOAWAY is acknowledged.
It does not stop new connections.

`h3client` takes a zeroed `@h3_req` (`guest/layout/h3_client.mlir`) in
`h3_request(url, ulen, req, body, cap)`. It returns the final status or
negative error; `body` receives response bytes. The default is GET, with
literal addresses or DNS (A, then AAAA), certificate verification and a
10 s timeout. A custom TLS template must supply its own ALPN `h3`, trust,
server name and session; those connections bypass the pool. Session input
and output support resumption. A caller must explicitly opt in to replay of
unsafe methods. An early 425 triggers one retry after the handshake.

The LRU pool holds up to eight idle connections by authority, resolved
address and port. GOAWAY drains a connection; requests known not to have
been processed can be retried elsewhere. Use `h3_pool_stat(k)`,
`h3_pool_migrate()` and `h3_pool_close_all()`. For HTTP Datagrams (RFC 9297),
`h3_request_open(url, ulen, req, body, cap, hout)` keeps the stream open for
`h3_datagram_send(h, data, len)` and `h3_datagram_recv(h, buf, cap, timeout_ns)`
until `h3_request_close(h)`. Sending requires both peer QUIC DATAGRAM
support and `SETTINGS_H3_DATAGRAM`.

### `guest/net/tls`

**Configuration.** `tls_config_new(is_server)` defaults to TLS 1.3 suites
0x1301, 0x1303 and 0x1302 in that order and groups X25519MLKEM768, X25519
and secp256r1. `tls_config_set_suites`, `tls_config_set_groups` and
`tls_config_set_alpn` override negotiation settings. Clients default to
verification against the compiled-in trust store and `civil_ns()`.
`tls_config_set_server_name(cfg, name, len)` supplies the reference DNS
name or IP literal. `tls_config_set_trust`, `tls_config_set_verify` and
`tls_config_set_time` control validation; turning off chain verification
is not peer authentication.

`tls_config_set_cert(cfg, chain, n, key_type, key)` accepts an Ed25519 seed
(1), ECDSA P-256 scalar (2) or ML-DSA-65 private key (3). Servers present
credentials; clients can answer CertificateRequest.
`tls_config_set_client_auth(cfg, mode)` disables (0), requests (1) or
requires (2) client certificates. `identity` supplies self-signed server
credentials via `tls_identity_get` and `tls_identity_get_mldsa`, each taking
`(&cert, &len, &key)`. First issuance needs a mounted store, wall clock and
usable address; `-EAGAIN` means not ready. Credentials persist through
`sysobj_get` and `sysobj_put` in `guest/net/sysobj.mlir`.

`tls_config_ref` and `tls_config_free` acquire and drop references.
Setters change `tls_config_gen`. `tls_config_dup` copies key material and
the early-data context, not the certificate chain, trust anchors, session,
strike register or ticket-key context. Keep referenced storage and the
owning template alive while snapshots use them.

**Byte streams.** `tls_conn_new(cfg, tctx, send_fn, recv_fn)` binds a
transport. `tls_handshake(conn)` and `tls_read(conn, buf, cap)` can return
`-EAGAIN` with state preserved. Read returns zero on peer `close_notify`.
`tls_read_view(conn, &ptr)` with `tls_read_consume(conn, n)` avoids a copy;
consume the view before the next read or handshake. Use `tls_write(conn,
buf, len)`, `tls_key_update(conn, request_peer)`, `tls_close(conn)` to send
`close_notify`, then `tls_conn_free(conn)` to release the connection.

**Handshake and records.** `hs_common`, `hs_client` and `hs_server` share a
record-independent state machine (RFC 8446), including HelloRetryRequest,
SNI, ALPN, X.509 validation and ticket-based PSK resumption. Create it with
`tls_hs_new(cfg, ctx, secret_fn, emit_fn)` and, for QUIC, call
`tls_hs_set_quic(hs, tp, tplen)` before `tls_hs_start(hs)`. Feed
`tls_hs_input(hs, level, data, len)`; `tls_hs_peer_cert(hs, &ptr)` exposes
the leaf and `tls_hs_session(hs, out)` copies a received ticket into a
`@tls_session` for `tls_config_set_session`. Release with `tls_hs_free`.

`tls_config_set_early_data(cfg, enable, ctx, ctxlen)` applies only to QUIC.
The level-1 early secret goes to `secret_fn`. `tls_hs_early` reports none,
offered, accepted or rejected; `tls_hs_early_tp` exposes remembered server
transport parameters. Server checks include the suite, ALPN, context,
absence of HelloRetryRequest, a shared replay register and agreement of
ticket ages within 10 s. That tolerance is not the ticket lifetime.

`record` implements `tls_record_seal`, `tls_record_seal_batch` and
`tls_record_open_batch(a, recs, n, lens, types)` (up to eight records;
returns the first failing index or `n`). `tls_err_alert` maps local errors
to alerts. `keysched` implements HKDF and the transcript hash
(`tls13_expand_label`, `tls13_derive_secret`, `tls_th_hash`); `wire`
provides big-endian cursors with sticky errors (`tls_rd_init`, `tls_wr_init`,
`tls_wr_open`, `tls_wr_close`).

### `guest/store`

The object store (§§12–15) uses 4 MiB log segments, per-shard copy-on-write
B+trees, commit chains and checkpoints. `store_api` provides `store_boot()`
(mount the main block device or format a blank one), `store_default()`
(possibly null), `store_shards`, `store_objects` and `store_stat`.
`store_sb` handles volume construction, recovery and maintenance:
`store_format(dev, shards, pmem_off, pmem_len)` accepts 1–8 shards and
keeps metadata on disk when `pmem_len` is zero. `store_mount(dev, out_st)`
returns `-ENOENT` if no valid superblock is found.

**Visibility and durability.** An ordinary object write can be visible in
RAM before it is durable. `store_log` implements `store_commit(st, shard)`
(the `data.cow_commit` target). `store_ticket(st, shard)` identifies the
current group; `store_wait_durable(st, shard, ticket)` waits for its commit.
`store_frontier(st, out, max)` reports durable positions by shard.
`store_sync(st)` publishes pending partition edits, commits every shard and
checkpoints. `store_unmount(st, sync)` with zero discards uncommitted state.

`txn_begin(st)` batches `txn_write(txn, oid, off, data, len)` (copies input),
`txn_create`, `txn_delete` and collection, index and name edits. End with
`txn_commit(txn)` or `txn_abort(txn)`. Cross-shard transactions acquire
participants in ascending shard order and use two-phase commit. Recovery
applies prepared records only with the coordinator's commit decision.

**Objects and versions.** IDs encode `shard << 56 | sequence`. `object`
provides `obj_create(st, shard, data, len)`, `obj_write(st, id, off, data, len)`,
`obj_append`, `obj_truncate`, `obj_size`, `obj_read(st, id, off, buf, len)`
and `obj_delete(st, id)`. Unwritten chunks read as zero. A successful
`obj_read_view(st, id, off, hint, &ptr, &ref)` exposes bytes to the end of
one chunk; return the reference with `cache_release(ref)`. `obj_clone(st, id)`
can clone an object snapshot; `obj_clone_to(st, id, shard)` places a clone
on a chosen shard. `obj_clone_range(st, src, soff, dst, doff, len)` can
share whole chunks when offsets agree modulo 64 KiB.

`snapshot` versions entries of the object and collection trees over
`[birth, death)` epochs. `obj_snapshot(st, id)`, `store_snapshot(st, shard)`
and `store_snapshot_all(st)` capture one object, one shard or the volume.
Read with `obj_snapshot_read(st, snap, off, buf, len)`,
`obj_snapshot_size(st, snap)`, `snap_read(st, snap, id, off, buf, len)` or
`snap_coll_get(st, snap, coll, key)`. Names and origin mappings are not
versioned by this mechanism. `obj_snapshot_delete(st, snap)` queues history
sweeps; `store_reclaim(st)` performs them without waiting for maintenance.

**Indexes and typed objects.**

- `collection` provides `coll_put(st, shard, coll, key, oid)`,
  `coll_get(st, shard, coll, key)`, `coll_scan`, `coll_load` and `sidx_scan`.
  `partition` batches range-partitioned updates: `pcoll_put` and `pcoll_del`
  publish at batch close; `pcoll_flush(st, coll)` forces publication.
  `pcoll_get`, `pcoll_scan`, `pcoll_parts`, `pcoll_split` and `pcoll_load`
  operate on the logical collection. `coll_set_policy` selects relationship
  only (default), root or traced ownership. `store_trace_gc` can collect
  managed objects no root reaches.
- `view` associates names with IDs (`view_link`, `view_mkdir`, `view_unlink`,
  `view_rename`, `view_resolve`, `view_list`, `view_list_prefix`) and offers
  `view_by_type` and `view_by_time`. `origin` records imported identities
  (`obj_import`, `obj_origin`, `obj_by_origin`). `attr` supplies `attr_set`,
  `attr_del`, `attr_scan`, `attr_find` and `attr_select`.
- `obj_create_kind` and `obj_class` distinguish typed objects. `asset`
  associates media descriptors via `obj_asset_set` and `obj_asset_get`.
  `tcol` implements `obj_col_scan(st, oid, lo, hi, sel, max)` and
  `obj_col_sum(st, oid, out)` on i64/f64 columns. Block summaries can avoid
  decoding; eligible i64 blocks may run on a Venus compute context under
  `tcol_device` policy. `tcoltab` supplies `obj_tab_scan` and `obj_tab_sum`
  for multicolumn i64 tables created with `obj_create_table`.

**Storage path.** `bptree` provides `bpt_get`, `bpt_put`, `bpt_first_ge`,
`bpt_scan`, `bpt_flush` and `bpt_load`. `extent` encodes, checks and loads
chunks (`extent_encode`, `extent_decode`, `extent_load`). Ordinary byte
objects use 64 KiB logical chunks; small overwrites can append deltas up to
2048 bytes before a full rewrite. CRC-32C protects stored bytes. Whole-chunk
deduplication checks both BLAKE3-128 fingerprints and content. `obj_cdc_mark`
queues background content-defined deduplication; `store_cdc_dedup` runs it
explicitly using FastCDC (Xia et al., USENIX ATC 2016).

`codec` weighs CPU and device cost per shard to choose raw bytes, LZ4 level
1 or 9, or Zstandard level 3. Cold rewrites can use Zstandard level 19 and
trained dictionaries (`store_dict_train`, `store_dict_current`). `cleaner`
ranks sealed segments by `(1 − u) × age / (1 + u)` for live fraction `u`
(Rosenblum and Ousterhout, 1992); `cleaner_pass(st)` relocates live extents
by ID. `cache` stores decompressed chunks in shards. `cache_get(key, dst,
off, len)` copies; `cache_get_ref` pins. `cache_set_policy` selects
W-TinyLFU (default), S3-FIFO or SIEVE.

**Optional protection.** `store_crypt_enable`, `store_crypt_unlock`,
`store_crypt_lock` and `store_crypt_state` manage extent encryption, not
whole-device encryption. Argon2id derives a wrapping key; new stored
payloads use AES-256-GCM-SIV after compression and `st_fp` uses keyed
fingerprints. Metadata remains plaintext. Enabling converts inline data;
older external extents are sealed as the cleaner relocates them while
unlocked. `store_set_mirror` places a second payload copy in another
segment on the **same** device. `store_scrub` checks device data and can
repair from a good copy; mirroring does not cover loss of that device.

### `guest/crypto`

These are guest primitives and the backing functions for `algo.hash` and
`algo.aead_*`. CPU-specific implementations are selected by feature, not
required of every boot. `guest/core/cpufeat.mlir` supplies `cpu_features()`.

- **Hashes and derivation.** `sha256_digest(out32, data, len)`,
  `sha384_digest`, `sha512_digest`, `sha3_256`, `sha3_512`,
  `shake256(out, outlen, in, len)`, `blake2b` and `blake3_digest` have
  streaming counterparts. `blake3_init_keyed`, `blake3_keyed_hash` and
  `blake3_derive_key(context, clen, km, kmlen, out, outlen)` cover keyed
  use. `hmac` provides `hmac_sha256`, `hmac_sha384`, `hkdf_extract` and
  `hkdf_expand(hl, okm, len, prk, info, infolen)`. `argon2id` implements
  password-based derivation. SHA-1 is for fixed legacy protocol fields
  such as the WebSocket accept key, not collision resistance.
- **Authenticated encryption.** `aead_new(kind, key)` accepts AES-128-GCM
  (0), AES-256-GCM (1) or ChaCha20-Poly1305 (2). `aead_seal` and `aead_open`
  take `(ctx, nonce, aad, aad_len, in, len, out)` and return i32. Seal
  appends a 16-byte tag; open includes the tag in `len` and returns 0 on
  success or −1 on rejection, leaving output untouched. `aead_free` wipes
  and frees a context. `chacha20poly1305_seal` and `chacha20poly1305_open`
  take a key instead of a context. `gcmsiv` provides the store's distinct
  `gcmsiv_init`, `gcmsiv_seal` and `gcmsiv_open` (RFC 8452).
- **Batching.** `offload` selects inline, task-parallel or eligible
  virtio-crypto execution for `aead_seal_batch` and `aead_open_batch`.
  A batch opening in place stays on the CPU. `gcm_seal_batch` and
  `gcm_open_batch` interleave records. `aes` includes VAES, AES-NI and
  bitsliced paths; GHASH and POLYVAL can use carry-less multiplication
  or `clmul64_ct`. `chacha`, `blake3` and `sha256` also dispatch by CPU.
- **Public keys.** `x25519(out, scalar, u)`, `x25519_base`,
  `ed25519_public_key(pk, seed)`, `ed25519_sign(sig, msg, len, seed, pk)`
  and `ed25519_verify(sig, msg, len, pk)` use `fe25519`. Supply the public
  key corresponding to the signing seed. `p256` implements
  `ecdsa_p256_keygen`, `ecdsa_p256_pubkey`, `ecdsa_p256_sign` (RFC 6979),
  `ecdh_p256` and `p256_verify`. `ecdsa_verify_der(curve, hash, hlen, sig,
  siglen, pub, publen)` supports P-256, P-384 and P-521. Other interfaces
  include `ecdsa_sig_der`, `rsa_pkcs1_verify`, `rsa_pss_verify`,
  `mlkem768_keypair_derand`, `mlkem768_encaps_derand`, `mlkem768_decaps`,
  `mldsa65_keypair_derand`, `mldsa65_sign` and `mldsa65_verify`.
- **Certificates.** `x509_cert_parse(der, len, c)` parses DER.
  `x509_verify_chain(certs, n, anchors, na, host, hostlen, now_s, purpose,
  leaf_key_out)` checks a leaf-first chain of 1–8 certificates against the
  supplied anchors (RFC 5280 subset; 1 TLS server, 2 TLS client). The build
  runs `r0-gen certs` on `guest/crypto/trust.pem` unless `R0_CA_BUNDLE`
  selects another bundle.
- **Randomness and secret handling.** `rng_init()` seeds from virtio-rng
  and RDSEED and halts if neither supplies entropy. `rng_bytes(out, len)`
  and `rng_u64()` use per-CPU ChaCha20 generators. `rng_stats` reports
  reseeds, VM generation changes and resumes. `ct_memeq`, `ct_select` and
  `ct_wipe` implement comparison, selection and explicit erasure.
  `native.value_barrier` hides a selection bit from LLVM before mask
  construction. Public-input verification can be variable-time.

### `guest/lib/algo`

`gcd` uses Euclid's algorithm on u64; `isqrt` computes the floor of the
unsigned square root by Newton iteration. `kahan_sum_f64(p, n)` uses
Neumaier compensated summation. `scan_inclusive_i64(p, n)` and
`scan_exclusive_i64(p, n)` replace a caller-owned array with wrapping prefix
sums. `slidmax` implements Nichols' three-sample running minimum, used by
RTT tracking: `wmin_reset(f, t, v)`, `wmin_update(f, win, t, v)` and
`wmin_get(f)` on `@winmin`. Times must be nondecreasing.

### `guest/lib/compress`

Byte codecs take `(dst, cap, src, len, …)` and return bytes written or a
negative error. `codecws` caches per-CPU workspaces and registers a memory
pressure shrinker (`codec_ws_get(kind, n)`, `codec_ws_put(kind, p)`,
`codec_ws_stat(k)`). LZ4 and Zstandard back `data.extent_encode` and
`data.extent_decode`.

- **DEFLATE and zlib (RFCs 1951 and 1950).** `deflate_encode(dst, cap,
  src, len, level, last)` accepts levels 0–9. `inflate_stream(dst, cap, src,
  len, used, last)` reports consumed input through `used`. `last = 1`
  denotes a whole stream through the final block; 0 denotes an independent
  nonfinal segment. `zlib_encode(dst, cap, src, len, level, segs, nseg)`
  needs at least one `@zlib_seg` with ascending data ends through `len`;
  it fills the compressed ends. `zlib_decode(dst, cap, src, len, segs, nseg)`
  can inflate known independent segments in parallel or use `nseg = 0`
  for an ordinary stream. It checks Adler-32 and rejects preset dictionaries.
- **LZ4.** `lz4_encode(dst, cap, src, len, level)` uses a fast matcher at
  level 1 and hash chains at 2–9. Below `LZ4_FRAME_MIN` it emits a bare
  block; larger inputs use a frame of independent blocks. `lz4_decode(dst,
  cap, src, len)` recognizes a frame sequence by its magic, otherwise one
  bare block. Failure returns −1.
- **Zstandard (RFC 8878).** `zstd_encode(dst, cap, src, len, level)`
  accepts 1–22. `zstdmatch` covers fast, double-fast, greedy/lazy hash-chain
  and binary-tree optimal parsers. Blocks can use Huffman literals and FSE
  sequences with predefined, RLE, compressed or repeat tables. At
  `ZSTD_PAR_MIN` the encoder starts splitting input into `ZSTD_JOB` jobs;
  each emits an independent single-segment frame with content size and
  checksum. `zstd_decode(dst, cap, src, len)` concatenates frames, ignores
  skippable frames, handles raw, RLE and compressed blocks, repeat offsets
  and table reuse, and can parallelize sufficiently large known-size frames.
  `zstd_compress_dict` and `zstd_decompress_dict` append `(dict, dlen)`
  to the corresponding signatures. `zdict_train(samples, sizes, ns, dict,
  cap, id)` uses fastCover. `sk_compute` and `sk_match` compare 12-feature
  content sketches for dictionary choice.

Zstandard errors: −1 output full, −2 truncated input, −3 malformed frame
or block header, −4 invalid entropy table, −5 corrupt bitstream, −6 invalid
back-reference, −7 allocation or encoder size limit, −8 checksum mismatch,
−9 missing or wrong dictionary ID, −10 invalid level, −11 malformed
formatted dictionary.

**Columns.** `vi_encode` and `vi_decode` handle varints, `vi_senc` and
`vi_sdec` zigzag. `delta_scan` and `dod_encode` / `dod_decode` support
deltas and delta-of-delta. `alp_encode` / `alp_decode` scale integers with
exceptions; `alpf` and `alprd` implement lossless binary64 ALP and ALP-RD
(Afroozeh, Kuffo and Boncz, SIGMOD 2024). `ffor_pack`, `ffor_unpack`,
`ffor_select` and `ffor_sum` use FastLanes frame-of-reference blocks of up
to 1024 integers. `run_total`, `run_sum`, `run_range_count` and `run_pick`
operate on run-length columns.

### `guest/lib/container`

Constructors, ownership and synchronization differ by structure:

- `hashmap` is a Swiss-style u64 map with incremental growth and in-place
  tombstone purges. `hm_create(cap)` reserves `cap` live entries without
  further allocation at that size. Use `hm_put(m, key, val)`, `hm_get(m,
  key, out)`, `hm_del` and `hm_destroy`. `hm_get_batch(m, keys, n, vals)`
  pipelines groups of eight, returns a hit mask for up to 64 keys and
  leaves missing values untouched. `tinymap` holds eight entries inline
  before growing (`tm_get`, `tm_put`, `tm_del`, `tm_clear`).
- `lfhash` is a lock-free set over Harris lists with SCOT traversal.
  `lfh_new(bits, fn)` creates it. Acquire a record from `lfh_dom` for
  `lfh_insert`, `lfh_find` and `lfh_remove`. A found node stays protected
  until the record's next set operation or `cr_release`; take a reference
  before retaining it longer.
- `art` is an adaptive radix tree for 1–255 byte keys in unsigned lexical
  order (`art_new`, `art_put`, `art_get`, `art_del`, `art_scan`, `art_free`).
  `xarray` maps u64 IDs to non-null pointers (`xa_store`, `xa_load`,
  `xa_find`, `xa_erase`, `xa_destroy`). `rangetree` stores half-open signed
  intervals. `rt_new(limit, policy)` selects exact failure (`RT_FAIL`),
  dropping the lowest range (`RT_DROP`) or merging across the smallest gap
  (`RT_MERGE`, an overapproximation). Use `rt_add`, `rt_remove`, `rt_next`,
  `rt_contains`, `rt_covers` and `rt_free`.
- `bitset` provides `bset_set`, `bset_clear`, `bset_test` and `bset_count`.
  `roaring_from_sorted(keys, n)` builds a Roaring bitmap from u64 keys;
  `roaring_and`, `roaring_or`, `roaring_optimize`, `roaring_cardinality`,
  `roaring_foreach(r, cb, ctx)` and `roaring_free` support attribute queries.
  `bloom_new`, `bloom_add`, `bloom_maybe`, `bloom_full` and `bloom_free`
  implement a blocked membership filter without deletion. `xor8_contains`
  probes a generated static filter. Positive filter hits need confirmation
  when exact results matter.
- `lru_map` is a bounded, interrupt-safe cache with per-entry expiry:
  `lru_create`, `lru_put(m, key, val_ptr, expires_ns)`, `lru_get(m, key,
  out_ptr, now_ns)` and `lru_destroy`. Replacement and admission primitives
  include `s3_access`, `sieve_access`, `sieve_victim`, `sieve_flag`,
  `tlfu_record`, `tlfu_estimate` and `tlfu_admit`.
- `piecetab` borrows source bytes in `pt_load(pt, src, n)` and supports
  `pt_insert`, `pt_delete` and `pt_copy`. `fenwick` uses a caller-zeroed,
  1-based tree. `bit_add(tree, n, i, delta)` rejects out-of-range indices
  with −1; `bit_prefix` and `bit_range` clip queries. `segmax_assign` and
  `segmax_query` support the audio peak history. `sg_set` fills entries
  of caller-owned scatter/gather arrays (`guest/layout/sg.mlir`).
- `ring_init(r, slots, size, cap)` requires power-of-two capacity.
  `ring_push` refuses full-queue writes and counts them in `ring_dropped`;
  `ring_pop` takes the oldest record. `ilist` uses intrusive circular
  doubly linked lists with a sentinel (`il_init`, `il_push`, `il_push_back`,
  `il_remove`, `il_pop`, `il_splice_back`).

### `guest/lib/crc`

`crc32(seed, data, len)` (IEEE 802.3) and `crc32c(seed, data, len)`
(Castagnoli) follow the zlib convention: zero starts a CRC and a previous
result continues it. They back `algo.crc`. IEEE uses PCLMULQDQ folding
when available, with slicing-by-8 for short inputs, tails or unsupported
CPUs. CRC-32C uses SSE4.2 when available; PCLMULQDQ allows combining three
independent streams over 3 × 8 KiB and 3 × 256-byte blocks. Otherwise it
uses one instruction stream or software tables without SSE4.2.

From 1 MiB, `crc_parallel` and `crc_combine` can split work if the caller
may block and the scheduler grants parallel width. `crc32_seq` and
`crc32c_seq` stay on the caller. MSB-first variants include
`crc16_ccitt(data, len)` (CCITT-FALSE), `crc16_ccitt_raw`, `crc16_slice8`
(also used for FLAC), `crc64(reg, data, len)` / `crc64_seq` (ECMA-182)
and `crc64_ones` (WE). `crcmsb` supplies `crc_msb_chunks`,
`crc_msb_parallel` and `crc_msb_combine`.

### `guest/lib/format`

`fmt_u64(buf, cap, v, base)` writes unsigned digits in base 2–16;
`fmt_i64(buf, cap, v)` writes signed decimal. Both NUL-terminate and
return length excluding the NUL, or −1 for insufficient space or an invalid
base. Decimal conversion uses a digit-pair table. `f64_to_shortest(out, v)`
needs 26 bytes including NUL. It uses Ryu (Adams, PLDI 2018) for the
shortest round-tripping binary64 decimal, ECMA-262-style exponent thresholds
and signed special forms such as `-0`, `-inf` and `-nan`.

### `guest/lib/hash`

`mix64` is the SplitMix64 finalizer. Other byte hashes include `fnv1a64`,
`siphash(data, len, k0, k1, c, d)`, `xxh32`, `xxh64` and
`murmur3_32(p, len, seed)` (MurmurHash3 x86_32). `adler32`,
`adler32_combine` and `fletcher16` provide checksums. `md5_digest` and
its streaming API serve FLAC PCM integrity, not security. `fastcdc_cut`
finds content-defined chunk boundaries. Network steering uses `jump_hash`,
`maglev_fill`, `toeplitz_build` and `toeplitz_hash`. The shell's `hash`
command exposes crc16, crc32c, crc64, fletcher16, murmur3 and xxh32.

### `guest/lib/math`

`fft_c32(data, work, n, inverse)` performs an in-place mixed-radix Stockham
FFT on interleaved complex f32 with separate scratch for `n` complex
values. `r0-gen fft` generates plans for 64, 128, 256, 512, 960, 1024, 2048
and 4096. `fft_r32(data, work, n, inverse)` requires an even length and a
plan for **n/2**, using that many complex scratch values. It packs DC and
Nyquist into the first two floats, then interleaved bins. Inverses scale
by `1/n`; unsupported lengths return `-EINVAL`.

`boxblur_argb(px, tmp, w, h, r, passes)` uses running sums (radius 0–127).
`integral_image` and `integral_rect_sum` build and query summed-area tables.
`mat3_det`, `vec3_cross` and in-place `mat4_transpose` support i64 triangle
setup. `horner_eval(coef, n, x)` saturates each integer polynomial step.
`pcg32_seed` and `pcg32_step` generate pseudorandom samples.

### `guest/lib/parse`

- `be16_ld`, `be32_ld`, `be64_ld` and their `_st` counterparts access
  big-endian fields. `le16_ld`, `le32_ld` and `le64_ld` read little-endian
  fields. `mode_select10_cdb` and `mode_sense10_cdb` build SCSI commands.
- `der_utctime_parse(s, n, out)` and `der_gentime_parse(s, n, out)` return
  7 or −1. The seven i64 fields are year, month, day, hour, minute, second
  and Unix seconds. Only listed IERS leap seconds admit 60; the broken-down
  field retains 60 and Unix time maps to the following midnight.
- `cbor_head(out, major, value)` requires nine bytes of space and a valid
  major type. `cbor_decode_head(buf, n, out)` reads the major type and u64
  argument. These handle item heads, not payloads or nesting.
- `f64_parse(s, n, json, out)` accepts general decimal or RFC 8259 syntax
  and rounds to nearest, ties to even (Eisel–Lemire with an integer fallback).
  `js_index(buf, n, idx)` builds a structural index (`n < 2^32`, room for
  `n` u32 entries); AVX2 acceleration also needs PCLMULQDQ. `js_next(buf,
  n, idx, count, cur, kind, tok, tok_len)` lexes one token, not the grammar.
  On −1, `*cur == count` means end; otherwise the cursor identifies the error.

### `guest/lib/plot`

`ticks_extended(dmax, m, kmax, integral, step)` uses Talbot, Lin and
Hanrahan's extended Wilkinson search (InfoVis 2010). For positive finite
`dmax` and `2 <= m <= kmax`, it selects `k` labels from zero through
`(k − 1) × step` covering the axis, with whole steps if requested.
`lttb_mean(ys, cap, lo, hi)` and `lttb_pick(ys, cap, lo, hi, ax, ay, cx, cy)`
compute the mean and maximum-triangle index over nonempty `[lo, hi)`
buckets of a sample ring. `guest/desktop/graph.mlir` drives this
Largest-Triangle-Three-Buckets loop (Steinarsson, 2013).

### `guest/lib/sketch`

`guest/layout/sketch.mlir` defines bounded streaming summaries:

- `ddsketch` tracks trace latency with a 1% target relative value error
  (allow for logarithm approximation and integer rounding). `dds_add`,
  `dds_count`, `dds_quantile(s, permille)` and `dds_reset` operate on one
  sketch. `dds_merge_bins(dst, src, lo, hi)` splits a merge by bucket range;
  finish with `dds_merge_rest(dst, src, n)`.
- `kll_init(s, seed)`, `kll_add`, `kll_count` and `kll_quantile(s, permille)`
  summarize metric rates with weighted KLL compactors (`k = 256`). Error
  is probabilistic and concerns rank, not the relative value of a sample.
- `cms_new(eps_ppm, delta_ppm, k0, k1)` allocates a Count-Min sketch with
  conservative updates. `cms_hash` uses keyed SipHash; `cms_add`,
  `cms_estimate` and `cms_free` serve DNS suffix counts for `net dns --top`.

### `guest/lib/sort`

`sort_u64_par(a, n)` is the in-place parallel samplesort (IPS⁴o) behind
`algo.sort`; `sort_u64_par_width` takes an explicit top-level width.
`sort_u64(a, n)` is the sequential path. It uses `sort16_u64` (a
60-comparator sorting network) for up to 16 keys and handles sorted and
reverse-sorted runs in linear time. From `SORT_RADIX_MIN` it attempts
`radix_sort_u64` (LSD, 8-bit digits). Smaller unsorted inputs and failed
radix allocations use pattern-defeating quicksort with an O(n log n)
worst-case bound. Sorting is unsigned and not stable. Thresholds and task
records are in `guest/layout/sort.mlir`.

`lb_lower(a, n, key)` is a branch-free lower bound on ascending **signed**
i64 values. `ez_search(eyt, n, key)` searches **unsigned** u64 keys in
1-based Eytzinger order, as emitted by `r0-gen dnsblock`.

### `guest/lib/text`

**Byte strings.** `twoway_search(hay, n, needle, m)` implements Two-Way
search. `swar_eq8` matches bytes within a word; `mem_find_byte(p, from, to, b)`
searches a byte range. `re_compile(pat, len, err)`, `re_match(re, s, n)`
and `re_free` implement byte-oriented RE2-style expressions, without
backreferences or lookaround. A bounded lazy DFA falls back to the Pike VM
when its cache fills. `ac_build(pats, lens, k, err)`, `ac_next(ac, s, n, cur)`
and `ac_free` implement Aho–Corasick including overlapping matches. These
power `grep -E` and `grep -F`. `levenshtein(a, na, b, nb)` uses Myers'
bit-parallel algorithm and returns −1 if both strings exceed 64 bytes.
`lcs_script(a, na, b, nb, ops)` produces `diff` edit scripts over i64
symbols. Encodings include `b64_encode` / `b64_decode` (strict RFC 4648)
and `b32_encode` / `b32_decode`.

**Unicode.** `utf8_next(buf, len, pos, cp_out)` returns the next offset
and substitutes U+FFFD per maximal ill-formed subpart. `utf8_prev`,
`utf8_encode` and `utf8_valid` complete the codec. `r0-gen ucd` builds
three-stage tables from `guest/lib/text/ucd/` (Unicode 18.0.0).
`ucd_props(cp)` returns a packed record (`guest/layout/ucd.mlir`).
`ucd_mirror`, `ucd_bracket_id`, `ucd_fold` (simple C/S folding),
`ucd_decompose` (full canonical decomposition) and `ucd_compose` (primary
composite or −1) expose related tables. `segment` implements grapheme and
word boundaries (`gc_next`, `gc_prev`, `wb_next`, `wb_prev`, `wb_is_word`,
UAX #29); `lb_breaks` computes UAX #14 opportunities; `bidi_levels` and
`bidi_line` compute UAX #9 levels and visual order.

**Launcher matching.** `fuzzy_score(pat, plen, text, tlen, pos, cap)`
returns a nonnegative score, −1 for no subsequence match or `-EINVAL` for
negative lengths or a pattern over 64 code points. A Lu/Lt pattern letter
selects case-sensitive matching; otherwise both sides use `ucd_fold`.
Optional `pos` receives up to `cap` ascending byte offsets. An ASCII
prefilter narrows the search. The fzf V2-style dynamic program is bounded
by **both** 256 window code points and 1024 matrix cells, with a greedy
fallback beyond those limits (`guest/layout/fuzzy.mlir`).

### `guest/lib/time`

`civil` implements Hinnant's proleptic Gregorian day-count algorithms
relative to 1970-01-01: `days_from_civil(y, m, d)`, `civil_from_days(days)`
(packed `y << 16 | m << 8 | d`, arithmetic shift for negative years),
`weekday_from_days(days)` (Sunday 0) and `days_in_month(y, m)`.

`tz_parse(str, len, out)` parses POSIX TZ strings with signed transition
hours −167 through 167 and all-year DST (RFC 9636). `tz_utc(out)` and
`tz_boot(out)` initialize `@tz`; absent `tz=` means UTC. `tz_local(tz,
unix_s, out)` writes `@tm_local` (`guest/layout/time.mlir`) including UTC
offset, DST, abbreviation, weekday and day of year. It rejects magnitudes
above 2^55 seconds. The latest applicable transition among four surrounding
years determines DST, including rules crossing New Year.

`time_fmt(buf, cap, pattern, tm)` takes a NUL-terminated pattern, writes
NUL-terminated text and returns its length, `-ENOSPC` or `-EINVAL`.
Supported conversions are `%a %A %b %B %d %e %m %H %M %S %j %y %Y %u %z
%:z %Z %F %T %R %%`; `-` suppresses numeric padding. The shell, desktop,
HTTP dates and X.509 validity formatting share it. `civil_ns()` in
`guest/net/sntp.mlir` supplies wall time, not a time-zone conversion.

### `guest/media`

**Audio nodes.** `audio` uses interleaved f32 samples internally. Nodes
allocate during construction, not in the period callback. Sources include
`au_sine_new(rate_hz, freq_hz, amp)`, `au_pcm_new(frames, channels, rate_hz,
loop)`, `au_pcm_from_wav`, `au_pcm_from_g711` and `au_pcm_from_adpcm`.
`au_from_s16` converts samples into a caller's buffer; `au_pcm_data`
exposes a PCM node's sample array.

- `au_resampler_new(in_hz, out_hz, channels, max_in, quality)` builds a
  bandlimited interpolator. `au_resampler_need` estimates input demand,
  `au_resampler_run(node, in, n_in, out, max_out)` returns output frames,
  and `au_resampler_set_ratio` changes the ratio. `drift_new`, `drift_update`
  and `drift_free` manage a device clock estimator.
- `au_fir_new(taps, ntaps, channels)` selects a direct, sparse (`sparsefir`)
  or partitioned FFT (`convolve`) path. `au_fir_run` requires nonaliasing
  input and output. `compiler/transforms/audio.mlir` tiles the direct
  `linalg.contract` across outputs, preserving tap order.
- `au_iir_new(kind, order, rate_hz, f0, ripple_db, channels, block, max_frames)`
  supports Butterworth and Chebyshev I low- and high-pass filters of orders
  1–8. `au_iir_run` can operate in place. The alternatives are cascaded
  sections and a block state-space form with matrix products scheduled by
  `compiler/transforms/gemm.mlir`; `block = -1` delegates the choice to the
  planner. `au_iir_carry` transfers compatible filter state. `limiter`
  provides `au_limiter_new`, `au_limiter_run` and `au_limiter_latency`.
- `au_mix_sum`, `au_upmix`, `au_downmix` and `au_to_s16` mix, map channels
  and convert output. `sink` negotiates a virtio-sound output via
  `au_sink_negotiate`; formats include FLOAT, S32, S24 and S16 subject to
  device support. Use `au_sink_new`, `au_sink_set_format` and
  `au_sink_set_depth` before `au_sink_open`, then `au_sink_write` and
  `au_sink_close`. Default depth is four periods. `audio_peak(window)`
  queries a segment tree. `audio_tap(out, n)` returns the latest 1–8192
  mono samples through `out` and reports frames played; `audio_tap_wait(seen)`
  waits for a change.

`volume` exposes `audio_volume()`, `audio_set_volume(v)`, `audio_muted()`
and `audio_set_mute(on)`. Changes post `EV_VOLUME`. `au_gain_law` maps
0–100 to Q30 gain `(v / 100)³`. `au_gain_apply` and `au_gain_copy` apply
10 ms ramps as `snd_play_write` copies to device periods, including G.711.
Steady unity gain uses a plain copy. Mute keeps the selected volume.

**System graph versus streaming playback.** `r0-gen sdf` compiles
`guest/media/audio.sdf` into per-mode schedules, shared scratch storage and
fused actors. `mediasched` builds `audio_graph_new(clip, tone_hz, tone_amp,
clip_gain)`, taking ownership of a mono or stereo 22050 Hz PCM clip on
success. Both modes mix at 48 kHz, apply an eighth-order 30 Hz Butterworth
high-pass and a lookahead limiter, and feed S16 stereo. `audio_graph_set_clip(graph,
clip, carry)` prepares a replacement for the next `audio_graph_step` period
boundary (`-EBUSY` if already pending). Use nonzero `carry` for the same
material in a different channel layout, not for an unrelated clip.
`audio_play_start(graph, periods, runtime_ns, out)` runs the deadline player;
use `audio_play_stat`, `audio_play_join`, `audio_play_free` and
`audio_graph_free`. With virtio-sound bound, `media_boot()` starts the
2 s `audio_chime_graph()` in a detached task: a 1 kHz tone and 440 Hz WAV
clip, switching to a left-panned stereo clip after 1 s.

The shell's `play` uses `audio_play_start_fn` with a separate streaming
chain. `au_src_open(read, ctx, id, size, out)`, `au_src_start`, `au_src_read`
and `au_src_close` manage an I/O task and roughly 500 ms of decoded S16
frames. WAV and AIFF are read incrementally. FLAC retains the whole coded
stream but decodes into the ring block by block. `au_chain_new`,
`au_chain_passthrough`, `au_chain_render` and `au_chain_free` handle
negotiation-dependent passthrough, filtering, channel mapping and resampling.
`play --net` expects RTP L16/48000/2 over UDP (RFCs 3550 and 3551).
`netsrc_new`, `netsrc_read` and `netsrc_free` wrap a jitter buffer with
loss concealment and adaptive playout delay. `au_chain_steer` uses the
sender clock estimate to adjust resampling.

**Images.** `image_probe(buf, len)` examines magic numbers or a TGA header.
`image_size(format, buf, len, out)` returns dimensions and rejects more than
400 million pixels. `image_decode(buf, len, info, px_out)` returns opaque
`0xFFRRGGBB` words composited over black; `image_decode_argb` preserves
alpha for re-encoding. `info` receives format, width and height; the caller
frees the pixel buffer.

Without the desktop, `image_view(buf, len, cache, info, sleep, ctx)` presents
the fitted image over a black letterbox. Its six-word `info` also reports
cache use, partial presents and finished destination rows. The CPU path can
present completed bands and cache the final result by `image_key` and fitted
size (`imgc_get`, `imgc_put`, `imgc_unref`). If `compositor_ycbcr_gpu()` and
`jpeg_ycbcr_info` allow it, `jpeg_decode_ycbcr` instead fills a planar
`scene_ycbcr_new` image for GPU conversion and scaling, bypassing the cache
and partial presents. `ycbcr_to_argb` and `ycc_to_rgb_row` provide CPU
conversion. With the desktop, `view` opens a viewer window.

`scale_fit` and `scale_area` fit and area-average images. `resize_png(src,
sw, sh, dw, dh, gate, gctx, out)` pipelines resampling and PNG compression
in bounded tiles. `lanczos_cover(src, sw, sh, dst, dw, dh)` scales wallpaper
uniformly and crops centrally using separable Lanczos-3, widening the filter
for reduction. It returns 0, `-EINVAL` or `-ENOMEM`.

**Video.** `msrc_store` binds a range reader to a store object. `video_open`
produces a track for `video_info`, `video_name`, `video_play` and
`video_track_free`. `avi_open` indexes Motion JPEG and optional PCM in RIFF
AVI; `avi_frame`, `avi_audio` and `avi_close` manage indexed access. GIF
requires a file walk and MPEG-1 keeps its coded stream. `r0mv_write` remuxes
coded units and timing into a local indexed container read by `r0mv_open`.
`timeline_start`, `timeline_pause`, `timeline_seek` and `timeline_set_rate`
anchor media time to monotonic time. `timeline_media_at` and `timeline_deadline`
convert in both directions; audio clock observations can drive playback
when PCM, a device and `VP_AUDIO` are available.

`vwin_new(w, h)` creates a windowed output. The first `vwin_present(vw, img)`
opens a floating content window or uses `screen_show` without the desktop.
Later frames replace its image; closing the window makes the next present
return `-ECANCELED`. `vwin_release` drops the player's reference; the window
can retain the last frame. Fullscreen playback holds the compositor's direct
presentation path instead. Eligible MJPEG and MPEG-1 frames can stay planar
until GPU presentation.

### `guest/media/codec`

The shell distinguishes metadata inspection (`media`), decoding (`view`,
`play`, `video`) and re-encoding (`encode`). A header parser does not imply
a playable stream. Check each decoder's output layout and capacity units:
for example, `png_decode` takes a capacity in i32 words, `qoi_decode` counts
RGBA pixels and `bmp_decode` takes a capacity in **bytes**.

**Images and video.**

- `jpeg_info` / `jpeg_decode` support 8-bit Huffman-coded sequential and
  progressive DCT (SOF0/1/2), restart intervals, grayscale, RGB, Y′CbCr,
  CMYK and YCCK. Sampling factors 1–4 must divide the corresponding maximum.
  Arithmetic, lossless, hierarchical and 12-bit JPEG are not supported.
  `jpeg_decode_scaled`, `jpeg_decode_hook` and `jpeg_decode_ycbcr` serve
  display paths. `jpeg_encode(px, w, h, quality, flags, restart, out, cap)`
  emits baseline JFIF, quality 1–100, with optional 4:2:0 subsampling and
  optimized Huffman tables.
- `png_info` / `png_decode` support all PNG color types and legal depths,
  PLTE, tRNS, Adam7, consecutive IDAT chunks and CRC validation.
  `png_unfilter` reverses row filters. `png_encode(px, w, h, level, out, cap)`
  writes 8-bit samples with zlib level 0–9 and can split independent bands.
- `gif_info` / `gif_decode` render the first image on the logical screen
  (LZW, interlacing, transparency). `gif_anim_new` indexes frames;
  `gif_anim_decode_unit` decodes an individual image and `gif_anim_compose`
  applies disposal and draws in sequence. `gif_encode` and `gif_encode_anim`
  write GIF89a. `webp_info` reads VP8 headers, but `webp_decode` decodes
  **lossless VP8L only**, including transforms, meta prefix codes and color cache.
- `bmp_parse` / `bmp_decode` support 8/16/24/32 bpp, RLE8 and selected
  bitfields including R5G6B5 and X1R5G5B5. `bmp_encode`, `qoi_decode` and
  `qoi_encode` handle the corresponding image formats. `tga_info` / `tga_decode`
  handle true-color, mapped and grayscale images, raw or RLE. `ppm_info` /
  `ppm_decode` read binary P5/P6 Netpbm with comments and maxval up to 65535.
- `m1v_new`, `m1v_info`, `m1v_next`, `m1v_next_ycbcr` and `m1v_free` decode
  MPEG-1 elementary video or the first video stream in an MPEG-1 system
  stream. Reference pictures needed later still decode when presentation
  skips them. MPEG-2 is not supported.

**Audio and metadata.** `wav_parse` accepts integer PCM (including
extensible PCM), A-law, μ-law and IMA ADPCM. Helpers include `wav_decode_s16`,
`adpcm_decode`, `adpcm_encode`, `g711_ulaw`, `g711_alaw` and `g711_encode`.
Writers are `wav_encode_s16`, `wav_encode_g711` and `wav_encode_ima`.
`aiff_parse_comm` and `aiff_parse_ssnd` handle padded chunks in either order;
`aiff_ssnd_header` supports a prefix plus full file length. `aiff_decode_s16`
converts 8/16/24-bit PCM; the separate streaming reader also handles 32-bit AIFF.

`flac_parse_streaminfo`, `flac_parse_frame` and `flac_frame_decode` handle
FLAC metadata and frames (RFC 9639). `flac_dec_new`, `flac_dec_info`,
`flac_dec_read` and `flac_dec_free` supply interleaved S16, checking a
present STREAMINFO MD5 over full-precision PCM at end of stream.
`flac_decode_all` decodes a complete file; `flac_encode` accepts 1–8 channels
of interleaved S16 at levels 0–8.

Inspection APIs include `aac_adts_parse`, `mpgaudio_parse`, `opus_parse_head`,
`opus_parse_tags`, `opuspkt_parse`, `ogg_parse_page`, `ogg_verify_crc`
(RFC 3533), `mpegts_parse`, `mpegts_parse_adaptation`, `midi_parse_header`,
`midi_parse_track`, `id3v2_parse` and `avif_parse_ftyp`. `asc_parse` in
`guest/media/asc.mlir` reads MPEG-4 AudioSpecificConfig.

### `guest/render`

**Canvas and paths.** `canvas_init(c, pixels, width, height, stride)` wraps
a premultiplied ARGB32 surface. Color channels are stored in sRGB encoding;
Porter–Duff source-over blends in linear light. Draws select specialized
loops by mode (`ring0.static`, `ring0-specialize`). `canvas_clip` narrows
the rectangle; `canvas_clip_shape` adds a coverage mask. Primitives include
`canvas_fill_rect`, `canvas_fill_circle`, `canvas_fill_round_rect`,
`canvas_fill_triangle` and `canvas_draw_line` (clipped Wu antialiasing).
`raster` sets up homogeneous triangle edges with `mat3_det`, `vec3_cross`
and `mat4_transpose` (`rast_tri_setup`, `rast_tri_coverage`).
`canvas_draw_image(c, px, w, h, x, y, dw, dh, alpha)` takes opacity 0–255;
scaled draws use `sh_affine_rect`, `sh_affine_map` and `tex_bilinear`.
`render_blit(dst, src, x, y, w, h)` backs `render.blit`.

`path_new`, `path_move_to`, `path_line_to`, `path_quad_to`, `path_cubic_to`
and `path_close` build Bézier paths. `scene_path_new` and `scene_path_rebuild`
flatten under an affine transform. `path_draw` rasterizes nonzero or
even-odd fills and strokes from tile edge segments by signed-area
accumulation. Paths and scene paths have separate retain/release operations.

**Text.** `r0-gen tables` embeds the fonts from `guest/render/fonts/`:
Geist Regular, SemiBold and Mono with Noto Sans, Hebrew, Arabic UI, Coptic,
Math and CJK SC fallbacks. `guest/layout/text.mlir` defines `FACE_SANS`,
`FACE_SANS_SEMIBOLD` and `FACE_MONO`. `font_face_id(face, k)` and
`font_face_font(face, k)` walk fallback chains. `font_open`, `font_get`,
`font_glyph_index`, `font_advance`, `font_lsb`, `font_glyph_data` and
`font_glyph_extents` expose TrueType data.

- `ot_plan(font, script, lang, kind, rtl)` caches OpenType layout plans.
  `ot_substitute`, `ot_position` and `ot_attach_offsets` apply GSUB, GPOS
  and attachment offsets using GDEF properties. `shape_font` handles a
  single run. `shape_run(text, len, start, end, script, rtl, lang, face, px,
  &run)` returns a pinned cache slot or **−1 for a valid private run** when
  the cache has no room. Pass either to `shape_run_release(slot, run)`.
  Other negative results are errors.
- `go_outline_get` / `go_outline_release` cache simple and composite
  outlines. `go_glyph_bounds` supports culling without decoding an outline;
  `go_bounds` and `go_raster` operate on outlines. `textcache` uses sharded
  SIEVE for immutable outline and shaping values. `glyphatlas` packs masks
  by format and size class, evicting least-recently-used unpinned shelves.
  Pair `glyph_atlas_acquire` with `glyph_atlas_release`, or
  `glyph_pages_acquire` with `glyph_pages_release`.
- `glyph_visit(font, g, px, x4, base, clip, format, fn, ctx)` positions the
  pen in quarter pixels horizontally and calls `fn(ctx, key, mask, dx, dy)`.
  `glyph_blend` draws grayscale or LCD masks with `canvas_fill_mask` or
  `canvas_fill_mask_lcd`. `glyph_subpixel_set` selects the order; the boot
  argument `display.subpixel=rgb` or `display.subpixel=bgr` enables it.
- `text_layout_new(text, len, face, px, lh, width, dir, lang)` lays out
  UTF-8 paragraphs. `text_layout_edit(l, pos, del, ins, ins_len)` returns a
  **new** layout. `text_layout_retain` and `text_layout_release` manage
  references. `text_layout_size`, `text_layout_glyphs`, `text_layout_draw`,
  `text_layout_select_rects` and `text_layout_select` expose geometry and
  drawing. `text_layout_caret(l, byte, out)` returns x, top and height;
  `text_layout_hit(l, x, y)` returns a grapheme boundary as a byte offset.
  `text_measure(face, px, str, len, out)` reports advance, ascent, descent
  and line height. `text_ellipsize(face, px, str, len, max_w, buf, cap)`
  truncates a single line at whole grapheme clusters.

**Retained scenes.** `scene_new(width, height, capacity, background)` holds
an ordered command array with stable IDs. `scene_add_rect`, `scene_add_text`,
`scene_add_line`, `scene_add_shadow`, `scene_add_path` and `scene_add_image`
return IDs or errors. Pair `scene_push_clip`, `scene_push_transform` and
`scene_push_effect` with their corresponding pops. Effects include opacity,
blur and drop shadow. `scene_set_rect`, `scene_set_text`, `scene_set_origin`,
`scene_set_selection`, `scene_set_shadow`, `scene_set_clip`, `scene_set_path`
and `scene_set_background` edit commands or background. `scene_text_layout`
borrows the text command's layout until its next text change or `scene_free`.

`scene_image_new(px, w, h)` copies pixels; `scene_image_blank` allocates
storage. `scene_ycbcr_new(w, h, sx, sy, range, frame)` allocates planar
images; `scene_image_pixels` caches a CPU conversion on demand and can fail
with null. `scene_image_retain` and `scene_image_release` manage ownership.
`scene_set_image` takes a reference and damages the command. `scene_swap_image`
also replaces the image but leaves damage accounting to the caller.

**CPU frames.** `scene_take_damage` transfers the tile bitmap covering old
and new bounds. `dirty_add`, `dirty_merge` and `dirty_rects` produce merged
disjoint damage rectangles. `tilebin_build` bins commands in draw order,
dropping earlier commands where a later opaque box covers a tile's clip.
`render_tile(s, canvas, tx, ty, size)` backs `render.tile`.

`render_pool_new()` allocates reusable frame resources, **not** a set of
pinned worker tasks. `render_frame(pool, scene, canvas, rects, n)` takes
disjoint clipped rectangles and returns tiles drawn or `-ENOMEM`. Tile
ranges are stealable. `rg_new`, `rg_add`, `rg_dep` and `rg_schedule` build
and schedule the graph in levels using Kahn's algorithm. Shadows require
mask, `tex_mipmap` downsample and `boxblur_argb` passes; effect groups render
inside out. `sa_request` and `sa_commit` place temporary targets with
nonoverlapping lifetimes in shared scratch. Call `render_pool_free(pool)`
only with no active frame.

**Rendering and display backends.** `compositor_boot()` starts the
compositor when virtio-gpu is bound and requests a `boot` frame report.
`compositor_start()` creates two presentation surfaces. The interactive
loop wakes on demand and presents at most once per 60 Hz interval. It
carries forward stale regions and redraws damage, not the whole display
for every edit. `compositor_renderer(out)` distinguishes GPU (1), CPU (0)
and no running compositor (`-ENODEV`).

- The CPU scanout path transfers changed rectangles to a 2D resource,
  sets scanout 0 and issues a fenced flush. A cross-domain-only rutabaga
  device without a 2D display can instead use `crossdomain` and `wayland`
  (`xd_open`, `wlo_open`, `wlo_present`, `wlo_close`) to present an xdg
  toplevel through the host's configured Wayland channel.
- With 3D support `gpurender` builds batches for virgl (`virgl` Gallium
  streams and TGSI) or, with `render=venus`, Vulkan (`vkrender`, `venus`,
  `vnlink`). If Venus setup fails the compositor tries virgl. GPU frame
  failure can fall back to CPU drawing. `r0-gen spirv` compiles
  `guest/render/shaders/compositor.mlir` and `guest/render/shaders/tcol.mlir`
  at build time. `vkcompute` uses a separate Venus context for column scans and sums
  (`vkc_get`, `vkc_stage`, `vkc_run`, `vkc_result`, `vkc_put`).
- Display changes and device resets can rebuild the surfaces between
  frames. `compositor_surface_size(&w, &h)` reports device pixels.
  `compositor_scale()` uses `display.scale=` or EDID and display size
  (`display_scale_arg`, `display_scale`). `compositor_display_listen(fn, ctx)`
  invokes `fn(ctx, w, h, scale)` after a rebuild. `compositor_cursor` reports
  hardware cursor state. `compositor_stats` exposes frame statistics.

**Layers and presentation.** `surf_new_scene(scene, opaque)` leaves the
scene with the producer. `surf_commit_scene(surf)` publishes a snapshot and
damage, blocking when neither buffer is free. The compositor latches the
newest commit. `compositor_report(tag)` queues a report for a settled frame
that has latched the required commits (`surf_committed`, `surf_latched`),
without animations, transient content or a fullscreen producer. Keep the
NUL-terminated tag valid until reported. The line contains the tag, size
and SHA-256 of shown pixels in B,G,R,0 order without stride padding.

- `compositor_layer_show(surf, x, y, w, h, z, opacity, style)` accepts null
  for plain styling or `@comp_style` with radius, material, shadow, border
  width, color role and flags. `COMP_STYLE_FILL` keeps a layer display-sized
  during rebuilds. `compositor_layer_hide`, `compositor_layer_border`,
  `compositor_layer_swap` and `compositor_layer_state` control placement and
  appearance. `layer_block_add` and `layer_block_set` maintain decoration,
  clip, frost, image and border commands in place.
- `compositor_layer_animate(surf, x, y, w, h, opacity, ms, curve, flags,
  done, ctx)` accepts `COMP_ANIM_HIDE`; a supplied `done(ctx, surf, completed)`
  runs once, including superseded animations. `bezier_ease`, `anim_ease`,
  `anim_curve_ok`, `anim_start` and `anim_at` implement grid timing.
  `compositor_reduced_motion(on)` changes placement immediately and fades.
- `compositor_image_layer_new(img)` returns a handle for ARGB or planar
  content. Layer calls accept it except `compositor_layer_swap`; use
  `compositor_image_layer_set(handle, img)` to replace its image and
  `compositor_image_layer_free(handle)` to release it. `screen_show(img, w,
  h, tag)` and `screen_show_words(px, w, h, tag)` center an image over a
  black letterbox below other layers. The image must fit the display.
- `compositor_fullscreen(1)` acquires direct presentation. Draw into the
  canvas from `compositor_fullscreen_begin(w, h)` and call
  `compositor_fullscreen_commit(report)`, or queue an image via
  `compositor_fullscreen_image(img, w, h, report)`. Release with
  `compositor_fullscreen(0)`.

`compositor_wallpaper`, `frost_wall` and `frost_make` prepare the background
and frost. `theme_color`, `theme_color_of`, `theme_scheme`, `theme_set_scheme`
and `theme_listen` supply color roles and scheme notifications. `meter`
shows the output tap's peak and Hann-windowed spectrum on its own layer.

### `guest/desktop`

**Startup and input.** The production entry in `guest/core/kernel.mlir`
loads settings before `compositor_boot()`, then starts wallpaper, system
statistics and notifications. `desktop_boot()` requires a running compositor
(`-ENODEV` otherwise) and returns `-ECANCELED` for `desktop=off`. On success
the launcher, viewer, lock screen, monitor, shell window and chrome start;
`desktop_ready()` requests a settled `desktop` frame report.

`desktop` owns a focused UI target. Its hub waits in `ui_event_next`, routes
bindings, grabs, chrome regions and window input, then runs deferred client
work. `desk_hub_post` coalesces wakeups. `@desk_client` operations (`size`,
`key`, `text`, `pointer`, `focus`, `scheme`, `close`) run on the hub task
outside its lock and must not block. `size(ctx, w, h, scale)` returns a
surface. `guest/layout/desktop.mlir` defines the shared records.

- `desk_app_register(id, name, icon, launch, ctx)` copies ID and name; keep
  the icon string valid. `desk_apps(out, max)` includes running and focused
  counts. `desk_app_launch(id, len)` calls `launch(ctx)` on the **caller's**
  task. `desk_app_focus` can focus an existing window.
- `desk_bind(mods, code, fn, ctx)` normalizes modifiers. Only bindings
  marked `DESK_BIND_ALWAYS` also fire during a grab or while locked.
  `desk_grab(client, ctx)` and `desk_ungrab(ctx)` manage ordinary grabs.
  `desk_lock(client, ctx)` atomically displaces an existing grab, locks
  input and takes the locker's grab. The old grabber receives `focus(ctx, 0)`.
  Use `desk_locked()` and `desk_unlock(ctx)` for lock state and release.
- `desk_region_add(client, ctx, x, y, w, h, z)`, `desk_region_move` and
  `desk_region_remove` manage chrome hit regions. Pointer events include
  `DESK_PTR_ENTER` and `DESK_PTR_LEAVE`; a press implicitly grabs the target
  until release. `desk_pointer(out)` reports position and buttons.
  `desk_listen(fn, ctx)` delivers `DESK_EV_*` bits; `desk_display(out)`
  reports width, height and scale. `desk_time_ns()` and `desk_time_s()`
  return `-ENODATA` without civil time. `desktop.time=<unix_s>` freezes
  desktop time (`desk_time_frozen()`), including minute-timer updates.

**Windows.** `wm` maintains nine workspaces with tiled windows, floating
windows in raise order and one fullscreen window per workspace.
`desk_window_open(client, ctx, app_id, title, tlen, flags, pref_w, pref_h)`
opens on the current workspace. `DESK_WIN_FLOAT` requests floating placement;
`DESK_WIN_CONTENT` defers opening until `desk_window_content(win, layer, cw,
ch)`. The content layer fits inside and animates with the window. Cached
layers move during reflow; a size change can replace the producer surface
with `compositor_layer_swap`. Focus decoration uses `compositor_layer_border`.

`desk_window_title`, `desk_window_close`, `desk_window_focus`,
`desk_window_urgent` and `desk_window_workspace` operate on window handles.
`desk_workspace_switch(k)` takes a zero-based workspace. `desk_work_area`,
`desk_workspaces`, `desk_focused_title` and `desk_focused_app` report state.
Super+1 through Super+9 switch workspaces; Shift moves the focused window
and follows it. Super+arrows focuses, Shift moves and Ctrl resizes. Super+Q
closes, Super+F toggles fullscreen, Super+V toggles floating and Super+T
flips a split.

`dwindle` implements Hyprland-style binary partitioning in a caller-owned
`@dwindle` (`guest/layout/dwindle.mlir`, 127 nodes, 64 windows).
`dw_init(t, flags)` accepts `DW_F_PRESERVE_SPLIT`. `dw_insert(t, win, target,
hx, hy)` splits a leaf by aspect ratio and hint, defaulting to right or
bottom. `dw_remove` promotes the sibling. `dw_move`, `dw_toggle_split` and
`dw_resize(t, win, dir, delta_px)` modify the tree. Resize moves the nearest
matching ancestor divider, clamping its ratio to 0.1–0.9. `dw_layout(t, x,
y, w, h, gap_in, gap_out, border, out)` emits `@dw_rect` records with outer
and shared gaps. `dw_neighbor` prefers the nearest overlapping edge, then
longest shared edge, then lower coordinate. `dw_at`, `dw_count` and
`dw_first` query hit, count and tree order.

**Chrome and notices.** `chrome_start()` starts one interactive task for
`bar`, `dock`, `cards` and `osd`. `chrome_client(fn, ctx)` registers
`fn(ctx, now)` returning its next deadline; `chrome_kick(slot)` requests
an earlier run. Helpers include `chrome_style`, `chrome_time` (settings time
zone) and `chrome_measure`.

- `bar_start`, `bar_kick` and `bar_shown` manage the top bar. `bar_fmt_pct`,
  `bar_fmt_rate`, `bar_fmt_net`, `bar_cpu_hot`, `bar_store_role`,
  `bar_title_fit` and `bar_title_x` format status and fit the focused title.
  The dock focuses or launches an app (`dock_start`, `dock_shown`, `dock_hit`).
  `cards_start`, `cards_shown` and `cards_stack` place notifications newest
  first. `osd_start`, `osd_shown` and `osd_step` serve the volume overlay.
- `svg_path_parse(path, d, len, scale, ox, oy)` accepts SVG 2 path data,
  approximates arcs with cubics of at most 90° and keeps segments preceding
  a syntax error. `icon_path(name, len, px, stroke_w, out)` returns an
  immutable path reference from a 64-entry LRU cache; release it with
  `path_release`. `icon_add` and `icon_add_svg` use three scene commands
  (transform, path, pop) and return the transform ID. `tools/icons.py`
  embeds Lucide 1.94.0 icons; see `guest/desktop/LICENSE-Lucide`.
- `notify_start()` subscribes to the event bus and schedules expiration.
  `notify_post(urgency, title, tlen, body, blen, timeout_ms)` returns an ID
  or `-EINVAL`. Negative timeout uses 5 s, zero disables expiration and
  critical notices never expire automatically. The bounded store holds
  16 notifications and preferentially evicts noncritical ones. `notify_dismiss`,
  `notify_snapshot` and `notify_listen` manage them. Listeners receive
  `fn(ctx, what, id)` outside the store lock and must not block.
  `notify_bus_listen` observes all events this subscriber reads, including
  those not shown. `notify_store_post`, `notify_store_dismiss`,
  `notify_store_listen`, `notify_store_snapshot`, `notify_store_event`,
  `notify_store_expire`, `notify_store_deadline` and `notify_store_stats`
  operate on an explicit store. Statistics distinguish posted, rate-limited
  drops and lost bus events.

**Statistics and graphs.** `sysstat_start()` parks the sampler until a
subscriber requests CPU, memory, network, store and scheduler data.
`sysstat_subscribe(fn, ctx)` delivers `fn(ctx, snap)` once a second on the
sampler's continuation; copy needed fields without blocking.
`sysstat_unsubscribe(handle)` ends delivery. `sysstat_snapshot` returns
`-ENODATA` before the first sample. `sysstat_history(out, max)` reads
`metrics_history`, oldest first, **column-major** with stride `max`.
Other entry points are `sysstat_stat`, `sysstat_read`, `sysstat_derive`,
`sysstat_util` and `sysstat_rate`.

`graph_new(scene, x, y, w, h, style)` reserves commands in the caller's
scene. `@graph_style` (`guest/layout/graph.mlir`) selects 1–3 series, units
(count, permille, bytes or bytes/s), theme roles, threshold, time window,
fixed or automatic axis and area, ticks and value flags. Samples are
nonnegative. Use `graph_push` for one series, `graph_push_row` for one
sample per series or `graph_push_rows(g, rows, n)` for **row-major** history
drawn once. `graph_clear`, `graph_resize`, `graph_restyle` and `graph_free`
manage the graph; `graph_points`, `graph_label`, `graph_axis` and
`graph_format` expose its data and labels.

`monitor_start()` registers `monitor` (Super+M). `monitor_source(src)`
copies a `@mon_src` providing history, snapshot, subscribe and unsubscribe;
change it only while the window is closed. It defaults to `sysstat`.
`monitor_layout(w, h, scale, ncpu, geom)` selects cards, columns and graph
rectangles, showing fewer cards on short views. Other interfaces include
`monitor_uptime`, `monitor_focus_next`, `monitor_stat` and `monitor_surface`.

**Launcher.** `launcher_start()` registers Super+Space and runs the overlay.
`launcher_new()` and `launcher_free(lx)` manage the model.
`launcher_index_build(lx, reg, apps, napps)` indexes commands in
`guest/apps/commands.txt` order, registered actions, then apps.
`launcher_query(lx, q, len, now, out, k)` returns ranked `@lx_result`
records (`guest/layout/launcher.mlir`) with match positions. It matches
labels, synopses and recent lines, favoring frequently and recently used
items. An empty query lists recent uses. A query containing a space and a
nonspace also offers a literal `LK_LINE`. `launcher_record_use` updates up
to 32 entries. `launcher_recent_encode`, `launcher_recent_decode`,
`launcher_recent_load` and `launcher_recent_save` serialize and persist
those entries in `launcher.recent`.

`launcher_registry()` exposes the default registry. `launcher_registry_add`
and `launcher_registry_runner` operate on an explicit registry;
`launcher_action_add` and `launcher_set_runner` target the default.
`launcher_exec(reg, kind, key, len)` returns `-ENODEV` for commands or lines
without a runner. `launcher_ui_info` exposes overlay state for tests.

**Viewer.** `viewer_start()` registers `viewer`. `viewer_window_open_buf(buf,
len, title, tlen, info)` opens `view` and `resize` results in a window content
layer. It blocks for decode and first fit, so do not call it on the hub task.
`viewer_window_info` reports the newest window. `viewer_new`,
`viewer_load_buf(v, buf, len, planar)` and `viewer_free` manage the source
image, optionally planar for eligible JPEGs. `viewer_layout(v, w, h)` fits
without enlarging. `viewer_fit` combines `viewer_fit_need`, `viewer_fit_make`
and `viewer_fit_install`. For asynchronous fits, `viewer_source` returns a
retained image; compute outside the lock. Installation takes ownership on
success; on `-ESTALE` the caller releases the stale fitted image.
`viewer_zoom(v, mode, ax, ay)` selects `VIEWER_FIT` or `VIEWER_ACTUAL`.
`viewer_pan`, `viewer_place` and `viewer_info` handle placement and state.
`viewer_place` returns a borrowed image and rectangle; clip to the view.

**Settings, wallpaper and lock.** `settings_start()` loads the versioned
`@settings_rec` (`guest/layout/settings.mlir`) from `desktop.settings` in
the default store, then applies scheme and motion. `settings_get` and
`settings_set` cover `SET_SCHEME`, `SET_WALLPAPER` (object ID, 0 for default),
`SET_MOTION` and `SET_DOCK_AUTOHIDE`. A changed value is committed before
application and `settings_listen(fn, ctx)` callbacks. An unchanged value
causes neither write nor notification. `settings_tz(out)` uses the stored
POSIX rule, otherwise `tz=`. `settings_tz_string` reads it;
`settings_set_tz` validates the rule, with an empty string unsetting it.

`wallpaper_start()` installs the selected background with `compositor_wallpaper`
and starts a batch task for display changes and, when showing the default,
scheme changes. `wallpaper_set_object(id)` covers the display using
`lanczos_cover`. `wallpaper_render_object` builds that image; `wallpaper_reset()`
restores the default. If loading a saved object fails, the desktop shows the
default. `wallpaper_render_default(w, h, scheme, out)` generates Still Water
from a quarter-resolution height field per axis, bilinear interpolation,
theme tones and R2 ordered dithering.

`lock_start()` installs Super+L and shows the boot greeter. `lock_now()`
requests locking; `lock_state(out)` reports visibility, hint, entered code
points, minute timer, held surfaces and settled state. `lock_clock_text`
shows `--:--` without a wall clock. The lock task checks the password
outside the hub. With no password set, Return unlocks.

`settings_password` and `settings_set_password` access an Argon2id PHC
string. `lock_phc_encode` and `lock_phc_decode` handle version 19.
`lock_set_password(pw, len)` uses a fresh salt and `LOCK_KDF_*` parameters
(`guest/layout/lock.mlir`, 64 MiB, three passes, four lanes); zero length
removes it. `lock_check_password` returns 1 for a match, 0 for a mismatch,
`-ENOENT` if unset or a negative error. Callers own and wipe input bytes.
A store read error propagates to password checks and prevents overwriting
an unread record. This differs from an absent settings object (defaults)
or an invalid settings record (`settings_load` returns `-EINVAL` and applies
defaults).

**Shell window and clipboard.** `shellwin_start()` registers `shell`
(Super+Return). `shellwin_open()` launches asynchronously; `shellwin_open_line`
waits until the window opens and `shellwin_runner` connects it to the
launcher. A window is a native text view, not a VT emulator. Each owns a
`SH_SESSION_WINDOW` session, a view task, a runner and an output reader.
The runner waits until the reader drains the command's output before
appending its status. The indexed scrollback ring uses `shw_ring_init`,
`shw_ring_put`, `shw_ring_line`, `shw_ring_info`, `shw_ring_copy`,
`shw_ring_first`, `shw_ring_end` and `shw_ring_fini`. `shw_view_new`,
`shw_draw` and `shw_view_free` manage recycled line views. `shw_scroll`,
`shw_clear`, `shw_press`, `shw_drag`, `shw_release`, `shw_copy` and
`shw_comp_collect` implement interaction and completion. Tests can inspect
`shellwin_stat`, `shellwin_line`, `shellwin_prompt` and `shellwin_surface`.
`clip_set(text, len)` copies the single text selection (zero length clears);
`clip_len()` reports bytes and `clip_get(buf, cap)` returns `-ENODATA` if
empty or `-EMSGSIZE` without a partial copy if the buffer is too small.

### `guest/apps`

**Sessions.** `shell` and `shjob` implement the shell over `@sh_session`
(`guest/layout/shell.mlir`). Each session owns its jobs, numbering, input
queue and output sink. `sh_session_new(kind, out_pipe)` returns a session
or null. On success it owns the write end of any supplied byte pipe.

- `SH_SESSION_CONSOLE` requires a null pipe. `shell_run(arg)` handles the
  serial prompt, VT editing and Tab completion.
- `SH_SESSION_WINDOW` requires a pipe and sends plain text to the window.
- `SH_SESSION_SCRIPT` takes either a pipe or a null console sink and has
  no editor, history or keys.

`sh_session_run(session, line, len)` accepts one line at a time per session.
It waits for the foreground job to end or stop, but returns 0 after starting
a background job. Interactive sessions reset the editor and record the line.
The usual result is the last stage's status; special statuses include 2 for
parse failure, 127 for an unknown command, 130 for cancellation and 148 for
a stopped job. A concurrent call gets `-EBUSY`, a call after `sh_session_end`
gets `-ECANCELED`. `sh_session_say` and `sh_session_fail` use the session
sink, as do usage, errors, job notices and interrupt echoes.

`sh_session_interrupt` and `sh_session_stop` request Ctrl+C and Ctrl+Z
without blocking. Stops are cooperative: stages reach `sh_job_gate` when
handling records, sleeping or reading keys, not necessarily during a device
operation. `sh_session_jobs(session, out, max)` returns `@sh_job_info`
records by job number. `jobs`, `fg`, `bg` and `kill %n` affect only this
session. Background completion notices go to pipe sinks immediately or to
the console before the next prompt.

`sh_session_end(session)` bars new lines and interrupts a starting or
foreground line. `sh_session_free(session)` returns `-EBUSY` while a line
runs; otherwise it cancels, joins and frees jobs and closes the write end.
Keep draining the output pipe through end-of-stream or close its read end
so shutdown cannot block on a final write.

**Parsing and pipelines.** `sp_new()` allocates `@sp_pipeline`; release it
with `sp_free`. `sp_parse(line, len, pl)` returns the number of stages (zero
for a blank line), `-EINVAL`, `-E2BIG` or `-ENOMEM`. Space and tab separate
words; unquoted `|` separates stages and a final unquoted `&` selects the
background. Single quotes are literal; double quotes recognize `\"` and
`\\`. Outside quotes a backslash quotes the next byte. Empty stages and
unterminated quotes are invalid. Limits: 65535 bytes (`LE_MAX`), eight
stages (`SP_STAGES`), sixteen words per stage (`SP_WORDS`). `sp_argc`,
`sp_argv`, `sp_lens` and `sp_background` expose the result.

Commands implement `fn(ctx) -> status`. `r0-gen mph` turns
`guest/apps/commands.txt` into the lookup tables used by `sh_cmd_lookup`,
ordered help and usage strings. The registry gives the available commands;
device-dependent actions still require a bound device.

- `sh_argc`, `sh_arg(ctx, i)` and `sh_arglen(ctx, i)` include the command
  as word 0. Past the end they supply an empty string and zero length.
  `sh_arg_is`, `sh_arg_word` (index in an empty-word-terminated list of
  NUL-separated words, or −1), `sh_word_nth` and `sh_arg_shape` dispatch
  subcommands and check counts. `sh_arg_u64` and `sh_arg_i64` return two
  results, value and status (0 or `-EINVAL`), for decimal or `0x` numbers.
  `sh_arg_join(ctx, from, nl)` returns a caller-freed buffer and length or
  `(null, -ENOMEM)`; `sh_arg_join_into` truncates at caller capacity.
- `sh_write` and `sh_flush` handle text. `sh_emit`, `sh_emit_int`,
  `sh_emit_obj` and `sh_emit_span` pass typed records, including references
  to object ranges rather than copies. `sh_xf` runs a step and end function;
  adjacent `grep`, `head` and `wc` transforms fuse into one task. Other
  stage boundaries use bounded record pipes. `sh_lines` and `sh_lines_end`
  reconstruct lines, including a final partial line. `sh_puts`, `sh_putu`,
  `sh_puti`, `sh_puthexpad` and `sh_putfrac` format output. `sh_fail`
  names errors through `sh_errname` and returns 1; `sh_usage` returns 2.
  `sh_sleep` is interruptible. `sh_last_job` reports the previous line's
  scheduler job.
- `sh_session_input(session, p, n)` queues as many bytes as fit
  (`SH_INPUT_CAP` = 4096), or returns `-EPIPE` for scripts.
  `sh_read_secret(ctx, prompt, buf, cap)` reads a foreground line without
  echo or NUL termination, returning its byte count, `-ECANCELED`,
  `-EMSGSIZE` or `-EPIPE`. `cmd_settings` uses it for `passwd`: two matching
  nonempty entries set a password; `passwd -d` removes it. Other settings
  commands are `theme`, `wallpaper`, `tz` and `motion`. `tz utc` stores
  `UTC0`, overriding the boot rule. `cmd_desk` provides `notify` (an
  `EV_NOTICE` event) and `volume`.

**Editor, history and completion.** `sh_session_editor` returns the
interactive session's editor. `lineedit` uses a UTF-8 piece table with
extended grapheme movement and a 32-line history ring. `le_create(sink, ctx)`
accepts null for no echo. `le_action(le, action)` returns 0 while editing,
1 for `LE_SUBMIT`, 2 for `LE_CANCEL`, 3 for `LE_COMPLETE` or a negative
error. `le_feed(le, byte)` maps serial bytes and VT sequences to actions.
`le_insert`, `le_text`, `le_len`, `le_cursor`, `le_line`, `le_history` and
`le_destroy` complete the interface. `shhist` keeps distinct append objects
for console and window history, shared within each kind (`shh_load`,
`shh_append`, `shh_open`, `shh_add`).

`sh_session_complete(session, line, len, cursor, c)` fills `@sh_completion`
with a candidate pipe, query task, word start and kind. `shcomplete` looks
up registry words at stage starts, `%` jobs in this session or object IDs
within ranges matching the typed hex digits. Read `REC_LINE` candidates
with `pipe_get` and call `sh_completion_end(c)` even when stopping early;
it closes the reader and joins the query.

### `guest/test`

**Image and registry.** `build/build.sh test` builds `build/out/test/os.elf`
and runs the compiler checks. `guest/test/boot.mlir` replaces
`guest/boot/boot.mlir`; the production image excludes `guest/test/` and
`build/out/gen/test/`. `guest/layout/` supplies definitions and
`guest/render/shaders/` supplies generator inputs, not standalone guest
objects. The test PVH entry uses a 64 KiB stack. `kmain_test(start_info)`
initializes the system, spawns the interactive runner and idles. The runner
calls `system_start`, starts the watchdog and runs selected tests.

`r0-gen tests guest/test` collects public `test_*` definitions of type
`() -> i64` into `build/out/gen/test/test_table.mlir` (`@r0_tests`,
`@r0_test_count`) in name order. Duplicate names, private definitions and
wrong signatures are errors. A test returns 0 for success, `t_skip(reason)`
for an unavailable prerequisite or another code for failure. A bare −1
without a recorded skip reason fails. Typical output is `TEST <name> ok`,
`TEST <name> SKIP <reason>` or `TEST <name> FAIL <code>`, followed by
per-CPU scheduler counters and `TESTS PASSED n skipped k` or `TESTS FAILED k/n`.
The guest writes 0 for pass or 1 for fail to `isa-debug-exit` port `0xf4`;
QEMU reports `(value << 1) | 1`, so an ordinary passing test boot exits
with host status **1**.

**Selection and scheduling.** `tools/verify.sh [--jobs N] [CASE...]` reads
case definitions from `tools/cases/`. A case may run multiple boots, custom
host checks or the production image. `--jobs` limits concurrent VMs.

- `test.cases = "a,b"` selects tests by `case=<name>`. The harness defaults
  to `suite=own` (only explicitly named tests); `suite=full` also includes
  generic tests without a case list. With no `case=` the runner can select
  only generic tests. `tests_of` can select another case's guest tests.
  `R0_ONLY` passes an additional comma-separated `only=` filter, **not** an
  exemption from a case's required tests.
- For shardable cases, `shard=i/K` distributes selected nonexclusive tests
  by rank modulo K. `test.exclusive` keeps a test in shard 0; it does not
  reserve the host. Case-level `exclusive=1` does that. `test.pure` marks
  device-, shared-state- and timing-independent tests safe to run together.
  The first phase uses up to one worker per CPU; the remaining tests run
  serially. Both test flags are unit attributes, not Boolean values.
- `test.timeout_ms = N : i64` sets a positive watchdog limit in place of
  60 s. `VERIFY_TEST_TIMEOUT_MS` supplies a boot-wide minimum. The runner
  subtracts the largest KVM steal-time increment on any CPU from elapsed
  wall time. This is separate from the host's per-boot timeout.
- An ordinary test boot needs the passing summary and expected QEMU status.
  Each `requires_tests` name must have an `ok` line in the case logs; a
  skip is insufficient. The harness also checks for unexpected virtio
  reports. Cases can check audio, screenshots, network peers and device
  model logs (`tools/vhost/`). Missing host prerequisites declared by
  `requires_host` can skip an entire case before boot.
