// Zstandard compressor tests (guest/lib/compress/zstdenc.mlir, zstdmatch.mlir).
//
// Inputs: @text, a 32 KiB excerpt of an earlier docs/SPEC.md; a repetitive input
// (100000 bytes of a 61-byte phrase with a counter digit changing every 4 KiB);
// 16 KiB of xorshift64 bytes; a 300000-byte multi-block input of runs copied
// from @text at pseudo-random offsets with random bytes in between, and its
// first 64 KiB (the object store's chunk size); the empty input; 50000 copies
// of one byte; a single byte.  Every input is encoded at levels 1, 3, 9, 16,
// 19 and 22; each encoding must succeed, be deterministic (a second encoding
// is byte-identical) and stay within len + 3 * blocks + 18 bytes;
// the repetitive and one-byte inputs must compress below 1/20 and to at most
// 24 bytes; on @text level 19 must be smaller than level 3.  Every frame is
// printed as ZSTDENC:<name>:<level>:<srclen>:<sha256(src) hex>:<frame hex>
// (the 300000-byte input at levels 3 and 19 only, to bound serial output) and
// tools/frame_verify.py decodes each with the host zstd CLI, compares the
// text frames with host `zstd -<level>` and checks the ratios.
// ZSTDENC-TIME:<name>:<level>:<srclen>:<ns> lines give the guest encode time
// (monotonic_ns) for @text and the 64 KiB chunk.  test_zstd_encode_errors
// checks -10 for levels 0, 23 and -1 and -1 when cap is one byte short of the
// frame or zero.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @putc(i8)
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @serial_out(!llvm.ptr, i64)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @sha256_digest(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @zstd_encode(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.mlir.global internal constant @LEVELS(dense<[1, 3, 9, 16, 19, 22]> : tensor<6xi8>) : !llvm.array<6 x i8>
  llvm.mlir.global internal constant @TEXT("# Direct Native SMP Operating System\0A\0A**An integrated design for a trusted, single-image, IR-authored OS on Q35 and KVM**\0A\0AResearch date: 18 November 2026, Asia/Singapore. Seventh research revision: unlimited engineering effort, finite runtime resources. This document replaces the earlier architecture where it conflicts with the requirements below. It is a proposed system design, not a report of an implemented or benchmarked OS.\0A\0AThe selected architecture is a shared-address-space SMP kernel in which application code, shell commands, networking, storage, graphics and runtime code execute directly at CPL 0. Every vCPU schedules useful work independently. Components call one another as ordinary native functions and share ordinary memory. The system contains no process protection model, syscall boundary, mandatory IPC path, component admission mechanism, executable manifest, provenance framework or project-specific verification pipeline. Guest software is assumed correct, safe and owned by the user.\0A\0AAll guest implementation source remains MLIR or LLVM IR. Native C/C++ and TableGen implement the host compiler, dialects, analyses and lowerings. The repository contains the full LLVM source. The deployment artifact is one ELF image with embedded code and static assets. QEMU 11.1.3 stable, Q35, KVM and x86-64 PVH are the sole platform target for this revision. The release listing distinguishes 11.1.3 stable from 11.2.0-rc0; the latter is not selected. [S01] [D01]\0A\0AThe performance objective is low total CPU work, low memory traffic and footprint, useful multicore scaling, and responsiveness while all subsystems operate concurrently. The recommendations below are an original synthesis of the literature and platform behavior. Published speedups belong to the cited systems; they are not predictions for this OS.\0A\0AThis revision treats engineering effort, compiler implementation complexity and offline optimization time as unconstrained. It adds stalled-participant lifetime design, active-worker control, effect-aware extraction, coupled representation and lifetime optimization, encoded execution, and static or finite-mode pipeline compilation to the existing complete system design. A technique remains conditional only when its runtime cost, workload semantics or actual Q35/KVM interface makes it conditional.\0A\0AChapters 1-31 give the complete integrated system. Chapters 32-38 deepen execution, resource allocation, storage, compilation and machine code. Chapters 39-43 add the latest concurrency, compressed-execution and compiler design, with concrete selection rules and coding-agent outputs. These chapters describe one architecture, not additional runtime layers. Chapter 44 distinguishes research evidence from the proposed synthesis and links the sources.\0A\0A## 1 Revised assumptions and concrete architecture decisions\0A\0A### 1.1 What is removed\0A\0ARemove the earlier proof dialect, ownership-verification framework, source-admission policy engine, artifact manifests, provenance records, image attestations, ABI-version negotiation between internal components, capability checks, post-link acceptance gates and mandatory compiler translation validation. Do not replace these with renamed equivalents. Ordinary compilation needs operation definitions and lowering semantics, but the project does not need a second framework to establish that trusted source is trustworthy.\0A\0ARemove the secondary platform, TCG execution and replay workflows, Linux/POSIX compatibility, legacy virtio transports, generic process isolation and compulsory service layering. Use the modern PCI virtio interface on Q35. Host-facing protocols that a selected device actually speaks remain implemented; an internal API does not imitate those protocols.\0A\0ANo subsystem requires its own thread, queue, allocator or data representation just because it has a separate source directory. A packet handler can call a storage lookup and a cryptographic routine directly. A shell command can obtain a native object reference. The renderer can consume the same image buffer that a decoder produced. An asynchronous boundary appears only when waiting, parallel work, CPU locality or device execution makes it useful.\0A\0A### 1.2 What remains because it performs useful work\0A\0A| Mechanism | Reason to retain it | Minimal form |\0A|---|---|---|\0A| CPU synchronization | Multiple CPUs really execute simultaneously | Local ownership, occasional atomics, short locks or immutable publication |\0A| Device ordering | Backends consume descriptors and buffers asynchronously | Required publication/completion ordering only |\0A| Lifetime bookkeeping | A task or device can still be using a shared object | Scope lifetime, completion counter, or delayed free where needed |\0A| Backpressure | Memory, queue slots and device bandwidth are finite | Credits and bounded pending work |\0A| CoW transaction metadata | A crash can interrupt a persistent update | Root pointers, commit records and allocation state |\0A| Clock update sequence | KVM can update a shared clock record during a read | The protocol's small consistency read loop |\0A| Compression metadata | The decoder needs size, codec and location | Compact extent descriptor |\0A| Cryptographic authentication | It is the requested function of authenticated encryption | Algorithm-required tag processing |\0A\0AThese mechanisms are not code-admission or component-isolation machinery. Safe source does not make two simultaneous stores execute sequentially, turn an unfinished disk write into durable data, or give an idle CPU notice of new work. Implement the coordination itself directly and avoid redundant checks around it.\0A\0A### 1.3 Selected defaults\0A\0AUse one scheduler per vCPU, one shared task model, per-CPU ready queues, queue-local I/O state, work stealing for movable computation, local timer preemption for long-running threads, and short continuations for frequent I/O completions. Give interactive and deadline-sensitive work latency-aware scheduling without reserving entire CPUs unnecessarily.\0A\0AUse a single physical-memory manager with NUMA-local allocation caches, a shared buffer representation, and direct pointers in RAM. Use a bespoke persistent object store as the filesystem: immutable CoW extent trees, mutable object heads, named collections and secondary indexes, independent compressed chunks, sharded transactions, and parallel cleaning. Paths are a presentation/query option rather than the storage identity.\0A\0AUse a native message-oriented network API, a queue-affine packet path, and integrated protocol/application processing. Provide Ethernet/IP transports where they exploit existing networking facilities; do not require POSIX sockets or byte-stream APIs internally. Graphics uses a shared scene representation with CPU and accelerated virtio-gpu renderers. CPU, audio, graphics and I/O work all use the same scheduling substrate.\0A\0A### 1.4 What unlimited engineering changes\0A\0ADo not preserve a generic runtime operation merely because specializing it is difficult. Build the needed interprocedural analysis, target instruction lowering, layout transformation, queue specialization or custom calling convention. Do not import a foreign-language implementation because rewriting a codec, GPU command encoder, numerical library or cryptographic kernel is time-consuming. The complete guest implementation remains IR.\0A\0AUnlimited effort does not imply a single implementation wins for every input. A small map, a billion-key immutable index and a concurrently updated ordered collection need different algorithms. Implement the useful alternatives and let the host compiler select statically wherever the facts are known. Where size, pressure or locality changes at runtime, emit a small native selector with hysteresis or an explicit operation-specific choice. No generic policy interpreter is needed.\0A\0ATreat the generated image as a Pareto optimization problem over useful work, critical-path latency, memory traffic, resident bytes, text size and energy if relevant. Development hours are absent from that objective. Every runtime counter, branch, background task and retained alternative must still earn its cost. A better design can contain more sophisticated host code and less guest work.\0A\0AThe main additions in this pass address host-stalled readers, wasted stealing, virtualized idle, effectful optimization, global representation selection, compressed scans and finite-mode media schedules. Earlier co-design mechanisms remain integrated: lazy parallel work, causal scheduling, joint resource policy, concurrent CoW preparation, incremental views, asynchronous arenas and exact machine IR. No option is omitted because of engineering effort.\0A\0A## 2 What the research suggests for this particular system\0A\0A### 2.1 Scheduling and native execution literature\0A\0A| Work | Relevant result or design idea | Adaptation here |\0A|---|---|---|\0A| Shenango, NSDI 2019 | Fine-grained resource allocation avoids dedicating peak-load polling resources permanently | Adapt polling and active worker count to load; no required dispatcher CPU [D08] |\0A| Caladan, OSDI 2020 | SMT and memory-hierarchy interference matter alongside runnable-task counts | Use topology and pressure information when placing compute and latency-sensitive work [D09] |\0A| Shinjuku, NSDI 2019 | Preemption helps mixed short and long requests | Preempt long native threads locally; do not copy its centralized dispatch architecture [D10] |\0A| Demikernel, SOSP 2021 | Asynchronous datapath composition can span different I/O devices | One lightweight completion model for network, disk and other asynchronous work [D12] |\0A| Junction, NSDI 2024 | Shared address spaces and reduced dedicated resources can make native I/O practical at higher density | Reuse direct memory references and shared resource pools; omit its compatibility and isolation requirements [D11] |\0A| User-interrupt study, NSDI 2025 | Preemption gains depend on the surrounding scheduling architecture | Use ordinary ring-0 interrupts; do not require UINTR support merely to follow a paper [D15] |\0A| SBB, OSDI 2026 | Central dispatch, timer and monitor roles can limit scaling; task stealing and flow migration address different imbalance timescales | Distributed CPU scheduling, transient task movement, infrequent state migration [D13] |\0A| Rakaia, OSDI 2026 | Extracting messages during receive processing avoids extra queues and worker machinery | Decode a complete request early and invoke or schedule its native continuation directly [D14] |\0A\0AThe resulting design is not a single reactor running the entire OS. Each vCPU executes its own work, and the same image can have many outstanding I/O operations and many simultaneously executing threads. Queue-local ownership is a placement choice for a small mutable structure; it is not a limit of one task or one CPU for the system.\0A\0A### 2.2 Why no single published scheduler is copied wholesale\0A\0AMuch of the literature targets Linux userspace, dedicated physical NIC queues, datacenter RPCs and particular interrupt mechanisms. This OS controls the guest scheduler and runs trusted code at ring 0, but its I/O still passes through virtio and a host backend. Therefore it can remove user/kernel crossings while still paying virtual interrupt, notification, host scheduling and backend costs.\0A\0AUse the literature's mechanisms where their prerequisites hold. Do not assume that a microsecond preemption interval measured on a particular physical machine is optimal under KVM. The OS can offer very responsive service without triggering a timer exit every few microseconds. The chosen default combines cheap cooperative boundaries in small generated kernels with timer preemption for long computation.\0A\0A### 2.3 Storage and graphics literature\0A\0AScaleLFS motivates parallel cleaning with independently managed victim work, rather than a global cleaner lock. WSBuffer motivates avoiding a forced page-cache copy for every write and avoiding full-page read-modify-write for small updates. MedFS motivates bounded delta handling for small overwrites, while RubikFS motivates grouping similar cold data for compression. These are ingredients for the bespoke design, not reasons to import their Linux implementations. [D19] [D20] [D21] [D22]\0A\0AWiscKey separates index maintenance from large-value movement. BetrFS illustrates when buffered ordered indexes help small updates. Neither establishes that a large LSM tree is best for a mixed interactive filesystem: lookup amplification, compaction and memory budgets still matter. The selected default uses direct CoW B+tree indexes and separate data extents, with buffered-update variants only for collections that need them. [D23] [D24]\0A\0ACurrent Vello work explores CPU, GPU and compute rendering with shared scene infrastructure. The useful lesson is to preserve one scene description and choose where work executes, not to force a GPU launch for a tiny screen update. The renderer described below adopts that flexibility while retaining its own IR-authored implementation. [D31]\0A\0A### 2.4 Additional evidence and its applicability\0A\0ASIGCOMM 2026's study of host-network latency identifies CPU scheduling and accounting, including interrupt-work attribution, as important contributors to observed tail latency. MUSched, an OSDI 2026 mobile-system study, illustrates the value of seeing dependencies along an interaction path. This OS already has one runtime and direct calls, so it can carry urgency and service accounting through a job without recreating mobile IPC machinery. [E01] [E02]\0A\0AFAST 2026's HARE models the way cache allocation changes demand for other resources. uCache demonstrates application-informed caching in a shared-address-space system. The design adopts those two ideas together: native cache operations expose useful object semantics, and a slow resource controller considers memory, CPU and I/O jointly. The cache remains directly callable; neither paper's complete service architecture is imported. [E05] [E06]\0A\0AConTree's 2026 work demonstrates concurrent path-copying updates and identifies structural dependencies that limit naive B+tree update pipelines. Its AERT and B-Elastic Tree are relevant algorithm candidates. This revision applies the concurrency lesson to a durable, batched, partitioned CoW design; it does not claim that an in-memory paper supplies disk persistence automatically. [E08]\0A\0ANew compiler work includes an upstream MLIR static memory planner reported in October 2026, persistent e-graph research, constrained transformation search and compile-time IR interpretation. The upstream planner is a useful starting mechanism, not a whole-OS asynchronous allocator. Workshop prototypes and developer presentations are identified as such in the source register; the additional OS compiler mechanisms specified here are original proposals. [E13] [E14] [E15] [E16]\0A\0A### 2.5 Findings that change the implementation details\0A\0AThe latest pass strengthens the concurrency design with stalled-participant reclamation and active-worker control. A short guest read section does not bound host descheduling, so epoch reclamation has an explicit retention tradeoff. Workers stop searching when useful parallelism is scarce while device wakeups remain armed. Chapter 39 gives the concrete mechanisms.\0A\0AThe compiler now includes effect-aware extraction and a global representation model that prices conversions, shared reuse and asynchronous lifetimes together. Compression participates in execution: typed collection scans can consume encoded values or fuse tile decoding with their consumer. Static and finite-mode media schedules remove internal task dispatch where rates are known. Chapters 40-42 distinguish upstream facilities, published research and the project extensions needed to realize this design.\0A\0A## 3 Q35, KVM and PVH from the first boot\0A\0A### 3.1 One concrete platform\0A\0ABuild and run against QEMU 11.1.3 stable with the Q35 machine and KVM accelerator. Use modern virtio PCI devices and MSI-X. Select the host CPU model for the dedicated VM deployment. Expose actual socket/core/thread topology, and pass NUMA topology only when it corresponds to meaningful host placement. No alternate emulation backend or non-Q35 machine is part of the design.\0A\0AThe baseline launch shape is `qemu-system-x86_64 -machine q35,accel=kvm -cpu host -smp ... -m ... -kernel os.elf`, with explicit virtio devices and host backends added by the ordinary launch script. This is a command shape, not a claim that a fully configured launch has been executed. Configuration is a short script and compiled constants; there is no artifact-manifest subsystem.\0A\0APrefer a stable deployment without live migration for maximum CPU specialization and predictable memory placement. This does not require ignoring KVM's live clock fields or other protocol behavior. Host maintenance can shut down and restart the image normally. Code upgrades rebuild the single image; internal components need no independent version protocol.\0A\0AOrdinary guest instructions execute on the physical CPU through KVM. Guest CPL 0 removes internal user/kernel transitions, but it does not remove virtualization exits, host backend work or device latency. Optimize notifications, APIC accesses, polling and host placement alongside the guest instruction stream. Native execution and paravirtual I/O are complementary choices here.\0A\0A### 3.2 The actual PVH entry path\0A\0AThe stable QEMU loader looks for the PVH ELF note and arranges the firmware handoff. Retain the required `XEN_ELFNOTE_PHYS32_ENTRY`, an addressable 32-bit physical entry, and the documented PVH boot information. PVH does not mean QEMU enters an arbitrary 64-bit function with all long-mode state initialized. [D05] [S12] [S16] [S18]\0A\0AThe bootstrap establishes its own stack, GDT, page tables, long mode and initial interrupt state, then enters native 64-bit IR-generated code. Architectural sequences are typed MLIR operations lowered by native host code into exact instructions. There are no separately authored guest C or assembly stubs.\0A\0AUse firmware-provided ACPI information for processor enumeration, interrupt routing, PCI ECAM and memory/topology facts. A bespoke OS still needs the Q35 device addresses and CPU identities that actually exist. Read the small required tables directly instead of importing a general hosted ACPI subsystem. Static Q35 power/reboot support can use the platform's defined registers; no general AML interpreter is required for the initial fixed-device system.\0A\0A### 3.3 Bring up all processors early\0A\0AThe bootstrap CPU allocates per-CPU state, stacks and initial scheduler queues, then starts application processors through the x86 AP startup mechanism. Each AP enters through a small low-memory startup sequence, enables the common address space, installs its local descriptor tables and stack pointers, configures local interrupts and joins the scheduler. A startup rendezvous is acceptable once; there is no recurring global scheduling barrier.\0A\0AKeep per-CPU current-task pointer, run queues, timer structure, interrupt nesting count, preemption nesting count, local allocator caches, idle state and statistics together in deliberately arranged storage. Put frequently written fields from different CPUs on different cache lines. Read-mostly topology data is shared.\0A\0AAll CPUs use the same ordinary mappings. Task switches do not change CR3 or flush the TLB. Page tables still exist to translate addresses and establish hardware memory attributes; their presence does not create component isolation. Map ordinary RAM with the appropriate write-back type, device BARs with their required type, and GPU/shared windows according to the device contract.\0A\0A### 3.4 Interrupts and architectural state\0A\0AUse local APIC timers, IPIs and MSI-X steering. Interrupt entry records the minimal architectural state, recognizes the cause and normally marks local work ready. Small integer-only completion-bookkeeping batches may run immediately if that saves a scheduling round trip, but an interrupt does not call an arbitrary potentially blocking application chain.\0A\0AKeep the fixed interrupt-entry code free of SIMD use; save task extended state when an actual context switch requires it. Use the available XSAVE family according to the chosen CPU feature set. Ordinary task code can freely use supported SIMD. Frequent context switches between wide-vector tasks are a placement and scheduling cost, so batch such work sensibly rather than banning vectorization.\0A\0AThe no-SIMD rule applies to the entire unsaved interrupt call path, including compiler-generated copies and auto-vectorized helpers. Run general packet parsing, crypto and application continuations after returning to scheduled work or after explicitly preserving the interrupted extended state. A short inline completion that only updates integer queue indices is a different case from invoking an arbitrary optimized callback. Keep exception/NMI entry independently usable without a sleeping allocator or scheduler lock.\0A\0AUse KVM paravirtual clock, steal-time and EOI facilities where exposed. These are direct performance interfaces to the selected environment, not a compatibility layer. The PV EOI protocol can avoid an APIC EOI access in applicable cases; its exact memory operation remains necessary. [D07] [D28]\0A\0A## 4 A native concurrent execution model\0A\0A### 4.1 Three forms of work, one runtime\0A\0A| Form | Representation | Best use |\0A|---|---|---|\0A| Direct call | Ordinary registers and stack | Same-CPU operations that can complete now |\0A| Continuation | Resume address plus only live state | I/O suspension, timers, short asynchronous pipelines |\0A| Preemptible thread | Stack and saved CPU context | Long computation, interactive commands, algorithms with natural call stacks |\0A\0AThese forms compose without process boundaries. A thread directly calls a lookup; a cache miss suspends it on an I/O completion; another runnable task takes the CPU. A network continuation can spawn a parallel compute group, then resume when the group completes. A command awaiting disk output does not stop the shell's input handler or renderer.\0A\0ADo not allocate a promise, reference-counted task object and queue node for every synchronous operation. Return directly when work completes immediately. Allocate suspended state only on the path that actually suspends, or embed it in an already existing request object. Known task graphs can share storage across non-overlapping stages.\0A\0A### 4.2 What runs on a vCPU\0A\0AEach vCPU's scheduler services ready continuations, runnable threads, due timers and the I/O queues currently assigned to it. It chooses bounded batches so one source does not monopolize the CPU. A scheduler pass is ordinary native code; the compiled hot path can combine queue completion, protocol processing and an application callback when their duration is short.\0A\0AA CPU running a long computation receives a local timer interrupt when competing work deserves service. If it is in a short non-preemptible mutation, it records a reschedule request and switches at the end. Otherwise it saves the current thread and selects another. Other CPUs continue executing throughout.\0A\0AI/O ownership is not permanently tied to one dedicated CPU per device. A queue has one active software consumer for locality. A lightly loaded queue can share a CPU with shell and compute work. A heavily loaded device can use several queues spread across CPUs. Queue ownership changes only when useful; application computation associated with requests can move independently.\0A\0A### 4.3 A compact task representation\0A\0AA task needs a ready-list/deque link or index, resume information, state, affinity preference, scheduling class and accounting sufficient for its policy. A thread additionally needs stack bounds and saved registers. A continuation needs its live captured values. Avoid universal fields for features that most tasks never use; store cold metadata separately.\0A\0AUse direct pointers for live RAM objects and compact indices for pool-local objects. There is no permission-bearing handle table between subsystems. Stable persistent object IDs are for storage identity, not access control. An ordinary function pointer is suitable where dispatch is truly dynamic; known targets become direct calls after specialization.\0A\0ATask states implement execution, not validation: ready, running, waiting and completed. An atomic transition is needed only when another CPU or interrupt can race with it. CPU-private transitions use ordinary stores. The same task must never be executed by two CPUs simultaneously unless the source explicitly spawned separate parallel work.\0A\0A### 4.4 Waiting without lost wakeups\0A\0AWaiting consists of publishing the continuation or waiter, coordinating with the producer's completion state, and relinquishing execution. Completion publishes the result before making the waiter runnable. Use one race-resolving state transition or the wait object's short lock so completion-before-park and park-before-completion both work.\0A\0ADo not implement waiting as \E2\80\9Clook at flag; if clear, sleep.\E2\80\9D The producer can complete between those actions. This is a concurrency algorithm, not a defensive check on trusted code. Likewise, an idle CPU advertises its sleep state before a final queue recheck, and a remote producer sends an IPI only when needed to wake it.\0A\0ACancellation is an explicit request to stop future work. A network transmit or disk write already handed to a backend can finish after the caller loses interest. Its buffer remains in use until completion or device reset has stopped access. Cancellation does not require generic safe-code enforcement; it needs ordinary lifetime logic in the operation being cancelled.\0A\0A### 4.5 Structured parallel computation\0A\0AUse fork/join groups for tree traversals, compression chunks, image tiles, hash chunks and numerical kernels. A group counter and parent continuation are enough when child lifetimes are scoped. Preserve fork/join semantics through high-level optimization and choose grain after useful work and memory traffic are known. Execute locally in the sequential order that keeps the common path cheap; expose coarse continuations for stealing and materialize transferable state only where needed. A source-level spawn is not an unconditional heap allocation and scheduler call.\0A\0APrefer local depth-first execution and stealing older coarse work for locality. Keep ordering-sensitive stream state on its queue owner; steal only independent computation or explicitly transferred work. No scheduler mechanism can infer that two arbitrary mutations commute merely because both callers are trusted.\0A\0ATapir provides the foundational compiler argument for retaining parallel control flow rather than lowering it immediately to opaque runtime calls. The selected compiler uses this principle, with the project's own MLIR operations and IR-authored scheduler. OpenCilk is an implementation reference, not a guest C/C++ runtime dependency. Chapter 32 specifies the work-first and suspension details. [E03] [E26]\0A\0A## 5 Scheduling for interaction, I/O and computation together\0A\0A### 5.1 Policy structure\0A\0AUse three scheduling needs within the same local scheduler: periodic/deadline work such as audio and presentation; latency-sensitive work such as shell input and short requests; and ordinary throughput work such as compression and computation. These are scheduling policies, not separate OS domains.\0A\0AFor periodic work, maintain an earliest-deadline queue with a work budget. For ordinary threads, use an EEVDF-inspired eligible virtual-deadline policy, which combines weighted service with responsiveness for short slices. For very small ready continuations within a selected task group, an intrusive FIFO is enough. The scheduler need not put every network packet into a balanced tree. [A23] [A24]\0A\0AGive each task group service credit and charge actual CPU time across its whole job, including deferred completion and protocol work. Suspend the interrupted task's service charge while unrelated interrupt work executes. Track completed useful units and estimated remaining work separately from CPU fairness; equal request counts do not replace fair CPU accounting. Interactive work can use a short requested slice, while bulk work uses longer slices. Bounded packet batches and a runnable-work check prevent receive livelock from starving the shell. Chapter 32 defines causal urgency propagation and the accounting boundaries.\0A\0A### 5.2 Preemption cost and initial tuning\0A\0ALet C be the measured cost of a context switch and its immediate cache effects, and q the execution slice. The direct scheduling overhead is approximately C/q before secondary cache and host effects. Choose q from measured C and desired latency, not a copied paper's timer interval.\0A\0AAn initial exploration range for ordinary compute slices is roughly 50-500 microseconds, with longer slices when no competing work is ready. These are tuning starting points, not established optima. Interactive wakeups can request earlier service; a frame/audio deadline determines its own latest start time. Never fire a periodic preemption interrupt just to switch from the only runnable task back to itself.\0A\0ACompiler-generated chunk boundaries can reduce the need for interrupts in compression and vector loops. Insert a lightweight scheduling opportunity at useful outer-loop boundaries only when the workload needs it. Native threads still have timer preemption, so responsiveness does not depend on every algorithm being manually rewritten as callbacks.\0A\0A### 5.3 Distributed balancing\0A\0AAn underloaded CPU first looks for work in its cache/NUMA neighborhood. Select a small number of victim queues, compare approximate load and steal a coarse batch. Avoid scanning every CPU on every scheduling turn. Approximate load counters are enough for placement and do not need a global atomic update per task.\0A\0ASeparate temporary and persistent imbalance. Temporary imbalance is handled by stealing independent tasks. Persistent imbalance can move queue ownership or flow groups after draining the relevant local mutation point. Do not send every packet to a central scheduler to obtain theoretically perfect balance. SBB's two-timescale separation is particularly relevant, while its userspace interrupt machinery is unnecessary here. [D13]\0A\0APrefer preserving cache affinity until measured queue delay exceeds the migration cost. A large compression job is easy to split; a single flow's mutable congestion/reassembly state is more expensive to move. Use the natural decomposability of the work instead of one migration policy for everything.\0A\0A### 5.4 SMT, NUMA and shared capacity\0A\0ATwo SMT siblings are not equivalent to two independent physical cores. Put latency-sensitive work on an otherwise lightly loaded physical core when latency matters; use siblings for additional throughput when contention is acceptable. Memory-bandwidth-heavy compression or graphics work can interfere with network processing even on different cores, so queue-delay and bandwidth pressure should affect placement.\0A\0AThe host's mapping of vCPUs to physical CPUs is part of the system. Guest topology is meaningful only if the host honors it. KVM steal time distinguishes some host scheduling loss from guest execution time; it should inform accounting and tuning, not cause a global scheduling reset. [D09] [D28]\0A\0ADo not statically reserve a CPU for every subsystem. Small VMs can run all roles on the same few CPUs. Larger machines can give high-rate network and storage queues preferred CPUs while lending their idle capacity to movable computation. Keep locality preferences soft except where a device queue's active-consumer rule requires a handoff.\0A\0A### 5.5 Deadlines and overload\0A\0AA deadline scheduler orders work; it cannot create CPU capacity or force a descheduled vCPU to run. Design audio buffers and frame queues with enough headroom for the selected KVM environment. When overloaded, reduce optional animation, batch background compression, delay cleaning within its free-space reserve and limit queued bulk requests. Preserve input processing and completion draining.\0A\0AUse latest-state coalescing for pointer motion and redundant repaint requests. Do not coalesce keystrokes, ordered edits, storage commits or application messages whose intermediate values matter. A bounded queue with meaningful backpressure is better than an ever-growing latency reservoir.\0A\0A## 6 Shared memory and synchronization with minimal machinery\0A\0A### 6.1 Share data; localize writes\0A\0AAll subsystems can use the same address space and pointer representation. Immutable code, tables, fonts and read-only objects are shared once. Mutable hot state is usually associated with the CPU")
  llvm.mlir.global internal constant @N_TEXT("text\00")
  llvm.mlir.global internal constant @N_REP("repetitive\00")
  llvm.mlir.global internal constant @N_RAND("random\00")
  llvm.mlir.global internal constant @N_BIG("multiblock\00")
  llvm.mlir.global internal constant @N_CHUNK("chunk64k\00")
  llvm.mlir.global internal constant @N_EMPTY("empty\00")
  llvm.mlir.global internal constant @N_BYTE("onebyte\00")
  llvm.mlir.global internal constant @N_SINGLE("single\00")
  llvm.mlir.global internal constant @M_FRAME("ZSTDENC:\00")
  llvm.mlir.global internal constant @M_TIME("ZSTDENC-TIME:\00")
  llvm.mlir.global internal constant @PHRASE("the quick brown fox jumps over the lazy dog; zstd test run #")

  func.func private @ld64(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %a : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @ld8(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }

  func.func private @st64(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %a : i64, !llvm.ptr
    return
  }

  func.func private @st8(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i8
    llvm.store %t, %a : i8, !llvm.ptr
    return
  }

  // xorshift64 step.
  func.func private @xs(%x: i64) -> i64 {
    %c13 = arith.constant 13 : i64
    %cm1 = arith.constant -1 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %t1 = arith.shli %x, %c13 : i64
    %t2 = arith.andi %t1, %cm1 : i64
    %x_1 = arith.xori %x, %t2 : i64
    %t3 = arith.shrui %x_1, %c7 : i64
    %x_2 = arith.xori %x_1, %t3 : i64
    %t4 = arith.shli %x_2, %c17 : i64
    %t5 = arith.andi %t4, %cm1 : i64
    %t6 = arith.xori %x_2, %t5 : i64
    return %t6 : i64
  }

  // Lowercase hex digit of v (0..15).
  func.func private @hexdigit(%v: i64) -> i8 {
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    %c87 = arith.constant 87 : i64
    %t1 = arith.cmpi slt, %v, %c10 : i64
    %t2 = arith.addi %v, %c48 : i64
    %t3 = arith.addi %v, %c87 : i64
    %t4 = arith.select %t1, %t2, %t3 : i64
    %t5 = arith.trunci %t4 : i64 to i8
    return %t5 : i8
  }

  // Writes p[0, n) as 2n hex digits at out; returns out + 2n.
  func.func private @put_hex(%out: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %b = func.call @ld8(%p, %i) : (!llvm.ptr, i64) -> i64
      %hi = arith.shrui %b, %c4 : i64
      %lo = arith.andi %b, %c15 : i64
      %dh = func.call @hexdigit(%hi) : (i64) -> i8
      %dl = func.call @hexdigit(%lo) : (i64) -> i8
      %o = arith.muli %i, %c2 : i64
      %ph = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %dh, %ph : i8, !llvm.ptr
      %pl = llvm.getelementptr %ph[1] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %dl, %pl : i8, !llvm.ptr
    }
    %len = arith.muli %n, %c2 : i64
    %e = llvm.getelementptr %out[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %e : !llvm.ptr
  }

  // Copies the NUL-terminated s to out; returns the end.
  func.func private @put_str(%out: !llvm.ptr, %s: !llvm.ptr) -> !llvm.ptr {
    %n = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
    %r = llvm.call @memcpy(%out, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %e = llvm.getelementptr %out[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %e : !llvm.ptr
  }

  // Writes ':' then v in decimal; returns the end.
  func.func private @put_dec(%out: !llvm.ptr, %v: i64) -> !llvm.ptr {
    %colon = arith.constant 58 : i8
    llvm.store %colon, %out : i8, !llvm.ptr
    %d = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %c24 = arith.constant 24 : i64
    %c10 = arith.constant 10 : i64
    %n = llvm.call @fmt_u64(%d, %c24, %v, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    %e = llvm.getelementptr %d[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %e : !llvm.ptr
  }

  // ZSTDENC:<name>:<level>:<srclen>:<sha256 hex>:<frame hex>, assembled in
  // one buffer and written with a single serial_out: a line longer than the
  // per-CPU console buffer printed with putc would leave in several records
  // that other CPUs' lines can fall between (io/serial.mlir).
  func.func private @print_frame(%name: !llvm.ptr, %level: i64, %src: !llvm.ptr, %n: i64, %fr: !llvm.ptr, %fn: i64) {
    %c1_i32 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %c256 = arith.constant 256 : i64
    %colon = arith.constant 58 : i8
    %nl = arith.constant 10 : i8
    %dg = llvm.alloca %c1_i32 x !llvm.array<32 x i8> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    llvm.call @sha256_digest(%dg, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %nl_len = llvm.call @strlen(%name) : (!llvm.ptr) -> i64
    %hexlen = arith.muli %fn, %c2 : i64
    %cap0 = arith.addi %c256, %nl_len : i64
    %cap = arith.addi %cap0, %hexlen : i64
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %tag = llvm.mlir.addressof @M_FRAME : !llvm.ptr
    %p1 = func.call @put_str(%buf, %tag) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %p2 = func.call @put_str(%p1, %name) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %p3 = func.call @put_dec(%p2, %level) : (!llvm.ptr, i64) -> !llvm.ptr
    %p4 = func.call @put_dec(%p3, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %colon, %p4 : i8, !llvm.ptr
    %p5 = llvm.getelementptr %p4[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %p6 = func.call @put_hex(%p5, %dg, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.store %colon, %p6 : i8, !llvm.ptr
    %p7 = llvm.getelementptr %p6[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %p8 = func.call @put_hex(%p7, %fr, %fn) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.store %nl, %p8 : i8, !llvm.ptr
    %p9 = llvm.getelementptr %p8[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %b0 = llvm.ptrtoint %buf : !llvm.ptr to i64
    %b1 = llvm.ptrtoint %p9 : !llvm.ptr to i64
    %len = arith.subi %b1, %b0 : i64
    llvm.call @serial_out(%buf, %len) : (!llvm.ptr, i64) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return
  }

  func.func private @print_time(%name: !llvm.ptr, %level: i64, %n: i64, %ns: i64) {
    %M_TIME_addr = llvm.mlir.addressof @M_TIME : !llvm.ptr
    %c58 = arith.constant 58 : i64
    %c10 = arith.constant 10 : i64
    llvm.call @puts(%M_TIME_addr) : (!llvm.ptr) -> ()
    llvm.call @puts(%name) : (!llvm.ptr) -> ()
    %t1 = arith.trunci %c58 : i64 to i8
    llvm.call @putc(%t1) : (i8) -> ()
    llvm.call @putu64(%level) : (i64) -> ()
    %t2 = arith.trunci %c58 : i64 to i8
    llvm.call @putc(%t2) : (i8) -> ()
    llvm.call @putu64(%n) : (i64) -> ()
    %t3 = arith.trunci %c58 : i64 to i8
    llvm.call @putc(%t3) : (i8) -> ()
    llvm.call @putu64(%ns) : (i64) -> ()
    %t4 = arith.trunci %c10 : i64 to i8
    llvm.call @putc(%t4) : (i8) -> ()
    return
  }

  // Largest acceptable frame: header (<= 14), raw blocks, checksum.
  func.func private @bound(%n: i64) -> i64 {
    %c3 = arith.constant 3 : i64
    %c131072 = arith.constant 131072 : i64
    %c1 = arith.constant 1 : i64
    %c18 = arith.constant 18 : i64
    %t1 = arith.divui %n, %c131072 : i64
    %t2 = arith.addi %t1, %c1 : i64
    %t3 = arith.muli %c3, %t2 : i64
    %t4 = arith.addi %n, %t3 : i64
    %t5 = arith.addi %t4, %c18 : i64
    return %t5 : i64
  }

  // Encode twice, require success, determinism and the size bound; print
  // the frame when show and the time when timed.  Returns the frame size or
  // -code.
  func.func private @encode_check(%name: !llvm.ptr, %src: !llvm.ptr, %n: i64, %level: i64, %show: i1, %timed: i1, %code: i64) -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %true = arith.constant true
    %c1 = arith.constant 1 : i64
    %t1 = func.call @bound(%n) : (i64) -> i64
    %cap_1 = arith.addi %t1, %c64 : i64
    %a_1 = llvm.call @alloc(%cap_1) : (i64) -> !llvm.ptr
    %b_1 = llvm.call @alloc(%cap_1) : (i64) -> !llvm.ptr
    %t2 = llvm.icmp "eq" %a_1, %null : !llvm.ptr
    %t3 = llvm.icmp "eq" %b_1, %null : !llvm.ptr
    %t4 = arith.ori %t2, %t3 : i1
    %if_1:2 = scf.if %t4 -> (i64, i1) {
      llvm.call @free(%a_1) : (!llvm.ptr) -> ()
      llvm.call @free(%b_1) : (!llvm.ptr) -> ()
      %rv0_1 = arith.subi %c0, %code : i64
      scf.yield %rv0_1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t5 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t5 -> (i64, i1) {
      %t0_1 = llvm.call @monotonic_ns() : () -> i64
      %m_1 = llvm.call @zstd_encode(%a_1, %cap_1, %src, %n, %level) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %t6 = llvm.call @monotonic_ns() : () -> i64
      %dt_1 = arith.subi %t6, %t0_1 : i64
      %m2_1 = llvm.call @zstd_encode(%b_1, %cap_1, %src, %n, %level) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %t7 = arith.cmpi sle, %m_1, %c0 : i64
      %t8 = scf.if %t7 -> (i1) {
        scf.yield %true : i1
      } else {
        %t9 = func.call @bound(%n) : (i64) -> i64
        %t10 = arith.cmpi sgt, %m_1, %t9 : i64
        scf.yield %t10 : i1
      }
      %r_1 = scf.if %t8 -> (i64) {
        %r_2 = arith.subi %c0, %code : i64
        scf.yield %r_2 : i64
      } else {
        %t11 = arith.cmpi ne, %m2_1, %m_1 : i64
        %t12 = scf.if %t11 -> (i1) {
          scf.yield %true : i1
        } else {
          %t13 = func.call @t_memeq(%a_1, %b_1, %m_1) : (!llvm.ptr, !llvm.ptr, i64) -> i1
          %t15 = arith.xori %t13, %true : i1
          scf.yield %t15 : i1
        }
        %r_3 = scf.if %t12 -> (i64) {
          %t16 = arith.addi %code, %c1 : i64
          %r_4 = arith.subi %c0, %t16 : i64
          scf.yield %r_4 : i64
        } else {
          scf.if %show {
            func.call @print_frame(%name, %level, %src, %n, %a_1, %m_1) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
          }
          scf.if %timed {
            func.call @print_time(%name, %level, %n, %dt_1) : (!llvm.ptr, i64, i64, i64) -> ()
          }
          scf.yield %m_1 : i64
        }
        scf.yield %r_3 : i64
      }
      llvm.call @free(%a_1) : (!llvm.ptr) -> ()
      llvm.call @free(%b_1) : (!llvm.ptr) -> ()
      scf.yield %r_1, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // encode_check at every test level; sizes[k] gets the frame size of
  // LEVELS[k]; 0 or the first failure code.
  func.func private @all_levels(%name: !llvm.ptr, %src: !llvm.ptr, %n: i64, %show: i1, %timed: i1, %code: i64, %sizes: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c6 = arith.constant 6 : i64
    %c1 = arith.constant 1 : i64
    %LEVELS_addr = llvm.mlir.addressof @LEVELS : !llvm.ptr
    %c10 = arith.constant 10 : i64
    %res_1 = scf.for %k_1 = %c0 to %c6 step %c1 iter_args(%res_2 = %c0) -> (i64) : i64 {
      %lv_1 = func.call @ld8(%LEVELS_addr, %k_1) : (!llvm.ptr, i64) -> i64
      %t1 = arith.muli %c10, %lv_1 : i64
      %t2 = arith.addi %code, %t1 : i64
      %m_1 = func.call @encode_check(%name, %src, %n, %lv_1, %show, %timed, %t2) : (!llvm.ptr, !llvm.ptr, i64, i64, i1, i1, i64) -> i64
      func.call @st64(%sizes, %k_1, %m_1) : (!llvm.ptr, i64, i64) -> ()
      %t3 = arith.cmpi slt, %m_1, %c0 : i64
      %t4 = arith.cmpi eq, %res_2, %c0 : i64
      %t5 = arith.andi %t3, %t4 : i1
      %res_3 = scf.if %t5 -> (i64) {
        %res_4 = arith.subi %c0, %m_1 : i64
        scf.yield %res_4 : i64
      } else {
        scf.yield %res_2 : i64
      }
      scf.yield %res_3 : i64
    }
    return %res_1 : i64
  }

  // The 61-byte phrase repeated, its last byte a digit that changes every 4 KiB.
  func.func private @fill_rep(%p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c61 = arith.constant 61 : i64
    %c60 = arith.constant 60 : i64
    %PHRASE_addr = llvm.mlir.addressof @PHRASE : !llvm.ptr
    %c48 = arith.constant 48 : i64
    %c12 = arith.constant 12 : i64
    %c10 = arith.constant 10 : i64
    scf.for %i_1 = %c0 to %n step %c1 : i64 {
      %k_1 = arith.remui %i_1, %c61 : i64
      %t1 = arith.cmpi slt, %k_1, %c60 : i64
      %v_1 = scf.if %t1 -> (i64) {
        %t2 = func.call @ld8(%PHRASE_addr, %k_1) : (!llvm.ptr, i64) -> i64
        scf.yield %t2 : i64
      } else {
        %t3 = arith.shrui %i_1, %c12 : i64
        %t4 = arith.remui %t3, %c10 : i64
        %t5 = arith.addi %c48, %t4 : i64
        scf.yield %t5 : i64
      }
      func.call @st8(%p, %i_1, %v_1) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  func.func private @fill_rand(%p: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c24 = arith.constant 24 : i64
    %x_1 = scf.for %i_1 = %c0 to %n step %c1 iter_args(%x_2 = %seed) -> (i64) : i64 {
      %x_3 = func.call @xs(%x_2) : (i64) -> i64
      %t1 = arith.shrui %x_3, %c24 : i64
      func.call @st8(%p, %i_1, %t1) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %x_3 : i64
    }
    return
  }

  // Runs of 16..143 bytes copied from @text at pseudo-random offsets, each
  // followed by 0..7 random bytes.
  func.func private @fill_big(%p: !llvm.ptr, %n: i64) {
    %c88172645463325252 = arith.constant 88172645463325252 : i64
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %TEXT_LEN = arith.constant 32768 : i64
    %c160 = arith.constant 160 : i64
    %c8 = arith.constant 8 : i64
    %c127 = arith.constant 127 : i64
    %c7 = arith.constant 7 : i64
    %TEXT_addr = llvm.mlir.addressof @TEXT : !llvm.ptr
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %w_1:2 = scf.while (%x_1 = %c88172645463325252, %i_1 = %c0) : (i64, i64) -> (i64, i64) {
      %t1 = arith.cmpi slt, %i_1, %n : i64
      scf.condition(%t1) %x_1, %i_1 : i64, i64
    } do {
    ^bb0(%x_2: i64, %i_2: i64):
      %x_3 = func.call @xs(%x_2) : (i64) -> i64
      %t2 = arith.shrui %x_3, %c16 : i64
      %t3 = arith.subi %TEXT_LEN, %c160 : i64
      %off_1 = arith.remui %t2, %t3 : i64
      %t4 = arith.shrui %x_3, %c8 : i64
      %t5 = arith.andi %t4, %c127 : i64
      %run_1 = arith.addi %c16, %t5 : i64
      %gap_1 = arith.andi %x_3, %c7 : i64
      %w_2:2 = scf.while (%i_3 = %i_2, %j_1 = %c0) : (i64, i64) -> (i64, i64) {
        %t6 = arith.cmpi slt, %j_1, %run_1 : i64
        %t7 = arith.cmpi slt, %i_3, %n : i64
        %t8 = arith.andi %t6, %t7 : i1
        scf.condition(%t8) %i_3, %j_1 : i64, i64
      } do {
      ^bb0(%i_4: i64, %j_2: i64):
        %t9 = arith.addi %off_1, %j_2 : i64
        %t10 = func.call @ld8(%TEXT_addr, %t9) : (!llvm.ptr, i64) -> i64
        func.call @st8(%p, %i_4, %t10) : (!llvm.ptr, i64, i64) -> ()
        %i_5 = arith.addi %i_4, %c1 : i64
        %j_3 = arith.addi %j_2, %c1 : i64
        scf.yield %i_5, %j_3 : i64, i64
      }
      %w_3:3 = scf.while (%x_4 = %x_3, %i_6 = %w_2#0, %j_4 = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
        %t11 = arith.cmpi slt, %j_4, %gap_1 : i64
        %t12 = arith.cmpi slt, %i_6, %n : i64
        %t13 = arith.andi %t11, %t12 : i1
        scf.condition(%t13) %x_4, %i_6, %j_4 : i64, i64, i64
      } do {
      ^bb0(%x_5: i64, %i_7: i64, %j_5: i64):
        %x_6 = func.call @xs(%x_5) : (i64) -> i64
        %t14 = arith.shrui %x_6, %c32 : i64
        func.call @st8(%p, %i_7, %t14) : (!llvm.ptr, i64, i64) -> ()
        %i_8 = arith.addi %i_7, %c1 : i64
        %j_6 = arith.addi %j_5, %c1 : i64
        scf.yield %x_6, %i_8, %j_6 : i64, i64, i64
      }
      scf.yield %w_3#0, %w_3#1 : i64, i64
    }
    return
  }

  // Real text at every level; level 19 beats level 3.
  func.func @test_zstd_encode_text() -> i64 {
    %c1_i32 = arith.constant 1 : i32
    %N_TEXT_addr = llvm.mlir.addressof @N_TEXT : !llvm.ptr
    %TEXT_addr = llvm.mlir.addressof @TEXT : !llvm.ptr
    %TEXT_LEN = arith.constant 32768 : i64
    %true = arith.constant true
    %c1000 = arith.constant 1000 : i64
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %c999 = arith.constant 999 : i64
    %sizes_1 = llvm.alloca %c1_i32 x !llvm.array<48 x i8> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %r_1 = func.call @all_levels(%N_TEXT_addr, %TEXT_addr, %TEXT_LEN, %true, %true, %c1000, %sizes_1) : (!llvm.ptr, !llvm.ptr, i64, i1, i1, i64, !llvm.ptr) -> i64
    %t1 = arith.cmpi eq, %r_1, %c0 : i64
    %t2 = scf.if %t1 -> (i1) {
      %t3 = func.call @ld64(%sizes_1, %c4) : (!llvm.ptr, i64) -> i64
      %t4 = func.call @ld64(%sizes_1, %c1) : (!llvm.ptr, i64) -> i64
      %t5 = arith.cmpi sge, %t3, %t4 : i64
      scf.yield %t5 : i1
    } else {
      scf.yield %false : i1
    }
    %r_2 = scf.if %t2 -> (i64) {
      scf.yield %c999 : i64
    } else {
      scf.yield %r_1 : i64
    }
    return %r_2 : i64
  }

  func.func @test_zstd_encode_repetitive() -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %REP_LEN = arith.constant 100000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %c1_i32 = arith.constant 1 : i32
    %N_REP_addr = llvm.mlir.addressof @N_REP : !llvm.ptr
    %c2000 = arith.constant 2000 : i64
    %c6 = arith.constant 6 : i64
    %c20 = arith.constant 20 : i64
    %c2900 = arith.constant 2900 : i64
    %sizes_1 = llvm.alloca %c1_i32 x !llvm.array<48 x i8> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %p_1 = llvm.call @alloc(%REP_LEN) : (i64) -> !llvm.ptr
    %t1 = llvm.icmp "eq" %p_1, %null : !llvm.ptr
    %if_1:2 = scf.if %t1 -> (i64, i1) {
      scf.yield %c1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t2 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t2 -> (i64, i1) {
      func.call @fill_rep(%p_1, %REP_LEN) : (!llvm.ptr, i64) -> ()
      %r_1 = func.call @all_levels(%N_REP_addr, %p_1, %REP_LEN, %true, %false, %c2000, %sizes_1) : (!llvm.ptr, !llvm.ptr, i64, i1, i1, i64, !llvm.ptr) -> i64
      %r_2 = scf.for %k_1 = %c0 to %c6 step %c1 iter_args(%r_3 = %r_1) -> (i64) : i64 {
        %t3 = arith.cmpi eq, %r_3, %c0 : i64
        %t4 = scf.if %t3 -> (i1) {
          %t5 = func.call @ld64(%sizes_1, %k_1) : (!llvm.ptr, i64) -> i64
          %t6 = arith.muli %t5, %c20 : i64
          %t7 = arith.cmpi sgt, %t6, %REP_LEN : i64
          scf.yield %t7 : i1
        } else {
          scf.yield %false : i1
        }
        %r_4 = scf.if %t4 -> (i64) {
          %r_5 = arith.addi %c2900, %k_1 : i64
          scf.yield %r_5 : i64
        } else {
          scf.yield %r_3 : i64
        }
        scf.yield %r_4 : i64
      }
      llvm.call @free(%p_1) : (!llvm.ptr) -> ()
      scf.yield %r_2, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  func.func @test_zstd_encode_random() -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %RAND_LEN = arith.constant 16384 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %c2463534242 = arith.constant 2463534242 : i64
    %c1_i32 = arith.constant 1 : i32
    %N_RAND_addr = llvm.mlir.addressof @N_RAND : !llvm.ptr
    %c3000 = arith.constant 3000 : i64
    %sizes_1 = llvm.alloca %c1_i32 x !llvm.array<48 x i8> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %p_1 = llvm.call @alloc(%RAND_LEN) : (i64) -> !llvm.ptr
    %t1 = llvm.icmp "eq" %p_1, %null : !llvm.ptr
    %if_1:2 = scf.if %t1 -> (i64, i1) {
      scf.yield %c1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t2 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t2 -> (i64, i1) {
      func.call @fill_rand(%p_1, %RAND_LEN, %c2463534242) : (!llvm.ptr, i64, i64) -> ()
      %r_1 = func.call @all_levels(%N_RAND_addr, %p_1, %RAND_LEN, %true, %false, %c3000, %sizes_1) : (!llvm.ptr, !llvm.ptr, i64, i1, i1, i64, !llvm.ptr) -> i64
      llvm.call @free(%p_1) : (!llvm.ptr) -> ()
      scf.yield %r_1, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // 300000 bytes (three blocks, matches across blocks; level 16 and up
  // split blocks) at every level, printed at levels 3 and 19; its first
  // 64 KiB printed and timed at every level.
  func.func @test_zstd_encode_multiblock() -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %BIG_LEN = arith.constant 300000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %c1_i32 = arith.constant 1 : i32
    %c6 = arith.constant 6 : i64
    %LEVELS_addr = llvm.mlir.addressof @LEVELS : !llvm.ptr
    %N_BIG_addr = llvm.mlir.addressof @N_BIG : !llvm.ptr
    %c3 = arith.constant 3 : i64
    %c19 = arith.constant 19 : i64
    %c4000 = arith.constant 4000 : i64
    %c10 = arith.constant 10 : i64
    %N_CHUNK_addr = llvm.mlir.addressof @N_CHUNK : !llvm.ptr
    %CHUNK_LEN = arith.constant 65536 : i64
    %c5000 = arith.constant 5000 : i64
    %sizes_1 = llvm.alloca %c1_i32 x !llvm.array<48 x i8> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %p_1 = llvm.call @alloc(%BIG_LEN) : (i64) -> !llvm.ptr
    %t1 = llvm.icmp "eq" %p_1, %null : !llvm.ptr
    %if_1:2 = scf.if %t1 -> (i64, i1) {
      scf.yield %c1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t2 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t2 -> (i64, i1) {
      func.call @fill_big(%p_1, %BIG_LEN) : (!llvm.ptr, i64) -> ()
      %r_1 = scf.for %k_1 = %c0 to %c6 step %c1 iter_args(%r_2 = %c0) -> (i64) : i64 {
        %lv_1 = func.call @ld8(%LEVELS_addr, %k_1) : (!llvm.ptr, i64) -> i64
        %t3 = arith.cmpi eq, %lv_1, %c3 : i64
        %t4 = arith.cmpi eq, %lv_1, %c19 : i64
        %t5 = arith.ori %t3, %t4 : i1
        %t6 = arith.muli %c10, %lv_1 : i64
        %t7 = arith.addi %c4000, %t6 : i64
        %m_1 = func.call @encode_check(%N_BIG_addr, %p_1, %BIG_LEN, %lv_1, %t5, %false, %t7) : (!llvm.ptr, !llvm.ptr, i64, i64, i1, i1, i64) -> i64
        %t8 = arith.cmpi slt, %m_1, %c0 : i64
        %t9 = arith.cmpi eq, %r_2, %c0 : i64
        %t10 = arith.andi %t8, %t9 : i1
        %r_3 = scf.if %t10 -> (i64) {
          %r_4 = arith.subi %c0, %m_1 : i64
          scf.yield %r_4 : i64
        } else {
          scf.yield %r_2 : i64
        }
        scf.yield %r_3 : i64
      }
      %r2_1 = func.call @all_levels(%N_CHUNK_addr, %p_1, %CHUNK_LEN, %true, %true, %c5000, %sizes_1) : (!llvm.ptr, !llvm.ptr, i64, i1, i1, i64, !llvm.ptr) -> i64
      %t11 = arith.cmpi eq, %r_1, %c0 : i64
      %r_5 = scf.if %t11 -> (i64) {
        scf.yield %r2_1 : i64
      } else {
        scf.yield %r_1 : i64
      }
      llvm.call @free(%p_1) : (!llvm.ptr) -> ()
      scf.yield %r_5, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // Empty input, one byte, and one byte value repeated 50000 times.
  func.func @test_zstd_encode_small() -> i64 {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %c1_i32 = arith.constant 1 : i32
    %BYTE_LEN = arith.constant 50000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %c90 = arith.constant 90 : i64
    %N_EMPTY_addr = llvm.mlir.addressof @N_EMPTY : !llvm.ptr
    %c6000 = arith.constant 6000 : i64
    %c6 = arith.constant 6 : i64
    %c13 = arith.constant 13 : i64
    %c6900 = arith.constant 6900 : i64
    %N_SINGLE_addr = llvm.mlir.addressof @N_SINGLE : !llvm.ptr
    %c7000 = arith.constant 7000 : i64
    %N_BYTE_addr = llvm.mlir.addressof @N_BYTE : !llvm.ptr
    %c8000 = arith.constant 8000 : i64
    %c24 = arith.constant 24 : i64
    %c8900 = arith.constant 8900 : i64
    %sizes_1 = llvm.alloca %c1_i32 x !llvm.array<48 x i8> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %p_1 = llvm.call @alloc(%BYTE_LEN) : (i64) -> !llvm.ptr
    %t1 = llvm.icmp "eq" %p_1, %null : !llvm.ptr
    %if_1:2 = scf.if %t1 -> (i64, i1) {
      scf.yield %c1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t2 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t2 -> (i64, i1) {
      scf.for %i_1 = %c0 to %BYTE_LEN step %c1 : i64 {
        func.call @st8(%p_1, %i_1, %c90) : (!llvm.ptr, i64, i64) -> ()
      }
      %r_1 = func.call @all_levels(%N_EMPTY_addr, %p_1, %c0, %true, %false, %c6000, %sizes_1) : (!llvm.ptr, !llvm.ptr, i64, i1, i1, i64, !llvm.ptr) -> i64
      %r_2 = scf.for %k_1 = %c0 to %c6 step %c1 iter_args(%r_3 = %r_1) -> (i64) : i64 {
        %t3 = arith.cmpi eq, %r_3, %c0 : i64
        %t4 = scf.if %t3 -> (i1) {
          %t5 = func.call @ld64(%sizes_1, %k_1) : (!llvm.ptr, i64) -> i64
          %t6 = arith.cmpi ne, %t5, %c13 : i64
          scf.yield %t6 : i1
        } else {
          scf.yield %false : i1
        }
        %r_4 = scf.if %t4 -> (i64) {
          %r_5 = arith.addi %c6900, %k_1 : i64
          scf.yield %r_5 : i64
        } else {
          scf.yield %r_3 : i64
        }
        scf.yield %r_4 : i64
      }
      %t7 = arith.cmpi eq, %r_2, %c0 : i64
      %r_6 = scf.if %t7 -> (i64) {
        %r_7 = func.call @all_levels(%N_SINGLE_addr, %p_1, %c1, %true, %false, %c7000, %sizes_1) : (!llvm.ptr, !llvm.ptr, i64, i1, i1, i64, !llvm.ptr) -> i64
        scf.yield %r_7 : i64
      } else {
        scf.yield %r_2 : i64
      }
      %t8 = arith.cmpi eq, %r_6, %c0 : i64
      %r_8 = scf.if %t8 -> (i64) {
        %r_9 = func.call @all_levels(%N_BYTE_addr, %p_1, %BYTE_LEN, %true, %false, %c8000, %sizes_1) : (!llvm.ptr, !llvm.ptr, i64, i1, i1, i64, !llvm.ptr) -> i64
        %r_10 = scf.for %k_2 = %c0 to %c6 step %c1 iter_args(%r_11 = %r_9) -> (i64) : i64 {
          %t9 = arith.cmpi eq, %r_11, %c0 : i64
          %t10 = scf.if %t9 -> (i1) {
            %t11 = func.call @ld64(%sizes_1, %k_2) : (!llvm.ptr, i64) -> i64
            %t12 = arith.cmpi sgt, %t11, %c24 : i64
            scf.yield %t12 : i1
          } else {
            scf.yield %false : i1
          }
          %r_12 = scf.if %t10 -> (i64) {
            %r_13 = arith.addi %c8900, %k_2 : i64
            scf.yield %r_13 : i64
          } else {
            scf.yield %r_11 : i64
          }
          scf.yield %r_12 : i64
        }
        scf.yield %r_10 : i64
      } else {
        scf.yield %r_6 : i64
      }
      llvm.call @free(%p_1) : (!llvm.ptr) -> ()
      scf.yield %r_8, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }

  // -10 for levels outside 1..22; -1 when cap is short by one or zero.
  func.func @test_zstd_encode_errors() -> i64 attributes {test.pure} {
    %false = arith.constant false
    %c0 = arith.constant 0 : i64
    %TEXT_LEN = arith.constant 32768 : i64
    %c64 = arith.constant 64 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %TEXT_addr = llvm.mlir.addressof @TEXT : !llvm.ptr
    %c10 = arith.constant 10 : i64
    %cm10 = arith.constant -10 : i64
    %c2 = arith.constant 2 : i64
    %c23 = arith.constant 23 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %LEVELS_addr = llvm.mlir.addressof @LEVELS : !llvm.ptr
    %c40 = arith.constant 40 : i64
    %c70 = arith.constant 70 : i64
    %c100 = arith.constant 100 : i64
    %c12 = arith.constant 12 : i64
    %c5 = arith.constant 5 : i64
    %cap_1 = arith.addi %TEXT_LEN, %c64 : i64
    %a_1 = llvm.call @alloc(%cap_1) : (i64) -> !llvm.ptr
    %t1 = llvm.icmp "eq" %a_1, %null : !llvm.ptr
    %if_1:2 = scf.if %t1 -> (i64, i1) {
      scf.yield %c1, %true : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %t2 = arith.xori %if_1#1, %true : i1
    %if_2:2 = scf.if %t2 -> (i64, i1) {
      %t3 = llvm.call @zstd_encode(%a_1, %cap_1, %TEXT_addr, %TEXT_LEN, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %t5 = arith.cmpi ne, %t3, %cm10 : i64
      %r_1 = scf.if %t5 -> (i64) {
        scf.yield %c2 : i64
      } else {
        scf.yield %c0 : i64
      }
      %t6 = arith.cmpi eq, %r_1, %c0 : i64
      %t7 = scf.if %t6 -> (i1) {
        %t8 = llvm.call @zstd_encode(%a_1, %cap_1, %TEXT_addr, %TEXT_LEN, %c23) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %t10 = arith.cmpi ne, %t8, %cm10 : i64
        scf.yield %t10 : i1
      } else {
        scf.yield %false : i1
      }
      %r_2 = scf.if %t7 -> (i64) {
        scf.yield %c3 : i64
      } else {
        scf.yield %r_1 : i64
      }
      %t11 = arith.cmpi eq, %r_2, %c0 : i64
      %t12 = scf.if %t11 -> (i1) {
        %t14 = llvm.call @zstd_encode(%a_1, %cap_1, %TEXT_addr, %TEXT_LEN, %cm1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %t16 = arith.cmpi ne, %t14, %cm10 : i64
        scf.yield %t16 : i1
      } else {
        scf.yield %false : i1
      }
      %r_3 = scf.if %t12 -> (i64) {
        scf.yield %c4 : i64
      } else {
        scf.yield %r_2 : i64
      }
      %w_1:2 = scf.while (%r_4 = %r_3, %k_1 = %c0) : (i64, i64) -> (i64, i64) {
        %t17 = arith.cmpi eq, %r_4, %c0 : i64
        %t18 = arith.cmpi slt, %k_1, %c6 : i64
        %t19 = arith.andi %t17, %t18 : i1
        scf.condition(%t19) %r_4, %k_1 : i64, i64
      } do {
      ^bb0(%r_5: i64, %k_2: i64):
        %lv_1 = func.call @ld8(%LEVELS_addr, %k_2) : (!llvm.ptr, i64) -> i64
        %m_1 = llvm.call @zstd_encode(%a_1, %cap_1, %TEXT_addr, %TEXT_LEN, %lv_1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %t20 = arith.cmpi sle, %m_1, %c0 : i64
        %r_6 = scf.if %t20 -> (i64) {
          %r_7 = arith.addi %c10, %lv_1 : i64
          scf.yield %r_7 : i64
        } else {
          %t21 = arith.subi %m_1, %c1 : i64
          %t22 = llvm.call @zstd_encode(%a_1, %t21, %TEXT_addr, %TEXT_LEN, %lv_1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
          %t24 = arith.cmpi ne, %t22, %cm1 : i64
          %r_8 = scf.if %t24 -> (i64) {
            %r_9 = arith.addi %c40, %lv_1 : i64
            scf.yield %r_9 : i64
          } else {
            %t25 = llvm.call @zstd_encode(%a_1, %c0, %TEXT_addr, %TEXT_LEN, %lv_1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
            %t27 = arith.cmpi ne, %t25, %cm1 : i64
            %r_10 = scf.if %t27 -> (i64) {
              %r_11 = arith.addi %c70, %lv_1 : i64
              scf.yield %r_11 : i64
            } else {
              %t28 = llvm.call @zstd_encode(%a_1, %m_1, %TEXT_addr, %TEXT_LEN, %lv_1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
              %t29 = arith.cmpi ne, %t28, %m_1 : i64
              %r_12 = scf.if %t29 -> (i64) {
                %r_13 = arith.addi %c100, %lv_1 : i64
                scf.yield %r_13 : i64
              } else {
                scf.yield %r_5 : i64
              }
              scf.yield %r_12 : i64
            }
            scf.yield %r_10 : i64
          }
          scf.yield %r_8 : i64
        }
        %k_3 = arith.addi %k_2, %c1 : i64
        scf.yield %r_6, %k_3 : i64, i64
      }
      %t30 = arith.cmpi eq, %w_1#0, %c0 : i64
      %t31 = scf.if %t30 -> (i1) {
        %t32 = llvm.call @zstd_encode(%a_1, %c12, %TEXT_addr, %c0, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %t34 = arith.cmpi ne, %t32, %cm1 : i64
        scf.yield %t34 : i1
      } else {
        scf.yield %false : i1
      }
      %r_14 = scf.if %t31 -> (i64) {
        scf.yield %c5 : i64
      } else {
        scf.yield %w_1#0 : i64
      }
      llvm.call @free(%a_1) : (!llvm.ptr) -> ()
      scf.yield %r_14, %true : i64, i1
    } else {
      scf.yield %if_1#0, %if_1#1 : i64, i1
    }
    return %if_2#0 : i64
  }
}
