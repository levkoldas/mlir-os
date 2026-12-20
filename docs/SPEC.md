# ring0 architecture

ring0 boots one trusted program on x86-64 Q35/KVM. This reference follows the program from the PVH entry point to the desktop, then examines the compiler and the decisions that span subsystems. Paths in backticks start at the repository root. Section numbers are stable so that source files can refer back to the design.

[Build and run](BUILD.md) · [Desktop and shell](USAGE.md) · [Dialects and APIs](DIALECTS.md) · [Virtio](VIRTIO_COVERAGE.md) · [Verification](VERIFY.md)

- **Kernel:** [1 Trust boundary](#1-system-model-and-trust-boundary) · [2 Influences](#2-design-influences) · [3 Boot](#3-pvh-boot-on-q35-and-kvm) · [4 Tasks](#4-a-native-concurrent-execution-model) · [5 Scheduling](#5-scheduling-for-interaction-io-and-computation-together) · [6 Synchronization](#6-shared-memory-and-synchronization-with-minimal-machinery) · [7 Memory](#7-memory-allocation-dma-and-shared-buffers)
- **I/O and persistence:** [8 Virtqueues](#8-direct-virtio-transport-on-q35) · [9 Devices](#9-virtio-device-support) · [10 Packets](#10-network-architecture-and-packet-processing) · [11 Transports](#11-transport-choices-and-cryptographic-network-integration) · [12 Objects](#12-objects-and-collections) · [13 Recovery](#13-cow-layout-transactions-and-crash-recovery) · [14 Compression](#14-transparent-compression-and-parallel-cleaning) · [15 Storage I/O](#15-disk-io-caching-and-persistent-memory-integration)
- **Desktop and services:** [16 Graphics](#16-graphics-gpu-execution-and-presentation) · [17 Desktop and shell](#17-shell-input-text-and-interactive-work) · [18 Media](#18-audio-video-and-media-pipelines) · [19 Cryptography](#19-cryptography-entropy-and-random-generation) · [20 Time](#20-clocks-timers-and-time-accounting) · [21 Libraries](#21-native-libraries-numerical-work-and-data-processing) · [22 Management](#22-less-frequent-devices-management-and-lifecycle)
- **Compilation and deployment:** [23 MLIR](#23-mlir-as-the-implementation-language-and-optimizer) · [24 LLVM](#24-llvm-and-the-boot-image) · [25 Shared representations](#25-cross-subsystem-optimization-and-shared-representations) · [26 Data structures](#26-algorithms-and-data-structures) · [27 Host setup](#27-host-configuration-and-performance) · [28 Workload examples](#28-worked-simultaneous-execution-scenarios) · [29 Coordination](#29-concrete-low-level-coordination-algorithms) · [30 Source tree](#30-source-tree-and-build) · [31 Limits](#31-resource-limits-and-memory-costs)
- **Advanced topics:** [32 Execution](#32-execution-causal-scheduling-and-lazy-parallel-work) · [33 Resources](#33-joint-resource-allocation-and-asynchronous-memory-planning) · [34 Collections](#34-parallel-cow-storage-and-compiled-collections) · [35 Specialization](#35-multi-level-algorithm-selection-and-compile-time-execution) · [36 Machine code](#36-controlled-machine-code-and-whole-image-calling-conventions) · [37 Combined workloads](#37-graphics-media-numerics-and-cryptography-as-one-compiled-workload) · [38 Algorithm choices](#38-choosing-algorithms-for-each-workload) · [39 Stalled CPUs](#39-sharing-and-scheduling-when-processors-stop-making-progress)
- **Cross-cutting decisions:** [40 Effects](#40-optimize-effects-representations-and-machine-code-together) · [41 Encoded execution](#41-executing-over-stored-representations) · [42 Pipelines](#42-compile-regular-pipelines-and-schedule-irregular-work) · [43 Path selection](#43-choosing-an-execution-path) · [44 Sources](#44-sources-and-further-reading)

## 1 System model and trust boundary

### 1.1 Trust and isolation

The guest is one trusted program. Kernel services, applications and drivers share an address space and execute at CPL 0. There is no process boundary, syscall ABI or mandatory message exchange between them. A shell command can call a store operation, and a renderer can read a decoder's buffer directly. Neither a source directory nor a device driver implies a dedicated CPU, thread or allocator.

This is not a Linux or POSIX compatibility environment. The platform interface is x86-64 PVH on Q35/KVM with modern virtio PCI. Device protocols and external data formats still apply at their respective boundaries. The compiler enforces its source contract, including the target and the ban on authored inline and module assembly; it does not isolate one guest component from another.

Implementation: `compiler/lib/Conversion/Contract.cpp`, `build/build.sh`, `guest/core/kernel.mlir`, `guest/io/pci.mlir`, `guest/io/virtio.mlir`.

### 1.2 Shared state and concurrency

Trust does not serialize simultaneous writes, end a device's access to a buffer or make a disk update durable. The following mechanisms address those specific problems.

| Requirement | Mechanism | Implementation |
|---|---|---|
| Coordinate CPUs | Local ownership, atomics, short locks and immutable publication | `guest/core/atomic.mlir`, `guest/core/sync.mlir` |
| Order device access | Publish descriptors before availability; observe completion before reuse | `guest/io/vring.mlir` |
| Keep shared objects alive | Scoped ownership, completion counts and deferred reclamation | `guest/sched/group.mlir`, `guest/sync/rcu.mlir` |
| Bound pending work | Request depth, credits and bounded queues | `guest/io/blkqueue.mlir`, `guest/net/txsched.mlir` |
| Recover persistent changes | Copy-on-write (CoW) roots, allocation state and commit records | `guest/store/txn.mlir`, `guest/store/store_log.mlir` |
| Read a clock updated by KVM | Retry across version changes | `guest/core/clock.mlir` |
| Decode stored data | Extent location, size and codec | `guest/store/extent.mlir` |
| Authenticate encrypted data | Generate and check the algorithm's tag | `guest/crypto/aead.mlir` |

### 1.3 Selected defaults

- **Execution.** Each vCPU schedules its own tasks. Interactive, I/O and batch work share a fair queue. Budgeted deadline tasks run first. Movable tasks and continuation frames can reach idle CPUs through work stealing (§§4–5).
- **Memory.** One buddy allocator per NUMA node supplies pages. Per-CPU caches serve frequent small allocations. RAM objects use pointers; I/O requests use arrays of address–length pairs (§7).
- **Storage.** Object IDs are stable across renames. Collections, secondary indexes and a hierarchical folder view associate keys and names with objects. The store uses CoW B+trees, independently encoded chunks, commit streams per shard, two-phase commit across shards and background cleaning. Logical chunks are 64 KiB for byte objects and typed columns, 128 KiB for images and 256 KiB for audio and video. The class fixes the size at creation.
- **Networking and presentation.** Native APIs include authenticated messages, QUIC streams and blocking TCP calls. Receive work has queue affinity. The compositor presents one retained scene using CPU tiles or a supported guest GPU backend (§2.3). These paths and the audio player share the scheduler.

Implementation: `guest/sched/task.mlir`, `guest/sched/eevdf.mlir`, `guest/mm/phys.mlir`, `guest/mm/slab.mlir`, `guest/layout/object.mlir`, `guest/store/object.mlir`, `guest/store/view.mlir`, `guest/store/collection.mlir`, `guest/store/txn.mlir`, `guest/net/stack.mlir`, `guest/net/msg.mlir`, `guest/net/socket.mlir`, `guest/net/quic/`, `guest/render/compositor.mlir`.

### 1.4 What unlimited engineering changes

The compiler and runtime split decisions according to when their inputs become available. The host lowers architectural operations to specific instructions and can specialize a call when its target is known. The audio graph has a generated firing order and scratch layout. Neither needs a guest interpreter. In contrast, a worker can see whether its deque is empty, and a driver learns a device's ring layout at negotiation. Those decisions stay in the guest.

The same distinction applies to memory. A task can release temporary storage back to an arena mark when a call ends. Scratch shared by asynchronous work needs a different lifetime: a plan assigns disjoint live intervals to overlapping storage and limits the number of concurrent instances. Acquisition waits when all instances are in use; the last user can return an instance from another task (§33).

Implementation: `compiler/lib/Conversion/Pipeline.cpp`, `compiler/lib/Conversion/LowerNative.cpp`, `compiler/lib/Conversion/LowerLibrary.cpp`, `compiler/tools/r0-gen/r0-gen.cpp`, `guest/media/mediasched.mlir`, `guest/sched/pfor.mlir`, `guest/mm/arena.mlir`, `guest/mm/aarena.mlir`.

## 2 Design influences

### 2.1 Scheduling and native execution literature

The relevant comparisons are about where work runs, when to move it and when to stop polling. The guest does not depend on a dedicated dispatch CPU.

| Research | Application here |
|---|---|
| Shenango [D08] | Adjust active workers and polling to demand instead of reserving peak capacity. |
| Caladan [D09] | Include SMT and shared-cache topology in placement, not just task counts. |
| Shinjuku [D10] and the user-interrupt study [D15] | Preempt long computations locally; use ordinary kernel interrupts rather than requiring user interrupts. |
| Demikernel [D12] | Compose asynchronous device work through common completion and waiting primitives. |
| Junction [D11] | Share memory and resources directly, without its compatibility requirements. |
| SBB [D13] | Distinguish short-lived task imbalance from moving longer-lived flow state. |
| Rakaia [D14] | Process incoming data near the receive path and avoid an extra dispatch stage when possible. |

Implementation: `guest/sched/idle.mlir`, `guest/sched/distribute.mlir`, `guest/sched/topology.mlir`, `guest/sched/wait.mlir`, `guest/net/stack.mlir`, `guest/net/steer.mlir`, `guest/io/virtio.mlir`.

### 2.2 Why no single published scheduler is copied wholesale

A userspace runtime on a physical NIC and a guest kernel on virtio pay different costs. Direct calls remove guest user/kernel crossings, but a doorbell, virtual interrupt or host scheduling delay can still dominate a short operation. The guest therefore combines cooperative continuation scheduling with a conditional 1 ms scheduling tick for stackful tasks. Device polling has a separate budget (§8.3). Neither interval is a latency guarantee.

Implementation: `guest/core/idt.mlir`, `guest/sched/idle.mlir`, `guest/sched/continuation.mlir`, `guest/io/virtio.mlir`.

### 2.3 Storage and graphics literature

ScaleLFS motivates splitting cleaning work. The cleaner selects victim segments, then workers relocate their contents by shard, with concurrency limited by the store's compression budget. WSBuffer and MedFS illustrate the cost of rewriting a whole block for a small overwrite; this store can append bounded deltas to a chunk. RubikFS motivates treating cold data differently from frequently updated data. WiscKey and BetrFS illustrate alternatives for separating large values from indexes and batching small updates. Here the durable indexes are CoW B+trees pointing to separate extents. [D19] [D20] [D21] [D22] [D23] [D24]

Vello illustrates how one scene representation can support multiple renderers. [D31] Here the compositor normally presents on virtio-gpu scanout 0. A usable 3D device allows virgl; `render=venus` requests the Vulkan path first. The CPU renderer draws in tiles when no GPU renderer is available and can redraw a failed GPU frame into a valid backing. On a cross-domain device whose 2D commands reach no display, the compositor can present CPU-rendered pixels to a host Wayland window instead. Without a GPU device there is no compositor.

Implementation: `guest/store/cleaner.mlir`, `guest/store/object.mlir`, `guest/store/bptree.mlir`, `guest/store/extent.mlir`, `guest/render/scene.mlir`, `guest/render/frame.mlir`, `guest/render/compositor.mlir`, `guest/render/gpurender.mlir`, `guest/render/vkrender.mlir`, `guest/render/wayland.mlir`.

### 2.4 Additional evidence and its applicability

**Accounting and feedback.** Studies of host-network latency and interaction dependencies motivate separating interrupt time from task service and following the work a waiter depends on. [E01] [E02] HARE and uCache motivate considering other resource demands when sizing a cache. [E05] [E06] The guest has two distinct feedback loops. The system controller adjusts background activity and read-ahead (§5.5); the store controller estimates the benefit of more cache from hits on recently evicted keys and the measured cost of a miss, with memory pressure gating growth (§15.6).

**Tree updates.** ConTree examines dependencies and copying costs in concurrent persistent trees. [E08] Here the in-memory name mirror is updated in place under the directory's shard lock. Small directories use a sorted vector, promoted to an adaptive radix tree beyond 16 entries. In the durable B+tree, updates shadow a previously written node once and reuse the dirty copy until flush. `test_bptree_shadow_batch` varies the flush interval to expose this distinction. Writers prepare chunks outside the shard lock, validate before installation, and can share a commit I/O round (§41.7).

**Compilation.** Work on static memory planning, persistent e-graphs, transformation search and compile-time interpretation provides context, not a list of build dependencies. [E13] [E14] [E15] [E16] The guest pipeline includes its own specialization, continuation splitting, effect-aware equality saturation within basic blocks, dialect lowering and kernel ABI passes. See [Dialects and lowering](DIALECTS.md).

Implementation: `guest/sched/account.mlir`, `guest/sched/urgency.mlir`, `guest/core/resctl.mlir`, `guest/store/ctl.mlir`, `guest/store/names.mlir`, `guest/store/store_log.mlir`, `guest/test/store/bptree_test.mlir`, `compiler/lib/Conversion/Pipeline.cpp`, `compiler/lib/Transforms/EqSat.cpp`.

### 2.5 Findings that change the implementation details

A short read section in guest instructions can last a long time if the host deschedules the reader. That limits the use of quiescent-state reclamation (§6.3). Similarly, a vCPU recorded as searching may not be running; worker activation takes KVM's preemption indication into account (§5.3).

Some work disappears when the consumer knows the representation. For example, summing a run-length-encoded column needs one `value × count` term per run, not one addition per expanded row. The audio graph executes a generated schedule per period rather than dispatching each actor as a task. Chapters 39–42 cover these mechanisms in detail.

Implementation: `guest/sync/rcu.mlir`, `guest/sched/idle.mlir`, `guest/lib/compress/runagg.mlir`, `guest/media/audio.sdf`, `guest/media/mediasched.mlir`.

## 3 PVH boot on Q35 and KVM

### 3.1 One concrete platform

The target is QEMU on x86-64 with Q35, KVM and modern virtio PCI. The device references use QEMU 11.1.3; the scripts use the installed QEMU. `qemu_base` in `tools/lib.sh` supplies these defaults for the requested image, before case-specific backends and devices:

```sh
qemu-system-x86_64 -machine q35,accel=kvm -cpu host -m 1G -smp 4 \
  -kernel build/out/os.elf -display none -serial stdio \
  -device isa-debug-exit,iobase=0xf4,iosize=0x04 -no-reboot
```

`MACHINE`, `CPU`, `MEM` and `CPUS` override the corresponding arguments; `REBOOT_OK=1` omits `-no-reboot`. These are launcher settings, not a platform discovery mechanism. Guest locality decisions are useful only to the extent that the exposed topology matches host placement. The guest limits are 64 logical CPUs and eight NUMA nodes.

`build/build.sh` builds `build/out/os.elf` for production or `build/out/test/os.elf` for guest tests. Each bootable ELF contains baseline x86-64 and x86-64-v3 copies. The startup code selects one copy, not one image per CPU. Baseline code generation does not waive the kernel's XSAVE and PAT requirements.

Implementation: `tools/lib.sh`, `build/build.sh`, `build/fatelf.py`, `guest/layout/limits.mlir`, `guest/core/xstate.mlir`, `guest/core/cpu.mlir`. `tools/cases/cpu-variants.sh` selects the two startup paths by changing the exposed CPU features.

### 3.2 The actual PVH entry path

QEMU's PVH loader uses the Xen ELF note `XEN_ELFNOTE_PHYS32_ENTRY` (type 18). It enters `pvh_entry` in 32-bit protected mode with paging off and the physical address of `hvm_start_info` in EBX. The bootstrap disables interrupts, preserves the handoff address across CPUID and reports the chosen CPU variant on COM1. It builds a 4 GiB identity map with 2 MiB pages, loads a GDT, enables PAE, long mode and paging, and calls the 64-bit entry on a 64 KiB boot stack. The v3 path enables AVX state before executing compiled code. [D05] [S12] [S16] [S18]

Bring-up has two phases:

1. **`system_init`, on the bootstrap processor (BSP).** Install per-CPU and serial state, initialize extended state and CPU features, read the PVH memory map, RSDP and command line, set the page attribute table (PAT) and replace the temporary map. Parse ACPI, initialize allocators, GDT/TSS, IDT, clock, local and I/O APICs and serial receive. Enumerate PCI, start the other CPUs, build the topology and start the BSP timer. Enable interrupts, then initialize RCU.
2. **`system_start`, in a schedulable task.** Finish deferred page initialization, start queued console output, probe devices and initialize the entropy pool. The store, resource controller, NMI watchdog and network start in a work group. Loading the stored IPv6 stable-address secret follows the group. The production task then starts network services, display and desktop services as configured, the boot chime and metrics sampling, and enters the shell. The test image shares the bring-up functions but has its own runner.

The guest reads static ACPI tables, not general AML. MADT supplies enabled CPUs, APICs and ISA overrides; MCFG supplies PCI ECAM; SRAT and SLIT supply affinities and distances; DMAR and HPET describe optional hardware. A targeted SSDT scan locates the VM generation ID when provided. The Q35 shutdown path writes S5 (type 0 with sleep enabled) to the FADT PM1a control port. The default ACPI reboot sequence tries the FADT reset register and value, ICH9 port `0xCF9`, the 8042 reset command, then a triple fault. A platform offering SCMI system power can act before the Q35 fallback (§22).

Implementation: `guest/boot/boot.mlir`, `compiler/lib/Conversion/LowerNative.cpp`, `guest/core/kernel.mlir`, `guest/core/cpu.mlir`, `guest/core/cmdline.mlir`, `guest/acpi/acpi.mlir`, `guest/virtio/scmi_ext.mlir`, `guest/test/runner.mlir`.

### 3.3 Bring up all processors early

The BSP copies the application processor (AP) trampoline to `0x7000`, publishes CR3 and a table of stack tops indexed by xAPIC ID, and allocates a guarded 64 KiB stack for each AP it starts. It sends INIT to the group, waits once (no INIT delay under a hypervisor, otherwise 10 ms), sends startup IPI vector 7, waits 200 µs and retries APs that have not arrived.

Each AP enters long mode, finds its stack and atomically claims its slot. After all arrivals or one second the BSP retires unclaimed slots; a late AP that loses the claim halts. The BSP assigns dense logical IDs in MADT order, beginning with BSP 0, publishes NUMA placement and releases the arrived APs together. They finish CPU-local initialization, report online and enter the idle loop. The BSP waits for their reports; it does not impose a recurring scheduling barrier.

All CPUs share page tables. Task switches do not switch address spaces. Each CPU programs the same PAT entries in order: WB, WC, UC−, UC, WB, WP, UC−, WT. A CPU without PAT cannot boot. `paging_map` selects write-back for RAM, uncached for device registers and write-combining for the virtio-gpu host-visible window. Write-through requires the PAT bit and uses 4 KiB leaves. Changing an existing translation can require a TLB shootdown (§7.1).

Implementation: `guest/boot/ap.mlir`, `compiler/lib/Conversion/LowerNative.cpp`, `guest/core/cpu.mlir`, `guest/core/percpu.mlir`, `guest/layout/x86.mlir`, `guest/mm/paging.mlir`, `guest/sched/topology.mlir`.

### 3.4 Interrupts and architectural state

Each CPU has its own device-vector range `0x40`–`0xEF`. The local timer uses `0xF0`, rescheduling `0xF1`, remote timer rearming `0xF2`, TLB shootdown `0xF3` and the spurious vector `0xFF`. The local APIC uses TSC-deadline mode when exposed, otherwise a one-shot counter calibrated by the BSP. KVM PV-EOI can replace the xAPIC EOI write when the per-CPU bit is set. The monotonic clock uses KVM pvclock when available, otherwise the calibrated TSC (§20). [D07] [D28]

Interrupt gates mask ordinary interrupts. Generated stubs save the general registers and enabled extended state in a 64-byte-aligned stack area using XSAVEC when available, otherwise XSAVE, and restore with XRSTOR. XCR0 includes x87 and SSE plus supported AVX and AVX-512 components. A task switch itself saves the stack pointer and callee-saved general registers: on voluntary switches the normal calling convention applies; on preemption the interrupt frame already protects the interrupted state.

NMI, double fault and machine check have separate guarded 16 KiB interrupt stacks per CPU. A guard fault can report stack overflow. A write fault during a meshing-pool remap can wait and retry; other unhandled exceptions panic. The panic path broadcasts an NMI, waits up to one second for other CPUs to park, then flushes pending console output and writes the register report, symbolized call trace and recent trace records without depending on normal console locks. A vCPU the host does not schedule may miss the rendezvous.

When a periodic HPET timer and an I/O APIC route are available, the watchdog directs a one-second NMI to CPU 0. A task updates the heartbeat once a second. A stall longer than 20 seconds, after subtracting the largest reported vCPU steal-time increase since that heartbeat, triggers a panic. This detects loss of scheduling progress even with maskable interrupts disabled. Failure to start the watchdog is reported. `tools/cases/nmiwd.sh` expects the panic report; ordinary verification boots treat it as a failure.

Implementation: `guest/core/lapic.mlir`, `guest/core/clock.mlir`, `guest/core/idt.mlir`, `guest/core/xstate.mlir`, `guest/core/nmiwd.mlir`, `guest/io/serial.mlir`, `guest/io/msix.mlir`, `guest/layout/timer.mlir`, `guest/layout/mm.mlir`, `compiler/lib/Conversion/LowerNative.cpp`.

## 4 A native concurrent execution model

### 4.1 Three forms of work, one runtime

| Form | State | Typical use |
|---|---|---|
| Direct call | Registers and caller's stack | A same-CPU operation that can return immediately |
| Continuation | LLVM coroutine frame across suspension points | Short request pipelines, timers and asynchronous I/O |
| Stackful task | Task record, saved context and guarded stack | Blocking calls, interactive commands and long computations |

`work.start` creates a continuation frame before queuing the body. `work.run` starts the body on the calling task. The compiler splits that continuation into two forms:

1. An ordinary function checks whether a wait is already satisfied. If so, it consumes the result and continues without allocating a coroutine frame. At a point requiring handoff, it spills the relevant dominating values into a stack record.
2. The handoff creates the resume frame, copies the record and enters at that point on the current task. Later resumptions run on an executor. If allocation fails, the caller performs the operation in stackful form and continues itself.

This is different from eliminating a coroutine allocation whose entire lifetime is visible to the caller: once suspended, the frame can escape to a waker. The split pass rejects stack allocations in the body it must move. HTTP and HTTPS connection handling uses `work.run` so the listener can process immediately available work before handing off. `test_work_run_lazy` compares ready waits, queued starts and suspending waits using the per-CPU frame-allocation counters (`sched_cpu_stat` key 7).

Implementation: `compiler/include/ring0/Work/WorkOps.td`, `compiler/lib/Conversion/SplitContinuations.cpp`, `compiler/lib/Conversion/LowerWork.cpp`, `guest/sched/continuation.mlir`, `guest/net/httpd.mlir`, `guest/test/sched/lazyrun_test.mlir`.

### 4.2 What runs on a vCPU

`GS_BASE` points to a 512-byte per-CPU block. It holds CPU and APIC IDs, node, rescheduling and nesting state, KVM records, counters and console state. The current task, fair queue, deadline list and idle task belong to the CPU's run queue. A Chase–Lev deque distributes movable work in front of that queue; it does not replace the scheduler's policy.

Executors are ordinary stackful tasks created on demand per CPU and class (interactive, I/O, batch). Each resumes a FIFO of frames and sleeps when empty. Ready I/O and batch frames can be stolen from the publishing CPU's deque before admission to an executor. Interactive frames stay with their executor. The timer interrupt drives exact and coarse timers. Device handlers can reap completions and wake tasks; sustained virtio polling runs in a task, not a loop in the handler (§8.3).

A virtio-net receive task **prefers** CPU `k mod cpu_count` for pair `k`; it is not pinned there. It polls up to 64 frames at a time, dispatches locally or to the flow owner and services handoffs. A receive task can sleep across NIC removal and serve the same pair index after reattachment.

Implementation: `guest/layout/percpu.mlir`, `guest/core/percpu.mlir`, `guest/sched/task.mlir`, `guest/sched/deque.mlir`, `guest/sched/continuation.mlir`, `guest/sched/idle.mlir`, `guest/net/stack.mlir`.

### 4.3 A compact task representation

The 832-byte `@task` record includes saved context, scheduling and budget fields, stack, entry and result, join and wait state, affinity, job and group references, hazard-retirement state, scratch arena pointer and console line. Its states are runnable, running, blocked, dead and joining by handoff. `on_cpu` prevents another CPU from running a woken task until the outgoing context is saved. A join releases a joinable task; detachment transfers that responsibility to the exit/detach protocol.

A continuation has a 48-byte `@frame_hdr` before the coroutine frame: executor link, control word, waiter and job. A single atomic word encodes executor, class and state. Readying an idle frame queues it; readying a running frame marks it notified. Only after the resume returns can the executor requeue a notified frame. Repeated notifications do not create duplicate runnable copies.

Timers have their own records. A per-CPU four-way min-heap indexes exact deadlines in monotonic nanoseconds. A four-level wheel of 64 slots per level handles millisecond-granularity waits. Expiry marks a callback running under its owner's lock, calls it unlocked, then clears the running state unless it rearmed itself. Cancellation waits out a callback running on another CPU before the caller reuses its storage.

Implementation: `guest/layout/task.mlir`, `guest/sched/task.mlir`, `guest/sched/continuation.mlir`, `guest/sched/timer.mlir`, `guest/sched/wheel.mlir`, `guest/sched/timerfire.mlir`.

### 4.4 Waiting without lost wakeups

A wait object is a one-shot signal with a value and a FIFO of waiter records. Registration tests the signal and links the waiter under one lock; a stackful waiter also marks itself blocked there. The producer stores the result, sets the signal and detaches the list under that same lock. It unlinks each record before waking its owner because the owner may immediately reuse it. An already signalled object makes `wait_register` return true without suspending. The task and frame protocols in §4.3 handle a wake-up during switch-out or suspension.

For a reusable condition, **rearm, recheck, then block**. Rearming requires no outstanding waiters. Resetting the signal only after checking the condition could erase a concurrent wake-up. The idle-CPU protocol likewise publishes idle state, fences and rechecks for work while the publisher posts work before checking for sleepers (§5.3).

A consumer can stop waiting without ending a device's access. A successful `vq_cancel` diverts the eventual completion to a release callback; the chain remains posted until completion or recovery. Ordinary synchronous timeouts instead invoke recovery (§8.4).

Implementation: `guest/sched/wait.mlir`, `guest/sched/continuation.mlir`, `guest/sched/idle.mlir`, `guest/io/virtio.mlir`.

### 4.5 Structured parallel computation

`work.spawn` is help-first: the parent continues after publishing the child. A movable I/O or batch child normally starts on the parent's deque. Its 64 KiB stack is allocated at spawn. Each CPU caches up to 16 free stacks, exchanging batches of eight with a pool of up to 64 mapped stacks per node. A joiner eligible for handoff can reclaim its child from the newest end of the deque and switch directly to it, avoiding queue insertion, waiter registration and an IPI. The child keeps its own stack. On exit it requeues the joiner. If the child was stolen, the joiner blocks and its CPU can steal, first looking where that child ran.

`work.group_new`, `work.group_spawn` and `work.group_wait` scope detached children. The parent counts its own spawns privately. A shared count starts at `2^40`; other spawners increment it and every completed child decrements it. The parent's wait adds its private count minus the bias once. Zero at that point means no wait; otherwise the last child signals the parent task or continuation. Group work that cannot be spawned runs inline.

`work.parallel_for` retains loop structure until lowering outlines a chunk body with a captured environment. The call waits for its children, so the environment can live in the caller's frame. By default the runtime samples a first chunk, targets roughly 100 µs per grain and bounds the grain count relative to CPU count. A worker with no queued work can split off the upper half of its remaining range. A `blocking` loop instead starts up to 16 workers including the caller to claim grains from a shared counter. `work.parallel_reduce` combines per-range integer results after the join rather than updating a shared accumulator. See §§32.4–32.6. Tapir and OpenCilk are references for retaining parallel structure, not linked guest runtimes. [E03] [E26]

Implementation: `compiler/lib/Conversion/LowerWork.cpp`, `guest/sched/task.mlir`, `guest/sched/distribute.mlir`, `guest/sched/deque.mlir`, `guest/sched/group.mlir`, `guest/sched/pfor.mlir`, `guest/layout/task.mlir`.

## 5 Scheduling for interaction, I/O and computation together

### 5.1 Policy structure

Each CPU runs budgeted deadline work first, then fair work. `sched_spawn_deadline` supplies a runtime and period. Earliest absolute deadline first (EDF) orders these tasks. A hard constant-bandwidth server throttles a task that spends its budget until its deadline, then advances by enough periods to repay overruns. On wake, a passed deadline or `budget × period > (deadline − now) × runtime` starts a fresh budget with deadline `now + period`. This is a scheduling policy, not a guarantee of host CPU availability. [A23]

| Fair class | Base weight | Slice |
|---|---:|---:|
| Interactive | 2048 | 1 ms |
| I/O | 1536 | 2 ms |
| Batch | 1024 | 4 ms |

Earliest eligible virtual deadline first (EEVDF) advances virtual runtime `v` by `service × 1024 / weight`. Among tasks with `v` at most the weighted average `V`, the earliest virtual deadline wins. A fresh deadline is `v + slice × 1024 / weight`. Up to eight queued tasks fit in an unordered array. Overflow converts it to a treap ordered by virtual deadline and address, augmented with subtree minimum virtual runtime for expected logarithmic selection. At four tasks the treap converts back. [A24]

The code represents lag as **debt** `v − V`, positive for excess service. It bounds the magnitude by the virtual equivalent of `max(2 × slice, 1 ms)`. A move onto a nonempty queue of weight `W` places a task of weight `w` at `V + debt × (W + w) / W`: adding the task changes the average, and this correction preserves the debt. A sleeper keeps debt but not credit. The same rules apply when a task leaves a Chase–Lev deque for the local queue.

Ticks and switches charge service from a nondecreasing per-CPU clock: monotonic time less external interrupt time and reported host steal time, without double-counting steal during interrupts. A job can collect CPU service across descendants and deferred continuation resumes, tracking planned and completed units separately from scheduling fairness. Bounded urgency donation follows mutex and join dependencies for up to eight steps. It can change a fair task's effective weight and slice, not turn it into an EDF task.

Implementation: `guest/sched/eevdf.mlir`, `guest/sched/task.mlir`, `guest/sched/account.mlir`, `guest/sched/job.mlir`, `guest/sched/urgency.mlir`. `guest/test/sched/sched_test.mlir` includes lag placement, server replenishment and wake-up preemption cases.

### 5.2 Preemption cost and initial tuning

If a switch and its immediate cache effects cost `C` and the useful slice is `q`, the first-order overhead estimate is `C/q`. A 1 ms scheduler tick is not a switch every millisecond. It runs when there is queued work, a deadline budget to enforce, bandwidth measurement, stack sampling, boot or pending housekeeping, including two ticks on entering idle. Otherwise the local APIC timer tracks the next exact timer or wheel event, or disarms. The timer can fire early to allow for host wake-up latency. A remote insertion of an earlier event can kick the target to rearm.

Enqueueing work and stopping the tick use paired publish/recheck steps so neither side misses the other. A wake-up can request immediate preemption for an earlier absolute deadline or an eligible earlier virtual deadline even on a ticking CPU. Interrupt exit switches a non-idle task only if it was interruptible and its preemption count is zero. Dropping the count to zero in `preempt_enable` also checks pending rescheduling outside interrupt context. The idle loop schedules after leaving idle state.

`sched_yield` admits the local deque, including lazy children, and sets the yielding task's virtual deadline two slices beyond its virtual runtime. A continuation can use `work.yield`. Because preempting an executor does not rotate its frames, `ring0-insert-yield-checks` also instruments natural loops in continuations that lack a scheduling point. Loops containing calls check each iteration; other loops use a cost-based interval. A check yields when other work waits. Stackful task loops are not instrumented by this pass.

Implementation: `guest/sched/idle.mlir`, `guest/sched/timer.mlir`, `guest/core/atomic.mlir`, `guest/sched/eevdf.mlir`, `compiler/lib/Transforms/YieldChecks.cpp`, `guest/test/sched/tickless_test.mlir`, `guest/test/sched/yield_test.mlir`.

### 5.3 Distributed balancing

The scheduler balances work on two timescales. [D13]

1. **Idle search.** The owner admits newest deque entries first. A newly spawned child can remain available for handoff until stolen, needed to avoid idle, explicitly yielded to, or old enough for admission (4 ms). A thief tries its join dependency first, then samples two of its four nearest CPUs and favors the fuller deque. Per-node masks guide the remaining probes in topology order. An owner lists its deque on publication and clears the listing when it observes the deque empty; a stale listing costs a probe. A thief takes roughly half the deque, oldest first, one to eight items. Failing that, it can take up to half a run-queue imbalance, at most four tasks.
2. **Tick balancing.** Each pick contributes its queue delay to an exponentially weighted moving average (EWMA) with weight 1/8. The migration threshold starts at 50 µs for an SMT sibling and doubles per topology level to 800 µs across nodes. A pull normally requires a queue longer by at least two tasks (three across nodes) and delay above the threshold, or any longer queue with a delay advantage for the receiver exceeding twice the threshold. A CPU with an empty queue can also help a host-descheduled CPU. A busy CPU can push to a tick-stopped neighbor or wake an idle thief.

A CPU is running, searching or idle. Before halting, it publishes its idle bit, leaves search, fences and rechecks for work. A publisher lists work and fences before inspecting idle and search state. Ordinary expansion avoids waking another searcher where an online, host-running searcher is already active. The last effective searcher taking work passes on the wake-up if work remains. A deadline task that would queue behind an earlier or equal deadline can instead claim an idle CPU immediately. See §39.5.

Implementation: `guest/sched/distribute.mlir`, `guest/sched/topology.mlir`, `guest/sched/idle.mlir`, `guest/test/sched/placement_test.mlir`.

### 5.4 SMT, NUMA and shared capacity

CPUID topology and cache leaves plus ACPI SRAT and SLIT determine placement. Victims are ordered by node distance, locality level (SMT sibling, shared last-level cache, package, node, other node), then a rotated CPU order to spread probes. An interactive wake-up can leave a delayed CPU for an idle CPU sharing its last-level cache, preferring a whole idle core. KVM's `preempted` indication lets wake-up selection favor vCPUs the host is running. Absolute deadlines still use monotonic time; selected device and stall waits separately account for steal. [D09] [D28]

`sched_spawn_on` pins a task to an online CPU and excludes it from steals. `sched_spawn_near` (`work.spawn … near`) returns a task to its preferred CPU on wake-up but permits other CPUs to take it while queued. Offlining drains work, unpins affected tasks, transfers timers, releases allocator caches and moves queue-bearing virtio MSI-X entries. A soft preference survives a temporarily offline target. The last online CPU cannot be offlined.

Bulk paths report streamed bytes through `sched_membw_note`, not hardware performance counters. The scheduler samples a task's rate per millisecond of CPU service, smooths it and sums running rates per node. A freely movable fair task streaming at least 1 GB/s can move to an idle CPU on a node whose load is lower by at least twice its rate. Otherwise, if its SMT sibling is also heavy, it can move to a whole idle core on the same node. A task waits at least 50 ms between bandwidth pushes; one source node can attempt one cross-node push per millisecond. A claimed move is completed after switch-out saves the task's registers.

Implementation: `guest/sched/topology.mlir`, `guest/sched/task.mlir`, `guest/sched/hotplug.mlir`, `guest/sched/membw.mlir`, `guest/core/clock.mlir`, `guest/test/sched/hotplug_test.mlir`.

### 5.5 Deadlines and overload

The deadline audio player maintains a queue of 20 ms periods, normally four for interactive playback and sixteen for the boot chime. A late wake-up can refill multiple consumed periods. The compositor is an **interactive task**, not a deadline server. It merges damage and presents at most once per interval of a 60 Hz grid. A request after idle can run immediately in an unused interval. With no damage the loop can sleep. Coalescing display damage does not discard ordered input or storage operations.

The resource controller samples online CPU queue delay and runnable load every 100 ms. Loaded means at least 1 ms mean delay or two runnable tasks per CPU; overloaded means at least 4 ms or three tasks per CPU. The level rises one step after three periods above it and falls one after ten below. Medium or critical memory pressure also raises the background level to at least one. Any memory pressure or CPU overload halves read-ahead.

At elevated background levels the audio meter refreshes every 100 or 200 ms rather than 50 ms. Automatic cleaning defers cold recompression and starts below 5% free segments rather than 10%. A writer short of space can still clean in the foreground; explicit cleaning can recompress regardless of load. Block queues bound in-flight depth and share dispatch by deficit round robin over classes. Network transmit uses weighted class scheduling with FQ-CoDel **within** classes.

Implementation: `guest/media/mediasched.mlir`, `guest/render/compositor.mlir`, `guest/render/meter.mlir`, `guest/core/resctl.mlir`, `guest/store/cleaner.mlir`, `guest/store/store_sb.mlir`, `guest/io/blkqueue.mlir`, `guest/io/blkfair.mlir`, `guest/net/txsched.mlir`.

## 6 Shared memory and synchronization with minimal machinery

### 6.1 Share data; localize writes

Immutable tables and read-only objects can be referenced from any CPU. Frequently modified state belongs near its writers: per-CPU scheduler records, queue-local descriptor state and per-shard store indexes. A handoff publishes a pointer or descriptor and changes who may modify it. It must also specify when the old owner can reuse the storage. Atomic reference counts are useful for independent owners, not for every same-task borrow.

Implementation: `guest/core/percpu.mlir`, `guest/sched/distribute.mlir`, `guest/io/vring.mlir`, `guest/store/names.mlir`.

### 6.2 Queue and lock selection

| Access pattern | Structure and tradeoff |
|---|---|
| One producer, one consumer | SPSC ring with cached indices and batched publication; byte pipes use a ring plus readable and writable wait objects. |
| Many producers, one consumer | Bounded sequence-numbered MPSC ring. A driver completion queue instead relies on the posted-buffer bound and nonzero tokens. |
| Shared pool of `n` indices | Nikolaev's lock-free SCQ uses `2n` slots, ticket allocation and per-entry atomic updates. Packet-buffer magazines use it as backing. |
| Movable work | Chase–Lev deque: owner pushes and pops at one end, thieves take from the other. [A26] |
| Short updates | Test-and-test-and-set spinlock with `PAUSE`; run queues use FIFO ticket locks to avoid repeated reacquisition ahead of remote waiters. |
| Contended page lists and timing wheels | MCS queue lock: each waiter spins on its own node and hands ownership to its successor. [A15] |
| Potentially blocking mutation | Scheduler-aware mutex, or a sleeping combiner for batchable operations (§6.5). |

Spin, ticket and MCS locks disable local task preemption. Sharing a lock with an interrupt handler also requires masking interrupts around acquisition and release. A spinlock must not span a blocking wait.

The mutex fast path uses a compare-and-exchange (CAS). A contender able to sleep can spin for up to 20 µs while the owner is running, its vCPU is not reported preempted, no handoff is pending and the caller need not reschedule. Otherwise it parks in FIFO order and can donate urgency. Unlock normally wakes the first waiter to retry; if another task got there first, the waiter requests direct handoff on the next unlock. A caller that cannot block spins rather than parking.

Implementation: `guest/core/queue.mlir`, `guest/io/compq.mlir`, `guest/core/scq.mlir`, `guest/sync/pipe.mlir`, `guest/sched/deque.mlir`, `guest/core/atomic.mlir`, `guest/core/sync.mlir`, `guest/sync/mutex.mlir`.

### 6.3 Reclamation and shared lifetime

**Quiescent-state RCU.** Readers disable preemption and must not block. Context switches, idle passes and idle ticks report quiescence. A halted CPU is in an extended quiescent state except while serving an interrupt. A busy tick-stopped CPU can be kicked to report. Route snapshots and replaced deque arrays can be reclaimed after prior readers pass a quiescent point. [A17] [A18]

`call_rcu` pushes onto a CPU-local list and wakes its worker on the empty-to-nonempty transition. The worker detaches a batch and requests a grace period starting after detachment. One sequencer can satisfy requests from several CPUs; the local workers then run their own callbacks. A descheduled reader can delay every batch waiting for that grace period. Stall diagnostics distinguish a CPU holding up a grace period, a batch waiting for the sequencer and an unclaimed callback list. The one-second warning thresholds discount reported steal time; they do not bound memory retention.

**Hazard pointers.** A reader publishes a pointer in a task-owned slot and rereads the source until the two agree. A scan of a per-CPU retire list releases objects no hazard names. A stalled reader therefore protects its announced objects rather than an entire grace period. Task records use this scheme. [A19]

**Pool-local eras.** Traversal-heavy indexes can instead use Crystalline-L. A reservation is refreshed when its domain's era changes, rather than publishing every traversed pointer. A stalled reader delays reclamation in that pool for nodes it could still reach, not newer nodes or other pools. Chapter 39 compares these lifetimes.

Implementation: `guest/sync/rcu.mlir`, `guest/net/route.mlir`, `guest/sched/deque.mlir`, `guest/sync/hazard.mlir`, `guest/sched/task.mlir`, `guest/sync/crystal.mlir`, `guest/lib/container/lfhash.mlir`.

### 6.4 Necessary ordering

CPU synchronization uses LLVM atomics. Coherent x86 loads and stores often suffice for acquire and release, but publication followed by a check for a concurrent action can require store-to-load ordering. For example, a split ring publishes the available index before reading the device's notification threshold. On rearming, it writes `used_event` before checking the used index again. Both checks need a full barrier. The idle and combining protocols use sequentially consistent operations for the same reason. [S34] [S35]

`io.device_fence` expresses the device ordering requirement. `native.mmio_load` and `native.mmio_store` lower to individual side-effecting `MOV` instructions with a memory clobber, preventing instruction selection from folding a register access into a more complex memory operand. Page tables, not the operation name, select the cache type. Write-combining and persistence have their own fence requirements (§7.4).

A sequence counter protects a short snapshot: read an even version, read the fields, then retry if the version changed. KVM's pvclock and steal-time records use this pattern. A consistent pointer value does not keep the pointed-to object alive.

Implementation: `compiler/lib/Conversion/LowerNative.cpp`, `compiler/lib/Conversion/LowerLibrary.cpp`, `guest/io/vring.mlir`, `guest/core/sync.mlir`, `guest/core/clock.mlir`, `guest/sched/idle.mlir`.

### 6.5 Adaptive delegation for hot shared mutation

A flat-combining object tracks two EWMAs: how often arrivals find it held and how many records a pass serves. Hysteresis distinguishes three paths. With little contention the caller tries the lock and executes directly. Under contention with little batching it spins for up to 20 µs before publishing. When passes gather several records it publishes first, then tries to become the combiner. A caller already holding the object executes directly. The combiner is an ordinary task, not a dedicated service CPU. [E04]

A requester can put its 112-byte record on its stack. Records carry an operation, three arguments, result, status, wait object, job and cost. The winner detaches a Treiber stack, reverses it into submission order and applies each maximal run of operations declared to commute. Other operations run individually in order. It divides measured service among jobs in proportion to their costs and publishes each result before waking the requester. A pass must save the next link before waking a caller that can reuse its record immediately.

The holder combines for up to eight passes per acquisition. It can hand ownership directly to the oldest exclusive `fc_lock` requester. Otherwise it releases, rechecks for published records and can reacquire. Publishing before trying the lock and rechecking after release prevent a missed request. Sleepers can lend bounded urgency to the holder through a hazard-protected reference. Host descheduling delays that holder; it does not authorize a second writer.

Each shard's commit queue can serve compatible commits in one round. A queue-length EWMA reaching two starts an overload interval, with lower thresholds for clearing it. After 100 ms of sustained overload a sufficiently active collection partition can split early. The split moves the upper half to the shard holding the fewest of that collection's partitions and updates the directory in the same transaction.

Implementation: `guest/core/delegate.mlir`, `guest/store/store_log.mlir`, `guest/store/partition.mlir`, `guest/sched/job.mlir`, `guest/sched/urgency.mlir`.

## 7 Memory allocation, DMA and shared buffers

### 7.1 Physical and virtual memory

The guest does not swap. Each NUMA node has an MCS-locked binary buddy allocator for 4 KiB pages, orders 0–18 (through 1 GiB). Allocation splits the smallest suitable block of the requested mobility type; freeing coalesces compatible buddies. The buddy of page frame `p` at order `k` is `p XOR (1 << k)`. A per-CPU cache holds up to 64 single pages and moves them in batches of 32. Remote pages bypass that cache.

Boot RAM is managed in 256 MiB chunks. The BSP initializes the first chunk. `phys_init_deferred` processes the rest in a parallel loop at the start of `system_start`. Each chunk follows SRAT node boundaries, initializes page descriptors, then adds available RAM in maximal aligned blocks, excluding reserved memory. Pending descriptors appear uncovered. Buddies across a chunk boundary can merge once both sides are ready. If every node runs out of space while chunks remain pending, an allocator can initialize a chunk itself.

The four-level identity map uses 2 MiB write-back leaves where one RAM range covers a whole frame and 4 KiB leaves for partially covered frames. At initialization non-RAM below 4 GiB is uncached; above it only RAM is mapped. Later mappings can split large leaves. Changed mappings and device unmaps use generation-based TLB shootdown: each CPU reloads CR3 and acknowledges a generation. Concurrent requests can share a flush.

The kernel-stack and meshing regions are separate from the identity map. A stack slot maps one contiguous physical block at the top with an unmapped guard below. Unmapping retires the slot and memory until all online CPUs have flushed past the retirement generation. Tick and reschedule interrupts perform this housekeeping; a tick-stopped CPU can be kicked. Per-CPU slot magazines and the still-mapped stack caches in §4.5 serve different purposes.

Guest large pages do not imply large host mappings. For cases using the launcher's RAM backend, `HOST_MEM=hugetlb` requests 2 MiB hugetlb backing and requires enough free host pages. `HOST_MEM=prealloc` prefaults RAM; `HOST_NODE=N` binds it to host NUMA node `N`. A case supplying its own `memdev` controls its own backing.

Implementation: `guest/mm/phys.mlir`, `guest/mm/pagecache.mlir`, `guest/mm/paging.mlir`, `guest/mm/tlb.mlir`, `guest/mm/magazine.mlir`, `guest/test/mm/deferred_test.mlir`, `tools/lib.sh`.

### 7.2 Small-object allocation

`alloc` serves requests up to 2 KiB from 24 slab size classes starting at 16 bytes. Larger requests use naturally aligned page blocks. A slab is a buddy block; its page descriptors identify the cache for `free`. Tasks and TCP connections have typed caches with strides rounded to cache lines. Their slab order accounts for unused space. Each CPU has loaded and previous magazines of 30 objects per cache, with refills of 15. Depots and partial slabs are per cache and NUMA node. A free on another node goes directly to the home slab layer rather than the freeing CPU's magazines. [A02] [A03]

Fresh slots are issued in batches without first linking every object on the slab. A magazine exchange takes the depot lock once. Page descriptors carry the home node for remote frees. Recycled free-list links are encoded with a per-cache key and the byte-swapped link address. A decoded link must be null or point into the same slab's object area. Freeing the current free-list head again also triggers a diagnostic. These checks apply to the slab list, not every possible misuse of a pointer.

`alloc_var` uses a per-node two-level segregated fit (TLSF) pool for variable-size buffers up to 256 KiB. Two bitmap searches locate a suitable list; boundary tags support merging adjacent free blocks. There are 16 subdivisions per power-of-two class above the small linear classes. Search and merge bookkeeping are constant time; lock waits, area growth and draining deferred frees are not. Areas are 2 MiB buddy blocks. A remote free pushes onto the owning pool's deferred list for later processing. Returned blocks are 16-byte aligned, not necessarily page aligned. [A01] [A04] [A05]

`alloc` does not clear memory. `alloc_zeroed` uses `zero_bulk`: from 8 MiB, a caller allowed to block with a parallel width of at least two can clear 2 MiB stripes concurrently. The streaming-store decision uses the whole buffer size. Smaller requests and atomic contexts use a single `memset`. A failed allocation that can block can drain CPU caches and retry once. Task scratch arenas instead support mark and release for nested scopes.

Implementation: `guest/mm/slab.mlir`, `guest/mm/magazine.mlir`, `guest/mm/heap.mlir`, `guest/mm/tlsf.mlir`, `guest/mm/arena.mlir`, `guest/layout/mm.mlir`, `guest/layout/tlsf.mlir`, `guest/test/mm/zero_test.mlir`.

### 7.3 Buffer representation

An `@sg` element is a 16-byte pair of 64-bit address and length. A caller fills an array with `sg_set` or builds a `!io.sg<N>` span. Span lowering provides inline stack storage and a heap growth path. The queue API takes device-readable elements first, then device-writable ones. Ordinary requests carry buffer addresses; premapped requests carry device addresses. The descriptor array and its payloads have distinct lifetimes.

A packet's default frame offset is 256 bytes: 176 bytes of metadata and 80 bytes of transmit headroom. `data` records the current offset. The packet can also reference external payload storage. Reusing a buffer avoids a copy only when its representation and lifetime fit: copying a short parsed field can release a much larger receive allocation earlier.

Implementation: `guest/layout/sg.mlir`, `guest/lib/container/sgspan.mlir`, `compiler/lib/Conversion/LowerSpan.cpp`, `guest/layout/pkt.mlir`, `guest/net/netdrv.mlir`.

### 7.4 DMA on the selected platform

**Address selection.** A device without `VIRTIO_F_ACCESS_PLATFORM` uses guest physical addresses. The direct path translates kernel-stack addresses, which are outside the identity map, without creating an IOMMU mapping per request. A virtio-iommu bypass attachment can still be needed for MSI writes. With `ACCESS_PLATFORM`, `dma_attach` tries the VT-d unit covering the requester, then a managing virtio-iommu endpoint. Without a translator the device stays direct. An attachment error is distinct from a direct mapping.

**Domain lifetime.** A translated device joins its IOMMU group's domain. Multifunction devices can share a group when their functions lack the required PCIe access controls. The global group lock covers lookup, slot allocation and counts, not IOMMU work. The first device constructs a `BUILDING` domain outside the lock and publishes `LIVE` or `FAILED` with an error. Followers wait for that publication before attaching their requester IDs. The last detach releases the slot and tears down domain resources outside the group lock.

**Translated buffers.** The first applicable path wins:

1. **Cached block.** An eligible buffer starting at an allocated buddy block, or inside a designated DMA pool, can map the whole block read/write at its physical address. A shared lock-free index keyed by group slot and block frame coordinates construction and references. Other mappers wait for `READY`; only an unreferenced live entry can be evicted. The last reference puts the entry on a bounded per-CPU idle list. The remover claims `DEAD`, removes the translation and coordinates invalidation before reuse.
2. **Bounce slot.** Other buffers up to 2 KiB can use slots from mapped 64 KiB chunks, cached in per-CPU magazines. Copying in even for device-writable buffers preserves bytes the device leaves untouched when the result is copied back.
3. **Transient mapping.** Remaining buffers, including overflow from the bounce pool, use the domain's I/O virtual address (IOVA) arena. Direction controls read/write permissions. Scatter/gather maps batch transient elements by direction; a gather can combine up to eight unmaps. Transient unmaps invalidate synchronously because the DMA layer cannot retain the caller's memory.

**Invalidation.** VT-d queued invalidation reserves slots and posts descriptors under the queue lock, then polls a per-submission status word outside the lock. A rejected descriptor is handled by the submitter owning its slot. Without queued invalidation, context and IOTLB operations use registers and interrupt remapping stays off. Domain-wide flushes share generations: a completed flush must have started after the unmap it covers. In the default lazy VT-d mode, freed cached blocks wait on per-CPU flush queues until invalidation finishes. A full queue or a 10 ms timer triggers flushing. `iommu.strict=1` requests synchronous invalidation. Virtio-iommu completes invalidation with `UNMAP`.

**Lifetime and persistence.** A queue owns its ordinary DMA mappings from submission to reap or safe reset. Premapped buffers remain the caller's responsibility. Coherent DMA does not make persistent stores durable: virtio-pmem uses write-back mappings, CLWB when supported, SFENCE and a backend `FLUSH`. The GPU host-visible shared-memory region instead starts write-combining. Device removal must respect outstanding references before unmapping.

Implementation: `guest/io/dma.mlir`, `guest/mm/iova.mlir`, `guest/io/vring.mlir`, `guest/io/vtd_unit.mlir`, `guest/io/vtd_pt.mlir`, `guest/io/vtd_inv.mlir`, `guest/virtio/iommu.mlir`, `guest/virtio/pmem.mlir`, `guest/virtio/gpu.mlir`. Concurrent attach, mapping and invalidation cases are in `guest/test/io/dma_test.mlir` and `guest/test/io/vtd_test.mlir`.

### 7.5 Memory pressure and placement

The buddy allocator groups allocations by mobility in 2 MiB pageblocks. It prefers matching free lists, falling back to the largest available block of another type when necessary. An unmovable allocation taking a small piece from a movable pageblock claims that pageblock's other free pieces too. Grouping reduces the number of partially occupied large-page candidates. [C19] [C20]

Movable allocations prefer hot-added memory. After a virtio-mem plug acknowledgement, the driver maps the range and onlines blocks **into the page allocator**. Normal offlining isolates a block and migrates relocatable allocations; unmovable allocations can prevent unplug. A batch relocation protects its sources, shoots down stale translations, copies pages, switches references and shoots down again. Forced removal retires blocks that cannot be emptied rather than returning their pages to the free lists (§22.2).

Lifetime matters independently of mobility. Scratch arenas release at scope boundaries. Queue rings live with their queues, and the packet pool grows in 2 MiB blocks. Separate TLSF pools hold immutable assets, large compressed chunks and pinned GPU backings so short-lived buffers can relinquish whole areas. Requests above the group limit of 1 MiB use page blocks. `test_grp_areas` exercises the difference between shared and lifetime-specific pools.

Every 100 ms the pressure monitor compares free pages with RAM reported by the PVH map. Pressure becomes low below 1/8, medium below 1/16 and critical below 1/32. At medium or above it snapshots registered shrinkers under the registry lock, then runs them outside it in a blocking parallel loop. The chunk cache drops buffers and at medium pressure attempts to halve capacity. Other shrinkers can release unused arena chunks, mesh cold objects or deflate the balloon by up to 1,024 pages when negotiated. `balloon=off` disables routine balloon activity, not host-requested statistics. Queue recovery uses preallocated drain storage so collecting outstanding requests does not depend on a successful allocation.

Implementation: `guest/mm/phys.mlir`, `guest/mm/mesh.mlir`, `guest/mm/group.mlir`, `guest/mm/arena.mlir`, `guest/core/pressure.mlir`, `guest/store/cache.mlir`, `guest/virtio/balloon.mlir`, `guest/virtio/mem.mlir`, `guest/test/mm/group_test.mlir`, `guest/test/mm/mobility_test.mlir`.

## 8 Direct virtio transport on Q35

### 8.1 Initialization once, direct queue access thereafter

PCI enumeration uses the MCFG ECAM window, scanning bus 0 and firmware-assigned secondary buses breadth-first. Device binding runs later in task context. It disables bus mastering, initializes VT-d units and completes the virtio-iommu probe phase before other drivers attach. Different driver types probe concurrently. Single-instance drivers try functions in PCI order. Block and input drivers probe functions concurrently but wait their turn to publish device numbers in PCI order.

`virtio_open` resets the device and waits for status zero before enabling bus mastering. It sets `ACKNOWLEDGE` and `DRIVER`, negotiates features, writes `FEATURES_OK` and checks that the device accepted them. `VIRTIO_F_VERSION_1` is mandatory. Optional transport features include indirect descriptors, event indices, platform DMA, packed rings and per-queue reset. The driver creates queues before `DRIVER_OK`. The negotiated ring format applies to every queue of that device; lowered `io` operations select the split or packed implementation without renegotiating. Multiword configuration reads can use `config_generation` to obtain a consistent value. [S06] [S33] [S34]

MSI-X entry 0 handles configuration changes. With enough entries, queue `i` uses entry `i + 1`; otherwise queues share the remaining entries round-robin. A one-entry table also puts queues on entry 0. Without MSI-X, callers poll queues and the transport receives no configuration-change interrupt. The first queue routes a shared entry. An entry created with implicit affinity (`owner_cpu = -1`) can follow its first post-`DRIVER_OK` submitter. `vq_set_owner` moves the entry **and every queue sharing it**, not just the queue passed in.

Native PCIe hot-plug uses MSI-X or MSI on capable ports; a slot with neither is unmanaged. The interrupt acknowledges and records slot events and wakes that slot's worker. The worker powers on, waits for the link, assigns BARs within the port windows and invokes the normal probe path. Removal closes the device, invokes the driver's remove hook where present, marks the function gone and powers off the slot. Single-instance drivers can release their binding for a later probe. Driver-specific dependencies may make a voluntary unbind return `-EBUSY`.

Implementation: `guest/io/pci.mlir`, `guest/io/pciehp.mlir`, `guest/io/device.mlir`, `guest/io/virtio.mlir`, `guest/io/msix.mlir`, `guest/io/vring.mlir`, `compiler/lib/Conversion/LowerLibrary.cpp`, `tools/cases/hotplug.sh`.

### 8.2 Submission and completion

Submission reserves space, obtains device addresses, fills descriptors and records a token and request kind by chain head. With `VIRTIO_RING_F_INDIRECT_DESC`, chains of 5–16 buffers can use one main descriptor and the head's preallocated indirect table. Shorter and longer chains use direct descriptors. Split rings publish an available index; packed rings publish the first descriptor's flags after the rest of the chain. `vq_kick` tests notification suppression under the queue lock and rings the doorbell outside it only when requested.

One reaper owns a queue at a time. It collects up to 32 completions per lock hold, releases ordinary chain mappings and descriptors and dispatches results after dropping the lock. A used ID that does not name an in-flight head is counted and reported without freeing a chain. An asynchronous callback receives the token and used length or a negative error. It may resubmit but must tolerate interrupt context. A driver can instead post a completion record for a consumer task. Synchronous waits sleep when the task may block and the queue has a vector; otherwise they poll.

Request queue sets typically use `n = min(device queues, CPU count)` and queue `cpu mod n`. Migration between selection and submission can cost locality but does not invalidate the selected queue.

Implementation: `guest/io/virtio.mlir`, `guest/io/vring.mlir`, `guest/layout/vq.mlir`, `guest/io/compq.mlir`, `guest/io/vqset.mlir`.

### 8.3 Adaptive polling and notification

An MSI-X handler visits the entry's queues. When a poll task is available, it suppresses queue interrupts, reaps once where it can claim the reaper and wakes that task. **The handler does not spin through polling windows.** The I/O-class poll task is created when the first queue is set up or at a later task-context submission. An entry without a poll task stays interrupt-driven.

A round starts with the entry's current window budget, initially 20 µs. With no competing work, a productive window doubles the budget and an empty one halves it. With `L` other runnable items on the run queue and deque, the divisor is `L + 1` after useful work and `2 × (L + 1)` after an empty window. The budget stays between 1 and 200 µs. Each window stops on its first completion, on competing runnable work or at its deadline. Windows omit `PAUSE` to avoid KVM pause-loop exits. The task is preemptible and yields between windows, but disables interrupts while reaping each queue so callbacks see the same constraints as in the handler.

On contention, after two consecutive empty windows or at the 200 µs round budget, the poller rearms interrupts and reaps again to catch arrivals racing with rearming. Notification uses event indices when negotiated, otherwise the ring format's suppression flags. On a split ring the wrap-safe threshold test is `(u16)(new − event − 1) < (u16)(new − old)`.

When KVM exposes `KVM_FEATURE_POLL_CONTROL`, each vCPU disables host halt polling on first idle. Only a vCPU that found the idle mask empty when it announced itself uses its adaptive window. Other idle vCPUs halt immediately, leaving host CPU time for device emulation. A wake just beyond a short window favors growth; long sleeps shrink it. A recent device poll subtracts from the idle polling allowance. Without the feature the guest leaves halt polling to the host. [D28] [D29]

Implementation: `guest/io/virtio.mlir`, `guest/io/vring.mlir`, `guest/io/haltpoll.mlir`, `guest/io/msix.mlir`.

### 8.4 Reset and reconfiguration

**Timeout.** `vq_wait_unstolen` extends a monotonic timeout by the largest reported KVM steal-time increase on any vCPU since the wait began. The total wall-time limit is the greater of 60 seconds and the original timeout. Without steal accounting the original deadline applies. Global GPU fence waits use a 10-second budget with this adjustment; per-context waits use monotonic deadlines. A timeout alone never authorizes freeing a posted buffer.

**Cancellation.** `vq_cancel` can detach a consumer by token. Success means a release callback replaces normal delivery and runs exactly once on completion or recovery. Failure means completion already won the race. `vq_call_dma` with a release callback can return `-ECANCELED` on successful detachment. The entropy driver uses this to keep a premapped slot reserved after its reader times out. A second give-up while a cancelled request is outstanding, or `DEVICE_NEEDS_RESET`, triggers recovery. See §42.8.

**Queue recovery.** Ordinary `vq_call` and `vq_request` timeouts recover the queue. With `VIRTIO_F_RING_RESET` and no device-wide reset request, the transport freezes that queue, collects its requests into a preallocated drain array, writes `queue_reset` and waits up to one second for both `queue_reset` and `queue_enable` to read zero. It then empties the ring and programs the same size, ring addresses and MSI-X entry. Other queues continue running. Failed queue recovery escalates to device reset.

**Device recovery.** The device states `RUNNING`, `QRESET`, `RESETTING` and `FAILED` serialize resets. Device reset freezes all queues and collects their requests, writes status zero and waits up to one second for readback before emptying rings. It renegotiates the same features and restores queues and vectors. After successful recovery the transport delivers `-ETIMEDOUT` for collected requests, permitting callbacks to resubmit. Collected but undelivered requests plus in-flight requests cannot exceed queue size; a frozen or temporarily saturated recovery path returns `-EAGAIN`.

**Teardown.** A failed reset or reinitialization closes the device. Bus mastering is disabled before ring memory is released. The transport masks MSI-X, frees interrupt-remapping entries and vectors, releases chains and rings, then detaches the DMA domain. Outstanding requests receive `-EIO`. Existing device and queue references can still name failed objects, but new submissions return `-EIO`. Explicit close uses the same teardown after attempting reset.

Implementation: `guest/io/virtio.mlir`, `guest/io/vring.mlir`, `guest/io/dma.mlir`, `guest/io/pci.mlir`, `guest/io/rng.mlir`, `guest/virtio/gpu.mlir`. `guest/test/io/virtio_q_test.mlir` covers cancellation, reset reposting and per-queue recovery; `tools/cases/unplug.sh` exercises removal with I/O outstanding.

## 9 Virtio device support

### 9.1 Driver inventory

`guest/io/device.mlir` dispatches 22 virtio device IDs. This is an inventory of guest drivers, not a claim that stock QEMU models expose every branch. QEMU's device IDs, build options, wrappers and backends describe different things. A generic vhost-user test device carrying SCMI, for example, is a way to exercise ID 32, not another guest protocol. [D02] [D03] [D04] [D45] [D46] [D47] [D48] [D49] [D50] [D51]

The [virtio coverage guide](VIRTIO_COVERAGE.md) is the detailed reference for negotiated features, backend requirements, limitations and individual cases. The table below summarizes the services; optional operations require the corresponding device capabilities or configuration.

| ID | Family | Guest service |
|---:|---|---|
| 1 | Network | RX/TX queue pairs, control queue, checksum and segmentation offload, merged RX buffers, RSS, hash reporting and adaptive notification moderation |
| 2 | Block | Multiqueue reads and writes, flush, discard, zeroing, identity and topology, writeback control, secure erase, lifetime and zoned operations |
| 3 | Console | Multiport data and control events, resize, connection changes and emergency output |
| 4 | Entropy | Host entropy input via reusable premapped slots |
| 5 | Balloon | Inflate, deflate, statistics, pressure relief, free-page reporting and hinting |
| 8 | SCSI | Commands, LUN events, sense decoding, task management and staged timeout recovery |
| 9 | 9P | Read access to a 9P2000.L host export |
| 16 | GPU | Resources, scanout, fenced flush, EDID, display events, cursor, 3D contexts and host-visible blob mappings |
| 17 | RTC | Clock discovery, wall-clock synchronization and optional alarms |
| 18 | Input | Keyboard, absolute and relative pointer events, device properties and LED status |
| 19 | Vsock | Credit-controlled streams, negotiated SEQPACKET messages and transport reset |
| 20 | Crypto | Device-advertised cipher, AEAD, hash, MAC and asymmetric sessions and operations |
| 23 | IOMMU | Endpoint attachment, mappings, reserved-region discovery, bypass and fault events |
| 24 | Memory | Plug, unplug, unplug-all, state and resize; eligible plugged blocks join the page allocator (§7.5) |
| 25 | Sound | PCM playback and capture, events, jack and channel-map information and optional controls |
| 26 | Filesystem sharing | FUSE file and directory operations, metadata caches, invalidation notifications and optional DAX mappings |
| 27 | Persistent memory | Referenced direct mappings and backend persistence requests |
| 32 | SCMI | Protocol discovery, power, performance, clock, sensor, reset, voltage, power-cap and pin-control operations; optional notifications |
| 33 | Nitro Secure Module | CBOR requests for module information, random bytes, PCR description, extension and locking, and attestation documents |
| 34 | I2C | Serialized combined message groups including zero-length requests |
| 41 | GPIO | Line names, directions, values and interrupt events |
| 45 | SPI | Configured full- and half-duplex transfers |

Implementation: `guest/net/netdrv.mlir`, `guest/net/netcoal.mlir`, `guest/io/blk.mlir`, `guest/io/cons.mlir`, `guest/io/rng.mlir`, `guest/io/vsock.mlir`, `guest/virtio/`.

### 9.2 Coverage without runtime abstraction tax

The full image includes driver code, but a probe constructs operational queues only for a present function it can bind. `build/build.sh` lowers guest modules separately and links each CPU variant with ThinLTO at `-O2`; `build/fatelf.py` combines the loadable copies. Shared transport routines handle negotiation, submission, recovery and teardown. Drivers retain protocol-specific state, such as a SCSI command's recovery sequence or the references keeping a persistent-memory mapping live.

Coverage depends on the host. For example, `tools/cases/rtc.sh` uses a vhost-user backend for alarms, `tools/cases/scmi.sh` supplies SCMI through a generic device, and `tools/cases/net-rss.sh` supplies controllable multiqueue steering. The corresponding models live in `tools/vhost/`. They exercise the guest transport without making those devices, a host filesystem export or a security module prerequisites for ordinary native calls. See [Virtio family coverage](VIRTIO_COVERAGE.md) for the distinction between driver support and a particular host configuration.

## 10 Network architecture and packet processing

### 10.1 Native network API

Applications call the transports directly. A socket is a native handle, not a file descriptor. The important distinctions are **where the application runs** and **who owns the bytes**:

| Interface | Delivery and lifetime |
|---|---|
| UDP (`guest/net/udp.mlir`) | `udp_set_callback` registers a function and context. It runs in the receive task under the RCU read lock: do not block or retain borrowed bytes. Without a callback, the socket queues up to 64 datagrams for `udp_recvfrom`. |
| TCP (`guest/net/socket.mlir`, `guest/net/tcp_conn.mlir`, `guest/net/tcp_rbuf.mlir`) | `tcp_accept`, `tcp_send` and `tcp_recv` can suspend the caller. `tcp_recv_view` borrows one span of the receive ring, or two across its wrap. `tcp_recv_consume(n)` releases bytes and reopens the window; growth of at least two maximum segment sizes (MSS) triggers a window update. |
| TLS (`guest/net/tls/conn.mlir`) | `tls_read_view` returns unread plaintext from the current record. Release bytes with `tls_read_consume`; the pointer does not survive another read, view or handshake call. `tls_read` copies into caller storage. |
| Private messages (`guest/net/msg.mlir`) | `msg_send` reads the caller's buffer until completion. Success means the peer acknowledged the message, not that its application processed it. `msg_recv_view` borrows the completed reassembly buffer until `msg_release`. |
| QUIC (`guest/net/quic/endpoint.mlir`) | The endpoint dispatches stream and datagram events on the owning shard (§11.2). |

Packet arrival need not be the unit of application scheduling. `guest/net/stack.mlir` parses and dispatches in the receive task; longer work can run separately. For example, `guest/net/httpd.mlir` runs connections as I/O continuations, parses request heads, chunk framing and WebSocket headers in stream views, and stages syntax split across spans or records. Payloads go into content or message buffers. The HTTP client in `guest/net/http.mlir` can decode chunked bodies directly into caller storage. Like Rakaia's message extraction, this separates independent work without removing TCP's in-order delivery constraint. [D14]

### 10.2 Queue affinity and flow state

`guest/net/netdrv.mlir` uses one virtio-net queue pair unless multiqueue operation is available. The pair count is bounded by device capacity, CPU count and `MAX_CPUS`. Each pair has a receive task and a transmit queue. The task prefers the corresponding CPU (§5.4); MSI-X placement follows the first submitting CPU. This is affinity, not pinning.

With receive-side scaling (RSS), the driver requests supported IPv4/IPv6 TCP and UDP hashes and distributes indirection entries across pairs with Maglev. Otherwise a multiqueue device can steer automatically. Transmission prefers an explicit pair, such as the pair on which TCP received the flow or the one retained by a reply. Failing that, the driver predicts the reverse flow's RSS destination using the accepted key and table, or selects a Maglev owner by flow hash (`guest/lib/hash/toeplitz.mlir`, `guest/lib/hash/maglev.mlir`). Application tasks may move without moving the flow's transmit queue. [A06] [A07]

A sender pushes a packet pointer onto the owner's handoff stack and tries the queue lock once. The holder takes a batch by exchange, schedules and submits it, then checks for more work after unlocking. After 16 consecutive groups the queue timer takes over. With negotiated notification coalescing, `guest/net/netcoal.mlir` adjusts receive moderation using frames, bytes and interrupts over 64-interrupt windows (Linux net_dim). Settings are per queue when supported, otherwise global. Transmit uses 8 µs or 64 packets. `net coal` exposes the controls; device readback requires per-queue support.

`guest/net/steer.mlir` distinguishes three receive paths:

- With RSS and hash reports, up to 128 flow groups correspond to indirection entries. The reported Toeplitz hash selects the entry.
- With one pair and multiple CPUs, software steering hashes flows into 128 groups, initially assigned by jump consistent hashing (`guest/lib/hash/jumphash.mlir`). Each receiving CPU has a 1,024-slot multi-producer handoff ring; a full ring drops the packet. Steering starts after five ticks above `net.rps_us` (default 100 µs) and stops after 50 below half the threshold. Zero keeps it enabled.
- With automatic multiqueue steering, RSS without reports, or one CPU, packets are processed where they arrive.

Every 100 ms the controller updates smoothed bytes per group and compares owners' loads and receive delays. After five ticks with the busiest owner above 125% of the mean, carrying at least 64 KiB per tick and no less delayed than the lightest owner, it can move one group between them. It picks the heaviest group resident for at least two seconds carrying between one eighth and one half of the gap. This avoids moving a dominant flow back and forth. During a move, packets are forwarded to the old owner until the steering change is ready and the old queue and handoff ring have drained. `guest/test/net/steer_test.mlir` covers the controller and software handoff.

### 10.3 Packet representation and fusion

`guest/layout/pkt.mlir` and `guest/net/netdrv.mlir` define the shared packet representation. A normal 2,048-byte buffer has 176 bytes of metadata and 80 bytes of headroom before the frame at offset 256. The pool grows in 2 MiB DMA blocks of 1,024 buffers, up to 4,096 buffers. Per-CPU magazines of 16 indices exchange with a depot backed by the scalable circular queue (`guest/mm/magazine.mlir`, `guest/core/scq.mlir`). Larger frames can use heap buffers.

The parsed view retains layer offsets, EtherType, protocol and transport length. Merged receives and IP reassembly can retain the original buffers as chains. TCP checks and places the pieces directly into its receive ring; `pkt_pullup` linearizes for protocols that require it. A valid device checksum indication can avoid a software transport checksum. Otherwise the Internet checksum accumulates native words into a wide sum before folding and converting byte order (RFC 1071 §2).

On transmit, headers occupy headroom. `guest/net/tcp_out.mlir` can attach data from the DMA-backed send ring rather than copy it. The descriptor chain contains headers and one or two ring pieces. `guest/net/pktring.mlir` pins the touched sixty-fourths of the ring until packet release, including drops. Acknowledgment alone is insufficient for reuse while a device still holds a reference. Loopback, output hooks and source fragmentation can require a linear frame.

Checksum and TCP segmentation offload depend on negotiated virtio features and per-packet eligibility. Without them the CPU computes checksums and TCP emits individual segments. Eligible non-GSO datagrams above the path MTU can be fragmented by IP.

### 10.4 Complete baseline network functions

The Ethernet stack supports ARP, DHCPv4, IPv6 Neighbor Discovery and stateless address configuration, multicast, IPv4/IPv6 fragmentation and reassembly, ICMP, UDP and TCP. `net_link_up` follows device status and configuration changes when status reporting is available; a bound device without status reporting counts as up. `net_set_mtu` and IPv6 router advertisements can change the interface MTU.

**Routing.** `guest/net/route.mlir` uses one Poptrie per family (Asai and Ohara, SIGCOMM 2015). A 12-bit root indexes 4,096 slots, each with a default route and a subtrie for longer prefixes. Six-bit strides, child and leaf bitmaps and population counts locate packed children and runs of equal leaves. IPv4 needs at most four subtrie visits, IPv6 twenty. Writers replace a longer prefix's subtrie or change covered slots' defaults for shorter prefixes, publishing under RCU. `route_at` enumerates longest prefixes first, then lowest metric. [A32]

**Reassembly.** `guest/net/ip4.mlir` and `guest/net/ip6.mlir` share eight independently locked shards with two datagram slots each. Each slot tracks up to 64 fragments in offset order and a bitmap of received eight-byte blocks. Any overlap discards the datagram. Delivery requires the first fragment, a known final length and complete coverage. TCP and QUIC use range sets for out-of-order stream data rather than this IP bitmap. [C18]

**Errors and path MTU.** `guest/net/icmp4.mlir`, `guest/net/ip6.mlir` and `guest/net/tcp_in.mlir` use the quoted local datagram and transport header to route errors. TCP checks that the quoted sequence lies in `[SND.UNA, SND.NXT)` before acting (RFC 5927). A hard error during handshake can abort the connection. A saved soft error can replace a later timeout and is cleared by new acknowledgments. Valid fragmentation-needed or Packet Too Big reports lower the destination MTU (64-entry cache, ten-minute lifetime). TCP reduces MSS and retransmits oversized outstanding data in smaller pieces without treating the change as congestion. TCP uses DF on IPv4 and does not perform packetization-layer probing; QUIC probes separately (§11.2). Connected UDP can report a pending error on the next send or receive. `udp_set_err_callback` lets DNS move on from an unreachable server.

**Multicast.** `guest/net/igmp.mlir` merges socket memberships for IGMPv3 and MLDv2 (RFCs 9776, 9777 and 5790). `udp_join_group` and `udp_leave_group` support any-source and source-specific membership, up to 32 groups and eight sources per group. Changes generate repeated state reports; queries schedule randomized replies. Older General Queries enable timed compatibility modes with report suppression. IPv6 solicited-node membership uses the same machinery. `udp_set_reuse` before binding permits port sharing; matching listeners receive their own group traffic. The driver programs multicast MACs when receive filtering is supported. `net join <group> <port>` listens; `net ip` lists memberships.

**Configuration and lookup.** `guest/net/dhcp.mlir`, `guest/net/dns.mlir`, `guest/net/dnsblock.mlir`, `guest/net/connect.mlir` and `guest/net/sntp.mlir` provide DHCP, callback-based resolution, a compiled-in blocklist, Happy Eyeballs v2 (`net_connect_name`) and time synchronization. DNS supports UDP, TCP fallback and optional DNS over TLS. UDP queries randomize the source port, ID and question-name case (RFC 5452 and DNS 0x20); a case-changing responder can be retried with a lowercase question.

### 10.5 Fair service and pacing

Each transmit queue has its own scheduler (`guest/net/txsched.mlir`, `guest/layout/txsched.mlir`). Weighted deficit round robin serves eight classes: control, interactive TCP, bulk TCP, UDP, DNS, QUIC, private messages and unclassified traffic. A class may also have a token-bucket rate limit. TCP control traffic is interactive; data and FIN use the connection's class. UDP clients can select a class with `udp_set_class`.

Within a class, FQ-CoDel uses 128 perturbed flow-hash queues, new and old flow lists, a one-MTU quantum and per-flow CoDel (5 ms target, 100 ms interval; RFC 8290). The default byte limit is 1 MiB per scheduler. Three quarters are apportioned by class weight; the rest and unused shares are available to borrowers. Overflow removes head packets from the fattest flow in the class furthest over its share. A blocked TCP sender waits for space rather than spinning.

Earliest-departure timestamps keep future flows in a min-heap. One exact timer per queue releases flows due within `net.pace_slack_us` (default 50 µs); `net.pace_horizon_ms` limits future departures (default 10 s). TCP uses the controller's rate or `max(cwnd, flight) / SRTT` multiplied by 2 below half the slow-start threshold and 1.2 otherwise. QUIC uses a token bucket capped at its initial window with the controller's rate or `1.25 × cwnd / SRTT`. See `guest/net/tcp_cc.mlir`, `guest/net/quic/recovery.mlir` and Carousel (Saeed et al., SIGCOMM 2017). [A22]

## 11 Transport choices and cryptographic network integration

### 11.1 Private message transport

`guest/net/msg.mlir`, `guest/layout/msg.mlir` and `guest/net/noise.mlir` implement reliable, independently delivered messages up to 1 MiB over UDP. This transport is for configured peers: an endpoint knows up to 64 static X25519 public keys. UDP retains the NIC's flow classification and checksum support.

**Session and wire format.** Noise_IK_25519_ChaChaPoly_SHA256 authenticates peers. The 113-byte initiation and 57-byte response use retransmission backoff from 250 ms to 4 s. Sessions rekey at 120 s or 2^60 packets, with a 180 s receive lifetime and a 2,048-bit replay window (RFC 6479). Fields are little-endian. Each message has a sender incarnation and sequence number. Fragment offsets count bytes; sizing accounts for IP, UDP and 59 bytes of transport overhead. The fragment header is authenticated associated data. The receiver decrypts into the reassembly buffer. The sender seals up to 16 eligible fragments per batch. A separate worker fans out queued handshakes to stealable tasks, serialized per peer.

**Delivery and flow control.** Each message tracks up to 64 received ranges. ACKs carry up to 16 ranges and the grant. A completed message does not wait for an earlier incomplete one. A 1,024-ID window above the sender's lowest incomplete ID distinguishes completed duplicates, which are acknowledged without redelivery. The receiver drops abandoned partial messages below that floor. Admission allows 32 messages in reassembly per peer and 8 MiB per endpoint including delivered but unreleased views.

Following Homa, the first 16 KiB are unscheduled. The receiver grants up to 32 KiB beyond received bytes, shortest remaining message first, subject to peer credit. Following SIRD, credit is separate from path congestion: it starts at 128 KiB, ranges from 16 KiB to 1 MiB and increases additively. A sender reporting granted bytes blocked by its congestion window causes a one-sixteenth reduction. This does not require a priority-aware network. [D16] [D18]

**Loss and pacing.** Three higher acknowledged fragments or acknowledgment of a fragment sent more than a quarter of the minimum RTT later can trigger retransmission before new data (RFCs 6675 and 8985). Each message has a backed-off retransmission timer bounded to 50 ms–4 s, with Karn's rule for RTT sampling. A sender awaiting a grant with nothing outstanding probes with its last fragment. The per-peer congestion window starts at 16 KiB, grows by slow start then roughly one fragment per window, and reacts to delay above `2 × min_rtt + 1 ms` and loss. Loss halves the window; timeout resets it to 4 KiB. Pacing uses `2 × cwnd / SRTT` in slow start and `1.25 × cwnd / SRTT` afterwards. The receive task processes grants and ACKs; `msg_send` drives transmission on exact timers. `guest/test/net/msg_test.mlir` covers independent delivery, views, grants, reassembly and retransmission.

### 11.2 TCP and QUIC as native libraries

**TCP.** `guest/net/tcp_in.mlir`, `guest/net/tcp_out.mlir` and `guest/net/tcp_rbuf.mlir` implement segment handling, transmission and receive reassembly. TCP supports window scaling, timestamps, ECN, SYN cookies, SACK and D-SACK, RACK-TLP, NewReno recovery without SACK, Eifel undo and proportional rate reduction during recovery except with BBR. Window management includes silly-window avoidance, persist probes and receive-buffer growth up to 6 MiB. [A27] [A28]

**Congestion control.** TCP and QUIC share `guest/net/cc.mlir` and its delivery-rate sampler. TCP scoreboard entries and QUIC sent-packet records capture transmission state for ACK samples. The selectable controllers are `cubic` (default, RFC 9438), `newreno` (RFCs 5681 and 6582), `bbr` (BBRv3 model based on draft-ietf-ccwg-bbr-07), `vegas` (delay-based, one to three queued segments) and `ledbat` (LEDBAT++ background traffic, 60 ms target). BBR sets both pacing rate and window using bandwidth, minimum RTT and inflight estimates across Startup, Drain, ProbeBW and ProbeRTT.

Set the default with `net.cc=<name>` at boot or `net cc <name>` at runtime. TCP option 5 (`tcp_setopt`) and `quic_ep_set_cc` select a socket or endpoint override. `tcp_info` and `quic_conn_stat` report the active controller.

**QUIC.** `guest/net/quic/conn.mlir`, `guest/net/quic/conn_paths.mlir`, `guest/net/quic/recovery.mlir` and `guest/net/quic/stream.mlir` implement QUIC v1 (RFCs 9000–9002), independent streams, negotiated DATAGRAM frames (RFC 9221), 0-RTT, Retry, NEW_TOKEN and path migration. A path change resets loss and congestion state but retains the selected controller. Each packet number space starts with 64 sent-packet slots; the application ring can grow to 1,024. A live record cannot be overwritten to send another packet.

A caller-polled endpoint runs one shard. `quic_ep_start` creates up to 64 I/O shards, one per available CPU up to the limit, with soft affinity. Each owns its connections, deadlines, transmission and stream callbacks. `guest/net/quic/endpoint.mlir` encodes the shard as a one-byte server ID in an eight-byte QUIC-LB plaintext connection ID. The UDP callback routes by destination ID, hashing client-selected initial IDs when needed. It hands the packet itself to a bounded 64-slot mailbox; overflow drops the packet. Locally initiated connections choose a lightly loaded shard. Each shard indexes issued IDs in a hash map; an unknown long-header ID can require a search for the original destination ID. Endpoint-wide caches and configuration use separate synchronization. `guest/test/net/quic/shard_test.mlir` covers this division of work.

QUIC probes datagram size independently of TCP (RFC 8899). Paths start at 1,200 bytes. After handshake confirmation, one PING plus PADDING probe at a time tests the ceiling set by peer limits, 2,048-byte buffers and IP path MTU less headers. Three probe losses fail a size without signaling congestion. Binary search narrows the interval to 16 bytes; the search restarts after 600 s. Three consecutive large-packet losses without an intervening large acknowledgment can return the path to 1,200 bytes.

**Application protocols.** TLS 1.3 handshake code is shared with QUIC. HTTP/1.1 (including HTTPS and WebSocket) and HTTP/3 with QPACK have separate wire parsers but share `http_dispatch` in `guest/net/httproute.mlir`. `http_call` invokes handlers in process. For plain HTTP to `localhost` or a local address on the running server's port, `http_get` can use this route directly, without encoding a request or opening a connection. `guest/net/quic/h3.mlir` can produce response bodies directly in stream send spans before packetization. [D55]

### 11.3 Overlap computation, crypto and I/O

Short operations run on the flow's task. `guest/crypto/aead.mlir` retains keyed state for AES-GCM or ChaCha20-Poly1305. `guest/crypto/offload.mlir` chooses how to process independent jobs under one key for `aead_seal_batch` and `aead_open_batch`. It calibrates sealing and opening separately, using short and long buffers, task handoff probes and, when supported, device sessions and a batch submission probe. Like SSLShader (Kim et al., NSDI 2011), the choice accounts for both fixed cost and throughput.

For `n` jobs totaling `S` bytes with maximum length `L`, let `a` be fixed cost, `b` cost per byte, `h` extra task cost, `P` the smaller of job count, worker count and available parallel width, and `m = ceil(n/P)`:

| Path | Estimated time | Execution |
|---|---|---|
| Inline | `n × a_cpu + b_cpu × S` | Caller, including AES-GCM multi-buffer kernels where appropriate |
| Parallel | `(P − 1) × h + m × a_cpu + b_cpu × min(S, m × L)` | Contiguous chunks in a stealable `work.parallel_reduce` |
| Device | `a_dev + (n − 1) × issue + b_dev × S / min(n, queues)` | `guest/virtio/crypto.mlir` submits asynchronously across queues, then waits |

The cheapest available path wins, with inline preferred on ties. All paths finish the batch before ordered delivery. Each open has its own verdict. CPU code authenticates before writing plaintext; the device path wipes rejected output. In-place opens stay on the CPU because a device could write before checking the tag.

- **TLS:** `guest/net/tls/record.mlir` and `guest/net/tls/conn.mlir` open complete buffered records together, then deliver in order. The initial 34 KiB input buffer can grow for eight maximum records. If processing an earlier handshake or KeyUpdate changes the read key, later records rejected under the old key can be opened again. Large writes batch up to eight 16 KiB records.
- **QUIC:** `guest/net/quic/recv.mlir`, `guest/net/quic/send.mlir` and `guest/net/quic/packet.mlir` batch 1-RTT payloads while keeping packet-number handling and frame delivery ordered. A shard can group eight consecutive receive datagrams for one connection. Coalesced handshake packets within a datagram remain sequential because earlier frames may install later keys. A send poll can prepare up to 64 datagrams before sealing, applying header protection and sending in order.
- **Private messages:** the caller batches eligible fragments, while the receive task handles delivery and separate tasks handle handshakes (§11.1). This division follows the short-request/background-work distinction in eRPC. [D17]

### 11.4 Timers and connection scale

`guest/sched/wheel.mlir` provides four levels of 64 slots at 1 ms resolution. `guest/net/tcp_timer.mlir` arms one node per connection for its earliest retransmission, delayed ACK, keepalive, persist, TLP, RACK reorder, TIME-WAIT or orphaned FIN-WAIT-2 deadline. Insertion and cancellation use the stored node position. The interrupt only queues work. A TCP worker runs expired deadlines under the connection lock and rearms the node. Workers are created per CPU online at TCP initialization; later CPUs share them. The initial retransmission timeout is 1 s, bounded after sampling to 200 ms–60 s. Delayed ACK uses 40 ms. TCP pacing and QUIC shard deadlines use the exact timer heap in `guest/sched/timer.mlir` instead.

`guest/layout/tcp_conn.mlir` separates frequently touched connection state from listener, handshake, recovery and other cold fields. Rings, scoreboard and controller-private storage are separate. TCP uses 1,024 lookup buckets and UDP 256. Input tries an exact peer before a listener or bound-only socket. RCU protects traversal and delays reclamation; TCP checks membership and mutates connection state under its lock. This avoids a shared reference-count update on each arriving segment.

## 12 Objects and collections

### 12.1 Persistent model

An object has a stable ID, a head (size, modification time, kind and birth epoch) and independently addressable chunks. Collections map unsigned 64-bit keys to object IDs. An object can appear in several collections or have several names without copying its contents. Secondary indexes order `(index, key, object)` tuples. Typed attributes support exact and range predicates; `attr_select` combines results with bitmap AND and OR (§21.5). See `guest/store/object.mlir`, `guest/store/collection.mlir` and `guest/store/attr.mlir`.

`obj_write` extends past the end, unwritten regions read as zero, `obj_truncate` changes length and `obj_append` validates the append position against concurrent changes. `obj_clone_range` can share fully covered chunks when chunk sizes and offset phases agree; it copies partial boundaries. `obj_clone_to` supports another shard (§13.5). `coll_scan` walks keys in order in the live collection or at a snapshot. For streaming reads use non-filling views (§15.2).

`guest/store/view.mlir` presents three views of the same IDs:

- **Folders.** The name tree on the directory's shard keys entries by the eight-byte big-endian directory ID followed by 1–247 name bytes. A directory occupies a contiguous ordered range. A path costs one lookup per component; renaming a directory does not rewrite descendant keys. New directories are distributed round-robin. Creation and renames spanning shards use transactions (§13.4) to publish both sides together.
- **Type.** The `type` attribute index selects matching objects.
- **Time.** `view_by_time` merges ordered scans of per-shard `(mtime, object)` indexes maintained with head changes.

`guest/store/names.mlir` mirrors complete directories for positive and negative lookup and prefix listing. Mount preloads whole directories within each shard's share of 65,536 entries. On-demand scans take up to 256 entries per lock hold and incorporate concurrent changes. Updates change the tree first; a failed mirror update drops the directory rather than leaving an incomplete index. SIEVE evicts whole directories. `store_stat` 42–44 report RAM lookups, tree lookups and promotions.

### 12.2 Identity and RAM access

An object ID is `(shard << 56) | sequence`. Each shard persists its monotonic allocation counter with its roots. The volume UUID ties superblock, checkpoint and commit records together. Content hashes are not identities. Full-chunk deduplication uses a BLAKE3-128 fingerprint, length and decoded byte comparison. On encrypted volumes `st_fp` uses a volume-derived key (`guest/store/crypt.mlir`).

`guest/store/heads.mlir` mirrors live object heads in a per-shard hash table under the shard lock. The object tree remains authoritative; writes update it before the mirror. SIEVE eviction skips pinned heads. Snapshot records come from the tree. This head cache is distinct from resident tree nodes, directory mirrors and the decoded chunk cache.

`guest/store/bptree.mlir` stores copy-on-write (CoW) indexes in 4 KiB slotted pages. Keys are 1–255 bytes in unsigned lexicographic order; each tree fixes its value size. Sorted 16-bit offsets address entries packed from the page end. The common key prefix is stored once per node (Bayer and Unterauer's prefix B-trees); search compares that prefix then binary-searches suffixes. Nodes split by byte occupancy or at a broken prefix boundary. Word-keyed trees encode three big-endian words so repeated leading words compress well. Clean node images can be evicted; dirty nodes stay resident until flushed.

Chunk records refer to stable extent IDs. A 64-byte descriptor in the extent tree gives location, lengths, codec, stored-byte CRC32C, reference count, birth information and fingerprint or delta ownership. Relocation changes the descriptor rather than every referring object. For eligible data of at most 32 bytes, `guest/store/extent.mlir` stores raw bytes in the descriptor itself. This saves a separate payload allocation, not the metadata commit. Inline extents retain references and snapshot semantics but do not take deltas. Encrypted volumes do not create inline extents because descriptors are plaintext; enabling encryption converts existing inline data.

### 12.3 Object kinds and indexes

`guest/layout/object.mlir` fixes chunk geometry at creation. **64 KiB is the ordinary byte-object size, not a volume-wide limit.**

| Kind | Representation and operations |
|---|---|
| Byte object | 64 KiB chunks, each with base and optional delta extent IDs; arbitrary byte ranges, sparse extension, cloning and truncation |
| Image, audio or video | Encoded media plus a format and geometry descriptor in the secondary index. Images use 128 KiB chunks, audio and video 256 KiB (`guest/store/asset.mlir`). |
| Typed column | 64 KiB chunks of up to 8,192 little-endian i64 or f64 values; updates align to eight bytes. `obj_col_scan` and `obj_col_sum` operate on encoded blocks where possible (`guest/store/tcol.mlir`). |
| Typed table | `obj_create_table` creates row-major i64 data with 2–16 columns. Writes, appends and truncations align to rows. `obj_tab_scan` returns row numbers; `obj_tab_sum` aggregates a column (`guest/store/tcoltab.mlir`). |
| Collection and secondary index | Ordered CoW trees for point updates and range scans. Collection entries are versioned; secondary-index entries are not. |
| Typed attributes | Per-object blobs with dictionary keys, delta-coded key IDs, zigzag varint integers and ALP decimals, plus per-key indexes |

Resident directories start as sorted vectors searched by binary search. Inserting beyond 16 entries promotes a directory to an Adaptive Radix Tree (`guest/lib/container/art.mlir`; Leis, Kemper and Neumann, ICDE 2013). Node4/16/48/256 layouts grow and shrink with hysteresis. Compressed paths retain eight prefix bytes and check the full key at the leaf. A terminal slot represents a key that prefixes another key. Ordered iteration can start at a lower bound and restrict results to a prefix. The directory's shard lock protects both the vector and the tree.

### 12.4 Consistency visible to applications

`guest/store/object.mlir` prepares changed chunks outside the shard lock, validates them under the lock and installs the write as one change. Conflicts require fresh preparation. The install logs changes for rollback and defers dropping replaced references until installation succeeds. A reader that has already copied an extent location can finish using it: the reader epoch in `guest/store/store_api.mlir` delays reuse.

A successful ordinary `obj_write` publishes **in RAM**. Ask for `store_commit` or `store_sync` when durability is required. In contrast, `txn_commit` installs a batch atomically and waits for its commit protocol (§13.4). Atomic installation does not freeze the live store across several independent reads. Use a snapshot for a consistent cut of versioned data; do not assume every auxiliary index has historical versions.

### 12.5 Graph structure and lifetime

A collection entry names an object; deleting the object does not rewrite all incoming entries. Physical extent references count storage use, not application graph edges. `guest/store/gc.mlir` and `guest/store/collection.mlir` define three policies (`obj coll policy <shard> <coll> [none|root|traced]`):

- `none` is the default. Entries express relationships without enrolling members in tracing.
- `root` starts a reachability walk that retains reachable objects.
- `traced` enrolls existing and newly added members in the managed set. A managed object is collectible when no root reaches it.

An object whose ID also names a collection on its own shard has that collection's live entries as outgoing edges. Unreachable cycles can therefore be collected. Policy and managed-set records live in the secondary index. `store_trace_gc` (`obj gc`) runs explicitly or through maintenance after sufficient changes to managed data.

Marking starts from each shard's roots, using a 64-stripe mark set and task-local stacks of discovered objects. Walks scan up to 256 entries per lock hold and split large stacks for stealing. A Dijkstra insertion barrier marks and queues new targets while tracing is active; the collector drains pending marks before finishing marking and during sweep. Removed edges can leave garbage until another cycle. Sweep removes unreachable managed objects, their attributes, their own collections and policy records. There is no object-read barrier. `store_stat` 45–47 report cycles, marked objects and deletions. See `guest/test/store/gcpar_test.mlir`.

## 13 CoW layout, transactions and crash recovery

### 13.1 Physical organization

`guest/store/store_sb.mlir` and `guest/layout/store.mlir` define two 4 KiB superblock slots followed at byte 8,192 by 4 MiB log segments. A segment has one allocating shard and may also contain bytes referenced from another shard. A shard maintains placement streams, not a single append pointer (§14.2). Buffered extents pack at byte granularity; metadata occupies whole 4 KiB blocks. Commit aligns the next append so it does not rewrite committed blocks. Direct writes and metadata on virtio-pmem use different paths (§§14.2, 15.5).

The five persistent trees hold objects, extents, collections, secondary indexes and names. Updates shadow changed paths rather than cloning whole trees. Extent descriptors separate indexed metadata from large payloads, as in WiscKey's key/value separation, without an LSM compaction pipeline. [D23] [D25]

### 13.2 Sharded commits

Each shard has a mutex, roots, commit queue and record chain. `guest/core/delegate.mlir` lets a queue owner combine concurrent commit calls into one I/O round. `guest/store/store_log.mlir` allocates dirty node locations in postorder so children have addresses before their parents are serialized. It captures ranges and reserves the next record slot under the shard lock, then performs device I/O outside it. Shards can commit concurrently. Chapter 34 covers ordering and durable frontiers.

The checkpoint records each shard's roots, allocation counters, epoch and next commit address and sequence. Each record names the next slot. Checkpointing quiesces commit queues, writes a new checkpoint and publishes the alternate superblock (`generation & 1`) before retiring superseded chain blocks. The normal triggers are 64 records on a shard, `store_sync` and unmount. A cleaner need not checkpoint again if no intervening commit extended a chain.

### 13.3 Durable publication order

For a block-backed commit, the order is:

1. Complete writes of new data and metadata ranges, including any data written directly during preparation.
2. Flush the device before publishing a record that refers to those ranges.
3. Write the commit record and flush again.
4. Acknowledge the commit and release delayed frees, subject to reader lifetimes and the cross-shard decision rule below.

`store_sync` groups shards: parallel preparation and range writes share the first flush, and the records share the second. Checkpoint publication is separate. Device completion alone is not proof of power-loss durability; the host must honor the negotiated persistence contract.

`guest/io/blk.mlir` tracks the device's write-cache mode. A writethrough device needs no extra cache flush. Virtio-blk has no per-request FUA bit: `store_set_fua` (`obj fua on|off`) requests device-wide writethrough through `blk_set_write_cache` where supported and records the setting in the superblock. With pmem metadata the store uses the pmem persistence service for metadata (§15.5); disk data must still precede its published roots.

### 13.4 Cross-shard transactions

`guest/store/txn.mlir` takes participating commit queues in ascending shard order, prepares writes in parallel outside the shard locks, then locks the participating shards in ascending order. It validates all prepared writes, retries preparation on conflict and installs the changes before releasing the shard locks. One participant uses an ordinary commit. Multiple participants keep their commit queues through two-phase commit:

1. The lowest shard coordinates. Its shard number and prepared-record sequence form the transaction ID. `st_commit_group` publishes the participants' PREPARED records as one flush group.
2. The coordinator writes a durable DECISION. Only then can the participants advance durable frontiers, release freed blocks and acknowledge `txn_commit`.

A preparation or decision failure during durable publication fails the volume rather than letting another record follow an undecided preparation. These commits may use relocation reserve space because the updates are already visible in RAM. Recovery must not confuse an abandoned preparation with a later reuse of its ID (§13.6).

`store_snapshot_all` in `guest/store/snapshot.mlir` uses the same coordination to advance all shard epochs together. A volume snapshot maps to one member epoch per shard through `snap_epoch_for`. `obj snapshot` takes this cut; `obj snapshot shard <n>` limits it to one shard.

### 13.5 Snapshots, clones and delayed frees

Object and collection entries have `[birth, death)` epoch intervals. Taking a snapshot records the current epoch and advances it. A replaced version remains in history while visible to a snapshot. Snapshot deletion queues a scoped sweep rather than walking all history synchronously. Maintenance examines up to 1,024 entries per shard-lock hold (`guest/store/snapshot.mlir`).

Clones and snapshot versions share immutable extents by reference. Full-chunk deduplication first consults a per-shard blocked Bloom filter to avoid unnecessary fingerprint-index descents. A foreign descriptor lets another shard refer to the same durable device bytes with its own extent ID and accounting. The source must commit before sharing unwritten data; a concurrent change can require retry. Cleaning can later separate the copies. A final reference drop queues a free rather than immediately recycling bytes a committed version or active reader may need.

### 13.6 Recovery and restart

Mount selects the highest valid superblock generation and checks its checkpoint. `guest/store/store_sb.mlir` walks shard chains in two passes: collect decisions, then apply committed states. Magic, UUID, shard, sequence and CRC32C distinguish valid records. A torn or absent record ends a chain. A PREPARED record without a matching decision also ends its chain. Mount zeros such records and persists the removals before their slots and transaction IDs can be reused.

Mount reconstructs live accounting and segment summaries from retained roots and queues history sweeps. This metadata walk is not a full payload scrub. Node and publication records have checksums; `guest/store/extent.mlir` checks stored payload CRC32C when reading device bytes. `guest/test/store/recovery_test.mlir` defines multi-boot recovery and interrupted-write cases.

`store_set_mirror` (`obj mirror on|off`) controls redundant payload writes. New copies use a separate mirror placement stream; relocation can add missing copies to older extents. Both copies are **on the same device**, not protection against device loss. Reads can fall back to a good mirror. `store_scrub` (`obj scrub`, `guest/store/scrub.mlir`) checks the copies on the device, repairs a damaged copy from a good one and counts extents with no good copy. It skips copies whose device write is still pending (`store_stat` 22–26 and 85).

### 13.7 Store concurrency and parallelism

The shard is the unit of serialized tree mutation, not the unit of all computation or I/O.

- **Locking and reader epochs.** `guest/sync/mutex.mlir` combines optimistic spinning, parking and handoff on demand. A woken waiter that loses the acquisition race can request direct handoff. Contexts that cannot sleep must spin. `st_rd_enter`, `st_rd_exit` and `st_rd_sync` in `guest/store/store_api.mlir` use per-CPU counts and shared grace periods. A waiter needs a grace period that started after its request.
- **Cold paths.** `guest/store/store_log.mlir` can defer node reads, drop the lock for I/O and resume or restart after checking tree modifications. Restarts are bounded; the fallback reads under the lock. Non-restartable writes prefetch likely paths before mutation, but intervening splits or evictions can still cause locked reads. `guest/store/object.mlir` can issue contiguous read runs in parallel.
- **Mount and maintenance.** Recovery walks shards and trees in parallel, prefetches nonresident children and reduces segment state in ranges. Maintenance checks pending work before scheduling jobs and limits concurrent instances of each kind. History sweeps, lagged-index folds (`guest/store/lagidx.mlir`), ordered time scans and partition closes (`guest/store/partition.mlir`) divide work by shard or collection. Partition writers recheck the split flag and version after entering.
- **Data transforms.** `guest/store/cdc.mlir` decodes chunks, finds FastCDC boundaries, fingerprints and compares candidates and encodes new pieces outside the lock. Installation revalidates the inputs and proceeds in chunk order. Dictionary sampling (§14.6) and column work (§14.1) also preserve deterministic ordering across tasks.
- **Shared resources.** Segment updates use atomic accounting and deferred victim-bin maintenance (§14.4). Pmem slot allocation uses a bitmap and per-shard search positions. The decoded cache has its own shards and read-side protocol (§15.3).

`guest/test/store/par_test.mlir` and `guest/test/store/par2_test.mlir` exercise shard locking, reader lifetimes, segment accounting, group commit and cold paths. `guest/test/store/pmcommit_test.mlir` covers pmem publication.

## 14 Transparent compression and parallel cleaning

### 14.1 Independent compressed extents

`guest/store/extent.mlir` records logical length, stored length and codec per extent. Chunk geometry follows the object class (§12.3). Logical reads hide the representation. Ordinary foreground options are raw, LZ4 level 1 or 9 and Zstandard level 3. Known compressed signatures or byte entropy above 7.9 bits can bypass compression (`store_stat` 20). Ordinary compression must reduce size to at most 90% of the original; otherwise the store keeps raw bytes. Cold relocation can use Zstandard level 19 (§14.2). [D40] [D41]

Typed columns bypass the ordinary cost model. Codec 5 stores a header, summaries and blocks of up to 1,024 values. Integers use frame-of-reference bit packing; doubles use ALP or ALP-RD (`guest/lib/compress/ffor.mlir`, `guest/lib/compress/alpf.mlir`, `guest/lib/compress/alprd.mlir`). An encoding that is not smaller can remain raw. A typed table splits a row-major chunk by column and records its starting phase, `(chunk_number × 8192) mod column_count`. A column can store differences from another column of the same row. At a chunk boundary lacking the reference value it stores the value itself, keeping each chunk independently decodable (§41.2).

`guest/store/tcol.mlir` and `guest/store/tcoltab.mlir` scan and aggregate the encoded form. Sealed data must first be opened; incompatible deduplicated layouts require decoded values. CPU tasks combine matches in chunk order, respecting the requested result limit, and accumulate floating-point values in position order. With a suitable Venus compute context, eligible i64 operations can use the SPIR-V kernel in `guest/render/shaders/tcol.mlir` through `guest/render/vkcompute.mlir`, selected by cost or `obj col dev gpu` (§41.4). The cleaner preserves typed encoding rather than recompressing it as general-purpose data.

### 14.2 Cost and placement decisions

`guest/store/codec.mlir` compares expected times for `B` logical bytes. Let `w` and `d` be device write and read times per stored byte, `e` and `x` encode and decode CPU times per logical byte, `r` the stored/logical ratio and `R` expected decodes per write (one):

- Raw: `B × (w + R × d)`.
- Compressed: `B × (e + R × x) + r × B × (w + R × d)`.

Per-shard moving averages track ratio and encode cost by option and decode cost by codec. Task runtime excludes preemption. Device costs come from synchronous I/O or `store_set_codec_dev` (`obj codec`). Options with fewer than two samples get trials; every 32nd chunk probes options in rotation. Raw can win without running an encoder. On a cache miss, an unsealed raw extent with equal stored and logical lengths can be read directly into a private cache buffer. Only a successful CRC-checked read, including mirror recovery if needed, publishes the buffer. The streaming path keeps staging for caller-owned destinations. `store_stat` 27–33 report selections, probes and costs.

`guest/store/store_log.mlir` supports five placement streams per shard. Metadata has its own stream; buffered foreground writes below 256 KiB use hot placement, larger writes and cleaner output use cold placement, and redundant copies use mirror placement. The threshold concerns **write size**, not total object size. Under segment pressure compatible streams can share open space instead of requiring a new segment for each class.

The fifth stream is direct. For a write plan of at least 256 KiB, `objw_direct` in `guest/store/object.mlir` can reserve aligned locations for new extents of at least 4 KiB and write prepared buffers outside the lock before validation and installation. Direct segments need no 4 MiB RAM image. Writes zero-pad the last block. If the plan fails validation its reservations are released; if placement falls back to an imaged stream the bytes are copied there. Direct I/O does not bypass commit ordering.

During relocation, eligible cold extents (default age one hour) can be densified once with Zstandard level 19, including prior level-3 writes. `EXT_COLD` distinguishes this work. `st_dict_pick` selects a dictionary by shared sketch features rather than simply using the newest one. `guest/lib/compress/sketch.mlir` uses twelve min-hash features over Gear rolling-hash anchors, following stream-informed similarity detection. [D22]

### 14.3 Small overwrites and deltas

An eligible overwrite of fewer than 512 bytes inside an existing chunk can append `{u32 offset, u32 length, bytes}` to a raw delta extent. `guest/store/object.mlir` bounds the chain to eight records and 2,048 bytes. Exceeding either limit rewrites the chunk. Inline chunks are rewritten whole. The cleaner merges eligible live deltas from a victim, avoiding a merge that would duplicate a snapshot-shared version.

`guest/store/heads.mlir` tracks decayed read and write frequencies. A read-hot object (`reads ≥ 4 × (writes + 1)`) avoids the repeated read cost of deltas. A write-hot object (`writes ≥ 4 × (reads + 1)`) can skip compression on a whole-chunk rewrite. Typed columns and tables use deltas for bounded partial-tail appends, not ordinary interior overwrites. Filling the tail or folding it produces a new encoding (§41.6). These distinctions adapt the bounded-update idea in MedFS and the small/large write split in WSBuffer. [D21] [D20]

### 14.4 Garbage collection and relocation

For live fraction `u` and age `a` since the newest write, the log-structured filesystem cost-benefit score is `(1 − u) × a / (1 + u)` (Rosenblum and Ousterhout, TOCS 1992). `guest/store/segacct.mlir` avoids scanning the entire segment table. Eligible sealed segments are binned by reclaimable bytes, four bins per doubling. Each bin is a pairing heap with the oldest segment at its root. The selector scores the roots and repeatedly takes the best. This approximates the global choice: the free-space ratio within a bin is bounded by 5/4, giving a score bound of at least two thirds of the best eligible score. Atomic live-byte and time changes enqueue dirty segments for refiling before selection.

`guest/store/cleaner.mlir` serializes passes, not all relocation work. A pass selects up to four victims. A pool bounded by `st_compress_width` takes shard jobs; each shard handles its own references, including foreign descriptors. The cleaner folds eligible deltas, shadows referenced metadata nodes, prepares live extents in parallel waves and installs relocations in order. Reads, CRC checks, compression and sealing can overlap. Descriptor locations change without changing extent identity or logical contents. Commit and reader grace periods precede space reuse. This addresses the shared-cleaner bottleneck discussed by ScaleLFS. [D19]

### 14.5 Avoid cleaning cliffs

Reclaiming one unit of space from a segment with live fraction `u` requires moving `u / (1 − u)` units of live data. Separating lifetimes and starting before space runs out matters most when victims are nearly full.

`guest/store/store_sb.mlir` schedules background cleaning below 10% free segments when the free-space summary indicates reclaimable space. `guest/store/segalloc.mlir` reserves `min(shards, max(1, segments / 8))` segments for relocation. A blocked writer can run foreground cleaning and retry while it makes progress. The store uses ordinary block operations, not a device-specific migration interface such as D2FS. [D26]

`guest/store/mres.mlir` reserves stored-extent buffers at mount, targeting `shards × compression width` up to 32 buffers, each `CHUNK_MAX + SEAL_OVERHEAD` bytes. A wave takes its buffers together rather than holding a partial allocation while waiting for more. A smaller available reserve limits concurrency. `store_stat` 53–56 expose reserve accounting. Relocation I/O uses the bulk class (§15.4).

### 14.6 Codec implementation details

**LZ4.** `guest/lib/compress/lz4.mlir` encodes store-sized inputs as bare blocks. The general codec switches to independent-block frames at 1 MiB. Inputs below 13 bytes need only literals. Level 1 uses a multiplicative four-byte hash, one candidate and increasing steps on misses. Levels 2–9 search hash chains of backward deltas with up to `2^(level−1)` candidates and lazy matching. Matches extend backward into pending literals and forward by machine words; trailing-zero counts locate the first differing byte. The decoder checks input and output bounds and handles overlapping matches by replication.

**Zstandard.** `guest/lib/compress/zstdmatch.mlir` separates level- and size-dependent matching and parsing from sequence and entropy coding in `guest/lib/compress/zstdenc.mlir`. The fast and double-fast parsers use 16-bit positions when the input including dictionary history fits in 64 KiB. Larger inputs use wide positions. `guest/lib/compress/zstd.mlir` decodes RFC 8878 frames. Huffman literal coding and finite-state entropy coding change the representation, not the logical API.

**Dictionaries.** `guest/lib/compress/zdict.mlir` trains formatted RFC 8878 dictionaries using fastCover and parameter search. `guest/store/dict.mlir` samples eligible extents per shard in bounded lock holds, keeps candidates in shard order and decodes them in parallel. Shard 0 stores each dictionary as an immutable pinned extent and records its ID in a registry collection. It cannot itself require dictionary decompression. The cleaner records the selected ID with codec 3 so readers can retrieve the right dictionary after newer training. Maintenance can trigger initial training; `obj dict train` requests it explicitly.

**Workspace ownership.** `guest/lib/compress/codecws.mlir` caches at most one workspace of each kind per CPU. Atomic exchange gives a call exclusive ownership even across preemption or migration. LZ4 tables, Zstandard encoder and decoder storage, and DEFLATE state and match tables can be reused. The pressure shrinker releases cached workspaces; `mem pools` reports usage. See `guest/test/lib/compress/codecws_test.mlir`, `guest/test/store/codec_test.mlir` and `guest/test/store/dictpar_test.mlir`.

## 15 Disk I/O, caching and persistent-memory integration

### 15.1 Direct asynchronous storage path

`guest/io/blk.mlir` binds up to eight virtio-blk devices. With `VIRTIO_BLK_F_MQ`, `guest/io/vqset.mlir` maps a CPU to `cpu mod queue_count`, where the queue count is the smaller of device queues and CPUs. Otherwise requests share one queue. MSI-X placement follows the first submitting CPU.

`blk_submit` accepts a caller-owned request with scatter/gather buffers, context and completion callback. Keep the request and referenced memory alive through completion. Sector numbers use 512-byte units; transfers must also respect logical-block alignment. The driver splits requests for device limits and joins piece completions through the pending count. Discard, write-zeroes, secure erase, lifetime and zoned operations depend on negotiated features. `blk_sync` suspends the caller when possible and polls in contexts that cannot sleep.

### 15.2 A unified cache without a compulsory extra copy

`guest/store/cache.mlir` holds clean decoded chunks up to 256 KiB, keyed by mount, shard and extent ID. `cache_get_ref` gives the reader a reference in addition to the cache's residency reference. Eviction removes residency, not an active reader's ownership. A miss can decode directly into the buffer admitted by `cache_put_ref`. The reader calls `cache_release` when finished.

`obj_read_view` in `guest/store/object.mlir` returns bytes from the requested offset through the current chunk's available data. A plain extent can lend its cached buffer; holes and deltas need a private result. `HINTW_NOCACHE` allows existing hits but avoids filling on a miss. `obj read` in `guest/apps/cmd_obj.mlir` uses these views. `obj_read` remains the copying alternative.

An extent's logical contents do not change when relocated or recompressed. A changed chunk receives new references, so older views need not be invalidated. Dirty state belongs to prepared writes, segment images and tree nodes, not another page cache. Large writes may go directly to device space (§14.2).

### 15.3 Cache replacement

The chunk cache uses the next power of two at least twice the CPU count for its shard count. Normal key hits look up an open-addressed index under RCU and acquire a buffer reference. Removal defers dropping residency until a grace period has passed. Misses, insertions and drops lock the relevant shard. Hits can set a visited bit directly or record frequency events in striped per-CPU rings; contended full rings can lose samples. Control operations coordinate shard changes under a separate mutex.

`cache_set_policy` or `obj cache tinylfu|s3fifo|sieve` selects the policy (`cache_stat` 9):

- **W-TinyLFU** (default) uses a 1% SIEVE admission window. Its victim enters the main SIEVE if there is room or it outranks the main victim by estimated frequency. The sketch uses four rows of four-bit counters, conservative updates, a Bloom doorkeeper and periodic halving after ten times capacity recorded accesses. `cache_stat` 10 counts refusals. See `guest/lib/container/tinylfu.mlir` and Einziger, Friedman and Manes, ACM TOS 2017.
- **S3-FIFO** uses the FIFO queues and frequency state in `guest/lib/container/s3fifo.mlir`. [A38]
- **SIEVE** keeps insertion order and a visited bit. A sweeping hand clears visited bits and removes the first unvisited candidate (`guest/lib/container/sieve.mlir`; Zhang et al., NSDI 2024). [A39]

Under pressure the shrinker can empty shards and reduce capacity; maintenance can restore capacity after pressure subsides. Each shard tracks recently evicted keys in a capacity-sized ghost ring. Ghost hits estimate potential reuse, not a guarantee that a larger cache would have hit. `cache_stat` 11–13 report ghost hits, frequency accumulation and recurring misses. An eight-shard fingerprint index can reuse identical resident content under another extent key (`cache_stat` 14–15).

`guest/store/extent.mlir` coalesces concurrent misses for a key using 16 in-flight buckets. Waiters share the loader's decoded result by reference. A caller that cannot block loads independently. `extent_stat` 0 and 1 distinguish loads from joins.

Block read-ahead is separate (`guest/io/readahead.mlir`, `guest/io/blk.mlir`). Each device tracks four stream slots. A sequential read opens a window of twice its length, at least eight sectors, doubling on continuation up to the configured limit. Buffer sizing uses at least 128 KiB and twice the optimal I/O size, capped at 1 MiB. Pressure can suspend prefetch. Covered reads can join an in-flight generation; overlapping writes invalidate affected spans. Read-ahead uses the lowest-priority class, limited to a quarter of queue depth with a minimum allowance of one.

### 15.4 Queue depth and bandwidth fairness

`guest/io/blkqueue.mlir` starts the depth limit at ring capacity. At command rate `R` and mean service time `L`, Little's law estimates `R × L` commands in flight. Variable latency and queue limits make this an estimate, not a throughput guarantee.

`guest/io/blkfair.mlir` schedules commands by deficit round robin, charging sectors. The quanta are 256 sectors for synchronous reads, 128 for synchronous writes and flushes, 64 for bulk work such as cleaning and 32 for read-ahead. Requests wait in class backlogs until dispatch takes a preallocated command slot from the queue.

`guest/io/blk.mlir` can back-merge adjacent compatible transfers within segment and size limits. With work already in flight, asynchronous arrivals can briefly hold dispatch open for merging. Completion, a 50 µs timeout, 32 queued requests or a synchronous or unmergeable request ends the plug. An idle queue does not wait for a batch. See `guest/test/io/blkfair_test.mlir` and `guest/test/io/blkqueue_test.mlir`.

### 15.5 Persistent memory and host sharing

**Virtio-pmem** (`guest/virtio/pmem.mlir`) maps write-back memory, not an unconditional persistence domain. The guest writes back cache lines with CLWB when available and fences before the device FLUSH. Persistence requires the host service to complete the flush. On a volume formatted with a pmem window, the disk label locates the window; live superblock slots, checkpoints, commit records and tree nodes occupy 4 KiB slots there. Payload storage remains on disk.

**Virtio-fs** (`guest/virtio/fs.mlir`) and **9P2000.L** (`guest/virtio/p9.mlir`) are optional host-export clients, not layers of the native store. Virtio-fs honors FUSE name and attribute validity intervals and invalidates entries on local writes or supported host notifications. A DAX window enables mapped file-page access through 2 MiB mappings. Ordinary transfers split at the negotiated size and can overlap across request queues.

The 9P client does not maintain a file cache. It offers a 512 KiB `msize` and uses the server's negotiated value. `Tread` places reply data directly into caller memory after an 11-byte reply header. Long reads can issue multiple `msize − 11` pieces concurrently.

### 15.6 Application hints and the joint controller

`obj_hint(st, id, kind, value)` records volatile advice per object (`guest/store/hint.mlir`, `guest/layout/hint.mlir`). Readers consult an RCU-published snapshot. Streaming avoids cache fills on foreground misses. Reuse priority 0–3 adds that many admission accesses. A pin duration in milliseconds can retain policy victims temporarily, bounded to half a shard's capacity; `cache_tick` expires pins. A prefetch distance of `k` schedules the next `k` chunks after a live read, with one background task per object. Foreground readers can join those loads. `guest/media/player.mlir` combines streaming with four-chunk prefetch.

`guest/store/ctl.mlir` takes a baseline on the first maintenance tick after mount, then runs `st_ctl_tick` decisions at least one second apart using monotonic time. `obj stat` reports the four controls:

| Control | Feedback rule |
|---|---|
| Chunk cache capacity | Weight ghost hits by device-read plus decode latency. With no pressure, two steps above 1% estimated wall-time savings grow capacity by a quarter. Eight steps below 0.1% move it an eighth toward the starting capacity. This is a marginal-utility estimate related to ARC ghost lists and SHARDS (Waldspurger et al., FAST 2015). |
| Compression width | Halve above 25% run-queue delay; grow by one below 5%. The limit affects chunk encoding and cleaner workers. |
| Device read-ahead limit | Halve below one-quarter prefetch utilization and double above three quarters, subject to buffer limits. |
| Device queue depth | Target twice the measured command rate times latency, with a floor of four subject to queue capacity. |

## 16 Graphics, GPU execution and presentation

### 16.1 One native graphics model

The compositor owns one retained display scene. A producer can supply an image directly or commit its own retained scene to a surface. Both become image commands in the display scene. Tasks call native functions in the same address space: the compositor coordinates ownership and scheduling, not isolation. The Wayland connection in §16.2 is an **output** to a host compositor, not the interface between guest applications.

**Scene.** `guest/render/scene.mlir` keeps a flat array in draw order. A command's index is its ID for the life of the scene. Each command has device-space bounds; edits mark both old and new bounds. Snapshots retain references to images rather than copying their pixels. The primitives are rectangles, rounded rectangles, circles, triangles, one-pixel lines, text layouts, images, shadows and paths. Clips, transforms and effects share a last-in, first-out nesting limit of eight.

- A clip is a device-space rectangle, rounded rectangle, circle or triangle. It bounds both drawing and damage, even inside a transform.
- A transform composes a 2 × 3 affine matrix with its parents. Shapes and lines become paths; images become paths painted through the inverse map. `scene_set_transform` rebuilds the affected geometry from retained sources, not from an already flattened approximation. Text and pixel-grid shadow commands inside transforms return `-EINVAL`.
- An effect renders the group into a transparent layer, then composites it in draw order. Opacity scales the layer as a whole. Blur uses three box passes. A drop shadow places the blurred, tinted and offset alpha behind the original content. Editing a child damages the group's entire output.

**Layers.** `guest/render/compositor.mlir` and `guest/render/layer.mlir` maintain up to 64 layers in z order above the theme ground or wallpaper. Each occupied position reuses a 14-command block: shadow, clip push, frost, top highlight, content image, clip pop, four border strips and four corner paths. Moving a layer damages its old and new locations; a border color change edits only the border commands. Layer opacity scales the decorations and image separately, without an offscreen opacity pass. `COMP_STYLE_FILL` tracks the display during a rebuild, before display listeners run. The greeter and the black letterbox of `guest/render/screen.mlir` use this behavior. The screen presenter puts a centered picture at the bottom of the layer stack when there is no desktop.

**Producer buffers.** A commit in `guest/render/surface.mlir` copies the producer's commands and damage into a free buffer's snapshot. The producer does not rasterize. Each of the two buffers is free, filling, pending or shown. A newer commit can replace a pending one if a free buffer exists, carrying its damage forward. With one shown and one pending, the producer waits for a latch. At the next frame the compositor latches the newest commit, swaps the layer's image and maps the damage to the display, expanding scaled bounds by one pixel for bilinear filtering.

A reused buffer needs its own stale region as well as the latest changes, analogous to `EGL_EXT_buffer_age`. The CPU and GPU representations track this separately. The CPU draws into pixels before a CPU frame; the GPU draws the snapshot into a texture before sampling it in the display pass. A translucent background requires clearing and redrawing the whole GPU texture. The audio meter in `guest/render/meter.mlir` is a producer surface. A picture or a video frame instead uses `compositor_image_layer_new` and `compositor_image_layer_set`, with no producer scene to render.

**Motion.** `compositor_layer_animate` interpolates position, size and opacity on the compositor's 60 Hz grid (§17.5). Retargeting starts from the values at the current tick. `guest/render/anim.mlir` offers linear timing and two cubic Bézier curves, `(0.22, 1, 0.36, 1)` and `(0.65, 0, 0.35, 1)`. Following Chromium's `gfx::CubicBezier`, it inverts the time coordinate with an 11-sample initial estimate, Newton iteration and bisection. Progress depends on the start and current ticks, not a series of accumulated deltas. Motion scales cached content rather than asking the producer for a new drawing each tick. Reduced motion applies geometry immediately and fades over 120 ms. Completions run outside the compositor lock: `1` for landing, `0` for replacement or cancellation by hiding. `COMP_ANIM_HIDE` hides the layer on landing.

**Scale and frost.** `display.scale=N` selects an integer from 1 to 4. Otherwise `guest/render/displayscale.mlir` follows Mutter's EDID rule: target 135 dpi below a 20-inch diagonal and 110 dpi otherwise. It selects the scale nearest `dpi / target − 1/8` that leaves at least 360,000 logical pixels of area, defaulting to 1 without usable physical dimensions. The scale applies to desktop geometry, shadows and the hardware cursor. Display listeners receive the new dimensions and scale.

`guest/render/frost.mlir` reduces the wallpaper in 4 × 4 blocks, extends its edges by clamping, applies three radius-10 box blurs at quarter resolution, upscales bilinearly and applies the scheme's vibrancy tint. With no wallpaper it tints the ground. A batch task rebuilds the display copy and frost when the wallpaper, size or scheme changes. Frosted regions sample the cached image under a clip; they do not blur the live desktop. This is distinct from a scene blur effect.

### 16.2 CPU renderer and accelerated renderer

The CPU renderer in `guest/render/canvas.mlir` stores premultiplied `0xAARRGGBB` words, with bytes in B, G, R, A order, compatible with the B8G8R8X8 scanout layout. Image color channels are premultiplied in sRGB encoding. Compositing uses **linear-light Porter–Duff source-over**: recover the source color, decode it, and apply alpha times coverage in linear space. Half-covered white over black therefore gives sRGB 188, not 128. `r0-gen tables` maps 256 codes to 14-bit linear levels and all 16,384 levels back to the nearest code. Coverage and alpha are linear; bilinear resampling, mipmaps and CPU blur filter the stored encoded values. LCD masks use separate effective alphas for red, green and blue.

`guest/virtio/gpu.mlir` discovers the device features, capability sets and display. The compositor chooses a renderer separately from the output path:

| Renderer | Selection and requirements | Target |
| --- | --- | --- |
| Venus | Requested with `render=venus`. Requires VIRGL, resource blobs, context initialization, the VENUS capability set, mapped host-visible memory and a Vulkan 1.3 graphics device with dynamic rendering. | An optimal-tiling sRGB image copied into a mapped scanout blob. |
| virgl | Default accelerated path; also tried if Venus setup fails. Requires VIRGL and a VIRGL or VIRGL2 capability set with the required render and sampler formats and dual-source blending. | A 3D render target of the virgl context. |
| CPU | Used when neither accelerated renderer starts. | Guest pixels transferred to a 2D resource, or copied into a released host Wayland buffer. |

Both GPU backends use `guest/render/gpurender.mlir` for scene traversal, vertices, draw batches, clips, textures and glyph atlases. Fragment shaders evaluate shape and line coverage, multiply active clip coverage, sample glyphs and images, integrate path segments and composite effect layers. An sRGB attachment provides linear-light blending. LCD text uses a second fragment output for per-channel alpha. Venus can start without `dualSrcBlend`, but cannot draw an LCD frame in that case.

A planar Y′CbCr picture uses three R8 textures. For each destination pixel the shader averages a 4 × 4 grid of samples from the source footprint, using nearest luma and bilinear chroma at each luma center. It applies the full- or limited-range BT.601 matrix. This approximates area scaling at arbitrary ratios; it is not a promise of byte equality with the CPU. The CPU can use an image's cached ARGB conversion. Media **decoding** remains on the CPU (§18.3).

A failed GPU draw on a live surface falls back to the CPU. After GPU rendering the guest backing can be stale, so the CPU must redraw the full surface rather than copy from it. The first failure logs `compositor: gpu frame failed`. A device reset invalidates the resources themselves; the display change path must rebuild them (§16.5). The `gpu-gl` and `gpu-venus` cases in `tools/cases/` reject the fallback message and inspect presented frames through QEMU's VNC server. `guest/test/render/gpurender_test.mlir` uses tolerances for rounding and edge placement: for the CPU comparison scene, mean absolute channel error at most 1, at most 16 in any 16 × 16 block on average, and at most 0.5% of pixels differing by more than 16 in a channel.

**Cross-domain output.** On a cross-domain-only rutabaga device, 2D commands do not provide a visible display. Without an accelerated renderer the compositor then tries to open a host Wayland window. The host must expose a Wayland socket through the device, capability set 5, blob resources, context initialization and host-visible memory. `guest/render/crossdomain.mlir` uses a query ring and a channel ring to exchange messages and obtain mapped host images. `guest/render/wayland.mlir` binds `wl_compositor` v4, `wl_shm` v1 and `xdg_wm_base` v1. It commits the toplevel without a buffer first, then acknowledges configure before presenting.

Each of three `wl_buffer` images accumulates stale tiles. A present selects the least recently written released image, waiting up to one second for a release, copies what it lacks, then attaches, damages and commits it. It never overwrites a held buffer. If opening the output fails, the compositor logs the failing step and falls back to scanout 0, which need not be visible on that device. `tools/cases/gpu-wayland.sh` and `tools/wayland_peer.py` exercise configure, ping, release and frame contents. The guest does not use a native vendor DRM context or a gfxstream Vulkan encoder.

### 16.3 Vector and text rendering algorithms

`guest/render/path.mlir` stores move, line, quadratic and cubic Bézier and close elements in user space. Subdivision uses Wang's second-difference bound (S. Wang, *Exact Subdivision of Bezier Curves*, 1985), targeting a quarter device pixel with at most 256 steps per curve. Fills implicitly close subpaths and use nonzero winding or even–odd parity. A stroke combines consistently oriented edge rectangles, round joins and round caps. Paint can be a color or an image. `guest/render/raster.mlir` evaluates triangle edges together in vector lanes; discs and rounded corners use distance ramps and one-pixel lines use Wu antialiasing.

`guest/render/glyphoutline.mlir` decodes simple and transformed composite TrueType outlines and rasterizes flattened curves by signed area. `guest/render/textcache.mlir` keeps a bounded, sharded SIEVE cache of outlines keyed by font and glyph, independent of size. `guest/render/glyphrun.mlir` rounds the horizontal pen to quarter pixels. `guest/render/glyphatlas.mlir` keys masks by font, glyph, size and pen phase, separating grayscale, RGB and BGR pages and splitting each format at 32 pixels per em. Shelf packing, local page locks and least-recently-used eviction of unpinned shelves allow masks to stay pinned during composition. An oversized glyph or a page with no usable shelf takes a private temporary mask.

Grayscale is the default. `display.subpixel=rgb` or `display.subpixel=bgr` explicitly supplies the stripe order that virtio-gpu does not report. LCD masks use triple horizontal resolution and FreeType's default five-tap filter. Shaping and paragraph layout are described in §17.4.

`guest/desktop/icon.mlir` parses SVG 2 path data, including relative forms, implicit repetition and elliptical arcs. The SVG endpoint-to-center conversion enlarges insufficient radii and treats a zero radius as a line. Arcs are split into cubic pieces of at most 90°, with control distance factor `4/3 tan(θ/4)`. The Lucide paths use a 24-unit grid and round strokes (`tools/icons.py`, `guest/desktop/LICENSE-Lucide`). A 64-entry LRU cache distinguishes device size and stroke parity; odd widths get a half-pixel offset. A translation group places each icon independently of its cached path.

### 16.4 MLIR to GPU work

`compiler/include/ring0/Render/RenderOps.td` and `compiler/lib/Conversion/LowerLibrary.cpp` define and lower four operations. `render.tile` and `render.blit` invoke CPU kernels. `render.use` derives frame-graph dependencies (§16.6). `render.present` selects scanout 0 and issues a fenced flush if selection succeeded. It returns both status and whether scanout changed: a failed flush need not mean a failed flip. None of these operations translates a CPU raster loop into a GPU shader.

The GPU frame build is a count, scan and fill over commands and glyphs (Blelloch, *Prefix Sums and Their Applications*, 1990). The ordered traversal resolves resources and records drawing jobs and vertex offsets. Workers fill disjoint vertex ranges and private draw lists. Concatenation in range order merges adjacent batches only when pipeline, texture, sampler, clip and pass agree. Sorting by material would change overlapping translucent output. Adaptive filling uses one range for fewer than 1,024 jobs or a parallel width of one, otherwise up to the available width at about 512 jobs per range. `gpu fill <k>` controls the range count; `0` restores adaptive selection.

- **virgl.** `guest/render/virgl.mlir` encodes Gallium state, TGSI shader text, uploads, draws and copies into `SUBMIT_3D`. The host's virglrenderer translates TGSI. The guest creates the state objects and links one vertex shader with thirteen fragment variants per context. Mapped blob buffers alternate for vertices when available; otherwise the stream carries inline writes.
- **Venus.** `guest/render/venus.mlir` serializes Vulkan commands and `guest/render/vnlink.mlir` manages the exchange and mapped reply stream. `guest/render/vkrender.mlir` builds dynamic-rendering pipelines from `guest/render/shaders/compositor.mlir`. `r0-gen spirv` verifies and serializes the `spirv` module, deserializes and re-verifies it, and embeds the words as `@spv_compositor` (`compiler/tools/r0-gen/Spirv.cpp`). `compiler/test/Gen/spirv.mlir` additionally invokes `spirv-val` when available. The typed-column compute path in `guest/render/vkcompute.mlir` shares the exchange implementation but has a separate context, device and fences (§41.4).

Path shaders read tile-local segments from a floating-point texture. Effect groups use a separate color attachment and two alternating blur targets. The passes run before the parent samples them; the blur passes write unblended UNORM values rather than blending into sRGB.

### 16.5 Shared resources and fences

A device resource ID, not a guest pointer, names a surface on the wire. The virtio-gpu driver manages guest backing and DMA mappings for ordinary resources. `gpu_hostmem_alloc` uses a locked first-fit bitmap of 64 KiB granules for mapped blobs. Venus exports host-visible Vulkan memory as dma-bufs, wraps it with `RESOURCE_CREATE_BLOB` and presents with `SET_SCANOUT_BLOB`. Each scanout buffer has a paired `B8G8R8A8_SRGB` attachment; a CPU write to the buffer requires refreshing the attachment before reuse.

The renderer tracks the last-use fence of targets, textures, atlases and vertex buffers. Virgl submissions are asynchronous: rewriting a mapped buffer or reading a target waits for its fence, and an unused texture can be freed only after retirement. Completion order can differ across contexts and rings. The global retired fence cannot pass the oldest outstanding asynchronous fence or the largest observed completion. Venus waits for the queue-ring submission before flipping because scanout reads the dma-buf outside Vulkan queue synchronization. These are device completion fences, not CPU memory fences or timestamps of physical display refresh.

Producer textures survive buffer alternation. A texture drawn through an sRGB attachment contains encoded **linear-premultiplied** channels; an uploaded image contains channels premultiplied **after encoding**. Sampling must distinguish them at partial alpha. A failed producer draw invalidates the affected representation for the next attempt.

**Page flips.** The compositor renders into the back surface, never the current scanout. With a valid front, it copies forward stale regions and draws the new damage. The CPU transfers the changed rectangles to the host; a GPU frame already updated the render target or copied the relevant rectangles into the scanout blob. The scanout and flush then exchange the surface roles. The compositor permits one frame in flight. A mode change rebuilds both surfaces, damage trackers and scenes, preserving command IDs, and repaints at the new size. `gpu reset` also discards the old device context and resources.

**Fullscreen video.** A holder of `compositor_fullscreen` bypasses the display scene, snapshot and copy-forward pass. The pixel path reserves a centered canvas on the back surface with `compositor_fullscreen_begin`, writes using its stride, then commits it. `compositor_fullscreen_image` instead queues a picture for direct drawing into the back target. The letterbox is cleared as needed. A begun frame delays a display change until commit; the next frame waits for the previous flip. Releasing the display waits for the last flip, marks both surfaces stale and damages the whole scene. This is distinct from maximizing a desktop window.

### 16.6 Render graph optimization

`guest/render/frame.mlir` builds a CPU pass graph for the damaged regions. Each intersecting pixel-grid shadow has a full-resolution mask pass, a two-level box downsample and a blur at quarter resolution. Each effect group has a transparent layer pass and an effect pass. Results feed the enclosing group's layer pass or the final tile pass, so nested effects finish inside out.

For a shadow chain, `render.use` declares the resources read and written. Lowering compares SSA identities within a block in program order and emits read-after-write, write-after-read and write-after-write edges between distinct passes. Group dependencies are explicit. `guest/render/rendergraph.mlir` runs level-synchronous Kahn scheduling: a pass's level is the longest dependency chain ending there. Independent passes in one level form a parallel loop; the next level waits for it. The final pass divides tiles into stealable ranges.

`guest/render/scratchalloc.mlir` places transient targets in a common arena, greedily by size over lifetimes from production through the last reader. Nonoverlapping lifetimes can alias; concurrent passes cannot. See Y. O'Donnell, *FrameGraph*, GDC 2017, and Pisarchyk and Lee (2020) on greedy memory placement.

### 16.7 Concrete rendering and spatial structures

**Damage and bins.** `guest/render/dirty.mlir` uses one 64-bit word per tile row. Damage tiles start at 64 × 64 pixels and double in side length until the surface fits within 64 rows and 64 columns. The compositor requests at most 16 disjoint rectangles. Row runs merge according to the cost of additional shaded area versus two tiles per region saved; overlap or the region cap can force a merge. Thus separated changes usually stay separate, but the rectangles can include clean tiles. The raster grid itself stays at 64 pixels.

`guest/render/tilebin.mlir` activates only raster tiles touched by the clipped rectangles. Consecutive chunks of records count intersections per tile, an exclusive scan allocates the ranges, and per-chunk cursors let workers fill them without an append lock. Chunk order preserves draw order. A conservative opaque box can cover a tile's entire active clip: examples are an opaque rectangle, a straight interior band of an opaque rounded rectangle and a fully opaque image. The last such cover eliminates earlier commands and the background fill for that tile. Commands inside clips or effects cannot act as these occluders.

**Path coverage.** Following Vello's coarse rasterizer, workers clip segments to tiles and represent geometry to the left by vertical edges on the left boundary. Even horizontal crossings need that closing edge to preserve winding. A row prefix sum of crossings supplies each tile's initial winding at its top-left corner. Each worker bins a path privately, then reserves disjoint ranges in shared segment and tile arrays. Capacity follows prior demand; a path that does not fit can be rasterized from its full segment list. The CPU accumulates signed area as in font-rs; GPU shaders integrate the same local segments per pixel.

**Span kernels.** A rectangle narrows the canvas clip. Rounded rectangles, circles and triangles multiply their coverage into an 8-bit tile mask. Popping a clip reconstructs the mask from the remaining stack. Opaque full-coverage pixels need no destination read. Eight-lane loops handle spans, image pixels and masks, skipping transparent steps and blending mixed steps over opaque destinations with table gathers. Translucent destinations and tails use scalar blending. `ring0.static` specializes the clip, source and coverage modes outside the inner loops. Image unpremultiplication uses `ceil(2²⁴ / alpha)` for nonzero alpha: a rounded numerator of at most 65,152 keeps the reciprocal error below `1/255`, preserving the integer quotient.

**Desktop geometry.** `guest/desktop/dwindle.mlir` uses a 127-node binary tree for at most 64 leaves. A new window splits the target along its longer dimension; the hint point selects a side. Automatic splits follow the box on relayout unless preserved or toggled explicitly. The first child gets `floor(size × ratio / 65536)` pixels and the other gets the remainder. Recomputing from the root avoids rounding drift. Resizing uses a ceiling division to place the divider, clamped to ratios 0.1–0.9. Gaps apply after partitioning. Directional focus favors the nearest overlapping neighbor beyond the edge, then the longest shared extent.

**Time-series graphs.** `guest/desktop/graph.mlir` edits paths and labels within a fixed clip. A monotonic deque maintains the sliding maximum in amortized constant time. `guest/lib/plot/ticks.mlir` scores zero-based axis labels by simplicity, coverage and density (Talbot, Lin and Hanrahan's extended Wilkinson algorithm), using steps `j × q × 10^z` with `q` drawn from `1, 5, 2, 2.5, 4, 3`. Byte values use powers of 1024 and rates powers of 1000. When samples exceed roughly one point per two logical pixels, Largest-Triangle-Three-Buckets (`guest/lib/plot/lttb.mlir`, Steinarsson 2013) selects points in buckets aligned to absolute sample indices. A pick is fixed once the next bucket's mean is final, so scrolling does not reselect old points. The newest sample remains visible.

### 16.8 Desktop settings, wallpaper and lock password

`guest/desktop/settings.mlir` loads `desktop.settings` before compositor startup. This versioned 256-byte system object in shard 0 of the default store holds the scheme, wallpaper ID, motion preference, dock auto-hide, POSIX time zone and password record. Stored time zone takes precedence over `tz=`, then UTC. A change commits the whole record before applying it and notifying listeners. A failed write leaves the live settings unchanged.

An absent or invalid record (wrong size, version or invalid values) selects defaults. A store error reading an existing record is different: ordinary settings temporarily read as defaults, but password reads and writes to any setting return the error. Access retries the read rather than overwriting unknown state. `guest/apps/cmd_settings.mlir` exposes `theme`, `wallpaper`, `tz`, `motion` and `passwd`.

Wallpaper ID 0 selects *Still Water*. `guest/desktop/wallpaper.mlir` computes a perspective water height field in parallel at quarter dimensions, interpolates it bilinearly and maps heights through the scheme's ground and raised colors. An R2 ordered dither (Roberts, 2018) quantizes the low-contrast ramps using the same threshold for all channels. A user wallpaper is a stored image, decoded and scaled to cover with the separable Lanczos-3 filter in `guest/media/lanczos.mlir`. A resize requires decoding it again; a scheme change retints the frost without decoding the user image.

`passwd` reads two entries without echo and rejects empty or mismatched entries. `passwd -d` removes the password. `guest/desktop/lock.mlir` stores an Argon2id PHC string with a fresh 16-byte salt and 32-byte tag. New records use RFC 9106's second recommended parameters (64 MiB, three passes, four lanes). Verification uses the stored parameters, compares tags in constant time and wipes temporary secret data. The lock governs desktop input, not serial access or store encryption.

## 17 Shell, input, text and interactive work

### 17.1 Shell execution

`guest/apps/shell.mlir` runs one command line at a time per session. The serial console has an input task and an editor; each shell window has its own editor and a plain-text output pipe. Script sessions run programmatic lines without keys, history or an editor. A session owns its job numbers, foreground job, input queue and output sink. Sessions can run concurrently and use the same system services.

`guest/apps/shellpipe.mlir` recognizes up to eight stages of 16 words each, including the command name. Spaces and tabs separate words, `|` starts a stage and a trailing `&` backgrounds the line. Single quotes are literal. Double quotes allow escaped quotes and backslashes; an unquoted backslash quotes the next byte. Quoted and unquoted fragments can form one word. This is a command grammar, not a POSIX shell interpreter.

`r0-gen mph` builds a minimal perfect hash, help table and usage strings from `guest/apps/commands.txt`. Commands are linked functions taking a stage context and returning a status, not executables loaded into new processes. All commands are resolved before any stage starts. An unknown name can produce a suggestion when its Levenshtein distance is below the word length and at most `max(2, length / 3)`. An argument beyond the stage's last word reads as empty and does not parse as a number. The shell's error formatter reports Linux errno names.

Tab completes the word before the cursor. `guest/apps/shcomplete.mlir` searches the registry in command position, the session's jobs for a `%` prefix elsewhere, and otherwise the default store's hexadecimal object IDs. The typed prefix bounds the object query to one range per possible ID length. A separate task streams matches through a record pipe. The console stops after 100 matches; it inserts one result plus a space or the common prefix. The window handles the same stream differently (§17.6.4).

### 17.2 Native pipelines and jobs

`guest/layout/pipe.mlir` defines line records, text fragments, integers, object IDs and byte spans `(id, offset, length)`. Objects are not converted to text merely to cross a stage boundary. For example, `obj ls | grep 0x | obj read | wc -l` filters the printed representation of each reference but passes the selected **reference** to `obj read`. That stage emits spans; `wc -l` emits an integer. At a text sink an integer becomes decimal, an object becomes `0x<id> <size> bytes` using its current size, and a span is read from the store and terminated with a newline if needed.

**Execution and backpressure.** Each stage or fused group runs in an interactive-class task. Adjacent `grep`, `head` and `wc` transforms in `guest/apps/cmd_text.mlir` pass records by direct call. `head` can stop the producer early. Other boundaries use 4 KiB record pipes (`guest/sync/pipe.mlir`): closing output delivers end of stream, closing input gives the writer `-EPIPE`. The last stage supplies the normal pipeline status.

On an object span, `grep` and `wc` work in 1 MiB windows. The line reader handles partial boundary lines. For complete lines, `grep` divides work into roughly 256 KiB chunks cut at newlines and emits results in input order. Literal search uses Two-Way, `-E` uses the regex engine and `-F` uses Aho–Corasick for multiple strings. `wc` counts newlines and word starts, with words defined as runs of nonblank bytes. The parallel span cases are in `guest/test/apps/spanpar_test.mlir`.

`obj create [--as image|audio|video] -` consumes records as bytes, preserving object and span contents. `guest/apps/cmd_objp.mlir` creates the object from the first 1 MiB window and appends subsequent windows. After installing window `k`, it takes a durability ticket and waits for window `k−1`. At most two windows can be installed but not yet durable; a slow commit stops input consumption and backpressures the pipeline. The command replies after the last window is durable (§34.4).

**Job control.** `guest/apps/shjob.mlir` provides 16 job slots per session. `jobs` lists them and `jobs -l` includes tasks and stages. `fg` and `bg` run in the session task because they change which job it waits for. The default job, also named by `%`, `%%` or `%+`, is the newest unfinished one. A trailing `&` starts a background job without changing its scheduling class.

- Ctrl+Z stops the foreground job and returns status 148 to the session. Stages cooperate at gates when reading or emitting records, sleeping or reading keys. A computation or device operation can run until its next gate.
- Ctrl+C cancels the foreground job; `kill %n` cancels a named job in that session. Cancellation wakes blocked readers, writers and stopped or sleeping tasks. Pending stages do not start their commands. Running operations finish using their buffers before the job is joined and freed. A canceled job returns 130.
- A foreground stage may read a secret without echo. Background output carries a `[n]` prefix. Completion notices appear immediately on a pipe sink and before the next console prompt. During console editing and foreground execution, `guest/io/serial.mlir` holds kernel and background log records until the prompt, subject to an 8 KiB holding buffer.

**Editing and history.** The serial VT parser and window key handlers drive the same structured actions in `guest/apps/lineedit.mlir`. The line is a piece table (`guest/lib/container/piecetab.mlir`) of at most 65,535 bytes. Typing extends an insertion, recalled entries can be referenced directly, and exceeding 64 pieces compacts the line. Editing units are described in §17.4.

`guest/apps/shhist.mlir` maintains separate store objects for console and window history. Each interactive session loads a 32-line recall ring at startup; later edits to another window's ring are not imported live. New nonempty lines other than consecutive duplicates are appended before execution. The 32 KiB compaction threshold retains the newest entries, targeting half that size. `history` reads the session kind's shared object or the local ring without a store. Script sessions keep no history.

### 17.3 Input and event handling

`guest/virtio/vinputio.mlir` feeds per-device evdev frames to `guest/io/uidev.mlir`. A frame collects up to 32 changes through `EV_SYN/SYN_REPORT`. Each device tracks keys and buttons, absolute axis values and relative totals. Duplicate transitions and device repeats of held keys are suppressed. After `SYN_DROPPED` or frame overflow, the receiver discards through the next report and releases held keys and buttons: virtio-input offers no query to reconstruct the lost state.

`guest/io/ui.mlir` combines keyboards and pointers into one seat. Modifiers reflect all keyboards; Caps Lock and Num Lock toggle on presses and update keyboard LEDs. `guest/io/uikeymap.mlir` maps US evdev keys, including the ISO key and keypad, and provides case-insensitive keysym names for bindings. Num Lock XOR Shift selects keypad digits versus navigation. AltGr dead keys compose grave, acute, circumflex, tilde and diaeresis with supported letters. Noncomposing text receives the spacing accent first. Software repeat begins after 600 ms and runs at 25 Hz for the most recent eligible key until release, another press or a focus change.

The focused target receives key, optional UTF-8 text, pointer, button and wheel events. Target 0 is the console, initially focused. Its text enters the same ordered 256-byte queue as serial input (`guest/io/input.mlir`). A keyboard UTF-8 sequence enters whole or is dropped and counted. A full queue instead pauses serial reception until space returns. Other targets each have a 64-event queue; a full queue counts refused events. Adjacent unread motions merge positions and sum deltas, wheel events sum, and `ui_wake` coalesces requests to check client state.

All pointers share display coordinates. Relative motion is clamped; absolute coordinates are scaled from the device range. A separate 64-sample history preserves timestamped movement and button transitions before queue coalescing. Presses of the same button within 400 ms and five pixels continue a click sequence. `ui_gesture` estimates release velocity by least squares over the last 100 ms, following Android's VelocityTracker. `input watch` exposes events and gesture data.

**System events.** `guest/core/evbus.mlir` is a broadcast ring of 256 events, each with kind, sequence, monotonic time, two arguments and up to 136 bytes of UTF-8 text. Producers, including interrupt handlers, reserve sequence numbers with compare-and-swap and publish under a per-slot sequence word (Disruptor and Vyukov's per-cell sequence scheme). If a writer still owns the slot from the previous lap, posting fails with `-EAGAIN` and is counted. Subscribers have independent cursors and wait objects; a lagging reader learns how many records were overwritten. Device, PCI hot-plug, display, link, address, time synchronization, storage, volume and shell events share this ring (`guest/layout/evbus.mlir`).

**Notifications.** `guest/desktop/notify.mlir` maps selected events into a 16-entry store with IDs, source, urgency, title, body and expiry. Device and storage events can accumulate counts; display and network updates replace the group's current notice. The first DHCP lease and routine renewals are silent. A damaged store copy is a normal notice; a failed read with no intact copy is critical. Volume goes to the OSD. Shell notices from `notify [-u low|normal|critical] <title> [body]` use GCRA rate limiting at one per second with a burst of four; excess notices replace the newest or are counted as dropped.

Replacement retains the ID and restarts expiry. Noncritical notices default to five seconds, with zero timeout meaning no expiry. Critical notices do not expire. At capacity the oldest entry of the lowest urgency is evicted. One continuation waits for the earliest expiry, with no deadline when nothing expires.

### 17.4 Text correctness and performance

**Unicode.** `guest/lib/text/utf8codec.mlir` supplies forward and backward decoding, replacing each maximal ill-formed subpart with U+FFFD. Protocol consumers can instead require `utf8_valid`. `tools/ucd_fetch.sh` pins Unicode 18.0.0 inputs in `guest/lib/text/ucd/`. `r0-gen ucd` deduplicates blocks in a three-stage lookup table; each 64-bit record packs category, bidi class, break properties, East Asian width, joining type, bracket type, Indic conjunct class, extended pictographic status, combining class and script. Separate tables cover mirroring, bracket pairs, simple case folding, canonical decomposition and primary composition; Hangul decomposition is algorithmic.

`guest/lib/text/segment.mlir`, `guest/lib/text/linebreak.mlir` and `guest/lib/text/bidi.mlir` implement UAX #29 grapheme and word boundaries, UAX #14 line break opportunities and UAX #9 paragraph levels and visual order, including isolates and brackets. The fixtures in `guest/test/lib/text/` cover GraphemeBreakTest, WordBreakTest, LineBreakTest, the canonical NFD and NFC forms of NormalizationTest (UAX #15), and a pinned **subset** of BidiCharacterTest. [D33]

**Fonts and shaping.** `guest/render/font.mlir` selects Geist Regular, Geist SemiBold or Geist Mono for `FACE_SANS`, `FACE_SANS_SEMIBOLD` and `FACE_MONO`. Fallback proceeds through subsets of Noto Sans, Hebrew, Arabic UI, Coptic, Math and CJK SC, matching weight where available. These are embedded subsets, not full Unicode coverage. `tools/font_subset.sh` prepares them; licenses accompany the fonts in `guest/render/fonts/`.

`guest/render/shaper.mlir` selects a font per grapheme cluster. Common and Inherited characters can stay with the previous font when it covers them. Shaping accounts for script, direction, language, mirroring and the font's actual mappings. For example, a base and combining mark may recompose to one available glyph, while a missing precomposed letter can decompose to a base and positioned mark. The shaper reorders marks, handles fallback spaces and mark placement, applies Arabic joining and shapes Hangul jamo, syllables and tone marks.

`guest/render/otlayout.mlir` selects lookups by script, language system and feature stage. It applies GSUB types 1–7 and GPOS types 1, 2 and 4–9, not reverse chaining substitution or cursive attachment. Plans cache coverage digests to reject impossible matches cheaply. Contextual nesting, substitutions and run growth are bounded. `guest/test/render/shape_corpus_test.mlir` compares glyphs, clusters and positioning with HarfBuzz 11.3.2 for the corpus generated by `tools/shape_corpus.py`. The bounded shaped-run cache includes face, size, text, script, direction and language, plus joining context on either side where edge forms depend on it.

**Layout and editing.** `guest/render/textlayout.mlir` resolves bidi and script runs by paragraph, fits lines greedily at break opportunities and computes visual order per line. Immutable layouts can reuse paragraphs unaffected by an edit. Glyph clusters map visual runs back to UTF-8 byte offsets. `text_layout_caret` uses the grapheme's leading edge or the logically last run's trailing edge at line end. Ligatures divide their advance among graphemes; `text_layout_hit` chooses an edge according to the hit half. Selection rectangles come from the same layout. `text_measure` returns single-line metrics; `text_ellipsize` cuts at grapheme boundaries and checks the shaped text with U+2026. `scene_text_layout` lends the scene owner's current layout; replacing the text invalidates that borrow.

Shell cursor motion, Backspace and Delete operate on extended grapheme clusters, including combining sequences, emoji sequences and flags. Word movement uses segments containing letters, digits or ideographs. The serial editor tracks display columns rather than UTF-8 byte counts; the window uses the visual caret and hit-test geometry.

### 17.5 Presentation scheduling

The interactive present loop in `guest/render/compositor.mlir` sleeps until requested. On a 60 Hz grid of absolute deadlines, an idle interval that has not yet presented can serve its first request immediately. Otherwise edits and damage merge until the next tick. A late frame skips missed ticks instead of presenting a burst. No damage means no scene flip. Animations request subsequent ticks until they finish. CPU frame work in `guest/render/frame.mlir` is split into stealable ranges. Hardware cursor motion uses the latest position once per tick and does not itself damage the scene.

`compositor_report(tag)` requests `tag: presented WxH sha256 <hex>` for a settled display. It captures producer commit counts and waits for the shown surfaces to latch them, for pending wallpaper work and animation to finish, and for transient content and fullscreen ownership to clear. A clean frame can reuse the last successful presentation. GPU pixels are read back for the digest; the hardware cursor is separate.

**Viewing without the desktop.** `guest/media/view.mlir` fits `view <id>` to the display and uses `screen_show`. On the CPU path a child task decodes while the command can present newly completed rows at most once per frame. A scaled JPEG can report up to 16 decode bands; other images decode whole and scaling can report 32-row bands. Cancellation skips outstanding bands and leaves completed rows visible. `guest/media/imgcache.mlir` indexes completed fits by an XXH64 content key and fitted size in a lock-free hash set with FIFO eviction and a 32 MiB pixel budget. A supported planar JPEG with GPU conversion instead keeps source planes and bypasses partial presentation and this cache. The desktop viewer follows §17.6.1.

### 17.6 Desktop

`guest/core/kernel.mlir` loads settings and starts the compositor, wallpaper, statistics and notifications before `desktop_boot`. With a running compositor and unless `desktop=off` is set, it then starts the launcher, viewer, greeter, monitor, shell window and chrome. `desktop_ready` requests the settled `desktop` report. Disabling the desktop does **not** disable the compositor or serial shell. `desktop.time=<unix seconds>` freezes the desktop clock for reproducible views. See [the design guide](DESIGN.md) and [product brief](PRODUCT.md) for visual conventions and scope.

**Input ownership.** `guest/desktop/desktop.mlir` focuses a UI target and routes events in one interactive task. Bindings match normalized modifiers, ignoring lock state. A consumed press also consumes its text and release. During a grab or while locked only `DESK_BIND_ALWAYS` bindings run. Other input goes to the grabber or, when unlocked, the focused window. `desk_lock` replaces the current grab atomically; the displaced client receives focus loss before listeners hear about the lock.

Pointer routing honors an active Super-drag, an explicit grab, then the topmost eligible chrome region or window. The first button press retains the target until release. Target changes generate leave and enter; clients receive local coordinates. Clicking focuses a window and raises a floating one. Super+left drag moves a floating window; Super+right drag resizes it. Other tasks update shared state under the hub lock and post a coalesced wake. Client callbacks run in the hub task outside the lock, followed by listeners for workspace, focus, window, display, scheme, lock and app changes.

**Window management.** `guest/desktop/wm.mlir` maintains nine workspaces. Each contains a dwindle tree (§16.7), floating windows in raise order and at most one fullscreen window covering even the bar. Tiling excludes the bar and leaves six logical pixels between windows and twelve at the work area edges. Normal windows have a 12-pixel corner radius and a two-pixel inside border; focus changes its color. Floating windows add a shadow.

A client supplies a producer surface at the requested size and scale. `desk_window_content` can add one centered image or surface layer inside the border. It scales down to fit without enlargement and follows window visibility and motion. `DESK_WIN_CONTENT` delays opening until attachment. Windows open from 92% size over 180 ms and close toward 96% over 150 ms. Reflow animates cached layers over 200 ms, asking for a replacement surface once on landing. A failed resize retains the old surface; a failed initial size closes the window. Switching workspaces slides both sets of layers horizontally over 220 ms. Drags and display changes place layers immediately. Closing a focused tiled window favors the neighbor now under its center; closing a floating one favors recent focus history.

| With Super held | Action |
| --- | --- |
| Return, Space, M, L, D | Open a shell, open the launcher, open or focus Monitor, lock, toggle the dock |
| Q, F, V, T | Close, toggle fullscreen, toggle floating, toggle split direction |
| Arrows, Tab | Focus geometrically or cycle to the next window |
| Shift+arrows, Ctrl+arrows | Move the window or adjust an edge by 32 logical pixels |
| 1–9, Shift+1–9 | Switch workspace or move the focused window there and follow it |

#### 17.6.1 Launcher and image viewer

`guest/desktop/launcherui.mlir` opens a frosted 640-logical-pixel panel with its top at 22% of display height. The panel animates from 96% size over 150 ms. The grab queues input to a launcher task. The query editor shows up to nine results with matching label runs emphasized, details and a synopsis. An empty query lists up to five recent uses. Arrows, Tab, Shift+Tab, the wheel and hover change selection. Enter or a click runs it; Escape or a click outside closes the panel.

`guest/desktop/launcher.mlir` indexes command help in registry order, registered actions and desktop apps. It searches labels before synopses, also considering recent command lines. A query extending the previous one can rescore just the prior matches. A query containing both a space and nonspace text also offers the literal line, first if its first word names a command. Ties after match tier and boosted score favor shorter labels, then index order.

The 32 most recently used entries persist in `launcher.recent` when a store is available. Following zoxide, a use adds one to rank. The time multiplier is 4 within an hour, 2 within a day, 1/2 within a week and 1/4 thereafter. Each bit of the resulting score adds two points to the fuzzy match. Above 1,000 total rank the model rescales ranks by `900 / sum` and discards sub-unit entries except the one just used.

A command requiring an argument completes into the query instead of immediately running. Otherwise commands and lines use the shell window's runner, apps use `desk_app_launch`, and actions invoke their registered functions. Actions include scheme, motion, lock, shutdown and reboot. A failed launch leaves the overlay open with a reason; success records the use and closes it.

`view <id>` and a completed `resize` open a floating image window while the desktop runs (`guest/desktop/viewer.mlir`, `guest/desktop/viewerwin.mlir`). The viewer keeps its own decoded source, initially fitting within 80% of the work area without enlarging. The window task computes an area-averaged fit once per box size, or lets the GPU scale an eligible planar JPEG. The image layer holds the fit, source or panned crop; the window surface supplies the backdrop. Press `f` to fit, `1` for actual size, arrows to pan and Escape or `q` to close. The wheel switches zoom about the pointer. The first content requests a `viewer` presentation report.

#### 17.6.2 Lock screen and boot greeter

`guest/desktop/lock.mlir` takes the desktop lock and grab before building the greeter. `lock_start` waits for the first show, so the normal settled `desktop` report includes the greeter. A full-display frosted layer holds the clock, date and hint; a second layer holds the field. A failed layer build leaves input locked and retries every second. Display or scheme changes replace the surfaces, keeping the old cover while rebuilding.

The clock uses the settings time zone, shows `--:--` without wall time and schedules minute boundaries only while visible and unfrozen. The field shows at most 32 dots. Backspace removes a code point, Escape clears and Return submits. With no password, Return unlocks. Otherwise the lock task checks the record described in §16.8. A mismatch clears the entry and shakes the field; an unreadable record shows `Unlock failed` and leaves the desktop locked. Success releases the grab and fades the layers out over 150 ms. Super+L or `lock_now()` locks again. `lock_state` exposes visibility, hint, entered count, timer, held surfaces and whether the view has settled.

#### 17.6.3 System monitor

`guest/desktop/monitor.mlir` opens one tiled Monitor window or focuses the existing one. The header shows uptime. CPU, memory, network receive/send and default store cards use two columns when two 320-logical-pixel cards fit. If graphs cannot retain 64 logical pixels of height, cards disappear from the end of that list. CPU adds per-CPU traces when space permits. CPU, memory and store graphs warn while the newest value is above 90%. Arrows and Tab move the card focus ring.

Each graph covers up to 300 one-second samples (§16.7). Available metrics history seeds CPU, memory and network; store and per-CPU traces start with live samples. The monitor subscribes to `guest/desktop/sysstat.mlir` only while open on the current workspace and unlocked. Showing it again reloads history. The hub builds and commits the initial view at each size, then transfers scene ownership to the monitor task for incremental updates. The first view requests a `monitor` report. The statistics sampler parks when it has no subscribers.

#### 17.6.4 Shell window

`guest/desktop/shellwin.mlir` is a native text view, not a terminal emulator. Each window has a window session, a view task, a line and completion runner, and a reader for the output pipe. `shellwin_open_line` can start a window with a submitted line, as used by the launcher. The view shows command blocks with an `r0>` gutter, output, muted job notices and an `exit <status>` line for nonzero status. The runner waits for the reader to consume written bytes before posting status. Control bytes do not address a terminal cursor; tabs advance to eight-byte stops.

Scrollback holds at most 256 KiB and 4,096 indexed lines, evicting the oldest on either limit. Long output continues at a UTF-8 boundary within 2,048 bytes. A rotating pool of visible rows plus two reuses text, gutter and status commands. `scene_text_layout` provides wrapping heights and caret geometry. The scroll anchor records a line and pixel offset; the view follows new output only at the end. Bursts can coalesce while a previous commit awaits latching.

- Return submits. Up and Down recall history; arrows, Home, End, Backspace, Delete, Ctrl+arrows and Ctrl+A/E/U/W edit. Tab reads the complete candidate stream for the common prefix and lists up to 32 candidates within 1 KiB. Repeated Tab cycles; editing or Escape dismisses the list.
- During a command, text, Return and Backspace feed its reads without a new prompt. Ctrl+C interrupts and Ctrl+Z stops. Unread window input is discarded at line end. Closing ends the session, cancels its jobs, drains output and releases the views.
- Page Up/Down scroll by page, Shift+Up/Down by row and Shift+Home/End to the limits. The wheel scrolls three rows per detent. Ctrl+L clears the view, not the history. Typing returns to the end.
- Drag to select; Ctrl+Shift+C copies and Ctrl+Shift+V pastes. Control bytes become spaces when pasting into the editor. A running job can receive pasted input directly.

`guest/desktop/clipboard.mlir` keeps one immutable, reference-counted text selection of at most 1 MiB. `clip_set` copies at selection time so text survives its originating window; zero length clears it. `clip_len` reports length. `clip_get` returns `-ENODATA` for no selection and `-EMSGSIZE` for insufficient space.

#### 17.6.5 Chrome: bar, dock, notification cards, OSD

`guest/desktop/chrome.mlir` runs one interactive task for four components. Callbacks record changes and wake the task rather than drawing in the caller. A single timer tracks the earliest pending minute boundary, tooltip delay or volume hold. Geometry and timing come from `guest/layout/theme.mlir`.

- **Bar** (`guest/desktop/bar.mlir`). Nine clickable workspace indicators, the focused title and right-aligned status fields share a frosted top strip. The ellipsized title uses at most 40% of the width and must clear both side groups. CPU, network, mounted-store use, volume and time occupy reserved boxes; unchanged text and color require no commit. The bar subscribes to statistics while unlocked. CPU warns at 90% for five consecutive samples; store use warns at 90% and becomes critical at 98%. A previously active link going down gets a critical icon.
- **Dock** (`guest/desktop/dock.mlir`). The bottom overlay reserves no work area. Tiles show registered apps, with dots for running and focused apps. Hover lifts an icon and shows a tooltip after 400 ms. Clicking focuses the app's last focused window or launches it. With auto-hide on, a two-pixel bottom edge reveals the dock; leaving both regions hides it. The slide lasts 180 ms.
- **Cards** (`guest/desktop/cards.mlir`). The four newest notifications appear below the bar at the right, newest first. A card shows source, title, time and body, with a leading stripe for critical notices. It slides 24 logical pixels and fades over 200 ms. Updates replace the content surface; a click dismisses the notice.
- **Volume OSD** (`guest/desktop/osd.mlir`). Volume bindings work during grabs and while locked, stepping by five or toggling mute. `EV_VOLUME` changes from other sources also show the level. The 200-pixel square is centered at 75% of display height. It fades over 120 ms and holds for 1.5 seconds after the last change.

## 18 Audio, video and media pipelines

### 18.1 Audio graph

The boot chime and `play` share a deadline player and sink, but use **different graphs**. `guest/media/audio.sdf` describes the chime graph. `r0-gen sdf` compiles each mono or stereo clip mode into a straight-line schedule and scratch plan for 20 ms of stereo S16 output at 48 kHz (§§42.1–42.2). `guest/media/mediasched.mlir` supplies the kernels and graph state. A period mixes 960 tone samples with a gained 22,050 Hz clip resampled in three blocks of 320 output frames. Each clip firing supplies exactly the input needed, at most 148 frames per channel; its edge empties after consumption.

Gain fuses with mixing. In mono mode the final upmix fuses with conversion to S16; in stereo mode the tone is upmixed first and the limiter fuses with conversion. Both modes apply an eighth-order 30 Hz Butterworth high-pass and a −1 dBFS limiter with 96 frames of lookahead and a 50 ms release. `audio_graph_latency` reports the two milliseconds of lookahead, not the device queue delay. `audio_graph_set_clip` prepares a replacement outside the period and swaps it at a boundary. For the same material in another channel layout, the carry option transfers position, resampler phase and history, filter state and limiter delay and gain. With sound available the two-second boot chime switches from mono to a panned stereo clip after one second.

**Stored playback.** `guest/media/source.mlir` uses an I/O task feeding an interleaved S16 single-producer/single-consumer ring sized for about 500 ms, rounded to whole decode units. WAVE and AIFF use incremental reads. **FLAC retains the entire coded object** and decodes blocks into the ring; it does not allocate the whole decoded track. Playback starts after half a ring of pre-roll or end of input. The deadline callback copies available samples and wakes the producer; starvation before end of stream produces counted silence. Whole-clip preparation in `guest/media/audio.mlir` separately supports parallel IMA ADPCM block and G.711 chunk decoding and in-place widening from S16 to f32.

`play` can apply Butterworth high- and low-pass filters (`--hp`, `--lp`, `--order` 1–8, default 2) and `--fir <taps-id>` at source rate. The chain maps channels, resamples as needed and feeds the sink. Unfiltered playback requests the source rate and channel count with S16. An exact grant passes decoded S16 frames directly from the ring to device periods, bypassing DSP. This is passthrough of the ring samples, not preservation of source precision above 16 bits.

**Sink and volume.** `guest/media/sink.mlir` negotiates against virtio-sound PCM information. Per stream it prefers the requested rate, then the lowest available rate above it, then the highest supported rate. It clamps channel count to the stream range and uses a supported requested format or, in order, FLOAT, S32, S24, S16. Exact matches score four for rate, two for channels and one for format, with lowest stream ID breaking ties. General DSP uses interleaved f32 at nominal full scale ±1. Conversion to the device format occurs at the sink; integer results round half away from zero and saturate. The system SDF kernels instead write S16 directly. [D45]

`volume [0-100|mute|unmute]` controls the software master gain (`guest/media/volume.mlir`, `guest/virtio/snd.mlir`). The cubic law `(v / 100)³` follows PulseAudio. Mute preserves the level. Gain ramps linearly per frame over 10 ms during the existing copy into device buffers. At unity with no ramp the copy is bit-preserving. Changes publish `EV_VOLUME` (§17.3).

### 18.2 Resampling and signal processing

**Resampling.** `guest/media/audio.mlir` uses bandlimited interpolation (Smith and Gossett, ICASSP 1984). Each normalized phase of a Kaiser-windowed sinc table is built in parallel. Each output interpolates the two neighboring phase responses. SpeexDSP-inspired quality levels 0–10 range from 4 to 64 zero crossings per side, 16 to 512 phases, 0.80 to 0.96 of the lower Nyquist rate and Kaiser beta 4.5 to 13. Level −1 uses linear interpolation. Interleaved history is padded to 1, 2, 4 or 8 channels per vector group. With reduced nominal rate ratio `L/M`, the position uses integer units of `1/(L × 2²⁰)` input frames. [D34]

`au_resampler_need` reports the input required for a requested output count. `au_resampler_set_ratio` changes the ratio at a block boundary without resetting phase. The allowed range is half to twice the creation ratio, with the lower bound also constrained by the filter cutoff. `au_resampler_carry` transfers phase and history across a channel-layout change.

**FIR.** The direct kernel uses `compiler/transforms/audio.mlir` to vectorize across outputs while preserving the tap order per output. Starting at 256 taps, `guest/media/convolve.mlir` keeps the first `B` taps direct and computes the tail by uniformly partitioned overlap-save with a frequency-domain delay line. A forward and inverse real FFT of length `2B` per block use the plans in `guest/lib/math/fft.mlir`. The direct head covers the tail's block delay (Gardner, JAES 1995; Wefers, 2015). The block model minimizes `B + 4 × taps / B`, near `2√taps`.

For sparse echoes or delays, construction compares the dense cost with `2.30 × nonzero taps + 10.19` in direct-tap units, subject to the sparse span limit. `guest/media/sparsefir.mlir` assembles reversed nonzero taps as a compressed vector. `ring0-sparsify` lowers the correlation to a loop over stored taps per output sample.

**IIR.** `guest/media/iir.mlir` supports Butterworth and Chebyshev type I low- and high-pass designs of orders 1–8. Prewarping and the bilinear transform produce second-order sections plus a first-order section for an odd order. Serial execution uses transposed direct form II. Block execution uses the state-space identities `y = xH + sO` and `s_next = sA^L + xE` (Burrus, 1972; Nehab et al., SIGGRAPH Asia 2011). One GEMM computes zero-state outputs and state contributions for all blocks and channels. Only the block-to-block state recurrence is sequential, in f64. A second GEMM adds the initial-state responses (`compiler/transforms/gemm.mlir`).

`au_iir_new` can force serial execution, specify a block length or request runtime planning. The latter compares alternating trials of both forms and revisits the choice after 1,024 calls or a cost drift above 25%. The system graph explicitly uses 40-frame blocks. `guest/media/limiter.mlir` tracks the linked peak with a monotonic deque, applies immediate attack and exponential release, and averages gain over the lookahead window.

**Device drift.** For the system graph, `guest/media/drift.mlir` and `guest/media/mediasched.mlir` estimate actual device rate from the lower envelope of completion times. The player multiplies the nominal clip conversion ratio by the estimated relative rate (limited to ±1,000 ppm) and a proportional correction for clip position error over ten seconds (±500 ppm). The new ratio takes effect without a phase jump (§42.3). Network clips use the separate sender estimate in §18.4.

### 18.3 Video and image processing

`guest/apps/cmd_media.mlir`, `guest/apps/cmd_encode.mlir` and `guest/apps/cmd_video.mlir` expose distinct operations. Recognizing a header with `media <id>` does not imply that `view`, `play` or `video` can decode it. Codecs are in `guest/media/codec/`.

| Operation | Supported content |
| --- | --- |
| `view`, `resize` | PNG, GIF, 8-bit Huffman JPEG (baseline, extended sequential and progressive), BMP, QOI, lossless WebP, binary PGM/PPM and TGA. Viewing composites alpha over black. |
| `play` | WAVE integer PCM, G.711 A-law and μ-law, IMA ADPCM, AIFF PCM, FLAC; also RTP L16 over UDP. |
| `video` | Motion JPEG in RIFF AVI 1.0 with optional 8- or 16-bit PCM, animated GIF, MPEG-1 elementary or system video streams, and r0mv tracks using these video codecs. |
| `encode` | PNG, baseline JPEG, GIF, QOI, BMP, PCM WAVE, G.711 WAVE, IMA ADPCM WAVE and FLAC. Several image IDs can form an animated GIF. |
| Inspection without playback | Lossy WebP, Ogg/Opus, ID3v2, MPEG audio, AAC/ADTS, MPEG-TS, MIDI, MP4 and AVIF. Parsers can examine structure such as packet framing, MIDI tracks, transport PIDs and AAC configuration without decoding the media. |

**JPEG.** `guest/media/codec/jpeg.mlir` accepts grayscale, Y′CbCr, RGB, CMYK and YCCK configurations. Lossless, hierarchical, arithmetic-coded and 12-bit JPEG are outside this decoder. Entropy scheduling depends on the stream:

1. A sequential all-component scan with restarts can split at independent intervals. With `ri` units per interval, aligned band starts occur every `ri / gcd(ri, units per row)` unit rows. Each band can decode through reconstruction without storing the full coefficient image.
2. Without restarts, sufficiently large sequential scans can speculate from guessed block boundaries in segments of at least 64 KiB. Huffman self-synchronization, ordered reconciliation and prefix sums of DC differences recover the true coefficients. Failure to synchronize returns the scan to serial decoding (Klein and Wiseman, 2003; Weissenberger and Schmidt, ICPP 2018).
3. For progressive scans, each start of scan snapshots the tables, restart interval and header. A scan depends on earlier scans sharing a component and overlapping its spectral band. Batches of up to 64 scans decode in ready waves, limited by parallel width, ready scans and roughly one task per KiB of coded data. Width one or less than two KiB remaining at the initial scan selects in-order decoding.

Reconstruction uses disjoint MCU-row bands, limited by requested or available width, 64 tasks and roughly 65,536 output pixels per task. `guest/media/pixkern.mlir` and `guest/media/yuv.mlir` provide vector integer IDCT, chroma upsampling and conversion. `jpeg_decode_scaled` streams converted rows into the area scaler (`guest/media/scale.mlir`) without a full-size RGB intermediate. `jpeg_decode_ycbcr` instead copies eligible reconstructed planes into an image for GPU conversion. Unsupported planar layouts take the normal pixel path.

**Video codecs.** `guest/media/avi.mlir` accepts relative and absolute `idx1` offsets or scans `movi` without an index. A Motion JPEG frame missing its Huffman definitions can use T.81 Annex K.3 tables. GIF frames are individually LZW-coded; composition applies local palettes, transparency, delays and disposal modes 0–3, including restoring a saved region. Only the canvas update must follow frame order.

`guest/media/codec/mpeg1v.mlir` handles I, P, B and D pictures from an elementary stream or the first video stream of an MPEG-1 system stream. The decoder retains the stream. Variable-length tables, dequantization and mismatch control feed a two-pass vector floating-point IDCT, half-pel motion compensation and limited-range BT.601 conversion of 4:2:0 samples. Pictures of at least 96 macroblocks can divide independent slices into byte-balanced groups. Five buffers hold two references and up to three additional pictures. Consecutive B pictures sharing completed references can decode concurrently; `m1v_next` supplies pictures in display order. `test_m1v_parallel_slices` and `test_m1v_bbatch` compare the parallel and sequential results.

**Track index and remux.** `guest/media/player.mlir` records offsets, sizes, times, decode-start keys and key/reference/droppable flags. AVI uses its chunk index, GIF requires a walk and MPEG-1 keeps the elementary stream and picture start positions. `video remux <id>` stores the coded units in a new object without transcoding. `guest/media/r0mv.mlir` defines a little-endian 96-byte header, codec-private bytes, 32-byte index entries for video and PCM, then units interleaved by timestamp. Units up to 64 KiB do not straddle a 64 KiB boundary; larger units start on one. The front index supports binary search by time. GIF keeps the screen header and LZW units. MPEG-1 units stay in **coding order**, with times derived from coded index and period, so concatenating the private prefix and units reconstructs the elementary stream. The decoder still performs display reordering.

**Encoding and resizing.** `guest/lib/compress/deflate_enc.mlir` uses stored blocks at level 0 and greedy or lazy hash-chain parsing at levels 1–9. Lazy matching can switch to an additional five-byte hash to narrow long candidate chains. The encoder compares stored, fixed and dynamic block sizes. `guest/lib/compress/huffcode.mlir` first merges two ordered queues and uses package-merge only when the resulting tree exceeds the code-length limit. The PNG encoder chooses an exact 8-bit grayscale or truecolor representation with alpha when needed. It packs rows into rolling buffers and scores filters with SIMD using absolute signed residuals. The same segment task filters, compresses and computes the checksum. Independent segments of roughly 256 KiB use the `mARK` restart extension and one IDAT per segment. `guest/media/resize.mlir` uses the same writer: bounded child tasks scale, filter and deflate tiles, then append them in order. Without the desktop a display can preview completed tiles; with it the finished PNG opens in the viewer.

Baseline JPEG fuses T.871 color conversion and 4:2:0 or 4:4:4 sampling in MCU tiles. Both integer forward DCT passes use vectors. Quantization uses precomputed reciprocals with integer correction instead of per-coefficient division. The encoder supports IJG quality scaling, standard or optimized Huffman tables and optional MCU restart intervals. GIF89a uses an exact palette when possible, otherwise Wu quantization with optional Floyd–Steinberg dithering. It supports transparency, segmented LZW and NETSCAPE2.0 looping.

**Audio codecs.** FLAC decoding (`guest/media/codec/flac.mlir`, `guest/media/codec/flacframe.mlir`, RFC 9639) handles 4–32-bit samples, constant, verbatim, fixed and LPC subframes, Rice/Rice2 and escape partitions, wasted bits and stereo decorrelation. It checks frame CRCs and, at end of stream, the full-precision PCM against STREAMINFO's MD5 when present. Playback receives S16. FLAC encoding levels 0–8 vary block size, stereo and predictor search, window choice and coefficient precision. LPC analysis uses autocorrelation and Levinson–Durbin recursion. The encoder compares the actual coded sizes of candidate subframes and writes partitioned Rice residuals or escapes. WAVE writers cover PCM, G.711 and IMA ADPCM. `tools/cases/codec-image.sh` and `tools/cases/codec-audio.sh` define host interoperability checks with Pillow, `flac` and FFmpeg.

### 18.4 Concurrent media scheduling

**Audio deadlines.** `audio_play_start_fn` in `guest/media/mediasched.mlir` starts an EDF task under a constant-bandwidth server. Absolute deadlines are 20 ms apart. `snd_play_free` tells it how many periods to refill; a delayed wake can render several. Nodes, period buffers and filters are prepared before rendering. Queue depth defaults to four periods (80 ms); the boot chime requests sixteen. Source starvation and device underruns are counted separately. The player records wake and completion lateness and uses KVM steal-time deltas, when available, to classify underruns coincident with a vCPU losing at least a period to the host.

**Video pipeline.** `video [--speed <percent>] [--from <ms>] [--fullscreen] <id>` uses `video_play` in `guest/media/player.mlir`. The default speed is 100%, with a range of 1–10,000%. Seeking selects a frame at or before the requested media time and rebuilds the required decoder state. The pipeline uses bounded slots and separate readiness waits for readers, decoders and presentation.

1. For Motion JPEG and GIF an I/O task reads units by offset. `K` batch workers claim frames in order but can finish out of order. The ring holds `K + 3` slots: one per decoder, one presenting and two for read-ahead. `K` is at least one and otherwise limited by CPU count minus one, frame count and the estimated slots fitting the 256 MiB `VP_SLOT_BUDGET` after reserving those three extras. This is a sizing heuristic, not a cap on all decoder memory.
2. Motion JPEG can split a frame into `max(1, floor((CPUs − 1) / K))` bands. GIF workers decode image blocks independently, wait for their canvas turn, apply disposal and draw, copy out the result, then pass the turn on **before** scaling. MPEG-1 replaces the reader and workers with a single ordered stream task; slice and B-picture parallelism are internal to the decoder.
3. An interactive presenter consumes frames in order. `guest/media/videowin.mlir` replaces one image layer in a floating window or centers it on the display without the desktop. The window retains the last picture; closing it cancels ongoing playback. Fullscreen uses §16.5: decoded pixels are area-scaled directly into the back buffer or an eligible planar picture is drawn by the GPU. Successful playback requests a `video` or `fullscreen` presentation report.

**Time and dropping.** `guest/media/timeline.mlir` maps media nanoseconds to monotonic deadlines by an anchor and a rate. Start, pause, seek and rate changes re-anchor the mapping. AVI uses `dwScale/dwRate`, GIF uses centiseconds (0–1 centiseconds become 100 ms), and MPEG-1 uses the picture period. The clock starts once the first presentation frame is decoded. Without audio it follows monotonic time. With PCM chunks and sound available a separate I/O task feeds the device and reports played positions from completed periods. A least-squares fit over up to 32 observations estimates the clock offset and rate, limiting rate to ±5% of nominal.

An unread unit at its deadline indicates an I/O stall: the timeline pauses for buffering. Decode overload instead drops a presentation when its successor is due. Independent Motion JPEG decodes can be skipped; GIF must still update its canvas. MPEG-1 can skip B and D pictures but reconstructs I and P references even when it omits their color conversion. The final frame is retained. Statistics distinguish presented, dropped, skipped decodes, stalls, maximum lateness and frames more than 4 ms late.

**Network audio.** `play --net <port>` receives RTP L16 stereo at 48 kHz over UDP (RFC 3550/3551). `guest/media/netsrc.mlir` extends sequence numbers and timestamps and uses 128 slots keyed by sequence. The first packet selects the SSRC. Reordered packets can still play; duplicates, late packets and overflow are counted. A missing packet with later packets available repeats the previous one once, then uses silence for consecutive losses. An empty buffer pauses playout to rebuffer. The source ends after one second without a packet once reception has begun, or 30 seconds without a first packet.

For packet duration `P`, read size `B` and RFC 3550 interarrival jitter `J` in frames, the restart target is `min(64P, max(2P, B + P + 4J))` (Ramjee et al., INFOCOM 1994). Each 50-read window measures its lowest fill. Let `E` be the signed distance from that minimum to the interval from the target through one additional read. This dead band accommodates block alignment. The controller multiplies the relative sender rate by `1 + E / (rate × 10 s)`; the chain clamps the resulting clock to ±1% and divides its nominal resampling ratio by it. Excess above 16 packets can also skip the oldest packet.

For clock estimation the receiver keeps the least-transit arrival from each 500 ms window over 64 seconds. After excluding nonadvancing timestamps, it fits the lower convex hull of arrival time versus media timestamp. The edge spanning the mean timestamp gives seconds per sender tick; its reciprocal divided by nominal rate gives relative sender speed (Paxson, 1998; Moon, Skelly and Towsley, 1999). Local file playback does not use the network estimator.

## 19 Cryptography, entropy and random generation

### 19.1 Native cryptographic library

`guest/crypto/` provides linked guest implementations. `compiler/lib/Conversion/LowerLibrary.cpp` maps `algo.hash` and the keyed `algo.aead_*` operations to library calls. Device acceleration is optional (§19.6).

| Operation | Supported constructions |
|---|---|
| Authenticated encryption | AES-128-GCM, AES-256-GCM and ChaCha20-Poly1305 through `guest/crypto/aead.mlir`; separate AES-GCM-SIV implementation for storage |
| Hashing and derivation | BLAKE3 (including keyed hashing, key derivation and extendable output), BLAKE2b, SHA-256/384/512, SHA3-256/512, SHAKE128/256, HMAC and HKDF over SHA-256 or SHA-384. SHA-1 serves protocols such as the WebSocket accept calculation. |
| Key agreement and encapsulation | X25519, P-256 ECDH and ML-KEM-768 |
| Signatures | Ed25519 and ML-DSA-65 signing and verification; ECDSA P-256 signing and P-256/P-384/P-521 verification; RSA PKCS#1 v1.5 and PSS verification |
| Random generation | Per-CPU ChaCha20 generators seeded from a shared root (§19.3) |

TLS distinguishes key establishment from peer authentication. `guest/net/tls/config.mlir` defaults to X25519MLKEM768 (`0x11EC`), X25519 and secp256r1, sending initial client shares for the first two. The hybrid group combines the ML-KEM-768 and X25519 secrets. Clients default to certificate verification using the compiled-in trust store and civil clock. `guest/crypto/x509.mlir` implements a subset of RFC 5280 path validation.

`tls_config_set_cert` accepts an Ed25519 seed (type 1) or P-256 scalar (type 2) and a separate ML-DSA-65 credential (type 3). `guest/net/tls/hs_common.mlir` selects the first supported credential in the peer's signature preference order. The client lists `mldsa65` (`0x0905`) first. Its CertificateVerify signature covers the TLS content directly with an empty context; the X.509 algorithm is `id-ml-dsa-65` (RFC 9881). `guest/test/crypto/mldsa_test.mlir` uses NIST ACVP-Server vectors for key generation, signing and verification. [D35] [D36] [D37] [D38] [D56] [D57] [D58] [D59]

The server identity in `guest/net/tls/identity.mlir` uses self-signed P-256 and ML-DSA-65 certificates. The `tls.identity` object stores the P-256 scalar, a 32-byte seed for regenerating the ML-DSA key and the certificates. HTTPS offers both credentials. HTTP/3 uses P-256 to keep the certificate flight within QUIC's pre-validation amplification budget (RFC 9000 §8.1).

### 19.2 SIMD and batching

`guest/core/cpufeat.mlir` records CPU features at boot, including whether the operating system enabled the required vector state in XCR0. The guest has baseline x86-64 paths as well as instruction-specific kernels:

- `guest/crypto/aes.mlir` selects VAES, AES-NI or bitsliced software AES (Käsper–Schwabe layout, Boyar–Peralta S-box). `guest/crypto/gcm.mlir` selects VPCLMULQDQ, PCLMULQDQ or the integer carry-less multiply in `guest/crypto/clmul.mlir`. POLYVAL also uses that software fallback.
- `guest/crypto/chacha.mlir` processes eight blocks with AVX2 or four with SSE2. `guest/crypto/sha256.mlir` uses the SHA extensions when available and scalar rounds otherwise.
- `guest/crypto/keccak.mlir`, `guest/crypto/mlkem_poly.mlir` and `guest/crypto/mldsa_poly.mlir` provide AVX2 and baseline vector kernels. Four-way Keccak processes independent SHAKE streams within one operation; it does not need handshakes from other connections.

`gcm_seal_batch` and `gcm_open_batch` interleave four short records across an eight-block AES step. The caller supplies already available work; a single record need not wait for a batch. The `cpu-legacy` and `cpu-novex` cases in `tools/cases/` exercise reduced CPU feature sets. [D39]

`guest/crypto/ct.mlir` provides `ct_memeq`, `ct_select` and volatile-store `ct_wipe`. `native.value_barrier` keeps the optimizer from turning selected mask operations back into conditional control flow. `tools/cases/ct.sh` runs `tools/ct_check.py` on both image variants to compare forward conditional jumps in selected kernels with reviewed allowances. This checks a code-generation property, not all timing behavior.

### 19.3 Entropy and per-CPU generators

`rng_init` in `guest/crypto/rng.mlir` seeds a 32-byte root key using BLAKE3 derive-key with the context `ring0 rng root`. Inputs are virtio-rng (`guest/io/rng.mlir`) and RDSEED when available. Boot halts if neither supplies entropy. Each CPU derives its key under `ring0 rng cpu` from root output, fresh entropy and the little-endian CPU number. Only seeding and reseeding serialize on the root lock. Ordinary `rng_bytes` and `rng_u64` calls use local fast key erasure.

A CPU seeds on first use and reseeds after 2²⁰ bytes, after 60 seconds or on its first request in a new VM generation. Before serving a request, the generator checks available host signals: a changed QEMU vmgenid GUID (`guest/acpi/acpi.mlir` locates `VGIA` in an SSDT) or KVM's `PVCLOCK_GUEST_STOPPED` resume flag. The first reseed of a new generation also refreshes the root. Detection depends on the host supplying these signals; reseeding does not restore protocol counters.

`rng stats` reports reseeds, generation-ID changes and resumes. `tools/cases/vmgenid.sh` exercises save, restore and resume. The scheduler's treap priorities use `guest/lib/math/pcg32.mlir`, a separate non-cryptographic generator.

### 19.4 Keys and authentication

`aead_new(kind, key)` creates a reusable context or returns null. Kinds 0, 1 and 2 select AES-128-GCM, AES-256-GCM and ChaCha20-Poly1305 respectively. `aead_seal` writes ciphertext followed by a 16-byte tag. For `aead_open`, the input length includes the tag; the function authenticates before writing plaintext, returning 0 on success or −1 with output untouched on rejection. Batch device semantics differ (§19.6). `aead_free` destroys associated device sessions and wipes the context. TLS configurations are reference-counted; the final release wipes their key material.

`obj crypt` reports the volume state. `obj crypt enable <pass>` creates a random 256-bit data key and a 128-bit salt. `guest/store/crypt.mlir` wraps the key under an Argon2id-derived key, authenticating `R0VOLKEY` and the volume UUID. The superblock records the wrap, salt and derivation parameters: version `0x13`, 64 MiB, three passes and four lanes (RFC 9106 §4). `guest/crypto/argon2.mlir` uses BLAKE2b and synchronizes lane workers at slice boundaries; the result does not depend on CPU count.

New extents are compressed before sealing with AES-256-GCM-SIV (RFC 8452 [D37]). The volume UUID is associated data. A sealed extent adds a 12-byte random nonce and 16-byte tag; CRC32C covers the stored bytes. Enabling encryption moves inline data out of plaintext metadata into sealed extents before the enabling checkpoint. **Existing non-inline plaintext extents are not rewritten immediately.** The cleaner seals them on relocation while unlocked. Metadata remains plaintext, and encrypted volumes use keyed chunk fingerprints.

An encrypted volume mounts locked. `obj crypt unlock <pass>` opens the wrapped key; a wrong passphrase returns `-EACCES`. `obj crypt lock` drops the mount's decoded cache entries and wipes the key. While locked, writes and reads of sealed extents fail with `-EACCES`.

### 19.5 Arithmetic and algorithm choices

- **Record protection.** AES-GCM contexts retain expanded keys and GHASH powers H¹ through H⁸. Eight counter blocks run independently; GHASH accumulates carry-less products before one reduction. With VAES and VPCLMULQDQ, sealing overlaps encryption of a 128-byte group with hashing the preceding ciphertext. Opening keeps authentication separate. ChaCha20 places corresponding words of consecutive blocks in vector lanes, then transposes the output. `guest/crypto/poly1305.mlir` uses 44/44/42-bit limbs and a four-block AVX2 path with 26-bit limbs for longer runs. TLS and QUIC XOR the record sequence number or packet number into the traffic IV (`guest/net/tls/record.mlir`, `guest/net/quic/packet.mlir`).
- **Curve operations.** `guest/crypto/x25519.mlir` uses a Montgomery ladder with masked swaps and four 64-bit limbs on BMI2/ADX CPUs (Oliveira et al., SAC 2017), otherwise five 51-bit limbs. Base-point multiplication reuses the Ed25519 fixed-base table. `guest/crypto/ed25519.mlir` and `guest/crypto/p256.mlir` use signed four-bit variable-base windows and build-time fixed-base tables from `tools/ed25519_btab.py` and `tools/p256_btab.py`. P-256 uses modulus-specific Montgomery arithmetic and complete Renes–Costello–Batina formulas (ePrint 2015/1060).
- **Lattice operations.** ML-KEM-768 (FIPS 203) uses 16-bit coefficients, a lazily reduced Montgomery NTT (Seiler, ePrint 2018/039), fused row multiplication and accumulation, and compression integrated with bit packing. ML-DSA-65 (FIPS 204) uses 32-bit coefficients and 64-bit row accumulators. Verification combines the matrix product and challenge term in one pass. Signing accepts a context and either a deterministic zero randomizer or fresh randomness; TLS uses 32 fresh bytes.
- **Tree hashing.** `guest/crypto/blake3.mlir` hashes aligned power-of-two subtrees in groups of eight chunks with AVX2 or four on baseline CPUs. A top subtree of at least 256 KiB can split into tasks when the caller may block and parallel width permits. Splits of at least 128 KiB expose the left half for stealing. `blake3_digest_seq` does not fork. The store uses 128-bit fingerprints for deduplication and confirms matches by comparing bytes (§13.5).

### 19.6 Multicore handshake, signature and sealing work

Independent public-key operations use grain-one `work.parallel_for` loops with lazy splitting (§32.4). The protocol reserves output positions before parallel work and consumes results in protocol order.

- TLS shares reuse one X25519 public value when both standalone and hybrid groups are offered. Server hybrid encapsulation, X25519 agreement and public-key generation can overlap; the client can decapsulate alongside X25519. P-256 public-key generation and agreement can also overlap. The two persistent identity credentials are generated or checked independently.
- After structural checks, `guest/crypto/x509.mlir` reduces failing signature-check positions by minimum index, preserving the first error in chain order. When CertificateVerify is already buffered after Certificate, TLS can check it alongside the path and report the path result first. After handshake-secret derivation, `guest/net/tls/keysched.mlir` updates only the selected transcript hash.
- `guest/crypto/mldsa.mlir` runs up to four signing attempts per round, bounded by online CPU count. Each uses private scratch space. The first successful index wins, not the fastest completion.
- `guest/net/noise.mlir` overlaps independent Noise IK public-key and Diffie–Hellman operations and caches the static-static result and local public key per key pair. TLS early-data admission uses a separate strike register with atomic slot claims, lazy expiry and a 32-slot search window.
- `guest/crypto/gcmsiv.mlir` partitions large inputs for POLYVAL and counter mode. Each chunk's contribution is advanced by the number of blocks following it; counter-mode chunks start at their own offsets.

For batches under one key, `guest/crypto/offload.mlir` selects inline execution, parallel CPU chunks or a supported virtio-crypto device using a calibrated cost model (§11.3). `aead_open_batch` records each job's status independently. CPU rejection leaves the output untouched; device rejection wipes it because the device may have written before checking the tag. A batch with any in-place opening stays on CPU. Callers wait for the batch before delivering results in order.

## 20 Clocks, timers and time accounting

### 20.1 Clock choices

`guest/core/clock.mlir` uses KVM pvclock when `KVM_FEATURE_CLOCKSOURCE2` is available. A reader samples the reference TSC, system-time base, multiplier and signed shift under KVM's version protocol, retrying an odd or changed version. It scales the TSC delta with a wide intermediate and adds the base. [D28]

With `PVCLOCK_TSC_STABLE`, readers share the boot CPU's record. Otherwise the reader disables interrupts while using the local record and applies a global atomic maximum (`pvc_last`) so a task migrating across unsynchronized records does not observe time moving backward. Without pvclock the guest scales the TSC directly. Frequency sources in priority order are pvclock, CPUID leaf `0x16` and a least-squares fit against HPET. Scheduler deadlines use monotonic nanoseconds, never adjustable civil time.

### 20.2 Ordering and timestamp cost

Ordinary pvclock reads use RDTSC inside the sequence loop. Boot calibration brackets an HPET read with LFENCE-ordered TSC samples and retains the narrowest of eight brackets per reference point to reduce the effect of interruptions and slow MMIO.

`guest/sched/account.mlir` caches monotonic readings at interrupt boundaries and scheduler task-clock updates. `clock_coarse_ns` serves estimates such as queue delay and wheel advancement. Exact timer programming and external timestamps use fresh readings. Calendar conversion belongs at display and protocol boundaries (§20.5).

### 20.3 Timer data structures

Each CPU owns two timer structures:

- `guest/sched/timer.mlir` stores exact deadlines in a growing 4-ary min-heap of deadline/pointer pairs. Keeping keys in the array puts four children in 64 contiguous bytes. Each timer records its slot for logarithmic cancellation without a search. [A25]
- `guest/sched/wheel.mlir` uses four levels of 64 FIFO slots with 1 ms ticks. Horizons are 64 ms, about 4.1 s, 262 s and 4.7 h. Longer delays return through the top level. Insertion and cancellation use linked nodes; per-level occupancy words locate the next expiry or cascade without scanning slot heads. Empty spans can be skipped after a tickless interval. [C23]

Expired wheel lists move to a ready queue. One advance invokes at most 64 callbacks, requesting another pass 50 µs later if needed. Callbacks run in interrupt context with interrupts disabled. Ready nodes remain cancellable; `wheel_cancel` waits for a running callback on another CPU before returning (`guest/sched/timerfire.mlir`).

The local APIC uses TSC-deadline mode when available and calibrated one-shot mode otherwise (`guest/core/lapic.mlir`). The next event is the earliest exact deadline, wheel expiry or cascade, or required scheduler tick (§5.2). For sufficiently distant events the timer arms 100 µs early to allow polling. No event means disarm. A remote insertion or migration that advances the target's deadline can send a coalesced timer-kick IPI (`0xF2`).

### 20.4 Wakeup and idle

`guest/sched/idle.mlir` publishes idle intent, fences and rechecks available work before halting. A remote wake claims the idle bit atomically. The local `sti; hlt` sequence closes the gap between enabling interrupts and sleeping. The scheduler keeps a 1 ms tick while needed for work, budgets, sampling or housekeeping, including two initial idle ticks for cache decay.

A deadline less than 200 µs away is awaited by polling with interrupts enabled. For other idle periods, `guest/io/haltpoll.mlir` coordinates guest and host polling. When KVM exposes `KVM_FEATURE_POLL_CONTROL`, the CPU disables host halt polling. The first vCPU to enter an empty idle set adapts a guest window to recent wake times, subtracting recent virtqueue polling time. Other entrants halt without a speculative spin. Without that feature, the guest skips this adaptive poll and leaves halt polling to the host. Neither path guarantees the host will schedule a vCPU at its deadline. See Chapter 39. [D29]

### 20.5 Accounting and external time

`guest/sched/eevdf.mlir` charges service from a non-decreasing task clock: monotonic time less interrupt time and reported KVM steal time. Interrupt accounting excludes steal during the handler, and the task clock freezes at interrupt entry. KVM's preempted byte informs placement. `sched_run_mark` and `sched_run_intact` filter timing samples by CPU, switches, interrupt entries and the steal-record version when available.

Idle-task transitions, rather than tick samples, divide task time into busy and idle intervals. Searching, polling and halting in the idle task count as idle. A reader samples the transition word around a task-clock peek and retries on change, including the current interval. `sched_cpu_stat` exposes interrupt, steal, idle and busy time at indices 0, 1, 8 and 9. `cpu` shows per-CPU counters; `stats --history` includes aggregate busy permille. Utilization is busy divided by busy plus idle, excluding interrupts and steal.

`guest/desktop/sysstat.mlir` samples CPU, scheduler, network, memory and store counters only while subscribed. The first subscriber triggers a baseline, then samples follow an absolute one-second grid, skipping missed points. Rates use actual elapsed time. The last unsubscribe removes the deadline. The independent metrics history (§22.4) supplies earlier samples to the monitor.

**Civil time.** `guest/virtio/rtcio.mlir` takes the first UTC-family RTC when present, synchronizes every 60 seconds and slews corrections at up to 500 ppm. Alarms require device and clock support. `guest/net/sntp.mlir` supplies synchronized civil time, with RTC as the fallback before synchronization. `civil_at` evaluates elapsed monotonic time plus frequency and bounded slew corrections. SNTP steps on the first update or when the absolute offset exceeds 128 ms; smaller corrections slew at 500 ppm, with frequency drift separately limited to ±500 ppm. A RATE response doubles the poll interval; DENY and RSTR suppress queries to that server (RFC 5905 §7.4).

**Calendar and zones.** `guest/lib/parse/utctime.mlir` accepts DER UTC second 60 only at 23:59 on a listed leap-second day. It preserves 60 in the broken-down time and maps the Unix timestamp to the following midnight. The embedded IERS list covers Bulletin C 72 and expires 28 June 2027. `guest/lib/time/civil.mlir` uses Hinnant's Gregorian day-count algorithms.

The boot argument `tz=` accepts POSIX rules, for example `tz=CET-1CEST,M3.5.0,M10.5.0/3`. The default is UTC; IANA names are not supported. Offsets are added to local time to obtain UTC. `guest/lib/time/tz.mlir` supports Julian, day-of-year and month/week/weekday transitions, including signed transition hours through ±167. If a DST abbreviation lacks rules, the default is `M3.2.0,M11.1.0`. `tz_local` chooses the latest applicable transition across surrounding years. `guest/lib/time/timefmt.mlir` provides caller-buffer `time_fmt` formatting with C-locale names and ISO offsets.

## 21 Native libraries, numerical work and data processing

### 21.1 A library is linked code, not another runtime

`guest/lib/`, `guest/crypto/` and `guest/media/` share the guest allocator, scheduler and buffers. `build/build.sh` links the image with `ld.lld` without a host C library or separate compiler runtime. Memory helper calls resolve to `guest/core/lib.mlir`; `compiler/lib/Conversion/LowerMath.cpp` expands math operations that would otherwise require libm. `compiler/lib/Conversion/LowerWork.cpp` uses guest-managed coroutine frames. Host compiler dependencies are not guest runtime dependencies. [B38]

`compiler/lib/Conversion/LowerLibrary.cpp` maps library operations to their guest entries. In continuations, `compiler/lib/Conversion/ExpandWork.cpp` handles CRC, BLAKE3 and sorting specially: below the library cutoff the sequential kernel runs inline; larger operations can run the parallel entry in a child task while the continuation suspends. The executor remains available for other frames.

### 21.2 Memory primitives and representation

`memcpy` and `memset` in `guest/core/lib.mlir` select paths by size and CPU. Up to 16 bytes they use scalar accesses; through 64 bytes they use vectors from both ends. Larger loops advance 64 bytes with 16-byte vectors or 128 bytes with AVX. ERMS enables REP MOVSB/STOSB from 2048 bytes (4096 for AVX copies). Streaming stores write whole destination lines followed by SFENCE. The cache budget is three quarters of the last-level cache: copies count both source and destination, fills only the destination. The AVX copy streams two pages together. These thresholds describe implementation choices, not calling requirements.

Use `memmove` for overlapping ranges: it copies backward when the destination overlaps from above. `memcmp` compares words before resolving differing bytes. Concrete record layouts in `guest/layout/` lower through `compiler/lib/Conversion/LowerLayout.cpp`; fields such as heap slots and ownership state belong to the records that need them, not a universal header.

### 21.3 Numeric algorithms and floating-point policy

Integer sizes, offsets, sequence numbers and clocks have operation-specific overflow semantics. LLVM `nsw`, `nuw` and `exact` are promises about the arithmetic, not generic optimization hints. [S35]

`ring0-lower-math` expands f64 exp, exp2, log, log2, sin, cos and tanh using range reduction and polynomial or rational evaluation based on fdlibm and Cephes. Scalar and one-dimensional vector forms share coefficients; vector trigonometric reduction handles table indices lane by lane. Lower-precision functions also use MLIR polynomial expansions. `math.fma` lowers to `llvm.intr.fmuladd`, so fusion depends on the target. Results can also vary with reduction order. `guest/lib/algo/reduce.mlir` offers pairwise and Neumaier compensated sums. [B34] [B35] [B36] [B37]

Two interfaces expose precision choices:

- `fastmath<afn>` on f64 exp, exp2, log and log2 selects division-free approximations instead of the default expansions. Their ranges and error bounds are documented in `compiler/lib/Conversion/LowerMath.cpp`.
- `approx.sin`, `approx.cos` and `approx.log2` accept f32 scalar or vector accuracy contracts in ulps; trigonometric calls also specify an argument bound. `compiler/tools/minimax.py` generates tables using Remez exchange and rounded f32 coefficients (Brisebarre, Muller and Tisserand, TOMS 2006). Lowering selects the shortest polynomial meeting the tabulated error requirement and rejects unsupported precision requests.

`compiler/transforms/gemm.mlir` schedules `linalg.matmul` for modules with `ring0.schedule = "gemm"` (Goto and van de Geijn, 2008; BLIS). The function takes A, B, C and a distinct workspace of at least `gemm_workspace(M, N, K)` elements. Row bands become tasks in the function's latency class. Each packs A blocks and B panels into its own workspace region, accumulates full tiles in vector registers and handles partial edges with scalar loops. Default sizes can be replaced by `gemm.tuned`. `guest/test/lib/math/gemm_test.mlir` contains the reference comparison.

`guest/media/iir.mlir` uses dense products for block state-space filtering and also supports serial second-order sections. Sparse FIR taps use a compressed vector (`guest/media/sparsefir.mlir`, §18.2). Small transforms in `guest/lib/math/` include a 3 × 3 determinant, 4 × 4 transpose, cross product and FFT.

### 21.4 Parsing, formatting and text search

`guest/lib/format/float.mlir` implements shortest round-tripping binary64 output with Ryu. `f64_to_shortest` scales the rounding interval by cached powers, removes digits while the interval permits and resolves ties to even. It uses positional notation from 10⁻⁶ up to but not including 10²¹, retaining the sign of negative zero. `fmt_u64` (bases 2–16) and `fmt_i64` write into caller buffers. [B64] [B65]

`f64_parse` in `guest/lib/parse/decbin.mlir` reads eight digits at a time where possible. It uses Clinger's exact fast path, then Eisel–Lemire conversion of up to 19 significant digits. For longer inputs it rounds both ends of the truncated interval; disagreement triggers a big-integer midpoint comparison. Out-of-range inputs round to signed zero or infinity. JSON mode restricts the accepted number syntax.

`guest/lib/parse/jsontok.mlir` implements two-stage lexical analysis. `js_index` records unescaped quotes, operators outside strings and scalar starts. With AVX2 and PCLMULQDQ, 64-byte blocks use nibble lookups, backslash-run tracking and a prefix XOR for string membership. Short inputs and other CPUs use scalar indexing. `js_next` walks the index and validates scalar tokens. **Tokenization does not validate nesting or comma placement.** `obj get` uses the index for document queries. [B66] [B67]

`grep` exposes three search modes:

- A plain pattern uses Two-Way substring search, linear in the combined input lengths with constant auxiliary space (`guest/lib/text/twoway.mlir`).
- `grep -E` uses RE2-style expressions without backreferences or lookaround. `guest/lib/text/regex.mlir` compiles a Thompson program and caches DFA states over byte classes. At the 4096-state or 256 KiB transition limit it can finish with a Pike VM rather than backtrack.
- `grep -F` searches multiple fixed strings using Aho–Corasick (`guest/lib/text/ahocorasick.mlir`). A dense transition table over byte classes and dictionary suffix links support overlapping matches. [C26] [C27] [C28]

The launcher uses `guest/lib/text/fuzzy.mlir` for ordered subsequences. Smart case folds unless the pattern contains uppercase. An ASCII prefilter narrows the candidate window before fzf-style modified Smith–Waterman scoring: matches earn 16 plus boundary or run bonuses, the initial bonus doubles, and gaps cost three then one per additional character. The optimal path is limited to 256 window code points **and 1024 total matrix cells**. Larger windows or matrices use a greedy forward and backward scan. `fuzzy_score` returns matched UTF-8 byte offsets when requested; an overlong pattern is an error, not a greedy fallback.

### 21.5 Sorting, searching and bulk collection operations

`algo.sort` sorts unsigned 64-bit keys in place. The sequential `sort_u64` in `guest/lib/sort/pdqsort.mlir` uses a 16-input sorting network for up to 16 keys, padding with the maximum key. Larger inputs first get a monotone-run check. From 512 keys, LSD radix sort builds eight byte histograms in one pass, skipping constant digits and alternating buffers. Smaller inputs or failed scratch allocation use pattern-defeating quicksort with median-of-three or ninther pivots, the small network and a heapsort fallback after repeated bad partitions. [B56] [B57]

`sort_u64_par` in `guest/lib/sort/ips4o.mlir` implements IPS4o (Axtmann et al., ESA 2017). Workers classify stripes through an implicit splitter tree, buffer 128-key blocks per bucket, compact and permute full blocks in place, then fill boundary gaps from partial buffers. Equality buckets avoid sorting repeated splitter values again. Buckets recurse or become sequential sort tasks. Below 128 Ki keys, without sufficient parallel width or without workspace, the sequential kernel handles the input. Continuation lowering follows §21.1.

Small ordered ranges use lower-bound search. Resolver suffix lookups use an Xor8 prefilter ahead of an Eytzinger-ordered table. The shell uses a build-time PtrHash table generated by `compiler/tools/r0-gen/r0-gen.cpp`: bucket pilots and a remap select a candidate, then `guest/apps/shell.mlir` compares its name because unknown words also map to slots. [A10] [B52] [B53]

Dense sets such as online CPUs use bitmaps. `guest/lib/container/roaring.mlir` bulk-builds Roaring sets from sorted u64 keys. The high 48 bits select a container for the low 16 bits: a sorted array through 4096 values, an 8 KiB bitmap or a run list when `roaring_optimize` finds it smaller. Intersection merges or gallops through arrays, probes bitmap bits for mixed pairs and uses word operations for bitmaps. Union merges small arrays and otherwise uses words. Run containers expand to words for combination. [A13] [C25]

`attr_select` in `guest/store/attr.mlir` builds one optimized set per `obj find` predicate. It intersects each alternative smallest first, stopping on an empty set, then unions alternatives and reports object IDs in order.

### 21.6 Image and media codecs

`guest/media/codec/` distinguishes full pixel or sample conversion from header and framing support:

| Media | Decode or convert | Encode |
|---|---|---|
| Images | PNG including Adam7, 8-bit Huffman JPEG (baseline, extended sequential and progressive), GIF including animation, BMP, TGA, PGM/PPM, QOI and lossless WebP (VP8L) | PNG, baseline JPEG, GIF including animation, QOI and BMP |
| Video | MPEG-1 video | No corresponding MPEG-1 encoder |
| Audio | WAV PCM, IMA ADPCM, G.711, FLAC and AIFF PCM conversion | FLAC levels 0–8, G.711 and IMA ADPCM, including WAV wrappers for G.711 and IMA |

`guest/media/codec/avif.mlir` recognizes the file-type box only. `guest/media/codec/webp.mlir` parses a lossy VP8 key-frame header but does not decode its pixels. Opus, MPEG audio, AAC ADTS, Ogg, MPEG-TS, MIDI and ID3v2 have packet, header, event or metadata parsers; parsing them does not imply audio playback. JPEG excludes arithmetic coding, lossless and hierarchical frames, and 12-bit samples.

The codec operations `algo.block_transform idct8x8_islow`, `algo.color_convert ycc_to_rgb`, `algo.swizzle rgba_to_bgra` and `algo.huffman_decode jpeg_block` lower to `guest/media/pixkern.mlir`, `guest/media/yuv.mlir` and `guest/media/codec/jpeg.mlir`. JPEG and WebP use short-code Huffman lookahead and a canonical-code walk for longer codes. Render canvases use premultiplied ARGB32; pixel conversion and composition belong at the codec/render boundary.

Parallel work follows the format's restart and dependency rules (§18.3):

- JPEG can split at restart markers, speculate on sequential entropy synchronization or schedule progressive scans by dependency. MPEG-1 slice groups share complete reference pictures and write disjoint macroblocks.
- PNG checks chunk CRCs after the header walk. With supported `mARK` restart segments (method 0, type 1), segments can inflate, unfilter and convert independently. Otherwise row conversion overlaps ordered reconstruction. VP8L inverse transforms distribute independent rows and use a wavefront for prediction. Uncompressed BMP, raw TGA and PGM/PPM also distribute rows.
- JPEG encoding distributes MCU-row transforms and entropy segments, joining bitstreams at the required offsets. PNG filters bands with access to the preceding row. GIF merges palette statistics in order, distributes animation frames and encodes independent LZW segments separated by Clear codes. Error-diffusion dithering remains ordered. `guest/test/media/codec/encpar_test.mlir` records expected encoded-file digests, including segmented GIF cases.
- `flac_decode_all` locates candidate frames by sync and header CRC, decodes frames in parallel and overlaps ordered PCM hashing for STREAMINFO MD5 verification. `flac_encode` uses private block-group encoder state. WAV IMA encoding repairs speculative step indices in block order. G.711 and PCM conversion split independent sample ranges.

## 22 Less frequent devices, management and lifecycle

### 22.1 Platform management without a background service per feature

`guest/acpi/acpi.mlir` follows the RSDP to the XSDT or RSDT. MADT supplies enabled APIC/x2APIC processors, I/O APICs and interrupt overrides; SRAT and SLIT describe NUMA affinity and distance. MCFG supplies PCI configuration windows, DMAR describes remapping hardware, HPET provides a calibration reference and FADT supplies power and reset registers. The guest has no general AML interpreter. It assumes QEMU Q35's S5 sleep type of zero and recognizes the specific vmgenid SSDT pattern (§19.3).

`guest/io/pci.mlir` enumerates bus 0 and bridge secondary buses through ECAM. `guest/io/ioapic.mlir` handles Q35 interrupt routing. `guest/io/pciehp.mlir` registers hot-plug-capable root and downstream ports, enabling interrupt-driven slot handling after initial probes. Driver state records negotiated features; requests use that state rather than repeating discovery.

`cpu offline <n>` and `cpu online <n>` control scheduling on processors discovered at boot, not physical CPU insertion. The last online CPU cannot be offlined. `guest/core/pressure.mlir` coordinates reclaim through registered shrinkers, and `guest/core/metrics.mlir` samples counters on the shared scheduler.

### 22.2 Memory hotplug, ballooning and persistent memory

**Virtio-mem.** `guest/virtio/mem.mlir` tracks device-sized blocks in a bitmap. `mem` exposes state, range plug/unplug, `unplug-all` and `resize`. The driver approaches `requested_size` in contiguous runs, retrying BUSY replies for at most 16 attempts. It maps blocks after PLUG acknowledgement and onlines them as movable pageblocks in `guest/mm/phys.mlir`. A new binding clears inherited plug state with UNPLUG_ALL.

Before UNPLUG the allocator isolates the range and moves allocations through registered pool relocators. The meshing pool can copy a frame and remap the spans that reach it (§33.7); arbitrary native pointers cannot be relocated this way. A busy block gets one retry after draining per-CPU caches. Pinned or unmovable allocations can still prevent removal, so shrinking can skip a block. Acknowledged unplugged ranges are unmapped.

Orderly removal refuses a device with plugged blocks (`-EBUSY`). Surprise removal instead retires the blocks without device cooperation. A block that cannot be emptied stays isolated and mapped, and the region stays registered until a later probe can reclaim it. Otherwise the driver unregisters and unmaps the region.

**Ballooning.** `guest/virtio/balloon.mlir` follows the host target in pipelined requests of up to 256 page-frame numbers each. Inflation takes pages in proportion to each node's free memory and records their numbers in chunk pages. Deflation notifies the host and frees pages in node-local batches. Medium or higher memory pressure stops inflation; negotiated `DEFLATE_ON_OOM` allows a shrinker to return up to 1024 pages below target. Statistics, hinting and reporting depend on negotiated features.

`balloon=off` leaves the device bound and answers negotiated statistics requests but starts no routine worker or reporter. The balloon remains empty; no hinting rounds run.

**Persistent memory.** `pmem_get` in `guest/virtio/pmem.mlir` returns a bounds-checked pointer into a write-back mapping and holds a binding reference until `pmem_put`. The pointer is valid only during that interval. CLWB when available and SFENCE support CPU write-back and ordering. Durability requires completion of the device's FLUSH request; cache instructions alone do not flush the host backend.

### 22.3 Optional host-facing devices

**Host exports.** `guest/virtio/fs.mlir` implements virtio-fs/FUSE and `guest/virtio/p9.mlir` implements 9P2000.L. Both are separate from the native object store. Virtio-fs maps submitting CPUs over up to one request queue per CPU. Its 16-entry attribute cache honors `attr_valid`; the 32-entry node table caches eligible names under `entry_valid`. When `VIRTIO_FS_F_NOTIFICATION` is negotiated, inode, entry and delete notifications invalidate the corresponding cached state. Without notifications, validity timeouts and local invalidation govern freshness.

With a shared cache window and accepted FUSE mapping alignment of at most 2 MiB, virtio-fs can use DAX for whole pages below EOF. It tracks up to 64 slots of 2 MiB. The page straddling EOF and file-extending writes use ordinary FUSE requests. The 9P client uses one queue with independent tags and buffers for concurrent callers.

**Host channels.** `guest/io/vsock.mlir` provides credit-controlled streams and negotiated SEQPACKET sockets. A sender out of credit requests an update and waits on the connection. `guest/io/cons.mlir` supplies port 0 alone or up to eight ports with MULTIPORT; console size and emergency write depend on features.

**Platform and buses.** `guest/virtio/scmi.mlir` transports SCMI commands and, with platform-to-agent channels, notifications. `guest/virtio/scmi_ext.mlir` checks advertised protocols before system-power or pin-control requests. `guest/virtio/i2c.mlir` groups ordered messages and requires zero-length request support. `guest/virtio/spi.mlir` submits transfers with transmit and/or receive buffers. `guest/virtio/gpio.mlir` provides line names, directions and values, plus edge or level triggers with IRQ support.

**Nitro Secure Module.** `guest/virtio/nsm.mlir` carries CBOR requests for DescribeNSM, GetRandom, DescribePCR, ExtendPCR, LockPCR, LockPCRs and Attestation. Attestation accepts optional user data, nonce and public key as byte strings or null and returns a COSE_Sign1 document. `nsm attest [nonce-hex]` reports its length and SHA-256; `nsm extend <index> <hex>` reports the new PCR value. Attestation is optional, not a prerequisite for boot or linking.

### 22.4 Reset, shutdown and persistent completion

**I/O recovery.** A timed-out `vq_call` in `guest/io/virtio.mlir` does not abandon a posted descriptor chain. With `VIRTIO_F_RING_RESET`, recovery can reset just the affected queue while other queues continue. It escalates to device reset if queue reset fails, is unavailable or the device reports `DEVICE_NEEDS_RESET`. One reset proceeds at a time. Successful recovery restores queue configuration and completes collected requests with `-ETIMEDOUT`.

Failed device recovery marks the device FAILED, disables bus mastering before releasing rings, masks MSI-X, releases remapping resources and detaches the DMA domain. Outstanding requests complete with `-EIO`. Device and queue objects remain allocated for drivers that still hold references; later submissions fail with `-EIO`.

**CPU offline.** A stopper in `guest/sched/hotplug.mlir` clears the online bit, transfers deque work and queued tasks while preserving scheduling lag, migrates exact and wheel timers, drains allocator caches and scans retired hazard-pointer objects. The CPU halts in an RCU extended quiescent state. The caller moves virtio MSI-X entries serving queues to the next online CPU with their queues. A configuration-only entry stays in place. Bringing the CPU online sets its bit and sends a reschedule IPI.

**Orderly shutdown.** `poweroff` and `reboot` in `guest/apps/cmd_sys.mlir` send HTTP/3 GOAWAYs, attempt to sync and checkpoint the default store through unmount, report store errors and flush console output. With SCMI system power available, they first request forceful shutdown or cold reset. If still running, `poweroff` enters Q35 S5 through PM1a; `reboot` tries the FADT reset register, CF9, the 8042 and a triple fault in turn. `reboot acpi`, `reboot cf9`, `reboot kbd` and `reboot triple` skip SCMI and select one method. Graceful SCMI shutdown and cold/warm reset notifications wake a power task; forceful notifications are informational.

**Panic reporting.** `guest/core/idt.mlir` broadcasts an NMI and waits up to one second for other CPUs to park. The polled serial report includes the panic code, CPU and task, register state when available, up to 32 stack frames and the last 16 available trace records per CPU. `guest/core/ksyms.mlir` checks stack bounds, mapping, alignment and forward progress when walking frame pointers. `build/build.sh` reserves `.ksyms` at link time, generates the table from the linked ELF with `r0-gen ksyms` and updates the section in place. If BOLT moves functions, the build regenerates the table from the rewritten symbols.

**Metrics and tracing.** `stats --history [n]` reads one-second samples of scheduler switches, interrupts, NIC bytes, free memory and aggregate CPU utilization. `guest/core/metrics.mlir` keeps 16 compressed blocks of 64 rows plus a current block, about 17 minutes of history. KLL sketches summarize rates over the longer interval since boot.

`guest/core/trace.mlir` allocates per-CPU rings on first enable. Each CPU writes its own 32-byte records, publishing a sequence number so readers can reject concurrent overwrites. `trace on <kind,...>` selects events; `trace off` disables them. `trace period <n>` sets one-in-n latency sampling (default 64). `trace lat [cpu]` reports DDSketch estimates for p50 and p99 and the observed maximum for interrupt service, wake-to-run and virtio completion latency.

`trace on sample` keeps the scheduler tick active on busy CPUs and records the interrupted instruction pointer plus up to eight return addresses. `trace dump [cpu]` omits incomplete chains. `tools/symbolize.py --elf <image>` resolves serial panic reports and samples against the matching ELF and produces flat and folded stack profiles. Return addresses are resolved at the preceding byte to identify the call site.

## 23 MLIR as the implementation language and optimizer

### 23.1 Keep semantic information until it has served its purpose

Guest code in `guest/` mixes upstream MLIR operations with project operations. A matrix product stays a `linalg.matmul` until a Transform schedule chooses how to tile it. A wait stays a `work.wait` until the compiler knows whether to block a task or suspend a continuation. A field access names a record and field until layout selection assigns byte offsets. These choices need different information, so they happen at different points in `compiler/lib/Conversion/Pipeline.cpp`. [S60]

The result is ahead-of-time native code. A dialect is not a service boundary: two operations in different dialects need not communicate through a queue or even produce a call. MLIR rewriting is per module. ThinLTO can import and inline functions across modules without combining the entire guest into one IR module (§24.1).

### 23.2 Compact dialect vocabulary

The nine guest dialects are defined under `compiler/include/ring0/`. See the [dialect reference](DIALECTS.md) for operand types, constraints and individual lowerings.

| Dialect | Information retained | Lowered form |
|---|---|---|
| `native` | Architectural state, port I/O, MMIO, fences, entry code and context switches | LLVM intrinsics and compiler-generated assembly |
| `work` | Tasks, placement, waits, continuations, parallel loops, reductions, graph firings and per-CPU fields | Scheduler and kernel calls, coroutine intrinsics, loops and address calculations |
| `io` | Device ordering, DMA direction, scatter-gather spans, requests and virtqueue layout | Fences, bounded stack storage and transport calls |
| `data` | Batched edits, publication, durability, views, encoded predicates and extent codecs | Store and codec calls or an inline raw copy |
| `render` | Tiles, blits, frame-graph resource accesses and presentation | CPU kernels, dependency edges and GPU operations |
| `algo` | Checksums, digests, authenticated encryption, sorting and media kernels | Guest library calls, with scheduling decisions for parallel entries (§35.4) |
| `layout` | Records, fields, constants and buffer views | Byte offsets, aligned accesses, constants and memref descriptors |
| `approx` | Accuracy of scalar or vector `f32` sine, cosine and base-2 logarithm | Inline range reduction where needed and a polynomial selected by error budget |
| `sync` | Reclamation scopes, protected pointers and retirement | Simplified protections and calls to the hazard-pointer or Crystalline-L implementation |

Most guest abstractions are functions. For example, the hash map in `guest/lib/container/hashmap.mlir` uses ordinary control flow, integer and vector operations. The `transform.ring0` operations extend the host's Transform dialect; they do not add a guest runtime.

### 23.3 C/C++ dialect implementation

ODS/TableGen describes the operations; C++ implements verification and rewriting in `compiler/lib/Dialect/`, `compiler/lib/Conversion/` and `compiler/lib/Transforms/`. In addition to MLIR's symbol and memory-effect interfaces, `compiler/include/ring0/Interfaces.td` defines scheduling effects and the predicates an encoding supports directly. [S66] [S67] [S68]

Effects distinguish ordinary memory from device and CPU resources. A port or MMIO read can consume device state. A doorbell write can make a device read buffers, so it also reads memory in the effect model. Neither is modeled as an ordinary memory write. Timestamp and entropy reads update their own resources. `native.cpuid` reads CPU identification state; `native.xsetbv`, `native.cr_write` and `native.wrmsr` invalidate it. Interrupt control and barriers remain ordered against memory. These distinctions let `ring0-eqsat` reuse values before instruction selection (§35.5).

`ring0-contract` sets missing target attributes and rejects conflicting ones, authored inline or module assembly and `unrealized_conversion_cast`. For guest paths outside `guest/sched/` and `guest/core/`, direct calls to `sched_spawn`, `sched_join`, `wait_block` and `wait_wake` must use the corresponding `work` operations instead. Tests under `guest/test/` follow the same subsystem rule. See `compiler/lib/Conversion/Contract.cpp` and `compiler/test/Contract/sched-calls.mlir`. The build also checks lowered symbols and runs LLVM Lint (§35.8); these checks are not a proof of program correctness.

### 23.4 Data layout and alias information

`compiler/include/ring0/Target.h` fixes the triple `x86_64-unknown-none` and LLVM data layout. The definition modules in `guest/layout/` supply records and constants, not executable code. `compiler/lib/Conversion/LowerLayout.cpp` computes layouts once per definitions/plan pair in an MLIR context, checks field types and array indexing, and emits constant offsets plus index × stride for array elements. `layout.view` constructs a memref descriptor over existing storage. [S62]

- **Natural** layout places each field at the next multiple of its alignment and rounds the size to the record alignment. `align` can raise that alignment; `expect_size` checks the result.
- **Reordered** layout sorts by decreasing alignment. **Packed** layout places fields back to back. Loads and stores use the alignment the representation guarantees; a misaligned atomic field access is an error.
- **Auto** layout compares natural and alignment-first order. A plan adds hot-first, hotness per byte and packed candidates. Equal costs favor the smaller layout. `r0-gen layoutplan` records static access weights, atomic accesses and address-taking across production sources. The cost model includes misaligned accesses that can cross a cache line and the hottest field on each 64-byte line. Atomic and address-taken fields must stay aligned. `expect_size` excludes `auto`; embedding an automatic record in a size-pinned one also constrains its layout. Examples are `@httpd_io` in `guest/layout/httpd.mlir` and `@jpeg_dec` in `guest/layout/jpeg.mlir`. See `compiler/test/Layout/repr.mlir`.

The compiler does not infer that all buffers in different arguments are disjoint. The scheduled kernels specify the non-overlap they require (§23.6). For ordinary loads and stores the optimizer can distinguish separate objects or disjoint fields (§35.5).

`ring0-stack-lifetimes` marks constant-size, non-escaping entry-block allocas with `llvm.lifetime.start` and `llvm.lifetime.end`. It infers parameter capture through direct calls within a module, then uses forward and backward control-flow reachability to cover the paths between uses. An address returned, stored as data or converted to an integer is not treated as a short-lived local. Keeping allocas separate lets LLVM promote values, reuse disjoint stack slots and decide which objects must survive a coroutine suspension. See `compiler/lib/Transforms/StackLifetimes.cpp` and `compiler/test/Transforms/stack-lifetimes.mlir`.

### 23.5 Asynchronous lowering without a second runtime

A stackful task has its own 64 KiB stack. Its waits and yields call the scheduler. A `work.continuation` instead becomes an LLVM switched-resume coroutine; LLVM's CoroSplit uses liveness across suspension points to build its frame. The guest supplies allocation, wait objects and executors, not the MLIR Async runtime. [B13] [D42]

`work.start` creates a frame through `work_frame_alloc` and schedules the body on an executor. `work.run` starts on the calling task. `ring0-split-continuations` generates a stackful copy and a resume form: the first handoff copies state through a spill record and enters the resume form at the corresponding suspension point. If a frame cannot be allocated, the calling task handles the wait itself. A body used with `work.run` cannot carry stack allocations into a frame, and values crossing suspension blocks must fit the supported spill slots. See `compiler/lib/Conversion/SplitContinuations.cpp`, `compiler/test/Work/split-invalid.mlir` and `guest/test/sched/lazyrun_test.mlir`.

`wait_register` returns true for an already signalled object, avoiding suspension. Otherwise `wait_wake` readies the frame rather than running it inline. If notification races with suspension, the executor requeues the frame after the current resume returns. Interactive frames stay local; ready I/O and batch frames can be stolen. A blocking operation such as `work.join` is invalid in a continuation. For loops without scheduling points the compiler inserts conditional yield checks, every iteration for loops with calls and at a cost-based interval otherwise.

Implementation: `compiler/lib/Conversion/LowerWork.cpp`, `compiler/lib/Transforms/YieldChecks.cpp`, `guest/sched/continuation.mlir`, `guest/sched/wait.mlir`, `guest/sched/task.mlir`.

### 23.6 Transformation programs and specialization

`ring0.schedule` names a Transform program applied before the guest lowering pipeline. Both schedules peel partial tiles into scalar loops and hoist full-tile accumulators out of the reduction loop. Their buffer contracts are part of the kernel interface. [B03] [B04] [B05] [B06]

- `compiler/transforms/gemm.mlir` transforms the matrix products in `guest/media/iir.mlir`. Row bands become `work.parallel_for` ranges. Within a band, the reduction block comes before the column block so one packed A block serves several B panels. The caller provides a fourth buffer of at least `gemm_workspace(M, N, K)` elements; the schedule generates that size function and gives each band a separate workspace region. The output must not overlap the inputs or workspace.
- `compiler/transforms/audio.mlir` vectorizes the direct FIR contraction in `guest/media/audio.mlir` across outputs, not taps. Output `s` accumulates `taps[k] * a[k, s]` in increasing `k`, preserving the direct form's addition order. The output must overlap neither input.

`compiler/lib/Transforms/TransformOps.cpp` implements panel packing, conversion of tile loops to tasks, queue selection from `ring0.latency`, and outlining of `ring0.cold` branches matched by a PDL pattern into `cold noinline` functions. The build instantiates tunable sizes separately (§35.6).

`ring0-sparsify` runs MLIR's sparsification and bufferization pipeline only for modules with sparse encodings. The sparse FIR in `guest/media/sparsefir.mlir` assembles its compressed vector from caller buffers and writes to the supplied destination. Its inner loop visits stored entries rather than every tap. Code generation operates directly on the storage buffers, without a sparse runtime; remaining heap allocation, deallocation or copies requiring `memrefCopy` are errors. See `compiler/lib/Conversion/Sparsify.cpp`, `compiler/test/Sparse/`, Bik et al. (ACM TACO 2022) and Kjolstad et al. (OOPSLA 2017). [S65]

### 23.7 Analyses that directly improve generated code

| Scope | Analysis and use |
|---|---|
| Basic block | `ring0-eqsat` uses equality, resource state and alias facts to simplify integer and address expressions and forward loads (§35.5). |
| Function and module | Dominance identifies loop back edges for yield checks; parameter capture and control-flow liveness bound stack lifetimes. Static arguments expose constant branches (§25.2). |
| Production sources | The layout plan makes field placement consistent across modules. The audio graph generator computes firing counts, buffer lifetimes and scratch reuse (§35.3). |
| LLVM IR and ThinLTO | Module summaries guide cross-module importing. LLVM's scalar optimizations, alias analysis, MemorySSA and inliner can simplify the resulting code; coroutine splitting determines resume state. [A47] [A48] [B15] [B16] |

### 23.8 Concrete lowering order

`compiler/tools/r0-lower/r0-lower.cpp` applies the named Transform schedule, if any, followed in that case by canonicalization and common subexpression elimination (CSE). `compiler/lib/Conversion/Pipeline.cpp` defines the subsequent `ring0-guest-lowering` order:

1. `ring0-contract`, `ring0-specialize`, `ring0-sparsify`, `ring0-lower-math`, `ring0-lower-span`, `ring0-lower-sync`. Span chains and reclamation scopes still have structured control flow here.
2. `convert-vector-to-scf` with full unrolling, `expand-strided-metadata`, `lower-affine`, `ring0-loop-hints`, `convert-scf-to-cf`. Loop hints attach before the loops become branches.
3. `ring0-split-continuations`, `ring0-expand-work`, `ring0-insert-yield-checks`. Splitting sees `work.await` intact; yield checks see the expanded control-flow graph.
4. `ring0-lower-layout`, `ring0-eqsat`, `canonicalize`, `cse`. This single simplification round sees concrete field offsets while native operations still carry their resource effects.
5. `ring0-lower-native`, `ring0-lower-work`, `ring0-lower-library`, `ring0-kernel-abi`. The ABI pass runs once, after helper functions have been created.
6. Convert math and vectors to LLVM, finalize memref conversion, then convert arithmetic, undefined-behavior, control-flow and function operations to LLVM.
7. `ring0-keep-asm-uses`, `ring0-stack-lifetimes`, `reconcile-unrealized-casts`, `ring0-distinct-successors`. For repeated edges to a successor with arguments, forwarding blocks are created in successor order for reproducible translation.

The driver verifies the lowered module, translates it to LLVM IR and runs `thinlto-pre-link<O2>` with summary generation. `compiler/test/Pipeline/batch.mlir` compares this path with the individual tools. Section 35.8 describes the build artifacts and checks that follow.

## 24 LLVM and the boot image

### 24.1 Whole-program optimization and internal calling conventions

`build/build.sh` passes per-module bitcode to `ld.lld`. ThinLTO combines summaries, resolves symbols, internalizes eligible definitions and imports selected bodies for parallel O2 backends. This permits cross-subsystem inlining and constant propagation; it does not require every call to be inlined. The link uses the kernel code model, no dynamic linker, safe identical-code folding (`--icf=safe`) and hot/cold splitting. Backend objects are cached under `build/out/cache/thinlto/` by linker binary as well as LLVM's per-module cache keys. [B16]

Ordinary calls use the x86-64 System V ABI. The linker keeps `memcpy`, `memmove`, `memset` and `memcmp` available for generated calls. References from generated assembly are recorded in `@llvm.compiler.used` and passed to LLD as explicit roots so they survive even across modules. Profile-use builds enable additional cold-call transformations (§36.4).

### 24.2 Exact machine operations

`compiler/lib/Conversion/LowerNative.cpp` lowers architectural operations to upstream or patched LLVM intrinsics and constrained assembly (§36.2). The pass generates the PVH entry, AP trampoline and interrupt stubs as module-level assembly. The interrupt save area is sized from CPUID and the enabled extended state, not a fixed vector width (§36.5).

`compiler/lib/Conversion/KernelAbi.cpp` applies `noredzone`, `nounwind`, frame pointers and inline stack probes to function definitions. Interrupts can push below the current stack pointer, so the red zone cannot hold live data. Probes touch successive pages as large frames grow, preventing a single adjustment from skipping a 4 KiB stack guard. The default `ring0-max-frame` budget is 8 KiB, half a 16 KiB interrupt stack. The patched X86 backend checks the final machine frame after prologue and epilogue insertion and reports an error above the limit. This bounds an individual frame, not total call depth. See `build/llvm-patches/0002-x86-ring0-frame-limit-pass.patch` and `compiler/test/Native/frame-limit.mlir`.

### 24.3 LLVM semantics that matter even for trusted source

An aligned x86 load is not a substitute for an LLVM atomic access. For example, the sequence-lock readers in `guest/core/sync.mlir` use relaxed atomic payload accesses and ordering fences; an ordinary racing load would still be a data race. Likewise, `nsw` and `nuw` assert overflow properties, not a preference for faster arithmetic. `compiler/test/Pipeline/overflow-flags.mlir` distinguishes preserving these flags on untouched operations from dropping them on rebuilt expressions. [S35] [S72]

MMIO needs a particular instruction as well as ordering. `native.mmio_load` and `native.mmio_store` emit a side-effecting, width-specific `mov` with a memory clobber. A volatile LLVM load alone could fold into a VEX-encoded memory operand that KVM cannot emulate on a trapped MMIO page. `compiler/test/Native/mmio-fold.mlir` checks that a shift consumes a register after a separate load.

`native.fence compiler` emits a single-thread LLVM fence; `full`, `load` and `store` request CPU fences. `io.device_fence` instead specifies the ordering and memory domain. Coherent and uncached store-store or load-load ordering needs only a release or acquire fence on x86. Store-load uses a sequentially consistent fence. Write-combining stores and loads add `SFENCE` and `LFENCE` respectively; persistence orders write-backs with `SFENCE`. See `compiler/lib/Conversion/LowerLibrary.cpp` and `compiler/test/IO/device.mlir`.

### 24.4 Vectorization and CPU specialization

Explicit `vector` operations and scheduled kernels coexist with LLVM's loop and SLP vectorizers. For an `scf.for` marked `ring0.vectorize`, `compiler/lib/Transforms/LoopHints.cpp` requests a width of `max(2, 256 / w)` lanes, where `w` is the widest recognized scalar access or floating-point reduction in bits. A floating-point reduction also gets an interleave count of eight. The explicit width permits reassociation, so this mark is inappropriate if the sequential addition order is required. The FLAC encoder uses it for autocorrelation; `guest/test/lib/algo/loophints_test.mlir` compares the dot product with scalar and explicit-vector versions. [B18] [B19]

The same ThinLTO bitcode is code-generated twice: `x86-64` at 2 MiB and `x86-64-v3` at 64 MiB. `build/fatelf.py` retains the baseline ELF headers, Xen note, sections and symbols and appends the other copy's load segments, rejecting overlapping load ranges. The baseline PVH entry checks the v3 CPUID feature set, prints the selected copy on COM1 and jumps to the v3 entry if supported. The v3 boot and AP paths enable AVX state before compiled code runs. Runtime feature dispatch is separate (§36.6). `tools/cases/cpu-variants.sh` compares a v3-capable host CPU with AVX2 masked off for the second boot.

### 24.5 Backend choices

`build/toolchain.sh` builds LLVM, MLIR, LLD and BOLT from `llvmorg-23.1.5` with the X86 patches in `build/llvm-patches/`. The default installation is `toolchain/mlir/`. Ordinary builds use LLVM's O2 pipelines. Profile-guided optimization is a separate target, `build/build.sh pgo`. [S73] [S74]

1. Instrument the test image during ThinLTO pre-link, with uncompressed names and value profiling disabled. Run the cases in `PGO_CASES` (default `base net storage splash audio`). At exit, `r0_prof_dump` prints the counter address and count and halts. `tools/pgo_profile.py` stops the VM and copies `__llvm_prf_cnts` through QMP `pmemsave`. The build requires successful verification and at least one counter dump for each selected case.
2. Match dumps to CPU variants by counter address, sum counters, and reconstruct a text profile from `__llvm_prf_data` and `__llvm_prf_names`. `llvm-profdata` merges it into `build/out/pgo/guest.profdata`. Rebuild both images with the profile, machine function splitting, conservative profile-guided machine outlining, cold calling conventions and retained relocations. [S76]
3. Repeat the selected workloads on the profile-use test image. Boot the production image separately with `monitor`, which opens the desktop system monitor and verifies its display. After the first guest serial output, `tools/bolt_sample.py` samples running vCPUs via QMP, excludes halted CPUs, sums instruction-pointer counts across boots of the same image and partitions them by executable load segment. Each image must have samples. BOLT uses ext-TSP block ordering and CDS function ordering on the sampled variants; unsampled variants stay as linked. The rewritten production image must pass `monitor` again. [S77]

The rewrite must fit the existing text region (`-use-old-text`, `-align-functions=1`); the guest reserves no extra code segment. `-terminal-x86-hlt=false` preserves execution after `HLT`, including the idle loop's following `CLI`. The build rejects a change in the counts of `cli`, `sti` or `hlt`, regenerates the rewritten copy's symbol table and merges the variants. `tools/cases/pgo.sh` checks the profile counts, BOLT evidence for both images and base tests on `build/out/pgo/test/os.elf`; without that image the case is skipped.

### 24.6 Linking and image organization

`build/linker.ld` places `.note.Xen` in `PT_NOTE`. The loader uses the note's `pvh_entry`, not the zero ELF entry field. An assertion fixes `pvh_entry` one page above `R0_IMAGE_BASE`, allowing the two copies to link concurrently. The executable load segment contains `.boot`, `.text`, `.rodata` and the `r0_isr` descriptors. The writable segment holds `.data`, profiling sections when instrumented, `.ksyms` and zero-filled `.bss`. The script discards `.eh_frame`, comments and the GNU stack note. [S88] [D05]

Each copy links once with a `.ksyms` reservation estimated from its bitcode symbols. `r0-gen ksyms` sorts the linked text symbols and emits addresses, name offsets and a string table within that capacity. `llvm-objcopy` replaces the reservation without moving code. The separate `os.elf.x86-64` and `os.elf.x86-64-v3` files retain both sets of ELF symbols; the ordinary link's `os.elf.lst` disassembles the baseline copy.

## 25 Cross-subsystem optimization and shared representations

### 25.1 Fuse the useful path

`guest/net/httpd.mlir` starts a connection with `work.run` on the accepting task. It parses directly from a TCP receive view or the plaintext view of a TLS record, staging incomplete syntax units when they cross a boundary. Plain HTTP writes directly into the transmit queue, batching headers with available content. It caches the formatted Date and acquires receive staging only when needed. The connection can process ready data without allocating a coroutine frame. A wait for input or output space can hand the state to a continuation instead of tying up the acceptor.

HTTP/1.1 and HTTP/3 share `http_dispatch` in `guest/net/httproute.mlir`. They supply the same request representation and pull response data as flow control permits, while retaining their own framing. Sharing the handler does not require materializing the whole response or treating a device or network wait as a synchronous computation.

### 25.2 Compile-time partial evaluation

`ring0-specialize` accepts `ring0.static` integer parameters on private `func.func` definitions used only by `func.call`. Every such argument must be constant after specialization of its caller. The pass memoizes a copy per distinct tuple, substitutes the constants, removes the static parameters, folds branches, specializes nested calls and deletes the general definitions. It does not generate the Cartesian product of all possible arguments. See `compiler/lib/Transforms/Specialize.cpp` and `compiler/test/Transforms/specialize-invalid.mlir`.

The CPU canvas (`guest/render/canvas.mlir`) chooses a mode once per draw: clip mask present, opaque constant color, image source and full coverage. The compiler removes those tests from the specialized span, mask, image and pixel loops. Constant colors can be decoded once per draw; effective alpha and destination opacity are still data-dependent. `guest/test/render/canvas_blend_test.mlir` compares the pixels with a dynamic reference over opaque and translucent destinations. The trade-off is more code for the modes used. The virgl renderer instead selects cached pipelines and supplies per-draw parameters (`guest/render/gpurender.mlir`).

### 25.3 Shared storage, network and graphics buffers

Sharing requires compatible contents and a lifetime long enough for the consumer. The chunk cache holds decoded bytes, not the compressed device representation. Chunk size depends on the class: 64 KiB for byte objects and typed columns, 128 KiB for images and 256 KiB for audio and video (`guest/layout/object.mlir`). A loader can decode into a reference-counted cache buffer and publish it directly. A reader can copy a range or take a reference; eviction drops the cache's reference, not the reader's. See `guest/store/cache.mlir` and `guest/store/extent.mlir`.

A virtqueue request can name several buffers through `@sg` address/length entries. Device-readable entries precede device-writable ones. The transport maps ordinary buffers for the duration of the request; the caller must keep the data valid through completion. A short-lived list of descriptors does not shorten the lifetime of the buffers it names. See `guest/lib/container/sgspan.mlir`, `guest/io/vring.mlir` and `guest/io/dma.mlir`.

### 25.4 Parallelism selection

`guest/render/frame.mlir` runs independent passes of a render-graph level in parallel, then advances to the next level. The tile pass uses `work.parallel_for` over active, clipped tiles. Each tile has a private canvas descriptor and writes only its own pixels. The caller executes ranges and can split off stealable work through `guest/sched/pfor.mlir`; there is no pinned tile-worker pool.

For fork/join work, `guest/sched/task.mlir` lets the parent continue after publishing a child. A join can take the child back by direct handoff if it is still the newest item on the parent's deque. The child retains its own stack. For streaming work, `guest/sync/pipe.mlir` connects a writer and reader with a bounded ring and separate readable and writable wait objects, so a slow consumer applies backpressure.

## 26 Algorithms and data structures

### 26.1 Select by operation mix and machine cost

The choice depends on the operations, the size distribution and who may mutate the structure. A small run queue needs a cheap minimum search, a large one needs an index, and both must select the same eligible task. A TCP lookup must preserve a record's address while concurrent readers use it; an ordinary integer map can move entries during growth. The following thresholds are implementation choices, not portable performance predictions.

### 26.2 Core concurrent structures

| Workload | Structure and operating constraint |
|---|---|
| Ready continuations | Per-CPU, per-class executor FIFOs. I/O and batch frames can reach an executor through a stealable deque (§23.5). |
| Interactive, I/O and batch tasks | EEVDF scans an unordered array through eight tasks. Overflow moves the queue to a treap ordered by virtual deadline and address, augmented with minimum subtree virtual runtime. It returns to the array at four. Both select the earliest eligible deadline; the treap takes expected logarithmic time. |
| Deadline tasks | Earliest absolute deadline first on a sorted list. A constant-bandwidth server throttles a task that has spent its budget. |
| Fork/join and remote steals | Chase–Lev deque: owner at the bottom, thieves at the top. A thief claims by CAS; the owner also needs CAS for the last item. Growth doubles the array and retires the old one through RCU. [A26] |
| Multiple producers, one consumer | Bounded, sequence-numbered ring. A producer disables preemption around claim and publication because the consumer cannot pass an unpublished ticket. A full ring returns `-1`. [A20] |
| One producer, one consumer | Separate head and tail counters, cached peer indices and one release publication per batch in `guest/core/queue.mlir`. |
| Shared packet-buffer pool | SCQ, a bounded lock-free MPMC FIFO of indices, backs the virtio-net magazines. At most `n` distinct indices circulate in `2n` slots. [B47] |
| Short critical sections | Test-and-test-and-set for low contention, ticket locks for FIFO order, MCS for local spinning on each waiter's node. Spinlock holders disable preemption; interrupt-shared locks also need interrupt exclusion. |
| Potentially long waits | The mutex spins briefly while the owner runs, then parks waiters in FIFO order. A woken waiter that loses the race can request direct handoff. Urgency donation follows the blocking dependency, bounded by eight steps and 10 ms of receiver CPU time. |
| Contended shared updates | Adaptive delegation chooses direct execution, a short lock or flat combining using contention and batch-size estimates. A combiner detaches published requests and services them while other requesters can sleep. |
| Read-mostly data | QSBR-based RCU delays reclamation until a grace period. Readers may not block in a read-side section. For preemptible traversals the `sync` dialect also supports hazard pointers and Crystalline-L (§39.4). |

Implementation: `guest/sched/eevdf.mlir`, `guest/sched/deque.mlir`, `guest/sched/urgency.mlir`, `guest/core/queue.mlir`, `guest/core/scq.mlir`, `guest/core/atomic.mlir`, `guest/core/sync.mlir`, `guest/core/delegate.mlir`, `guest/sync/mutex.mlir`, `guest/sync/rcu.mlir`.

### 26.3 Lookup, range and set structures

The general mutable `u64` map in `guest/lib/container/hashmap.mlir` uses 272-byte groups: 16 control bytes, 16 keys and 16 values. Occupancy lives in the control bytes, so every key is valid. The low seven hash bits form a tag. A `vector<16xi8>` comparison identifies candidates; only matching keys need inspection. Probes visit groups at triangular offsets from home until a group has an empty slot. Deletion writes an empty marker if the group already has one, otherwise a tombstone. [A06] [A07]

Full slots plus tombstones are limited to 7/8 of capacity. At the limit, a live load above 25/32 triggers doubling; otherwise the map purges tombstones in place by relocating marked entries along their probe sequences. Purging costs a full scan, amortized over the deletions. Doubling is incremental: each later insertion or deletion migrates two old groups and lookups consult both tables during migration. `hm_get_batch` accepts up to 64 keys and pipelines groups of eight, prefetching home groups and then the first candidate slots (Chen et al., ICDE 2004). `guest/test/lib/container/hashmap_test.mlir` covers tombstones, growth and randomized operations against an array.

| Key or query | Representation and reason |
|---|---|
| Small stream maps | `guest/lib/container/tinymap.mlir` keeps eight entries inline, scans eight keys at a time, adds a Swiss index above 32 entries and drops it at 16. |
| Increasing resource IDs | `guest/lib/container/xarray.mlir` uses 64-way radix nodes, growing and collapsing the root with the largest live index. The owner serializes access. [A11] |
| Mutable byte strings and prefixes | `guest/lib/container/art.mlir` compresses paths and adapts nodes to 4, 16, 48 or 256 children. |
| TCP connections | `guest/net/tcp_conn.mlir` chains stable records in 1,024 buckets. Packet processing reads under RCU; updates use striped locks. |
| IP longest-prefix match | `guest/net/route.mlir` uses a Poptrie per family: a 4,096-slot direct root and six-bit strides with population-count indexing. Writers replace affected subtries under RCU. |
| TCP and QUIC ranges | `guest/lib/container/rangetree.mlir` keeps sorted low and high arrays of disjoint half-open ranges. Touching ranges merge. At the limit the caller's policy determines whether to fail, drop the lowest range or merge across a gap. |
| I/O virtual addresses | `guest/mm/iova.mlir` uses Vmem boundary tags, power-of-two free lists and a hash of allocated starts. A first-fit search handles requests that miss the immediate-fit lists. |
| CPU masks and object sets | `guest/lib/container/bitset.mlir` supports atomic word updates. `guest/lib/container/roaring.mlir` groups sorted object IDs by their high 48 bits; low parts use arrays through 4,096 entries, then 8 KiB bitmaps, or runs when smaller. Intersections use merge, galloping, bit probes or word-wise AND according to the operands. |
| Static lookups | Shell command dispatch uses a generated minimal perfect hash followed by key recognition. Kernel symbols instead require the predecessor of an address, found by binary search in `guest/core/ksyms.mlir`. |

Approximate membership is a negative pre-check. `guest/net/dnsblock.mlir` checks a name and its parent suffixes with a host-built Xor8 filter, then verifies hits against the exact table in Eytzinger order. The store's mutable fingerprint index uses a blocked Bloom filter per shard: ten bits per expected key, six probes within one 512-bit block. Deletion does not clear shared bits; the filter is rebuilt as it outgrows its sizing. A candidate for full-chunk deduplication still needs matching length and decoded bytes. See `guest/lib/container/xor8filter.mlir`, `guest/lib/container/bloom.mlir`, `guest/layout/store.mlir` and `guest/store/object.mlir`.

### 26.4 Allocation, caching and storage structures

| Use | Representation and cost |
|---|---|
| Physical pages | `guest/mm/phys.mlir` splits and coalesces buddy blocks per NUMA node. `guest/mm/pagecache.mlir` caches up to 64 local single pages per CPU, refilling and draining in batches of 32. |
| Common allocations | `guest/mm/slab.mlir` provides 24 size classes from 16 bytes through 2 KiB plus typed caches. Each CPU has two magazines; depots and slab locks are per cache and NUMA node. Larger general allocations use aligned page blocks. |
| Variable-size buffers | `alloc_var` uses TLSF pools in 2 MiB areas. Two levels of bitmaps select a free list, and boundary tags allow constant-time neighbor coalescing. This bound excludes lock waits and acquiring new areas (`guest/mm/tlsf.mlir`). |
| Cold small objects | `guest/mm/mesh.mlir` randomizes slots. SplitMesher pairs detached frames with disjoint occupancy, copies live objects at unchanged offsets and remaps spans. A batch requires two TLB shootdowns but no pointer updates. |
| Scoped temporaries | `guest/mm/arena.mlir` bumps a pointer in the current chunk. Reset to a mark releases later chunks, including oversized allocations, while retaining reusable space. |
| Durable metadata | `guest/store/bptree.mlir` stores lexicographically ordered byte keys with shared prefixes in 4 KiB slotted nodes. Updates shadow changed paths. Object chunk entries reference extent IDs, so relocation need not rewrite the object. |
| Small overwrites | For ordinary byte objects, eligible in-place edits under 512 bytes append delta records. The chain is bounded at 2,048 bytes; a larger change rewrites the chunk. Cleaning can fold deltas unless a snapshot still needs the shared version. |

`guest/store/cache.mlir` shards the decoded cache by key, rounding twice the CPU count up to a power of two. Each shard has a capacity in chunks. The default W-TinyLFU admits from a window SIEVE to a main SIEVE by comparing frequency estimates with the main victim. Alternatives are S3-FIFO with a ghost queue and plain SIEVE with a visited bit and a moving hand. [A38] [A39] [A40]

A key hit reads the index under RCU. SIEVE marks the visited bit; striped rings defer frequency and S3-FIFO updates to the shard-lock holder. A full ring can lose an access sample, not the cached bytes. A separate ghost ring tracks recently evicted keys to estimate the benefit of more capacity. A fingerprint index can find resident content under another key (§25.3).

`guest/store/cleaner.mlir` scores sealed segments by `(1 − u) × age / (1 + u)`, where `u` is the live fraction (Rosenblum and Ousterhout, ACM TOCS 1992). A scan selects victims; workers check segment summaries against the trees and relocate survivors by shard. Reuse waits for live references to disappear and the reader epoch to drain (`guest/store/store_api.mlir`).

### 26.5 Network, timers and placement algorithms

`guest/net/txsched.mlir` applies weighted deficit round robin across eight classes with optional token buckets. Each class hashes flows into 128 FQ-CoDel queues, so flows can collide. Each queue has its own deficit and delay control; packets carry earliest departure times with a scheduling tolerance. [A22]

`guest/net/netdrv.mlir` uses negotiated RSS or the device's automatic multiqueue steering. Maglev fills the RSS table by having each owner walk its permutation and claim one free slot per round. Transmit prefers the known flow owner, then the reverse-flow RSS mapping, otherwise a Maglev table of active pairs. On one pair with multiple CPUs, `guest/net/steer.mlir` can enable software steering as queue delay rises. Jump consistent hashing initializes its 128 groups. The controller moves a group only after sustained skew, subject to residence and load limits, and drains the old owner during handoff. [B58] [B59]

| Question | Summary |
|---|---|
| How long did sampled operations take? | `guest/core/trace.mlir` merges DDSketch bucket counts per CPU and latency kind. `guest/lib/sketch/ddsketch.mlir` uses 2,219 logarithmic buckets, a separate zero count and exact extrema. The target relative error is 1%; four samples at a time use an approximate vector logarithm. [B60] |
| How have rates varied since boot? | `guest/core/metrics.mlir` feeds per-second switches, interrupts, receive bytes and transmit bytes into separate KLL sketches. `guest/lib/sketch/kll.mlir` uses randomized compaction, `k = 256` and storage for 1,184 values. `stats --history` reports estimated p50 and p99 and the exact maximum. [B61] |
| Which domain suffixes occur most often? | `guest/net/dnstop.mlir` counts up to the eight shortest label suffixes per query and probes the 16-candidate map in a batch. `guest/lib/sketch/cms.mlir` uses conservative Count-Min updates. The resolver's five rows of 2,048 counters target one-sided count error of 0.2% of counted suffixes at 1% failure probability. [B62] |

Exact deadlines use a per-CPU four-way min-heap with a slot index per timer (`guest/sched/timer.mlir`). Coarse timers use four levels of 64 slots at a 1 ms base tick (`guest/sched/wheel.mlir`). Insert and cancel are constant-time wheel operations, but many callbacks can expire together. One advance runs at most 64 callbacks and requests another batch 50 µs later if needed.

`guest/sched/distribute.mlir` first tries the CPU running a child awaited by a joiner, then samples two of the nearest four CPUs and targets the fuller deque. A steal takes up to half the deque, at least one and at most eight items when available. The wider search uses per-node work masks and topology order: SMT sibling, last-level cache, package, then NUMA distance. For persistent imbalance the tick compares queue length and measured queue delay with the migration cost at that topology level. [D13]

### 26.6 Compiler data structures

The host passes use LLVM's compact vectors, dense maps and worklists. `compiler/lib/Transforms/EqSat.cpp` represents equivalence classes with union-find and hash-consed expressions. `compiler/lib/Transforms/StackLifetimes.cpp` propagates capture from a callee parameter back to dependent caller parameters, enqueueing each at most once. For each eligible stack object, one forward and one backward graph traversal cost `O(blocks + edges)`. LLVM manages its own dominance and memory analyses. These structures are compiler state, not guest metadata. [A56] [B15] [A48] [C32]

## 27 Host configuration and performance

### 27.1 vCPU and backend placement

`qemu_base` in `tools/lib.sh` defaults to Q35 with KVM, the host CPU model, 1 GiB of RAM and four vCPUs (`MACHINE`, `CPU`, `MEM`, `CPUS`). The guest brings up the application processors in parallel after the boot CPU establishes shared state (§30.3). The topology seen by `guest/sched/topology.mlir` describes the VM, not the host capacity reserved for it. `tools/cases/numa.sh` presents four cores across two nodes; `tools/cases/smt.sh` presents two sockets of two cores with two threads per core, one node per socket.

For latency-sensitive work, place vCPUs on distinct physical cores before using SMT siblings. Leave execution capacity for QEMU IOThreads, vhost workers and graphics work. Keeping the backend and its memory on the vCPU's NUMA node can reduce remote accesses; putting both runnable threads on the same saturated core can instead delay completions.

With `PIN_CPUS` set, the harness's `boot` helper locates QEMU's named threads. For a list of *n* host CPUs, it pins vCPU *i* to entry `i mod n` and IOThread *j* to entry `(vCPU count + j) mod n`, then reads back the affinities with `taskset`. Short lists wrap; this neither reserves cores nor pins external workers. `tools/run.sh` executes QEMU directly and does not perform this post-launch pinning. See [Build and run](BUILD.md) for launch options.

### 27.2 Network backend

The backend determines which parts of the packet path a case exercises:

| Case in `tools/cases/` | Path |
|---|---|
| `net-user` | QEMU user-mode networking, one queue pair even with `mq=on`. |
| `net-mq` | QEMU virtio-net with `tools/vhost/net_backend.py` as a four-pair vhost-user netdev; automatic steering, checksum and segmentation offloads, merged receive buffers. |
| `net-rss` | The same helper models the whole four-pair device, including RSS, hash reports and notification coalescing. Large receives use a single large buffer rather than merged buffers. |
| `net-tap` | TAP with `vhost=on` in a private user and network namespace. The kernel moves frames, dnsmasq serves DHCP and the namespace's Linux stack provides the TCP and UDP peer. The case requires read-write access to `/dev/net/tun` and `/dev/vhost-net` and permission to create the TAP. |

`guest/net/netdrv.mlir` creates at most one pair per CPU, bounded by the device maximum and `MAX_CPUS`. With multiple pairs it programs RSS using a Toeplitz key and a Maglev indirection table when supported, otherwise requests automatic steering with `VQ_PAIRS_SET`. Transmission follows the flow owner's pair (§10.2), not necessarily the submitting CPU. Offloads are negotiated by direction. Results on the user-mode path do not characterize multiqueue steering or kernel forwarding.

### 27.3 Storage backend

The harness's raw disk files avoid an additional copy-on-write image format. The underlying filesystem can still allocate or copy blocks. With multiqueue negotiated, `guest/io/blk.mlir` creates `min(num_queues, CPU count)` request queues and submits on `CPU id mod queue count`. `tools/cases/storage-mq.sh` maps the scratch disk's four queues round-robin over two IOThreads. Guest queue count and host execution concurrency are separate choices. [D27]

`disk_mode` in `tools/lib.sh` selects the file-backed disks' cache and asynchronous I/O modes once per run. An `O_DIRECT` open **and** an aligned 4 KiB write must succeed for `cache=none`; otherwise the default is `writeback`. A QEMU file-open probe selects `io_uring` when available, otherwise `native` with direct I/O or `threads` with writeback. `R0_DISK_CACHE` and `R0_DISK_AIO` can override these choices, but native AIO requires direct I/O and the harness does not offer modes that discard flushes.

Bypassing the host page cache does not establish durability. The disk commit path in `guest/store/store_log.mlir` writes changed ranges, flushes, writes the commit record and flushes again before acknowledgement. More IOThreads may help independent transfers without reducing this dependency chain.

### 27.4 Memory and clocks

QEMU normally supplies ordinary RAM. `HOST_MEM=prealloc` faults in a memfd backend before execution; `HOST_MEM=hugetlb` requires enough free host 2 MiB huge pages. `HOST_NODE` binds the backend to a host NUMA node. Cases supplying their own RAM decide how it is backed: `vhost_mem` uses a shared memfd, and it and the `numa` case use `mem_backend` to apply the same options. The `hostmem` and `hostmem-hugetlb` cases inspect the host mappings. Preallocation alone does not prevent swapping.

`guest/core/clock.mlir` registers KVM clock and steal-time records where supported. With `PVCLOCK_TSC_STABLE`, all CPUs read the boot CPU's record. Otherwise readers use the local pvclock with interrupts disabled and a global atomic maximum to prevent time going backwards across migration. Without the KVM clock source the guest uses the TSC. Frequency comes from pvclock, CPUID leaf `0x16` or calibration against HPET, in that order. `guest/core/lapic.mlir` uses TSC-deadline mode when available and a calibrated LAPIC one-shot counter otherwise. [D28]

With KVM poll control, `guest/io/haltpoll.mlir` disables host halt polling for that vCPU and permits a guest window of up to 200 µs when no other vCPU was marked idle at entry. Recent virtqueue polling counts against this window. Without poll control the guest leaves halt polling to the host. Neither polling nor the choice of clock makes a descheduled vCPU run on time. [D29]

### 27.5 GPU and sound backend

The serial shell needs no GPU. A virtio-gpu display can use CPU rasterization and 2D commands. On a 3D-capable device `guest/render/compositor.mlir` normally uses virgl; `render=venus` requests Venus first, with virgl as the fallback if setup fails. These paths depend on the host renderer and driver. A cross-domain rutabaga device without 3D can instead present CPU-rendered frames in a host Wayland window through `guest/render/wayland.mlir` (§16.2). [D06] [D30]

`guest/virtio/snd.mlir` accepts playback queues of 2–16 periods of 20 ms. `guest/media/mediasched.mlir` normally queues four periods (80 ms) and uses sixteen (320 ms) for the boot chime. Greater depth absorbs more scheduling jitter at the cost of queued audio. Neither the period nor the queue depth measures latency through QEMU and the host audio system.

### 27.6 Host helpers

`tools/verify.sh` assigns distinct ports within a run through `tools/hostpeer.py`. For cases with a helper, the driver waits for `READY` before booting; `start_vhost` in `tools/lib.sh` waits for the backend socket. Parent-death signals and tagged process cleanup cover helpers and QEMU. The host libraries separate QMP replies and events (`tools/qmp.py`), packet construction (`tools/pkt.py`) and network peer services (`tools/netpeer.py`, `tools/tcp_peer.py`).

`tools/vhost/vhost_user.py` handles the vhost-user protocol on a control thread. Each started split ring has a worker that waits on its kick eventfd, runs the device hooks and signals the call eventfd when required. A timer thread handles periodic work. Stopping a ring joins its worker before replacing or discarding ring state. Ring and device locks protect different state. Workers can overlap blocking operations even with the Python GIL; parallel execution of Python code requires a free-threaded interpreter with the GIL disabled.

## 28 Worked simultaneous execution scenarios

### 28.1 Eight-vCPU example with flexible roles

This is one possible instant on an eight-vCPU guest with suitable devices, not a partition of CPUs or a description of a particular test boot.

| vCPU | Running now | What frees it for other work |
|---|---|---|
| 0 | Receive and steer frames on pair 0 | The receive task drains its handoffs and waits. |
| 1 | Receive on pair 1 | The pair runs out of frames. |
| 2 | Process input and run a shell stage | The stage blocks on its output pipe. |
| 3 | Commit a store shard | The commit waits for a flush. |
| 4 | Prepare chunks for an object write | The parallel loop finishes its range. |
| 5 | Rasterize a stolen range of tiles | The range completes. |
| 6 | Run application computation | A reschedule request takes effect at a preemption point. |
| 7 | Refill the audio queue | The player sleeps until its next period. |

The receive task for pair *k* prefers CPU `k mod CPU count`; this is soft affinity, not pinning (`guest/net/stack.mlir`). Idle CPUs can steal eligible I/O and batch tasks and ready frames (`guest/sched/distribute.mlir`). The CPU renderer splits active tile ranges lazily, so it need not assign a range to every CPU before starting. Presentation still depends on completing every required range (`guest/render/frame.mlir`).

Interrupt routing is distinct from task placement. In `guest/io/virtio.mlir` a queue created with owner `-1` can move its vector on the first submission after `DRIVER_OK`. Queues may share an MSI-X entry, and devices without MSI-X use polling. The queue's reaping flag admits only one active consumer of used entries.

### 28.2 Shell pipeline that downloads and transforms data

In `net http <host> | grep <pattern> | wc`, the shell resolves commands through the generated perfect hash before launching the job. The HTTP stage and the **fused** `grep`/`wc` group run as two interactive tasks. Adjacent synchronous transforms call the next step directly, without an intermediate pipe or record copy. See `guest/apps/shellpipe.mlir`, `guest/apps/shell.mlir` and `guest/apps/shjob.mlir`.

Across tasks a 4 KiB single-producer, single-consumer pipe carries typed records. A full pipe blocks the writer, not the whole pipeline. Each endpoint re-arms its wait object and checks the ring again before sleeping. Closing the writer gives the reader end-of-stream after buffered data; closing the reader makes writes fail with `-EPIPE`. A fused `head` reaching its limit signals the same early stop to its producer. The session waits for a foreground job to end or stop; a trailing `&` leaves it running in the background. See `guest/sync/pipe.mlir`.

### 28.3 Graphics and audio during bulk I/O

Console-focused keyboard text and serial input share an ordered 256-byte queue. A UTF-8 character from the UI enters whole or is dropped if it will not fit; serial reception pauses when full. Pointer events and focus handling go through the UI layer, not the console byte stream (`guest/io/input.mlir`, `guest/io/ui.mlir`).

The compositor accumulates damage, presents at most one frame per interval on a 60 Hz grid and keeps one presentation in flight. CPU rendering bins the affected tiles and accounts for stale regions of the back surface. Meanwhile the audio deadline task wakes on a 20 ms schedule and refills periods consumed by the device. Its graph uses preallocated scratch and period buffers. A late interrupt, a non-preemptible section or a host scheduling delay can still cause an underrun.

`guest/io/blkfair.mlir` charges sectors by deficit round robin across synchronous reads, synchronous writes and commit dependencies, bulk transfers, and speculative read-ahead. Empty classes lose unused credit. The depth limit in `guest/io/blkqueue.mlir` bounds commands in flight; sharing applies when dispatching new requests, not by preempting a command already at the device.

### 28.4 One long-running native command

A compute-heavy shell stage runs as a stackful task. Under contention the scheduler's 1 ms tick can request rescheduling as the task spends its slice; preemption occurs at interrupt exit when allowed. A wake-up can also request rescheduling, and the tick can stop when a lone task needs no periodic accounting. Interrupt stubs preserve extended processor state (`guest/sched/idle.mlir`, `guest/core/xstate.mlir`).

The task's guarded 64 KiB stack and saved registers are private execution state, not an address-space boundary. Other tasks can access shared data with the appropriate synchronization. Explicit fork/join work can use other CPUs; a serial call chain does not become parallel merely because other CPUs are idle (`guest/sched/task.mlir`).

### 28.5 A stalled backend or temporarily descheduled vCPU

On an isolated synchronous read, `guest/io/blk.mlir` can poll the submitted queue for up to 200 µs while there is no competing runnable work, then sleep until completion. The device watchdog handles timeouts instead of a per-read timer. It checks the oldest posted command on each request queue. A command beyond the device timeout (default 10 s) triggers a device reset. The transport freezes the queues and collects requests in preallocated drain arrays. It waits for the device to stop using buffers before releasing them. Successful reset completes collected requests with `-ETIMEDOUT` and permits backlog dispatch; a failed reset or reinitialization tears the device down and reports `-EIO`. This block watchdog differs from synchronous virtqueue timeout recovery, which can reset just one queue when supported (§8.4).

When KVM reports a preempted vCPU, idle wake-ups prefer other available CPUs and a CPU with nothing queued can pull migratable work from behind the stalled vCPU. It cannot take over the running task, bypass a held lock or consume a queue already held by another reaper. Thus independent tasks can proceed, but work that depends on the stalled resource may still wait.

## 29 Concrete low-level coordination algorithms

### 29.1 Completion-before-wait and wait-before-completion

A wait object contains a lock, a signalled bit, a result and a FIFO of waiter records (`guest/sched/wait.mlir`). Registration checks the bit under the lock. If already signalled, the caller can consume the result without suspending. Otherwise it links its own record and, for a stackful task, marks itself blocked. The waker publishes the result and detaches the entire list under the same lock. It then unlinks each record **before** waking its owner, which may immediately release that storage.

Two more transitions prevent simultaneous execution on two CPUs:

- `guest/sched/task.mlir` keeps `on_cpu` set through switch-out until the outgoing context has been saved. A wake-up cannot publish the task for execution before that point.
- `guest/sched/continuation.mlir` moves an idle frame to queued, but a running frame to notified. Only after resume returns does its executor move notified to queued. Further notifications of an already queued or notified frame do not enqueue it again.

### 29.2 Virtqueue notification suppression

`guest/io/vring.mlir` fills data and descriptors before publishing the available index (split) or the head descriptor's flags (packed). A store-to-load fence orders publication before the check for a required kick. With event-index suppression the crossing test is `(u16)(new - event - 1) < (u16)(new - old)`: the event lies in `[old, new)` across 16-bit wrap. Packed rings encode position and wrap together. Without event indexing, the driver checks the layout's notification flags. [S06] [S34]

`guest/io/virtio.mlir` collects up to 32 completions per queue-lock hold and dispatches them outside that lock. An MSI-X handler reaps once and can wake a poll task for its entry. The task yields between adaptive windows, ending a round on contention, after two empty windows or after 200 µs. Re-arming notifications includes an ordered recheck of used progress, so a completion racing with re-enablement does not require another interrupt. Where no poll task is available the entry can remain interrupt-driven.

### 29.3 Read-mostly publication and retained-memory policy

The reader's permitted lifetime determines the reclamation scheme:

- **Short, nonblocking reads.** Publish a fully initialized replacement, then retire the old object with `call_rcu`. `rcu_read_lock` disables preemption; readers must not block. Context switches and idle passes supply quiescent states. Each CPU batches its callbacks and requests a grace period starting after detachment. A shared sequencer can satisfy several batches with one grace period; per-CPU tasks invoke the callbacks (`guest/sync/rcu.mlir`).
- **Store reads that can sleep.** Enter the volume's reader epoch before copying a location, then leave after using it. Segment reuse waits for the old epoch's per-CPU entry and exit counts to balance. This grace period can sleep and is independent of general RCU (`guest/store/store_api.mlir`).
- **Pools that must recycle despite a stalled reader.** A task publishes a pointer in a hazard slot and re-reads its source until both agree. A retirement scan can free objects absent from every slot; a stalled reader protects only its announced objects (`guest/sync/hazard.mlir`, §39.4; Michael, IEEE TPDS, 2004).

An indefinitely stalled participant can delay an entire epoch. A store snapshot, by contrast, retains logical versions intentionally and can outlive any of these read sections.

### 29.4 CoW relocation and reference ownership

An object's shard owns its extent descriptors and reference counts. Clones and snapshots can refer to the same extent. A logical write installs new content or shares a verified duplicate; it does not overwrite shared bytes. Cross-shard transactions acquire participating shard locks in ascending order and use two-phase commit for durability (`guest/store/object.mlir`, `guest/store/txn.mlir`).

`guest/store/cleaner.mlir` selects a batch of victim segments and distributes relocation by shard, subject to the resource controller's parallelism limit. The cleaner checks segment summaries against live tree entries, marks still-referenced tree nodes for copy-on-write and reads and verifies surviving extents. Under the shard lock it rechecks each old location before appending the replacement and changing the descriptor. Relocation preserves the extent ID, so references in live and historical chunk versions need no rewrite.

The shard returns old space only after durable commit. A segment still containing a required checkpoint or commit record remains allocated. Reuse also waits for readers that could have copied an old location (§29.3).

### 29.5 Compression pipeline scheduling

`prepare_all` in `guest/store/object.mlir` prepares affected chunks outside the shard lock. The writer handles a single chunk directly. For *n* chunks, `work.parallel_for` uses grain `ceil(n / 8)`, at most eight stealable units. Results occupy separate status slots; the first error in chunk order wins regardless of finish order. Installation revalidates the plan under the shard lock and retries preparation on conflict. Small overwrites can use bounded deltas instead of recompressing the base (§14.3).

For full byte-object chunks, `guest/store/codec.mlir` weighs raw storage, LZ4 levels 1 and 9, and Zstandard level 3. `guest/store/extent.mlir` retains a compressed representation only if it occupies at most 90% of the logical length. During relocation the cleaner can try Zstandard level 19 for eligible cold extents (default age one hour), keeping an improvement. Automatic passes defer this work under overload; explicit cleaning does not. Typed column extents keep their own encoding.

Chunk preparation charges the writer's job. Cleaning and cold recompression charge the volume's maintenance job even when a writer initiates a pass. `store_stat` selectors 34 and 35 report maintenance CPU nanoseconds and chunks prepared by helpers respectively. Range reads can reuse decoded extents from `guest/store/cache.mlir` rather than decode the same bytes again.

### 29.6 Scheduler selection and fairness bookkeeping

For ordinary tasks, virtual runtime advances by `runtime × 1024 / weight`. A task is eligible at or below the queue's weighted mean *V*. Among eligible tasks, EEVDF selects the earliest virtual deadline, `vruntime + slice × 1024 / weight`. `guest/sched/eevdf.mlir` scans a compact array through eight entries, switches on overflow to a deadline-ordered treap augmented with subtree minimum vruntime, and returns to the array at four entries. Treap selection takes expected `O(log n)` time. [A24]

Migration carries bounded lag relative to the source mean, not an absolute virtual time. With destination weight *W* before insertion and task weight *w*, placement at `V + lag × (W + w) / W` on a nonempty queue compensates for the change to the mean when the task joins. Positive lag denotes excess service. A sleeper retains debt but does not bank credit. These are per-queue decisions, not a global EEVDF order.

Runnable deadline tasks take precedence in earliest-absolute-deadline order. A hard constant-bandwidth server throttles exhausted tasks and accounts for overruns at replenishment; the wake rule prevents saved budget from exceeding the reserved rate (Abeni and Buttazzo, 1998). Continuations execute on ordinary tasks created on demand per CPU and class. I/O and batch frames can migrate between executors; interactive frames stay with their last executor.

## 30 Source tree and build

### 30.1 One repository, one guest program

The directories organize source, not runtime services or protection domains. Application code calls storage, network and device routines in the same guest address space.

| Area | Responsibility |
|---|---|
| `compiler/` | Host dialects, passes, Transform schedules, `r0-opt`, `r0-gen`, `r0-lower` and compiler tests. See [Dialects](DIALECTS.md). |
| `guest/boot/`, `guest/core/`, `guest/acpi/`, `guest/mm/` | PVH entry, CPU and platform setup, interrupts, clocks and memory management. |
| `guest/sched/`, `guest/sync/` | Execution, timers, scheduling, synchronization and reclamation. |
| `guest/io/`, `guest/virtio/` | PCI, DMA, interrupt routing, virtio transport and device drivers. |
| `guest/net/`, `guest/store/`, `guest/crypto/`, `guest/lib/` | Network protocols, persistent storage, cryptography and shared algorithms. |
| `guest/media/`, `guest/render/`, `guest/desktop/`, `guest/apps/` | Media, rendering, desktop, shell and commands. |
| `guest/layout/`, `guest/test/` | Shared layout definitions and constants; test-only sources and runner. |
| `build/`, `tools/`, `docs/` | Build and link machinery, host harness and helpers, and project documentation. |

### 30.2 Build flow

`build/build.sh` drives the build. `build/toolchain.sh` pins `llvmorg-23.1.5` and applies `build/llvm-patches/` to the shared LLVM, MLIR, LLD and BOLT source tree. For prerequisites, commands and overrides, see [Build and run](BUILD.md).

1. `r0-gen` produces the layout plan, tables and generated modules, including fonts, Unicode data, trust store, DNS blocklist, shell command hash, audio schedule and SPIR-V shaders. Test builds also generate the registry and test data.
2. `r0-lower` lowers the union of requested source sets in one parallel process. Each module remains a separate compilation unit. A named Transform schedule runs before `ring0-guest-lowering` (`compiler/lib/Conversion/Pipeline.cpp`), using tuned parameters when present. Translation and the ThinLTO pre-link pipeline produce content-cached bitcode. Layout definitions and shader sources are inputs, not ordinary guest compilation units.
3. `r0-gen abi` checks declarations against definitions per image. LLVM Lint examines linked shards. These checks run alongside the variant links; they do not prove the absence of undefined behavior. Normally the compiler lit tests also run alongside the guest build. `R0_COMPILER_DIR` uses a prebuilt compiler and skips rebuilding and testing it locally.
4. `ld.lld` links baseline x86-64 and x86-64-v3 copies using ThinLTO, the kernel code model, safe identical-code folding and hot/cold splitting. `build/linker.ld` reserves space for each copy's symbol table. `build/fatelf.py` combines nonoverlapping load segments into one ELF, retaining the baseline PVH note. The loader loads both copies; the boot entry selects one according to the exposed CPU features. Separate variant ELFs retain their symbols.

Normal image targets publish the newly linked files after the applicable checks succeed. The optional profile-guided build adds instrumentation, training, profile use and BOLT (§24.5). Compiler tools and host libraries do not run in the guest.

### 30.3 Implementation dependency order

`guest/core/kernel.mlir` separates initialization that must precede ordinary task execution from work that can block or run concurrently:

1. `system_init` establishes boot CPU state, console, memory map, paging and allocators, firmware tables, interrupt handling, clocks and PCI enumeration. It starts the application processors in parallel, establishes topology and the boot CPU's tick, enables interrupts and starts RCU.
2. `system_start` runs in task context with the other CPUs online. It starts console output and probes devices. IOMMUs bind first. Single-instance drivers probe their functions in PCI order; block and input devices probe concurrently but take their numbers in PCI order (`guest/io/device.mlir`).
3. After entropy initialization, a work group starts the store, resource controller, NMI watchdog and network stack concurrently. The IPv6 stable-address secret is loaded after the group because it resides in the store. Neighbor discovery waits for that secret; IPv4 and receive processing need not.
4. Production startup proceeds to network servers, display and desktop services, audio, metrics and the shell, subject to available devices and boot options. `desktop=off` omits the desktop. The test entry in `guest/test/runner.mlir` shares `system_init` and `system_start`, then runs selected tests instead.

### 30.4 Deliverables

The standard outputs are `build/out/os.elf` (production) and `build/out/test/os.elf` (test). The optional optimized images live under `build/out/pgo/`. A verification **case** is not necessarily one test-image boot: it may use the production image, shard selected tests across VMs, or run a sequence of boots that share disk or VM state. `tools/verify.sh` reports `PASS`, `FAIL` and `SKIP` separately. See [Verification](VERIFY.md) for selection, host prerequisites and logs.

The driver orders cases by estimated duration, longest first (Graham, 1969), using the last passing time or the boot timeout. It accounts for CPUs, RAM and concurrent VMs. EASY backfilling reserves an estimated start for a blocked head case and admits later cases that fit without delaying that reservation under the estimates (Lifka, 1995; Mu'alem and Feitelson, 2001). Exclusive cases run alone within the harness. `--jobs 1` serializes cases and suppresses sharding but does not rewrite a case's own concurrent boots.

`base` and `pgo` can divide the selected nonexclusive tests by rank modulo shard count; `test.exclusive` tests run only on shard zero. `suite=own` selects case-specific tests, while `suite=full` also includes generic ones. Required tests must report success across the case's logs. Independent boots can overlap; recovery steps that consume a preceding boot's state remain ordered.

## 31 Resource limits and memory costs

### 31.1 Useful initial values, not universal optima

The table distinguishes compiled limits, initial budgets and adaptive targets. In particular, a target does not reserve host capacity or guarantee a latency bound.

| Parameter | Value and scope | Source |
|---|---|---|
| CPUs and nodes | Four vCPUs by default; guest limits of 64 CPUs and eight NUMA nodes. | `tools/lib.sh`, `guest/layout/limits.mlir` |
| Ordinary slices | 1, 2 and 4 ms at interactive, I/O and batch weights respectively. Effective weight determines the slice. The 1 ms tick runs when needed. | `guest/sched/eevdf.mlir`, `guest/sched/idle.mlir` |
| Completion polling | Up to 32 completions per lock hold. Window starts at 20 µs, bounded to 1–200 µs; competing runnable work reduces it. | `guest/io/virtio.mlir` |
| Network receive | Up to one pair per CPU; target 128 ordinary buffers per queue, or 64 large buffers for guest TSO without merged buffers. | `guest/net/netdrv.mlir` |
| Block requests | With MQ, at most one queue per CPU. Depth starts at ring size; default command timeout 10 s. | `guest/io/blk.mlir`, `guest/io/blkqueue.mlir` |
| Store units | Byte objects use 64 KiB logical chunks; B+tree nodes are 4 KiB. Codec choice is per chunk (§29.5). | `guest/store/object.mlir`, `guest/store/bptree.mlir` |
| Timers | Per-CPU 4-ary heap for exact deadlines; four levels of 64 slots at a 1 ms base tick for coarse timers. | `guest/sched/timer.mlir`, `guest/sched/wheel.mlir` |
| Audio and graphics | 960 stereo frames at 48 kHz per 20 ms graph step; 64 × 64 pixel scene tiles. | `guest/media/mediasched.mlir`, `guest/render/frame.mlir` |
| Cleaning | Background free-space threshold 10%, reduced to 5% under overload. Writers reserve `min(shards, max(1, floor(segments / 8)))` segments for relocation. | `guest/store/cleaner.mlir`, `guest/store/segalloc.mlir` |
| Decoded chunk cache | `S = next_pow2(2 × CPU count)` cache shards; target `max(2, floor(total chunks / S))` per shard. Medium pressure halves capacity down to two; the monitor checks every 100 ms. | `guest/store/cache.mlir`, `guest/core/pressure.mlir` |
| Free page and task-stack caches | Up to 64 single pages and 16 free task stacks per CPU; a separate pool of up to 64 free stacks per NUMA node. | `guest/mm/pagecache.mlir`, `guest/sched/task.mlir` |

### 31.2 Queue and buffer memory arithmetic

For *N* split descriptors, `guest/io/vring.mlir` needs `16N` bytes for descriptors, `2N + 6` for the available ring and `8N + 6` for the used ring. At *N* = 256 that is 6,668 bytes before alignment and allocation rounding. Packed descriptors and their two event structures take `16N + 8` bytes. With indirect descriptors, **either** layout adds `N × 16 × 16` bytes of preallocated tables (64 KiB at 256 heads). These figures exclude per-head bookkeeping, tokens, drain state and payloads. [S06]

An ordinary receive buffer occupies 2 KiB, of which 1,792 bytes hold frame data. Eight queues at 128 buffers each therefore use 2 MiB of buffer storage, not 2 MiB of frame capacity. The shared packet pool grows in 2 MiB blocks of 1,024 buffers up to 4,096 buffers. Merged receives can chain these buffers. The large-buffer path instead targets 64 heap buffers per queue with room for 65,550 frame bytes each (`guest/net/netdrv.mlir`).

Per-CPU caches multiply retained capacity. At 64 CPUs, 64 cached 4 KiB pages each amount to 16 MiB before shared reserves. Each stackful task also needs a 64 KiB stack with an unmapped guard page. For a large population of suspended operations, `guest/sched/continuation.mlir` shares executor stacks and retains a coroutine frame per operation. Frame size depends on the state live across suspension.

### 31.3 Cost models that guide actual choices

- **Task grain.** For scheduling cost *C* and useful work *W*, the overhead fraction is `C / (C + W)`. Keeping it below 5% requires `W > 19C` before cache movement and contention.
- **Buffer lifetime.** Copying *B* bytes at effective bandwidth *M* costs approximately `B / M` in transfer time. Sharing avoids that pass but can retain scarce buffers. Compare byte-time held as well as bytes copied.
- **Queue depth.** In steady state, Little's law gives mean in-flight work `Q = λL` for throughput *λ* and mean time in system *L*. This estimates useful concurrency, not a latency guarantee or an instruction to fill the ring.
- **Cleaning.** At live fraction *u* below one, relocation moves `u / (1 − u)` bytes per byte reclaimed. The cleaner scores victims by `(1 − u) × age / (1 + u)`, favoring older segments with more reclaimable space (Rosenblum and Ousterhout, ACM TOCS, 1992).
- **Compression.** For logical size *B*, stored fraction *r*, expected decodes *R* and device write/read times *w* and *d* per byte, the estimated device time saved is `B(1 − r)(w + Rd)`. `guest/store/codec.mlir` compares this with encode time plus *R* decodes. A codec that saves space can still cost more time than raw storage.

### 31.4 How to interpret the starting parameters

Some choices are negotiated once per device initialization. For example, `guest/io/virtio.mlir` accepts `VIRTIO_F_RING_PACKED` when offered and uses that layout for the device's queues. `io.vq_publish`, `io.vq_kick` and `io.vq_reap` dispatch on the layout through `compiler/lib/Conversion/LowerLibrary.cpp`. Other choices, such as polling windows, vary with observed load. Changing a compiled storage unit is not equivalent to adjusting a live queue budget: the former also affects how persisted data is interpreted.

### 31.5 Decisions fixed by this revision

The target is a PVH-booted Q35/KVM guest with one shared ring-0 program, per-vCPU scheduling, direct calls, coherent shared memory, modern virtio PCI and copy-on-write object storage. Host placement, backend selection, negotiated features and adaptive resource budgets determine how much parallelism the workload can use. Compare them under the intended mix of foreground work, bulk transfers and durable commits rather than treating any one setting as universally optimal.

## 32 Execution, causal scheduling and lazy parallel work

### 32.1 One job can cross the entire system

A **job** accounts for a unit of activity, such as a shell command line. It is not a process, a security principal or a scheduling class. A **task** is what a CPU schedules. A **continuation** can suspend without retaining a dedicated task stack; an executor task resumes it. `guest/layout/task.mlir` defines the 64-byte reference-counted `@sched_job` and the 832-byte `@task`, separate from the task's 64 KiB stack.

`guest/apps/shell.mlir` creates a scheduler job around command-line execution. A task can have no job, inherit its spawner's job, or change jobs with `sched_job_switch`. A continuation frame holds a reference to its originating job; the executor switches to that job around each resume. A direct call needs neither a new job nor an accounting message. Subdividing work changes how it runs, not where its CPU time is recorded (`guest/sched/job.mlir`, `guest/sched/task.mlir`, `guest/sched/continuation.mlir`).

`sched_charge` in `guest/sched/eevdf.mlir` adds elapsed task-clock time to the task and its job. Fairness is **per task**: interactive, I/O and batch tasks advance virtual runtime by `runtime × 1024 / weight`. Deadline tasks spend a constant-bandwidth-server budget instead. A job total is not a group scheduling quota. `sched_job_progress` counts completed and planned units separately; runtime parallel loops report iterations. The shell's `cpu` command shows the preceding line's job statistics alongside per-CPU and per-node measurements (`guest/apps/cmd_cpu.mlir`).

### 32.2 Account interrupt and completion work accurately

The per-CPU task clock is monotonic time less accounted interrupt and host steal time, clamped so it never goes backwards. External interrupt entry freezes it; exit adds the handler interval, less any steal time inside it, to the CPU's interrupt bucket. A tick inside a handler can charge the interrupted task up to entry without charging it for the handler. The idle task's searching, polling and halted time counts as idle rather than ordinary task service (`guest/core/idt.mlir`, `guest/sched/account.mlir`). [E01]

Where KVM offers steal time, `guest/core/clock.mlir` reads each vCPU's record. The counter measures time the host kept the vCPU runnable but not running; the `preempted` byte guides placement and mutex spinning (§39). Without that feature the scheduler has no such host signal. Deadlines and timeouts use monotonic time, not the task clock: a host pause can still make a response late.

For a flat-combining pass (§6.5), `guest/core/delegate.mlir` times each compatible run once using the combiner's own CPU time. Each request has cost one unless the handler supplies a different cost, such as bytes processed. `sched_job_transfer` moves the proportional shares for other jobs off the combiner's job. The combiner's own scheduling charge does not change.

Placement uses measurements rather than trying to subtract cache misses or contention from service time:

- `guest/sched/distribute.mlir` folds enqueue-to-pick delay into a per-CPU exponentially weighted moving average (EWMA), weighting the new sample by 1/8. A wake-up can move an interactive task from a busy CPU with high delay to an idle CPU sharing its last-level cache, preferring a whole idle core. Tick-time migration also considers topology costs (§39.9).
- `guest/sched/membw.mlir` estimates streaming rates from bytes reported by compression, rendering and scaling paths, not hardware counters. For a task without affinity or a deadline, a rate of at least 1 GB/s can trigger a move to a less loaded NUMA node with an idle CPU, or away from another heavy SMT sibling to a whole idle core. The per-task interval between bandwidth moves is at least 50 ms.

### 32.3 Propagate urgency through real dependencies

A blocked task can lend its urgency to a mutex owner, a joined child or a flat-combining holder. `guest/sched/urgency.mlir` follows recorded mutex and join edges for up to eight steps. It stops at a task already as urgent and can stop early if it cannot safely acquire the next lock. The combiner's identity is read through a hazard pointer (§39.2). An ordinary direct call has no wait edge.

Urgency is an EEVDF weight: batch 1024, I/O 1536, interactive 2048. A deadline waiter lends 4096, **not** its deadline or reserved CPU budget. A higher effective weight slows virtual-runtime growth and changes the virtual deadline. Reweighting uses the task's owning run queue, not a possibly stale last CPU; a task between queues carries the loan to its next placement. EDF tasks are not reweighted. [E02]

The loan has a 10 ms receiver CPU-time budget. On unlock, `guest/sync/mutex.mlir` recomputes the old owner's remaining boost from contended mutexes it still holds and accounts for waiters at the new owner. A combiner relinquishing its lock also recomputes its boost. Donation can shorten a dependency wait but cannot accelerate a device or schedule a descheduled host thread.

### 32.4 Preserve parallelism until the compiler chooses its representation

`compiler/include/ring0/Work/WorkOps.td` describes explicit parallel operations. The guest pipeline (`compiler/lib/Conversion/Pipeline.cpp`) splits caller-started continuations, expands higher-level work operations and lowers the result with `ring0-lower-work` (`compiler/lib/Conversion/LowerWork.cpp`). The operations have different lifetime contracts:

| Operation | Execution and completion |
|---|---|
| `work.spawn`, `work.join` | A stackful child returns an `i64`. Join a successful handle exactly once to collect the result and release it. `on` pins the task; `near` requests a preferred CPU but permits stealing. |
| `work.group_new`, `work.group_spawn`, `work.group_wait` | Children report to a shared group rather than returning individual results. The wait seals and releases the group. |
| `work.parallel_for`, `work.parallel_reduce` | Independent iterations run over a half-open range. The caller waits for completion; a reduction combines partial results. |
| `work.start` | Create and queue a detached continuation. The body does not run inline; starting can fail for lack of memory. |
| `work.run` | Start on the calling task's stack. If the body actually suspends, transfer live state into a frame for later resumption. If frame allocation fails the caller can block instead, so this form requires a stackful caller. |
| `work.wait`, `work.wake`, `work.yield` | Waits and yields block or yield a task in stackful code. In a continuation they can suspend a frame; a wait already satisfied need not suspend. A wake makes waiters ready. |

The `work` task classes are interactive, I/O and batch. A deadline task needs a runtime and period supplied separately to `sched_spawn_deadline`. Continuations lower to LLVM switched-resume coroutines; CoroSplit determines which values survive suspension. Executors are created on demand per CPU and class. A frame notified while running is queued again after the resume returns, not resumed concurrently.

As in Tapir, retaining parallel structure in IR lets the compiler reason about it before outlining. The guest does not use Tapir instructions. The lowering outlines loops outermost first, passes captured values in an environment and marks independent accesses in the chunk loop for LLVM. Forks and joins become runtime calls; lazy splitting is a runtime decision (§32.6). [E03] [E26]

### 32.5 Work-first execution without imaginary zero-cost spawning

A normal I/O or batch spawn is **help-first**: the parent continues and publishes the child on its CPU's Chase–Lev deque. Interactive and deadline tasks go directly to a run queue, as do tasks placed by explicit affinity. The deque is a distribution layer, not a second fairness policy (`guest/sched/deque.mlir`, `guest/sched/distribute.mlir`). Owner operations and idle-loop steals run with interrupts disabled, using the C11 formulation of Le et al. (PPoPP 2013). Bit 0 identifies a continuation frame; bit 1 on a task pointer marks a lazy child. Ready I/O and batch frames can move to a thief's executor; interactive frames return to their executor.

- **Join.** An unpinned joiner that finds its child newest on its local deque can take it back and switch directly to its stack. This avoids queueing the child and registering the parent as a waiter. The joiner does not run an arbitrary deque item: that item could depend on something the parent does after the join. If the child is elsewhere and unfinished, the joiner waits and its CPU can try stealing first from the child's CPU (leapfrogging).
- **Admission.** A requested reschedule normally drains newest first until it encounters a lazy child younger than 4 ms. Yield admits the entire deque. On an ordinary block, exit or handoff return the scheduler can take the newest item, regardless of age, if the queue would otherwise idle. This favors depth-first execution locally while thieves take older, usually coarser work (§39.5). The age threshold is not an elapsed-time guarantee.
- **Group completion.** In `guest/sched/group.mlir` the count starts at `2^40`. The owner counts successful spawns privately; other splitters increment the shared count before publication. Children decrement on completion. The owner seals the group with one atomic addition of `spawned − 2^40`. Zero at seal means no wait; otherwise the last child signals the wait object. A group wait can suspend a continuation instead of blocking an executor. If a group or child cannot be allocated, group work can run inline.

### 32.6 Select grain using work, span and retained memory

For work *W*, dependency span *S* and *P* effective processors, `max(W/P, S)` is a lower bound before scheduling, memory traffic and host interference. More pieces help only if they expose enough independent work to offset their costs, including stacks retained until completion.

**Compile-time cutoff.** `ring0-lower-work` can turn a constant-trip-count loop or reduction into an ordinary inline loop if `trip count × iteration cost` fits `serial-budget` (default 4096, `compiler/include/ring0/Passes.td`). This is an operation estimate, not nanoseconds: a call counts as 32 regardless of the callee. An explicit `grain` or a `blocking` loop prevents this rewrite. An inlined loop need not block a continuation; a remaining parallel loop requires a stackful caller. This optimization does not turn `work.start` into `work.run`.

**Compute loops.** With no explicit grain, `guest/sched/pfor.mlir` times a first sequential chunk using the static cost to target 100 µs, capped at `ceil(iterations / (8P))` for *P* online CPUs. For the remaining *n* iterations it uses the larger of about 100 µs of measured work and `ceil(n / (8P))`, with a minimum of one iteration. With one CPU or at most one grain left, the caller finishes sequentially. Otherwise a worker splits off the upper half only when its local deque is empty; with work already visible it runs one grain and checks again. This is lazy binary splitting (Tzannes et al., PPoPP 2010). `work.parallel_reduce` folds each range from the identity and combines the partials after the group wait. The frame renderer's active-tile loop is a compute loop (`guest/render/frame.mlir`).

**Blocking loops.** A worker waiting on I/O would keep the rest of a lazily split range out of reach. `work_parallel_for_blocking` instead starts up to 16 workers including the caller, even on a single CPU. They claim grains by atomic increment, one iteration by default. `guest/core/pressure.mlir` uses this mode so a shrinker waiting on a device need not delay all the others.

**Library width.** Some callers separately use `sched_parallel_width` (`guest/sched/width.mlir`): one plus idle and searching CPUs, capped at the CPU count, reduced to one when recent host steal reaches 20%. This estimate is not the online-CPU count used by the generic grain calculation. `guest/test/sched/pfor_test.mlir` covers compute and blocking loops; `guest/test/sched/lazyrun_test.mlir` covers caller-started continuations.

### 32.7 A concrete interaction under simultaneous load

Consider `view <id>` while audio plays and the store cleans segments. Without the desktop, `guest/media/view.mlir` can reuse fitted pixels from the image cache. On the software decode path a child of the command's job decodes the image while the caller presents finished bands, at most once per frame for partial updates. Scaled JPEG decoding can combine color conversion with area scaling; other formats can scale bands after decoding. Eligible JPEGs can instead use the compositor's GPU conversion path. With the desktop running, the command opens a viewer window (`guest/apps/cmd_media.mlir`).

The audio player in `guest/media/mediasched.mlir` uses a deadline task with a 20 ms period. A runnable player with budget precedes EEVDF tasks on its queue, but a late wake-up can still cause an underrun. Cleaner reads use block class 2, the bulk class (`guest/store/cleaner.mlir`). The deficit round robin scheduler in `guest/io/blkfair.mlir` charges sectors across four classes; this is weighted service, not strict priority.

`resize <id> <w> <h>` fits the source inside the requested dimensions and stores a new PNG. `guest/media/resize.mlir` uses the segmented writer in `guest/media/codec/pngenc.mlir`:

1. Split the output into `mARK` row ranges, targeting about 256 KiB of filtered data per tile. A single tile runs inline; otherwise the command spawns batch tasks. Each tile scales its rows, filters them independently of the preceding tile, deflates a byte-aligned segment and computes its checksums.
2. Acquire scratch **before** spawning. The asynchronous arena (§33.5) has `max(1, min(parallel width, floor(64 MiB / instance bytes), tiles))` instances. This limits tile scratch, not the decoded image or output allocation. Tiles wait their turn to append one `IDAT` each, combine Adler-32 values in order and return their instances. The last tile finishes the stream checksum.
3. With a display and no desktop, finished tiles can update a rate-limited preview; a complete preview follows. With the desktop, the stored result opens in a viewer instead. Cancellation checked between launches stops new work, lets unstarted tiles skip processing and returns `-ECANCELED` after collecting outstanding tasks.

`guest/test/media/resize_test.mlir` compares decoded pixels with the area scaler and, for matching color types, compares the file with `png_encode`.

### 32.8 Per-CPU statistics and read-mostly network state

The network stack distributes frequent updates and keeps read-mostly tables cheap to inspect. This does **not** make every packet path lock-free. Connections, shared ports, pool refills and control-plane changes still need coordination.

| State | Distribution and synchronization |
|---|---|
| Statistics | `guest/core/pcpuctr.mlir` groups eight 64-bit counters per CPU cache line. An atomic add remains correct if the task migrates after reading its CPU number. `work.parallel_reduce` sums the lines on demand. A concurrent read is not a synchronized snapshot. Protocol, NIC, packet-pool, HTTP and QUIC statistics use these blocks. |
| Packet buffers and queues | `guest/net/netdrv.mlir` caches 16 buffer indices per CPU in front of a magazine depot backed by a shared queue (Bonwick and Adams, 2001). With multiqueue support, the driver creates at most `min(device pairs, CPUs, MAX_CPUS)` queue pairs. Receive ownership and flow handoff are described in §39.9. |
| Routes and neighbors | `guest/net/route.mlir` publishes route and address snapshots under RCU. ARP, IPv6 neighbors and path-MTU estimates use open addressing with per-slot sequence counters (`guest/net/seqtab.mlir`); readers retry conflicting updates without writing the slot. |
| IP and UDP | Atomic IPv4 datagrams use identification zero (RFC 6864); other IDs use hashed destination counters (RFC 7739 §5.3.2). Reassembly has eight lock shards (`guest/net/ip4.mlir`). UDP lookups use RCU and callbacks must not block. Updates lock the affected buckets; exclusive ports use atomic bitmap operations, while sharing sockets also use a shared-port lock (`guest/net/udp.mlir`). |
| TCP and HTTP | `guest/net/tcp_conn.mlir` uses 256 table lock stripes and per-CPU accept subqueues. Timer and loopback work goes to workers started near their CPUs (`guest/net/tcp_timer.mlir`). `guest/net/httpd.mlir` starts an acceptor near each subqueue's CPU; acceptors prefer their own queue but can take from others (Affinity-Accept). `work.run` begins a connection on the acceptor and allocates a frame on suspension. This favors locality without pinning the connection. |
| QUIC | A polled endpoint uses shard zero. `quic_ep_start` can run one worker per CPU up to 64. UDP callbacks route packet pointers to bounded shard mailboxes; a full mailbox drops the packet. Each shard serializes its connections' state. Consecutive 1-RTT datagrams of one connection can be opened in batches of up to eight. Coalesced packets within a datagram are processed in order because one can install keys needed by the next (`guest/net/quic/endpoint.mlir`). |

Independent cryptographic records may run inline, on scheduler tasks or on an eligible device according to the batch cost model (`guest/crypto/offload.mlir`, §11.3). Parallel processing does not transfer the connection's sequencing or transmission responsibilities.

DNS reply callbacks use the pending record as context and lock the record, not the whole pending list. DNS over TLS can pipeline up to 16 distinct query IDs per write and match replies by ID and question name in any order (RFC 7766 §6.2.1.1; `guest/net/dns.mlir`). ICMPv4 and ICMPv6 claim ping slots by compare-and-swap and complete them under the slot lock. The HTTP/3 client pool also claims slots atomically (`guest/net/quic/h3client.mlir`). `guest/test/net/netpar_test.mlir` covers counters, sequence tables, IP identification and the packet pool.

## 33 Joint resource allocation and asynchronous memory planning

### 33.1 Optimize the whole demand vector

A larger decoded cache can save device reads and decompression; more aggressive compression spends CPU to save I/O; deeper queues keep buffers live longer. HARE models cache-dependent resource demands, and uCache explores application-informed caching in a shared address space. [E05] [E06] The guest uses several concrete feedback loops, not a global optimizer for every resource.

| Controller | Observations | Decisions |
|---|---|---|
| `guest/core/resctl.mlir` | Mean queue delay and runnable tasks per online CPU, memory pressure | CPU and background levels, read-ahead shift |
| `guest/core/pressure.mlir` | Free physical pages relative to RAM in the memory map | Pressure level and reclaim rounds |
| `guest/store/ctl.mlir` | Cache ghost hits, load latency, queue delay, prefetch hits and device command rate | Chunk-cache capacity, cleaner compression width, device read-ahead limit and queue depth (§15.6) |

`guest/io/readahead.mlir` tracks streams separately. A read starting at the previous end grows the window, initially twice the read length with a minimum of eight sectors, then doubling up to the effective limit. A nonsequential read resets it. Any memory pressure or CPU level 2 halves the configured limit; fewer than 4096 free pages suppress the prefetch altogether without forgetting the stream. Actual block service is still shared by deficit round robin (§32.7).

### 33.2 A practical objective and control rule

Every 100 ms `resctl_step` compares observations with two CPU thresholds. Level 1 starts at 1 ms mean queue delay **or** two runnable tasks per CPU; level 2 starts at 4 ms **or** three tasks per CPU. The filtered level rises by one after three consecutive higher samples and falls by one after ten lower samples. Medium or critical memory pressure puts a floor of one on the background level. `guest/test/core/resctl_test.mlir` exercises this state transition with explicit observations.

The background level changes optional work rather than the audio playback deadline. `guest/render/meter.mlir` refreshes the meter at 50, 100 or 200 ms. At nonzero levels automatic cleaning defers cold recompression and the maintenance trigger moves from below 10% free segments to below 5%, provided reclaimable space exists. Foreground cleaning can still run (`guest/store/cleaner.mlir`, `guest/store/store_sb.mlir`).

The store takes a baseline after mount, then makes a decision on the first maintenance tick at least one second after the previous sample:

- **Cache capacity.** Ghost rings remember evicted keys. Ghost hits times mean miss latency estimate the value of extra capacity, not an exact prediction. Two qualifying samples above 1% of elapsed time with no pressure permit growth by a quarter, capped at eight times the baseline. Eight below 0.1% permit a decrease by an eighth toward the baseline. Samples without loads do not change this decision.
- **Compression width.** The controller normalizes the nonnegative change in summed queue-delay readings by CPU count and elapsed time. Above 25% it halves the width, down to one; below 5% it adds one, up to the CPU count. The cleaner uses this limit. Ordinary multi-chunk writes have their own grain calculation.
- **Read-ahead.** With at least eight prefetches, a hit fraction below 1/4 halves the device limit; at least 3/4 doubles it, subject to the device buffer limit.
- **Queue depth.** With both commands and loads observed, the requested depth is twice the rounded-up product of command rate and mean load latency (Little's law), at least four and subject to available command slots.

### 33.3 Represent lifetime as a partial order

A function returning is not evidence that its output buffer can be reused. The subsystem that handed out the buffer tracks the last consumer:

- A submitted virtqueue request remains in flight until its completion is reaped or the device is stopped safely. Cancellation alone does not end DMA (`guest/io/virtio.mlir`).
- A store commit can remove the last reference to a block in RAM before the change is durable. The free is applied only after durability. An empty sealed segment must also wait for readers that copied old locations (`guest/store/store_log.mlir`).
- A transient render target spans the **levels** of its first writer through its last reader, inclusive. Two passes that can run together cannot reuse the same bytes (`guest/render/frame.mlir`).

CPU publication, device completion and persistent acknowledgement are different events. None is a general substitute for the other two.

### 33.4 Extend MLIR's planner rather than inventing a generic allocator layer

The guest does **not** extend or invoke MLIR's static memory planner. Its concepts of size, alignment, lifetime and aliasing are useful background [E13]. The implementation uses the schedule available to each subsystem:

- **Frame time.** `guest/render/rendergraph.mlir` uses level-synchronous Kahn ordering. Each level contains passes whose predecessors have finished, ordered by pass ID; `guest/render/frame.mlir` can run the level in parallel. `guest/render/scratchalloc.mlir` sorts target requests by decreasing size and chooses the lowest offset that avoids already placed requests with intersecting lifetimes. Sizes round up to 64 bytes. This greedy-by-size placement (Pisarchyk and Lee, 2020) takes quadratic time in the number of requests. Reset preserves the backing block, so a fitting layout can reuse it.
- **Build time.** `build/build.sh` invokes `r0-gen sdf` on `guest/media/audio.sdf`. The generator (`compiler/tools/r0-gen/r0-gen.cpp`) simulates candidate firing schedules, sizes edge buffers from peak occupancy and shares storage across nonoverlapping live intervals. The audio graph allocates scratch for its largest mode at construction. A period uses the generated schedule and offsets without allocating edge buffers (`guest/media/mediasched.mlir`).
- **Request time.** Variable-size task scratch uses a bump arena and marks (`sched_scratch`, `guest/mm/arena.mlir`). Work that must outlive the producer can instead use the bounded instances below.

### 33.5 Bound pipeline concurrency without making the machine serial

A render pool processes one frame at a time; an audio graph owns its own scratch. Independent pools and graphs need not wait for each other. The important bound is how many instances of the scarce buffer set can be live, not how many tasks exist system-wide.

`guest/mm/aarena.mlir` plans each piece of asynchronous work from buffer sizes and inclusive step intervals, using 64-byte-aligned greedy placement. The plan owns *K* instances. `aa_acquire` claims a bit from the free set or waits for space. The producer can transfer the instance to another task, which calls `aa_drop` **once after the final use**. There is no per-consumer hold count. `aa_cancel` wakes blocked acquirers and makes waiting and subsequent acquisitions fail with `-ECANCELED`; outstanding instances remain valid until returned. The resize pipeline (§32.7) acquires before launching a tile and drops after ordered output.

The cleaner avoids waiting for more relocation buffers while already holding some. `guest/store/mres.mlir` preallocates a shared reserve at volume creation. A wave waits only when none are free, then takes up to its requested width in one call. Fewer buffers narrow the wave. Separately, `guest/store/segalloc.mlir` reserves `min(shards, max(1, floor(segments / 8)))` free segments from ordinary writers for relocation. Critical two-phase commit work can also use that reserve. A scheduler cannot resolve a cycle in which each stage holds all the buffers the other needs to finish.

### 33.6 Data layout is part of memory planning

`guest/layout/` declares records in the `layout` dialect. The default follows natural C layout; `expect_size` makes a size mismatch a compile-time error. Explicit placement matters for independently written fields: the KVM steal-time record occupies its own cache line at offset 128 of `@percpu` (`guest/layout/percpu.mlir`). Field accesses lower to constant offsets.

For `repr "auto"`, used by `@httpd_io`, `@jpeg_dec` and `@deflate_enc`, `build/build.sh` runs `r0-gen layoutplan` over guest sources excluding `guest/test/`. The plan records static field access weights, atomic accesses and address-taking. `ring0-lower-layout` (`compiler/lib/Conversion/LowerLayout.cpp`) compares natural, alignment-reordered, hot-first and access-weight-per-byte layouts, and considers packing when the plan and alignment constraints permit. All modules receive the same plan (§23.4, §40.3).

This changes field placement, not the shape of an array or the representation of all pointers. Compact indices work well inside bounded pools such as the packet magazines; live cross-subsystem objects can still use ordinary pointers.

### 33.7 Physical compaction without moving visible pointers

`guest/mm/mesh.mlir` applies Mesh [E07] to eligible cold objects, notably the store's B+tree node handles. A private virtual region contains 4 KiB spans. Each physical frame belongs to one of twelve size classes from 16 to 512 bytes. Its out-of-band occupancy bitmap covers **all** virtual spans sharing it, so an allocation through one alias cannot overwrite a live object through another.

A CPU keeps an attached frame per class and a shuffled vector of free slots. The fast path pops a slot with preemption disabled and updates occupancy atomically. Attach, detach and free use a class lock; frame creation and release also involve the pool lock. `mesh_compact` searches detached, at-most-half-full frames of each class using bounded SplitMesher probes. Large passes can search classes in parallel. A pair must have disjoint occupancy and fit the alias limit of four spans per frame.

For a batch of pairs the runtime makes source spans read-only, performs a TLB shootdown, copies live bytes at the same offsets, remaps the source spans to the destinations and shoots down translations again. A write fault in the protected interval waits and retries. The fault path and lock spins acknowledge shootdowns (`guest/core/idt.mlir`, `guest/mm/tlb.mlir`). The cost includes two shootdowns per batch, frame metadata and 4 KiB translations instead of large identity mappings. Memory unplug uses the same stable-address property with a separate batch relocation protocol (§22.2).

Only task-context writers are eligible. Callers must not hold a lock on which another CPU can spin with interrupts disabled and prevent a shootdown. DMA buffers, GPU backing memory and structures reached through direct-map arithmetic cannot move this way: their physical identity is observable. `guest/test/mm/mesh_test.mlir` covers compaction and concurrent allocation.

### 33.8 Pool-local memory accounting

`mem pools` (`guest/apps/cmd_hw.mlir`) reports managed and free pages, mobility classes, slab usage including magazine contents and metadata, variable-size TLSF pools, scratch arenas, codec workspaces, mesh frames and savings, lifetime groups and decoded-image cache reclamation. `mem check` is narrower: `phys_check` in `guest/mm/phys.mlir` audits free-list heads, orders, merging and per-node page totals under the node locks.

`guest/mm/heap.mlir` serves small general allocations through slabs and larger ones through page blocks. `alloc_var` uses TLSF for eligible variable-size requests. `guest/mm/group.mlir` separates immutable assets, compressed chunks and pinned resources so long-lived objects need not keep temporary allocations' areas occupied. On allocation failure a caller allowed to block can drain and retry once. `heap_drain_all` drains remote variable-size frees and requests per-CPU magazine, page-cache, stack, mesh and hazard-list work. Stack recycling may require a second round of TLB acknowledgements.

The pressure monitor starts with the first shrinker registration. Every 100 ms it compares free pages with total RAM: pressure is low below 1/8, medium below 1/16 and critical below 1/32. At medium or above it snapshots the registered shrinkers under the registry lock and runs them as a blocking parallel loop (`guest/core/pressure.mlir`). Reclaim can release unused arena chunks and cached codec workspaces, mesh sparse frames and, with negotiated deflate-on-OOM support, deflate the virtio balloon.

`guest/store/cache.mlir` drops cached buffers at both medium and critical pressure. Medium pressure also requests half capacity per shard, with a minimum of two; critical pressure keeps the capacity. Store maintenance restores the configured capacity at level zero. Dirty persistent data still needs writeback, and buffers still owned by devices are not reclaimable cache entries.

## 34 Parallel CoW storage and compiled collections

### 34.1 Separate update work from the publication point

`store_format` fixes a volume's shard count at one to eight. An object ID encodes its shard in the high byte and a shard-local sequence below it. Each shard has its own trees, working state, mutex and commit stream (`guest/store/store_api.mlir`, `guest/store/store_log.mlir`). Copy-on-write (CoW) protects the previously written tree; it does not require a fresh copy of every in-memory ancestor for every edit.

`guest/store/object.mlir` separates expensive payload preparation from the locked install. `obj_write` captures the old chunk information, prepares affected chunks, validates that the inputs are still current and installs the new versions. Conflicts cause re-preparation. Multi-chunk preparation can run in parallel. Node read-ahead reduces time in the critical section, but **the shard mutex can be held across a node read**. This is not a lock-free tree or an implementation of ConTree's in-memory B-Elastic Tree; that work provides a comparison for concurrent path copying. [E08]

### 34.2 Concrete batched update algorithm

A successful ordinary write and the commit covering it have distinct phases:

| Phase | Work | Coordination |
|---|---|---|
| Prepare | Read old bytes as needed, apply the edit, choose a representation, encode and check for sharing. Large direct writes can place payloads before validation. | Expensive chunk computation outside the install lock; lookups and reservations still synchronize. |
| Validate and install | `objw_check` checks the plan and appends remaining payloads; `objw_apply` installs descriptors, chunk versions and the head. | One shard-mutex hold for the check and install. The new state is visible in RAM on release. |
| Capture | Fold pending time-index changes, flush dirty B+tree nodes into log images, reserve the next record slot, and capture ranges and pending frees. | A flat-combining commit owner can serve several requests with one capture under the shard mutex. |
| Persist | Make captured ranges durable before the record, then make the record durable. | Outside the shard mutex. The block writeback path writes ranges, flushes, writes the record and flushes again. |
| Complete | Publish durable state and apply deferred frees. | Only after the record is durable; a prepared transaction also needs its decision (§34.4). |

`guest/store/bptree.mlir` dirties paths in memory. A dirty node has a dirty parent unless it is the root, so repeated edits to shared ancestors need only one changed image per ancestor at flush. `bpt_flush` allocates addresses in postorder; once child addresses are known, filling images, computing CRC32C and writing distinct locations can proceed in parallel.

**Sorted edits.** `bpt_put_batch` requires strictly ascending keys. The first ordinary put in a run finds the leaf and may split it or change its minimum. Later records below the leaf's upper separator fit directly into that dirty leaf while there is space. For *k* records over *L* leaves of fanout *f*, this costs about `O(L log n + k log f)` comparisons. A sufficiently large run in one empty gap can use bottom-up bulk construction instead. Invalid ordering is rejected before editing. A later error in the ordinary batch can leave earlier records applied; the bulk construction path leaves the tree unchanged on failure. `obj_clone` uses `data.edit`, lowered to `bpt_put_batch` by `compiler/lib/Conversion/LowerLibrary.cpp`.

**Partitioned edits.** `pcoll_put` and `pcoll_del` in `guest/store/partition.mlir` append `{key, oid, op, sequence}` under a short per-partition lock. Returning from that API need not mean publication. A list closes at 64 edits, when maintenance observes an oldest edit at least 10 ms old, or on explicit flush. A single closer per collection copies selected lists, folds unconditional edits by key so the last wins, then installs the survivors together in one transaction. It removes the edits from the lists only after success. `pcoll_flush` is the read-your-writes and durability point. The shell's `obj pcoll put` and `obj pcoll del` flush before reporting success (`guest/apps/cmd_objx.mlir`).

**Bulk load.** `pcoll_load` first closes pending edits, then distributes strictly ascending input into partition runs. `coll_load` can prepare leaves outside the shard lock with `bpt_bulk_prep`, check that the range contains neither live nor historical entries under the lock, then link via `bpt_bulk_put`. Small runs can use sorted edits. Runs can execute in parallel; an error in one partition does **not** undo successful loads in other partitions. `store_stat` keys 69–75 count closure triggers, installed and folded edits, vector publications and bulk-loaded entries.

### 34.3 Deal with structural growth without serializing all workers

A shard does not split when a tree grows. Insertion splits nodes and can add a root; deletion removes an empty node without merging or rebalancing neighbors and can collapse a single-child internal root. The shard's roots are storage addresses in its checkpoint state.

A partitioned collection, by contrast, can span up to 32 key ranges (`guest/layout/collection.mlir`). It starts on `collection ID mod shard count`. A persistent directory on shard zero maps lower bounds to shards. In RAM, a binary search routes a key to `[lo[i], lo[i+1])`, with the last partition extending to the end of the key space. Demand counts operations and scanned entries, not just stored keys.

`guest/store/partition.mlir` attempts a median split at 2048 demand units, or from 64 when the shard's commit queue reports persistent overload (§6.5). A split needs multiple shards, directory space and at least two entries. The splitter blocks **writers of the collection**, waits for in-flight writers and flushes pending edits. It publishes a moving marker and waits out old readers. A transaction moves the upper half to a shard with the fewest partitions of that collection and adds its directory entry. The final bounds are published after commit. Readers of the moving range wait; other ranges need not wait for the directory handoff. Splitting cannot make dependent updates to one hot key independent.

### 34.4 Publication, snapshots and durability are separate choices

**Live reads.** A lookup examines a tree under the shard mutex. Readers that retain a copied extent location across I/O enter the store's sleeping reader epoch before lookup. Segment reuse and image release wait for this epoch, which is distinct from the snapshot epochs below.

Partition routing uses an immutable `@prv` vector of bounds, shards and highest published edit sequences. A release exchange replaces the vector, and a reader grace period protects the old one. The vector makes routing cheap; it is not a frozen copy of the trees. `pcoll_get` still calls `coll_get`, and `pcoll_scan` routes and reads successive partitions separately. A range scan is a live view, not a cross-shard snapshot.

**Transactions.** `guest/store/txn.mlir` acquires participating commit queues in ascending shard order, prepares writes, then locks the shards in ascending order to check preconditions and install the batch. A changed input chunk causes re-preparation. An individual lookup sees the state before or after installation; a sequence of independent lookups can straddle it. These are write transactions with preconditions, not a general transactional read interface.

One participant commits normally. For several, the participants prepare in parallel and can share the range and record flushes. Each writes a `PREPARED` record; after all are durable the lowest-numbered shard writes `DECISION`. The queues remain held through that decision. A prepare or decision failure in this protocol fails the volume rather than allowing later records to follow an undecided transaction. Replay applies prepared states only with a matching decision. Write-through and virtio-pmem configurations use their own persistence operations; they still require data before the record and prepared records before the decision (`guest/store/store_log.mlir`, `guest/store/store_sb.mlir`).

**Snapshots.** `guest/store/snapshot.mlir` records the current shard epoch and advances it. An entry is visible at epoch *s* when `birth ≤ s < death`. Replaced versions still visible to a covering snapshot retain their extent references. Deleting a snapshot queues a sweep for versions no remaining snapshot needs. `store_snapshot_all` takes all shard epochs in one transaction for a consistent cut of versioned objects and collections. Folder-name entries and ordinary secondary indexes are not versioned by these snapshots.

**Durability tickets.** `store_ticket` returns a shard's current working group. Capturing group *q* advances the working sequence to *q + 1*. The durable frontier is the sequence after the last durable record, so groups **below** it are durable. A prepared group's frontier and frees wait for the decision. `store_frontier` reads the shard counters; `store_wait_durable` requests a commit if the frontier has not passed the ticket. Concurrent requests can share a commit. A clean shard may have nothing new to record (`guest/store/frontier.mlir`).

`obj frontier` displays both the durable frontier and working group. `obj create -` installs input in 1 MiB windows and waits for the preceding window after installing each new one, then for the last at end of input. At most two windows await durability, so a slow store applies backpressure to the producer (`guest/apps/cmd_objp.mlir`).

**Checkpoints.** Maintenance checks the volume-wide `since_ckpt` counter against 64 records. `store_sync` first publishes pending partitioned-collection edits, commits the shards and checkpoints. A checkpoint quiesces commit queues, writes the shard states and advances the alternate superblock slot. Mount follows valid record chains from the selected checkpoint. Unmount without synchronization can discard uncommitted state. Recovery and bulk remount cases are in `guest/test/store/recovery_test.mlir` and `guest/test/store/tree_test.mlir`.

### 34.5 Share content without duplicating metadata work

**Explicit sharing.** `obj_clone` shares the source's base and delta extents by reference count, including the version named by an object snapshot. `obj_clone_range` can share aligned whole chunks and copy the boundaries. Across shards, eligible ranges use destination-local descriptors naming the same durable bytes. Composite chunks cannot be shared that way because their piece IDs are shard-local (`guest/store/object.mlir`).

**Write-time deduplication.** A byte object or typed column uses 64 KiB logical chunks, an image asset 128 KiB, and audio and video assets 256 KiB. The ordinary compression path keeps compressed bytes only when they occupy at most 90% of the logical length; typed columns use their own codec policy (`guest/store/extent.mlir`, `guest/store/codec.mlir`).

The extent descriptor carries a BLAKE3-128 fingerprint of logical content, keyed on encrypted volumes. The persistent secondary-index entry `(@FP_IDX, first fingerprint word, extent ID)` is added and removed with the descriptor. This keeps the location and candidate metadata in the same update, a concern also addressed by GogetaFS. [E10] `st_fp_find` nominates a candidate. Sharing requires matching the remaining fingerprint word and logical length, then comparing decoded bytes exactly. Typed columns also require a compatible codec.

Before descending the index, `guest/store/store_log.mlir` probes a per-shard blocked Bloom filter (`guest/lib/container/bloom.mlir`). A negative rules out the candidate; a positive proves nothing. Mount rebuilds the RAM filter after replay by counting and then inserting the indexed fingerprints. It budgets ten bits per key and six probes, sizing for twice the current entries or at least 4096. Insertions set bits, deletions leave them set, and outgrowing the sizing triggers a rebuild. Without a filter, lookups go to the tree. `guest/test/store/fpbloom_test.mlir` exercises this precheck.

**Content-defined sharing.** For byte objects whose repeated content has shifted across chunk boundaries, `obj_cdc_mark` queues background work once cold; `obj cdc <id>` also requests an immediate pass. `guest/store/cdc.mlir` uses FastCDC (`guest/lib/hash/fastcdc.mlir`) with 2/8/16 KiB minimum, target and maximum sizes. It prepares up to 16 chunk plans per round in parallel, then installs them in chunk order, skipping changed chunks. Equal pieces can share after byte comparison, including pieces created earlier in the same round.

A composite extent stores `(piece ID, offset, length)` slices and keeps the original chunk fingerprint. The shard index records a reference per slice in the same commit. Reads assemble pieces through the cache; dropping the composite releases the references. The cleaner can move the list unchanged. Even a first pass with no matches can establish pieces for later objects.

### 34.6 Collections are native compiled data processing

`guest/store/collection.mlir` implements per-shard collections and secondary indexes in CoW B+trees. A collection maps a key to an object ID and retains snapshot-visible historical entries. A secondary index orders `(index ID, secondary key, object ID)`. `sidx_scan` takes `O(log n + k)` for *k* results; a full batch can resume at the last secondary key and the next object ID. A collection scan can also have to skip historical versions.

`guest/store/attr.mlir` interns attribute keys and maintains numeric and string indexes. `attr_find` checks candidates against the exact value: a rounded numeric index key or a string hash is only a filter. `attr_select` combines conjunctions and alternatives using Roaring bitmaps. The compiled guest calls these operations directly; the interface does not require SQL or a separate database process.

### 34.7 Incremental views without mandatory history

The modification-time view illustrates incremental maintenance in the sense of DBSP [E11], without embedding a general view engine. It indexes `(mtime, object ID)` for **currently live** objects. A head change normally appends `{object ID, had old entry, old time, new time}` to the shard's lag queue; deletion has no new entry. `guest/store/lagidx.mlir` groups changes by object, retaining the first old entry and the last new entry. Repeated writes can therefore cost one deletion and one insertion, or neither if the net state is unchanged.

Maintenance folds pending queues, and `view_by_time` requests a drain before scanning. Commit preparation checks the fold result before capturing a shard. A failed queued update and its successors stay pending for retry; the read-side drain itself does not return a fold error. `store_stat` keys 76–78 count queued changes, applied index operations and folded batches. `guest/test/store/store_test.mlir` includes `test_store_lag_retry`.

`data.view_delta` (`compiler/include/ring0/Data/DataOps.td`, `compiler/lib/Conversion/LowerLibrary.cpp`) lowers to `view_by_time` in `guest/store/view.mlir`. It scans shard indexes in parallel and merges up to the requested limit from the inclusive time range, oldest first, breaking ties by shard then object ID. The shell's `obj since <seconds>` asks for one batch of up to 64 entries (`guest/apps/cmd_objx.mlir`). This is not a change log: it does not report deleted objects or every intermediate write. The lower bound is inclusive, so a timestamp alone is not a unique continuation cursor when several objects share it.

## 35 Multi-level algorithm selection and compile-time execution

### 35.1 Treat the entire image as the optimization unit

The compiler uses whole-image information at two different stages. Before lowering, `r0-gen layoutplan` scans `guest/` excluding `guest/test/`. Both production and test modules use the resulting `build/out/gen/layout.plan`, so adding a test does not change the representation of an automatic record (§23.4). After lowering, each image has its own ThinLTO summary index and symbol resolutions. The linker can import and optimize a function in the context of its callers (§24.1).

Within a module, the order matters. For example, `ring0-specialize` can eliminate a mode branch while its operands are still named arguments, and `ring0-eqsat` can separate accesses to two fields once their offsets are known. Neither decision requires running an optimizer in the guest.

### 35.2 A concrete host compiler architecture

| Tool | Responsibility |
|---|---|
| `compiler/tools/r0-gen/` | Generate tables, registries, schedules and the layout plan; check cross-module declarations; generate each linked copy's symbol table. |
| `compiler/tools/r0-opt/r0-opt.cpp` | Expose the dialects, extensions, individual passes and registered pipelines through MLIR's optimizer driver. The compiler tests and host autotuner use this entry point. |
| `compiler/tools/r0-lower/r0-lower.cpp` | Apply schedules and the guest pipeline, translate to LLVM IR and run ThinLTO pre-link in one batch process. |
| `compiler/tools/autotune.py` | Instantiate Transform schedules and optionally search their parameter spaces on the host (§35.6). |
| `build/build.sh` | Select sources, run generators and checks, coordinate variant links and optionally collect and use profiles. |
| `build/fatelf.py` | Combine the linked variants into a PVH ELF without relocating either copy. |

The batch driver shares one MLIR context and thread pool across modules. It starts the longest estimated jobs first, using recorded lowering times or a source-size estimate. Independent function passes use the same pool; passes that rewrite module symbols coordinate those changes at module scope. Sharing a context does not merge the modules' private symbol tables.

### 35.3 Evaluate IR at build time

`r0-gen` runs specific host algorithms, not a general interpreter for guest MLIR. It constructs and verifies generated MLIR before writing it. The `generate` function in `build/build.sh` selects the inputs. Examples:

- **Numeric and codec tables.** `tables` emits slicing-by-eight CRC tables and combination constants, IMA ADPCM steps and indices, sRGB transfer tables, and Zstandard code and predefined FSE decoding tables. `fft` factors the selected transform lengths into radix-4, 2, 3 and 5 stages and emits plans and twiddle tables (`compiler/tools/r0-gen/Fft.cpp`).
- **Text.** Embedded font subsets retain their byte data. A three-stage glyph index keyed by `(font << 21) | codepoint` avoids parsing the character map per lookup. `ucd` builds Unicode property tables from `guest/lib/text/ucd/` and `guest/layout/ucd.mlir`; `ucdtest` emits conformance vectors only for the test image.
- **Network and configuration.** IPv4 header templates, including the Router Alert form, carry the fixed words' one's-complement sums. Eight TCP SYN option layouts cover the combinations of SACK, timestamps and window scaling. `dnsblock` builds the filter and exact index from `guest/net/dns_blocklist.txt`. `certs` reads `guest/crypto/trust.pem` unless `R0_CA_BUNDLE` selects another bundle.
- **Registries.** `mph` uses PtrHash to build the command table, usage data and minimal perfect hash from `guest/apps/commands.txt`. The test-only `tests` generator discovers public `test_*() -> i64` entries under `guest/test/`.
- **Shaders.** `spirv` serializes the `spirv.module` operations in `guest/render/shaders/compositor.mlir` and `guest/render/shaders/tcol.mlir`, deserializes and verifies the binaries, then emits word arrays and lengths. These sources do not pass through the x86 guest pipeline (`compiler/tools/r0-gen/Spirv.cpp`).

For `guest/media/audio.sdf`, `sdf` computes actor repetitions and compares legal firing orders by scratch usage after reuse and by latency. Candidates include declaration order, minimum-buffer, demand-driven and single-appearance schedules. Buffers with disjoint lifetimes may share space. Explicit fusion replaces compatible pairs, such as gain and mix, with a combined kernel and removes the intermediate edge. Mono and stereo have separate schedules; the clip-to-resampler edge is sized for its declared upper bound, not a fixed number of frames consumed on every firing. See `compiler/test/Gen/sdf-schedules.sdf`, `compiler/test/Gen/sdf-reuse.sdf`, `compiler/test/Gen/sdf-fuse.sdf` and `compiler/test/Gen/sdf-modes.sdf`.

### 35.4 Express algorithm families explicitly

`compiler/lib/Conversion/LowerLibrary.cpp` selects guest entry points from operation attributes. For example, `algo.crc` distinguishes CRC-32/IEEE from CRC-32C, `algo.hash` names a digest and `data.extent_encode` specifies a codec and optional level. Raw copies are capacity-checked inline. `algo.aead_init` passes the selected kind to `aead_new`; subsequent seal and open operations use the kind stored in that context. A direct library call does not imply that all choices inside the library are static.

`algo.sort` has one key type: ascending unsigned 64-bit integers, in place, without a stability guarantee. Its task entry, `sort_u64_par`, implements IPS4o. It samples splitters, classifies stripes into bucket blocks, permutes full blocks, fills partial buckets and recurses. Duplicate splitters permit equality buckets that need no recursion. Each level limits the number of stripes to the available parallel width and `floor(n / 65536)`. Fewer than two stripes, the depth limit, insufficient workspace or a caller that cannot block selects the sequential path.

`sort_u64` uses a sorting network through 16 keys, recognizes already monotone inputs, and otherwise uses pattern-defeating quicksort or, from 512 keys, LSD radix sort when its buffer is available. See `guest/layout/sort.mlir`, `guest/lib/sort/ips4o.mlir` and `guest/lib/sort/pdqsort.mlir`.

A continuation must not block its executor on a parallel library call. `compiler/lib/Conversion/ExpandWork.cpp` emits a sequential path and a path that passes arguments through a frame-resident record to a task in a work group. The frame can suspend at `work.group_wait` while the task calls the parallel entry. The gates are `crc_par_chunks(len) > 1` for CRC, `n >= 2 * IPS_STRIPE_MIN` for sorting and `len > (B3_PAR_MIN << 10)` for BLAKE3. See `compiler/test/Work/expand.mlir` and `guest/test/sched/contlib_test.mlir`.

The choice of IR also depends on the data contract. The FIR contraction maps `(s, k)` to taps `(k)`, input `(k, s)` and output `(s)`, making the reduction dimension explicit (§23.6). In contrast, `au_mix_sum` allows `dst` to alias either input of `a + g * b`, and `au_to_s16` rounds half away from zero and saturates. `guest/media/audio.mlir` implements these directly with vector operations and masked tails.

### 35.5 Equality saturation with effect-aware extraction

`compiler/lib/Transforms/EqSat.cpp` builds an e-graph per basic block. Equivalent expressions share an equivalence class. The graph uses union-find, hash-consing of canonical nodes, deferred congruence rebuilding and constant folding per class (Tate et al., POPL 2009; Willsey et al., POPL 2021). Rules cover identities, commutativity, constant reassociation, strength reduction, shift merging, constant address offsets and store-to-load forwarding. Search stops at saturation or the pass budgets of eight rounds and 20,000 nodes per block.

Each memory-effect resource has a state token. A plain store records the address and value in a new memory state. Other writes create opaque states; unknown effects invalidate every state. A read depends on its operands and the states it observes. For example:

- A compatible load from the address just stored can use the stored value. A load past a store to a disjoint byte range can use the preceding state. A partially overlapping store prevents that shortcut.
- The pass compares constant byte ranges relative to a common base. It also queries MLIR's local alias analysis and `compiler/lib/Analysis/AliasAnalysis.cpp`. After stripping GEPs, the latter distinguishes separate allocations and globals, a local allocation from a function argument, and constant globals from mutable storage.
- Two identical CPUID queries can share a result across an ordinary store, but not across `xsetbv`. Ordinary loads can survive unrelated device accesses; two timestamp reads remain separate. Volatile loads are not candidates for ordinary load reuse.

The extractor keeps writes and other ordered effects in place. It chooses terms by a greedy bottom-up tree cost, with weights such as 4 for loads, 3 for multiplies and 20 for divisions. A reader can only be reused from an earlier operation. Division is not speculated unless the divisor is safe; rebuilt arithmetic drops flags that could introduce poison. This fixed effect order reduces extraction to finding available values and safe computations, not a global search over effect orderings. See `compiler/test/Transforms/eqsat.mlir`. [F01] [E14]

### 35.6 Coupled-parameter search and autotuning

The `// tune:` lists in `compiler/transforms/gemm.mlir` and `compiler/transforms/audio.mlir` mark replaceable tile sizes. An ordinary build instantiates the corresponding `.tuned` file when present; it does not benchmark the host. The defaults and checked-in selections differ:

| Parameter | Schedule default | Checked-in selection |
|---|---|---|
| GEMM blocks `(TM, TN, TK)` | `(64, 64, 256)` | `(64, 64, 64)` |
| GEMM register tile `(RM, RN)` | `(4, 8)` | `(4, 16)` |
| FIR outputs per tile `W` | 8 | 16 |

The selections are in `compiler/transforms/gemm.tuned` and `compiler/transforms/audio.tuned`. `compiler/test/Transforms/gemm.mlir` and `compiler/test/Transforms/audio.mlir` exercise the unmodified schedules.

`compiler/tools/autotune.py search gemm` enumerates register tiles that divide their blocks, fit the modeled 16-register budget and leave packed A and B within half the smallest L2 of the selected CPUs. The `audio` search tries widths 4, 8, 16, 32 and 64. The default is included in each search. Candidates build concurrently against the corresponding `compiler/transforms/*.bench.mlir` workload with host-native O3 code generation. Measurements run one executable at a time on pinned CPUs (four threads by default, selecting distinct physical cores before SMT siblings). `compiler/tools/autotune_pfor.c` supplies a host thread pool, not the guest scheduler.

Successive halving ranks candidates by the median of their run medians. Each workload checks the full final output outside the timed region. The two finalists and the default run five more times in alternating order, with fresh timing histories. The lowest median wins; an exact tie favors the default. The output records the CPU list, finalist timings and chosen parameters. These are host measurements, not predictions for another CPU or for the guest scheduler. [E15]

### 35.7 Select what remains dynamic

- **At boot**, `guest/core/cpufeat.mlir` publishes the usable feature mask. `guest/lib/crc/crc32c.mlir` can use three interleaved hardware streams with SSE4.2 and PCLMULQDQ, one stream with SSE4.2 alone, or slicing-by-eight tables. `guest/lib/crc/crc32.mlir` uses carry-less folding for suitable inputs and tables for short inputs, tails and unsupported CPUs.
- **At device setup**, `guest/io/virtio.mlir` negotiates the ring layout. Each `io.vq_publish`, `io.vq_kick` or `io.vq_reap` branches on its packed-layout operand to the appropriate implementation.
- **At a parallel call**, `guest/sched/width.mlir` estimates useful width from idle and searching CPUs. A recent host steal ratio of at least 20% reduces that estimate to one. A size threshold alone does not ensure parallel execution.
- **At a store write**, `guest/store/codec.mlir` compares raw storage, LZ4 levels 1 and 9 and Zstandard level 3 using measured CPU cost, compression ratio and device service time. The model periodically probes alternatives. Ordinary compressed chunks must fit within 90% of the logical size. `guest/store/cleaner.mlir` can try Zstandard level 19 for eligible cold extents, keeping it only if smaller. Typed columns have their own encoding policy.

### 35.8 The selected lowering sequence

Section 23.8 gives the pass order. At the build boundary, `lower_sets` in `build/build.sh` lowers the union of the requested source sets once and hard-links each module's outputs into the applicable object directories. Production excludes test sources; the test image substitutes `guest/test/boot.mlir` for `guest/boot/boot.mlir`. The driver caches outputs by content, including the compiler, source path and bytes, options, layouts, schedules and profile.

| Per-module artifact | Consumer |
|---|---|
| `.mlir` in the LLVM dialect | `r0-gen abi` checks declarations, definitions and types separately for each image. |
| `.ll` with source-relative module identity | LLVM Lint and the driver's pre-link optimizer. Stable names also identify internal functions in profiles. |
| `.bc` with ThinLTO summary | LLD's two variant links. |
| `.roots` | The linker's explicit roots for references from generated assembly. |

The ABI check, lint and links run concurrently. `compiler/tools/r0-gen/Abi.cpp` accounts for LLVM intrinsics, assembly labels, linker-provided symbols, compatible weak or link-once definitions and unsized external arrays. For lint, `llvm-link` groups `.ll` files into shards; `opt -passes=lint` runs per shard, not on a monolithic optimization input. The build rejects reported undefined behavior and returns of pointers to local stack storage. A null offset in address space 256 denotes `gs:0`, not an ordinary null dereference.

Ordinary `image`, `test` and `all` builds publish newly linked images after checks succeed. Setting `R0_COMPILER_DIR` selects a prebuilt compiler and skips rebuilding it and running its lit tests; it does not disable the image's ABI and lint checks.

### 35.9 Operation semantics

The [dialect reference](DIALECTS.md) covers the full vocabulary. Several distinctions affect what callers can observe even when all dispatch is inlined:

- `work.spawn` with `on` pins a child; `near` expresses a preference. `work.start` queues a continuation, whereas `work.run` can execute its body immediately on the caller (§23.5).
- A `!io.sg<N>` chain is bounded by its push sites. `ring0-lower-span` rejects more than `N` sites or a push that may repeat for the same chain. A single unconditional element can become one stack `@sg`; general bounded chains use an array and count, without heap growth (`compiler/lib/Conversion/LowerSpan.cpp`).
- `io.vq_publish` orders descriptors and buffers before the available index or first descriptor flags. `io.vq_kick` checks suppression and returns whether a doorbell is needed; the transport can ring it after releasing the lock. `io.vq_reap` reports whether an element was available as well as its head and length (`guest/io/vring.mlir`).
- `data.edit` applies a sorted batch to a tree. `data.cow_commit` commits a shard. `data.publish` calls `store_checkpoint`; `data.durable` calls `store_sync`. A successful edit alone is not a durability guarantee (`compiler/test/Data/batch.mlir`).
- `render.use` derives dependencies from ordered uses of the same SSA resource within a block. It does not infer arbitrary aliases across blocks. `render.present` sets the scanout before flushing and skips the flush if setting the scanout failed (`compiler/test/Render/lower.mlir`).

### 35.10 Where to extend LLVM and MLIR

Project dialects, interfaces, Transform extensions, generators and lowering passes live outside the LLVM source tree. For example, `compiler/lib/Conversion/LowerMath.cpp` expands operations that would require libm on the baseline target. It uses range reduction and polynomial or rational kernels for `f64`, including Payne–Hanek reduction for large trigonometric arguments. For `approx`, it chooses the shortest entry in `compiler/lib/Conversion/ApproxTables.inc` whose measured error meets the requested budget. The caller supplies the sine or cosine argument bound. An unsupported accuracy contract fails lowering (`compiler/test/Math/approx-contract.mlir`).

The in-tree toolchain changes are the patches applied by `build/toolchain.sh`: privileged-instruction selection (§36.2), final frame limits (§24.2) and cold-code generation (§36.4). Instruction scheduling, register allocation, object encoding and linking otherwise use the LLVM toolchain. [S73] [S74]

## 36 Controlled machine code and whole-image calling conventions

### 36.1 Two complementary native generation paths

Ordinary `arith`, `vector`, `linalg` and LLVM operations leave instruction selection to LLVM. Architectural operations that need a specific instruction, clobber set or entry sequence use `native`. Both paths reach the same per-variant backends. The project does not implement a second general-purpose x86 instruction dialect. ASTER's SSA representation of machine operations is a related design for AMD GPUs, not a component of this build. [E18]

### 36.2 Define a useful machine IR

`compiler/include/ring0/Native/NativeOps.td` defines typed operands, results and effects. `compiler/lib/Conversion/LowerNative.cpp` chooses how to express each operation to LLVM:

| Mechanism | Examples and constraints |
|---|---|
| Patched `llvm.x86.ring0.*` intrinsics | Port I/O, `RDMSR`, `WRMSR`, `CLI`, `STI` and `INVLPG`. X86 selection patterns model fixed registers such as DX and AL/AX/EAX for port I/O and ECX and EDX:EAX for MSRs. These LLVM intrinsics conservatively read and write memory. |
| Upstream intrinsics | `XSETBV`, `RDTSC`, `PAUSE`, reading flags, CPU fences and `CLFLUSH`. |
| Constrained inline assembly | Control-register moves, `CPUID`, halt sequences, `CLWB`, `RDSEED`, descriptor-table loads, segment reloads, conditional interrupt restoration, variable-count `REP MOVSB` and `REP STOSB`, and the unfused MMIO moves of §24.3. |
| Generated helpers and module assembly | Naked `linkonce_odr` context-switch and task-start helpers, boot code, the AP trampoline and interrupt stubs. |

Constraints are operation-specific. `native.udiv128` uses `divq` with the high and low halves in RDX:RAX; the caller must ensure the high half is less than the divisor so the quotient fits. `native.value_barrier` uses an empty tied-register assembly expression to obscure a value from the optimizer. Neither is a memory barrier.

See `build/llvm-patches/0001-x86-ring0-privileged-intrinsics.patch`, `compiler/test/Native/lower.mlir` and `compiler/test/Native/asm-uses.mlir`.

### 36.3 Co-optimize scheduling and register allocation

A larger register tile exposes more independent arithmetic, but each live accumulator competes with input values for registers. For GEMM the search estimates `RM × (RN / 8)` accumulator registers plus `1 + RN / 8` for the broadcast A element and B row. It rejects a candidate above 16 registers before benchmarking (§35.6). This is a search constraint, not a physical register assignment. LLVM schedules instructions and allocates registers independently for the baseline and v3 backends.

### 36.4 Choose internal calling conventions from the call graph

`ring0-kernel-abi` gives private `func.func` definitions internal LLVM linkage. ThinLTO can further optimize direct calls where the target and its uses are known. Indirect call sites still require compatible signatures: for example, a task entry takes a pointer and returns `i64`, while an interrupt handler takes a frame pointer and vector number and returns nothing.

Only the profile-use link sets `-x86-use-coldcc`. It lets hot/cold splitting use `coldcc` for outlined regions and GlobalOpt select it for eligible internal functions reached only from cold call sites. The rare callee saves most registers it clobbers so hot callers can keep live values across the call. Registers carrying a result, including RDX and RCX for aggregates and XMM0–3 for floating-point or vector results, must not be restored over that result.

`build/llvm-patches/0003-x86-ring0-cold-code.patch` also keeps wide shifts inline on the freestanding target even in `minsize` code. This avoids compiler-runtime calls such as `__lshrti3` in outlined regions. Tests: `compiler/test/Native/coldcc.mlir`, `compiler/test/Native/coldcc-return.mlir`, `compiler/test/Native/minsize-shift.mlir`.

### 36.5 Architectural entry and context switching

`native.boot_entry` generates the Xen note and 32-bit PVH entry. After variant selection the chosen entry builds a 4 GiB identity map with 2 MiB pages, enters long mode and calls `kmain` or `kmain_test` on a 64 KiB boot stack. `guest/boot/ap.mlir` specifies the 16-bit SIPI trampoline at `0x7000` for secondary CPUs.

The `native.interrupt_entry` attribute generates one stub and one `{vector, stub, ist}` descriptor per vector. A stub supplies a zero error code when hardware does not push one, saves the general registers and establishes a frame pointer. Before calling the handler it allocates a 64-byte-aligned area of `r0_xsavec_size` bytes, clears the extended-state header and uses `XSAVEC` when available or `XSAVE` otherwise. `XSAVEOPT` cannot assume this reused stack area still holds a previous save. `XRSTOR` accepts either saved format. The handler may therefore use SIMD and switch tasks. See `compiler/lib/Conversion/LowerNative.cpp`, `guest/core/idt.mlir` and `guest/core/xstate.mlir`.

A cooperative `native.context_switch` occurs at a call boundary and saves only RSP, RBX, RBP and R12–R15. In a preemptive switch the interrupt stub has already saved the interrupted state. `native.context_init` prepares a fresh stack to enter the generated task-start helper.

`guest/core/percpu.mlir` installs the current block's address at `gs:0`. `ring0-lower-layout` lowers `work.percpu_ref` to that load plus a field offset, `work.percpu_ref_of` to an indexed address in `@percpu_blocks`, and `work.percpu_add` to one unlocked GS-relative add. The latter requires owner-only updates; it is not an inter-CPU atomic increment.

### 36.6 Feature specialization and code placement

Boot selection (§24.4) establishes the ISA for ordinary code. `guest/core/xstate.mlir` requires XSAVE and enables supported XCR0 components for x87 and SSE, AVX when available, and AVX-512 state when supported. `guest/core/cpufeat.mlir` then publishes a mask for optional implementations. VEX paths require both SSE and YMM state. AES-NI and PCLMULQDQ are optional: `guest/crypto/aes.mlir` and `guest/crypto/clmul.mlir` provide software paths. `tools/cases/cpu-legacy.sh` and `tools/cases/cpu-novex.sh` exercise different feature combinations.

`build/linker.ld` keeps `.r0boot` and `.r0isr` in `.boot` within an executable segment, but without executable input-section flags. BOLT therefore treats them as data rather than decoding 32-bit entry code as 64-bit functions or discarding unlabeled stubs. In `.text`, unlikely functions and split cold blocks precede profile-hot functions and the remaining code, keeping hot and warm code contiguous. The optional post-link layout of sampled test variants is described in §24.5.

### 36.7 Compact diagnostics without a compulsory runtime

The image uses frame pointers and `.ksyms` rather than exception unwinding. `guest/core/idt.mlir` reports faults with the vector, instruction pointer, error code, register state, CPU, current task, a symbolic call trace and recent trace records when available. A page fault or double fault on a stack guard is diagnosed as a stack overflow. `guest/core/ksyms.mlir` checks frame addresses before following the chain and looks up return addresses at the preceding byte so a call at the end of a function is attributed to its caller.

`tools/symbolize.py` resolves panic logs and `trace dump` stack samples on the host. Keep the matching per-variant ELFs beside the merged image: its own ELF symbol table describes only the baseline. The tool reports disagreements with guest-provided names and can aggregate samples as flat profiles or folded stacks. `tools/cases/crash.sh` checks the guest trace against this independent ELF lookup.

## 37 Graphics, media, numerics and cryptography as one compiled workload

### 37.1 A persistent scene with incremental computation

The scene in `guest/render/scene.mlir` is a flat array of commands in paint order. A command's index is its stable ID. Each command records device-space bounds for clipping, binning and damage, plus the enclosing groups. Editing a command marks both the old and new bounds. The compositor takes a snapshot and collects the accumulated damage under the scene lock; subsequent edits belong to a later frame. Reference-counted images and text layouts let the snapshot share data with the live scene.

Geometry and text have different update costs. A layer's 14-command block is placed by arithmetic on its rectangle (`guest/render/layer.mlir`). Text layout resolves bidirectional order, script runs, shaping and line breaks at run time. On a text edit, `guest/render/textlayout.mlir` shares unaffected paragraphs, adjusting offsets after the edit, and lays out the overlapping paragraphs again. An unchanged frame reuses the layout. `guest/test/render/layoutcost_test.mlir` distinguishes scene construction, a text edit and frame rendering using `guest/test/render/showcase.mlir`, a test scene rather than the desktop's initial content.

`guest/render/dirty.mlir` chooses the smallest tile side `64 × 2^k` pixels that fits the surface into 64 rows of at most 64 tiles. Each row is a 64-bit mask, so marking a rectangle takes one mask update per affected tile row. For copying, transfer and binning, the compositor requests at most 16 disjoint rectangles. Each costs its area in tiles plus two tiles of setup. For each marked row run, the merger considers the bounding box with each existing region, growing the box to absorb any regions it intersects. It takes the best non-negative saving, or the best available merge if the run overlaps an existing box or the region limit is reached. Otherwise the run starts a new region. This can redraw clean tiles without forcing all damage into one bounding box.

### 37.2 Sparse strips and GPU work selection

The renderer shares a retained scene across CPU and GPU paths, as in the design space explored by [Vello][D31]. The CPU path uses a **uniform tile grid**, not a sparse-strip rasterizer. A damage tile larger than 64 pixels still maps to 64-pixel raster tiles.

`guest/render/tilebin.mlir` bins records into active tiles in three steps: count intersections, take an exclusive prefix sum to assign output ranges, then fill those ranges. Large builds split the input into contiguous chunks. Each chunk counts separately; per-tile cursors assigned in chunk order let workers fill disjoint subranges without an append lock. If a command's opaque box covers the tile's clip box, preceding draws there are hidden. The remaining records retain paint order, including translucent overlaps.

`guest/render/frame.mlir` schedules render-graph passes by dependency level. A drop shadow, for example, needs a full-resolution mask, two levels of downsampling and three box-blur passes at quarter resolution before composition. Stealable `work.parallel_for` ranges rasterize independent tiles. `guest/render/glyphoutline.mlir` accumulates signed area into grayscale or subpixel coverage masks; `guest/render/glyphatlas.mlir` caches them. The GPU path also uses CPU-prepared glyph masks and shadow textures.

`guest/test/render/frame_test.mlir` compares binned CPU output byte for byte with a serial unbinned rendering. GPU comparisons in `guest/test/render/gpurender_test.mlir` allow bounded differences for rounding, filtering and line clipping.

### 37.3 Treat the virtual GPU interface as the actual machine

`guest/render/compositor.mlir` keeps two surfaces and at most one frame in flight. Let **S** be the back surface's stale region and **D** the new damage. With a current front surface, the renderer copies **S** forward and redraws **D**. Without one, it redraws their union. The new back surface after a successful flip is stale over **D**. A failed frame leaves the damage outstanding. The resource being shown is not a drawing target.

| Output path | Work submitted through `guest/virtio/gpu.mlir` |
|---|---|
| CPU, 2D scanout | Transfer the updated rectangles of **S ∪ D** with `TRANSFER_TO_HOST_2D`, select the resource with `SET_SCANOUT`, then issue a fenced `RESOURCE_FLUSH` for the whole surface. |
| CPU, cross-domain Wayland | `guest/render/wayland.mlir` picks the least recently written released host image. It copies that image's accumulated stale rectangles and sends the `wl_buffer` attachment, damage and commit together. |
| virgl | `guest/render/virgl.mlir` encodes Gallium commands and TGSI shaders. The frame stream copies forward with `RESOURCE_COPY_REGION` and replays draws scissored to the damage before scanout and flush. |
| Venus | `guest/render/vkrender.mlir` uses Vulkan dynamic rendering and build-time SPIR-V. It copies forward with `vkCmdCopyImage`, uploads staged masks and path segments, renders effects and the target, then copies into the scanout buffer. Submission is fenced on the queue's ring; the flip uses `SET_SCANOUT_BLOB`. |

With 3D support the compositor normally tries virgl. `render=venus` requests Venus first, with virgl as the alternative if setup fails. Both use `guest/render/gpurender.mlir` to batch consecutive draws with matching pipeline, texture and clip. If GPU rendering fails on live surfaces, the CPU can render and upload the frame. After GPU frames the guest backings may be stale everywhere, so this transition requires a full redraw. A device reset instead invalidates the surfaces and triggers a rebuild. Where the hardware cursor is active, the loop coalesces position changes into at most one cursor command per tick without damaging the scene.

### 37.4 Compile static-rate media subgraphs

The audio graph in `guest/media/audio.sdf` compiles to a direct function for one 20 ms period. The graph owns its nodes, scratch and period buffer; the player runs as a deadline task on the common scheduler. §42.1–§42.3 describe buffer sharing, mode changes and clock control. The signal-processing kernels make separate choices:

- **Resampling.** `guest/media/audio.mlir` builds a windowed-sinc table per resampler and interpolates between phases. Ratio adjustments preserve phase and reuse the table.
- **Finite impulse response.** `compiler/transforms/audio.mlir` vectorizes the direct filter over outputs, retaining tap order. For the dense path from 256 taps, `guest/media/convolve.mlir` keeps a direct head of `B` taps and partitions the tail into `B`-tap blocks. Overlap-save convolution uses `2B`-point real FFTs. The tail for a block depends only on earlier input blocks, so it is ready at the boundary without adding a block of delay (Gardner, 1995).
- **Recursive filters.** `guest/media/iir.mlir` designs Butterworth and Chebyshev type I filters of orders 1–8 by prewarping and a bilinear transform. One evaluation runs the cascade of sections serially. The block state-space evaluation (Burrus, 1972) computes the zero-state and zero-input contributions for all complete blocks and channels with two f32 matrix products. Only the `p × p` state recurrence between blocks runs serially in f64. A partial final block uses the serial cascade on the same state. The two forms agree up to rounding.

In automatic mode (`block = -1`), the IIR planner uses the divisor of `max_frames` nearest 40 in the range 20–60, preferring the smaller on ties and defaulting to 40 if none qualifies. Calls configured for fewer than 20 frames use only the serial form. Otherwise, following the measure-and-select approach of FFTW (Frigo and Johnson, 2005), a trial alternates forms, warming each before timing it. It compares medians of four samples per form in cycles per frame. Calls shorter than a block are not timed; a trial can repeat up to four disrupted measurements. The running estimate skips disrupted calls. A drift of more than 25% from the selected median or 1,024 calls starts a new trial. `guest/test/media/iir_test.mlir` covers the designs, evaluations and planner.

Image and video pipelines also choose where to materialize pixels. `guest/media/codec/jpeg.mlir` can feed colour-converted rows directly to the integer area scaler in `guest/media/scale.mlir`, avoiding a full-resolution RGB intermediate. Bands run in parallel; rows requiring neighbouring bands' samples finish after the join. `guest/media/codec/mpeg1v.mlir` decodes independent slices into planar 4:2:0 pictures, retaining the references needed by later pictures.

When `compositor_ycbcr_gpu` is true, `guest/media/view.mlir` and the display presenter in `guest/media/player.mlir` can hand the renderer source-sized planar images: supported full-range Y′CbCr JPEGs and studio-range MPEG-1 pictures. The shader converts and scales them. Other JPEG colour models, GIF and custom video presenters use the CPU pixel path. A video slot owns its output through presentation and retirement, not just through decode.

### 37.5 Generate a complete numerical kernel portfolio

`guest/lib/math/fft.mlir` implements a mixed-radix, decimation-in-frequency Stockham transform (Temperton, 1983). `build/build.sh` invokes `r0-gen fft` for complex lengths 64, 128, 256, 512, 960, 1,024, 2,048 and 4,096. `compiler/tools/r0-gen/Fft.cpp` emits radix-4 stages first, then any remaining radix-2 stage, then radix 3 and 5, with f32 twiddles in access order. For these lengths every stage after the first can process four complex numbers per `vector<8xf32>` step. Alternating data and work buffers avoids a separate bit-reversal pass. Real transforms use a half-length complex plan and a split pass. `guest/test/lib/math/fft_test.mlir` compares forward results with an f64 DFT and checks round trips at relative 2-norm tolerance `8u ceil(log₂ n)`, where `u = 2⁻²⁴`.

Modules requesting the `gemm` schedule lower `linalg.matmul` through `compiler/transforms/gemm.mlir`: distribute independent row bands, block the reduction and column dimensions, pack each A block once per reduction block and each B panel once per block pair, then vectorize register tiles with the accumulator outside the reduction loop. The caller supplies workspace. `compiler/transforms/gemm.tuned`, when present, overrides the schedule defaults (§40.9). The IIR block form is a consumer. This is a self-contained MLIR approach to matrix multiplication [E17], not a call to a vendor library.

`compiler/lib/Conversion/LowerMath.cpp` lowers elementary functions to arithmetic without linking libm. Numerical contracts remain local: a vectorized FIR preserves the sequential tap order, while the FFT has a numerical error tolerance. Neither rule applies automatically to an unrelated reduction.

### 37.6 Cryptographic kernels share the compiler, not inappropriate data behavior

The guest implements cryptographic primitives in IR. `guest/crypto/aes.mlir` selects VAES, AES-NI or a bitsliced software implementation. `guest/crypto/gcm.mlir` selects vector or scalar carry-less multiply instructions when available and has a software path. `guest/core/cpufeat.mlir` accounts for both CPU features and enabled extended state. AES-NI and PCLMULQDQ are **not** boot requirements. §42.7 describes authenticated I/O and key reuse.

The polynomial kernels keep their own arithmetic contracts (§19.5). `guest/crypto/mlkem_poly.mlir` stores 256 signed i16 coefficients per polynomial and processes 16 lanes at a time; `guest/crypto/mldsa_poly.mlir` uses 256 signed i32 coefficients and eight lanes. Each defines its own reduction bounds and transform scaling. `guest/crypto/keccak.mlir` supports four interleaved independent sponge states as well as single-state operation.

`guest/crypto/rng.mlir` seeds a root generator from available virtio-rng and RDSEED entropy, halting if neither delivers entropy. Per-CPU ChaCha20 state is accessed with interrupts disabled. Each output chunk replaces the key and wipes the old key and temporary stream. Reseeding occurs on first use, after `2^20` output bytes, after 60 seconds or on a detected VM generation change. The root lock is needed for reseeding, not for every request.

### 37.7 Share transformations without forcing one data representation

The compiler shares vector operations, Transform schedules and LLVM lowering. The consumers determine the useful representation and its lifetime. An audio filter can reuse packed workspace across calls; the display can retain a planar image until the shader samples it; an immutable store extent can have both encoded bytes on disk and a decoded cache entry keyed by mount, shard and extent ID (`guest/store/cache.mlir`). An encoded column scan can bypass that materialization altogether (§41.3). Shared compilation does not require converting all three to a common buffer format.

## 38 Choosing algorithms for each workload

### 38.1 What is selected, conditional or exploratory

| Mechanism | Where it applies | What determines the choice |
|---|---|---|
| Direct calls and scheduled work | Guest modules share native code and data. `work` introduces task, suspension and join boundaries. | A direct call needs no queue; a suspended continuation needs saved state (§40.7). |
| Planned scratch | Audio edges and transient render targets | The audio plan is generated per mode; the renderer plans against the current frame's pass lifetimes (§40.4). |
| Dynamic allocation | `guest/mm/slab.mlir`, `guest/mm/arena.mlir`, `guest/mm/phys.mlir` | Object size, lifetime and page requirements vary at run time. |
| Persistent indexes and commits | Each store shard owns CoW B+trees and a commit stream. | A cross-shard transaction adds coordination only among its participants (§41.8). |
| Full-chunk deduplication | `guest/store/object.mlir` | A matching fingerprint and length identify a candidate. Decoded bytes must compare equal before sharing; typed chunks also require a compatible codec. |
| Rendering | CPU tiles, virgl or Venus | Device support, successful setup, the `render=venus` request and frame status matter (§37.3). |

### 38.2 Lookup and index algorithms in more detail

**Mutable integer maps.** `guest/lib/container/hashmap.mlir` combines Swiss-table probing (Kulukundis, 2017) with F14-style groups (Bronson and Shi, 2019). One SIMD comparison matches the low seven hash bits in 16 control bytes before candidate keys are loaded. The remaining bits choose the home group; successive group offsets are triangular numbers. An empty byte terminates the search. Deletion can mark a slot empty if the group already has an empty byte; otherwise it leaves a tombstone. Full slots plus tombstones are bounded at 7/8 of capacity. The table can purge tombstones in place. On growth it doubles, migrates two old groups per subsequent put or delete and searches both tables until migration finishes.

For small collections such as connection streams, `guest/lib/container/tinymap.mlir` stores the first eight key/value pairs inline and scans eight keys at a time. Above 32 entries it adds a Swiss index and drops it again at 16. `guest/lib/container/xarray.mlir` instead maps increasing IDs such as GPU resource IDs through a radix tree. `guest/net/route.mlir` uses a Poptrie per address family for longest-prefix lookup.

**Generated tables.** `r0-gen mph` in `compiler/tools/r0-gen/r0-gen.cpp` builds a PtrHash index (Groot Koerkamp, SEA 2025) for `guest/apps/commands.txt`. The hash is `mix64(fnv1a64(name) ^ seed)`. A skewed bucket function sends about 60% of the keys to 30% of the buckets. The builder places larger buckets first, using eviction when needed. A bucket's one-byte pilot selects a slot by multiply-high range reduction over `ceil(N / 0.99)` slots; a byte table remaps excess slots below `N`. A perfect hash distinguishes the known names, **not** arbitrary input. `guest/apps/shell.mlir` still compares the candidate name, and enumeration uses a separate order table.

**Negative filters.** `r0-gen dnsblock` builds an immutable Xor8 filter (Graf and Lemire, 2020) by peeling a three-part hypergraph. A positive probe in `guest/net/dnsblock.mlir` still requires an Eytzinger-order key search and an exact name comparison. The growing fingerprint set in `guest/store/store_log.mlir` uses `guest/lib/container/bloom.mlir`, a blocked Bloom filter (Putze, Sanders and Singler, 2009; Lang et al., 2019). One hash chooses a 512-bit cache-line block. Successive nine-bit slices of mixed words select `clamp(round(0.6 × bits_per_key), 1, 16)` positions within it. Deletion does not clear shared bits. Both filters can exclude a miss; neither authorizes a hit.

**Ordered names and persistent keys.** `guest/store/names.mlir` mirrors a directory as a sorted vector through 16 entries and promotes it to an adaptive radix tree until eviction. The durable index in `guest/store/bptree.mlir` uses 4 KiB slotted pages, prefix-compressed byte-string keys and binary search. Updates shadow the root-to-leaf path, removing nodes only when empty. The feature-comparison inner nodes and unsorted hashed leaves of [FB+-tree][E09] are an alternative design, not an additional index in the image.

### 38.3 Set, range and sequence algorithms

- `guest/lib/container/bitset.mlir` represents bounded CPU sets as four atomic 64-bit words. `guest/lib/container/roaring.mlir` groups 64-bit object IDs by their high 48 bits; a container represents the low 16 bits as a sorted array, bitmap or runs.
- `guest/lib/container/rangetree.mlir` stores disjoint half-open ranges in parallel sorted arrays of lower and upper bounds. Inserts merge touching or overlapping ranges. TCP and QUIC can search either array with a lower bound. DMA allocation needs different operations: `guest/mm/iova.mlir` uses address-ordered boundary tags, 64 size-class free lists and an allocated-segment hash.
- `guest/apps/lineedit.mlir` uses `guest/lib/container/piecetab.mlir`. A recalled history line is one span of immutable source text. Insertions refer to an append-only buffer; an edit finding more than 64 pieces compacts the text into one piece first.
- For unsigned 64-bit keys, `guest/lib/sort/ips4o.mlir` uses parallel in-place samplesort when the available width and input allow at least two stripes of 65,536 keys and the recursion limit permits it. The sequential path in `guest/lib/sort/pdqsort.mlir` uses a sorting network through 16 keys, handles monotone runs directly and otherwise uses pattern-defeating quicksort below 512 keys. At 512 or more it tries `guest/lib/sort/radix.mlir`: eight least-significant-first byte digits, omitting constant digits. If the ping-pong buffer cannot be allocated, it sorts in place with pdqsort.

### 38.4 Concurrency and scheduling algorithms by operation

| Operation | Mechanism and constraint |
|---|---|
| Admit ready work | `guest/sched/distribute.mlir` normally sends I/O and batch work through a per-CPU Chase–Lev deque. Interactive and deadline tasks go straight to a run queue. `guest/sched/eevdf.mlir` implements EEVDF for ordinary tasks and EDF with server budgets for deadline tasks. |
| Fork and join | The owner takes newer work; thieves take older work. A lazy child can return directly to its joining parent. Stealing follows topology; the tick's pull addresses sustained imbalance. |
| Exchange records | `guest/core/queue.mlir` provides bounded SPSC rings with cached indices and batched publication, and MPSC rings for multiple producers. `guest/core/scq.mlir` provides a bounded lock-free MPMC queue of indices. |
| Mutate shared state | `guest/core/delegate.mlir` selects direct execution, a short lock or flat combining according to observed contention. |
| Reclaim read-mostly state | `guest/sync/rcu.mlir` uses quiescent states. Readers disable preemption and must not block in a read-side section. |
| Expire timers | `guest/sched/timer.mlir` uses per-CPU 4-ary min-heaps for exact deadlines; `guest/sched/wheel.mlir` uses hierarchical wheels for coarse timeouts. An idle CPU can poll with interrupts enabled for an expiry within 200 µs. |
| Transmit packets | `guest/net/netdrv.mlir` groups handoffs under the TX queue owner. `guest/net/txsched.mlir` accounts in bytes, with per-class shaping and delay control (§42.4). |

### 38.5 Cost accounting for the entire image

Per-call work and retained storage have different scales. A growing map temporarily retains two tables; a render arena retains its high-water allocation; audio scratch is shared by non-overlapping edges; CPU-local queues and random generators replicate state per CPU. For a GPU column scan the relevant comparison includes staging, submission, waiting and result extraction, not just shader time (§41.4). These costs enter different decisions rather than one image-wide score (§40.5).

### 38.6 Compiler and runtime entry points

| Mechanism | Source |
|---|---|
| Task operations and lazy continuation startup | `compiler/include/ring0/Work/WorkOps.td`, `compiler/lib/Conversion/SplitContinuations.cpp`, `compiler/lib/Conversion/LowerWork.cpp` |
| Scheduling context and urgency | `guest/sched/job.mlir`, `guest/sched/urgency.mlir` |
| Asynchronous buffer planning | `guest/mm/aarena.mlir` |
| Partitioned CoW construction and incremental time index | `guest/store/partition.mlir`, `guest/store/lagidx.mlir` |
| Scheduling and encoded-access interfaces | `compiler/include/ring0/Interfaces.td` |
| Equality saturation and schedule tuning | `compiler/lib/Transforms/EqSat.cpp`, `compiler/tools/autotune.py` |
| Architectural operations | `compiler/lib/Conversion/LowerNative.cpp`, `build/llvm-patches/` |

See [Dialects](DIALECTS.md) for operation contracts and [Virtio coverage](VIRTIO_COVERAGE.md) for device-specific support and verification cases.

### 38.7 What this design claims

The image contains specialized native implementations, not a run-time IR evaluator. Some decisions are fixed by operation attributes or the CPU variant; others require current data, negotiated device features or measurements. The CPU renderer's reference comparisons, FFT error bounds and exact store decoding illustrate three different correctness criteria. A research citation identifies an algorithm or design comparison, not a performance result for this guest.

## 39 Sharing and scheduling when processors stop making progress

### 39.1 Distinguish three kinds of progress

A lock-free algorithm can make system-wide progress while participants take steps. The guest scheduler decides which task takes those steps, and the host decides whether its vCPU runs at all. Disabling guest preemption does not prevent the host from suspending a lock holder. A deadline, a short instruction sequence or a low CPU-time charge therefore does not bound elapsed time.

When KVM exposes steal time, `guest/core/clock.mlir` supplies both a cumulative counter (§32.2) and a `preempted` hint. The scheduler prefers idle vCPUs the host is running. A CPU with an empty queue can also pull movable work from behind a preempted vCPU without waiting for the usual imbalance thresholds (§39.9). These hints affect placement, not ownership: a paused task's pointers and outstanding requests still count as live.

### 39.2 Epoch reclamation has a real retained-memory cost

At a steady retirement rate of *r* bytes per second, a grace period of *g* seconds can hold back roughly *r × g* bytes, before batching and deliberately retained data. This is a capacity estimate, not a bound. The host can pause a reader in the middle of even a very short critical section.

`guest/sync/rcu.mlir` implements quiescent-state-based RCU (QSBR). A read-side section disables preemption and must not block. Context switches, idle passes and idle ticks report quiescence. A halted CPU is in an extended quiescent state, interrupted while its interrupt handler runs. `synchronize_rcu` waits for the other online CPUs to pass a quiescent state; it can kick a busy CPU whose tick has stopped. Stall diagnostics report delay, not permission to free early.

`call_rcu` pushes onto a per-CPU list. Each CPU's callback task detaches a batch and requests a grace period that starts after the detach. One sequencer can satisfy several batches with the same grace period; the callback tasks invoke the callbacks, not the sequencer. A reader that holds up that period can delay all those batches.

For sparse protections, `guest/sync/hazard.mlir` uses Michael's hazard pointers. [A19] A reader loads a link, publishes the pointer in a slot and rereads the link, retrying on change. Records belong to tasks, have two slots each and can be reused. A stalled reader directly protects only the objects it names. With *H* slots across the allocated records, a CPU scans its retire list at `2H + 64` objects, on going idle or on a heap drain. It collects the hazards in a hash set and releases unprotected objects from the detached list. Pending lists and the data reachable from a protected object still consume memory; protecting a root can retain a whole tree.

### 39.3 Select lifetime machinery by the actual sharing pattern

| Sharing pattern | Lifetime ends when… | Implementation |
|---|---|---|
| Synchronous borrow | The call returns without retaining the pointer | Ordinary call and stack lifetime |
| Scoped children | The child is joined or the sealed group's count reaches zero | `guest/sched/task.mlir`, `guest/sched/group.mlir` (§32.5) |
| Device request | Completion is reaped or the device is stopped and can no longer access the buffer | `guest/io/virtio.mlir`, `guest/io/dma.mlir` |
| Read-mostly replacement | A grace period covers the old readers | `guest/sync/rcu.mlir` |
| Task record read during donation or mutex spinning | The record is retired and no hazard protects it | `guest/sync/hazard.mlir` |
| Independently retained image or extent | Its last reference is dropped, subject to the subsystem's reclamation rules | `guest/render/scene.mlir`, `guest/store/object.mlir` |
| Snapshot-visible version | No remaining snapshot needs it and the store reclaims it | `guest/store/snapshot.mlir` (§34.4) |

For longer traversals, `guest/sync/crystal.mlir` implements Crystalline-L (Nikolaev and Ravindran, PLDI 2024), based on Hyaline-S. Each domain has an era clock, task records and per-CPU retire batches. `cr_birth` stamps a node before publication. A protected load checks the current era against the slot's reservation. A change requires releasing the slot's old list, reserving the new era and retrying the load; an unchanged era needs no new publication.

Retirement works **by batch**. A batch is linked to slots whose reservations are at least as recent as its oldest birth. Readers release those links when they change or relinquish their reservations; the last release frees the batch. A stalled reader can thus retain a mixed-age batch, but does not hold up batches born entirely after its reservation or unrelated domains.

`guest/lib/container/lfhash.mlir` gives each hash set a domain. Its buckets are sorted Harris lists: deletion marks a link before physically unlinking the node. SCOT (Arovi and Nikolaev, PPoPP 2026) makes optimistic traversal of a marked chain compatible with reclamation. At each step the last safe predecessor must still point to the first marked node, or the search restarts at the bucket head. A caller keeping a result beyond its protection must take its own reference, as in `guest/media/imgcache.mlir`.

### 39.4 Make reclamation compiler-visible without wrapping every pointer

The `sync` dialect (`compiler/include/ring0/Sync/SyncOps.td`) expresses protection at shared links, not at every dereference. `sync.acquire` requests a task-owned record for `hazard` or `crystal(%dom)` and can return null at the record limit. `sync.protect` loads a link and protects its result in a slot. `sync.clear` clears a hazard; `sync.dup` copies a crystal reservation between slots. `sync.release` ends the scope. After unlinking, `sync.retire` supplies the reclamation node and release function, plus the object for hazard retirement. The operations model memory reads and writes so the compiler cannot freely move ordinary accesses across them.

`ring0-lower-sync` (`compiler/lib/Conversion/LowerSync.cpp`) applies three local rewrites before emitting the `hp_*` and `cr_*` calls:

- **Coalesce scopes and slots.** A release and subsequent acquire of the same scheme and domain can share a record across effect-free operations. A new protection of the same slot can replace a preceding clear. An unused protection result needs no protection.
- **Elide provably unnecessary protection.** A link in a constant global, or in a nonescaping local allocation storing only null, global or stack addresses, can be loaded directly. A following hazard clear can also go if the slot was known empty and the record's uses permit that proof.
- **Batch crystal retirements.** Compatible retirements in a block can share one `cr_retire` call. Those directly in an `scf.for` body or the after-region of `scf.while` can use a 16-pointer stack buffer per domain and release function when both are loop-invariant and the loop contains no `work` operations. Full buffers are sent immediately and the remainder on loop exit. Hazard retirement stays individual.

These rewrites can extend retention or delay submission to the reclaimer. Records follow tasks across preemption and migration; a CPU's retire list is not the reader's identity. Neither protection scheme substitutes for device completion. The compiler cases are in `compiler/test/Sync/`; guest cases in `guest/test/sync/hazard_test.mlir` and `guest/test/sync/crystal_test.mlir` cover stalled readers, independent domains and concurrent set operations.

### 39.5 Control the number of searching workers

A worker looking for work consumes CPU time. The guest limits redundant searches rather than keeping every idle CPU spinning. Waste-Efficient Work Stealing and its OpenCilk implementation provide a task-parallel comparison, not an elapsed-time guarantee for a VM with I/O. [F03] [F04]

`guest/sched/idle.mlir` distinguishes running, searching and idle CPUs. A per-node resting mask covers searching and idle CPUs; a shared 64-bit idle mask separates the two. A publisher considers waking a thief after publishing a wake-up, offering a group child, or leaving at least two items on the deque. A lone ordinary spawn is often joined locally. An online searcher not marked preempted in the publisher's node normally suffices. Otherwise the publisher looks for a nearby idle CPU, skipping nodes already being searched and preferring vCPUs not marked preempted.

A searcher leaving its node without another effective searcher passes the wake-up on if stealable work remains. This also applies when a claimed CPU gets a local task before it searches: publishers may already have relied on it. A deadline task that would queue behind an earlier or equal deadline can claim an idle CPU directly, regardless of the searcher count (`guest/sched/task.mlir`).

`guest/sched/distribute.mlir` first tries the CPU running a joined child, then samples two of the four nearest CPUs and prefers the fuller deque. The remaining search uses per-node bit masks of listed deques in topology order: SMT sibling, shared cache, package, then NUMA distance (`guest/sched/topology.mlir`). The owner lists a deque on publication and clears the listing when it observes the deque empty. A thief may have emptied it meanwhile; an extra probe is harmless. A successful steal targets half the deque, oldest first, at least one and at most eight items. Failing that, a thief can take movable run-queue work.

### 39.6 A concrete park and wake protocol

1. With interrupts disabled, the idle loop runs local work or searches. On failure it scans its hazard retire list, reports quiescence, publishes its idle state and sets its mask bit.
2. After a fence it rechecks the reschedule flag, local queue and listed deques. If work appeared, it does not halt. A publisher pushes and lists work **before** fencing and reading the masks. These paired store–load orderings close the window between the failed search and publication of idleness.
3. A waker claims a CPU by atomically clearing its idle bit. `sched_kick` sets the reschedule flag and sends a reschedule IPI (vector `0xF1`) to an idle or tick-stopped remote CPU. A claim assigns a searcher, not ownership of any particular item.
4. A CPU about to halt checks for a pending reschedule with interrupts disabled. `native.sti_hlt` lowers to `sti; hlt` (`compiler/lib/Conversion/LowerNative.cpp`); the STI interrupt shadow closes the gap before the halt. Interrupt exit does not switch the idle task directly into ordinary work. The idle loop leaves the idle state first and schedules or searches again.

The 1 ms scheduler tick can stop when no work requires it. Tick shutdown has its own recheck: publish the stopped state, then reread the queues. New local work restarts the tick; a remote enqueuer checks the stopped state after publication. `guest/test/sched/pfor_test.mlir` covers both waking an idle thief and passing on a claim.

### 39.7 Idle policy belongs to the guest and host together

The idle loop has two different reasons to poll:

- If the next timer is less than 200 µs away, it waits with interrupts enabled until the timer or a reschedule request. It avoids `PAUSE` here because KVM pause-loop exiting could deschedule the vCPU.
- Otherwise `guest/io/haltpoll.mlir` uses a guest halt-poll window only with `KVM_FEATURE_POLL_CONTROL`. Each CPU disables host halt polling through `MSR_KVM_POLL_CONTROL`. Only a CPU that observed an empty idle mask on entry polls. Its window starts at zero, grows for a near miss, shrinks for a long sleep and is capped at 200 µs. Recent device polling consumes part of the window. Without this feature the guest skips this second poll and leaves halt polling to the host.

Device completion polling is separate. With MSI-X and a poll task, `guest/io/virtio.mlir` reaps once in the handler and lets the task poll the entry's queues in windows, yielding between windows. The budget starts at 20 µs, stays within 1–200 µs, grows only on a productive window without competing work and falls with contention. Runnable competition, two consecutive empty windows or the 200 µs round limit trigger interrupt rearming and a check for racing completions. Until a poll task is available, the entry remains interrupt-driven. Queues without MSI-X require polling.

The final idle instruction is `HLT`, visible to the host. Avoiding a VM exit is not the only objective: a polling vCPU can compete with a backend or an SMT sibling. The guest does not require host support for direct `MWAIT` passthrough. [F12]

### 39.8 Locks, delegation and owner stalls

`guest/core/atomic.mlir` provides test-and-test-and-set spinlocks, including interrupt-saving variants. `guest/core/sync.mlir` provides MCS queue locks and sequence locks. Spinlocks and MCS locks disable guest preemption while held. MCS is used for page allocator node lists and the timing wheel (`guest/mm/phys.mlir`, `guest/sched/wheel.mlir`). FIFO admission, including designs such as Hapax [F07], cannot make a host-descheduled owner or successor run.

`guest/sync/mutex.mlir` distinguishes **FIFO parking** from **unconditional handoff**. An uncontended acquisition takes one CAS. A blockable contender may spin for up to 20 µs while the hazard-protected owner runs on a vCPU not marked preempted, no handoff is pending and the contender needs no reschedule. Otherwise it parks and lends urgency (§32.3). Unlock normally wakes the first waiter and releases the mutex for competition. If that waiter finds it taken again, it requests handoff: new contenders stop barging and the next unlock transfers ownership directly. A caller that cannot block spins instead; the parking threshold is not a bound on its wait.

`guest/core/delegate.mlir` uses contention and batch-size averages to select a direct attempt, bounded spinning or publication for flat combining. A combiner detaches a stack of requests, reverses it into submission order and groups only consecutive commuting operations. Other operations run singly. Requesters can sleep on their own wait objects (`guest/sched/wait.mlir`). Exclusive lock requests have a separate FIFO handoff. The holder releases and rechecks the publication list after at most eight passes unless it handed ownership on. This amortizes lock traffic but still leaves requesters dependent on the holder.

### 39.9 Move computation quickly and ownership deliberately

Stealing addresses transient imbalance; tick-time balancing addresses persistent skew, using guest interrupts and IPIs rather than a userspace interrupt mechanism. [D13] `guest/sched/distribute.mlir` estimates migration cost as `50 µs × 2^L` for topology level *L*. A tick can pull a movable task when either:

- the victim has at least two more queued tasks (three across NUMA nodes) and its queue delay reaches the migration cost; or
- the victim has a longer queue and its delay exceeds the local delay by at least twice the cost.

A host-preempted victim has the additional rule in §39.1. Busy CPUs can also wake a thief or push work to a tick-stopped neighbor. Queue measurements are hints; removal requires the victim's lock. Hard affinity excludes a task from stealing. Soft affinity, including `work.spawn … near` for virtio-net receive tasks in `guest/net/stack.mlir`, allows another CPU to execute the task without changing which queue it serves.

**Flow ownership.** `guest/net/steer.mlir` can steer by the RSS indirection table with hash reports, or by software on a single queue with several CPUs (§10.2). Other configurations process packets where they arrive. When balancing is active, the controller samples bytes and delay every 100 ms. Five consecutive skewed samples are required: the hottest owner must exceed 125% of mean load, carry at least 64 KiB per interval and have no less queue delay than the coolest. It moves at most one eligible group, resident for at least two seconds and carrying between one eighth and one half of the load gap. A single dominant flow is not split.

The controller marks the old owner for draining before publishing the new owner. Other tasks forward that group's packets to the old owner while the mark is set. With RSS the device table must also be updated. The old owner drains its receive queue and handoff ring, then clears the mark under the lock that forwarders use to recheck it. This preserves processing order across the handoff.

**Interrupt ownership.** In `guest/io/virtio.mlir`, an MSI-X entry assigned without a fixed queue owner initially targets the creator. The first eligible submission after `DRIVER_OK` can retarget it to the submitting CPU. All queues sharing the entry move together. After programming and reading back the new target, the old vector keeps its handler until a timer on the old CPU finds no pending interrupt for it in the local APIC IRR. Stealing a task does not itself reroute an interrupt.

## 40 Optimize effects, representations and machine code together

### 40.1 Extend optimization beyond isolated pure expressions

`compiler/lib/Conversion/Pipeline.cpp` runs `ring0-eqsat` after layout lowering has exposed byte offsets but before native operations lose their resource effects. Within each basic block, `compiler/lib/Transforms/EqSat.cpp` represents integer and address expressions in an equality graph. Each memory-effect resource has its own compile-time state. A read depends on its operands and the states it reads; a write advances the affected state. An operation with unknown effects advances every state.

A load can forward a store to the same address or look past a store to a provably disjoint location, including non-overlapping constant ranges of one record. Extraction keeps effectful operations in their original order, a restricted form of effect-aware extraction [F01]. It can reuse an earlier reader but cannot invent a new device read or speculate a potentially trapping division. Canonicalization and common-subexpression elimination follow; ThinLTO provides further optimization across modules.

`compiler/include/ring0/Native/NativeOps.td` distinguishes port I/O, MMIO, time, entropy and CPUID state. A device read can change device state, as with a FIFO pop. A doorbell write changes device state and may cause the device to read memory. Neither is modeled as a write to ordinary memory. Matching CPUID queries can share a result across a plain store, but not across a change to CPUID state. Two `native.rdtsc` reads remain distinct. `compiler/test/Transforms/eqsat.mlir` exercises these distinctions.

### 40.2 Model the three relevant orders explicitly

| Observer | Required order | Example |
|---|---|---|
| Another CPU | Publication must make the relevant writes visible to the reader. | Atomics and seqlock fences in `guest/core/sync.mlir` |
| A device | Descriptor and payload writes precede transfer of ownership; notification follows the ring protocol. | `guest/io/vring.mlir` |
| Recovery after a crash | The referenced data must be durable before its commit record can establish a new root. | `guest/store/store_log.mlir` |

The coherent virtqueues use release publication. Reading the device's event state after updating an index also requires store-to-load ordering, expressed with `io.device_fence`. Event suppression can avoid a notification; it cannot remove descriptor publication. Conversely, no CPU memory fence substitutes for the storage protocol's flushes. Device completion also does not by itself retire every software reference to a buffer (§42.8).

### 40.3 Select representations globally

`build/build.sh` runs `r0-gen layoutplan` over production guest sources, excluding `guest/test/`. The plan records weighted field accesses, atomic use and address-taking. `compiler/lib/Conversion/LowerLayout.cpp` resolves one representation per record against that shared plan, so callers and callees agree on offsets.

For `repr "auto"`, the candidates are declaration order, decreasing alignment and, with a plan, descending access weight, descending weight per byte and packed placement. The cost accounts for access frequency, expected cache-line splits and the number of lines occupied. Atomic and address-taken fields must stay aligned. Records embedded in an `expect_size` record keep their declared layout. `compiler/test/Layout/repr.mlir` covers selection, pinned layouts and alignment. This is global field placement, narrower than general layout assignment [F02]: it does not transpose arrays of records or insert conversions between representations.

### 40.4 Include lifetime and reuse in the layout model

Different lifetimes require different plans:

- **Frame.** `guest/render/rendergraph.mlir` orders passes. `guest/render/scratchalloc.mlir` assigns transient targets to backing storage using inclusive first-use to last-use intervals. Targets that can be live together need disjoint storage. The arena can grow and be reused on later frames.
- **Audio period.** The generated schedule assigns constant offsets to edge-buffer instances. It can reuse an offset after the last consuming firing, not during that firing (§42.1).
- **Suspension and stack.** LLVM coroutine splitting identifies values live across suspension. `ring0-stack-lifetimes` marks stack-object lifetimes for backend slot reuse; `compiler/test/Transforms/stack-lifetimes.mlir` covers disjoint and overlapping cases.
- **Parallel ranges.** `guest/sched/pfor.mlir` splits ranges lazily rather than allocating a task for every possible subdivision. It checks whether stealable work is already available; a child that cannot be created runs inline.
- **Repeated reads.** Immutable logical extent bytes survive physical relocation. `guest/store/cache.mlir` can retain them across callers; a holder's reference can outlive cache residency.

### 40.5 Treat cost-model error as an engineering target

| Decision | Inputs and limits |
|---|---|
| Equality-graph extraction | Greedy expression-tree costs, including 4 for a load, 3 for multiplication and 20 for division. These are relative weights, not measured cycles. |
| Record placement | Static access weights and layout constraints (§40.3), not a trace of the running guest. |
| Byte compression | Per-shard encode costs and ratios, decode costs and device service time. Periodic probes refresh the alternatives (§41.5). |
| AEAD batches | `guest/crypto/offload.mlir` prices inline work, parallel work including handoffs, and device submission including per-request issue cost. Calibration, available parallel width, queue count and buffer constraints limit the choices. |
| Column computation | A measured submission cost and separate per-block estimates for CPU and GPU scans and sums (§41.4). |

These models answer different questions. For example, a cheap expression can be chosen during compilation, while a GPU crossover depends on the current device and the number of eligible blocks in this window. `tools/bench.sh` and `tools/benchstat.py` support comparisons across guest builds; their reports are not run-time policy inputs.

### 40.6 Use upstream sparse compilation without importing its runtime

`compiler/lib/Conversion/Sparsify.cpp` skips modules without sparse types. Otherwise `ring0-sparsify` runs MLIR's sparsification and bufferization pipeline [F14] [F15]. Dense tensors go through One-Shot Bufferize; sparse operands are assembled from caller-owned buffers. The sparsifier lowers `linalg.generic` using merge lattices (Kjolstad et al., 2017) and generates direct accesses to storage memrefs. Remaining dense buffer operations become loops. A surviving `memref.alloc`, `memref.realloc` or `memref.dealloc` is an error, as is a `memref.copy` unless both layouts are identity layouts. The guest does not link a sparse runtime or the generic `memrefCopy` helper. See `compiler/test/Sparse/`.

The consumer is `guest/media/sparsefir.mlir`. For `ch` interleaved channels, let `span = (ntaps − 1) × ch`. Reversing each nonzero tap into `g[span − k × ch] = h[k]` turns convolution into the correlation `y[s] = Σ g[m] × window[s + m]` over stored coordinates. The inner loop visits only nonzero taps. `guest/media/audio.mlir` selects this form when `span < 2^20` samples and its estimated cost `2.30 × nnz + 10.19` is below the dense estimate in equivalent direct taps: `ntaps` for direct evaluation or `B + floor(4 × ntaps / B)` for partitioned convolution (§37.4). These are selection weights, not guarantees about execution time.

### 40.7 Preserve semantic categories down to useful specialization points

The operation definitions under `compiler/include/ring0/` and lowerings under `compiler/lib/Conversion/` preserve information until it is useful. [Dialects](DIALECTS.md) gives the individual contracts.

| Operation family | Information used during lowering |
|---|---|
| `work.spawn`, `work.join`, `work.wait`, `work.await`, `work.periodic` | Task and suspension boundaries. Stackful code calls the scheduler; continuations use switched-resume coroutines. `work.run` can start eagerly and hand off on actual suspension. |
| `work.parallel_for`, `work.parallel_reduce`, `work.fire`, `work.mode_dispatch` | Range structure, reduction kind, static rates or a finite mode set. Lowerings can outline ranges, serialize bounded work or emit direct actor calls and a switch. |
| `layout.addr`, `layout.load`, `layout.store`, `work.percpu_ref`, `work.percpu_add` | Record, field and owner. Offsets become constants; access alignment is what the chosen representation guarantees. Local per-CPU references use the GS base; owner-only additions need no lock prefix. |
| `io.vq_publish`, `io.vq_kick`, `io.vq_reap`, `io.dma_map_sg`, `io.device_fence` | Negotiated split or packed format, DMA direction and ordering domain. A bounded `!io.sg<N>` span can use stack storage. |
| `data.extent_encode`, `data.extent_decode`, `data.encoded_match`, `algo` operations | Codec and algorithm attributes select guest entry points. An encoded predicate must be valid for the representation. |
| `data.edit`, `data.publish`, `data.durable`, `data.view_delta` | Batched changes, visibility, durability and derived-index changes are distinct operations. |
| `render.tile`, `render.blit`, `render.use`, `render.present` | Tile and rectangle bounds, graph resource use and presentation. |
| `sync.acquire`, `sync.protect`, `sync.clear`, `sync.dup`, `sync.release`, `sync.retire` | Reclamation scheme, protected source and scope. `ring0-lower-sync` can elide unnecessary protection, merge scopes or batch retirements (§39.4). |
| `native` | Architectural effects, register constraints and entry conventions (§40.8). |

`compiler/include/ring0/Interfaces.td` defines `SchedulingOpInterface` to distinguish suspension from blocking a stackful task, and `EncodedAccessOpInterface` to distinguish equality and order predicates on encoded storage. The latter does not imply that all compressed formats preserve order.

### 40.8 Make the IR-only rule exact at architectural boundaries

`compiler/lib/Conversion/Contract.cpp` rejects authored inline and module-level assembly. The guest describes machine operations in IR. `compiler/lib/Conversion/LowerNative.cpp` is host-side code that emits LLVM intrinsics, constrained inline assembly, compiler-owned helpers and module-level entry code for interrupt stubs, PVH entry and the AP trampoline. The restriction is on authored guest source, not on what the compiler can emit.

An interrupt can arrive between arbitrary instructions. Its stub saves general registers, establishes a frame pointer and saves enabled extended state using XSAVEC when available or XSAVE otherwise, with a cleared save-area header for XRSTOR. A cooperative switch occurs at a call boundary: its context holds `rsp`, `rbx`, `rbp` and `r12`–`r15`. It does not pay for an interrupt frame.

### 40.9 Feed machine results back into semantic choices

`build/build.sh pgo` collects IR counters across the selected verification cases. Both production and test builds use the merged profile for optimization, machine function splitting and outlining. BOLT uses **separate** instruction samples from each profile-use image: the selected tests for the test image, the desktop monitor workload for production. Addresses are not interchangeable across links. Only variants with samples are rewritten (§24.5).

Transform tuning is independent. `compiler/tools/autotune.py search` compares schedule parameters on the host using successive halving. A schedule's `.tuned` file under `compiler/transforms/` supplies the chosen parameters when present; otherwise the schedule defaults apply. Neither this search nor profile collection runs in the guest. The on-line estimates in §40.5, by contrast, belong to the running subsystems.

## 41 Executing over stored representations

### 41.1 Two complementary forms of transparent compression

`guest/store/object.mlir` exposes logical bytes independently of the encoding on disk. Ordinary objects use byte codecs. Typed columns and tables use a representation that can also answer predicates and aggregates without reconstructing the whole chunk. Both use the same extent references, copy-on-write trees, snapshots and commits. `obj_read` returns the original bytes in either case.

The object class fixes the logical chunk size at creation (`guest/layout/object.mlir`, `guest/store/asset.mlir`): **64 KiB** for ordinary bytes, columns and tables, **128 KiB** for images, **256 KiB** for audio and video. A typed column holds little-endian i64 or f64 values; writes, appends and truncations must respect 8-byte boundaries. A typed table has 2–16 i64 columns and requires whole rows. An encoded f64 must reconstruct every bit, including signed zeros, subnormals, infinities and NaN payloads.

Attributes and metrics illustrate a separate use of typed encoding. `guest/store/attr.mlir` packs application fields into blobs stored as ordinary objects. `guest/core/metrics.mlir` encodes an in-memory time series; it is not a second persistent store.

### 41.2 A concrete encoding portfolio

The low byte of the extent codec word in `guest/layout/store.mlir` selects raw bytes (0), LZ4 (1), Zstandard (2), dictionary Zstandard (3), a composite list of piece references (4) or typed column/table data (5). Dictionary storage and content-defined deduplication are implemented in `guest/store/dict.mlir` and `guest/store/cdc.mlir`. Composite extents refer to slices of same-shard pieces; they are not another general-purpose compression algorithm.

A 64 KiB typed chunk holds up to 8,192 values. Its encoded form contains a header, summaries and payloads for blocks of up to 1,024 values. `guest/store/tcol.mlir` and `guest/store/tcoltab.mlir` keep raw bytes when the typed representation is not smaller. The byte-codec retention threshold in §41.5 does not apply to this choice.

| Representation | Packing and reconstruction |
|---|---|
| i64, FastLanes frame of reference [F16] | `guest/lib/compress/ffor.mlir` takes `base = min` and `w = bits(max − base)` using an unsigned difference. Code `i` is row `floor(i / 16)` of lane `i mod 16`. Each lane's 64 rows occupy `w` little-endian bit-packed words, interleaved at word `16k + lane`. A constant block has width zero. |
| f64, ALP [F17] | `guest/lib/compress/alpf.mlir` rounds `v × 10^e × 10^−f` to an integer and packs the digits by frame of reference. Only a bit-identical decode qualifies. Exceptions store the original bits and a u16 position. Sampling up to eight blocks of 32 values narrows 190 exponent/factor pairs to at most five candidates for block-level selection. |
| f64, ALP-RD [F17] | `guest/lib/compress/alprd.mlir` samples a cut `r` from 48 through 63 and a dictionary of at most eight high parts. The low `r` bits use frame-of-reference packing. Dictionary codes take `ceil(log₂ d)` bits for `d` entries; a missing high part is stored with its position. Reconstruction joins the bit fields. Each f64 block keeps the smaller encoding. |
| i64 table | Columns are packed separately in one extent, either as values or as wrapping differences from another column in the same row. Every reference column is plain (§41.6). |

Attribute keys use dense dictionary IDs; signed integer fields can use zigzag LEB128. `guest/lib/compress/alp.mlir` scales **integers** divisible by a factor and marks exceptions in a bitmap, distinct from binary64 ALP. The metrics ring fixes an encoding per column for each 64-row block: delta-of-delta for timestamps, base plus i32 deltas for switch counts, runs for interrupt increases, variable-length deltas for network counters and CPU busy time, and decimal scaling plus varints for free-memory percentage.

### 41.3 Execute over encoded values where semantics permit

`obj_col_scan` in `guest/store/tcol.mlir` returns the total match count and writes up to the requested number of positions in ascending order. A cached, raw, inline or delta-backed chunk takes the decoded path. Otherwise a typed extent is read in stored form, CRC-checked and opened if sealed. Holes and unwritten tails contribute zeros.

1. Reject a block whose range misses the inclusive predicate `[lo, hi]`. Accept it whole when the range lies inside the predicate and, for f64, there are no NaNs.
2. For undecided i64 blocks, `ffor_select` compares 16 codes at a time against unsigned bounds relative to the base. Lane masks yield u16 positions within the block. For f64, decode the undecided block and use ordered IEEE comparisons; NaNs never match.
3. Combine chunk results in position order. `store_stat` counters 38–41 distinguish rejected, accepted, compared and decoded work. The first three count blocks; the last counts chunks.

`obj_col_sum` uses `n × base + Σ codes` per integer block, exactly modulo `2^64`. Integer partial sums can be reduced in parallel. Floating-point addition is ordered: decode in parallel where possible, then add individual values in position order starting at `−0.0`. CPU windows hold up to 32 chunks (`guest/layout/tcol.mlir`); per-chunk slots let tasks finish out of order without changing the result.

Table scans and sums project a column and return row positions or a wrapping total. A difference column keeps summaries of its **values**, not just its differences. Only a compared block needs the reference values, unpacked once per chunk. A sum adds the reference contribution over aligned rows, unpacking reference edge blocks where necessary. Shared extents with an incompatible table layout are read decoded.

Other encodings support narrower operations. Attribute lookup resolves a key once in the store's dictionary before comparing IDs; IDs from different dictionaries are not interchangeable. `guest/lib/compress/runagg.mlir` computes counts, integer sums and range counts on runs. `stats --history` uses this for interrupt totals.

### 41.4 Fuse decoding with useful computation

The optional Venus path accelerates **encoded i64 column blocks**, not arbitrary file reads, f64 decoding or table transforms. `guest/render/shaders/tcol.mlir` contains the `ffor_block` compute shader, compiled by `r0-gen spirv`. It combines FastLanes unpacking [F16], on-chip staging [F09] and computation in the same kernel [F08].

A workgroup assigns one row of 16 values to each of 64 invocations. Packed words are staged as separate 32-bit halves with a 17-word row pitch. A scan builds a 16-bit mask per row in registers, then combines adjacent masks without atomic writes. A sum uses an 8-by-8 reduction with carry; neither operation requires `shaderInt64`. A scan needs two workgroup barriers, a sum or combined request three. The shader writes only requested results: 128 bytes of bitmap, 8 bytes of sum, or both per block. A contiguous array of 4-byte completion markers follows the results.

`guest/render/vkcompute.mlir` uses a separate Venus context requiring Vulkan 1.1 and a compute queue. Four run slots share a coherent host-visible buffer mapped write-combining in the guest. Each has its own region, descriptor set, command buffer, stream and fence. The context serializes submission, not the whole wait. A run dispatches one group per block, issues a compute-write to host-read barrier and waits on ring 1. It copies results to cacheable memory and checks each completion marker; an unwritten result is an I/O error. The caller emits matches in ascending order and adds each block's base contribution.

**Selection.** A GPU-capable window holds up to 64 chunks, 512 blocks or 4 MiB of packed words. Let `k` count the undecided blocks for a scan or nonzero-width blocks for a sum. Automatic selection first measures the CPU, then chooses GPU work when `k × (cpu − gpu) > submit`. The per-operation costs are exponentially weighted estimates in nanoseconds per eligible block, with weight 1/8. The GPU estimate includes staging, execution and emission apart from submission. Setup warms up three times, takes the median of five empty submissions and estimates the initial block cost from five runs of 64 width-64 blocks.

**Availability and timeout.** `obj col dev` reports the selection and estimates; `obj col dev auto`, `cpu` or `gpu` selects a policy. Automatic mode can run without Venus. Forcing GPU with no context returns `-ENODEV` for i64 column operations. Once a context exists, a failed or unavailable run leaves the window to CPU tasks. The fence wait defaults to two seconds (`obj col dev wait <ms>`). Timeout abandons the run, not its memory: the affected slot remains unavailable until its fence signals. Other slots can still run. A device-generation change retires the old context; the last holder releases its resources. `guest/test/store/tcol_gpu_test.mlir` covers CPU/GPU equivalence, bounded waits, concurrent runs and device reset.

### 41.5 Price compression over the whole lifetime

`guest/store/codec.mlir` compares raw storage, LZ4 levels 1 and 9 and Zstandard level 3. For `B` logical bytes, write and read service times per byte `w` and `d`, and `R` expected decodes per write, its estimates are:

- raw: `B × (w + R d)`;
- codec `c`: `B × (e_c + R x_c) + r_c B × (w + R d)`, with encode and decode CPU times per logical byte `e_c`, `x_c` and stored/logical ratio `r_c`.

`guest/layout/store.mlir` sets `R = 1`. Encode times and ratios are tracked per shard and option, decode times per codec and service times per store. The model begins with priors, samples under-observed options and probes alternatives in turn every 32 decisions. `obj codec` can fix the device estimate. Obvious incompressible input bypasses the trials. On the normal write path, `guest/store/extent.mlir` keeps attempted compression only at or below 90% of the logical size.

Repeated reads need not pay for decoding again. The cache key is mount, shard and extent ID. Eligible plain extents can also find resident bytes by fingerprint. Concurrent blocking misses for the same key can join an in-flight load and take references to the decoded buffer. A caller that cannot block reads independently. Cold recompression is a separate relocation decision (§41.9), not the foreground codec model.

### 41.6 Choose independently accessible physical units

A logical chunk, a stored extent and a 4 MiB log segment have different boundaries. A small overwrite inside an ordinary chunk can append an offset, length and payload to a raw delta extent rather than rewrite the base. The write must be under 512 bytes; the chain is limited to 2,048 bytes and eight records. Typed columns and tables use deltas only for an append under 512 bytes that leaves the final chunk partial. Filling the chunk, exceeding a bound or making another kind of typed write causes a whole-chunk rewrite. A read merges the base and records.

`guest/layout/store.mlir` defines a **64-byte** extent descriptor with location, stored and logical sizes, codec and flags, CRC32C, references, birth, fingerprint and optional mirror address. Delta extents use a fingerprint word for the owning object. Inline extents can hold up to 32 raw bytes in the descriptor itself instead of using location, fingerprint and mirror fields.

For a table of `k` columns, row-major chunk `c` starts at column `(8192 × c) mod k`. Storing this phase with `k` lets the decoder start at any chunk even when a row straddles the boundary. A difference transform keeps the original value when its same-row reference is outside this chunk. References remain plain, so decoding never follows a chain of columns.

`guest/store/tcoltab.mlir` measures the exact packed sizes of column `j` plain (`P_j`) and relative to each other column `r` (`D_jr`), including padding in the last block. It scores a transform by

` saving(j, r) = (P_j − D_jr) × (w + R d) − R q n_r u `

Here `w`, `d` and `R` are as in §41.5. `q` estimates the fraction of reads projecting one column, `n_r` counts reference values and `u` estimates CPU time per unpacked reference value. A whole-chunk read already needs the reference; a projection may have to unpack it only because of the transform. The encoder repeatedly takes the largest positive saving that keeps reference and transformed roles disjoint. `guest/test/store/tcol_test.mlir` covers straddling rows, reference costs and bounded tails.

### 41.7 Decentralize allocation and defer only truly deferrable work

A shard owns its placement streams and commit queue. `guest/store/store_log.mlir` separates hot, metadata and cold placement where space permits and can reuse an open stream with room under pressure. `guest/store/segalloc.mlir` manages a bitmap of pooled free segments and a cache of up to four segments per shard. Refill starts near the shard's region of the segment table, with smaller batches as space shrinks. An empty pool permits stealing from another cache. Free-space accounting includes both the pool and the caches. This is decentralized allocation in the spirit of [DeLFS][F13] and Bonwick and Adams' magazines, applied to whole segments.

`guest/store/object.mlir` prepares ordinary writes outside the shard lock: read old bytes, apply the edit, encode and fingerprint. Installation validates the prepared chunks together and retries preparation on conflict. A snapshot-visible version retains its extent references. Concurrent commits on the same shard can share one I/O round through `guest/core/delegate.mlir`. Freed storage returns only after the commit dropping its last reference is durable.

`guest/store/lagidx.mlir` defers maintenance of the `(mtime, oid)` index. Each head update queues `{oid, had, old, new}`. A fold groups changes by object and retains only the first old entry and last new entry; unchanged endpoints need no index update. On failure, the failed change and its successors stay queued. `view_by_time` drains all shards before reading, and a commit drains its own shard before capturing state. Periodic maintenance also drains queues. Mount rebuilds segment accounting from recovered state rather than trusting stale live counts.

### 41.8 Make multi-shard atomicity a narrow operation

`guest/store/txn.mlir` implements write transactions with preconditions. A commit acquires participating commit queues in ascending shard order, prepares object writes outside the shard locks, then takes those locks in ascending order. It validates the preconditions and installs the changes in one hold. A changed prepared chunk requires re-preparation. A single lookup sees the state before or after the install; **a sequence of independent reads can straddle it**. Use a volume snapshot for a consistent cross-shard read.

Visibility in RAM precedes durable acknowledgment. A single participant uses its ordinary commit. Several participants group their data writes, flush, write `PREPARED` records and flush again. The lowest-numbered shard coordinates the transaction and records the `DECISION`. Only after that decision is durable can the transaction be acknowledged and freed blocks returned. Recovery in `guest/store/store_sb.mlir` follows valid commit chains from the checkpoint, accepting prepared state only with the corresponding decision. An undecided record terminates its chain and is cleared before reuse.

`guest/store/snapshot.mlir` uses version lifetimes `[birth, death)` in shard epochs. A snapshot takes the current epoch and advances it. A volume snapshot (`store_snapshot_all`, shell `obj snapshot`) takes every shard's cut inside one coordinated transaction. Shard 0 records the volume snapshot and member mapping; reads resolve the member for the object's shard. This cut is durable across all shards or none.

### 41.9 Reclamation and cleaning share a resource budget

`guest/store/store_sb.mlir` starts due maintenance jobs separately, without starting another instance of a kind already running. Automatic cleaning normally starts below 10% free segments, or below 5% under overload, provided the free-space summary indicates reclaimable bytes. Writers and commits that exhaust space can run a foreground pass and retry while it makes progress.

`guest/store/segacct.mlir` groups sealed, non-residual candidates by free bytes, four bins per doubling. A pairing heap exposes the oldest segment in each bin. Selection scores those roots by `(1 − u) × age / (1 + u)` for live fraction `u` (Rosenblum and Ousterhout, 1992), removing the best repeatedly for up to four victims. This avoids a full segment-table scan. The free-space spread within a bin is at most 5/4, giving the selected root at least two thirds of the best score among filed candidates.

`guest/store/cleaner.mlir` checks segment summaries against live trees, folds eligible deltas, marks live tree nodes for copy-on-write and reads survivors through the bulk block class. Shard workers are limited by the compression width. Cold byte extents, by default at least an hour old, can be recompressed with Zstandard level 19, optionally with a dictionary, if smaller. Typed extents keep their encoding. Overload defers cold recompression on automatic passes, not on explicit `store_clean` requests. Relocation changes the descriptor rather than the extent ID. The old location is released after durable commit; checkpoint or commit records can keep a residual segment pinned.

Two reserves protect progress. Writers leave `min(shards, max(1, floor(segments / 8)))` free segments for relocation. At mount, `guest/store/mres.mlir` reserves up to `shards × compression width` stored-extent buffers, capped at 32. A relocation wave takes available buffers together and never waits for more while holding some. A smaller reserve narrows the wave.

## 42 Compile regular pipelines and schedule irregular work

### 42.1 Remove runtime scheduling inside fixed-rate regions

`build/build.sh` invokes `r0-gen sdf` on `guest/media/audio.sdf`. The generator in `compiler/tools/r0-gen/r0-gen.cpp` emits a direct `audio_sdf_step` for a 20 ms period, with constant scratch offsets rather than run-time FIFO operations. `guest/media/mediasched.mlir` provides the kernels and graph instance.

1. **Balance.** In `edge SRC DST CONSUME PRODUCE INITIAL`, the consumption count comes first. With production `p` and consumption `c`, repetitions satisfy `q(SRC) × p = q(DST) × c`. Rational propagation gives the smallest integer period. Balance is necessary but does not establish readiness; the generator simulates firings from the initial tokens and rejects deadlock [F18].
2. **Fuse.** `fuse A B` names a combined kernel `SYMBOL_A__SYMBOL_B`. The connecting edges must have equal rates at both ends and no initial tokens, and another path from A to B must not create a cycle on contraction. The fused edges need no scratch. The graph supplies the combined kernels; the generator does not synthesize arbitrary kernel bodies.
3. **Compare orders.** List schedules choose the first ready actor in declaration order, the smallest net increase in live tokens, or the deepest ready downstream actor. Acyclic graphs also admit a flat single-appearance schedule and APGAN (Bhattacharyya, Murthy and Lee, 1997), which clusters adjacent actors by greatest common divisor of repetitions without introducing cycles.
4. **Place buffers.** An instance lives from the firing making an edge nonempty through the firing emptying it, inclusive. Its linear storage covers the peak tail position rounded up to 32 bytes. An edge with initial tokens stays live for the period and moves remaining tokens back to the start. First-fit placement tries decreasing size, start order and decreasing duration, keeping the smallest plan (Murthy and Bhattacharyya, 2001). The checker verifies port bounds and disjoint storage for simultaneous lifetimes.
5. **Select and emit.** Least scratch wins; ties use fewest firings before the first sink, then candidate order. The generated header reports the alternatives, peak-live lower bound and placement. `compiler/test/Gen/sdf-schedules.sdf` shows why minimizing tokens at each step need not minimize scratch after reuse.

The system graph produces 960 stereo frames at 48 kHz. Three resampler firings each output 320 frames. The 22,050 Hz clip edge is **bounded variable-rate**: space is reserved for 148 frames per firing (296 stereo samples). The clip supplies exactly the count the resampler needs and passes that count through the graph's count queue. The paired consumer empties the slot; exceeding the bound is a step error. Other actors include a tone, fused gain and mix, an eighth-order 30 Hz Butterworth high-pass and a peak limiter with 96 frames of lookahead. The graph allocates nodes, scratch and the S16 output period at construction, not per step.

### 42.2 Extend static scheduling to finite operating modes

A `.sdf` file can declare common actors followed by `mode NAME` sections. Each mode has its own repetitions, firing order and buffer plan. Unlike systems that infer finite actor behavior [F10], the generator takes the modes from the graph. It emits `work.fire` for actor calls and `work.mode_dispatch` for the step switch.

`NAME_sdf_transition(scratch, from, to)` runs at a period boundary. Delay edges with matching endpoints, rates and initial counts carry their tokens into the new plan. When offsets differ, staging beyond the largest plan protects the old bytes while other destinations are initialized. New delay state starts at zero; obsolete state is discarded. `compiler/test/Gen/sdf-modes.sdf` exercises overlapping old and new placements.

The audio graph has no delay tokens at a boundary. In mono mode the sink kernel combines upmix and S16 conversion; in stereo mode the tone is upmixed earlier and the final kernel combines limiting and conversion. `audio_graph_set_clip` prepares a mono or stereo 22,050 Hz clip replacement and its resampler outside the step. A pending replacement returns `-EBUSY`. The next step takes the replacement and selects `mode = channels − 1`. Without `carry` the new clip starts at its first frame. With `carry` the caller identifies the same material in another channel layout: the replacement continues at the old position and fractional phase, reconstructs history from the new clip and carries limiter and high-pass state. Retired nodes are released outside the step.

### 42.3 Keep audio time, guest time and display time distinct

`guest/media/mediasched.mlir` runs the player as an EDF task with a constant-bandwidth server. It wakes at `start + k × 20 ms`, asks `snd_play_free` how many periods it can refill and renders up to that many, stopping on end of source or error. A late wake can refill several periods. The default queue depth is four periods (80 ms); `au_sink_set_depth` permits 2–16. The boot chime uses 16. Once the queue runs dry, later scheduling cannot recover the missed audio.

For the system graph, `guest/media/drift.mlir` estimates device rate from completed frames and observed completion times. Delays are one-sided. Over the last 384 observations, the estimator constructs the lower convex hull and uses the edge spanning the mean frame count (Moon, Skelly and Towsley, 1999; Zhang, Liu and Xia, 2002). It assumes nominal rate until the observations span five seconds and bounds the estimate to ±1%. The player clamps the rate ratio `ρ` to ±1,000 ppm around nominal and steers the resampler to

`(48000 / 22050) × ρ × (1 + e / (22050 × 10 s))`,

where `e` is clip frames consumed minus the frames called for by guest time. The proportional correction is limited to ±500 ppm. Changes take effect at a block boundary with phase preserved. Network playback in `guest/media/source.mlir` instead uses the RTP sender-clock estimate.

`audio_play_stat` reports wake and render timing, completions, underruns and estimated drift. An underrun is attributed to host steal when any vCPU lost at least 20 ms during the observation interval. This is an attribution rule, not proof of cause. Without KVM steal-time data, none are attributed to the host.

Video and display use separate clocks. `guest/media/timeline.mlir` can follow monotonic time or fit media time to the last 32 audio observations, bounding the slope to 95–105% of nominal. `guest/render/compositor.mlir` uses an absolute 60 Hz grid. An idle update can take the current unused tick immediately; a late frame skips to a future tick. Damage and requests coalesce, and a tick without damage needs no presentation.

### 42.4 Backpressure should follow scarce resources

`guest/io/blkqueue.mlir` limits outstanding commands. `guest/io/blkfair.mlir` separately accounts in sectors with deficit round robin across synchronous reads, synchronous writes and commit dependencies, bulk transfers and speculative read-ahead. An empty class loses its credit. Read-ahead cannot occupy every slot. `guest/net/txsched.mlir` accounts in bytes across eight TX classes, with token-bucket shaping and CoDel delay control.

`guest/io/virtio.mlir` adapts polling to both completions and runnable work. The window starts at 20 µs and stays between 1 and 200 µs. Without competition, a productive window doubles the budget and an empty one halves it. With `L` other runnable tasks, divide by `L + 1` after work or `2 × (L + 1)` after an empty window. The polling task yields between windows; competing work, two consecutive empty windows or the round's 200 µs limit end the round.

Urgency follows dependencies, not an entire subsystem. `guest/sched/urgency.mlir` follows mutex owners and joined children, with a maximum of eight dependency steps. Combining can also borrow a waiter's urgency. A loan ends with the dependency and is bounded by 10 ms of the receiver's CPU time.

### 42.5 Batch according to age, bytes and useful work

The limits bound different critical sections. Virtqueue reaping takes up to 32 completions per queue-lock hold (`guest/layout/vq.mlir`). A receive task takes up to 64 frames per poll (`guest/net/stack.mlir`). Snapshot sweeps examine up to 1,024 entries per shard-lock hold (`guest/store/snapshot.mlir`). Concurrent commit callers on one shard can share an I/O round (§41.7). None of these paths needs to wait for a full batch.

### 42.6 Pipeline lookups without assuming every table is the same

For multiple independent keys, `hm_get_batch` in `guest/lib/container/hashmap.mlir` hashes up to eight keys and prefetches their home groups, matches control bytes and prefetches first candidate slots, then finishes the probes. This overlaps independent cache misses without changing the map's membership test. `guest/net/dnstop.mlir` uses the batch for the eight shortest suffixes, or all suffixes of a shorter DNS name, in its heavy-hitter candidate map.

The resolver blocklist is a different lookup: immutable, built on the host and confirmed by exact comparison after filtering. The store's fingerprint filter likewise avoids an index descent only on a definite miss. §38.2 describes the structures and their membership guarantees.

### 42.7 Compose cryptography with I/O while preserving its function

`guest/crypto/aead.mlir` retains key-derived state across messages. AES-GCM contexts hold round keys and eight GHASH powers; ChaCha20-Poly1305 retains the key and derives the message-specific authentication key per message. `guest/crypto/ct.mlir` provides full-length tag comparison, selection and volatile wiping. CPU feature choices are described in §37.6.

A direct `aead_open` authenticates before writing plaintext. `guest/crypto/offload.mlir` distinguishes that contract from a device's buffer behavior: a device can write before reporting a failed tag. The device path wipes rejected output, and a batch with any in-place open stays on the CPU. Callers use each job's status before consuming its output.

For encrypted store volumes, `guest/store/crypt.mlir` seals the **stored** representation after compression using AES-256-GCM-SIV and the volume UUID as associated data. The extent carries a sealed flag. The read path opens the stored bytes before interpreting the codec payload.

### 42.8 Completion and cancellation are different events

`guest/sched/wait.mlir` records a signalled value even if the signal comes first; otherwise a wake releases registered waiters. `guest/io/compq.mlir` lets interrupt-context callbacks enqueue `{token, len, aux}` records for later consumption. Neither mechanism alone determines when a device has finished with memory.

`guest/io/virtio.mlir` distinguishes two timeout paths:

- **Recover a synchronous request.** `vq_call` timeouts account for measured KVM steal time, using monotonic time alone when unavailable. With `VIRTIO_F_RING_RESET` the transport can reset the affected queue. Otherwise, or if the device needs reset, it resets the device. It freezes affected queues, collects requests into preallocated drain arrays and resets before releasing chains. Collected requests normally complete with `-ETIMEDOUT`.
- **Detach the consumer.** `vq_cancel` leaves the chain posted. When the device returns it or reset collects it, the transport unmaps the chain and invokes the release function exactly once instead of notifying the original consumer. `guest/io/rng.mlir` uses `vq_call_dma` with a release function: a successful give-up returns `-ECANCELED` while the slot remains owned by the request. A second give-up with an outstanding cancelled request on that queue, or `DEVICE_NEEDS_RESET`, triggers recovery.

A timed-out compute dispatch similarly retains its slot until the fence signals (§41.4). Storage has a different boundary: `txn_abort` discards an uncommitted batch; it does not reverse a durable commit.

### 42.9 A simultaneous workload

Consider a download writing an object while a reader uses a snapshot, a progress display updates and audio plays. The receive task processes ready packets. Chunk preparation can run in parallel before installation under the shard lock; the snapshot retains references to earlier versions. The display can merge intermediate progress changes into one frame, but the store cannot discard versions still visible to that reader. The audio player refills periods according to device consumption rather than display ticks.

These operations use one scheduler with different admission and completion rules. Interactive and deadline tasks bypass the work-stealing deques. Idle CPUs can steal available chunk or tile ranges; when the work runs out, `guest/sched/idle.mlir` arms the wake-up path before sleeping. Static scheduling removes actor dispatch inside the audio period, not the scheduling of I/O, presentation or competing tasks.

## 43 Choosing an execution path

### 43.1 Direct calls, tasks and queues

Start with a native call when the caller can consume the result immediately. A task is useful when there is independent work to run. A wait object is useful when a result depends on another task or a device. Neither the source directory nor the IR dialect is a reason to enqueue work.

For example, `guest/net/httpd.mlir` can start processing a connection on the accepting CPU. A connection that has to wait can suspend as a continuation. Contrast that with the fixed-rate region of `guest/media/audio.sdf`: its firing order and scratch storage are known when the image is built. A scheduler decision between each pair of operators would not uncover more parallelism there.

### 43.2 What to keep in the IR

Leave static facts visible to the compiler and represent changing state in the guest. `guest/store/extent.mlir` picks a compression policy at run time. Inside a selected branch, `data.extent_encode` names a specific codec and level. The lowering can therefore emit a direct call with a constant level or inline a bounded raw copy. The compressed length and whether it fits still depend on the bytes. See [the operation contracts](DIALECTS.md).

### 43.3 Ownership at the boundary

| Operation | Where the fast path ends |
| --- | --- |
| Read a resident object | A view can refer to existing bytes. Its owner must still keep that version live through the last read. |
| Submit an asynchronous block read | Publishing descriptors hands buffers to a device. Notification suppression can avoid a kick, not the need to observe completion or finish a reset before reuse. |
| Publish a store change | A reader seeing the new version and a subsequent boot recovering it are distinct guarantees. Follow the commit protocol in §13 for durability. |
| Render on the GPU | Submission does not make an image available to every consumer. Buffer reuse depends on the relevant completion and presentation events (§16). |

### 43.4 Measuring the right boundary

Use `cpu` to separate guest scheduling from time a vCPU spent waiting on the host. Use `stats --history` to correlate the load with interrupts, network traffic and memory. Check the output as well as the duration: a drawing benchmark measures a kernel, while a captured frame checks what was presented. For mixed loads, `overlap` exercises network and storage together. The [verification guide](VERIFY.md) explains host counters and the [measurement notes](MEASUREMENTS.md) give the exact scope of the published numbers.

## 44 Sources and further reading

The labels in the text link to the papers, specifications and implementation references below. They identify the source of an algorithm or a point of comparison, not a dependency or a performance result for ring0. The QEMU source links refer to a specific version; device availability also depends on the local build and backend. See [device coverage](VIRTIO_COVERAGE.md) for the guest side.

### 44.1 Scheduling, reclamation and compiled dataflow

- **F01** · [Efficient Extraction for Effectful E-graphs][F01]
- **F02** · [Tensor Seeks Layout: Formalizing Layout Selection for ML Compilers][F02]
- **F03** · [Waste-Efficient Work Stealing][F03]
- **F04** · [Waste-Efficient Work Stealing software artifact][F04]
- **F07** · [Hapax Locks: Scalable Value-Based Mutual Exclusion][F07]
- **F08** · [ZipFlow: a Compiler-based Framework to Unleash Compressed Data Movement for Modern GPUs][F08]
- **F09** · [Tile-Based Decompression in Compiled GPU Engines][F09]
- **F10** · [Supporting optimization and cross-compilation of dataflow actor networks via an intermediate representation in MLIR][F10]
- **F12** · [What Are You (M)Waiting For: The Hidden Cost of Idle in the Hyperscale Cloud][F12]
- **F13** · [DeLFS: A Decentralized Log-Structured File System for Manycores][F13]
- **F14** · [MLIR pass reference: sparse code generation and iteration lowering][F14]
- **F15** · [MLIR SparseTensor dialect][F15]
- **F16** · [The FastLanes File Format][F16]
- **F17** · [ALP: Adaptive Lossless Floating-Point Compression][F17]
- **F18** · [Static Scheduling of Synchronous Data Flow Programs for Digital Signal Processing][F18]

### 44.2 Concurrency, storage and compiler design

- **E01** · [Understanding Host Network Stack Latency][E01]
- **E02** · [Surviving the Impossible Trinity: Revisiting CPU Scheduling Problem on Modern COTS Mobile Devices][E02]
- **E03** · [Tapir: Embedding Fork-Join Parallelism into LLVM's Intermediate Representation][E03]
- **E04** · [ffwd: delegation is (much) faster than you think][E04]
- **E05** · [HARE: Cache-Centric Multi-Resource Allocation for Storage Services][E05]
- **E06** · [uCache: A Customizable Unikernel-based IO Cache][E06]
- **E07** · [Mesh: Compacting Memory Management for C/C++ Applications][E07]
- **E08** · [Concurrent Path-Copying Update to Tree Structures][E08]
- **E09** · [FB+-tree: A Memory-Optimized B+-tree with Latch-Free Update][E09]
- **E10** · [Don't Maintain Twice, It's Alright: Merged Metadata Management in Deduplication File System with GogetaFS][E10]
- **E11** · [DBSP: Automatic Incremental View Maintenance for Rich Query Languages][E11]
- **E13** · [Static Memory Planner for MLIR: A GSoC 2026 Journey][E13]
- **E14** · [Tamagoyaki: Persistent E-Graphs][E14]
- **E15** · [Auto-tuning MLIR schedules for Intel GPUs][E15]
- **E16** · [Mojo Compile-time Interpreter in MLIR][E16]
- **E17** · [MLIR GEMM Code Generation][E17]
- **E18** · [ASTER: Assembly Tooling and Representations][E18]
- **E26** · [OpenCilk compiler and runtime source][E26]

### 44.3 Virtual devices, networking and media

- **D02** · [QEMU 11.1.3 virtio build definitions][D02]
- **D03** · [QEMU 11.1.3 display build definitions][D03]
- **D04** · [QEMU 11.1.3 virtio IDs][D04]
- **D05** · [QEMU 11.1.3 x86 boot code][D05]
- **D06** · [QEMU 11.1.3 virtio GPU documentation][D06]
- **D07** · [QEMU 11.1.3 KVM paravirtual features][D07]
- **D08** · [Shenango: Achieving High CPU Efficiency for Latency-sensitive Datacenter Workloads][D08]
- **D09** · [Caladan: Mitigating Interference at Microsecond Timescales][D09]
- **D10** · [Shinjuku: Preemptive Scheduling for Microsecond-scale Tail Latency][D10]
- **D11** · [Making Kernel Bypass Practical for the Cloud with Junction][D11]
- **D12** · [The Demikernel Datapath OS Architecture][D12]
- **D13** · [SBB: Eliminating Centralized Bottlenecks in Userspace Network Runtime][D13]
- **D14** · [Rakaia: Scalable In-Kernel Scheduling for TCP-Based RPCs][D14]
- **D15** · [The Benefits and Limitations of User Interrupts for Preemptive Userspace Scheduling][D15]
- **D16** · [SIRD: A Sender-Informed, Receiver-Driven Datacenter Transport Protocol][D16]
- **D17** · [Datacenter RPCs can be General and Fast][D17]
- **D18** · [Homa: An RPC Transport Protocol for Datacenters][D18]
- **D19** · [ScaleLFS: A Log-Structured File System with Scalable Garbage Collection][D19]
- **D20** · [Rearchitecting Buffered I/O in the Era of High-Bandwidth SSDs][D20]
- **D21** · [MedFS: Metadata-Enabled Delta Compression][D21]
- **D22** · [Towards Condensed and Efficient Read-Only File System via Sort-Enhanced Compression][D22]
- **D23** · [WiscKey: Separating Keys from Values in SSD-conscious Storage][D23]
- **D24** · [BetrFS research project][D24]
- **D25** · [Btrfs design][D25]
- **D26** · [D2FS: Device-Driven Filesystem Garbage Collection][D26]
- **D27** · [Scaling virtio-blk disk I/O with IOThread Virtqueue Mapping][D27]
- **D28** · [KVM-specific MSRs][D28]
- **D29** · [KVM halt polling][D29]
- **D30** · [Virtio-GPU Venus][D30]
- **D31** · [Vello renderer architecture][D31]
- **D33** · [Unicode text segmentation][D33]
- **D34** · [SpeexDSP resampler reference][D34]
- **D35** · [ML-KEM, FIPS 203][D35]
- **D36** · [ChaCha20 and Poly1305, RFC 8439][D36]
- **D37** · [AES-GCM-SIV, RFC 8452][D37]
- **D38** · [BLAKE3 specification][D38]
- **D39** · [Intel multi-buffer cryptographic acceleration][D39]
- **D40** · [Zstandard design and compression choices][D40]
- **D41** · [LZ4 block format][D41]
- **D42** · [MLIR Async dialect][D42]
- **D45** · [QEMU 11.1.3 sound build definitions][D45]
- **D46** · [QEMU 11.1.3 networking build definitions][D46]
- **D47** · [QEMU 11.1.3 block build definitions][D47]
- **D48** · [QEMU 11.1.3 SCSI build definitions][D48]
- **D49** · [QEMU 11.1.3 console build definitions][D49]
- **D50** · [QEMU 11.1.3 input build definitions][D50]
- **D51** · [QEMU 11.1.3 9P build definitions][D51]
- **D55** · [TLS 1.3, RFC 8446][D55]
- **D56** · [Elliptic curves for security, RFC 7748][D56]
- **D57** · [Edwards-curve digital signatures, RFC 8032][D57]
- **D58** · [ML-DSA, FIPS 204][D58]
- **D59** · [Galois/Counter Mode, SP 800-38D][D59]

### 44.4 Platform, loader and toolchain

- **S06** · [Virtio 1.4 Committee Specification 01][S06]
- **S12** · [Xen PVH direct boot ABI][S12]
- **S16** · [Xen public ELF note definitions][S16]
- **S18** · [Xen HVM start-information ABI][S18]
- **S33** · [Linux virtio driver documentation][S33]
- **S34** · [Linux virtqueue reference implementation][S34]
- **S35** · [LLVM Language Reference][S35]
- **S60** · [MLIR Language Reference][S60]
- **S62** · [MLIR data layout modeling][S62]
- **S65** · [MLIR bufferization][S65]
- **S66** · [MLIR operation definition specification][S66]
- **S67** · [MLIR interfaces][S67]
- **S68** · [MLIR side effects and speculation rationale][S68]
- **S72** · [LLVM undefined behavior manual][S72]
- **S73** · [LLVM target-independent code generator][S73]
- **S74** · [Extending LLVM][S74]
- **S76** · [Compiler-rt instrumentation profile interface][S76]
- **S77** · [LLVM BOLT documentation][S77]
- **S88** · [LLD ELF linker scripts][S88]

### 44.5 Runtime algorithms and systems

- **A01** · [TLSF allocator implementation paper][A01]
- **A02** · [The Slab Allocator][A02]
- **A03** · [Magazines and Vmem][A03]
- **A04** · [Mimalloc: Free List Sharding in Action][A04]
- **A05** · [snmalloc project][A05]
- **A06** · [Swiss Tables design notes][A06]
- **A07** · [F14 hash-table design][A07]
- **A10** · [Array layouts for comparison-based searching][A10]
- **A11** · [Linux XArray][A11]
- **A13** · [Roaring bitmap research publications][A13]
- **A15** · [Algorithms for Scalable Synchronization][A15]
- **A17** · [What is RCU?][A17]
- **A18** · [DPDK QSBR library][A18]
- **A19** · [Hazard pointers: Safe memory reclamation for lock-free objects][A19]
- **A20** · [Vyukov bounded MPMC queue original announcement][A20]
- **A22** · [Efficient Fair Queueing using Deficit Round Robin][A22]
- **A23** · [Linux deadline task scheduling][A23]
- **A24** · [Linux EEVDF scheduler][A24]
- **A25** · [Hashed and hierarchical timing wheels][A25]
- **A26** · [Correct and efficient work-stealing for weak memory models][A26]
- **A27** · [RFC 9438: CUBIC][A27]
- **A28** · [RFC 8985: RACK-TLP][A28]
- **A32** · [DPDK LPM library][A32]
- **A38** · [FIFO Queues Are All You Need for Cache Eviction][A38]
- **A39** · [SIEVE is Simpler than LRU][A39]
- **A40** · [TinyLFU: A Highly Efficient Cache Admission Policy][A40]
- **A47** · [LLVM alias analysis infrastructure][A47]
- **A48** · [LLVM MemorySSA][A48]
- **A56** · [LLVM Programmer's Manual][A56]

### 44.6 Compiler, indexing and data processing

- **B03** · [MLIR Transform dialect][B03]
- **B04** · [The MLIR Transform Dialect][B04]
- **B05** · [MLIR PDL dialect][B05]
- **B06** · [MLIR pattern rewriting][B06]
- **B13** · [LLVM coroutines][B13]
- **B15** · [LLVM new pass manager][B15]
- **B16** · [ThinLTO][B16]
- **B18** · [LLVM VPlan][B18]
- **B19** · [LLVM auto-vectorization][B19]
- **B34** · [MLIR math dialect][B34]
- **B35** · [MLIR math transform operations][B35]
- **B36** · [LLVM libc math design][B36]
- **B37** · [LLVM libc logarithm algorithms][B37]
- **B38** · [LLVM RuntimeLibcallsInfo][B38]
- **B47** · [SCQ: Scalable Portable Memory-Efficient Lock-Free FIFO][B47]
- **B52** · [RecSplit: Minimal Perfect Hashing via Recursive Splitting][B52]
- **B53** · [PtrHash: Minimal Perfect Hashing at RAM Throughput][B53]
- **B56** · [Pattern-defeating quicksort][B56]
- **B57** · [Engineering In-place Shared-memory Sorting Algorithms][B57]
- **B58** · [Maglev network load balancer][B58]
- **B59** · [Jump consistent hashing][B59]
- **B60** · [DDSketch][B60]
- **B61** · [Optimal Quantile Approximation in Streams][B61]
- **B62** · [Count-Min Sketch][B62]
- **B64** · [Ryu float-to-decimal conversion][B64]
- **B65** · [Number Parsing at a Gigabyte per Second][B65]
- **B66** · [Parsing Gigabytes of JSON per Second][B66]
- **B67** · [Unicode at Gigabytes per Second][B67]

### 44.7 Additional algorithms and implementations

- **C18** · [Poptrie: A Compressed Trie with Population Count][C18]
- **C19** · [Beyond malloc efficiency to fleet efficiency][C19]
- **C20** · [Temeraire allocator design][C20]
- **C23** · [Faster Algorithms for the Shortest Path Problem][C23]
- **C25** · [LLVM SparseSet source][C25]
- **C26** · [Hyperscan: A Fast Multi-pattern Regex Matcher for Modern CPUs][C26]
- **C27** · [Two-Way String-Matching][C27]
- **C28** · [RE2 design and implementation README][C28]
- **C32** · [LLVM generic dominator construction source][C32]

[A01]: https://www.cs.york.ac.uk/rts/publications/Masmano2008.html
[A02]: https://www.usenix.org/conference/usenix-summer-1994-technical-conference/slab-allocator-object-caching-kernel
[A03]: https://www.usenix.org/conference/2001-usenix-annual-technical-conference/magazines-and-vmem-extending-slab-allocator-many
[A04]: https://www.microsoft.com/en-us/research/publication/mimalloc-free-list-sharding-in-action/
[A05]: https://github.com/microsoft/snmalloc
[A06]: https://abseil.io/about/design/swisstables
[A07]: https://engineering.fb.com/2019/04/25/developer-tools/f14/
[A10]: https://cglab.ca/~morin/misc/arraylayout-v2/
[A11]: https://docs.kernel.org/core-api/xarray.html
[A13]: https://roaringbitmap.org/publications/
[A15]: https://www.cs.rochester.edu/research/synchronization/pseudocode/ss.html
[A17]: https://docs.kernel.org/RCU/whatisRCU.html
[A18]: https://doc.dpdk.org/guides/prog_guide/rcu_lib.html
[A19]: https://research.ibm.com/publications/hazard-pointers-safe-memory-reclamation-for-lock-free-objects
[A20]: https://groups.google.com/g/lock-free/c/-bqYlfbQmH0
[A22]: https://repository.library.washu.edu/cse_research/339/
[A23]: https://docs.kernel.org/scheduler/sched-deadline.html
[A24]: https://www.kernel.org/doc/html/latest/scheduler/sched-eevdf.html
[A25]: https://www.cs.columbia.edu/~nahum/w6998/papers/sosp87-timing-wheels.pdf
[A26]: https://research.manchester.ac.uk/en/publications/correct-and-efficient-work-stealing-for-weak-memory-models/
[A27]: https://www.rfc-editor.org/rfc/rfc9438.html
[A28]: https://www.rfc-editor.org/info/rfc8985/
[A32]: https://doc.dpdk.org/guides/prog_guide/lpm_lib.html
[A38]: https://www.pdl.cmu.edu/PDL-FTP/Storage/FIFOqueues-SOSP23.pdf
[A39]: https://www.usenix.org/conference/nsdi24/presentation/zhang-yazhuo
[A40]: https://arxiv.org/abs/1512.00727
[A47]: https://llvm.org/docs/AliasAnalysis.html
[A48]: https://llvm.org/docs/MemorySSA.html
[A56]: https://llvm.org/docs/ProgrammersManual.html
[B03]: https://mlir.llvm.org/docs/Dialects/Transform/
[B04]: https://arxiv.org/abs/2409.03864
[B05]: https://mlir.llvm.org/docs/Dialects/PDLOps/
[B06]: https://mlir.llvm.org/docs/PatternRewriter/
[B13]: https://llvm.org/docs/Coroutines.html
[B15]: https://llvm.org/docs/NewPassManager.html
[B16]: https://clang.llvm.org/docs/ThinLTO.html
[B18]: https://llvm.org/docs/VectorizationPlan.html
[B19]: https://llvm.org/docs/Vectorizers.html
[B34]: https://mlir.llvm.org/docs/Dialects/MathOps/
[B35]: https://mlir.llvm.org/docs/Dialects/MathTransformOps/
[B36]: https://libc.llvm.org/math/
[B37]: https://libc.llvm.org/math/log.html
[B38]: https://llvm.org/docs/doxygen/structllvm_1_1RTLIB_1_1RuntimeLibcallsInfo.html
[B47]: https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.DISC.2019.28
[B52]: https://arxiv.org/abs/1910.06416
[B53]: https://drops.dagstuhl.de/storage/00lipics/lipics-vol338-sea2025/html/LIPIcs.SEA.2025.21/LIPIcs.SEA.2025.21.html
[B56]: https://github.com/orlp/pdqsort
[B57]: https://arxiv.org/abs/2009.13569
[B58]: https://research.google/pubs/maglev-a-fast-and-reliable-software-network-load-balancer/
[B59]: https://arxiv.org/abs/1406.2294
[B60]: https://arxiv.org/abs/1908.10693
[B61]: https://arxiv.org/abs/1603.05346
[B62]: https://dimacs.rutgers.edu/~graham/pubs/papers/cmsoft.pdf
[B64]: https://github.com/ulfjack/ryu
[B65]: https://arxiv.org/abs/2101.11408
[B66]: https://arxiv.org/abs/1902.08318
[B67]: https://arxiv.org/abs/2111.08692
[C18]: https://conferences.sigcomm.org/sigcomm/2015/pdf/papers/p57.pdf
[C19]: https://www.usenix.org/conference/osdi21/presentation/hunter
[C20]: https://google.github.io/tcmalloc/temeraire.html
[C23]: https://doi.org/10.1145/77600.77615
[C25]: https://llvm.org/doxygen/SparseSet_8h_source.html
[C26]: https://www.usenix.org/conference/nsdi19/presentation/wang-xiang
[C27]: https://www.cin.ufpe.br/~paguso/courses/if767/bib/Crochemore_1991.pdf
[C28]: https://code.googlesource.com/re2/
[C32]: https://llvm.org/doxygen/GenericDomTreeConstruction_8h_source.html
[D02]: https://github.com/qemu/qemu/blob/v11.1.3/hw/virtio/meson.build
[D03]: https://github.com/qemu/qemu/blob/v11.1.3/hw/display/meson.build
[D04]: https://github.com/qemu/qemu/blob/v11.1.3/include/standard-headers/linux/virtio_ids.h
[D05]: https://github.com/qemu/qemu/blob/v11.1.3/hw/i386/x86-common.c
[D06]: https://github.com/qemu/qemu/blob/v11.1.3/docs/system/devices/virtio/virtio-gpu.rst
[D07]: https://github.com/qemu/qemu/blob/v11.1.3/docs/system/i386/kvm-pv.rst
[D08]: https://www.usenix.org/system/files/nsdi19-ousterhout.pdf
[D09]: https://www.usenix.org/conference/osdi20/presentation/fried
[D10]: https://www.usenix.org/conference/nsdi19/presentation/kaffes
[D11]: https://www.usenix.org/system/files/nsdi24-fried.pdf
[D12]: https://doi.org/10.1145/3477132.3483569
[D13]: https://www.usenix.org/system/files/osdi26-hu-kang.pdf
[D14]: https://www.usenix.org/system/files/osdi26-yang-rui.pdf
[D15]: https://www.usenix.org/conference/nsdi25/presentation/guo
[D16]: https://www.usenix.org/conference/nsdi25/presentation/prasopoulos
[D17]: https://www.usenix.org/conference/nsdi19/presentation/kalia
[D18]: https://datatracker.ietf.org/doc/html/draft-ousterhout-tsvwg-homa-00
[D19]: https://www.usenix.org/system/files/fast25-ha.pdf
[D20]: https://www.usenix.org/system/files/fast26-zhan.pdf
[D21]: https://www.usenix.org/conference/fast25/presentation/wu
[D22]: https://www.usenix.org/conference/fast26/presentation/huang
[D23]: https://www.usenix.org/conference/fast16/technical-sessions/presentation/lu
[D24]: https://www.betrfs.org/
[D25]: https://btrfs.readthedocs.io/en/stable/dev/dev-btrfs-design.html
[D26]: https://www.usenix.org/conference/fast25/presentation/kim-juwon
[D27]: https://developers.redhat.com/articles/2024/09/05/scaling-virtio-blk-disk-io-iothread-virtqueue-mapping
[D28]: https://docs.kernel.org/virt/kvm/x86/msr.html
[D29]: https://www.kernel.org/doc/html/latest/virt/kvm/halt-polling.html
[D30]: https://docs.mesa3d.org/drivers/venus.html
[D31]: https://github.com/linebender/vello
[D33]: https://www.unicode.org/reports/tr29/
[D34]: https://github.com/xiph/speexdsp/blob/master/libspeexdsp/resample.c
[D35]: https://csrc.nist.gov/pubs/fips/203/final
[D36]: https://www.rfc-editor.org/rfc/rfc8439.html
[D37]: https://www.rfc-editor.org/info/rfc8452/
[D38]: https://github.com/BLAKE3-team/BLAKE3-specs
[D39]: https://www.intel.com/content/www/us/en/developer/articles/technical/intel-ipp-crypto-multi-buffer-acceleration.html
[D40]: https://facebook.github.io/zstd/
[D41]: https://github.com/lz4/lz4/blob/dev/doc/lz4_Block_format.md
[D42]: https://mlir.llvm.org/docs/Dialects/AsyncDialect/
[D45]: https://github.com/qemu/qemu/blob/v11.1.3/hw/audio/meson.build
[D46]: https://github.com/qemu/qemu/blob/v11.1.3/hw/net/meson.build
[D47]: https://github.com/qemu/qemu/blob/v11.1.3/hw/block/meson.build
[D48]: https://github.com/qemu/qemu/blob/v11.1.3/hw/scsi/meson.build
[D49]: https://github.com/qemu/qemu/blob/v11.1.3/hw/char/meson.build
[D50]: https://github.com/qemu/qemu/blob/v11.1.3/hw/input/meson.build
[D51]: https://github.com/qemu/qemu/blob/v11.1.3/hw/9pfs/meson.build
[D55]: https://www.rfc-editor.org/rfc/rfc8446.html
[D56]: https://www.rfc-editor.org/rfc/rfc7748.html
[D57]: https://www.rfc-editor.org/rfc/rfc8032.html
[D58]: https://csrc.nist.gov/pubs/fips/204/final
[D59]: https://csrc.nist.gov/pubs/sp/800/38/d/final
[E01]: https://www.cs.cornell.edu/~ragarwal/pubs/understanding-latency.pdf
[E02]: https://www.usenix.org/conference/osdi26/presentation/xiao
[E03]: https://www.cse.wustl.edu/~roger/566S.s21/3018743.3018758.pdf
[E04]: https://github.com/bitslab/ffwd
[E05]: https://www.usenix.org/system/files/fast26-ye.pdf
[E06]: https://www.usenix.org/system/files/fast26-meignan-masson.pdf
[E07]: https://people.cs.umass.edu/~mcgregor/papers/19-pldi.pdf
[E08]: https://www1.se.cuhk.edu.hk/~swang/V4mod153_ConTree.pdf
[E09]: https://vldb.org/pvldb/vol18/p1579-li.pdf
[E10]: https://www.usenix.org/conference/fast25/presentation/pan
[E11]: https://www.vldb.org/pvldb/vol16/p1601-budiu.pdf
[E13]: https://blog.llvm.org/posts/2026-08-24-gsoc-2026-static-memory-planner/
[E14]: https://llvm.org/devmtg/2026-04/slides/mlir/mlir_merckx.pdf
[E15]: https://llvm.org/devmtg/2026-04/slides/mlir/mlir_karna.pdf
[E16]: https://llvm.org/devmtg/2026-04/slides/quick_talk/quick_talk_chen.pdf
[E17]: https://llvm.org/devmtg/2026-04/slides/quick_talk/quick_talk_golin_morel_siemieniuk.pdf
[E18]: https://github.com/iree-org/aster
[E26]: https://github.com/OpenCilk/opencilk-project
[F01]: https://ztatlock.net/pubs/2026-oopsla-eggcc/2026-oopsla-eggcc.pdf
[F02]: https://arxiv.org/abs/2608.21555
[F03]: https://ppopp26.sigplan.org/details/PPoPP-2026-papers/42/Waste-Efficient-Work-Stealing
[F04]: https://zenodo.org/records/17706312
[F07]: https://arxiv.org/abs/2511.14608
[F08]: https://www.microsoft.com/en-us/research/publication/zipflow-a-compiler-based-framework-to-unleash-compressed-data-movement-for-modern-gpus/
[F09]: https://www.boffa.top/files/VLDB.pdf
[F10]: https://portal.research.lu.se/en/publications/supporting-optimization-and-cross-compilation-of-dataflow-actor-n/
[F12]: https://www.usenix.org/system/files/osdi26-wang-yun.pdf
[F13]: https://www.usenix.org/system/files/osdi26-ahn.pdf
[F14]: https://mlir.llvm.org/docs/Passes/
[F15]: https://mlir.llvm.org/docs/Dialects/SparseTensorOps/
[F16]: https://ir.cwi.nl/pub/35881/35881.pdf
[F17]: https://ir.cwi.nl/pub/33334/33334.pdf
[F18]: https://ptolemy.berkeley.edu/publications/papers/87/staticscheduling/staticscheduling.pdf
[S06]: https://docs.oasis-open.org/virtio/virtio/v1.4/virtio-v1.4.html
[S12]: https://xenbits.xen.org/docs/4.16-testing/misc/pvh.html
[S16]: https://xenbits.xenproject.org/docs/unstable/hypercall/x86_64/include%2Cpublic%2Celfnote.h.html
[S18]: https://xenbits.xen.org/docs/unstable/hypercall/x86_64/include,public,arch-x86,hvm,start_info.h.html
[S33]: https://docs.kernel.org/driver-api/virtio/virtio.html
[S34]: https://github.com/torvalds/linux/blob/master/drivers/virtio/virtio_ring.c
[S35]: https://llvm.org/docs/LangRef.html
[S60]: https://mlir.llvm.org/docs/LangRef/
[S62]: https://mlir.llvm.org/docs/DataLayout/
[S65]: https://mlir.llvm.org/docs/Bufferization/
[S66]: https://mlir.llvm.org/docs/DefiningDialects/Operations/
[S67]: https://mlir.llvm.org/docs/Interfaces/
[S68]: https://mlir.llvm.org/docs/Rationale/SideEffectsAndSpeculation/
[S72]: https://llvm.org/docs/UndefinedBehavior.html
[S73]: https://llvm.org/docs/CodeGenerator.html
[S74]: https://llvm.org/docs/ExtendingLLVM.html
[S76]: https://github.com/llvm/llvm-project/blob/8f9d30c5879aa3a330cca7b414688926f721fc95/compiler-rt/lib/profile/InstrProfiling.h
[S77]: https://github.com/llvm/llvm-project/blob/8f9d30c5879aa3a330cca7b414688926f721fc95/bolt/README.md
[S88]: https://lld.llvm.org/ELF/linker_script.html
