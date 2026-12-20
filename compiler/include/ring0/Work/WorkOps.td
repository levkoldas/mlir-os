#ifndef RING0_WORK_OPS
#define RING0_WORK_OPS

include "mlir/IR/OpBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Dialect/LLVMIR/LLVMOpBase.td"
include "ring0/Interfaces.td"

def Work_Dialect : Dialect {
  let name = "work";
  let summary = "Tasks, continuations, wait/wake and per-CPU state";
  let description = [{
    Scheduling vocabulary lowered by `ring0-lower-work` to direct calls into
    guest/sched.

    Stackful tasks: `work.spawn` starts `fn(arg) -> i64` on its own 64 KiB
    stack; `work.wait` blocks the calling task.

    Continuations: a function carrying the `work.continuation` unit attribute
    has type `(!llvm.ptr) -> ()` and is started only by `work.start`.  It is
    lowered to an LLVM switched-resume coroutine whose ramp
    `(!llvm.ptr) -> !llvm.ptr` allocates the frame and suspends before the
    body runs.  Every `work.wait` and `work.yield` in it is a suspension
    point, so LLVM's CoroSplit performs suspension liveness and the frame
    holds only values live across a suspension (spec 23.5).  Continuations
    run on per-CPU executor tasks (guest/sched/continuation.mlir).
    `work.run` instead starts the body on the calling task and allocates
    the frame only at the first suspension point that actually suspends
    (ring0-split-continuations).

    Guest ABI used by the lowering:
      sched_spawn(ptr fn, ptr arg, i32 class) -> ptr task
      sched_spawn_on(ptr fn, ptr arg, i32 class, i64 cpu) -> ptr task
      sched_spawn_near(ptr fn, ptr arg, i32 class, i64 cpu) -> ptr task
      sched_join(ptr task) -> i64
      sched_yield()
      wait_block(ptr obj) -> i64
      wait_wake(ptr obj, i64 value)
      sched_spawn_continuation(ptr ramp, ptr arg, i32 class) -> i1
      work_frame_enter(ptr ramp, ptr spill, i64 point, i32 class) -> i1
      work_frame_alloc(i64 size) -> ptr     ; null when out of memory
      work_frame_free(ptr frame)
      wait_register(ptr obj, ptr frame) -> i1 ; true = already signalled
      wait_value(ptr obj) -> i64
      work_frame_ready(ptr frame)           ; queue on its executor
      work_group_new() -> ptr               ; null when out of memory
      work_group_spawn(ptr group, ptr fn, ptr arg, i32 class)
      work_group_wait(ptr group)            ; also releases the group
      work_group_seal(ptr group) -> i1      ; continuation form: true when
      work_group_waitobj(ptr group) -> ptr  ;   every child is done, else
      work_group_free(ptr group)            ;   wait on the wait object
      work_parallel_for(ptr body, ptr env, i64 lb, i64 ub, i64 grain,
                        i64 cost, i64 class) ; body(env, lo, hi)

    Fork/join groups (spec 4.5, 32.5): `work.group_new` creates a group
    (a child counter plus the parent's continuation), `work.group_spawn`
    starts a child task in it and `work.group_wait` waits for all of them.
    Children are counted in a batch: the parent counts its spawns privately
    and adds the count once at the wait, so a group whose children all ran
    inline touches no shared counter (guest/sched/group.mlir).

    Parallel loops (spec 32.4, 32.6): `work.parallel_for` keeps the loop as
    one op until ring0-lower-work outlines its body into a function
    `body(env, lo, hi)` over a chunk of iterations; the values it uses from
    the enclosing function travel in an environment record in the parent's
    frame (stable until the loop returns; constants are cloned instead).
    The lowering passes a static cost estimate per iteration, and the
    runtime chooses the grain and splits lazily (guest/sched/pfor.mlir).
  }];
  let cppNamespace = "::ring0::work";
}

class Work_Op<string mnemonic, list<Trait> traits = []>
    : Op<Work_Dialect, mnemonic, traits>;

// Deadline tasks need a budget and period and are started with
// sched_spawn_deadline; they are not part of this vocabulary.
def Work_Class : I32EnumAttr<"TaskClass", "scheduling class", [
    I32EnumAttrCase<"interactive", 0>, I32EnumAttrCase<"io", 1>,
    I32EnumAttrCase<"batch", 2>]> {
  let cppNamespace = "::ring0::work";
}

def Work_SpawnOp : Work_Op<"spawn", [MemoryEffects<[MemRead, MemWrite]>,
    AttrSizedOperandSegments,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "start `fn(arg) -> i64` as a stackful task; returns its handle";
  let description = [{
    The handle must be passed to `work.join` exactly once, which returns
    `fn`'s result and releases the task.  With `on %cpu` the task is pinned
    to that CPU: it is queued there directly and never stolen or migrated.
    With `near %cpu` the CPU is only preferred: the task starts there and
    every wake-up queues it there, but an idle CPU may take it while it
    waits (a soft affinity that lends idle capacity).  At most one of the
    two is given.
  }];
  let arguments = (ins FlatSymbolRefAttr:$fn, LLVM_DefaultPointer:$arg,
                   Work_Class:$task_class, Optional<I64>:$cpu,
                   Optional<I64>:$home);
  let results = (outs LLVM_DefaultPointer:$task);
  let assemblyFormat =
      "$fn `(` $arg `)` $task_class (`on` $cpu^)? (`near` $home^)? attr-dict";
  let hasVerifier = 1;
}
def Work_StartOp : Work_Op<"start", [MemoryEffects<[MemRead, MemWrite]>,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "start the continuation `fn(arg)` detached; false when out of memory";
  let description = [{
    `fn` must be a `work.continuation` function.  Its frame is queued on the
    executor of `task_class` on the current CPU and released when the body
    returns; completion is signalled through wait objects.
  }];
  let arguments = (ins FlatSymbolRefAttr:$fn, LLVM_DefaultPointer:$arg,
                   Work_Class:$task_class);
  let results = (outs I1:$started);
  let assemblyFormat = "$fn `(` $arg `)` $task_class attr-dict";
}
def Work_RunOp : Work_Op<"run", [MemoryEffects<[MemRead, MemWrite]>,
    Ring0_SchedulingOpInterface,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "run the continuation `fn(arg)` on the caller until it first suspends";
  let description = [{
    `fn` must be a `work.continuation` function.  Its body starts at once,
    on the calling task's stack: a frame is allocated only when the body
    reaches a suspension point that actually suspends (a wait object not
    yet signalled, a yield, a group with children left, a periodic loop);
    then its live values move into the frame, the body continues there
    until it suspends, the caller returns, and later resumptions run on the
    executor of `task_class` as for `work.start`.  A body that never
    suspends allocates nothing.  Without memory for the frame the caller
    performs that wait itself (it blocks), so the op cannot fail; it is
    valid only in a stackful task.  ring0-split-continuations lowers it.
  }];
  let arguments = (ins FlatSymbolRefAttr:$fn, LLVM_DefaultPointer:$arg,
                   Work_Class:$task_class);
  let assemblyFormat = "$fn `(` $arg `)` $task_class attr-dict";
  let extraClassDeclaration = [{
    unsigned getSchedulingKind() { return 2; }
  }];
}
def Work_HandoffOp : Work_Op<"handoff", [MemoryEffects<[MemRead, MemWrite]>,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "move a running continuation into a new frame at a suspension point";
  let description = [{
    Created by ring0-split-continuations in the inline clone of a
    continuation run by `work.run`.  `fn` is the continuation's resume
    form (attribute `work.resume_points`, type (!llvm.ptr, i64) -> ()):
    its frame is allocated, the live values are copied from the `spill`
    record, execution enters at suspension point `point` (1-based) and runs
    on the caller until it suspends; the frame then belongs to the executor
    of `task_class`.  False, with nothing run, when out of memory.
  }];
  let arguments = (ins FlatSymbolRefAttr:$fn, LLVM_DefaultPointer:$spill,
                   I64:$point, Work_Class:$task_class);
  let results = (outs I1:$entered);
  let assemblyFormat =
      "$fn `(` $spill `,` $point `)` $task_class attr-dict";
}
def Work_JoinOp : Work_Op<"join", [MemoryEffects<[MemRead, MemWrite]>,
    Ring0_SchedulingOpInterface]> {
  let summary = "wait for a spawned task, release it and return its result";
  let arguments = (ins LLVM_DefaultPointer:$task);
  let results = (outs I64:$result);
  let assemblyFormat = "$task attr-dict";
  let extraClassDeclaration = [{
    unsigned getSchedulingKind() { return 2; }
  }];
}
def Work_WaitOp : Work_Op<"wait", [MemoryEffects<[MemRead, MemWrite]>, Ring0_SchedulingOpInterface]> {
  let summary = "suspend until the wait object is signalled; returns its value";
  let arguments = (ins LLVM_DefaultPointer:$object);
  let results = (outs I64:$value);
  let assemblyFormat = "$object attr-dict";
  let extraClassDeclaration = [{
    unsigned getSchedulingKind() { return 1; }
  }];
}
def Work_WakeOp : Work_Op<"wake", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "signal a wait object with a value, waking all waiters";
  let arguments = (ins LLVM_DefaultPointer:$object, I64:$value);
  let assemblyFormat = "$object `,` $value attr-dict";
}
def Work_YieldOp : Work_Op<"yield", [MemoryEffects<[MemRead, MemWrite]>, Ring0_SchedulingOpInterface]> {
  let summary = "let other runnable work go first";
  let assemblyFormat = "attr-dict";
  let extraClassDeclaration = [{
    unsigned getSchedulingKind() { return 1; }
  }];
}
def Work_GroupNewOp : Work_Op<"group_new", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "create a fork/join group (child counter and parent continuation)";
  let description = [{
    Null when memory runs out: `work.group_spawn` then runs each child
    inline and `work.group_wait` returns at once (the sequential form).
  }];
  let results = (outs LLVM_DefaultPointer:$group);
  let assemblyFormat = "attr-dict";
}
def Work_GroupSpawnOp : Work_Op<"group_spawn", [MemoryEffects<[MemRead, MemWrite]>,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "start `fn(arg) -> i64` as a child task of a group";
  let description = [{
    The child is detached; its result is discarded and its completion is
    counted by the group.  Runs `fn` inline when no task can be created.
  }];
  let arguments = (ins LLVM_DefaultPointer:$group, FlatSymbolRefAttr:$fn,
                   LLVM_DefaultPointer:$arg, Work_Class:$task_class);
  let assemblyFormat = "$group `,` $fn `(` $arg `)` $task_class attr-dict";
}
def Work_GroupWaitOp : Work_Op<"group_wait", [MemoryEffects<[MemRead, MemWrite]>, Ring0_SchedulingOpInterface]> {
  let summary = "wait for every child of a group, then release it";
  let description = [{
    Blocks a task; in a continuation it is a suspension point (the frame is
    the parent continuation the last child resumes).
  }];
  let arguments = (ins LLVM_DefaultPointer:$group);
  let assemblyFormat = "$group attr-dict";
  let extraClassDeclaration = [{
    unsigned getSchedulingKind() { return 1; }
  }];
}
def Work_ParallelForOp : Work_Op<"parallel_for", [MemoryEffects<[MemRead, MemWrite]>,
    Ring0_SchedulingOpInterface,
    DeclareOpInterfaceMethods<RegionBranchOpInterface>]> {
  let summary = "run independent iterations lower .. upper-1 in parallel";
  let description = [{
    The region's entry block takes the iteration number (i64); every path
    ends in `work.parallel_yield`.  Iterations must not depend on each
    other.  `grain` fixes the iterations per stealable unit (and keeps a loop
    with constant bounds out of the static serial budget); without it the
    runtime estimates one.  `class` names the run queue of the tasks the
    runtime splits off; without it they are I/O class (batch under a batch
    caller).  Returns once every iteration finished.  Not allowed in a
    continuation (it would block the executor).

    `blocking` marks iterations that block (device requests, sleeps): the
    runtime then forks eagerly instead of splitting lazily, since a
    lazily held range stays with its blocked worker.  Up to
    PFOR_BLOCKING_WORKERS tasks (the caller among them) claim grains
    (default 1 iteration) from a shared counter, so every grain waits
    concurrently up to that width; such a loop is never serialized by
    the static budget.
  }];
  let arguments = (ins I64:$lower, I64:$upper, Optional<I64>:$grain,
                   OptionalAttr<Work_Class>:$task_class, UnitAttr:$blocking);
  let regions = (region AnyRegion:$body);
  let assemblyFormat =
      "$lower `to` $upper (`grain` $grain^)? (`class` $task_class^)? (`blocking` $blocking^)? $body attr-dict";
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    unsigned getSchedulingKind() { return 2; }
  }];
}
def Work_ParallelYieldOp : Work_Op<"parallel_yield", [Pure, Terminator,
    ReturnLike, HasParent<"ParallelForOp">]> {
  let summary = "end of one work.parallel_for iteration";
  let assemblyFormat = "attr-dict";
}
def Work_FnAddrOp : Work_Op<"fn_addr", [Pure,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "address of a function (func.func or llvm.func) as !llvm.ptr";
  let description = [{
    For callbacks stored in memory or passed to guest APIs.  Lowered to
    `llvm.mlir.addressof` (through `func.constant` for a `func.func`).
  }];
  let arguments = (ins FlatSymbolRefAttr:$fn);
  let results = (outs LLVM_DefaultPointer:$addr);
  let assemblyFormat = "$fn attr-dict";
}
// Per-CPU fields are named `@percpu::@field` from the `layout.struct @percpu`
// in guest/layout; ring0-lower-layout resolves and lowers these ops.
def Work_PercpuRefOp : Work_Op<"percpu_ref", [MemoryEffects<[MemRead]>]> {
  let summary = "address of a field of the current CPU's per-CPU block";
  let description = [{
    Lowered to a gs-relative load of the block base (gs:0 holds the block's
    own address) plus the field offset.  Declared as a memory read so it is
    never reused across a scheduling point (any op that writes memory),
    after which the task may run on another CPU.
  }];
  let arguments = (ins SymbolRefAttr:$field);
  let results = (outs LLVM_DefaultPointer:$addr);
  let assemblyFormat = "$field attr-dict";
  let hasVerifier = 1;
}
def Work_PercpuRefOfOp : Work_Op<"percpu_ref_of", [Pure]> {
  let summary = "address of a field of CPU `cpu`'s per-CPU block";
  let description = [{
    Lowered to `@percpu_blocks + cpu * size(@percpu) + offset`.
  }];
  let arguments = (ins I64:$cpu, SymbolRefAttr:$field);
  let results = (outs LLVM_DefaultPointer:$addr);
  let assemblyFormat = "$cpu `,` $field attr-dict";
  let hasVerifier = 1;
}
def Work_PercpuAddOp : Work_Op<"percpu_add", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "add to an integer field of the current CPU's block, atomically against interrupts";
  let description = [{
    One gs-relative `add` instruction without a lock prefix (Linux's
    this_cpu_add): a separate load and store could be split by an
    interrupt that preempts and migrates the task, which would then update
    the old CPU's block, while one instruction cannot be split.  Only the
    owning CPU may write its block's fields (others read them), so no bus
    lock is needed.  A compiler barrier: no memory access moves across it.
  }];
  let arguments = (ins SymbolRefAttr:$field, AnySignlessInteger:$value);
  let assemblyFormat = "$field `,` $value attr-dict `:` type($value)";
  let hasVerifier = 1;
}

def Work_ResumeOp : Work_Op<"resume", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "run a suspended continuation frame to its next suspension (executor only)";
  let arguments = (ins LLVM_DefaultPointer:$frame);
  let assemblyFormat = "$frame attr-dict";
}
def Work_IsDoneOp : Work_Op<"is_done", [MemoryEffects<[MemRead]>]> {
  let summary = "true once a continuation frame reached its final suspension";
  let arguments = (ins LLVM_DefaultPointer:$frame);
  let results = (outs I1:$done);
  let assemblyFormat = "$frame attr-dict";
}
def Work_DestroyOp : Work_Op<"destroy", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "release a suspended continuation frame (executor only)";
  let arguments = (ins LLVM_DefaultPointer:$frame);
  let assemblyFormat = "$frame attr-dict";
}


//===-- deadlines and periodic work ---------------------------------------===//

def Work_AwaitOp : Work_Op<"await", [MemoryEffects<[MemRead, MemWrite]>,
    Ring0_SchedulingOpInterface]> {
  let summary = "wait for a wait object until a deadline";
  let description = [{
    Waits until `object` is signalled or the monotonic clock reaches
    `deadline` (ns).  Returns the signalled value and false, or 0 and true
    when the deadline passed first.  A suspension point in a continuation
    (the deadline timer lives in its frame); blocks a task.  Expanded by
    ring0-expand-work into `work.wait` / `work.yield` and the deadline
    timer of guest/sched/wait.mlir (`wait_deadline_arm`,
    `wait_deadline_disarm`); when no timer can be armed (no memory for the
    CPU's timer heap) the wait polls, yielding between checks.
  }];
  let arguments = (ins LLVM_DefaultPointer:$object, I64:$deadline);
  let results = (outs I64:$value, I1:$timed_out);
  let assemblyFormat = "$object `until` $deadline attr-dict";
  let extraClassDeclaration = [{
    unsigned getSchedulingKind() { return 1; }
  }];
}

def Work_PeriodicOp : Work_Op<"periodic", [MemoryEffects<[MemRead, MemWrite]>,
    Ring0_SchedulingOpInterface,
    DeclareOpInterfaceMethods<RegionBranchOpInterface>]> {
  let summary = "run the body on an absolute grid of `period` ns until it stops";
  let description = [{
    The body runs at t0 + k * period for k = 1, 2, ... (t0: when the op
    starts), with the tick k and its lateness (ns past the grid point, at
    least 0) as block arguments; it ends in `work.periodic_next %more`, and
    the loop stops when `more` is false.  A late run skips the grid points
    it missed (the next k is the first grid point after now), so a stalled
    CPU does not cause a burst of catch-up runs.  Between runs a task
    sleeps on the exact timer heap (`sleep_ns`); a continuation suspends in
    `work.await` on a private wait object until the grid point.  Expanded
    by ring0-expand-work.
  }];
  let arguments = (ins I64:$period);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = "`every` $period $body attr-dict";
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    unsigned getSchedulingKind() { return 1; }
  }];
}
def Work_PeriodicNextOp : Work_Op<"periodic_next", [Pure, Terminator,
    HasParent<"PeriodicOp">,
    DeclareOpInterfaceMethods<RegionBranchTerminatorOpInterface,
                              ["getMutableSuccessorOperands"]>]> {
  let summary = "end of one periodic run; false stops the loop";
  let arguments = (ins I1:$more);
  let assemblyFormat = "$more attr-dict";
}

//===-- parallel reduction ------------------------------------------------===//

def Work_ReduceKind : I32EnumAttr<"ReduceKind", "associative combiner", [
    I32EnumAttrCase<"addi", 0>, I32EnumAttrCase<"muli", 1>,
    I32EnumAttrCase<"andi", 2>, I32EnumAttrCase<"ori", 3>,
    I32EnumAttrCase<"xori", 4>, I32EnumAttrCase<"minsi", 5>,
    I32EnumAttrCase<"maxsi", 6>, I32EnumAttrCase<"minui", 7>,
    I32EnumAttrCase<"maxui", 8>]> {
  let cppNamespace = "::ring0::work";
}
def Work_ParallelReduceOp : Work_Op<"parallel_reduce", [MemoryEffects<[MemRead, MemWrite]>,
    Ring0_SchedulingOpInterface,
    DeclareOpInterfaceMethods<RegionBranchOpInterface>]> {
  let summary = "combine one i64 per iteration lower .. upper-1 with an associative, commutative combiner";
  let description = [{
    As `work.parallel_for`, and every path of the body ends in
    `work.reduce_yield %v`; the result is the combination of all yielded
    values by `kind` (named as the arith ops: wrapping addi or muli, andi, ori,
    xori, signed or unsigned min or max), each chunk folding its iterations from the combiner's
    identity in iteration order and the chunks' partial results combined at
    the join (spec 32.4).  The identity when the range is empty.
  }];
  let arguments = (ins Work_ReduceKind:$kind, I64:$lower, I64:$upper,
                   Optional<I64>:$grain);
  let results = (outs I64:$result);
  let regions = (region AnyRegion:$body);
  let assemblyFormat =
      "$kind $lower `to` $upper (`grain` $grain^)? $body attr-dict";
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    unsigned getSchedulingKind() { return 2; }
  }];
}
def Work_ReduceYieldOp : Work_Op<"reduce_yield", [Pure, Terminator,
    HasParent<"ParallelReduceOp">,
    DeclareOpInterfaceMethods<RegionBranchTerminatorOpInterface,
                              ["getMutableSuccessorOperands"]>]> {
  let summary = "one iteration's value of a work.parallel_reduce";
  let arguments = (ins I64:$value);
  let assemblyFormat = "$value attr-dict";
}

//===-- compiler-inserted scheduling points -----------------------------===//

def Work_YieldCheckOp : Work_Op<"yield_check", [MemoryEffects<[MemRead, MemWrite]>,
    Ring0_SchedulingOpInterface]> {
  let summary = "yield the continuation when other work waits for its executor";
  let description = [{
    Inserted by ring0-insert-yield-checks into loops of continuations that
    have no scheduling point.  Every `every`-th execution (a power of two;
    a counter in the frame) asks `work_frame_yield_wanted(frame)` and, when
    another frame waits for this executor or on this CPU's deque, suspends
    like `work.yield`.  Only valid in a work.continuation function.
  }];
  let arguments = (ins ConfinedAttr<I64Attr, [IntPositive, IntPowerOf2]>:$every);
  let assemblyFormat = "`every` $every attr-dict";
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    unsigned getSchedulingKind() { return 1; }
  }];
}

//===-- static-rate dataflow -------------------------------------------===//

def Work_FireOp : Work_Op<"fire", [MemoryEffects<[MemRead, MemWrite]>,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "one firing of a static-rate (SDF) actor";
  let description = [{
    Calls the actor kernel `kernel(ctx, ports...) -> i64` once.  `consume`
    gives the tokens each input port reads and `produce` the tokens each
    output port writes per firing (Lee and Messerschmitt's SDF rates); the
    ports are the inputs then the outputs.  The verifier checks the port
    count against the rates and the kernel's signature.  Emitted by
    `r0-gen sdf` into the graph's step functions; lowers to the call.
  }];
  let arguments = (ins FlatSymbolRefAttr:$kernel, LLVM_DefaultPointer:$ctx,
                   Variadic<LLVM_DefaultPointer>:$ports,
                   DenseI64ArrayAttr:$consume, DenseI64ArrayAttr:$produce);
  let assemblyFormat =
      "$kernel `(` $ctx `)` (`ports` `(` $ports^ `)`)? `consume` $consume "
      "`produce` $produce attr-dict";
  let hasVerifier = 1;
}
def Work_ModeDispatchOp : Work_Op<"mode_dispatch", [MemoryEffects<[MemRead, MemWrite]>,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "run the step of the current finite operating mode";
  let description = [{
    Calls `modes[mode](args...) -> i64`, or returns `-EINVAL` (-22) when
    `mode` is not below the number of modes (spec 42.2: a graph regular
    within each of a finite set of modes).  Every mode step must have the
    same type `(args...) -> i64`.  Lowers to one `llvm.switch`.
  }];
  let arguments = (ins I64:$mode, FlatSymbolRefArrayAttr:$modes,
                   Variadic<AnyType>:$args);
  let results = (outs I64:$result);
  let assemblyFormat =
      "$mode $modes `(` $args `)` attr-dict `:` functional-type($args, $result)";
  let hasVerifier = 1;
}

#endif
