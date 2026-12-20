// Scheduler records (guest/sched/{task,eevdf,distribute,registry,idle}.mlir,
// continuation.mlir, deque.mlir).
module {
  // Stackful task.
  layout.struct @task expect_size 832 {
    layout.field @ctx : i64 count 7     // callee-saved registers and rsp
    layout.field @state : i64           // 0 runnable .. 4 handoff joiner
    layout.field @class : i64
    layout.field @weight : i64
    layout.field @vruntime : i64        // lag debt while on a deque
    layout.field @vdeadline : i64
    layout.field @link : !llvm.ptr      // run list link
    layout.field @stack : !llvm.ptr
    layout.field @fn : !llvm.ptr
    layout.field @arg : !llvm.ptr
    layout.field @result : i64
    layout.field @join : @wait
    layout.field @cpu : i64
    layout.field @exec_start : i64
    layout.field @sum_exec : i64
    layout.field @deadline : i64
    layout.field @budget : i64
    layout.field @runtime : i64
    layout.field @period : i64
    layout.field @left : !llvm.ptr      // treap children
    layout.field @right : !llvm.ptr
    layout.field @priority : i64
    layout.field @min_vruntime : i64
    layout.field @on_cpu : i64
    layout.field @throttle : @timer
    layout.field @id : i64
    layout.field @reg_next : !llvm.ptr
    layout.field @reg_prev : !llvm.ptr
    layout.field @detach : i64          // 0 joinable, 1 detached, 2 exited
    layout.field @joiner : !llvm.ptr    // handoff joiner
    layout.field @reg_cpu : i64
    layout.field @waiter : @waiter      // entry on a wait object
    layout.field @pin : i64             // pinned CPU + 1; -(preferred CPU + 1);
                                        // 0 migrates freely
    layout.field @scratch : !llvm.ptr   // scratch arena (mm/arena.mlir), on first use
    layout.field @base_weight : i64     // class weight; @weight adds donations
    layout.field @owner : !llvm.ptr     // run queue whose lock guards @weight and
                                        // the queue position: the one whose treap
                                        // holds it or that runs it; null while
                                        // blocked, on a deque or moving
    layout.field @donated : i64         // donated urgency (sync/mutex.mlir)
    layout.field @boost_left : i64      // CPU budget of the donation, ns
    layout.field @blocked_on : !llvm.ptr // mutex, or joined task | 1
    layout.field @pi_lock : i64         // guards @held
    layout.field @held : @ilist_node    // contended mutexes this task holds
    layout.field @group : !llvm.ptr     // job accounting group (sched/job.mlir)
    layout.field @enq_at : i64          // monotonic ns when queued
    layout.field @wgroup : !llvm.ptr    // fork/join group (sched/group.mlir)
    layout.field @hp : @hp_node         // retire node (sync/hazard.mlir)
    layout.field @mb_bytes : i64        // bytes streamed in the current sample
    layout.field @mb_ns : i64           // CPU time of the current sample
    layout.field @membw : i64           // memory-bandwidth EWMA, bytes per us
                                        // (sched/membw.mlir)
    layout.field @mig_to : i64          // push target CPU + 1 (0 none)
    layout.field @mig_at : i64          // monotonic ns of the last push
    layout.field @line : @serial_line   // console line being built
                                        // (io/serial.mlir putc)
    layout.field @pad : i64 count 3
  }
  // Per-CPU idle task slot.
  layout.struct @idle_slot align 64 expect_size 832 {
    layout.field @task : @task
  }
  // sched_tasks snapshot record.
  layout.struct @task_info expect_size 48 {
    layout.field @id : i64
    layout.field @class : i64
    layout.field @state : i64
    layout.field @cpu : i64
    layout.field @runtime : i64
    layout.field @fn : i64
  }
  // Per-CPU run queue.
  layout.struct @rq expect_size 320 {
    layout.field @lock : i64
    layout.field @count : i64
    layout.field @total_weight : i64
    layout.field @wsum : i64            // sum w * (v - base)
    layout.field @base : i64
    layout.field @root : !llvm.ptr      // EEVDF treap
    layout.field @edf : !llvm.ptr       // deadline list head
    layout.field @current : !llvm.ptr
    layout.field @idle : !llvm.ptr
    layout.field @search : i64          // 0 running, 1 searching, 2 idle
    layout.field @leapfrog : i64        // victim CPU + 1, 0 none
    layout.field @prev : !llvm.ptr      // task switched away from
    layout.field @switches : i64
    layout.field @rng : i64 count 2     // treap priorities: PCG32 state, increment (0: unseeded)
    layout.field @clock_task : i64      // task clock (sched/account.mlir)
    layout.field @steal_seen : i64      // last KVM steal-time reading + 1
                                        // (0: none yet)
    layout.field @qdelay : i64          // queue-delay EWMA, ns
    layout.field @tick_stopped : i64    // 1 while no scheduler tick is armed
    layout.field @idle_ticks : i64      // housekeeping ticks left when idle
    layout.field @steals : i64          // successful steals by this CPU
    layout.field @stolen : i64          // items those steals took
    layout.field @hk_pending : i64      // housekeeping posted (sched_poke_all)
    layout.field @tree_only : i64       // 1: never the compact array (a queue
                                        // measured against it, sched_test)
    layout.field @arr : !llvm.ptr count 8 // compact array of queued tasks (while
                                        // @root is null), unordered
    layout.field @steal_fails : i64     // idle searches that found no work
    layout.field @steal_empty : i64     // node-guided deque probes that found
                                        // nothing (sched/distribute.mlir)
    layout.field @idle_mark : i64       // idle time (sched/account.mlir):
                                        // A << 2 | 2 while busy (A idle ns
                                        // so far), (S - A) << 2 | 3 while
                                        // idle since task clock S; 0 before
                                        // sched_idle
    layout.field @clock_base : i64      // task clock at sched_idle
    layout.field @pad : i64 count 4
  }
  layout.const @RQ_ARRAY = 8           // tasks the compact array holds
  layout.const @RQ_ARRAY_BACK = 4      // a treap this small returns to the array
  layout.const @STEAL_BATCH = 8        // most deque items one steal takes
  layout.const @LAZY_ADMIT_NS = 4000000 // a spawned child left on its
                                       // parent's deque longer than this
                                       // (the batch slice) is admitted
  layout.const @STEAL_NEAR = 4         // nearest CPUs a first sample draws from
  layout.const @MIG_BASE_NS = 50000    // migration cost at topology level 0
                                       // (doubling per level)
  layout.const @MEMBW_HEAVY = 1000     // bytes per us (1 GB/s): a heavy streamer
  layout.const @MEMBW_MOVE_NS = 50000000 // at most one bandwidth push per task
                                       // per 50 ms
  // Per-CPU free-stack cache.
  // Per-CPU free stacks: a magazine of STACK_CACHE refilled from and
  // spilled to the node's @stack_pool STACK_BATCH at a time.
  layout.const @STACK_CACHE = 16
  layout.const @STACK_BATCH = 8
  layout.struct @stack_cache expect_size 144 {
    layout.field @count : i64
    layout.field @stacks : !llvm.ptr count 16
    layout.field @used : i64            // used since the last tick
  }
  // Per-node pool of free kernel stacks (of that node's memory) behind
  // the per-CPU caches (still mapped, so any CPU reuses one without a TLB
  // flush).
  layout.struct @stack_pool expect_size 536 {
    layout.field @lock : i64
    layout.field @count : i64
    layout.field @used : i64            // used since the last decay
    layout.field @stacks : !llvm.ptr count 64
  }
  // sched/account.mlir sched_run_mark / sched_run_intact: the calling
  // CPU's counters at the mark.
  layout.struct @run_mark expect_size 32 {
    layout.field @cpu : i64
    layout.field @switches : i64        // @rq::@switches
    layout.field @irqs : i64            // @percpu::@isr_entries
    layout.field @epoch : i64           // kvm_vcpu_epoch, -1 without KVM
  }
  // Per-CPU task registry.
  layout.struct @registry expect_size 64 {
    layout.field @lock : i64
    layout.field @head : !llvm.ptr
    layout.field @count : i64
    layout.field @next_id : i64
    layout.field @id_end : i64
    layout.field @pad : i64 count 3
  }
  // Chase-Lev deque; top, bottom and the arrays on separate lines.
  layout.const @DEQUE_MIN_LOG = 8       // first array: 256 slots, 2 KiB
  layout.struct @deque expect_size 192 {
    layout.field @top : i64
    layout.field @pad0 : i64 count 7
    layout.field @bottom : i64
    layout.field @listed : i64          // 1 while counted in its node's
                                        // @node_work (sched/distribute.mlir;
                                        // written by the owner only)
    layout.field @pad1 : i64 count 6
    layout.field @array : i64           // slots address | log2(capacity)
    layout.field @retired : !llvm.ptr
    layout.field @pad2 : i64 count 6
  }
  // Continuation frame header, just below the coroutine frame (a multiple
  // of 16 bytes, so the frame stays 16-byte aligned).
  layout.struct @frame_hdr expect_size 48 {
    layout.field @link : !llvm.ptr      // executor queue
    layout.field @ctl : i64             // executor | class << 2 | state
    layout.field @waiter : @waiter      // entry on a wait object
    layout.field @job : !llvm.ptr       // job charged for it (sched/job.mlir)
  }
  // Fork/join group (sched/group.mlir).
  layout.const @GROUP_BIAS = 1099511627776   // 2^40: unsealed count offset
  layout.struct @work_group expect_size 56 {
    layout.field @count : i64           // BIAS + children - finished
    layout.field @spawned : i64         // owner's private spawn count
    layout.field @owner : !llvm.ptr     // task that waits for the group
    layout.field @wait : @wait          // signalled by the last child
  }
  // A range of a work.parallel_for loop (sched/pfor.mlir); for a blocking
  // loop @lo is the shared claim counter of its workers.
  layout.const @PFOR_CHUNK_NS = 100000  // target time per stealable unit
  layout.const @PFOR_BLOCKING_WORKERS = 16  // tasks of a blocking loop
  layout.struct @pfor_range expect_size 56 {
    layout.field @body : !llvm.ptr      // body(env, lo, hi)
    layout.field @env : !llvm.ptr
    layout.field @lo : i64
    layout.field @hi : i64
    layout.field @grain : i64
    layout.field @group : !llvm.ptr
    layout.field @class : i64           // children's task class
  }
  // A range of a work.parallel_reduce loop (sched/pfor.mlir): as
  // @pfor_range, plus the combiner, this range's partial result and its
  // place on the reduction's list of split-off ranges.
  layout.struct @preduce_range expect_size 88 {
    layout.field @body : !llvm.ptr      // body(env, lo, hi) -> partial
    layout.field @env : !llvm.ptr
    layout.field @lo : i64
    layout.field @hi : i64
    layout.field @grain : i64
    layout.field @group : !llvm.ptr
    layout.field @class : i64
    layout.field @kind : i64            // work.parallel_reduce kind
    layout.field @result : i64          // this range's iterations combined
    layout.field @list : !llvm.ptr      // the reduction's list head
    layout.field @next : !llvm.ptr      // next split-off range on it
  }
  // Job (sched/job.mlir): CPU and progress of a task and its descendants.
  layout.struct @sched_job expect_size 64 {
    layout.field @cpu_ns : i64
    layout.field @done : i64            // useful units completed
    layout.field @planned : i64         // useful units announced
    layout.field @refs : i64
    layout.field @pad : i64 count 4
  }
  // Continuation executor per (CPU, class).
  layout.struct @executor expect_size 56 {
    layout.field @lock : i64
    layout.field @head : !llvm.ptr
    layout.field @tail : !llvm.ptr
    layout.field @wait : @wait
  }
}
