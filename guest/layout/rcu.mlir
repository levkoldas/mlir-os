// RCU records (guest/sync/rcu.mlir).
module {
  // synchronize_rcu reports a CPU that held its grace period this long.
  layout.const @RCU_STALL_NS = 1000000000
  // Per-CPU quiescent-state counter, one cache line each.
  layout.struct @rcu_qs expect_size 64 {
    layout.field @count : i64
    layout.field @dyntick : i64         // odd: extended quiescent state
    layout.field @irq_exit_eqs : i64    // 1: this interrupt left the EQS
    layout.field @cbs : !llvm.ptr       // this CPU's callbacks, newest first
    layout.field @queued_at : i64       // monotonic ns of the push onto an empty @cbs
    layout.field @queued_steal : i64    // this CPU's kvm_steal_ns then (-1 unknown)
    layout.field @pad : i64 count 2
  }
  // call_rcu callback node.
  layout.struct @rcu_cb expect_size 24 {
    layout.field @fn : !llvm.ptr
    layout.field @arg : !llvm.ptr
    layout.field @next : !llvm.ptr
  }
  // Grace-period sequencer (rcu_gp_task).
  layout.struct @rcu_gp align 64 expect_size 64 {
    layout.field @seq : i64             // Linux rcu_seq: odd while a grace period runs
    layout.field @req : i64             // highest snapshot a CPU waits for
    layout.field @wake : @wait          // a request arrived
    layout.field @task : !llvm.ptr      // the sequencer task (callback stall report)
    layout.field @idle : i64            // 1 while the sequencer waits with no list pending
  }
  // One CPU's callback processing (rcu_cpu_task), its own cache line.
  layout.struct @rcu_cpu align 64 expect_size 64 {
    layout.field @wake : @wait          // callbacks on an empty list, or the batch's grace period ended
    layout.field @need : i64            // sequence number the pending batch waits for, 0 none
    layout.field @pending : !llvm.ptr   // that batch, newest first
    layout.field @since : i64           // monotonic ns the batch was detached
    layout.field @task : !llvm.ptr      // this CPU's callback task (stall report)
  }

  // Hazard pointers (guest/sync/hazard.mlir).
  layout.const @HP_SLOTS = 2            // hazards per record
  layout.const @HP_MAX_RECORDS = 256
  layout.const @HP_SCAN_MIN = 64        // retired objects before a scan,
                                        // beyond 2 x the hazard count
  layout.struct @hp_rec expect_size 64 {
    layout.field @next : !llvm.ptr      // record list, never unlinked
    layout.field @active : i64          // 1 while a task holds it
    layout.field @slots : !llvm.ptr count 2
    layout.field @pad : i64 count 4
  }
  // Retire node, embedded in the retired object.
  layout.struct @hp_node expect_size 24 {
    layout.field @next : !llvm.ptr
    layout.field @obj : !llvm.ptr
    layout.field @fn : !llvm.ptr        // fn(obj) releases it
  }
  // Per-CPU retire list.
  layout.struct @hp_list expect_size 64 {
    layout.field @head : !llvm.ptr
    layout.field @count : i64
    layout.field @pad : i64 count 6
  }
  // Crystalline-L reclamation domains (guest/sync/crystal.mlir).
  layout.const @CR_SLOTS = 4             // reservations per record
  layout.const @CR_MAX_RECORDS = 64      // per domain
  layout.const @CR_ERA_FREQ = 64         // births per CPU between era steps
  layout.const @CR_BATCH_MIN = 32        // retired nodes before a batch goes
  layout.const @CR_INACTIVE = 1          // slot list of a slot not reserving
  layout.const @CR_BIAS = 1099511627776  // 2^40: a batch's count before its
                                         // insertions are known
  layout.struct @cr_slot expect_size 16 {
    layout.field @list : !llvm.ptr      // retired nodes it holds back
    layout.field @era : i64             // reserved era, 0 none
  }
  layout.struct @cr_rec expect_size 128 {
    layout.field @next : !llvm.ptr      // record list, never unlinked
    layout.field @active : i64          // 1 while a task holds it
    layout.field @pad : i64 count 6
    layout.field @slots : @cr_slot count 4
  }
  // Node, embedded in each object of the domain.  link is the slot a
  // batch node goes to, then its next node on that slot's list; in a
  // batch's refs node (its first-retired node) it is the batch's head and
  // ref the batch's count; other nodes' ref points to their refs node.
  layout.struct @cr_node expect_size 48 {
    layout.field @birth : i64
    layout.field @obj : !llvm.ptr
    layout.field @fn : !llvm.ptr        // fn(obj) frees it
    layout.field @next : !llvm.ptr      // batch, newest to oldest
    layout.field @link : !llvm.ptr
    layout.field @ref : i64
  }
  // A CPU's batch being collected (interrupts disabled).
  layout.struct @cr_cpu expect_size 64 {
    layout.field @head : !llvm.ptr
    layout.field @refs : !llvm.ptr
    layout.field @count : i64
    layout.field @min_birth : i64
    layout.field @births : i64
    layout.field @pad : i64 count 3
  }
  // Domain header; MAX_CPUS @cr_cpu follow.
  layout.struct @cr_dom expect_size 128 {
    layout.field @era : i64
    layout.field @pad0 : i64 count 7
    layout.field @records : !llvm.ptr
    layout.field @nrecords : i64
    layout.field @retired : i64
    layout.field @freed : i64
    layout.field @pad1 : i64 count 4
  }
}
