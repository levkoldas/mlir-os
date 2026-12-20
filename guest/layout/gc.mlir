// Collection ownership policies and the tracing collection
// (guest/store/gc.mlir).
module {
  // Policy of a collection (spec §12.5).
  layout.const @CPOL_NONE = 0               // entries are relationships only
  layout.const @CPOL_ROOT = 1               // the collection is a root
  layout.const @CPOL_TRACED = 2             // members are managed
  // Policy records: index entries (@CPOL_IDX, coll, 0) -> policy in the
  // collection's shard ("CPOL"); NONE has no record.
  layout.const @CPOL_IDX = 1129336652
  // Managed set: index entries (@GCM_IDX, oid, 0) -> 0 in the shard of the
  // TRACED collection the object entered ("GCMAN").
  layout.const @GCM_IDX = 306071814478
  // Entries copied per shard-lock hold by marking and sweeping.
  layout.const @GC_BATCH = 256
  // Mark set: @GC_STRIPES stripes (each a lock and a hash map), an id's
  // stripe the top 6 bits of mix64(id).
  layout.const @GC_STRIPES = 64
  layout.const @GC_STRIPE_SHIFT = 58
  // A marking task holding at least 2 x @GC_SPLIT grey ids on a CPU whose
  // deque is empty hands half of them to a new stealable task (measured,
  // store/gc.mlir header).
  layout.const @GC_SPLIT = 64
  // Collection entries removed or replaced (possible garbage), policy
  // changes and managed objects added since the last cycle that start one
  // from the maintenance task.
  layout.const @GC_TRIGGER = 1024
  // @gcstate::@phase
  layout.const @GC_IDLE = 0
  layout.const @GC_RUN = 1

  layout.struct @gcstate expect_size 144 {
    layout.field @phase : i64               // @GC_IDLE / @GC_RUN (a CAS from IDLE starts a cycle)
    layout.field @cycle : !llvm.ptr         // the running cycle's @gc_cycle once set up, else null
    layout.field @inbar : i64               // barriers using @cycle (its teardown waits for 0)
    layout.field @split : i64               // marking split size, 0: @GC_SPLIT (benches set it)
    layout.field @dirty : i64               // edges removed / objects managed since the last cycle
    layout.field @managed : i64             // managed objects may exist (automatic cycles)
    layout.field @probed : i64              // the managed sets were probed since mount
    layout.field @cycles : i64
    layout.field @marked : i64
    layout.field @swept : i64
    layout.field @pol : !llvm.ptr count @STORE_MAX_SHARDS   // per shard: hashmap coll -> policy (shard lock), null until loaded
  }
  // One mark-set stripe (a cache line).
  layout.struct @gc_stripe expect_size 64 {
    layout.field @lock : i64                // spinlock
    layout.field @map : !llvm.ptr           // hashmap id -> 1
    layout.field @pad : i64 count 6
  }
  // A running cycle (heap, freed at its end).
  layout.struct @gc_cycle expect_size 4160 {
    layout.field @stripes : @gc_stripe count @GC_STRIPES
    layout.field @lock : i64                // spinlock: the barrier queue
    layout.field @grey : !llvm.ptr          // barrier queue: ids the barrier marked, untraced
    layout.field @ngrey : i64
    layout.field @cgrey : i64
    layout.field @pending : i64             // barrier-marked ids whose closure is not traced yet
    layout.field @err : i64                 // first error (-ENOMEM, tree errors): nothing is swept
    layout.field @nswept : i64              // objects deleted
    layout.field @split : i64               // this cycle's split size
  }
  // A marking or sweeping task's state (heap).
  layout.struct @gc_task expect_size 80 {
    layout.field @store : !llvm.ptr
    layout.field @cycle : !llvm.ptr
    layout.field @group : !llvm.ptr         // marking group for splits, null: no splitting
    layout.field @parent : !llvm.ptr        // task that made this record (inline-run check)
    layout.field @stk : !llvm.ptr           // grey stack (u64 ids)
    layout.field @n : i64
    layout.field @cap : i64
    layout.field @buf : !llvm.ptr           // trace batch (@GC_BATCH @pair), on first use
    layout.field @obuf : !llvm.ptr          // outer walk batch (roots, managed set), on first use
    layout.field @shard : i64
  }
  // Batch scan context (cb_take): copies (k1, value word) pairs.
  layout.struct @gc_scan_cx expect_size 48 {
    layout.field @out : !llvm.ptr           // @pair array
    layout.field @n : i64
    layout.field @max : i64
    layout.field @mode : i64                // 0 index entries (k1, value), 1 live collection entries (key, oid)
    layout.field @last1 : i64               // last key words seen
    layout.field @last2 : i64
  }
}
