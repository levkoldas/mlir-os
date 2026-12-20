// Collection ownership policies and the tracing collection (spec §12.5:
// "a collection's ownership policy determines which objects remain rooted
// ... an application may retain all members of a collection, explicitly
// delete objects, or request a tracing collection policy ... optional
// semantic garbage collection should not add a read barrier").
//
// Policies, per collection (shard, coll):
//   NONE    entries are relationships only (the default; no record)
//   ROOT    the collection is a root: everything it reaches is retained
//   TRACED  its members are managed: an object entered into a TRACED
//           collection is deleted by a tracing collection once no ROOT
//           collection reaches it
// Persistent state, in the shard's secondary-index tree and committed with
// it (store/collection.mlir; index entries are not versioned, so shard
// snapshots do not change them):
//   policy record  (@CPOL_IDX, coll, 0) -> policy in the collection's shard
//                  (NONE: no record)
//   managed set    (@GCM_IDX, oid, 0) -> 0 in the shard of the TRACED
//                  collection the object entered: every member ever
//                  entered into a TRACED collection (also the members it
//                  had when it became TRACED), until a cycle deletes it
// Each shard's policies are mirrored in RAM (a hash map coll -> policy,
// loaded on first use, guarded by the shard lock), so the collection put
// path (coll_put_locked) learns a collection's policy in O(1).
//
// Object graph.  A collection entry (coll, key) -> oid is an edge from the
// collection to oid.  Convention: an object whose id is also used as a
// collection id on the object's own shard (shard oid >> 56, collection oid)
// has that collection's live entries as its outgoing edges, so cyclic
// graphs are expressible; a root's edges are its live entries (the root id
// itself is marked too).  Edges are relationships (values): deleting an
// object never edits the collections that name it, so a dangling edge is
// legal; a swept object's own collection (its outgoing edges) and policy
// record go with it.
//
// Collection cycle (store_trace_gc): mark-sweep (McCarthy 1960) with
// tri-colour marking and Dijkstra's insertion barrier (Dijkstra, Lamport,
// Martin, Scholten, Steffens, "On-the-fly garbage collection: an exercise
// in cooperation", CACM 21(11), 1978), marking in parallel with per-task
// grey stacks and work stealing (C. Flood, D. Detlefs, N. Shavit, X.
// Zhang, "Parallel Garbage Collection for Shared Memory Multiprocessors",
// JVM'01; T. Endo, K. Taura, A. Yonezawa, "A Scalable Mark-Sweep Garbage
// Collector on Large-Scale Shared-Memory Machines", SC'97).
//   Mark set: ids are arbitrary u64 (collection ids, dangling edges), so
//     it is a concurrent hash set rather than a bitmap by sequence:
//     @GC_STRIPES stripes chosen by the top bits of mix64(id), each a
//     spinlock and a Swiss table (lib/container/hashmap.mlir); a test-and-
//     insert holds one stripe for O(1) expected, and whoever inserts an id
//     first owns tracing it (it becomes grey exactly once).
//   Marking: one task per shard (a parallel loop) marks the shard's ROOT
//     collections and traces their live entries; every task then pops ids
//     from its own grey stack and scans each one's collection (batches of
//     @GC_BATCH entries per shard-lock hold), pushing the ids it newly
//     marks.  Load balancing is lazy splitting onto the scheduler's work-
//     stealing deques: a task holding at least 2 x @GC_SPLIT grey ids
//     whose CPU deque is empty hands the upper half to a new task of the
//     cycle's fork/join group, which idle CPUs steal (Flood et al.'s
//     overflow-to-shared-work with the deques of sched/pfor.mlir).  A
//     graph whose grey frontier never reaches 2 x @GC_SPLIT ids on one
//     task is therefore marked serially on it.  Termination is the group
//     wait (every spawned task finished with an empty stack), then rounds
//     over what the barrier queued, until no barrier-marked id is
//     pending.
//   Sweep: one task per shard (a parallel loop) walks the shard's managed
//     set in batches and deletes each unmarked object with its attributes
//     (store/attr.mlir attr_delete_object, one transaction), its own
//     collection and policy record, then its managed entry; the shard is
//     committed at the end.
// Consistency with concurrent mutators, without a read barrier.  The
// barrier (st_gc_note_put, in the collection put path under the shard
// lock, before the entry is written) marks the entered object while a
// cycle runs and, when it was unmarked, queues it and counts it pending
// until its closure is traced.  Invariant (incremental update): no black
// object (scanned) points to a white (unmarked) one, except through an
// entry whose target the barrier has marked and counted.  Marking ends
// only after the group wait finds every task's stack empty and the
// pending count is 0, read after the scans: an edge W -> Y written after
// W's scan was preceded by the barrier's count on Y (same shard-lock
// critical section), and a deletion X -> Y that hides Y from the scan of
// X happens before that scan under X's shard lock, so the marker sees the
// count.  Hence every object reachable from a ROOT collection when marking
// ends is marked.  The sweep re-checks the mark right before deleting,
// after tracing whatever the barrier queued (the pending count is 0), so
// an object entered during the sweep survives (resurrection of garbage
// keeps it, and its closure, only if the barrier ran before the sweep
// reached it).  Edges removed during a cycle leave floating garbage for
// the next one.  The cycle state is published after the cycle claims the
// phase; a barrier that still sees none runs before marking scans
// anything of its shard (it holds the shard lock).  Teardown unpublishes
// the state and waits for barriers inside it (@inbar) before freeing.  An
// allocation or tree failure anywhere makes the cycle sweep nothing.
// Lock order: shard lock, then a stripe or the barrier queue's spinlock;
// the collector never takes a shard lock while holding either.
// Scheduling: the maintenance task (store/store_sb.mlir) runs a cycle when
// managed objects exist and @GC_TRIGGER collection entries were removed
// or replaced, policies changed or objects became managed since the last
// cycle; shells and tests run one at once.
//
// API (st = mounted store; policies @CPOL_*; errors negative errno):
//   coll_set_policy(st, shard, coll, policy) -> 0 | -EINVAL | err
//       persisted and committed; TRACED also enters the current members
//       into the managed set
//   coll_policy(st, shard, coll) -> policy | -EINVAL | err
//   store_trace_gc(st, out) -> objects deleted | -EBUSY (a cycle runs) |
//       err; out (non-null) gets {marked, deleted}
// Store-internal:
//   st_gc_note_put(sh, coll, oid) -> 1 oid became managed | 0 | err
//       (shard lock held, before the entry is put: barrier, managed set)
//   st_gc_unnote(sh, oid)         (shard lock held) undoes a 1 above when
//       the put failed
//   st_gc_note_del(sh)            an entry was removed or replaced
//   st_gc_pending(st) -> i1       a tick has work: the first probe since
//       mount, or a collection is due
//   st_gc_maint(st)               maintenance task tick
//   st_gc_free(st)                (st_destroy, via st_resid_free)
//   st_gc_stat(st, k) -> 0 cycles 1 objects marked 2 objects deleted
//       (store_stat 45-47, totals since mount)
// Complexity: a cycle's work O(R + E + M) batch steps for R root
// entries, E edges of marked objects and M managed objects, each O(log n)
// tree work, plus one transaction per deleted object; marking's span
// O((R + E) / P + D) traces on P CPUs for D the longest chain of objects
// first reached through each other (a chain cannot be split), each split
// O(1) plus a copy of half a stack; the sweep's span the largest shard's
// managed set.  Space O(marked) for the mark set and the grey stacks; the
// barrier O(1) expected per collection put.
//
// Measured (test_store_gc_par_bench, guest/test/store/gcpar_test.mlir:
// random graphs behind one ROOT collection on 4 shards, 4 vCPUs on a
// heavily loaded host, median of 5 cycles, us; serial / split 16 / 64 /
// 256): 128 objects 73 / 77 / 73 / 70; 512: 558 / 536 / 503 / 676; 2048:
// 6427 / 4028 / 1679 / 5280; 8192: 11555 / 12600 / 11094 / 12289.  Split
// 64 is never slower than serial and gives 3.8x at 2048 objects; below
// about 2 x 64 grey ids on one task (graphs of a few hundred objects) no
// split happens, which is the serial cutoff: @GC_SPLIT = 64.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @mix64(i64) -> i64
  llvm.func @cpu_id() -> i64
  llvm.func @sched_dq(i64) -> !llvm.ptr
  llvm.func @deque_size(!llvm.ptr) -> i64
  llvm.func @sched_current() -> !llvm.ptr
  llvm.func @sched_yield()
  llvm.func @hm_create(i64) -> !llvm.ptr
  llvm.func @hm_destroy(!llvm.ptr)
  llvm.func @hm_put(!llvm.ptr, i64, i64) -> i64
  llvm.func @hm_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @hm_del(!llvm.ptr, i64) -> i64
  llvm.func @bpt_get(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @bpt_put(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @bpt_del(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @bpt_scan(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @bpt_first_ge(!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @st_failed(!llvm.ptr) -> i64
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @store_commit(!llvm.ptr, i64) -> i64
  llvm.func @coll_del_locked(!llvm.ptr, i64, i64) -> i64
  llvm.func @attr_delete_object(!llvm.ptr, i64) -> i64

  // ---- state ----------------------------------------------------------------
  func.func private @gcs(%s: !llvm.ptr) -> !llvm.ptr {
    %r = layout.load %s, @store::@resid : !llvm.ptr -> !llvm.ptr
    %g = layout.addr %r, @resid::@gc : !llvm.ptr
    return %g : !llvm.ptr
  }
  func.func private @shard(%s: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
    return %sh : !llvm.ptr
  }
  func.func private @tree(%sh: !llvm.ptr, %ti: i64) -> !llvm.ptr {
    %t = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
    return %t : !llvm.ptr
  }
  func.func private @sidx(%sh: !llvm.ptr) -> !llvm.ptr {
    %ti = layout.constant @TREE_SIDX
    %t = func.call @tree(%sh, %ti) : (!llvm.ptr, i64) -> !llvm.ptr
    return %t : !llvm.ptr
  }
  func.func private @add(%g: !llvm.ptr, %k: i64) {
    %p = layout.addr %g, @gcstate::@dirty : !llvm.ptr
    %o = llvm.atomicrmw add %p, %k monotonic : !llvm.ptr, i64
    return
  }
  // The shard's policy map (shard lock held), loaded on first use:
  // (map, 0) | (null, err).
  func.func private @cb_pol(%map: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %k1 = layout.load %k, @coll_key::@key : !llvm.ptr -> i64
    %pol = llvm.load %v : !llvm.ptr -> i64
    %p = llvm.call @hm_put(%map, %k1, %pol) : (!llvm.ptr, i64, i64) -> i64
    %bad = arith.cmpi slt, %p, %c0 : i64
    %r = arith.select %bad, %c1, %c0 : i64
    return %r : i64
  }
  func.func private @polmap(%sh: !llvm.ptr) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %cm1 = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %g = func.call @gcs(%s) : (!llvm.ptr) -> !llvm.ptr
    %i = layout.load %sh, @shard::@index : !llvm.ptr -> i64
    %m0 = layout.load %g, @gcstate::@pol[%i] : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %m0, %z : !llvm.ptr
    %r:2 = scf.if %none -> (!llvm.ptr, i64) {
      %m = llvm.call @hm_create(%c16) : (i64) -> !llvm.ptr
      %nom = llvm.icmp "eq" %m, %z : !llvm.ptr
      %x:2 = scf.if %nom -> (!llvm.ptr, i64) {
        scf.yield %z, %enomem : !llvm.ptr, i64
      } else {
        %t = func.call @sidx(%sh) : (!llvm.ptr) -> !llvm.ptr
        %ix = layout.constant @CPOL_IDX
        %fp = work.fn_addr @cb_pol
        %sc = llvm.call @bpt_scan(%t, %ix, %c0, %c0, %ix, %cm1, %cm1, %fp, %m) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        %ok = arith.cmpi eq, %sc, %c0 : i64
        %y:2 = scf.if %ok -> (!llvm.ptr, i64) {
          layout.store %m, %g, @gcstate::@pol[%i] : !llvm.ptr, !llvm.ptr
          scf.yield %m, %c0 : !llvm.ptr, i64
        } else {
          llvm.call @hm_destroy(%m) : (!llvm.ptr) -> ()
          %neg = arith.cmpi slt, %sc, %c0 : i64
          %e = arith.select %neg, %sc, %enomem : i64
          scf.yield %z, %e : !llvm.ptr, i64
        }
        scf.yield %y#0, %y#1 : !llvm.ptr, i64
      }
      scf.yield %x#0, %x#1 : !llvm.ptr, i64
    } else {
      scf.yield %m0, %c0 : !llvm.ptr, i64
    }
    return %r#0, %r#1 : !llvm.ptr, i64
  }
  // Policy of coll from the map.
  func.func private @polof(%map: !llvm.ptr, %coll: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %none = layout.constant @CPOL_NONE
    %vb = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %g = llvm.call @hm_get(%map, %coll, %vb) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v = llvm.load %vb : !llvm.ptr -> i64
    %f = arith.cmpi eq, %g, %c1 : i64
    %r = arith.select %f, %v, %none : i64
    return %r : i64
  }

  // ---- mark set -------------------------------------------------------------
  // Stripe of id in cycle c: the top bits of mix64(id).
  func.func private @stripe(%c: !llvm.ptr, %id: i64) -> !llvm.ptr {
    %sh = layout.constant @GC_STRIPE_SHIFT
    %h = llvm.call @mix64(%id) : (i64) -> i64
    %k = arith.shrui %h, %sh : i64
    %p = layout.addr %c, @gc_cycle::@stripes[%k] : !llvm.ptr
    return %p : !llvm.ptr
  }
  // Adds id to the mark set: 1 newly marked | 0 already | -ENOMEM.
  func.func private @mark_add(%c: !llvm.ptr, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %p = func.call @stripe(%c, %id) : (!llvm.ptr, i64) -> !llvm.ptr
    %lk = layout.addr %p, @gc_stripe::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %m = layout.load %p, @gc_stripe::@map : !llvm.ptr -> !llvm.ptr
    %r = llvm.call @hm_put(%m, %id, %c1) : (!llvm.ptr, i64, i64) -> i64
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    %new = arith.cmpi eq, %r, %c0 : i64
    %bad = arith.cmpi slt, %r, %c0 : i64
    %x = arith.select %bad, %enomem, %c0 : i64
    %y = arith.select %new, %c1, %x : i64
    return %y : i64
  }
  func.func private @is_marked(%c: !llvm.ptr, %id: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %p = func.call @stripe(%c, %id) : (!llvm.ptr, i64) -> !llvm.ptr
    %lk = layout.addr %p, @gc_stripe::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %m = layout.load %p, @gc_stripe::@map : !llvm.ptr -> !llvm.ptr
    %h = llvm.call @hm_get(%m, %id, %z) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    %r = arith.cmpi eq, %h, %c1 : i64
    return %r : i1
  }
  // Records the cycle's first error (nothing is swept then).
  func.func private @fail(%c: !llvm.ptr, %e: i64) {
    %c0 = arith.constant 0 : i64
    %p = layout.addr %c, @gc_cycle::@err : !llvm.ptr
    %r = llvm.cmpxchg %p, %c0, %e acq_rel monotonic : !llvm.ptr, i64
    return
  }

  // ---- grey stacks ----------------------------------------------------------
  // Appends id to the u64 stack at rec's (stk, n, cap) fields given as
  // addresses: 0 | -ENOMEM.  Doubles the stack when full.
  func.func private @grow_push(%stkp: !llvm.ptr, %np: !llvm.ptr, %capp: !llvm.ptr, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %stk = llvm.load %stkp : !llvm.ptr -> !llvm.ptr
    %n = llvm.load %np : !llvm.ptr -> i64
    %cap = llvm.load %capp : !llvm.ptr -> i64
    %full = arith.cmpi uge, %n, %cap : i64
    %room = scf.if %full -> (!llvm.ptr) {
      %dbl = arith.muli %cap, %c2 : i64
      %ncap = arith.maxui %dbl, %c64 : i64
      %bytes = arith.muli %ncap, %c8 : i64
      %ns = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %ok = llvm.icmp "ne" %ns, %z : !llvm.ptr
      scf.if %ok {
        %ob = arith.muli %n, %c8 : i64
        %m = llvm.call @memcpy(%ns, %stk, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %had = llvm.icmp "ne" %stk, %z : !llvm.ptr
        scf.if %had {
          llvm.call @free(%stk) : (!llvm.ptr) -> ()
        }
        llvm.store %ns, %stkp : !llvm.ptr, !llvm.ptr
        llvm.store %ncap, %capp : i64, !llvm.ptr
      }
      scf.yield %ns : !llvm.ptr
    } else {
      scf.yield %stk : !llvm.ptr
    }
    %ok2 = llvm.icmp "ne" %room, %z : !llvm.ptr
    %r = scf.if %ok2 -> (i64) {
      %sp = llvm.getelementptr %room[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %id, %sp : i64, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      llvm.store %n1, %np : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      scf.yield %enomem : i64
    }
    return %r : i64
  }
  // Pushes id onto t's grey stack: 0 | -ENOMEM.
  func.func private @push(%t: !llvm.ptr, %id: i64) -> i64 {
    %sp = layout.addr %t, @gc_task::@stk : !llvm.ptr
    %np = layout.addr %t, @gc_task::@n : !llvm.ptr
    %cp = layout.addr %t, @gc_task::@cap : !llvm.ptr
    %r = func.call @grow_push(%sp, %np, %cp, %id) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  // A task record for cycle c of store s owning the grey stack (stk, n,
  // cap), splitting into group g (null: never): record | null.
  func.func private @task_new(%s: !llvm.ptr, %c: !llvm.ptr, %g: !llvm.ptr, %stk: !llvm.ptr, %n: i64, %cap: i64) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @gc_task
    %t = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %t, %z : !llvm.ptr
    scf.if %ok {
      %self = llvm.call @sched_current() : () -> !llvm.ptr
      layout.store %s, %t, @gc_task::@store : !llvm.ptr, !llvm.ptr
      layout.store %c, %t, @gc_task::@cycle : !llvm.ptr, !llvm.ptr
      layout.store %g, %t, @gc_task::@group : !llvm.ptr, !llvm.ptr
      layout.store %self, %t, @gc_task::@parent : !llvm.ptr, !llvm.ptr
      layout.store %stk, %t, @gc_task::@stk : !llvm.ptr, !llvm.ptr
      layout.store %n, %t, @gc_task::@n : i64, !llvm.ptr
      layout.store %cap, %t, @gc_task::@cap : i64, !llvm.ptr
    }
    return %t : !llvm.ptr
  }
  func.func private @free_nn(%p: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %has {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }
  func.func private @task_free(%t: !llvm.ptr) {
    %stk = layout.load %t, @gc_task::@stk : !llvm.ptr -> !llvm.ptr
    %b = layout.load %t, @gc_task::@buf : !llvm.ptr -> !llvm.ptr
    %ob = layout.load %t, @gc_task::@obuf : !llvm.ptr -> !llvm.ptr
    func.call @free_nn(%stk) : (!llvm.ptr) -> ()
    func.call @free_nn(%b) : (!llvm.ptr) -> ()
    func.call @free_nn(%ob) : (!llvm.ptr) -> ()
    llvm.call @free(%t) : (!llvm.ptr) -> ()
    return
  }
  // A walk batch of t (outer = 0: the trace batch, 1: the outer walk's),
  // allocated on first use: batch | null.
  func.func private @batch(%t: !llvm.ptr, %outer: i1) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %bp0 = layout.addr %t, @gc_task::@buf : !llvm.ptr
    %bp1 = layout.addr %t, @gc_task::@obuf : !llvm.ptr
    %bp = arith.select %outer, %bp1, %bp0 : !llvm.ptr
    %b = llvm.load %bp : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %b, %z : !llvm.ptr
    %r = scf.if %none -> (!llvm.ptr) {
      %psz = layout.size @pair
      %bn = layout.constant @GC_BATCH
      %bytes = arith.muli %psz, %bn : i64
      %nb = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      llvm.store %nb, %bp : !llvm.ptr, !llvm.ptr
      scf.yield %nb : !llvm.ptr
    } else {
      scf.yield %b : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // ---- barrier queue --------------------------------------------------------
  // Queues a barrier-marked id: 0 | -ENOMEM.
  func.func private @qpush(%c: !llvm.ptr, %id: i64) -> i64 {
    %lk = layout.addr %c, @gc_cycle::@lock : !llvm.ptr
    %sp = layout.addr %c, @gc_cycle::@grey : !llvm.ptr
    %np = layout.addr %c, @gc_cycle::@ngrey : !llvm.ptr
    %cp = layout.addr %c, @gc_cycle::@cgrey : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %r = func.call @grow_push(%sp, %np, %cp, %id) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    return %r : i64
  }
  // Takes the whole barrier queue: (stack, n, cap); the queue is empty.
  func.func private @qtake(%c: !llvm.ptr) -> (!llvm.ptr, i64, i64) {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %lk = layout.addr %c, @gc_cycle::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %q = layout.load %c, @gc_cycle::@grey : !llvm.ptr -> !llvm.ptr
    %n = layout.load %c, @gc_cycle::@ngrey : !llvm.ptr -> i64
    %cap = layout.load %c, @gc_cycle::@cgrey : !llvm.ptr -> i64
    layout.store %z, %c, @gc_cycle::@grey : !llvm.ptr, !llvm.ptr
    layout.store %c0, %c, @gc_cycle::@ngrey : i64, !llvm.ptr
    layout.store %c0, %c, @gc_cycle::@cgrey : i64, !llvm.ptr
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    return %q, %n, %cap : !llvm.ptr, i64, i64
  }
  // Insertion barrier (shard lock held, a cycle claimed the phase): marks
  // oid and, when it was unmarked, queues it as pending.
  func.func private @barrier(%g: !llvm.ptr, %oid: i64) {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ib = layout.addr %g, @gcstate::@inbar : !llvm.ptr
    %i0 = llvm.atomicrmw add %ib, %c1 seq_cst : !llvm.ptr, i64
    %c = layout.load %g, @gcstate::@cycle atomic seq_cst : !llvm.ptr -> !llvm.ptr
    %live = llvm.icmp "ne" %c, %z : !llvm.ptr
    scf.if %live {
      %pp = layout.addr %c, @gc_cycle::@pending : !llvm.ptr
      %p0 = llvm.atomicrmw add %pp, %c1 seq_cst : !llvm.ptr, i64
      %a = func.call @mark_add(%c, %oid) : (!llvm.ptr, i64) -> i64
      %new = arith.cmpi eq, %a, %c1 : i64
      %q = scf.if %new -> (i64) {
        %x = func.call @qpush(%c, %oid) : (!llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %a : i64
      }
      %c0 = arith.constant 0 : i64
      %qok = arith.cmpi eq, %q, %c0 : i64
      %kept = arith.andi %new, %qok : i1
      scf.if %kept {
      } else {
        %p1 = llvm.atomicrmw sub %pp, %c1 seq_cst : !llvm.ptr, i64
      }
      %bad = arith.cmpi slt, %q, %c0 : i64
      scf.if %bad {
        func.call @fail(%c, %q) : (!llvm.ptr, i64) -> ()
      }
    }
    %i1 = llvm.atomicrmw sub %ib, %c1 seq_cst : !llvm.ptr, i64
    return
  }

  // ---- batched walks --------------------------------------------------------
  // bpt_scan callback (@gc_scan_cx): copies index entries (mode 0: k1,
  // value) or live collection entries (mode 1: key, oid) into @out; stops
  // (1) before the entry that would exceed @max.
  func.func private @cb_take(%cx: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %live = arith.constant -1 : i64
    %n = layout.load %cx, @gc_scan_cx::@n : !llvm.ptr -> i64
    %max = layout.load %cx, @gc_scan_cx::@max : !llvm.ptr -> i64
    %full = arith.cmpi uge, %n, %max : i64
    %r = scf.if %full -> (i64) {
      scf.yield %c1 : i64
    } else {
      %k1 = layout.load %k, @coll_key::@key : !llvm.ptr -> i64
      %k2 = layout.load %k, @coll_key::@sub : !llvm.ptr -> i64
      %mode = layout.load %cx, @gc_scan_cx::@mode : !llvm.ptr -> i64
      %idx = arith.cmpi eq, %mode, %c0 : i64
      %islive = arith.cmpi eq, %k2, %live : i64
      %take = arith.ori %idx, %islive : i1
      scf.if %take {
        %w = llvm.load %v : !llvm.ptr -> i64
        %out = layout.load %cx, @gc_scan_cx::@out : !llvm.ptr -> !llvm.ptr
        %psz = layout.size @pair
        %o = arith.muli %n, %psz : i64
        %e = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        layout.store %k1, %e, @pair::@a : i64, !llvm.ptr
        layout.store %w, %e, @pair::@b : i64, !llvm.ptr
        %n1 = arith.addi %n, %c1 : i64
        layout.store %n1, %cx, @gc_scan_cx::@n : i64, !llvm.ptr
      }
      layout.store %k1, %cx, @gc_scan_cx::@last1 : i64, !llvm.ptr
      layout.store %k2, %cx, @gc_scan_cx::@last2 : i64, !llvm.ptr
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  // Every entry (k0, *, *) of tree ti of shard i, in batches copied to buf
  // under the shard lock (mode as cb_take); fn(s, arg, a, b) -> 0 | err
  // runs for each without the lock.  0 | the first error.
  func.func private @walk(%s: !llvm.ptr, %i: i64, %ti: i64, %k0: i64, %mode: i64, %buf: !llvm.ptr, %fn: !llvm.ptr, %arg: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %sh = func.call @shard(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = func.call @tree(%sh, %ti) : (!llvm.ptr, i64) -> !llvm.ptr
    %csz = layout.size @gc_scan_cx
    %cx = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %max = layout.constant @GC_BATCH
    layout.store %buf, %cx, @gc_scan_cx::@out : !llvm.ptr, !llvm.ptr
    layout.store %max, %cx, @gc_scan_cx::@max : i64, !llvm.ptr
    layout.store %mode, %cx, @gc_scan_cx::@mode : i64, !llvm.ptr
    %fp = work.fn_addr @cb_take
    %psz = layout.size @pair
    // (cursor k1, cursor k2, status: 2 more, else result)
    %w:3 = scf.while (%a1 = %c0, %a2 = %c0, %st = %c2) : (i64, i64, i64) -> (i64, i64, i64) {
      %go = arith.cmpi eq, %st, %c2 : i64
      scf.condition(%go) %a1, %a2, %st : i64, i64, i64
    } do {
    ^bb0(%b1: i64, %b2: i64, %s1: i64):
      layout.store %c0, %cx, @gc_scan_cx::@n : i64, !llvm.ptr
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %x = llvm.call @bpt_scan(%t, %k0, %b1, %b2, %k0, %cm1, %cm1, %fp, %cx) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %n = layout.load %cx, @gc_scan_cx::@n : !llvm.ptr -> i64
      %l1 = layout.load %cx, @gc_scan_cx::@last1 : !llvm.ptr -> i64
      %l2 = layout.load %cx, @gc_scan_cx::@last2 : !llvm.ptr -> i64
      %xbad = arith.cmpi slt, %x, %c0 : i64
      %o:3 = scf.if %xbad -> (i64, i64, i64) {
        scf.yield %b1, %b2, %x : i64, i64, i64
      } else {
        %e = scf.for %j = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
          %ok = arith.cmpi eq, %err, %c0 : i64
          %e2 = scf.if %ok -> (i64) {
            %off = arith.muli %j, %psz : i64
            %p = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %pa = layout.load %p, @pair::@a : !llvm.ptr -> i64
            %pb = layout.load %p, @pair::@b : !llvm.ptr -> i64
            %y = llvm.call %fn(%s, %arg, %pa, %pb) : !llvm.ptr, (!llvm.ptr, i64, i64, i64) -> i64
            scf.yield %y : i64
          } else {
            scf.yield %err : i64
          }
          scf.yield %e2 : i64
        }
        %ebad = arith.cmpi slt, %e, %c0 : i64
        %more = arith.cmpi eq, %x, %c1 : i64
        // Successor of the last key copied: (l1, l2 + 1), or (l1 + 1, 0)
        // after l2 = 2^64 - 1; nothing follows (2^64 - 1, 2^64 - 1).
        %l2max = arith.cmpi eq, %l2, %cm1 : i64
        %l1max = arith.cmpi eq, %l1, %cm1 : i64
        %end = arith.andi %l2max, %l1max : i1
        %l2n = arith.addi %l2, %c1 : i64
        %l1n = arith.addi %l1, %c1 : i64
        %n1 = arith.select %l2max, %l1n, %l1 : i64
        %n2 = arith.select %l2max, %c0, %l2n : i64
        %t1 = arith.constant true
        %notend = arith.xori %end, %t1 : i1
        %cont = arith.andi %more, %notend : i1
        %s2 = arith.select %cont, %c2, %c0 : i64
        %s3 = arith.select %ebad, %e, %s2 : i64
        scf.yield %n1, %n2, %s3 : i64, i64, i64
      }
      scf.yield %o#0, %o#1, %o#2 : i64, i64, i64
    }
    return %w#2 : i64
  }
  // walk callbacks.
  // A live entry of a traced collection (arg = the @gc_task): marks its
  // object and pushes it when newly marked.
  func.func private @fn_shade(%s: !llvm.ptr, %arg: i64, %key: i64, %oid: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %t = llvm.inttoptr %arg : i64 to !llvm.ptr
    %c = layout.load %t, @gc_task::@cycle : !llvm.ptr -> !llvm.ptr
    %a = func.call @mark_add(%c, %oid) : (!llvm.ptr, i64) -> i64
    %new = arith.cmpi eq, %a, %c1 : i64
    %r = scf.if %new -> (i64) {
      %p = func.call @push(%t, %oid) : (!llvm.ptr, i64) -> i64
      scf.yield %p : i64
    } else {
      scf.yield %a : i64
    }
    return %r : i64
  }
  // Scans the live entries of collection coll of shard i into t's grey
  // stack (a shard outside the volume has none): 0 | err.
  func.func private @trace(%t: !llvm.ptr, %i: i64, %coll: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %s = layout.load %t, @gc_task::@store : !llvm.ptr -> !llvm.ptr
    %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %in = arith.cmpi ult, %i, %ns : i64
    %r = scf.if %in -> (i64) {
      %f = arith.constant false
      %buf = func.call @batch(%t, %f) : (!llvm.ptr, i1) -> !llvm.ptr
      %nob = llvm.icmp "eq" %buf, %z : !llvm.ptr
      %x = scf.if %nob -> (i64) {
        scf.yield %enomem : i64
      } else {
        %ti = layout.constant @TREE_COLL
        %fp = work.fn_addr @fn_shade
        %ta = llvm.ptrtoint %t : !llvm.ptr to i64
        %y = func.call @walk(%s, %i, %ti, %coll, %c1, %buf, %fp, %ta) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %y : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  // True when this CPU's deque holds stealable work (no split needed).
  func.func private @crowded() -> i1 {
    %c0 = arith.constant 0 : i64
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    %q = llvm.call @sched_dq(%cpu) : (i64) -> !llvm.ptr
    %n = llvm.call @deque_size(%q) : (!llvm.ptr) -> i64
    native.irq_restore %fl
    %busy = arith.cmpi ne, %n, %c0 : i64
    return %busy : i1
  }
  // Lazy splitting: with at least 2 x split grey ids and an empty deque on
  // this CPU, the upper half of t's stack goes to a new marking task of
  // t's group (stolen by an idle CPU).  Without memory t keeps it.
  func.func private @maybe_split(%t: !llvm.ptr) {
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %g = layout.load %t, @gc_task::@group : !llvm.ptr -> !llvm.ptr
    %c = layout.load %t, @gc_task::@cycle : !llvm.ptr -> !llvm.ptr
    %n = layout.load %t, @gc_task::@n : !llvm.ptr -> i64
    %split = layout.load %c, @gc_cycle::@split : !llvm.ptr -> i64
    %two = arith.muli %split, %c2 : i64
    %big = arith.cmpi uge, %n, %two : i64
    %has = llvm.icmp "ne" %g, %z : !llvm.ptr
    %want = arith.andi %has, %big : i1
    scf.if %want {
      %busy = func.call @crowded() : () -> i1
      scf.if %busy {
      } else {
        %h = arith.divui %n, %c2 : i64
        %lo = arith.subi %n, %h : i64
        %bytes = arith.muli %h, %c8 : i64
        %ns = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
        %ok = llvm.icmp "ne" %ns, %z : !llvm.ptr
        scf.if %ok {
          %stk = layout.load %t, @gc_task::@stk : !llvm.ptr -> !llvm.ptr
          %src = llvm.getelementptr %stk[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %m = llvm.call @memcpy(%ns, %src, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %s = layout.load %t, @gc_task::@store : !llvm.ptr -> !llvm.ptr
          %ct = func.call @task_new(%s, %c, %g, %ns, %h, %h) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
          %tok = llvm.icmp "ne" %ct, %z : !llvm.ptr
          scf.if %tok {
            layout.store %lo, %t, @gc_task::@n : i64, !llvm.ptr
            work.group_spawn %g, @mark_task(%ct) batch
          } else {
            llvm.call @free(%ns) : (!llvm.ptr) -> ()
          }
        }
      }
    }
    return
  }
  // Traces t's grey objects until its stack is empty or the cycle failed:
  // 0 | the cycle's error.
  func.func private @mark_run(%t: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %c = layout.load %t, @gc_task::@cycle : !llvm.ptr -> !llvm.ptr
    %r = scf.while (%e = %c0) : (i64) -> i64 {
      %n = layout.load %t, @gc_task::@n : !llvm.ptr -> i64
      %some = arith.cmpi ugt, %n, %c0 : i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      %go = arith.andi %some, %ok : i1
      scf.condition(%go) %e : i64
    } do {
    ^bb0(%e1: i64):
      %n = layout.load %t, @gc_task::@n : !llvm.ptr -> i64
      %n1 = arith.subi %n, %c1 : i64
      %stk = layout.load %t, @gc_task::@stk : !llvm.ptr -> !llvm.ptr
      %sp = llvm.getelementptr %stk[%n1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %o = llvm.load %sp : !llvm.ptr -> i64
      layout.store %n1, %t, @gc_task::@n : i64, !llvm.ptr
      %i = arith.shrui %o, %c56 : i64
      %y = func.call @trace(%t, %i, %o) : (!llvm.ptr, i64, i64) -> i64
      %bad = arith.cmpi slt, %y, %c0 : i64
      scf.if %bad {
        func.call @fail(%c, %y) : (!llvm.ptr, i64) -> ()
      }
      func.call @maybe_split(%t) : (!llvm.ptr) -> ()
      %ce = layout.load %c, @gc_cycle::@err atomic monotonic : !llvm.ptr -> i64
      scf.yield %ce : i64
    }
    return %r : i64
  }
  // A split-off half (the record and its stack are this task's).  Run
  // inline by its own parent (no task could be created), it splits no
  // further, which bounds that recursion to one level.
  func.func private @mark_task(%t: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %self = llvm.call @sched_current() : () -> !llvm.ptr
    %par = layout.load %t, @gc_task::@parent : !llvm.ptr -> !llvm.ptr
    %inline = llvm.icmp "eq" %self, %par : !llvm.ptr
    scf.if %inline {
      layout.store %z, %t, @gc_task::@group : !llvm.ptr, !llvm.ptr
    }
    %e = func.call @mark_run(%t) : (!llvm.ptr) -> i64
    func.call @task_free(%t) : (!llvm.ptr) -> ()
    return %c0 : i64
  }
  // Root policy records (coll, policy) of shard t.shard (arg = the task):
  // a ROOT collection is marked and its live entries traced.
  func.func private @fn_root(%s: !llvm.ptr, %arg: i64, %coll: i64, %pol: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %root = layout.constant @CPOL_ROOT
    %is = arith.cmpi eq, %pol, %root : i64
    %r = scf.if %is -> (i64) {
      %t = llvm.inttoptr %arg : i64 to !llvm.ptr
      %c = layout.load %t, @gc_task::@cycle : !llvm.ptr -> !llvm.ptr
      %i = layout.load %t, @gc_task::@shard : !llvm.ptr -> i64
      %a = func.call @mark_add(%c, %coll) : (!llvm.ptr, i64) -> i64
      %new = arith.cmpi eq, %a, %c1 : i64
      %p = scf.if %new -> (i64) {
        %x = func.call @push(%t, %coll) : (!llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %a : i64
      }
      %pok = arith.cmpi eq, %p, %c0 : i64
      %x = scf.if %pok -> (i64) {
        %y = func.call @trace(%t, %i, %coll) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %p : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  // Marks from shard i's ROOT collections, splitting into group g; errors
  // go to the cycle.
  func.func private @mark_roots(%s: !llvm.ptr, %c: !llvm.ptr, %g: !llvm.ptr, %i: i64) {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = func.call @task_new(%s, %c, %g, %z, %c0, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
    %tok = llvm.icmp "ne" %t, %z : !llvm.ptr
    scf.if %tok {
      layout.store %i, %t, @gc_task::@shard : i64, !llvm.ptr
      %tr = arith.constant true
      %ob = func.call @batch(%t, %tr) : (!llvm.ptr, i1) -> !llvm.ptr
      %nob = llvm.icmp "eq" %ob, %z : !llvm.ptr
      %w = scf.if %nob -> (i64) {
        scf.yield %enomem : i64
      } else {
        %sidx = layout.constant @TREE_SIDX
        %cpol = layout.constant @CPOL_IDX
        %fp = work.fn_addr @fn_root
        %ta = llvm.ptrtoint %t : !llvm.ptr to i64
        %y = func.call @walk(%s, %i, %sidx, %cpol, %c0, %ob, %fp, %ta) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %y : i64
      }
      %wok = arith.cmpi eq, %w, %c0 : i64
      scf.if %wok {
        %m = func.call @mark_run(%t) : (!llvm.ptr) -> i64
      } else {
        func.call @fail(%c, %w) : (!llvm.ptr, i64) -> ()
      }
      func.call @task_free(%t) : (!llvm.ptr) -> ()
    } else {
      func.call @fail(%c, %enomem) : (!llvm.ptr, i64) -> ()
    }
    return
  }
  // Traces what the barrier queued until no barrier-marked id is pending
  // (t's stack, no splitting): 0 | the cycle's error.
  func.func private @settle(%t: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c = layout.load %t, @gc_task::@cycle : !llvm.ptr -> !llvm.ptr
    %r = scf.while : () -> i64 {
      %pend = layout.load %c, @gc_cycle::@pending atomic acquire : !llvm.ptr -> i64
      %e = layout.load %c, @gc_cycle::@err atomic monotonic : !llvm.ptr -> i64
      %some = arith.cmpi ne, %pend, %c0 : i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      %go = arith.andi %some, %ok : i1
      scf.condition(%go) %e : i64
    } do {
    ^bb0(%e1: i64):
      func.call @drain_queue(%t) : (!llvm.ptr) -> ()
      scf.yield
    }
    return %r : i64
  }
  // One round over the barrier queue on t (its stack empty): takes the
  // queue, traces its closure, then drops it from the pending count; an
  // empty queue with ids pending (another task traces them) yields.
  func.func private @drain_queue(%t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c = layout.load %t, @gc_task::@cycle : !llvm.ptr -> !llvm.ptr
    %q, %k, %cap = func.call @qtake(%c) : (!llvm.ptr) -> (!llvm.ptr, i64, i64)
    %some = arith.cmpi ugt, %k, %c0 : i64
    scf.if %some {
      %old = layout.load %t, @gc_task::@stk : !llvm.ptr -> !llvm.ptr
      func.call @free_nn(%old) : (!llvm.ptr) -> ()
      layout.store %q, %t, @gc_task::@stk : !llvm.ptr, !llvm.ptr
      layout.store %k, %t, @gc_task::@n : i64, !llvm.ptr
      layout.store %cap, %t, @gc_task::@cap : i64, !llvm.ptr
      %m = func.call @mark_run(%t) : (!llvm.ptr) -> i64
      %pp = layout.addr %c, @gc_cycle::@pending : !llvm.ptr
      %p = llvm.atomicrmw sub %pp, %k seq_cst : !llvm.ptr, i64
    } else {
      func.call @free_nn(%q) : (!llvm.ptr) -> ()
      llvm.call @sched_yield() : () -> ()
    }
    return
  }

  // ---- sweeping -------------------------------------------------------------
  // Deletes an entry of the swept object's own collection (arg = its id).
  func.func private @fn_unlink(%s: !llvm.ptr, %coll: i64, %key: i64, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c56 = arith.constant 56 : i64
    %cm1 = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %i = arith.shrui %coll, %c56 : i64
    %sh = func.call @shard(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %d = llvm.call @coll_del_locked(%sh, %coll, %key) : (!llvm.ptr, i64, i64) -> i64
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    // coll_del_locked counted a removed edge; the collector's own
    // deletions do not ask for another cycle.
    %gone = arith.cmpi eq, %d, %c0 : i64
    scf.if %gone {
      %g = func.call @gcs(%s) : (!llvm.ptr) -> !llvm.ptr
      func.call @add(%g, %cm1) : (!llvm.ptr, i64) -> ()
    }
    %absent = arith.cmpi eq, %d, %enoent : i64
    %r = arith.select %absent, %c0, %d : i64
    return %r : i64
  }
  // The swept object's own collection and policy record (t's trace batch):
  // 0 | err.
  func.func private @drop_coll(%t: !llvm.ptr, %o: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %s = layout.load %t, @gc_task::@store : !llvm.ptr -> !llvm.ptr
    %i = arith.shrui %o, %c56 : i64
    %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %in = arith.cmpi ult, %i, %ns : i64
    %r = scf.if %in -> (i64) {
      %f = arith.constant false
      %buf = func.call @batch(%t, %f) : (!llvm.ptr, i1) -> !llvm.ptr
      %nob = llvm.icmp "eq" %buf, %z : !llvm.ptr
      %ti = layout.constant @TREE_COLL
      %fp = work.fn_addr @fn_unlink
      %x = scf.if %nob -> (i64) {
        scf.yield %enomem : i64
      } else {
        %w = func.call @walk(%s, %i, %ti, %o, %c1, %buf, %fp, %o) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %w : i64
      }
      %xok = arith.cmpi eq, %x, %c0 : i64
      %y = scf.if %xok -> (i64) {
        %sh = func.call @shard(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
        %m, %e = func.call @polmap(%sh) : (!llvm.ptr) -> (!llvm.ptr, i64)
        %eok = arith.cmpi eq, %e, %c0 : i64
        %z2 = scf.if %eok -> (i64) {
          %d0 = llvm.call @hm_del(%m, %o) : (!llvm.ptr, i64) -> i64
          %tr = func.call @sidx(%sh) : (!llvm.ptr) -> !llvm.ptr
          %ix = layout.constant @CPOL_IDX
          %d = llvm.call @bpt_del(%tr, %ix, %o, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
          %gone = arith.cmpi eq, %d, %c1 : i64
          scf.if %gone {
            layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
          }
          %neg = arith.cmpi slt, %d, %c0 : i64
          %v = arith.select %neg, %d, %c0 : i64
          scf.yield %v : i64
        } else {
          scf.yield %e : i64
        }
        llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
        %zok = arith.cmpi eq, %z2, %c0 : i64
        %w = scf.if %zok -> (i64) {
          %cm = llvm.call @store_commit(%s, %i) : (!llvm.ptr, i64) -> i64
          scf.yield %cm : i64
        } else {
          scf.yield %z2 : i64
        }
        scf.yield %w : i64
      } else {
        scf.yield %x : i64
      }
      scf.yield %y : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  // Managed entry (oid) of shard t.shard (arg = the task): deletes the
  // object unless marked.
  func.func private @fn_sweep(%s: !llvm.ptr, %arg: i64, %oid: i64, %val: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %t = llvm.inttoptr %arg : i64 to !llvm.ptr
    %c = layout.load %t, @gc_task::@cycle : !llvm.ptr -> !llvm.ptr
    // What the barrier queued since is traced before the mark is read.
    %dr = func.call @settle(%t) : (!llvm.ptr) -> i64
    %drok = arith.cmpi eq, %dr, %c0 : i64
    %r = scf.if %drok -> (i64) {
      %keep = func.call @is_marked(%c, %oid) : (!llvm.ptr, i64) -> i1
      %x = scf.if %keep -> (i64) {
        scf.yield %c0 : i64
      } else {
        %d = llvm.call @attr_delete_object(%s, %oid) : (!llvm.ptr, i64) -> i64
        %del = arith.cmpi eq, %d, %c0 : i64
        %gone = arith.cmpi eq, %d, %enoent : i64
        %ok = arith.ori %del, %gone : i1
        %y = scf.if %ok -> (i64) {
          scf.if %del {
            %np = layout.addr %c, @gc_cycle::@nswept : !llvm.ptr
            %n0 = llvm.atomicrmw add %np, %c1 monotonic : !llvm.ptr, i64
          }
          %dc = func.call @drop_coll(%t, %oid) : (!llvm.ptr, i64) -> i64
          %dcok = arith.cmpi eq, %dc, %c0 : i64
          %z = scf.if %dcok -> (i64) {
            %i = layout.load %t, @gc_task::@shard : !llvm.ptr -> i64
            %sh = func.call @shard(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
            %tr = func.call @sidx(%sh) : (!llvm.ptr) -> !llvm.ptr
            %ix = layout.constant @GCM_IDX
            llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
            %md = llvm.call @bpt_del(%tr, %ix, %oid, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
            layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
            llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
            %mbad = arith.cmpi slt, %md, %c0 : i64
            %v = arith.select %mbad, %md, %c0 : i64
            scf.yield %v : i64
          } else {
            scf.yield %dc : i64
          }
          scf.yield %z : i64
        } else {
          scf.yield %d : i64
        }
        scf.yield %y : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %dr : i64
    }
    return %r : i64
  }
  // Sweeps shard i's managed set and commits the shard: 0 | err.
  func.func private @sweep_shard(%s: !llvm.ptr, %c: !llvm.ptr, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = func.call @task_new(%s, %c, %z, %z, %c0, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
    %tok = llvm.icmp "ne" %t, %z : !llvm.ptr
    %r = scf.if %tok -> (i64) {
      layout.store %i, %t, @gc_task::@shard : i64, !llvm.ptr
      %tr = arith.constant true
      %ob = func.call @batch(%t, %tr) : (!llvm.ptr, i1) -> !llvm.ptr
      %nob = llvm.icmp "eq" %ob, %z : !llvm.ptr
      %w = scf.if %nob -> (i64) {
        scf.yield %enomem : i64
      } else {
        %sidx = layout.constant @TREE_SIDX
        %gcm = layout.constant @GCM_IDX
        %fp = work.fn_addr @fn_sweep
        %ta = llvm.ptrtoint %t : !llvm.ptr to i64
        %y = func.call @walk(%s, %i, %sidx, %gcm, %c0, %ob, %fp, %ta) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
        %yok = arith.cmpi eq, %y, %c0 : i64
        %x = scf.if %yok -> (i64) {
          %cm = llvm.call @store_commit(%s, %i) : (!llvm.ptr, i64) -> i64
          scf.yield %cm : i64
        } else {
          scf.yield %y : i64
        }
        scf.yield %x : i64
      }
      func.call @task_free(%t) : (!llvm.ptr) -> ()
      scf.yield %w : i64
    } else {
      scf.yield %enomem : i64
    }
    return %r : i64
  }

  // ---- cycle ----------------------------------------------------------------
  // Marks from every shard's roots in parallel, traces the barrier's
  // queue until nothing is pending, then sweeps every shard in parallel:
  // 0 | err.
  func.func private @cycle(%s: !llvm.ptr, %c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %g = work.group_new
    work.parallel_for %c0 to %ns grain %c1 {
    ^bb0(%i: i64):
      func.call @mark_roots(%s, %c, %g, %i) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      work.parallel_yield
    }
    work.group_wait %g
    // Rounds over the barrier's queue (marking tasks of a new group each).
    scf.while : () -> () {
      %pend = layout.load %c, @gc_cycle::@pending atomic acquire : !llvm.ptr -> i64
      %e = layout.load %c, @gc_cycle::@err atomic monotonic : !llvm.ptr -> i64
      %some = arith.cmpi ne, %pend, %c0 : i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      %go = arith.andi %some, %ok : i1
      scf.condition(%go)
    } do {
      %q, %k, %cap = func.call @qtake(%c) : (!llvm.ptr) -> (!llvm.ptr, i64, i64)
      %got = arith.cmpi ugt, %k, %c0 : i64
      scf.if %got {
        %g2 = work.group_new
        %t = func.call @task_new(%s, %c, %g2, %q, %k, %cap) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
        %tok = llvm.icmp "ne" %t, %z : !llvm.ptr
        scf.if %tok {
          %m = func.call @mark_run(%t) : (!llvm.ptr) -> i64
          func.call @task_free(%t) : (!llvm.ptr) -> ()
        } else {
          llvm.call @free(%q) : (!llvm.ptr) -> ()
          func.call @fail(%c, %enomem) : (!llvm.ptr, i64) -> ()
        }
        work.group_wait %g2
        %pp = layout.addr %c, @gc_cycle::@pending : !llvm.ptr
        %p = llvm.atomicrmw sub %pp, %k seq_cst : !llvm.ptr, i64
      } else {
        func.call @free_nn(%q) : (!llvm.ptr) -> ()
        llvm.call @sched_yield() : () -> ()
      }
      scf.yield
    }
    %e1 = layout.load %c, @gc_cycle::@err atomic monotonic : !llvm.ptr -> i64
    %e1ok = arith.cmpi eq, %e1, %c0 : i64
    %r = scf.if %e1ok -> (i64) {
      %bytes = arith.muli %ns, %c8 : i64
      %sts = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %nos = llvm.icmp "eq" %sts, %z : !llvm.ptr
      %x = scf.if %nos -> (i64) {
        scf.yield %enomem : i64
      } else {
        work.parallel_for %c0 to %ns grain %c1 {
        ^bb0(%i: i64):
          %y = func.call @sweep_shard(%s, %c, %i) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          %sp = llvm.getelementptr %sts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %y, %sp : i64, !llvm.ptr
          work.parallel_yield
        }
        %first = scf.for %i = %c0 to %ns step %c1 iter_args(%e = %c0) -> (i64) : i64 {
          %sp = llvm.getelementptr %sts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %y = llvm.load %sp : !llvm.ptr -> i64
          %eok = arith.cmpi eq, %e, %c0 : i64
          %e2 = arith.select %eok, %y, %e : i64
          scf.yield %e2 : i64
        }
        llvm.call @free(%sts) : (!llvm.ptr) -> ()
        scf.yield %first : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %e1 : i64
    }
    return %r : i64
  }
  // A cycle's state with empty stripe maps, split size split: state | null.
  func.func private @cycle_new(%split: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @gc_cycle
    %c = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %c, %z : !llvm.ptr
    %r = scf.if %ok -> (!llvm.ptr) {
      layout.store %split, %c, @gc_cycle::@split : i64, !llvm.ptr
      %nst = layout.constant @GC_STRIPES
      %all = scf.for %k = %c0 to %nst step %c1 iter_args(%a = %c1) -> (i64) : i64 {
        %m = llvm.call @hm_create(%c64) : (i64) -> !llvm.ptr
        %p = layout.addr %c, @gc_cycle::@stripes[%k] : !llvm.ptr
        layout.store %m, %p, @gc_stripe::@map : !llvm.ptr, !llvm.ptr
        %mok = llvm.icmp "ne" %m, %z : !llvm.ptr
        %a1 = arith.select %mok, %a, %c0 : i64
        scf.yield %a1 : i64
      }
      %full = arith.cmpi eq, %all, %c1 : i64
      %x = scf.if %full -> (!llvm.ptr) {
        scf.yield %c : !llvm.ptr
      } else {
        %n = func.call @cycle_free(%c) : (!llvm.ptr) -> i64
        scf.yield %z : !llvm.ptr
      }
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // Frees a cycle's state: the number of ids it marked.
  func.func private @cycle_free(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %nst = layout.constant @GC_STRIPES
    %nm = scf.for %k = %c0 to %nst step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %p = layout.addr %c, @gc_cycle::@stripes[%k] : !llvm.ptr
      %m = layout.load %p, @gc_stripe::@map : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %m, %z : !llvm.ptr
      %a1 = scf.if %has -> (i64) {
        %l = layout.load %m, @hm::@len : !llvm.ptr -> i64
        llvm.call @hm_destroy(%m) : (!llvm.ptr) -> ()
        %s1 = arith.addi %a, %l : i64
        scf.yield %s1 : i64
      } else {
        scf.yield %a : i64
      }
      scf.yield %a1 : i64
    }
    %q = layout.load %c, @gc_cycle::@grey : !llvm.ptr -> !llvm.ptr
    func.call @free_nn(%q) : (!llvm.ptr) -> ()
    llvm.call @free(%c) : (!llvm.ptr) -> ()
    return %nm : i64
  }
  func.func @store_trace_gc(%s: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %g = func.call @gcs(%s) : (!llvm.ptr) -> !llvm.ptr
    %idle = layout.constant @GC_IDLE
    %run = layout.constant @GC_RUN
    %failed = llvm.call @st_failed(%s) : (!llvm.ptr) -> i64
    %fbad = arith.cmpi ne, %failed, %c0 : i64
    %r = scf.if %fbad -> (i64) {
      scf.yield %failed : i64
    } else {
      %php = layout.addr %g, @gcstate::@phase : !llvm.ptr
      %cx = llvm.cmpxchg %php, %idle, %run acq_rel monotonic : !llvm.ptr, i64
      %won = llvm.extractvalue %cx[1] : !llvm.struct<(i64, i1)>
      %x = scf.if %won -> (i64) {
        %sp0 = layout.load %g, @gcstate::@split : !llvm.ptr -> i64
        %dflt = layout.constant @GC_SPLIT
        %unset = arith.cmpi eq, %sp0, %c0 : i64
        %split = arith.select %unset, %dflt, %sp0 : i64
        %c = func.call @cycle_new(%split) : (i64) -> !llvm.ptr
        %nc = llvm.icmp "eq" %c, %z : !llvm.ptr
        %y = scf.if %nc -> (i64) {
          scf.yield %enomem : i64
        } else {
          layout.store %c0, %g, @gcstate::@dirty atomic monotonic : i64, !llvm.ptr
          layout.store %c, %g, @gcstate::@cycle atomic seq_cst : !llvm.ptr, !llvm.ptr
          %e = func.call @cycle(%s, %c) : (!llvm.ptr, !llvm.ptr) -> i64
          // Unpublish, then wait for barriers still inside the state.
          layout.store %z, %g, @gcstate::@cycle atomic seq_cst : !llvm.ptr, !llvm.ptr
          scf.while : () -> () {
            %ib = layout.load %g, @gcstate::@inbar atomic seq_cst : !llvm.ptr -> i64
            %busy = arith.cmpi ne, %ib, %c0 : i64
            scf.condition(%busy)
          } do {
            llvm.call @sched_yield() : () -> ()
            scf.yield
          }
          %nsw = layout.load %c, @gc_cycle::@nswept atomic monotonic : !llvm.ptr -> i64
          %nm = func.call @cycle_free(%c) : (!llvm.ptr) -> i64
          %cy = layout.addr %g, @gcstate::@cycles : !llvm.ptr
          %mk = layout.addr %g, @gcstate::@marked : !llvm.ptr
          %sw = layout.addr %g, @gcstate::@swept : !llvm.ptr
          %a1 = llvm.atomicrmw add %cy, %c1 monotonic : !llvm.ptr, i64
          %a2 = llvm.atomicrmw add %mk, %nm monotonic : !llvm.ptr, i64
          %a3 = llvm.atomicrmw add %sw, %nsw monotonic : !llvm.ptr, i64
          %hout = llvm.icmp "ne" %out, %z : !llvm.ptr
          scf.if %hout {
            llvm.store %nm, %out : i64, !llvm.ptr
            %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
            llvm.store %nsw, %o1 : i64, !llvm.ptr
          }
          %ok = arith.cmpi eq, %e, %c0 : i64
          %v = arith.select %ok, %nsw, %e : i64
          scf.yield %v : i64
        }
        layout.store %idle, %g, @gcstate::@phase atomic release : i64, !llvm.ptr
        scf.yield %y : i64
      } else {
        scf.yield %ebusy : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // ---- policies -------------------------------------------------------------
  // Enters oid into the managed set of shard sh (lock held): 1 added | 0
  // already | err.
  func.func private @manage(%sh: !llvm.ptr, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = func.call @sidx(%sh) : (!llvm.ptr) -> !llvm.ptr
    %ix = layout.constant @GCM_IDX
    %have = llvm.call @bpt_get(%t, %ix, %oid, %c0, %z) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %absent = arith.cmpi eq, %have, %c0 : i64
    %r = scf.if %absent -> (i64) {
      %vb = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      llvm.store %c0, %vb : i64, !llvm.ptr
      %p = llvm.call @bpt_put(%t, %ix, %oid, %c0, %vb) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %pok = arith.cmpi sge, %p, %c0 : i64
      %x = scf.if %pok -> (i64) {
        layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
        %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
        %g = func.call @gcs(%s) : (!llvm.ptr) -> !llvm.ptr
        layout.store %c1, %g, @gcstate::@managed atomic monotonic : i64, !llvm.ptr
        func.call @add(%g, %c1) : (!llvm.ptr, i64) -> ()
        scf.yield %c1 : i64
      } else {
        scf.yield %p : i64
      }
      scf.yield %x : i64
    } else {
      %neg = arith.cmpi slt, %have, %c0 : i64
      %x = arith.select %neg, %have, %c0 : i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  func.func @st_gc_note_put(%sh: !llvm.ptr, %coll: i64, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %g = func.call @gcs(%s) : (!llvm.ptr) -> !llvm.ptr
    // Insertion barrier: a cycle in progress keeps the entered object.
    %idle = layout.constant @GC_IDLE
    %ph = layout.load %g, @gcstate::@phase atomic acquire : !llvm.ptr -> i64
    %run = arith.cmpi ne, %ph, %idle : i64
    scf.if %run {
      func.call @barrier(%g, %oid) : (!llvm.ptr, i64) -> ()
    }
    %m, %e = func.call @polmap(%sh) : (!llvm.ptr) -> (!llvm.ptr, i64)
    %eok = arith.cmpi eq, %e, %c0 : i64
    %r = scf.if %eok -> (i64) {
      %pol = func.call @polof(%m, %coll) : (!llvm.ptr, i64) -> i64
      %traced = layout.constant @CPOL_TRACED
      %is = arith.cmpi eq, %pol, %traced : i64
      %x = scf.if %is -> (i64) {
        %y = func.call @manage(%sh, %oid) : (!llvm.ptr, i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %e : i64
    }
    return %r : i64
  }
  func.func @st_gc_unnote(%sh: !llvm.ptr, %oid: i64) {
    %c0 = arith.constant 0 : i64
    %t = func.call @sidx(%sh) : (!llvm.ptr) -> !llvm.ptr
    %ix = layout.constant @GCM_IDX
    %d = llvm.call @bpt_del(%t, %ix, %oid, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    return
  }
  func.func @st_gc_note_del(%sh: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %g = func.call @gcs(%s) : (!llvm.ptr) -> !llvm.ptr
    func.call @add(%g, %c1) : (!llvm.ptr, i64) -> ()
    return
  }
  // coll_set_policy walk callback: a member of the collection becoming
  // TRACED (arg = shard).
  func.func private @fn_manage(%s: !llvm.ptr, %i: i64, %key: i64, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %sh = func.call @shard(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %m = func.call @manage(%sh, %oid) : (!llvm.ptr, i64) -> i64
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    %neg = arith.cmpi slt, %m, %c0 : i64
    %r = arith.select %neg, %m, %c0 : i64
    return %r : i64
  }
  func.func @coll_set_policy(%s: !llvm.ptr, %i: i64, %coll: i64, %pol: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %sok = arith.cmpi ult, %i, %ns : i64
    %pok = arith.cmpi ule, %pol, %c2 : i64
    %valid = arith.andi %sok, %pok : i1
    %failed = llvm.call @st_failed(%s) : (!llvm.ptr) -> i64
    %e0 = arith.select %valid, %failed, %einval : i64
    %go = arith.cmpi eq, %e0, %c0 : i64
    %r = scf.if %go -> (i64) {
      %sh = func.call @shard(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %t = func.call @sidx(%sh) : (!llvm.ptr) -> !llvm.ptr
      %ix = layout.constant @CPOL_IDX
      %none = layout.constant @CPOL_NONE
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %m, %e = func.call @polmap(%sh) : (!llvm.ptr) -> (!llvm.ptr, i64)
      %eok = arith.cmpi eq, %e, %c0 : i64
      %x = scf.if %eok -> (i64) {
        %isnone = arith.cmpi eq, %pol, %none : i64
        %y = scf.if %isnone -> (i64) {
          %d = llvm.call @bpt_del(%t, %ix, %coll, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
          %h = llvm.call @hm_del(%m, %coll) : (!llvm.ptr, i64) -> i64
          %neg = arith.cmpi slt, %d, %c0 : i64
          %v = arith.select %neg, %d, %c0 : i64
          scf.yield %v : i64
        } else {
          %vb = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
          llvm.store %pol, %vb : i64, !llvm.ptr
          %p = llvm.call @bpt_put(%t, %ix, %coll, %c0, %vb) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
          %pbad = arith.cmpi slt, %p, %c0 : i64
          %v = scf.if %pbad -> (i64) {
            scf.yield %p : i64
          } else {
            %h = llvm.call @hm_put(%m, %coll, %pol) : (!llvm.ptr, i64, i64) -> i64
            %hbad = arith.cmpi slt, %h, %c0 : i64
            // The map cannot follow: reload it from the tree on next use.
            scf.if %hbad {
              llvm.call @hm_destroy(%m) : (!llvm.ptr) -> ()
              %g = func.call @gcs(%s) : (!llvm.ptr) -> !llvm.ptr
              layout.store %z, %g, @gcstate::@pol[%i] : !llvm.ptr, !llvm.ptr
            }
            scf.yield %c0 : i64
          }
          scf.yield %v : i64
        }
        layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
        scf.yield %y : i64
      } else {
        scf.yield %e : i64
      }
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %xok = arith.cmpi eq, %x, %c0 : i64
      // A policy change may leave garbage (a root given up): it counts as
      // a removed edge.
      %g = func.call @gcs(%s) : (!llvm.ptr) -> !llvm.ptr
      scf.if %xok {
        func.call @add(%g, %c1) : (!llvm.ptr, i64) -> ()
      }
      %traced = layout.constant @CPOL_TRACED
      %ist = arith.cmpi eq, %pol, %traced : i64
      %enter = arith.andi %xok, %ist : i1
      %w = scf.if %enter -> (i64) {
        %psz = layout.size @pair
        %bn = layout.constant @GC_BATCH
        %bytes = arith.muli %psz, %bn : i64
        %buf = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
        %nob = llvm.icmp "eq" %buf, %z : !llvm.ptr
        %y = scf.if %nob -> (i64) {
          scf.yield %enomem : i64
        } else {
          %tc = layout.constant @TREE_COLL
          %fp = work.fn_addr @fn_manage
          %a = func.call @walk(%s, %i, %tc, %coll, %c1, %buf, %fp, %i) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
          llvm.call @free(%buf) : (!llvm.ptr) -> ()
          scf.yield %a : i64
        }
        scf.yield %y : i64
      } else {
        scf.yield %x : i64
      }
      %wok = arith.cmpi eq, %w, %c0 : i64
      %cm = scf.if %wok -> (i64) {
        %c = llvm.call @store_commit(%s, %i) : (!llvm.ptr, i64) -> i64
        scf.yield %c : i64
      } else {
        scf.yield %w : i64
      }
      scf.yield %cm : i64
    } else {
      scf.yield %e0 : i64
    }
    return %r : i64
  }
  func.func @coll_policy(%s: !llvm.ptr, %i: i64, %coll: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %sok = arith.cmpi ult, %i, %ns : i64
    %r = scf.if %sok -> (i64) {
      %sh = func.call @shard(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %m, %e = func.call @polmap(%sh) : (!llvm.ptr) -> (!llvm.ptr, i64)
      %eok = arith.cmpi eq, %e, %c0 : i64
      %x = scf.if %eok -> (i64) {
        %p = func.call @polof(%m, %coll) : (!llvm.ptr, i64) -> i64
        scf.yield %p : i64
      } else {
        scf.yield %e : i64
      }
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      scf.yield %x : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // ---- maintenance and lifetime ---------------------------------------------
  func.func @st_gc_pending(%s: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %g = func.call @gcs(%s) : (!llvm.ptr) -> !llvm.ptr
    %probed = layout.load %g, @gcstate::@probed atomic monotonic : !llvm.ptr -> i64
    %need = arith.cmpi eq, %probed, %c0 : i64
    %man = layout.load %g, @gcstate::@managed atomic monotonic : !llvm.ptr -> i64
    %dirty = layout.load %g, @gcstate::@dirty atomic monotonic : !llvm.ptr -> i64
    %trig = layout.constant @GC_TRIGGER
    %hasm = arith.cmpi ne, %man, %c0 : i64
    %due = arith.cmpi sge, %dirty, %trig : i64
    %run = arith.andi %hasm, %due : i1
    %r = arith.ori %need, %run : i1
    return %r : i1
  }
  func.func @st_gc_maint(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %g = func.call @gcs(%s) : (!llvm.ptr) -> !llvm.ptr
    %probed = layout.load %g, @gcstate::@probed atomic monotonic : !llvm.ptr -> i64
    %need = arith.cmpi eq, %probed, %c0 : i64
    // Once per mount: does any shard hold managed objects?
    scf.if %need {
      %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
      %ix = layout.constant @GCM_IDX
      %kb = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
      %any = scf.for %i = %c0 to %ns step %c1 iter_args(%a = %c0) -> (i64) : i64 {
        %sh = func.call @shard(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %t = func.call @sidx(%sh) : (!llvm.ptr) -> !llvm.ptr
        llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
        %f = llvm.call @bpt_first_ge(%t, %ix, %c0, %c0, %kb, %z) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
        %k0 = llvm.load %kb : !llvm.ptr -> i64
        %got = arith.cmpi eq, %f, %c1 : i64
        %same = arith.cmpi eq, %k0, %ix : i64
        %hit = arith.andi %got, %same : i1
        %a1 = arith.select %hit, %c1, %a : i64
        scf.yield %a1 : i64
      }
      %has = arith.cmpi ne, %any, %c0 : i64
      scf.if %has {
        layout.store %c1, %g, @gcstate::@managed atomic monotonic : i64, !llvm.ptr
      }
      layout.store %c1, %g, @gcstate::@probed atomic monotonic : i64, !llvm.ptr
    }
    %man = layout.load %g, @gcstate::@managed atomic monotonic : !llvm.ptr -> i64
    %dirty = layout.load %g, @gcstate::@dirty atomic monotonic : !llvm.ptr -> i64
    %trig = layout.constant @GC_TRIGGER
    %hasm = arith.cmpi ne, %man, %c0 : i64
    %due = arith.cmpi sge, %dirty, %trig : i64
    %run = arith.andi %hasm, %due : i1
    scf.if %run {
      %x = func.call @store_trace_gc(%s, %z) : (!llvm.ptr, !llvm.ptr) -> i64
    }
    return
  }
  func.func @st_gc_free(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %g = func.call @gcs(%s) : (!llvm.ptr) -> !llvm.ptr
    %nmax = layout.constant @STORE_MAX_SHARDS
    scf.for %i = %c0 to %nmax step %c1 : i64 {
      %m = layout.load %g, @gcstate::@pol[%i] : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %m, %z : !llvm.ptr
      scf.if %has {
        llvm.call @hm_destroy(%m) : (!llvm.ptr) -> ()
      }
    }
    return
  }
  func.func @st_gc_stat(%s: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %r0 = layout.load %s, @store::@resid : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %r0, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %g = layout.addr %r0, @resid::@gc : !llvm.ptr
      %ki = arith.index_cast %k : i64 to index
      %v = scf.index_switch %ki -> i64
      case 0 {
        %x = layout.load %g, @gcstate::@cycles atomic monotonic : !llvm.ptr -> i64
        scf.yield %x : i64
      }
      case 1 {
        %x = layout.load %g, @gcstate::@marked atomic monotonic : !llvm.ptr -> i64
        scf.yield %x : i64
      }
      case 2 {
        %x = layout.load %g, @gcstate::@swept atomic monotonic : !llvm.ptr -> i64
        scf.yield %x : i64
      }
      default {
        scf.yield %einval : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }
}
