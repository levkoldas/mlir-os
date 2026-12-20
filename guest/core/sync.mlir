// MCS queue lock (Mellor-Crummey & Scott, "Algorithms for Scalable
// Synchronization on Shared-Memory Multiprocessors", TOCS 1991) and the
// sequence lock (Lameter, "Effective synchronization on Linux/NUMA
// systems", 2005) with the fences of Boehm, "Can seqlocks get along with
// programming language memory models?", MSPC 2012.
//
// MCS.  The lock word is the queue tail (!llvm.ptr, null = free).  Each
// acquirer enqueues its own @mcs_node (guest/layout/sync.mlir) with one
// exchange on the tail and spins on its own node only, so a contended
// handoff moves one cache line instead of every waiter hammering the lock
// word; release hands the lock to the successor in FIFO order.  The node
// lives in the caller's frame (an alloca at function entry) from mcs_lock
// to mcs_unlock; nested locks use distinct nodes.  Like spin_lock
// (core/atomic.mlir), holding the lock disables preemption; callers that
// share the lock with interrupt handlers disable interrupts around it
// (native.irq_save / irq_restore), exactly as they would around spin_lock.
// Acquire O(1) plus the wait (one xchg); release O(1): one CAS when there is
// no successor, otherwise one store (it may wait for a successor that has
// swapped the tail but not linked itself in yet).
//
// Seqlock.  A 32-bit counter, odd while a write is in progress, guards an
// arbitrary payload; the counter may also be written by another agent with
// the same protocol (KVM's pvclock and steal-time version fields).
// Writers are serialised by the caller.  Payload loads and stores inside
// the sections are `atomic monotonic` (a racing plain access would be a
// data race); the fences follow Boehm §5:
//   writer: counter+1 (relaxed); release fence; payload stores; counter+1
//           (release store)
//   reader: s = counter (acquire; spins while odd); payload loads; acquire
//           fence; counter (relaxed) != s -> retry
// A payload store the reader observes comes after the writer's release
// fence, so the reader's acquire fence synchronises with it and the re-read
// sees the odd count (or a later one).  Write O(1); a read retries only
// while a writer publishes.
//
//   mcs_lock(lock, node)              mcs_unlock(lock, node)
//   seq_write_begin(seq)              seq_write_end(seq)
//   seq_read_begin(seq) -> s          seq_read_retry(seq, s) -> i1 (retry)
//     do { s = seq_read_begin(seq); <payload loads> }
//     while (seq_read_retry(seq, s))
module {
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()

  func.func @mcs_lock(%lock: !llvm.ptr, %node: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    llvm.call @preempt_disable() : () -> ()
    layout.store %null, %node, @mcs_node::@next : !llvm.ptr, !llvm.ptr
    layout.store %c1, %node, @mcs_node::@locked : i64, !llvm.ptr
    // The exchange publishes the initialised node to the successor.
    %prev = llvm.atomicrmw xchg %lock, %node acq_rel : !llvm.ptr, !llvm.ptr
    %queued = llvm.icmp "ne" %prev, %null : !llvm.ptr
    scf.if %queued {
      layout.store %node, %prev, @mcs_node::@next atomic release : !llvm.ptr, !llvm.ptr
      scf.while : () -> () {
        %l = layout.load %node, @mcs_node::@locked atomic acquire : !llvm.ptr -> i64
        %held = arith.cmpi ne, %l, %c0 : i64
        scf.condition(%held)
      } do {
        native.pause
        scf.yield
      }
    }
    return
  }

  func.func @mcs_unlock(%lock: !llvm.ptr, %node: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n0 = layout.load %node, @mcs_node::@next atomic acquire : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %n0, %null : !llvm.ptr
    // No successor visible: try to empty the queue.
    %done = scf.if %none -> (i1) {
      %pair = llvm.cmpxchg %lock, %node, %null acq_rel acquire : !llvm.ptr, !llvm.ptr
      %won = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
      scf.yield %won : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    scf.if %done {
    } else {
      // A successor swapped the tail; wait until it has linked itself in.
      %next = scf.while : () -> !llvm.ptr {
        %n = layout.load %node, @mcs_node::@next atomic acquire : !llvm.ptr -> !llvm.ptr
        %missing = llvm.icmp "eq" %n, %null : !llvm.ptr
        scf.condition(%missing) %n : !llvm.ptr
      } do {
      ^bb0(%u: !llvm.ptr):
        native.pause
        scf.yield
      }
      layout.store %c0, %next, @mcs_node::@locked atomic release : i64, !llvm.ptr
    }
    llvm.call @preempt_enable() : () -> ()
    return
  }

  func.func @seq_write_begin(%seq: !llvm.ptr) {
    %c1 = arith.constant 1 : i32
    %v = llvm.load %seq atomic monotonic {alignment = 4 : i64} : !llvm.ptr -> i32
    %n = arith.addi %v, %c1 : i32
    llvm.store %n, %seq atomic monotonic {alignment = 4 : i64} : i32, !llvm.ptr
    // Release after the odd store: the payload stores stay behind it.
    llvm.fence release
    return
  }

  func.func @seq_write_end(%seq: !llvm.ptr) {
    %c1 = arith.constant 1 : i32
    %v = llvm.load %seq atomic monotonic {alignment = 4 : i64} : !llvm.ptr -> i32
    %n = arith.addi %v, %c1 : i32
    llvm.store %n, %seq atomic release {alignment = 4 : i64} : i32, !llvm.ptr
    return
  }

  // The even counter value a read section starts from (waits out a write
  // in progress).
  func.func @seq_read_begin(%seq: !llvm.ptr) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %s = scf.while : () -> i32 {
      %v = llvm.load %seq atomic acquire {alignment = 4 : i64} : !llvm.ptr -> i32
      %o = arith.andi %v, %c1 : i32
      %odd = arith.cmpi ne, %o, %c0 : i32
      scf.condition(%odd) %v : i32
    } do {
    ^bb0(%u: i32):
      native.pause
      scf.yield
    }
    return %s : i32
  }

  // True when a write overlapped the section begun at `start`.
  func.func @seq_read_retry(%seq: !llvm.ptr, %start: i32) -> i1 {
    // Acquire before the re-read: the payload loads stay ahead of it.
    llvm.fence acquire
    %v = llvm.load %seq atomic monotonic {alignment = 4 : i64} : !llvm.ptr -> i32
    %moved = arith.cmpi ne, %v, %start : i32
    return %moved : i1
  }
}
