// Reclamation tests (sync/hazard.mlir, sync/rcu.mlir).
//
// test_hp_stalled_reader: a reader protects object X with a hazard
// pointer and then stalls for 50 ms; meanwhile X is unlinked and retired
// together with 100 other objects on one CPU.  Reclamation must free the
// 100 at once (a QSBR grace period would wait for the stalled reader) and
// keep X; once the reader releases its record, X is freed too.
// test_hp_clear: a task protects X through sync.protect, unlinks and
// retires it (sync.retire): a scan keeps X; after sync.clear of the slot,
// with the record still held, the next scan frees it.
// test_rcu_percpu_callbacks: a task pinned to every CPU queues 50 call_rcu
// callbacks on its CPU's list; all of them run, each exactly once, within
// 2 s.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal @src(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @freed(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @xfreed(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @src2(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @runs(0 : i64) {alignment = 8 : i64} : i64
  // Wait objects: 0 protected, 1 release.
  llvm.mlir.global internal @objs(dense<0> : tensor<8xi64>) {alignment = 16 : i64} : !llvm.array<8 x i64>
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @hp_acquire() -> !llvm.ptr
  llvm.func @hp_protect(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @hp_release(!llvm.ptr)
  llvm.func @hp_retire(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @hp_reclaim() -> i64
  llvm.func @call_rcu(!llvm.ptr, !llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @monotonic_ns() -> i64
  func.func private @t_expect(i64, i1, i64) -> i64

  func.func private @obj(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @objs : !llvm.ptr
    %c4 = arith.constant 4 : i64
    %o = arith.muli %i, %c4 : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  // Release function: counts, frees; X (tag 1 in its second word) apart.
  func.func private @obj_free(%o: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %tp = llvm.getelementptr %o[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %tag = llvm.load %tp : !llvm.ptr -> i64
    %isx = arith.cmpi eq, %tag, %c1 : i64
    %g = llvm.mlir.addressof @freed : !llvm.ptr
    %x = llvm.mlir.addressof @xfreed : !llvm.ptr
    %which = arith.select %isx, %x, %g : !llvm.ptr
    %old = llvm.atomicrmw add %which, %c1 seq_cst : !llvm.ptr, i64
    llvm.call @free(%o) : (!llvm.ptr) -> ()
    return
  }

  func.func private @reader(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %rec = llvm.call @hp_acquire() : () -> !llvm.ptr
    %sg = llvm.mlir.addressof @src : !llvm.ptr
    %p = llvm.call @hp_protect(%rec, %c0, %sg) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %o0 = func.call @obj(%c0) : (i64) -> !llvm.ptr
    work.wake %o0, %c0
    // Stalled with the hazard held until the driver says so.
    %o1 = func.call @obj(%c1) : (i64) -> !llvm.ptr
    %v = work.wait %o1
    llvm.call @hp_release(%rec) : (!llvm.ptr) -> ()
    %pi = llvm.ptrtoint %p : !llvm.ptr to i64
    return %pi : i64
  }

  // Pinned to CPU 0, so every retire goes to one CPU's list.
  func.func private @hp_driver(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c100 = arith.constant 100 : i64
    %c101 = arith.constant 101 : i64
    %sz = arith.constant 64 : i64
    %fg = llvm.mlir.addressof @freed : !llvm.ptr
    %xg = llvm.mlir.addressof @xfreed : !llvm.ptr
    llvm.store %c0, %fg : i64, !llvm.ptr
    llvm.store %c0, %xg : i64, !llvm.ptr
    %o0 = func.call @obj(%c0) : (i64) -> !llvm.ptr
    %o1 = func.call @obj(%c1) : (i64) -> !llvm.ptr
    llvm.call @wait_init(%o0) : (!llvm.ptr) -> ()
    llvm.call @wait_init(%o1) : (!llvm.ptr) -> ()
    %x = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %xt = llvm.getelementptr %x[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c1, %xt : i64, !llvm.ptr
    %sg = llvm.mlir.addressof @src : !llvm.ptr
    llvm.store %x, %sg atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %t = work.spawn @reader(%z) batch
    %w = work.wait %o0
    // Unlink X, then retire it and 100 others here.
    llvm.store %z, %sg atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %fp = work.fn_addr @obj_free
    %fl = native.irq_save
    llvm.call @hp_retire(%x, %x, %fp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    scf.for %i = %c0 to %c100 step %c1 : i64 {
      %o = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
      llvm.call @hp_retire(%o, %o, %fp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    %r1 = llvm.call @hp_reclaim() : () -> i64
    native.irq_restore %fl
    %f1 = llvm.load %fg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %x1 = llvm.load %xg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %all = arith.cmpi eq, %f1, %c100 : i64
    %acc0 = func.call @t_expect(%c0, %all, %c1) : (i64, i1, i64) -> i64
    %kept = arith.cmpi eq, %x1, %c0 : i64
    %acc1 = func.call @t_expect(%acc0, %kept, %c2) : (i64, i1, i64) -> i64
    work.wake %o1, %c0
    %pv = work.join %t
    %xi = llvm.ptrtoint %x : !llvm.ptr to i64
    %saw = arith.cmpi eq, %pv, %xi : i64
    %acc2 = func.call @t_expect(%acc1, %saw, %c3) : (i64, i1, i64) -> i64
    %fl2 = native.irq_save
    %r2 = llvm.call @hp_reclaim() : () -> i64
    native.irq_restore %fl2
    %x2 = llvm.load %xg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %gone = arith.cmpi eq, %x2, %c1 : i64
    %acc3 = func.call @t_expect(%acc2, %gone, %c4) : (i64, i1, i64) -> i64
    return %acc3 : i64
  }

  func.func @test_hp_stalled_reader() -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = work.spawn @hp_driver(%z) interactive on %c0
    %r = work.join %t
    return %r : i64
  }

  // Pinned to CPU 0 with interrupts off around each retire and scan, so
  // the scan sees the list X went to.
  func.func private @clear_driver(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %sz = arith.constant 64 : i64
    %xg = llvm.mlir.addressof @xfreed : !llvm.ptr
    llvm.store %c0, %xg : i64, !llvm.ptr
    %x = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %xt = llvm.getelementptr %x[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c1, %xt : i64, !llvm.ptr
    %sg = llvm.mlir.addressof @src2 : !llvm.ptr
    llvm.store %x, %sg atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %rec = sync.acquire hazard
    %p = sync.protect hazard %rec[%c0], %sg
    %saw = llvm.icmp "eq" %p, %x : !llvm.ptr
    %acc0 = func.call @t_expect(%c0, %saw, %c1) : (i64, i1, i64) -> i64
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.store %z, %sg atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %fp = work.fn_addr @obj_free
    %fl = native.irq_save
    sync.retire hazard %x object %x fn %fp
    %r1 = llvm.call @hp_reclaim() : () -> i64
    native.irq_restore %fl
    %x1 = llvm.load %xg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %kept = arith.cmpi eq, %x1, %c0 : i64
    %acc1 = func.call @t_expect(%acc0, %kept, %c2) : (i64, i1, i64) -> i64
    sync.clear hazard %rec[%c0]
    %fl2 = native.irq_save
    %r2 = llvm.call @hp_reclaim() : () -> i64
    native.irq_restore %fl2
    %x2 = llvm.load %xg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    sync.release hazard %rec
    %gone = arith.cmpi eq, %x2, %c1 : i64
    %acc2 = func.call @t_expect(%acc1, %gone, %c3) : (i64, i1, i64) -> i64
    return %acc2 : i64
  }

  func.func @test_hp_clear() -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = work.spawn @clear_driver(%z) interactive on %c0
    %r = work.join %t
    return %r : i64
  }

  func.func private @count_run(%unused: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @runs : !llvm.ptr
    %o = llvm.atomicrmw add %g, %c1 seq_cst : !llvm.ptr, i64
    return
  }

  func.func private @queue50(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c50 = arith.constant 50 : i64
    %fp = work.fn_addr @count_run
    %z = llvm.mlir.zero : !llvm.ptr
    scf.for %i = %c0 to %c50 step %c1 : i64 {
      llvm.call @call_rcu(%fp, %z) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return %c0 : i64
  }

  func.func @test_rcu_percpu_callbacks() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c50 = arith.constant 50 : i64
    %g = llvm.mlir.addressof @runs : !llvm.ptr
    llvm.store %c0, %g : i64, !llvm.ptr
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %ts = llvm.alloca %n x !llvm.ptr : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %t = work.spawn @queue50(%z) batch on %i
      %p = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %p : !llvm.ptr, !llvm.ptr
    }
    scf.for %i = %c0 to %n step %c1 : i64 {
      %p = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %p : !llvm.ptr -> !llvm.ptr
      %r = work.join %t
    }
    %want = arith.muli %n, %c50 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %limit = arith.constant 2000000000 : i64
    %end = arith.addi %t0, %limit : i64
    scf.while : () -> () {
      %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %short = arith.cmpi slt, %v, %want : i64
      %intime = arith.cmpi slt, %now, %end : i64
      %go = arith.andi %short, %intime : i1
      scf.condition(%go)
    } do {
      %ms = arith.constant 1000000 : i64
      %s = llvm.call @sleep_ns(%ms) : (i64) -> i1
      scf.yield
    }
    // Every callback once: settle, then the exact count.
    %ms20 = arith.constant 20000000 : i64
    %s2 = llvm.call @sleep_ns(%ms20) : (i64) -> i1
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %ok = arith.cmpi eq, %v, %want : i64
    %r = func.call @t_expect(%c0, %ok, %c1) : (i64, i1, i64) -> i64
    return %r : i64
  }
}
