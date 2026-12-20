// Mutex and urgency donation tests (sync/mutex.mlir, sched/urgency.mlir,
// core/delegate.mlir).
//
// test_mutex_count: 8 tasks add to a counter 2000 times each under one
// mutex, sleeping every 100 additions while they hold it (so contenders
// park, and woken waiters race running tasks into handoffs); the count
// must be exact and the owner word zero afterwards (no flag left behind).
// test_mutex_donation: a batch task L locks M and then waits for its batch
// child C, which blocks on a wait object.  An interactive task U then
// blocks in mutex_lock(M): L (owner) and C (joined by L) must both carry
// the interactive weight 2048 while U waits; once C is released and L
// unlocks, L is back at its batch weight 1024 and U holds M.
// test_fc_donation: a batch task H holds a flat-combining object (fc_lock)
// and blocks; an interactive task's fc_apply on it must lend H weight
// 2048; after H's fc_unlock serves the request, H is back at 1024.
module {
  llvm.mlir.global internal @mtx(dense<0> : tensor<8xi64>) {alignment = 16 : i64} : !llvm.array<8 x i64>
  llvm.mlir.global internal @counter(0 : i64) {alignment = 8 : i64} : i64
  // Wait objects: 0 C's release, 1 L locked, 2 L done, 3 H holds, 4 H go.
  llvm.mlir.global internal @objs(dense<0> : tensor<20xi64>) {alignment = 16 : i64} : !llvm.array<20 x i64>
  // Task handles: 0 L, 1 C, 2 H.
  llvm.mlir.global internal @tasks(dense<0> : tensor<3xi64>) {alignment = 8 : i64} : !llvm.array<3 x i64>
  llvm.mlir.global internal @fcobj(dense<0> : tensor<16xi64>) {alignment = 16 : i64} : !llvm.array<16 x i64>
  llvm.func @mutex_lock(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @mutex_unlock(!llvm.ptr)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @sched_current() -> !llvm.ptr
  llvm.func @sched_urgency(!llvm.ptr) -> i64
  llvm.func @fc_init(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
  llvm.func @fc_lock(!llvm.ptr)
  llvm.func @fc_unlock(!llvm.ptr)
  llvm.func @fc_apply(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  // An all-zero @mutex is unlocked.
  func.func private @zero_mutex(%m: !llvm.ptr) {
    %c0 = arith.constant 0 : i8
    %sz = layout.size @mutex
    %r = llvm.call @memset(%m, %c0, %sz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    return
  }

  func.func private @obj(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @objs : !llvm.ptr
    %c4 = arith.constant 4 : i64
    %o = arith.muli %i, %c4 : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @task_slot(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @tasks : !llvm.ptr
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @weight_of(%i: i64) -> i64 {
    %p = func.call @task_slot(%i) : (i64) -> !llvm.ptr
    %t = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    // Effective urgency: a blocked task's loan is applied to its @weight
    // only when it is next queued (sched/urgency.mlir).
    %w = llvm.call @sched_urgency(%t) : (!llvm.ptr) -> i64
    return %w : i64
  }
  func.func private @me_into(%i: i64) {
    %t = llvm.call @sched_current() : () -> !llvm.ptr
    %p = func.call @task_slot(%i) : (i64) -> !llvm.ptr
    llvm.store %t, %p atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    return
  }

  func.func private @adder(%m: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c100 = arith.constant 100 : i64
    %n = arith.constant 2000 : i64
    %g = llvm.mlir.addressof @counter : !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      llvm.call @mutex_lock(%m) : (!llvm.ptr) -> ()
      %v = llvm.load %g : !llvm.ptr -> i64
      %r = arith.remui %i, %c100 : i64
      %nap = arith.cmpi eq, %r, %c0 : i64
      scf.if %nap {
        %us = arith.constant 100000 : i64
        %s = llvm.call @sleep_ns(%us) : (i64) -> i1
      }
      %v1 = arith.addi %v, %c1 : i64
      llvm.store %v1, %g : i64, !llvm.ptr
      llvm.call @mutex_unlock(%m) : (!llvm.ptr) -> ()
    }
    return %c0 : i64
  }

  func.func @test_mutex_count() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %m = llvm.mlir.addressof @mtx : !llvm.ptr
    func.call @zero_mutex(%m) : (!llvm.ptr) -> ()
    %g = llvm.mlir.addressof @counter : !llvm.ptr
    llvm.store %c0, %g : i64, !llvm.ptr
    %ts = llvm.alloca %c8 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %t = work.spawn @adder(%m) batch
      %p = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %p : !llvm.ptr, !llvm.ptr
    }
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %p = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %p : !llvm.ptr -> !llvm.ptr
      %r = work.join %t
    }
    %v = llvm.load %g : !llvm.ptr -> i64
    %want = arith.constant 16000 : i64
    %r0 = func.call @t_expect_eq(%c0, %v, %want, %c1) : (i64, i64, i64, i64) -> i64
    // Unowned with no flag left (WAITERS, HANDOFF, WOKEN) and no waiter.
    %op = layout.addr %m, @mutex::@owner : !llvm.ptr
    %ow = llvm.load %op atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %c2 = arith.constant 2 : i64
    %r = func.call @t_expect_eq(%r0, %ow, %c0, %c2) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // C: blocks on object 0.
  func.func private @child(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    func.call @me_into(%c1) : (i64) -> ()
    %o = func.call @obj(%c0) : (i64) -> !llvm.ptr
    %v = work.wait %o
    return %c0 : i64
  }

  // L: lock M, signal, join C, unlock, signal done.
  func.func private @owner(%m: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    func.call @me_into(%c0) : (i64) -> ()
    llvm.call @mutex_lock(%m) : (!llvm.ptr) -> ()
    %z = llvm.mlir.zero : !llvm.ptr
    %t = work.spawn @child(%z) batch
    %o1 = func.call @obj(%c1) : (i64) -> !llvm.ptr
    work.wake %o1, %c0
    %r = work.join %t
    llvm.call @mutex_unlock(%m) : (!llvm.ptr) -> ()
    %o2 = func.call @obj(%c2) : (i64) -> !llvm.ptr
    work.wake %o2, %c0
    return %c0 : i64
  }

  // U: lock M (parks behind L), unlock.
  func.func private @urgent(%m: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    llvm.call @mutex_lock(%m) : (!llvm.ptr) -> ()
    llvm.call @mutex_unlock(%m) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  func.func @test_mutex_donation() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %w2048 = arith.constant 2048 : i64
    %w1024 = arith.constant 1024 : i64
    %m = llvm.mlir.addressof @mtx : !llvm.ptr
    func.call @zero_mutex(%m) : (!llvm.ptr) -> ()
    scf.for %i = %c0 to %c3 step %c1 : i64 {
      %o = func.call @obj(%i) : (i64) -> !llvm.ptr
      llvm.call @wait_init(%o) : (!llvm.ptr) -> ()
    }
    %tl = work.spawn @owner(%m) batch
    %o1 = func.call @obj(%c1) : (i64) -> !llvm.ptr
    %a = work.wait %o1
    // Let C start and block, and L block in its join.
    %ms5 = arith.constant 5000000 : i64
    %s0 = llvm.call @sleep_ns(%ms5) : (i64) -> i1
    %wl0 = func.call @weight_of(%c0) : (i64) -> i64
    %acc0 = func.call @t_expect_eq(%c0, %wl0, %w1024, %c1) : (i64, i64, i64, i64) -> i64
    %tu = work.spawn @urgent(%m) interactive
    %s1 = llvm.call @sleep_ns(%ms5) : (i64) -> i1
    %wl = func.call @weight_of(%c0) : (i64) -> i64
    %wc = func.call @weight_of(%c1) : (i64) -> i64
    %acc1 = func.call @t_expect_eq(%acc0, %wl, %w2048, %c2) : (i64, i64, i64, i64) -> i64
    %acc2 = func.call @t_expect_eq(%acc1, %wc, %w2048, %c3) : (i64, i64, i64, i64) -> i64
    // Release C; L unlocks (handing M to U), then reports.
    %o0 = func.call @obj(%c0) : (i64) -> !llvm.ptr
    work.wake %o0, %c0
    %o2 = func.call @obj(%c2) : (i64) -> !llvm.ptr
    %b = work.wait %o2
    %wl2 = func.call @weight_of(%c0) : (i64) -> i64
    %acc3 = func.call @t_expect_eq(%acc2, %wl2, %w1024, %c4) : (i64, i64, i64, i64) -> i64
    %ru = work.join %tu
    %rl = work.join %tl
    %acc4 = func.call @t_expect_eq(%acc3, %ru, %c0, %c5) : (i64, i64, i64, i64) -> i64
    return %acc4 : i64
  }

  // fn(ctx, batch): every record's result := a0 + 1.
  func.func private @fc_fn(%ctx: !llvm.ptr, %batch: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %e = scf.while (%r = %batch) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %r, %z : !llvm.ptr
      scf.condition(%more) %r : !llvm.ptr
    } do {
    ^bb0(%r: !llvm.ptr):
      %c0 = arith.constant 0 : i64
      %a = layout.load %r, @fc_rec::@a[%c0] : !llvm.ptr -> i64
      %v = arith.addi %a, %c1 : i64
      layout.store %v, %r, @fc_rec::@result : i64, !llvm.ptr
      %n = layout.load %r, @fc_rec::@next : !llvm.ptr -> !llvm.ptr
      scf.yield %n : !llvm.ptr
    }
    return
  }

  // H: take the lock, report, wait for the go, unlock (serving U).
  func.func private @holder(%fc: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    func.call @me_into(%c2) : (i64) -> ()
    llvm.call @fc_lock(%fc) : (!llvm.ptr) -> ()
    %o3 = func.call @obj(%c3) : (i64) -> !llvm.ptr
    work.wake %o3, %c0
    %o4 = func.call @obj(%c4) : (i64) -> !llvm.ptr
    %v = work.wait %o4
    llvm.call @fc_unlock(%fc) : (!llvm.ptr) -> ()
    %w = func.call @weight_of(%c2) : (i64) -> i64
    return %w : i64
  }

  func.func private @requester(%fc: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %rsz = layout.size @fc_rec
    %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c41 = arith.constant 41 : i64
    layout.store %c0, %rec, @fc_rec::@op : i64, !llvm.ptr
    layout.store %c41, %rec, @fc_rec::@a[%c0] : i64, !llvm.ptr
    %r = llvm.call @fc_apply(%fc, %rec) : (!llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @test_fc_donation() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c42 = arith.constant 42 : i64
    %w2048 = arith.constant 2048 : i64
    %w1024 = arith.constant 1024 : i64
    %fc = llvm.mlir.addressof @fcobj : !llvm.ptr
    %fp = work.fn_addr @fc_fn
    %all_ops = arith.constant -1 : i64
    llvm.call @fc_init(%fc, %fp, %fc, %all_ops) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %o3 = func.call @obj(%c3) : (i64) -> !llvm.ptr
    %o4 = func.call @obj(%c4) : (i64) -> !llvm.ptr
    llvm.call @wait_init(%o3) : (!llvm.ptr) -> ()
    llvm.call @wait_init(%o4) : (!llvm.ptr) -> ()
    %th = work.spawn @holder(%fc) batch
    %a = work.wait %o3
    %tr = work.spawn @requester(%fc) interactive
    %ms5 = arith.constant 5000000 : i64
    %s = llvm.call @sleep_ns(%ms5) : (i64) -> i1
    %wh = func.call @weight_of(%c2) : (i64) -> i64
    %acc0 = func.call @t_expect_eq(%c0, %wh, %w2048, %c1) : (i64, i64, i64, i64) -> i64
    work.wake %o4, %c0
    %rr = work.join %tr
    %acc1 = func.call @t_expect_eq(%acc0, %rr, %c42, %c2) : (i64, i64, i64, i64) -> i64
    %after = work.join %th
    %acc2 = func.call @t_expect_eq(%acc1, %after, %w1024, %c3) : (i64, i64, i64, i64) -> i64
    return %acc2 : i64
  }
}
