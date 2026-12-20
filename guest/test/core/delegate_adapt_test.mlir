// Adaptive delegation tests (core/delegate.mlir: mode selection, same-owner
// calls, commuting runs, batch accounting, persistent overload).
//
// test_delegate_modes: a lone caller's 500 requests all run directly
//   (mode FC_DIRECT, 500 direct executions); then one I/O task per CPU
//   plus four more apply 1000 requests each while fn holds the object 2 us
//   per call: some task sees the mode leave FC_DIRECT (with more than one
//   CPU), the counter is exact and fn is never entered twice; a lone
//   caller's 500 requests afterwards bring the mode back to FC_DIRECT.
// test_delegate_same_owner: the fc_lock holder's own fc_apply runs at once
//   (it would otherwise wait for itself) and counts as a direct execution.
// test_delegate_commute: with ops {1} commuting, 8 requests published in
//   the order 1 1 2 1 1 3 1 1 while the test holds the lock are served by
//   fc_unlock in 5 fn calls (runs 1 1 | 2 | 1 1 | 3 | 1 1), in submission
//   order.
// test_delegate_charge: four requesters of job A (2 ms of fn work each,
//   cost 2000) and four of job B (1 ms, cost 1000) are served in one batch
//   by the test task working for job C: A and B gain at least 1 ms
//   together, A between 1.5 and 4 times B (2 by cost), and C at most a
//   quarter of what they gained (the batch's CPU time, steal excluded).
// test_delegate_overload: eight tasks applying 200 us requests for 40 ms
//   leave the object not overloaded (a burst); for 300 ms, overloaded
//   (fc_stat 4); 64 lone requests afterwards clear it.  When the 300 ms
//   run is not judged overloaded it prints "delegate: overload queue <q>
//   miss <m> mode <mode> age <ns> steal <ns>": the queue and miss EWMAs
//   (x 256), the mode and the overload stamp's age (-1: unset) read with
//   fc_stat, and the largest host steal time (KVM steal time) a vCPU
//   accrued during the run.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal @stop(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal @maxmode(0 : i64) {alignment = 64 : i64} : i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.func @fc_init(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
  llvm.func @fc_apply(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @fc_lock(!llvm.ptr)
  llvm.func @fc_unlock(!llvm.ptr)
  llvm.func @fc_stat(!llvm.ptr, i64) -> i64
  llvm.func @sched_job_new() -> !llvm.ptr
  llvm.func @sched_job_put(!llvm.ptr)
  llvm.func @sched_job_switch(!llvm.ptr) -> !llvm.ptr
  llvm.func @sched_job_stat(!llvm.ptr, i64) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @kvm_steal_ns(i64) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putc(i8)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @m_ov("delegate: overload\00")
  llvm.mlir.global internal constant @m_burst("delegate: burst ran \00")
  // Five NUL-padded 8-byte labels.
  llvm.mlir.global internal constant @m_ov_names(" queue \00 miss \00\00 mode \00\00 age \00\00\00 steal \00") : !llvm.array<40 x i8>

  func.func private @spin_us(%us: i64) {
    %k = arith.constant 1000 : i64
    %ns = arith.muli %us, %k : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %end = arith.addi %t0, %ns : i64
    scf.while : () -> () {
      %t = llvm.call @monotonic_ns() : () -> i64
      %more = arith.cmpi slt, %t, %end : i64
      scf.condition(%more)
    } do {
      native.pause
      scf.yield
    }
    return
  }

  // fn: per record counter += 1 (result: the new value), burns a0 us and
  // records its cost as a0; logs each record's op and counts calls in the
  // block; a second fn inside counts as a violation.
  func.func private @adapt_fn(%s: !llvm.ptr, %batch: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %inside = layout.addr %s, @fct_shared::@inside : !llvm.ptr
    %was = llvm.atomicrmw xchg %inside, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %clash = arith.cmpi ne, %was, %c0 : i64
    scf.if %clash {
      %vp = layout.addr %s, @fct_shared::@violations : !llvm.ptr
      %o = llvm.atomicrmw add %vp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    }
    %calls = layout.load %s, @fct_shared::@total : !llvm.ptr -> i64
    %calls1 = arith.addi %calls, %c1 : i64
    layout.store %calls1, %s, @fct_shared::@total : i64, !llvm.ptr
    %e = scf.while (%r = %batch) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %r, %null : !llvm.ptr
      scf.condition(%more) %r : !llvm.ptr
    } do {
    ^bb0(%x: !llvm.ptr):
      %c = layout.load %s, @fct_shared::@counter : !llvm.ptr -> i64
      %c2 = arith.addi %c, %c1 : i64
      layout.store %c2, %s, @fct_shared::@counter : i64, !llvm.ptr
      layout.store %c2, %x, @fc_rec::@result : i64, !llvm.ptr
      %a0 = layout.load %x, @fc_rec::@a[%c0] : !llvm.ptr -> i64
      func.call @spin_us(%a0) : (i64) -> ()
      layout.store %a0, %x, @fc_rec::@cost : i64, !llvm.ptr
      // Op log: the first 8 ops, 8 bits each, in @b_done; @d_done counts.
      %n = layout.load %s, @fct_shared::@d_done : !llvm.ptr -> i64
      %room = arith.cmpi ult, %n, %c8 : i64
      scf.if %room {
        %op = layout.load %x, @fc_rec::@op : !llvm.ptr -> i64
        %sh = arith.muli %n, %c8 : i64
        %b = arith.shli %op, %sh : i64
        %log = layout.load %s, @fct_shared::@b_done : !llvm.ptr -> i64
        %log1 = arith.ori %log, %b : i64
        layout.store %log1, %s, @fct_shared::@b_done : i64, !llvm.ptr
      }
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %s, @fct_shared::@d_done : i64, !llvm.ptr
      %nx = layout.load %x, @fc_rec::@next : !llvm.ptr -> !llvm.ptr
      scf.yield %nx : !llvm.ptr
    }
    llvm.store %c0, %inside atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // A fresh block with adapt_fn and commuting set `mask`.
  func.func private @block(%mask: i64) -> !llvm.ptr {
    %ssz = layout.size @fct_shared
    %s = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %fnp = work.fn_addr @adapt_fn
    llvm.call @fc_init(%s, %fnp, %s, %mask) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    return %s : !llvm.ptr
  }

  // One request (op, a0) on s; returns the result.
  func.func private @apply(%s: !llvm.ptr, %op: i64, %a0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %rsz = layout.size @fc_rec
    %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    layout.store %op, %rec, @fc_rec::@op : i64, !llvm.ptr
    layout.store %a0, %rec, @fc_rec::@a[%c0] : i64, !llvm.ptr
    %v = llvm.call @fc_apply(%s, %rec) : (!llvm.ptr, !llvm.ptr) -> i64
    return %v : i64
  }

  // Records on fc's publication list (stable while the lock is held).
  func.func private @pending(%fc: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %h = layout.load %fc, @fc::@head atomic acquire : !llvm.ptr -> !llvm.ptr
    %end:2 = scf.while (%r = %h, %n = %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
      %more = llvm.icmp "ne" %r, %null : !llvm.ptr
      scf.condition(%more) %r, %n : !llvm.ptr, i64
    } do {
    ^bb0(%x: !llvm.ptr, %k: i64):
      %nx = layout.load %x, @fc_rec::@next : !llvm.ptr -> !llvm.ptr
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %nx, %k1 : !llvm.ptr, i64
    }
    return %end#1 : i64
  }

  // Waits (100 us polls, at most 2 s) until fc's list holds `want` records.
  func.func private @await_pending(%fc: !llvm.ptr, %want: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %limit = arith.constant 20000 : i64
    %step = arith.constant 100000 : i64
    %k = scf.while (%i = %c0) : (i64) -> i64 {
      %have = func.call @pending(%fc) : (!llvm.ptr) -> i64
      %short = arith.cmpi ult, %have, %want : i64
      %under = arith.cmpi ult, %i, %limit : i64
      %go = arith.andi %short, %under : i1
      scf.if %go {
        %s = llvm.call @sleep_ns(%step) : (i64) -> i1
      }
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%j: i64):
      %j1 = arith.addi %j, %c1 : i64
      scf.yield %j1 : i64
    }
    %got = func.call @pending(%fc) : (!llvm.ptr) -> i64
    %ok = arith.cmpi uge, %got, %want : i64
    return %ok : i1
  }

  // 1000 requests of 2 us; notes the highest mode seen.
  func.func private @hammer(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %n = arith.constant 1000 : i64
    %mg = llvm.mlir.addressof @maxmode : !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %v = func.call @apply(%s, %c1, %c2) : (!llvm.ptr, i64, i64) -> i64
      %m = llvm.call @fc_stat(%s, %c3) : (!llvm.ptr, i64) -> i64
      %o = llvm.atomicrmw max %mg, %m monotonic : !llvm.ptr, i64
    }
    return %c0 : i64
  }

  func.func @test_delegate_modes() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c64 = arith.constant 64 : i64
    %c500 = arith.constant 500 : i64
    %c1000 = arith.constant 1000 : i64
    %all = arith.constant -1 : i64
    %s = func.call @block(%all) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c500 step %c1 : i64 {
      %v = func.call @apply(%s, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
    }
    %d1 = llvm.call @fc_stat(%s, %c2) : (!llvm.ptr, i64) -> i64
    %m1 = llvm.call @fc_stat(%s, %c3) : (!llvm.ptr, i64) -> i64
    %ok1a = arith.cmpi eq, %d1, %c500 : i64
    %ok1b = arith.cmpi eq, %m1, %c0 : i64
    %ok1 = arith.andi %ok1a, %ok1b : i1
    %e1 = llvm.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %mg = llvm.mlir.addressof @maxmode : !llvm.ptr
    llvm.store %c0, %mg : i64, !llvm.ptr
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %k0 = arith.addi %n, %c4 : i64
    %k = arith.minui %k0, %c64 : i64
    %ts = llvm.alloca %c64 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %k step %c1 : i64 {
      %t = work.spawn @hammer(%s) io
      %p = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %p : !llvm.ptr, !llvm.ptr
    }
    scf.for %i = %c0 to %k step %c1 : i64 {
      %p = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %p : !llvm.ptr -> !llvm.ptr
      %r = work.join %t
    }
    %count = layout.load %s, @fct_shared::@counter : !llvm.ptr -> i64
    %hm = arith.muli %k, %c1000 : i64
    %want = arith.addi %hm, %c500 : i64
    %ok2 = arith.cmpi eq, %count, %want : i64
    %e2 = llvm.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    %viol = layout.load %s, @fct_shared::@violations : !llvm.ptr -> i64
    %ok3 = arith.cmpi eq, %viol, %c0 : i64
    %e3 = llvm.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    %mm = llvm.load %mg : !llvm.ptr -> i64
    %one = arith.cmpi eq, %n, %c1 : i64
    %left = arith.cmpi sge, %mm, %c1 : i64
    %ok4 = arith.ori %one, %left : i1
    %e4 = llvm.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    scf.for %i = %c0 to %c500 step %c1 : i64 {
      %v = func.call @apply(%s, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
    }
    %m5 = llvm.call @fc_stat(%s, %c3) : (!llvm.ptr, i64) -> i64
    %ok5 = arith.cmpi eq, %m5, %c0 : i64
    %e5 = llvm.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    return %e5 : i64
  }

  func.func @test_delegate_same_owner() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %all = arith.constant -1 : i64
    %s = func.call @block(%all) : (i64) -> !llvm.ptr
    llvm.call @fc_lock(%s) : (!llvm.ptr) -> ()
    %v = func.call @apply(%s, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
    %d = llvm.call @fc_stat(%s, %c2) : (!llvm.ptr, i64) -> i64
    llvm.call @fc_unlock(%s) : (!llvm.ptr) -> ()
    %ok1 = arith.cmpi eq, %v, %c1 : i64
    %e1 = llvm.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %ok2 = arith.cmpi eq, %d, %c1 : i64
    %e2 = llvm.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    return %e2 : i64
  }

  // A requester: works for @fct_req::@job (when set), then applies (op, a0).
  func.func private @requester(%q: !llvm.ptr) -> i64 {
    %z = llvm.mlir.zero : !llvm.ptr
    %s = layout.load %q, @fct_req::@s : !llvm.ptr -> !llvm.ptr
    %j = layout.load %q, @fct_req::@job : !llvm.ptr -> !llvm.ptr
    %op = layout.load %q, @fct_req::@op : !llvm.ptr -> i64
    %a0 = layout.load %q, @fct_req::@a0 : !llvm.ptr -> i64
    %has = llvm.icmp "ne" %j, %z : !llvm.ptr
    scf.if %has {
      %o = llvm.call @sched_job_switch(%j) : (!llvm.ptr) -> !llvm.ptr
    }
    %v = func.call @apply(%s, %op, %a0) : (!llvm.ptr, i64, i64) -> i64
    return %v : i64
  }

  // While the test holds the lock, starts requester i of the 8 in reqs
  // one at a time, each once the previous one's record is published.
  // Returns 0, or 1 when a record did not appear.
  func.func private @publish8(%s: !llvm.ptr, %reqs: !llvm.ptr, %ts: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %true = arith.constant true
    %qsz = layout.size @fct_req
    %bad = scf.for %i = %c0 to %c8 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %o = arith.muli %i, %qsz : i64
      %q = llvm.getelementptr %reqs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t = work.spawn @requester(%q) io
      %p = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %p : !llvm.ptr, !llvm.ptr
      %want = arith.addi %i, %c1 : i64
      %ok = func.call @await_pending(%s, %want) : (!llvm.ptr, i64) -> i1
      %late = arith.xori %ok, %true : i1
      %l = arith.extui %late : i1 to i64
      %b1 = arith.ori %b, %l : i64
      scf.yield %b1 : i64
    }
    return %bad : i64
  }

  func.func private @join8(%ts: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %p = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %p : !llvm.ptr -> !llvm.ptr
      %r = work.join %t
    }
    return
  }

  func.func @test_delegate_commute() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %s = func.call @block(%c2) : (i64) -> !llvm.ptr
    %qsz = layout.size @fct_req
    %all = arith.muli %qsz, %c8 : i64
    %reqs = llvm.call @alloc_zeroed(%all) : (i64) -> !llvm.ptr
    %ts = llvm.alloca %c8 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %o = arith.muli %i, %qsz : i64
      %q = llvm.getelementptr %reqs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %s, %q, @fct_req::@s : !llvm.ptr, !llvm.ptr
      layout.store %z, %q, @fct_req::@job : !llvm.ptr, !llvm.ptr
      %is2 = arith.cmpi eq, %i, %c2 : i64
      %is5 = arith.cmpi eq, %i, %c5 : i64
      %op0 = arith.select %is2, %c2, %c1 : i64
      %op = arith.select %is5, %c3, %op0 : i64
      layout.store %op, %q, @fct_req::@op : i64, !llvm.ptr
      layout.store %c0, %q, @fct_req::@a0 : i64, !llvm.ptr
    }
    llvm.call @fc_lock(%s) : (!llvm.ptr) -> ()
    %late = func.call @publish8(%s, %reqs, %ts) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    llvm.call @fc_unlock(%s) : (!llvm.ptr) -> ()
    func.call @join8(%ts) : (!llvm.ptr) -> ()
    %ok1 = arith.cmpi eq, %late, %c0 : i64
    %e1 = llvm.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %calls = layout.load %s, @fct_shared::@total : !llvm.ptr -> i64
    %ok2 = arith.cmpi eq, %calls, %c5 : i64
    %e2 = llvm.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    // Ops in submission order, 8 bits each from the low end.
    %log = layout.load %s, @fct_shared::@b_done : !llvm.ptr -> i64
    %want = arith.constant 72342371861397761 : i64
    %ok3 = arith.cmpi eq, %log, %want : i64
    %e3 = llvm.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    llvm.call @free(%reqs) : (!llvm.ptr) -> ()
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    return %e3 : i64
  }

  func.func @test_delegate_charge() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %us1000 = arith.constant 1000 : i64
    %us2000 = arith.constant 2000 : i64
    %all = arith.constant -1 : i64
    %s = func.call @block(%all) : (i64) -> !llvm.ptr
    %ja = llvm.call @sched_job_new() : () -> !llvm.ptr
    %jb = llvm.call @sched_job_new() : () -> !llvm.ptr
    %jc = llvm.call @sched_job_new() : () -> !llvm.ptr
    %qsz = layout.size @fct_req
    %qall = arith.muli %qsz, %c8 : i64
    %reqs = llvm.call @alloc_zeroed(%qall) : (i64) -> !llvm.ptr
    %ts = llvm.alloca %c8 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %o = arith.muli %i, %qsz : i64
      %q = llvm.getelementptr %reqs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %s, %q, @fct_req::@s : !llvm.ptr, !llvm.ptr
      %isa = arith.cmpi ult, %i, %c4 : i64
      %j = llvm.select %isa, %ja, %jb : i1, !llvm.ptr
      %us = arith.select %isa, %us2000, %us1000 : i64
      layout.store %j, %q, @fct_req::@job : !llvm.ptr, !llvm.ptr
      layout.store %c1, %q, @fct_req::@op : i64, !llvm.ptr
      layout.store %us, %q, @fct_req::@a0 : i64, !llvm.ptr
    }
    %prev = llvm.call @sched_job_switch(%jc) : (!llvm.ptr) -> !llvm.ptr
    llvm.call @fc_lock(%s) : (!llvm.ptr) -> ()
    %late = func.call @publish8(%s, %reqs, %ts) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %a0 = llvm.call @sched_job_stat(%ja, %c0) : (!llvm.ptr, i64) -> i64
    %b0 = llvm.call @sched_job_stat(%jb, %c0) : (!llvm.ptr, i64) -> i64
    %k0 = llvm.call @sched_job_stat(%jc, %c0) : (!llvm.ptr, i64) -> i64
    llvm.call @fc_unlock(%s) : (!llvm.ptr) -> ()
    func.call @join8(%ts) : (!llvm.ptr) -> ()
    %back = llvm.call @sched_job_switch(%prev) : (!llvm.ptr) -> !llvm.ptr
    %a1 = llvm.call @sched_job_stat(%ja, %c0) : (!llvm.ptr, i64) -> i64
    %b1 = llvm.call @sched_job_stat(%jb, %c0) : (!llvm.ptr, i64) -> i64
    %k1 = llvm.call @sched_job_stat(%jc, %c0) : (!llvm.ptr, i64) -> i64
    %da = arith.subi %a1, %a0 : i64
    %db = arith.subi %b1, %b0 : i64
    %dc = arith.subi %k1, %k0 : i64
    %ok1 = arith.cmpi eq, %late, %c0 : i64
    %e1 = llvm.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    // Relative shares: host steal time is not CPU time, so the batch may
    // count less than its 12 ms of wall time.  A gets about twice B's.
    %ms1 = arith.constant 1000000 : i64
    %dab = arith.addi %da, %db : i64
    %ok2a = arith.cmpi sge, %dab, %ms1 : i64
    %db3 = arith.muli %db, %c3 : i64
    %da2 = arith.muli %da, %c2 : i64
    %db4 = arith.muli %db, %c4 : i64
    %ok2b = arith.cmpi sge, %da2, %db3 : i64
    %ok2c = arith.cmpi sle, %da, %db4 : i64
    %ok2ab = arith.andi %ok2a, %ok2b : i1
    %ok2 = arith.andi %ok2ab, %ok2c : i1
    %e2 = llvm.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    %q = arith.divsi %dab, %c4 : i64
    %ok3 = arith.cmpi sle, %dc, %q : i64
    %e3 = llvm.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    llvm.call @sched_job_put(%ja) : (!llvm.ptr) -> ()
    llvm.call @sched_job_put(%jb) : (!llvm.ptr) -> ()
    llvm.call @sched_job_put(%jc) : (!llvm.ptr) -> ()
    llvm.call @free(%reqs) : (!llvm.ptr) -> ()
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    return %e3 : i64
  }

  // 200 us requests until @stop.
  func.func private @loader(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %us = arith.constant 200 : i64
    %g = llvm.mlir.addressof @stop : !llvm.ptr
    scf.while : () -> () {
      %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %run = arith.cmpi eq, %v, %c0 : i64
      scf.condition(%run)
    } do {
      %r = func.call @apply(%s, %c1, %us) : (!llvm.ptr, i64, i64) -> i64
      scf.yield
    }
    return %c0 : i64
  }

  func.func private @put_signed(%v: i64) {
    %c0 = arith.constant 0 : i64
    %neg = arith.cmpi slt, %v, %c0 : i64
    scf.if %neg {
      %minus = arith.constant 45 : i8
      llvm.call @putc(%minus) : (i8) -> ()
    }
    %a = arith.subi %c0, %v : i64
    %m = arith.select %neg, %a, %v : i64
    llvm.call @putu64(%m) : (i64) -> ()
    return
  }

  // Every vCPU's KVM steal time into out[cpu] (-1 without it).
  func.func private @steal_all(%out: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %v = llvm.call @kvm_steal_ns(%i) : (i64) -> i64
      %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %p : i64, !llvm.ptr
    }
    return
  }

  // Runs 8 loaders for `ns`; returns fc_stat 4 read just before the stop.
  // diag gets the queue and miss EWMAs, the mode, the overload stamp's age
  // (-1 unset) at that moment and the largest vCPU steal time meanwhile.
  func.func private @load_for(%s: !llvm.ptr, %ns: i64, %diag: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %neg = arith.constant -1 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %nc0 = llvm.load %cg : !llvm.ptr -> i64
    %nc = arith.minui %nc0, %c64 : i64
    %st0 = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
    %st1 = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
    func.call @steal_all(%st0, %nc) : (!llvm.ptr, i64) -> ()
    %g = llvm.mlir.addressof @stop : !llvm.ptr
    llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %ts = llvm.alloca %c8 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %t = work.spawn @loader(%s) io
      %p = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %p : !llvm.ptr, !llvm.ptr
    }
    %sl = llvm.call @sleep_ns(%ns) : (i64) -> i1
    %o = llvm.call @fc_stat(%s, %c4) : (!llvm.ptr, i64) -> i64
    %q = layout.load %s, @fc::@queue atomic monotonic : !llvm.ptr -> i64
    %m = layout.load %s, @fc::@miss atomic monotonic : !llvm.ptr -> i64
    %c3 = arith.constant 3 : i64
    %md = llvm.call @fc_stat(%s, %c3) : (!llvm.ptr, i64) -> i64
    %os = layout.load %s, @fc::@over_since atomic monotonic : !llvm.ptr -> i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %age0 = arith.subi %now, %os : i64
    %unset = arith.cmpi eq, %os, %c0 : i64
    %age = arith.select %unset, %neg, %age0 : i64
    func.call @steal_all(%st1, %nc) : (!llvm.ptr, i64) -> ()
    %smax = scf.for %i = %c0 to %nc step %c1 iter_args(%mx = %neg) -> (i64) : i64 {
      %pa = llvm.getelementptr %st0[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pb = llvm.getelementptr %st1[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %a = llvm.load %pa : !llvm.ptr -> i64
      %b = llvm.load %pb : !llvm.ptr -> i64
      %known = arith.cmpi sge, %a, %c0 : i64
      %d = arith.subi %b, %a : i64
      %dk = arith.select %known, %d, %neg : i64
      %mx1 = arith.maxsi %mx, %dk : i64
      scf.yield %mx1 : i64
    }
    %vals = llvm.mlir.undef : !llvm.array<5 x i64>
    %v0 = llvm.insertvalue %q, %vals[0] : !llvm.array<5 x i64>
    %v1 = llvm.insertvalue %m, %v0[1] : !llvm.array<5 x i64>
    %v2 = llvm.insertvalue %md, %v1[2] : !llvm.array<5 x i64>
    %v3 = llvm.insertvalue %age, %v2[3] : !llvm.array<5 x i64>
    %v4 = llvm.insertvalue %smax, %v3[4] : !llvm.array<5 x i64>
    llvm.store %v4, %diag : !llvm.array<5 x i64>, !llvm.ptr
    %ran = arith.subi %now, %t0 : i64
    %d5 = llvm.getelementptr %diag[5] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %ran, %d5 : i64, !llvm.ptr
    llvm.store %c1, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    func.call @join8(%ts) : (!llvm.ptr) -> ()
    return %o : i64
  }

  func.func @test_delegate_overload() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %ms40 = arith.constant 40000000 : i64
    %ms300 = arith.constant 300000000 : i64
    %ms5 = arith.constant 5000000 : i64
    %all = arith.constant -1 : i64
    %s = func.call @block(%all) : (i64) -> !llvm.ptr
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %diag = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %burst = func.call @load_for(%s, %ms40, %diag) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %quiet = arith.cmpi eq, %burst, %c0 : i64
    %rp = llvm.getelementptr %diag[5] : (!llvm.ptr) -> !llvm.ptr, i64
    %ran = llvm.load %rp : !llvm.ptr -> i64
    %overns = layout.constant @FC_OVER_NS
    %short = arith.cmpi slt, %ran, %overns : i64
    %ok1 = arith.andi %quiet, %short : i1
    scf.if %ok1 {
    } else {
      %lb = llvm.mlir.addressof @m_burst : !llvm.ptr
      llvm.call @puts(%lb) : (!llvm.ptr) -> ()
      llvm.call @putu64(%ran) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
    }
    %e1 = llvm.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    scf.for %i = %c0 to %c64 step %c1 : i64 {
      %v = func.call @apply(%s, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
    }
    %sl = llvm.call @sleep_ns(%ms5) : (i64) -> i1
    %held = func.call @load_for(%s, %ms300, %diag) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %okr = arith.cmpi eq, %held, %c1 : i64
    scf.if %okr {
    } else {
      %lbl = llvm.mlir.addressof @m_ov : !llvm.ptr
      llvm.call @puts(%lbl) : (!llvm.ptr) -> ()
      scf.for %i = %c0 to %c5 step %c1 : i64 {
        %np = llvm.mlir.addressof @m_ov_names : !llvm.ptr
        %o8 = arith.constant 8 : i64
        %off = arith.muli %i, %o8 : i64
        %name = llvm.getelementptr %np[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @puts(%name) : (!llvm.ptr) -> ()
        %vp = llvm.getelementptr %diag[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %vp : !llvm.ptr -> i64
        func.call @put_signed(%v) : (i64) -> ()
      }
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
    }
    %e2 = llvm.call @t_expect(%e1, %okr, %c2) : (i64, i1, i64) -> i64
    scf.for %i = %c0 to %c64 step %c1 : i64 {
      %v = func.call @apply(%s, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
    }
    %after = llvm.call @fc_stat(%s, %c4) : (!llvm.ptr, i64) -> i64
    %ok3 = arith.cmpi eq, %after, %c0 : i64
    %e3 = llvm.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    return %e3 : i64
  }
}
