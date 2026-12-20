// Flat-combining tests (core/delegate.mlir).
//
// test_delegate_counter: one I/O task per CPU, each running 2000
//   fc_apply(op 1, a0 1) on one shared object whose fn adds a0 to a counter
//   and returns the new value.  The final counter must be tasks * 2000, the
//   returned values a permutation of [1, total] (bitmap), fn never entered
//   twice at once nor without the lock, and with more than one CPU at least
//   one pass must have served several records (passes < served).
// test_delegate_order: the test task holds fc_lock while it spawns 8
//   tasks one at a time, each spawned only after the previous one's record
//   is on the publication list; fc_unlock must then serve all 8 in one fn
//   call in submission order (fn logs the ops; result = 100 + position).
// test_delegate_lock: while the test task holds fc_lock, task B's fc_apply
//   and task C's fc_lock stay blocked; fc_unlock serves B and hands the
//   lock to C (the lock word never drops to 0); task D's fc_apply then
//   blocks until C's fc_unlock serves it.
//
// Blocks (guest/layout/delegate_test.mlir): @fct_shared for the counter
// and lock tests, @fct_order for the order test.  Both start with their
// @fc, so the block is passed as the flat-combining object.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sched_spawn(!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
  llvm.func @sched_join(!llvm.ptr) -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_block(!llvm.ptr) -> i64
  llvm.func @wait_wake(!llvm.ptr, i64)
  llvm.func @fc_init(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
  llvm.func @fc_apply(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @fc_lock(!llvm.ptr)
  llvm.func @fc_unlock(!llvm.ptr)
  llvm.func @fc_stat(!llvm.ptr, i64) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64


  // First failure wins: err, or code when err is still 0 and bad holds.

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

  // Polls every 100 us, for at most 2 s, until fc's list holds `want`
  // records; false on timeout.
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

  // fn for S: counter += a0, result = counter, per record in order.
  // Counts a violation when another fn call is inside or the lock is free.
  func.func private @count_fn(%s: !llvm.ptr, %batch: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %inside = layout.addr %s, @fct_shared::@inside : !llvm.ptr
    %was = llvm.atomicrmw xchg %inside, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %lk = layout.load %s, @fc::@lock atomic monotonic : !llvm.ptr -> i64
    %clash = arith.cmpi ne, %was, %c0 : i64
    %free = arith.cmpi eq, %lk, %c0 : i64
    %bad = arith.ori %clash, %free : i1
    scf.if %bad {
      %vp = layout.addr %s, @fct_shared::@violations : !llvm.ptr
      %old = llvm.atomicrmw add %vp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    }
    %cp = layout.addr %s, @fct_shared::@counter : !llvm.ptr
    %c = llvm.load %cp : !llvm.ptr -> i64
    %end:2 = scf.while (%r = %batch, %acc = %c) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
      %more = llvm.icmp "ne" %r, %null : !llvm.ptr
      scf.condition(%more) %r, %acc : !llvm.ptr, i64
    } do {
    ^bb0(%x: !llvm.ptr, %a: i64):
      %ap = layout.addr %x, @fc_rec::@a : !llvm.ptr
      %a0 = llvm.load %ap : !llvm.ptr -> i64
      %a1 = arith.addi %a, %a0 : i64
      %rp = layout.addr %x, @fc_rec::@result : !llvm.ptr
      llvm.store %a1, %rp : i64, !llvm.ptr
      %nx = layout.load %x, @fc_rec::@next : !llvm.ptr -> !llvm.ptr
      scf.yield %nx, %a1 : !llvm.ptr, i64
    }
    llvm.store %end#1, %cp : i64, !llvm.ptr
    // Hold the combiner role for 2 us per pass so that the other tasks
    // (on other CPUs, or preempted onto this one) publish meanwhile and
    // passes serve several records.
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %hold = arith.constant 2000 : i64
    scf.while : () -> () {
      %t = llvm.call @monotonic_ns() : () -> i64
      %el = arith.subi %t, %t0 : i64
      %wait = arith.cmpi ult, %el, %hold : i64
      scf.condition(%wait)
    } do {
      native.pause
      scf.yield
    }
    llvm.store %c0, %inside atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // 2000 increments; returns the number of out-of-range or repeated
  // results.
  func.func private @counter_task(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %c2000 = arith.constant 2000 : i64
    %rsz = layout.size @fc_rec
    %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %bmp = layout.addr %s, @fct_shared::@bitmap : !llvm.ptr
    %bm = llvm.load %bmp : !llvm.ptr -> !llvm.ptr
    %tp = layout.addr %s, @fct_shared::@total : !llvm.ptr
    %total = llvm.load %tp : !llvm.ptr -> i64
    %opp = layout.addr %rec, @fc_rec::@op : !llvm.ptr
    %ap = layout.addr %rec, @fc_rec::@a : !llvm.ptr
    %errs = scf.for %i = %c0 to %c2000 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      llvm.store %c1, %opp : i64, !llvm.ptr
      llvm.store %c1, %ap : i64, !llvm.ptr
      %v = llvm.call @fc_apply(%s, %rec) : (!llvm.ptr, !llvm.ptr) -> i64
      %lo = arith.cmpi sge, %v, %c1 : i64
      %hi = arith.cmpi sle, %v, %total : i64
      %in = arith.andi %lo, %hi : i1
      %b = scf.if %in -> (i64) {
        %idx = arith.subi %v, %c1 : i64
        %wi = arith.shrui %idx, %c6 : i64
        %bi = arith.andi %idx, %c63 : i64
        %bit = arith.shli %c1, %bi : i64
        %wp = llvm.getelementptr %bm[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %old = llvm.atomicrmw _or %wp, %bit acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
        %seen = arith.andi %old, %bit : i64
        %dup = arith.cmpi ne, %seen, %c0 : i64
        %d = arith.extui %dup : i1 to i64
        scf.yield %d : i64
      } else {
        scf.yield %c1 : i64
      }
      %e1 = arith.addi %e, %b : i64
      scf.yield %e1 : i64
    }
    return %errs : i64
  }

  func.func @test_delegate_counter() -> i64 {
    %tt = arith.constant true
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c63 = arith.constant 63 : i64
    %c2000 = arith.constant 2000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %total = arith.muli %n, %c2000 : i64
    %t63 = arith.addi %total, %c63 : i64
    %words = arith.shrui %t63, %c6 : i64
    %bmbytes = arith.muli %words, %c8 : i64
    %tbbytes = arith.muli %n, %c8 : i64
    %ssz = layout.size @fct_shared
    %s = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %bm = llvm.call @alloc_zeroed(%bmbytes) : (i64) -> !llvm.ptr
    %tb = llvm.call @alloc(%tbbytes) : (i64) -> !llvm.ptr
    %sok = llvm.icmp "ne" %s, %null : !llvm.ptr
    %bok = llvm.icmp "ne" %bm, %null : !llvm.ptr
    %tok = llvm.icmp "ne" %tb, %null : !llvm.ptr
    %sb = arith.andi %sok, %bok : i1
    %all = arith.andi %sb, %tok : i1
    %res = scf.if %all -> (i64) {
      %fnp = work.fn_addr @count_fn
      %all_ops1 = arith.constant -1 : i64
      llvm.call @fc_init(%s, %fnp, %s, %all_ops1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      %bmp = layout.addr %s, @fct_shared::@bitmap : !llvm.ptr
      llvm.store %bm, %bmp : !llvm.ptr, !llvm.ptr
      %tp = layout.addr %s, @fct_shared::@total : !llvm.ptr
      llvm.store %total, %tp : i64, !llvm.ptr
      %tfp = work.fn_addr @counter_task
      %io = arith.constant 1 : i32
      scf.for %i = %c0 to %n step %c1 : i64 {
        %t = llvm.call @sched_spawn(%tfp, %s, %io) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
        %slot = llvm.getelementptr %tb[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %t, %slot : !llvm.ptr, !llvm.ptr
      }
      %errs = scf.for %i = %c0 to %n step %c1 iter_args(%e = %c0) -> (i64) : i64 {
        %slot = llvm.getelementptr %tb[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %t = llvm.load %slot : !llvm.ptr -> !llvm.ptr
        %r = llvm.call @sched_join(%t) : (!llvm.ptr) -> i64
        %e1 = arith.addi %e, %r : i64
        scf.yield %e1 : i64
      }
      %cp = layout.addr %s, @fct_shared::@counter : !llvm.ptr
      %count = llvm.load %cp : !llvm.ptr -> i64
      %missing = scf.for %v = %c0 to %total step %c1 iter_args(%m = %c0) -> (i64) : i64 {
        %wi = arith.shrui %v, %c6 : i64
        %bi = arith.andi %v, %c63 : i64
        %wp = llvm.getelementptr %bm[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %word = llvm.load %wp : !llvm.ptr -> i64
        %sh = arith.shrui %word, %bi : i64
        %bit = arith.andi %sh, %c1 : i64
        %absent = arith.xori %bit, %c1 : i64
        %m1 = arith.addi %m, %absent : i64
        scf.yield %m1 : i64
      }
      %passes = llvm.call @fc_stat(%s, %c0) : (!llvm.ptr, i64) -> i64
      %served = llvm.call @fc_stat(%s, %c1) : (!llvm.ptr, i64) -> i64
      %vp = layout.addr %s, @fct_shared::@violations : !llvm.ptr
      %viol = llvm.load %vp : !llvm.ptr -> i64
      %lk = layout.load %s, @fc::@lock atomic acquire : !llvm.ptr -> i64
      %b2 = arith.cmpi ne, %errs, %c0 : i64
      %b2.ok = arith.xori %b2, %tt : i1
      %e2 = llvm.call @t_expect(%c0, %b2.ok, %c2) : (i64, i1, i64) -> i64
      %b3 = arith.cmpi ne, %count, %total : i64
      %c3 = arith.constant 3 : i64
      %b3.ok = arith.xori %b3, %tt : i1
      %e3 = llvm.call @t_expect(%e2, %b3.ok, %c3) : (i64, i1, i64) -> i64
      %b4 = arith.cmpi ne, %missing, %c0 : i64
      %c4 = arith.constant 4 : i64
      %b4.ok = arith.xori %b4, %tt : i1
      %e4 = llvm.call @t_expect(%e3, %b4.ok, %c4) : (i64, i1, i64) -> i64
      %b5 = arith.cmpi ne, %served, %total : i64
      %c5 = arith.constant 5 : i64
      %b5.ok = arith.xori %b5, %tt : i1
      %e5 = llvm.call @t_expect(%e4, %b5.ok, %c5) : (i64, i1, i64) -> i64
      %multi = arith.cmpi ugt, %n, %c1 : i64
      %nobatch = arith.cmpi uge, %passes, %served : i64
      %b6 = arith.andi %multi, %nobatch : i1
      %b6.ok = arith.xori %b6, %tt : i1
      %e6 = llvm.call @t_expect(%e5, %b6.ok, %c6) : (i64, i1, i64) -> i64
      %b7 = arith.cmpi ne, %viol, %c0 : i64
      %c7 = arith.constant 7 : i64
      %b7.ok = arith.xori %b7, %tt : i1
      %e7 = llvm.call @t_expect(%e6, %b7.ok, %c7) : (i64, i1, i64) -> i64
      %b8 = arith.cmpi ne, %lk, %c0 : i64
      %b8.ok = arith.xori %b8, %tt : i1
      %e8 = llvm.call @t_expect(%e7, %b8.ok, %c8) : (i64, i1, i64) -> i64
      scf.yield %e8 : i64
    } else {
      scf.yield %c1 : i64
    }
    scf.if %sok {
      llvm.call @free(%s) : (!llvm.ptr) -> ()
    }
    scf.if %bok {
      llvm.call @free(%bm) : (!llvm.ptr) -> ()
    }
    scf.if %tok {
      llvm.call @free(%tb) : (!llvm.ptr) -> ()
    }
    return %res : i64
  }

  // fn for the order block: log[len] = op, result = 100 + len, len += 1
  // per record; counts calls.
  func.func private @order_fn(%s: !llvm.ptr, %batch: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c100 = arith.constant 100 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %callp = layout.addr %s, @fct_order::@calls : !llvm.ptr
    %calls = llvm.load %callp : !llvm.ptr -> i64
    %calls1 = arith.addi %calls, %c1 : i64
    llvm.store %calls1, %callp : i64, !llvm.ptr
    %lenp = layout.addr %s, @fct_order::@len : !llvm.ptr
    %len0 = llvm.load %lenp : !llvm.ptr -> i64
    %end:2 = scf.while (%r = %batch, %len = %len0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
      %more = llvm.icmp "ne" %r, %null : !llvm.ptr
      scf.condition(%more) %r, %len : !llvm.ptr, i64
    } do {
    ^bb0(%x: !llvm.ptr, %pos: i64):
      %room = arith.cmpi ult, %pos, %c8 : i64
      scf.if %room {
        %op = layout.load %x, @fc_rec::@op : !llvm.ptr -> i64
        %lp = layout.addr %s, @fct_order::@log[%pos] : !llvm.ptr
        llvm.store %op, %lp : i64, !llvm.ptr
      }
      %v = arith.addi %pos, %c100 : i64
      %rp = layout.addr %x, @fc_rec::@result : !llvm.ptr
      llvm.store %v, %rp : i64, !llvm.ptr
      %nx = layout.load %x, @fc_rec::@next : !llvm.ptr -> !llvm.ptr
      %pos1 = arith.addi %pos, %c1 : i64
      scf.yield %nx, %pos1 : !llvm.ptr, i64
    }
    llvm.store %end#1, %lenp : i64, !llvm.ptr
    return
  }

  // arg = {order block, index}: applies op = index; returns the result.
  func.func private @order_task(%arg: !llvm.ptr) -> i64 {
    %s = layout.load %arg, @fct_order_arg::@block : !llvm.ptr -> !llvm.ptr
    %i = layout.load %arg, @fct_order_arg::@index : !llvm.ptr -> i64
    %rsz = layout.size @fc_rec
    %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %opp = layout.addr %rec, @fc_rec::@op : !llvm.ptr
    llvm.store %i, %opp : i64, !llvm.ptr
    %ap = layout.addr %rec, @fc_rec::@a : !llvm.ptr
    llvm.store %i, %ap : i64, !llvm.ptr
    %v = llvm.call @fc_apply(%s, %rec) : (!llvm.ptr, !llvm.ptr) -> i64
    return %v : i64
  }

  func.func @test_delegate_order() -> i64 {
    %tt = arith.constant true
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c64 = arith.constant 64 : i64
    %c100 = arith.constant 100 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %osz = layout.size @fct_order
    %s = llvm.call @alloc_zeroed(%osz) : (i64) -> !llvm.ptr
    %tb = llvm.call @alloc(%c64) : (i64) -> !llvm.ptr
    %sok = llvm.icmp "ne" %s, %null : !llvm.ptr
    %tok = llvm.icmp "ne" %tb, %null : !llvm.ptr
    %all = arith.andi %sok, %tok : i1
    %res = scf.if %all -> (i64) {
      %fnp = work.fn_addr @order_fn
      %all_ops2 = arith.constant -1 : i64
      llvm.call @fc_init(%s, %fnp, %s, %all_ops2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      llvm.call @fc_lock(%s) : (!llvm.ptr) -> ()
      %tfp = work.fn_addr @order_task
      %io = arith.constant 1 : i32
      %true = arith.constant true
      %e1 = scf.for %i = %c0 to %c8 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
        %argp = layout.addr %s, @fct_order::@args[%i] : !llvm.ptr
        layout.store %s, %argp, @fct_order_arg::@block : !llvm.ptr, !llvm.ptr
        layout.store %i, %argp, @fct_order_arg::@index : i64, !llvm.ptr
        %t = llvm.call @sched_spawn(%tfp, %argp, %io) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
        %slot = llvm.getelementptr %tb[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %t, %slot : !llvm.ptr, !llvm.ptr
        %want = arith.addi %i, %c1 : i64
        %ok = func.call @await_pending(%s, %want) : (!llvm.ptr, i64) -> i1
        %late = arith.xori %ok, %true : i1
        %late.ok = arith.xori %late, %tt : i1
        %en = llvm.call @t_expect(%e, %late.ok, %c2) : (i64, i1, i64) -> i64
        scf.yield %en : i64
      }
      %pend = func.call @pending(%s) : (!llvm.ptr) -> i64
      %b3 = arith.cmpi ne, %pend, %c8 : i64
      %b3.ok = arith.xori %b3, %tt : i1
      %e3 = llvm.call @t_expect(%e1, %b3.ok, %c3) : (i64, i1, i64) -> i64
      llvm.call @fc_unlock(%s) : (!llvm.ptr) -> ()
      %e4 = scf.for %i = %c0 to %c8 step %c1 iter_args(%e = %e3) -> (i64) : i64 {
        %slot = llvm.getelementptr %tb[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %t = llvm.load %slot : !llvm.ptr -> !llvm.ptr
        %r = llvm.call @sched_join(%t) : (!llvm.ptr) -> i64
        %want = arith.addi %i, %c100 : i64
        %bad = arith.cmpi ne, %r, %want : i64
        %bad.ok = arith.xori %bad, %tt : i1
        %en = llvm.call @t_expect(%e, %bad.ok, %c4) : (i64, i1, i64) -> i64
        scf.yield %en : i64
      }
      %lenp = layout.addr %s, @fct_order::@len : !llvm.ptr
      %len = llvm.load %lenp : !llvm.ptr -> i64
      %b5 = arith.cmpi ne, %len, %c8 : i64
      %b5.ok = arith.xori %b5, %tt : i1
      %e5 = llvm.call @t_expect(%e4, %b5.ok, %c5) : (i64, i1, i64) -> i64
        %e6 = scf.for %i = %c0 to %c8 step %c1 iter_args(%e = %e5) -> (i64) : i64 {
        %lp = layout.addr %s, @fct_order::@log[%i] : !llvm.ptr
        %op = llvm.load %lp : !llvm.ptr -> i64
        %bad = arith.cmpi ne, %op, %i : i64
        %bad.ok = arith.xori %bad, %tt : i1
        %en = llvm.call @t_expect(%e, %bad.ok, %c6) : (i64, i1, i64) -> i64
        scf.yield %en : i64
      }
      %callp = layout.addr %s, @fct_order::@calls : !llvm.ptr
      %calls = llvm.load %callp : !llvm.ptr -> i64
      %b7 = arith.cmpi ne, %calls, %c1 : i64
      %b7.ok = arith.xori %b7, %tt : i1
      %e7 = llvm.call @t_expect(%e6, %b7.ok, %c7) : (i64, i1, i64) -> i64
      %passes = llvm.call @fc_stat(%s, %c0) : (!llvm.ptr, i64) -> i64
      %served = llvm.call @fc_stat(%s, %c1) : (!llvm.ptr, i64) -> i64
      %pb = arith.cmpi ne, %passes, %c1 : i64
      %sb = arith.cmpi ne, %served, %c8 : i64
      %b8 = arith.ori %pb, %sb : i1
      %b8.ok = arith.xori %b8, %tt : i1
      %e8 = llvm.call @t_expect(%e7, %b8.ok, %c8) : (i64, i1, i64) -> i64
      %lk = layout.load %s, @fc::@lock atomic acquire : !llvm.ptr -> i64
      %b9 = arith.cmpi ne, %lk, %c0 : i64
      %b9.ok = arith.xori %b9, %tt : i1
      %e9 = llvm.call @t_expect(%e8, %b9.ok, %c9) : (i64, i1, i64) -> i64
      scf.yield %e9 : i64
    } else {
      scf.yield %c1 : i64
    }
    scf.if %sok {
      llvm.call @free(%s) : (!llvm.ptr) -> ()
    }
    scf.if %tok {
      llvm.call @free(%tb) : (!llvm.ptr) -> ()
    }
    return %res : i64
  }

  // arg = {S, a0, done flag}: fc_apply(op 1, a0), then sets the flag.
  func.func private @apply_task(%arg: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %s = layout.load %arg, @fct_args::@s : !llvm.ptr -> !llvm.ptr
    %a0 = layout.load %arg, @fct_args::@a0 : !llvm.ptr -> i64
    %flag = layout.load %arg, @fct_args::@flag : !llvm.ptr -> !llvm.ptr
    %rsz = layout.size @fc_rec
    %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %opp = layout.addr %rec, @fc_rec::@op : !llvm.ptr
    llvm.store %c1, %opp : i64, !llvm.ptr
    %ap = layout.addr %rec, @fc_rec::@a : !llvm.ptr
    llvm.store %a0, %ap : i64, !llvm.ptr
    %v = llvm.call @fc_apply(%s, %rec) : (!llvm.ptr, !llvm.ptr) -> i64
    llvm.store %c1, %flag atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return %v : i64
  }

  // Task C: takes the lock, reports it, waits for the go signal, unlocks.
  func.func private @lock_task(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    llvm.call @fc_lock(%s) : (!llvm.ptr) -> ()
    %lp = layout.addr %s, @fct_shared::@c_locked : !llvm.ptr
    llvm.store %c1, %lp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %lw = layout.addr %s, @fct_shared::@c_locked_w : !llvm.ptr
    llvm.call @wait_wake(%lw, %c0) : (!llvm.ptr, i64) -> ()
    %gw = layout.addr %s, @fct_shared::@go : !llvm.ptr
    %g = llvm.call @wait_block(%gw) : (!llvm.ptr) -> i64
    llvm.call @fc_unlock(%s) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  // Fills the apply_task argument block p.
  func.func private @apply_args(%s: !llvm.ptr, %p: !llvm.ptr, %a0: i64, %flag: !llvm.ptr) -> !llvm.ptr {
    layout.store %s, %p, @fct_args::@s : !llvm.ptr, !llvm.ptr
    layout.store %a0, %p, @fct_args::@a0 : i64, !llvm.ptr
    layout.store %flag, %p, @fct_args::@flag : !llvm.ptr, !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @flag_set(%p: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %set = arith.cmpi ne, %v, %c0 : i64
    return %set : i1
  }

  func.func @test_delegate_lock() -> i64 {
    %tt = arith.constant true
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %settle = arith.constant 5000000 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %ssz = layout.size @fct_shared
    %s = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %sok = llvm.icmp "ne" %s, %null : !llvm.ptr
    %res = scf.if %sok -> (i64) {
      %fnp = work.fn_addr @count_fn
      %all_ops3 = arith.constant -1 : i64
      llvm.call @fc_init(%s, %fnp, %s, %all_ops3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      %gw = layout.addr %s, @fct_shared::@go : !llvm.ptr
      llvm.call @wait_init(%gw) : (!llvm.ptr) -> ()
      %lw = layout.addr %s, @fct_shared::@c_locked_w : !llvm.ptr
      llvm.call @wait_init(%lw) : (!llvm.ptr) -> ()
      %afp = work.fn_addr @apply_task
      %lfp = work.fn_addr @lock_task
      %io = arith.constant 1 : i32
      // The test task holds the lock.
      llvm.call @fc_lock(%s) : (!llvm.ptr) -> ()
      %lk0 = layout.load %s, @fc::@lock atomic acquire : !llvm.ptr -> i64
      %b2 = arith.cmpi eq, %lk0, %c0 : i64
      %b2.ok = arith.xori %b2, %tt : i1
      %e2 = llvm.call @t_expect(%c0, %b2.ok, %c2) : (i64, i1, i64) -> i64
      // B's fc_apply must stay blocked.
      %bap = layout.addr %s, @fct_shared::@b_args : !llvm.ptr
      %bdp = layout.addr %s, @fct_shared::@b_done : !llvm.ptr
      %bargs = func.call @apply_args(%s, %bap, %c5, %bdp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      %tb = llvm.call @sched_spawn(%afp, %bargs, %io) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
      %okb = func.call @await_pending(%s, %c1) : (!llvm.ptr, i64) -> i1
      %b3 = arith.xori %okb, %true : i1
      %b3.ok = arith.xori %b3, %tt : i1
      %e3 = llvm.call @t_expect(%e2, %b3.ok, %c3) : (i64, i1, i64) -> i64
      %z1 = llvm.call @sleep_ns(%settle) : (i64) -> i1
      %bdone1 = func.call @flag_set(%bdp) : (!llvm.ptr) -> i1
      %bdone1.ok = arith.xori %bdone1, %tt : i1
      %e4 = llvm.call @t_expect(%e3, %bdone1.ok, %c4) : (i64, i1, i64) -> i64
      // C's fc_lock must stay blocked too.
      %tc = llvm.call @sched_spawn(%lfp, %s, %io) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
      %okc = func.call @await_pending(%s, %c2) : (!llvm.ptr, i64) -> i1
      %b5 = arith.xori %okc, %true : i1
      %b5.ok = arith.xori %b5, %tt : i1
      %e5 = llvm.call @t_expect(%e4, %b5.ok, %c5) : (i64, i1, i64) -> i64
      %z2 = llvm.call @sleep_ns(%settle) : (i64) -> i1
      %clp = layout.addr %s, @fct_shared::@c_locked : !llvm.ptr
      %clocked = func.call @flag_set(%clp) : (!llvm.ptr) -> i1
      %clocked.ok = arith.xori %clocked, %tt : i1
      %e6 = llvm.call @t_expect(%e5, %clocked.ok, %c6) : (i64, i1, i64) -> i64
      %bdone2 = func.call @flag_set(%bdp) : (!llvm.ptr) -> i1
      %bdone2.ok = arith.xori %bdone2, %tt : i1
      %e6b = llvm.call @t_expect(%e6, %bdone2.ok, %c4) : (i64, i1, i64) -> i64
      // Unlock: B is served (5), the lock passes to C without a release.
      llvm.call @fc_unlock(%s) : (!llvm.ptr) -> ()
      %rb = llvm.call @sched_join(%tb) : (!llvm.ptr) -> i64
      %b7 = arith.cmpi ne, %rb, %c5 : i64
      %b7.ok = arith.xori %b7, %tt : i1
      %e7 = llvm.call @t_expect(%e6b, %b7.ok, %c7) : (i64, i1, i64) -> i64
      %g1 = llvm.call @wait_block(%lw) : (!llvm.ptr) -> i64
      %lk1 = layout.load %s, @fc::@lock atomic acquire : !llvm.ptr -> i64
      %b8 = arith.cmpi eq, %lk1, %c0 : i64
      %b8.ok = arith.xori %b8, %tt : i1
      %e8 = llvm.call @t_expect(%e7, %b8.ok, %c8) : (i64, i1, i64) -> i64
      // D's fc_apply waits for C, whose fc_unlock serves it (5 + 7).
      %dap = layout.addr %s, @fct_shared::@d_args : !llvm.ptr
      %ddp = layout.addr %s, @fct_shared::@d_done : !llvm.ptr
      %dargs = func.call @apply_args(%s, %dap, %c7, %ddp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      %td = llvm.call @sched_spawn(%afp, %dargs, %io) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
      %okd = func.call @await_pending(%s, %c1) : (!llvm.ptr, i64) -> i1
      %b9 = arith.xori %okd, %true : i1
      %b9.ok = arith.xori %b9, %tt : i1
      %e9 = llvm.call @t_expect(%e8, %b9.ok, %c9) : (i64, i1, i64) -> i64
      %z3 = llvm.call @sleep_ns(%settle) : (i64) -> i1
      %ddone = func.call @flag_set(%ddp) : (!llvm.ptr) -> i1
      %ddone.ok = arith.xori %ddone, %tt : i1
      %e10 = llvm.call @t_expect(%e9, %ddone.ok, %c10) : (i64, i1, i64) -> i64
      llvm.call @wait_wake(%gw, %c0) : (!llvm.ptr, i64) -> ()
      %rd = llvm.call @sched_join(%td) : (!llvm.ptr) -> i64
      %b11 = arith.cmpi ne, %rd, %c12 : i64
      %b11.ok = arith.xori %b11, %tt : i1
      %e11 = llvm.call @t_expect(%e10, %b11.ok, %c11) : (i64, i1, i64) -> i64
      %rc = llvm.call @sched_join(%tc) : (!llvm.ptr) -> i64
      %lk2 = layout.load %s, @fc::@lock atomic acquire : !llvm.ptr -> i64
      %b12 = arith.cmpi ne, %lk2, %c0 : i64
      %b12.ok = arith.xori %b12, %tt : i1
      %e12 = llvm.call @t_expect(%e11, %b12.ok, %c12) : (i64, i1, i64) -> i64
      %cp = layout.addr %s, @fct_shared::@counter : !llvm.ptr
      %count = llvm.load %cp : !llvm.ptr -> i64
      %b13 = arith.cmpi ne, %count, %c12 : i64
      %b13.ok = arith.xori %b13, %tt : i1
      %e13 = llvm.call @t_expect(%e12, %b13.ok, %c13) : (i64, i1, i64) -> i64
      %passes = llvm.call @fc_stat(%s, %c0) : (!llvm.ptr, i64) -> i64
      %served = llvm.call @fc_stat(%s, %c1) : (!llvm.ptr, i64) -> i64
      %pb = arith.cmpi ne, %passes, %c2 : i64
      %sb = arith.cmpi ne, %served, %c2 : i64
      %b14 = arith.ori %pb, %sb : i1
      %b14.ok = arith.xori %b14, %tt : i1
      %e14 = llvm.call @t_expect(%e13, %b14.ok, %c14) : (i64, i1, i64) -> i64
      %vp = layout.addr %s, @fct_shared::@violations : !llvm.ptr
      %viol = llvm.load %vp : !llvm.ptr -> i64
      %b15 = arith.cmpi ne, %viol, %c0 : i64
      %b15.ok = arith.xori %b15, %tt : i1
      %e15 = llvm.call @t_expect(%e14, %b15.ok, %c15) : (i64, i1, i64) -> i64
      llvm.call @free(%s) : (!llvm.ptr) -> ()
      scf.yield %e15 : i64
    } else {
      scf.yield %c1 : i64
    }
    return %res : i64
  }
}
