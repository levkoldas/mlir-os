// Ring queue tests (core/queue.mlir).
//
// test_queue_spsc: a 4-slot ring of i64 takes a batch 0..3 (put as two
//   pieces, published once), refuses one more element, counts 4, peeks 0
//   and 1 without taking them, peeks 3 at offset 3 and nothing at offset
//   4, pops 0..3 in order with one batch, is then empty; a 3-element batch
//   wraps around, its first element is skipped and the rest pops back as
//   41, 42; a capacity of 3 is refused.  Codes 12, 13: the offset peeks;
//   14: the skip.
// test_queue_spsc_stream: a producer task streams 100000 counters in
//   batches of 1..7 through a 64-slot ring; this task pops them in batches
//   of up to 5 and sees exactly 0..99999 in order.
// test_queue_mpsc: 4 slots take 0, 10, 20, 30 and refuse a fifth; four
//   pops return them in order, a fifth finds the ring empty; two more
//   pushes wrap around.
// test_queue_mpsc_stress: one producer task per other CPU (at least one)
//   pushes 20000 tagged counters into a 64-slot ring, retrying while it is
//   full; this task pops every element and sees each producer's counters
//   in order, none lost or duplicated.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @mpsc_create(i64, i64) -> !llvm.ptr
  llvm.func @mpsc_destroy(!llvm.ptr)
  llvm.func @mpsc_pop(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @mpsc_push(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @spsc_count(!llvm.ptr) -> i64
  llvm.func @spsc_create(i64, i64) -> !llvm.ptr
  llvm.func @spsc_pop_batch(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @spsc_fits(!llvm.ptr, i64) -> i1
  llvm.func @spsc_put(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @spsc_publish(!llvm.ptr, i64)
  llvm.func @spsc_peek(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @spsc_skip(!llvm.ptr, i64) -> i64
  llvm.func @sched_yield()
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64

  // All-or-nothing push of n elements as two pieces (the first one, then
  // the rest) published together: n, or -1 when they do not fit.
  func.func private @spush(%q: !llvm.ptr, %src: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %fail = arith.constant -1 : i64
    %ok = llvm.call @spsc_fits(%q, %n) : (!llvm.ptr, i64) -> i1
    %r = scf.if %ok -> (i64) {
      %some = arith.cmpi ugt, %n, %c0 : i64
      %first = arith.select %some, %c1, %c0 : i64
      %rest = arith.subi %n, %first : i64
      llvm.call @spsc_put(%q, %c0, %src, %first) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %ro = arith.muli %first, %c8 : i64
      %rp = llvm.getelementptr %src[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @spsc_put(%q, %first, %rp, %rest) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      llvm.call @spsc_publish(%q, %n) : (!llvm.ptr, i64) -> ()
      scf.yield %n : i64
    } else {
      scf.yield %fail : i64
    }
    return %r : i64
  }

  func.func @test_queue_spsc() -> i64 attributes {test.pure} {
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
    %c40 = arith.constant 40 : i64
    %neg = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %q = llvm.call @spsc_create(%c4, %c8) : (i64, i64) -> !llvm.ptr
    %in = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    %out = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      %p = llvm.getelementptr %in[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %i, %p : i64, !llvm.ptr
    }
    %n4 = func.call @spush(%q, %in, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e1 = llvm.call @t_expect_eq(%c0, %n4, %c4, %c1) : (i64, i64, i64, i64) -> i64
    %full = func.call @spush(%q, %in, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e2 = llvm.call @t_expect_eq(%e1, %full, %neg, %c2) : (i64, i64, i64, i64) -> i64
    %cnt = llvm.call @spsc_count(%q) : (!llvm.ptr) -> i64
    %e3a = llvm.call @t_expect_eq(%e2, %cnt, %c4, %c3) : (i64, i64, i64, i64) -> i64
    %pk = llvm.call @spsc_peek(%q, %c0, %out, %c2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %p1p = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %pv1 = llvm.load %p1p : !llvm.ptr -> i64
    %cnt2 = llvm.call @spsc_count(%q) : (!llvm.ptr) -> i64
    %pk2 = arith.addi %pk, %pv1 : i64
    %pk3 = arith.addi %pk2, %cnt2 : i64
    %c11 = arith.constant 11 : i64
    %c7x = arith.constant 7 : i64
    %e3b = llvm.call @t_expect_eq(%e3a, %pk3, %c7x, %c11) : (i64, i64, i64, i64) -> i64
    // Offset 3: one element, 3 (as 1 + 3 = 4); offset 4: none.
    %po = llvm.call @spsc_peek(%q, %c3, %out, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %pov = llvm.load %out : !llvm.ptr -> i64
    %pos = arith.addi %po, %pov : i64
    %c12 = arith.constant 12 : i64
    %e3c = llvm.call @t_expect_eq(%e3b, %pos, %c4, %c12) : (i64, i64, i64, i64) -> i64
    %pe = llvm.call @spsc_peek(%q, %c4, %out, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %c13 = arith.constant 13 : i64
    %e3 = llvm.call @t_expect_eq(%e3c, %pe, %c0, %c13) : (i64, i64, i64, i64) -> i64
    %m = llvm.call @spsc_pop_batch(%q, %out, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e4 = llvm.call @t_expect_eq(%e3, %m, %c4, %c4) : (i64, i64, i64, i64) -> i64
    %e5 = scf.for %i = %c0 to %c4 step %c1 iter_args(%e = %e4) -> (i64) : i64 {
      %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %en = llvm.call @t_expect_eq(%e, %v, %i, %c5) : (i64, i64, i64, i64) -> i64
      scf.yield %en : i64
    }
    %empty = llvm.call @spsc_pop_batch(%q, %out, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e6 = llvm.call @t_expect_eq(%e5, %empty, %c0, %c6) : (i64, i64, i64, i64) -> i64
    scf.for %i = %c0 to %c3 step %c1 : i64 {
      %v = arith.addi %i, %c40 : i64
      %p = llvm.getelementptr %in[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %p : i64, !llvm.ptr
    }
    %n3 = func.call @spush(%q, %in, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e7 = llvm.call @t_expect_eq(%e6, %n3, %c3, %c7) : (i64, i64, i64, i64) -> i64
    %sk = llvm.call @spsc_skip(%q, %c1) : (!llvm.ptr, i64) -> i64
    %c14 = arith.constant 14 : i64
    %e7b = llvm.call @t_expect_eq(%e7, %sk, %c1, %c14) : (i64, i64, i64, i64) -> i64
    %m3 = llvm.call @spsc_pop_batch(%q, %out, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e8 = llvm.call @t_expect_eq(%e7b, %m3, %c2, %c8) : (i64, i64, i64, i64) -> i64
    %c41 = arith.constant 41 : i64
    %e9 = scf.for %i = %c0 to %c2 step %c1 iter_args(%e = %e8) -> (i64) : i64 {
      %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %w = arith.addi %i, %c41 : i64
      %en = llvm.call @t_expect_eq(%e, %v, %w, %c9) : (i64, i64, i64, i64) -> i64
      scf.yield %en : i64
    }
    %bad = llvm.call @spsc_create(%c3, %c8) : (i64, i64) -> !llvm.ptr
    %refused = llvm.icmp "eq" %bad, %null : !llvm.ptr
    %e10 = llvm.call @t_expect(%e9, %refused, %c10) : (i64, i1, i64) -> i64
    return %e10 : i64
  }

  // Streams 0..99999 into the ring in batches of 1..7.
  func.func private @spsc_producer(%q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %total = arith.constant 100000 : i64
    %buf = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    %end = scf.while (%next = %c0) : (i64) -> i64 {
      %more = arith.cmpi ult, %next, %total : i64
      scf.condition(%more) %next : i64
    } do {
    ^bb0(%next: i64):
      %r = arith.remui %next, %c7 : i64
      %want = arith.addi %r, %c1 : i64
      %left = arith.subi %total, %next : i64
      %n = arith.minui %want, %left : i64
      scf.for %i = %c0 to %n step %c1 : i64 {
        %v = arith.addi %next, %i : i64
        %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %v, %p : i64, !llvm.ptr
      }
      %got = func.call @spush(%q, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %got, %n : i64
      scf.if %ok {
      } else {
        llvm.call @sched_yield() : () -> ()
      }
      %adv = arith.select %ok, %n, %c0 : i64
      %nn = arith.addi %next, %adv : i64
      scf.yield %nn : i64
    }
    return %c0 : i64
  }

  func.func @test_queue_spsc_stream() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %total = arith.constant 100000 : i64
    %q = llvm.call @spsc_create(%c64, %c8) : (i64, i64) -> !llvm.ptr
    %out = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    %t = work.spawn @spsc_producer(%q) batch
    %res:2 = scf.while (%next = %c0, %bad = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %next, %total : i64
      scf.condition(%more) %next, %bad : i64, i64
    } do {
    ^bb0(%next: i64, %bad: i64):
      %n = llvm.call @spsc_pop_batch(%q, %out, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %none = arith.cmpi eq, %n, %c0 : i64
      scf.if %none {
        llvm.call @sched_yield() : () -> ()
      }
      %errs = scf.for %i = %c0 to %n step %c1 iter_args(%e = %bad) -> (i64) : i64 {
        %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %p : !llvm.ptr -> i64
        %w = arith.addi %next, %i : i64
        %same = arith.cmpi eq, %v, %w : i64
        %d = arith.select %same, %c0, %c1 : i64
        %e1 = arith.addi %e, %d : i64
        scf.yield %e1 : i64
      }
      %nn = arith.addi %next, %n : i64
      scf.yield %nn, %errs : i64, i64
    }
    %j = work.join %t
    %e1 = llvm.call @t_expect_eq(%c0, %res#1, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %e2 = llvm.call @t_expect_eq(%e1, %res#0, %total, %c2) : (i64, i64, i64, i64) -> i64
    return %e2 : i64
  }

  func.func @test_queue_mpsc() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c99 = arith.constant 99 : i64
    %neg = arith.constant -1 : i64
    %q = llvm.call @mpsc_create(%c4, %c8) : (i64, i64) -> !llvm.ptr
    %in = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %e1 = scf.for %i = %c0 to %c4 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %v = arith.muli %i, %c10 : i64
      llvm.store %v, %in : i64, !llvm.ptr
      %r = llvm.call @mpsc_push(%q, %in) : (!llvm.ptr, !llvm.ptr) -> i64
      %en = llvm.call @t_expect_eq(%e, %r, %c0, %c1) : (i64, i64, i64, i64) -> i64
      scf.yield %en : i64
    }
    llvm.store %c99, %in : i64, !llvm.ptr
    %full = llvm.call @mpsc_push(%q, %in) : (!llvm.ptr, !llvm.ptr) -> i64
    %e2 = llvm.call @t_expect_eq(%e1, %full, %neg, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = scf.for %i = %c0 to %c4 step %c1 iter_args(%e = %e2) -> (i64) : i64 {
      %r = llvm.call @mpsc_pop(%q, %out) : (!llvm.ptr, !llvm.ptr) -> i64
      %ea = llvm.call @t_expect_eq(%e, %r, %c0, %c3) : (i64, i64, i64, i64) -> i64
      %v = llvm.load %out : !llvm.ptr -> i64
      %w = arith.muli %i, %c10 : i64
      %eb = llvm.call @t_expect_eq(%ea, %v, %w, %c4) : (i64, i64, i64, i64) -> i64
      scf.yield %eb : i64
    }
    %empty = llvm.call @mpsc_pop(%q, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %e4 = llvm.call @t_expect_eq(%e3, %empty, %neg, %c5) : (i64, i64, i64, i64) -> i64
    llvm.store %c5, %in : i64, !llvm.ptr
    %p1 = llvm.call @mpsc_push(%q, %in) : (!llvm.ptr, !llvm.ptr) -> i64
    llvm.store %c6, %in : i64, !llvm.ptr
    %p2 = llvm.call @mpsc_push(%q, %in) : (!llvm.ptr, !llvm.ptr) -> i64
    %r1 = llvm.call @mpsc_pop(%q, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %v1 = llvm.load %out : !llvm.ptr -> i64
    %r2 = llvm.call @mpsc_pop(%q, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %v2 = llvm.load %out : !llvm.ptr -> i64
    %s0 = arith.ori %p1, %p2 : i64
    %s1 = arith.ori %r1, %r2 : i64
    %s = arith.ori %s0, %s1 : i64
    %e5 = llvm.call @t_expect_eq(%e4, %s, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %v12 = arith.muli %v1, %c10 : i64
    %v12b = arith.addi %v12, %v2 : i64
    %c56 = arith.constant 56 : i64
    %e6 = llvm.call @t_expect_eq(%e5, %v12b, %c56, %c7) : (i64, i64, i64, i64) -> i64
    llvm.call @mpsc_destroy(%q) : (!llvm.ptr) -> ()
    return %e6 : i64
  }

  // Producer id (the high word of every element) and its queue: pushes
  // id << 32 | 0 .. 19999.
  llvm.mlir.global internal @mpsc_q() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  func.func private @mpsc_producer(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %rounds = arith.constant 20000 : i64
    %id = llvm.ptrtoint %arg : !llvm.ptr to i64
    %tag = arith.shli %id, %c32 : i64
    %gq = llvm.mlir.addressof @mpsc_q : !llvm.ptr
    %q = llvm.load %gq : !llvm.ptr -> !llvm.ptr
    %e = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %end = scf.while (%i = %c0) : (i64) -> i64 {
      %more = arith.cmpi ult, %i, %rounds : i64
      scf.condition(%more) %i : i64
    } do {
    ^bb0(%i: i64):
      %v = arith.ori %tag, %i : i64
      llvm.store %v, %e : i64, !llvm.ptr
      %r = llvm.call @mpsc_push(%q, %e) : (!llvm.ptr, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %r, %c0 : i64
      scf.if %ok {
      } else {
        llvm.call @sched_yield() : () -> ()
      }
      %i1 = arith.addi %i, %c1 : i64
      %ni = arith.select %ok, %i1, %i : i64
      scf.yield %ni : i64
    }
    return %c0 : i64
  }

  func.func @test_queue_mpsc_stress() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %low = arith.constant 4294967295 : i64
    %rounds = arith.constant 20000 : i64
    %q = llvm.call @mpsc_create(%c64, %c8) : (i64, i64) -> !llvm.ptr
    %gq = llvm.mlir.addressof @mpsc_q : !llvm.ptr
    llvm.store %q, %gq : !llvm.ptr, !llvm.ptr
    %cpg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cpg : !llvm.ptr -> i64
    %others = arith.subi %ncpu, %c1 : i64
    %np0 = arith.maxsi %others, %c1 : i64
    %np = arith.minui %np0, %c64 : i64
    %tasks = llvm.alloca %c64 x !llvm.ptr : (i64) -> !llvm.ptr
    // Next expected counter per producer.
    %next = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %np step %c1 : i64 {
      %np_ = llvm.getelementptr %next[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c0, %np_ : i64, !llvm.ptr
      %arg = llvm.inttoptr %i : i64 to !llvm.ptr
      %t = work.spawn @mpsc_producer(%arg) batch
      %slot = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %slot : !llvm.ptr, !llvm.ptr
    }
    %total = arith.muli %np, %rounds : i64
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %res:2 = scf.while (%got = %c0, %bad = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %got, %total : i64
      scf.condition(%more) %got, %bad : i64, i64
    } do {
    ^bb0(%got: i64, %bad: i64):
      %r = llvm.call @mpsc_pop(%q, %out) : (!llvm.ptr, !llvm.ptr) -> i64
      %have = arith.cmpi eq, %r, %c0 : i64
      %nb = scf.if %have -> (i64) {
        %v = llvm.load %out : !llvm.ptr -> i64
        %id = arith.shrui %v, %c32 : i64
        %k = arith.andi %v, %low : i64
        %known = arith.cmpi ult, %id, %np : i64
        %ok = scf.if %known -> (i1) {
          %ep = llvm.getelementptr %next[%id] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %want = llvm.load %ep : !llvm.ptr -> i64
          %k1 = arith.addi %k, %c1 : i64
          llvm.store %k1, %ep : i64, !llvm.ptr
          %inorder = arith.cmpi eq, %k, %want : i64
          scf.yield %inorder : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %d = arith.select %ok, %c0, %c1 : i64
        %b1 = arith.addi %bad, %d : i64
        scf.yield %b1 : i64
      } else {
        llvm.call @sched_yield() : () -> ()
        scf.yield %bad : i64
      }
      %inc = arith.select %have, %c1, %c0 : i64
      %g1 = arith.addi %got, %inc : i64
      scf.yield %g1, %nb : i64, i64
    }
    scf.for %i = %c0 to %np step %c1 : i64 {
      %slot = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      %j = work.join %t
    }
    %e1 = llvm.call @t_expect_eq(%c0, %res#1, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %leftover = llvm.call @mpsc_pop(%q, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %neg = arith.constant -1 : i64
    %e2 = llvm.call @t_expect_eq(%e1, %leftover, %neg, %c2) : (i64, i64, i64, i64) -> i64
    llvm.call @mpsc_destroy(%q) : (!llvm.ptr) -> ()
    return %e2 : i64
  }
}
