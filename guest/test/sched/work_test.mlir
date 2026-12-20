// work dialect tests: every op through the real pipeline (ring0-lower-work,
// CoroSplit in opt -O2, guest/sched runtime).
//
// test_work_tasks: work.spawn/work.join of stackful tasks that work.yield,
// and a task blocked in work.wait released by another task's work.wake.
// test_work_spawn_on: `work.spawn ... on %cpu` pins: two batch tasks per
// CPU plus four more on the last CPU (an imbalance the tick's balance pull
// and idle thieves would otherwise correct) each check cpu_id() on every
// one of 20 rounds of a 300 us busy spin, a yield and a 200 us sleep (a
// block and a wake-up from the timer CPU).  No round may see another CPU.
// test_work_continuations: continuations suspend in work.wait (straight
// line, in a loop, and on an already signalled object) and in work.yield;
// they are resumed by work.wake from a task and from each other; the result
// travels A -> B -> C -> D.
// test_work_continuation_memory: 4000 continuations suspended in work.wait
// cost less than 1 KiB each (a task needs a 64 KiB stack), and all resume
// on one work.wake.  Measured in a second round, after a first one has
// created the executors and grown the deques and every CPU has returned its
// caches, so the figure is the steady-state cost per parked frame.
module {
  // Wait objects (32 B each): 0 A, 1 B, 2 C, 3 D, 4..7 E[0..3], 8 F, 9 G,
  // 10 M, 11 Q, 12 task handoff.
  llvm.mlir.global internal @objs(dense<0> : tensor<52xi64>) {alignment = 16 : i64} : !llvm.array<52 x i64>
  // Memory test: suspended count, resumed count, sum.
  llvm.mlir.global internal @counts(dense<0> : tensor<3xi64>) {alignment = 8 : i64} : !llvm.array<3 x i64>
  llvm.mlir.global internal constant @m_cont("work: suspended continuation bytes \00") : !llvm.array<36 x i8>

  llvm.func @wait_init(!llvm.ptr)
  llvm.func @phys_free_pages() -> i64
  llvm.func @heap_drain_all()
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @cpu_id() -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.mlir.global external @cpu_count() : i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  func.func private @obj(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @objs : !llvm.ptr
    %c4 = arith.constant 4 : i64
    %o = arith.muli %i, %c4 : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @init_objs() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c13 = arith.constant 13 : i64
    scf.for %i = %c0 to %c13 step %c1 : i64 {
      %o = func.call @obj(%i) : (i64) -> !llvm.ptr
      llvm.call @wait_init(%o) : (!llvm.ptr) -> ()
    }
    return
  }

  //===-- stackful tasks ------------------------------------------------===//

  // Squares *arg after yielding twice.
  func.func private @square(%arg: !llvm.ptr) -> i64 {
    work.yield
    %v = llvm.load %arg : !llvm.ptr -> i64
    work.yield
    %r = arith.muli %v, %v : i64
    return %r : i64
  }

  // Blocks on the handoff object; returns its value + 1.
  func.func private @blocked(%unused: !llvm.ptr) -> i64 {
    %c12 = arith.constant 12 : i64
    %o = func.call @obj(%c12) : (i64) -> !llvm.ptr
    %v = work.wait %o
    %c1 = arith.constant 1 : i64
    %r = arith.addi %v, %c1 : i64
    return %r : i64
  }

  func.func private @releaser(%unused: !llvm.ptr) -> i64 {
    %ns = arith.constant 2000000 : i64
    %s = llvm.call @sleep_ns(%ns) : (i64) -> i1
    %c12 = arith.constant 12 : i64
    %o = func.call @obj(%c12) : (i64) -> !llvm.ptr
    %c41 = arith.constant 41 : i64
    work.wake %o, %c41
    %c0 = arith.constant 0 : i64
    return %c0 : i64
  }

  func.func @test_work_tasks() -> i64 {
    func.call @init_objs() : () -> ()
    %c1 = arith.constant 1 : i64
    %vals = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %tasks = llvm.alloca %c4 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      %vp = llvm.getelementptr %vals[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = arith.addi %i, %c1 : i64
      llvm.store %v, %vp : i64, !llvm.ptr
      %t = work.spawn @square(%vp) batch
      %tp = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
    }
    %sum = scf.for %i = %c0 to %c4 step %c1 iter_args(%s = %c0) -> (i64) : i64 {
      %tp = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      %r = work.join %t
      %s1 = arith.addi %s, %r : i64
      scf.yield %s1 : i64
    }
    %z = llvm.mlir.zero : !llvm.ptr
    %b = work.spawn @blocked(%z) io
    %w = work.spawn @releaser(%z) interactive
    %rb = work.join %b
    %rw = work.join %w
    // 1 + 4 + 9 + 16 = 30; 41 + 1 = 42.
    %c30 = arith.constant 30 : i64
    %c42 = arith.constant 42 : i64
    %ok1 = arith.cmpi eq, %sum, %c30 : i64
    %ok2 = arith.cmpi eq, %rb, %c42 : i64
    %ok = arith.andi %ok1, %ok2 : i1
    %e1 = arith.constant 1 : i64
    %r = arith.select %ok, %c0, %e1 : i64
    return %r : i64
  }

  //===-- pinned tasks -------------------------------------------------===//

  // Pinned to CPU *arg: rounds spent on any other CPU.
  func.func private @pinned_rounds(%arg: !llvm.ptr) -> i64 {
    %want = llvm.load %arg : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c20 = arith.constant 20 : i64
    %spin = arith.constant 300000 : i64
    %nap = arith.constant 200000 : i64
    %bad = scf.for %i = %c0 to %c20 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %end = arith.addi %t0, %spin : i64
      scf.while : () -> () {
        %now = llvm.call @monotonic_ns() : () -> i64
        %more = arith.cmpi slt, %now, %end : i64
        scf.condition(%more)
      } do {
        scf.yield
      }
      %c1a = llvm.call @cpu_id() : () -> i64
      work.yield
      %c2a = llvm.call @cpu_id() : () -> i64
      %s = llvm.call @sleep_ns(%nap) : (i64) -> i1
      %c3a = llvm.call @cpu_id() : () -> i64
      %w1 = arith.cmpi ne, %c1a, %want : i64
      %w2 = arith.cmpi ne, %c2a, %want : i64
      %w3 = arith.cmpi ne, %c3a, %want : i64
      %w12 = arith.ori %w1, %w2 : i1
      %w = arith.ori %w12, %w3 : i1
      %wi = arith.extui %w : i1 to i64
      %b1 = arith.addi %b, %wi : i64
      scf.yield %b1 : i64
    }
    return %bad : i64
  }

  func.func @test_work_spawn_on() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %last = arith.subi %n, %c1 : i64
    %n2 = arith.muli %n, %c2 : i64
    %total = arith.addi %n2, %c4 : i64
    // Task k runs on CPU k / 2, the last four on the last CPU.
    %cpus = llvm.alloca %total x i64 : (i64) -> !llvm.ptr
    %tasks = llvm.alloca %total x !llvm.ptr : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %fails = scf.for %k = %c0 to %total step %c1 iter_args(%f = %c0) -> (i64) : i64 {
      %pair = arith.cmpi ult, %k, %n2 : i64
      %half = arith.divui %k, %c2 : i64
      %cpu = arith.select %pair, %half, %last : i64
      %cp = llvm.getelementptr %cpus[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %cpu, %cp : i64, !llvm.ptr
      %t = work.spawn @pinned_rounds(%cp) batch on %cpu
      %tp = llvm.getelementptr %tasks[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
      %none = llvm.icmp "eq" %t, %z : !llvm.ptr
      %ni = arith.extui %none : i1 to i64
      %f1 = arith.addi %f, %ni : i64
      scf.yield %f1 : i64
    }
    %acc0 = func.call @t_expect_eq(%c0, %fails, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %bad = scf.for %k = %c0 to %total step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %tp = llvm.getelementptr %tasks[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      %none = llvm.icmp "eq" %t, %z : !llvm.ptr
      %r = scf.if %none -> (i64) {
        scf.yield %c0 : i64
      } else {
        %v = work.join %t
        scf.yield %v : i64
      }
      %b1 = arith.addi %b, %r : i64
      scf.yield %b1 : i64
    }
    %acc = func.call @t_expect_eq(%acc0, %bad, %c0, %c2) : (i64, i64, i64, i64) -> i64
    return %acc : i64
  }

  //===-- continuations ------------------------------------------------===//

  // B <- A + 1
  func.func private @stage_add(%unused: !llvm.ptr) attributes {work.continuation} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %a = func.call @obj(%c0) : (i64) -> !llvm.ptr
    %v = work.wait %a
    %r = arith.addi %v, %c1 : i64
    %b = func.call @obj(%c1) : (i64) -> !llvm.ptr
    work.wake %b, %r
    return
  }

  // C <- 2 * B, after yielding to the executor's other frames.
  func.func private @stage_mul(%unused: !llvm.ptr) attributes {work.continuation} {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %b = func.call @obj(%c1) : (i64) -> !llvm.ptr
    %v = work.wait %b
    work.yield
    %r = arith.muli %v, %c2 : i64
    %c = func.call @obj(%c2) : (i64) -> !llvm.ptr
    work.wake %c, %r
    return
  }

  // D <- E[0] + E[1] + E[2] + E[3] + C: a suspension inside a loop, with
  // the running sum live across each one.
  func.func private @stage_collect(%unused: !llvm.ptr) attributes {work.continuation} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %s = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %k = arith.addi %i, %c4 : i64
      %e = func.call @obj(%k) : (i64) -> !llvm.ptr
      %v = work.wait %e
      %acc1 = arith.addi %acc, %v : i64
      scf.yield %acc1 : i64
    }
    %c = func.call @obj(%c2) : (i64) -> !llvm.ptr
    %cv = work.wait %c
    %t = arith.addi %s, %cv : i64
    %d = func.call @obj(%c3) : (i64) -> !llvm.ptr
    work.wake %d, %t
    return
  }

  // G <- F, where F is signalled before this continuation starts.
  func.func private @stage_ready(%unused: !llvm.ptr) attributes {work.continuation} {
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %f = func.call @obj(%c8) : (i64) -> !llvm.ptr
    %v = work.wait %f
    %g = func.call @obj(%c9) : (i64) -> !llvm.ptr
    work.wake %g, %v
    return
  }

  // A <- 10, E[i] <- i + 1, from a stackful task.
  func.func private @feeder(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %a = func.call @obj(%c0) : (i64) -> !llvm.ptr
    work.wake %a, %c10
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      work.yield
      %k = arith.addi %i, %c4 : i64
      %e = func.call @obj(%k) : (i64) -> !llvm.ptr
      %v = arith.addi %i, %c1 : i64
      work.wake %e, %v
    }
    return %c0 : i64
  }

  func.func @test_work_continuations() -> i64 {
    func.call @init_objs() : () -> ()
    %z = llvm.mlir.zero : !llvm.ptr
    %c8 = arith.constant 8 : i64
    %f = func.call @obj(%c8) : (i64) -> !llvm.ptr
    %c7 = arith.constant 7 : i64
    work.wake %f, %c7
    %s0 = work.start @stage_ready(%z) interactive
    %s1 = work.start @stage_collect(%z) batch
    %s2 = work.start @stage_mul(%z) io
    %s3 = work.start @stage_add(%z) batch
    %t = work.spawn @feeder(%z) interactive
    %fr = work.join %t
    %c3 = arith.constant 3 : i64
    %d = func.call @obj(%c3) : (i64) -> !llvm.ptr
    %dv = work.wait %d
    %c9 = arith.constant 9 : i64
    %g = func.call @obj(%c9) : (i64) -> !llvm.ptr
    %gv = work.wait %g
    // (1 + 2 + 3 + 4) + 2 * (10 + 1) = 32.  Codes: 1 a start failed,
    // 2 wrong D, 3 wrong G.
    %c32 = arith.constant 32 : i64
    %st0 = arith.andi %s0, %s1 : i1
    %st1 = arith.andi %s2, %s3 : i1
    %st = arith.andi %st0, %st1 : i1
    %okd = arith.cmpi eq, %dv, %c32 : i64
    %okg = arith.cmpi eq, %gv, %c7 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %e2 = arith.select %okg, %c0, %c3 : i64
    %e1 = arith.select %okd, %e2, %c2 : i64
    %r = arith.select %st, %e1, %c1 : i64
    return %r : i64
  }

  //===-- memory --------------------------------------------------------===//

  func.func private @count(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @counts : !llvm.ptr
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  // Suspends on M; on resumption adds M's value to the sum, and the last
  // one signals Q with it.  `n` is the number of parked continuations.
  func.func private @parked(%n: !llvm.ptr) attributes {work.continuation} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %arrived = func.call @count(%c0) : (i64) -> !llvm.ptr
    %o0 = llvm.atomicrmw add %arrived, %c1 acq_rel : !llvm.ptr, i64
    %m = func.call @obj(%c10) : (i64) -> !llvm.ptr
    %v = work.wait %m
    %sum = func.call @count(%c2) : (i64) -> !llvm.ptr
    %o2 = llvm.atomicrmw add %sum, %v acq_rel : !llvm.ptr, i64
    %done = func.call @count(%c1) : (i64) -> !llvm.ptr
    %o1 = llvm.atomicrmw add %done, %c1 acq_rel : !llvm.ptr, i64
    %total = llvm.ptrtoint %n : !llvm.ptr to i64
    %d1 = arith.addi %o1, %c1 : i64
    %last = arith.cmpi eq, %d1, %total : i64
    scf.if %last {
      %s = llvm.load %sum atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %q = func.call @obj(%c11) : (i64) -> !llvm.ptr
      work.wake %q, %s
    }
    return
  }

  // One round: n continuations parked in work.wait, then released.
  // Returns (started, arrived, bytes taken while parked, sum).
  func.func private @park_round(%n: i64) -> (i64, i64, i64, i64) {
    func.call @init_objs() : () -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    scf.for %i = %c0 to %c3 step %c1 : i64 {
      %p = func.call @count(%i) : (i64) -> !llvm.ptr
      llvm.store %c0, %p : i64, !llvm.ptr
    }
    // The count travels as the argument pointer's value.
    %np = llvm.inttoptr %n : i64 to !llvm.ptr
    %before = llvm.call @phys_free_pages() : () -> i64
    %started = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %ok = work.start @parked(%np) batch
      %k1 = arith.addi %k, %c1 : i64
      %k2 = arith.select %ok, %k1, %k : i64
      scf.yield %k2 : i64
    }
    // Let the executors run every body up to its wait (at most 2 s).
    %arrived = func.call @count(%c0) : (i64) -> !llvm.ptr
    %ms = arith.constant 1000000 : i64
    %c2000 = arith.constant 2000 : i64
    %tries = scf.while (%t = %c0) : (i64) -> i64 {
      %a = llvm.load %arrived atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %short = arith.cmpi ult, %a, %n : i64
      %left = arith.cmpi ult, %t, %c2000 : i64
      %go = arith.andi %short, %left : i1
      scf.condition(%go) %t : i64
    } do {
    ^bb0(%t: i64):
      %s = llvm.call @sleep_ns(%ms) : (i64) -> i1
      %t1 = arith.addi %t, %c1 : i64
      scf.yield %t1 : i64
    }
    %after = llvm.call @phys_free_pages() : () -> i64
    %pages = arith.subi %before, %after : i64
    %c4096 = arith.constant 4096 : i64
    %bytes = arith.muli %pages, %c4096 : i64
    %all = llvm.load %arrived atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    // Release them all and wait for the last one.
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %m = func.call @obj(%c10) : (i64) -> !llvm.ptr
    work.wake %m, %c5
    %okn = arith.cmpi eq, %started, %n : i64
    %sum = scf.if %okn -> (i64) {
      %q = func.call @obj(%c11) : (i64) -> !llvm.ptr
      %v = work.wait %q
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %started, %all, %bytes, %sum : i64, i64, i64, i64
  }

  // A first round brings up the executors the thieves' CPUs create and
  // grows the deques; after every CPU returned its caches the second
  // round measures what parked continuations themselves cost.
  func.func @test_work_continuation_memory() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %n = arith.constant 4000 : i64
    %w:4 = func.call @park_round(%n) : (i64) -> (i64, i64, i64, i64)
    llvm.call @heap_drain_all() : () -> ()
    %r:4 = func.call @park_round(%n) : (i64) -> (i64, i64, i64, i64)
    %each = arith.divsi %r#2, %n : i64
    %msg = llvm.mlir.addressof @m_cont : !llvm.ptr
    llvm.call @puts(%msg) : (!llvm.ptr) -> ()
    llvm.call @putu64(%each) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    // Codes: 1 a start failed, 2 not all reached the wait in 2 s, 3 more
    // than 1 KiB each, 4 wrong sum (either round).
    %okn0 = arith.cmpi eq, %w#0, %n : i64
    %okn1 = arith.cmpi eq, %r#0, %n : i64
    %okn = arith.andi %okn0, %okn1 : i1
    %oka0 = arith.cmpi eq, %w#1, %n : i64
    %oka1 = arith.cmpi eq, %r#1, %n : i64
    %oka = arith.andi %oka0, %oka1 : i1
    %c1k = arith.constant 1024 : i64
    %limit = arith.muli %n, %c1k : i64
    %okm = arith.cmpi slt, %r#2, %limit : i64
    %want = arith.muli %n, %c5 : i64
    %oks0 = arith.cmpi eq, %w#3, %want : i64
    %oks1 = arith.cmpi eq, %r#3, %want : i64
    %oks = arith.andi %oks0, %oks1 : i1
    %e3 = arith.select %oks, %c0, %c4 : i64
    %e2 = arith.select %okm, %e3, %c3 : i64
    %e1 = arith.select %oka, %e2, %c2 : i64
    %e0 = arith.select %okn, %e1, %c1 : i64
    return %e0 : i64
  }
}
