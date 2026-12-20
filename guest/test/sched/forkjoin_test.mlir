// Fork/join over the scheduler: recursive spawn/join of batch tasks.
//
// test_forkjoin_fib: parallel Fibonacci, fib(n) spawns fib(n - 1) as a
// batch task (sched_spawn), computes fib(n - 2) itself and joins
// (sched_join); below the cutoff it recurses sequentially.  The result must
// equal the sequential value.
// test_forkjoin_quicksort: 1 Mi random u64 sorted by a parallel quicksort
// (work.spawn of the left part, recursion on the right, work.join), leaves
// of at most 8192 elements by pdqsort; the output must be non-descending
// with the input's sum and xor.  Prints the parallel and sequential times.
// test_forkjoin_bench: spawn/join throughput over five rounds, printed as
// the best and the median round:
//   forkjoin: pair best <ns> median <ns> ns      (per spawn + join)
//   forkjoin: fib(22) best <us> median <us> us, <n> spawns
//   forkjoin: wide best <ns> median <ns> ns/task
// (pair: spawn one empty task and join it at once, 20000 times; fib: the
// fib(22) tree with cutoff 6; wide: 300 times 64 tasks spawned, then joined
// oldest first, so most joins wait for stolen or queued tasks).
module {
  llvm.mlir.global internal @spawns(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal constant @m_pair("forkjoin: pair \00") : !llvm.array<16 x i8>
  llvm.mlir.global internal constant @m_fib("forkjoin: fib(22) \00") : !llvm.array<19 x i8>
  llvm.mlir.global internal constant @m_us(" us, \00") : !llvm.array<6 x i8>
  llvm.mlir.global internal constant @m_spawns(" spawns\0A\00") : !llvm.array<9 x i8>
  llvm.mlir.global internal constant @m_ns(" ns\0A\00") : !llvm.array<5 x i8>
  llvm.mlir.global internal constant @m_wide("forkjoin: wide \00") : !llvm.array<16 x i8>
  llvm.mlir.global internal constant @m_nstask(" ns/task\0A\00") : !llvm.array<10 x i8>
  llvm.mlir.global internal constant @m_best("best \00") : !llvm.array<6 x i8>
  llvm.mlir.global internal constant @m_median(" median \00") : !llvm.array<9 x i8>
  llvm.mlir.global internal constant @m_qs("forkjoin: quicksort 1Mi u64 \00") : !llvm.array<29 x i8>
  llvm.mlir.global internal constant @m_seq(" ms, sequential \00") : !llvm.array<17 x i8>
  llvm.mlir.global internal constant @m_msnl(" ms\0A\00") : !llvm.array<5 x i8>

  llvm.func @sched_spawn(!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
  llvm.func @sched_join(!llvm.ptr) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sort_u64(!llvm.ptr, i64)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)

  //===-- Fibonacci -----------------------------------------------------===//

  func.func private @sfib(%n: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %c1 = arith.constant 1 : i64
    %small = arith.cmpi ult, %n, %c2 : i64
    %r = scf.if %small -> (i64) {
      scf.yield %n : i64
    } else {
      %a = arith.subi %n, %c1 : i64
      %b = arith.subi %n, %c2 : i64
      %fa = func.call @sfib(%a) : (i64) -> i64
      %fb = func.call @sfib(%b) : (i64) -> i64
      %s = arith.addi %fa, %fb : i64
      scf.yield %s : i64
    }
    return %r : i64
  }

  // Task body: the argument pointer's value is (n << 8) | cutoff.
  func.func private @fib_task(%arg: !llvm.ptr) -> i64 {
    %v = llvm.ptrtoint %arg : !llvm.ptr to i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %n = arith.shrui %v, %c8 : i64
    %cut = arith.andi %v, %c255 : i64
    %r = func.call @pfib(%n, %cut) : (i64, i64) -> i64
    return %r : i64
  }

  // fib(n), spawning fib(n - 1) while n > cutoff.  -1 when a spawn fails.
  func.func private @pfib(%n: i64, %cut: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %seq = arith.cmpi ule, %n, %cut : i64
    %r = scf.if %seq -> (i64) {
      %s = func.call @sfib(%n) : (i64) -> i64
      scf.yield %s : i64
    } else {
      %g = llvm.mlir.addressof @spawns : !llvm.ptr
      %o = llvm.atomicrmw add %g, %c1 monotonic : !llvm.ptr, i64
      %a = arith.subi %n, %c1 : i64
      %b = arith.subi %n, %c2 : i64
      %ah = arith.shli %a, %c8 : i64
      %av = arith.ori %ah, %cut : i64
      %ap = llvm.inttoptr %av : i64 to !llvm.ptr
      %fp = work.fn_addr @fib_task
      %batch = arith.constant 2 : i32
      %t = llvm.call @sched_spawn(%fp, %ap, %batch) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
      %ti = llvm.ptrtoint %t : !llvm.ptr to i64
      %c0 = arith.constant 0 : i64
      %none = arith.cmpi eq, %ti, %c0 : i64
      %res = scf.if %none -> (i64) {
        %m1 = arith.constant -1 : i64
        scf.yield %m1 : i64
      } else {
        %fb = func.call @pfib(%b, %cut) : (i64, i64) -> i64
        %fa = llvm.call @sched_join(%t) : (!llvm.ptr) -> i64
        %m1 = arith.constant -1 : i64
        %bada = arith.cmpi eq, %fa, %m1 : i64
        %badb = arith.cmpi eq, %fb, %m1 : i64
        %bad = arith.ori %bada, %badb : i1
        %s = arith.addi %fa, %fb : i64
        %sr = arith.select %bad, %m1, %s : i64
        scf.yield %sr : i64
      }
      scf.yield %res : i64
    }
    return %r : i64
  }

  // Runs fib(n) with `cut` from a batch root task; returns (result, ns).
  func.func private @run_fib(%n: i64, %cut: i64) -> (i64, i64) {
    %c8 = arith.constant 8 : i64
    %nh = arith.shli %n, %c8 : i64
    %v = arith.ori %nh, %cut : i64
    %p = llvm.inttoptr %v : i64 to !llvm.ptr
    %fp = work.fn_addr @fib_task
    %batch = arith.constant 2 : i32
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %t = llvm.call @sched_spawn(%fp, %p, %batch) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
    %r = llvm.call @sched_join(%t) : (!llvm.ptr) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %d = arith.subi %t1, %t0 : i64
    return %r, %d : i64, i64
  }

  func.func @test_forkjoin_fib() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %n = arith.constant 22 : i64
    // Two cutoffs: a fine one (2583 spawns) and a coarse one (88).
    %cut1 = arith.constant 6 : i64
    %cut2 = arith.constant 12 : i64
    %want = func.call @sfib(%n) : (i64) -> i64
    %r1:2 = func.call @run_fib(%n, %cut1) : (i64, i64) -> (i64, i64)
    %r2:2 = func.call @run_fib(%n, %cut2) : (i64, i64) -> (i64, i64)
    %ok1 = arith.cmpi eq, %r1#0, %want : i64
    %ok2 = arith.cmpi eq, %r2#0, %want : i64
    %e2 = arith.select %ok2, %c0, %c2 : i64
    %e1 = arith.select %ok1, %e2, %c1 : i64
    return %e1 : i64
  }

  //===-- quicksort -----------------------------------------------------===//

  func.func private @elem_ld(%a: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @elem_st(%a: !llvm.ptr, %i: i64, %v: i64) {
    %p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %p : i64, !llvm.ptr
    return
  }

  // Hoare partition around the median of a[0], a[n/2], a[n-1] (n >= 3):
  // returns k with 1 <= k < n, a[0..k) <= pivot <= a[k..n).
  func.func private @partition(%a: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %true = arith.constant true
    %mid = arith.divui %n, %c2 : i64
    %last = arith.subi %n, %c1 : i64
    %x = func.call @elem_ld(%a, %c0) : (!llvm.ptr, i64) -> i64
    %y = func.call @elem_ld(%a, %mid) : (!llvm.ptr, i64) -> i64
    %z = func.call @elem_ld(%a, %last) : (!llvm.ptr, i64) -> i64
    %lo = arith.minui %x, %y : i64
    %hi = arith.maxui %x, %y : i64
    %m0 = arith.minui %hi, %z : i64
    %pivot = arith.maxui %lo, %m0 : i64
    %m1 = arith.constant -1 : i64
    %res:2 = scf.while (%i = %m1, %j = %n) : (i64, i64) -> (i64, i64) {
      %i1 = scf.while (%p = %i) : (i64) -> i64 {
        %q = arith.addi %p, %c1 : i64
        %v = func.call @elem_ld(%a, %q) : (!llvm.ptr, i64) -> i64
        %less = arith.cmpi ult, %v, %pivot : i64
        scf.condition(%less) %q : i64
      } do {
      ^bb0(%q: i64):
        scf.yield %q : i64
      }
      %j1 = scf.while (%p = %j) : (i64) -> i64 {
        %q = arith.subi %p, %c1 : i64
        %v = func.call @elem_ld(%a, %q) : (!llvm.ptr, i64) -> i64
        %more = arith.cmpi ugt, %v, %pivot : i64
        scf.condition(%more) %q : i64
      } do {
      ^bb0(%q: i64):
        scf.yield %q : i64
      }
      %cross = arith.cmpi sge, %i1, %j1 : i64
      %go = arith.xori %cross, %true : i1
      scf.if %go {
        %vi = func.call @elem_ld(%a, %i1) : (!llvm.ptr, i64) -> i64
        %vj = func.call @elem_ld(%a, %j1) : (!llvm.ptr, i64) -> i64
        func.call @elem_st(%a, %i1, %vj) : (!llvm.ptr, i64, i64) -> ()
        func.call @elem_st(%a, %j1, %vi) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.condition(%go) %i1, %j1 : i64, i64
    } do {
    ^bb0(%i2: i64, %j2: i64):
      scf.yield %i2, %j2 : i64, i64
    }
    // Hoare's scheme ends with a[0..j] <= pivot <= a[j+1..n).
    %k = arith.addi %res#1, %c1 : i64
    return %k : i64
  }

  // Task body: arg -> @qs_arg; the record lives in the spawner's frame
  // until the join.
  func.func private @qs_task(%arg: !llvm.ptr) -> i64 {
    %a = layout.load %arg, @qs_arg::@base : !llvm.ptr -> !llvm.ptr
    %n = layout.load %arg, @qs_arg::@n : !llvm.ptr -> i64
    func.call @psort(%a, %n) : (!llvm.ptr, i64) -> ()
    %c0 = arith.constant 0 : i64
    return %c0 : i64
  }

  func.func private @psort(%a: !llvm.ptr, %n: i64) {
    %leaf = arith.constant 8192 : i64
    %small = arith.cmpi ule, %n, %leaf : i64
    scf.if %small {
      llvm.call @sort_u64(%a, %n) : (!llvm.ptr, i64) -> ()
    } else {
      %k = func.call @partition(%a, %n) : (!llvm.ptr, i64) -> i64
      %rsz = layout.size @qs_arg
      %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      layout.store %a, %rec, @qs_arg::@base : !llvm.ptr, !llvm.ptr
      layout.store %k, %rec, @qs_arg::@n : i64, !llvm.ptr
      %t = work.spawn @qs_task(%rec) batch
      %b = llvm.getelementptr %a[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %m = arith.subi %n, %k : i64
      func.call @psort(%b, %m) : (!llvm.ptr, i64) -> ()
      %j = work.join %t
    }
    return
  }

  // xorshift64 fill; returns (sum, xor).
  func.func private @fill(%a: !llvm.ptr, %n: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c13 = arith.constant 13 : i64
    %seed = arith.constant 88172645463325252 : i64
    %r:3 = scf.for %i = %c0 to %n step %c1 iter_args(%s = %seed, %sum = %c0, %x = %c0) -> (i64, i64, i64) : i64 {
      %a1 = arith.shli %s, %c13 : i64
      %s1 = arith.xori %s, %a1 : i64
      %b1 = arith.shrui %s1, %c7 : i64
      %s2 = arith.xori %s1, %b1 : i64
      %d1 = arith.shli %s2, %c9 : i64
      %s3 = arith.xori %s2, %d1 : i64
      func.call @elem_st(%a, %i, %s3) : (!llvm.ptr, i64, i64) -> ()
      %sum1 = arith.addi %sum, %s3 : i64
      %x1 = arith.xori %x, %s3 : i64
      scf.yield %s3, %sum1, %x1 : i64, i64, i64
    }
    return %r#1, %r#2 : i64, i64
  }

  // (non-descending, sum, xor) of a[0..n).
  func.func private @verify_sorted(%a: !llvm.ptr, %n: i64) -> (i1, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %r:4 = scf.for %i = %c0 to %n step %c1 iter_args(%prev = %c0, %ok = %true, %sum = %c0, %x = %c0) -> (i64, i1, i64, i64) : i64 {
      %v = func.call @elem_ld(%a, %i) : (!llvm.ptr, i64) -> i64
      %ge = arith.cmpi uge, %v, %prev : i64
      %ok1 = arith.andi %ok, %ge : i1
      %sum1 = arith.addi %sum, %v : i64
      %x1 = arith.xori %x, %v : i64
      scf.yield %v, %ok1, %sum1, %x1 : i64, i1, i64, i64
    }
    return %r#1, %r#2, %r#3 : i1, i64, i64
  }

  func.func private @put_ms(%ns: i64) {
    %mega = arith.constant 1000000 : i64
    %ms = arith.divui %ns, %mega : i64
    llvm.call @putu64(%ms) : (i64) -> ()
    return
  }

  func.func @test_forkjoin_quicksort() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %n = arith.constant 1048576 : i64
    %bytes = arith.muli %n, %c8 : i64
    %a = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %ai = llvm.ptrtoint %a : !llvm.ptr to i64
    %bi = llvm.ptrtoint %b : !llvm.ptr to i64
    %okm0 = arith.cmpi ne, %ai, %c0 : i64
    %okm1 = arith.cmpi ne, %bi, %c0 : i64
    %okm = arith.andi %okm0, %okm1 : i1
    %res = scf.if %okm -> (i64) {
      %in:2 = func.call @fill(%a, %n) : (!llvm.ptr, i64) -> (i64, i64)
      %cp = llvm.call @memcpy(%b, %a, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %rsz = layout.size @qs_arg
      %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      layout.store %a, %rec, @qs_arg::@base : !llvm.ptr, !llvm.ptr
      layout.store %n, %rec, @qs_arg::@n : i64, !llvm.ptr
      // The root runs as a batch task so the whole tree is batch work.
      %root = work.spawn @qs_task(%rec) batch
      %j = work.join %root
      %t1 = llvm.call @monotonic_ns() : () -> i64
      llvm.call @sort_u64(%b, %n) : (!llvm.ptr, i64) -> ()
      %t2 = llvm.call @monotonic_ns() : () -> i64
      %out:3 = func.call @verify_sorted(%a, %n) : (!llvm.ptr, i64) -> (i1, i64, i64)
      %m = llvm.mlir.addressof @m_qs : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      %dp = arith.subi %t1, %t0 : i64
      func.call @put_ms(%dp) : (i64) -> ()
      %ms = llvm.mlir.addressof @m_seq : !llvm.ptr
      llvm.call @puts(%ms) : (!llvm.ptr) -> ()
      %ds = arith.subi %t2, %t1 : i64
      func.call @put_ms(%ds) : (i64) -> ()
      %mn = llvm.mlir.addressof @m_msnl : !llvm.ptr
      llvm.call @puts(%mn) : (!llvm.ptr) -> ()
      %oks = arith.cmpi eq, %out#1, %in#0 : i64
      %okx = arith.cmpi eq, %out#2, %in#1 : i64
      %okv = arith.andi %oks, %okx : i1
      %c2 = arith.constant 2 : i64
      %c3 = arith.constant 3 : i64
      %e2 = arith.select %okv, %c0, %c3 : i64
      %e1 = arith.select %out#0, %e2, %c2 : i64
      scf.yield %e1 : i64
    } else {
      scf.yield %c1 : i64
    }
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    return %res : i64
  }

  //===-- throughput ----------------------------------------------------===//

  func.func private @empty(%arg: !llvm.ptr) -> i64 {
    %v = llvm.ptrtoint %arg : !llvm.ptr to i64
    return %v : i64
  }

  // k times: spawn an empty batch task and join it; ns per pair.  -1 on a
  // wrong result.
  func.func private @bench_pair(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fp = work.fn_addr @empty
    %batch = arith.constant 2 : i32
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %bad = scf.for %i = %c0 to %k step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %p = llvm.inttoptr %i : i64 to !llvm.ptr
      %t = llvm.call @sched_spawn(%fp, %p, %batch) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
      %r = llvm.call @sched_join(%t) : (!llvm.ptr) -> i64
      %wrong = arith.cmpi ne, %r, %i : i64
      %b1 = arith.addi %b, %c1 : i64
      %nb = arith.select %wrong, %b1, %b : i64
      scf.yield %nb : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %d = arith.subi %t1, %t0 : i64
    %per = arith.divui %d, %k : i64
    %ok = arith.cmpi eq, %bad, %c0 : i64
    %m1 = arith.constant -1 : i64
    %r = arith.select %ok, %per, %m1 : i64
    return %r : i64
  }

  // rounds x (spawn 64 empty batch tasks, join them oldest first); ns per
  // task, -1 on a wrong result.
  func.func private @bench_wide(%rounds: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %ts = llvm.alloca %c64 x !llvm.ptr : (i64) -> !llvm.ptr
    %fp = work.fn_addr @empty
    %batch = arith.constant 2 : i32
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %bad = scf.for %r = %c0 to %rounds step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      scf.for %i = %c0 to %c64 step %c1 : i64 {
        %p = llvm.inttoptr %i : i64 to !llvm.ptr
        %t = llvm.call @sched_spawn(%fp, %p, %batch) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
        %s = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %t, %s : !llvm.ptr, !llvm.ptr
      }
      %nb = scf.for %i = %c0 to %c64 step %c1 iter_args(%b2 = %b) -> (i64) : i64 {
        %s = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %t = llvm.load %s : !llvm.ptr -> !llvm.ptr
        %v = llvm.call @sched_join(%t) : (!llvm.ptr) -> i64
        %wrong = arith.cmpi ne, %v, %i : i64
        %b3 = arith.addi %b2, %c1 : i64
        %nb2 = arith.select %wrong, %b3, %b2 : i64
        scf.yield %nb2 : i64
      }
      scf.yield %nb : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %d = arith.subi %t1, %t0 : i64
    %tasks = arith.muli %rounds, %c64 : i64
    %per = arith.divui %d, %tasks : i64
    %ok = arith.cmpi eq, %bad, %c0 : i64
    %m1 = arith.constant -1 : i64
    %res = arith.select %ok, %per, %m1 : i64
    return %res : i64
  }

  // Runs bench_pair inside a batch task (the arg is the pair count).
  func.func private @pair_task(%arg: !llvm.ptr) -> i64 {
    %k = llvm.ptrtoint %arg : !llvm.ptr to i64
    %r = func.call @bench_pair(%k) : (i64) -> i64
    return %r : i64
  }
  func.func private @wide_task(%arg: !llvm.ptr) -> i64 {
    %k = llvm.ptrtoint %arg : !llvm.ptr to i64
    %r = func.call @bench_wide(%k) : (i64) -> i64
    return %r : i64
  }

  func.func private @run_batch(%fn: !llvm.ptr, %arg: i64) -> i64 {
    %p = llvm.inttoptr %arg : i64 to !llvm.ptr
    %batch = arith.constant 2 : i32
    %t = llvm.call @sched_spawn(%fn, %p, %batch) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
    %r = llvm.call @sched_join(%t) : (!llvm.ptr) -> i64
    return %r : i64
  }

  // One round: (pair ns, fib ns, fib spawns, wide ns per task, ok).
  func.func private @bench_round() -> (i64, i64, i64, i64, i1) {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %pairs = arith.constant 20000 : i64
    %pfp = work.fn_addr @pair_task
    %pair = func.call @run_batch(%pfp, %pairs) : (!llvm.ptr, i64) -> i64
    %g = llvm.mlir.addressof @spawns : !llvm.ptr
    llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %n = arith.constant 22 : i64
    %cut = arith.constant 6 : i64
    %want = func.call @sfib(%n) : (i64) -> i64
    %fr:2 = func.call @run_fib(%n, %cut) : (i64, i64) -> (i64, i64)
    %sp = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %rounds = arith.constant 300 : i64
    %wfp = work.fn_addr @wide_task
    %wide = func.call @run_batch(%wfp, %rounds) : (!llvm.ptr, i64) -> i64
    %okp = arith.cmpi ne, %pair, %m1 : i64
    %okf = arith.cmpi eq, %fr#0, %want : i64
    %okw = arith.cmpi ne, %wide, %m1 : i64
    %ok1 = arith.andi %okp, %okf : i1
    %ok = arith.andi %ok1, %okw : i1
    return %pair, %fr#1, %sp, %wide, %ok : i64, i64, i64, i64, i1
  }

  // Five rounds; prints the best and the median of each measurement (the
  // host may deschedule vCPUs, which only ever adds time).
  func.func @test_forkjoin_bench() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c15 = arith.constant 15 : i64
    %true = arith.constant true
    %samples = llvm.alloca %c15 x i64 : (i64) -> !llvm.ptr
    %res:2 = scf.for %r = %c0 to %c5 step %c1 iter_args(%ok = %true, %spawns = %c0) -> (i1, i64) : i64 {
      %b:5 = func.call @bench_round() : () -> (i64, i64, i64, i64, i1)
      %p0 = llvm.getelementptr %samples[%r] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %b#0, %p0 : i64, !llvm.ptr
      %r5 = arith.addi %r, %c5 : i64
      %p1 = llvm.getelementptr %samples[%r5] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %b#1, %p1 : i64, !llvm.ptr
      %r10 = arith.addi %r5, %c5 : i64
      %p2 = llvm.getelementptr %samples[%r10] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %b#3, %p2 : i64, !llvm.ptr
      %ok1 = arith.andi %ok, %b#4 : i1
      scf.yield %ok1, %b#2 : i1, i64
    }
    // Sort each group of five (insertion sort).
    scf.for %grp = %c0 to %c15 step %c5 : i64 {
      %base = llvm.getelementptr %samples[%grp] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.call @sort_u64(%base, %c5) : (!llvm.ptr, i64) -> ()
    }
    %pb = func.call @elem_ld(%samples, %c0) : (!llvm.ptr, i64) -> i64
    %pm = func.call @elem_ld(%samples, %c2) : (!llvm.ptr, i64) -> i64
    %fb = func.call @elem_ld(%samples, %c5) : (!llvm.ptr, i64) -> i64
    %c7 = arith.constant 7 : i64
    %fm = func.call @elem_ld(%samples, %c7) : (!llvm.ptr, i64) -> i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %wb = func.call @elem_ld(%samples, %c10) : (!llvm.ptr, i64) -> i64
    %wm = func.call @elem_ld(%samples, %c12) : (!llvm.ptr, i64) -> i64
    %mp = llvm.mlir.addressof @m_pair : !llvm.ptr
    llvm.call @puts(%mp) : (!llvm.ptr) -> ()
    func.call @best_median(%pb, %pm) : (i64, i64) -> ()
    %mns = llvm.mlir.addressof @m_ns : !llvm.ptr
    llvm.call @puts(%mns) : (!llvm.ptr) -> ()
    %mf = llvm.mlir.addressof @m_fib : !llvm.ptr
    llvm.call @puts(%mf) : (!llvm.ptr) -> ()
    %mega = arith.constant 1000 : i64
    %fbu = arith.divui %fb, %mega : i64
    %fmu = arith.divui %fm, %mega : i64
    func.call @best_median(%fbu, %fmu) : (i64, i64) -> ()
    %mus = llvm.mlir.addressof @m_us : !llvm.ptr
    llvm.call @puts(%mus) : (!llvm.ptr) -> ()
    llvm.call @putu64(%res#1) : (i64) -> ()
    %msp = llvm.mlir.addressof @m_spawns : !llvm.ptr
    llvm.call @puts(%msp) : (!llvm.ptr) -> ()
    %mw = llvm.mlir.addressof @m_wide : !llvm.ptr
    llvm.call @puts(%mw) : (!llvm.ptr) -> ()
    func.call @best_median(%wb, %wm) : (i64, i64) -> ()
    %mt = llvm.mlir.addressof @m_nstask : !llvm.ptr
    llvm.call @puts(%mt) : (!llvm.ptr) -> ()
    %r = arith.select %res#0, %c0, %c1 : i64
    return %r : i64
  }

  // "best <b> median <m>"
  func.func private @best_median(%b: i64, %m: i64) {
    %mb = llvm.mlir.addressof @m_best : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    llvm.call @putu64(%b) : (i64) -> ()
    %mm = llvm.mlir.addressof @m_median : !llvm.ptr
    llvm.call @puts(%mm) : (!llvm.ptr) -> ()
    llvm.call @putu64(%m) : (i64) -> ()
    return
  }
}
