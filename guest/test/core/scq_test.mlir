// SCQ tests (core/scq.mlir).
//
// test_scq_fifo: a zeroed queue of order 4 (16 indices) is empty (twice,
//   exercising the threshold and catch-up path), returns 0..15 in the
//   order they were enqueued, is empty again, and keeps FIFO order over
//   40 laps of the 32-entry ring with 16 indices circulating.
// test_scq_mpmc: a queue of order 10 holds indices 0..1023; one task per
//   CPU (at least two) repeatedly dequeues up to 8 indices and enqueues
//   them back, 20000 operations each; afterwards the queue holds every
//   index exactly once (no loss, no duplicate) and is then empty.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @scq_enqueue(!llvm.ptr, i64, i64)
  llvm.func @scq_dequeue(!llvm.ptr, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  func.func private @make(%order: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %o1 = arith.addi %order, %c1 : i64
    %r = arith.shli %c1, %o1 : i64
    %rb = arith.muli %r, %c8 : i64
    %hs = layout.size @scq
    %sz = arith.addi %hs, %rb : i64
    %q = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    return %q : !llvm.ptr
  }

  func.func @test_scq_fifo() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c40 = arith.constant 40 : i64
    %m1 = arith.constant -1 : i64
    %q = func.call @make(%c4) : (i64) -> !llvm.ptr
    %e0 = llvm.call @scq_dequeue(%q, %c4) : (!llvm.ptr, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %e0, %m1, %c1) : (i64, i64, i64, i64) -> i64
    scf.for %i = %c0 to %c16 step %c1 : i64 {
      llvm.call @scq_enqueue(%q, %c4, %i) : (!llvm.ptr, i64, i64) -> ()
    }
    %a1 = scf.for %i = %c0 to %c16 step %c1 iter_args(%acc = %a0) -> (i64) : i64 {
      %v = llvm.call @scq_dequeue(%q, %c4) : (!llvm.ptr, i64) -> i64
      %c2 = arith.constant 2 : i64
      %r = func.call @t_expect_eq(%acc, %v, %i, %c2) : (i64, i64, i64, i64) -> i64
      scf.yield %r : i64
    }
    %e1 = llvm.call @scq_dequeue(%q, %c4) : (!llvm.ptr, i64) -> i64
    %c3 = arith.constant 3 : i64
    %a2 = func.call @t_expect_eq(%a1, %e1, %m1, %c3) : (i64, i64, i64, i64) -> i64
    %e2 = llvm.call @scq_dequeue(%q, %c4) : (!llvm.ptr, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %e2, %m1, %c4) : (i64, i64, i64, i64) -> i64
    // Laps: enqueue i, dequeue it at once, 16 at a time.
    %a4 = scf.for %lap = %c0 to %c40 step %c1 iter_args(%acc = %a3) -> (i64) : i64 {
      scf.for %i = %c0 to %c16 step %c1 : i64 {
        %x = arith.addi %i, %lap : i64
        %c15 = arith.constant 15 : i64
        %v = arith.andi %x, %c15 : i64
        llvm.call @scq_enqueue(%q, %c4, %v) : (!llvm.ptr, i64, i64) -> ()
      }
      %r = scf.for %i = %c0 to %c16 step %c1 iter_args(%b = %acc) -> (i64) : i64 {
        %x = arith.addi %i, %lap : i64
        %c15 = arith.constant 15 : i64
        %want = arith.andi %x, %c15 : i64
        %v = llvm.call @scq_dequeue(%q, %c4) : (!llvm.ptr, i64) -> i64
        %c5 = arith.constant 5 : i64
        %y = func.call @t_expect_eq(%b, %v, %want, %c5) : (i64, i64, i64, i64) -> i64
        scf.yield %y : i64
      }
      scf.yield %r : i64
    }
    %e3 = llvm.call @scq_dequeue(%q, %c4) : (!llvm.ptr, i64) -> i64
    %c6 = arith.constant 6 : i64
    %a5 = func.call @t_expect_eq(%a4, %e3, %m1, %c6) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%q) : (!llvm.ptr) -> ()
    return %a5 : i64
  }

  // Worker: 20000 rounds of taking up to 8 indices and returning them.
  func.func private @churn(%q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %rounds = arith.constant 2500 : i64
    %held = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    scf.for %r = %c0 to %rounds step %c1 : i64 {
      %n = scf.for %k = %c0 to %c8 step %c1 iter_args(%m = %c0) -> (i64) : i64 {
        %v = llvm.call @scq_dequeue(%q, %c10) : (!llvm.ptr, i64) -> i64
        %got = arith.cmpi sge, %v, %c0 : i64
        %m1 = scf.if %got -> (i64) {
          %p = llvm.getelementptr %held[%m] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %v, %p : i64, !llvm.ptr
          %mm = arith.addi %m, %c1 : i64
          scf.yield %mm : i64
        } else {
          scf.yield %m : i64
        }
        scf.yield %m1 : i64
      }
      scf.for %k = %c0 to %n step %c1 : i64 {
        %p = llvm.getelementptr %held[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %p : !llvm.ptr -> i64
        llvm.call @scq_enqueue(%q, %c10, %v) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return %c0 : i64
  }

  func.func @test_scq_mpmc() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %n = arith.constant 1024 : i64
    %q = func.call @make(%c10) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      llvm.call @scq_enqueue(%q, %c10, %i) : (!llvm.ptr, i64, i64) -> ()
    }
    %cpg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %cpus = llvm.load %cpg : !llvm.ptr -> i64
    %w0 = arith.maxui %cpus, %c2 : i64
    %c16 = arith.constant 16 : i64
    %w = arith.minui %w0, %c16 : i64
    %tsz = arith.muli %w, %c8 : i64
    %tv = llvm.call @alloc_zeroed(%tsz) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %w step %c1 : i64 {
      %t = work.spawn @churn(%q) batch
      %s = llvm.getelementptr %tv[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %s : !llvm.ptr, !llvm.ptr
    }
    scf.for %i = %c0 to %w step %c1 : i64 {
      %s = llvm.getelementptr %tv[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %s : !llvm.ptr -> !llvm.ptr
      %j = work.join %t
    }
    llvm.call @free(%tv) : (!llvm.ptr) -> ()
    // Every index exactly once.
    %seen = llvm.call @alloc_zeroed(%n) : (i64) -> !llvm.ptr
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0, %dup = %c0) -> (i64, i64) : i64 {
      %v = llvm.call @scq_dequeue(%q, %c10) : (!llvm.ptr, i64) -> i64
      %ok0 = arith.cmpi sge, %v, %c0 : i64
      %ok1 = arith.cmpi ult, %v, %n : i64
      %ok = arith.andi %ok0, %ok1 : i1
      %a = func.call @t_expect(%acc, %ok, %c1) : (i64, i1, i64) -> i64
      %d = scf.if %ok -> (i64) {
        %p = llvm.getelementptr %seen[%v] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %p : !llvm.ptr -> i8
        %one = arith.constant 1 : i8
        llvm.store %one, %p : i8, !llvm.ptr
        %z = arith.constant 0 : i8
        %twice = arith.cmpi ne, %b, %z : i8
        %t = arith.extui %twice : i1 to i64
        %dd = arith.addi %dup, %t : i64
        scf.yield %dd : i64
      } else {
        scf.yield %dup : i64
      }
      scf.yield %a, %d : i64, i64
    }
    %a1 = func.call @t_expect_eq(%res#0, %res#1, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %e = llvm.call @scq_dequeue(%q, %c10) : (!llvm.ptr, i64) -> i64
    %m1 = arith.constant -1 : i64
    %c3 = arith.constant 3 : i64
    %a2 = func.call @t_expect_eq(%a1, %e, %m1, %c3) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%seen) : (!llvm.ptr) -> ()
    llvm.call @free(%q) : (!llvm.ptr) -> ()
    return %a2 : i64
  }
}
