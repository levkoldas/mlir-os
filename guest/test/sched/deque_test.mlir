// Work-stealing deque tests (guest/sched/deque.mlir).
//
// test_deque_owner: single-threaded semantics: LIFO take, FIFO steal,
// take_if only for the newest item, growth keeps every item.
// test_deque_stress: one owner task pushes 200000 items (increasing values)
// in random bursts of up to 4096 and takes random runs, while one thief task
// per CPU steals; the deque starts at 256 slots, so it grows while thieves
// read it.  Checks, from the deque's linearizability: every item is
// consumed exactly once; each thief's steals are strictly increasing (the
// top only moves forward over items pushed in increasing order); each run
// of owner takes without a push in between is strictly decreasing; both
// sides consumed items; the array grew.  Retired arrays go through RCU, so
// thieves steal inside rcu_read_lock.
module {
  llvm.mlir.global internal @q(dense<0> : tensor<24xi64>) {alignment = 64 : i64} : !llvm.array<24 x i64>
  llvm.mlir.global internal @q1(dense<0> : tensor<24xi64>) {alignment = 64 : i64} : !llvm.array<24 x i64>
  // done flag (owner finished), seen counters pointer.
  llvm.mlir.global internal @done(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal @seen(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal constant @m_stress("deque: owner took \00") : !llvm.array<19 x i8>
  llvm.mlir.global internal constant @m_stolen(", thieves stole \00") : !llvm.array<17 x i8>
  llvm.mlir.global internal constant @m_cap(", capacity \00") : !llvm.array<12 x i8>
  llvm.mlir.global internal constant @m_nl("\0A\00") : !llvm.array<2 x i8>

  llvm.func @deque_push(!llvm.ptr, i64) -> i1
  llvm.func @deque_take(!llvm.ptr) -> i64
  llvm.func @deque_take_if(!llvm.ptr, i64) -> i1
  llvm.func @deque_steal(!llvm.ptr) -> i64
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @rcu_read_lock()
  llvm.func @rcu_read_unlock()
  llvm.func @sched_spawn(!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
  llvm.func @sched_join(!llvm.ptr) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)

  // The deque's array word is address | log2(capacity) (sched/deque.mlir);
  // an all-zero deque is empty with no array.
  func.func private @dq_capacity(%q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c63 = arith.constant 63 : i64
    %w = layout.load %q, @deque::@array : !llvm.ptr -> i64
    %lg = arith.andi %w, %c63 : i64
    %cap = arith.shli %c1, %lg : i64
    %none = arith.cmpi eq, %w, %c0 : i64
    %r = arith.select %none, %c0, %cap : i64
    return %r : i64
  }
  // Empties q for reuse: frees its array (no thief may remain) and zeroes
  // the header.
  func.func private @dq_reset(%q: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c63 = arith.constant 63 : i64
    %z8 = arith.constant 0 : i8
    %w = layout.load %q, @deque::@array : !llvm.ptr -> i64
    %has = arith.cmpi ne, %w, %c0 : i64
    scf.if %has {
      %all = arith.constant -1 : i64
      %hi = arith.xori %c63, %all : i64
      %b = arith.andi %w, %hi : i64
      %a = llvm.inttoptr %b : i64 to !llvm.ptr
      llvm.call @free(%a) : (!llvm.ptr) -> ()
    }
    %sz = layout.size @deque
    %m = llvm.call @memset(%q, %z8, %sz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    return
  }

  func.func @test_deque_owner() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %n = arith.constant 1000 : i64
    %q = llvm.mlir.addressof @q1 : !llvm.ptr
    func.call @dq_reset(%q) : (!llvm.ptr) -> ()
    %e0 = llvm.call @deque_take(%q) : (!llvm.ptr) -> i64
    %s0 = llvm.call @deque_steal(%q) : (!llvm.ptr) -> i64
    %emptyok0 = arith.cmpi eq, %e0, %c0 : i64
    %emptyok1 = arith.cmpi eq, %s0, %c0 : i64
    %emptyok = arith.andi %emptyok0, %emptyok1 : i1
    // 1..1000 (grows 256 -> 512 -> 1024).
    %pushed = scf.for %i = %c1 to %n step %c1 iter_args(%ok = %emptyok) -> (i1) : i64 {
      %p = llvm.call @deque_push(%q, %i) : (!llvm.ptr, i64) -> i1
      %ok1 = arith.andi %ok, %p : i1
      scf.yield %ok1 : i1
    }
    %n1 = arith.addi %n, %c0 : i64
    %p2 = llvm.call @deque_push(%q, %n1) : (!llvm.ptr, i64) -> i1
    %cap = func.call @dq_capacity(%q) : (!llvm.ptr) -> i64
    %c1024 = arith.constant 1024 : i64
    %capok = arith.cmpi eq, %cap, %c1024 : i64
    // take_if: only the newest (1000).
    %no = llvm.call @deque_take_if(%q, %c1) : (!llvm.ptr, i64) -> i1
    %yes = llvm.call @deque_take_if(%q, %n) : (!llvm.ptr, i64) -> i1
    %s1 = llvm.call @deque_steal(%q) : (!llvm.ptr) -> i64
    %t1 = llvm.call @deque_take(%q) : (!llvm.ptr) -> i64
    %okfifo = arith.cmpi eq, %s1, %c1 : i64
    %c999 = arith.constant 999 : i64
    %oklifo = arith.cmpi eq, %t1, %c999 : i64
    // Remaining 2..998 in order by steals.
    %inorder = scf.for %i = %c2 to %c999 step %c1 iter_args(%ok = %pushed) -> (i1) : i64 {
      %x = llvm.call @deque_steal(%q) : (!llvm.ptr) -> i64
      %eq = arith.cmpi eq, %x, %i : i64
      %ok1 = arith.andi %ok, %eq : i1
      scf.yield %ok1 : i1
    }
    %e1 = llvm.call @deque_take(%q) : (!llvm.ptr) -> i64
    %e2 = llvm.call @deque_steal(%q) : (!llvm.ptr) -> i64
    %fin0 = arith.cmpi eq, %e1, %c0 : i64
    %fin1 = arith.cmpi eq, %e2, %c0 : i64
    %fin = arith.andi %fin0, %fin1 : i1
    func.call @dq_reset(%q) : (!llvm.ptr) -> ()
    %true = arith.constant true
    %notno = arith.xori %no, %true : i1
    %tk = arith.andi %notno, %yes : i1
    %v6 = arith.select %fin, %c0, %c7 : i64
    %v5 = arith.select %inorder, %v6, %c6 : i64
    %v4 = arith.select %oklifo, %v5, %c5 : i64
    %v3 = arith.select %okfifo, %v4, %c4 : i64
    %v2 = arith.select %tk, %v3, %c3 : i64
    %v1 = arith.select %capok, %v2, %c2 : i64
    %v0 = arith.select %p2, %v1, %c1 : i64
    return %v0 : i64
  }

  //===-- stress ---------------------------------------------------------===//

  // Counts one consumption of item x (1-based) in the seen array.
  func.func private @mark(%x: i64) {
    %sg = llvm.mlir.addressof @seen : !llvm.ptr
    %s = llvm.load %sg : !llvm.ptr -> !llvm.ptr
    %c1 = arith.constant 1 : i64
    %i = arith.subi %x, %c1 : i64
    %p = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %o = llvm.atomicrmw add %p, %c1 monotonic : !llvm.ptr, i64
    return
  }

  // Thief @dq_rec: stolen, order violations, last item.
  func.func private @thief(%rec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %abort = arith.constant -1 : i64
    %q = llvm.mlir.addressof @q : !llvm.ptr
    %dg = llvm.mlir.addressof @done : !llvm.ptr
    %np = layout.addr %rec, @dq_rec::@violations : !llvm.ptr
    %lp = layout.addr %rec, @dq_rec::@aux : !llvm.ptr
    %true = arith.constant true
    scf.while : () -> () {
      %fin = llvm.load %dg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      llvm.call @rcu_read_lock() : () -> ()
      %x = llvm.call @deque_steal(%q) : (!llvm.ptr) -> i64
      llvm.call @rcu_read_unlock() : () -> ()
      %empty = arith.cmpi eq, %x, %c0 : i64
      %lost = arith.cmpi eq, %x, %abort : i64
      %none = arith.ori %empty, %lost : i1
      %got = arith.xori %none, %true : i1
      scf.if %got {
        func.call @mark(%x) : (i64) -> ()
        %n = layout.load %rec, @dq_rec::@count : !llvm.ptr -> i64
        %n1 = arith.addi %n, %c1 : i64
        layout.store %n1, %rec, @dq_rec::@count : i64, !llvm.ptr
        %last = llvm.load %lp : !llvm.ptr -> i64
        %up = arith.cmpi sgt, %x, %last : i64
        scf.if %up {
        } else {
          %v = llvm.load %np : !llvm.ptr -> i64
          %v1 = arith.addi %v, %c1 : i64
          llvm.store %v1, %np : i64, !llvm.ptr
        }
        llvm.store %x, %lp : i64, !llvm.ptr
      }
      // Leave once the owner finished and the deque was seen empty after.
      %finished = arith.cmpi ne, %fin, %c0 : i64
      %stop = arith.andi %finished, %empty : i1
      %go = arith.xori %stop, %true : i1
      scf.condition(%go)
    } do {
      scf.yield
    }
    return %c0 : i64
  }

  // Owner @dq_rec: taken, order violations, push failures.
  func.func private @owner(%rec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c13 = arith.constant 13 : i64
    %c4095 = arith.constant 4095 : i64
    %total = arith.constant 200000 : i64
    %big = arith.constant 9223372036854775807 : i64
    %q = llvm.mlir.addressof @q : !llvm.ptr
    %np = layout.addr %rec, @dq_rec::@violations : !llvm.ptr
    %fp = layout.addr %rec, @dq_rec::@aux : !llvm.ptr
    %seed = arith.constant 2463534242 : i64
    // (next item, rng)
    %fin:2 = scf.while (%next = %c1, %s = %seed) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi sle, %next, %total : i64
      scf.condition(%more) %next, %s : i64, i64
    } do {
    ^bb0(%nx: i64, %s0: i64):
      %a1 = arith.shli %s0, %c13 : i64
      %s1 = arith.xori %s0, %a1 : i64
      %b1 = arith.shrui %s1, %c7 : i64
      %s2 = arith.xori %s1, %b1 : i64
      %d1 = arith.shli %s2, %c9 : i64
      %s3 = arith.xori %s2, %d1 : i64
      %burst0 = arith.andi %s3, %c4095 : i64
      %burst = arith.addi %burst0, %c1 : i64
      %left = arith.subi %total, %nx : i64
      %left1 = arith.addi %left, %c1 : i64
      %k = arith.minui %burst, %left1 : i64
      %end = arith.addi %nx, %k : i64
      scf.for %v = %nx to %end step %c1 : i64 {
        %ok = llvm.call @deque_push(%q, %v) : (!llvm.ptr, i64) -> i1
        scf.if %ok {
        } else {
          %f = llvm.load %fp : !llvm.ptr -> i64
          %f1 = arith.addi %f, %c1 : i64
          llvm.store %f1, %fp : i64, !llvm.ptr
        }
      }
      // Take a random number of items (up to the burst): strictly
      // decreasing within the run.
      %c12 = arith.constant 12 : i64
      %r0 = arith.shrui %s3, %c12 : i64
      %takes0 = arith.andi %r0, %c4095 : i64
      %takes = arith.minui %takes0, %k : i64
      %last = scf.for %i = %c0 to %takes step %c1 iter_args(%prev = %big) -> (i64) : i64 {
        %x = llvm.call @deque_take(%q) : (!llvm.ptr) -> i64
        %got = arith.cmpi ne, %x, %c0 : i64
        %p2 = scf.if %got -> (i64) {
          func.call @mark(%x) : (i64) -> ()
          %n = layout.load %rec, @dq_rec::@count : !llvm.ptr -> i64
          %n1 = arith.addi %n, %c1 : i64
          layout.store %n1, %rec, @dq_rec::@count : i64, !llvm.ptr
          %down = arith.cmpi slt, %x, %prev : i64
          scf.if %down {
          } else {
            %v = llvm.load %np : !llvm.ptr -> i64
            %v1 = arith.addi %v, %c1 : i64
            llvm.store %v1, %np : i64, !llvm.ptr
          }
          scf.yield %x : i64
        } else {
          scf.yield %prev : i64
        }
        scf.yield %p2 : i64
      }
      scf.yield %end, %s3 : i64, i64
    }
    // Empty the deque against the thieves.
    %tail = scf.while (%prev = %big) : (i64) -> i64 {
      %x = llvm.call @deque_take(%q) : (!llvm.ptr) -> i64
      %got = arith.cmpi ne, %x, %c0 : i64
      scf.if %got {
        func.call @mark(%x) : (i64) -> ()
        %n = layout.load %rec, @dq_rec::@count : !llvm.ptr -> i64
        %n1 = arith.addi %n, %c1 : i64
        layout.store %n1, %rec, @dq_rec::@count : i64, !llvm.ptr
        %down = arith.cmpi slt, %x, %prev : i64
        scf.if %down {
        } else {
          %v = llvm.load %np : !llvm.ptr -> i64
          %v1 = arith.addi %v, %c1 : i64
          llvm.store %v1, %np : i64, !llvm.ptr
        }
      }
      scf.condition(%got) %x : i64
    } do {
    ^bb0(%x: i64):
      scf.yield %x : i64
    }
    %dg = llvm.mlir.addressof @done : !llvm.ptr
    llvm.store %c1, %dg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return %c0 : i64
  }

  func.func @test_deque_stress() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c256 = arith.constant 256 : i64
    %total = arith.constant 200000 : i64
    %q = llvm.mlir.addressof @q : !llvm.ptr
    func.call @dq_reset(%q) : (!llvm.ptr) -> ()
    %dg = llvm.mlir.addressof @done : !llvm.ptr
    llvm.store %c0, %dg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %bytes = arith.muli %total, %c8 : i64
    %seen = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %sg = llvm.mlir.addressof @seen : !llvm.ptr
    llvm.store %seen, %sg : !llvm.ptr, !llvm.ptr
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %cpus = llvm.load %cg : !llvm.ptr -> i64
    // @dq_rec records: owner, then one per thief.
    %nrec = arith.addi %cpus, %c1 : i64
    %rsz = layout.size @dq_rec
    %rbytes = arith.muli %nrec, %rsz : i64
    %recs = llvm.call @alloc_zeroed(%rbytes) : (i64) -> !llvm.ptr
    %tbytes = arith.muli %nrec, %c8 : i64
    %tasks = llvm.call @alloc_zeroed(%tbytes) : (i64) -> !llvm.ptr
    %batch = arith.constant 2 : i32
    %tfp = work.fn_addr @thief
    %ofp = work.fn_addr @owner
    scf.for %i = %c1 to %nrec step %c1 : i64 {
      %ri = arith.muli %i, %rsz : i64
      %r = llvm.getelementptr %recs[%ri] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t = llvm.call @sched_spawn(%tfp, %r, %batch) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
      %tp = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
    }
    %ot = llvm.call @sched_spawn(%ofp, %recs, %batch) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
    %oj = llvm.call @sched_join(%ot) : (!llvm.ptr) -> i64
    scf.for %i = %c1 to %nrec step %c1 : i64 {
      %tp = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      %j = llvm.call @sched_join(%t) : (!llvm.ptr) -> i64
    }
    %cap = func.call @dq_capacity(%q) : (!llvm.ptr) -> i64
    // Exactly once.
    %c1i = arith.constant 1 : i64
    %bad = scf.for %i = %c0 to %total step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %seen[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %ne = arith.cmpi ne, %v, %c1i : i64
      %b1 = arith.addi %b, %c1 : i64
      %nb = arith.select %ne, %b1, %b : i64
      scf.yield %nb : i64
    }
    %taken = layout.load %recs, @dq_rec::@count : !llvm.ptr -> i64
    %oviol = layout.load %recs, @dq_rec::@violations : !llvm.ptr -> i64
    %ofail = layout.load %recs, @dq_rec::@aux : !llvm.ptr -> i64
    %st:2 = scf.for %i = %c1 to %nrec step %c1 iter_args(%s = %c0, %v = %c0) -> (i64, i64) : i64 {
      %ri = arith.muli %i, %rsz : i64
      %r = llvm.getelementptr %recs[%ri] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %n = layout.load %r, @dq_rec::@count : !llvm.ptr -> i64
      %vv = layout.load %r, @dq_rec::@violations : !llvm.ptr -> i64
      %s1 = arith.addi %s, %n : i64
      %v1 = arith.addi %v, %vv : i64
      scf.yield %s1, %v1 : i64, i64
    }
    %m = llvm.mlir.addressof @m_stress : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%taken) : (i64) -> ()
    %ms = llvm.mlir.addressof @m_stolen : !llvm.ptr
    llvm.call @puts(%ms) : (!llvm.ptr) -> ()
    llvm.call @putu64(%st#0) : (i64) -> ()
    %mc = llvm.mlir.addressof @m_cap : !llvm.ptr
    llvm.call @puts(%mc) : (!llvm.ptr) -> ()
    llvm.call @putu64(%cap) : (i64) -> ()
    %mn = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    func.call @dq_reset(%q) : (!llvm.ptr) -> ()
    llvm.call @free(%seen) : (!llvm.ptr) -> ()
    llvm.call @free(%recs) : (!llvm.ptr) -> ()
    llvm.call @free(%tasks) : (!llvm.ptr) -> ()
    // Codes: 1 an item not consumed exactly once, 2 owner order, 3 thief
    // order, 4 a side consumed nothing, 5 no growth, 6 push failed.
    %okonce = arith.cmpi eq, %bad, %c0 : i64
    %okown = arith.cmpi eq, %oviol, %c0 : i64
    %okthief = arith.cmpi eq, %st#1, %c0 : i64
    %t0 = arith.cmpi ne, %taken, %c0 : i64
    %s0 = arith.cmpi ne, %st#0, %c0 : i64
    %both = arith.andi %t0, %s0 : i1
    %grew = arith.cmpi ugt, %cap, %c256 : i64
    %nofail = arith.cmpi eq, %ofail, %c0 : i64
    %v6 = arith.select %nofail, %c0, %c6 : i64
    %v5 = arith.select %grew, %v6, %c5 : i64
    %v4 = arith.select %both, %v5, %c4 : i64
    %v3 = arith.select %okthief, %v4, %c3 : i64
    %v2 = arith.select %okown, %v3, %c2 : i64
    %v1 = arith.select %okonce, %v2, %c1 : i64
    return %v1 : i64
  }
}
