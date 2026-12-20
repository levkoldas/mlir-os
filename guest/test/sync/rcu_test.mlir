// RCU tests.
//
// test_rcu_grace: a reader holds a read-side section for 20 ms on a
// published object; the writer unpublishes it and synchronize_rcu must not
// return before the reader has left.  Then call_rcu must run its callback
// (after a grace period) within 1 s.
//
// test_rcu_cb_percpu: a task pinned to every CPU queues 2000 callbacks at
// once with call_rcu; every callback runs exactly once, within 5 s, on
// the CPU that queued it (the per-CPU callback tasks).  Prints
// "rcu: <n> callbacks on <cpus> CPUs in <us> us, call_rcu <ns> ns".
module {
  // published ptr, reader-inside flag, reader-done flag, callback flag.
  llvm.mlir.global internal @st(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  llvm.mlir.global internal @obj_a(1 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @obj_b(2 : i64) {alignment = 8 : i64} : i64
  llvm.func @rcu_read_lock()
  llvm.func @rcu_read_unlock()
  llvm.func @synchronize_rcu()
  llvm.func @call_rcu(!llvm.ptr, !llvm.ptr)
  llvm.func @sched_yield()
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @cpu_id() -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal constant @m_rcu("rcu: \00")
  llvm.mlir.global internal constant @m_on(" callbacks on \00")
  llvm.mlir.global internal constant @m_in(" CPUs in \00")
  llvm.mlir.global internal constant @m_call(" us, call_rcu \00")
  llvm.mlir.global internal constant @m_ns(" ns\0A\00")
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  func.func private @slot(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @st : !llvm.ptr
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  // Reads the published object for 20 ms; returns 1 if it ever changed
  // value under the read lock.
  func.func private @reader(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %pp = func.call @slot(%c0) : (i64) -> !llvm.ptr
    %inside = func.call @slot(%c1) : (i64) -> !llvm.ptr
    %done = func.call @slot(%c2) : (i64) -> !llvm.ptr
    llvm.call @rcu_read_lock() : () -> ()
    %o = llvm.load %pp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %v0 = llvm.load %o atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    llvm.store %c1, %inside atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %start = llvm.call @monotonic_ns() : () -> i64
    %dur = arith.constant 20000000 : i64
    %end = arith.addi %start, %dur : i64
    %bad = scf.while (%b = %c0) : (i64) -> i64 {
      %now = llvm.call @monotonic_ns() : () -> i64
      %more = arith.cmpi slt, %now, %end : i64
      scf.condition(%more) %b : i64
    } do {
    ^bb0(%b: i64):
      %v = llvm.load %o atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %ch = arith.cmpi ne, %v, %v0 : i64
      %b1 = arith.select %ch, %c1, %b : i64
      scf.yield %b1 : i64
    }
    llvm.store %c1, %done atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.call @rcu_read_unlock() : () -> ()
    return %bad : i64
  }

  func.func private @cb(%arg: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %f = func.call @slot(%c3) : (i64) -> !llvm.ptr
    llvm.store %c1, %f atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func @test_rcu_grace() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    scf.for %i = %c1 to %c4 step %c1 : i64 {
      %p = func.call @slot(%i) : (i64) -> !llvm.ptr
      llvm.store %c0, %p : i64, !llvm.ptr
    }
    %a = llvm.mlir.addressof @obj_a : !llvm.ptr
    %b = llvm.mlir.addressof @obj_b : !llvm.ptr
    %pp = func.call @slot(%c0) : (i64) -> !llvm.ptr
    llvm.store %a, %pp atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %t = work.spawn @reader(%z) io
    %inside = func.call @slot(%c1) : (i64) -> !llvm.ptr
    scf.while : () -> () {
      %v = llvm.load %inside atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %no = arith.cmpi eq, %v, %c0 : i64
      scf.if %no {
        llvm.call @sched_yield() : () -> ()
      }
      scf.condition(%no)
    } do {
      scf.yield
    }
    llvm.store %b, %pp atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    llvm.call @synchronize_rcu() : () -> ()
    %done = func.call @slot(%c2) : (i64) -> !llvm.ptr
    %dv = llvm.load %done atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %early = arith.cmpi eq, %dv, %c0 : i64
    %bad = work.join %t
    %cbp = work.fn_addr @cb
    llvm.call @call_rcu(%cbp, %z) : (!llvm.ptr, !llvm.ptr) -> ()
    %flag = func.call @slot(%c3) : (i64) -> !llvm.ptr
    %ms = arith.constant 1000000 : i64
    %c1000 = arith.constant 1000 : i64
    %ran = scf.while (%k = %c0) : (i64) -> i64 {
      %v = llvm.load %flag atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %no = arith.cmpi eq, %v, %c0 : i64
      %under = arith.cmpi ult, %k, %c1000 : i64
      %go = arith.andi %no, %under : i1
      scf.condition(%go) %k : i64
    } do {
    ^bb0(%k: i64):
      %s = llvm.call @sleep_ns(%ms) : (i64) -> i1
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1 : i64
    }
    %fv = llvm.load %flag atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %nocb = arith.cmpi eq, %fv, %c0 : i64
    %r0 = arith.select %early, %c1, %c0 : i64
    %r1 = arith.select %nocb, %c2, %c0 : i64
    %r2 = arith.muli %bad, %c4 : i64
    %r01 = arith.ori %r0, %r1 : i64
    %r = arith.ori %r01, %r2 : i64
    return %r : i64
  }

  // Per-CPU record, 8 words: cpu, callbacks run, run elsewhere, call_rcu ns.
  func.func private @pcb(%rec: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %want = llvm.load %rec : !llvm.ptr -> i64
    %me = llvm.call @cpu_id() : () -> i64
    %away = arith.cmpi ne, %me, %want : i64
    scf.if %away {
      %bp = llvm.getelementptr %rec[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %o = llvm.atomicrmw add %bp, %c1 monotonic : !llvm.ptr, i64
    }
    %cp = llvm.getelementptr %rec[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %o2 = llvm.atomicrmw add %cp, %c1 release : !llvm.ptr, i64
    return
  }

  func.func private @pcb_queue(%rec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %k = arith.constant 2000 : i64
    %me = llvm.call @cpu_id() : () -> i64
    llvm.store %me, %rec : i64, !llvm.ptr
    %fn = work.fn_addr @pcb
    %t0 = llvm.call @monotonic_ns() : () -> i64
    scf.for %i = %c0 to %k step %c1 : i64 {
      llvm.call @call_rcu(%fn, %rec) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    %per = arith.divui %dt, %k : i64
    %np = llvm.getelementptr %rec[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %per, %np : i64, !llvm.ptr
    return %c0 : i64
  }

  func.func @test_rcu_cb_percpu() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c64 = arith.constant 64 : i64
    %k = arith.constant 2000 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %bytes = arith.muli %n, %c64 : i64
    %recs = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %hs = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    scf.for %c = %c0 to %n step %c1 : i64 {
      %o = arith.muli %c, %c64 : i64
      %rec = llvm.getelementptr %recs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      // Marked not yet queued (-1) until the task records its CPU.
      %m1 = arith.constant -1 : i64
      llvm.store %m1, %rec : i64, !llvm.ptr
      %t = work.spawn @pcb_queue(%rec) io on %c
      %hp = llvm.getelementptr %hs[%c] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %hp : !llvm.ptr, !llvm.ptr
    }
    scf.for %c = %c0 to %n step %c1 : i64 {
      %hp = llvm.getelementptr %hs[%c] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %hp : !llvm.ptr -> !llvm.ptr
      %r = work.join %t
    }
    %total = arith.muli %n, %k : i64
    %ms = arith.constant 1000000 : i64
    %limit = arith.constant 5000 : i64
    %waited = scf.while (%w = %c0) : (i64) -> i64 {
      %sum = scf.for %c = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
        %o = arith.muli %c, %c64 : i64
        %rec = llvm.getelementptr %recs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %cp = llvm.getelementptr %rec[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %v = llvm.load %cp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %a1 = arith.addi %a, %v : i64
        scf.yield %a1 : i64
      }
      %short = arith.cmpi ult, %sum, %total : i64
      %under = arith.cmpi ult, %w, %limit : i64
      %go = arith.andi %short, %under : i1
      scf.condition(%go) %w : i64
    } do {
    ^bb0(%w: i64):
      %s = llvm.call @sleep_ns(%ms) : (i64) -> i1
      %w1 = arith.addi %w, %c1 : i64
      scf.yield %w1 : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %res:2 = scf.for %c = %c0 to %n step %c1 iter_args(%e = %c0, %ns = %c0) -> (i64, i64) : i64 {
      %o = arith.muli %c, %c64 : i64
      %rec = llvm.getelementptr %recs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cpu = llvm.load %rec : !llvm.ptr -> i64
      %e1 = func.call @t_expect_eq(%e, %cpu, %c, %c1) : (i64, i64, i64, i64) -> i64
      %cp = llvm.getelementptr %rec[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %cnt = llvm.load %cp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %c2 = arith.constant 2 : i64
      %e2 = func.call @t_expect_eq(%e1, %cnt, %k, %c2) : (i64, i64, i64, i64) -> i64
      %bp = llvm.getelementptr %rec[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %bad = llvm.load %bp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %e3 = func.call @t_expect_eq(%e2, %bad, %c0, %c3) : (i64, i64, i64, i64) -> i64
      %np = llvm.getelementptr %rec[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %per = llvm.load %np : !llvm.ptr -> i64
      %ns1 = arith.addi %ns, %per : i64
      scf.yield %e3, %ns1 : i64, i64
    }
    %avg = arith.divui %res#1, %n : i64
    %dt = arith.subi %t1, %t0 : i64
    %c1000 = arith.constant 1000 : i64
    %us = arith.divui %dt, %c1000 : i64
    %m0 = llvm.mlir.addressof @m_rcu : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%total) : (i64) -> ()
    %m1 = llvm.mlir.addressof @m_on : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%n) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_in : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%us) : (i64) -> ()
    %m3 = llvm.mlir.addressof @m_call : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    llvm.call @putu64(%avg) : (i64) -> ()
    %m4 = llvm.mlir.addressof @m_ns : !llvm.ptr
    llvm.call @puts(%m4) : (!llvm.ptr) -> ()
    llvm.call @free(%recs) : (!llvm.ptr) -> ()
    llvm.call @free(%hs) : (!llvm.ptr) -> ()
    return %res#0 : i64
  }
}
