// Exact-timer heap (guest/sched/timer.mlir) at scale.
//
// test_timer_heap_bench: arms 8192 timers an hour ahead at pseudo-random
// deadlines on this CPU, then cancels them in a scrambled order; every add
// and cancel must succeed.  Prints the best of 3 rounds as
// "bench: timer heap 8192 add <c> cancel <c> cycles/op".
// test_timer_heap_grow: 20000 pending timers on one CPU (more than any
// fixed table of 16384) are all accepted and all cancelled.
module {
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @timer_cancel(!llvm.ptr) -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @m_bench("bench: timer heap 8192 add \00")
  llvm.mlir.global internal constant @m_cancel(" cancel \00")
  llvm.mlir.global internal constant @m_unit(" cycles/op\0A\00")

  func.func private @never(%arg: !llvm.ptr) {
    return
  }

  func.func private @timer_at(%ts: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @timer
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %ts[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Arms n timers an hour ahead; returns how many timer_add refused and the
  // cycles taken.
  func.func private @arm(%ts: !llvm.ptr, %n: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fp = work.fn_addr @never
    %z = llvm.mlir.zero : !llvm.ptr
    %hour = arith.constant 3600000000000 : i64
    %mul = arith.constant -7046029254386353131 : i64
    %spread = arith.constant 1048575 : i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %base = arith.addi %now, %hour : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %t = func.call @timer_at(%ts, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @timer_init(%t, %fp, %z) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    %t0 = native.rdtsc
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %t = func.call @timer_at(%ts, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %h = arith.muli %i, %mul : i64
      %j = arith.andi %h, %spread : i64
      %d = arith.addi %base, %j : i64
      %ok = llvm.call @timer_add(%t, %d) : (!llvm.ptr, i64) -> i1
      %inc = arith.extui %ok : i1 to i64
      %miss = arith.subi %c1, %inc : i64
      %a = arith.addi %acc, %miss : i64
      scf.yield %a : i64
    }
    %t1 = native.rdtsc
    %dt = arith.subi %t1, %t0 : i64
    return %bad, %dt : i64, i64
  }

  // Cancels the n timers in the order i * 5167 mod n (n a power of two, so
  // a permutation); returns how many were not pending, and the cycles.
  func.func private @cancel_all(%ts: !llvm.ptr, %n: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %stride = arith.constant 5167 : i64
    %m = arith.subi %n, %c1 : i64
    %t0 = native.rdtsc
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %k0 = arith.muli %i, %stride : i64
      %k = arith.andi %k0, %m : i64
      %t = func.call @timer_at(%ts, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %ok = llvm.call @timer_cancel(%t) : (!llvm.ptr) -> i1
      %inc = arith.extui %ok : i1 to i64
      %miss = arith.subi %c1, %inc : i64
      %a = arith.addi %acc, %miss : i64
      scf.yield %a : i64
    }
    %t1 = native.rdtsc
    %dt = arith.subi %t1, %t0 : i64
    return %bad, %dt : i64, i64
  }

  func.func @test_timer_heap_bench() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %n = arith.constant 8192 : i64
    %max = arith.constant 9223372036854775807 : i64
    %sz = layout.size @timer
    %bytes = arith.muli %n, %sz : i64
    %ts = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    // One CPU's heap: no migration between the adds and the cancels.
    llvm.call @preempt_disable() : () -> ()
    %r:3 = scf.for %i = %c0 to %c3 step %c1 iter_args(%ba = %max, %bc = %max, %bad = %c0) -> (i64, i64, i64) : i64 {
      %a:2 = func.call @arm(%ts, %n) : (!llvm.ptr, i64) -> (i64, i64)
      %c:2 = func.call @cancel_all(%ts, %n) : (!llvm.ptr, i64) -> (i64, i64)
      %ba1 = arith.minui %ba, %a#1 : i64
      %bc1 = arith.minui %bc, %c#1 : i64
      %b0 = arith.addi %bad, %a#0 : i64
      %b1 = arith.addi %b0, %c#0 : i64
      scf.yield %ba1, %bc1, %b1 : i64, i64, i64
    }
    llvm.call @preempt_enable() : () -> ()
    %ok = arith.cmpi eq, %r#2, %c0 : i64
    %res = llvm.call @t_expect(%c0, %ok, %c1) : (i64, i1, i64) -> i64
    %mb = llvm.mlir.addressof @m_bench : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    %pa = arith.divui %r#0, %n : i64
    llvm.call @putu64(%pa) : (i64) -> ()
    %mc = llvm.mlir.addressof @m_cancel : !llvm.ptr
    llvm.call @puts(%mc) : (!llvm.ptr) -> ()
    %pc = arith.divui %r#1, %n : i64
    llvm.call @putu64(%pc) : (i64) -> ()
    %mu = llvm.mlir.addressof @m_unit : !llvm.ptr
    llvm.call @puts(%mu) : (!llvm.ptr) -> ()
    llvm.call @free(%ts) : (!llvm.ptr) -> ()
    return %res : i64
  }

  func.func @test_timer_heap_grow() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %n = arith.constant 20000 : i64
    %sz = layout.size @timer
    %bytes = arith.muli %n, %sz : i64
    %ts = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    llvm.call @preempt_disable() : () -> ()
    %a:2 = func.call @arm(%ts, %n) : (!llvm.ptr, i64) -> (i64, i64)
    // Plain order: 20000 is not a power of two.
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %t = func.call @timer_at(%ts, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %ok = llvm.call @timer_cancel(%t) : (!llvm.ptr) -> i1
      %inc = arith.extui %ok : i1 to i64
      %miss = arith.subi %c1, %inc : i64
      %s = arith.addi %acc, %miss : i64
      scf.yield %s : i64
    }
    llvm.call @preempt_enable() : () -> ()
    %addok = arith.cmpi eq, %a#0, %c0 : i64
    %r0 = llvm.call @t_expect(%c0, %addok, %c1) : (i64, i1, i64) -> i64
    %cok = arith.cmpi eq, %bad, %c0 : i64
    %r1 = llvm.call @t_expect(%r0, %cok, %c2) : (i64, i1, i64) -> i64
    llvm.call @free(%ts) : (!llvm.ptr) -> ()
    return %r1 : i64
  }
}
