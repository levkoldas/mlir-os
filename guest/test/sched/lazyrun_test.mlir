// work.run: continuations whose frame is allocated only when they suspend
// (spec 4.1; compiler/lib/Conversion/SplitContinuations.cpp, runtime
// work_frame_enter in guest/sched/continuation.mlir).
//
// test_work_run_lazy, three rounds over one continuation @quick (wait on an
// object, add its value to a sum, count itself done):
//   1. 1000 work.run on a signalled object: every body finishes on this
//      task before work.run returns, and no frame is allocated (the
//      per-CPU frame counters, sched_cpu_stat key 7, do not move);
//   2. 1000 work.start of the same continuation: 1000 frames, each body
//      on an executor; timed until the last one is done;
//   3. 200 work.run on an unsignalled object: each hands off at its wait
//      (200 frames, none done yet), and one work.wake completes them all
//      on the executors with the right sum.
// Prints "work.run: <n> ready runs <f> frames <x> ns/run, work.start: <n>
// starts <f> frames <y> ns/start, <m> suspending runs <f> frames".
module {
  // Two wait objects (32 B each): 0 ready, 1 parked.
  llvm.mlir.global internal @lr_objs(dense<0> : tensor<8xi64>) {alignment = 16 : i64} : !llvm.array<8 x i64>
  // 0 sum, 1 done.
  llvm.mlir.global internal @lr_counts(dense<0> : tensor<2xi64>) {alignment = 8 : i64} : !llvm.array<2 x i64>
  llvm.mlir.global internal constant @m_run("work.run: \00") : !llvm.array<11 x i8>
  llvm.mlir.global internal constant @m_ready(" ready runs \00") : !llvm.array<13 x i8>
  llvm.mlir.global internal constant @m_frames(" frames \00") : !llvm.array<9 x i8>
  llvm.mlir.global internal constant @m_nsrun(" ns/run, work.start: \00") : !llvm.array<22 x i8>
  llvm.mlir.global internal constant @m_starts(" starts \00") : !llvm.array<9 x i8>
  llvm.mlir.global internal constant @m_nsstart(" ns/start, \00") : !llvm.array<12 x i8>
  llvm.mlir.global internal constant @m_susp(" suspending runs \00") : !llvm.array<18 x i8>
  llvm.mlir.global internal constant @m_end(" frames\0A\00") : !llvm.array<9 x i8>

  llvm.func @wait_init(!llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @sched_cpu_stat(i64, i64) -> i64
  llvm.mlir.global external @cpu_count() : i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  func.func private @lr_obj(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @lr_objs : !llvm.ptr
    %c4 = arith.constant 4 : i64
    %o = arith.muli %i, %c4 : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @lr_count(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @lr_counts : !llvm.ptr
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @lr_reset() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %s = func.call @lr_count(%c0) : (i64) -> !llvm.ptr
    %d = func.call @lr_count(%c1) : (i64) -> !llvm.ptr
    llvm.store %c0, %s atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.store %c0, %d atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }
  func.func private @lr_load(%i: i64) -> i64 {
    %p = func.call @lr_count(%i) : (i64) -> !llvm.ptr
    %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  // Frames allocated so far on all CPUs.
  func.func private @lr_frames() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %t = scf.for %c = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %f = llvm.call @sched_cpu_stat(%c, %c7) : (i64, i64) -> i64
      %a1 = arith.addi %a, %f : i64
      scf.yield %a1 : i64
    }
    return %t : i64
  }

  // Until `n` bodies are done, at most 5 s.
  func.func private @lr_wait_done(%n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5000 = arith.constant 5000 : i64
    %ms = arith.constant 1000000 : i64
    %t = scf.while (%k = %c0) : (i64) -> i64 {
      %d = func.call @lr_load(%c1) : (i64) -> i64
      %short = arith.cmpi ult, %d, %n : i64
      %left = arith.cmpi ult, %k, %c5000 : i64
      %go = arith.andi %short, %left : i1
      scf.condition(%go) %k : i64
    } do {
    ^bb0(%k: i64):
      %s = llvm.call @sleep_ns(%ms) : (i64) -> i1
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1 : i64
    }
    return
  }

  func.func private @quick(%o: !llvm.ptr) attributes {work.continuation} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %v = work.wait %o
    %s = func.call @lr_count(%c0) : (i64) -> !llvm.ptr
    %o0 = llvm.atomicrmw add %s, %v acq_rel : !llvm.ptr, i64
    %d = func.call @lr_count(%c1) : (i64) -> !llvm.ptr
    %o1 = llvm.atomicrmw add %d, %c1 acq_rel : !llvm.ptr, i64
    return
  }

  func.func @test_work_run_lazy() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %n = arith.constant 1000 : i64
    %m = arith.constant 200 : i64
    %ready = func.call @lr_obj(%c0) : (i64) -> !llvm.ptr
    %parked = func.call @lr_obj(%c1) : (i64) -> !llvm.ptr
    llvm.call @wait_init(%ready) : (!llvm.ptr) -> ()
    llvm.call @wait_init(%parked) : (!llvm.ptr) -> ()
    work.wake %ready, %c3

    // 1. Ready runs: done synchronously, no frame.
    func.call @lr_reset() : () -> ()
    %f0 = func.call @lr_frames() : () -> i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      work.run @quick(%ready) io
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %f1 = func.call @lr_frames() : () -> i64
    %d1 = func.call @lr_load(%c1) : (i64) -> i64
    %s1 = func.call @lr_load(%c0) : (i64) -> i64
    %rf = arith.subi %f1, %f0 : i64
    %e0 = func.call @t_expect_eq(%c0, %d1, %n, %c1) : (i64, i64, i64, i64) -> i64
    %s1w = arith.muli %n, %c3 : i64
    %c2 = arith.constant 2 : i64
    %e1 = func.call @t_expect_eq(%e0, %s1, %s1w, %c2) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %rf, %c0, %c3) : (i64, i64, i64, i64) -> i64

    // 2. The same continuation through work.start: a frame each.
    func.call @lr_reset() : () -> ()
    %f2 = func.call @lr_frames() : () -> i64
    %t2 = llvm.call @monotonic_ns() : () -> i64
    %started = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %ok = work.start @quick(%ready) io
      %k1 = arith.addi %k, %c1 : i64
      %k2 = arith.select %ok, %k1, %k : i64
      scf.yield %k2 : i64
    }
    func.call @lr_wait_done(%n) : (i64) -> ()
    %t3 = llvm.call @monotonic_ns() : () -> i64
    %f3 = func.call @lr_frames() : () -> i64
    %d3 = func.call @lr_load(%c1) : (i64) -> i64
    %sf = arith.subi %f3, %f2 : i64
    %c4 = arith.constant 4 : i64
    %e3 = func.call @t_expect_eq(%e2, %started, %n, %c4) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %d3, %n, %c5) : (i64, i64, i64, i64) -> i64
    %c6 = arith.constant 6 : i64
    %e5 = func.call @t_expect_eq(%e4, %sf, %n, %c6) : (i64, i64, i64, i64) -> i64

    // 3. Suspending runs: a frame each, handed off at the wait.
    func.call @lr_reset() : () -> ()
    %f4 = func.call @lr_frames() : () -> i64
    scf.for %i = %c0 to %m step %c1 : i64 {
      work.run @quick(%parked) io
    }
    %f5 = func.call @lr_frames() : () -> i64
    %d5 = func.call @lr_load(%c1) : (i64) -> i64
    %pf = arith.subi %f5, %f4 : i64
    %c7 = arith.constant 7 : i64
    %e6 = func.call @t_expect_eq(%e5, %d5, %c0, %c7) : (i64, i64, i64, i64) -> i64
    %c8 = arith.constant 8 : i64
    %e7 = func.call @t_expect_eq(%e6, %pf, %m, %c8) : (i64, i64, i64, i64) -> i64
    work.wake %parked, %c5
    func.call @lr_wait_done(%m) : (i64) -> ()
    %d6 = func.call @lr_load(%c1) : (i64) -> i64
    %s6 = func.call @lr_load(%c0) : (i64) -> i64
    %c9 = arith.constant 9 : i64
    %e8 = func.call @t_expect_eq(%e7, %d6, %m, %c9) : (i64, i64, i64, i64) -> i64
    %s6w = arith.muli %m, %c5 : i64
    %c10 = arith.constant 10 : i64
    %e9 = func.call @t_expect_eq(%e8, %s6, %s6w, %c10) : (i64, i64, i64, i64) -> i64

    %run_ns = arith.subi %t1, %t0 : i64
    %start_ns = arith.subi %t3, %t2 : i64
    %per_run = arith.divui %run_ns, %n : i64
    %per_start = arith.divui %start_ns, %n : i64
    %a = llvm.mlir.addressof @m_run : !llvm.ptr
    llvm.call @puts(%a) : (!llvm.ptr) -> ()
    llvm.call @putu64(%n) : (i64) -> ()
    %b = llvm.mlir.addressof @m_ready : !llvm.ptr
    llvm.call @puts(%b) : (!llvm.ptr) -> ()
    llvm.call @putu64(%rf) : (i64) -> ()
    %fr = llvm.mlir.addressof @m_frames : !llvm.ptr
    llvm.call @puts(%fr) : (!llvm.ptr) -> ()
    llvm.call @putu64(%per_run) : (i64) -> ()
    %c = llvm.mlir.addressof @m_nsrun : !llvm.ptr
    llvm.call @puts(%c) : (!llvm.ptr) -> ()
    llvm.call @putu64(%started) : (i64) -> ()
    %st = llvm.mlir.addressof @m_starts : !llvm.ptr
    llvm.call @puts(%st) : (!llvm.ptr) -> ()
    llvm.call @putu64(%sf) : (i64) -> ()
    llvm.call @puts(%fr) : (!llvm.ptr) -> ()
    llvm.call @putu64(%per_start) : (i64) -> ()
    %ns = llvm.mlir.addressof @m_nsstart : !llvm.ptr
    llvm.call @puts(%ns) : (!llvm.ptr) -> ()
    llvm.call @putu64(%m) : (i64) -> ()
    %su = llvm.mlir.addressof @m_susp : !llvm.ptr
    llvm.call @puts(%su) : (!llvm.ptr) -> ()
    llvm.call @putu64(%pf) : (i64) -> ()
    %en = llvm.mlir.addressof @m_end : !llvm.ptr
    llvm.call @puts(%en) : (!llvm.ptr) -> ()
    return %e9 : i64
  }
}
