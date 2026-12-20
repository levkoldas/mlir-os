// Shared helpers of the data-parallel library benchmarks and their
// correctness tests (guest/test/lib/**).
//
//   t_fill_bytes(p, n, seed)        n pseudo-random bytes (xorshift64, the
//                                   high byte of each state; seed != 0)
//   t_best3_ns(fn, ctx) -> ns       best of three wall times (monotonic_ns)
//                                   of fn(ctx), fn: (ptr) -> ()
//   t_best3_serial_ns(fn, ctx) -> ns  the same with preemption disabled
//                                   around each run: sched_may_block is
//                                   false, so a routine that splits its
//                                   input runs its serial path (the
//                                   production code below its cutoff)
//   t_bench_line(name, n, serial_ns, par_ns)
//       prints "bench <name> n <n> serial_us <s> par_us <p> speedup_x100 <x>"
//       (x = 100 serial / par), the record the guest/lib headers quote
// All O(1) apart from t_fill_bytes O(n) and the callbacks.
module {
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()
  llvm.mlir.global internal constant @m_bench("bench \00")
  llvm.mlir.global internal constant @m_n(" n \00")
  llvm.mlir.global internal constant @m_ser(" serial_us \00")
  llvm.mlir.global internal constant @m_par(" par_us \00")
  llvm.mlir.global internal constant @m_sp(" speedup_x100 \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")

  func.func @t_fill_bytes(%p: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %c17 = arith.constant 17 : i64
    %c56 = arith.constant 56 : i64
    %e = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %a = arith.shli %x, %c13 : i64
      %x1 = arith.xori %x, %a : i64
      %b = arith.shrui %x1, %c7 : i64
      %x2 = arith.xori %x1, %b : i64
      %c = arith.shli %x2, %c17 : i64
      %x3 = arith.xori %x2, %c : i64
      %v = arith.shrui %x3, %c56 : i64
      %t = arith.trunci %v : i64 to i8
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %t, %q : i8, !llvm.ptr
      scf.yield %x3 : i64
    }
    return
  }

  func.func @t_best3_ns(%fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %max = arith.constant 9223372036854775807 : i64
    %best = scf.for %i = %c0 to %c3 step %c1 iter_args(%b = %max) -> (i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      llvm.call %fn(%ctx) : !llvm.ptr, (!llvm.ptr) -> ()
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %d = arith.subi %t1, %t0 : i64
      %b1 = arith.minsi %b, %d : i64
      scf.yield %b1 : i64
    }
    return %best : i64
  }

  func.func @t_best3_serial_ns(%fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %max = arith.constant 9223372036854775807 : i64
    %best = scf.for %i = %c0 to %c3 step %c1 iter_args(%b = %max) -> (i64) : i64 {
      llvm.call @preempt_disable() : () -> ()
      %t0 = llvm.call @monotonic_ns() : () -> i64
      llvm.call %fn(%ctx) : !llvm.ptr, (!llvm.ptr) -> ()
      %t1 = llvm.call @monotonic_ns() : () -> i64
      llvm.call @preempt_enable() : () -> ()
      %d = arith.subi %t1, %t0 : i64
      %b1 = arith.minsi %b, %d : i64
      scf.yield %b1 : i64
    }
    return %best : i64
  }

  func.func @t_bench_line(%name: !llvm.ptr, %n: i64, %ts: i64, %tp: i64) {
    %c1 = arith.constant 1 : i64
    %c100 = arith.constant 100 : i64
    %c1000 = arith.constant 1000 : i64
    %m0 = llvm.mlir.addressof @m_bench : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @puts(%name) : (!llvm.ptr) -> ()
    %m1 = llvm.mlir.addressof @m_n : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%n) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_ser : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    %us = arith.divui %ts, %c1000 : i64
    llvm.call @putu64(%us) : (i64) -> ()
    %m3 = llvm.mlir.addressof @m_par : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    %up = arith.divui %tp, %c1000 : i64
    llvm.call @putu64(%up) : (i64) -> ()
    %m4 = llvm.mlir.addressof @m_sp : !llvm.ptr
    llvm.call @puts(%m4) : (!llvm.ptr) -> ()
    %t100 = arith.muli %ts, %c100 : i64
    %tp1 = arith.maxui %tp, %c1 : i64
    %sp = arith.divui %t100, %tp1 : i64
    llvm.call @putu64(%sp) : (i64) -> ()
    %m5 = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%m5) : (!llvm.ptr) -> ()
    return
  }
}
