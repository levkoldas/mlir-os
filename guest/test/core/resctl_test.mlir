// Joint resource controller tests (core/resctl.mlir).
//
// test_resctl_step: resctl_step on chosen observations.  A 5 ms queue
//   delay raises the CPU level after 3 periods and again after 3 more
//   (background level 2, read-ahead halved); two loud periods then a
//   quiet one change nothing; 9 quiet periods keep level 2 and the 10th
//   lowers it; medium memory pressure alone gives background level 1 and
//   halves read-ahead.
// test_resctl_overload: three spinning batch tasks per CPU for 1.5 s make
//   resctl_level() >= 1 within 1.2 s, and the audio meter's refresh
//   period (meter_period) is then at least 100 ms; within 3 s after they
//   end it is 0 again and the period 50 ms.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @resctl_step(!llvm.ptr, !llvm.ptr)
  llvm.func @resctl_level() -> i64
  llvm.func @meter_period() -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64

  // obs := {qdelay, 0, mem}; n steps.
  func.func private @steps(%s: !llvm.ptr, %o: !llvm.ptr, %q: i64, %mem: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    layout.store %q, %o, @rc_obs::@qdelay : i64, !llvm.ptr
    layout.store %c0, %o, @rc_obs::@load16 : i64, !llvm.ptr
    layout.store %mem, %o, @rc_obs::@mem : i64, !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      llvm.call @resctl_step(%s, %o) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  func.func private @fresh() -> !llvm.ptr {
    %sz = layout.size @rc_state
    %s = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    return %s : !llvm.ptr
  }

  func.func private @get(%s: !llvm.ptr, %k: i64) -> i64 {
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %v = layout.load %s, @rc_state::@cpu : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 1 {
      %v = layout.load %s, @rc_state::@level : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    default {
      %v = layout.load %s, @rc_state::@ra_shift : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // err, or code when field k of s is not want.
  func.func private @want(%e: i64, %s: !llvm.ptr, %k: i64, %want: i64, %code: i64) -> i64 {
    %v = func.call @get(%s, %k) : (!llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %v, %want : i64
    %r = llvm.call @t_expect(%e, %ok, %code) : (i64, i1, i64) -> i64
    return %r : i64
  }

  func.func @test_resctl_step() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %ms5 = arith.constant 5000000 : i64
    %osz = layout.size @rc_obs
    %o = llvm.call @alloc_zeroed(%osz) : (i64) -> !llvm.ptr
    // Rising: 3 loud periods per step.
    %s = func.call @fresh() : () -> !llvm.ptr
    func.call @steps(%s, %o, %ms5, %c0, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    %e1 = func.call @want(%c0, %s, %c0, %c0, %c1) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    func.call @steps(%s, %o, %ms5, %c0, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    %e2 = func.call @want(%e1, %s, %c0, %c1, %c2) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    func.call @steps(%s, %o, %ms5, %c0, %c3) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    %e3 = func.call @want(%e2, %s, %c1, %c2, %c3) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %e4 = func.call @want(%e3, %s, %c2, %c1, %c3) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    // Falling: 10 quiet periods per step.
    func.call @steps(%s, %o, %c0, %c0, %c9) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    %e5 = func.call @want(%e4, %s, %c0, %c2, %c7) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    func.call @steps(%s, %o, %c0, %c0, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    %c8 = arith.constant 8 : i64
    %e6 = func.call @want(%e5, %s, %c0, %c1, %c8) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    // A burst: two loud periods and a quiet one.
    %b = func.call @fresh() : () -> !llvm.ptr
    func.call @steps(%b, %o, %ms5, %c0, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    func.call @steps(%b, %o, %c0, %c0, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    func.call @steps(%b, %o, %ms5, %c0, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    %e7 = func.call @want(%e6, %b, %c0, %c0, %c9) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    // Memory pressure alone.
    func.call @steps(%b, %o, %c0, %c2, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    %e8 = func.call @want(%e7, %b, %c1, %c1, %c10) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %c11 = arith.constant 11 : i64
    %e9 = func.call @want(%e8, %b, %c2, %c1, %c11) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    llvm.call @free(%o) : (!llvm.ptr) -> ()
    return %e9 : i64
  }

  func.func private @spin_for(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %ns = arith.constant 1500000000 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %end = arith.addi %t0, %ns : i64
    scf.while : () -> () {
      %t = llvm.call @monotonic_ns() : () -> i64
      %more = arith.cmpi slt, %t, %end : i64
      scf.condition(%more)
    } do {
      native.pause
      scf.yield
    }
    return %c0 : i64
  }

  // Polls every 50 ms for at most `limit` ns until (level >= 1) == loud;
  // returns the meter period seen then, or 0 on timeout.
  func.func private @await_level(%loud: i1, %limit: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ms50 = arith.constant 50000000 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %end = arith.addi %t0, %limit : i64
    %r = scf.while (%got = %c0) : (i64) -> i64 {
      %lv = llvm.call @resctl_level() : () -> i64
      %hi = arith.cmpi sge, %lv, %c1 : i64
      %match = arith.cmpi eq, %hi, %loud : i1
      %p = llvm.call @meter_period() : () -> i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %late = arith.cmpi sge, %now, %end : i64
      %val = arith.select %match, %p, %c0 : i64
      %stop = arith.ori %match, %late : i1
      %true = arith.constant true
      %go = arith.xori %stop, %true : i1
      scf.if %go {
        %s = llvm.call @sleep_ns(%ms50) : (i64) -> i1
      }
      scf.condition(%go) %val : i64
    } do {
    ^bb0(%v: i64):
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @test_resctl_overload() -> i64 attributes {test.cases = "base", test.timeout_ms = 60000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c64 = arith.constant 64 : i64
    %t = arith.constant true
    %f = arith.constant false
    %s12 = arith.constant 1200000000 : i64
    %s3 = arith.constant 3000000000 : i64
    %ms100 = arith.constant 100000000 : i64
    %ms50 = arith.constant 50000000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %k0 = arith.muli %n, %c3 : i64
    %k = arith.minui %k0, %c64 : i64
    %ts = llvm.alloca %c64 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %k step %c1 : i64 {
      %tk = work.spawn @spin_for(%z) batch
      %p = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %tk, %p : !llvm.ptr, !llvm.ptr
    }
    %p1 = func.call @await_level(%t, %s12) : (i1, i64) -> i64
    scf.for %i = %c0 to %k step %c1 : i64 {
      %p = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %tk = llvm.load %p : !llvm.ptr -> !llvm.ptr
      %r = work.join %tk
    }
    %ok1 = arith.cmpi sge, %p1, %ms100 : i64
    %e1 = llvm.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %p2 = func.call @await_level(%f, %s3) : (i1, i64) -> i64
    %ok2 = arith.cmpi eq, %p2, %ms50 : i64
    %e2 = llvm.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    return %e2 : i64
  }
}
