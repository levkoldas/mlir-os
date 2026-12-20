// Memory pressure levels and the shrinker registry (guest/core/pressure.mlir).
//
// test_pressure_parallel: two shrinkers that each stay 50 ms inside their
// call (sleeping) run in one reclaim round; both are inside at the same
// time (the round runs its shrinkers in parallel), the round returns at
// least their 2 x 3 pages, and it prints
// "pressure: 2 shrinkers of 50 ms in <ms> ms".
module {
  llvm.func @pressure_total_pages() -> i64
  llvm.func @pressure_level_for(i64, i64) -> i64
  llvm.func @pressure_level() -> i64
  llvm.func @pressure_register(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @pressure_reclaim(i64) -> i64
  llvm.func @phys_free_pages() -> i64
  llvm.mlir.global internal @seen(0 : i64) : i64
  llvm.mlir.global internal @armed(0 : i64) {alignment = 8 : i64} : i64
  // Parallel round: armed flag, shrinkers inside now, most inside at once.
  llvm.mlir.global internal @par(dense<0> : tensor<3xi64>) {alignment = 64 : i64} : !llvm.array<3 x i64>
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal constant @m_par("pressure: 2 shrinkers of 50 ms in \00")
  llvm.mlir.global internal constant @m_ms(" ms\0A\00")
  llvm.mlir.global internal constant @m_one("one CPU\00")
  llvm.func @pressure_unregister(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  func.func private @t_skip(!llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64

  // Thresholds at total/8, total/16, total/32.
  func.func @test_pressure_levels() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %t = arith.constant 3200 : i64
    %f400 = arith.constant 400 : i64
    %f399 = arith.constant 399 : i64
    %f200 = arith.constant 200 : i64
    %f199 = arith.constant 199 : i64
    %f100 = arith.constant 100 : i64
    %f99 = arith.constant 99 : i64
    %a = llvm.call @pressure_level_for(%f400, %t) : (i64, i64) -> i64
    %b = llvm.call @pressure_level_for(%f399, %t) : (i64, i64) -> i64
    %c = llvm.call @pressure_level_for(%f200, %t) : (i64, i64) -> i64
    %d = llvm.call @pressure_level_for(%f199, %t) : (i64, i64) -> i64
    %e = llvm.call @pressure_level_for(%f100, %t) : (i64, i64) -> i64
    %f = llvm.call @pressure_level_for(%f99, %t) : (i64, i64) -> i64
    %ta = arith.cmpi eq, %a, %c0 : i64
    %tb = arith.cmpi eq, %b, %c1 : i64
    %tc = arith.cmpi eq, %c, %c1 : i64
    %td = arith.cmpi eq, %d, %c2 : i64
    %te = arith.cmpi eq, %e, %c2 : i64
    %tf = arith.cmpi eq, %f, %c3 : i64
    %x1 = arith.andi %ta, %tb : i1
    %x2 = arith.andi %x1, %tc : i1
    %x3 = arith.andi %x2, %td : i1
    %x4 = arith.andi %x3, %te : i1
    %x5 = arith.andi %x4, %tf : i1
    // The booted system: RAM known, free below it, no pressure.
    %total = llvm.call @pressure_total_pages() : () -> i64
    %free = llvm.call @phys_free_pages() : () -> i64
    %lvl = llvm.call @pressure_level() : () -> i64
    %y1 = arith.cmpi ugt, %total, %c0 : i64
    %y2 = arith.cmpi ult, %free, %total : i64
    %y3 = arith.cmpi eq, %lvl, %c0 : i64
    %y12 = arith.andi %y1, %y2 : i1
    %y = arith.andi %y12, %y3 : i1
    %ok = arith.andi %x5, %y : i1
    %neg = arith.constant -1 : i64
    %r = arith.select %ok, %c0, %neg : i64
    return %r : i64
  }

  // Test shrinker: while @armed, records the level and the context and
  // releases 7 pages; disarmed (shrinkers stay registered) it does nothing.
  func.func private @shrink(%ctx: !llvm.ptr, %level: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %ag = llvm.mlir.addressof @armed : !llvm.ptr
    %a = llvm.load %ag atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %on = arith.cmpi ne, %a, %c0 : i64
    %r = scf.if %on -> (i64) {
      %g = llvm.mlir.addressof @seen : !llvm.ptr
      %ci = llvm.ptrtoint %ctx : !llvm.ptr to i64
      %v = arith.addi %ci, %level : i64
      llvm.store %v, %g : i64, !llvm.ptr
      %c7 = arith.constant 7 : i64
      scf.yield %c7 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @test_pressure_shrinkers() -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %c1000 = arith.constant 1000 : i64
    %c1 = arith.constant 1 : i64
    %fp = work.fn_addr @shrink
    %ctx = llvm.inttoptr %c1000 : i64 to !llvm.ptr
    %g = llvm.mlir.addressof @seen : !llvm.ptr
    llvm.store %c0, %g : i64, !llvm.ptr
    %base = llvm.call @pressure_reclaim(%c2) : (i64) -> i64
    %ag = llvm.mlir.addressof @armed : !llvm.ptr
    llvm.store %c1, %ag atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %reg = llvm.call @pressure_register(%fp, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
    %with = llvm.call @pressure_reclaim(%c2) : (i64) -> i64
    %s = llvm.load %g : !llvm.ptr -> i64
    llvm.store %c0, %ag atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.store %c0, %g : i64, !llvm.ptr
    %after = llvm.call @pressure_reclaim(%c2) : (i64) -> i64
    %s2 = llvm.load %g : !llvm.ptr -> i64
    %t1 = arith.cmpi eq, %reg, %c0 : i64
    // The sum includes this shrinker's 7; the other shrinkers (scratch
    // arenas, the meshing pool) return what became reclaimable since the
    // previous round, which may be less than in the round before, so only
    // the lower bound holds.
    %t2 = arith.cmpi sge, %with, %c7 : i64
    %e = arith.constant 1002 : i64
    %t3 = arith.cmpi eq, %s, %e : i64
    %t4 = arith.cmpi eq, %s2, %c0 : i64
    %t5 = arith.cmpi sge, %after, %c0 : i64
    %a1 = arith.andi %t1, %t2 : i1
    %a2 = arith.andi %a1, %t3 : i1
    %a3 = arith.andi %a2, %t4 : i1
    %a4 = arith.andi %a3, %t5 : i1
    %neg = arith.constant -1 : i64
    %r = arith.select %a4, %c0, %neg : i64
    return %r : i64
  }

  // While armed: count itself inside, record the most inside at once,
  // sleep 50 ms, leave; releases 3 pages.
  func.func private @slow_shrink(%ctx: !llvm.ptr, %level: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @par : !llvm.ptr
    %a = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %on = arith.cmpi ne, %a, %c0 : i64
    %r = scf.if %on -> (i64) {
      %ip = llvm.getelementptr %g[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %mp = llvm.getelementptr %g[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %old = llvm.atomicrmw add %ip, %c1 seq_cst : !llvm.ptr, i64
      %now = arith.addi %old, %c1 : i64
      %m = llvm.atomicrmw max %mp, %now seq_cst : !llvm.ptr, i64
      %ns = arith.constant 50000000 : i64
      %s = llvm.call @sleep_ns(%ns) : (i64) -> i1
      %d = llvm.atomicrmw sub %ip, %c1 seq_cst : !llvm.ptr, i64
      %c3 = arith.constant 3 : i64
      scf.yield %c3 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @test_pressure_parallel() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %one = arith.cmpi ult, %n, %c2 : i64
    %r = scf.if %one -> (i64) {
      %m = llvm.mlir.addressof @m_one : !llvm.ptr
      %sk = func.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %sk : i64
    } else {
      %fp = work.fn_addr @slow_shrink
      %x1 = llvm.inttoptr %c1 : i64 to !llvm.ptr
      %x2 = llvm.inttoptr %c2 : i64 to !llvm.ptr
      %r1 = llvm.call @pressure_register(%fp, %x1) : (!llvm.ptr, !llvm.ptr) -> i64
      %r2 = llvm.call @pressure_register(%fp, %x2) : (!llvm.ptr, !llvm.ptr) -> i64
      %e1 = arith.cmpi eq, %r1, %c0 : i64
      %e2 = arith.cmpi eq, %r2, %c0 : i64
      %acc0 = func.call @t_expect(%c0, %e1, %c1) : (i64, i1, i64) -> i64
      %acc1 = func.call @t_expect(%acc0, %e2, %c2) : (i64, i1, i64) -> i64
      %g = llvm.mlir.addressof @par : !llvm.ptr
      llvm.store %c1, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %pages = llvm.call @pressure_reclaim(%c2) : (i64) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %u1 = llvm.call @pressure_unregister(%fp, %x1) : (!llvm.ptr, !llvm.ptr) -> i64
      %u2 = llvm.call @pressure_unregister(%fp, %x2) : (!llvm.ptr, !llvm.ptr) -> i64
      %mp = llvm.getelementptr %g[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %most = llvm.load %mp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %both = arith.cmpi eq, %most, %c2 : i64
      %acc2 = func.call @t_expect(%acc1, %both, %c3) : (i64, i1, i64) -> i64
      %enough = arith.cmpi sge, %pages, %c6 : i64
      %acc3 = func.call @t_expect(%acc2, %enough, %c4) : (i64, i1, i64) -> i64
      %dt = arith.subi %t1, %t0 : i64
      %ms = arith.constant 1000000 : i64
      %dms = arith.divui %dt, %ms : i64
      %m = llvm.mlir.addressof @m_par : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @putu64(%dms) : (i64) -> ()
      %mm = llvm.mlir.addressof @m_ms : !llvm.ptr
      llvm.call @puts(%mm) : (!llvm.ptr) -> ()
      scf.yield %acc3 : i64
    }
    return %r : i64
  }
}
