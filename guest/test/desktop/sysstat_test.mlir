// System statistics (desktop/sysstat.mlir): utilisation, rates, memory,
// store and per-CPU values derived from synthetic counter readings,
// including rounding, a counter that went backwards, a CPU absent from
// the previous reading and empty intervals (test_sysstat_derive); the
// sampler's subscription life cycle on the live system: callbacks about
// once a second with consistent snapshots while subscribed, then no
// timer, no sample and no callback once the last subscriber left
// (test_sysstat_subscribe).
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @sysstat_util(i64, i64) -> i64
  llvm.func @sysstat_rate(i64, i64) -> i64
  llvm.func @sysstat_derive(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @sysstat_start() -> i64
  llvm.func @sysstat_subscribe(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sysstat_unsubscribe(i64) -> i64
  llvm.func @sysstat_snapshot(!llvm.ptr) -> i64
  llvm.func @sysstat_stat(i64) -> i64

  // Callbacks seen and the last snapshot's seq (test_sysstat_subscribe).
  llvm.mlir.global internal @sst_calls(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @sst_seq(0 : i64) {alignment = 8 : i64} : i64

  func.func private @sst_cb(%ctx: !llvm.ptr, %snap: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %calls = llvm.mlir.addressof @sst_calls : !llvm.ptr
    %o = llvm.atomicrmw add %calls, %c1 acq_rel : !llvm.ptr, i64
    %seq = layout.load %snap, @sysstat_snap::@seq : !llvm.ptr -> i64
    %sp = llvm.mlir.addressof @sst_seq : !llvm.ptr
    llvm.store %seq, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func @test_sysstat_derive() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %c20 = arith.constant 20 : i64
    %c42 = arith.constant 42 : i64
    %c50 = arith.constant 50 : i64
    %c100 = arith.constant 100 : i64
    %c250 = arith.constant 250 : i64
    %c1000 = arith.constant 1000 : i64
    %ms = arith.constant 1000000 : i64
    %sec = arith.constant 1000000000 : i64
    %rsz = layout.size @sysstat_raw
    %ssz = layout.size @sysstat_snap
    %p = llvm.call @alloc_zeroed(%rsz) : (i64) -> !llvm.ptr
    %c = llvm.call @alloc_zeroed(%rsz) : (i64) -> !llvm.ptr
    %s = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    // Previous: t = 1 s, 2 CPUs; current: t = 2 s, 3 CPUs.
    layout.store %sec, %p, @sysstat_raw::@t_ns : i64, !llvm.ptr
    %t2 = arith.muli %sec, %c2 : i64
    layout.store %t2, %c, @sysstat_raw::@t_ns : i64, !llvm.ptr
    layout.store %c2, %p, @sysstat_raw::@ncpu : i64, !llvm.ptr
    layout.store %c3, %c, @sysstat_raw::@ncpu : i64, !llvm.ptr
    // CPU 0: +250 ms busy, +750 ms idle -> 250; CPU 1: +999 / +1 -> 999;
    // CPU 2 (new): 500 / 500 -> 500; all: 1749 / 3000 -> 583.
    %b00 = arith.muli %c100, %ms : i64
    %i00 = arith.muli %c1000, %ms : i64
    %b01 = arith.muli %c50, %ms : i64
    %i01 = arith.muli %c20, %ms : i64
    layout.store %b00, %p, @sysstat_raw::@busy[%c0] : i64, !llvm.ptr
    layout.store %i00, %p, @sysstat_raw::@idle[%c0] : i64, !llvm.ptr
    layout.store %b01, %p, @sysstat_raw::@busy[%c1] : i64, !llvm.ptr
    layout.store %i01, %p, @sysstat_raw::@idle[%c1] : i64, !llvm.ptr
    // Stale values in the previous reading's slot 2 must be ignored.
    layout.store %sec, %p, @sysstat_raw::@busy[%c2] : i64, !llvm.ptr
    %b10 = arith.constant 350000000 : i64
    %i10 = arith.constant 1750000000 : i64
    %b11 = arith.constant 1049000000 : i64
    %i11 = arith.constant 21000000 : i64
    %h = arith.constant 500000000 : i64
    layout.store %b10, %c, @sysstat_raw::@busy[%c0] : i64, !llvm.ptr
    layout.store %i10, %c, @sysstat_raw::@idle[%c0] : i64, !llvm.ptr
    layout.store %b11, %c, @sysstat_raw::@busy[%c1] : i64, !llvm.ptr
    layout.store %i11, %c, @sysstat_raw::@idle[%c1] : i64, !llvm.ptr
    layout.store %h, %c, @sysstat_raw::@busy[%c2] : i64, !llvm.ptr
    layout.store %h, %c, @sysstat_raw::@idle[%c2] : i64, !llvm.ptr
    // rx +1.5 MB; tx went backwards; 300 switches, 4500 interrupts.
    %rx1 = arith.constant 1500000 : i64
    layout.store %rx1, %c, @sysstat_raw::@rx : i64, !llvm.ptr
    layout.store %c100, %p, @sysstat_raw::@tx : i64, !llvm.ptr
    layout.store %c50, %c, @sysstat_raw::@tx : i64, !llvm.ptr
    layout.store %c1000, %p, @sysstat_raw::@switches : i64, !llvm.ptr
    %sw1 = arith.constant 1300 : i64
    layout.store %sw1, %c, @sysstat_raw::@switches : i64, !llvm.ptr
    %ir1 = arith.constant 4500 : i64
    layout.store %ir1, %c, @sysstat_raw::@irqs : i64, !llvm.ptr
    layout.store %c1000, %c, @sysstat_raw::@total_pages : i64, !llvm.ptr
    layout.store %c250, %c, @sysstat_raw::@free_pages : i64, !llvm.ptr
    layout.store %c10, %c, @sysstat_raw::@store_segs : i64, !llvm.ptr
    layout.store %c4, %c, @sysstat_raw::@store_free : i64, !llvm.ptr
    layout.store %c3, %c, @sysstat_raw::@runnable : i64, !llvm.ptr
    layout.store %c42, %c, @sysstat_raw::@tasks : i64, !llvm.ptr
    layout.store %c1, %c, @sysstat_raw::@link : i64, !llvm.ptr
    llvm.call @sysstat_derive(%p, %c, %s) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %v0 = layout.load %s, @sysstat_snap::@cpu_each[%c0] : !llvm.ptr -> i64
    %v1 = layout.load %s, @sysstat_snap::@cpu_each[%c1] : !llvm.ptr -> i64
    %v2 = layout.load %s, @sysstat_snap::@cpu_each[%c2] : !llvm.ptr -> i64
    %va = layout.load %s, @sysstat_snap::@cpu_pm : !llvm.ptr -> i64
    %e0 = func.call @t_expect_eq(%c0, %v0, %c250, %c1) : (i64, i64, i64, i64) -> i64
    %w999 = arith.constant 999 : i64
    %e1 = func.call @t_expect_eq(%e0, %v1, %w999, %c2) : (i64, i64, i64, i64) -> i64
    %w500 = arith.constant 500 : i64
    %e2 = func.call @t_expect_eq(%e1, %v2, %w500, %c3) : (i64, i64, i64, i64) -> i64
    %w583 = arith.constant 583 : i64
    %e3 = func.call @t_expect_eq(%e2, %va, %w583, %c4) : (i64, i64, i64, i64) -> i64
    %dt = layout.load %s, @sysstat_snap::@dt_ns : !llvm.ptr -> i64
    %e4 = func.call @t_expect_eq(%e3, %dt, %sec, %c5) : (i64, i64, i64, i64) -> i64
    %rx = layout.load %s, @sysstat_snap::@rx_bps : !llvm.ptr -> i64
    %tx = layout.load %s, @sysstat_snap::@tx_bps : !llvm.ptr -> i64
    %e5 = func.call @t_expect_eq(%e4, %rx, %rx1, %c6) : (i64, i64, i64, i64) -> i64
    %e6 = func.call @t_expect_eq(%e5, %tx, %c0, %c7) : (i64, i64, i64, i64) -> i64
    %sw = layout.load %s, @sysstat_snap::@switches_ps : !llvm.ptr -> i64
    %ir = layout.load %s, @sysstat_snap::@irqs_ps : !llvm.ptr -> i64
    %w300 = arith.constant 300 : i64
    %e7 = func.call @t_expect_eq(%e6, %sw, %w300, %c8) : (i64, i64, i64, i64) -> i64
    %e8 = func.call @t_expect_eq(%e7, %ir, %ir1, %c9) : (i64, i64, i64, i64) -> i64
    %mt = layout.load %s, @sysstat_snap::@mem_total : !llvm.ptr -> i64
    %mu = layout.load %s, @sysstat_snap::@mem_used : !llvm.ptr -> i64
    %wmt = arith.constant 4096000 : i64
    %wmu = arith.constant 3072000 : i64
    %e9 = func.call @t_expect_eq(%e8, %mt, %wmt, %c10) : (i64, i64, i64, i64) -> i64
    %e10 = func.call @t_expect_eq(%e9, %mu, %wmu, %c11) : (i64, i64, i64, i64) -> i64
    %stt = layout.load %s, @sysstat_snap::@store_total : !llvm.ptr -> i64
    %stu = layout.load %s, @sysstat_snap::@store_used : !llvm.ptr -> i64
    %wst = arith.constant 41943040 : i64
    %wsu = arith.constant 25165824 : i64
    %e11 = func.call @t_expect_eq(%e10, %stt, %wst, %c12) : (i64, i64, i64, i64) -> i64
    %e12 = func.call @t_expect_eq(%e11, %stu, %wsu, %c13) : (i64, i64, i64, i64) -> i64
    %run = layout.load %s, @sysstat_snap::@runnable : !llvm.ptr -> i64
    %tk = layout.load %s, @sysstat_snap::@tasks : !llvm.ptr -> i64
    %ln = layout.load %s, @sysstat_snap::@link : !llvm.ptr -> i64
    %nc = layout.load %s, @sysstat_snap::@ncpu : !llvm.ptr -> i64
    %e13 = func.call @t_expect_eq(%e12, %run, %c3, %c14) : (i64, i64, i64, i64) -> i64
    %e14 = func.call @t_expect_eq(%e13, %tk, %c42, %c15) : (i64, i64, i64, i64) -> i64
    %e15 = func.call @t_expect_eq(%e14, %ln, %c1, %c16) : (i64, i64, i64, i64) -> i64
    %e16 = func.call @t_expect_eq(%e15, %nc, %c3, %c17) : (i64, i64, i64, i64) -> i64
    // util and rate: rounding to nearest, empty intervals.
    %u0 = llvm.call @sysstat_util(%c0, %c0) : (i64, i64) -> i64
    %u1 = llvm.call @sysstat_util(%c1, %c2) : (i64, i64) -> i64
    %u2 = llvm.call @sysstat_util(%c2, %c1) : (i64, i64) -> i64
    %w333 = arith.constant 333 : i64
    %w667 = arith.constant 667 : i64
    %e17 = func.call @t_expect_eq(%e16, %u0, %c0, %c18) : (i64, i64, i64, i64) -> i64
    %e18 = func.call @t_expect_eq(%e17, %u1, %w333, %c19) : (i64, i64, i64, i64) -> i64
    %e19 = func.call @t_expect_eq(%e18, %u2, %w667, %c20) : (i64, i64, i64, i64) -> i64
    %r0 = llvm.call @sysstat_rate(%c1, %c3) : (i64, i64) -> i64
    %r1 = llvm.call @sysstat_rate(%c5, %c0) : (i64, i64) -> i64
    %w3 = arith.constant 333333333 : i64
    %c21 = arith.constant 21 : i64
    %c22 = arith.constant 22 : i64
    %e20 = func.call @t_expect_eq(%e19, %r0, %w3, %c21) : (i64, i64, i64, i64) -> i64
    %e21 = func.call @t_expect_eq(%e20, %r1, %c0, %c22) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%p) : (!llvm.ptr) -> ()
    llvm.call @free(%c) : (!llvm.ptr) -> ()
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    return %e21 : i64
  }

  func.func @test_sysstat_subscribe() -> i64 attributes {test.cases = "base", test.exclusive} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c200 = arith.constant 200 : i64
    %ebusy = arith.constant -16 : i64
    %enoent = arith.constant -2 : i64
    %ms = arith.constant 1000000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %st = llvm.call @sysstat_start() : () -> i64
    %ok0 = arith.cmpi eq, %st, %c0 : i64
    %ok1 = arith.cmpi eq, %st, %ebusy : i64
    %started = arith.ori %ok0, %ok1 : i1
    %e0 = func.call @t_expect(%c0, %started, %c1) : (i64, i1, i64) -> i64
    %ks = layout.constant @SYSSTAT_SAMPLES
    %ka = layout.constant @SYSSTAT_ARMED
    %kn = layout.constant @SYSSTAT_SUBSCRIBERS
    %n0 = llvm.call @sysstat_stat(%kn) : (i64) -> i64
    %e1 = func.call @t_expect_eq(%e0, %n0, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %fn = work.fn_addr @sst_cb
    %h = llvm.call @sysstat_subscribe(%fn, %z) : (!llvm.ptr, !llvm.ptr) -> i64
    %hok = arith.cmpi sge, %h, %c0 : i64
    %e2 = func.call @t_expect(%e1, %hok, %c3) : (i64, i1, i64) -> i64
    // Two and a half seconds: callbacks at about 1 s and 2 s.
    %t25 = arith.constant 2500000000 : i64
    %sl = llvm.call @sleep_ns(%t25) : (i64) -> i1
    %calls = llvm.mlir.addressof @sst_calls : !llvm.ptr
    %k1 = llvm.load %calls atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %two = arith.cmpi sge, %k1, %c2 : i64
    %e3 = func.call @t_expect(%e2, %two, %c4) : (i64, i1, i64) -> i64
    %armed = llvm.call @sysstat_stat(%ka) : (i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %armed, %c1, %c5) : (i64, i64, i64, i64) -> i64
    %ssz = layout.size @sysstat_snap
    %snap = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sr = llvm.call @sysstat_snapshot(%snap) : (!llvm.ptr) -> i64
    %e5 = func.call @t_expect_eq(%e4, %sr, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %nc = layout.load %snap, @sysstat_snap::@ncpu : !llvm.ptr -> i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %cpus = llvm.load %cg : !llvm.ptr -> i64
    %e6 = func.call @t_expect_eq(%e5, %nc, %cpus, %c7) : (i64, i64, i64, i64) -> i64
    // One period apart (900 ms .. 2 s: the grid skips missed points).
    %dt = layout.load %snap, @sysstat_snap::@dt_ns : !llvm.ptr -> i64
    %lo = arith.constant 900000000 : i64
    %hi = arith.constant 2000000000 : i64
    %dlo = arith.cmpi sge, %dt, %lo : i64
    %dhi = arith.cmpi sle, %dt, %hi : i64
    %dok = arith.andi %dlo, %dhi : i1
    %e7 = func.call @t_expect(%e6, %dok, %c8) : (i64, i1, i64) -> i64
    %pm = layout.load %snap, @sysstat_snap::@cpu_pm : !llvm.ptr -> i64
    %k1000 = arith.constant 1000 : i64
    %pmok = arith.cmpi ule, %pm, %k1000 : i64
    %e8 = func.call @t_expect(%e7, %pmok, %c9) : (i64, i1, i64) -> i64
    // Unsubscribe: the sampler parks without a timer within 200 ms.
    %u = llvm.call @sysstat_unsubscribe(%h) : (i64) -> i64
    %e9 = func.call @t_expect_eq(%e8, %u, %c0, %c10) : (i64, i64, i64, i64) -> i64
    %parked = scf.while (%i = %c0) : (i64) -> i64 {
      %a = llvm.call @sysstat_stat(%ka) : (i64) -> i64
      %still = arith.cmpi ne, %a, %c0 : i64
      %more = arith.cmpi slt, %i, %c200 : i64
      %go = arith.andi %still, %more : i1
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i2: i64):
      %s1 = llvm.call @sleep_ns(%ms) : (i64) -> i1
      %i3 = arith.addi %i2, %c1 : i64
      scf.yield %i3 : i64
    }
    %a0 = llvm.call @sysstat_stat(%ka) : (i64) -> i64
    %e10 = func.call @t_expect_eq(%e9, %a0, %c0, %c11) : (i64, i64, i64, i64) -> i64
    %k2 = llvm.load %calls atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %s2 = llvm.call @sysstat_stat(%ks) : (i64) -> i64
    %t15 = arith.constant 1500000000 : i64
    %sl2 = llvm.call @sleep_ns(%t15) : (i64) -> i1
    %k3 = llvm.load %calls atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %s3 = llvm.call @sysstat_stat(%ks) : (i64) -> i64
    %a1 = llvm.call @sysstat_stat(%ka) : (i64) -> i64
    %q0 = arith.cmpi eq, %k2, %k3 : i64
    %q1 = arith.cmpi eq, %s2, %s3 : i64
    %q2 = arith.cmpi eq, %a1, %c0 : i64
    %q01 = arith.andi %q0, %q1 : i1
    %still = arith.andi %q01, %q2 : i1
    %e11 = func.call @t_expect(%e10, %still, %c12) : (i64, i1, i64) -> i64
    %u2 = llvm.call @sysstat_unsubscribe(%h) : (i64) -> i64
    %c13 = arith.constant 13 : i64
    %e12 = func.call @t_expect_eq(%e11, %u2, %enoent, %c13) : (i64, i64, i64, i64) -> i64
    return %e12 : i64
  }
}
