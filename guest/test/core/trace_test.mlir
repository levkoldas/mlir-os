// Trace rings, latency sketches, symbol lookup and the frame-pointer
// walk (core/trace.mlir, core/ksyms.mlir).  Each returns 0 or the code of
// the first failed check.
//
// test_trace_ring_wrap   300 events on one CPU (interrupts off): the ring
//                        keeps the newest 256 in order (seq, a, kind,
//                        nondecreasing tsc); the 257th newest is gone
// test_trace_mask        an event of an enabled kind is recorded once; with
//                        its bit clear nothing is recorded and trace_on is
//                        false
// test_trace_lat_sketch  direct samples 0..1000 (from whichever CPUs the
//                        task runs on) into a freshly enabled latency kind:
//                        empty -1, count, p50 / p99 within the DDSketch
//                        bound (1% + 1/2), exact maximum; an outlier 2^40
//                        becomes the exact maximum and leaves p99 put
// test_ksym_lookup       a function's own address resolves to its name at
//                        offset 0, address + 5 at offset 5; 0 and the
//                        address just past the text resolve to null
// test_trace_fp_walk     a walk from a frame of a function called
//                        indirectly from this test finds >= 2 frames, the
//                        first in this test function, every one symbolized
// test_trace_shell       `trace on/off/dump/lat/period` output and usage
//                        errors
// test_trace_sample      (case base) with kind sample on, a function
//                        spinning 200 ms is sampled at the scheduler tick:
//                        every sample's rip lies in the kernel text
//                        (ksym_lookup), at least one has a non-empty
//                        symbolized stack and one names the spinner (rip or
//                        a return address); `trace dump` prints the samples
//                        as "sample cpu=" lines, which the test copies to
//                        the console for tools/symbolize.py
// test_trace_crash       (case crash) enables tracing, then faults with a
//                        #GP two calls deep: tools/cases/crash.sh checks
//                        the panic report
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_sh_capture(!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
  llvm.func @cpu_id() -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @trace_set_mask(i64) -> i64
  llvm.func @trace_mask_get() -> i64
  llvm.func @trace_on(i64) -> i1
  llvm.func @trace_event(i64, i64, i64)
  llvm.func @trace_head(i64) -> i64
  llvm.func @trace_rec_read(i64, i64, !llvm.ptr) -> i1
  llvm.func @trace_lat_record(i64, i64)
  llvm.func @trace_lat_count(i64) -> i64
  llvm.func @trace_lat_quantile(i64, i64) -> i64
  llvm.func @ksym_lookup(i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @ksym_walk(i64, !llvm.ptr, i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @serial_out(!llvm.ptr, i64)
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global external @__text_end() : i8

  llvm.mlir.global internal @interior(5 : i64) : i64
  llvm.mlir.global internal constant @n_lookup("test_ksym_lookup\00")
  llvm.mlir.global internal constant @n_walk("test_trace_fp_walk\00")
  llvm.mlir.global internal constant @l_off("trace off\00")
  llvm.mlir.global internal constant @l_on("trace on irq,switch\00")
  llvm.mlir.global internal constant @l_on2("trace on wake timer\00")
  llvm.mlir.global internal constant @l_bad("trace on irq,nope\00")
  llvm.mlir.global internal constant @l_dump("trace dump 0\00")
  llvm.mlir.global internal constant @l_lat("trace lat\00")
  llvm.mlir.global internal constant @l_period("trace period 0\00")
  llvm.mlir.global internal constant @w_off("trace: off period 1/64\0A\00")
  llvm.mlir.global internal constant @w_on("trace: irq,switch period 1/64\0A\00")
  llvm.mlir.global internal constant @w_on2("trace: irq,switch,wake,timer period 1/64\0A\00")
  llvm.mlir.global internal constant @w_dump("cpu 0 #\00")
  llvm.mlir.global internal constant @w_lat("lat-irq: n \00")
  llvm.mlir.global internal constant @w_empty("\00")
  llvm.mlir.global internal constant @n_spin("sample_spin\00")
  llvm.mlir.global internal constant @l_dumpall("trace dump\00")
  llvm.mlir.global internal constant @w_sample("sample cpu=\00")
  // The indirect target of test_trace_fp_walk; written at run time so the
  // call cannot be inlined.
  llvm.mlir.global internal @walk_target() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  // A non-canonical address: a load from it raises #GP.
  llvm.mlir.global internal @crash_addr(-9223372036854775808 : i64) {alignment = 8 : i64} : i64

  func.func @test_trace_ring_wrap() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c300 = arith.constant 300 : i64
    %c256 = arith.constant 256 : i64
    %c257 = arith.constant 257 : i64
    %true = arith.constant true
    %kirq = layout.constant @TRACE_IRQ
    %bit = arith.shli %c1, %kirq : i64
    %old = llvm.call @trace_mask_get() : () -> i64
    %e0 = llvm.call @trace_set_mask(%bit) : (i64) -> i64
    %r0 = func.call @t_expect_eq(%c0, %e0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %rsz = layout.size @trace_rec
    %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // Interrupts off: no event of another source lands in this ring.
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    %h0 = llvm.call @trace_head(%cpu) : (i64) -> i64
    scf.for %i = %c0 to %c300 step %c1 : i64 {
      %b = arith.addi %i, %c1 : i64
      llvm.call @trace_event(%kirq, %i, %b) : (i64, i64, i64) -> ()
    }
    %h1 = llvm.call @trace_head(%cpu) : (i64) -> i64
    %d = arith.subi %h1, %h0 : i64
    %r1 = func.call @t_expect_eq(%r0, %d, %c300, %c1) : (i64, i64, i64, i64) -> i64
    %from = arith.subi %h1, %c256 : i64
    %res:3 = scf.for %seq = %from to %h1 step %c1 iter_args(%ok = %true, %prev = %c0, %acc = %r1) -> (i1, i64, i64) : i64 {
      %got = llvm.call @trace_rec_read(%cpu, %seq, %rec) : (i64, i64, !llvm.ptr) -> i1
      %a = layout.load %rec, @trace_rec::@a : !llvm.ptr -> i64
      %b = layout.load %rec, @trace_rec::@b : !llvm.ptr -> i64
      %k16 = layout.load %rec, @trace_rec::@kind : !llvm.ptr -> i16
      %k = arith.extui %k16 : i16 to i64
      %q32 = layout.load %rec, @trace_rec::@seq : !llvm.ptr -> i32
      %q = arith.extui %q32 : i32 to i64
      %t = layout.load %rec, @trace_rec::@tsc : !llvm.ptr -> i64
      %want = arith.subi %seq, %h0 : i64
      %wb = arith.addi %want, %c1 : i64
      %s32 = arith.trunci %seq : i64 to i32
      %ws = arith.extui %s32 : i32 to i64
      %e1 = arith.cmpi eq, %a, %want : i64
      %e2 = arith.cmpi eq, %b, %wb : i64
      %e3 = arith.cmpi eq, %k, %kirq : i64
      %e4 = arith.cmpi eq, %q, %ws : i64
      %e5 = arith.cmpi uge, %t, %prev : i64
      %x1 = arith.andi %got, %e1 : i1
      %x2 = arith.andi %x1, %e2 : i1
      %x3 = arith.andi %x2, %e3 : i1
      %x4 = arith.andi %x3, %e4 : i1
      %x5 = arith.andi %x4, %e5 : i1
      %ok1 = arith.andi %ok, %x5 : i1
      scf.yield %ok1, %t, %acc : i1, i64, i64
    }
    %c2 = arith.constant 2 : i64
    %r2 = func.call @t_expect(%r1, %res#0, %c2) : (i64, i1, i64) -> i64
    %gone = arith.subi %h1, %c257 : i64
    %stale = llvm.call @trace_rec_read(%cpu, %gone, %rec) : (i64, i64, !llvm.ptr) -> i1
    %notstale = arith.xori %stale, %true : i1
    %c3 = arith.constant 3 : i64
    %r3 = func.call @t_expect(%r2, %notstale, %c3) : (i64, i1, i64) -> i64
    %future = llvm.call @trace_rec_read(%cpu, %h1, %rec) : (i64, i64, !llvm.ptr) -> i1
    %nofuture = arith.xori %future, %true : i1
    %c4 = arith.constant 4 : i64
    %r4 = func.call @t_expect(%r3, %nofuture, %c4) : (i64, i1, i64) -> i64
    native.irq_restore %fl
    %e9 = llvm.call @trace_set_mask(%old) : (i64) -> i64
    return %r4 : i64
  }

  func.func @test_trace_mask() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %true = arith.constant true
    // Panic events: no other source records them.
    %kp = layout.constant @TRACE_PANIC
    %bit = arith.shli %c1, %kp : i64
    %old = llvm.call @trace_mask_get() : () -> i64
    %rsz = layout.size @trace_rec
    %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %e0 = llvm.call @trace_set_mask(%bit) : (i64) -> i64
    %r0 = func.call @t_expect_eq(%c0, %e0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %fl = native.irq_save
    %cpu = llvm.call @cpu_id() : () -> i64
    %h0 = llvm.call @trace_head(%cpu) : (i64) -> i64
    llvm.call @trace_event(%kp, %c5, %c6) : (i64, i64, i64) -> ()
    %h1 = llvm.call @trace_head(%cpu) : (i64) -> i64
    native.irq_restore %fl
    %h01 = arith.addi %h0, %c1 : i64
    %r1 = func.call @t_expect_eq(%r0, %h1, %h01, %c2) : (i64, i64, i64, i64) -> i64
    %got = llvm.call @trace_rec_read(%cpu, %h0, %rec) : (i64, i64, !llvm.ptr) -> i1
    %a = layout.load %rec, @trace_rec::@a : !llvm.ptr -> i64
    %b = layout.load %rec, @trace_rec::@b : !llvm.ptr -> i64
    %ea = arith.cmpi eq, %a, %c5 : i64
    %eb = arith.cmpi eq, %b, %c6 : i64
    %eab = arith.andi %ea, %eb : i1
    %all = arith.andi %got, %eab : i1
    %r2 = func.call @t_expect(%r1, %all, %c3) : (i64, i1, i64) -> i64
    // Bit clear: nothing recorded.
    %e1 = llvm.call @trace_set_mask(%c0) : (i64) -> i64
    %on = llvm.call @trace_on(%kp) : (i64) -> i1
    %off = arith.xori %on, %true : i1
    %r3 = func.call @t_expect(%r2, %off, %c4) : (i64, i1, i64) -> i64
    %fl2 = native.irq_save
    %cpu2 = llvm.call @cpu_id() : () -> i64
    %g0 = llvm.call @trace_head(%cpu2) : (i64) -> i64
    llvm.call @trace_event(%kp, %c7, %c7) : (i64, i64, i64) -> ()
    %g1 = llvm.call @trace_head(%cpu2) : (i64) -> i64
    native.irq_restore %fl2
    %r4 = func.call @t_expect_eq(%r3, %g1, %g0, %c5) : (i64, i64, i64, i64) -> i64
    %e9 = llvm.call @trace_set_mask(%old) : (i64) -> i64
    return %r4 : i64
  }

  // Latency kind lk's statistics restarted with only the direct samples
  // of this test: enabling the kind empties them, disabling it again keeps
  // the hooks from adding real operations (retried if one slipped in).
  func.func private @lat_fresh(%lk: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %base = layout.constant @TRACE_LAT
    %bitn = arith.addi %base, %lk : i64
    %bit = arith.shli %c1, %bitn : i64
    %exc = layout.constant @TRACE_EXC
    %excbit = arith.shli %c1, %exc : i64
    %r:2 = scf.while (%i = %c0) : (i64) -> (i64, i1) {
      %e0 = llvm.call @trace_set_mask(%bit) : (i64) -> i64
      %e1 = llvm.call @trace_set_mask(%excbit) : (i64) -> i64
      %n = llvm.call @trace_lat_count(%lk) : (i64) -> i64
      %clean = arith.cmpi eq, %n, %c0 : i64
      %ok0 = arith.cmpi eq, %e0, %c0 : i64
      %ok1 = arith.cmpi eq, %e1, %c0 : i64
      %ok2 = arith.andi %ok0, %ok1 : i1
      %ok = arith.andi %ok2, %clean : i1
      %i1 = arith.addi %i, %c1 : i64
      %more = arith.cmpi ult, %i1, %c8 : i64
      %t = arith.constant true
      %nok = arith.xori %ok, %t : i1
      %go = arith.andi %nok, %more : i1
      scf.condition(%go) %i1, %ok : i64, i1
    } do {
    ^bb0(%bi: i64, %bok: i1):
      scf.yield %bi : i64
    }
    return %r#1 : i1
  }

  // 1 when |q - want| <= 1% of want + 1/2 (DDSketch's relative bound
  // alpha + 1e-8 at these magnitudes, plus the rounding to cycles).
  func.func private @lat_close(%q: i64, %want: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c50 = arith.constant 50 : i64
    %c100 = arith.constant 100 : i64
    %d0 = arith.subi %q, %want : i64
    %neg = arith.cmpi slt, %d0, %c0 : i64
    %nd = arith.subi %c0, %d0 : i64
    %d = arith.select %neg, %nd, %d0 : i64
    %lhs = arith.muli %d, %c100 : i64
    %rhs = arith.addi %want, %c50 : i64
    %ok = arith.cmpi ule, %lhs, %rhs : i64
    return %ok : i1
  }

  func.func @test_trace_lat_sketch() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c40 = arith.constant 40 : i64
    %c500 = arith.constant 500 : i64
    %c990 = arith.constant 990 : i64
    %c1000 = arith.constant 1000 : i64
    %c1001 = arith.constant 1001 : i64
    %c1002 = arith.constant 1002 : i64
    %cm1 = arith.constant -1 : i64
    %lk = layout.constant @TRACE_LAT_VIRTIO
    %old = llvm.call @trace_mask_get() : () -> i64
    %fresh = func.call @lat_fresh(%lk) : (i64) -> i1
    %r0 = func.call @t_expect(%c0, %fresh, %c1) : (i64, i1, i64) -> i64
    %empty = llvm.call @trace_lat_quantile(%lk, %c500) : (i64, i64) -> i64
    %r1 = func.call @t_expect_eq(%r0, %empty, %cm1, %c2) : (i64, i64, i64, i64) -> i64
    // Samples 0..1000, added in a scrambled order (the task may move
    // between CPUs: the query merges every CPU's sketch).
    scf.for %i = %c0 to %c1001 step %c1 : i64 {
      %c617 = arith.constant 617 : i64
      %m = arith.muli %i, %c617 : i64
      %v = arith.remui %m, %c1001 : i64
      llvm.call @trace_lat_record(%lk, %v) : (i64, i64) -> ()
    }
    %n = llvm.call @trace_lat_count(%lk) : (i64) -> i64
    %r2 = func.call @t_expect_eq(%r1, %n, %c1001, %c3) : (i64, i64, i64, i64) -> i64
    // Rank ceil(1001 * 0.5) = 501 is 500; rank ceil(1001 * 0.99) = 991 is
    // 990; the maximum is exact.
    %q50 = llvm.call @trace_lat_quantile(%lk, %c500) : (i64, i64) -> i64
    %q99 = llvm.call @trace_lat_quantile(%lk, %c990) : (i64, i64) -> i64
    %qmx = llvm.call @trace_lat_quantile(%lk, %c1000) : (i64, i64) -> i64
    %k50 = func.call @lat_close(%q50, %c500) : (i64, i64) -> i1
    %k99 = func.call @lat_close(%q99, %c990) : (i64, i64) -> i1
    %r3 = func.call @t_expect(%r2, %k50, %c4) : (i64, i1, i64) -> i64
    %r4 = func.call @t_expect(%r3, %k99, %c5) : (i64, i1, i64) -> i64
    %r5 = func.call @t_expect_eq(%r4, %qmx, %c1000, %c6) : (i64, i64, i64, i64) -> i64
    // One outlier 2^40: the maximum follows it exactly, p99 stays put.
    %big = arith.shli %c1, %c40 : i64
    llvm.call @trace_lat_record(%lk, %big) : (i64, i64) -> ()
    %smx = llvm.call @trace_lat_quantile(%lk, %c1000) : (i64, i64) -> i64
    %s99 = llvm.call @trace_lat_quantile(%lk, %c990) : (i64, i64) -> i64
    %r6 = func.call @t_expect_eq(%r5, %smx, %big, %c7) : (i64, i64, i64, i64) -> i64
    %k99b = func.call @lat_close(%s99, %c990) : (i64, i64) -> i1
    %r7 = func.call @t_expect(%r6, %k99b, %c8) : (i64, i1, i64) -> i64
    %n2 = llvm.call @trace_lat_count(%lk) : (i64) -> i64
    %c9 = arith.constant 9 : i64
    %r8 = func.call @t_expect_eq(%r7, %n2, %c1002, %c9) : (i64, i64, i64, i64) -> i64
    %e = llvm.call @trace_set_mask(%old) : (i64) -> i64
    return %r8 : i64
  }

  // a and b are equal NUL-terminated strings.
  func.func private @streq(%a: !llvm.ptr, %b: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %z32 = arith.constant 0 : i32
    %n = llvm.call @strlen(%b) : (!llvm.ptr) -> i64
    %n1 = arith.addi %n, %c1 : i64
    %c = llvm.call @memcmp(%a, %b, %n1) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %e = arith.cmpi eq, %c, %z32 : i32
    return %e : i1
  }

  func.func @test_ksym_lookup() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %z32 = arith.constant 0 : i32
    %z = llvm.mlir.zero : !llvm.ptr
    %offp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %fp = work.fn_addr @test_ksym_lookup
    %fa = llvm.ptrtoint %fp : !llvm.ptr to i64
    %want = llvm.mlir.addressof @n_lookup : !llvm.ptr
    %n0 = llvm.call @ksym_lookup(%fa, %offp) : (i64, !llvm.ptr) -> !llvm.ptr
    %has0 = llvm.icmp "ne" %n0, %z : !llvm.ptr
    %r0 = func.call @t_expect(%c0, %has0, %c1) : (i64, i1, i64) -> i64
    %r2 = scf.if %has0 -> (i64) {
      %same = func.call @streq(%n0, %want) : (!llvm.ptr, !llvm.ptr) -> i1
      %r1 = func.call @t_expect(%r0, %same, %c2) : (i64, i1, i64) -> i64
      %off = llvm.load %offp : !llvm.ptr -> i64
      %rr = func.call @t_expect_eq(%r1, %off, %c0, %c3) : (i64, i64, i64, i64) -> i64
      scf.yield %rr : i64
    } else {
      scf.yield %r0 : i64
    }
    // The interior offset is read at run time: a constant would fold into a
    // relocation to test_ksym_lookup+5, a reference into the middle of an
    // instruction that BOLT (build.sh bolt_fat) cannot rewrite.
    %ig = llvm.mlir.addressof @interior : !llvm.ptr
    %in = llvm.load volatile %ig : !llvm.ptr -> i64
    %fa5 = arith.addi %fa, %in : i64
    %n1 = llvm.call @ksym_lookup(%fa5, %offp) : (i64, !llvm.ptr) -> !llvm.ptr
    %same1 = llvm.icmp "eq" %n1, %n0 : !llvm.ptr
    %off1 = llvm.load %offp : !llvm.ptr -> i64
    %e5 = arith.cmpi eq, %off1, %c5 : i64
    %ok1 = arith.andi %same1, %e5 : i1
    %r3 = func.call @t_expect(%r2, %ok1, %c4) : (i64, i1, i64) -> i64
    %n2 = llvm.call @ksym_lookup(%c0, %offp) : (i64, !llvm.ptr) -> !llvm.ptr
    %null2 = llvm.icmp "eq" %n2, %z : !llvm.ptr
    %r4 = func.call @t_expect(%r3, %null2, %c5) : (i64, i1, i64) -> i64
    %te = llvm.mlir.addressof @__text_end : !llvm.ptr
    %tei = llvm.ptrtoint %te : !llvm.ptr to i64
    %n3 = llvm.call @ksym_lookup(%tei, %offp) : (i64, !llvm.ptr) -> !llvm.ptr
    %null3 = llvm.icmp "eq" %n3, %z : !llvm.ptr
    %r5 = func.call @t_expect(%r4, %null3, %c6) : (i64, i1, i64) -> i64
    return %r5 : i64
  }

  // Walks from its own frame: 0 or a failure code.
  func.func private @walk_probe() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c32 = arith.constant 32 : i64
    %z32 = arith.constant 0 : i32
    %true = arith.constant true
    %z = llvm.mlir.zero : !llvm.ptr
    %i0 = arith.constant 0 : i32
    %here = llvm.call_intrinsic "llvm.frameaddress.p0"(%i0) : (i32) -> !llvm.ptr
    %fp = llvm.ptrtoint %here : !llvm.ptr to i64
    %buf = llvm.alloca %c32 x i64 : (i64) -> !llvm.ptr
    %offp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %n = llvm.call @ksym_walk(%fp, %buf, %c32) : (i64, !llvm.ptr, i64) -> i64
    %two = arith.cmpi uge, %n, %c2 : i64
    %r0 = func.call @t_expect(%c0, %two, %c1) : (i64, i1, i64) -> i64
    // Frame 0 returns into test_trace_fp_walk.
    %r1 = scf.if %two -> (i64) {
      %a0 = llvm.load %buf : !llvm.ptr -> i64
      %nm = llvm.call @ksym_lookup(%a0, %offp) : (i64, !llvm.ptr) -> !llvm.ptr
      %has = llvm.icmp "ne" %nm, %z : !llvm.ptr
      %same = scf.if %has -> (i1) {
        %want = llvm.mlir.addressof @n_walk : !llvm.ptr
        %e = func.call @streq(%nm, %want) : (!llvm.ptr, !llvm.ptr) -> i1
        scf.yield %e : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %rr = func.call @t_expect(%r0, %same, %c2) : (i64, i1, i64) -> i64
      scf.yield %rr : i64
    } else {
      scf.yield %r0 : i64
    }
    // Every frame lies in a known function.
    %all = scf.for %i = %c0 to %n step %c1 iter_args(%ok = %true) -> (i1) : i64 {
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %a = llvm.load %p : !llvm.ptr -> i64
      %nm = llvm.call @ksym_lookup(%a, %offp) : (i64, !llvm.ptr) -> !llvm.ptr
      %has = llvm.icmp "ne" %nm, %z : !llvm.ptr
      %ok1 = arith.andi %ok, %has : i1
      scf.yield %ok1 : i1
    }
    %r2 = func.call @t_expect(%r1, %all, %c3) : (i64, i1, i64) -> i64
    return %r2 : i64
  }

  func.func @test_trace_fp_walk() -> i64 {
    %g = llvm.mlir.addressof @walk_target : !llvm.ptr
    %f = work.fn_addr @walk_probe
    llvm.store volatile %f, %g : !llvm.ptr, !llvm.ptr
    %t = llvm.load volatile %g : !llvm.ptr -> !llvm.ptr
    // Not a tail call: this frame must stay on the stack.
    %r = llvm.call notail %t() : !llvm.ptr, () -> i64
    return %r : i64
  }

  // Runs line; true when it exits with `status` and its output starts
  // with the NUL-terminated prefix.
  func.func private @sh_prefix(%line: !llvm.ptr, %status: i64, %prefix: !llvm.ptr) -> i1 {
    %z32 = arith.constant 0 : i32
    %false = arith.constant false
    %cap = arith.constant 65536 : i64
    %out = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %st, %n = func.call @t_sh_capture(%line, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %pl = llvm.call @strlen(%prefix) : (!llvm.ptr) -> i64
    %okst = arith.cmpi eq, %st, %status : i64
    %long = arith.cmpi uge, %n, %pl : i64
    %go = arith.andi %okst, %long : i1
    %r = scf.if %go -> (i1) {
      %c = llvm.call @memcmp(%out, %prefix, %pl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %e = arith.cmpi eq, %c, %z32 : i32
      scf.yield %e : i1
    } else {
      scf.yield %false : i1
    }
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %r : i1
  }

  // Runs line; true when it exits with `status` and a line of its output
  // starts with the NUL-terminated prefix.
  func.func private @sh_line(%line: !llvm.ptr, %status: i64, %prefix: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z32 = arith.constant 0 : i32
    %false = arith.constant false
    %true = arith.constant true
    %nl = arith.constant 10 : i8
    %cap = arith.constant 262144 : i64
    %out = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %st, %n = func.call @t_sh_capture(%line, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %pl = llvm.call @strlen(%prefix) : (!llvm.ptr) -> i64
    // (found, at a line start)
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%found = %false, %bol = %true) -> (i1, i1) : i64 {
      %end = arith.addi %i, %pl : i64
      %room = arith.cmpi ule, %end, %n : i64
      %try = arith.andi %bol, %room : i1
      %hit = scf.if %try -> (i1) {
        %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %c = llvm.call @memcmp(%p, %prefix, %pl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %e = arith.cmpi eq, %c, %z32 : i32
        scf.yield %e : i1
      } else {
        scf.yield %false : i1
      }
      %f1 = arith.ori %found, %hit : i1
      %cp = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ch = llvm.load %cp : !llvm.ptr -> i8
      %isnl = arith.cmpi eq, %ch, %nl : i8
      scf.yield %f1, %isnl : i1, i1
    }
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    %okst = arith.cmpi eq, %st, %status : i64
    %res = arith.andi %okst, %r#0 : i1
    return %res : i1
  }

  // Sleeps briefly on the CPU it is pinned to: a timer interrupt, a switch
  // and a wake land in that CPU's ring even when it is otherwise idle (CPUs
  // are tickless, so an idle CPU records nothing on its own).
  func.func private @trace_poke(%unused: !llvm.ptr) -> i64 {
    %ms1 = arith.constant 1000000 : i64
    %s = llvm.call @sleep_ns(%ms1) : (i64) -> i1
    %c0 = arith.constant 0 : i64
    return %c0 : i64
  }

  func.func @test_trace_shell() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %e = llvm.mlir.addressof @w_off : !llvm.ptr
    %old = llvm.call @trace_mask_get() : () -> i64
    %loff = llvm.mlir.addressof @l_off : !llvm.ptr
    %k1 = func.call @sh_prefix(%loff, %c0, %e) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %r1 = func.call @t_expect(%c0, %k1, %c1) : (i64, i1, i64) -> i64
    %lon = llvm.mlir.addressof @l_on : !llvm.ptr
    %won = llvm.mlir.addressof @w_on : !llvm.ptr
    %k2 = func.call @sh_prefix(%lon, %c0, %won) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %r2 = func.call @t_expect(%r1, %k2, %c2) : (i64, i1, i64) -> i64
    %lon2 = llvm.mlir.addressof @l_on2 : !llvm.ptr
    %won2 = llvm.mlir.addressof @w_on2 : !llvm.ptr
    %k3 = func.call @sh_prefix(%lon2, %c0, %won2) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %r3 = func.call @t_expect(%r2, %k3, %c3) : (i64, i1, i64) -> i64
    // An unknown kind is a usage error and changes nothing.
    // (sh_usage writes to the console, not the pipe.)
    %lbad = llvm.mlir.addressof @l_bad : !llvm.ptr
    %wempty = llvm.mlir.addressof @w_empty : !llvm.ptr
    %k4 = func.call @sh_prefix(%lbad, %c2, %wempty) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %r3b = func.call @t_expect(%r3, %k4, %c8) : (i64, i1, i64) -> i64
    %m4 = llvm.call @trace_mask_get() : () -> i64
    // irq 1, switch 4, wake 5, timer 7.
    %want4 = arith.constant 178 : i64
    %r4 = func.call @t_expect_eq(%r3b, %m4, %want4, %c4) : (i64, i64, i64, i64) -> i64
    // Put events in CPU 0's ring before dumping it.
    %cpu0 = arith.constant 0 : i64
    %nul = llvm.mlir.zero : !llvm.ptr
    %pt = work.spawn @trace_poke(%nul) interactive on %cpu0
    %pr = work.join %pt
    %ldump = llvm.mlir.addressof @l_dump : !llvm.ptr
    %wdump = llvm.mlir.addressof @w_dump : !llvm.ptr
    // A line of an event record (older records of other kinds, e.g. stack
    // samples, may come first).
    %k5 = func.call @sh_line(%ldump, %c0, %wdump) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %r5 = func.call @t_expect(%r4, %k5, %c5) : (i64, i1, i64) -> i64
    %llat = llvm.mlir.addressof @l_lat : !llvm.ptr
    %wlat = llvm.mlir.addressof @w_lat : !llvm.ptr
    %k6 = func.call @sh_prefix(%llat, %c0, %wlat) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %r6 = func.call @t_expect(%r5, %k6, %c6) : (i64, i1, i64) -> i64
    // A period of 0 fails (sh_fail: status 1, message on the console).
    %lsam = llvm.mlir.addressof @l_period : !llvm.ptr
    %k7 = func.call @sh_prefix(%lsam, %c1, %wempty) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %r7 = func.call @t_expect(%r6, %k7, %c7) : (i64, i1, i64) -> i64
    %e9 = llvm.call @trace_set_mask(%old) : (i64) -> i64
    return %r7 : i64
  }

  // Spins 200 ms (the stack sampler's target).
  func.func private @sample_spin() -> i64 {
    %ms200 = arith.constant 200000000 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %end = arith.addi %t0, %ms200 : i64
    scf.while : () -> () {
      %n = llvm.call @monotonic_ns() : () -> i64
      %more = arith.cmpi slt, %n, %end : i64
      scf.condition(%more)
    } do {
      native.pause
      scf.yield
    }
    %c0 = arith.constant 0 : i64
    return %c0 : i64
  }

  // Address a resolves to the function named `want`.
  func.func private @names(%a: i64, %want: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %offp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %nm = llvm.call @ksym_lookup(%a, %offp) : (i64, !llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %nm, %z : !llvm.ptr
    %r = scf.if %has -> (i1) {
      %e = func.call @streq(%nm, %want) : (!llvm.ptr, !llvm.ptr) -> i1
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // Address a lies in the kernel text.
  func.func private @in_text(%a: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %offp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %nm = llvm.call @ksym_lookup(%a, %offp) : (i64, !llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %nm, %z : !llvm.ptr
    return %has : i1
  }

  // One sample at `seq` of cpu's ring ({rip, n} in rec): (rip in text,
  // non-empty symbolized stack, names sample_spin).
  func.func private @check_sample(%cpu: i64, %seq: i64, %rec: !llvm.ptr) -> (i1, i1, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %true = arith.constant true
    %false = arith.constant false
    %kstack = layout.constant @TRACE_STACK
    %depth = layout.constant @TRACE_SAMPLE_DEPTH
    %spin = llvm.mlir.addressof @n_spin : !llvm.ptr
    %rsz = layout.size @trace_rec
    %part = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %rip = layout.load %rec, @trace_rec::@a : !llvm.ptr -> i64
    %n0 = layout.load %rec, @trace_rec::@b : !llvm.ptr -> i64
    %n = arith.minui %n0, %depth : i64
    %text = func.call @in_text(%rip) : (i64) -> i1
    %hit0 = func.call @names(%rip, %spin) : (i64, !llvm.ptr) -> i1
    %n1 = arith.addi %n, %c1 : i64
    %pairs = arith.divui %n1, %c2 : i64
    // (all stack records present and symbolized, spinner seen)
    %res:2 = scf.for %i = %c0 to %pairs step %c1 iter_args(%sym = %true, %hit = %hit0) -> (i1, i1) : i64 {
      %s1 = arith.addi %seq, %c1 : i64
      %s = arith.addi %s1, %i : i64
      %got = llvm.call @trace_rec_read(%cpu, %s, %part) : (i64, i64, !llvm.ptr) -> i1
      %k16 = layout.load %part, @trace_rec::@kind : !llvm.ptr -> i16
      %k = arith.extui %k16 : i16 to i64
      %isst = arith.cmpi eq, %k, %kstack : i64
      %good = arith.andi %got, %isst : i1
      %a = layout.load %part, @trace_rec::@a : !llvm.ptr -> i64
      %b = layout.load %part, @trace_rec::@b : !llvm.ptr -> i64
      %ta = func.call @in_text(%a) : (i64) -> i1
      %j1 = arith.muli %i, %c2 : i64
      %j = arith.addi %j1, %c1 : i64
      %hasb = arith.cmpi ult, %j, %n : i64
      %tb0 = func.call @in_text(%b) : (i64) -> i1
      %nob = arith.xori %hasb, %true : i1
      %tb = arith.ori %tb0, %nob : i1
      %ha = func.call @names(%a, %spin) : (i64, !llvm.ptr) -> i1
      %hb0 = func.call @names(%b, %spin) : (i64, !llvm.ptr) -> i1
      %hb = arith.andi %hb0, %hasb : i1
      %s2 = arith.andi %sym, %good : i1
      %s3 = arith.andi %s2, %ta : i1
      %s4 = arith.andi %s3, %tb : i1
      %h1 = arith.ori %ha, %hb : i1
      %h2 = arith.andi %h1, %good : i1
      %h3 = arith.ori %hit, %h2 : i1
      scf.yield %s4, %h3 : i1, i1
    }
    %some = arith.cmpi ne, %n, %c0 : i64
    %stack = arith.andi %some, %res#0 : i1
    return %text, %stack, %res#1 : i1, i1, i1
  }

  // Copies the "sample cpu=" lines of [p, p + n) to the console.
  func.func private @print_samples(%p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z32 = arith.constant 0 : i32
    %nl = arith.constant 10 : i8
    %w = llvm.mlir.addressof @w_sample : !llvm.ptr
    %wl = llvm.call @strlen(%w) : (!llvm.ptr) -> i64
    // (line start, lines printed)
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%start = %c0, %cnt = %c0) -> (i64, i64) : i64 {
      %cp = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ch = llvm.load %cp : !llvm.ptr -> i8
      %eol = arith.cmpi eq, %ch, %nl : i8
      %out:2 = scf.if %eol -> (i64, i64) {
        %i1 = arith.addi %i, %c1 : i64
        %len = arith.subi %i1, %start : i64
        %long = arith.cmpi ugt, %len, %wl : i64
        %sp = llvm.getelementptr %p[%start] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %is = scf.if %long -> (i1) {
          %c = llvm.call @memcmp(%sp, %w, %wl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
          %e = arith.cmpi eq, %c, %z32 : i32
          scf.yield %e : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %cnt1 = arith.addi %cnt, %c1 : i64
        %nc = scf.if %is -> (i64) {
          llvm.call @serial_out(%sp, %len) : (!llvm.ptr, i64) -> ()
          scf.yield %cnt1 : i64
        } else {
          scf.yield %cnt : i64
        }
        scf.yield %i1, %nc : i64, i64
      } else {
        scf.yield %start, %cnt : i64, i64
      }
      scf.yield %out#0, %out#1 : i64, i64
    }
    return %r#1 : i64
  }

  func.func @test_trace_sample() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %true = arith.constant true
    %false = arith.constant false
    %old = llvm.call @trace_mask_get() : () -> i64
    %ks = layout.constant @TRACE_SAMPLE
    %bit = arith.shli %c1, %ks : i64
    %e0 = llvm.call @trace_set_mask(%bit) : (i64) -> i64
    %r0 = func.call @t_expect_eq(%c0, %e0, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %g = llvm.mlir.addressof @walk_target : !llvm.ptr
    %f = work.fn_addr @sample_spin
    llvm.store volatile %f, %g : !llvm.ptr, !llvm.ptr
    %t = llvm.load volatile %g : !llvm.ptr -> !llvm.ptr
    %sr = llvm.call notail %t() : !llvm.ptr, () -> i64
    %e1 = llvm.call @trace_set_mask(%old) : (i64) -> i64
    // (samples, all rips in text, a stack, the spinner named)
    %rsz = layout.size @trace_rec
    %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ring = layout.constant @TRACE_RING
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cg : !llvm.ptr -> i64
    %acc:4 = scf.for %cpu = %c0 to %ncpu step %c1 iter_args(%na = %c0, %ta = %true, %sa = %false, %ha = %false) -> (i64, i1, i1, i1) : i64 {
      %h = llvm.call @trace_head(%cpu) : (i64) -> i64
      %few = arith.cmpi ult, %h, %ring : i64
      %back = arith.subi %h, %ring : i64
      %from = arith.select %few, %c0, %back : i64
      %r:4 = scf.for %seq = %from to %h step %c1 iter_args(%nb = %na, %tb = %ta, %sb = %sa, %hb = %ha) -> (i64, i1, i1, i1) : i64 {
        %ok = llvm.call @trace_rec_read(%cpu, %seq, %rec) : (i64, i64, !llvm.ptr) -> i1
        %k16 = layout.load %rec, @trace_rec::@kind : !llvm.ptr -> i16
        %k = arith.extui %k16 : i16 to i64
        %iss = arith.cmpi eq, %k, %ks : i64
        %take = arith.andi %ok, %iss : i1
        %o:4 = scf.if %take -> (i64, i1, i1, i1) {
          %v:3 = func.call @check_sample(%cpu, %seq, %rec) : (i64, i64, !llvm.ptr) -> (i1, i1, i1)
          %n1 = arith.addi %nb, %c1 : i64
          %t1 = arith.andi %tb, %v#0 : i1
          %s1 = arith.ori %sb, %v#1 : i1
          %h1 = arith.ori %hb, %v#2 : i1
          scf.yield %n1, %t1, %s1, %h1 : i64, i1, i1, i1
        } else {
          scf.yield %nb, %tb, %sb, %hb : i64, i1, i1, i1
        }
        scf.yield %o#0, %o#1, %o#2, %o#3 : i64, i1, i1, i1
      }
      scf.yield %r#0, %r#1, %r#2, %r#3 : i64, i1, i1, i1
    }
    %any = arith.cmpi ne, %acc#0, %c0 : i64
    %r1 = func.call @t_expect(%r0, %any, %c1) : (i64, i1, i64) -> i64
    %r2 = func.call @t_expect(%r1, %acc#1, %c2) : (i64, i1, i64) -> i64
    %r3 = func.call @t_expect(%r2, %acc#2, %c3) : (i64, i1, i64) -> i64
    %r4 = func.call @t_expect(%r3, %acc#3, %c4) : (i64, i1, i64) -> i64
    // The shell's dump of every ring: its sample lines to the console.
    %cap = arith.constant 262144 : i64
    %out = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %line = llvm.mlir.addressof @l_dumpall : !llvm.ptr
    %st, %nout = func.call @t_sh_capture(%line, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %lines = func.call @print_samples(%out, %nout) : (!llvm.ptr, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    %okst = arith.cmpi eq, %st, %c0 : i64
    %some = arith.cmpi ne, %lines, %c0 : i64
    %okd = arith.andi %okst, %some : i1
    %r5 = func.call @t_expect(%r4, %okd, %c5) : (i64, i1, i64) -> i64
    return %r5 : i64
  }

  // #GP from a load of a non-canonical address.
  func.func private @trace_crash_fault() -> i64 {
    %g = llvm.mlir.addressof @crash_addr : !llvm.ptr
    %a = llvm.load volatile %g : !llvm.ptr -> i64
    %p = llvm.inttoptr %a : i64 to !llvm.ptr
    %v = llvm.load volatile %p : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @trace_crash_mid() -> i64 {
    %g = llvm.mlir.addressof @walk_target : !llvm.ptr
    %f = work.fn_addr @trace_crash_fault
    llvm.store volatile %f, %g : !llvm.ptr, !llvm.ptr
    %t = llvm.load volatile %g : !llvm.ptr -> !llvm.ptr
    %r = llvm.call %t() : !llvm.ptr, () -> i64
    %c1 = arith.constant 1 : i64
    %r1 = arith.addi %r, %c1 : i64
    return %r1 : i64
  }

  func.func @test_trace_crash() -> i64 attributes {test.cases = "crash"} {
    // irq, exc, panic, switch, wake, timer.
    %mask = arith.constant 190 : i64
    %e = llvm.call @trace_set_mask(%mask) : (i64) -> i64
    %ms50 = arith.constant 50000000 : i64
    %s = llvm.call @sleep_ns(%ms50) : (i64) -> i1
    %g = llvm.mlir.addressof @walk_target : !llvm.ptr
    %f = work.fn_addr @trace_crash_mid
    llvm.store volatile %f, %g : !llvm.ptr, !llvm.ptr
    %t = llvm.load volatile %g : !llvm.ptr -> !llvm.ptr
    %r = llvm.call %t() : !llvm.ptr, () -> i64
    %c1 = arith.constant 1 : i64
    %r1 = arith.addi %r, %c1 : i64
    return %r1 : i64
  }
}
