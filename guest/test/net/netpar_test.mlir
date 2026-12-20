// Per-CPU network state (spec §32.8): core/pcpuctr.mlir, net/seqtab.mlir
// and the IPv4 identification counters (net/ip4.mlir ip_ident).
//
// test_pcpu_ctr       65536 increments spread over the CPUs by a
//                     work.parallel_for land exactly: counters f = i mod 3
//                     sum to their shares, pcpu_ctr_fold agrees with
//                     pcpu_ctr_sum, a block from pcpu_ctr_once is the same
//                     on the second call.  Prints the cost of one update
//                     with every CPU updating at once, for a global atomic
//                     counter and for the per-CPU counter:
//                       "netpar: ctr atomic <ns> pcpu <ns> ns/op cpus <P>"
// test_seqtab         put / get / replace / update-only / del / clear
//                     semantics, then a writer rewriting 32 keys while
//                     readers on the other CPUs look them up: every value
//                     read is whole (both words from the same write) and
//                     belongs to its key.  Prints read cost alone and with
//                     every CPU reading:
//                       "netpar: seqtab get 1cpu <ns> allcpu <ns> ns/op"
// test_ip_ident       ids reserved for one destination are consecutive
//                     (n at a time), so a GSO burst gets a run.
// test_pkt_pool_rate  pkt_alloc / pkt_free in bursts of 16 (a receive
//                     refill's or a completion's batch), on one CPU and
//                     on every CPU at once (a task pinned to each): no
//                     allocation fails.  Prints the cost of one operation
//                     (wall time x CPUs / operations, in ps):
//                       "netpar: pkt pool 1cpu <ps> allcpu <ps> ps/op cpus <P>"
module {
  func.func private @pkt_alloc() -> !llvm.ptr
  func.func private @pkt_free(!llvm.ptr)
  llvm.mlir.global internal constant @m_pool("netpar: pkt pool 1cpu \00")
  llvm.mlir.global internal constant @m_psop(" ps/op cpus \00")
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @ipa_set4(!llvm.ptr, i64)
  func.func private @pcpu_ctr_new(i64) -> !llvm.ptr
  func.func private @pcpu_ctr_free(!llvm.ptr)
  func.func private @pcpu_ctr_once(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @pcpu_ctr_add(!llvm.ptr, i64, i64)
  func.func private @pcpu_ctr_sum(!llvm.ptr, i64) -> i64
  func.func private @pcpu_ctr_fold(!llvm.ptr, i64, !llvm.ptr)
  func.func private @seqtab_create(i64, i64) -> !llvm.ptr
  func.func private @seqtab_get(!llvm.ptr, i64, !llvm.ptr) -> i1
  func.func private @seqtab_put(!llvm.ptr, i64, !llvm.ptr, i64, i1) -> i64
  func.func private @seqtab_del(!llvm.ptr, i64) -> i1
  func.func private @seqtab_clear(!llvm.ptr)
  func.func private @ip_ident(!llvm.ptr, i64, i64) -> i64
  llvm.mlir.global internal constant @m_ctr("netpar: ctr atomic \00")
  llvm.mlir.global internal constant @m_pcpu(" pcpu \00")
  llvm.mlir.global internal constant @m_cpus(" ns/op cpus \00")
  llvm.mlir.global internal constant @m_st("netpar: seqtab get 1cpu \00")
  llvm.mlir.global internal constant @m_all(" allcpu \00")
  llvm.mlir.global internal constant @m_nsop(" ns/op\00")
  llvm.mlir.global internal @g_atomic(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal @g_slot() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }

  func.func private @ncpu() -> i64 {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %r = arith.maxsi %n, %c1 : i64
    return %r : i64
  }

  func.func private @nl() {
    %n = arith.constant 10 : i8
    llvm.call @putc(%n) : (i8) -> ()
    return
  }

  // One update loop: mode 0 the global atomic, 1 the per-CPU block.
  func.func private @upd(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %per = arith.constant 200000 : i64
    %mode = llvm.ptrtoint %arg : !llvm.ptr to i64
    %pc = arith.cmpi eq, %mode, %c1 : i64
    %g = llvm.mlir.addressof @g_atomic : !llvm.ptr
    %slot = llvm.mlir.addressof @g_slot : !llvm.ptr
    %b = func.call @pcpu_ctr_once(%slot, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
    scf.for %j = %c0 to %per step %c1 : i64 {
      scf.if %pc {
        func.call @pcpu_ctr_add(%b, %c0, %c1) : (!llvm.ptr, i64, i64) -> ()
      } else {
        %o = llvm.atomicrmw add %g, %c1 monotonic : !llvm.ptr, i64
      }
    }
    return %c0 : i64
  }
  // Runs upd(mode) on every CPU at once, pinned, and joins.
  func.func private @run_on_all(%p: i64, %mode: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %arg = llvm.inttoptr %mode : i64 to !llvm.ptr
    %ts = llvm.alloca %c64 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %p step %c1 : i64 {
      %t = work.spawn @upd(%arg) batch on %i
      %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
    }
    scf.for %i = %c0 to %p step %c1 : i64 {
      %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      %r = work.join %t
    }
    return
  }

  func.func @test_pcpu_ctr() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %n = arith.constant 65536 : i64
    %k = arith.constant 256 : i64
    %b = func.call @pcpu_ctr_new(%c3) : (i64) -> !llvm.ptr
    work.parallel_for %c0 to %n grain %k {
    ^bb0(%i: i64):
      %f = arith.remui %i, %c3 : i64
      func.call @pcpu_ctr_add(%b, %f, %c1) : (!llvm.ptr, i64, i64) -> ()
      work.parallel_yield
    }
    %s0 = func.call @pcpu_ctr_sum(%b, %c0) : (!llvm.ptr, i64) -> i64
    %s1 = func.call @pcpu_ctr_sum(%b, %c1) : (!llvm.ptr, i64) -> i64
    %s2 = func.call @pcpu_ctr_sum(%b, %c2) : (!llvm.ptr, i64) -> i64
    %r0 = func.call @t_expect_eq(%c0, %s0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %w0 = arith.constant 21846 : i64
    %w1 = arith.constant 21845 : i64
    %r1 = func.call @t_expect_eq(%c0, %s0, %w0, %c1) : (i64, i64, i64, i64) -> i64
    %r2 = func.call @t_expect_eq(%r1, %s1, %w1, %c2) : (i64, i64, i64, i64) -> i64
    %r3 = func.call @t_expect_eq(%r2, %s2, %w1, %c3) : (i64, i64, i64, i64) -> i64
    %out = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    func.call @pcpu_ctr_fold(%b, %c3, %out) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %o1p = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %o1 = llvm.load %o1p : !llvm.ptr -> i64
    %r4 = func.call @t_expect_eq(%r3, %o1, %s1, %c4) : (i64, i64, i64, i64) -> i64
    func.call @pcpu_ctr_free(%b) : (!llvm.ptr) -> ()
    %slot = llvm.mlir.addressof @g_slot : !llvm.ptr
    %o_a = func.call @pcpu_ctr_once(%slot, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
    %o_b = func.call @pcpu_ctr_once(%slot, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
    %same = llvm.icmp "eq" %o_a, %o_b : !llvm.ptr
    %c5 = arith.constant 5 : i64
    %r5 = func.call @t_expect(%r4, %same, %c5) : (i64, i1, i64) -> i64
    // Cost of one update with every CPU updating: one task pinned to each
    // CPU (work.spawn on) doing `per` updates, a global atomic counter vs
    // the per-CPU block.
    %p = func.call @ncpu() : () -> i64
    %per = arith.constant 200000 : i64
    %pb = func.call @pcpu_ctr_once(%slot, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
    %ta0 = llvm.call @monotonic_ns() : () -> i64
    func.call @run_on_all(%p, %c0) : (i64, i64) -> ()
    %ta1 = llvm.call @monotonic_ns() : () -> i64
    func.call @run_on_all(%p, %c1) : (i64, i64) -> ()
    %tp1 = llvm.call @monotonic_ns() : () -> i64
    %tp0 = arith.addi %ta1, %c0 : i64
    %tot = arith.muli %p, %per : i64
    %da = arith.subi %ta1, %ta0 : i64
    %dp = arith.subi %tp1, %tp0 : i64
    %ka = arith.constant 1000 : i64
    %da1 = arith.muli %da, %ka : i64
    %dp1 = arith.muli %dp, %ka : i64
    // ns per update per CPU, in thousandths (wall time x P / updates).
    %pa = arith.muli %da1, %p : i64
    %pp = arith.muli %dp1, %p : i64
    %na = arith.divui %pa, %tot : i64
    %np = arith.divui %pp, %tot : i64
    %m1 = llvm.mlir.addressof @m_ctr : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%na) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_pcpu : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%np) : (i64) -> ()
    %m3 = llvm.mlir.addressof @m_cpus : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    llvm.call @putu64(%p) : (i64) -> ()
    func.call @nl() : () -> ()
    %st = func.call @pcpu_ctr_sum(%pb, %c0) : (!llvm.ptr, i64) -> i64
    %c6 = arith.constant 6 : i64
    %r6 = func.call @t_expect_eq(%r5, %st, %tot, %c6) : (i64, i64, i64, i64) -> i64
    return %r6 : i64
  }

  llvm.mlir.global internal @g_tab() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  llvm.mlir.global internal @g_bad(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal @g_absent(0 : i64) {alignment = 64 : i64} : i64

  // Rewrites keys 1..31 with key + 1000 * round.
  func.func private @st_writer(%u: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %k1000 = arith.constant 1000 : i64
    %rounds = arith.constant 20000 : i64
    %t = arith.constant true
    %g = llvm.mlir.addressof @g_tab : !llvm.ptr
    %tab = llvm.load %g : !llvm.ptr -> !llvm.ptr
    scf.for %r = %c0 to %rounds step %c1 : i64 {
      %kk0 = arith.remui %r, %c32 : i64
      %kk = arith.maxui %kk0, %c1 : i64
      %rv = arith.muli %r, %k1000 : i64
      %v = arith.addi %rv, %kk : i64
      %x = func.call @put2(%tab, %kk, %v, %t) : (!llvm.ptr, i64, i64, i1) -> i64
    }
    return %c0 : i64
  }
  // Reads keys 1..31; counts absent and wrong (torn or other key) values.
  func.func private @st_reader(%u: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %m1 = arith.constant -1 : i64
    %k1000 = arith.constant 1000 : i64
    %reads = arith.constant 200000 : i64
    %t = arith.constant true
    %g = llvm.mlir.addressof @g_tab : !llvm.ptr
    %tab = llvm.load %g : !llvm.ptr -> !llvm.ptr
    %gb = llvm.mlir.addressof @g_bad : !llvm.ptr
    %ga = llvm.mlir.addressof @g_absent : !llvm.ptr
    scf.for %r = %c0 to %reads step %c1 : i64 {
      %kk0 = arith.remui %r, %c32 : i64
      %kk = arith.maxui %kk0, %c1 : i64
      %v = func.call @get2(%tab, %kk) : (!llvm.ptr, i64) -> i64
      %gone = arith.cmpi eq, %v, %m1 : i64
      scf.if %gone {
        %o = llvm.atomicrmw add %ga, %c1 monotonic : !llvm.ptr, i64
      } else {
        %own = arith.remui %v, %k1000 : i64
        %ok = arith.cmpi eq, %own, %kk : i64
        %neg = arith.cmpi slt, %v, %c0 : i64
        %nok = arith.xori %ok, %t : i1
        %wrong = arith.ori %neg, %nok : i1
        scf.if %wrong {
          %o = llvm.atomicrmw add %gb, %c1 monotonic : !llvm.ptr, i64
        }
      }
    }
    return %c0 : i64
  }

  // val = {v, v}
  func.func private @put2(%t: !llvm.ptr, %key: i64, %v: i64, %create: i1) -> i64 {
    %c2 = arith.constant 2 : i64
    %buf = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    llvm.store %v, %buf : i64, !llvm.ptr
    %b1 = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %v, %b1 : i64, !llvm.ptr
    %r = func.call @seqtab_put(%t, %key, %buf, %v, %create) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> i64
    return %r : i64
  }
  // -1 absent, -2 torn, else the value.
  func.func private @get2(%t: !llvm.ptr, %key: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %buf = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %f = func.call @seqtab_get(%t, %key, %buf) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %r = scf.if %f -> (i64) {
      %a = llvm.load %buf : !llvm.ptr -> i64
      %b1 = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %b = llvm.load %b1 : !llvm.ptr -> i64
      %eq = arith.cmpi eq, %a, %b : i64
      %x = arith.select %eq, %a, %m2 : i64
      scf.yield %x : i64
    } else {
      scf.yield %m1 : i64
    }
    return %r : i64
  }

  func.func @test_seqtab() -> i64 {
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
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %k1000 = arith.constant 1000 : i64
    %m1 = arith.constant -1 : i64
    %t = arith.constant true
    %f = arith.constant false
    %c256 = arith.constant 256 : i64
    %tab = func.call @seqtab_create(%c256, %c2) : (i64, i64) -> !llvm.ptr
    %a0 = func.call @get2(%tab, %c5) : (!llvm.ptr, i64) -> i64
    %r0 = func.call @t_expect_eq(%c0, %a0, %m1, %c1) : (i64, i64, i64, i64) -> i64
    %p1 = func.call @put2(%tab, %c5, %c7, %t) : (!llvm.ptr, i64, i64, i1) -> i64
    %r1 = func.call @t_expect_eq(%r0, %p1, %c1, %c2) : (i64, i64, i64, i64) -> i64
    %p2 = func.call @put2(%tab, %c5, %c8, %f) : (!llvm.ptr, i64, i64, i1) -> i64
    %r2 = func.call @t_expect_eq(%r1, %p2, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %a1 = func.call @get2(%tab, %c5) : (!llvm.ptr, i64) -> i64
    %r3 = func.call @t_expect_eq(%r2, %a1, %c8, %c4) : (i64, i64, i64, i64) -> i64
    %p3 = func.call @put2(%tab, %c6, %c8, %f) : (!llvm.ptr, i64, i64, i1) -> i64
    %r4 = func.call @t_expect_eq(%r3, %p3, %m1, %c5) : (i64, i64, i64, i64) -> i64
    %d = func.call @seqtab_del(%tab, %c5) : (!llvm.ptr, i64) -> i1
    %r5 = func.call @t_expect(%r4, %d, %c6) : (i64, i1, i64) -> i64
    %a2 = func.call @get2(%tab, %c5) : (!llvm.ptr, i64) -> i64
    %r6 = func.call @t_expect_eq(%r5, %a2, %m1, %c7) : (i64, i64, i64, i64) -> i64
    // Keys 1..32 hold key + 1000 * round.
    scf.for %k = %c1 to %c32 step %c1 : i64 {
      %x = func.call @put2(%tab, %k, %k, %t) : (!llvm.ptr, i64, i64, i1) -> i64
    }
    // All 31 keys stay resident (the writer below only replaces them).
    %miss = scf.for %k = %c1 to %c32 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %v = func.call @get2(%tab, %k) : (!llvm.ptr, i64) -> i64
      %ab = arith.cmpi ne, %v, %k : i64
      %ai = arith.extui %ab : i1 to i64
      %am = arith.addi %a, %ai : i64
      scf.yield %am : i64
    }
    %c10 = arith.constant 10 : i64
    %r6b = func.call @t_expect_eq(%r6, %miss, %c0, %c10) : (i64, i64, i64, i64) -> i64
    %absent = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %bad = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %p = func.call @ncpu() : () -> i64
    %reads = arith.constant 200000 : i64
    // A writer pinned to CPU 0 while readers pinned to the others look
    // the keys up (shared state through @g_tab, @g_bad, @g_absent).
    %gt = llvm.mlir.addressof @g_tab : !llvm.ptr
    llvm.store %tab, %gt : !llvm.ptr, !llvm.ptr
    %null0 = llvm.mlir.zero : !llvm.ptr
    %c64t = arith.constant 64 : i64
    %ts = llvm.alloca %c64t x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %p step %c1 : i64 {
      %w = arith.cmpi eq, %i, %c0 : i64
      %tk = scf.if %w -> (!llvm.ptr) {
        %x = work.spawn @st_writer(%null0) batch on %i
        scf.yield %x : !llvm.ptr
      } else {
        %x = work.spawn @st_reader(%null0) batch on %i
        scf.yield %x : !llvm.ptr
      }
      %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %tk, %tp : !llvm.ptr, !llvm.ptr
    }
    scf.for %i = %c0 to %p step %c1 : i64 {
      %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %tj = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      %rj = work.join %tj
    }
    %gb = llvm.mlir.addressof @g_bad : !llvm.ptr
    %ga = llvm.mlir.addressof @g_absent : !llvm.ptr
    %bv = llvm.load %gb : !llvm.ptr -> i64
    %av = llvm.load %ga : !llvm.ptr -> i64
    llvm.store %bv, %bad : i64, !llvm.ptr
    llvm.store %av, %absent : i64, !llvm.ptr
    %nbad = llvm.load %bad : !llvm.ptr -> i64
    %r7a = func.call @t_expect_eq(%r6b, %nbad, %c0, %c8) : (i64, i64, i64, i64) -> i64
    %nabs = llvm.load %absent : !llvm.ptr -> i64
    %c11 = arith.constant 11 : i64
    %r7 = func.call @t_expect_eq(%r7a, %nabs, %c0, %c11) : (i64, i64, i64, i64) -> i64
    // Read cost: one CPU, then every CPU at once (no writer).
    %t0 = llvm.call @monotonic_ns() : () -> i64
    scf.for %r = %c0 to %reads step %c1 : i64 {
      %kk0 = arith.remui %r, %c32 : i64
      %kk = arith.maxui %kk0, %c1 : i64
      %v = func.call @get2(%tab, %kk) : (!llvm.ptr, i64) -> i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    scf.for %i = %c0 to %p step %c1 : i64 {
      %x = work.spawn @st_reader(%null0) batch on %i
      %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %x, %tp : !llvm.ptr, !llvm.ptr
    }
    scf.for %i = %c0 to %p step %c1 : i64 {
      %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %tj = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      %rj = work.join %tj
    }
    %t2 = llvm.call @monotonic_ns() : () -> i64
    %d1 = arith.subi %t1, %t0 : i64
    %d2 = arith.subi %t2, %t1 : i64
    %n1 = arith.divui %d1, %reads : i64
    %all = arith.muli %reads, %p : i64
    %d2p = arith.muli %d2, %p : i64
    %n2 = arith.divui %d2p, %all : i64
    %ms = llvm.mlir.addressof @m_st : !llvm.ptr
    llvm.call @puts(%ms) : (!llvm.ptr) -> ()
    llvm.call @putu64(%n1) : (i64) -> ()
    %ma = llvm.mlir.addressof @m_all : !llvm.ptr
    llvm.call @puts(%ma) : (!llvm.ptr) -> ()
    llvm.call @putu64(%n2) : (i64) -> ()
    %mn = llvm.mlir.addressof @m_nsop : !llvm.ptr
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    func.call @nl() : () -> ()
    func.call @seqtab_clear(%tab) : (!llvm.ptr) -> ()
    %a3 = func.call @get2(%tab, %c1) : (!llvm.ptr, i64) -> i64
    %r8 = func.call @t_expect_eq(%r7, %a3, %m1, %c9) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%tab) : (!llvm.ptr) -> ()
    return %r8 : i64
  }

  func.func @test_ip_ident() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c17 = arith.constant 17 : i64
    %c16 = arith.constant 16 : i64
    %a = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ip = arith.constant 3325256813 : i64
    llvm.call @ipa_set4(%a, %ip) : (!llvm.ptr, i64) -> ()
    %i0 = func.call @ip_ident(%a, %c17, %c5) : (!llvm.ptr, i64, i64) -> i64
    %i1 = func.call @ip_ident(%a, %c17, %c1) : (!llvm.ptr, i64, i64) -> i64
    %want = arith.addi %i0, %c5 : i64
    %r0 = func.call @t_expect_eq(%c0, %i1, %want, %c1) : (i64, i64, i64, i64) -> i64
    %i2 = func.call @ip_ident(%a, %c17, %c1) : (!llvm.ptr, i64, i64) -> i64
    %w2 = arith.addi %i1, %c1 : i64
    %r1 = func.call @t_expect_eq(%r0, %i2, %w2, %c2) : (i64, i64, i64, i64) -> i64
    return %r1 : i64
  }

  // 4000 bursts of 16 allocations then 16 frees: 1 when an
  // allocation failed, else 0.
  func.func private @pool_burst(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %per = arith.constant 4000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = llvm.alloca %c16 x !llvm.ptr : (i64) -> !llvm.ptr
    %bad = scf.for %j = %c0 to %per step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %nb = scf.for %k = %c0 to %c16 step %c1 iter_args(%bb = %b) -> (i64) : i64 {
        %p = func.call @pkt_alloc() : () -> !llvm.ptr
        %bp = llvm.getelementptr %buf[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %p, %bp : !llvm.ptr, !llvm.ptr
        %none = llvm.icmp "eq" %p, %null : !llvm.ptr
        %ni = arith.extui %none : i1 to i64
        %b2 = arith.ori %bb, %ni : i64
        scf.yield %b2 : i64
      }
      scf.for %k = %c0 to %c16 step %c1 : i64 {
        %bp = llvm.getelementptr %buf[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %p = llvm.load %bp : !llvm.ptr -> !llvm.ptr
        %some = llvm.icmp "ne" %p, %null : !llvm.ptr
        scf.if %some {
          func.call @pkt_free(%p) : (!llvm.ptr) -> ()
        }
      }
      scf.yield %nb : i64
    }
    return %bad : i64
  }
  // pool_burst on CPUs 0..p-1 at once, pinned: the failures.
  func.func private @run_pool(%p: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ts = llvm.alloca %c64 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %p step %c1 : i64 {
      %t = work.spawn @pool_burst(%null) batch on %i
      %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
    }
    %bad = scf.for %i = %c0 to %p step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      %r = work.join %t
      %b1 = arith.addi %b, %r : i64
      scf.yield %b1 : i64
    }
    return %bad : i64
  }

  func.func @test_pkt_pool_rate() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %k1000 = arith.constant 1000 : i64
    // 4000 bursts x 32 operations per CPU.
    %ops = arith.constant 128000 : i64
    %p = func.call @ncpu() : () -> i64
    // Warm-up: the pool grows to what the bursts need.
    %w = func.call @run_pool(%p) : (i64) -> i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %b1 = func.call @run_pool(%c1) : (i64) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %bp = func.call @run_pool(%p) : (i64) -> i64
    %t2 = llvm.call @monotonic_ns() : () -> i64
    %d1 = arith.subi %t1, %t0 : i64
    %dp = arith.subi %t2, %t1 : i64
    %d1k = arith.muli %d1, %k1000 : i64
    %ps1 = arith.divui %d1k, %ops : i64
    %dpk = arith.muli %dp, %k1000 : i64
    %psp = arith.divui %dpk, %ops : i64
    %m0 = llvm.mlir.addressof @m_pool : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%ps1) : (i64) -> ()
    %m1 = llvm.mlir.addressof @m_all : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%psp) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_psop : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%p) : (i64) -> ()
    func.call @nl() : () -> ()
    %bw = arith.addi %w, %b1 : i64
    %ball = arith.addi %bw, %bp : i64
    %r = func.call @t_expect_eq(%c0, %ball, %c0, %c1) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }
}
