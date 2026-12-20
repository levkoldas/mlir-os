// Virtio transport tests of per-queue reset, consumer cancel and the
// threaded completion poller (io/virtio.mlir).
//
// test_virtio_cancel (detached queue, the test plays the device): a
// cancelled asynchronous request's late completion calls its release, not
// the queue callback, exactly once, with the used length; a request that
// completed first cannot be cancelled (false, its callback ran); a
// cancelled request collected by a recovery is released with -ETIMEDOUT.
//
// test_virtio_cancel_rng (virtio-rng, the queue rng_dev_read uses with
// vq_call_dma): device-readable-only requests, which virtio-rng never
// completes on its own, are given up at their timeout (-ECANCELED, at
// once, no reset); a second give-up while the first is outstanding
// recovers the queue, releasing both (-ETIMEDOUT) exactly once; a later
// entropy read makes the device return a third given-up request (len 0),
// released exactly once.
//
// test_virtio_qreset_timeout (virtio-rng): a vq_call the device never
// answers times out and, with VIRTIO_F_RING_RESET (QEMU offers
// queue_reset=on), resets only its queue: the queue's reset counter moves,
// the device's does not, and the queue works afterwards.
//
// test_virtio_qreset_mq (verify.sh storage-mq, the four-queue r0test
// disk): queue 1 is reset five times while tasks pinned to CPUs 0 and 2
// write through queues 0 and 2; every write succeeds, no device reset
// happens, and a read through queue 1 (from CPU 1) succeeds afterwards.
//
// test_virtio_poll_yield (virtio-rng): with a counter task pinned to every
// CPU and the rng queue's interrupt on the last CPU, a task there reads
// entropy 300 times; the entry's poll task runs rounds whose windows see
// the competing counters (poll_busy), and every counter makes progress
// meanwhile.
module {
  llvm.mlir.global external @rng_vq() : !llvm.ptr
  llvm.mlir.global external @rng_dev() : !llvm.ptr
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal @vq_doorbell(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @vq_r0test("r0test\00")
  llvm.mlir.global internal constant @skip_nodisk("virtio q test: no r0test disk with 2+ queues\00")
  llvm.mlir.global internal constant @skip_cpus("virtio q test: fewer than 3 CPUs\00")
  llvm.func @vq_alloc(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @vq_submit(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @vq_reap(!llvm.ptr) -> i64
  llvm.func @vq_call(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @vq_call_dma(!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @vq_cancel(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i1
  llvm.func @vq_reset(!llvm.ptr) -> i64
  llvm.func @vq_stat(!llvm.ptr, i64) -> i64
  llvm.func @vq_set_owner(!llvm.ptr, i64) -> i64
  llvm.func @virtio_features(!llvm.ptr) -> i64
  llvm.func @virtio_pci(!llvm.ptr) -> !llvm.ptr
  llvm.func @dma_alloc_coherent(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @rng_dev_read(!llvm.ptr, i64) -> i64
  llvm.func @blk_find(!llvm.ptr) -> !llvm.ptr
  llvm.func @blk_vq(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @blk_queue_count(!llvm.ptr) -> i64
  llvm.func @blk_queue_stat(!llvm.ptr, i64, i64) -> i64
  llvm.func @blk_dev_rw(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @t_skip(!llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  // Completion log: [0] count, then {token, len} pairs (at most 7).
  func.func private @vq_log(%log: !llvm.ptr, %token: i64, %len: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %n = llvm.load %log atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %w = arith.muli %n, %c2 : i64
    %i = arith.addi %w, %c1 : i64
    %tp = llvm.getelementptr %log[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %token, %tp : i64, !llvm.ptr
    %lp = llvm.getelementptr %tp[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %len, %lp : i64, !llvm.ptr
    %n1 = arith.addi %n, %c1 : i64
    llvm.store %n1, %log atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }
  func.func private @at(%log: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %log[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @sg1(%sg: !llvm.ptr, %buf: !llvm.ptr, %len: i64) {
    %bi = llvm.ptrtoint %buf : !llvm.ptr to i64
    layout.store %bi, %sg, @sg::@addr : i64, !llvm.ptr
    layout.store %len, %sg, @sg::@len : i64, !llvm.ptr
    return
  }
  // Split-ring device side: avail ring[i]; used ring[i] = {id, len}.
  func.func private @avail_at(%avail: !llvm.ptr, %i: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %hdr = layout.size @vring_avail
    %o0 = arith.muli %i, %c2 : i64
    %o = arith.addi %o0, %hdr : i64
    %p = llvm.getelementptr %avail[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %p : !llvm.ptr -> i16
    %r = arith.extui %v : i16 to i64
    return %r : i64
  }
  func.func private @used_at(%used: !llvm.ptr, %i: i64, %id: i64, %len: i64) {
    %esz = layout.size @vring_used_elem
    %hdr = layout.size @vring_used
    %o0 = arith.muli %i, %esz : i64
    %o = arith.addi %o0, %hdr : i64
    %e = llvm.getelementptr %used[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %id32 = arith.trunci %id : i64 to i32
    %len32 = arith.trunci %len : i64 to i32
    layout.store %id32, %e, @vring_used_elem::@id : i32, !llvm.ptr
    layout.store %len32, %e, @vring_used_elem::@len : i32, !llvm.ptr
    %i1 = arith.constant 1 : i64
    %n = arith.addi %i, %i1 : i64
    %n16 = arith.trunci %n : i64 to i16
    layout.store %n16, %used, @vring_used::@idx atomic release : i16, !llvm.ptr
    return
  }

  func.func @test_virtio_cancel() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c19 = arith.constant 19 : i64
    %false = arith.constant false
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %log = llvm.alloca %c1 x !llvm.array<16 x i64> : (i64) -> !llvm.ptr
    %rlog = llvm.alloca %c1 x !llvm.array<16 x i64> : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c1 x !llvm.array<64 x i8> {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %sg = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    llvm.store %c0, %log : i64, !llvm.ptr
    llvm.store %c0, %rlog : i64, !llvm.ptr
    %cb = work.fn_addr @vq_log
    %q = llvm.call @vq_alloc(%null, %c0, %c8, %c0, %c0, %cb, %log) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %db = llvm.mlir.addressof @vq_doorbell : !llvm.ptr
    layout.store %db, %q, @vq::@notify : !llvm.ptr, !llvm.ptr
    func.call @sg1(%sg, %buf, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %avail = layout.load %q, @vq::@driver_area : !llvm.ptr -> !llvm.ptr
    %used = layout.load %q, @vq::@device_area : !llvm.ptr -> !llvm.ptr
    %ta = arith.constant 11 : i64
    %tb = arith.constant 22 : i64
    %tc = arith.constant 33 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    // A: cancelled in flight, then completed by the device: released.
    %ra = llvm.call @vq_submit(%q, %sg, %c0, %c1, %ta) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %ca = llvm.call @vq_cancel(%q, %ta, %cb, %rlog) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i1
    %pend = llvm.call @vq_stat(%q, %c19) : (!llvm.ptr, i64) -> i64
    %ha = func.call @avail_at(%avail, %c0) : (!llvm.ptr, i64) -> i64
    func.call @used_at(%used, %c0, %ha, %c5) : (!llvm.ptr, i64, i64, i64) -> ()
    %na = llvm.call @vq_reap(%q) : (!llvm.ptr) -> i64
    %ra_n = func.call @at(%rlog, %c0) : (!llvm.ptr, i64) -> i64
    %ra_t = func.call @at(%rlog, %c1) : (!llvm.ptr, i64) -> i64
    %ra_l = func.call @at(%rlog, %c2) : (!llvm.ptr, i64) -> i64
    %la_n = func.call @at(%log, %c0) : (!llvm.ptr, i64) -> i64
    %pend2 = llvm.call @vq_stat(%q, %c19) : (!llvm.ptr, i64) -> i64
    // B: completed first; cancelling it then finds nothing.
    %rb = llvm.call @vq_submit(%q, %sg, %c0, %c1, %tb) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %hb = func.call @avail_at(%avail, %c1) : (!llvm.ptr, i64) -> i64
    func.call @used_at(%used, %c1, %hb, %c7) : (!llvm.ptr, i64, i64, i64) -> ()
    %nb = llvm.call @vq_reap(%q) : (!llvm.ptr) -> i64
    %cbx = llvm.call @vq_cancel(%q, %tb, %cb, %rlog) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i1
    %ncb = arith.xori %cbx, %true : i1
    // C: cancelled, then collected by the recovery of a vq_call that
    // times out on the same queue.
    %rc = llvm.call @vq_submit(%q, %sg, %c0, %c1, %tc) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %cc = llvm.call @vq_cancel(%q, %tc, %cb, %rlog) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i1
    %ms = arith.constant 1000000 : i64
    %rcall = llvm.call @vq_call(%q, %sg, %c0, %c1, %ms) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %nc = llvm.call @vq_reap(%q) : (!llvm.ptr) -> i64
    %rn = func.call @at(%rlog, %c0) : (!llvm.ptr, i64) -> i64
    %rc_t = func.call @at(%rlog, %c3) : (!llvm.ptr, i64) -> i64
    %rc_l = func.call @at(%rlog, %c4) : (!llvm.ptr, i64) -> i64
    %ln = func.call @at(%log, %c0) : (!llvm.ptr, i64) -> i64
    %lb_t = func.call @at(%log, %c1) : (!llvm.ptr, i64) -> i64
    %lb_l = func.call @at(%log, %c2) : (!llvm.ptr, i64) -> i64
    %free = llvm.call @vq_stat(%q, %c6) : (!llvm.ptr, i64) -> i64
    %pend3 = llvm.call @vq_stat(%q, %c19) : (!llvm.ptr, i64) -> i64
    %etimedout = arith.constant -110 : i64
    %k = arith.constant 1 : i64
    %s1 = func.call @t_expect_eq(%c0, %ra, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %s2 = func.call @t_expect(%s1, %ca, %c2) : (i64, i1, i64) -> i64
    %s3 = func.call @t_expect_eq(%s2, %pend, %c1, %c3) : (i64, i64, i64, i64) -> i64
    %s4 = func.call @t_expect_eq(%s3, %na, %c1, %c4) : (i64, i64, i64, i64) -> i64
    %s5 = func.call @t_expect_eq(%s4, %ra_n, %c1, %c5) : (i64, i64, i64, i64) -> i64
    %s6 = func.call @t_expect_eq(%s5, %ra_t, %ta, %c6) : (i64, i64, i64, i64) -> i64
    %s7 = func.call @t_expect_eq(%s6, %ra_l, %c5, %c7) : (i64, i64, i64, i64) -> i64
    %s8 = func.call @t_expect_eq(%s7, %la_n, %c0, %c8) : (i64, i64, i64, i64) -> i64
    %k9 = arith.constant 9 : i64
    %k10 = arith.constant 10 : i64
    %k11 = arith.constant 11 : i64
    %k12 = arith.constant 12 : i64
    %k13 = arith.constant 13 : i64
    %k14 = arith.constant 14 : i64
    %k15 = arith.constant 15 : i64
    %k16 = arith.constant 16 : i64
    %k17 = arith.constant 17 : i64
    %k18 = arith.constant 18 : i64
    %k19 = arith.constant 19 : i64
    %k20 = arith.constant 20 : i64
    %k21 = arith.constant 21 : i64
    %k22 = arith.constant 22 : i64
    %s9 = func.call @t_expect_eq(%s8, %pend2, %c0, %k9) : (i64, i64, i64, i64) -> i64
    %s10 = func.call @t_expect_eq(%s9, %rb, %c0, %k10) : (i64, i64, i64, i64) -> i64
    %s11 = func.call @t_expect_eq(%s10, %nb, %c1, %k11) : (i64, i64, i64, i64) -> i64
    %s12 = func.call @t_expect(%s11, %ncb, %k12) : (i64, i1, i64) -> i64
    %s13 = func.call @t_expect_eq(%s12, %rc, %c0, %k13) : (i64, i64, i64, i64) -> i64
    %s14 = func.call @t_expect(%s13, %cc, %k14) : (i64, i1, i64) -> i64
    %s15 = func.call @t_expect_eq(%s14, %rcall, %etimedout, %k15) : (i64, i64, i64, i64) -> i64
    %s16 = func.call @t_expect_eq(%s15, %rn, %c2, %k16) : (i64, i64, i64, i64) -> i64
    %s17 = func.call @t_expect_eq(%s16, %rc_t, %tc, %k17) : (i64, i64, i64, i64) -> i64
    %s18 = func.call @t_expect_eq(%s17, %rc_l, %etimedout, %k18) : (i64, i64, i64, i64) -> i64
    %s19 = func.call @t_expect_eq(%s18, %ln, %c1, %k19) : (i64, i64, i64, i64) -> i64
    %s20 = func.call @t_expect_eq(%s19, %lb_t, %tb, %k20) : (i64, i64, i64, i64) -> i64
    %s21 = func.call @t_expect_eq(%s20, %lb_l, %c7, %k21) : (i64, i64, i64, i64) -> i64
    %s22 = func.call @t_expect_eq(%s21, %free, %c8, %k22) : (i64, i64, i64, i64) -> i64
    %k23 = arith.constant 23 : i64
    %k24 = arith.constant 24 : i64
    %s23 = func.call @t_expect_eq(%s22, %pend3, %c0, %k23) : (i64, i64, i64, i64) -> i64
    %s24 = func.call @t_expect_eq(%s23, %nc, %c0, %k24) : (i64, i64, i64, i64) -> i64
    return %s24 : i64
  }

  // Callback of test_virtio_reset_repost: rec = {queue, sg, reposted,
  // refused}; a request a recovery returns (-ETIMEDOUT) is posted again
  // with the same token, as a driver reposts a receive buffer.
  func.func private @repost_cb(%rec: !llvm.ptr, %token: i64, %len: i64) {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %etimedout = arith.constant -110 : i64
    %reset = arith.cmpi eq, %len, %etimedout : i64
    scf.if %reset {
      %q = llvm.load %rec : !llvm.ptr -> !llvm.ptr
      %sgp = llvm.getelementptr %rec[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %sg = llvm.load %sgp : !llvm.ptr -> !llvm.ptr
      %r = llvm.call @vq_submit(%q, %sg, %c0, %c1, %token) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      %ok = arith.cmpi eq, %r, %c0 : i64
      %okp = llvm.getelementptr %rec[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %badp = llvm.getelementptr %rec[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %p = llvm.select %ok, %okp, %badp : i1, !llvm.ptr
      %o = llvm.atomicrmw add %p, %c1 monotonic : !llvm.ptr, i64
    }
    return
  }

  // Detached queue of 8: four asynchronous requests and a vq_call are in
  // flight when the call times out and its recovery collects all five;
  // each asynchronous request's callback posts it again while the
  // recovery is still delivering the others.  All four reposts are
  // accepted (the queue held 5 of 8 entries): a queue used to refuse every
  // submission until the last collected request was delivered, so a
  // driver's reposted receive buffers were lost after a reset.
  func.func @test_virtio_reset_repost() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rec = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c1 x !llvm.array<64 x i8> {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %sg = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    func.call @sg1(%sg, %buf, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %cb = work.fn_addr @repost_cb
    %q = llvm.call @vq_alloc(%null, %c0, %c8, %c0, %c0, %cb, %rec) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %db = llvm.mlir.addressof @vq_doorbell : !llvm.ptr
    layout.store %db, %q, @vq::@notify : !llvm.ptr, !llvm.ptr
    llvm.store %q, %rec : !llvm.ptr, !llvm.ptr
    %r1 = llvm.getelementptr %rec[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %r2 = llvm.getelementptr %rec[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %r3 = llvm.getelementptr %rec[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %sg, %r1 : !llvm.ptr, !llvm.ptr
    llvm.store %c0, %r2 : i64, !llvm.ptr
    llvm.store %c0, %r3 : i64, !llvm.ptr
    %bad = scf.for %t = %c1 to %c5 step %c1 iter_args(%n = %c0) -> (i64) : i64 {
      %s = llvm.call @vq_submit(%q, %sg, %c0, %c1, %t) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      %f = arith.cmpi ne, %s, %c0 : i64
      %fi = arith.extui %f : i1 to i64
      %n1 = arith.addi %n, %fi : i64
      scf.yield %n1 : i64
    }
    %ms = arith.constant 1000000 : i64
    %rcall = llvm.call @vq_call(%q, %sg, %c0, %c1, %ms) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %ok = llvm.load %r2 atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %refused = llvm.load %r3 atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %free = llvm.call @vq_stat(%q, %c6) : (!llvm.ptr, i64) -> i64
    %etimedout = arith.constant -110 : i64
    %s1 = func.call @t_expect_eq(%c0, %bad, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %s2 = func.call @t_expect_eq(%s1, %rcall, %etimedout, %c2) : (i64, i64, i64, i64) -> i64
    %s3 = func.call @t_expect_eq(%s2, %ok, %c4, %c3) : (i64, i64, i64, i64) -> i64
    %s4 = func.call @t_expect_eq(%s3, %refused, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %s5 = func.call @t_expect_eq(%s4, %free, %c4, %c5) : (i64, i64, i64, i64) -> i64
    return %s5 : i64
  }

  // RING_RESET (bit 40) negotiated by dev.
  func.func private @ring_reset(%dev: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c40 = arith.constant 40 : i64
    %f = llvm.call @virtio_features(%dev) : (!llvm.ptr) -> i64
    %b = arith.shrui %f, %c40 : i64
    %x = arith.andi %b, %c1 : i64
    %r = arith.cmpi ne, %x, %c0 : i64
    return %r : i1
  }

  // Waits (entropy reads between 1 ms sleeps, at most 100) until q has no
  // cancelled request left to release.
  func.func private @settle(%q: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c19 = arith.constant 19 : i64
    %c100 = arith.constant 100 : i64
    %ms = arith.constant 1000000 : i64
    %buf = llvm.alloca %c1 x !llvm.array<16 x i8> {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %n = scf.while (%k = %c0) : (i64) -> i64 {
      %p = llvm.call @vq_stat(%q, %c19) : (!llvm.ptr, i64) -> i64
      %left = arith.cmpi ne, %p, %c0 : i64
      %more = arith.cmpi ult, %k, %c100 : i64
      %go = arith.andi %left, %more : i1
      scf.condition(%go) %k : i64
    } do {
    ^bb0(%k1: i64):
      %got = llvm.call @rng_dev_read(%buf, %c16) : (!llvm.ptr, i64) -> i64
      %s = llvm.call @sleep_ns(%ms) : (i64) -> i1
      %k2 = arith.addi %k1, %c1 : i64
      scf.yield %k2 : i64
    }
    return
  }

  // One attempt of test_virtio_cancel_rng's first part: two
  // device-readable-only premapped requests given up at 10 ms.  -1 when
  // another entropy read made the device return one before it was given
  // up, else 0 or a failure code.
  func.func private @cancel_pair(%q: !llvm.ptr, %dev: !llvm.ptr, %dsg: !llvm.ptr, %rlog: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c14 = arith.constant 14 : i64
    %c19 = arith.constant 19 : i64
    %m1 = arith.constant -1 : i64
    %ecanceled = arith.constant -125 : i64
    %etimedout = arith.constant -110 : i64
    %ms10 = arith.constant 10000000 : i64
    llvm.store %c0, %rlog atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %rel = work.fn_addr @vq_log
    %n0 = layout.load %dev, @vdev::@resets : !llvm.ptr -> i64
    %q0 = llvm.call @vq_stat(%q, %c14) : (!llvm.ptr, i64) -> i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %r1 = llvm.call @vq_call_dma(%q, %dsg, %c1, %c0, %ms10, %rel, %rlog) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %mid = func.call @at(%rlog, %c0) : (!llvm.ptr, i64) -> i64
    %p1 = llvm.call @vq_stat(%q, %c19) : (!llvm.ptr, i64) -> i64
    %r2 = llvm.call @vq_call_dma(%q, %dsg, %c1, %c0, %ms10, %rel, %rlog) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %a = arith.cmpi eq, %r1, %ecanceled : i64
    %b = arith.cmpi eq, %r2, %ecanceled : i64
    %none = arith.cmpi eq, %mid, %c0 : i64
    %ab = arith.andi %a, %b : i1
    %clean = arith.andi %ab, %none : i1
    %res = scf.if %clean -> (i64) {
      %n1 = layout.load %dev, @vdev::@resets : !llvm.ptr -> i64
      %q1 = llvm.call @vq_stat(%q, %c14) : (!llvm.ptr, i64) -> i64
      %rn = func.call @at(%rlog, %c0) : (!llvm.ptr, i64) -> i64
      %l1 = func.call @at(%rlog, %c2) : (!llvm.ptr, i64) -> i64
      %c4 = arith.constant 4 : i64
      %l2 = func.call @at(%rlog, %c4) : (!llvm.ptr, i64) -> i64
      %p2 = llvm.call @vq_stat(%q, %c19) : (!llvm.ptr, i64) -> i64
      %dt = arith.subi %t1, %t0 : i64
      %ms500 = arith.constant 500000000 : i64
      %quick = arith.cmpi slt, %dt, %ms500 : i64
      %qr = func.call @ring_reset(%dev) : (!llvm.ptr) -> i1
      %dres = arith.subi %n1, %n0 : i64
      %qres = arith.subi %q1, %q0 : i64
      %wantd = arith.select %qr, %c0, %c1 : i64
      %wantq = arith.select %qr, %c1, %c0 : i64
      %k3 = arith.constant 3 : i64
      %k4 = arith.constant 4 : i64
      %k5 = arith.constant 5 : i64
      %k6 = arith.constant 6 : i64
      %k7 = arith.constant 7 : i64
      %k8 = arith.constant 8 : i64
      %k9 = arith.constant 9 : i64
      %k10 = arith.constant 10 : i64
      %s1 = func.call @t_expect_eq(%c0, %p1, %c1, %k3) : (i64, i64, i64, i64) -> i64
      %s2 = func.call @t_expect(%s1, %quick, %k4) : (i64, i1, i64) -> i64
      %s3 = func.call @t_expect_eq(%s2, %rn, %c2, %k5) : (i64, i64, i64, i64) -> i64
      %s4 = func.call @t_expect_eq(%s3, %l1, %etimedout, %k6) : (i64, i64, i64, i64) -> i64
      %s5 = func.call @t_expect_eq(%s4, %l2, %etimedout, %k7) : (i64, i64, i64, i64) -> i64
      %s6 = func.call @t_expect_eq(%s5, %p2, %c0, %k8) : (i64, i64, i64, i64) -> i64
      %s7 = func.call @t_expect_eq(%s6, %dres, %wantd, %k9) : (i64, i64, i64, i64) -> i64
      %s8 = func.call @t_expect_eq(%s7, %qres, %wantq, %k10) : (i64, i64, i64, i64) -> i64
      scf.yield %s8 : i64
    } else {
      func.call @settle(%q) : (!llvm.ptr) -> ()
      scf.yield %m1 : i64
    }
    return %res : i64
  }

  func.func @test_virtio_cancel_rng() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c19 = arith.constant 19 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gq = llvm.mlir.addressof @rng_vq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %present = llvm.icmp "ne" %q, %null : !llvm.ptr
    %r = scf.if %present -> (i64) {
      %gd = llvm.mlir.addressof @rng_dev : !llvm.ptr
      %dev = llvm.load %gd : !llvm.ptr -> !llvm.ptr
      %pci = llvm.call @virtio_pci(%dev) : (!llvm.ptr) -> !llvm.ptr
      // Device memory for the requests (kept: the device may still read it).
      %dap = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %c4096 = arith.constant 4096 : i64
      %buf = llvm.call @dma_alloc_coherent(%pci, %c4096, %dap) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      %daddr = llvm.load %dap : !llvm.ptr -> i64
      %dsg = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
      layout.store %daddr, %dsg, @sg::@addr : i64, !llvm.ptr
      layout.store %c16, %dsg, @sg::@len : i64, !llvm.ptr
      // The release log outlives this test (a release may come late).
      %c128 = arith.constant 128 : i64
      %rlog = llvm.call @alloc_zeroed(%c128) : (i64) -> !llvm.ptr
      %out:2 = scf.while (%k = %c0, %acc = %m1) : (i64, i64) -> (i64, i64) {
        %open = arith.cmpi eq, %acc, %m1 : i64
        %more = arith.cmpi ult, %k, %c3 : i64
        %go = arith.andi %open, %more : i1
        scf.condition(%go) %k, %acc : i64, i64
      } do {
      ^bb0(%k2: i64, %a2: i64):
        %x = func.call @cancel_pair(%q, %dev, %dsg, %rlog) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        %k3 = arith.addi %k2, %c1 : i64
        scf.yield %k3, %x : i64, i64
      }
      %never = arith.cmpi eq, %out#1, %m1 : i64
      %k11 = arith.constant 11 : i64
      %a1 = arith.select %never, %k11, %out#1 : i64
      // Late completion: one more request given up, then an entropy read
      // makes the device return it (len 0): released once.
      llvm.store %c0, %rlog atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %rel = work.fn_addr @vq_log
      %ms10 = arith.constant 10000000 : i64
      %r3 = llvm.call @vq_call_dma(%q, %dsg, %c1, %c0, %ms10, %rel, %rlog) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %ecanceled = arith.constant -125 : i64
      %gave = arith.cmpi eq, %r3, %ecanceled : i64
      %rb = llvm.alloca %c1 x !llvm.array<16 x i8> {alignment = 16 : i64} : (i64) -> !llvm.ptr
      %got = llvm.call @rng_dev_read(%rb, %c16) : (!llvm.ptr, i64) -> i64
      func.call @settle(%q) : (!llvm.ptr) -> ()
      %got2 = llvm.call @rng_dev_read(%rb, %c16) : (!llvm.ptr, i64) -> i64
      %rn = func.call @at(%rlog, %c0) : (!llvm.ptr, i64) -> i64
      %want = arith.select %gave, %c1, %c0 : i64
      %p = llvm.call @vq_stat(%q, %c19) : (!llvm.ptr, i64) -> i64
      %free = llvm.call @vq_stat(%q, %c6) : (!llvm.ptr, i64) -> i64
      %size = llvm.call @vq_stat(%q, %c7) : (!llvm.ptr, i64) -> i64
      %gotok = arith.cmpi sgt, %got2, %c0 : i64
      %k12 = arith.constant 12 : i64
      %k13 = arith.constant 13 : i64
      %k14 = arith.constant 14 : i64
      %k15 = arith.constant 15 : i64
      %s1 = func.call @t_expect_eq(%a1, %rn, %want, %k12) : (i64, i64, i64, i64) -> i64
      %s2 = func.call @t_expect_eq(%s1, %p, %c0, %k13) : (i64, i64, i64, i64) -> i64
      %s3 = func.call @t_expect_eq(%s2, %free, %size, %k14) : (i64, i64, i64, i64) -> i64
      %s4 = func.call @t_expect(%s3, %gotok, %k15) : (i64, i1, i64) -> i64
      scf.yield %s4 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // One attempt: a vq_call with a device-readable buffer only, which the
  // rng device never completes, times out after 20 ms.  -1 when another
  // entropy read made the device return it first, else 0 or a code.
  func.func private @qreset_once(%q: !llvm.ptr, %dev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %etimedout = arith.constant -110 : i64
    %buf = llvm.alloca %c1 x !llvm.array<16 x i8> {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %sg = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    func.call @sg1(%sg, %buf, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %n0 = layout.load %dev, @vdev::@resets : !llvm.ptr -> i64
    %q0 = llvm.call @vq_stat(%q, %c14) : (!llvm.ptr, i64) -> i64
    %ms20 = arith.constant 20000000 : i64
    %r = llvm.call @vq_call(%q, %sg, %c1, %c0, %ms20) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %n1 = layout.load %dev, @vdev::@resets : !llvm.ptr -> i64
    %q1 = llvm.call @vq_stat(%q, %c14) : (!llvm.ptr, i64) -> i64
    %timed = arith.cmpi eq, %r, %etimedout : i64
    %res = scf.if %timed -> (i64) {
      %qr = func.call @ring_reset(%dev) : (!llvm.ptr) -> i1
      %dres = arith.subi %n1, %n0 : i64
      %qres = arith.subi %q1, %q0 : i64
      %c2 = arith.constant 2 : i64
      %c3 = arith.constant 3 : i64
      %c4 = arith.constant 4 : i64
      %s1 = func.call @t_expect(%c0, %qr, %c2) : (i64, i1, i64) -> i64
      %s2 = func.call @t_expect_eq(%s1, %dres, %c0, %c3) : (i64, i64, i64, i64) -> i64
      %s3 = func.call @t_expect_eq(%s2, %qres, %c1, %c4) : (i64, i64, i64, i64) -> i64
      scf.yield %s3 : i64
    } else {
      scf.yield %m1 : i64
    }
    return %res : i64
  }

  func.func @test_virtio_qreset_timeout() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gq = llvm.mlir.addressof @rng_vq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %present = llvm.icmp "ne" %q, %null : !llvm.ptr
    %r = scf.if %present -> (i64) {
      %gd = llvm.mlir.addressof @rng_dev : !llvm.ptr
      %dev = llvm.load %gd : !llvm.ptr -> !llvm.ptr
      %out:2 = scf.while (%k = %c0, %acc = %m1) : (i64, i64) -> (i64, i64) {
        %open = arith.cmpi eq, %acc, %m1 : i64
        %more = arith.cmpi ult, %k, %c3 : i64
        %go = arith.andi %open, %more : i1
        scf.condition(%go) %k, %acc : i64, i64
      } do {
      ^bb0(%k2: i64, %a2: i64):
        %x = func.call @qreset_once(%q, %dev) : (!llvm.ptr, !llvm.ptr) -> i64
        %k3 = arith.addi %k2, %c1 : i64
        scf.yield %k3, %x : i64, i64
      }
      %never = arith.cmpi eq, %out#1, %m1 : i64
      %k10 = arith.constant 10 : i64
      %a1 = arith.select %never, %k10, %out#1 : i64
      %buf = llvm.alloca %c1 x !llvm.array<16 x i8> {alignment = 16 : i64} : (i64) -> !llvm.ptr
      %got = llvm.call @rng_dev_read(%buf, %c16) : (!llvm.ptr, i64) -> i64
      %gotok = arith.cmpi sgt, %got, %c0 : i64
      %free = llvm.call @vq_stat(%q, %c6) : (!llvm.ptr, i64) -> i64
      %size = llvm.call @vq_stat(%q, %c7) : (!llvm.ptr, i64) -> i64
      %k11 = arith.constant 11 : i64
      %k12 = arith.constant 12 : i64
      %s1 = func.call @t_expect(%a1, %gotok, %k11) : (i64, i1, i64) -> i64
      %s2 = func.call @t_expect_eq(%s1, %free, %size, %k12) : (i64, i64, i64, i64) -> i64
      scf.yield %s2 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // test_virtio_qreset_mq's writer: 4 KiB writes at its own sectors through
  // the queue of its CPU until rec[1] is set.  rec: [0] blk device,
  // [1] stop, [2] writes done, [3] failures; arg: {rec, sector}.
  func.func private @mq_writer(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4096 = arith.constant 4096 : i64
    %rec = llvm.load %arg : !llvm.ptr -> !llvm.ptr
    %sp = llvm.getelementptr %arg[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %sector = llvm.load %sp : !llvm.ptr -> i64
    %dev = llvm.load %rec : !llvm.ptr -> !llvm.ptr
    %buf = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
    %stopp = llvm.getelementptr %rec[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %donep = llvm.getelementptr %rec[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %failp = llvm.getelementptr %rec[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    scf.while : () -> () {
      %s = llvm.load %stopp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %go = arith.cmpi eq, %s, %c0 : i64
      scf.condition(%go)
    } do {
      %w = llvm.call @blk_dev_rw(%dev, %c1, %sector, %buf, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi sge, %w, %c0 : i64
      %p = arith.select %ok, %donep, %failp : !llvm.ptr
      %o = llvm.atomicrmw add %p, %c1 acq_rel : !llvm.ptr, i64
      scf.yield
    }
    return %c0 : i64
  }
  // One 4 KiB read through the queue of this CPU; its result.
  func.func private @mq_reader(%rec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4096 = arith.constant 4096 : i64
    %sector = arith.constant 30000 : i64
    %dev = llvm.load %rec : !llvm.ptr -> !llvm.ptr
    %buf = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
    %r = llvm.call @blk_dev_rw(%dev, %c0, %sector, %buf, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @test_virtio_qreset_mq() -> i64 attributes {test.cases = "storage-mq"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c14 = arith.constant 14 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tag = llvm.mlir.addressof @vq_r0test : !llvm.ptr
    %bd = llvm.call @blk_find(%tag) : (!llvm.ptr) -> !llvm.ptr
    %has = llvm.icmp "ne" %bd, %null : !llvm.ptr
    %nq = scf.if %has -> (i64) {
      %n = llvm.call @blk_queue_count(%bd) : (!llvm.ptr) -> i64
      scf.yield %n : i64
    } else {
      scf.yield %c0 : i64
    }
    %gc = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %cpus = llvm.load %gc : !llvm.ptr -> i64
    %mq = arith.cmpi uge, %nq, %c3 : i64
    %enough = arith.cmpi uge, %cpus, %c3 : i64
    %r = scf.if %mq -> (i64) {
      %rr = scf.if %enough -> (i64) {
        %vd = llvm.load %bd : !llvm.ptr -> !llvm.ptr
        %q1 = llvm.call @blk_vq(%bd, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
        %n0 = layout.load %vd, @vdev::@resets : !llvm.ptr -> i64
        %r0 = llvm.call @vq_stat(%q1, %c14) : (!llvm.ptr, i64) -> i64
        %c32 = arith.constant 32 : i64
        %rec = llvm.call @alloc_zeroed(%c32) : (i64) -> !llvm.ptr
        llvm.store %bd, %rec : !llvm.ptr, !llvm.ptr
        %c16 = arith.constant 16 : i64
        %a0 = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
        %a2 = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
        llvm.store %rec, %a0 : !llvm.ptr, !llvm.ptr
        llvm.store %rec, %a2 : !llvm.ptr, !llvm.ptr
        %s0p = llvm.getelementptr %a0[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %s2p = llvm.getelementptr %a2[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %sec0 = arith.constant 20000 : i64
        %sec2 = arith.constant 20064 : i64
        llvm.store %sec0, %s0p : i64, !llvm.ptr
        llvm.store %sec2, %s2p : i64, !llvm.ptr
        %w0 = work.spawn @mq_writer(%a0) io on %c0
        %w2 = work.spawn @mq_writer(%a2) io on %c2
        // Queue 1 reset five times while queues 0 and 2 carry writes.
        %ms = arith.constant 2000000 : i64
        %bad = scf.for %i = %c0 to %c5 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
          %sl = llvm.call @sleep_ns(%ms) : (i64) -> i1
          %x = llvm.call @vq_reset(%q1) : (!llvm.ptr) -> i64
          %ok = arith.cmpi eq, %x, %c0 : i64
          %inc = arith.select %ok, %c0, %c1 : i64
          %a = arith.addi %acc, %inc : i64
          scf.yield %a : i64
        }
        %sl2 = llvm.call @sleep_ns(%ms) : (i64) -> i1
        %stopp = llvm.getelementptr %rec[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %c1, %stopp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %j0 = work.join %w0
        %j2 = work.join %w2
        %done = func.call @at(%rec, %c2) : (!llvm.ptr, i64) -> i64
        %fails = func.call @at(%rec, %c3) : (!llvm.ptr, i64) -> i64
        // Queue 1 works afterwards: a read from CPU 1 completes on it.
        %cq0 = llvm.call @blk_queue_stat(%bd, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
        %rd = work.spawn @mq_reader(%rec) io on %c1
        %got = work.join %rd
        %cq1 = llvm.call @blk_queue_stat(%bd, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
        %n1 = layout.load %vd, @vdev::@resets : !llvm.ptr -> i64
        %r1 = llvm.call @vq_stat(%q1, %c14) : (!llvm.ptr, i64) -> i64
        %free = llvm.call @vq_stat(%q1, %c6) : (!llvm.ptr, i64) -> i64
        %size = llvm.call @vq_stat(%q1, %c7) : (!llvm.ptr, i64) -> i64
        %resets = arith.subi %r1, %r0 : i64
        %wrote = arith.cmpi ugt, %done, %c0 : i64
        %c4096 = arith.constant 4096 : i64
        %on1 = arith.cmpi ugt, %cq1, %cq0 : i64
        %k1 = arith.constant 1 : i64
        %k2 = arith.constant 2 : i64
        %k3 = arith.constant 3 : i64
        %k4 = arith.constant 4 : i64
        %k5 = arith.constant 5 : i64
        %k6 = arith.constant 6 : i64
        %k7 = arith.constant 7 : i64
        %k8 = arith.constant 8 : i64
        %s1 = func.call @t_expect_eq(%c0, %bad, %c0, %k1) : (i64, i64, i64, i64) -> i64
        %s2 = func.call @t_expect(%s1, %wrote, %k2) : (i64, i1, i64) -> i64
        %s3 = func.call @t_expect_eq(%s2, %fails, %c0, %k3) : (i64, i64, i64, i64) -> i64
        %s4 = func.call @t_expect_eq(%s3, %n1, %n0, %k4) : (i64, i64, i64, i64) -> i64
        %s5 = func.call @t_expect_eq(%s4, %resets, %c5, %k5) : (i64, i64, i64, i64) -> i64
        %s6 = func.call @t_expect_eq(%s5, %got, %c4096, %k6) : (i64, i64, i64, i64) -> i64
        %s7 = func.call @t_expect(%s6, %on1, %k7) : (i64, i1, i64) -> i64
        %s8 = func.call @t_expect_eq(%s7, %free, %size, %k8) : (i64, i64, i64, i64) -> i64
        scf.yield %s8 : i64
      } else {
        %why = llvm.mlir.addressof @skip_cpus : !llvm.ptr
        %x = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      }
      scf.yield %rr : i64
    } else {
      %why = llvm.mlir.addressof @skip_nodisk : !llvm.ptr
      %x = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // test_virtio_poll_yield's counter: counts until rec[0] is set (or 5 s).
  // rec: [0] stop, [1 + cpu] count; arg: {rec, cpu}.
  func.func private @py_counter(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %rec = llvm.load %arg : !llvm.ptr -> !llvm.ptr
    %cp = llvm.getelementptr %arg[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %cpu = llvm.load %cp : !llvm.ptr -> i64
    %i = arith.addi %cpu, %c1 : i64
    %slot = llvm.getelementptr %rec[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %limit = arith.constant 5000000000 : i64
    %end = arith.addi %t0, %limit : i64
    scf.while : () -> () {
      %s = llvm.load %rec atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %live = arith.cmpi eq, %s, %c0 : i64
      %before = arith.cmpi slt, %now, %end : i64
      %go = arith.andi %live, %before : i1
      scf.condition(%go)
    } do {
      %o = llvm.atomicrmw add %slot, %c1 monotonic {alignment = 8 : i64} : !llvm.ptr, i64
      scf.yield
    }
    return %c0 : i64
  }
  // 300 entropy reads of 64 bytes; the failures.
  func.func private @py_loader(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %n = arith.constant 300 : i64
    %buf = llvm.alloca %c1 x !llvm.array<64 x i8> {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %g = llvm.call @rng_dev_read(%buf, %c64) : (!llvm.ptr, i64) -> i64
      %ok = arith.cmpi sgt, %g, %c0 : i64
      %inc = arith.select %ok, %c0, %c1 : i64
      %a = arith.addi %acc, %inc : i64
      scf.yield %a : i64
    }
    return %bad : i64
  }

  func.func @test_virtio_poll_yield() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gq = llvm.mlir.addressof @rng_vq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %present = llvm.icmp "ne" %q, %null : !llvm.ptr
    %r = scf.if %present -> (i64) {
      %gc = llvm.mlir.addressof @cpu_count : !llvm.ptr
      %n = llvm.load %gc : !llvm.ptr -> i64
      %x = arith.subi %n, %c1 : i64
      %own = llvm.call @vq_set_owner(%q, %x) : (!llvm.ptr, i64) -> i64
      %n1 = arith.addi %n, %c1 : i64
      %rb = arith.muli %n1, %c8 : i64
      %rec = llvm.call @alloc_zeroed(%rb) : (i64) -> !llvm.ptr
      %ab = arith.muli %n, %c16 : i64
      %args = llvm.call @alloc_zeroed(%ab) : (i64) -> !llvm.ptr
      %tb = arith.muli %n, %c8 : i64
      %tasks = llvm.call @alloc_zeroed(%tb) : (i64) -> !llvm.ptr
      %rd0 = llvm.call @vq_stat(%q, %c15) : (!llvm.ptr, i64) -> i64
      %wd0 = llvm.call @vq_stat(%q, %c16) : (!llvm.ptr, i64) -> i64
      %bd0 = llvm.call @vq_stat(%q, %c17) : (!llvm.ptr, i64) -> i64
      scf.for %cpu = %c0 to %n step %c1 : i64 {
        %a = arith.muli %cpu, %c2 : i64
        %ap = llvm.getelementptr %args[%a] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %rec, %ap : !llvm.ptr, !llvm.ptr
        %ai = llvm.getelementptr %ap[1] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %cpu, %ai : i64, !llvm.ptr
        %t = work.spawn @py_counter(%ap) batch on %cpu
        %tp = llvm.getelementptr %tasks[%cpu] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
      }
      %ld = work.spawn @py_loader(%rec) io on %x
      %bad = work.join %ld
      llvm.store %c1, %rec atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      scf.for %cpu = %c0 to %n step %c1 : i64 {
        %tp = llvm.getelementptr %tasks[%cpu] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
        %j = work.join %t
      }
      %rd1 = llvm.call @vq_stat(%q, %c15) : (!llvm.ptr, i64) -> i64
      %wd1 = llvm.call @vq_stat(%q, %c16) : (!llvm.ptr, i64) -> i64
      %bd1 = llvm.call @vq_stat(%q, %c17) : (!llvm.ptr, i64) -> i64
      %idle = scf.for %cpu = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %i = arith.addi %cpu, %c1 : i64
        %v = func.call @at(%rec, %i) : (!llvm.ptr, i64) -> i64
        %z = arith.cmpi eq, %v, %c0 : i64
        %inc = arith.select %z, %c1, %c0 : i64
        %a = arith.addi %acc, %inc : i64
        scf.yield %a : i64
      }
      %rounds = arith.cmpi ugt, %rd1, %rd0 : i64
      %wins = arith.cmpi ugt, %wd1, %wd0 : i64
      %busy = arith.cmpi ugt, %bd1, %bd0 : i64
      %k1 = arith.constant 1 : i64
      %k2 = arith.constant 2 : i64
      %k3 = arith.constant 3 : i64
      %k4 = arith.constant 4 : i64
      %k5 = arith.constant 5 : i64
      %k6 = arith.constant 6 : i64
      %s1 = func.call @t_expect_eq(%c0, %own, %c0, %k1) : (i64, i64, i64, i64) -> i64
      %s2 = func.call @t_expect_eq(%s1, %bad, %c0, %k2) : (i64, i64, i64, i64) -> i64
      %s3 = func.call @t_expect(%s2, %rounds, %k3) : (i64, i1, i64) -> i64
      %s4 = func.call @t_expect(%s3, %wins, %k4) : (i64, i1, i64) -> i64
      %s5 = func.call @t_expect(%s4, %busy, %k5) : (i64, i1, i64) -> i64
      %s6 = func.call @t_expect_eq(%s5, %idle, %c0, %k6) : (i64, i64, i64, i64) -> i64
      scf.yield %s6 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
}
