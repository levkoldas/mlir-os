// Virtio transport tests (io/virtio.mlir, io/vring.mlir, io/msix.mlir).
//
// Unit level, on detached queues (vq_alloc without a device; the test plays
// the device by reading the driver area and writing used elements):
// event-index arithmetic across the 16-bit wrap, the adaptive poll budget,
// the reset read-back timeout with fake status readers, split and packed
// submission/reaping with indirect tables, used ids that are not in flight
// (counted, nothing freed), packed wrap counters in both directions, and a
// vq_call timeout that must complete the request with -ETIMEDOUT and free
// its descriptors.
//
// Device level, on the virtio-rng queue (verify.sh base: split ring;
// verify.sh packed: virtio-rng-pci,packed=on): a 6-buffer chain through an
// indirect table, the ring layout matching the negotiated features, MSI-X
// routing: the queue owns table entry 1 (entry 0 is the configuration
// vector), after vq_set_owner the completion interrupt arrives on the
// new owner CPU, and a nested reset: a request collected by a reset
// completes into a callback whose vq_call times out and recovers the
// queue again (a queue reset with VIRTIO_F_RING_RESET, else a device
// reset), without deadlock.  Without the device these return 0.
//
// After a failed reset, on the surprise-removed disk of verify.sh unplug
// (test_unplug_reset_detach fails its reset first): the device stays
// FAILED and out of its DMA domain, nothing collected is left undelivered,
// submissions fail at once, its closed queues are neither reaped nor
// kicked, and a further reset or close answers at once.  Without that disk
// it returns 0.
module {
  llvm.mlir.global external @rng_vq() : !llvm.ptr
  llvm.mlir.global external @rng_dev() : !llvm.ptr
  llvm.mlir.global external @net_dev() : !llvm.ptr
  llvm.mlir.global internal constant @vt_unplug_serial("r0unplug\00")
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal @vt_doorbell(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @msg_packed("virtio-rng ring: packed\0A\00")
  llvm.mlir.global internal constant @msg_split("virtio-rng ring: split\0A\00")
  llvm.mlir.global internal constant @msg_bsub("virtio bench: ns per 6-buffer indirect submit \00")
  llvm.mlir.global internal constant @msg_breap(" ns per completion reaped \00")
  llvm.func @vring_need_event(i16, i16, i16) -> i1
  llvm.func @virtio_reset_poll(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @virtio_features(!llvm.ptr) -> i64
  llvm.func @vq_alloc(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @vq_submit(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @vq_kick(!llvm.ptr)
  llvm.func @vq_reap(!llvm.ptr) -> i64
  llvm.func @vq_call(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @kvm_steal_snap(!llvm.ptr)
  llvm.func @kvm_steal_max_since(!llvm.ptr) -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @virtio_poll_budget_next(i64, i1, i64) -> i64
  llvm.func @vq_stat(!llvm.ptr, i64) -> i64
  llvm.func @paging_translate(i64) -> i64
  llvm.func @vq_set_owner(!llvm.ptr, i64) -> i64
  llvm.func @rng_dev_read(!llvm.ptr, i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @free(!llvm.ptr)
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @virtio_reset(!llvm.ptr) -> i64
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @virtio_failed(!llvm.ptr) -> i1
  llvm.func @virtio_pci(!llvm.ptr) -> !llvm.ptr
  llvm.func @dma_translated(!llvm.ptr) -> i1
  llvm.func @blk_find(!llvm.ptr) -> !llvm.ptr
  llvm.func @blk_vq(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @blk_queue_count(!llvm.ptr) -> i64

  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  // Device side of the split ring: avail ring[i], descriptor i of a table,
  // used ring[i] = {id, len}.
  func.func private @avail_head(%avail: !llvm.ptr, %i: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %hdr = layout.size @vring_avail
    %o0 = arith.muli %i, %c2 : i64
    %o = arith.addi %o0, %hdr : i64
    %p = llvm.getelementptr %avail[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %p : !llvm.ptr -> i16
    %r = arith.extui %v : i16 to i64
    return %r : i64
  }
  func.func private @desc_at(%t: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @vring_desc
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %t[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @desc_flags(%t: !llvm.ptr, %i: i64) -> i64 {
    %d = func.call @desc_at(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %f = layout.load %d, @vring_desc::@flags : !llvm.ptr -> i16
    %r = arith.extui %f : i16 to i64
    return %r : i64
  }
  func.func private @used_put(%used: !llvm.ptr, %i: i64, %id: i64, %len: i64) {
    %esz = layout.size @vring_used_elem
    %hdr = layout.size @vring_used
    %o0 = arith.muli %i, %esz : i64
    %o = arith.addi %o0, %hdr : i64
    %e = llvm.getelementptr %used[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %id32 = arith.trunci %id : i64 to i32
    %len32 = arith.trunci %len : i64 to i32
    layout.store %id32, %e, @vring_used_elem::@id : i32, !llvm.ptr
    layout.store %len32, %e, @vring_used_elem::@len : i32, !llvm.ptr
    return
  }
  func.func private @used_publish(%used: !llvm.ptr, %idx: i64) {
    %i16 = arith.trunci %idx : i64 to i16
    layout.store %i16, %used, @vring_used::@idx atomic release : i16, !llvm.ptr
    return
  }

  // sg[i] = {base + i * stride, len}
  func.func private @fill_sg(%sg: !llvm.ptr, %n: i64, %base: !llvm.ptr, %stride: i64, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %esz = layout.size @sg
    scf.for %i = %c0 to %n step %c1 : i64 {
      %o = arith.muli %i, %stride : i64
      %b = llvm.getelementptr %base[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %bi = llvm.ptrtoint %b : !llvm.ptr to i64
      %w = arith.muli %i, %esz : i64
      %e = llvm.getelementptr %sg[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %bi, %e, @sg::@addr : i64, !llvm.ptr
      layout.store %len, %e, @sg::@len : i64, !llvm.ptr
    }
    return
  }

  // Completion log: [0] count, then {token, len} pairs.
  func.func private @vt_cb(%log: !llvm.ptr, %token: i64, %len: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %n = llvm.load %log : !llvm.ptr -> i64
    %w = arith.muli %n, %c2 : i64
    %i = arith.addi %w, %c1 : i64
    %tp = llvm.getelementptr %log[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %token, %tp : i64, !llvm.ptr
    %lp = llvm.getelementptr %tp[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %len, %lp : i64, !llvm.ptr
    %n1 = arith.addi %n, %c1 : i64
    llvm.store %n1, %log : i64, !llvm.ptr
    return
  }
  func.func private @log_at(%log: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %log[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // Detached queue with a RAM doorbell; the log receives completions.
  func.func private @detached(%mode: i64, %flags: i64, %log: !llvm.ptr) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %cb = work.fn_addr @vt_cb
    %q = llvm.call @vq_alloc(%null, %c0, %c8, %mode, %flags, %cb, %log) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %db = llvm.mlir.addressof @vt_doorbell : !llvm.ptr
    layout.store %db, %q, @vq::@notify : !llvm.ptr, !llvm.ptr
    return %q : !llvm.ptr
  }

  // Negotiated features of a bound device: only the transport set
  // (INDIRECT_DESC 28, EVENT_IDX 29, VERSION_1 32, ACCESS_PLATFORM 33,
  // RING_PACKED 34, RING_RESET 40) plus what the driver asked for.  virtio-rng (no device
  // bits) must have EVENT_IDX and VERSION_1, which QEMU always offers;
  // virtio-net asks for MAC (5), CTRL_VQ (17), CTRL_RX (18, its multicast
  // filter), MQ (22) and RSS (60) only, so CTRL_VLAN (19) and
  // CTRL_MAC_ADDR (23) stay off.
  func.func private @dev_features(%g: !llvm.ptr) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %dev = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %m1 = arith.constant -1 : i64
      scf.yield %m1 : i64
    } else {
      %f = llvm.call @virtio_features(%dev) : (!llvm.ptr) -> i64
      scf.yield %f : i64
    }
    return %r : i64
  }
  func.func @test_virtio_feature_mask() -> i64 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %transport = arith.constant 1130381705216 : i64
    %gr = llvm.mlir.addressof @rng_dev : !llvm.ptr
    %fr = func.call @dev_features(%gr) : (!llvm.ptr) -> i64
    %hasr = arith.cmpi ne, %fr, %m1 : i64
    %a1 = scf.if %hasr -> (i64) {
      // EVENT_IDX | VERSION_1
      %need = arith.constant 4831838208 : i64
      %got = arith.andi %fr, %need : i64
      %x0 = arith.constant 1 : i64
      %x1 = func.call @t_expect_eq(%c0, %got, %need, %x0) : (i64, i64, i64, i64) -> i64
      %extra = arith.xori %transport, %m1 : i64
      %stray = arith.andi %fr, %extra : i64
      %x2c = arith.constant 2 : i64
      %x2 = func.call @t_expect_eq(%x1, %stray, %c0, %x2c) : (i64, i64, i64, i64) -> i64
      scf.yield %x2 : i64
    } else {
      scf.yield %c0 : i64
    }
    %gn = llvm.mlir.addressof @net_dev : !llvm.ptr
    %fn = func.call @dev_features(%gn) : (!llvm.ptr) -> i64
    %hasn = arith.cmpi ne, %fn, %m1 : i64
    %a2 = scf.if %hasn -> (i64) {
      // CTRL_VLAN | CTRL_MAC_ADDR
      %ctrl = arith.constant 8912896 : i64
      %got = arith.andi %fn, %ctrl : i64
      %x3c = arith.constant 3 : i64
      %x3 = func.call @t_expect_eq(%a1, %got, %c0, %x3c) : (i64, i64, i64, i64) -> i64
      // CSUM | GUEST_CSUM | MTU | MAC | GUEST_TSO4 | GUEST_TSO6 |
      // HOST_TSO4 | HOST_TSO6 | MRG_RXBUF | STATUS | CTRL_VQ | CTRL_RX |
      // MQ | VQ_NOTF_COAL | NOTF_COAL | HASH_REPORT | RSS (net/netdrv.mlir)
      %wanted = arith.constant 1310547491569506731 : i64
      %allowed = arith.ori %transport, %wanted : i64
      %extra = arith.xori %allowed, %m1 : i64
      %stray = arith.andi %fn, %extra : i64
      %x4c = arith.constant 4 : i64
      %x4 = func.call @t_expect_eq(%x3, %stray, %c0, %x4c) : (i64, i64, i64, i64) -> i64
      scf.yield %x4 : i64
    } else {
      scf.yield %a1 : i64
    }
    return %a2 : i64
  }

  func.func @test_virtio_need_event() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %e0 = arith.constant 0 : i16
    %e1 = arith.constant 1 : i16
    %e4 = arith.constant 4 : i16
    %e5 = arith.constant 5 : i16
    %e2 = arith.constant 2 : i16
    %eFFFE = arith.constant -2 : i16
    %eFFFF = arith.constant -1 : i16
    %eFFFD = arith.constant -3 : i16
    %true = arith.constant true
    %a = llvm.call @vring_need_event(%e0, %e1, %e0) : (i16, i16, i16) -> i1
    %b = llvm.call @vring_need_event(%e4, %e5, %e4) : (i16, i16, i16) -> i1
    %c = llvm.call @vring_need_event(%e5, %e5, %e4) : (i16, i16, i16) -> i1
    // Batch old = 0xFFFE .. new = 0x0002 crosses the wrap.
    %d = llvm.call @vring_need_event(%eFFFF, %e2, %eFFFE) : (i16, i16, i16) -> i1
    %e = llvm.call @vring_need_event(%e1, %e2, %eFFFE) : (i16, i16, i16) -> i1
    %f = llvm.call @vring_need_event(%e2, %e2, %eFFFE) : (i16, i16, i16) -> i1
    %g = llvm.call @vring_need_event(%eFFFD, %e2, %eFFFE) : (i16, i16, i16) -> i1
    %h = llvm.call @vring_need_event(%eFFFE, %e2, %eFFFE) : (i16, i16, i16) -> i1
    // Nothing published: never notify.
    %i = llvm.call @vring_need_event(%e4, %e4, %e4) : (i16, i16, i16) -> i1
    %nc = arith.xori %c, %true : i1
    %nf = arith.xori %f, %true : i1
    %ng = arith.xori %g, %true : i1
    %ni = arith.xori %i, %true : i1
    %r1 = func.call @t_expect(%c0, %a, %c0) : (i64, i1, i64) -> i64
    %k1 = arith.constant 1 : i64
    %k2 = arith.constant 2 : i64
    %k3 = arith.constant 3 : i64
    %k4 = arith.constant 4 : i64
    %k5 = arith.constant 5 : i64
    %k6 = arith.constant 6 : i64
    %k7 = arith.constant 7 : i64
    %k8 = arith.constant 8 : i64
    %k9 = arith.constant 9 : i64
    %s1 = func.call @t_expect(%c0, %a, %k1) : (i64, i1, i64) -> i64
    %s2 = func.call @t_expect(%s1, %b, %k2) : (i64, i1, i64) -> i64
    %s3 = func.call @t_expect(%s2, %nc, %k3) : (i64, i1, i64) -> i64
    %s4 = func.call @t_expect(%s3, %d, %k4) : (i64, i1, i64) -> i64
    %s5 = func.call @t_expect(%s4, %e, %k5) : (i64, i1, i64) -> i64
    %s6 = func.call @t_expect(%s5, %nf, %k6) : (i64, i1, i64) -> i64
    %s7 = func.call @t_expect(%s6, %ng, %k7) : (i64, i1, i64) -> i64
    %s8 = func.call @t_expect(%s7, %h, %k8) : (i64, i1, i64) -> i64
    %s9 = func.call @t_expect(%s8, %ni, %k9) : (i64, i1, i64) -> i64
    return %s9 : i64
  }

  // Poll budget: on an otherwise idle CPU (load 0) it doubles after a
  // window that found work and halves after an empty one; with competing
  // runnable work it never grows, shrinking by load + 1 (found) or
  // 2 (load + 1) (empty); always within [1 us, 200 us].
  func.func @test_virtio_poll_budget() -> i64 {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %false = arith.constant false
    %b20 = arith.constant 20000 : i64
    %b150 = arith.constant 150000 : i64
    %b1500 = arith.constant 1500 : i64
    %a = llvm.call @virtio_poll_budget_next(%b20, %true, %c0) : (i64, i1, i64) -> i64
    %b = llvm.call @virtio_poll_budget_next(%b150, %true, %c0) : (i64, i1, i64) -> i64
    %c = llvm.call @virtio_poll_budget_next(%b20, %false, %c0) : (i64, i1, i64) -> i64
    %d = llvm.call @virtio_poll_budget_next(%b1500, %false, %c0) : (i64, i1, i64) -> i64
    %l1 = arith.constant 1 : i64
    %l3 = arith.constant 3 : i64
    %l7 = arith.constant 7 : i64
    %b200 = arith.constant 200000 : i64
    %b4 = arith.constant 4000 : i64
    %e = llvm.call @virtio_poll_budget_next(%b20, %true, %l1) : (i64, i1, i64) -> i64
    %f = llvm.call @virtio_poll_budget_next(%b20, %true, %l3) : (i64, i1, i64) -> i64
    %g = llvm.call @virtio_poll_budget_next(%b20, %false, %l1) : (i64, i1, i64) -> i64
    %h = llvm.call @virtio_poll_budget_next(%b4, %true, %l7) : (i64, i1, i64) -> i64
    %i = llvm.call @virtio_poll_budget_next(%b200, %true, %l1) : (i64, i1, i64) -> i64
    %x5 = arith.constant 5000 : i64
    %x100 = arith.constant 100000 : i64
    %x40 = arith.constant 40000 : i64
    %x200 = arith.constant 200000 : i64
    %x10 = arith.constant 10000 : i64
    %x1 = arith.constant 1000 : i64
    %k1 = arith.constant 1 : i64
    %k2 = arith.constant 2 : i64
    %k3 = arith.constant 3 : i64
    %k4 = arith.constant 4 : i64
    %s1 = func.call @t_expect_eq(%c0, %a, %x40, %k1) : (i64, i64, i64, i64) -> i64
    %s2 = func.call @t_expect_eq(%s1, %b, %x200, %k2) : (i64, i64, i64, i64) -> i64
    %s3 = func.call @t_expect_eq(%s2, %c, %x10, %k3) : (i64, i64, i64, i64) -> i64
    %s4 = func.call @t_expect_eq(%s3, %d, %x1, %k4) : (i64, i64, i64, i64) -> i64
    %k5 = arith.constant 5 : i64
    %k6 = arith.constant 6 : i64
    %k7 = arith.constant 7 : i64
    %k8 = arith.constant 8 : i64
    %k9 = arith.constant 9 : i64
    %s5 = func.call @t_expect_eq(%s4, %e, %x10, %k5) : (i64, i64, i64, i64) -> i64
    %s6 = func.call @t_expect_eq(%s5, %f, %x5, %k6) : (i64, i64, i64, i64) -> i64
    %s7 = func.call @t_expect_eq(%s6, %g, %x5, %k7) : (i64, i64, i64, i64) -> i64
    %s8 = func.call @t_expect_eq(%s7, %h, %x1, %k8) : (i64, i64, i64, i64) -> i64
    %s9 = func.call @t_expect_eq(%s8, %i, %x100, %k9) : (i64, i64, i64, i64) -> i64
    return %s9 : i64
  }

  func.func private @vt_countdown(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %v = llvm.load %ctx : !llvm.ptr -> i64
    %pos = arith.cmpi ugt, %v, %c0 : i64
    %d = arith.subi %v, %c1 : i64
    %n = arith.select %pos, %d, %c0 : i64
    llvm.store %n, %ctx : i64, !llvm.ptr
    return %v : i64
  }
  func.func private @vt_stuck(%ctx: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    return %c1 : i64
  }

  // Reset read-back: a status that reaches 0 after three reads succeeds; one
  // that never does times out after the bound.
  func.func @test_virtio_reset_timeout() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %ctx = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c3, %ctx : i64, !llvm.ptr
    %cd = work.fn_addr @vt_countdown
    %st = work.fn_addr @vt_stuck
    %sec = arith.constant 1000000000 : i64
    %ms2 = arith.constant 2000000 : i64
    %a = llvm.call @virtio_reset_poll(%cd, %ctx, %sec) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %left = llvm.load %ctx : !llvm.ptr -> i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %b = llvm.call @virtio_reset_poll(%st, %ctx, %ms2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    %waited = arith.cmpi sge, %dt, %ms2 : i64
    %etimedout = arith.constant -110 : i64
    %k1 = arith.constant 1 : i64
    %k2 = arith.constant 2 : i64
    %k3 = arith.constant 3 : i64
    %k4 = arith.constant 4 : i64
    %s1 = func.call @t_expect_eq(%c0, %a, %c0, %k1) : (i64, i64, i64, i64) -> i64
    %s2 = func.call @t_expect_eq(%s1, %left, %c0, %k2) : (i64, i64, i64, i64) -> i64
    %s3 = func.call @t_expect_eq(%s2, %b, %etimedout, %k3) : (i64, i64, i64, i64) -> i64
    %s4 = func.call @t_expect(%s3, %waited, %k4) : (i64, i1, i64) -> i64
    return %s4 : i64
  }

  // Split ring, size 8, INDIRECT_DESC, no EVENT_IDX.
  func.func @test_virtio_split_ring() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %one = arith.constant 1 : i64
    %log = llvm.alloca %one x !llvm.array<16 x i64> : (i64) -> !llvm.ptr
    %buf = llvm.alloca %one x !llvm.array<512 x i8> {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %sg1 = llvm.alloca %one x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %sg2 = llvm.alloca %one x !llvm.array<12 x i64> : (i64) -> !llvm.ptr
    llvm.store %c0, %log : i64, !llvm.ptr
    %q = func.call @detached(%c0, %c2, %log) : (i64, i64, !llvm.ptr) -> !llvm.ptr
    func.call @fill_sg(%sg1, %c2, %buf, %c64, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
    func.call @fill_sg(%sg2, %c6, %buf, %c64, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
    %t1 = arith.constant 111 : i64
    %t2 = arith.constant 222 : i64
    %r1 = llvm.call @vq_submit(%q, %sg1, %c1, %c1, %t1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %free1 = llvm.call @vq_stat(%q, %c6) : (!llvm.ptr, i64) -> i64
    %r2 = llvm.call @vq_submit(%q, %sg2, %c3, %c3, %t2) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %free2 = llvm.call @vq_stat(%q, %c6) : (!llvm.ptr, i64) -> i64
    %ind = llvm.call @vq_stat(%q, %c4) : (!llvm.ptr, i64) -> i64
    %k5 = arith.constant 5 : i64
    %indn = llvm.call @vq_stat(%q, %k5) : (!llvm.ptr, i64) -> i64
    %rempty = llvm.call @vq_submit(%q, %sg1, %c0, %c0, %t1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    llvm.call @vq_kick(%q) : (!llvm.ptr) -> ()
    %kicks = llvm.call @vq_stat(%q, %c0) : (!llvm.ptr, i64) -> i64
    // The device's view: avail ring and descriptors.
    %avail = layout.load %q, @vq::@driver_area : !llvm.ptr -> !llvm.ptr
    %used = layout.load %q, @vq::@device_area : !llvm.ptr -> !llvm.ptr
    %desc = layout.load %q, @vq::@desc : !llvm.ptr -> !llvm.ptr
    %aidx16 = layout.load %avail, @vring_avail::@idx : !llvm.ptr -> i16
    %aidx = arith.extui %aidx16 : i16 to i64
    %h1 = func.call @avail_head(%avail, %c0) : (!llvm.ptr, i64) -> i64
    %h2 = func.call @avail_head(%avail, %c1) : (!llvm.ptr, i64) -> i64
    %d2 = func.call @desc_at(%desc, %h2) : (!llvm.ptr, i64) -> !llvm.ptr
    %d2flags = func.call @desc_flags(%desc, %h2) : (!llvm.ptr, i64) -> i64
    %d2len32 = layout.load %d2, @vring_desc::@len : !llvm.ptr -> i32
    %d2len = arith.extui %d2len32 : i32 to i64
    %tbla = layout.load %d2, @vring_desc::@addr : !llvm.ptr -> i64
    %tbl = llvm.inttoptr %tbla : i64 to !llvm.ptr
    %t0addr = layout.load %tbl, @vring_desc::@addr : !llvm.ptr -> i64
    %t0flags = func.call @desc_flags(%tbl, %c0) : (!llvm.ptr, i64) -> i64
    %t5flags = func.call @desc_flags(%tbl, %k5) : (!llvm.ptr, i64) -> i64
    %t3flags = func.call @desc_flags(%tbl, %c3) : (!llvm.ptr, i64) -> i64
    // A detached queue has no DMA device: descriptors carry physical
    // addresses, and buf is on this task's kernel stack (mm/paging.mlir).
    %bufv = llvm.ptrtoint %buf : !llvm.ptr to i64
    %bufi = llvm.call @paging_translate(%bufv) : (i64) -> i64
    // Used element 0 names head 7, which is not in flight.
    %c7 = arith.constant 7 : i64
    func.call @used_put(%used, %c0, %c7, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @used_publish(%used, %c1) : (!llvm.ptr, i64) -> ()
    %n1 = llvm.call @vq_reap(%q) : (!llvm.ptr) -> i64
    %bad1 = llvm.call @vq_stat(%q, %c4) : (!llvm.ptr, i64) -> i64
    %free3 = llvm.call @vq_stat(%q, %c6) : (!llvm.ptr, i64) -> i64
    // Then chain 1, an id beyond the ring (300), chain 2.
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c300 = arith.constant 300 : i64
    func.call @used_put(%used, %c1, %h1, %c10) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @used_put(%used, %c2, %c300, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @used_put(%used, %c3, %h2, %c20) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @used_publish(%used, %c4) : (!llvm.ptr, i64) -> ()
    %n2 = llvm.call @vq_reap(%q) : (!llvm.ptr) -> i64
    %bad2 = llvm.call @vq_stat(%q, %c4) : (!llvm.ptr, i64) -> i64
    %free4 = llvm.call @vq_stat(%q, %c6) : (!llvm.ptr, i64) -> i64
    %lc = func.call @log_at(%log, %c0) : (!llvm.ptr, i64) -> i64
    %l1 = func.call @log_at(%log, %c1) : (!llvm.ptr, i64) -> i64
    %l2 = func.call @log_at(%log, %c2) : (!llvm.ptr, i64) -> i64
    %l3 = func.call @log_at(%log, %c3) : (!llvm.ptr, i64) -> i64
    %l4 = func.call @log_at(%log, %c4) : (!llvm.ptr, i64) -> i64
    %einval = arith.constant -22 : i64
    %c96 = arith.constant 96 : i64
    %e = arith.constant 1 : i64
    %s1 = func.call @t_expect_eq(%c0, %r1, %c0, %e) : (i64, i64, i64, i64) -> i64
    %s2 = func.call @t_expect_eq(%s1, %free1, %c6, %c2) : (i64, i64, i64, i64) -> i64
    %s3 = func.call @t_expect_eq(%s2, %r2, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %c5 = arith.constant 5 : i64
    %s4 = func.call @t_expect_eq(%s3, %free2, %c5, %c4) : (i64, i64, i64, i64) -> i64
    %s5 = func.call @t_expect_eq(%s4, %indn, %c1, %c5) : (i64, i64, i64, i64) -> i64
    %s6 = func.call @t_expect_eq(%s5, %ind, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %s7 = func.call @t_expect_eq(%s6, %rempty, %einval, %c7) : (i64, i64, i64, i64) -> i64
    %s8 = func.call @t_expect_eq(%s7, %kicks, %c1, %c8) : (i64, i64, i64, i64) -> i64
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
    %k23 = arith.constant 23 : i64
    %k24 = arith.constant 24 : i64
    %k25 = arith.constant 25 : i64
    %k26 = arith.constant 26 : i64
    %s9 = func.call @t_expect_eq(%s8, %aidx, %c2, %k9) : (i64, i64, i64, i64) -> i64
    %s10 = func.call @t_expect_eq(%s9, %d2flags, %c4, %k10) : (i64, i64, i64, i64) -> i64
    %s11 = func.call @t_expect_eq(%s10, %d2len, %c96, %k11) : (i64, i64, i64, i64) -> i64
    %s12 = func.call @t_expect_eq(%s11, %t0addr, %bufi, %k12) : (i64, i64, i64, i64) -> i64
    %s13 = func.call @t_expect_eq(%s12, %t0flags, %c1, %k13) : (i64, i64, i64, i64) -> i64
    %s14 = func.call @t_expect_eq(%s13, %t5flags, %c2, %k14) : (i64, i64, i64, i64) -> i64
    %s15 = func.call @t_expect_eq(%s14, %t3flags, %c3, %k15) : (i64, i64, i64, i64) -> i64
    %s16 = func.call @t_expect_eq(%s15, %n1, %c0, %k16) : (i64, i64, i64, i64) -> i64
    %s17 = func.call @t_expect_eq(%s16, %bad1, %c1, %k17) : (i64, i64, i64, i64) -> i64
    %s18 = func.call @t_expect_eq(%s17, %free3, %c5, %k18) : (i64, i64, i64, i64) -> i64
    %s19 = func.call @t_expect_eq(%s18, %n2, %c2, %k19) : (i64, i64, i64, i64) -> i64
    %s20 = func.call @t_expect_eq(%s19, %bad2, %c2, %k20) : (i64, i64, i64, i64) -> i64
    %s21 = func.call @t_expect_eq(%s20, %free4, %c8, %k21) : (i64, i64, i64, i64) -> i64
    %s22 = func.call @t_expect_eq(%s21, %lc, %c2, %k22) : (i64, i64, i64, i64) -> i64
    %s23 = func.call @t_expect_eq(%s22, %l1, %t1, %k23) : (i64, i64, i64, i64) -> i64
    %s24 = func.call @t_expect_eq(%s23, %l2, %c10, %k24) : (i64, i64, i64, i64) -> i64
    %s25 = func.call @t_expect_eq(%s24, %l3, %t2, %k25) : (i64, i64, i64, i64) -> i64
    %s26 = func.call @t_expect_eq(%s25, %l4, %c20, %k26) : (i64, i64, i64, i64) -> i64
    // Exhaustion: 8 single-buffer chains fit, the 9th does not.
    %posted = scf.for %i = %c0 to %c8 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %r = llvm.call @vq_submit(%q, %sg1, %c0, %c1, %i) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      %ok = arith.cmpi eq, %r, %c0 : i64
      %inc = arith.select %ok, %c1, %c0 : i64
      %a2 = arith.addi %acc, %inc : i64
      scf.yield %a2 : i64
    }
    %r9 = llvm.call @vq_submit(%q, %sg1, %c0, %c1, %c8) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %enospc = arith.constant -28 : i64
    %k27 = arith.constant 27 : i64
    %k28 = arith.constant 28 : i64
    %s27 = func.call @t_expect_eq(%s26, %posted, %c8, %k27) : (i64, i64, i64, i64) -> i64
    %s28 = func.call @t_expect_eq(%s27, %r9, %enospc, %k28) : (i64, i64, i64, i64) -> i64
    return %s28 : i64
  }

  func.func private @vt_count(%ctx: !llvm.ptr, %token: i64, %len: i64) {
    %c1 = arith.constant 1 : i64
    %n = llvm.load %ctx : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    llvm.store %n1, %ctx : i64, !llvm.ptr
    return
  }

  // Microbenchmark of the submission and completion paths (E3, E4) on a
  // detached split queue of 256 with INDIRECT_DESC: 64 rounds of 128
  // six-buffer chains (each through its head's preallocated indirect
  // table), all marked used by the test, then one vq_reap (batches of
  // VQ_REAP_BATCH under one lock).  Prints the mean cost per submission and
  // per completion; checks every completion was delivered once.
  func.func @test_virtio_batch_bench() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %c256 = arith.constant 256 : i64
    %c512 = arith.constant 512 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %one = arith.constant 1 : i64
    %count = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %count : i64, !llvm.ptr
    %cb = work.fn_addr @vt_count
    %q = llvm.call @vq_alloc(%null, %c0, %c256, %c0, %c2, %cb, %count) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %db = llvm.mlir.addressof @vt_doorbell : !llvm.ptr
    layout.store %db, %q, @vq::@notify : !llvm.ptr, !llvm.ptr
    %buf = llvm.call @alloc_zeroed(%c512) : (i64) -> !llvm.ptr
    %esz = layout.size @sg
    %sgb = arith.muli %esz, %c6 : i64
    %sg = llvm.alloca %sgb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c8 = arith.constant 8 : i64
    func.call @fill_sg(%sg, %c6, %buf, %c64, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
    %avail = layout.load %q, @vq::@driver_area : !llvm.ptr -> !llvm.ptr
    %used = layout.load %q, @vq::@device_area : !llvm.ptr -> !llvm.ptr
    %res:3 = scf.for %round = %c0 to %c64 step %c1 iter_args(%ts = %c0, %tr = %c0, %fails = %c0) -> (i64, i64, i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %f = scf.for %i = %c0 to %c128 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %r = llvm.call @vq_submit(%q, %sg, %c3, %c3, %i) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
        %bad = arith.cmpi ne, %r, %c0 : i64
        %b = arith.extui %bad : i1 to i64
        %a = arith.addi %acc, %b : i64
        scf.yield %a : i64
      }
      %t1 = llvm.call @monotonic_ns() : () -> i64
      // The device: every chain published this round is used.
      %base = arith.muli %round, %c128 : i64
      scf.for %i = %c0 to %c128 step %c1 : i64 {
        %k = arith.addi %base, %i : i64
        %slot = arith.remui %k, %c256 : i64
        %h = func.call @avail_head(%avail, %slot) : (!llvm.ptr, i64) -> i64
        func.call @used_put(%used, %slot, %h, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      }
      %end = arith.addi %base, %c128 : i64
      func.call @used_publish(%used, %end) : (!llvm.ptr, i64) -> ()
      %t2 = llvm.call @monotonic_ns() : () -> i64
      %n = llvm.call @vq_reap(%q) : (!llvm.ptr) -> i64
      %t3 = llvm.call @monotonic_ns() : () -> i64
      %ds = arith.subi %t1, %t0 : i64
      %dr = arith.subi %t3, %t2 : i64
      %ts2 = arith.addi %ts, %ds : i64
      %tr2 = arith.addi %tr, %dr : i64
      %short = arith.cmpi ne, %n, %c128 : i64
      %sh = arith.extui %short : i1 to i64
      %f2 = arith.addi %fails, %f : i64
      %f3 = arith.addi %f2, %sh : i64
      scf.yield %ts2, %tr2, %f3 : i64, i64, i64
    }
    %total = arith.muli %c64, %c128 : i64
    %psub = arith.divui %res#0, %total : i64
    %preap = arith.divui %res#1, %total : i64
    %m1 = llvm.mlir.addressof @msg_bsub : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%psub) : (i64) -> ()
    %m2 = llvm.mlir.addressof @msg_breap : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%preap) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    %got = llvm.load %count : !llvm.ptr -> i64
    %ind = arith.constant 5 : i64
    %chains = llvm.call @vq_stat(%q, %ind) : (!llvm.ptr, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %res#2, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %got, %total, %c2) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %chains, %total, %c3) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %a2 : i64
  }

  // Device side of the packed ring: mark slot used with (id, len, flags).
  func.func private @pk_use(%desc: !llvm.ptr, %slot: i64, %len: i64, %flags: i64) {
    %d = func.call @desc_at(%desc, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %l32 = arith.trunci %len : i64 to i32
    layout.store %l32, %d, @vring_pdesc::@len : i32, !llvm.ptr
    %f16 = arith.trunci %flags : i64 to i16
    layout.store %f16, %d, @vring_pdesc::@flags atomic release : i16, !llvm.ptr
    return
  }
  func.func private @pk_flags(%desc: !llvm.ptr, %slot: i64) -> i64 {
    %d = func.call @desc_at(%desc, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %f16 = layout.load %d, @vring_pdesc::@flags : !llvm.ptr -> i16
    %f = arith.extui %f16 : i16 to i64
    return %f : i64
  }

  // Packed ring, size 8, INDIRECT_DESC: chains, an indirect chain, then
  // enough chains to wrap the ring so both wrap counters flip.
  func.func @test_virtio_packed_ring() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %one = arith.constant 1 : i64
    %log = llvm.alloca %one x !llvm.array<16 x i64> : (i64) -> !llvm.ptr
    %buf = llvm.alloca %one x !llvm.array<512 x i8> {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %sg1 = llvm.alloca %one x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %sg2 = llvm.alloca %one x !llvm.array<12 x i64> : (i64) -> !llvm.ptr
    llvm.store %c0, %log : i64, !llvm.ptr
    %q = func.call @detached(%c1, %c2, %log) : (i64, i64, !llvm.ptr) -> !llvm.ptr
    func.call @fill_sg(%sg1, %c2, %buf, %c64, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
    func.call @fill_sg(%sg2, %c6, %buf, %c64, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
    %desc = layout.load %q, @vq::@desc : !llvm.ptr -> !llvm.ptr
    %t1 = arith.constant 111 : i64
    %t2 = arith.constant 222 : i64
    %r1 = llvm.call @vq_submit(%q, %sg1, %c1, %c1, %t1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %r2 = llvm.call @vq_submit(%q, %sg2, %c3, %c3, %t2) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    llvm.call @vq_kick(%q) : (!llvm.ptr) -> ()
    %kicks = llvm.call @vq_stat(%q, %c0) : (!llvm.ptr, i64) -> i64
    %f0 = func.call @pk_flags(%desc, %c0) : (!llvm.ptr, i64) -> i64
    %f1 = func.call @pk_flags(%desc, %c1) : (!llvm.ptr, i64) -> i64
    %f2 = func.call @pk_flags(%desc, %c2) : (!llvm.ptr, i64) -> i64
    %free1 = llvm.call @vq_stat(%q, %c6) : (!llvm.ptr, i64) -> i64
    // Used: AVAIL | USED with wrap counter 1.
    %u1 = arith.constant 32896 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    func.call @pk_use(%desc, %c0, %c10, %u1) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @pk_use(%desc, %c2, %c20, %u1) : (!llvm.ptr, i64, i64, i64) -> ()
    %n1 = llvm.call @vq_reap(%q) : (!llvm.ptr) -> i64
    %free2 = llvm.call @vq_stat(%q, %c6) : (!llvm.ptr, i64) -> i64
    %l1 = func.call @log_at(%log, %c1) : (!llvm.ptr, i64) -> i64
    %l2 = func.call @log_at(%log, %c2) : (!llvm.ptr, i64) -> i64
    %l3 = func.call @log_at(%log, %c3) : (!llvm.ptr, i64) -> i64
    %l4 = func.call @log_at(%log, %c4) : (!llvm.ptr, i64) -> i64
    // Three 2-descriptor chains at slots 3, 5, 7 (the last wraps to 0).
    %t3 = arith.constant 3 : i64
    %ra = llvm.call @vq_submit(%q, %sg1, %c1, %c1, %t3) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %rb = llvm.call @vq_submit(%q, %sg1, %c1, %c1, %t3) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %rc = llvm.call @vq_submit(%q, %sg1, %c1, %c1, %t3) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %f7 = func.call @pk_flags(%desc, %c7) : (!llvm.ptr, i64) -> i64
    %f0w = func.call @pk_flags(%desc, %c0) : (!llvm.ptr, i64) -> i64
    func.call @pk_use(%desc, %c3, %c1, %u1) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @pk_use(%desc, %c5, %c1, %u1) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @pk_use(%desc, %c7, %c1, %u1) : (!llvm.ptr, i64, i64, i64) -> ()
    %n2 = llvm.call @vq_reap(%q) : (!llvm.ptr) -> i64
    // Next chain at slots 1-2 with avail wrap 0; the device marks it used
    // with both bits clear (used wrap 0).
    %t4 = arith.constant 4 : i64
    %rd = llvm.call @vq_submit(%q, %sg1, %c1, %c1, %t4) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %f1w = func.call @pk_flags(%desc, %c1) : (!llvm.ptr, i64) -> i64
    %f2w = func.call @pk_flags(%desc, %c2) : (!llvm.ptr, i64) -> i64
    func.call @pk_use(%desc, %c1, %c5, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    %n3 = llvm.call @vq_reap(%q) : (!llvm.ptr) -> i64
    %free3 = llvm.call @vq_stat(%q, %c6) : (!llvm.ptr, i64) -> i64
    %lc = func.call @log_at(%log, %c0) : (!llvm.ptr, i64) -> i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %l11 = func.call @log_at(%log, %c11) : (!llvm.ptr, i64) -> i64
    %l12 = func.call @log_at(%log, %c12) : (!llvm.ptr, i64) -> i64
    %fa = arith.constant 129 : i64
    %fb = arith.constant 130 : i64
    %fc = arith.constant 132 : i64
    %fw2 = arith.constant 32770 : i64
    %fw1 = arith.constant 32769 : i64
    %k = arith.constant 1 : i64
    %s1 = func.call @t_expect_eq(%c0, %r1, %c0, %k) : (i64, i64, i64, i64) -> i64
    %s2 = func.call @t_expect_eq(%s1, %r2, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %s3 = func.call @t_expect_eq(%s2, %kicks, %c1, %c3) : (i64, i64, i64, i64) -> i64
    %s4 = func.call @t_expect_eq(%s3, %f0, %fa, %c4) : (i64, i64, i64, i64) -> i64
    %s5 = func.call @t_expect_eq(%s4, %f1, %fb, %c5) : (i64, i64, i64, i64) -> i64
    %s6 = func.call @t_expect_eq(%s5, %f2, %fc, %c6) : (i64, i64, i64, i64) -> i64
    %s7 = func.call @t_expect_eq(%s6, %free1, %c5, %c7) : (i64, i64, i64, i64) -> i64
    %s8 = func.call @t_expect_eq(%s7, %n1, %c2, %c8) : (i64, i64, i64, i64) -> i64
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
    %k23 = arith.constant 23 : i64
    %k24 = arith.constant 24 : i64
    %k25 = arith.constant 25 : i64
    %k26 = arith.constant 26 : i64
    %s9 = func.call @t_expect_eq(%s8, %free2, %c8, %k9) : (i64, i64, i64, i64) -> i64
    %s10 = func.call @t_expect_eq(%s9, %l1, %t1, %k10) : (i64, i64, i64, i64) -> i64
    %s11 = func.call @t_expect_eq(%s10, %l2, %c10, %k11) : (i64, i64, i64, i64) -> i64
    %s12 = func.call @t_expect_eq(%s11, %l3, %t2, %k12) : (i64, i64, i64, i64) -> i64
    %s13 = func.call @t_expect_eq(%s12, %l4, %c20, %k13) : (i64, i64, i64, i64) -> i64
    %s14 = func.call @t_expect_eq(%s13, %ra, %c0, %k14) : (i64, i64, i64, i64) -> i64
    %s15 = func.call @t_expect_eq(%s14, %rb, %c0, %k15) : (i64, i64, i64, i64) -> i64
    %s16 = func.call @t_expect_eq(%s15, %rc, %c0, %k16) : (i64, i64, i64, i64) -> i64
    %s17 = func.call @t_expect_eq(%s16, %f7, %fa, %k17) : (i64, i64, i64, i64) -> i64
    %s18 = func.call @t_expect_eq(%s17, %f0w, %fw2, %k18) : (i64, i64, i64, i64) -> i64
    %s19 = func.call @t_expect_eq(%s18, %n2, %c3, %k19) : (i64, i64, i64, i64) -> i64
    %s20 = func.call @t_expect_eq(%s19, %rd, %c0, %k20) : (i64, i64, i64, i64) -> i64
    %s21 = func.call @t_expect_eq(%s20, %f1w, %fw1, %k21) : (i64, i64, i64, i64) -> i64
    %s22 = func.call @t_expect_eq(%s21, %f2w, %fw2, %k22) : (i64, i64, i64, i64) -> i64
    %s23 = func.call @t_expect_eq(%s22, %n3, %c1, %k23) : (i64, i64, i64, i64) -> i64
    %s24 = func.call @t_expect_eq(%s23, %free3, %c8, %k24) : (i64, i64, i64, i64) -> i64
    %s25 = func.call @t_expect_eq(%s24, %lc, %c6, %k25) : (i64, i64, i64, i64) -> i64
    %s26 = func.call @t_expect_eq(%s25, %l11, %t4, %k26) : (i64, i64, i64, i64) -> i64
    %k27 = arith.constant 27 : i64
    %s27 = func.call @t_expect_eq(%s26, %l12, %c5, %k27) : (i64, i64, i64, i64) -> i64
    return %s27 : i64
  }

  // A synchronous request the device never completes: -ETIMEDOUT, and the
  // chain is reclaimed (no posted chain is abandoned).  The timeout counts
  // unstolen time: the call returns no earlier than its 20 ms and no later
  // than 20 ms + the largest steal any vCPU accrued meanwhile + 500 ms of
  // wake-up slack, so a device that never answers still times out.
  func.func @test_virtio_call_timeout() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %one = arith.constant 1 : i64
    %log = llvm.alloca %one x !llvm.array<16 x i64> : (i64) -> !llvm.ptr
    %buf = llvm.alloca %one x !llvm.array<64 x i8> {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %sg = llvm.alloca %one x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    llvm.store %c0, %log : i64, !llvm.ptr
    %q = func.call @detached(%c0, %c0, %log) : (i64, i64, !llvm.ptr) -> !llvm.ptr
    func.call @fill_sg(%sg, %c1, %buf, %c16, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
    %ms = arith.constant 20000000 : i64
    %ncpu = layout.constant @MAX_CPUS
    %snap = llvm.alloca %ncpu x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @kvm_steal_snap(%snap) : (!llvm.ptr) -> ()
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %r = llvm.call @vq_call(%q, %sg, %c0, %c1, %ms) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %stolen = llvm.call @kvm_steal_max_since(%snap) : (!llvm.ptr) -> i64
    %free = llvm.call @vq_stat(%q, %c6) : (!llvm.ptr, i64) -> i64
    %etimedout = arith.constant -110 : i64
    %s1 = func.call @t_expect_eq(%c0, %r, %etimedout, %c1) : (i64, i64, i64, i64) -> i64
    %s2 = func.call @t_expect_eq(%s1, %free, %c8, %c2) : (i64, i64, i64, i64) -> i64
    %dt = arith.subi %t1, %t0 : i64
    %slack = arith.constant 500000000 : i64
    %lim0 = arith.addi %ms, %stolen : i64
    %lim = arith.addi %lim0, %slack : i64
    %early = arith.cmpi slt, %dt, %ms : i64
    %late = arith.cmpi sgt, %dt, %lim : i64
    %bad = arith.ori %early, %late : i1
    %true = arith.constant true
    %ok = arith.xori %bad, %true : i1
    %c3 = arith.constant 3 : i64
    %s3 = func.call @t_expect(%s2, %ok, %c3) : (i64, i1, i64) -> i64
    return %s3 : i64
  }

  // Six 8-byte device-writable buffers in one request: 48 bytes of entropy
  // through an indirect table when INDIRECT_DESC was negotiated; the queue
  // layout follows VIRTIO_F_RING_PACKED.
  func.func @test_virtio_rng_chain() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %gq = llvm.mlir.addressof @rng_vq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %present = llvm.icmp "ne" %q, %null : !llvm.ptr
    %r = scf.if %present -> (i64) {
      %gd = llvm.mlir.addressof @rng_dev : !llvm.ptr
      %dev = llvm.load %gd : !llvm.ptr -> !llvm.ptr
      %feat = llvm.call @virtio_features(%dev) : (!llvm.ptr) -> i64
      %c28 = arith.constant 28 : i64
      %c34 = arith.constant 34 : i64
      %ib = arith.shrui %feat, %c28 : i64
      %ind = arith.andi %ib, %c1 : i64
      %pb = arith.shrui %feat, %c34 : i64
      %packed = arith.andi %pb, %c1 : i64
      %ispacked = arith.cmpi ne, %packed, %c0 : i64
      scf.if %ispacked {
        %m = llvm.mlir.addressof @msg_packed : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
      } else {
        %m = llvm.mlir.addressof @msg_split : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
      }
      %mode = llvm.call @vq_stat(%q, %c8) : (!llvm.ptr, i64) -> i64
      %one = arith.constant 1 : i64
      %buf = llvm.alloca %one x !llvm.array<48 x i8> {alignment = 16 : i64} : (i64) -> !llvm.ptr
      %z8 = arith.constant 0 : i8
      %c48 = arith.constant 48 : i64
      "llvm.intr.memset"(%buf, %z8, %c48) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      %sg = llvm.alloca %one x !llvm.array<12 x i64> : (i64) -> !llvm.ptr
      func.call @fill_sg(%sg, %c6, %buf, %c8, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
      %ind0 = llvm.call @vq_stat(%q, %c5) : (!llvm.ptr, i64) -> i64
      %sec = arith.constant 1000000000 : i64
      %got = llvm.call @vq_call(%q, %sg, %c0, %c6, %sec) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      %ind1 = llvm.call @vq_stat(%q, %c5) : (!llvm.ptr, i64) -> i64
      %dind = arith.subi %ind1, %ind0 : i64
      // Every 8-byte buffer received data (all-zero has probability 2^-64).
      %filled = scf.for %i = %c0 to %c6 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %o = arith.muli %i, %c8 : i64
        %p = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %w = llvm.load %p : !llvm.ptr -> i64
        %nz = arith.cmpi ne, %w, %c0 : i64
        %inc = arith.select %nz, %c1, %c0 : i64
        %a2 = arith.addi %acc, %inc : i64
        scf.yield %a2 : i64
      }
      %k2 = arith.constant 2 : i64
      %k3 = arith.constant 3 : i64
      %k4 = arith.constant 4 : i64
      %s1 = func.call @t_expect_eq(%c0, %got, %c48, %c1) : (i64, i64, i64, i64) -> i64
      %s2 = func.call @t_expect_eq(%s1, %filled, %c6, %k2) : (i64, i64, i64, i64) -> i64
      %s3 = func.call @t_expect_eq(%s2, %dind, %ind, %k3) : (i64, i64, i64, i64) -> i64
      %s4 = func.call @t_expect_eq(%s3, %mode, %packed, %k4) : (i64, i64, i64, i64) -> i64
      scf.yield %s4 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // One blocking rng read with the queue owned by `cpu`: the completion
  // interrupt must arrive on that CPU.  0 or a nonzero code.
  func.func private @read_on(%q: !llvm.ptr, %cpu: i64, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    // An earlier completion's poll round (about 200 us, io/virtio.mlir
    // poll_round) keeps reaping this queue with device interrupts
    // suppressed; a request completing inside it raises no interrupt.  Let
    // it close.
    %quiet = arith.constant 1000000 : i64
    %slept = llvm.call @sleep_ns(%quiet) : (i64) -> i1
    %set = llvm.call @vq_set_owner(%q, %cpu) : (!llvm.ptr, i64) -> i64
    %irq0 = llvm.call @vq_stat(%q, %c1) : (!llvm.ptr, i64) -> i64
    %one = arith.constant 1 : i64
    %buf = llvm.alloca %one x !llvm.array<16 x i8> {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %got = llvm.call @rng_dev_read(%buf, %c16) : (!llvm.ptr, i64) -> i64
    %irq1 = llvm.call @vq_stat(%q, %c1) : (!llvm.ptr, i64) -> i64
    %last = llvm.call @vq_stat(%q, %c2) : (!llvm.ptr, i64) -> i64
    %owner = llvm.call @vq_stat(%q, %c9) : (!llvm.ptr, i64) -> i64
    %more = arith.cmpi ugt, %irq1, %irq0 : i64
    %gotok = arith.cmpi sgt, %got, %c0 : i64
    %b1 = arith.addi %base, %c1 : i64
    %b2 = arith.addi %base, %c2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %b3 = arith.addi %base, %c3 : i64
    %b4 = arith.addi %base, %c4 : i64
    %b5 = arith.addi %base, %c5 : i64
    %s1 = func.call @t_expect_eq(%c0, %set, %c0, %b1) : (i64, i64, i64, i64) -> i64
    %s2 = func.call @t_expect(%s1, %gotok, %b2) : (i64, i1, i64) -> i64
    %s3 = func.call @t_expect(%s2, %more, %b3) : (i64, i1, i64) -> i64
    %s4 = func.call @t_expect_eq(%s3, %last, %cpu, %b4) : (i64, i64, i64, i64) -> i64
    %s5 = func.call @t_expect_eq(%s4, %owner, %cpu, %b5) : (i64, i64, i64, i64) -> i64
    return %s5 : i64
  }

  func.func @test_virtio_msix_routing() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %gq = llvm.mlir.addressof @rng_vq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %present = llvm.icmp "ne" %q, %null : !llvm.ptr
    %r = scf.if %present -> (i64) {
      %vec = llvm.call @vq_stat(%q, %c10) : (!llvm.ptr, i64) -> i64
      %hasvec = arith.cmpi ne, %vec, %c0 : i64
      %cc = llvm.mlir.addressof @cpu_count : !llvm.ptr
      %n = llvm.load %cc : !llvm.ptr -> i64
      %last = arith.subi %n, %c1 : i64
      %far = func.call @read_on(%q, %last, %c10) : (!llvm.ptr, i64, i64) -> i64
      %c20 = arith.constant 20 : i64
      %home = func.call @read_on(%q, %c0, %c20) : (!llvm.ptr, i64, i64) -> i64
      %c11 = arith.constant 11 : i64
      %entry = llvm.call @vq_stat(%q, %c11) : (!llvm.ptr, i64) -> i64
      %c2 = arith.constant 2 : i64
      %s1 = func.call @t_expect(%c0, %hasvec, %c1) : (i64, i1, i64) -> i64
      %s2 = func.call @t_expect_eq(%s1, %far, %c0, %far) : (i64, i64, i64, i64) -> i64
      %s3 = func.call @t_expect_eq(%s2, %home, %c0, %home) : (i64, i64, i64, i64) -> i64
      %s4 = func.call @t_expect_eq(%s3, %entry, %c1, %c2) : (i64, i64, i64, i64) -> i64
      scf.yield %s4 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Callback of test_virtio_reset_nested; context `layout.struct
  // @vt_nested` (guest/layout/virtio_test.mlir).  A request collected by a reset (-ETIMEDOUT)
  // makes it issue, once, a vq_call the device never answers: virtio-rng
  // completes a request only with entropy written into it, and this one
  // carries a device-readable buffer only.  That call times out and resets
  // the device again from inside the first reset's delivery.
  func.func private @vt_nested_cb(%rec: !llvm.ptr, %token: i64, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %etimedout = arith.constant -110 : i64
    %n = layout.load %rec, @vt_nested::@calls : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %rec, @vt_nested::@calls : i64, !llvm.ptr
    layout.store %token, %rec, @vt_nested::@token : i64, !llvm.ptr
    layout.store %len, %rec, @vt_nested::@len : i64, !llvm.ptr
    %prev = layout.load %rec, @vt_nested::@nested : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %prev, %c1 : i64
    %collected = arith.cmpi eq, %len, %etimedout : i64
    %go = arith.andi %fresh, %collected : i1
    scf.if %go {
      %q = layout.load %rec, @vt_nested::@q : !llvm.ptr -> !llvm.ptr
      %buf = llvm.alloca %c1 x !llvm.array<16 x i8> {alignment = 16 : i64} : (i64) -> !llvm.ptr
      %sg = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
      func.call @fill_sg(%sg, %c1, %buf, %c16, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
      %ms20 = arith.constant 20000000 : i64
      %r = llvm.call @vq_call(%q, %sg, %c1, %c0, %ms20) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      layout.store %r, %rec, @vt_nested::@nested : i64, !llvm.ptr
    }
    return
  }

  // One attempt of test_virtio_reset_nested: an asynchronous
  // device-readable request on the rng queue (callback vt_nested_cb), then
  // a reset.  -1 when the nested call did not run (another entropy read
  // made the device complete the request before the reset collected it),
  // else 0 or a failure code.
  func.func private @vt_nested_once(%q: !llvm.ptr, %dev: !llvm.ptr, %rec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %etimedout = arith.constant -110 : i64
    %token = arith.constant 77 : i64
    layout.store %c0, %rec, @vt_nested::@calls : i64, !llvm.ptr
    layout.store %c0, %rec, @vt_nested::@token : i64, !llvm.ptr
    layout.store %c0, %rec, @vt_nested::@len : i64, !llvm.ptr
    layout.store %c1, %rec, @vt_nested::@nested : i64, !llvm.ptr
    %cb0 = layout.load %q, @vq::@cb : !llvm.ptr -> !llvm.ptr
    %ctx0 = layout.load %q, @vq::@ctx : !llvm.ptr -> !llvm.ptr
    %cb = work.fn_addr @vt_nested_cb
    layout.store %cb, %q, @vq::@cb : !llvm.ptr, !llvm.ptr
    layout.store %rec, %q, @vq::@ctx : !llvm.ptr, !llvm.ptr
    %buf = llvm.alloca %c1 x !llvm.array<16 x i8> {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %sg = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    func.call @fill_sg(%sg, %c1, %buf, %c16, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
    %n0 = layout.load %dev, @vdev::@resets : !llvm.ptr -> i64
    %q0 = layout.load %q, @vq::@resets : !llvm.ptr -> i64
    %s = llvm.call @vq_submit(%q, %sg, %c1, %c0, %token) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
    llvm.call @vq_kick(%q) : (!llvm.ptr) -> ()
    %rr = llvm.call @virtio_reset(%dev) : (!llvm.ptr) -> i64
    %n1 = layout.load %dev, @vdev::@resets : !llvm.ptr -> i64
    // The request is no longer in flight: the queue's own callback back.
    layout.store %cb0, %q, @vq::@cb : !llvm.ptr, !llvm.ptr
    layout.store %ctx0, %q, @vq::@ctx : !llvm.ptr, !llvm.ptr
    %nested = layout.load %rec, @vt_nested::@nested : !llvm.ptr -> i64
    %ran = arith.cmpi ne, %nested, %c1 : i64
    %posted = arith.cmpi eq, %s, %c0 : i64
    %res = scf.if %ran -> (i64) {
      %calls = layout.load %rec, @vt_nested::@calls : !llvm.ptr -> i64
      %tok = layout.load %rec, @vt_nested::@token : !llvm.ptr -> i64
      %len = layout.load %rec, @vt_nested::@len : !llvm.ptr -> i64
      // The nested call's recovery: with RING_RESET a queue reset (one
      // device reset, one queue reset), else a second device reset.
      %q1 = layout.load %q, @vq::@resets : !llvm.ptr -> i64
      %qres = arith.subi %q1, %q0 : i64
      %feat = llvm.call @virtio_features(%dev) : (!llvm.ptr) -> i64
      %c40 = arith.constant 40 : i64
      %fb = arith.shrui %feat, %c40 : i64
      %rrb = arith.andi %fb, %c1 : i64
      %ring_reset = arith.cmpi ne, %rrb, %c0 : i64
      %dres = arith.subi %n1, %n0 : i64
      %resets = arith.addi %dres, %qres : i64
      %wantd = arith.select %ring_reset, %c1, %c2 : i64
      %k3 = arith.constant 3 : i64
      %k4 = arith.constant 4 : i64
      %k5 = arith.constant 5 : i64
      %k6 = arith.constant 6 : i64
      %k7 = arith.constant 7 : i64
      %s2 = func.call @t_expect_eq(%c0, %rr, %c0, %c2) : (i64, i64, i64, i64) -> i64
      %s3 = func.call @t_expect_eq(%s2, %calls, %c1, %k3) : (i64, i64, i64, i64) -> i64
      %s4 = func.call @t_expect_eq(%s3, %tok, %token, %k4) : (i64, i64, i64, i64) -> i64
      %s5 = func.call @t_expect_eq(%s4, %len, %etimedout, %k5) : (i64, i64, i64, i64) -> i64
      %s6 = func.call @t_expect_eq(%s5, %nested, %etimedout, %k6) : (i64, i64, i64, i64) -> i64
      %s7 = func.call @t_expect_eq(%s6, %resets, %c2, %k7) : (i64, i64, i64, i64) -> i64
      %k8 = arith.constant 8 : i64
      %s8 = func.call @t_expect_eq(%s7, %dres, %wantd, %k8) : (i64, i64, i64, i64) -> i64
      scf.yield %s8 : i64
    } else {
      %x = arith.select %posted, %m1, %c1 : i64
      scf.yield %x : i64
    }
    return %res : i64
  }

  // A completion delivered by a reset runs a callback whose vq_call times
  // out and resets the device again (up to 3 attempts, see vt_nested_once).
  // Both resets finish, the device answers afterwards and every descriptor
  // is free again.
  func.func @test_virtio_reset_nested() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %gq = llvm.mlir.addressof @rng_vq : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %present = llvm.icmp "ne" %q, %null : !llvm.ptr
    %r = scf.if %present -> (i64) {
      %gd = llvm.mlir.addressof @rng_dev : !llvm.ptr
      %dev = llvm.load %gd : !llvm.ptr -> !llvm.ptr
      %rsz = layout.size @vt_nested
      %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      layout.store %q, %rec, @vt_nested::@q : !llvm.ptr, !llvm.ptr
      %out:2 = scf.while (%k = %c0, %acc = %m1) : (i64, i64) -> (i64, i64) {
        %open = arith.cmpi eq, %acc, %m1 : i64
        %more = arith.cmpi ult, %k, %c3 : i64
        %go = arith.andi %open, %more : i1
        scf.condition(%go) %k, %acc : i64, i64
      } do {
      ^bb0(%k2: i64, %a2: i64):
        %x = func.call @vt_nested_once(%q, %dev, %rec) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        %k3 = arith.addi %k2, %c1 : i64
        scf.yield %k3, %x : i64, i64
      }
      %never = arith.cmpi eq, %out#1, %m1 : i64
      %k10 = arith.constant 10 : i64
      %a1 = arith.select %never, %k10, %out#1 : i64
      %buf = llvm.alloca %c1 x !llvm.array<16 x i8> {alignment = 16 : i64} : (i64) -> !llvm.ptr
      %got = llvm.call @rng_dev_read(%buf, %c16) : (!llvm.ptr, i64) -> i64
      %gotok = arith.cmpi sgt, %got, %c0 : i64
      %k11 = arith.constant 11 : i64
      %s1 = func.call @t_expect(%a1, %gotok, %k11) : (i64, i1, i64) -> i64
      %free = llvm.call @vq_stat(%q, %c6) : (!llvm.ptr, i64) -> i64
      %size = llvm.call @vq_stat(%q, %c7) : (!llvm.ptr, i64) -> i64
      %k12 = arith.constant 12 : i64
      %s2 = func.call @t_expect_eq(%s1, %free, %size, %k12) : (i64, i64, i64, i64) -> i64
      scf.yield %s2 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // The surprise-removed disk after its failed reset (verify.sh unplug;
  // test_unplug_reset_detach runs first): FAILED, every request the reset
  // collected delivered, a submission refused at once with -EIO, the closed
  // queue neither reaped nor kicked (its ring is gone), a new reset
  // answering -EIO and virtio_close returning at once (no second status
  // poll, no reset counted), the device still out of its DMA domain.
  func.func @test_virtio_reset_fail_detaches() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %true = arith.constant true
    %eio = arith.constant -5 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tag = llvm.mlir.addressof @vt_unplug_serial : !llvm.ptr
    %bd = llvm.call @blk_find(%tag) : (!llvm.ptr) -> !llvm.ptr
    %has = llvm.icmp "ne" %bd, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
      %vd = llvm.load %bd : !llvm.ptr -> !llvm.ptr
      %pci = llvm.call @virtio_pci(%vd) : (!llvm.ptr) -> !llvm.ptr
      %failed = llvm.call @virtio_failed(%vd) : (!llvm.ptr) -> i1
      %s1 = func.call @t_expect(%c0, %failed, %c1) : (i64, i1, i64) -> i64
      %nq = llvm.call @blk_queue_count(%bd) : (!llvm.ptr) -> i64
      %left = scf.for %i = %c0 to %nq step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %q = llvm.call @blk_vq(%bd, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %n = layout.load %q, @vq::@drained : !llvm.ptr -> i64
        %a = arith.addi %acc, %n : i64
        scf.yield %a : i64
      }
      %k2 = arith.constant 2 : i64
      %s2 = func.call @t_expect_eq(%s1, %left, %c0, %k2) : (i64, i64, i64, i64) -> i64
      %q0 = llvm.call @blk_vq(%bd, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
      %buf = llvm.alloca %c1 x !llvm.array<64 x i8> {alignment = 16 : i64} : (i64) -> !llvm.ptr
      %sg = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
      func.call @fill_sg(%sg, %c1, %buf, %c64, %c64) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> ()
      %sub = llvm.call @vq_submit(%q0, %sg, %c1, %c0, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      %k3 = arith.constant 3 : i64
      %s3 = func.call @t_expect_eq(%s2, %sub, %eio, %k3) : (i64, i64, i64, i64) -> i64
      %n0 = layout.load %vd, @vdev::@resets : !llvm.ptr -> i64
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %rs = llvm.call @virtio_reset(%vd) : (!llvm.ptr) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %n1 = layout.load %vd, @vdev::@resets : !llvm.ptr -> i64
      %k4 = arith.constant 4 : i64
      %s4 = func.call @t_expect_eq(%s3, %rs, %eio, %k4) : (i64, i64, i64, i64) -> i64
      %dt = arith.subi %t1, %t0 : i64
      %ms100 = arith.constant 100000000 : i64
      %quick = arith.cmpi slt, %dt, %ms100 : i64
      %k5 = arith.constant 5 : i64
      %s5 = func.call @t_expect(%s4, %quick, %k5) : (i64, i1, i64) -> i64
      %k6 = arith.constant 6 : i64
      %s6 = func.call @t_expect_eq(%s5, %n1, %n0, %k6) : (i64, i64, i64, i64) -> i64
      %tr = llvm.call @dma_translated(%pci) : (!llvm.ptr) -> i1
      %untr = arith.xori %tr, %true : i1
      %k7 = arith.constant 7 : i64
      %s7 = func.call @t_expect(%s6, %untr, %k7) : (i64, i1, i64) -> i64
      llvm.call @vq_kick(%q0) : (!llvm.ptr) -> ()
      %reaped = llvm.call @vq_reap(%q0) : (!llvm.ptr) -> i64
      %k8 = arith.constant 8 : i64
      %s8 = func.call @t_expect_eq(%s7, %reaped, %c0, %k8) : (i64, i64, i64, i64) -> i64
      %t2 = llvm.call @monotonic_ns() : () -> i64
      llvm.call @virtio_close(%vd) : (!llvm.ptr) -> ()
      %t3 = llvm.call @monotonic_ns() : () -> i64
      %n2 = layout.load %vd, @vdev::@resets : !llvm.ptr -> i64
      %dt2 = arith.subi %t3, %t2 : i64
      %quick2 = arith.cmpi slt, %dt2, %ms100 : i64
      %k9 = arith.constant 9 : i64
      %s9 = func.call @t_expect(%s8, %quick2, %k9) : (i64, i1, i64) -> i64
      %k10 = arith.constant 10 : i64
      %s10 = func.call @t_expect_eq(%s9, %n2, %n0, %k10) : (i64, i64, i64, i64) -> i64
      scf.yield %s10 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
}
