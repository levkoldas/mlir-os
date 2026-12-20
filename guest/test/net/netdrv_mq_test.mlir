// Multi-queue virtio-net against tools/vhost/net_backend.py (verify cases
// net-mq: QEMU's virtio-net on a vhost-user back-end with 4 queue pairs and
// automatic flow steering; net-rss: the back-end as the whole device with
// RSS and hash reports).  Both tests only run with more than one active
// queue pair (every other case skips them).
//
// test_netdrv_mq_steering: 2 tasks per CPU (at most 16) each send 16 IP
// protocol 253 packets (RFC 3692), packet n to its own destination
// 198.18.0.n (RFC 2544 benchmarking range, routed through the gateway), so
// every packet is its own flow, spinning 1 ms between sends so idle CPUs
// steal them.  The driver transmits each flow on its owner pair
// (net/netdrv.mlir tx_owner), whatever CPU sends it; with RSS the send
// records the owner, the accepted table's entry for the Toeplitz hash of
// the reversed flow (198.18.0.n, 10.0.2.15).  The back-end writes the
// transmit queue it saw into the payload and reflects the packet; with
// RSS it uses the source address the payload asks for (10.0.2.100 + n mod
// 100).  A protocol 253 handler records the receive pair and the reported
// hash.  Checked: every reflection arrived; with RSS the device saw each
// packet on its owner pair; every pair transmitted and received and every
// CPU sent; with RSS the receive pair is the accepted indirection table's
// entry for the Toeplitz hash of (source, 10.0.2.15) and, with
// HASH_REPORT, the reported hash equals it with report type IPv4 (1);
// without RSS the reflection came back on the pair it was sent on
// (automatic steering, virtio 1.2 §5.1.6.5.5).
//
// test_netdrv_offload_tcp: a TCP connection to the back-end's endpoint at
// the gateway, port 20300, sends 8 MiB of (i * 7 + (i >> 11)) & 255, shuts down its
// sending side and reads 8 MiB of (i * 13 + (i >> 11)) & 255 to end of
// stream, verifying every byte; the driver's counters must show transmit
// checksum offload, TSO bursts (HOST_TSO4, net/tcp_out.mlir),
// device-checksummed receive frames (GUEST_CSUM) and GSO receive frames
// (GUEST_TSO4), merged from several buffers when MRG_RXBUF was
// negotiated.  The back-end checks the other direction.
module {
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @t_gateway4() -> i64
  llvm.func @net_pairs() -> i64
  llvm.func @net_features() -> i64
  llvm.func @net_stat(i64) -> i64
  llvm.func @net_pair_stat(i64, i64) -> i64
  llvm.func @net_rss_entries() -> i64
  llvm.func @net_rss_entry(i64) -> i64
  func.func private @t_toeplitz_v4(!llvm.ptr, i64, i64, i64, i64, i64, i1) -> i64
  llvm.mlir.global external constant @net_rss_default_key() : !llvm.array<40 x i8>
  llvm.func @pkt_alloc() -> !llvm.ptr
  llvm.func @pkt_free(!llvm.ptr)
  llvm.func @pkt_frame(!llvm.ptr) -> !llvm.ptr
  llvm.func @pkt_len(!llvm.ptr) -> i64
  llvm.func @pkt_put(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @ip_register_proto(i64, !llvm.ptr) -> i64
  llvm.func @ip_output(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @dhcp_wait(i64) -> i64
  llvm.func @be16_ld(!llvm.ptr) -> i64
  llvm.func @be32_ld(!llvm.ptr) -> i64
  llvm.func @be16_st(!llvm.ptr, i64)
  llvm.func @be32_st(!llvm.ptr, i64)
  llvm.func @tcp_connect(!llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_send(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_recv(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_shutdown(!llvm.ptr, i64) -> i64
  llvm.func @tcp_close(!llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.func @cpu_id() -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.mlir.global external @cpu_count() : i64

  llvm.mlir.global internal constant @m_single("netdrv: single queue pair\0A\00")
  llvm.mlir.global internal constant @m_mq("netdrv: mq ok pairs \00")
  llvm.mlir.global internal constant @m_cpus(" cpus \00")
  llvm.mlir.global internal constant @m_rss(" rss \00")
  llvm.mlir.global internal constant @m_hash(" hash reports \00")
  llvm.mlir.global internal constant @m_tcp("netdrv: tcp offload ok bytes \00")
  llvm.mlir.global internal constant @m_csum(" tx csum \00")
  llvm.mlir.global internal constant @m_gsotx(" tx gso \00")
  llvm.mlir.global internal constant @m_rxcs(" rx csum \00")
  llvm.mlir.global internal constant @m_gsorx(" rx gso \00")
  llvm.mlir.global internal constant @m_merged(" merged \00")

  // Records of the steering test: 256 x {rx pair, tx queue seen + 1 (0 =
  // not received), hash word, source address}; the sending pair of each
  // packet; the CPUs that sent (bit mask); reflections received.
  llvm.mlir.global internal @mq_recs(dense<0> : tensor<1024xi64>) {alignment = 8 : i64} : !llvm.array<1024 x i64>
  llvm.mlir.global internal @mq_pair(dense<0> : tensor<256xi64>) {alignment = 8 : i64} : !llvm.array<256 x i64>
  llvm.mlir.global internal @mq_cpus(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @mq_got(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @mq_rss(0 : i64) {alignment = 8 : i64} : i64

  func.func private @print(%m: !llvm.ptr, %v: i64) {
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%v) : (i64) -> ()
    return
  }

  // 1 with several active pairs and a DHCP lease, 0 with at most one pair
  // (the callers skip), -1 when DHCP failed.
  func.func private @multi() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %np = llvm.call @net_pairs() : () -> i64
    %one = arith.cmpi ule, %np, %c1 : i64
    %r = scf.if %one -> (i64) {
      scf.yield %c0 : i64
    } else {
      %t = arith.constant 20000000000 : i64
      %w = llvm.call @dhcp_wait(%t) : (i64) -> i64
      %ok = arith.cmpi eq, %w, %c0 : i64
      %v = arith.select %ok, %c1, %m1 : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  //===-- steering --------------------------------------------------------===//

  // IP protocol 253 handler (receive task): records the reflection.
  func.func private @mq_input(%pkt: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c256 = arith.constant 256 : i64
    %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
    %len = llvm.call @pkt_len(%pkt) : (!llvm.ptr) -> i64
    %l3 = layout.load %pkt, @pkt::@l3_off : !llvm.ptr -> i64
    %l4 = layout.load %pkt, @pkt::@l4_off : !llvm.ptr -> i64
    %end = arith.addi %l4, %c20 : i64
    %long = arith.cmpi ule, %end, %len : i64
    scf.if %long {
      %pl = llvm.getelementptr %f[%l4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %magic = func.call @be32_at(%pl, %c0) : (!llvm.ptr, i64) -> i64
      %want = arith.constant 1378897233 : i64
      %task = func.call @be32_at(%pl, %c4) : (!llvm.ptr, i64) -> i64
      %seq = func.call @be32_at(%pl, %c8) : (!llvm.ptr, i64) -> i64
      %idx0 = arith.muli %task, %c16 : i64
      %idx = arith.addi %idx0, %seq : i64
      %ism = arith.cmpi eq, %magic, %want : i64
      %inr = arith.cmpi ult, %idx, %c256 : i64
      %ok = arith.andi %ism, %inr : i1
      scf.if %ok {
        %tp = llvm.getelementptr %pl[%c14] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %txq = llvm.call @be16_ld(%tp) : (!llvm.ptr) -> i64
        // @pkt::@rx_hash: receive pair << 48 | hash_report << 32 | hash.
        %hw48 = layout.load %pkt, @pkt::@rx_hash : !llvm.ptr -> i64
        %c48 = arith.constant 48 : i64
        %rx0 = arith.shrui %hw48, %c48 : i64
        %m255 = arith.constant 255 : i64
        %rx = arith.andi %rx0, %m255 : i64
        %low48 = arith.constant 281474976710655 : i64
        %hash = arith.andi %hw48, %low48 : i64
        %sa = arith.addi %l3, %c12 : i64
        %src = func.call @be32_at(%f, %sa) : (!llvm.ptr, i64) -> i64
        %g = llvm.mlir.addressof @mq_recs : !llvm.ptr
        %base = arith.muli %idx, %c4 : i64
        %r0 = llvm.getelementptr %g[0, %base] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<1024 x i64>
        llvm.store %rx, %r0 : i64, !llvm.ptr
        %r2 = llvm.getelementptr %r0[2] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %hash, %r2 : i64, !llvm.ptr
        %r3 = llvm.getelementptr %r0[3] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %src, %r3 : i64, !llvm.ptr
        %r1 = llvm.getelementptr %r0[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %seen = arith.addi %txq, %c1 : i64
        llvm.store %seen, %r1 atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %gg = llvm.mlir.addressof @mq_got : !llvm.ptr
        %o = llvm.atomicrmw add %gg, %c1 acq_rel : !llvm.ptr, i64
      }
    }
    llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
    return
  }

  func.func private @be32_at(%p: !llvm.ptr, %off: i64) -> i64 {
    %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.call @be32_ld(%q) : (!llvm.ptr) -> i64
    return %v : i64
  }

  // Sends packet `seq` of task `task` to 198.18.0.idx, recording its owner
  // pair under RSS (-1 otherwise) and the sending CPU.
  func.func private @mq_send(%task: i64, %seq: i64, %dst: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c100 = arith.constant 100 : i64
    %m1 = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %idx0 = arith.muli %task, %c16 : i64
    %idx = arith.addi %idx0, %seq : i64
    %grss = llvm.mlir.addressof @mq_rss : !llvm.ptr
    %rss = llvm.load %grss : !llvm.ptr -> i64
    %userss = arith.cmpi ne, %rss, %c0 : i64
    // 10.0.2.100 + idx mod 100 (0x0A000264 = 167772772).
    %m = arith.remui %idx, %c100 : i64
    %b = arith.constant 167772772 : i64
    %a = arith.addi %b, %m : i64
    %src = arith.select %userss, %a, %c0 : i64
    %p = llvm.call @pkt_alloc() : () -> !llvm.ptr
    %got = llvm.icmp "ne" %p, %null : !llvm.ptr
    %r = scf.if %got -> (i64) {
      %d = llvm.call @pkt_put(%p, %c20) : (!llvm.ptr, i64) -> !llvm.ptr
      %magic = arith.constant 1378897233 : i64
      llvm.call @be32_st(%d, %magic) : (!llvm.ptr, i64) -> ()
      %d4 = llvm.getelementptr %d[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be32_st(%d4, %task) : (!llvm.ptr, i64) -> ()
      %d8 = llvm.getelementptr %d[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be32_st(%d8, %seq) : (!llvm.ptr, i64) -> ()
      %d14 = llvm.getelementptr %d[%c14] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be16_st(%d14, %c0) : (!llvm.ptr, i64) -> ()
      %d16 = llvm.getelementptr %d[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be32_st(%d16, %src) : (!llvm.ptr, i64) -> ()
      %fl = native.irq_save
      %cpu = llvm.call @cpu_id() : () -> i64
      // 198.18.0.0 + idx (0xC6120000).
      %net = arith.constant 3323068416 : i64
      %dv = arith.addi %net, %idx : i64
      llvm.call @ipa_set4(%dst, %dv) : (!llvm.ptr, i64) -> ()
      %pair = scf.if %userss -> (i64) {
        %key = llvm.mlir.addressof @net_rss_default_key : !llvm.ptr
        %c40 = arith.constant 40 : i64
        %me = arith.constant 167772687 : i64
        %false = arith.constant false
        %h = func.call @t_toeplitz_v4(%key, %c40, %dv, %me, %c0, %c0, %false) : (!llvm.ptr, i64, i64, i64, i64, i64, i1) -> i64
        %ne = llvm.call @net_rss_entries() : () -> i64
        %nm = arith.subi %ne, %c1 : i64
        %e = arith.andi %h, %nm : i64
        %q = llvm.call @net_rss_entry(%e) : (i64) -> i64
        scf.yield %q : i64
      } else {
        scf.yield %m1 : i64
      }
      %d12 = llvm.getelementptr %d[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be16_st(%d12, %pair) : (!llvm.ptr, i64) -> ()
      %gp = llvm.mlir.addressof @mq_pair : !llvm.ptr
      %pp = llvm.getelementptr %gp[0, %idx] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<256 x i64>
      llvm.store %pair, %pp : i64, !llvm.ptr
      %bit = arith.shli %c1, %cpu : i64
      %gc = llvm.mlir.addressof @mq_cpus : !llvm.ptr
      %o = llvm.atomicrmw _or %gc, %bit acq_rel : !llvm.ptr, i64
      %proto = arith.constant 253 : i64
      %x = llvm.call @ip_output(%p, %null, %dst, %proto, %m1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      native.irq_restore %fl
      scf.yield %x : i64
    } else {
      scf.yield %enomem : i64
    }
    return %r : i64
  }

  func.func private @mq_task(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c16b = arith.constant 16 : i64
    %spin = arith.constant 1000000 : i64
    %task = llvm.ptrtoint %arg : !llvm.ptr to i64
    %dst = llvm.alloca %c16b x i8 : (i64) -> !llvm.ptr
    %err = scf.for %s = %c0 to %c16 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %x = func.call @mq_send(%task, %s, %dst) : (i64, i64, !llvm.ptr) -> i64
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %until = arith.addi %t0, %spin : i64
      scf.while : () -> () {
        %now = llvm.call @monotonic_ns() : () -> i64
        %more = arith.cmpi slt, %now, %until : i64
        scf.condition(%more)
      } do {
        scf.yield
      }
      %bad = arith.cmpi ne, %x, %c0 : i64
      %e1 = arith.select %bad, %x, %e : i64
      scf.yield %e1 : i64
    }
    return %err : i64
  }

  func.func @test_netdrv_mq_steering() -> i64 attributes {test.cases = "net-mq,net-rss,net-rss10"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %mask32 = arith.constant 4294967295 : i64
    %st = func.call @multi() : () -> i64
    %go = arith.cmpi eq, %st, %c1 : i64
    %r = scf.if %go -> (i64) {
      %np = llvm.call @net_pairs() : () -> i64
      %gcc = llvm.mlir.addressof @cpu_count : !llvm.ptr
      %ncpu = llvm.load %gcc : !llvm.ptr -> i64
      %rssn = llvm.call @net_rss_entries() : () -> i64
      %rss = arith.cmpi sgt, %rssn, %c0 : i64
      %rssi = arith.extui %rss : i1 to i64
      %grss = llvm.mlir.addressof @mq_rss : !llvm.ptr
      llvm.store %rssi, %grss : i64, !llvm.ptr
      %fp = work.fn_addr @mq_input
      %proto = arith.constant 253 : i64
      %reg = llvm.call @ip_register_proto(%proto, %fp) : (i64, !llvm.ptr) -> i64
      %a0 = func.call @t_expect_eq(%c0, %reg, %c0, %c1) : (i64, i64, i64, i64) -> i64
      // Two tasks per CPU, at most 16.
      %t2 = arith.muli %ncpu, %c2 : i64
      %ntask = arith.minui %t2, %c16 : i64
      %tasksz = arith.constant 128 : i64
      %tv = llvm.call @alloc_zeroed(%tasksz) : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %ntask step %c1 : i64 {
        %arg = llvm.inttoptr %i : i64 to !llvm.ptr
        %t = work.spawn @mq_task(%arg) batch
        %slot = llvm.getelementptr %tv[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %t, %slot : !llvm.ptr, !llvm.ptr
      }
      %a1 = scf.for %i = %c0 to %ntask step %c1 iter_args(%acc = %a0) -> (i64) : i64 {
        %slot = llvm.getelementptr %tv[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %t = llvm.load %slot : !llvm.ptr -> !llvm.ptr
        %e = work.join %t
        %x = func.call @t_expect_eq(%acc, %e, %c0, %c2) : (i64, i64, i64, i64) -> i64
        scf.yield %x : i64
      }
      llvm.call @free(%tv) : (!llvm.ptr) -> ()
      // Wait up to 5 s for every reflection.
      %total = arith.muli %ntask, %c16 : i64
      %gg = llvm.mlir.addressof @mq_got : !llvm.ptr
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %limit = arith.constant 5000000000 : i64
      %ms = arith.constant 1000000 : i64
      scf.while : () -> () {
        %got = llvm.load %gg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %now = llvm.call @monotonic_ns() : () -> i64
        %el = arith.subi %now, %t0 : i64
        %short = arith.cmpi ult, %got, %total : i64
        %time = arith.cmpi slt, %el, %limit : i64
        %more = arith.andi %short, %time : i1
        scf.condition(%more)
      } do {
        %s = llvm.call @sleep_ns(%ms) : (i64) -> i1
        scf.yield
      }
      %got = llvm.load %gg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %a2 = func.call @t_expect_eq(%a1, %got, %total, %c3) : (i64, i64, i64, i64) -> i64
      %feat = llvm.call @net_features() : () -> i64
      %fhash = arith.constant 144115188075855872 : i64
      %hb = arith.andi %feat, %fhash : i64
      %hashrep = arith.cmpi ne, %hb, %c0 : i64
      %key = llvm.mlir.addressof @net_rss_default_key : !llvm.ptr
      %me = arith.constant 167772687 : i64
      %grec = llvm.mlir.addressof @mq_recs : !llvm.ptr
      %gp = llvm.mlir.addressof @mq_pair : !llvm.ptr
      %false = arith.constant false
      // Per record: 10 seen, 11 transmit queue, 12 receive pair, 13 hash,
      // 14 report type; bits of the pairs that sent.
      %res:2 = scf.for %i = %c0 to %total step %c1 iter_args(%acc = %a2, %txmask = %c0) -> (i64, i64) : i64 {
        %base = arith.muli %i, %c4 : i64
        %r0 = llvm.getelementptr %grec[0, %base] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<1024 x i64>
        %rx = llvm.load %r0 : !llvm.ptr -> i64
        %r1 = llvm.getelementptr %r0[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %seen = llvm.load %r1 atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %r2 = llvm.getelementptr %r0[2] : (!llvm.ptr) -> !llvm.ptr, i64
        %hw = llvm.load %r2 : !llvm.ptr -> i64
        %r3 = llvm.getelementptr %r0[3] : (!llvm.ptr) -> !llvm.ptr, i64
        %src = llvm.load %r3 : !llvm.ptr -> i64
        %pp = llvm.getelementptr %gp[0, %i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<256 x i64>
        %pair = llvm.load %pp : !llvm.ptr -> i64
        %have = arith.cmpi ne, %seen, %c0 : i64
        %hv = arith.extui %have : i1 to i64
        %c10 = arith.constant 10 : i64
        %x0 = func.call @t_expect_eq(%acc, %hv, %c1, %c10) : (i64, i64, i64, i64) -> i64
        %txq = arith.subi %seen, %c1 : i64
        %c11 = arith.constant 11 : i64
        // With RSS the owner pair is known; without it each flow's pair is
        // the driver's Maglev choice, checked through the reflection below.
        %wantq = arith.select %rss, %pair, %txq : i64
        %txqv = arith.select %have, %txq, %wantq : i64
        %x1 = func.call @t_expect_eq(%x0, %txqv, %wantq, %c11) : (i64, i64, i64, i64) -> i64
        %h = func.call @t_toeplitz_v4(%key, %c40, %src, %me, %c0, %c0, %false) : (!llvm.ptr, i64, i64, i64, i64, i64, i1) -> i64
        %wantrx = scf.if %rss -> (i64) {
          // The accepted indirection table.
          %ne = llvm.call @net_rss_entries() : () -> i64
          %nm = arith.subi %ne, %c1 : i64
          %e = arith.andi %h, %nm : i64
          %q = llvm.call @net_rss_entry(%e) : (i64) -> i64
          scf.yield %q : i64
        } else {
          scf.yield %txq : i64
        }
        %c12 = arith.constant 12 : i64
        %rxv = arith.select %have, %rx, %wantrx : i64
        %x2 = func.call @t_expect_eq(%x1, %rxv, %wantrx, %c12) : (i64, i64, i64, i64) -> i64
        %checkh = arith.andi %rss, %hashrep : i1
        %checkh2 = arith.andi %checkh, %have : i1
        %x4 = scf.if %checkh2 -> (i64) {
          %hv32 = arith.andi %hw, %mask32 : i64
          %c13 = arith.constant 13 : i64
          %y = func.call @t_expect_eq(%x2, %hv32, %h, %c13) : (i64, i64, i64, i64) -> i64
          %rep = arith.shrui %hw, %c32 : i64
          %c14 = arith.constant 14 : i64
          %y2 = func.call @t_expect_eq(%y, %rep, %c1, %c14) : (i64, i64, i64, i64) -> i64
          scf.yield %y2 : i64
        } else {
          scf.yield %x2 : i64
        }
        %sq = arith.select %have, %txq, %c0 : i64
        %bit = arith.shli %c1, %sq : i64
        %tm = arith.ori %txmask, %bit : i64
        scf.yield %x4, %tm : i64, i64
      }
      %allp0 = arith.shli %c1, %np : i64
      %allp = arith.subi %allp0, %c1 : i64
      %c20 = arith.constant 20 : i64
      %a3 = func.call @t_expect_eq(%res#0, %res#1, %allp, %c20) : (i64, i64, i64, i64) -> i64
      %gc = llvm.mlir.addressof @mq_cpus : !llvm.ptr
      %cpus = llvm.load %gc atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %allc0 = arith.shli %c1, %ncpu : i64
      %allc = arith.subi %allc0, %c1 : i64
      %c21 = arith.constant 21 : i64
      %a4 = func.call @t_expect_eq(%a3, %cpus, %allc, %c21) : (i64, i64, i64, i64) -> i64
      // Every pair received and transmitted frames.
      %a5 = scf.for %k = %c0 to %np step %c1 iter_args(%acc = %a4) -> (i64) : i64 {
        %rxn = llvm.call @net_pair_stat(%k, %c0) : (i64, i64) -> i64
        %txn = llvm.call @net_pair_stat(%k, %c1) : (i64, i64) -> i64
        %rz = arith.cmpi sgt, %rxn, %c0 : i64
        %tz = arith.cmpi sgt, %txn, %c0 : i64
        %both = arith.andi %rz, %tz : i1
        %bv = arith.extui %both : i1 to i64
        %c22 = arith.constant 22 : i64
        %y = func.call @t_expect_eq(%acc, %bv, %c1, %c22) : (i64, i64, i64, i64) -> i64
        scf.yield %y : i64
      }
      %ok = arith.cmpi eq, %a5, %c0 : i64
      scf.if %ok {
        %m = llvm.mlir.addressof @m_mq : !llvm.ptr
        func.call @print(%m, %np) : (!llvm.ptr, i64) -> ()
        %mc = llvm.mlir.addressof @m_cpus : !llvm.ptr
        func.call @print(%mc, %ncpu) : (!llvm.ptr, i64) -> ()
        %mr = llvm.mlir.addressof @m_rss : !llvm.ptr
        func.call @print(%mr, %rssi) : (!llvm.ptr, i64) -> ()
        %hri = arith.extui %hashrep : i1 to i64
        %mh = llvm.mlir.addressof @m_hash : !llvm.ptr
        func.call @print(%mh, %hri) : (!llvm.ptr, i64) -> ()
        %nl = arith.constant 10 : i8
        llvm.call @putc(%nl) : (i8) -> ()
      }
      scf.yield %a5 : i64
    } else {
      %bad = arith.cmpi slt, %st, %c0 : i64
      %v = scf.if %bad -> (i64) {
        scf.yield %c1 : i64
      } else {
        %why = llvm.mlir.addressof @m_single : !llvm.ptr
        %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
        scf.yield %skipped : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }

  //===-- TCP through the offloads ----------------------------------------===//

  // buf[j] = ((off + j) * mul + ((off + j) >> 11)) & 255 for j < n.
  func.func private @fill(%buf: !llvm.ptr, %off: i64, %n: i64, %mul: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    scf.for %j = %c0 to %n step %c1 : i64 {
      %i = arith.addi %off, %j : i64
      %a = arith.muli %i, %mul : i64
      %b = arith.shrui %i, %c11 : i64
      %v = arith.addi %a, %b : i64
      %v8 = arith.trunci %v : i64 to i8
      %p = llvm.getelementptr %buf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %v8, %p : i8, !llvm.ptr
    }
    return
  }

  // Number of bytes in buf[0, n) that differ from the pattern.
  func.func private @mismatches(%buf: !llvm.ptr, %off: i64, %n: i64, %mul: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %bad = scf.for %j = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %i = arith.addi %off, %j : i64
      %a = arith.muli %i, %mul : i64
      %b = arith.shrui %i, %c11 : i64
      %v = arith.addi %a, %b : i64
      %v8 = arith.trunci %v : i64 to i8
      %p = llvm.getelementptr %buf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %g = llvm.load %p : !llvm.ptr -> i8
      %ne = arith.cmpi ne, %g, %v8 : i8
      %x = arith.extui %ne : i1 to i64
      %s = arith.addi %acc, %x : i64
      scf.yield %s : i64
    }
    return %bad : i64
  }

  func.func @test_netdrv_offload_tcp() -> i64 attributes {test.cases = "net-mq,net-rss,net-rss10"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c13 = arith.constant 13 : i64
    %c16 = arith.constant 16 : i64
    %chunk = arith.constant 65536 : i64
    %bulk = arith.constant 8388608 : i64
    %port = arith.constant 20300 : i64
    %st = func.call @multi() : () -> i64
    %go = arith.cmpi eq, %st, %c1 : i64
    %r = scf.if %go -> (i64) {
      %dst = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
      %gw = llvm.call @t_gateway4() : () -> i64
      llvm.call @ipa_set4(%dst, %gw) : (!llvm.ptr, i64) -> ()
      %ct = arith.constant 5000000000 : i64
      %s = llvm.call @tcp_connect(%dst, %port, %ct) : (!llvm.ptr, i64, i64) -> i64
      %conn = arith.cmpi sge, %s, %c0 : i64
      %shown = arith.select %conn, %c0, %s : i64
      %a0 = func.call @t_expect_eq(%c0, %shown, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %rr = scf.if %conn -> (i64) {
        %sock = llvm.inttoptr %s : i64 to !llvm.ptr
        %buf = llvm.call @alloc(%chunk) : (i64) -> !llvm.ptr
        %to = arith.constant 30000000000 : i64
        %sent = scf.while (%off = %c0) : (i64) -> i64 {
          %more = arith.cmpi ult, %off, %bulk : i64
          %ok = scf.if %more -> (i1) {
            func.call @fill(%buf, %off, %chunk, %c7) : (!llvm.ptr, i64, i64, i64) -> ()
            %n = llvm.call @tcp_send(%sock, %buf, %chunk, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
            %full = arith.cmpi eq, %n, %chunk : i64
            scf.yield %full : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          %o1 = arith.addi %off, %chunk : i64
          %on = arith.select %ok, %o1, %off : i64
          scf.condition(%ok) %on : i64
        } do {
        ^bb0(%off: i64):
          scf.yield %off : i64
        }
        %a1 = func.call @t_expect_eq(%c0, %sent, %bulk, %c2) : (i64, i64, i64, i64) -> i64
        %sh = llvm.call @tcp_shutdown(%sock, %c1) : (!llvm.ptr, i64) -> i64
        %a2 = func.call @t_expect_eq(%a1, %sh, %c0, %c3) : (i64, i64, i64, i64) -> i64
        // Receive to end of stream: (bytes, mismatching bytes, last result).
        %rcv:3 = scf.while (%got = %c0, %bad = %c0, %last = %c1) : (i64, i64, i64) -> (i64, i64, i64) {
          %pos = arith.cmpi sgt, %last, %c0 : i64
          scf.condition(%pos) %got, %bad, %last : i64, i64, i64
        } do {
        ^bb0(%got: i64, %bad: i64, %last: i64):
          %n = llvm.call @tcp_recv(%sock, %buf, %chunk, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
          %pos = arith.cmpi sgt, %n, %c0 : i64
          %res:2 = scf.if %pos -> (i64, i64) {
            %m = func.call @mismatches(%buf, %got, %n, %c13) : (!llvm.ptr, i64, i64, i64) -> i64
            %g1 = arith.addi %got, %n : i64
            %b1 = arith.addi %bad, %m : i64
            scf.yield %g1, %b1 : i64, i64
          } else {
            scf.yield %got, %bad : i64, i64
          }
          scf.yield %res#0, %res#1, %n : i64, i64, i64
        }
        %a3 = func.call @t_expect_eq(%a2, %rcv#2, %c0, %c4) : (i64, i64, i64, i64) -> i64
        %a4 = func.call @t_expect_eq(%a3, %rcv#0, %bulk, %c5) : (i64, i64, i64, i64) -> i64
        %c6 = arith.constant 6 : i64
        %a5 = func.call @t_expect_eq(%a4, %rcv#1, %c0, %c6) : (i64, i64, i64, i64) -> i64
        llvm.call @tcp_close(%sock) : (!llvm.ptr) -> ()
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        scf.yield %a5 : i64
      } else {
        scf.yield %a0 : i64
      }
      // Offload counters (net_stat 5-9) against the negotiated features.
      %feat = llvm.call @net_features() : () -> i64
      %csumtx = llvm.call @net_stat(%c5) : (i64) -> i64
      %c6s = arith.constant 6 : i64
      %gsotx6 = llvm.call @net_stat(%c6s) : (i64) -> i64
      %rxcs = llvm.call @net_stat(%c7) : (i64) -> i64
      %gsorx = llvm.call @net_stat(%c8) : (i64) -> i64
      %merged = llvm.call @net_stat(%c9) : (i64) -> i64
      %fcsum = arith.andi %feat, %c1 : i64
      %fgcsum = arith.andi %feat, %c2 : i64
      %fgtso4 = arith.constant 128 : i64
      %fmrg = arith.constant 32768 : i64
      %gt = arith.andi %feat, %fgtso4 : i64
      %mg = arith.andi %feat, %fmrg : i64
      %hcs = arith.cmpi ne, %fcsum, %c0 : i64
      %hgcs = arith.cmpi ne, %fgcsum, %c0 : i64
      %hgt = arith.cmpi ne, %gt, %c0 : i64
      %hmg = arith.cmpi ne, %mg, %c0 : i64
      %h1 = arith.andi %hgt, %hmg : i1
      %e1 = arith.cmpi sgt, %csumtx, %c0 : i64
      %e2 = arith.cmpi sgt, %rxcs, %c0 : i64
      %e3 = arith.cmpi sgt, %gsorx, %c0 : i64
      %e4 = arith.cmpi sgt, %merged, %c0 : i64
      %ok1 = arith.cmpi eq, %e1, %hcs : i1
      %ok2 = arith.cmpi eq, %e2, %hgcs : i1
      %ok3 = arith.cmpi eq, %e3, %hgt : i1
      %ok4 = arith.cmpi eq, %e4, %h1 : i1
      %o1 = arith.extui %ok1 : i1 to i64
      %o2 = arith.extui %ok2 : i1 to i64
      %o3 = arith.extui %ok3 : i1 to i64
      %o4 = arith.extui %ok4 : i1 to i64
      %c30 = arith.constant 30 : i64
      %c31 = arith.constant 31 : i64
      %c32 = arith.constant 32 : i64
      %c33 = arith.constant 33 : i64
      %b1 = func.call @t_expect_eq(%rr, %o1, %c1, %c30) : (i64, i64, i64, i64) -> i64
      %b2 = func.call @t_expect_eq(%b1, %o2, %c1, %c31) : (i64, i64, i64, i64) -> i64
      %b3 = func.call @t_expect_eq(%b2, %o3, %c1, %c32) : (i64, i64, i64, i64) -> i64
      %b4a = func.call @t_expect_eq(%b3, %o4, %c1, %c33) : (i64, i64, i64, i64) -> i64
      // HOST_TSO4: TCP sent GSO bursts.
      %ftso4 = arith.constant 2048 : i64
      %ht4 = arith.andi %feat, %ftso4 : i64
      %hht4 = arith.cmpi ne, %ht4, %c0 : i64
      %e5 = arith.cmpi sgt, %gsotx6, %c0 : i64
      %ok5 = arith.cmpi eq, %e5, %hht4 : i1
      %o5 = arith.extui %ok5 : i1 to i64
      %c34 = arith.constant 34 : i64
      %b4 = func.call @t_expect_eq(%b4a, %o5, %c1, %c34) : (i64, i64, i64, i64) -> i64
      %good = arith.cmpi eq, %b4, %c0 : i64
      scf.if %good {
        %m = llvm.mlir.addressof @m_tcp : !llvm.ptr
        func.call @print(%m, %bulk) : (!llvm.ptr, i64) -> ()
        %m1 = llvm.mlir.addressof @m_csum : !llvm.ptr
        func.call @print(%m1, %csumtx) : (!llvm.ptr, i64) -> ()
        %m2 = llvm.mlir.addressof @m_gsotx : !llvm.ptr
        func.call @print(%m2, %gsotx6) : (!llvm.ptr, i64) -> ()
        %m3 = llvm.mlir.addressof @m_rxcs : !llvm.ptr
        func.call @print(%m3, %rxcs) : (!llvm.ptr, i64) -> ()
        %m4 = llvm.mlir.addressof @m_gsorx : !llvm.ptr
        func.call @print(%m4, %gsorx) : (!llvm.ptr, i64) -> ()
        %m5 = llvm.mlir.addressof @m_merged : !llvm.ptr
        func.call @print(%m5, %merged) : (!llvm.ptr, i64) -> ()
        %nl = arith.constant 10 : i8
        llvm.call @putc(%nl) : (i8) -> ()
      }
      scf.yield %b4 : i64
    } else {
      %bad = arith.cmpi slt, %st, %c0 : i64
      %v = scf.if %bad -> (i64) {
        scf.yield %c1 : i64
      } else {
        %why = llvm.mlir.addressof @m_single : !llvm.ptr
        %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
        scf.yield %skipped : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }
}
