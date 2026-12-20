// Network stack core (spec §10.1-§10.4): receive tasks, Ethernet demux,
// the IP protocol registry, checksums and address helpers.
//
// Attaching a NIC.  net_init sets up the stack once (routes, ARP, the
// protocols, IPv6, the DHCP and SNTP clients) whether or not a NIC is
// bound, then attaches the bound one.  Every later probe of a virtio-net
// device (hot-plug, io/pciehp.mlir) attaches it from net_probe
// (net/netdrv.mlir) and its removal detaches it (net_remove).  Attaching
// sets the link MTU from the device, configures receive steering for its
// pairs (steer_init, net/steer.mlir), spawns the receive tasks of pairs
// that have none yet (one per pair index for good: the driver keeps pair
// k's queue objects and wait object across devices, so a task outlives a
// removal, sleeps while no device is bound and serves pair k of the next
// device), tells DHCP and IPv6 the link is up (dhcp_link, ip6_link:
// both start over, DHCP from INIT with the new MAC, IPv6 from its
// link-local address, whose DAD joins its solicited-node group again) and
// has every joined multicast group reported on it (mc_link_up,
// net/igmp.mlir: IGMPv3 / MLDv2 unsolicited reports).  Detaching tells
// DHCP and IPv6 the link is down (they remove what they learned on it:
// addresses, routes, servers; static configuration stays) and empties the
// ARP cache (arp_flush).  A spinlock serialises net_init's attach with a hot-plug
// probe; probes and removals of the single NIC are serialised by their
// callers.  O(pairs) per attach plus the steering set-up.
//
// Receive path.  One I/O-class task per virtio-net queue pair, the task
// of pair k preferring CPU k mod cpu_count (work.spawn near,
// sched_spawn_near: soft affinity, spec 5.4), so the pairs' receive work
// spreads over the CPUs, every wake-up brings a task back to its CPU, and
// an idle CPU may run it while its own CPU is busy.  The task re-arms the
// pair's wait object, takes up to 64 frames with net_rx_poll
// (net/netdrv.mlir), passes each to steer_rx (processed here, or handed
// to the receive task owning its flow group), processes its own handoff
// ring (steer_run), finishes flow-group moves away from its queue (reap,
// poll, steer_drain_done) and blocks on the wait object when nothing
// arrived (the queue's interrupt and handoffs signal it).
// net_input parses the Ethernet header once into the pkt's parsed view
// (l2_off 0, l3_off 14, ethertype, L2 broadcast/multicast flags), drops
// frames for other unicast MACs and 802.1Q-tagged frames (no VLANs are
// configured), and passes ARP to arp_input, IPv4 to ip4_input and IPv6 to
// ip6_input.  The IP layers validate their header, reassemble, fill
// l4_off / proto / l4_len / nh_off (offset of the Next Header / Protocol
// byte that named proto, kept at pkt +120 on receive) and call ip_deliver,
// which dispatches through the protocol registry: ICMP (1) for IPv4,
// ICMPv6 (58) for IPv6, UDP (17) and any protocol registered later (TCP
// registers 6).  An unregistered protocol answers ICMP protocol
// unreachable (RFC 792 type 3 code 2; RFC 4443 §3.4 parameter problem code
// 1) unless the destination was a broadcast/multicast address.
//
// Checksums (RFC 1071): inet_csum_add_at sums native little-endian 32-bit
// words into a 64-bit accumulator (2^16 = 1 mod 0xFFFF, so a 32-bit word
// adds both halves; the loop is a zero-extending reduction the vectoriser
// widens), folds it to 16 bits and byte-swaps it once into network order
// (§2 (B) byte-order independence), or not for a piece at an odd offset;
// with inet_csum_add, segments other than the last must have even length.
// inet_csum_fold folds the carries and complements.  The pseudo header is
// RFC 768 / RFC 793 for IPv4 and RFC 8200 §8.1 for IPv6.  O(n).
//
// Addresses are 16-byte network-order buffers; IPv4 is IPv4-mapped
// (::ffff:a.b.c.d, RFC 4291 §2.5.5.2).
//
// API:
//   net_init() -> 0|err             system_start (after the APs are up):
//       protocol registration (TCP through tcp_init), IPv6
//       autoconfiguration, the DHCP client and periodic SNTP against the
//       configured or DHCP-provided NTP server (sntp_start), then the
//       attach of the bound NIC (none: 0, the stack waits for a hot-plug);
//       -ENOMEM when a receive task could not be spawned, else the first
//       DHCP / SNTP start error
//   net_attach() -> 0|-ENOMEM       net_probe: attach the NIC just bound
//       (before net_init: nothing, net_init attaches it); -ENOMEM when a
//       receive task could not be spawned (the stack stays detached)
//   net_detach()                    net_remove: detach the NIC
//   net_input(pkt)                  consumes the packet
//   ip_register_proto(proto, fn) -> 0|-EBUSY|-EINVAL   fn(pkt) consumes;
//       fn gets a linear pkt (a fragment chain is pulled up first)
//   ip_register_proto_sg(proto, fn) -> the same for a scatter/gather
//       handler, which reads a received fragment chain in place (TCP)
//   ip_deliver(pkt)                 IP layers -> registered handler
//   ip_output(pkt, src16|null, dst16, proto, csum_off) -> 0|err
//       frame starts at the L4 header; csum_off >= 0 fills that L4
//       checksum; consumes pkt
//   eth_output(pkt, dst_mac, ethertype) -> 0|err   consumes pkt
//   l4_csum_fill(pkt, src16, dst16, proto, csum_off, offload)
//       L4 checksum of the frame (which starts at the L4 header): in
//       software, or as a NEEDS_CSUM request when offload is true and
//       VIRTIO_NET_F_CSUM was negotiated
//   l4_csum_ok(pkt) -> i1           received L4 checksum (or CSUM_VALID)
//   inet_csum_add(sum, p, len) -> sum, inet_csum_fold(sum) -> checksum,
//   inet_csum_add_at(sum, p, len, odd) -> sum   the same for len bytes
//       that start at an odd (odd true) or even offset of the summed data
//   inet_pseudo_sum(src16, dst16, proto, len) -> sum
//   net_timed_wait(w, deadline_ns) -> i1   blocks on wait object w (re-armed
//       by the caller) until woken (true) or the deadline passed (false)
//   icmp_send_unreach(pkt, kind)    0 port, 1 protocol unreachable; pkt kept
//   icmp_quote_len(pkt, room) -> bytes of pkt from its IP header an ICMP
//       error quotes: min(room, the head buffer's bytes from l3_off)
//   ipa_set4(a, v4), ipa_get4(a) -> v4, ipa_is4(a) -> i1, ipa_eq(a, b) -> i1,
//   ipa_copy(dst, src), ipa_is_unspec(a) -> i1     (v4 in host order)
//   net_shutdown()                   before power-off: the HTTP/3 server
//       sends GOAWAY on its connections (h3_shutdown, RFC 9114 §5.2) and
//       every pooled HTTP/3 client connection closes with GOAWAY
//       (h3_pool_close_all); waits 100 ms for the server's frames
//   net_eth_stat(k): 0 frames in, 1 dropped (other MAC / VLAN / short /
//       unknown ethertype)
module {
  llvm.func @pkt_csum_add(i64, !llvm.ptr) -> i64
  llvm.func @h3_shutdown() -> i64
  llvm.func @h3_pool_close_all() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal @protos(dense<0> : tensor<256xi64>) {alignment = 8 : i64} : !llvm.array<256 x i64>
  // 1: the protocol's handler takes fragment chains (ip_register_proto_sg).
  llvm.mlir.global internal @protos_sg(dense<0> : tensor<256xi8>) {alignment = 8 : i64} : !llvm.array<256 x i8>
  // Per-CPU counter block (core/pcpuctr.mlir), created on first use.
  llvm.mlir.global internal @eth_stats() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  func.func private @pcpu_ctr_once(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @pcpu_ctr_add(!llvm.ptr, i64, i64)
  func.func private @pcpu_ctr_sum(!llvm.ptr, i64) -> i64
  func.func private @eth_stats_ctr() -> !llvm.ptr {
    %s = llvm.mlir.addressof @eth_stats : !llvm.ptr
    %n = arith.constant 2 : i64
    %c = func.call @pcpu_ctr_once(%s, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    return %c : !llvm.ptr
  }
  llvm.func @pkt_free(!llvm.ptr)
  llvm.func @pkt_frame(!llvm.ptr) -> !llvm.ptr
  llvm.func @pkt_len(!llvm.ptr) -> i64
  llvm.func @pkt_pullup(!llvm.ptr) -> !llvm.ptr
  llvm.func @pkt_linear_len(!llvm.ptr) -> i64
  llvm.func @pkt_push(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @net_xmit(!llvm.ptr) -> i64
  llvm.func @net_mac(!llvm.ptr)
  llvm.func @net_pairs() -> i64
  llvm.func @net_features() -> i64
  llvm.func @net_rx_poll(i64, !llvm.ptr, i64) -> i64
  llvm.func @net_rx_wait(i64) -> !llvm.ptr
  llvm.func @net_rx_reap(i64) -> i64
  llvm.func @steer_init(i64, i64) -> i64
  llvm.func @steer_rx(i64, !llvm.ptr)
  llvm.func @steer_run(i64) -> i64
  llvm.func @steer_draining(i64) -> i1
  llvm.func @steer_drain_done(i64)
  llvm.func @be16_ld(!llvm.ptr) -> i64
  llvm.func @be32_ld(!llvm.ptr) -> i64
  llvm.func @be16_st(!llvm.ptr, i64)
  llvm.func @be32_st(!llvm.ptr, i64)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @tcp_init()
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @arp_input(!llvm.ptr)
  llvm.func @ip4_input(!llvm.ptr)
  llvm.func @ip6_input(!llvm.ptr)
  llvm.func @ip4_output(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @ip6_output(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @icmp4_send_error(!llvm.ptr, i64, i64, i64)
  llvm.func @icmp6_send_error(!llvm.ptr, i64, i64, i64)
  llvm.func @icmp4_input(!llvm.ptr)
  llvm.func @icmp6_input(!llvm.ptr)
  llvm.func @udp_input(!llvm.ptr)
  llvm.func @route_init()
  llvm.func @ip_ident_init()
  llvm.func @ipfrag_init()
  llvm.func @arp_init()
  llvm.func @ip6_init()
  llvm.func @dhcp_start() -> i64
  llvm.func @dhcp_link(i64)
  llvm.func @ip6_link(i64)
  llvm.func @arp_flush()
  llvm.func @mc_link_up()
  llvm.func @sntp_start() -> i64
  llvm.func @net_dev_mtu() -> i64
  llvm.func @net_set_mtu(i64) -> i64
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  // Attach state under @stk_lock: net_init's set-up done, the bound NIC
  // attached, receive tasks spawned (for pairs 0 .. n-1).
  llvm.mlir.global internal @stk_lock(0 : i32) {alignment = 8 : i64} : i32
  llvm.mlir.global internal @stk_up(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @stk_on(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @rx_tasks(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @m_up("net: interface up\0A\00")
  llvm.mlir.global internal constant @m_down("net: interface down\0A\00")

  func.func private @eth_count(%k: i64) {
    %c1 = arith.constant 1 : i64
    %g = func.call @eth_stats_ctr() : () -> !llvm.ptr
    func.call @pcpu_ctr_add(%g, %k, %c1) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func @net_eth_stat(%k: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %kk = arith.minui %k, %c1 : i64
    %g = func.call @eth_stats_ctr() : () -> !llvm.ptr
    %v = func.call @pcpu_ctr_sum(%g, %kk) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }

  //===-- addresses -----------------------------------------------------===//

  func.func @ipa_set4(%a: !llvm.ptr, %v: i64) {
    %z = arith.constant 0 : i64
    %ff = arith.constant -65536 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    llvm.store %z, %a {alignment = 1 : i64} : i64, !llvm.ptr
    %p8 = llvm.getelementptr %a[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m = arith.constant -65536 : i32
    llvm.store %m, %p8 {alignment = 1 : i64} : i32, !llvm.ptr
    %p12 = llvm.getelementptr %a[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be32_st(%p12, %v) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @ipa_get4(%a: !llvm.ptr) -> i64 {
    %c12 = arith.constant 12 : i64
    %p12 = llvm.getelementptr %a[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.call @be32_ld(%p12) : (!llvm.ptr) -> i64
    return %v : i64
  }

  func.func @ipa_is4(%a: !llvm.ptr) -> i1 {
    %c8 = arith.constant 8 : i64
    %z = arith.constant 0 : i64
    %lo = llvm.load %a {alignment = 1 : i64} : !llvm.ptr -> i64
    %p8 = llvm.getelementptr %a[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %mid = llvm.load %p8 {alignment = 1 : i64} : !llvm.ptr -> i32
    %m = arith.constant -65536 : i32
    %a0 = arith.cmpi eq, %lo, %z : i64
    %a1 = arith.cmpi eq, %mid, %m : i32
    %r = arith.andi %a0, %a1 : i1
    return %r : i1
  }

  func.func @ipa_eq(%a: !llvm.ptr, %b: !llvm.ptr) -> i1 {
    %c8 = arith.constant 8 : i64
    %a0 = llvm.load %a {alignment = 1 : i64} : !llvm.ptr -> i64
    %b0 = llvm.load %b {alignment = 1 : i64} : !llvm.ptr -> i64
    %pa = llvm.getelementptr %a[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %pb = llvm.getelementptr %b[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a1 = llvm.load %pa {alignment = 1 : i64} : !llvm.ptr -> i64
    %b1 = llvm.load %pb {alignment = 1 : i64} : !llvm.ptr -> i64
    %e0 = arith.cmpi eq, %a0, %b0 : i64
    %e1 = arith.cmpi eq, %a1, %b1 : i64
    %r = arith.andi %e0, %e1 : i1
    return %r : i1
  }

  func.func @ipa_copy(%d: !llvm.ptr, %s: !llvm.ptr) {
    %c8 = arith.constant 8 : i64
    %s0 = llvm.load %s {alignment = 1 : i64} : !llvm.ptr -> i64
    %ps = llvm.getelementptr %s[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %s1 = llvm.load %ps {alignment = 1 : i64} : !llvm.ptr -> i64
    llvm.store %s0, %d {alignment = 1 : i64} : i64, !llvm.ptr
    %pd = llvm.getelementptr %d[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %s1, %pd {alignment = 1 : i64} : i64, !llvm.ptr
    return
  }

  func.func @ipa_is_unspec(%a: !llvm.ptr) -> i1 {
    %c8 = arith.constant 8 : i64
    %z = arith.constant 0 : i64
    %a0 = llvm.load %a {alignment = 1 : i64} : !llvm.ptr -> i64
    %pa = llvm.getelementptr %a[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a1 = llvm.load %pa {alignment = 1 : i64} : !llvm.ptr -> i64
    // ::ffff:0.0.0.0 has bytes 10, 11 = 0xff: little-endian 0xFFFF0000.
    %mapped0 = arith.constant 4294901760 : i64
    %z0 = arith.cmpi eq, %a0, %z : i64
    %z1 = arith.cmpi eq, %a1, %z : i64
    %m1 = arith.cmpi eq, %a1, %mapped0 : i64
    %zz = arith.ori %z1, %m1 : i1
    %r = arith.andi %z0, %zz : i1
    return %r : i1
  }

  //===-- checksums -----------------------------------------------------===//

  // sum + the RFC 1071 sum of len bytes at p, which start at an even
  // (odd false) or odd (odd true) offset of the summed data.  The bytes
  // are added as native little-endian 32-bit words into a 64-bit
  // accumulator (a plain zero-extending reduction the loop vectoriser
  // widens), folded to 16 bits, and byte-swapped once into network order
  // unless the piece starts at an odd offset, where the little-endian
  // pairing is already the data's pairing (RFC 1071 §2 (B) byte-order
  // independence; the scheme of Linux csum_partial and DPDK
  // rte_raw_cksum).  A trailing odd byte is the low byte of its pair.
  func.func @inet_csum_add_at(%sum: i64, %p: !llvm.ptr, %len: i64, %odd: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %ff = arith.constant 255 : i64
    %words = arith.shrui %len, %c2 : i64
    %s1 = scf.for %i = %c0 to %words step %c1 iter_args(%s = %c0) -> (i64) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %w = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> i32
      %z = arith.extui %w : i32 to i64
      %n = arith.addi %s, %z : i64
      scf.yield %n : i64
    }
    %done = arith.shli %words, %c2 : i64
    %rest = arith.subi %len, %done : i64
    %has2 = arith.cmpi uge, %rest, %c2 : i64
    %s2 = scf.if %has2 -> (i64) {
      %q = llvm.getelementptr %p[%done] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> i16
      %z = arith.extui %w : i16 to i64
      %n = arith.addi %s1, %z : i64
      scf.yield %n : i64
    } else {
      scf.yield %s1 : i64
    }
    %ob = arith.andi %rest, %c1 : i64
    %isodd = arith.cmpi ne, %ob, %c0 : i64
    %s3 = scf.if %isodd -> (i64) {
      %last = arith.subi %len, %c1 : i64
      %q = llvm.getelementptr %p[%last] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %q : !llvm.ptr -> i8
      %bw = arith.extui %b : i8 to i64
      %n = arith.addi %s2, %bw : i64
      scf.yield %n : i64
    } else {
      scf.yield %s2 : i64
    }
    %f = func.call @fold16(%s3) : (i64) -> i64
    %lo = arith.andi %f, %ff : i64
    %hi = arith.shrui %f, %c8 : i64
    %los = arith.shli %lo, %c8 : i64
    %sw = arith.ori %los, %hi : i64
    %v = arith.select %odd, %f, %sw : i64
    %r = arith.addi %sum, %v : i64
    return %r : i64
  }

  func.func @inet_csum_add(%sum: i64, %p: !llvm.ptr, %len: i64) -> i64 {
    %false = arith.constant false
    %r = func.call @inet_csum_add_at(%sum, %p, %len, %false) : (i64, !llvm.ptr, i64, i1) -> i64
    return %r : i64
  }

  // Folds the carries of `sum` into 16 bits (not complemented): four
  // end-around-carry steps bound any 64-bit value (2^33, 2^18, 0x10002,
  // then 0xFFFF), and a non-zero sum stays non-zero.
  func.func private @fold16(%sum: i64) -> i64 {
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %m = arith.constant 65535 : i64
    %m32 = arith.constant 4294967295 : i64
    %l0 = arith.andi %sum, %m32 : i64
    %h0 = arith.shrui %sum, %c32 : i64
    %a = arith.addi %l0, %h0 : i64
    %l1 = arith.andi %a, %m : i64
    %h1 = arith.shrui %a, %c16 : i64
    %b = arith.addi %l1, %h1 : i64
    %l2 = arith.andi %b, %m : i64
    %h2 = arith.shrui %b, %c16 : i64
    %c = arith.addi %l2, %h2 : i64
    %l3 = arith.andi %c, %m : i64
    %h3 = arith.shrui %c, %c16 : i64
    %d = arith.addi %l3, %h3 : i64
    return %d : i64
  }

  func.func @inet_csum_fold(%sum: i64) -> i64 {
    %m = arith.constant 65535 : i64
    %f = func.call @fold16(%sum) : (i64) -> i64
    %r = arith.xori %f, %m : i64
    return %r : i64
  }

  func.func @inet_pseudo_sum(%src: !llvm.ptr, %dst: !llvm.ptr, %proto: i64, %len: i64) -> i64 {
    %c12 = arith.constant 12 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c0 = arith.constant 0 : i64
    %v4 = func.call @ipa_is4(%dst) : (!llvm.ptr) -> i1
    %base = arith.addi %proto, %len : i64
    %r = scf.if %v4 -> (i64) {
      %s4 = llvm.getelementptr %src[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %d4 = llvm.getelementptr %dst[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %a = func.call @inet_csum_add(%base, %s4, %c4) : (i64, !llvm.ptr, i64) -> i64
      %b = func.call @inet_csum_add(%a, %d4, %c4) : (i64, !llvm.ptr, i64) -> i64
      scf.yield %b : i64
    } else {
      %a = func.call @inet_csum_add(%base, %src, %c16) : (i64, !llvm.ptr, i64) -> i64
      %b = func.call @inet_csum_add(%a, %dst, %c16) : (i64, !llvm.ptr, i64) -> i64
      scf.yield %b : i64
    }
    return %r : i64
  }

  func.func @l4_csum_fill(%pkt: !llvm.ptr, %src: !llvm.ptr, %dst: !llvm.ptr, %proto: i64, %coff: i64, %offload: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c104 = arith.constant 104 : i64
    %c112 = arith.constant 112 : i64
    %c17 = arith.constant 17 : i64
    %ffff = arith.constant 65535 : i64
    %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
    %len = llvm.call @pkt_len(%pkt) : (!llvm.ptr) -> i64
    %field = llvm.getelementptr %f[%coff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ps = func.call @inet_pseudo_sum(%src, %dst, %proto, %len) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %feat = llvm.call @net_features() : () -> i64
    %cs = arith.andi %feat, %c1 : i64
    %hascs = arith.cmpi ne, %cs, %c0 : i64
    %hw = arith.andi %offload, %hascs : i1
    scf.if %hw {
      // NEEDS_CSUM: the field holds the folded pseudo-header sum; the
      // device sums from csum_start (here: the L4 header) to the end.
      %fs = func.call @fold16(%ps) : (i64) -> i64
      llvm.call @be16_st(%field, %fs) : (!llvm.ptr, i64) -> ()
      %fl = layout.load %pkt, @pkt::@flags : !llvm.ptr -> i64
      %fl1 = arith.ori %fl, %c32 : i64
      layout.store %fl1, %pkt, @pkt::@flags : i64, !llvm.ptr
      layout.store %c0, %pkt, @pkt::@csum_start : i64, !llvm.ptr
      layout.store %coff, %pkt, @pkt::@csum_off : i64, !llvm.ptr
    } else {
      llvm.call @be16_st(%field, %c0) : (!llvm.ptr, i64) -> ()
      // Over the whole frame, payload referenced in a ring included
      // (net/pktring.mlir).
      %s = llvm.call @pkt_csum_add(%ps, %pkt) : (i64, !llvm.ptr) -> i64
      %ck = func.call @inet_csum_fold(%s) : (i64) -> i64
      // UDP transmits a computed 0 as 0xFFFF (RFC 768).
      %isudp = arith.cmpi eq, %proto, %c17 : i64
      %zero = arith.cmpi eq, %ck, %c0 : i64
      %swap = arith.andi %isudp, %zero : i1
      %v = arith.select %swap, %ffff, %ck : i64
      llvm.call @be16_st(%field, %v) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Adds frame bytes [off, off + n) of pkt to sum, across its fragment
  // chain: each piece goes through inet_csum_add_at with the parity of its
  // frame offset, so pieces of any length combine.  O(n).
  func.func private @csum_frame(%pkt: !llvm.ptr, %off: i64, %n: i64, %sum: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
    %lin = llvm.call @pkt_linear_len(%pkt) : (!llvm.ptr) -> i64
    %room = arith.subi %lin, %off : i64
    %hn = arith.minsi %n, %room : i64
    %p = llvm.getelementptr %f[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %s0 = func.call @inet_csum_add(%sum, %p, %hn) : (i64, !llvm.ptr, i64) -> i64
    %rem0 = arith.subi %n, %hn : i64
    %odd0 = arith.andi %hn, %c1 : i64
    %frag = layout.load %pkt, @pkt::@frag : !llvm.ptr -> !llvm.ptr
    %r:4 = scf.while (%c = %frag, %s = %s0, %rem = %rem0, %odd = %odd0) : (!llvm.ptr, i64, i64, i64) -> (!llvm.ptr, i64, i64, i64) {
      %has = llvm.icmp "ne" %c, %null : !llvm.ptr
      %left = arith.cmpi sgt, %rem, %c0 : i64
      %more = arith.andi %has, %left : i1
      scf.condition(%more) %c, %s, %rem, %odd : !llvm.ptr, i64, i64, i64
    } do {
    ^bb0(%c: !llvm.ptr, %s: i64, %rem: i64, %odd: i64):
      %cf = llvm.call @pkt_frame(%c) : (!llvm.ptr) -> !llvm.ptr
      %cl = layout.load %c, @pkt::@len : !llvm.ptr -> i64
      %k = arith.minsi %cl, %rem : i64
      %isodd = arith.cmpi ne, %odd, %c0 : i64
      %s1 = func.call @inet_csum_add_at(%s, %cf, %k, %isodd) : (i64, !llvm.ptr, i64, i1) -> i64
      %r1 = arith.subi %rem, %k : i64
      %ko = arith.andi %k, %c1 : i64
      %o1 = arith.xori %odd, %ko : i64
      %nx = layout.load %c, @pkt::@frag : !llvm.ptr -> !llvm.ptr
      scf.yield %nx, %s1, %r1, %o1 : !llvm.ptr, i64, i64, i64
    }
    return %r#1 : i64
  }

  func.func @l4_csum_ok(%pkt: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %c56 = arith.constant 56 : i64
    %c64 = arith.constant 64 : i64
    %c96 = arith.constant 96 : i64
    %flags = layout.load %pkt, @pkt::@flags : !llvm.ptr -> i64
    %v = arith.andi %flags, %c1 : i64
    %valid = arith.cmpi ne, %v, %c0 : i64
    %r = scf.if %valid -> (i1) {
      %t = arith.constant true
      scf.yield %t : i1
    } else {
      %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
      %l3 = layout.load %pkt, @pkt::@l3_off : !llvm.ptr -> i64
      %l4 = layout.load %pkt, @pkt::@l4_off : !llvm.ptr -> i64
      %proto = layout.load %pkt, @pkt::@proto : !llvm.ptr -> i64
      %l4len = layout.load %pkt, @pkt::@l4_len : !llvm.ptr -> i64
      %v6b = arith.andi %flags, %c8 : i64
      %v6 = arith.cmpi ne, %v6b, %c0 : i64
      %aoff = arith.select %v6, %c8, %c12 : i64
      %alen = arith.select %v6, %c32, %c8 : i64
      %ao = arith.addi %l3, %aoff : i64
      %ap = llvm.getelementptr %f[%ao] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %base = arith.addi %proto, %l4len : i64
      %s0 = func.call @inet_csum_add(%base, %ap, %alen) : (i64, !llvm.ptr, i64) -> i64
      %s1 = func.call @csum_frame(%pkt, %l4, %l4len, %s0) : (!llvm.ptr, i64, i64, i64) -> i64
      %ck = func.call @inet_csum_fold(%s1) : (i64) -> i64
      %ok = arith.cmpi eq, %ck, %c0 : i64
      scf.yield %ok : i1
    }
    return %r : i1
  }

  //===-- protocol registry ---------------------------------------------===//

  func.func @ip_register_proto(%proto: i64, %fn: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c255 = arith.constant 255 : i64
    %einval = arith.constant -22 : i64
    %ebusy = arith.constant -16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %inr = arith.cmpi ule, %proto, %c255 : i64
    %nn = llvm.icmp "ne" %fn, %null : !llvm.ptr
    %ok = arith.andi %inr, %nn : i1
    %r = scf.if %ok -> (i64) {
      %g = llvm.mlir.addressof @protos : !llvm.ptr
      %p = llvm.getelementptr %g[0, %proto] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<256 x i64>
      %v = llvm.ptrtoint %fn : !llvm.ptr to i64
      %res = llvm.cmpxchg %p, %c0, %v acq_rel acquire : !llvm.ptr, i64
      %won = llvm.extractvalue %res[1] : !llvm.struct<(i64, i1)>
      %rr = arith.select %won, %c0, %ebusy : i64
      scf.yield %rr : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @ip_register_proto_sg(%proto: i64, %fn: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %r = func.call @ip_register_proto(%proto, %fn) : (i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      %one = arith.constant 1 : i8
      %gsg = llvm.mlir.addressof @protos_sg : !llvm.ptr
      %sgp = llvm.getelementptr %gsg[0, %proto] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<256 x i8>
      llvm.store %one, %sgp atomic release {alignment = 1 : i64} : i8, !llvm.ptr
    }
    return %r : i64
  }

  func.func @ip_deliver(%pkt: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c56 = arith.constant 56 : i64
    %c58 = arith.constant 58 : i64
    %c64 = arith.constant 64 : i64
    %bcast = arith.constant 64 : i64
    %proto = layout.load %pkt, @pkt::@proto : !llvm.ptr -> i64
    %flags = layout.load %pkt, @pkt::@flags : !llvm.ptr -> i64
    %v6b = arith.andi %flags, %c8 : i64
    %v6 = arith.cmpi ne, %v6b, %c0 : i64
    %true = arith.constant true
    %v4 = arith.xori %v6, %true : i1
    // ICMP belongs to IPv4 only, ICMPv6 to IPv6 only.
    %icmp = arith.cmpi eq, %proto, %c1 : i64
    %icmp6 = arith.cmpi eq, %proto, %c58 : i64
    %w1 = arith.andi %icmp, %v6 : i1
    %w2 = arith.andi %icmp6, %v4 : i1
    %wrong = arith.ori %w1, %w2 : i1
    %g = llvm.mlir.addressof @protos : !llvm.ptr
    %p = llvm.getelementptr %g[0, %proto] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<256 x i64>
    %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %reg = arith.cmpi ne, %v, %c0 : i64
    %ok0 = arith.xori %wrong, %true : i1
    %ok = arith.andi %reg, %ok0 : i1
    scf.if %ok {
      %fn = llvm.inttoptr %v : i64 to !llvm.ptr
      // A fragment chain reaches only scatter/gather handlers as it is;
      // the others get one linear copy (dropped when no buffer is left).
      %gsg = llvm.mlir.addressof @protos_sg : !llvm.ptr
      %sgp = llvm.getelementptr %gsg[0, %proto] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<256 x i8>
      %sg8 = llvm.load %sgp atomic acquire {alignment = 1 : i64} : !llvm.ptr -> i8
      %z8 = arith.constant 0 : i8
      %sg = arith.cmpi ne, %sg8, %z8 : i8
      %q = scf.if %sg -> (!llvm.ptr) {
        scf.yield %pkt : !llvm.ptr
      } else {
        %x = llvm.call @pkt_pullup(%pkt) : (!llvm.ptr) -> !llvm.ptr
        scf.yield %x : !llvm.ptr
      }
      %nul = llvm.mlir.zero : !llvm.ptr
      %have = llvm.icmp "ne" %q, %nul : !llvm.ptr
      scf.if %have {
        llvm.call %fn(%q) : !llvm.ptr, (!llvm.ptr) -> ()
      }
    } else {
      %bb = arith.andi %flags, %bcast : i64
      %uni = arith.cmpi eq, %bb, %c0 : i64
      scf.if %uni {
        func.call @icmp_send_unreach(%pkt, %c1) : (!llvm.ptr, i64) -> ()
      }
      llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
    }
    return
  }

  // Bytes of pkt's datagram from its IP header (l3_off) an ICMP error
  // quotes: at most room and only what the head buffer holds, since a
  // reassembled datagram continues in its fragment chain (the buffer past
  // the head's frame is stale data or not ours).
  func.func @icmp_quote_len(%pkt: !llvm.ptr, %room: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %l3 = layout.load %pkt, @pkt::@l3_off : !llvm.ptr -> i64
    %lin = llvm.call @pkt_linear_len(%pkt) : (!llvm.ptr) -> i64
    %h = arith.subi %lin, %l3 : i64
    %n = arith.minsi %h, %room : i64
    %r = arith.maxsi %n, %c0 : i64
    return %r : i64
  }

  func.func @icmp_send_unreach(%pkt: !llvm.ptr, %kind: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c120 = arith.constant 120 : i64
    %flags = layout.load %pkt, @pkt::@flags : !llvm.ptr -> i64
    %v6b = arith.andi %flags, %c8 : i64
    %v6 = arith.cmpi ne, %v6b, %c0 : i64
    %port = arith.cmpi eq, %kind, %c0 : i64
    scf.if %v6 {
      scf.if %port {
        // Destination unreachable, port unreachable (RFC 4443 §3.1).
        llvm.call @icmp6_send_error(%pkt, %c1, %c4, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
      } else {
        // Parameter problem, unrecognized Next Header; the pointer names
        // the Next Header byte (offset from the IPv6 header).
        %nh = layout.load %pkt, @pkt::@gso : !llvm.ptr -> i64
        %l3 = layout.load %pkt, @pkt::@l3_off : !llvm.ptr -> i64
        %ptr = arith.subi %nh, %l3 : i64
        llvm.call @icmp6_send_error(%pkt, %c4, %c1, %ptr) : (!llvm.ptr, i64, i64, i64) -> ()
      }
    } else {
      %code = arith.select %port, %c3, %c2 : i64
      llvm.call @icmp4_send_error(%pkt, %c3, %code, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    return
  }

  //===-- Ethernet ------------------------------------------------------===//

  func.func @net_input(%pkt: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
    %len = llvm.call @pkt_len(%pkt) : (!llvm.ptr) -> i64
    func.call @eth_count(%c0) : (i64) -> ()
    %long = arith.cmpi uge, %len, %c14 : i64
    %r = scf.if %long -> (i64) {
      %et = func.call @be16_ld_at(%f, %c12) : (!llvm.ptr, i64) -> i64
      %d0 = llvm.load %f {alignment = 1 : i64} : !llvm.ptr -> i32
      %p4 = llvm.getelementptr %f[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %d1 = llvm.load %p4 {alignment = 1 : i64} : !llvm.ptr -> i16
      %all32 = arith.constant -1 : i32
      %all16 = arith.constant -1 : i16
      %b0 = arith.cmpi eq, %d0, %all32 : i32
      %b1 = arith.cmpi eq, %d1, %all16 : i16
      %bcast = arith.andi %b0, %b1 : i1
      %first = llvm.load %f : !llvm.ptr -> i8
      %one8 = arith.constant 1 : i8
      %g8 = arith.andi %first, %one8 : i8
      %z8 = arith.constant 0 : i8
      %group = arith.cmpi ne, %g8, %z8 : i8
      %mac = llvm.alloca %c1 x !llvm.array<8 x i8> : (i64) -> !llvm.ptr
      llvm.call @net_mac(%mac) : (!llvm.ptr) -> ()
      %m0 = llvm.load %mac {alignment = 1 : i64} : !llvm.ptr -> i32
      %mp4 = llvm.getelementptr %mac[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m1 = llvm.load %mp4 {alignment = 1 : i64} : !llvm.ptr -> i16
      %e0 = arith.cmpi eq, %d0, %m0 : i32
      %e1 = arith.cmpi eq, %d1, %m1 : i16
      %mine = arith.andi %e0, %e1 : i1
      %accept = arith.ori %mine, %group : i1
      %r2 = scf.if %accept -> (i64) {
        %bf = arith.select %bcast, %c2, %c0 : i64
        %mf = arith.select %group, %c4, %c0 : i64
        %fl0 = layout.load %pkt, @pkt::@flags : !llvm.ptr -> i64
        %fl1 = arith.ori %fl0, %bf : i64
        %fl2 = arith.ori %fl1, %mf : i64
        layout.store %fl2, %pkt, @pkt::@flags : i64, !llvm.ptr
        layout.store %c0, %pkt, @pkt::@l2_off : i64, !llvm.ptr
        layout.store %c14, %pkt, @pkt::@l3_off : i64, !llvm.ptr
        layout.store %et, %pkt, @pkt::@ethertype : i64, !llvm.ptr
        %eti = arith.index_cast %et : i64 to index
        %rr = scf.index_switch %eti -> i64
        case 2054 {
          llvm.call @arp_input(%pkt) : (!llvm.ptr) -> ()
          scf.yield %c0 : i64
        }
        case 2048 {
          llvm.call @ip4_input(%pkt) : (!llvm.ptr) -> ()
          scf.yield %c0 : i64
        }
        case 34525 {
          llvm.call @ip6_input(%pkt) : (!llvm.ptr) -> ()
          scf.yield %c0 : i64
        }
        default {
          scf.yield %c1 : i64
        }
        scf.yield %rr : i64
      } else {
        scf.yield %c1 : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %c1 : i64
    }
    %drop = arith.cmpi ne, %r, %c0 : i64
    scf.if %drop {
      func.call @eth_count(%c1) : (i64) -> ()
      llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func private @be16_ld_at(%p: !llvm.ptr, %off: i64) -> i64 {
    %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.call @be16_ld(%q) : (!llvm.ptr) -> i64
    return %v : i64
  }

  // Receive task k's frames: processed here or handed to their flow
  // group's owner (net/steer.mlir).
  func.func private @rx_dispatch(%k: i64, %pkts: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %pp = llvm.getelementptr %pkts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %p = llvm.load %pp : !llvm.ptr -> !llvm.ptr
      llvm.call @steer_rx(%k, %p) : (i64, !llvm.ptr) -> ()
    }
    return
  }

  func.func @eth_output(%pkt: !llvm.ptr, %dst: !llvm.ptr, %et: i64) -> i64 {
    %c6 = arith.constant 6 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %enobufs = arith.constant -105 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %h = llvm.call @pkt_push(%pkt, %c14) : (!llvm.ptr, i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %h, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
      scf.yield %enobufs : i64
    } else {
      %u = llvm.call @memcpy(%h, %dst, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %s = llvm.getelementptr %h[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @net_mac(%s) : (!llvm.ptr) -> ()
      %t = llvm.getelementptr %h[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be16_st(%t, %et) : (!llvm.ptr, i64) -> ()
      %x = llvm.call @net_xmit(%pkt) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @ip_output(%pkt: !llvm.ptr, %src: !llvm.ptr, %dst: !llvm.ptr, %proto: i64, %coff: i64) -> i64 {
    %v4 = func.call @ipa_is4(%dst) : (!llvm.ptr) -> i1
    %r = scf.if %v4 -> (i64) {
      %x = llvm.call @ip4_output(%pkt, %src, %dst, %proto, %coff) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      %x = llvm.call @ip6_output(%pkt, %src, %dst, %proto, %coff) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  //===-- timed waits ---------------------------------------------------===//

  // A work.await with a deadline (ring0-expand-work: the deadline timer of
  // sched/wait.mlir in this frame, polling with yields when no timer can be
  // armed).
  func.func @net_timed_wait(%w: !llvm.ptr, %deadline: i64) -> i1 {
    %true = arith.constant true
    %v, %late = work.await %w until %deadline
    %woke = arith.xori %late, %true : i1
    return %woke : i1
  }

  //===-- receive tasks and bring-up ------------------------------------===//

  func.func private @rx_task(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %k = llvm.ptrtoint %arg : !llvm.ptr to i64
    %w = llvm.call @net_rx_wait(%k) : (i64) -> !llvm.ptr
    // 64 packet pointers on the task's stack: no allocation to fail.
    %batch = llvm.alloca %c64 x !llvm.ptr : (i64) -> !llvm.ptr
    %true = arith.constant true
    scf.while : () -> () {
      scf.condition(%true)
    } do {
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %n = llvm.call @net_rx_poll(%k, %batch, %c64) : (i64, !llvm.ptr, i64) -> i64
      func.call @rx_dispatch(%k, %batch, %n) : (i64, !llvm.ptr, i64) -> ()
      %h = llvm.call @steer_run(%k) : (i64) -> i64
      %quiet = arith.cmpi eq, %n, %c0 : i64
      %noh = arith.cmpi eq, %h, %c0 : i64
      %idle = arith.andi %quiet, %noh : i1
      scf.if %idle {
        // A flow group moving away from this queue: finish once every
        // completion the device posted has been reaped and processed.
        %dr = llvm.call @steer_draining(%k) : (i64) -> i1
        scf.if %dr {
          %x = llvm.call @net_rx_reap(%k) : (i64) -> i64
          %m = llvm.call @net_rx_poll(%k, %batch, %c64) : (i64, !llvm.ptr, i64) -> i64
          func.call @rx_dispatch(%k, %batch, %m) : (i64, !llvm.ptr, i64) -> ()
          %none = arith.cmpi eq, %m, %c0 : i64
          scf.if %none {
            llvm.call @steer_drain_done(%k) : (i64) -> ()
          }
        } else {
          %v = work.wait %w
        }
      }
      scf.yield
    }
    return %c0 : i64
  }

  func.func private @reg(%proto: i64, %fn: !llvm.ptr) {
    %r = func.call @ip_register_proto(%proto, %fn) : (i64, !llvm.ptr) -> i64
    return
  }

  // Attaches the bound NIC (caller holds @stk_lock, net_init is done):
  // 0 (also with no NIC or one already attached) or -ENOMEM.
  func.func private @attach_locked() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %np = llvm.call @net_pairs() : () -> i64
    %gon = llvm.mlir.addressof @stk_on : !llvm.ptr
    %on = llvm.load %gon : !llvm.ptr -> i64
    %some = arith.cmpi ugt, %np, %c0 : i64
    %off = arith.cmpi eq, %on, %c0 : i64
    %go = arith.andi %some, %off : i1
    %r = scf.if %go -> (i64) {
      %mtu = llvm.call @net_dev_mtu() : () -> i64
      %mr = llvm.call @net_set_mtu(%mtu) : (i64) -> i64
      %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
      %ncpu = llvm.load %cg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %sm = llvm.call @steer_init(%np, %ncpu) : (i64, i64) -> i64
      // Receive tasks for the pairs that have none yet; a failed spawn
      // stops there (the next attach retries from that pair).
      %gt = llvm.mlir.addressof @rx_tasks : !llvm.ptr
      %have = llvm.load %gt : !llvm.ptr -> i64
      %made = scf.while (%k = %have) : (i64) -> i64 {
        %more = arith.cmpi ult, %k, %np : i64
        %ok = scf.if %more -> (i1) {
          %a = llvm.inttoptr %k : i64 to !llvm.ptr
          %cpu = arith.remui %k, %ncpu : i64
          %t = work.spawn @rx_task(%a) io near %cpu
          %got = llvm.icmp "ne" %t, %null : !llvm.ptr
          scf.yield %got : i1
        } else {
          %false = arith.constant false
          scf.yield %false : i1
        }
        %k1 = arith.addi %k, %c1 : i64
        %kn = arith.select %ok, %k1, %k : i64
        scf.condition(%ok) %kn : i64
      } do {
      ^bb0(%k: i64):
        scf.yield %k : i64
      }
      %more = arith.cmpi ugt, %made, %have : i64
      scf.if %more {
        llvm.store %made, %gt : i64, !llvm.ptr
      }
      %all = arith.cmpi uge, %made, %np : i64
      scf.if %all {
        llvm.store %c1, %gon : i64, !llvm.ptr
        llvm.call @dhcp_link(%c1) : (i64) -> ()
        llvm.call @ip6_link(%c1) : (i64) -> ()
        llvm.call @mc_link_up() : () -> ()
        %m = llvm.mlir.addressof @m_up : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
      }
      %e = arith.select %all, %c0, %enomem : i64
      scf.yield %e : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @net_attach() -> i64 {
    %c0 = arith.constant 0 : i64
    %lk = llvm.mlir.addressof @stk_lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %gu = llvm.mlir.addressof @stk_up : !llvm.ptr
    %up = llvm.load %gu : !llvm.ptr -> i64
    %ready = arith.cmpi ne, %up, %c0 : i64
    %r = scf.if %ready -> (i64) {
      %x = func.call @attach_locked() : () -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @net_detach() {
    %c0 = arith.constant 0 : i64
    %lk = llvm.mlir.addressof @stk_lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %gon = llvm.mlir.addressof @stk_on : !llvm.ptr
    %on = llvm.load %gon : !llvm.ptr -> i64
    %was = arith.cmpi ne, %on, %c0 : i64
    scf.if %was {
      llvm.store %c0, %gon : i64, !llvm.ptr
      llvm.call @dhcp_link(%c0) : (i64) -> ()
      llvm.call @ip6_link(%c0) : (i64) -> ()
      llvm.call @arp_flush() : () -> ()
      %m = llvm.mlir.addressof @m_down : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
    }
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    return
  }

  func.func @net_init() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c17 = arith.constant 17 : i64
    %c58 = arith.constant 58 : i64
    llvm.call @route_init() : () -> ()
    llvm.call @ip_ident_init() : () -> ()
    llvm.call @ipfrag_init() : () -> ()
    llvm.call @arp_init() : () -> ()
    %i4 = llvm.mlir.addressof @icmp4_input : !llvm.ptr
    %i6 = llvm.mlir.addressof @icmp6_input : !llvm.ptr
    %ud = llvm.mlir.addressof @udp_input : !llvm.ptr
    func.call @reg(%c1, %i4) : (i64, !llvm.ptr) -> ()
    func.call @reg(%c58, %i6) : (i64, !llvm.ptr) -> ()
    func.call @reg(%c17, %ud) : (i64, !llvm.ptr) -> ()
    llvm.call @tcp_init() : () -> ()
    llvm.call @ip6_init() : () -> ()
    %d = llvm.call @dhcp_start() : () -> i64
    %s = llvm.call @sntp_start() : () -> i64
    // From here a probe attaches its NIC itself; the one bound already
    // (boot) is attached now.
    %lk = llvm.mlir.addressof @stk_lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %gu = llvm.mlir.addressof @stk_up : !llvm.ptr
    llvm.store %c1, %gu : i64, !llvm.ptr
    %a = func.call @attach_locked() : () -> i64
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    %dok = arith.cmpi eq, %d, %c0 : i64
    %r1 = arith.select %dok, %s, %d : i64
    %aok = arith.cmpi eq, %a, %c0 : i64
    %r = arith.select %aok, %r1, %a : i64
    return %r : i64
  }

  func.func @net_shutdown() {
    %c0 = arith.constant 0 : i64
    %s = llvm.call @h3_shutdown() : () -> i64
    %n = llvm.call @h3_pool_close_all() : () -> i64
    // h3_shutdown only posts the GOAWAY to the shard tasks: give them
    // 100 ms to go out before the machine stops.
    %posted = arith.cmpi eq, %s, %c0 : i64
    scf.if %posted {
      %d = arith.constant 100000000 : i64
      %w = llvm.call @sleep_ns(%d) : (i64) -> i1
    }
    return
  }
}
