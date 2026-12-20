// Multicast membership (net/igmp.mlir), its IP receive filters
// (net/ip4.mlir, net/ip6.mlir) and UDP group delivery (net/udp.mlir),
// driven with crafted IGMP / MLD queries and datagrams.
//
// test_mcast_udp_delivery  three sockets share a port (udp_set_reuse): one
//                          joined 239.7.7.7 from any source, one not, one
//                          from 198.51.100.31 only; a datagram from
//                          another source reaches the first, one from
//                          .31 the first and third, all-systems and
//                          broadcast datagrams all three; a non-reuse bind
//                          of the port fails; duplicate / mixed-mode /
//                          non-group joins fail; after leaving nothing
//                          arrives; ip4_input drops a group nobody joined
//                          (ip4_stat 2) but not a joined one; closing the
//                          last member leaves the group.  IPv6: a socket
//                          joined ff15::77 gets its datagram, ip6_rx drops
//                          ff15::78 (ip6_stat 23) and keeps ff15::77.
// test_igmp_states         (case base: no other multicast traffic) the
//                          IGMPv3 host: TO_EX({}) at once and repeated
//                          (Robustness 2), IS_EX({}) for a General Query,
//                          IS_IN(queried) for a group-and-source query in
//                          EXCLUDE mode, a General Query not sent to
//                          224.0.0.1 ignored, TO_IN({S}) when the
//                          any-source member leaves while a source member
//                          stays (INCLUDE {S}), BLOCK({S}) when that one
//                          leaves after TO_IN's retransmission; IGMPv2 compatibility after a v2 query: a
//                          v2 Report answers it, another host's report
//                          suppresses ours, the last leave sends Leave
//                          Group; the mode ends with the Older Version
//                          Querier Present timeout (shortened by a v3
//                          query's QRV 1 / QQIC 1 s).
// test_mld_app_group       (case base) MLDv2 for an application group:
//                          TO_EX at once with an MLDv2 Report, IS_EX for a
//                          General Query, MLDv1 compatibility (an MLDv1
//                          query draws an MLDv1 Report, the leave a Done),
//                          TO_IN({}) on the leave in MLDv2 mode.
// test_mcast_host          (case mcast, tools/tap_relay.py mcast) one
//                          socket on port "mc" joins 239.1.2.3 and
//                          ff15::1:2 and receives the relay's "mcast-v4"
//                          and "mcast-v6" datagrams (sent to the groups'
//                          Ethernet MACs: the virtio-net filter was
//                          installed, mc_stat 18) and never its datagrams
//                          to 239.1.2.4; connected sockets to Linux's
//                          10.0.2.2 / fd00:2::2 port "refuse" get
//                          -ECONNREFUSED from its ICMP / ICMPv6 errors;
//                          the relay's IGMP and MLD General Queries arrive
//                          (mc_stat 2, 3) and are answered before closing
//                          the socket leaves both groups.  No
//                          device, lease or IPv6 router: 90; join
//                          failure: 91.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @mc_stat(i64) -> i64
  llvm.func @mc_group_at(i64, !llvm.ptr) -> i64
  llvm.func @mc_joined(!llvm.ptr) -> i1
  llvm.func @igmp_input(!llvm.ptr)
  llvm.func @icmp6_input(!llvm.ptr)
  llvm.func @udp_input(!llvm.ptr)
  llvm.func @ip4_input(!llvm.ptr)
  llvm.func @ip6_rx(!llvm.ptr) -> !llvm.ptr
  llvm.func @ip4_stat(i64) -> i64
  llvm.func @ip6_stat(i64) -> i64
  llvm.func @udp_open() -> !llvm.ptr
  llvm.func @udp_close(!llvm.ptr)
  llvm.func @udp_bind(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @udp_set_reuse(!llvm.ptr, i64)
  llvm.func @udp_recvfrom(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @udp_join_group(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @udp_leave_group(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @ipa_copy(!llvm.ptr, !llvm.ptr)
  llvm.func @ipa_eq(!llvm.ptr, !llvm.ptr) -> i1
  llvm.func @inet_csum_add(i64, !llvm.ptr, i64) -> i64
  llvm.func @inet_csum_fold(i64) -> i64
  llvm.func @pkt_alloc_cap(i64) -> !llvm.ptr
  llvm.func @pkt_put(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @pkt_free(!llvm.ptr)
  llvm.func @be16_st(!llvm.ptr, i64)
  llvm.func @be32_st(!llvm.ptr, i64)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.func @net_pairs() -> i64
  llvm.func @dhcp_wait(i64) -> i64
  llvm.func @t_port(!llvm.ptr, i64) -> i64
  llvm.func @t_gateway4() -> i64
  llvm.func @t_gateway6(!llvm.ptr, i64) -> i64
  llvm.func @udp_connect(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @udp_sendto(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @ipa_is4(!llvm.ptr) -> i1
  llvm.mlir.global internal constant @k_mc("mc")
  llvm.mlir.global internal constant @k_refuse("refuse")
  llvm.mlir.global internal constant @p_v4("mcast-v4")
  llvm.mlir.global internal constant @p_v6("mcast-v6")
  llvm.mlir.global internal constant @p_other("mcast-ot")
  llvm.mlir.global internal constant @hgrp6("\FF\15\00\00\00\00\00\00\00\00\00\00\00\01\00\02") {addr_space = 0 : i32}

  llvm.mlir.global internal constant @g6a("\FF\15\00\00\00\00\00\00\00\00\00\00\00\00\00\77") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @g6b("\FF\15\00\00\00\00\00\00\00\00\00\00\00\00\00\78") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @g6c("\FF\15\00\00\00\00\00\00\00\00\00\00\00\00\00\99") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @s6("\20\01\0D\B8\00\00\00\00\00\00\00\00\00\00\00\05") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ll6("\FE\80\00\00\00\00\00\00\00\00\00\00\00\00\00\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @allnodes("\FF\02\00\00\00\00\00\00\00\00\00\00\00\00\00\01") {addr_space = 0 : i32}

  //===-- helpers -----------------------------------------------------===//

  // Waits up to ms milliseconds for mc_stat(k) to reach base + want;
  // returns mc_stat(k) - base.
  func.func private @wait_delta(%k: i64, %base: i64, %want: i64, %ms: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ns = arith.constant 1000000 : i64
    %r:2 = scf.while (%t = %c0, %d = %c0) : (i64, i64) -> (i64, i64) {
      %v = llvm.call @mc_stat(%k) : (i64) -> i64
      %dd = arith.subi %v, %base : i64
      %got = arith.cmpi sge, %dd, %want : i64
      %late = arith.cmpi sge, %t, %ms : i64
      %stop = arith.ori %got, %late : i1
      %true = arith.constant true
      %more = arith.xori %stop, %true : i1
      scf.condition(%more) %t, %dd : i64, i64
    } do {
    ^bb0(%t: i64, %d: i64):
      %s = llvm.call @sleep_ns(%ns) : (i64) -> i1
      %t1 = arith.addi %t, %c1 : i64
      scf.yield %t1, %d : i64, i64
    }
    return %r#1 : i64
  }

  func.func private @ms(%n: i64) {
    %ns = arith.constant 1000000 : i64
    %t = arith.muli %n, %ns : i64
    %s = llvm.call @sleep_ns(%t) : (i64) -> i1
    return
  }

  // Mode of group g16 (1 INCLUDE, 2 EXCLUDE) and its source count, or
  // (-1, 0) when not joined.
  func.func private @group(%g: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %c20 = arith.constant 20 : i64
    %n = layout.constant @MC_GROUPS
    %info = llvm.alloca %c20 x i64 : (i64) -> !llvm.ptr
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%m = %m1, %ns = %c0) -> (i64, i64) : i64 {
      %x = llvm.call @mc_group_at(%i, %info) : (i64, !llvm.ptr) -> i64
      %live = arith.cmpi sgt, %x, %c0 : i64
      %eq = llvm.call @ipa_eq(%info, %g) : (!llvm.ptr, !llvm.ptr) -> i1
      %hit = arith.andi %live, %eq : i1
      %k = layout.load %info, @mc_info::@nsrc : !llvm.ptr -> i64
      %m2 = arith.select %hit, %x, %m : i64
      %n2 = arith.select %hit, %k, %ns : i64
      scf.yield %m2, %n2 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // udp_recvfrom without waiting.
  func.func private @rx(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %r = llvm.call @udp_recvfrom(%s, %buf, %c64, %null, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // A fresh frame of n zero bytes.
  func.func private @frame(%n: i64) -> (!llvm.ptr, !llvm.ptr) {
    %z = arith.constant 0 : i8
    %p = llvm.call @pkt_alloc_cap(%n) : (i64) -> !llvm.ptr
    %f = llvm.call @pkt_put(%p, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    %u = llvm.call @memset(%f, %z, %n) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    return %p, %f : !llvm.ptr, !llvm.ptr
  }

  // IPv4 header at h: total length tot, TTL 1, protocol, src4 -> dst4,
  // checksum.
  func.func private @ip4h(%h: !llvm.ptr, %tot: i64, %proto: i64, %src: i64, %dst: i64) {
    %c0 = arith.constant 0 : i64
    %c20 = arith.constant 20 : i64
    %v45 = arith.constant 69 : i8
    llvm.store %v45, %h : i8, !llvm.ptr
    %h2 = llvm.getelementptr %h[2] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%h2, %tot) : (!llvm.ptr, i64) -> ()
    %h8 = llvm.getelementptr %h[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %one = arith.constant 1 : i8
    llvm.store %one, %h8 : i8, !llvm.ptr
    %h9 = llvm.getelementptr %h[9] : (!llvm.ptr) -> !llvm.ptr, i8
    %p8 = arith.trunci %proto : i64 to i8
    llvm.store %p8, %h9 : i8, !llvm.ptr
    %h12 = llvm.getelementptr %h[12] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be32_st(%h12, %src) : (!llvm.ptr, i64) -> ()
    %h16 = llvm.getelementptr %h[16] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be32_st(%h16, %dst) : (!llvm.ptr, i64) -> ()
    %s = llvm.call @inet_csum_add(%c0, %h, %c20) : (i64, !llvm.ptr, i64) -> i64
    %ck = llvm.call @inet_csum_fold(%s) : (i64) -> i64
    %h10 = llvm.getelementptr %h[10] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%h10, %ck) : (!llvm.ptr, i64) -> ()
    return
  }

  // UDP header + 8 data bytes at u (checksum 0).
  func.func private @udph(%u: !llvm.ptr, %sport: i64, %dport: i64) {
    %c16 = arith.constant 16 : i64
    llvm.call @be16_st(%u, %sport) : (!llvm.ptr, i64) -> ()
    %u2 = llvm.getelementptr %u[2] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%u2, %dport) : (!llvm.ptr, i64) -> ()
    %u4 = llvm.getelementptr %u[4] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%u4, %c16) : (!llvm.ptr, i64) -> ()
    return
  }

  // A UDP datagram src4:5000 -> dst4:dport with 8 data bytes through
  // udp_input (pkt flags: L3 group destination).
  func.func private @udp4(%src: i64, %dst: i64, %dport: i64) {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c20 = arith.constant 20 : i64
    %c36 = arith.constant 36 : i64
    %c64 = arith.constant 64 : i64
    %sport = arith.constant 5000 : i64
    %pf:2 = func.call @frame(%c36) : (i64) -> (!llvm.ptr, !llvm.ptr)
    func.call @ip4h(%pf#1, %c36, %c17, %src, %dst) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %u = llvm.getelementptr %pf#1[20] : (!llvm.ptr) -> !llvm.ptr, i8
    func.call @udph(%u, %sport, %dport) : (!llvm.ptr, i64, i64) -> ()
    layout.store %c0, %pf#0, @pkt::@l3_off : i64, !llvm.ptr
    layout.store %c20, %pf#0, @pkt::@l4_off : i64, !llvm.ptr
    layout.store %c17, %pf#0, @pkt::@proto : i64, !llvm.ptr
    layout.store %c64, %pf#0, @pkt::@flags : i64, !llvm.ptr
    layout.store %c16, %pf#0, @pkt::@l4_len : i64, !llvm.ptr
    llvm.call @udp_input(%pf#0) : (!llvm.ptr) -> ()
    return
  }

  // The same as an Ethernet frame from 198.51.100.30 through ip4_input.
  func.func private @eth4(%dst: i64, %dport: i64) {
    %c14 = arith.constant 14 : i64
    %c17 = arith.constant 17 : i64
    %c36 = arith.constant 36 : i64
    %c50 = arith.constant 50 : i64
    %src = arith.constant 3325256734 : i64
    %sport = arith.constant 5000 : i64
    %pf:2 = func.call @frame(%c50) : (i64) -> (!llvm.ptr, !llvm.ptr)
    %e12 = llvm.getelementptr %pf#1[12] : (!llvm.ptr) -> !llvm.ptr, i8
    %et = arith.constant 2048 : i64
    llvm.call @be16_st(%e12, %et) : (!llvm.ptr, i64) -> ()
    %h = llvm.getelementptr %pf#1[14] : (!llvm.ptr) -> !llvm.ptr, i8
    func.call @ip4h(%h, %c36, %c17, %src, %dst) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %u = llvm.getelementptr %h[20] : (!llvm.ptr) -> !llvm.ptr, i8
    func.call @udph(%u, %sport, %dport) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @ip4_input(%pf#0) : (!llvm.ptr) -> ()
    return
  }

  // IPv6 + UDP 2001:db8::5 port 5000 -> dst16:dport; through udp_input
  // (rx false) or as an Ethernet frame through ip6_rx (rx true: true when
  // ip6_rx kept it).
  func.func private @udp6(%dst: !llvm.ptr, %dport: i64, %viarx: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c54 = arith.constant 54 : i64
    %c64 = arith.constant 64 : i64
    %c70 = arith.constant 70 : i64
    %sport = arith.constant 5000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pf:2 = func.call @frame(%c70) : (i64) -> (!llvm.ptr, !llvm.ptr)
    %e12 = llvm.getelementptr %pf#1[12] : (!llvm.ptr) -> !llvm.ptr, i8
    %et = arith.constant 34525 : i64
    llvm.call @be16_st(%e12, %et) : (!llvm.ptr, i64) -> ()
    %h = llvm.getelementptr %pf#1[14] : (!llvm.ptr) -> !llvm.ptr, i8
    %ver = arith.constant 96 : i8
    llvm.store %ver, %h : i8, !llvm.ptr
    %h4 = llvm.getelementptr %h[4] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%h4, %c16) : (!llvm.ptr, i64) -> ()
    %h6 = llvm.getelementptr %h[6] : (!llvm.ptr) -> !llvm.ptr, i8
    %nh = arith.constant 17 : i8
    llvm.store %nh, %h6 : i8, !llvm.ptr
    %h7 = llvm.getelementptr %h[7] : (!llvm.ptr) -> !llvm.ptr, i8
    %hl = arith.constant 1 : i8
    llvm.store %hl, %h7 : i8, !llvm.ptr
    %h8 = llvm.getelementptr %h[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %src = llvm.mlir.addressof @s6 : !llvm.ptr
    llvm.call @ipa_copy(%h8, %src) : (!llvm.ptr, !llvm.ptr) -> ()
    %h24 = llvm.getelementptr %h[24] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @ipa_copy(%h24, %dst) : (!llvm.ptr, !llvm.ptr) -> ()
    %u = llvm.getelementptr %h[40] : (!llvm.ptr) -> !llvm.ptr, i8
    func.call @udph(%u, %sport, %dport) : (!llvm.ptr, i64, i64) -> ()
    // An IPv6 UDP checksum is mandatory (a zero one is invalid): a
    // non-zero field, marked verified (CSUM_VALID).
    %u6 = llvm.getelementptr %u[6] : (!llvm.ptr) -> !llvm.ptr, i8
    %ck = arith.constant 65535 : i64
    llvm.call @be16_st(%u6, %ck) : (!llvm.ptr, i64) -> ()
    %r = scf.if %viarx -> (i1) {
      %c1 = arith.constant 1 : i64
      layout.store %c14, %pf#0, @pkt::@l3_off : i64, !llvm.ptr
      layout.store %c1, %pf#0, @pkt::@flags : i64, !llvm.ptr
      %q = llvm.call @ip6_rx(%pf#0) : (!llvm.ptr) -> !llvm.ptr
      %kept = llvm.icmp "ne" %q, %null : !llvm.ptr
      scf.if %kept {
        llvm.call @pkt_free(%q) : (!llvm.ptr) -> ()
      }
      scf.yield %kept : i1
    } else {
      %fl = arith.constant 73 : i64
      layout.store %c14, %pf#0, @pkt::@l3_off : i64, !llvm.ptr
      layout.store %c54, %pf#0, @pkt::@l4_off : i64, !llvm.ptr
      layout.store %c17, %pf#0, @pkt::@proto : i64, !llvm.ptr
      layout.store %fl, %pf#0, @pkt::@flags : i64, !llvm.ptr
      layout.store %c16, %pf#0, @pkt::@l4_len : i64, !llvm.ptr
      llvm.call @udp_input(%pf#0) : (!llvm.ptr) -> ()
      %t = arith.constant true
      scf.yield %t : i1
    }
    return %r : i1
  }

  // IGMP message from 198.51.100.1 to dst4 through igmp_input: type,
  // Max Resp Code, group, then (len >= 12) QRV, QQIC and the n <= 2
  // sources s1, s2.
  func.func private @igmp(%len: i64, %type: i64, %mrc: i64, %g4: i64, %dst: i64, %qrv: i64, %qqic: i64, %n: i64, %s1: i64, %s2: i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c12 = arith.constant 12 : i64
    %c20 = arith.constant 20 : i64
    %src = arith.constant 3325256705 : i64
    %tot = arith.addi %len, %c20 : i64
    %pf:2 = func.call @frame(%tot) : (i64) -> (!llvm.ptr, !llvm.ptr)
    func.call @ip4h(%pf#1, %tot, %c2, %src, %dst) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %m = llvm.getelementptr %pf#1[20] : (!llvm.ptr) -> !llvm.ptr, i8
    %t8 = arith.trunci %type : i64 to i8
    llvm.store %t8, %m : i8, !llvm.ptr
    %m1 = llvm.getelementptr %m[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %r8 = arith.trunci %mrc : i64 to i8
    llvm.store %r8, %m1 : i8, !llvm.ptr
    %m4 = llvm.getelementptr %m[4] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be32_st(%m4, %g4) : (!llvm.ptr, i64) -> ()
    %v3 = arith.cmpi uge, %len, %c12 : i64
    scf.if %v3 {
      %m8 = llvm.getelementptr %m[8] : (!llvm.ptr) -> !llvm.ptr, i8
      %q8 = arith.trunci %qrv : i64 to i8
      llvm.store %q8, %m8 : i8, !llvm.ptr
      %m9 = llvm.getelementptr %m[9] : (!llvm.ptr) -> !llvm.ptr, i8
      %qq8 = arith.trunci %qqic : i64 to i8
      llvm.store %qq8, %m9 : i8, !llvm.ptr
      %m10 = llvm.getelementptr %m[10] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be16_st(%m10, %n) : (!llvm.ptr, i64) -> ()
      %m12 = llvm.getelementptr %m[12] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be32_st(%m12, %s1) : (!llvm.ptr, i64) -> ()
      %m16 = llvm.getelementptr %m[16] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be32_st(%m16, %s2) : (!llvm.ptr, i64) -> ()
    }
    %s = llvm.call @inet_csum_add(%c0, %m, %len) : (i64, !llvm.ptr, i64) -> i64
    %ck = llvm.call @inet_csum_fold(%s) : (i64) -> i64
    %m2 = llvm.getelementptr %m[2] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%m2, %ck) : (!llvm.ptr, i64) -> ()
    layout.store %c0, %pf#0, @pkt::@l3_off : i64, !llvm.ptr
    layout.store %c20, %pf#0, @pkt::@l4_off : i64, !llvm.ptr
    layout.store %c2, %pf#0, @pkt::@proto : i64, !llvm.ptr
    layout.store %len, %pf#0, @pkt::@l4_len : i64, !llvm.ptr
    llvm.call @igmp_input(%pf#0) : (!llvm.ptr) -> ()
    return
  }

  // MLD Query from fe80::1 to ff02::1 through icmp6_input: len 24
  // (MLDv1) or 28 (MLDv2, QRV, QQIC, no sources); Maximum Response Code
  // mrc ms, multicast address g16 or null (general).
  func.func private @mldq(%len: i64, %mrc: i64, %g: !llvm.ptr, %qrv: i64, %qqic: i64) {
    %c0 = arith.constant 0 : i64
    %c9 = arith.constant 9 : i64
    %c40 = arith.constant 40 : i64
    %c58 = arith.constant 58 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tot = arith.addi %len, %c40 : i64
    %pf:2 = func.call @frame(%tot) : (i64) -> (!llvm.ptr, !llvm.ptr)
    %ver = arith.constant 96 : i8
    llvm.store %ver, %pf#1 : i8, !llvm.ptr
    %h4 = llvm.getelementptr %pf#1[4] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%h4, %len) : (!llvm.ptr, i64) -> ()
    %h6 = llvm.getelementptr %pf#1[6] : (!llvm.ptr) -> !llvm.ptr, i8
    %nh = arith.constant 58 : i8
    llvm.store %nh, %h6 : i8, !llvm.ptr
    %h7 = llvm.getelementptr %pf#1[7] : (!llvm.ptr) -> !llvm.ptr, i8
    %hl = arith.constant 1 : i8
    llvm.store %hl, %h7 : i8, !llvm.ptr
    %h8 = llvm.getelementptr %pf#1[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %ll = llvm.mlir.addressof @ll6 : !llvm.ptr
    llvm.call @ipa_copy(%h8, %ll) : (!llvm.ptr, !llvm.ptr) -> ()
    %h24 = llvm.getelementptr %pf#1[24] : (!llvm.ptr) -> !llvm.ptr, i8
    %an = llvm.mlir.addressof @allnodes : !llvm.ptr
    llvm.call @ipa_copy(%h24, %an) : (!llvm.ptr, !llvm.ptr) -> ()
    %m = llvm.getelementptr %pf#1[40] : (!llvm.ptr) -> !llvm.ptr, i8
    %t = arith.constant -126 : i8
    llvm.store %t, %m : i8, !llvm.ptr
    %m4 = llvm.getelementptr %m[4] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%m4, %mrc) : (!llvm.ptr, i64) -> ()
    %hasg = llvm.icmp "ne" %g, %null : !llvm.ptr
    scf.if %hasg {
      %m8 = llvm.getelementptr %m[8] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @ipa_copy(%m8, %g) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    %c28 = arith.constant 28 : i64
    %v2 = arith.cmpi uge, %len, %c28 : i64
    scf.if %v2 {
      %m24 = llvm.getelementptr %m[24] : (!llvm.ptr) -> !llvm.ptr, i8
      %q8 = arith.trunci %qrv : i64 to i8
      llvm.store %q8, %m24 : i8, !llvm.ptr
      %m25 = llvm.getelementptr %m[25] : (!llvm.ptr) -> !llvm.ptr, i8
      %qq8 = arith.trunci %qqic : i64 to i8
      llvm.store %qq8, %m25 : i8, !llvm.ptr
    }
    layout.store %c0, %pf#0, @pkt::@l3_off : i64, !llvm.ptr
    layout.store %c40, %pf#0, @pkt::@l4_off : i64, !llvm.ptr
    layout.store %c58, %pf#0, @pkt::@proto : i64, !llvm.ptr
    layout.store %c9, %pf#0, @pkt::@flags : i64, !llvm.ptr
    layout.store %len, %pf#0, @pkt::@l4_len : i64, !llvm.ptr
    llvm.call @icmp6_input(%pf#0) : (!llvm.ptr) -> ()
    return
  }

  //===-- tests -------------------------------------------------------===//

  func.func @test_mcast_udp_delivery() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c23 = arith.constant 23 : i64
    %false = arith.constant false
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %port = arith.constant 47001 : i64
    %port6 = arith.constant 47002 : i64
    %g4 = arith.constant 4010149639 : i64
    %g4b = arith.constant 4010149640 : i64
    %allsys = arith.constant 3758096385 : i64
    %bcast = arith.constant 4294967295 : i64
    %s0 = arith.constant 3325256734 : i64
    %s1 = arith.constant 3325256735 : i64
    %eagain = arith.constant -11 : i64
    %einval = arith.constant -22 : i64
    %einuse = arith.constant -98 : i64
    %enotavail = arith.constant -99 : i64
    %g = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    llvm.call @ipa_set4(%g, %g4) : (!llvm.ptr, i64) -> ()
    %src1 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    llvm.call @ipa_set4(%src1, %s1) : (!llvm.ptr, i64) -> ()
    %uni = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    llvm.call @ipa_set4(%uni, %s0) : (!llvm.ptr, i64) -> ()
    %a = llvm.call @udp_open() : () -> !llvm.ptr
    %b = llvm.call @udp_open() : () -> !llvm.ptr
    %c = llvm.call @udp_open() : () -> !llvm.ptr
    %d = llvm.call @udp_open() : () -> !llvm.ptr
    llvm.call @udp_set_reuse(%a, %c1) : (!llvm.ptr, i64) -> ()
    llvm.call @udp_set_reuse(%b, %c1) : (!llvm.ptr, i64) -> ()
    llvm.call @udp_set_reuse(%c, %c1) : (!llvm.ptr, i64) -> ()
    %ba = llvm.call @udp_bind(%a, %null, %port) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %bb = llvm.call @udp_bind(%b, %null, %port) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %bc = llvm.call @udp_bind(%c, %null, %port) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %bd = llvm.call @udp_bind(%d, %null, %port) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %b3 = arith.ori %ba, %bb : i64
    %b4 = arith.ori %b3, %bc : i64
    %r1 = func.call @t_expect_eq(%c0, %b4, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %r2 = func.call @t_expect_eq(%r1, %bd, %einuse, %c2) : (i64, i64, i64, i64) -> i64
    llvm.call @udp_close(%d) : (!llvm.ptr) -> ()
    %ja = llvm.call @udp_join_group(%a, %g, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %jc = llvm.call @udp_join_group(%c, %g, %src1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %jab = arith.ori %ja, %jc : i64
    %r3 = func.call @t_expect_eq(%r2, %jab, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %jdup = llvm.call @udp_join_group(%a, %g, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %r4 = func.call @t_expect_eq(%r3, %jdup, %einuse, %c4) : (i64, i64, i64, i64) -> i64
    %jmix = llvm.call @udp_join_group(%a, %g, %src1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %r5 = func.call @t_expect_eq(%r4, %jmix, %einval, %c5) : (i64, i64, i64, i64) -> i64
    %juni = llvm.call @udp_join_group(%b, %uni, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %r6 = func.call @t_expect_eq(%r5, %juni, %einval, %c6) : (i64, i64, i64, i64) -> i64
    // From another source: the any-source member only.
    func.call @udp4(%s0, %g4, %port) : (i64, i64, i64) -> ()
    %x1 = func.call @rx(%a) : (!llvm.ptr) -> i64
    %x2 = func.call @rx(%b) : (!llvm.ptr) -> i64
    %x3 = func.call @rx(%c) : (!llvm.ptr) -> i64
    %r7 = func.call @t_expect_eq(%r6, %x1, %c8, %c7) : (i64, i64, i64, i64) -> i64
    %c9 = arith.constant 9 : i64
    %r8 = func.call @t_expect_eq(%r7, %x2, %eagain, %c8) : (i64, i64, i64, i64) -> i64
    %r9 = func.call @t_expect_eq(%r8, %x3, %eagain, %c9) : (i64, i64, i64, i64) -> i64
    // From the included source: both members.
    func.call @udp4(%s1, %g4, %port) : (i64, i64, i64) -> ()
    %y1 = func.call @rx(%a) : (!llvm.ptr) -> i64
    %y2 = func.call @rx(%b) : (!llvm.ptr) -> i64
    %y3 = func.call @rx(%c) : (!llvm.ptr) -> i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %r10 = func.call @t_expect_eq(%r9, %y1, %c8, %c10) : (i64, i64, i64, i64) -> i64
    %r11 = func.call @t_expect_eq(%r10, %y2, %eagain, %c11) : (i64, i64, i64, i64) -> i64
    %r12 = func.call @t_expect_eq(%r11, %y3, %c8, %c12) : (i64, i64, i64, i64) -> i64
    // All-systems and broadcast: every socket.
    func.call @udp4(%s0, %allsys, %port) : (i64, i64, i64) -> ()
    func.call @udp4(%s0, %bcast, %port) : (i64, i64, i64) -> ()
    %z1 = func.call @rx(%a) : (!llvm.ptr) -> i64
    %z2 = func.call @rx(%b) : (!llvm.ptr) -> i64
    %z3 = func.call @rx(%c) : (!llvm.ptr) -> i64
    %w1 = func.call @rx(%a) : (!llvm.ptr) -> i64
    %w2 = func.call @rx(%b) : (!llvm.ptr) -> i64
    %w3 = func.call @rx(%c) : (!llvm.ptr) -> i64
    %e1 = arith.addi %z1, %z2 : i64
    %e2 = arith.addi %e1, %z3 : i64
    %e3 = arith.addi %e2, %w1 : i64
    %e4 = arith.addi %e3, %w2 : i64
    %e5 = arith.addi %e4, %w3 : i64
    %c13 = arith.constant 13 : i64
    %c48 = arith.constant 48 : i64
    %r13 = func.call @t_expect_eq(%r12, %e5, %c48, %c13) : (i64, i64, i64, i64) -> i64
    // Leaving: nothing for a any more (and c filters the source).
    %la = llvm.call @udp_leave_group(%a, %g, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %la2 = llvm.call @udp_leave_group(%a, %g, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %r14 = func.call @t_expect_eq(%r13, %la, %c0, %c14) : (i64, i64, i64, i64) -> i64
    %r15 = func.call @t_expect_eq(%r14, %la2, %enotavail, %c15) : (i64, i64, i64, i64) -> i64
    func.call @udp4(%s0, %g4, %port) : (i64, i64, i64) -> ()
    %v1 = func.call @rx(%a) : (!llvm.ptr) -> i64
    %v3 = func.call @rx(%c) : (!llvm.ptr) -> i64
    %v13 = arith.addi %v1, %v3 : i64
    %m22 = arith.constant -22 : i64
    %c16 = arith.constant 16 : i64
    %r16 = func.call @t_expect_eq(%r15, %v13, %m22, %c16) : (i64, i64, i64, i64) -> i64
    // The IPv4 receive filter: a group nobody joined is not for us.
    %n0 = llvm.call @ip4_stat(%c2) : (i64) -> i64
    func.call @eth4(%g4b, %port) : (i64, i64) -> ()
    %n1 = llvm.call @ip4_stat(%c2) : (i64) -> i64
    func.call @eth4(%g4, %port) : (i64, i64) -> ()
    %n2 = llvm.call @ip4_stat(%c2) : (i64) -> i64
    %dn1 = arith.subi %n1, %n0 : i64
    %dn2 = arith.subi %n2, %n1 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %r17 = func.call @t_expect_eq(%r16, %dn1, %c1, %c17) : (i64, i64, i64, i64) -> i64
    %r18 = func.call @t_expect_eq(%r17, %dn2, %c0, %c18) : (i64, i64, i64, i64) -> i64
    // Closing the last member leaves the group.
    %j1 = llvm.call @mc_joined(%g) : (!llvm.ptr) -> i1
    llvm.call @udp_close(%c) : (!llvm.ptr) -> ()
    %j2 = llvm.call @mc_joined(%g) : (!llvm.ptr) -> i1
    %nj2 = arith.xori %j2, %true : i1
    %jj = arith.andi %j1, %nj2 : i1
    %c19 = arith.constant 19 : i64
    %r19 = func.call @t_expect(%r18, %jj, %c19) : (i64, i1, i64) -> i64
    llvm.call @udp_close(%a) : (!llvm.ptr) -> ()
    llvm.call @udp_close(%b) : (!llvm.ptr) -> ()
    // IPv6.
    %e = llvm.call @udp_open() : () -> !llvm.ptr
    %be = llvm.call @udp_bind(%e, %null, %port6) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ga = llvm.mlir.addressof @g6a : !llvm.ptr
    %gb = llvm.mlir.addressof @g6b : !llvm.ptr
    %je = llvm.call @udp_join_group(%e, %ga, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %bje = arith.ori %be, %je : i64
    %c20 = arith.constant 20 : i64
    %r20 = func.call @t_expect_eq(%r19, %bje, %c0, %c20) : (i64, i64, i64, i64) -> i64
    %k0 = func.call @udp6(%ga, %port6, %false) : (!llvm.ptr, i64, i1) -> i1
    %u1 = func.call @rx(%e) : (!llvm.ptr) -> i64
    %c21 = arith.constant 21 : i64
    %r21 = func.call @t_expect_eq(%r20, %u1, %c8, %c21) : (i64, i64, i64, i64) -> i64
    %s23a = llvm.call @ip6_stat(%c23) : (i64) -> i64
    %kb = func.call @udp6(%gb, %port6, %true) : (!llvm.ptr, i64, i1) -> i1
    %s23b = llvm.call @ip6_stat(%c23) : (i64) -> i64
    %ka = func.call @udp6(%ga, %port6, %true) : (!llvm.ptr, i64, i1) -> i1
    %s23c = llvm.call @ip6_stat(%c23) : (i64) -> i64
    %d23a = arith.subi %s23b, %s23a : i64
    %d23b = arith.subi %s23c, %s23b : i64
    %nkb = arith.xori %kb, %true : i1
    %f1 = arith.cmpi eq, %d23a, %c1 : i64
    %f2 = arith.cmpi eq, %d23b, %c0 : i64
    %f3 = arith.andi %nkb, %ka : i1
    %f4 = arith.andi %f1, %f2 : i1
    %f5 = arith.andi %f3, %f4 : i1
    %c22 = arith.constant 22 : i64
    %r22 = func.call @t_expect(%r21, %f5, %c22) : (i64, i1, i64) -> i64
    llvm.call @udp_close(%e) : (!llvm.ptr) -> ()
    return %r22 : i64
  }

  func.func @test_igmp_states() -> i64 attributes {test.cases = "base", test.timeout_ms = 30000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c22 = arith.constant 22 : i64
    %c125 = arith.constant 125 : i64
    %c200 = arith.constant 200 : i64
    %c1500 = arith.constant 1500 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %port = arith.constant 47010 : i64
    %g4 = arith.constant 4010346761 : i64
    %allsys = arith.constant 3758096385 : i64
    %s1v = arith.constant 3325256735 : i64
    %s7v = arith.constant 3325256743 : i64
    %q17 = arith.constant 17 : i64
    %g = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    llvm.call @ipa_set4(%g, %g4) : (!llvm.ptr, i64) -> ()
    %src1 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    llvm.call @ipa_set4(%src1, %s1v) : (!llvm.ptr, i64) -> ()
    // Retransmissions of earlier tests' reports finish first.
    %settle = arith.constant 2500 : i64
    func.call @ms(%settle) : (i64) -> ()
    %s = llvm.call @udp_open() : () -> !llvm.ptr
    %t = llvm.call @udp_open() : () -> !llvm.ptr
    llvm.call @udp_set_reuse(%s, %c1) : (!llvm.ptr, i64) -> ()
    llvm.call @udp_set_reuse(%t, %c1) : (!llvm.ptr, i64) -> ()
    %bs = llvm.call @udp_bind(%s, %null, %port) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %bt = llvm.call @udp_bind(%t, %null, %port) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    // Any-source join: TO_EX({}) at once, then once more.
    %ex0 = llvm.call @mc_stat(%c14) : (i64) -> i64
    %rp0 = llvm.call @mc_stat(%c4) : (i64) -> i64
    %j = llvm.call @udp_join_group(%s, %g, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %jj = arith.ori %j, %bs : i64
    %jt = arith.ori %jj, %bt : i64
    %r1 = func.call @t_expect_eq(%c0, %jt, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %d1 = func.call @wait_delta(%c14, %ex0, %c1, %c200) : (i64, i64, i64, i64) -> i64
    %r2 = func.call @t_expect_eq(%r1, %d1, %c1, %c2) : (i64, i64, i64, i64) -> i64
    %m:2 = func.call @group(%g) : (!llvm.ptr) -> (i64, i64)
    %r3 = func.call @t_expect_eq(%r2, %m#0, %c2, %c3) : (i64, i64, i64, i64) -> i64
    %d2 = func.call @wait_delta(%c14, %ex0, %c2, %c1500) : (i64, i64, i64, i64) -> i64
    %r4 = func.call @t_expect_eq(%r3, %d2, %c2, %c4) : (i64, i64, i64, i64) -> i64
    // A record is counted (stat 14) when the membership task appends it to
    // the Report, the Report (stat 4) only after that task has built and
    // handed it to IP output in the same round, so it is waited for too.
    %drp = func.call @wait_delta(%c4, %rp0, %c2, %c1500) : (i64, i64, i64, i64) -> i64
    %two = arith.cmpi sge, %drp, %c2 : i64
    %r5 = func.call @t_expect(%r4, %two, %c5) : (i64, i1, i64) -> i64
    // General Query (Max Resp Code 5: 0.5 s): IS_EX({}).
    %is0 = llvm.call @mc_stat(%c12) : (i64) -> i64
    func.call @igmp(%c12, %q17, %c5, %c0, %allsys, %c2, %c125, %c0, %c0, %c0) : (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    %d3 = func.call @wait_delta(%c12, %is0, %c1, %c1500) : (i64, i64, i64, i64) -> i64
    %r6 = func.call @t_expect_eq(%r5, %d3, %c1, %c6) : (i64, i64, i64, i64) -> i64
    // Group-and-source query in EXCLUDE {} mode: IS_IN(queried).
    %in0 = llvm.call @mc_stat(%c11) : (i64) -> i64
    func.call @igmp(%c16, %q17, %c5, %g4, %g4, %c2, %c125, %c1, %s7v, %c0) : (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    %d4 = func.call @wait_delta(%c11, %in0, %c1, %c1500) : (i64, i64, i64, i64) -> i64
    %r7 = func.call @t_expect_eq(%r6, %d4, %c1, %c7) : (i64, i64, i64, i64) -> i64
    // A General Query to the group address is not one (RFC 3376 §4.1.12).
    %q0 = llvm.call @mc_stat(%c2) : (i64) -> i64
    func.call @igmp(%c12, %q17, %c5, %c0, %g4, %c2, %c125, %c0, %c0, %c0) : (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    %q1 = llvm.call @mc_stat(%c2) : (i64) -> i64
    %r8 = func.call @t_expect_eq(%r7, %q1, %q0, %c8) : (i64, i64, i64, i64) -> i64
    // A source join keeps EXCLUDE {}; the any-source leave then turns it
    // into INCLUDE {S1} (TO_IN), the source leave into INCLUDE {} (BLOCK).
    %js = llvm.call @udp_join_group(%t, %g, %src1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %c9 = arith.constant 9 : i64
    %r9 = func.call @t_expect_eq(%r8, %js, %c0, %c9) : (i64, i64, i64, i64) -> i64
    %ti0 = llvm.call @mc_stat(%c13) : (i64) -> i64
    %l1 = llvm.call @udp_leave_group(%s, %g, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %d5 = func.call @wait_delta(%c13, %ti0, %c1, %c200) : (i64, i64, i64, i64) -> i64
    %c10 = arith.constant 10 : i64
    %r10 = func.call @t_expect_eq(%r9, %d5, %c1, %c10) : (i64, i64, i64, i64) -> i64
    %m2:2 = func.call @group(%g) : (!llvm.ptr) -> (i64, i64)
    %inc1 = arith.cmpi eq, %m2#0, %c1 : i64
    %ns1 = arith.cmpi eq, %m2#1, %c1 : i64
    %ok11 = arith.andi %inc1, %ns1 : i1
    %r11 = func.call @t_expect(%r10, %ok11, %c11) : (i64, i1, i64) -> i64
    // Once TO_IN's retransmission is out (a pending mode change would
    // absorb the source change), the source leave is reported as BLOCK.
    func.call @ms(%c1500) : (i64) -> ()
    %bl0 = llvm.call @mc_stat(%c16) : (i64) -> i64
    %l2 = llvm.call @udp_leave_group(%t, %g, %src1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %d6 = func.call @wait_delta(%c16, %bl0, %c1, %c200) : (i64, i64, i64, i64) -> i64
    %r12 = func.call @t_expect_eq(%r11, %d6, %c1, %c12) : (i64, i64, i64, i64) -> i64
    %jl = llvm.call @mc_joined(%g) : (!llvm.ptr) -> i1
    %true = arith.constant true
    %njl = arith.xori %jl, %true : i1
    %r13 = func.call @t_expect(%r12, %njl, %c13) : (i64, i1, i64) -> i64
    // IGMPv2 compatibility.  A v3 query with QRV 1, QQIC 1 s and Max Resp
    // Code 1 (0.1 s) shortens the Older Version Querier Present timeout
    // to 1.1 s; then a v2 General Query (Max Resp Time 1 s).
    func.call @ms(%c200) : (i64) -> ()
    func.call @igmp(%c12, %q17, %c1, %c0, %allsys, %c1, %c1, %c0, %c0, %c0) : (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    %jv = llvm.call @udp_join_group(%s, %g, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    func.call @ms(%c200) : (i64) -> ()
    %v2r0 = llvm.call @mc_stat(%c6) : (i64) -> i64
    %ten = arith.constant 10 : i64
    func.call @igmp(%c8, %q17, %ten, %c0, %allsys, %c0, %c0, %c0, %c0, %c0) : (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    %d7 = func.call @wait_delta(%c6, %v2r0, %c1, %c1500) : (i64, i64, i64, i64) -> i64
    %r14 = func.call @t_expect_eq(%r13, %d7, %c1, %c14) : (i64, i64, i64, i64) -> i64
    // Another host's v2 report suppresses our answer to the next query.
    %sp0 = llvm.call @mc_stat(%c17) : (i64) -> i64
    %v2r1 = llvm.call @mc_stat(%c6) : (i64) -> i64
    func.call @igmp(%c8, %q17, %ten, %c0, %allsys, %c0, %c0, %c0, %c0, %c0) : (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    func.call @igmp(%c8, %c22, %c0, %g4, %g4, %c0, %c0, %c0, %c0, %c0) : (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    %sp1 = llvm.call @mc_stat(%c17) : (i64) -> i64
    %dsp = arith.subi %sp1, %sp0 : i64
    %c15 = arith.constant 15 : i64
    %r15 = func.call @t_expect_eq(%r14, %dsp, %c1, %c15) : (i64, i64, i64, i64) -> i64
    %c1100 = arith.constant 1100 : i64
    func.call @ms(%c1100) : (i64) -> ()
    %v2r2 = llvm.call @mc_stat(%c6) : (i64) -> i64
    %r16 = func.call @t_expect_eq(%r15, %v2r2, %v2r1, %c16) : (i64, i64, i64, i64) -> i64
    // The last leave in v2 mode: Leave Group (refresh the v2 querier
    // first, the wait above let its timer run low).
    func.call @igmp(%c8, %q17, %ten, %c0, %allsys, %c0, %c0, %c0, %c0, %c0) : (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    %lv0 = llvm.call @mc_stat(%c7) : (i64) -> i64
    %l3 = llvm.call @udp_leave_group(%s, %g, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %d8 = func.call @wait_delta(%c7, %lv0, %c1, %c200) : (i64, i64, i64, i64) -> i64
    %r17 = func.call @t_expect_eq(%r16, %d8, %c1, %c17) : (i64, i64, i64, i64) -> i64
    // After the timeout the next join is reported with IGMPv3 again.
    %c1300 = arith.constant 1300 : i64
    func.call @ms(%c1300) : (i64) -> ()
    %ex1 = llvm.call @mc_stat(%c14) : (i64) -> i64
    %jw = llvm.call @udp_join_group(%s, %g, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %d9 = func.call @wait_delta(%c14, %ex1, %c1, %c200) : (i64, i64, i64, i64) -> i64
    %c18 = arith.constant 18 : i64
    %r18 = func.call @t_expect_eq(%r17, %d9, %c1, %c18) : (i64, i64, i64, i64) -> i64
    llvm.call @udp_close(%s) : (!llvm.ptr) -> ()
    llvm.call @udp_close(%t) : (!llvm.ptr) -> ()
    // Back to the defaults (QRV 2, QQIC 125 s, Max Resp Code 100: 10 s).
    %c100 = arith.constant 100 : i64
    func.call @igmp(%c12, %q17, %c100, %c0, %allsys, %c2, %c125, %c0, %c0, %c0) : (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    return %r18 : i64
  }

  func.func @test_mld_app_group() -> i64 attributes {test.cases = "base", test.timeout_ms = 30000 : i64} {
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
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c24 = arith.constant 24 : i64
    %c28 = arith.constant 28 : i64
    %c125 = arith.constant 125 : i64
    %c200 = arith.constant 200 : i64
    %c1500 = arith.constant 1500 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %port = arith.constant 47020 : i64
    %g = llvm.mlir.addressof @g6c : !llvm.ptr
    %settle = arith.constant 2500 : i64
    func.call @ms(%settle) : (i64) -> ()
    %s = llvm.call @udp_open() : () -> !llvm.ptr
    %b = llvm.call @udp_bind(%s, %null, %port) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ex0 = llvm.call @mc_stat(%c14) : (i64) -> i64
    %rp0 = llvm.call @mc_stat(%c5) : (i64) -> i64
    %j = llvm.call @udp_join_group(%s, %g, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %jb = arith.ori %j, %b : i64
    %r1 = func.call @t_expect_eq(%c0, %jb, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %d1 = func.call @wait_delta(%c14, %ex0, %c1, %c200) : (i64, i64, i64, i64) -> i64
    %r2 = func.call @t_expect_eq(%r1, %d1, %c1, %c2) : (i64, i64, i64, i64) -> i64
    %d1b = func.call @wait_delta(%c5, %rp0, %c1, %c200) : (i64, i64, i64, i64) -> i64
    %r3 = func.call @t_expect_eq(%r2, %d1b, %c1, %c3) : (i64, i64, i64, i64) -> i64
    %m:2 = func.call @group(%g) : (!llvm.ptr) -> (i64, i64)
    %r4 = func.call @t_expect_eq(%r3, %m#0, %c2, %c4) : (i64, i64, i64, i64) -> i64
    // Let the retransmission pass, then a General Query (500 ms):
    // IS_EX({}).
    func.call @ms(%c1500) : (i64) -> ()
    %is0 = llvm.call @mc_stat(%c12) : (i64) -> i64
    %mrc = arith.constant 500 : i64
    func.call @mldq(%c28, %mrc, %null, %c2, %c125) : (i64, i64, !llvm.ptr, i64, i64) -> ()
    %d2 = func.call @wait_delta(%c12, %is0, %c1, %c1500) : (i64, i64, i64, i64) -> i64
    %r5 = func.call @t_expect_eq(%r4, %d2, %c1, %c5) : (i64, i64, i64, i64) -> i64
    // MLDv1 compatibility, with QRV 1 / QQIC 1 s / 100 ms first so the
    // Older Version Querier Present timeout is 1.1 s.
    %c100 = arith.constant 100 : i64
    func.call @mldq(%c28, %c100, %null, %c1, %c1) : (i64, i64, !llvm.ptr, i64, i64) -> ()
    func.call @ms(%c200) : (i64) -> ()
    %v1r0 = llvm.call @mc_stat(%c8) : (i64) -> i64
    %c1000 = arith.constant 1000 : i64
    func.call @mldq(%c24, %c1000, %null, %c0, %c0) : (i64, i64, !llvm.ptr, i64, i64) -> ()
    %d3 = func.call @wait_delta(%c8, %v1r0, %c1, %c1500) : (i64, i64, i64, i64) -> i64
    %r6 = func.call @t_expect_eq(%r5, %d3, %c1, %c6) : (i64, i64, i64, i64) -> i64
    %dn0 = llvm.call @mc_stat(%c9) : (i64) -> i64
    %l1 = llvm.call @udp_leave_group(%s, %g, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %d4 = func.call @wait_delta(%c9, %dn0, %c1, %c200) : (i64, i64, i64, i64) -> i64
    %r7 = func.call @t_expect_eq(%r6, %d4, %c1, %c7) : (i64, i64, i64, i64) -> i64
    // Back in MLDv2 mode after the timeout: join and leave again, TO_IN.
    %c1300 = arith.constant 1300 : i64
    func.call @ms(%c1300) : (i64) -> ()
    %j2 = llvm.call @udp_join_group(%s, %g, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %ti0 = llvm.call @mc_stat(%c13) : (i64) -> i64
    %l2 = llvm.call @udp_leave_group(%s, %g, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %d5 = func.call @wait_delta(%c13, %ti0, %c1, %c200) : (i64, i64, i64, i64) -> i64
    %r8 = func.call @t_expect_eq(%r7, %d5, %c1, %c8) : (i64, i64, i64, i64) -> i64
    llvm.call @udp_close(%s) : (!llvm.ptr) -> ()
    %c10000 = arith.constant 10000 : i64
    func.call @mldq(%c28, %c10000, %null, %c2, %c125) : (i64, i64, !llvm.ptr, i64, i64) -> ()
    return %r8 : i64
  }

  // buf (n bytes) starts with the 8-byte prefix p.
  func.func private @starts(%buf: !llvm.ptr, %n: i64, %p: !llvm.ptr) -> i1 {
    %c8 = arith.constant 8 : i64
    %z = arith.constant 0 : i32
    %long = arith.cmpi sge, %n, %c8 : i64
    %r = scf.if %long -> (i1) {
      %c = llvm.call @memcmp(%buf, %p, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %e = arith.cmpi eq, %c, %z : i32
      scf.yield %e : i1
    } else {
      %false = arith.constant false
      scf.yield %false : i1
    }
    return %r : i1
  }

  // A connected socket to dst16:port sends a byte until a receive returns
  // something other than -ETIMEDOUT (at most 5 tries, 1 s apart); that
  // result.
  func.func private @refused(%dst: !llvm.ptr, %port: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c16 = arith.constant 16 : i64
    %etime = arith.constant -110 : i64
    %sec = arith.constant 1000000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %s = llvm.call @udp_open() : () -> !llvm.ptr
    %cn = llvm.call @udp_connect(%s, %dst, %port) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %r = scf.for %i = %c0 to %c5 step %c1 iter_args(%res = %etime) -> (i64) : i64 {
      %again = arith.cmpi eq, %res, %etime : i64
      %x = scf.if %again -> (i64) {
        %w = llvm.call @udp_sendto(%s, %null, %c0, %buf, %c1) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %y = llvm.call @udp_recvfrom(%s, %buf, %c16, %null, %null, %sec) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %res : i64
      }
      scf.yield %x : i64
    }
    llvm.call @udp_close(%s) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_mcast_host() -> i64 attributes {test.cases = "mcast", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c64 = arith.constant 64 : i64
    %c90 = arith.constant 90 : i64
    %c91 = arith.constant 91 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %erefused = arith.constant -111 : i64
    %t20 = arith.constant 20000000000 : i64
    %host6 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %np = llvm.call @net_pairs() : () -> i64
    %dev = arith.cmpi ne, %np, %c0 : i64
    %up = scf.if %dev -> (i1) {
      %w = llvm.call @dhcp_wait(%t20) : (i64) -> i64
      %g = llvm.call @t_gateway6(%host6, %t20) : (!llvm.ptr, i64) -> i64
      %o = arith.ori %w, %g : i64
      %ok = arith.cmpi eq, %o, %c0 : i64
      scf.yield %ok : i1
    } else {
      scf.yield %false : i1
    }
    %r = scf.if %up -> (i64) {
      %kmc = llvm.mlir.addressof @k_mc : !llvm.ptr
      %port = llvm.call @t_port(%kmc, %c2) : (!llvm.ptr, i64) -> i64
      %kre = llvm.mlir.addressof @k_refuse : !llvm.ptr
      %rport = llvm.call @t_port(%kre, %c6) : (!llvm.ptr, i64) -> i64
      %g4 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
      %g4v = arith.constant 4009820675 : i64
      llvm.call @ipa_set4(%g4, %g4v) : (!llvm.ptr, i64) -> ()
      %g6 = llvm.mlir.addressof @hgrp6 : !llvm.ptr
      %iq0 = llvm.call @mc_stat(%c2) : (i64) -> i64
      %mq0 = llvm.call @mc_stat(%c3) : (i64) -> i64
      %u = llvm.call @udp_open() : () -> !llvm.ptr
      %b = llvm.call @udp_bind(%u, %null, %port) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %j4 = llvm.call @udp_join_group(%u, %g4, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %j6 = llvm.call @udp_join_group(%u, %g6, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %j0 = arith.ori %b, %j4 : i64
      %j = arith.ori %j0, %j6 : i64
      %jok = arith.cmpi eq, %j, %c0 : i64
      %x = scf.if %jok -> (i64) {
        %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
        %from = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
        %pv4 = llvm.mlir.addressof @p_v4 : !llvm.ptr
        %pv6 = llvm.mlir.addressof @p_v6 : !llvm.ptr
        %pot = llvm.mlir.addressof @p_other : !llvm.ptr
        %t0 = llvm.call @monotonic_ns() : () -> i64
        %dl = arith.addi %t0, %t20 : i64
        // (v4 seen, v6 seen, other seen, done)
        %got:4 = scf.while (%a4 = %false, %a6 = %false, %ao = %false, %d = %false) : (i1, i1, i1, i1) -> (i1, i1, i1, i1) {
          %go = arith.xori %d, %true : i1
          scf.condition(%go) %a4, %a6, %ao, %d : i1, i1, i1, i1
        } do {
        ^bb0(%a4: i1, %a6: i1, %ao: i1, %d: i1):
          %now = llvm.call @monotonic_ns() : () -> i64
          %rem = arith.subi %dl, %now : i64
          %late = arith.cmpi sle, %rem, %c0 : i64
          %n = scf.if %late -> (i64) {
            %e = arith.constant -110 : i64
            scf.yield %e : i64
          } else {
            %y = llvm.call @udp_recvfrom(%u, %buf, %c64, %from, %null, %rem) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
            scf.yield %y : i64
          }
          %v4 = llvm.call @ipa_is4(%from) : (!llvm.ptr) -> i1
          %s4 = func.call @starts(%buf, %n, %pv4) : (!llvm.ptr, i64, !llvm.ptr) -> i1
          %s6 = func.call @starts(%buf, %n, %pv6) : (!llvm.ptr, i64, !llvm.ptr) -> i1
          %so = func.call @starts(%buf, %n, %pot) : (!llvm.ptr, i64, !llvm.ptr) -> i1
          %nv6 = arith.xori %v4, %true : i1
          %h4 = arith.andi %s4, %v4 : i1
          %h6 = arith.andi %s6, %nv6 : i1
          %b4 = arith.ori %a4, %h4 : i1
          %b6 = arith.ori %a6, %h6 : i1
          %bo = arith.ori %ao, %so : i1
          %both = arith.andi %b4, %b6 : i1
          %err = arith.cmpi slt, %n, %c0 : i64
          %stop = arith.ori %both, %err : i1
          scf.yield %b4, %b6, %bo, %stop : i1, i1, i1, i1
        }
        %r1 = func.call @t_expect(%c0, %got#0, %c1) : (i64, i1, i64) -> i64
        %r2 = func.call @t_expect(%r1, %got#1, %c2) : (i64, i1, i64) -> i64
        %nother = arith.xori %got#2, %true : i1
        %r3 = func.call @t_expect(%r2, %nother, %c3) : (i64, i1, i64) -> i64
        %mf = llvm.call @mc_stat(%c18) : (i64) -> i64
        %filt = arith.cmpi sgt, %mf, %c0 : i64
        %r4 = func.call @t_expect(%r3, %filt, %c4) : (i64, i1, i64) -> i64
        // ICMP / ICMPv6 Port Unreachable from Linux.
        %gw = llvm.call @t_gateway4() : () -> i64
        %h4a = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
        llvm.call @ipa_set4(%h4a, %gw) : (!llvm.ptr, i64) -> ()
        %e4 = func.call @refused(%h4a, %rport) : (!llvm.ptr, i64) -> i64
        %r5 = func.call @t_expect_eq(%r4, %e4, %erefused, %c5) : (i64, i64, i64, i64) -> i64
        %e6 = func.call @refused(%host6, %rport) : (!llvm.ptr, i64) -> i64
        %r6 = func.call @t_expect_eq(%r5, %e6, %erefused, %c6) : (i64, i64, i64, i64) -> i64
        // Stay joined until the relay's IGMP and MLD General Queries came
        // and their answers (Max Resp 1 s) went out.
        %wq = arith.constant 10000 : i64
        %d2 = func.call @wait_delta(%c2, %iq0, %c1, %wq) : (i64, i64, i64, i64) -> i64
        %d3 = func.call @wait_delta(%c3, %mq0, %c1, %wq) : (i64, i64, i64, i64) -> i64
        %q2 = arith.cmpi sge, %d2, %c1 : i64
        %q3 = arith.cmpi sge, %d3, %c1 : i64
        %qq = arith.andi %q2, %q3 : i1
        %c7 = arith.constant 7 : i64
        %r7 = func.call @t_expect(%r6, %qq, %c7) : (i64, i1, i64) -> i64
        %c1500 = arith.constant 1500 : i64
        func.call @ms(%c1500) : (i64) -> ()
        scf.yield %r7 : i64
      } else {
        scf.yield %c91 : i64
      }
      // Closing leaves both groups (the relay waits for the leaves).
      llvm.call @udp_close(%u) : (!llvm.ptr) -> ()
      scf.yield %x : i64
    } else {
      scf.yield %c90 : i64
    }
    return %r : i64
  }
}
