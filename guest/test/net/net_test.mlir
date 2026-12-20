// Network stack against a live peer: QEMU's user-mode network (slirp,
// verify case net-user) or tools/netpeer.py's peer on a socket netdev or
// vhost-user device (cases net, overlap and the other network cases).
// All put the guest at 10.0.2.15/24 with gateway 10.0.2.2 and DNS server
// 10.0.2.3.  Without a network device each test is skipped (t_skip); a
// DHCP failure fails it.  test_net_dns and test_net_sntp need the
// hermetic DNS/SNTP servers of tools/netpeer.py and run only in net,
// net-user and overlap.
// test_net_bytes: four pings of the gateway with 1000-byte payloads (1042-
// byte Ethernet frames each way) raise the NIC's transmitted and received
// frame bytes (net_stat 13 and 12) by at least 4 x 1042 and by at most
// that plus 64 KiB of other traffic; the per-pair counters (net_pair_stat
// 5 and 4) summed bracket the totals read between them, and the link is
// up.
module {
  llvm.func @net_stat(i64) -> i64
  llvm.func @net_pair_stat(i64, i64) -> i64
  llvm.func @net_link_up() -> i64
  llvm.func @net_pairs() -> i64
  llvm.func @net_addr4() -> i64
  llvm.func @dhcp_wait(i64) -> i64
  llvm.func @dhcp_lease(!llvm.ptr) -> i64
  llvm.func @dhcp_stat(i64) -> i64
  llvm.func @icmp4_ping(i64, i64, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @arp_lookup(i64, !llvm.ptr) -> i64
  llvm.func @dns_resolve(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @sntp_sync(!llvm.ptr, i64, i64) -> i64
  llvm.func @net_ntp(!llvm.ptr) -> i64
  llvm.func @net_set_ntp(!llvm.ptr, i64)
  llvm.func @net_set_dns(i64, !llvm.ptr, i64)
  llvm.func @t_port(!llvm.ptr, i64) -> i64
  llvm.func @t_gateway4() -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @civil_ns() -> i64
  llvm.func @sntp_stat(i64) -> i64
  llvm.func @udp_open() -> !llvm.ptr
  llvm.func @udp_close(!llvm.ptr)
  llvm.func @udp_bind(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @udp_connect(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @udp_sendto(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @udp_recvfrom(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @udp_set_callback(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @udp_local_port(!llvm.ptr) -> i64
  llvm.func @ip4_stat(i64) -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @ipa_get4(!llvm.ptr) -> i64
  llvm.func @ipa_eq(!llvm.ptr, !llvm.ptr) -> i1
  llvm.func @ipa_is4(!llvm.ptr) -> i1
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @puts(!llvm.ptr)
  llvm.func @dns_resolve_all(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @dns_set_tls(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @net_connect_name(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @tcp_recv(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_close(!llvm.ptr)
  llvm.func @tcp_peer(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @putu64(i64)
  llvm.func @puthex(i64)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @m_nodev("net: no network device\00")
  llvm.mlir.global internal constant @m_step("net: BAD step \00")
  llvm.mlir.global internal constant @m_got(" got \00")
  llvm.mlir.global internal constant @m_rtt("net: ping gateway rtt ns \00")
  llvm.mlir.global internal constant @m_dns("net: example.test A \00")
  llvm.mlir.global internal constant @m_ntp("net: civil time s \00")
  llvm.mlir.global internal constant @m_echo("net: udp echo datagrams \00")
  llvm.mlir.global internal constant @m_renew("net: dhcp renewals \00")
  llvm.mlir.global internal constant @example("example.test")
  // 2001:db8::80
  llvm.mlir.global internal constant @example6("\20\01\0D\B8\00\00\00\00\00\00\00\00\00\00\00\80")
  llvm.mlir.global internal constant @k_dns("dns")
  llvm.mlir.global internal constant @k_ntp("ntp")
  llvm.mlir.global internal constant @k_dot("dot")
  llvm.mlir.global internal constant @k_he("he")
  llvm.mlir.global internal constant @n_edns("edns.test")
  llvm.mlir.global internal constant @n_many("many.tc.test")
  llvm.mlir.global internal constant @n_nocase("nocase.test")
  llvm.mlir.global internal constant @n_first("first.test")
  llvm.mlir.global internal constant @n_reuse("reuse.test")
  llvm.mlir.global internal constant @n_strict("strict.test")
  llvm.mlir.global internal constant @n_pipe("pipe.test")
  llvm.mlir.global internal constant @n_dotname("dot.test")
  llvm.mlir.global internal constant @n_he("he.test")
  llvm.mlir.global internal constant @he_banner("R0-HE\0A")
  llvm.mlir.global internal constant @m_strict("net: strict DNS over TLS refused, error -\00")
  llvm.mlir.global internal constant @m_he("net: Happy Eyeballs connected in ms \00")
  llvm.mlir.global internal constant @invalid("ring0-no-such-host.invalid")
  llvm.mlir.global internal constant @hello("loopback datagram")
  llvm.mlir.global internal constant @endmsg("R0-END")
  llvm.mlir.global internal constant @endack("R0-END-ACK")
  llvm.mlir.global internal @cb_len(-1 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @cb_port(0 : i64) {alignment = 8 : i64} : i64

  func.func private @expect(%acc: i64, %step: i64, %got: i64, %want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %clean = arith.cmpi eq, %acc, %c0 : i64
    %same = arith.cmpi eq, %got, %want : i64
    %t = arith.constant true
    %diff = arith.xori %same, %t : i1
    %report = arith.andi %diff, %clean : i1
    %r = scf.if %report -> (i64) {
      %m = llvm.mlir.addressof @m_step : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @putu64(%step) : (i64) -> ()
      %g = llvm.mlir.addressof @m_got : !llvm.ptr
      llvm.call @puts(%g) : (!llvm.ptr) -> ()
      llvm.call @puthex(%got) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
      scf.yield %step : i64
    } else {
      scf.yield %acc : i64
    }
    return %r : i64
  }

  // 1 when a network device is bound and DHCP configured 10.0.2.15
  // within 20 s; 0 without a device; -1 when DHCP failed.
  func.func private @ready() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %np = llvm.call @net_pairs() : () -> i64
    %none = arith.cmpi eq, %np, %c0 : i64
    %r = scf.if %none -> (i64) {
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

  // A test's result when ready() is not 1: skipped without a device,
  // failed (1) when DHCP failed.
  func.func private @not_ready(%st: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fail = arith.cmpi slt, %st, %c0 : i64
    %r = scf.if %fail -> (i64) {
      scf.yield %c1 : i64
    } else {
      %m = llvm.mlir.addressof @m_nodev : !llvm.ptr
      %sk = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %sk : i64
    }
    return %r : i64
  }

  // The verify case's own DNS and SNTP servers (tools/netpeer.py serve
  // behind QEMU's user network, ports "dns" and "ntp" of the boot command
  // line, on the gateway) replace the DHCP-provided ones when given.
  func.func private @host_servers() {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %a = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
    %gw = llvm.call @t_gateway4() : () -> i64
    llvm.call @ipa_set4(%a, %gw) : (!llvm.ptr, i64) -> ()
    %kd = llvm.mlir.addressof @k_dns : !llvm.ptr
    %dp = llvm.call @t_port(%kd, %c3) : (!llvm.ptr, i64) -> i64
    %hasd = arith.cmpi sgt, %dp, %c0 : i64
    scf.if %hasd {
      llvm.call @net_set_dns(%c0, %a, %dp) : (i64, !llvm.ptr, i64) -> ()
    }
    %kn = llvm.mlir.addressof @k_ntp : !llvm.ptr
    %np = llvm.call @t_port(%kn, %c3) : (!llvm.ptr, i64) -> i64
    %hasn = arith.cmpi sgt, %np, %c0 : i64
    scf.if %hasn {
      llvm.call @net_set_ntp(%a, %np) : (!llvm.ptr, i64) -> ()
    }
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return
  }

  func.func private @print(%m: !llvm.ptr, %v: i64) {
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%v) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  // DHCP lease from the peer: 10.0.2.15/24, router 10.0.2.2, DNS 10.0.2.3.
  // With a lease of at most 10 s (the responder grants 8 s) the client
  // must also renew it at T1 and stay configured.
  func.func @test_net_dhcp() -> i64 attributes {test.cases = "audio-net,h3-client,http,https,iommu-tcp,mcast,msg,msg-loss,net,net-mq,net-rps,net-rss,net-rss10,net-tap,net-user,overlap,quic,quic-0rtt,quic-0rtt-reject,quic-bbr,quic-ecn,quic-migrate,quic-retry,quic6,tcp-bbr,tcp-bulk,tcp-ecn,tcp-oob,tcp-reorder,tcp-streams,tcp6,ws"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %lsz = layout.size @dhcp_lease
    %st = func.call @ready() : () -> i64
    %go = arith.cmpi eq, %st, %c1 : i64
    %r = scf.if %go -> (i64) {
      %l = llvm.call @alloc_zeroed(%lsz) : (i64) -> !llvm.ptr
      %g = llvm.call @dhcp_lease(%l) : (!llvm.ptr) -> i64
      %r1 = func.call @expect(%c0, %c1, %g, %c0) : (i64, i64, i64, i64) -> i64
      %addr = layout.load %l, @dhcp_lease::@addr : !llvm.ptr -> i64
      %me = arith.constant 167772687 : i64
      %r2 = func.call @expect(%r1, %c2, %addr, %me) : (i64, i64, i64, i64) -> i64
      %router = layout.load %l, @dhcp_lease::@router : !llvm.ptr -> i64
      %gw = arith.constant 167772674 : i64
      %r3 = func.call @expect(%r2, %c3, %router, %gw) : (i64, i64, i64, i64) -> i64
      %mask = layout.load %l, @dhcp_lease::@netmask : !llvm.ptr -> i64
      %m24 = arith.constant 4294967040 : i64
      %r4 = func.call @expect(%r3, %c4, %mask, %m24) : (i64, i64, i64, i64) -> i64
      %c0i = arith.constant 0 : i64
      %dns = layout.load %l, @dhcp_lease::@dns[%c0i] : !llvm.ptr -> i64
      %d3 = arith.constant 167772675 : i64
      %c5 = arith.constant 5 : i64
      %r5 = func.call @expect(%r4, %c5, %dns, %d3) : (i64, i64, i64, i64) -> i64
      %a4 = llvm.call @net_addr4() : () -> i64
      %c6 = arith.constant 6 : i64
      %r6 = func.call @expect(%r5, %c6, %a4, %me) : (i64, i64, i64, i64) -> i64
      %lease = layout.load %l, @dhcp_lease::@lease : !llvm.ptr -> i64
      llvm.call @free(%l) : (!llvm.ptr) -> ()
      %c10 = arith.constant 10 : i64
      %short = arith.cmpi ule, %lease, %c10 : i64
      %r8 = scf.if %short -> (i64) {
        // Wait up to one lease time for a renewal.
        %t0 = llvm.call @monotonic_ns() : () -> i64
        %sec = arith.constant 1000000000 : i64
        %ln = arith.muli %lease, %sec : i64
        %dl = arith.addi %t0, %ln : i64
        %n = scf.while : () -> i64 {
          %k = llvm.call @dhcp_stat(%c4) : (i64) -> i64
          %now = llvm.call @monotonic_ns() : () -> i64
          %none = arith.cmpi eq, %k, %c0 : i64
          %before = arith.cmpi slt, %now, %dl : i64
          %more = arith.andi %none, %before : i1
          scf.condition(%more) %k : i64
        } do {
        ^bb0(%k: i64):
          %ms = arith.constant 100000000 : i64
          %s = llvm.call @sleep_ns(%ms) : (i64) -> i1
          scf.yield
        }
        %mr = llvm.mlir.addressof @m_renew : !llvm.ptr
        func.call @print(%mr, %n) : (!llvm.ptr, i64) -> ()
        %got = arith.cmpi ugt, %n, %c0 : i64
        %gi = arith.extui %got : i1 to i64
        %r7 = func.call @expect(%r6, %c7, %gi, %c1) : (i64, i64, i64, i64) -> i64
        %a5 = llvm.call @net_addr4() : () -> i64
        %c8 = arith.constant 8 : i64
        %rr = func.call @expect(%r7, %c8, %a5, %me) : (i64, i64, i64, i64) -> i64
        scf.yield %rr : i64
      } else {
        scf.yield %r6 : i64
      }
      scf.yield %r8 : i64
    } else {
      %v = func.call @not_ready(%st) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // ICMP echo to the gateway with a 56-byte payload (the ping(8)
  // default); the reply must carry the same data.  The gateway's MAC is
  // then in the ARP cache.
  func.func @test_net_ping() -> i64 attributes {test.cases = "audio-net,h3-client,http,https,iommu-tcp,mcast,msg,msg-loss,net,net-mq,net-rps,net-rss,net-rss10,net-tap,net-user,overlap,quic,quic-0rtt,quic-0rtt-reject,quic-bbr,quic-ecn,quic-migrate,quic-retry,quic6,tcp-bbr,tcp-bulk,tcp-ecn,tcp-oob,tcp-reorder,tcp-streams,tcp6,ws"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c56 = arith.constant 56 : i64
    %st = func.call @ready() : () -> i64
    %go = arith.cmpi eq, %st, %c1 : i64
    %r = scf.if %go -> (i64) {
      %data = llvm.call @alloc_zeroed(%c56) : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %c56 step %c1 : i64 {
        %b = arith.trunci %i : i64 to i8
        %p = llvm.getelementptr %data[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %b, %p : i8, !llvm.ptr
      }
      %gw = llvm.call @t_gateway4() : () -> i64
      %id = arith.constant 21040 : i64
      %t = arith.constant 2000000000 : i64
      // Up to 3 attempts: the first may wait for ARP resolution.
      %rtt = scf.for %k = %c0 to %c3 step %c1 iter_args(%res = %c0) -> (i64) : i64 {
        %need = arith.cmpi sle, %res, %c0 : i64
        %v = scf.if %need -> (i64) {
          %seq = arith.addi %k, %c1 : i64
          %x = llvm.call @icmp4_ping(%gw, %id, %seq, %data, %c56, %t) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %res : i64
        }
        scf.yield %v : i64
      }
      llvm.call @free(%data) : (!llvm.ptr) -> ()
      %mr = llvm.mlir.addressof @m_rtt : !llvm.ptr
      func.call @print(%mr, %rtt) : (!llvm.ptr, i64) -> ()
      %ok = arith.cmpi sgt, %rtt, %c0 : i64
      %oki = arith.extui %ok : i1 to i64
      %r1 = func.call @expect(%c0, %c1, %oki, %c1) : (i64, i64, i64, i64) -> i64
      %mac = llvm.call @alloc_zeroed(%c56) : (i64) -> !llvm.ptr
      %hit = llvm.call @arp_lookup(%gw, %mac) : (i64, !llvm.ptr) -> i64
      llvm.call @free(%mac) : (!llvm.ptr) -> ()
      %r2 = func.call @expect(%r1, %c2, %hit, %c1) : (i64, i64, i64, i64) -> i64
      scf.yield %r2 : i64
    } else {
      %v = func.call @not_ready(%st) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // The case's resolver (tools/netpeer.py: slirp_responder in net and
  // overlap, `netpeer.py serve` behind the user network in net-user)
  // answers example.test with A 198.51.100.80 and AAAA 2001:db8::80; a
  // name under .invalid (RFC 6761 §6.4) is NXDOMAIN (-ENOENT).  A missing
  // answer fails the test.
  func.func @test_net_dns() -> i64 attributes {test.cases = "net,net-user,overlap"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c26 = arith.constant 26 : i64
    %c28 = arith.constant 28 : i64
    %st = func.call @ready() : () -> i64
    %go = arith.cmpi eq, %st, %c1 : i64
    %r = scf.if %go -> (i64) {
      func.call @host_servers() : () -> ()
      %a = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
      %t = arith.constant 10000000000 : i64
      %n = llvm.mlir.addressof @example : !llvm.ptr
      %x = llvm.call @dns_resolve(%n, %c12, %c1, %a, %t) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %r1 = func.call @expect(%c0, %c1, %x, %c0) : (i64, i64, i64, i64) -> i64
      %v4 = llvm.call @ipa_is4(%a) : (!llvm.ptr) -> i1
      %v = llvm.call @ipa_get4(%a) : (!llvm.ptr) -> i64
      %md = llvm.mlir.addressof @m_dns : !llvm.ptr
      func.call @print(%md, %v) : (!llvm.ptr, i64) -> ()
      %v4i = arith.extui %v4 : i1 to i64
      %r2 = func.call @expect(%r1, %c2, %v4i, %c1) : (i64, i64, i64, i64) -> i64
      // 198.51.100.80
      %want4 = arith.constant 3325256784 : i64
      %r3 = func.call @expect(%r2, %c3, %v, %want4) : (i64, i64, i64, i64) -> i64
      %y = llvm.call @dns_resolve(%n, %c12, %c28, %a, %t) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %r4 = func.call @expect(%r3, %c4, %y, %c0) : (i64, i64, i64, i64) -> i64
      %w6 = llvm.mlir.addressof @example6 : !llvm.ptr
      %d6 = llvm.call @memcmp(%a, %w6, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %d64 = arith.extsi %d6 : i32 to i64
      %r5 = func.call @expect(%r4, %c5, %d64, %c0) : (i64, i64, i64, i64) -> i64
      %ni = llvm.mlir.addressof @invalid : !llvm.ptr
      %z = llvm.call @dns_resolve(%ni, %c26, %c1, %a, %t) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %enoent = arith.constant -2 : i64
      %c6 = arith.constant 6 : i64
      %r6 = func.call @expect(%r5, %c6, %z, %enoent) : (i64, i64, i64, i64) -> i64
      llvm.call @free(%a) : (!llvm.ptr) -> ()
      scf.yield %r6 : i64
    } else {
      %v = func.call @not_ready(%st) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // SNTP against the case's server (DHCP option 42 from slirp_responder,
  // or the "ntp" port of tools/netpeer.py serve configured through
  // net_set_ntp): one direct exchange with the server net_ntp names,
  // then up to 30 s for the background client (sntp_start) to have
  // updated the clock; the civil clock then reads a time after 2026-01-01
  // and before 2100.  No server or no answer fails the test.
  func.func @test_net_sntp() -> i64 attributes {test.cases = "net,net-user,overlap"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %st = func.call @ready() : () -> i64
    %go = arith.cmpi eq, %st, %c1 : i64
    %r = scf.if %go -> (i64) {
      func.call @host_servers() : () -> ()
      %a = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
      %port = llvm.call @net_ntp(%a) : (!llvm.ptr) -> i64
      %hasp = arith.cmpi sgt, %port, %c0 : i64
      %hpi = arith.extui %hasp : i1 to i64
      %r0 = func.call @expect(%c0, %c1, %hpi, %c1) : (i64, i64, i64, i64) -> i64
      %ok0 = arith.cmpi eq, %r0, %c0 : i64
      %rr = scf.if %ok0 -> (i64) {
        %t5 = arith.constant 5000000000 : i64
        %y = llvm.call @sntp_sync(%a, %port, %t5) : (!llvm.ptr, i64, i64) -> i64
        %r1 = func.call @expect(%c0, %c2, %y, %c0) : (i64, i64, i64, i64) -> i64
        %t0 = llvm.call @monotonic_ns() : () -> i64
        %wait = arith.constant 30000000000 : i64
        %dl = arith.addi %t0, %wait : i64
        %nupd = scf.while : () -> i64 {
          %k = llvm.call @sntp_stat(%c2) : (i64) -> i64
          %now = llvm.call @monotonic_ns() : () -> i64
          %few = arith.cmpi ult, %k, %c2 : i64
          %before = arith.cmpi slt, %now, %dl : i64
          %more = arith.andi %few, %before : i1
          scf.condition(%more) %k : i64
        } do {
        ^bb0(%k: i64):
          %ms = arith.constant 200000000 : i64
          %z = llvm.call @sleep_ns(%ms) : (i64) -> i1
          scf.yield
        }
        // The direct exchange and the background client: two updates.
        %two = arith.cmpi uge, %nupd, %c2 : i64
        %twoi = arith.extui %two : i1 to i64
        %r2 = func.call @expect(%r1, %c3, %twoi, %c1) : (i64, i64, i64, i64) -> i64
        %now = llvm.call @civil_ns() : () -> i64
        %sec = arith.constant 1000000000 : i64
        %secs = arith.divsi %now, %sec : i64
        %mn = llvm.mlir.addressof @m_ntp : !llvm.ptr
        func.call @print(%mn, %secs) : (!llvm.ptr, i64) -> ()
        %y2026 = arith.constant 1767225600 : i64
        %y2100 = arith.constant 4102444800 : i64
        %lo = arith.cmpi sge, %secs, %y2026 : i64
        %hi = arith.cmpi slt, %secs, %y2100 : i64
        %in = arith.andi %lo, %hi : i1
        %ini = arith.extui %in : i1 to i64
        %c4 = arith.constant 4 : i64
        %r3 = func.call @expect(%r2, %c4, %ini, %c1) : (i64, i64, i64, i64) -> i64
        scf.yield %r3 : i64
      } else {
        scf.yield %r0 : i64
      }
      llvm.call @free(%a) : (!llvm.ptr) -> ()
      scf.yield %rr : i64
    } else {
      %v = func.call @not_ready(%st) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func private @on_dgram(%ctx: !llvm.ptr, %s: !llvm.ptr, %data: !llvm.ptr, %len: i64, %from: !llvm.ptr, %port: i64) {
    %gl = llvm.mlir.addressof @cb_len : !llvm.ptr
    %gp = llvm.mlir.addressof @cb_port : !llvm.ptr
    llvm.store %port, %gp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.store %len, %gl atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // UDP to our own address: queued and callback delivery, a 3000-byte
  // datagram fragmented and reassembled on the way, port ownership,
  // connected-socket filtering, poll and timeout.
  func.func @test_net_udp_loopback() -> i64 attributes {test.cases = "audio-net,h3-client,http,https,iommu-tcp,mcast,msg,msg-loss,net,net-mq,net-rps,net-rss,net-rss10,net-tap,net-user,overlap,quic,quic-0rtt,quic-0rtt-reject,quic-bbr,quic-ecn,quic-migrate,quic-retry,quic6,tcp-bbr,tcp-bulk,tcp-ecn,tcp-oob,tcp-reorder,tcp-streams,tcp6,ws"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %st = func.call @ready() : () -> i64
    %go = arith.cmpi eq, %st, %c1 : i64
    %r = scf.if %go -> (i64) {
      %null = llvm.mlir.zero : !llvm.ptr
      %big = arith.constant 3000 : i64
      %buf = llvm.call @alloc_zeroed(%big) : (i64) -> !llvm.ptr
      %rx = llvm.call @alloc_zeroed(%big) : (i64) -> !llvm.ptr
      %me = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
      %from = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
      %portp = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
      %my = llvm.call @net_addr4() : () -> i64
      llvm.call @ipa_set4(%me, %my) : (!llvm.ptr, i64) -> ()
      %a = llvm.call @udp_open() : () -> !llvm.ptr
      %b = llvm.call @udp_open() : () -> !llvm.ptr
      %x = llvm.call @udp_open() : () -> !llvm.ptr
      %pa = arith.constant 40001 : i64
      %e1 = llvm.call @udp_bind(%a, %null, %pa) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %r1 = func.call @expect(%c0, %c1, %e1, %c0) : (i64, i64, i64, i64) -> i64
      %e2 = llvm.call @udp_bind(%x, %null, %pa) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %eaddr = arith.constant -98 : i64
      %r2 = func.call @expect(%r1, %c2, %e2, %eaddr) : (i64, i64, i64, i64) -> i64
      %hello = llvm.mlir.addressof @hello : !llvm.ptr
      %s1 = llvm.call @udp_sendto(%b, %me, %pa, %hello, %c17) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %r3 = func.call @expect(%r2, %c3, %s1, %c17) : (i64, i64, i64, i64) -> i64
      %sec = arith.constant 1000000000 : i64
      %n1 = llvm.call @udp_recvfrom(%a, %rx, %big, %from, %portp, %sec) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %c4 = arith.constant 4 : i64
      %r4 = func.call @expect(%r3, %c4, %n1, %c17) : (i64, i64, i64, i64) -> i64
      %cmp1 = llvm.call @memcmp(%rx, %hello, %c17) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %cmp1i = arith.extsi %cmp1 : i32 to i64
      %c5 = arith.constant 5 : i64
      %r5 = func.call @expect(%r4, %c5, %cmp1i, %c0) : (i64, i64, i64, i64) -> i64
      %fe = llvm.call @ipa_eq(%from, %me) : (!llvm.ptr, !llvm.ptr) -> i1
      %fei = arith.extui %fe : i1 to i64
      %r6 = func.call @expect(%r5, %c6, %fei, %c1) : (i64, i64, i64, i64) -> i64
      %fp = llvm.load %portp : !llvm.ptr -> i64
      %bp = llvm.call @udp_local_port(%b) : (!llvm.ptr) -> i64
      %c7 = arith.constant 7 : i64
      %r7 = func.call @expect(%r6, %c7, %fp, %bp) : (i64, i64, i64, i64) -> i64
      // Ephemeral ports lie in 49152..65535.
      %c49152 = arith.constant 49152 : i64
      %eph = arith.cmpi uge, %bp, %c49152 : i64
      %ephi = arith.extui %eph : i1 to i64
      %c8 = arith.constant 8 : i64
      %r8 = func.call @expect(%r7, %c8, %ephi, %c1) : (i64, i64, i64, i64) -> i64
      // 3000 bytes: fragmented by ip4_output, reassembled by ip4_input.
      %c251 = arith.constant 251 : i64
      scf.for %i = %c0 to %big step %c1 : i64 {
        %v = arith.remui %i, %c251 : i64
        %bt = arith.trunci %v : i64 to i8
        %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %bt, %p : i8, !llvm.ptr
      }
      %re0 = llvm.call @ip4_stat(%c3) : (i64) -> i64
      %s2 = llvm.call @udp_sendto(%b, %me, %pa, %buf, %big) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %c9 = arith.constant 9 : i64
      %r9 = func.call @expect(%r8, %c9, %s2, %big) : (i64, i64, i64, i64) -> i64
      %n2 = llvm.call @udp_recvfrom(%a, %rx, %big, %null, %null, %sec) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %c10 = arith.constant 10 : i64
      %r10 = func.call @expect(%r9, %c10, %n2, %big) : (i64, i64, i64, i64) -> i64
      %cmp2 = llvm.call @memcmp(%rx, %buf, %big) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %cmp2i = arith.extsi %cmp2 : i32 to i64
      %c11 = arith.constant 11 : i64
      %r11 = func.call @expect(%r10, %c11, %cmp2i, %c0) : (i64, i64, i64, i64) -> i64
      %re1 = llvm.call @ip4_stat(%c3) : (i64) -> i64
      %dre = arith.subi %re1, %re0 : i64
      %c12 = arith.constant 12 : i64
      %r12 = func.call @expect(%r11, %c12, %dre, %c1) : (i64, i64, i64, i64) -> i64
      // Empty queue: poll gives -EAGAIN, a 50 ms wait -ETIMEDOUT.
      %eagain = arith.constant -11 : i64
      %etime = arith.constant -110 : i64
      %n3 = llvm.call @udp_recvfrom(%a, %rx, %big, %null, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %c13 = arith.constant 13 : i64
      %r13 = func.call @expect(%r12, %c13, %n3, %eagain) : (i64, i64, i64, i64) -> i64
      %ms50 = arith.constant 50000000 : i64
      %n4 = llvm.call @udp_recvfrom(%a, %rx, %big, %null, %null, %ms50) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %c14 = arith.constant 14 : i64
      %r14 = func.call @expect(%r13, %c14, %n4, %etime) : (i64, i64, i64, i64) -> i64
      // Callback delivery (runs in the sender's context for loopback).
      %fptr = work.fn_addr @on_dgram
      llvm.call @udp_set_callback(%a, %fptr, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %s3 = llvm.call @udp_sendto(%b, %me, %pa, %hello, %c6) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %gl = llvm.mlir.addressof @cb_len : !llvm.ptr
      %gp = llvm.mlir.addressof @cb_port : !llvm.ptr
      %cl = llvm.load %gl atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %cp = llvm.load %gp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %c15 = arith.constant 15 : i64
      %r15 = func.call @expect(%r14, %c15, %cl, %c6) : (i64, i64, i64, i64) -> i64
      %r16 = func.call @expect(%r15, %c16, %cp, %bp) : (i64, i64, i64, i64) -> i64
      llvm.call @udp_set_callback(%a, %null, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      // A socket connected to b's port only takes b's datagrams.
      %c40002 = arith.constant 40002 : i64
      %e3 = llvm.call @udp_bind(%x, %null, %c40002) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %e4 = llvm.call @udp_connect(%x, %me, %bp) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %e34 = arith.ori %e3, %e4 : i64
      %r17 = func.call @expect(%r16, %c17, %e34, %c0) : (i64, i64, i64, i64) -> i64
      %s4 = llvm.call @udp_sendto(%a, %me, %c40002, %hello, %c3) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %n5 = llvm.call @udp_recvfrom(%x, %rx, %big, %null, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %c18 = arith.constant 18 : i64
      %r18 = func.call @expect(%r17, %c18, %n5, %eagain) : (i64, i64, i64, i64) -> i64
      %s5 = llvm.call @udp_sendto(%b, %me, %c40002, %hello, %c3) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %n6 = llvm.call @udp_recvfrom(%x, %rx, %big, %null, %null, %sec) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %c19 = arith.constant 19 : i64
      %r19 = func.call @expect(%r18, %c19, %n6, %c3) : (i64, i64, i64, i64) -> i64
      // A connected socket sends to its peer without an address.
      %s6 = llvm.call @udp_sendto(%x, %null, %c0, %hello, %c2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %n7 = llvm.call @udp_recvfrom(%b, %rx, %big, %null, %null, %sec) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %c20 = arith.constant 20 : i64
      %r20a = func.call @expect(%r19, %c20, %n7, %c2) : (i64, i64, i64, i64) -> i64
      // The smallest datagram with data: 1 byte.
      %s7 = llvm.call @udp_sendto(%b, %me, %pa, %hello, %c1) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %n8 = llvm.call @udp_recvfrom(%a, %rx, %big, %null, %null, %sec) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %c22 = arith.constant 22 : i64
      %r20 = func.call @expect(%r20a, %c22, %n8, %c1) : (i64, i64, i64, i64) -> i64
      llvm.call @udp_close(%a) : (!llvm.ptr) -> ()
      llvm.call @udp_close(%b) : (!llvm.ptr) -> ()
      llvm.call @udp_close(%x) : (!llvm.ptr) -> ()
      // The port is free again after close.
      %y = llvm.call @udp_open() : () -> !llvm.ptr
      %e5 = llvm.call @udp_bind(%y, %null, %pa) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %c21 = arith.constant 21 : i64
      %r21 = func.call @expect(%r20, %c21, %e5, %c0) : (i64, i64, i64, i64) -> i64
      llvm.call @udp_close(%y) : (!llvm.ptr) -> ()
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      llvm.call @free(%rx) : (!llvm.ptr) -> ()
      llvm.call @free(%me) : (!llvm.ptr) -> ()
      llvm.call @free(%from) : (!llvm.ptr) -> ()
      llvm.call @free(%portp) : (!llvm.ptr) -> ()
      scf.yield %r21 : i64
    } else {
      %v = func.call @not_ready(%st) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // UDP echo service on port 7 (RFC 862) for the host prober
  // (tools/udp_echo_probe.py through a hostfwd rule, or tools/netpeer.py's
  // peer), until it sends "R0-END" or 90 s pass.  Every "R0-END" is
  // answered with "R0-END-ACK" (the prober repeats it until acknowledged);
  // after the first one the service lingers 2 s for repeats whose
  // acknowledgment was lost.
  func.func @test_net_udp_echo() -> i64 attributes {test.cases = "audio-net,h3-client,http,https,iommu-tcp,mcast,msg,msg-loss,net,net-mq,net-rps,net-rss,net-rss10,net-tap,net-user,overlap,quic,quic-0rtt,quic-0rtt-reject,quic-bbr,quic-ecn,quic-migrate,quic-retry,quic6,tcp-bbr,tcp-bulk,tcp-ecn,tcp-oob,tcp-reorder,tcp-streams,tcp6,ws", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %st = func.call @ready() : () -> i64
    %go = arith.cmpi eq, %st, %c1 : i64
    %r = scf.if %go -> (i64) {
      %null = llvm.mlir.zero : !llvm.ptr
      %cap = arith.constant 2048 : i64
      %buf = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
      %from = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
      %portp = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
      %s = llvm.call @udp_open() : () -> !llvm.ptr
      %e = llvm.call @udp_bind(%s, %null, %c7) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %r1 = func.call @expect(%c0, %c1, %e, %c0) : (i64, i64, i64, i64) -> i64
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %limit = arith.constant 90000000000 : i64
      %linger = arith.constant 2000000000 : i64
      %dl = arith.addi %t0, %limit : i64
      %end = llvm.mlir.addressof @endmsg : !llvm.ptr
      %ack = llvm.mlir.addressof @endack : !llvm.ptr
      // state: (echoed, end of the linger after the first R0-END; 0 before)
      %res:2 = scf.while (%n = %c0, %fdl = %c0) : (i64, i64) -> (i64, i64) {
        %now = llvm.call @monotonic_ns() : () -> i64
        %open = arith.cmpi eq, %fdl, %c0 : i64
        %stop = arith.select %open, %dl, %fdl : i64
        %more = arith.cmpi slt, %now, %stop : i64
        scf.condition(%more) %n, %fdl : i64, i64
      } do {
      ^bb0(%n: i64, %fdl: i64):
        %now = llvm.call @monotonic_ns() : () -> i64
        %open = arith.cmpi eq, %fdl, %c0 : i64
        %stop = arith.select %open, %dl, %fdl : i64
        %left = arith.subi %stop, %now : i64
        %got = llvm.call @udp_recvfrom(%s, %buf, %cap, %from, %portp, %left) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
        %some = arith.cmpi sge, %got, %c0 : i64
        %out:2 = scf.if %some -> (i64, i64) {
          %port = llvm.load %portp : !llvm.ptr -> i64
          %is6 = arith.cmpi eq, %got, %c6 : i64
          %isend = scf.if %is6 -> (i1) {
            %cmp = llvm.call @memcmp(%buf, %end, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> i32
            %z = arith.constant 0 : i32
            %eq = arith.cmpi eq, %cmp, %z : i32
            scf.yield %eq : i1
          } else {
            %false = arith.constant false
            scf.yield %false : i1
          }
          %o:2 = scf.if %isend -> (i64, i64) {
            %a = llvm.call @udp_sendto(%s, %from, %port, %ack, %c10) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
            %t1 = llvm.call @monotonic_ns() : () -> i64
            %ldl = arith.addi %t1, %linger : i64
            %f2 = arith.select %open, %ldl, %fdl : i64
            scf.yield %n, %f2 : i64, i64
          } else {
            %x = llvm.call @udp_sendto(%s, %from, %port, %buf, %got) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
            %n1 = arith.addi %n, %c1 : i64
            scf.yield %n1, %fdl : i64, i64
          }
          scf.yield %o#0, %o#1 : i64, i64
        } else {
          scf.yield %n, %fdl : i64, i64
        }
        scf.yield %out#0, %out#1 : i64, i64
      }
      llvm.call @udp_close(%s) : (!llvm.ptr) -> ()
      %me = llvm.mlir.addressof @m_echo : !llvm.ptr
      func.call @print(%me, %res#0) : (!llvm.ptr, i64) -> ()
      %ended = arith.cmpi ne, %res#1, %c0 : i64
      %endi = arith.extui %ended : i1 to i64
      %r2 = func.call @expect(%r1, %c2, %endi, %c1) : (i64, i64, i64, i64) -> i64
      %any = arith.cmpi ugt, %res#0, %c0 : i64
      %anyi = arith.extui %any : i1 to i64
      %c3 = arith.constant 3 : i64
      %r3 = func.call @expect(%r2, %c3, %anyi, %c1) : (i64, i64, i64, i64) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      llvm.call @free(%from) : (!llvm.ptr) -> ()
      llvm.call @free(%portp) : (!llvm.ptr) -> ()
      scf.yield %r3 : i64
    } else {
      %v = func.call @not_ready(%st) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }
  // EDNS(0) (RFC 6891): tools/netpeer.py answers edns.test (A 10.0.2.2)
  // only when the query's OPT record advertises 1232 bytes.
  func.func @test_net_dns_edns() -> i64 attributes {test.cases = "net-user"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %st = func.call @ready() : () -> i64
    %go = arith.cmpi eq, %st, %c1 : i64
    %r = scf.if %go -> (i64) {
      func.call @host_servers() : () -> ()
      %a = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
      %t = arith.constant 10000000000 : i64
      %n = llvm.mlir.addressof @n_edns : !llvm.ptr
      %x = llvm.call @dns_resolve_all(%n, %c9, %c1, %a, %c1, %t) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
      %r1 = func.call @expect(%c0, %c1, %x, %c1) : (i64, i64, i64, i64) -> i64
      %v = llvm.call @ipa_get4(%a) : (!llvm.ptr) -> i64
      %gw = llvm.call @t_gateway4() : () -> i64
      %r2 = func.call @expect(%r1, %c2, %v, %gw) : (i64, i64, i64, i64) -> i64
      llvm.call @free(%a) : (!llvm.ptr) -> ()
      scf.yield %r2 : i64
    } else {
      %v = func.call @not_ready(%st) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // DNS 0x20 fallback (guest/net/dns.mlir, Unbound's use-caps-for-id):
  // tools/netpeer.py answers nocase.test (A 10.0.2.2) naming the question
  // in lower case, as a server that does not preserve case does; the
  // resolver must not use that reply for its random-case query and must
  // resend the query in lower case without the check, which then
  // resolves (net-user's check finds the lower-case query on the host).
  func.func @test_net_dns_nocase() -> i64 attributes {test.cases = "net-user"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %st = func.call @ready() : () -> i64
    %go = arith.cmpi eq, %st, %c1 : i64
    %r = scf.if %go -> (i64) {
      func.call @host_servers() : () -> ()
      %a = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
      %t = arith.constant 10000000000 : i64
      %n = llvm.mlir.addressof @n_nocase : !llvm.ptr
      %x = llvm.call @dns_resolve_all(%n, %c11, %c1, %a, %c1, %t) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
      %r1 = func.call @expect(%c0, %c1, %x, %c1) : (i64, i64, i64, i64) -> i64
      %v = llvm.call @ipa_get4(%a) : (!llvm.ptr) -> i64
      %gw = llvm.call @t_gateway4() : () -> i64
      %r2 = func.call @expect(%r1, %c2, %v, %gw) : (i64, i64, i64, i64) -> i64
      llvm.call @free(%a) : (!llvm.ptr) -> ()
      scf.yield %r2 : i64
    } else {
      %v = func.call @not_ready(%st) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // TCP fallback (RFC 7766 §5): many.tc.test is truncated over UDP and has
  // 12 A records over TCP; the resolver keeps the first DNS_MAX_ADDRS = 8,
  // 10.0.3.1 .. 10.0.3.8 in answer order.
  func.func @test_net_dns_tcp() -> i64 attributes {test.cases = "net-user"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %st = func.call @ready() : () -> i64
    %go = arith.cmpi eq, %st, %c1 : i64
    %r = scf.if %go -> (i64) {
      func.call @host_servers() : () -> ()
      %c256 = arith.constant 256 : i64
      %a = llvm.call @alloc_zeroed(%c256) : (i64) -> !llvm.ptr
      %t = arith.constant 10000000000 : i64
      %n = llvm.mlir.addressof @n_many : !llvm.ptr
      %x = llvm.call @dns_resolve_all(%n, %c12, %c1, %a, %c16, %t) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
      %r1 = func.call @expect(%c0, %c1, %x, %c8) : (i64, i64, i64, i64) -> i64
      // 10.0.3.k
      %base = arith.constant 167772928 : i64
      %bad = scf.for %k = %c0 to %c8 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
        %o = arith.muli %k, %c16 : i64
        %p = llvm.getelementptr %a[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v = llvm.call @ipa_get4(%p) : (!llvm.ptr) -> i64
        %k1 = arith.addi %k, %c1 : i64
        %w = arith.addi %base, %k1 : i64
        %ne = arith.cmpi ne, %v, %w : i64
        %ni = arith.extui %ne : i1 to i64
        %b1 = arith.addi %b, %ni : i64
        scf.yield %b1 : i64
      }
      %r2 = func.call @expect(%r1, %c2, %bad, %c0) : (i64, i64, i64, i64) -> i64
      llvm.call @free(%a) : (!llvm.ptr) -> ()
      scf.yield %r2 : i64
    } else {
      %v = func.call @not_ready(%st) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // DNS over TLS (RFC 7858) against tools/netpeer.py's DoT port: two
  // opportunistic-profile queries of names no other test asks
  // (first.test and reuse.test, A 10.0.2.2) over one connection, then
  // pipe.test's AAAA and A queued together and sent in one pipelined write
  // (the host answers them in reverse order: the guest matches by ID; AAAA
  // NODATA, A the gateway); the case checks the host saw one handshake,
  // four queries and a batch of 2.  The strict profile (RFC 8310 §5) with
  // authentication name dot.test fails, the server certificate being
  // self-signed; DoT off again afterwards.
  func.func @test_net_dns_tls() -> i64 attributes {test.cases = "net-user"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %st = func.call @ready() : () -> i64
    %go = arith.cmpi eq, %st, %c1 : i64
    %r = scf.if %go -> (i64) {
      %srv = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
      %gw = llvm.call @t_gateway4() : () -> i64
      llvm.call @ipa_set4(%srv, %gw) : (!llvm.ptr, i64) -> ()
      %kd = llvm.mlir.addressof @k_dot : !llvm.ptr
      %port = llvm.call @t_port(%kd, %c3) : (!llvm.ptr, i64) -> i64
      %e0 = llvm.call @dns_set_tls(%srv, %port, %z, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %r1 = func.call @expect(%c0, %c1, %e0, %c0) : (i64, i64, i64, i64) -> i64
      %a = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
      %t = arith.constant 15000000000 : i64
      %n1 = llvm.mlir.addressof @n_first : !llvm.ptr
      %x1 = llvm.call @dns_resolve_all(%n1, %c10, %c1, %a, %c1, %t) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
      %r2 = func.call @expect(%r1, %c2, %x1, %c1) : (i64, i64, i64, i64) -> i64
      %v1 = llvm.call @ipa_get4(%a) : (!llvm.ptr) -> i64
      %r3 = func.call @expect(%r2, %c3, %v1, %gw) : (i64, i64, i64, i64) -> i64
      %n2 = llvm.mlir.addressof @n_reuse : !llvm.ptr
      %x2 = llvm.call @dns_resolve_all(%n2, %c10, %c1, %a, %c1, %t) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
      %r4 = func.call @expect(%r3, %c4, %x2, %c1) : (i64, i64, i64, i64) -> i64
      %v2 = llvm.call @ipa_get4(%a) : (!llvm.ptr) -> i64
      %r5a = func.call @expect(%r4, %c5, %v2, %gw) : (i64, i64, i64, i64) -> i64
      %n4 = llvm.mlir.addressof @n_pipe : !llvm.ptr
      %c7 = arith.constant 7 : i64
      %c9 = arith.constant 9 : i64
      %x4 = llvm.call @dns_resolve_all(%n4, %c9, %c3, %a, %c1, %t) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
      %r5b = func.call @expect(%r5a, %c7, %x4, %c1) : (i64, i64, i64, i64) -> i64
      %v4 = llvm.call @ipa_get4(%a) : (!llvm.ptr) -> i64
      %r5 = func.call @expect(%r5b, %c8, %v4, %gw) : (i64, i64, i64, i64) -> i64
      %dn = llvm.mlir.addressof @n_dotname : !llvm.ptr
      %e1 = llvm.call @dns_set_tls(%srv, %port, %dn, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %n3 = llvm.mlir.addressof @n_strict : !llvm.ptr
      %x3 = llvm.call @dns_resolve_all(%n3, %c11, %c1, %a, %c1, %t) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
      %mx = llvm.mlir.addressof @m_strict : !llvm.ptr
      %x3m = arith.subi %c0, %x3 : i64
      func.call @print(%mx, %x3m) : (!llvm.ptr, i64) -> ()
      %failed = arith.cmpi slt, %x3, %c0 : i64
      %fi = arith.extui %failed : i1 to i64
      %r6 = func.call @expect(%r5, %c6, %fi, %c1) : (i64, i64, i64, i64) -> i64
      %e2 = llvm.call @dns_set_tls(%z, %c0, %z, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      llvm.call @free(%a) : (!llvm.ptr) -> ()
      llvm.call @free(%srv) : (!llvm.ptr) -> ()
      scf.yield %r6 : i64
    } else {
      %v = func.call @not_ready(%st) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // Happy Eyeballs (RFC 8305): he.test has an unreachable AAAA
  // (2001:db8::1) and the gateway as A; net_connect_name reaches the
  // host's "he" service over IPv4 within its 10 s budget and reads its
  // banner.
  func.func @test_net_connect_he() -> i64 attributes {test.cases = "net-user"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %st = func.call @ready() : () -> i64
    %go = arith.cmpi eq, %st, %c1 : i64
    %r = scf.if %go -> (i64) {
      func.call @host_servers() : () -> ()
      %kh = llvm.mlir.addressof @k_he : !llvm.ptr
      %port = llvm.call @t_port(%kh, %c2) : (!llvm.ptr, i64) -> i64
      %n = llvm.mlir.addressof @n_he : !llvm.ptr
      %t = arith.constant 10000000000 : i64
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %s = llvm.call @net_connect_name(%n, %c7, %port, %t) : (!llvm.ptr, i64, i64, i64) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %ok = arith.cmpi sge, %s, %c0 : i64
      %oki = arith.extui %ok : i1 to i64
      %r1 = func.call @expect(%c0, %c1, %oki, %c1) : (i64, i64, i64, i64) -> i64
      %r9 = scf.if %ok -> (i64) {
        %ms = arith.constant 1000000 : i64
        %dt = arith.subi %t1, %t0 : i64
        %dms = arith.divui %dt, %ms : i64
        %mh = llvm.mlir.addressof @m_he : !llvm.ptr
        func.call @print(%mh, %dms) : (!llvm.ptr, i64) -> ()
        %sp = llvm.inttoptr %s : i64 to !llvm.ptr
        %peer = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
        %pp = llvm.call @tcp_peer(%sp, %peer) : (!llvm.ptr, !llvm.ptr) -> i64
        %r2 = func.call @expect(%r1, %c2, %pp, %port) : (i64, i64, i64, i64) -> i64
        %v4 = llvm.call @ipa_is4(%peer) : (!llvm.ptr) -> i1
        %v4i = arith.extui %v4 : i1 to i64
        %r3 = func.call @expect(%r2, %c3, %v4i, %c1) : (i64, i64, i64, i64) -> i64
        %buf = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
        %got = llvm.call @tcp_recv(%sp, %buf, %c64, %t) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %r4 = func.call @expect(%r3, %c4, %got, %c6) : (i64, i64, i64, i64) -> i64
        %bn = llvm.mlir.addressof @he_banner : !llvm.ptr
        %d = llvm.call @memcmp(%buf, %bn, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %d64 = arith.extsi %d : i32 to i64
        %r5 = func.call @expect(%r4, %c5, %d64, %c0) : (i64, i64, i64, i64) -> i64
        llvm.call @tcp_close(%sp) : (!llvm.ptr) -> ()
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        llvm.call @free(%peer) : (!llvm.ptr) -> ()
        scf.yield %r5 : i64
      } else {
        scf.yield %r1 : i64
      }
      scf.yield %r9 : i64
    } else {
      %v = func.call @not_ready(%st) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // Frame bytes of every pair: kind 4 received, 5 transmitted.
  func.func private @pair_bytes(%kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %np = llvm.call @net_pairs() : () -> i64
    %s = scf.for %k = %c0 to %np step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %v = llvm.call @net_pair_stat(%k, %kind) : (i64, i64) -> i64
      %a = arith.addi %acc, %v : i64
      scf.yield %a : i64
    }
    return %s : i64
  }

  func.func @test_net_bytes() -> i64 attributes {test.cases = "h3-client,http,https,iommu-tcp,overlap,quic,quic-0rtt,quic-0rtt-reject,quic-bbr,quic-ecn,quic-migrate,quic-retry,quic6,tcp-bbr,tcp-bulk,tcp-ecn,tcp-oob,ws"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c1000 = arith.constant 1000 : i64
    %frame = arith.constant 1042 : i64
    %slack = arith.constant 65536 : i64
    %st = func.call @ready() : () -> i64
    %go = arith.cmpi eq, %st, %c1 : i64
    %r = scf.if %go -> (i64) {
      %up = llvm.call @net_link_up() : () -> i64
      %r0 = func.call @expect(%c0, %c1, %up, %c1) : (i64, i64, i64, i64) -> i64
      %data = llvm.call @alloc_zeroed(%c1000) : (i64) -> !llvm.ptr
      %gw = llvm.call @t_gateway4() : () -> i64
      %id = arith.constant 21041 : i64
      %t = arith.constant 2000000000 : i64
      // One ping first: the gateway's ARP entry.
      %w = llvm.call @icmp4_ping(%gw, %id, %c1, %data, %c1000, %t) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
      %rxp0 = func.call @pair_bytes(%c4) : (i64) -> i64
      %txp0 = func.call @pair_bytes(%c5) : (i64) -> i64
      %rx0 = llvm.call @net_stat(%c12) : (i64) -> i64
      %tx0 = llvm.call @net_stat(%c13) : (i64) -> i64
      %rxp1 = func.call @pair_bytes(%c4) : (i64) -> i64
      %txp1 = func.call @pair_bytes(%c5) : (i64) -> i64
      %b0 = arith.cmpi sle, %rxp0, %rx0 : i64
      %b1 = arith.cmpi sle, %rx0, %rxp1 : i64
      %b2 = arith.cmpi sle, %txp0, %tx0 : i64
      %b3 = arith.cmpi sle, %tx0, %txp1 : i64
      %bb0 = arith.andi %b0, %b1 : i1
      %bb1 = arith.andi %b2, %b3 : i1
      %bb = arith.andi %bb0, %bb1 : i1
      %bbi = arith.extui %bb : i1 to i64
      %r1 = func.call @expect(%r0, %c2, %bbi, %c1) : (i64, i64, i64, i64) -> i64
      %ok = scf.for %k = %c0 to %c4 step %c1 iter_args(%n = %c0) -> (i64) : i64 {
        %seq = arith.addi %k, %c2 : i64
        %x = llvm.call @icmp4_ping(%gw, %id, %seq, %data, %c1000, %t) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
        %good = arith.cmpi sgt, %x, %c0 : i64
        %inc = arith.extui %good : i1 to i64
        %n1 = arith.addi %n, %inc : i64
        scf.yield %n1 : i64
      }
      llvm.call @free(%data) : (!llvm.ptr) -> ()
      %r2 = func.call @expect(%r1, %c3, %ok, %c4) : (i64, i64, i64, i64) -> i64
      %rx1 = llvm.call @net_stat(%c12) : (i64) -> i64
      %tx1 = llvm.call @net_stat(%c13) : (i64) -> i64
      %need = arith.muli %frame, %c4 : i64
      %most = arith.addi %need, %slack : i64
      %drx = arith.subi %rx1, %rx0 : i64
      %dtx = arith.subi %tx1, %tx0 : i64
      %rxok0 = arith.cmpi sge, %drx, %need : i64
      %rxok1 = arith.cmpi sle, %drx, %most : i64
      %rxok = arith.andi %rxok0, %rxok1 : i1
      %txok0 = arith.cmpi sge, %dtx, %need : i64
      %txok1 = arith.cmpi sle, %dtx, %most : i64
      %txok = arith.andi %txok0, %txok1 : i1
      // A failure reports the increase it saw.
      %rxg = arith.select %rxok, %need, %drx : i64
      %txg = arith.select %txok, %need, %dtx : i64
      %r3 = func.call @expect(%r2, %c5, %rxg, %need) : (i64, i64, i64, i64) -> i64
      %r4 = func.call @expect(%r3, %c6, %txg, %need) : (i64, i64, i64, i64) -> i64
      scf.yield %r4 : i64
    } else {
      %v = func.call @not_ready(%st) : (i64) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }
}
