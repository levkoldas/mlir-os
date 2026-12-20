// ICMP errors delivered to UDP sockets (net/icmp4.mlir icmp_err_deliver,
// net/udp.mlir udp_icmp_error; RFC 1122 §4.1.3.3), driven with crafted
// ICMP / ICMPv6 messages that quote a datagram of ours.  Local addresses
// 192.0.2.1 and 2001:db8::1 are added (/32, /128) when the stack does not
// have them and removed afterwards; peers live in 198.51.100.0/24 and
// 2001:db8::/64.  No device is needed, so these run in every verify case.
//
// t_icmp4_err (public, also used by guest/test/net/tcp_test.mlir) feeds
// one ICMP error to icmp4_input.
//
// test_udp_icmp_errors   a connected socket: Port Unreachable makes the
//                        next udp_recvfrom return -ECONNREFUSED once, Host
//                        Unreachable the next udp_sendto -EHOSTUNREACH, a
//                        blocked receiver wakes with the error, an error
//                        for another peer port is ignored (icmp4_stat 7);
//                        an unconnected socket gets the error through its
//                        callback only; a Fragmentation Needed reaches a
//                        DF socket as -EMSGSIZE (and updates the path MTU),
//                        not a socket that may fragment.
// test_udp_icmp6_errors  the same for ICMPv6 Destination Unreachable code 4
//                        (port) and code 1 (administratively prohibited,
//                        -EACCES) on a connected IPv6 socket.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @icmp4_input(!llvm.ptr)
  llvm.func @icmp6_input(!llvm.ptr)
  llvm.func @icmp4_stat(i64) -> i64
  llvm.func @udp_open() -> !llvm.ptr
  llvm.func @udp_close(!llvm.ptr)
  llvm.func @udp_bind(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @udp_connect(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @udp_local_port(!llvm.ptr) -> i64
  llvm.func @udp_sendto(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @udp_recvfrom(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @udp_set_err_callback(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @udp_set_dontfrag(!llvm.ptr, i64)
  llvm.func @pmtu_get(!llvm.ptr) -> i64
  llvm.func @net_addr_add(!llvm.ptr, i64) -> i64
  llvm.func @net_addr_del(!llvm.ptr) -> i64
  llvm.func @net_addr_is_local(!llvm.ptr) -> i1
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @ipa_get4(!llvm.ptr) -> i64
  llvm.func @ipa_copy(!llvm.ptr, !llvm.ptr)
  llvm.func @ipa_eq(!llvm.ptr, !llvm.ptr) -> i1
  llvm.func @inet_csum_add(i64, !llvm.ptr, i64) -> i64
  llvm.func @inet_csum_fold(i64) -> i64
  llvm.func @pkt_alloc_cap(i64) -> !llvm.ptr
  llvm.func @pkt_put(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @be16_st(!llvm.ptr, i64)
  llvm.func @be32_st(!llvm.ptr, i64)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @sleep_ns(i64) -> i1

  llvm.mlir.global internal constant @me6("\20\01\0D\B8\00\00\00\00\00\00\00\00\00\00\00\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @peer6("\20\01\0D\B8\00\00\00\00\00\00\00\00\00\00\00\20") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @rtr6("\20\01\0D\B8\00\00\00\00\00\00\00\00\00\00\00\FE") {addr_space = 0 : i32}
  // Error callback record: calls, last error, last port, last address.
  llvm.mlir.global internal @cb_calls(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @cb_err(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @cb_port(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @cb_addr(0 : i64) {alignment = 8 : i64} : i64

  // Feeds icmp4_input an ICMP error (type, code, 32-bit word after the
  // checksum) from 198.51.100.254 to local4 quoting a datagram local4 ->
  // peer4 of protocol proto, total length 1500, whose first 8 transport
  // bytes are sport, dport and the 32-bit word seq (host-order IPv4).
  func.func @t_icmp4_err(%type: i64, %code: i64, %word: i64, %local4: i64, %peer4: i64, %proto: i64, %sport: i64, %dport: i64, %seq: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c20 = arith.constant 20 : i64
    %c36 = arith.constant 36 : i64
    %total = arith.constant 56 : i64
    %rtr = arith.constant 3325256958 : i64
    %pkt = llvm.call @pkt_alloc_cap(%total) : (i64) -> !llvm.ptr
    %f = llvm.call @pkt_put(%pkt, %total) : (!llvm.ptr, i64) -> !llvm.ptr
    %z = arith.constant 0 : i8
    %zz = llvm.call @memset(%f, %z, %total) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %v45 = arith.constant 69 : i8
    llvm.store %v45, %f : i8, !llvm.ptr
    %f2 = llvm.getelementptr %f[2] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%f2, %total) : (!llvm.ptr, i64) -> ()
    %f8 = llvm.getelementptr %f[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %ttl = arith.constant 64 : i8
    llvm.store %ttl, %f8 : i8, !llvm.ptr
    %f9 = llvm.getelementptr %f[9] : (!llvm.ptr) -> !llvm.ptr, i8
    %one = arith.constant 1 : i8
    llvm.store %one, %f9 : i8, !llvm.ptr
    %f12 = llvm.getelementptr %f[12] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be32_st(%f12, %rtr) : (!llvm.ptr, i64) -> ()
    %f16 = llvm.getelementptr %f[16] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be32_st(%f16, %local4) : (!llvm.ptr, i64) -> ()
    // ICMP header.
    %m = llvm.getelementptr %f[20] : (!llvm.ptr) -> !llvm.ptr, i8
    %t8 = arith.trunci %type : i64 to i8
    llvm.store %t8, %m : i8, !llvm.ptr
    %m1 = llvm.getelementptr %m[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %k8 = arith.trunci %code : i64 to i8
    llvm.store %k8, %m1 : i8, !llvm.ptr
    %m4 = llvm.getelementptr %m[4] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be32_st(%m4, %word) : (!llvm.ptr, i64) -> ()
    // Quoted IPv4 header and transport bytes.
    %q = llvm.getelementptr %m[8] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %v45, %q : i8, !llvm.ptr
    %q2 = llvm.getelementptr %q[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %qtot = arith.constant 1500 : i64
    llvm.call @be16_st(%q2, %qtot) : (!llvm.ptr, i64) -> ()
    %q8 = llvm.getelementptr %q[8] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %ttl, %q8 : i8, !llvm.ptr
    %q9 = llvm.getelementptr %q[9] : (!llvm.ptr) -> !llvm.ptr, i8
    %p8 = arith.trunci %proto : i64 to i8
    llvm.store %p8, %q9 : i8, !llvm.ptr
    %q12 = llvm.getelementptr %q[12] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be32_st(%q12, %local4) : (!llvm.ptr, i64) -> ()
    %q16 = llvm.getelementptr %q[16] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be32_st(%q16, %peer4) : (!llvm.ptr, i64) -> ()
    %l = llvm.getelementptr %q[20] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%l, %sport) : (!llvm.ptr, i64) -> ()
    %l2 = llvm.getelementptr %l[2] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%l2, %dport) : (!llvm.ptr, i64) -> ()
    %l4 = llvm.getelementptr %l[4] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be32_st(%l4, %seq) : (!llvm.ptr, i64) -> ()
    %s = llvm.call @inet_csum_add(%c0, %m, %c36) : (i64, !llvm.ptr, i64) -> i64
    %ck = llvm.call @inet_csum_fold(%s) : (i64) -> i64
    %m2 = llvm.getelementptr %m[2] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%m2, %ck) : (!llvm.ptr, i64) -> ()
    layout.store %c0, %pkt, @pkt::@l3_off : i64, !llvm.ptr
    layout.store %c20, %pkt, @pkt::@l4_off : i64, !llvm.ptr
    layout.store %c1, %pkt, @pkt::@proto : i64, !llvm.ptr
    layout.store %c0, %pkt, @pkt::@flags : i64, !llvm.ptr
    layout.store %c36, %pkt, @pkt::@l4_len : i64, !llvm.ptr
    llvm.call @icmp4_input(%pkt) : (!llvm.ptr) -> ()
    return
  }

  // ICMPv6 error (type, code) from 2001:db8::fe to 2001:db8::1 quoting a
  // UDP datagram 2001:db8::1 port sport -> 2001:db8::20 port dport.
  func.func private @t_icmp6_err(%type: i64, %code: i64, %sport: i64, %dport: i64) {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %c40 = arith.constant 40 : i64
    %c56 = arith.constant 56 : i64
    %total = arith.constant 96 : i64
    %pkt = llvm.call @pkt_alloc_cap(%total) : (i64) -> !llvm.ptr
    %f = llvm.call @pkt_put(%pkt, %total) : (!llvm.ptr, i64) -> !llvm.ptr
    %z = arith.constant 0 : i8
    %zz = llvm.call @memset(%f, %z, %total) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %ver = arith.constant 96 : i8
    %me = llvm.mlir.addressof @me6 : !llvm.ptr
    %peer = llvm.mlir.addressof @peer6 : !llvm.ptr
    %rtr = llvm.mlir.addressof @rtr6 : !llvm.ptr
    // Outer IPv6 header: payload 56, ICMPv6, hop limit 64.
    llvm.store %ver, %f : i8, !llvm.ptr
    %f4 = llvm.getelementptr %f[4] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%f4, %c56) : (!llvm.ptr, i64) -> ()
    %f6 = llvm.getelementptr %f[6] : (!llvm.ptr) -> !llvm.ptr, i8
    %nh58 = arith.constant 58 : i8
    llvm.store %nh58, %f6 : i8, !llvm.ptr
    %f7 = llvm.getelementptr %f[7] : (!llvm.ptr) -> !llvm.ptr, i8
    %hl = arith.constant 64 : i8
    llvm.store %hl, %f7 : i8, !llvm.ptr
    %f8 = llvm.getelementptr %f[8] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @ipa_copy(%f8, %rtr) : (!llvm.ptr, !llvm.ptr) -> ()
    %f24 = llvm.getelementptr %f[24] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @ipa_copy(%f24, %me) : (!llvm.ptr, !llvm.ptr) -> ()
    %m = llvm.getelementptr %f[40] : (!llvm.ptr) -> !llvm.ptr, i8
    %t8 = arith.trunci %type : i64 to i8
    llvm.store %t8, %m : i8, !llvm.ptr
    %m1 = llvm.getelementptr %m[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %k8 = arith.trunci %code : i64 to i8
    llvm.store %k8, %m1 : i8, !llvm.ptr
    // Quoted IPv6 header (payload 8, UDP) and UDP header.
    %q = llvm.getelementptr %m[8] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %ver, %q : i8, !llvm.ptr
    %q4 = llvm.getelementptr %q[4] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%q4, %c8) : (!llvm.ptr, i64) -> ()
    %q6 = llvm.getelementptr %q[6] : (!llvm.ptr) -> !llvm.ptr, i8
    %nh17 = arith.constant 17 : i8
    llvm.store %nh17, %q6 : i8, !llvm.ptr
    %q7 = llvm.getelementptr %q[7] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %hl, %q7 : i8, !llvm.ptr
    %q8 = llvm.getelementptr %q[8] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @ipa_copy(%q8, %me) : (!llvm.ptr, !llvm.ptr) -> ()
    %q24 = llvm.getelementptr %q[24] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @ipa_copy(%q24, %peer) : (!llvm.ptr, !llvm.ptr) -> ()
    %u = llvm.getelementptr %q[40] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%u, %sport) : (!llvm.ptr, i64) -> ()
    %u2 = llvm.getelementptr %u[2] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%u2, %dport) : (!llvm.ptr, i64) -> ()
    %u4 = llvm.getelementptr %u[4] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%u4, %c8) : (!llvm.ptr, i64) -> ()
    // Parsed view, checksum marked valid (flags: CSUM_VALID | IPv6).
    %c0 = arith.constant 0 : i64
    %c58 = arith.constant 58 : i64
    layout.store %c0, %pkt, @pkt::@l3_off : i64, !llvm.ptr
    layout.store %c40, %pkt, @pkt::@l4_off : i64, !llvm.ptr
    layout.store %c58, %pkt, @pkt::@proto : i64, !llvm.ptr
    layout.store %c9, %pkt, @pkt::@flags : i64, !llvm.ptr
    layout.store %c56, %pkt, @pkt::@l4_len : i64, !llvm.ptr
    llvm.call @icmp6_input(%pkt) : (!llvm.ptr) -> ()
    return
  }

  // Adds address a16 with prefix length plen unless it is ours already;
  // true when it was added.
  func.func private @t_own(%a: !llvm.ptr, %plen: i64) -> i1 {
    %have = llvm.call @net_addr_is_local(%a) : (!llvm.ptr) -> i1
    %true = arith.constant true
    %need = arith.xori %have, %true : i1
    scf.if %need {
      %e = llvm.call @net_addr_add(%a, %plen) : (!llvm.ptr, i64) -> i64
    }
    return %need : i1
  }

  func.func private @t_err_cb(%ctx: !llvm.ptr, %s: !llvm.ptr, %err: i64, %addr: !llvm.ptr, %port: i64, %info: i64) {
    %c1 = arith.constant 1 : i64
    %gc = llvm.mlir.addressof @cb_calls : !llvm.ptr
    %o = llvm.atomicrmw add %gc, %c1 acq_rel : !llvm.ptr, i64
    %ge = llvm.mlir.addressof @cb_err : !llvm.ptr
    llvm.store %err, %ge : i64, !llvm.ptr
    %gp = llvm.mlir.addressof @cb_port : !llvm.ptr
    llvm.store %port, %gp : i64, !llvm.ptr
    %a = llvm.call @ipa_get4(%addr) : (!llvm.ptr) -> i64
    %ga = llvm.mlir.addressof @cb_addr : !llvm.ptr
    llvm.store %a, %ga : i64, !llvm.ptr
    return
  }

  // udp_recvfrom with a 2 s timeout (a receiver blocked when the error
  // arrives).
  func.func private @t_rx_task(%s: !llvm.ptr) -> i64 {
    %c16 = arith.constant 16 : i64
    %to = arith.constant 2000000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %r = llvm.call @udp_recvfrom(%s, %buf, %c16, %null, %null, %to) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @test_udp_icmp_errors() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c128 = arith.constant 128 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %local = arith.constant 3221225985 : i64
    %peer = arith.constant 3325256724 : i64
    %peer2 = arith.constant 3325256725 : i64
    %dport = arith.constant 9999 : i64
    %eagain = arith.constant -11 : i64
    %erefused = arith.constant -111 : i64
    %ehost = arith.constant -113 : i64
    %emsg = arith.constant -90 : i64
    %ms20 = arith.constant 20000000 : i64
    %me = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    llvm.call @ipa_set4(%me, %local) : (!llvm.ptr, i64) -> ()
    %added = func.call @t_own(%me, %c128) : (!llvm.ptr, i64) -> i1
    %pa = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    llvm.call @ipa_set4(%pa, %peer) : (!llvm.ptr, i64) -> ()
    %buf = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    // Connected socket.
    %s = llvm.call @udp_open() : () -> !llvm.ptr
    %cn = llvm.call @udp_connect(%s, %pa, %dport) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %cn, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %lp = llvm.call @udp_local_port(%s) : (!llvm.ptr) -> i64
    func.call @t_icmp4_err(%c3, %c3, %c0, %local, %peer, %c17, %lp, %dport, %c0) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    %r1 = llvm.call @udp_recvfrom(%s, %buf, %c16, %null, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %r1, %erefused, %c3) : (i64, i64, i64, i64) -> i64
    %r2 = llvm.call @udp_recvfrom(%s, %buf, %c16, %null, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %r2, %eagain, %c4) : (i64, i64, i64, i64) -> i64
    // Host Unreachable: the next send reports it.
    %c1u = arith.constant 1 : i64
    func.call @t_icmp4_err(%c3, %c1u, %c0, %local, %peer, %c17, %lp, %dport, %c0) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    %w1 = llvm.call @udp_sendto(%s, %null, %c0, %buf, %c4) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %c5 = arith.constant 5 : i64
    %a4 = func.call @t_expect_eq(%a3, %w1, %ehost, %c5) : (i64, i64, i64, i64) -> i64
    // Another peer port: no socket, ignored.
    %i0 = llvm.call @icmp4_stat(%c4) : (i64) -> i64
    %c7 = arith.constant 7 : i64
    %ig0 = llvm.call @icmp4_stat(%c7) : (i64) -> i64
    %other = arith.constant 9998 : i64
    func.call @t_icmp4_err(%c3, %c3, %c0, %local, %peer, %c17, %lp, %other, %c0) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    %ig1 = llvm.call @icmp4_stat(%c7) : (i64) -> i64
    %igd = arith.subi %ig1, %ig0 : i64
    %c6 = arith.constant 6 : i64
    %a5 = func.call @t_expect_eq(%a4, %igd, %c1, %c6) : (i64, i64, i64, i64) -> i64
    %r3 = llvm.call @udp_recvfrom(%s, %buf, %c16, %null, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %r3, %eagain, %c7) : (i64, i64, i64, i64) -> i64
    // A blocked receiver wakes with the error.
    %task = work.spawn @t_rx_task(%s) io
    %sl = llvm.call @sleep_ns(%ms20) : (i64) -> i1
    func.call @t_icmp4_err(%c3, %c3, %c0, %local, %peer, %c17, %lp, %dport, %c0) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    %tr = work.join %task
    %c8 = arith.constant 8 : i64
    %a7 = func.call @t_expect_eq(%a6, %tr, %erefused, %c8) : (i64, i64, i64, i64) -> i64
    llvm.call @udp_close(%s) : (!llvm.ptr) -> ()
    // Unconnected socket with an error callback: not latched.
    %u = llvm.call @udp_open() : () -> !llvm.ptr
    %b = llvm.call @udp_bind(%u, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %up = llvm.call @udp_local_port(%u) : (!llvm.ptr) -> i64
    %cb = work.fn_addr @t_err_cb
    llvm.call @udp_set_err_callback(%u, %cb, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %gc = llvm.mlir.addressof @cb_calls : !llvm.ptr
    llvm.store %c0, %gc : i64, !llvm.ptr
    %p7777 = arith.constant 7777 : i64
    func.call @t_icmp4_err(%c3, %c3, %c0, %local, %peer, %c17, %up, %p7777, %c0) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    %calls = llvm.load %gc : !llvm.ptr -> i64
    %c9 = arith.constant 9 : i64
    %a8 = func.call @t_expect_eq(%a7, %calls, %c1, %c9) : (i64, i64, i64, i64) -> i64
    %ge = llvm.mlir.addressof @cb_err : !llvm.ptr
    %cbe = llvm.load %ge : !llvm.ptr -> i64
    %c10 = arith.constant 10 : i64
    %a9 = func.call @t_expect_eq(%a8, %cbe, %erefused, %c10) : (i64, i64, i64, i64) -> i64
    %gp = llvm.mlir.addressof @cb_port : !llvm.ptr
    %cbp = llvm.load %gp : !llvm.ptr -> i64
    %c11 = arith.constant 11 : i64
    %a10 = func.call @t_expect_eq(%a9, %cbp, %p7777, %c11) : (i64, i64, i64, i64) -> i64
    %ga = llvm.mlir.addressof @cb_addr : !llvm.ptr
    %cba = llvm.load %ga : !llvm.ptr -> i64
    %c12 = arith.constant 12 : i64
    %a11 = func.call @t_expect_eq(%a10, %cba, %peer, %c12) : (i64, i64, i64, i64) -> i64
    %r4 = llvm.call @udp_recvfrom(%u, %buf, %c16, %null, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %c13 = arith.constant 13 : i64
    %a12 = func.call @t_expect_eq(%a11, %r4, %eagain, %c13) : (i64, i64, i64, i64) -> i64
    llvm.call @udp_close(%u) : (!llvm.ptr) -> ()
    // Fragmentation Needed (next-hop MTU 1000): -EMSGSIZE for a socket
    // that set DF, nothing for one that lets IP fragment; the path MTU
    // drops either way.
    %pb = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    llvm.call @ipa_set4(%pb, %peer2) : (!llvm.ptr, i64) -> ()
    %d = llvm.call @udp_open() : () -> !llvm.ptr
    %f = llvm.call @udp_open() : () -> !llvm.ptr
    llvm.call @udp_set_dontfrag(%d, %c1) : (!llvm.ptr, i64) -> ()
    %cd = llvm.call @udp_connect(%d, %pb, %dport) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %cf = llvm.call @udp_connect(%f, %pb, %dport) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %dp = llvm.call @udp_local_port(%d) : (!llvm.ptr) -> i64
    %fp = llvm.call @udp_local_port(%f) : (!llvm.ptr) -> i64
    %mtu = arith.constant 1000 : i64
    func.call @t_icmp4_err(%c3, %c4, %mtu, %local, %peer2, %c17, %dp, %dport, %c0) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    func.call @t_icmp4_err(%c3, %c4, %mtu, %local, %peer2, %c17, %fp, %dport, %c0) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    %r5 = llvm.call @udp_recvfrom(%d, %buf, %c16, %null, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %c14 = arith.constant 14 : i64
    %a13 = func.call @t_expect_eq(%a12, %r5, %emsg, %c14) : (i64, i64, i64, i64) -> i64
    %r6 = llvm.call @udp_recvfrom(%f, %buf, %c16, %null, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %c15 = arith.constant 15 : i64
    %a14 = func.call @t_expect_eq(%a13, %r6, %eagain, %c15) : (i64, i64, i64, i64) -> i64
    %pm = llvm.call @pmtu_get(%pb) : (!llvm.ptr) -> i64
    %a15 = func.call @t_expect_eq(%a14, %pm, %mtu, %c16) : (i64, i64, i64, i64) -> i64
    %i1 = llvm.call @icmp4_stat(%c4) : (i64) -> i64
    %id = arith.subi %i1, %i0 : i64
    %two = arith.constant 2 : i64
    %a16 = func.call @t_expect_eq(%a15, %id, %two, %c17) : (i64, i64, i64, i64) -> i64
    llvm.call @udp_close(%d) : (!llvm.ptr) -> ()
    llvm.call @udp_close(%f) : (!llvm.ptr) -> ()
    scf.if %added {
      %e = llvm.call @net_addr_del(%me) : (!llvm.ptr) -> i64
    }
    return %a16 : i64
  }

  func.func @test_udp_icmp6_errors() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c128 = arith.constant 128 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %dport = arith.constant 9999 : i64
    %eagain = arith.constant -11 : i64
    %erefused = arith.constant -111 : i64
    %eacces = arith.constant -13 : i64
    %me = llvm.mlir.addressof @me6 : !llvm.ptr
    %peer = llvm.mlir.addressof @peer6 : !llvm.ptr
    %added = func.call @t_own(%me, %c128) : (!llvm.ptr, i64) -> i1
    %buf = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %s = llvm.call @udp_open() : () -> !llvm.ptr
    %cn = llvm.call @udp_connect(%s, %peer, %dport) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %cn, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %lp = llvm.call @udp_local_port(%s) : (!llvm.ptr) -> i64
    func.call @t_icmp6_err(%c1, %c4, %lp, %dport) : (i64, i64, i64, i64) -> ()
    %r1 = llvm.call @udp_recvfrom(%s, %buf, %c16, %null, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %r1, %erefused, %c2) : (i64, i64, i64, i64) -> i64
    %r2 = llvm.call @udp_recvfrom(%s, %buf, %c16, %null, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %r2, %eagain, %c3) : (i64, i64, i64, i64) -> i64
    func.call @t_icmp6_err(%c1, %c1, %lp, %dport) : (i64, i64, i64, i64) -> ()
    %r3 = llvm.call @udp_recvfrom(%s, %buf, %c16, %null, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %r3, %eacces, %c4) : (i64, i64, i64, i64) -> i64
    llvm.call @udp_close(%s) : (!llvm.ptr) -> ()
    scf.if %added {
      %e = llvm.call @net_addr_del(%me) : (!llvm.ptr) -> i64
    }
    return %a4 : i64
  }
}
