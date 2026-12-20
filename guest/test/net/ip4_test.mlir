// IPv4 input safety: overlapping fragments discard the whole datagram
// (RFC 5722 policy shared with IPv6) and headers carrying options other
// than Router Alert (RFC 6398) are dropped and counted (ip4_stat 8);
// test_ip4_frag_end: a last fragment ending before payload already held,
// and an empty non-last fragment, are discarded; test_ip4_secondary
// (case net): a secondary address is unicast, its datagrams loop back.
module {
  llvm.func @ipfrag_input(!llvm.ptr, i1, i64, i64, i1, i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @ip4_input(!llvm.ptr)
  llvm.func @ip4_stat(i64) -> i64
  llvm.func @pkt_alloc() -> !llvm.ptr
  llvm.func @pkt_free(!llvm.ptr)
  llvm.func @pkt_frame(!llvm.ptr) -> !llvm.ptr
  llvm.func @pkt_put(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @be16_st(!llvm.ptr, i64)
  llvm.func @be32_st(!llvm.ptr, i64)
  llvm.func @inet_csum_add(i64, !llvm.ptr, i64) -> i64
  llvm.func @inet_csum_fold(i64) -> i64
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @net_addr_add(!llvm.ptr, i64) -> i64
  llvm.func @net_addr_del(!llvm.ptr) -> i64
  llvm.func @net_addr_is_local(!llvm.ptr) -> i1
  llvm.func @net_addr_class(!llvm.ptr) -> i64
  llvm.func @udp_open() -> !llvm.ptr
  llvm.func @udp_close(!llvm.ptr)
  llvm.func @udp_bind(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @udp_local_port(!llvm.ptr) -> i64
  llvm.func @udp_sendto(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @udp_recvfrom(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64

  // Ethernet + IPv4 header of `hl` bytes (192.0.2.1 -> 192.0.2.2, UDP) +
  // `n` zero payload bytes; options area zeroed. Returns the pkt.
  func.func private @t_pkt(%hl: i64, %n: i64, %id: i64, %frag: i64) -> !llvm.ptr {
    %c14 = arith.constant 14 : i64
    %c32 = arith.constant 32 : i64
    %p = llvm.call @pkt_alloc() : () -> !llvm.ptr
    %h0 = arith.addi %c14, %hl : i64
    %tot = arith.addi %h0, %n : i64
    %f = llvm.call @pkt_put(%p, %tot) : (!llvm.ptr, i64) -> !llvm.ptr
    %z = arith.constant 0 : i8
    %u = llvm.call @memset(%f, %z, %tot) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %et = llvm.getelementptr %f[12] : (!llvm.ptr) -> !llvm.ptr, i8
    %ipv4 = arith.constant 2048 : i64
    llvm.call @be16_st(%et, %ipv4) : (!llvm.ptr, i64) -> ()
    %h = llvm.getelementptr %f[14] : (!llvm.ptr) -> !llvm.ptr, i8
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %w = arith.divui %hl, %c4 : i64
    %vb = arith.ori %w, %c64 : i64
    %v8 = arith.trunci %vb : i64 to i8
    llvm.store %v8, %h : i8, !llvm.ptr
    %h2 = llvm.getelementptr %h[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %il = arith.addi %hl, %n : i64
    llvm.call @be16_st(%h2, %il) : (!llvm.ptr, i64) -> ()
    %h4 = llvm.getelementptr %h[4] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%h4, %id) : (!llvm.ptr, i64) -> ()
    %h6 = llvm.getelementptr %h[6] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%h6, %frag) : (!llvm.ptr, i64) -> ()
    %h8 = llvm.getelementptr %h[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %ttl = arith.constant 64 : i8
    llvm.store %ttl, %h8 : i8, !llvm.ptr
    %h9 = llvm.getelementptr %h[9] : (!llvm.ptr) -> !llvm.ptr, i8
    %pr = arith.constant 17 : i8
    llvm.store %pr, %h9 : i8, !llvm.ptr
    %h12 = llvm.getelementptr %h[12] : (!llvm.ptr) -> !llvm.ptr, i8
    %s = arith.constant 3221225985 : i64
    llvm.call @be32_st(%h12, %s) : (!llvm.ptr, i64) -> ()
    %h16 = llvm.getelementptr %h[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %d = arith.constant 3221225986 : i64
    llvm.call @be32_st(%h16, %d) : (!llvm.ptr, i64) -> ()
    // Parsed view as ip4_input leaves it: l3_off 14.
    %pp = llvm.getelementptr %p[%c32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %c14, %pp : i64, !llvm.ptr
    return %p : !llvm.ptr
  }

  // Fragment of datagram `id` carrying payload [off, end).
  func.func private @t_frag(%id: i64, %off: i64, %end: i64, %more: i1) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c17 = arith.constant 17 : i64
    %c20 = arith.constant 20 : i64
    %n = arith.subi %end, %off : i64
    %fo = arith.divui %off, %c8 : i64
    %mf = arith.constant 8192 : i64
    %mb = arith.select %more, %mf, %c0 : i64
    %fr = arith.ori %fo, %mb : i64
    %p = func.call @t_pkt(%c20, %n, %id, %fr) : (i64, i64, i64, i64) -> !llvm.ptr
    %false = arith.constant false
    %q = llvm.call @ipfrag_input(%p, %false, %id, %off, %more, %c20, %c20, %c9, %c17) : (!llvm.ptr, i1, i64, i64, i1, i64, i64, i64, i64) -> !llvm.ptr
    return %q : !llvm.ptr
  }

  // 24-byte header whose single 4-byte option is (type, 4, 0, 0); feeds it
  // to ip4_input and returns the change of ip4_stat(8).
  func.func private @t_opt(%type: i8) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %id = arith.constant 4660 : i64
    %p = func.call @t_pkt(%c24, %c8, %id, %c0) : (i64, i64, i64, i64) -> !llvm.ptr
    %fr = llvm.call @pkt_frame(%p) : (!llvm.ptr) -> !llvm.ptr
    %h = llvm.getelementptr %fr[14] : (!llvm.ptr) -> !llvm.ptr, i8
    %o = llvm.getelementptr %h[20] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %type, %o : i8, !llvm.ptr
    %ol = llvm.getelementptr %h[21] : (!llvm.ptr) -> !llvm.ptr, i8
    %four = arith.constant 4 : i8
    llvm.store %four, %ol : i8, !llvm.ptr
    %s = llvm.call @inet_csum_add(%c0, %h, %c24) : (i64, !llvm.ptr, i64) -> i64
    %ck = llvm.call @inet_csum_fold(%s) : (i64) -> i64
    %h10 = llvm.getelementptr %h[10] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%h10, %ck) : (!llvm.ptr, i64) -> ()
    %b0 = llvm.call @ip4_stat(%c8) : (i64) -> i64
    llvm.call @ip4_input(%p) : (!llvm.ptr) -> ()
    %b1 = llvm.call @ip4_stat(%c8) : (i64) -> i64
    %d = arith.subi %b1, %b0 : i64
    return %d : i64
  }

  func.func @test_ip4_frag_overlap() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %id = arith.constant 23130 : i64
    %d0 = llvm.call @ip4_stat(%c4) : (i64) -> i64
    // [0,16) then the overlapping [8,24): the datagram is discarded.
    %q1 = func.call @t_frag(%id, %c0, %c16, %true) : (i64, i64, i64, i1) -> !llvm.ptr
    %q2 = func.call @t_frag(%id, %c8, %c24, %true) : (i64, i64, i64, i1) -> !llvm.ptr
    %d1 = llvm.call @ip4_stat(%c4) : (i64) -> i64
    %n1 = llvm.icmp "eq" %q1, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %q2, %null : !llvm.ptr
    %dd = arith.subi %d1, %d0 : i64
    %cnt = arith.cmpi eq, %dd, %c1 : i64
    // With the datagram gone, the last fragment alone cannot complete it
    // (an overwriting reassembler would return [0,24) here).
    %q3 = func.call @t_frag(%id, %c16, %c24, %false) : (i64, i64, i64, i1) -> !llvm.ptr
    %n3 = llvm.icmp "eq" %q3, %null : !llvm.ptr
    scf.if %n3 {
    } else {
      llvm.call @pkt_free(%q3) : (!llvm.ptr) -> ()
    }
    // The fresh datagram completes with its first fragment.
    %q4 = func.call @t_frag(%id, %c0, %c16, %true) : (i64, i64, i64, i1) -> !llvm.ptr
    %got4 = llvm.icmp "ne" %q4, %null : !llvm.ptr
    scf.if %got4 {
      llvm.call @pkt_free(%q4) : (!llvm.ptr) -> ()
    }
    // Options: an unknown option (Record Route, 7) is dropped and counted;
    // Router Alert (148) is not.
    %rr = arith.constant 7 : i8
    %ra = arith.constant -108 : i8
    %o1 = func.call @t_opt(%rr) : (i8) -> i64
    %o2 = func.call @t_opt(%ra) : (i8) -> i64
    %ok1 = arith.cmpi eq, %o1, %c1 : i64
    %ok2 = arith.cmpi eq, %o2, %c0 : i64
    %c7 = arith.constant 7 : i64
    %r0 = arith.select %n1, %c0, %c1 : i64
    %r1 = arith.select %n2, %r0, %c7 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %r2 = arith.select %cnt, %r1, %c2 : i64
    %r3 = arith.select %n3, %r2, %c3 : i64
    %r4 = arith.select %got4, %r3, %c4 : i64
    %r5 = arith.select %ok1, %r4, %c5 : i64
    %r6 = arith.select %ok2, %r5, %c6 : i64
    return %r6 : i64
  }

  // 1 when q is null; frees it otherwise.
  func.func private @t_none(%q: !llvm.ptr) -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %q, %null : !llvm.ptr
    scf.if %n {
    } else {
      llvm.call @pkt_free(%q) : (!llvm.ptr) -> ()
    }
    return %n : i1
  }

  // Fragment ends: a last fragment that ends before payload already held
  // discards the datagram (the held pieces would add up to more than its
  // end, and the linear copy for UDP would overflow), and an empty
  // fragment that is not the last is dropped (ip4_stat 4 counts each).
  func.func @test_ip4_frag_end() -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c1000 = arith.constant 1000 : i64
    %true = arith.constant true
    %false = arith.constant false
    %ida = arith.constant 23387 : i64
    %idb = arith.constant 23388 : i64
    %idc = arith.constant 23389 : i64
    %d0 = llvm.call @ip4_stat(%c4) : (i64) -> i64
    // [0,16) and [16,1000), then an empty last fragment at 16.
    %a1 = func.call @t_frag(%ida, %c0, %c16, %true) : (i64, i64, i64, i1) -> !llvm.ptr
    %a2 = func.call @t_frag(%ida, %c16, %c1000, %true) : (i64, i64, i64, i1) -> !llvm.ptr
    %a3 = func.call @t_frag(%ida, %c16, %c16, %false) : (i64, i64, i64, i1) -> !llvm.ptr
    %na1 = func.call @t_none(%a1) : (!llvm.ptr) -> i1
    %na2 = func.call @t_none(%a2) : (!llvm.ptr) -> i1
    %na3 = func.call @t_none(%a3) : (!llvm.ptr) -> i1
    %na12 = arith.andi %na1, %na2 : i1
    %oka = arith.andi %na12, %na3 : i1
    %r1 = func.call @t_expect(%c0, %oka, %c4) : (i64, i1, i64) -> i64
    // [24,32), then a last fragment [0,16): discarded, so [16,24) starts
    // a new datagram instead of completing 32 bytes for a 16-byte end.
    %c1 = func.call @t_frag(%idc, %c24, %c32, %true) : (i64, i64, i64, i1) -> !llvm.ptr
    %c2 = func.call @t_frag(%idc, %c0, %c16, %false) : (i64, i64, i64, i1) -> !llvm.ptr
    %c3 = func.call @t_frag(%idc, %c16, %c24, %true) : (i64, i64, i64, i1) -> !llvm.ptr
    %nc1 = func.call @t_none(%c1) : (!llvm.ptr) -> i1
    %nc2 = func.call @t_none(%c2) : (!llvm.ptr) -> i1
    %nc3 = func.call @t_none(%c3) : (!llvm.ptr) -> i1
    %nc12 = arith.andi %nc1, %nc2 : i1
    %okc = arith.andi %nc12, %nc3 : i1
    %two = arith.constant 2 : i64
    %r2 = func.call @t_expect(%r1, %okc, %two) : (i64, i1, i64) -> i64
    %d1 = llvm.call @ip4_stat(%c4) : (i64) -> i64
    %da = arith.subi %d1, %d0 : i64
    %c2w = arith.constant 2 : i64
    %three = arith.constant 3 : i64
    %r3 = func.call @t_expect_eq(%r2, %da, %c2w, %three) : (i64, i64, i64, i64) -> i64
    // An empty fragment with more fragments to come is dropped.
    %b1 = func.call @t_frag(%idb, %c16, %c16, %true) : (i64, i64, i64, i1) -> !llvm.ptr
    %nb1 = func.call @t_none(%b1) : (!llvm.ptr) -> i1
    %d2 = llvm.call @ip4_stat(%c4) : (i64) -> i64
    %db = arith.subi %d2, %d1 : i64
    %one = arith.constant 1 : i64
    %okb0 = arith.cmpi eq, %db, %one : i64
    %okb = arith.andi %okb0, %nb1 : i1
    %r4 = func.call @t_expect(%r3, %okb, %c4) : (i64, i1, i64) -> i64
    // The new datagram of [16,24) still reassembles: [24,32) last, then
    // [0,16) completes it.
    %e1 = func.call @t_frag(%idc, %c24, %c32, %false) : (i64, i64, i64, i1) -> !llvm.ptr
    %e2 = func.call @t_frag(%idc, %c0, %c16, %true) : (i64, i64, i64, i1) -> !llvm.ptr
    %ne1 = func.call @t_none(%e1) : (!llvm.ptr) -> i1
    %ne2 = func.call @t_none(%e2) : (!llvm.ptr) -> i1
    %t = arith.constant true
    %ge2 = arith.xori %ne2, %t : i1
    %oke = arith.andi %ne1, %ge2 : i1
    %five = arith.constant 5 : i64
    %r5 = func.call @t_expect(%r4, %oke, %five) : (i64, i1, i64) -> i64
    return %r5 : i64
  }

  // A secondary address 192.0.2.1/24 next to the DHCP one: net_addr_class
  // tells our address, the subnet broadcast and 255.255.255.255 apart, and
  // a UDP datagram to the secondary address loops back to a socket bound
  // to it (it used to leave as an Ethernet broadcast, and its receive path
  // flagged it as a broadcast).
  func.func @test_ip4_secondary() -> i64 attributes {test.cases = "net", test.timeout_ms = 20000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %a = llvm.getelementptr %buf[0] : (!llvm.ptr) -> !llvm.ptr, i8
    %bc = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %v4 = arith.constant 3221225985 : i64
    llvm.call @ipa_set4(%a, %v4) : (!llvm.ptr, i64) -> ()
    %had = llvm.call @net_addr_is_local(%a) : (!llvm.ptr) -> i1
    %add = scf.if %had -> (i64) {
      scf.yield %c0 : i64
    } else {
      // /24 of the IPv4-mapped address: 96 + 24.
      %p120 = arith.constant 120 : i64
      %e = llvm.call @net_addr_add(%a, %p120) : (!llvm.ptr, i64) -> i64
      scf.yield %e : i64
    }
    %r1 = func.call @t_expect_eq(%c0, %add, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %k1 = llvm.call @net_addr_class(%a) : (!llvm.ptr) -> i64
    %k1m = arith.andi %k1, %c7 : i64
    %r2 = func.call @t_expect_eq(%r1, %k1m, %c5, %c2) : (i64, i64, i64, i64) -> i64
    %sb = arith.constant 3221226239 : i64
    llvm.call @ipa_set4(%bc, %sb) : (!llvm.ptr, i64) -> ()
    %k2 = llvm.call @net_addr_class(%bc) : (!llvm.ptr) -> i64
    %r3 = func.call @t_expect_eq(%r2, %k2, %c6, %c3) : (i64, i64, i64, i64) -> i64
    %lim = arith.constant 4294967295 : i64
    llvm.call @ipa_set4(%bc, %lim) : (!llvm.ptr, i64) -> ()
    %k3 = llvm.call @net_addr_class(%bc) : (!llvm.ptr) -> i64
    %k3m = arith.andi %k3, %c3 : i64
    %r4 = func.call @t_expect_eq(%r3, %k3m, %c2, %c4) : (i64, i64, i64, i64) -> i64
    // Loopback through the secondary address.
    %rx = llvm.call @udp_open() : () -> !llvm.ptr
    %tx = llvm.call @udp_open() : () -> !llvm.ptr
    %b = llvm.call @udp_bind(%rx, %a, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %port = llvm.call @udp_local_port(%rx) : (!llvm.ptr) -> i64
    %msg = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %word = arith.constant 7022344510934110322 : i64
    llvm.store %word, %msg : i64, !llvm.ptr
    %c8 = arith.constant 8 : i64
    %s = llvm.call @udp_sendto(%tx, %a, %port, %msg, %c8) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %got = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %c16 = arith.constant 16 : i64
    %sec = arith.constant 2000000000 : i64
    %n = llvm.call @udp_recvfrom(%rx, %got, %c16, %null, %null, %sec) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %r5 = func.call @t_expect_eq(%r4, %b, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %r6 = func.call @t_expect_eq(%r5, %s, %c8, %c6) : (i64, i64, i64, i64) -> i64
    %r7 = func.call @t_expect_eq(%r6, %n, %c8, %c7) : (i64, i64, i64, i64) -> i64
    %w = llvm.load %got : !llvm.ptr -> i64
    %c9 = arith.constant 9 : i64
    %r8 = func.call @t_expect_eq(%r7, %w, %word, %c9) : (i64, i64, i64, i64) -> i64
    llvm.call @udp_close(%tx) : (!llvm.ptr) -> ()
    llvm.call @udp_close(%rx) : (!llvm.ptr) -> ()
    scf.if %had {
    } else {
      %d = llvm.call @net_addr_del(%a) : (!llvm.ptr) -> i64
    }
    return %r8 : i64
  }
}
