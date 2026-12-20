// Stack core without the wire: checksums (RFC 1071 example, UDP over IPv4
// and IPv6 with host-computed values), address helpers, longest-prefix
// routing, path MTU, IPv4 fragment reassembly (a fragment chain, no
// payload copy; an ICMP error about it quotes only the head buffer,
// icmp_quote_len) and fragment chains: test_pkt_chain splits an IPv4 + UDP
// frame with 37 payload bytes over a head buffer and two pieces of odd
// lengths (7 + 5 + 25 payload bytes), checks l4_csum_ok across the pieces
// (RFC 1071 byte swap at odd offsets) and its failure after one flipped
// byte, pkt_pullup's linear copy, and pkt_trim into the second piece.
// test_stack_csum_bench checks inet_csum_add (and inet_csum_add_at at an
// odd offset) against a byte-at-a-time reference at start offsets 0..7
// and lengths 0..80, 1500 and 65535, and prints its speed
// (bench: inet_csum 1500 B X, 65536 B Y cycles/KiB).
module {
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @l4_csum_ok(!llvm.ptr) -> i1
  llvm.func @pkt_trim(!llvm.ptr, i64)
  llvm.func @pkt_linear_len(!llvm.ptr) -> i64
  llvm.func @inet_csum_add(i64, !llvm.ptr, i64) -> i64
  llvm.func @inet_csum_fold(i64) -> i64
  llvm.func @inet_csum_add_at(i64, !llvm.ptr, i64, i1) -> i64
  llvm.func @inet_pseudo_sum(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @l4_csum_fill(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i1)
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @ipa_get4(!llvm.ptr) -> i64
  llvm.func @ipa_is4(!llvm.ptr) -> i1
  llvm.func @ipa_eq(!llvm.ptr, !llvm.ptr) -> i1
  llvm.func @ipa_copy(!llvm.ptr, !llvm.ptr)
  llvm.func @ipa_is_unspec(!llvm.ptr) -> i1
  llvm.func @route_add(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @route_del(!llvm.ptr, i64) -> i64
  llvm.func @route_lookup(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @pmtu_get(!llvm.ptr) -> i64
  llvm.func @pmtu_update(!llvm.ptr, i64)
  llvm.func @net_mtu() -> i64
  llvm.func @ipfrag_input(!llvm.ptr, i1, i64, i64, i1, i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @pkt_pullup(!llvm.ptr) -> !llvm.ptr
  llvm.func @icmp_quote_len(!llvm.ptr, i64) -> i64
  llvm.func @pkt_alloc() -> !llvm.ptr
  llvm.func @pkt_free(!llvm.ptr)
  llvm.func @pkt_frame(!llvm.ptr) -> !llvm.ptr
  llvm.func @pkt_len(!llvm.ptr) -> i64
  llvm.func @pkt_put(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @pkt_push(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @be16_ld(!llvm.ptr) -> i64
  llvm.func @be16_st(!llvm.ptr, i64)
  llvm.func @be32_st(!llvm.ptr, i64)
  llvm.func @be32_ld(!llvm.ptr) -> i64
  llvm.func @be64_ld(!llvm.ptr) -> i64
  llvm.func @be64_st(!llvm.ptr, i64)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putc(i8)
  llvm.func @putu64(i64)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @t_fill_bytes(!llvm.ptr, i64, i64)
  llvm.mlir.global internal constant @m_csb0("bench: inet_csum 1500 B \00")
  llvm.mlir.global internal constant @m_csb1(", 65536 B \00")
  llvm.mlir.global internal constant @m_csb2(" cycles/KiB\0A\00")
  llvm.mlir.global internal constant @rfc1071("\00\01\F2\03\F4\F5\F6\F7")
  llvm.mlir.global internal constant @udp_ping("\04\D2\00\07\00\0C\00\00ping")
  llvm.mlir.global internal constant @ll1("\FE\80\00\00\00\00\00\00\00\00\00\00\00\00\00\01")
  llvm.mlir.global internal constant @ll2("\FE\80\00\00\00\00\00\00\00\00\00\00\00\00\00\02")
  llvm.mlir.global internal constant @db8("\20\01\0D\B8\00\00\00\00\00\00\00\00\00\00\00\00")
  llvm.mlir.global internal constant @db8x("\20\01\0D\B8\00\01\00\00\00\00\00\00\00\00\00\05")

  func.func @test_stack_csum() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c17 = arith.constant 17 : i64
    %v = llvm.mlir.addressof @rfc1071 : !llvm.ptr
    %s1 = llvm.call @inet_csum_add(%c0, %v, %c8) : (i64, !llvm.ptr, i64) -> i64
    %k1 = llvm.call @inet_csum_fold(%s1) : (i64) -> i64
    %w1 = arith.constant 8717 : i64
    %a1 = func.call @t_expect_eq(%c0, %k1, %w1, %c1) : (i64, i64, i64, i64) -> i64
    // Odd length: the last byte is padded with a zero byte.
    %s2 = llvm.call @inet_csum_add(%c0, %v, %c7) : (i64, !llvm.ptr, i64) -> i64
    %k2 = llvm.call @inet_csum_fold(%s2) : (i64) -> i64
    %w2 = arith.constant 8964 : i64
    %c2 = arith.constant 2 : i64
    %a2 = func.call @t_expect_eq(%a1, %k2, %w2, %c2) : (i64, i64, i64, i64) -> i64
    // UDP 1234 -> 7 "ping", 10.0.2.15 -> 10.0.2.2: checksum 0x041c.
    %buf = llvm.call @pkt_alloc() : () -> !llvm.ptr
    %src = llvm.getelementptr %buf[1024] : (!llvm.ptr) -> !llvm.ptr, i8
    %dst = llvm.getelementptr %buf[1040] : (!llvm.ptr) -> !llvm.ptr, i8
    %s4 = arith.constant 167772687 : i64
    %d4 = arith.constant 167772674 : i64
    llvm.call @ipa_set4(%src, %s4) : (!llvm.ptr, i64) -> ()
    llvm.call @ipa_set4(%dst, %d4) : (!llvm.ptr, i64) -> ()
    %ps = llvm.call @inet_pseudo_sum(%src, %dst, %c17, %c12) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %u = llvm.mlir.addressof @udp_ping : !llvm.ptr
    %s3 = llvm.call @inet_csum_add(%ps, %u, %c12) : (i64, !llvm.ptr, i64) -> i64
    %k3 = llvm.call @inet_csum_fold(%s3) : (i64) -> i64
    %w3 = arith.constant 1052 : i64
    %c3 = arith.constant 3 : i64
    %a3 = func.call @t_expect_eq(%a2, %k3, %w3, %c3) : (i64, i64, i64, i64) -> i64
    // Same datagram over IPv6 fe80::1 -> fe80::2: 0x1f28.
    %l1 = llvm.mlir.addressof @ll1 : !llvm.ptr
    %l2 = llvm.mlir.addressof @ll2 : !llvm.ptr
    %ps6 = llvm.call @inet_pseudo_sum(%l1, %l2, %c17, %c12) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %s6 = llvm.call @inet_csum_add(%ps6, %u, %c12) : (i64, !llvm.ptr, i64) -> i64
    %k6 = llvm.call @inet_csum_fold(%s6) : (i64) -> i64
    %w6 = arith.constant 7976 : i64
    %c4 = arith.constant 4 : i64
    %a4 = func.call @t_expect_eq(%a3, %k6, %w6, %c4) : (i64, i64, i64, i64) -> i64
    // l4_csum_fill in software over a packet holding the datagram.
    %p = llvm.call @pkt_alloc() : () -> !llvm.ptr
    %d = llvm.call @pkt_put(%p, %c12) : (!llvm.ptr, i64) -> !llvm.ptr
    %x = llvm.call @memcpy(%d, %u, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %false = arith.constant false
    llvm.call @l4_csum_fill(%p, %src, %dst, %c17, %c6, %false) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i1) -> ()
    %f = llvm.call @pkt_frame(%p) : (!llvm.ptr) -> !llvm.ptr
    %f6 = llvm.getelementptr %f[6] : (!llvm.ptr) -> !llvm.ptr, i8
    %k5 = llvm.call @be16_ld(%f6) : (!llvm.ptr) -> i64
    %c5 = arith.constant 5 : i64
    %a5 = func.call @t_expect_eq(%a4, %k5, %w3, %c5) : (i64, i64, i64, i64) -> i64
    // Verifying over the filled datagram gives 0.
    %s7 = llvm.call @inet_csum_add(%ps, %f, %c12) : (i64, !llvm.ptr, i64) -> i64
    %k7 = llvm.call @inet_csum_fold(%s7) : (i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %k7, %c0, %c6) : (i64, i64, i64, i64) -> i64
    llvm.call @pkt_free(%p) : (!llvm.ptr) -> ()
    llvm.call @pkt_free(%buf) : (!llvm.ptr) -> ()
    return %a6 : i64
  }

  // RFC 1071 reference sum: one byte at a time, big-endian 16-bit words
  // (even offsets the high byte), not folded.
  func.func private @ref_csum(%sum: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %r = func.call @ref_csum_at(%sum, %p, %n, %c0) : (i64, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  // The same for bytes that start at offset parity ph (0 even, 1 odd).
  func.func private @ref_csum_at(%sum: i64, %p: !llvm.ptr, %n: i64, %ph: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %s = scf.for %i = %c0 to %n step %c1 iter_args(%a = %sum) -> (i64) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %q : !llvm.ptr -> i8
      %w = arith.extui %b : i8 to i64
      %at = arith.addi %i, %ph : i64
      %odd = arith.andi %at, %c1 : i64
      %even = arith.cmpi eq, %odd, %c0 : i64
      %hi = arith.shli %w, %c8 : i64
      %v = arith.select %even, %hi, %w : i64
      %a1 = arith.addi %a, %v : i64
      scf.yield %a1 : i64
    }
    return %s : i64
  }

  // TSC cycles per KiB of inet_csum_add over n bytes at p, best of 7 runs
  // of 64 sums (one byte rewritten per sum so no sum can be reused).
  func.func private @csum_cycles(%p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c64 = arith.constant 64 : i64
    %c1024 = arith.constant 1024 : i64
    %max = arith.constant -1 : i64
    // Each sum is stored (volatile) before the closing rdtsc, so no sum
    // can be scheduled past it.
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %best:2 = scf.for %k = %c0 to %c7 step %c1 iter_args(%b = %max, %sink = %c0) -> (i64, i64) : i64 {
      %t0 = native.rdtsc
      %s = scf.for %r = %c0 to %c64 step %c1 iter_args(%a = %sink) -> (i64) : i64 {
        %v = arith.trunci %r : i64 to i8
        llvm.store volatile %v, %p : i8, !llvm.ptr
        %x = llvm.call @inet_csum_add(%a, %p, %n) : (i64, !llvm.ptr, i64) -> i64
        %f = llvm.call @inet_csum_fold(%x) : (i64) -> i64
        llvm.store volatile %f, %out : i64, !llvm.ptr
        scf.yield %f : i64
      }
      %t1 = native.rdtsc
      %d = arith.subi %t1, %t0 : i64
      %b1 = arith.minui %b, %d : i64
      scf.yield %b1, %s : i64, i64
    }
    %bytes = arith.muli %n, %c64 : i64
    %x = arith.muli %best#0, %c1024 : i64
    %r = arith.divui %x, %bytes : i64
    return %r : i64
  }

  // inet_csum_add against the byte-at-a-time reference at every start
  // offset 0..7 and length 0..80 (two seeds each), then 1500 and 65535
  // bytes; prints TSC cycles per KiB, best of 7:
  //   bench: inet_csum 1500 B X, 65536 B Y cycles/KiB
  func.func @test_stack_csum_bench() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c81 = arith.constant 81 : i64
    %n1500 = arith.constant 1500 : i64
    %n64k = arith.constant 65536 : i64
    %n64km1 = arith.constant 65535 : i64
    %cap = arith.constant 65552 : i64
    %seed = arith.constant 88172645463325252 : i64
    %big = arith.constant 4886718345 : i64
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    func.call @t_fill_bytes(%buf, %cap, %seed) : (!llvm.ptr, i64, i64) -> ()
    %e1 = scf.for %o = %c0 to %c8 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %eo = scf.for %n = %c0 to %c81 step %c1 iter_args(%ei = %e) -> (i64) : i64 {
        %sd = arith.muli %n, %big : i64
        %got0 = llvm.call @inet_csum_add(%c0, %p, %n) : (i64, !llvm.ptr, i64) -> i64
        %want0 = func.call @ref_csum(%c0, %p, %n) : (i64, !llvm.ptr, i64) -> i64
        %got1 = llvm.call @inet_csum_add(%sd, %p, %n) : (i64, !llvm.ptr, i64) -> i64
        %want1 = func.call @ref_csum(%sd, %p, %n) : (i64, !llvm.ptr, i64) -> i64
        %g0 = llvm.call @inet_csum_fold(%got0) : (i64) -> i64
        %w0 = llvm.call @inet_csum_fold(%want0) : (i64) -> i64
        %g1 = llvm.call @inet_csum_fold(%got1) : (i64) -> i64
        %w1 = llvm.call @inet_csum_fold(%want1) : (i64) -> i64
        %ok0 = arith.cmpi eq, %g0, %w0 : i64
        %ok1 = arith.cmpi eq, %g1, %w1 : i64
        // The same bytes as a piece at an odd offset of the summed data.
        %true = arith.constant true
        %got2 = llvm.call @inet_csum_add_at(%sd, %p, %n, %true) : (i64, !llvm.ptr, i64, i1) -> i64
        %want2 = func.call @ref_csum_at(%sd, %p, %n, %c1) : (i64, !llvm.ptr, i64, i64) -> i64
        %g2 = llvm.call @inet_csum_fold(%got2) : (i64) -> i64
        %w2 = llvm.call @inet_csum_fold(%want2) : (i64) -> i64
        %ok2 = arith.cmpi eq, %g2, %w2 : i64
        %ok01 = arith.andi %ok0, %ok1 : i1
        %ok = arith.andi %ok01, %ok2 : i1
        %e2 = func.call @t_expect(%ei, %ok, %c1) : (i64, i1, i64) -> i64
        scf.yield %e2 : i64
      }
      scf.yield %eo : i64
    }
    %p1 = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %ga = llvm.call @inet_csum_add(%c0, %p1, %n1500) : (i64, !llvm.ptr, i64) -> i64
    %wa = func.call @ref_csum(%c0, %p1, %n1500) : (i64, !llvm.ptr, i64) -> i64
    %fga = llvm.call @inet_csum_fold(%ga) : (i64) -> i64
    %fwa = llvm.call @inet_csum_fold(%wa) : (i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %fga, %fwa, %c2) : (i64, i64, i64, i64) -> i64
    %gb = llvm.call @inet_csum_add(%c0, %buf, %n64km1) : (i64, !llvm.ptr, i64) -> i64
    %wb = func.call @ref_csum(%c0, %buf, %n64km1) : (i64, !llvm.ptr, i64) -> i64
    %fgb = llvm.call @inet_csum_fold(%gb) : (i64) -> i64
    %fwb = llvm.call @inet_csum_fold(%wb) : (i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %fgb, %fwb, %c3) : (i64, i64, i64, i64) -> i64
    // Frames: the IP header at 14 (2 mod 4) after the Ethernet header.
    %p14 = llvm.getelementptr %buf[14] : (!llvm.ptr) -> !llvm.ptr, i8
    %k1 = func.call @csum_cycles(%p14, %n1500) : (!llvm.ptr, i64) -> i64
    %k2 = func.call @csum_cycles(%buf, %n64k) : (!llvm.ptr, i64) -> i64
    %m0 = llvm.mlir.addressof @m_csb0 : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%k1) : (i64) -> ()
    %m1 = llvm.mlir.addressof @m_csb1 : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%k2) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_csb2 : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %e3 : i64
  }

  func.func @test_stack_ipa() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %buf = llvm.call @pkt_alloc() : () -> !llvm.ptr
    %a = llvm.getelementptr %buf[512] : (!llvm.ptr) -> !llvm.ptr, i8
    %b = llvm.getelementptr %buf[528] : (!llvm.ptr) -> !llvm.ptr, i8
    %v = arith.constant 3221225985 : i64
    llvm.call @ipa_set4(%a, %v) : (!llvm.ptr, i64) -> ()
    // ::ffff:192.0.2.1 = bytes 0..9 zero, ff ff, c0 00 02 01.
    %hi = llvm.call @be64_ld(%a) : (!llvm.ptr) -> i64
    %a8 = llvm.getelementptr %a[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %lo = llvm.call @be64_ld(%a8) : (!llvm.ptr) -> i64
    %wlo = arith.constant 281473902969345 : i64
    %r1 = func.call @t_expect_eq(%c0, %hi, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %r2 = func.call @t_expect_eq(%r1, %lo, %wlo, %c2) : (i64, i64, i64, i64) -> i64
    %g = llvm.call @ipa_get4(%a) : (!llvm.ptr) -> i64
    %r3 = func.call @t_expect_eq(%r2, %g, %v, %c3) : (i64, i64, i64, i64) -> i64
    %is4 = llvm.call @ipa_is4(%a) : (!llvm.ptr) -> i1
    %i4 = arith.extui %is4 : i1 to i64
    %r4 = func.call @t_expect_eq(%r3, %i4, %c1, %c4) : (i64, i64, i64, i64) -> i64
    %l1 = llvm.mlir.addressof @ll1 : !llvm.ptr
    %is6 = llvm.call @ipa_is4(%l1) : (!llvm.ptr) -> i1
    %i6 = arith.extui %is6 : i1 to i64
    %r5 = func.call @t_expect_eq(%r4, %i6, %c0, %c5) : (i64, i64, i64, i64) -> i64
    llvm.call @ipa_copy(%b, %a) : (!llvm.ptr, !llvm.ptr) -> ()
    %eq = llvm.call @ipa_eq(%a, %b) : (!llvm.ptr, !llvm.ptr) -> i1
    %e = arith.extui %eq : i1 to i64
    %c6 = arith.constant 6 : i64
    %r6 = func.call @t_expect_eq(%r5, %e, %c1, %c6) : (i64, i64, i64, i64) -> i64
    %u0 = llvm.call @ipa_is_unspec(%a) : (!llvm.ptr) -> i1
    %u0i = arith.extui %u0 : i1 to i64
    %c7 = arith.constant 7 : i64
    %r7 = func.call @t_expect_eq(%r6, %u0i, %c0, %c7) : (i64, i64, i64, i64) -> i64
    llvm.call @ipa_set4(%b, %c0) : (!llvm.ptr, i64) -> ()
    %u1 = llvm.call @ipa_is_unspec(%b) : (!llvm.ptr) -> i1
    %u1i = arith.extui %u1 : i1 to i64
    %c8 = arith.constant 8 : i64
    %r8 = func.call @t_expect_eq(%r7, %u1i, %c1, %c8) : (i64, i64, i64, i64) -> i64
    llvm.call @pkt_free(%buf) : (!llvm.ptr) -> ()
    return %r8 : i64
  }

  // Routes in TEST-NET ranges (RFC 5737, RFC 3849) on top of whatever the
  // live configuration holds.
  func.func @test_stack_route() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %buf = llvm.call @pkt_alloc() : () -> !llvm.ptr
    %net = llvm.getelementptr %buf[512] : (!llvm.ptr) -> !llvm.ptr, i8
    %gw = llvm.getelementptr %buf[528] : (!llvm.ptr) -> !llvm.ptr, i8
    %dst = llvm.getelementptr %buf[544] : (!llvm.ptr) -> !llvm.ptr, i8
    %nh = llvm.getelementptr %buf[560] : (!llvm.ptr) -> !llvm.ptr, i8
    %src = llvm.getelementptr %buf[576] : (!llvm.ptr) -> !llvm.ptr, i8
    %sub = llvm.getelementptr %buf[592] : (!llvm.ptr) -> !llvm.ptr, i8
    // 198.18.0.0/15 via 192.0.2.77; 198.18.5.0/24 on-link.
    %n15 = arith.constant 3323068416 : i64
    %g77 = arith.constant 3221226061 : i64
    %n24 = arith.constant 3323069696 : i64
    %d1 = arith.constant 3323069701 : i64
    %d2 = arith.constant 3323185153 : i64
    llvm.call @ipa_set4(%net, %n15) : (!llvm.ptr, i64) -> ()
    llvm.call @ipa_set4(%gw, %g77) : (!llvm.ptr, i64) -> ()
    llvm.call @ipa_set4(%sub, %n24) : (!llvm.ptr, i64) -> ()
    %p15 = arith.constant 111 : i64
    %p24 = arith.constant 120 : i64
    %x1 = llvm.call @route_add(%net, %p15, %gw, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r1 = func.call @t_expect_eq(%c0, %x1, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %null = llvm.mlir.zero : !llvm.ptr
    %x2 = llvm.call @route_add(%sub, %p24, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %c2 = arith.constant 2 : i64
    %r2 = func.call @t_expect_eq(%r1, %x2, %c0, %c2) : (i64, i64, i64, i64) -> i64
    // 198.18.5.5 matches the /24: on-link, next hop = destination.
    llvm.call @ipa_set4(%dst, %d1) : (!llvm.ptr, i64) -> ()
    %l1 = llvm.call @route_lookup(%dst, %nh, %src) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %c3 = arith.constant 3 : i64
    %r3 = func.call @t_expect_eq(%r2, %l1, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %h1 = llvm.call @ipa_get4(%nh) : (!llvm.ptr) -> i64
    %c4 = arith.constant 4 : i64
    %r4 = func.call @t_expect_eq(%r3, %h1, %d1, %c4) : (i64, i64, i64, i64) -> i64
    // 198.19.200.1 only matches the /15: via the gateway.
    llvm.call @ipa_set4(%dst, %d2) : (!llvm.ptr, i64) -> ()
    %l2 = llvm.call @route_lookup(%dst, %nh, %src) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %h2 = llvm.call @ipa_get4(%nh) : (!llvm.ptr) -> i64
    %c5 = arith.constant 5 : i64
    %r5 = func.call @t_expect_eq(%r4, %h2, %g77, %c5) : (i64, i64, i64, i64) -> i64
    // Re-adding the /15 replaces it (no duplicate), deleting needs the
    // exact prefix.
    %x3 = llvm.call @route_add(%net, %p15, %gw, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %c6 = arith.constant 6 : i64
    %r6 = func.call @t_expect_eq(%r5, %x3, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %y1 = llvm.call @route_del(%sub, %p24) : (!llvm.ptr, i64) -> i64
    %y2 = llvm.call @route_del(%net, %p15) : (!llvm.ptr, i64) -> i64
    %y3 = llvm.call @route_del(%net, %p15) : (!llvm.ptr, i64) -> i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %enoent = arith.constant -2 : i64
    %r7 = func.call @t_expect_eq(%r6, %y1, %c0, %c7) : (i64, i64, i64, i64) -> i64
    %r8 = func.call @t_expect_eq(%r7, %y2, %c0, %c8) : (i64, i64, i64, i64) -> i64
    %r9 = func.call @t_expect_eq(%r8, %y3, %enoent, %c9) : (i64, i64, i64, i64) -> i64
    // Afterwards 198.19.200.1 no longer goes via 192.0.2.77.
    %l3 = llvm.call @route_lookup(%dst, %nh, %src) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %h3 = llvm.call @ipa_get4(%nh) : (!llvm.ptr) -> i64
    %ok3 = arith.cmpi eq, %l3, %c0 : i64
    %via = arith.cmpi eq, %h3, %g77 : i64
    %stale = arith.andi %ok3, %via : i1
    %stalei = arith.extui %stale : i1 to i64
    %c10 = arith.constant 10 : i64
    %r10 = func.call @t_expect_eq(%r9, %stalei, %c0, %c10) : (i64, i64, i64, i64) -> i64
    // IPv6: 2001:db8::/32 via fe80::1.
    %db8 = llvm.mlir.addressof @db8 : !llvm.ptr
    %db8x = llvm.mlir.addressof @db8x : !llvm.ptr
    %ll1 = llvm.mlir.addressof @ll1 : !llvm.ptr
    %c32 = arith.constant 32 : i64
    %x6 = llvm.call @route_add(%db8, %c32, %ll1, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %c11 = arith.constant 11 : i64
    %r11 = func.call @t_expect_eq(%r10, %x6, %c0, %c11) : (i64, i64, i64, i64) -> i64
    %l6 = llvm.call @route_lookup(%db8x, %nh, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %e6 = llvm.call @ipa_eq(%nh, %ll1) : (!llvm.ptr, !llvm.ptr) -> i1
    %e6i = arith.extui %e6 : i1 to i64
    %c12 = arith.constant 12 : i64
    %r12 = func.call @t_expect_eq(%r11, %e6i, %c1, %c12) : (i64, i64, i64, i64) -> i64
    %y6 = llvm.call @route_del(%db8, %c32) : (!llvm.ptr, i64) -> i64
    %c13 = arith.constant 13 : i64
    %r13 = func.call @t_expect_eq(%r12, %y6, %c0, %c13) : (i64, i64, i64, i64) -> i64
    // Path MTU for 198.51.100.17 (no other test's peer: the cache
    // outlives the test): link MTU, lowered, never raised, floored at 576.
    %pd = arith.constant 3325256721 : i64
    llvm.call @ipa_set4(%dst, %pd) : (!llvm.ptr, i64) -> ()
    %mtu = llvm.call @net_mtu() : () -> i64
    %m0 = llvm.call @pmtu_get(%dst) : (!llvm.ptr) -> i64
    %c14 = arith.constant 14 : i64
    %r14 = func.call @t_expect_eq(%r13, %m0, %mtu, %c14) : (i64, i64, i64, i64) -> i64
    %v1000 = arith.constant 1000 : i64
    %v1400 = arith.constant 1400 : i64
    %v100 = arith.constant 100 : i64
    %v576 = arith.constant 576 : i64
    llvm.call @pmtu_update(%dst, %v1000) : (!llvm.ptr, i64) -> ()
    %m1 = llvm.call @pmtu_get(%dst) : (!llvm.ptr) -> i64
    %c15 = arith.constant 15 : i64
    %r15 = func.call @t_expect_eq(%r14, %m1, %v1000, %c15) : (i64, i64, i64, i64) -> i64
    llvm.call @pmtu_update(%dst, %v1400) : (!llvm.ptr, i64) -> ()
    %m2 = llvm.call @pmtu_get(%dst) : (!llvm.ptr) -> i64
    %c16 = arith.constant 16 : i64
    %r16 = func.call @t_expect_eq(%r15, %m2, %v1000, %c16) : (i64, i64, i64, i64) -> i64
    llvm.call @pmtu_update(%dst, %v100) : (!llvm.ptr, i64) -> ()
    %m3 = llvm.call @pmtu_get(%dst) : (!llvm.ptr) -> i64
    %c17 = arith.constant 17 : i64
    %r17 = func.call @t_expect_eq(%r16, %m3, %v576, %c17) : (i64, i64, i64, i64) -> i64
    llvm.call @pkt_free(%buf) : (!llvm.ptr) -> ()
    return %r17 : i64
  }

  // One IPv4 fragment of a 40-byte UDP payload (bytes 7 i + 3): Ethernet +
  // 20-byte header (id 0x4242, 192.0.2.1 -> 192.0.2.2) + payload[off, end).
  func.func private @fragment(%off: i64, %end: i64, %more: i1) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c14 = arith.constant 14 : i64
    %c20 = arith.constant 20 : i64
    %c34 = arith.constant 34 : i64
    %p = llvm.call @pkt_alloc() : () -> !llvm.ptr
    %n = arith.subi %end, %off : i64
    %tot = arith.addi %n, %c34 : i64
    %f = llvm.call @pkt_put(%p, %tot) : (!llvm.ptr, i64) -> !llvm.ptr
    %z = arith.constant 0 : i8
    %u = llvm.call @memset(%f, %z, %c34) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %et = llvm.getelementptr %f[12] : (!llvm.ptr) -> !llvm.ptr, i8
    %ipv4 = arith.constant 2048 : i64
    llvm.call @be16_st(%et, %ipv4) : (!llvm.ptr, i64) -> ()
    %h = llvm.getelementptr %f[14] : (!llvm.ptr) -> !llvm.ptr, i8
    %vihl = arith.constant 69 : i8
    llvm.store %vihl, %h : i8, !llvm.ptr
    %h2 = llvm.getelementptr %h[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %il = arith.addi %n, %c20 : i64
    llvm.call @be16_st(%h2, %il) : (!llvm.ptr, i64) -> ()
    %h4 = llvm.getelementptr %h[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %id = arith.constant 16962 : i64
    llvm.call @be16_st(%h4, %id) : (!llvm.ptr, i64) -> ()
    %h6 = llvm.getelementptr %h[6] : (!llvm.ptr) -> !llvm.ptr, i8
    %fo = arith.divui %off, %c8 : i64
    %mf = arith.constant 8192 : i64
    %mb = arith.select %more, %mf, %c0 : i64
    %fr = arith.ori %fo, %mb : i64
    llvm.call @be16_st(%h6, %fr) : (!llvm.ptr, i64) -> ()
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
    scf.for %i = %off to %end step %c1 : i64 {
      %v0 = arith.muli %i, %c7 : i64
      %v = arith.addi %v0, %c3 : i64
      %b = arith.trunci %v : i64 to i8
      %rel = arith.subi %i, %off : i64
      %o = arith.addi %rel, %c34 : i64
      %q = llvm.getelementptr %f[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %q : i8, !llvm.ptr
    }
    // Parsed view as ip4_input leaves it: l3_off 14.
    %c32 = arith.constant 32 : i64
    %pp = llvm.getelementptr %p[%c32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %c14, %pp : i64, !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @frag_in(%p: !llvm.ptr, %off: i64, %more: i1) -> !llvm.ptr {
    %c9 = arith.constant 9 : i64
    %c17 = arith.constant 17 : i64
    %c20 = arith.constant 20 : i64
    %id = arith.constant 16962 : i64
    %false = arith.constant false
    %q = llvm.call @ipfrag_input(%p, %false, %id, %off, %more, %c20, %c20, %c9, %c17) : (!llvm.ptr, i1, i64, i64, i1, i64, i64, i64, i64) -> !llvm.ptr
    return %q : !llvm.ptr
  }

  func.func @test_stack_frag() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c32 = arith.constant 32 : i64
    %c34 = arith.constant 34 : i64
    %c40 = arith.constant 40 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    // Last fragment first, then the first, then the middle one.
    %f3 = func.call @fragment(%c32, %c40, %false) : (i64, i64, i1) -> !llvm.ptr
    %f1 = func.call @fragment(%c0, %c16, %true) : (i64, i64, i1) -> !llvm.ptr
    %f2 = func.call @fragment(%c16, %c32, %true) : (i64, i64, i1) -> !llvm.ptr
    %q3 = func.call @frag_in(%f3, %c32, %false) : (!llvm.ptr, i64, i1) -> !llvm.ptr
    %q1 = func.call @frag_in(%f1, %c0, %true) : (!llvm.ptr, i64, i1) -> !llvm.ptr
    %n3 = llvm.icmp "eq" %q3, %null : !llvm.ptr
    %n1 = llvm.icmp "eq" %q1, %null : !llvm.ptr
    %early = arith.andi %n3, %n1 : i1
    %ei = arith.extui %early : i1 to i64
    %r1 = func.call @t_expect_eq(%c0, %ei, %c1, %c1) : (i64, i64, i64, i64) -> i64
    %q0 = func.call @frag_in(%f2, %c16, %true) : (!llvm.ptr, i64, i1) -> !llvm.ptr
    %got = llvm.icmp "ne" %q0, %null : !llvm.ptr
    %gi = arith.extui %got : i1 to i64
    %c2 = arith.constant 2 : i64
    %r2 = func.call @t_expect_eq(%r1, %gi, %c1, %c2) : (i64, i64, i64, i64) -> i64
    %r = scf.if %got -> (i64) {
      // Delivered as a fragment chain: the first fragment's buffer holds
      // the headers and its 16 payload bytes, the other two fragments'
      // 24 bytes are pieces in their own buffers (no copy).
      %fq = layout.load %q0, @pkt::@frag : !llvm.ptr -> !llvm.ptr
      %fln = layout.load %q0, @pkt::@frag_len : !llvm.ptr -> i64
      %chained = llvm.icmp "ne" %fq, %null : !llvm.ptr
      %c10 = arith.constant 10 : i64
      %r2c = func.call @t_expect(%r2, %chained, %c10) : (i64, i1, i64) -> i64
      %c24 = arith.constant 24 : i64
      %c11 = arith.constant 11 : i64
      %r2e = func.call @t_expect_eq(%r2c, %fln, %c24, %c11) : (i64, i64, i64, i64) -> i64
      // An ICMP error about the chain quotes only the head buffer's IP
      // header + 16 payload bytes, not 60 bytes read past them.
      %c14q = arith.constant 14 : i64
      layout.store %c14q, %q0, @pkt::@l3_off : i64, !llvm.ptr
      %room = arith.constant 548 : i64
      %ql = llvm.call @icmp_quote_len(%q0, %room) : (!llvm.ptr, i64) -> i64
      %c36 = arith.constant 36 : i64
      %c12 = arith.constant 12 : i64
      %r2d = func.call @t_expect_eq(%r2e, %ql, %c36, %c12) : (i64, i64, i64, i64) -> i64
      %q = llvm.call @pkt_pullup(%q0) : (!llvm.ptr) -> !llvm.ptr
      %len = llvm.call @pkt_len(%q) : (!llvm.ptr) -> i64
      %want = arith.constant 74 : i64
      %ra = func.call @t_expect_eq(%r2d, %len, %want, %c3) : (i64, i64, i64, i64) -> i64
      %f = llvm.call @pkt_frame(%q) : (!llvm.ptr) -> !llvm.ptr
      %h = llvm.getelementptr %f[14] : (!llvm.ptr) -> !llvm.ptr, i8
      %h2 = llvm.getelementptr %h[2] : (!llvm.ptr) -> !llvm.ptr, i8
      %tot = llvm.call @be16_ld(%h2) : (!llvm.ptr) -> i64
      %w60 = arith.constant 60 : i64
      %c4 = arith.constant 4 : i64
      %rb = func.call @t_expect_eq(%ra, %tot, %w60, %c4) : (i64, i64, i64, i64) -> i64
      %h6 = llvm.getelementptr %h[6] : (!llvm.ptr) -> !llvm.ptr, i8
      %fr = llvm.call @be16_ld(%h6) : (!llvm.ptr) -> i64
      %c5 = arith.constant 5 : i64
      %rc = func.call @t_expect_eq(%rb, %fr, %c0, %c5) : (i64, i64, i64, i64) -> i64
      %s = llvm.call @inet_csum_add(%c0, %h, %c20) : (i64, !llvm.ptr, i64) -> i64
      %ck = llvm.call @inet_csum_fold(%s) : (i64) -> i64
      %c6 = arith.constant 6 : i64
      %rd = func.call @t_expect_eq(%rc, %ck, %c0, %c6) : (i64, i64, i64, i64) -> i64
      %bad = scf.for %i = %c0 to %c40 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %o = arith.addi %i, %c34 : i64
        %bp = llvm.getelementptr %f[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %bp : !llvm.ptr -> i8
        %v0 = arith.muli %i, %c7 : i64
        %v = arith.addi %v0, %c3 : i64
        %w = arith.trunci %v : i64 to i8
        %ne = arith.cmpi ne, %b, %w : i8
        %n = arith.extui %ne : i1 to i64
        %a = arith.addi %acc, %n : i64
        scf.yield %a : i64
      }
      %c7s = arith.constant 7 : i64
      %re = func.call @t_expect_eq(%rd, %bad, %c0, %c7s) : (i64, i64, i64, i64) -> i64
      %c64 = arith.constant 64 : i64
      %fp = llvm.getelementptr %q[%c64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %fl = llvm.load %fp : !llvm.ptr -> i64
      %re4 = arith.andi %fl, %c16 : i64
      %c8 = arith.constant 8 : i64
      %rf = func.call @t_expect_eq(%re, %re4, %c16, %c8) : (i64, i64, i64, i64) -> i64
      llvm.call @pkt_free(%q) : (!llvm.ptr) -> ()
      scf.yield %rf : i64
    } else {
      scf.yield %r2 : i64
    }
    // A non-final fragment whose length is not a multiple of 8 is refused.
    %c13 = arith.constant 13 : i64
    %bad1 = func.call @fragment(%c0, %c13, %true) : (i64, i64, i1) -> !llvm.ptr
    %qb = func.call @frag_in(%bad1, %c0, %true) : (!llvm.ptr, i64, i1) -> !llvm.ptr
    %none = llvm.icmp "eq" %qb, %null : !llvm.ptr
    %ni = arith.extui %none : i1 to i64
    %c9 = arith.constant 9 : i64
    %rr = func.call @t_expect_eq(%r, %ni, %c1, %c9) : (i64, i64, i64, i64) -> i64
    return %rr : i64
  }

  //===-- fragment chains -------------------------------------------------===//

  func.func @test_pkt_chain() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c14 = arith.constant 14 : i64
    %c17 = arith.constant 17 : i64
    %c25 = arith.constant 25 : i64
    %c34 = arith.constant 34 : i64
    %c42 = arith.constant 42 : i64
    %c49 = arith.constant 49 : i64
    %c79 = arith.constant 79 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    // The linear reference frame: Ethernet, IPv4 (192.0.2.1 -> .2), UDP
    // (8 + 37 bytes), payload (i * 13 + 5) & 255.
    %lin = llvm.call @pkt_alloc() : () -> !llvm.ptr
    %f = llvm.call @pkt_put(%lin, %c79) : (!llvm.ptr, i64) -> !llvm.ptr
    %z = arith.constant 0 : i8
    %u0 = llvm.call @memset(%f, %z, %c79) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %et = llvm.getelementptr %f[12] : (!llvm.ptr) -> !llvm.ptr, i8
    %ipv4 = arith.constant 2048 : i64
    llvm.call @be16_st(%et, %ipv4) : (!llvm.ptr, i64) -> ()
    %h = llvm.getelementptr %f[14] : (!llvm.ptr) -> !llvm.ptr, i8
    %v45 = arith.constant 69 : i8
    llvm.store %v45, %h : i8, !llvm.ptr
    %h2 = llvm.getelementptr %h[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %tot = arith.constant 65 : i64
    llvm.call @be16_st(%h2, %tot) : (!llvm.ptr, i64) -> ()
    %h9 = llvm.getelementptr %h[9] : (!llvm.ptr) -> !llvm.ptr, i8
    %pr = arith.constant 17 : i8
    llvm.store %pr, %h9 : i8, !llvm.ptr
    %h12 = llvm.getelementptr %h[12] : (!llvm.ptr) -> !llvm.ptr, i8
    %sa = arith.constant 3221225985 : i64
    llvm.call @be32_st(%h12, %sa) : (!llvm.ptr, i64) -> ()
    %h16 = llvm.getelementptr %h[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %da = arith.constant 3221225986 : i64
    llvm.call @be32_st(%h16, %da) : (!llvm.ptr, i64) -> ()
    %uh = llvm.getelementptr %f[%c34] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %sp = arith.constant 4000 : i64
    llvm.call @be16_st(%uh, %sp) : (!llvm.ptr, i64) -> ()
    %uh2 = llvm.getelementptr %uh[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %dp = arith.constant 53 : i64
    llvm.call @be16_st(%uh2, %dp) : (!llvm.ptr, i64) -> ()
    %uh4 = llvm.getelementptr %uh[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %ul = arith.constant 45 : i64
    llvm.call @be16_st(%uh4, %ul) : (!llvm.ptr, i64) -> ()
    %c37 = arith.constant 37 : i64
    scf.for %i = %c0 to %c37 step %c1 : i64 {
      %c13 = arith.constant 13 : i64
      %v0 = arith.muli %i, %c13 : i64
      %v = arith.addi %v0, %c5 : i64
      %b = arith.trunci %v : i64 to i8
      %o = arith.addi %c42, %i : i64
      %q = llvm.getelementptr %f[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %q : i8, !llvm.ptr
    }
    // UDP checksum over the pseudo header and the datagram.
    %a16 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %b16 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    llvm.call @ipa_set4(%a16, %sa) : (!llvm.ptr, i64) -> ()
    llvm.call @ipa_set4(%b16, %da) : (!llvm.ptr, i64) -> ()
    %ps = llvm.call @inet_pseudo_sum(%a16, %b16, %c17, %ul) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %s1 = llvm.call @inet_csum_add(%ps, %uh, %ul) : (i64, !llvm.ptr, i64) -> i64
    %ck = llvm.call @inet_csum_fold(%s1) : (i64) -> i64
    %uh6 = llvm.getelementptr %uh[6] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%uh6, %ck) : (!llvm.ptr, i64) -> ()
    // The chain: head = bytes [0, 49) (headers + 7 payload bytes), then
    // [49, 54) and [54, 79).
    %hd = llvm.call @pkt_alloc() : () -> !llvm.ptr
    %hf = llvm.call @pkt_put(%hd, %c49) : (!llvm.ptr, i64) -> !llvm.ptr
    %u1 = llvm.call @memcpy(%hf, %f, %c49) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %p1 = llvm.call @pkt_alloc() : () -> !llvm.ptr
    %p1f = llvm.call @pkt_put(%p1, %c5) : (!llvm.ptr, i64) -> !llvm.ptr
    %s49 = llvm.getelementptr %f[%c49] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u2 = llvm.call @memcpy(%p1f, %s49, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %p2 = llvm.call @pkt_alloc() : () -> !llvm.ptr
    %p2f = llvm.call @pkt_put(%p2, %c25) : (!llvm.ptr, i64) -> !llvm.ptr
    %c54 = arith.constant 54 : i64
    %s54 = llvm.getelementptr %f[%c54] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u3 = llvm.call @memcpy(%p2f, %s54, %c25) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %p1, %hd, @pkt::@frag : !llvm.ptr, !llvm.ptr
    layout.store %p2, %p1, @pkt::@frag : !llvm.ptr, !llvm.ptr
    %c30 = arith.constant 30 : i64
    layout.store %c30, %hd, @pkt::@frag_len : i64, !llvm.ptr
    layout.store %c79, %hd, @pkt::@len : i64, !llvm.ptr
    layout.store %c14, %hd, @pkt::@l3_off : i64, !llvm.ptr
    layout.store %c34, %hd, @pkt::@l4_off : i64, !llvm.ptr
    layout.store %c17, %hd, @pkt::@proto : i64, !llvm.ptr
    layout.store %ul, %hd, @pkt::@l4_len : i64, !llvm.ptr
    %hl = llvm.call @pkt_linear_len(%hd) : (!llvm.ptr) -> i64
    %a0 = func.call @t_expect_eq(%c0, %hl, %c49, %c1) : (i64, i64, i64, i64) -> i64
    %ok = llvm.call @l4_csum_ok(%hd) : (!llvm.ptr) -> i1
    %a1 = func.call @t_expect(%a0, %ok, %c2) : (i64, i1, i64) -> i64
    // One flipped byte in the second piece breaks it.
    %b0 = llvm.load %p2f : !llvm.ptr -> i8
    %one = arith.constant 1 : i8
    %bx = arith.xori %b0, %one : i8
    llvm.store %bx, %p2f : i8, !llvm.ptr
    %bad = llvm.call @l4_csum_ok(%hd) : (!llvm.ptr) -> i1
    %true = arith.constant true
    %nbad = arith.xori %bad, %true : i1
    %c3 = arith.constant 3 : i64
    %a2 = func.call @t_expect(%a1, %nbad, %c3) : (i64, i1, i64) -> i64
    llvm.store %b0, %p2f : i8, !llvm.ptr
    // Trim into the second piece (52 bytes: head + 3 of its 5): the third
    // piece goes.
    %c52 = arith.constant 52 : i64
    llvm.call @pkt_trim(%hd, %c52) : (!llvm.ptr, i64) -> ()
    %tl = llvm.call @pkt_len(%hd) : (!llvm.ptr) -> i64
    %c4 = arith.constant 4 : i64
    %a3 = func.call @t_expect_eq(%a2, %tl, %c52, %c4) : (i64, i64, i64, i64) -> i64
    %pf = layout.load %p1, @pkt::@frag : !llvm.ptr -> !llvm.ptr
    %gone = llvm.icmp "eq" %pf, %null : !llvm.ptr
    %a4 = func.call @t_expect(%a3, %gone, %c5) : (i64, i1, i64) -> i64
    %q = llvm.call @pkt_pullup(%hd) : (!llvm.ptr) -> !llvm.ptr
    %ql = llvm.call @pkt_len(%q) : (!llvm.ptr) -> i64
    %a5 = func.call @t_expect_eq(%a4, %ql, %c52, %c6) : (i64, i64, i64, i64) -> i64
    %qf = llvm.call @pkt_frame(%q) : (!llvm.ptr) -> !llvm.ptr
    %same = func.call @t_memeq(%qf, %f, %c52) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %c7 = arith.constant 7 : i64
    %a6 = func.call @t_expect(%a5, %same, %c7) : (i64, i1, i64) -> i64
    %qfr = layout.load %q, @pkt::@frag : !llvm.ptr -> !llvm.ptr
    %qlin = llvm.icmp "eq" %qfr, %null : !llvm.ptr
    %ql4 = layout.load %q, @pkt::@l4_off : !llvm.ptr -> i64
    %keep = arith.cmpi eq, %ql4, %c34 : i64
    %ab = arith.andi %qlin, %keep : i1
    %c8 = arith.constant 8 : i64
    %a7 = func.call @t_expect(%a6, %ab, %c8) : (i64, i1, i64) -> i64
    llvm.call @pkt_free(%q) : (!llvm.ptr) -> ()
    llvm.call @pkt_free(%lin) : (!llvm.ptr) -> ()
    return %a7 : i64
  }
}
