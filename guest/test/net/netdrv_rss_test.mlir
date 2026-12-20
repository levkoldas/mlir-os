// virtio-net driver helpers (net/netdrv.mlir), the reference Toeplitz hash
// (test/lib/toeplitz.mlir) against the Microsoft RSS vectors, the
// table-driven one (lib/hash/toeplitz.mlir) against the reference, the
// Maglev indirection table, and RSS configuration
// through the control queue of the attached device (net/overlap cases,
// rss=on).
module {
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @be32_st(!llvm.ptr, i64)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @be16_st(!llvm.ptr, i64)
  func.func private @t_toeplitz_v4(!llvm.ptr, i64, i64, i64, i64, i64, i1) -> i64
  func.func private @t_toeplitz(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @net_rss_table_fill(!llvm.ptr, i64, i64) -> i64
  llvm.func @toeplitz_build(!llvm.ptr, !llvm.ptr, i64, i64)
  llvm.func @toeplitz_hash(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @net_rss_config(i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @net_max_pairs() -> i64
  llvm.func @net_hdr_set_csum(!llvm.ptr, i64, i64)
  llvm.func @net_hdr_set_gso(!llvm.ptr, i64, i64, i64)
  llvm.func @virtio_features(!llvm.ptr) -> i64
  llvm.mlir.global external @net_dev() : !llvm.ptr
  llvm.mlir.global external constant @net_rss_default_key() : !llvm.array<40 x i8>
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @m_rss("netdrv: rss config ok\0A\00")
  llvm.mlir.global internal constant @skip_nodev("netdrv: no device\00")
  llvm.mlir.global internal constant @m_norss("netdrv: no rss\0A\00")

  // Microsoft RSS verification suite, IPv4 and IPv4+TCP, default key.
  func.func @test_netdrv_rss_hash() -> i64 attributes {test.pure} {
    %a0 = arith.constant 0 : i64
    %c40 = arith.constant 40 : i64
    %key = llvm.mlir.addressof @net_rss_default_key : !llvm.ptr
    %s1 = arith.constant 1107924411 : i64
    %d1 = arith.constant 2710463568 : i64
    %sp1 = arith.constant 2794 : i64
    %dp1 = arith.constant 1766 : i64
    %p1 = arith.constant false
    %h1 = func.call @t_toeplitz_v4(%key, %c40, %s1, %d1, %sp1, %dp1, %p1) : (!llvm.ptr, i64, i64, i64, i64, i64, i1) -> i64
    %w1 = arith.constant 842960834 : i64
    %k1 = arith.constant 1 : i64
    %a1 = func.call @t_expect_eq(%a0, %h1, %w1, %k1) : (i64, i64, i64, i64) -> i64
    %s2 = arith.constant 1107924411 : i64
    %d2 = arith.constant 2710463568 : i64
    %sp2 = arith.constant 2794 : i64
    %dp2 = arith.constant 1766 : i64
    %p2 = arith.constant true
    %h2 = func.call @t_toeplitz_v4(%key, %c40, %s2, %d2, %sp2, %dp2, %p2) : (!llvm.ptr, i64, i64, i64, i64, i64, i1) -> i64
    %w2 = arith.constant 1372373368 : i64
    %k2 = arith.constant 2 : i64
    %a2 = func.call @t_expect_eq(%a1, %h2, %w2, %k2) : (i64, i64, i64, i64) -> i64
    %s3 = arith.constant 3344723714 : i64
    %d3 = arith.constant 1095076947 : i64
    %sp3 = arith.constant 14230 : i64
    %dp3 = arith.constant 4739 : i64
    %p3 = arith.constant false
    %h3 = func.call @t_toeplitz_v4(%key, %c40, %s3, %d3, %sp3, %dp3, %p3) : (!llvm.ptr, i64, i64, i64, i64, i64, i1) -> i64
    %w3 = arith.constant 3608684074 : i64
    %k3 = arith.constant 3 : i64
    %a3 = func.call @t_expect_eq(%a2, %h3, %w3, %k3) : (i64, i64, i64, i64) -> i64
    %s4 = arith.constant 3344723714 : i64
    %d4 = arith.constant 1095076947 : i64
    %sp4 = arith.constant 14230 : i64
    %dp4 = arith.constant 4739 : i64
    %p4 = arith.constant true
    %h4 = func.call @t_toeplitz_v4(%key, %c40, %s4, %d4, %sp4, %dp4, %p4) : (!llvm.ptr, i64, i64, i64, i64, i64, i1) -> i64
    %w4 = arith.constant 3324424426 : i64
    %k4 = arith.constant 4 : i64
    %a4 = func.call @t_expect_eq(%a3, %h4, %w4, %k4) : (i64, i64, i64, i64) -> i64
    %s5 = arith.constant 403949151 : i64
    %d5 = arith.constant 202821560 : i64
    %sp5 = arith.constant 12898 : i64
    %dp5 = arith.constant 38024 : i64
    %p5 = arith.constant false
    %h5 = func.call @t_toeplitz_v4(%key, %c40, %s5, %d5, %sp5, %dp5, %p5) : (!llvm.ptr, i64, i64, i64, i64, i64, i1) -> i64
    %w5 = arith.constant 3536889310 : i64
    %k5 = arith.constant 5 : i64
    %a5 = func.call @t_expect_eq(%a4, %h5, %w5, %k5) : (i64, i64, i64, i64) -> i64
    %s6 = arith.constant 403949151 : i64
    %d6 = arith.constant 202821560 : i64
    %sp6 = arith.constant 12898 : i64
    %dp6 = arith.constant 38024 : i64
    %p6 = arith.constant true
    %h6 = func.call @t_toeplitz_v4(%key, %c40, %s6, %d6, %sp6, %dp6, %p6) : (!llvm.ptr, i64, i64, i64, i64, i64, i1) -> i64
    %w6 = arith.constant 1546336586 : i64
    %k6 = arith.constant 6 : i64
    %a6 = func.call @t_expect_eq(%a5, %h6, %w6, %k6) : (i64, i64, i64, i64) -> i64
    %s7 = arith.constant 639356190 : i64
    %d7 = arith.constant 3515785990 : i64
    %sp7 = arith.constant 48228 : i64
    %dp7 = arith.constant 2217 : i64
    %p7 = arith.constant false
    %h7 = func.call @t_toeplitz_v4(%key, %c40, %s7, %d7, %sp7, %dp7, %p7) : (!llvm.ptr, i64, i64, i64, i64, i64, i1) -> i64
    %w7 = arith.constant 2191036790 : i64
    %k7 = arith.constant 7 : i64
    %a7 = func.call @t_expect_eq(%a6, %h7, %w7, %k7) : (i64, i64, i64, i64) -> i64
    %s8 = arith.constant 639356190 : i64
    %d8 = arith.constant 3515785990 : i64
    %sp8 = arith.constant 48228 : i64
    %dp8 = arith.constant 2217 : i64
    %p8 = arith.constant true
    %h8 = func.call @t_toeplitz_v4(%key, %c40, %s8, %d8, %sp8, %dp8, %p8) : (!llvm.ptr, i64, i64, i64, i64, i64, i1) -> i64
    %w8 = arith.constant 2949067391 : i64
    %k8 = arith.constant 8 : i64
    %a8 = func.call @t_expect_eq(%a7, %h8, %w8, %k8) : (i64, i64, i64, i64) -> i64
    %s9 = arith.constant 2569511871 : i64
    %d9 = arith.constant 3401350914 : i64
    %sp9 = arith.constant 44251 : i64
    %dp9 = arith.constant 1303 : i64
    %p9 = arith.constant false
    %h9 = func.call @t_toeplitz_v4(%key, %c40, %s9, %d9, %sp9, %dp9, %p9) : (!llvm.ptr, i64, i64, i64, i64, i64, i1) -> i64
    %w9 = arith.constant 1561856453 : i64
    %k9 = arith.constant 9 : i64
    %a9 = func.call @t_expect_eq(%a8, %h9, %w9, %k9) : (i64, i64, i64, i64) -> i64
    %s10 = arith.constant 2569511871 : i64
    %d10 = arith.constant 3401350914 : i64
    %sp10 = arith.constant 44251 : i64
    %dp10 = arith.constant 1303 : i64
    %p10 = arith.constant true
    %h10 = func.call @t_toeplitz_v4(%key, %c40, %s10, %d10, %sp10, %dp10, %p10) : (!llvm.ptr, i64, i64, i64, i64, i64, i1) -> i64
    %w10 = arith.constant 283650210 : i64
    %k10 = arith.constant 10 : i64
    %a10 = func.call @t_expect_eq(%a9, %h10, %w10, %k10) : (i64, i64, i64, i64) -> i64
    // An input shorter than the key window: 1 byte 0x80 hashes to the
    // first 32 key bits.
    %c1 = arith.constant 1 : i64
    %one = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %b80 = arith.constant -128 : i8
    llvm.store %b80, %one : i8, !llvm.ptr
    %hb = func.call @t_toeplitz(%key, %c40, %one, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %wb = arith.constant 1834637018 : i64
    %k11 = arith.constant 11 : i64
    %a11 = func.call @t_expect_eq(%a10, %hb, %wb, %k11) : (i64, i64, i64, i64) -> i64
    return %a11 : i64
  }

  // Indirection table (Maglev, lib/hash/maglev.mlir): 128 entries over 3
  // pairs, each pair 42 or 43 of them; going to 4 pairs moves at most half
  // of the entries (an exact modulo table would move 96), each moved one to
  // the new pair or keeping the balance.
  func.func @test_netdrv_rss_steer() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c42 = arith.constant 42 : i64
    %c43 = arith.constant 43 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %table = llvm.alloca %c128 x i16 : (i64) -> !llvm.ptr
    %t4 = llvm.alloca %c128 x i16 : (i64) -> !llvm.ptr
    %e3 = llvm.call @net_rss_table_fill(%table, %c128, %c3) : (!llvm.ptr, i64, i64) -> i64
    %e4 = llvm.call @net_rss_table_fill(%t4, %c128, %c4) : (!llvm.ptr, i64, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %e3, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %k2 = arith.constant 2 : i64
    %a1 = func.call @t_expect_eq(%a0, %e4, %c0, %k2) : (i64, i64, i64, i64) -> i64
    %cnt:4 = scf.for %i = %c0 to %c128 step %c1 iter_args(%n0 = %c0, %n1 = %c0, %n2 = %c0, %mv = %c0) -> (i64, i64, i64, i64) : i64 {
      %p = llvm.getelementptr %table[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %v16 = llvm.load %p : !llvm.ptr -> i16
      %v = arith.extui %v16 : i16 to i64
      %q = llvm.getelementptr %t4[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %w16 = llvm.load %q : !llvm.ptr -> i16
      %w = arith.extui %w16 : i16 to i64
      %is0 = arith.cmpi eq, %v, %c0 : i64
      %is1 = arith.cmpi eq, %v, %c1 : i64
      %is2 = arith.cmpi eq, %v, %k2 : i64
      %b0 = arith.extui %is0 : i1 to i64
      %b1 = arith.extui %is1 : i1 to i64
      %b2 = arith.extui %is2 : i1 to i64
      %moved = arith.cmpi ne, %v, %w : i64
      %bm = arith.extui %moved : i1 to i64
      %m0 = arith.addi %n0, %b0 : i64
      %m1 = arith.addi %n1, %b1 : i64
      %m2 = arith.addi %n2, %b2 : i64
      %mm = arith.addi %mv, %bm : i64
      scf.yield %m0, %m1, %m2, %mm : i64, i64, i64, i64
    }
    %ok0 = func.call @balanced(%cnt#0, %c42, %c43) : (i64, i64, i64) -> i1
    %ok1 = func.call @balanced(%cnt#1, %c42, %c43) : (i64, i64, i64) -> i1
    %ok2 = func.call @balanced(%cnt#2, %c42, %c43) : (i64, i64, i64) -> i1
    %k3 = arith.constant 3 : i64
    %a2 = func.call @t_expect(%a1, %ok0, %k3) : (i64, i1, i64) -> i64
    %k4 = arith.constant 4 : i64
    %a3 = func.call @t_expect(%a2, %ok1, %k4) : (i64, i1, i64) -> i64
    %k5 = arith.constant 5 : i64
    %a4 = func.call @t_expect(%a3, %ok2, %k5) : (i64, i1, i64) -> i64
    %few = arith.cmpi ule, %cnt#3, %c64 : i64
    %k6 = arith.constant 6 : i64
    %a5 = func.call @t_expect(%a4, %few, %k6) : (i64, i1, i64) -> i64
    return %a5 : i64
  }

  func.func private @balanced(%n: i64, %lo: i64, %hi: i64) -> i1 {
    %a = arith.cmpi uge, %n, %lo : i64
    %b = arith.cmpi ule, %n, %hi : i64
    %r = arith.andi %a, %b : i1
    return %r : i1
  }

  // The table-driven Toeplitz hash (lib/hash/toeplitz.mlir) equals the
  // bit-serial reference on the Microsoft RSS vectors' inputs: the first
  // IPv4 + TCP vector (66.9.149.187:2794 -> 161.142.100.80:1766 =
  // 0x51ccc178) and every length 1 .. 36 of a fixed byte pattern.
  func.func @test_toeplitz_table() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c36 = arith.constant 36 : i64
    %c37 = arith.constant 37 : i64
    %c40 = arith.constant 40 : i64
    %true = arith.constant true
    %key = llvm.mlir.addressof @net_rss_default_key : !llvm.ptr
    // 36 KiB of byte tables: on the heap (kernel stacks are 64 KiB).
    %tsz = arith.constant 36864 : i64
    %tab = llvm.call @alloc(%tsz) : (i64) -> !llvm.ptr
    llvm.call @toeplitz_build(%tab, %key, %c40, %c36) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %in = llvm.alloca %c36 x i8 : (i64) -> !llvm.ptr
    // 66.9.149.187 = 0x420995bb, 161.142.100.80 = 0xa18e6450.
    %sa = arith.constant 1107924411 : i64
    %da = arith.constant 2710463568 : i64
    %sp = arith.constant 2794 : i64
    %dp = arith.constant 1766 : i64
    llvm.call @be32_st(%in, %sa) : (!llvm.ptr, i64) -> ()
    %in4 = llvm.getelementptr %in[4] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be32_st(%in4, %da) : (!llvm.ptr, i64) -> ()
    %in8 = llvm.getelementptr %in[8] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%in8, %sp) : (!llvm.ptr, i64) -> ()
    %in10 = llvm.getelementptr %in[10] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%in10, %dp) : (!llvm.ptr, i64) -> ()
    %c12 = arith.constant 12 : i64
    %h = llvm.call @toeplitz_hash(%tab, %in, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %want = arith.constant 1372373368 : i64
    %a0 = func.call @t_expect_eq(%c0, %h, %want, %c1) : (i64, i64, i64, i64) -> i64
    scf.for %i = %c0 to %c36 step %c1 : i64 {
      %v0 = arith.constant 167 : i64
      %v1 = arith.muli %i, %v0 : i64
      %v2 = arith.addi %v1, %c37 : i64
      %b = arith.trunci %v2 : i64 to i8
      %p = llvm.getelementptr %in[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    %c37b = arith.constant 37 : i64
    %a1 = scf.for %n = %c1 to %c37b step %c1 iter_args(%acc = %a0) -> (i64) : i64 {
      %x = llvm.call @toeplitz_hash(%tab, %in, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %y = func.call @t_toeplitz(%key, %c40, %in, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %code = arith.addi %n, %c1 : i64
      %r = func.call @t_expect_eq(%acc, %x, %y, %code) : (i64, i64, i64, i64) -> i64
      scf.yield %r : i64
    }
    llvm.call @free(%tab) : (!llvm.ptr) -> ()
    return %a1 : i64
  }

  // virtio_net_hdr_v1 offload fields and GSO segment counts.
  func.func @test_netdrv_offload() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %hdr = llvm.alloca %c12 x i8 : (i64) -> !llvm.ptr
    %z = arith.constant 0 : i8
    "llvm.intr.memset"(%hdr, %z, %c12) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %c34 = arith.constant 34 : i64
    %c16 = arith.constant 16 : i64
    llvm.call @net_hdr_set_csum(%hdr, %c34, %c16) : (!llvm.ptr, i64, i64) -> ()
    %c54 = arith.constant 54 : i64
    %c1448 = arith.constant 1448 : i64
    llvm.call @net_hdr_set_gso(%hdr, %c1, %c54, %c1448) : (!llvm.ptr, i64, i64, i64) -> ()
    // bytes: flags 1, gso_type 1, hdr_len 54, gso_size 1448, csum 34/16
    %w0 = llvm.load %hdr {alignment = 1 : i64} : !llvm.ptr -> i64
    %want0 = arith.constant 9576368324346113 : i64
    %k1 = arith.constant 1 : i64
    %a1 = func.call @t_expect_eq(%c0, %w0, %want0, %k1) : (i64, i64, i64, i64) -> i64
    %p8 = llvm.getelementptr %hdr[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %w1 = llvm.load %p8 {alignment = 1 : i64} : !llvm.ptr -> i32
    %w1x = arith.extui %w1 : i32 to i64
    %k2 = arith.constant 2 : i64
    %a2 = func.call @t_expect_eq(%a1, %w1x, %c16, %k2) : (i64, i64, i64, i64) -> i64
    return %a2 : i64
  }

  // RSS configuration accepted / rejected by the device (§5.1.6.5.7.1).
  func.func @test_netdrv_rss_device() -> i64 attributes {test.cases = "net,net-rss,net-rss10,overlap,quic-ecn,quic-migrate"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c40 = arith.constant 40 : i64
    %c41 = arith.constant 41 : i64
    %c128 = arith.constant 128 : i64
    %eio = arith.constant -5 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %table = llvm.alloca %c128 x i16 : (i64) -> !llvm.ptr
    %gd = llvm.mlir.addressof @net_dev : !llvm.ptr
    %dev = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %hasdev = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %r = scf.if %hasdev -> (i64) {
      %f = llvm.call @virtio_features(%dev) : (!llvm.ptr) -> i64
      %frss = arith.constant 1152921504606846976 : i64
      %rb = arith.andi %f, %frss : i64
      %rss = arith.cmpi ne, %rb, %c0 : i64
      %rr = scf.if %rss -> (i64) {
        %key = llvm.mlir.addressof @net_rss_default_key : !llvm.ptr
        %pairs = llvm.call @net_max_pairs() : () -> i64
        %fe = llvm.call @net_rss_table_fill(%table, %c128, %pairs) : (!llvm.ptr, i64, i64) -> i64
        // IPv4 | TCPv4 | UDPv4 | IPv6 | TCPv6 | UDPv6
        %types = arith.constant 63 : i64
        %ok = llvm.call @net_rss_config(%types, %table, %c128, %c0, %pairs, %key, %c40) : (i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
        %a0 = func.call @t_expect_eq(%c0, %ok, %c0, %c1) : (i64, i64, i64, i64) -> i64
        // Unclassified queue beyond the device's pairs: VIRTIO_NET_ERR.
        %bad = llvm.call @net_rss_config(%types, %table, %c128, %pairs, %pairs, %key, %c40) : (i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
        %c2 = arith.constant 2 : i64
        %a1 = func.call @t_expect_eq(%a0, %bad, %eio, %c2) : (i64, i64, i64, i64) -> i64
        // Driver-side: table length not a power of two, key too long.
        %odd = llvm.call @net_rss_config(%types, %table, %c3, %c0, %pairs, %key, %c40) : (i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
        %a2 = func.call @t_expect_eq(%a1, %odd, %einval, %c3) : (i64, i64, i64, i64) -> i64
        %long = llvm.call @net_rss_config(%types, %table, %c128, %c0, %pairs, %key, %c41) : (i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
        %c4 = arith.constant 4 : i64
        %a3 = func.call @t_expect_eq(%a2, %long, %einval, %c4) : (i64, i64, i64, i64) -> i64
        // Leave RSS enabled with the valid configuration.
        %again = llvm.call @net_rss_config(%types, %table, %c128, %c0, %pairs, %key, %c40) : (i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
        %c5 = arith.constant 5 : i64
        %a4 = func.call @t_expect_eq(%a3, %again, %c0, %c5) : (i64, i64, i64, i64) -> i64
        %good = arith.cmpi eq, %a4, %c0 : i64
        scf.if %good {
          %m = llvm.mlir.addressof @m_rss : !llvm.ptr
          llvm.call @puts(%m) : (!llvm.ptr) -> ()
        }
        scf.yield %a4 : i64
      } else {
        %why = llvm.mlir.addressof @m_norss : !llvm.ptr
        %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
        scf.yield %skipped : i64
      }
      scf.yield %rr : i64
    } else {
      %why = llvm.mlir.addressof @skip_nodev : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }
}
