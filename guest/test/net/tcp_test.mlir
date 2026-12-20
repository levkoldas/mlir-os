// TCP state machine and sender/receiver algorithms driven with crafted
// segments: each test feeds IPv4 segments from the peer 198.51.100.7 to
// tcp_input and captures what TCP sends through tcp_set_output_hook (the
// hook replaces ip_output; no device is involved, so these run in every
// verify case).  Local address 192.0.2.1 (listeners bind any); the IPv6
// test uses 2001:db8::7 -> 2001:db8::1.  hook_on pins the path MTU to
// 198.51.100.7 at the IPv4 minimum 576 (pmtu_update; the link MTU alone
// would give 1500), so TCP uses MSS 536 (524 data bytes with timestamps)
// whichever tests ran before.
//
// ICMP errors (net/tcp_in.mlir tcp_icmp_error; crafted with t_icmp4_err of
// guest/test/net/icmp_test.mlir):
// test_tcp_icmp_synsent   Port Unreachable quoting the SYN aborts the
//                         active open with -ECONNREFUSED at once; one
//                         quoting a sequence number outside [SND.UNA,
//                         SND.NXT) is ignored (RFC 5927 §4.1).
// test_tcp_icmp_soft      Host Unreachable on an established connection is
//                         recorded, not fatal; when keepalive later gives
//                         up the read fails with -EHOSTUNREACH instead of
//                         -ETIMEDOUT.
// test_tcp_icmp_pmtu      Fragmentation Needed (MTU 1000; peer 198.51.100.9)
//                         with a bogus sequence number changes nothing;
//                         with the sequence number of the first
//                         outstanding segment it lowers the path MTU, the
//                         MSS to 960 and resends every outstanding segment
//                         at once in pieces of at most 948 data bytes;
//                         segments carry DF (pkt flag bit 10).
module {
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @tcp_input(!llvm.ptr)
  llvm.func @tcp_init()
  llvm.func @tcp_set_output_hook(!llvm.ptr)
  func.func private @t_icmp4_err(i64, i64, i64, i64, i64, i64, i64, i64, i64)
  llvm.func @icmp4_stat(i64) -> i64
  llvm.func @pmtu_get(!llvm.ptr) -> i64
  llvm.func @pmtu_update(!llvm.ptr, i64)
  llvm.func @net_addr_is_local(!llvm.ptr) -> i1
  llvm.func @tcp_stat(i64) -> i64
  llvm.func @tcp_listen(!llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_accept(!llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_connect(!llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_send(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_send_urgent(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_recv_oob(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @tcp_urgent_mark(!llvm.ptr) -> i64
  llvm.func @tcp_recv(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_recv_view(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @tcp_recv_consume(!llvm.ptr, i64)
  llvm.func @tcp_lock(!llvm.ptr)
  llvm.func @tcp_unlock_tx(!llvm.ptr)
  llvm.func @tcpo_build(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @tcpo_space(!llvm.ptr) -> i64
  llvm.func @pkt_sg(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @tcp_shutdown(!llvm.ptr, i64) -> i64
  llvm.func @tcp_close(!llvm.ptr)
  llvm.func @tcp_setopt(!llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_info(!llvm.ptr, !llvm.ptr)
  llvm.func @pkt_alloc_cap(i64) -> !llvm.ptr
  llvm.func @pkt_put(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @pkt_frame(!llvm.ptr) -> !llvm.ptr
  llvm.func @pkt_len(!llvm.ptr) -> i64
  llvm.func @pkt_free(!llvm.ptr)
  llvm.func @be16_ld(!llvm.ptr) -> i64
  llvm.func @be32_ld(!llvm.ptr) -> i64
  llvm.func @be16_st(!llvm.ptr, i64)
  llvm.func @be32_st(!llvm.ptr, i64)
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @ipa_get4(!llvm.ptr) -> i64
  llvm.func @ipa_is4(!llvm.ptr) -> i1
  llvm.func @net_addr4() -> i64
  llvm.func @net_addr_add(!llvm.ptr, i64) -> i64
  llvm.func @net_addr_del(!llvm.ptr) -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putc(i8)

  // Captured segments: up to 256 pkts, their count, the source address
  // of the last one (host order IPv4).
  llvm.mlir.global internal @cap(dense<0> : tensor<256xi64>) {alignment = 8 : i64} : !llvm.array<256 x i64>
  llvm.mlir.global internal @ncap(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @lastsrc(0 : i64) {alignment = 8 : i64} : i64
  // Peer timestamp clock, listener and our ISS of the current connection.
  llvm.mlir.global internal @peer_ts(100 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @lst(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @iss(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @conn_res(0 : i64) {alignment = 8 : i64} : i64
  // Urgent pointer field of the next fed segments (0 none).
  llvm.mlir.global internal @urp(0 : i64) {alignment = 8 : i64} : i64
  // IPv4 TOS byte of the next fed segments (its low bits: ECN field).
  llvm.mlir.global internal @tos(0 : i64) {alignment = 8 : i64} : i64
  // IPv4 peer of the fed segments (host order): 198.51.100.7.
  llvm.mlir.global internal @peer4(3325256711 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @hello("hello")
  llvm.mlir.global internal constant @world("world")
  llvm.mlir.global internal constant @alpha("ABCDEFGHIJ")

  //===-- capture -----------------------------------------------------===//

  func.func private @hook(%pkt: !llvm.ptr, %src: !llvm.ptr, %dst: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c256 = arith.constant 256 : i64
    %net = arith.constant 3325256704 : i64
    %mask = arith.constant 4294967040 : i64
    %v4 = llvm.call @ipa_is4(%dst) : (!llvm.ptr) -> i1
    %d = llvm.call @ipa_get4(%dst) : (!llvm.ptr) -> i64
    %dn = arith.andi %d, %mask : i64
    %ours0 = arith.cmpi eq, %dn, %net : i64
    %ours4 = arith.andi %v4, %ours0 : i1
    %p6 = llvm.call @be32_ld(%dst) : (!llvm.ptr) -> i64
    %doc6 = arith.constant 536939960 : i64
    %ours6 = arith.cmpi eq, %p6, %doc6 : i64
    %ours = arith.ori %ours4, %ours6 : i1
    scf.if %ours {
      %s = llvm.call @ipa_get4(%src) : (!llvm.ptr) -> i64
      %ls = llvm.mlir.addressof @lastsrc : !llvm.ptr
      llvm.store %s, %ls atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %g = llvm.mlir.addressof @ncap : !llvm.ptr
      %i = llvm.atomicrmw add %g, %c1 acq_rel : !llvm.ptr, i64
      %room = arith.cmpi ult, %i, %c256 : i64
      scf.if %room {
        %t = llvm.mlir.addressof @cap : !llvm.ptr
        %p = llvm.getelementptr %t[0, %i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<256 x i64>
        %v = llvm.ptrtoint %pkt : !llvm.ptr to i64
        llvm.store %v, %p atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      } else {
        llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
      }
    } else {
      llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func private @cap_n() -> i64 {
    %c256 = arith.constant 256 : i64
    %g = llvm.mlir.addressof @ncap : !llvm.ptr
    %n = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %r = arith.minui %n, %c256 : i64
    return %r : i64
  }

  func.func private @cap_pkt(%i: i64) -> !llvm.ptr {
    %t = llvm.mlir.addressof @cap : !llvm.ptr
    %p = llvm.getelementptr %t[0, %i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<256 x i64>
    %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %pk = llvm.inttoptr %v : i64 to !llvm.ptr
    return %pk : !llvm.ptr
  }

  func.func private @cap_reset() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = func.call @cap_n() : () -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %pk = func.call @cap_pkt(%i) : (i64) -> !llvm.ptr
      %null = llvm.mlir.zero : !llvm.ptr
      %some = llvm.icmp "ne" %pk, %null : !llvm.ptr
      scf.if %some {
        llvm.call @pkt_free(%pk) : (!llvm.ptr) -> ()
      }
      %t = llvm.mlir.addressof @cap : !llvm.ptr
      %p = llvm.getelementptr %t[0, %i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<256 x i64>
      llvm.store %c0, %p : i64, !llvm.ptr
    }
    %g = llvm.mlir.addressof @ncap : !llvm.ptr
    llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func private @hdr(%i: i64) -> !llvm.ptr {
    %pk = func.call @cap_pkt(%i) : (i64) -> !llvm.ptr
    %h = llvm.call @pkt_frame(%pk) : (!llvm.ptr) -> !llvm.ptr
    return %h : !llvm.ptr
  }
  func.func private @seq_at(%i: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %h = func.call @hdr(%i) : (i64) -> !llvm.ptr
    %p = llvm.getelementptr %h[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.call @be32_ld(%p) : (!llvm.ptr) -> i64
    return %v : i64
  }
  func.func private @ack_at(%i: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %h = func.call @hdr(%i) : (i64) -> !llvm.ptr
    %p = llvm.getelementptr %h[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.call @be32_ld(%p) : (!llvm.ptr) -> i64
    return %v : i64
  }
  func.func private @flags_at(%i: i64) -> i64 {
    %c13 = arith.constant 13 : i64
    %h = func.call @hdr(%i) : (i64) -> !llvm.ptr
    %p = llvm.getelementptr %h[%c13] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %p : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }
  func.func private @win_at(%i: i64) -> i64 {
    %c14 = arith.constant 14 : i64
    %h = func.call @hdr(%i) : (i64) -> !llvm.ptr
    %p = llvm.getelementptr %h[%c14] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.call @be16_ld(%p) : (!llvm.ptr) -> i64
    return %v : i64
  }
  func.func private @doff_at(%i: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c12 = arith.constant 12 : i64
    %h = func.call @hdr(%i) : (i64) -> !llvm.ptr
    %p = llvm.getelementptr %h[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %p : !llvm.ptr -> i8
    %b = arith.extui %v : i8 to i64
    %w = arith.shrui %b, %c4 : i64
    %r = arith.shli %w, %c2 : i64
    return %r : i64
  }
  func.func private @dlen_at(%i: i64) -> i64 {
    %pk = func.call @cap_pkt(%i) : (i64) -> !llvm.ptr
    %l = llvm.call @pkt_len(%pk) : (!llvm.ptr) -> i64
    %d = func.call @doff_at(%i) : (i64) -> i64
    %r = arith.subi %l, %d : i64
    return %r : i64
  }
  // Option `kind` of captured segment i: pointer to it, or null.
  func.func private @opt_at(%i: i64, %kind: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c20 = arith.constant 20 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %h = func.call @hdr(%i) : (i64) -> !llvm.ptr
    %end = func.call @doff_at(%i) : (i64) -> i64
    %r:2 = scf.while (%o = %c20, %f = %null) : (i64, !llvm.ptr) -> (i64, !llvm.ptr) {
      %in = arith.cmpi slt, %o, %end : i64
      %nf = llvm.icmp "eq" %f, %null : !llvm.ptr
      %more = arith.andi %in, %nf : i1
      scf.condition(%more) %o, %f : i64, !llvm.ptr
    } do {
    ^bb0(%o: i64, %f: !llvm.ptr):
      %p = llvm.getelementptr %h[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %k8 = llvm.load %p : !llvm.ptr -> i8
      %k = arith.extui %k8 : i8 to i64
      %isnop = arith.cmpi eq, %k, %c1 : i64
      %iseol = arith.cmpi eq, %k, %c0 : i64
      %hit = arith.cmpi eq, %k, %kind : i64
      %lp = llvm.getelementptr %h[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %lpp = llvm.getelementptr %lp[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %l8 = llvm.load %lpp : !llvm.ptr -> i8
      %l0 = arith.extui %l8 : i8 to i64
      %l1 = arith.maxui %l0, %c1 : i64
      %step = arith.select %isnop, %c1, %l1 : i64
      %o1 = arith.addi %o, %step : i64
      %o2 = arith.select %iseol, %end, %o1 : i64
      %nf = arith.select %hit, %p, %f : !llvm.ptr
      scf.yield %o2, %nf : i64, !llvm.ptr
    }
    return %r#1 : !llvm.ptr
  }

  // First captured index >= from with (flags & mask) == val, or -1.
  func.func private @find(%from: i64, %mask: i64, %val: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %n = func.call @cap_n() : () -> i64
    %r = scf.for %i = %from to %n step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %none = arith.cmpi slt, %f, %c1 : i64
      %neg = arith.cmpi slt, %f, %from : i64
      %fl = func.call @flags_at(%i) : (i64) -> i64
      %m = arith.andi %fl, %mask : i64
      %hit = arith.cmpi eq, %m, %val : i64
      %take = arith.andi %neg, %hit : i1
      %x = arith.select %take, %i, %f : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Like find, waiting up to `ms` milliseconds.
  func.func private @wait_find(%from: i64, %mask: i64, %val: i64, %ms: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ns = arith.constant 1000000 : i64
    %r:2 = scf.while (%k = %c0, %f = %c0) : (i64, i64) -> (i64, i64) {
      %x = func.call @find(%from, %mask, %val) : (i64, i64, i64) -> i64
      %found = arith.cmpi sge, %x, %c0 : i64
      %late = arith.cmpi sge, %k, %ms : i64
      %stop = arith.ori %found, %late : i1
      %true = arith.constant true
      %more = arith.xori %stop, %true : i1
      scf.condition(%more) %k, %x : i64, i64
    } do {
    ^bb0(%k: i64, %f: i64):
      %s = llvm.call @sleep_ns(%ns) : (i64) -> i1
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1, %f : i64, i64
    }
    return %r#1 : i64
  }

  // First captured index >= from carrying data at sequence `seq`, waiting
  // up to `ms` milliseconds; -1 when none appeared.
  func.func private @wait_seq(%from: i64, %seq: i64, %ms: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %ns = arith.constant 1000000 : i64
    %r:2 = scf.while (%k = %c0, %f = %m1) : (i64, i64) -> (i64, i64) {
      %n = func.call @cap_n() : () -> i64
      %x = scf.for %i = %from to %n step %c1 iter_args(%g = %m1) -> (i64) : i64 {
        %none = arith.cmpi slt, %g, %c0 : i64
        %sq = func.call @seq_at(%i) : (i64) -> i64
        %dl = func.call @dlen_at(%i) : (i64) -> i64
        %same = arith.cmpi eq, %sq, %seq : i64
        %data = arith.cmpi sgt, %dl, %c0 : i64
        %hit0 = arith.andi %same, %data : i1
        %hit = arith.andi %hit0, %none : i1
        %y = arith.select %hit, %i, %g : i64
        scf.yield %y : i64
      }
      %found = arith.cmpi sge, %x, %c0 : i64
      %late = arith.cmpi sge, %k, %ms : i64
      %stop = arith.ori %found, %late : i1
      %true = arith.constant true
      %more = arith.xori %stop, %true : i1
      scf.condition(%more) %k, %x : i64, i64
    } do {
    ^bb0(%k: i64, %f: i64):
      %s = llvm.call @sleep_ns(%ns) : (i64) -> i1
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1, %f : i64, i64
    }
    return %r#1 : i64
  }

  func.func private @expect_true(%acc: i64, %step: i64, %b: i1) -> i64 {
    %c1 = arith.constant 1 : i64
    %v = arith.extui %b : i1 to i64
    %r = func.call @t_expect_eq(%acc, %v, %c1, %step) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  //===-- segments from the peer -----------------------------------------===//

  func.func private @next_ts() -> i64 {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @peer_ts : !llvm.ptr
    %v = llvm.atomicrmw add %g, %c1 acq_rel : !llvm.ptr, i64
    return %v : i64
  }

  // Feeds an IPv4 segment from @peer4 (198.51.100.7 unless a test moves
  // it) port rport -> laddr:lport.
  func.func private @feed(%laddr: i64, %lport: i64, %rport: i64, %seq: i64, %ack: i64, %fl: i64, %wnd: i64, %opts: !llvm.ptr, %olen: i64, %data: !llvm.ptr, %dlen: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c33 = arith.constant 33 : i64
    %rg = llvm.mlir.addressof @peer4 : !llvm.ptr
    %remote = llvm.load %rg : !llvm.ptr -> i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tl0 = arith.addi %c20, %olen : i64
    %tl = arith.addi %tl0, %dlen : i64
    %total = arith.addi %tl, %c20 : i64
    %pkt = llvm.call @pkt_alloc_cap(%total) : (i64) -> !llvm.ptr
    %f = llvm.call @pkt_put(%pkt, %total) : (!llvm.ptr, i64) -> !llvm.ptr
    %z = arith.constant 0 : i8
    %zz = llvm.call @memset(%f, %z, %total) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %v45 = arith.constant 69 : i8
    llvm.store %v45, %f : i8, !llvm.ptr
    %tg = llvm.mlir.addressof @tos : !llvm.ptr
    %tosv = llvm.load %tg : !llvm.ptr -> i64
    %tos8 = arith.trunci %tosv : i64 to i8
    %p1 = llvm.getelementptr %f[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %tos8, %p1 : i8, !llvm.ptr
    %p2 = llvm.getelementptr %f[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be16_st(%p2, %total) : (!llvm.ptr, i64) -> ()
    %p8 = llvm.getelementptr %f[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ttl = arith.constant 64 : i8
    llvm.store %ttl, %p8 : i8, !llvm.ptr
    %p9 = llvm.getelementptr %f[%c9] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %six = arith.constant 6 : i8
    llvm.store %six, %p9 : i8, !llvm.ptr
    %p12 = llvm.getelementptr %f[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be32_st(%p12, %remote) : (!llvm.ptr, i64) -> ()
    %p16 = llvm.getelementptr %f[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be32_st(%p16, %laddr) : (!llvm.ptr, i64) -> ()
    %h = llvm.getelementptr %f[%c20] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be16_st(%h, %rport) : (!llvm.ptr, i64) -> ()
    %h2 = llvm.getelementptr %h[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be16_st(%h2, %lport) : (!llvm.ptr, i64) -> ()
    %h4 = llvm.getelementptr %h[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be32_st(%h4, %seq) : (!llvm.ptr, i64) -> ()
    %h8 = llvm.getelementptr %h[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be32_st(%h8, %ack) : (!llvm.ptr, i64) -> ()
    %hl = arith.addi %c20, %olen : i64
    %dw = arith.shrui %hl, %c2 : i64
    %db = arith.shli %dw, %c4 : i64
    %db8 = arith.trunci %db : i64 to i8
    %h12 = llvm.getelementptr %h[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %db8, %h12 : i8, !llvm.ptr
    %fl8 = arith.trunci %fl : i64 to i8
    %h13 = llvm.getelementptr %h[%c13] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %fl8, %h13 : i8, !llvm.ptr
    %h14 = llvm.getelementptr %h[%c14] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be16_st(%h14, %wnd) : (!llvm.ptr, i64) -> ()
    %ug = llvm.mlir.addressof @urp : !llvm.ptr
    %uv = llvm.load %ug : !llvm.ptr -> i64
    %c18 = arith.constant 18 : i64
    %h18 = llvm.getelementptr %h[%c18] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be16_st(%h18, %uv) : (!llvm.ptr, i64) -> ()
    %hasopt = arith.cmpi sgt, %olen, %c0 : i64
    scf.if %hasopt {
      %op = llvm.getelementptr %h[%c20] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      "llvm.intr.memcpy"(%op, %opts, %olen) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    %hasdata = arith.cmpi sgt, %dlen, %c0 : i64
    scf.if %hasdata {
      %dp = llvm.getelementptr %h[%hl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      "llvm.intr.memcpy"(%dp, %data, %dlen) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    // Parsed view: l3 0, l4 20, proto 6, checksum valid, l4 length.
    layout.store %c0, %pkt, @pkt::@l3_off : i64, !llvm.ptr
    layout.store %c20, %pkt, @pkt::@l4_off : i64, !llvm.ptr
    layout.store %c6, %pkt, @pkt::@proto : i64, !llvm.ptr
    layout.store %c1, %pkt, @pkt::@flags : i64, !llvm.ptr
    layout.store %tl, %pkt, @pkt::@l4_len : i64, !llvm.ptr
    llvm.call @tcp_input(%pkt) : (!llvm.ptr) -> ()
    return
  }

  // SYN options: MSS 1460, then (when full) SACK-permitted, timestamps
  // (TSval tsval) and window scale 7.  Returns the length.
  func.func private @o_syn(%b: !llvm.ptr, %full: i1, %tsval: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %mss = arith.constant 33818036 : i64
    llvm.call @be32_st(%b, %mss) : (!llvm.ptr, i64) -> ()
    %r = scf.if %full -> (i64) {
      %w1 = arith.constant 67241994 : i64
      %b4 = llvm.getelementptr %b[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be32_st(%b4, %w1) : (!llvm.ptr, i64) -> ()
      %b8 = llvm.getelementptr %b[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be32_st(%b8, %tsval) : (!llvm.ptr, i64) -> ()
      %b12 = llvm.getelementptr %b[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %c0 = arith.constant 0 : i64
      llvm.call @be32_st(%b12, %c0) : (!llvm.ptr, i64) -> ()
      %ws = arith.constant 16974599 : i64
      %b16 = llvm.getelementptr %b[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be32_st(%b16, %ws) : (!llvm.ptr, i64) -> ()
      scf.yield %c20 : i64
    } else {
      scf.yield %c4 : i64
    }
    return %r : i64
  }

  // NOP NOP TS (fresh TSval) [NOP NOP SACK s-e]: returns the length.
  func.func private @o_ts(%b: !llvm.ptr, %sack: i1, %s: i64, %e: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %w = arith.constant 16844810 : i64
    llvm.call @be32_st(%b, %w) : (!llvm.ptr, i64) -> ()
    %tv = func.call @next_ts() : () -> i64
    %b4 = llvm.getelementptr %b[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be32_st(%b4, %tv) : (!llvm.ptr, i64) -> ()
    %b8 = llvm.getelementptr %b[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be32_st(%b8, %c0) : (!llvm.ptr, i64) -> ()
    %r = scf.if %sack -> (i64) {
      %ws = arith.constant 16844042 : i64
      %b12 = llvm.getelementptr %b[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be32_st(%b12, %ws) : (!llvm.ptr, i64) -> ()
      %b16 = llvm.getelementptr %b[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be32_st(%b16, %s) : (!llvm.ptr, i64) -> ()
      %b20 = llvm.getelementptr %b[%c20] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be32_st(%b20, %e) : (!llvm.ptr, i64) -> ()
      scf.yield %c24 : i64
    } else {
      scf.yield %c12 : i64
    }
    return %r : i64
  }

  // Peer segment on an established test connection: timestamps when full.
  func.func private @seg(%lport: i64, %rport: i64, %full: i1, %seq: i64, %ack: i64, %fl: i64, %wnd: i64, %data: !llvm.ptr, %dlen: i64) {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %local = arith.constant 3221225985 : i64
    %ob = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %false = arith.constant false
    %ol = scf.if %full -> (i64) {
      %l = func.call @o_ts(%ob, %false, %c0, %c0) : (!llvm.ptr, i1, i64, i64) -> i64
      scf.yield %l : i64
    } else {
      scf.yield %c0 : i64
    }
    func.call @feed(%local, %lport, %rport, %seq, %ack, %fl, %wnd, %ob, %ol, %data, %dlen) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    return
  }

  // Opens a passive connection lport <- rport with peer ISN 1000 (full:
  // SACK, timestamps, window scale 7; the handshake ACK carries window
  // wnd).  Returns the accepted socket (or a negative error); @iss holds
  // our ISS; captures are reset afterwards.
  func.func private @open(%lport: i64, %rport: i64, %full: i1, %wnd: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c18 = arith.constant 18 : i64
    %c32 = arith.constant 32 : i64
    %c63 = arith.constant 63 : i64
    %isn = arith.constant 1000 : i64
    %isn1 = arith.constant 1001 : i64
    %synf = arith.constant 2 : i64
    %ackf = arith.constant 16 : i64
    %w0 = arith.constant 65535 : i64
    %local = arith.constant 3221225985 : i64
    %mask = arith.constant 4294967295 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @cap_reset() : () -> ()
    %li = llvm.call @tcp_listen(%null, %lport, %c4) : (!llvm.ptr, i64, i64) -> i64
    %g = llvm.mlir.addressof @lst : !llvm.ptr
    llvm.store %li, %g : i64, !llvm.ptr
    %ob = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %tv = func.call @next_ts() : () -> i64
    %ol = func.call @o_syn(%ob, %full, %tv) : (!llvm.ptr, i1, i64) -> i64
    func.call @feed(%local, %lport, %rport, %isn, %c0, %synf, %w0, %ob, %ol, %null, %c0) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %k = func.call @find(%c0, %c63, %c18) : (i64, i64, i64) -> i64
    %ok = arith.cmpi sge, %k, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %iss = func.call @seq_at(%k) : (i64) -> i64
      %gi = llvm.mlir.addressof @iss : !llvm.ptr
      llvm.store %iss, %gi : i64, !llvm.ptr
      %a0 = arith.addi %iss, %c1 : i64
      %a = arith.andi %a0, %mask : i64
      func.call @seg(%lport, %rport, %full, %isn1, %a, %ackf, %wnd, %null, %c0) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      %l = llvm.inttoptr %li : i64 to !llvm.ptr
      %m1acc0 = arith.constant -1 : i64
      %c = llvm.call @tcp_accept(%l, %m1acc0, %c0) : (!llvm.ptr, i64, i64) -> i64
      // The asserted reductions are CUBIC's: pin it whatever the boot
      // default (net.cc=) is.
      %cpos = arith.cmpi sgt, %c, %c0 : i64
      scf.if %cpos {
        %cs = llvm.inttoptr %c : i64 to !llvm.ptr
        %c5o = arith.constant 5 : i64
        %cub = layout.constant @CC_CUBIC
        %so = llvm.call @tcp_setopt(%cs, %c5o, %cub) : (!llvm.ptr, i64, i64) -> i64
      }
      scf.yield %c : i64
    } else {
      %m = arith.constant -1000 : i64
      scf.yield %m : i64
    }
    func.call @cap_reset() : () -> ()
    return %r : i64
  }

  func.func private @iss1(%d: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %mask = arith.constant 4294967295 : i64
    %g = llvm.mlir.addressof @iss : !llvm.ptr
    %i = llvm.load %g : !llvm.ptr -> i64
    %a = arith.addi %i, %c1 : i64
    %b = arith.addi %a, %d : i64
    %r = arith.andi %b, %mask : i64
    return %r : i64
  }

  func.func private @info(%s: !llvm.ptr, %k: i64) -> i64 {
    %niw = layout.constant @TCP_INFO_WORDS
    %b = llvm.alloca %niw x i64 : (i64) -> !llvm.ptr
    llvm.call @tcp_info(%s, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    %p = llvm.getelementptr %b[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @hook_on() {
    llvm.call @tcp_init() : () -> ()
    // The segment sizes the tests assert need MSS 536 towards
    // 198.51.100.7: a 576-byte path (pmtu_update floors at 576 and only
    // lowers, so the entry is exactly 576; an expired one is renewed).
    %c16 = arith.constant 16 : i64
    %v576 = arith.constant 576 : i64
    %pa = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %p7 = arith.constant 3325256711 : i64
    llvm.call @ipa_set4(%pa, %p7) : (!llvm.ptr, i64) -> ()
    llvm.call @pmtu_update(%pa, %v576) : (!llvm.ptr, i64) -> ()
    %fp = work.fn_addr @hook
    llvm.call @tcp_set_output_hook(%fp) : (!llvm.ptr) -> ()
    func.call @cap_reset() : () -> ()
    return
  }

  // Resets the connection from the peer (RST at its next sequence
  // number), closes the socket and the listener, removes the hook.
  func.func private @teardown(%s: !llvm.ptr, %lport: i64, %rport: i64, %pseq: i64) {
    %c0 = arith.constant 0 : i64
    %rst = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %false = arith.constant false
    func.call @seg(%lport, %rport, %false, %pseq, %c0, %rst, %c0, %null, %c0) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
    llvm.call @tcp_close(%s) : (!llvm.ptr) -> ()
    %g = llvm.mlir.addressof @lst : !llvm.ptr
    %li = llvm.load %g : !llvm.ptr -> i64
    %l = llvm.inttoptr %li : i64 to !llvm.ptr
    llvm.call @tcp_close(%l) : (!llvm.ptr) -> ()
    llvm.call @tcp_set_output_hook(%null) : (!llvm.ptr) -> ()
    func.call @cap_reset() : () -> ()
    return
  }

  //===-- tests -------------------------------------------------------===//

  // RFC 9293 §3.10.7.1: a SYN to a closed port draws RST+ACK with
  // ack = seq + 1; an ACK draws RST with seq = its ack.
  func.func @test_tcp_closed_port_rst() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c63 = arith.constant 63 : i64
    %port = arith.constant 7999 : i64
    %rport = arith.constant 41000 : i64
    %seq = arith.constant 5000 : i64
    %ackv = arith.constant 777777 : i64
    %w = arith.constant 1000 : i64
    %local = arith.constant 3221225985 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @hook_on() : () -> ()
    func.call @feed(%local, %port, %rport, %seq, %c0, %c2, %w, %null, %c0, %null, %c0) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %k = func.call @find(%c0, %c63, %c20) : (i64, i64, i64) -> i64
    %ok = arith.cmpi sge, %k, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %ok) : (i64, i64, i1) -> i64
    %r = scf.if %ok -> (i64) {
      %a = func.call @ack_at(%k) : (i64) -> i64
      %s1 = arith.addi %seq, %c1 : i64
      %r2 = func.call @t_expect_eq(%r1, %a, %s1, %c2) : (i64, i64, i64, i64) -> i64
      %sq = func.call @seq_at(%k) : (i64) -> i64
      %r3 = func.call @t_expect_eq(%r2, %sq, %c0, %c3) : (i64, i64, i64, i64) -> i64
      func.call @cap_reset() : () -> ()
      func.call @feed(%local, %port, %rport, %seq, %ackv, %c16, %w, %null, %c0, %null, %c0) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %k2 = func.call @find(%c0, %c63, %c4) : (i64, i64, i64) -> i64
      %ok2 = arith.cmpi sge, %k2, %c0 : i64
      %r4 = func.call @expect_true(%r3, %c4, %ok2) : (i64, i64, i1) -> i64
      %x = scf.if %ok2 -> (i64) {
        %sq2 = func.call @seq_at(%k2) : (i64) -> i64
        %r5 = func.call @t_expect_eq(%r4, %sq2, %ackv, %c5) : (i64, i64, i64, i64) -> i64
        scf.yield %r5 : i64
      } else {
        scf.yield %r4 : i64
      }
      // A RST is never answered.
      func.call @cap_reset() : () -> ()
      func.call @feed(%local, %port, %rport, %seq, %c0, %c4, %w, %null, %c0, %null, %c0) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %n = func.call @cap_n() : () -> i64
      %r6 = func.call @t_expect_eq(%x, %n, %c0, %c6) : (i64, i64, i64, i64) -> i64
      scf.yield %r6 : i64
    } else {
      scf.yield %r1 : i64
    }
    llvm.call @tcp_set_output_hook(%null) : (!llvm.ptr) -> ()
    func.call @cap_reset() : () -> ()
    return %r : i64
  }

  // Passive open with SACK / timestamps / window scale, data both ways,
  // delayed ACK, the advertised window, passive close.
  func.func @test_tcp_passive_lifecycle() -> i64 {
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
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %c63 = arith.constant 63 : i64
    %lport = arith.constant 7001 : i64
    %rport = arith.constant 41001 : i64
    %w = arith.constant 1000 : i64
    %ackf = arith.constant 16 : i64
    %pshack = arith.constant 24 : i64
    %finack = arith.constant 17 : i64
    %local = arith.constant 3221225985 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @hook_on() : () -> ()
    // Handshake by hand to inspect the SYN-ACK.
    %li = llvm.call @tcp_listen(%null, %lport, %c4) : (!llvm.ptr, i64, i64) -> i64
    %g = llvm.mlir.addressof @lst : !llvm.ptr
    llvm.store %li, %g : i64, !llvm.ptr
    %ob = llvm.alloca %c24 x i8 : (i64) -> !llvm.ptr
    %tv = func.call @next_ts() : () -> i64
    %ol = func.call @o_syn(%ob, %true, %tv) : (!llvm.ptr, i1, i64) -> i64
    %isn = arith.constant 1000 : i64
    %synf = arith.constant 2 : i64
    func.call @feed(%local, %lport, %rport, %isn, %c0, %synf, %w, %ob, %ol, %null, %c0) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %k = func.call @find(%c0, %c63, %c18) : (i64, i64, i64) -> i64
    %ok = arith.cmpi sge, %k, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %ok) : (i64, i64, i1) -> i64
    %r = scf.if %ok -> (i64) {
      %a = func.call @ack_at(%k) : (i64) -> i64
      %isn1 = arith.constant 1001 : i64
      %r2 = func.call @t_expect_eq(%r1, %a, %isn1, %c2) : (i64, i64, i64, i64) -> i64
      %mss = func.call @opt_at(%k, %c2) : (i64, i64) -> !llvm.ptr
      %ws = func.call @opt_at(%k, %c3) : (i64, i64) -> !llvm.ptr
      %sp = func.call @opt_at(%k, %c4) : (i64, i64) -> !llvm.ptr
      %ts = func.call @opt_at(%k, %c8) : (i64, i64) -> !llvm.ptr
      %h1 = llvm.icmp "ne" %mss, %null : !llvm.ptr
      %h2 = llvm.icmp "ne" %ws, %null : !llvm.ptr
      %h3 = llvm.icmp "ne" %sp, %null : !llvm.ptr
      %h4 = llvm.icmp "ne" %ts, %null : !llvm.ptr
      %h12 = arith.andi %h1, %h2 : i1
      %h34 = arith.andi %h3, %h4 : i1
      %hall = arith.andi %h12, %h34 : i1
      %r3 = func.call @expect_true(%r2, %c3, %hall) : (i64, i64, i1) -> i64
      %x = scf.if %hall -> (i64) {
        %wsp = llvm.getelementptr %ws[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %wsv8 = llvm.load %wsp : !llvm.ptr -> i8
        %wsv = arith.extui %wsv8 : i8 to i64
        %r4 = func.call @t_expect_eq(%r3, %wsv, %c7, %c4) : (i64, i64, i64, i64) -> i64
        %tep = llvm.getelementptr %ts[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ecr = llvm.call @be32_ld(%tep) : (!llvm.ptr) -> i64
        %r5 = func.call @t_expect_eq(%r4, %ecr, %tv, %c5) : (i64, i64, i64, i64) -> i64
        %iss = func.call @seq_at(%k) : (i64) -> i64
        %gi = llvm.mlir.addressof @iss : !llvm.ptr
        llvm.store %iss, %gi : i64, !llvm.ptr
        %a1 = func.call @iss1(%c0) : (i64) -> i64
        func.call @cap_reset() : () -> ()
        func.call @seg(%lport, %rport, %true, %isn1, %a1, %ackf, %w, %null, %c0) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
        %l = llvm.inttoptr %li : i64 to !llvm.ptr
        %m1acc1 = arith.constant -1 : i64
        %ci = llvm.call @tcp_accept(%l, %m1acc1, %c0) : (!llvm.ptr, i64, i64) -> i64
        %acc = arith.cmpi sgt, %ci, %c0 : i64
        %r6 = func.call @expect_true(%r5, %c6, %acc) : (i64, i64, i1) -> i64
        %y = scf.if %acc -> (i64) {
          %s = llvm.inttoptr %ci : i64 to !llvm.ptr
          %st = func.call @info(%s, %c0) : (!llvm.ptr, i64) -> i64
          %r7 = func.call @t_expect_eq(%r6, %st, %c4, %c7) : (i64, i64, i64, i64) -> i64
          %opts = func.call @info(%s, %c14) : (!llvm.ptr, i64) -> i64
          %r8 = func.call @t_expect_eq(%r7, %opts, %c7, %c8) : (i64, i64, i64, i64) -> i64
          %snd = func.call @info(%s, %c7) : (!llvm.ptr, i64) -> i64
          %w128 = arith.constant 128000 : i64
          %r9 = func.call @t_expect_eq(%r8, %snd, %w128, %c9) : (i64, i64, i64, i64) -> i64
          // Data in: delivered, acknowledged after the delayed-ACK timer.
          %hello = llvm.mlir.addressof @hello : !llvm.ptr
          func.call @seg(%lport, %rport, %true, %isn1, %a1, %pshack, %w, %hello, %c5) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
          %buf = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
          %n = llvm.call @tcp_recv(%s, %buf, %c16, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
          %r10 = func.call @t_expect_eq(%r9, %n, %c5, %c10) : (i64, i64, i64, i64) -> i64
          %cmp = llvm.call @memcmp(%buf, %hello, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i32
          %cmp64 = arith.extsi %cmp : i32 to i64
          %r11 = func.call @t_expect_eq(%r10, %cmp64, %c0, %c11) : (i64, i64, i64, i64) -> i64
          %ms100 = arith.constant 100 : i64
          %ka = func.call @wait_find(%c0, %c63, %c16, %ms100) : (i64, i64, i64, i64) -> i64
          %kaok = arith.cmpi sge, %ka, %c0 : i64
          %r12 = func.call @expect_true(%r11, %c12, %kaok) : (i64, i64, i1) -> i64
          %z = scf.if %kaok -> (i64) {
            %av = func.call @ack_at(%ka) : (i64) -> i64
            %isn6 = arith.constant 1006 : i64
            %r13 = func.call @t_expect_eq(%r12, %av, %isn6, %c13) : (i64, i64, i64, i64) -> i64
            // 256 KiB buffer, shift 7; the right edge stays where it was
            // advertised (receiver SWS avoidance) after 5 bytes:
            // (262144 - 5) >> 7 = 2047.
            %wv = func.call @win_at(%ka) : (i64) -> i64
            %w2k = arith.constant 2047 : i64
            %r14 = func.call @t_expect_eq(%r13, %wv, %w2k, %c14) : (i64, i64, i64, i64) -> i64
            // Data out.
            func.call @cap_reset() : () -> ()
            %world = llvm.mlir.addressof @world : !llvm.ptr
            %sent = llvm.call @tcp_send(%s, %world, %c5, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
            %r15 = func.call @t_expect_eq(%r14, %sent, %c5, %c15) : (i64, i64, i64, i64) -> i64
            %kd = func.call @find(%c0, %c63, %pshack) : (i64, i64, i64) -> i64
            %kdok = arith.cmpi sge, %kd, %c0 : i64
            %r16 = func.call @expect_true(%r15, %c16, %kdok) : (i64, i64, i1) -> i64
            %u = scf.if %kdok -> (i64) {
              %sq = func.call @seq_at(%kd) : (i64) -> i64
              %r17 = func.call @t_expect_eq(%r16, %sq, %a1, %c17) : (i64, i64, i64, i64) -> i64
              %dl = func.call @dlen_at(%kd) : (i64) -> i64
              %r18 = func.call @t_expect_eq(%r17, %dl, %c5, %c18) : (i64, i64, i64, i64) -> i64
              // Peer acknowledges and closes.
              %a6 = func.call @iss1(%c5) : (i64) -> i64
              func.call @cap_reset() : () -> ()
              func.call @seg(%lport, %rport, %true, %isn6, %a6, %finack, %w, %null, %c0) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
              %kf = func.call @find(%c0, %c63, %c16) : (i64, i64, i64) -> i64
              %af = func.call @ack_at(%kf) : (i64) -> i64
              %isn7 = arith.constant 1007 : i64
              %r19 = func.call @t_expect_eq(%r18, %af, %isn7, %c19) : (i64, i64, i64, i64) -> i64
              %st2 = func.call @info(%s, %c0) : (!llvm.ptr, i64) -> i64
              %r20 = func.call @t_expect_eq(%r19, %st2, %c7, %c20) : (i64, i64, i64, i64) -> i64
              %eof = llvm.call @tcp_recv(%s, %buf, %c16, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
              %c21 = arith.constant 21 : i64
              %r21 = func.call @t_expect_eq(%r20, %eof, %c0, %c21) : (i64, i64, i64, i64) -> i64
              // Our FIN, then the peer's ACK ends the connection: a later
              // segment for the tuple draws a RST.
              func.call @cap_reset() : () -> ()
              llvm.call @tcp_close(%s) : (!llvm.ptr) -> ()
              %ff = func.call @find(%c0, %c63, %finack) : (i64, i64, i64) -> i64
              %ffok = arith.cmpi sge, %ff, %c0 : i64
              %c22 = arith.constant 22 : i64
              %r22 = func.call @expect_true(%r21, %c22, %ffok) : (i64, i64, i1) -> i64
              %fseq = func.call @seq_at(%ff) : (i64) -> i64
              %c23 = arith.constant 23 : i64
              %r23 = func.call @t_expect_eq(%r22, %fseq, %a6, %c23) : (i64, i64, i64, i64) -> i64
              %a7 = func.call @iss1(%c6) : (i64) -> i64
              func.call @seg(%lport, %rport, %true, %isn7, %a7, %ackf, %w, %null, %c0) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
              func.call @cap_reset() : () -> ()
              func.call @seg(%lport, %rport, %true, %isn7, %a7, %pshack, %w, %hello, %c5) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
              %rr = func.call @find(%c0, %c4, %c4) : (i64, i64, i64) -> i64
              %rrok = arith.cmpi sge, %rr, %c0 : i64
              %c24s = arith.constant 24 : i64
              %r24 = func.call @expect_true(%r23, %c24s, %rrok) : (i64, i64, i1) -> i64
              scf.yield %r24 : i64
            } else {
              llvm.call @tcp_close(%s) : (!llvm.ptr) -> ()
              scf.yield %r16 : i64
            }
            scf.yield %u : i64
          } else {
            llvm.call @tcp_close(%s) : (!llvm.ptr) -> ()
            scf.yield %r12 : i64
          }
          scf.yield %z : i64
        } else {
          scf.yield %r6 : i64
        }
        scf.yield %y : i64
      } else {
        scf.yield %r3 : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %r1 : i64
    }
    %l2 = llvm.inttoptr %li : i64 to !llvm.ptr
    llvm.call @tcp_close(%l2) : (!llvm.ptr) -> ()
    llvm.call @tcp_set_output_hook(%null) : (!llvm.ptr) -> ()
    func.call @cap_reset() : () -> ()
    return %r : i64
  }

  // Out-of-order and overlapping segments (RFC 9293 §3.10.7.4, RFC 2018):
  // immediate ACKs with SACK blocks, in-order delivery once the gap fills.
  func.func @test_tcp_reassembly() -> i64 {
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
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c63 = arith.constant 63 : i64
    %lport = arith.constant 7002 : i64
    %rport = arith.constant 41002 : i64
    %w = arith.constant 1000 : i64
    %ackf = arith.constant 16 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @hook_on() : () -> ()
    %ci = func.call @open(%lport, %rport, %true, %w) : (i64, i64, i1, i64) -> i64
    %acc = arith.cmpi sgt, %ci, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %acc) : (i64, i64, i1) -> i64
    %r = scf.if %acc -> (i64) {
      %s = llvm.inttoptr %ci : i64 to !llvm.ptr
      %a1 = func.call @iss1(%c0) : (i64) -> i64
      %al = llvm.mlir.addressof @alpha : !llvm.ptr
      // Bytes 5..10 first: ACK 1001 with SACK 1006-1011.
      %d5 = llvm.getelementptr %al[%c5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %s1006 = arith.constant 1006 : i64
      func.call @seg(%lport, %rport, %true, %s1006, %a1, %ackf, %w, %d5, %c5) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      %k1 = func.call @find(%c0, %c63, %c16) : (i64, i64, i64) -> i64
      %ok1 = arith.cmpi sge, %k1, %c0 : i64
      %r2 = func.call @expect_true(%r1, %c2, %ok1) : (i64, i64, i1) -> i64
      %x = scf.if %ok1 -> (i64) {
        %av = func.call @ack_at(%k1) : (i64) -> i64
        %s1001 = arith.constant 1001 : i64
        %r3 = func.call @t_expect_eq(%r2, %av, %s1001, %c3) : (i64, i64, i64, i64) -> i64
        %sk = func.call @opt_at(%k1, %c5) : (i64, i64) -> !llvm.ptr
        %hs = llvm.icmp "ne" %sk, %null : !llvm.ptr
        %r4 = func.call @expect_true(%r3, %c4, %hs) : (i64, i64, i1) -> i64
        %y = scf.if %hs -> (i64) {
          %p2 = llvm.getelementptr %sk[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %bs = llvm.call @be32_ld(%p2) : (!llvm.ptr) -> i64
          %p6 = llvm.getelementptr %sk[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %be = llvm.call @be32_ld(%p6) : (!llvm.ptr) -> i64
          %r5 = func.call @t_expect_eq(%r4, %bs, %s1006, %c5) : (i64, i64, i64, i64) -> i64
          %s1011 = arith.constant 1011 : i64
          %r6 = func.call @t_expect_eq(%r5, %be, %s1011, %c6) : (i64, i64, i64, i64) -> i64
          scf.yield %r6 : i64
        } else {
          scf.yield %r4 : i64
        }
        // Overlap 3..8 (into the buffered block): its duplicate part
        // 1006-1009 is the first, D-SACK block (RFC 2883 §4.2), the merged
        // block 1004-1011 the second (rule 4).  Then 0..5 overlapping the
        // start: everything up to 10 becomes in order.
        func.call @cap_reset() : () -> ()
        %d3 = llvm.getelementptr %al[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %s1004 = arith.constant 1004 : i64
        func.call @seg(%lport, %rport, %true, %s1004, %a1, %ackf, %w, %d3, %c5) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
        %k2 = func.call @find(%c0, %c63, %c16) : (i64, i64, i64) -> i64
        %sk2 = func.call @opt_at(%k2, %c5) : (i64, i64) -> !llvm.ptr
        %hs2 = llvm.icmp "ne" %sk2, %null : !llvm.ptr
        %r7 = func.call @expect_true(%y, %c7, %hs2) : (i64, i64, i1) -> i64
        %z = scf.if %hs2 -> (i64) {
          %d0:3 = func.call @sack_at(%k2, %c0) : (i64, i64) -> (i64, i64, i64)
          %r8 = func.call @t_expect_eq(%r7, %d0#0, %s1006, %c8) : (i64, i64, i64, i64) -> i64
          %s1009 = arith.constant 1009 : i64
          %c81 = arith.constant 81 : i64
          %r81 = func.call @t_expect_eq(%r8, %d0#1, %s1009, %c81) : (i64, i64, i64, i64) -> i64
          %d1:3 = func.call @sack_at(%k2, %c1) : (i64, i64) -> (i64, i64, i64)
          %c82 = arith.constant 82 : i64
          %r82 = func.call @t_expect_eq(%r81, %d1#0, %s1004, %c82) : (i64, i64, i64, i64) -> i64
          %s1011e = arith.constant 1011 : i64
          %c83 = arith.constant 83 : i64
          %r83 = func.call @t_expect_eq(%r82, %d1#1, %s1011e, %c83) : (i64, i64, i64, i64) -> i64
          scf.yield %r83 : i64
        } else {
          scf.yield %r7 : i64
        }
        func.call @cap_reset() : () -> ()
        func.call @seg(%lport, %rport, %true, %s1001, %a1, %ackf, %w, %al, %c5) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
        %k3 = func.call @find(%c0, %c63, %c16) : (i64, i64, i64) -> i64
        %av3 = func.call @ack_at(%k3) : (i64) -> i64
        %s1011b = arith.constant 1011 : i64
        %r9 = func.call @t_expect_eq(%z, %av3, %s1011b, %c9) : (i64, i64, i64, i64) -> i64
        %buf = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
        %n = llvm.call @tcp_recv(%s, %buf, %c32, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %r10 = func.call @t_expect_eq(%r9, %n, %c10, %c10) : (i64, i64, i64, i64) -> i64
        %cmp = llvm.call @memcmp(%buf, %al, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %cmp64 = arith.extsi %cmp : i32 to i64
        %c11 = arith.constant 11 : i64
        %r11 = func.call @t_expect_eq(%r10, %cmp64, %c0, %c11) : (i64, i64, i64, i64) -> i64
        // A wholly duplicate segment is acknowledged at once.
        func.call @cap_reset() : () -> ()
        func.call @seg(%lport, %rport, %true, %s1001, %a1, %ackf, %w, %al, %c3) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
        %k4 = func.call @find(%c0, %c63, %c16) : (i64, i64, i64) -> i64
        %ok4 = arith.cmpi sge, %k4, %c0 : i64
        %c12 = arith.constant 12 : i64
        %r12 = func.call @expect_true(%r11, %c12, %ok4) : (i64, i64, i1) -> i64
        %s1011c = arith.constant 1011 : i64
        func.call @teardown(%s, %lport, %rport, %s1011c) : (!llvm.ptr, i64, i64, i64) -> ()
        scf.yield %r12 : i64
      } else {
        %s1001 = arith.constant 1001 : i64
        func.call @teardown(%s, %lport, %rport, %s1001) : (!llvm.ptr, i64, i64, i64) -> ()
        scf.yield %r2 : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // RFC 5961: an in-window RST or a SYN draws a challenge ACK and leaves
  // the connection up; the exact RST resets it (ECONNRESET).
  func.func @test_tcp_rfc5961() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c63 = arith.constant 63 : i64
    %lport = arith.constant 7003 : i64
    %rport = arith.constant 41003 : i64
    %w = arith.constant 1000 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @hook_on() : () -> ()
    %ci = func.call @open(%lport, %rport, %false, %w) : (i64, i64, i1, i64) -> i64
    %acc = arith.cmpi sgt, %ci, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %acc) : (i64, i64, i1) -> i64
    %r = scf.if %acc -> (i64) {
      %s = llvm.inttoptr %ci : i64 to !llvm.ptr
      %inwin = arith.constant 1101 : i64
      func.call @seg(%lport, %rport, %false, %inwin, %c0, %c4, %c0, %null, %c0) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      %k = func.call @find(%c0, %c63, %c16) : (i64, i64, i64) -> i64
      %ok = arith.cmpi sge, %k, %c0 : i64
      %r2 = func.call @expect_true(%r1, %c2, %ok) : (i64, i64, i1) -> i64
      %st = func.call @info(%s, %c0) : (!llvm.ptr, i64) -> i64
      %r3 = func.call @t_expect_eq(%r2, %st, %c4, %c3) : (i64, i64, i64, i64) -> i64
      func.call @cap_reset() : () -> ()
      %a1 = func.call @iss1(%c0) : (i64) -> i64
      %synseq = arith.constant 1500 : i64
      func.call @seg(%lport, %rport, %false, %synseq, %c0, %c2, %w, %null, %c0) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      %k2 = func.call @find(%c0, %c63, %c16) : (i64, i64, i64) -> i64
      %ok2 = arith.cmpi sge, %k2, %c0 : i64
      %r4 = func.call @expect_true(%r3, %c4, %ok2) : (i64, i64, i1) -> i64
      %st2 = func.call @info(%s, %c0) : (!llvm.ptr, i64) -> i64
      %r5 = func.call @t_expect_eq(%r4, %st2, %c4, %c5) : (i64, i64, i64, i64) -> i64
      %exact = arith.constant 1001 : i64
      func.call @seg(%lport, %rport, %false, %exact, %c0, %c4, %c0, %null, %c0) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      %st3 = func.call @info(%s, %c0) : (!llvm.ptr, i64) -> i64
      %r6 = func.call @t_expect_eq(%r5, %st3, %c0, %c6) : (i64, i64, i64, i64) -> i64
      %buf = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
      %e = llvm.call @tcp_recv(%s, %buf, %c16, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %reset = arith.constant -104 : i64
      %r7 = func.call @t_expect_eq(%r6, %e, %reset, %c7) : (i64, i64, i64, i64) -> i64
      func.call @teardown(%s, %lport, %rport, %exact) : (!llvm.ptr, i64, i64, i64) -> ()
      scf.yield %r7 : i64
    } else {
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // Unacknowledged data is retransmitted (TLP / RTO, RFC 8985 §7, RFC 6298).
  func.func @test_tcp_retransmit() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c13 = arith.constant 13 : i64
    %c24 = arith.constant 24 : i64
    %c63 = arith.constant 63 : i64
    %lport = arith.constant 7004 : i64
    %rport = arith.constant 41004 : i64
    %w = arith.constant 1000 : i64
    %true = arith.constant true
    %ackf = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @hook_on() : () -> ()
    %ci = func.call @open(%lport, %rport, %true, %w) : (i64, i64, i1, i64) -> i64
    %acc = arith.cmpi sgt, %ci, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %acc) : (i64, i64, i1) -> i64
    %r = scf.if %acc -> (i64) {
      %s = llvm.inttoptr %ci : i64 to !llvm.ptr
      %hello = llvm.mlir.addressof @hello : !llvm.ptr
      %n = llvm.call @tcp_send(%s, %hello, %c5, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %k0 = func.call @find(%c0, %c63, %c24) : (i64, i64, i64) -> i64
      %ok0 = arith.cmpi sge, %k0, %c0 : i64
      %r2 = func.call @expect_true(%r1, %c2, %ok0) : (i64, i64, i1) -> i64
      %k1i = arith.addi %k0, %c1 : i64
      %ms = arith.constant 1500 : i64
      %k1 = func.call @wait_find(%k1i, %c63, %c24, %ms) : (i64, i64, i64, i64) -> i64
      %ok1 = arith.cmpi sge, %k1, %c0 : i64
      %r3 = func.call @expect_true(%r2, %c3, %ok1) : (i64, i64, i1) -> i64
      %x = scf.if %ok1 -> (i64) {
        %sq0 = func.call @seq_at(%k0) : (i64) -> i64
        %sq1 = func.call @seq_at(%k1) : (i64) -> i64
        %r4 = func.call @t_expect_eq(%r3, %sq1, %sq0, %c4) : (i64, i64, i64, i64) -> i64
        %rt = func.call @info(%s, %c13) : (!llvm.ptr, i64) -> i64
        %some = arith.cmpi sge, %rt, %c1 : i64
        %r5 = func.call @expect_true(%r4, %c5, %some) : (i64, i64, i1) -> i64
        scf.yield %r5 : i64
      } else {
        scf.yield %r3 : i64
      }
      %a6 = func.call @iss1(%c5) : (i64) -> i64
      %isn1 = arith.constant 1001 : i64
      func.call @seg(%lport, %rport, %true, %isn1, %a6, %ackf, %w, %null, %c0) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      %unacked = func.call @info(%s, %c3) : (!llvm.ptr, i64) -> i64
      func.call @teardown(%s, %lport, %rport, %isn1) : (!llvm.ptr, i64, i64, i64) -> ()
      scf.yield %x : i64
    } else {
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // RACK (RFC 8985 §6): segments 2-4 SACKed, segment 1 is declared lost
  // and retransmitted well before the RTO; recovery starts.
  func.func @test_tcp_rack() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c18 = arith.constant 18 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c63 = arith.constant 63 : i64
    %lport = arith.constant 7005 : i64
    %rport = arith.constant 41005 : i64
    %w = arith.constant 1000 : i64
    %len = arith.constant 2096 : i64
    %seglen = arith.constant 524 : i64
    %true = arith.constant true
    %ackf = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %local = arith.constant 3221225985 : i64
    func.call @hook_on() : () -> ()
    %ci = func.call @open(%lport, %rport, %true, %w) : (i64, i64, i1, i64) -> i64
    %acc = arith.cmpi sgt, %ci, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %acc) : (i64, i64, i1) -> i64
    %r = scf.if %acc -> (i64) {
      %s = llvm.inttoptr %ci : i64 to !llvm.ptr
      %nd = llvm.call @tcp_setopt(%s, %c1, %c1) : (!llvm.ptr, i64, i64) -> i64
      %buf = llvm.call @alloc_zeroed(%len) : (i64) -> !llvm.ptr
      %n = llvm.call @tcp_send(%s, %buf, %len, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %r2 = func.call @t_expect_eq(%r1, %n, %len, %c2) : (i64, i64, i64, i64) -> i64
      %cnt = func.call @cap_n() : () -> i64
      %r3 = func.call @t_expect_eq(%r2, %cnt, %c4, %c3) : (i64, i64, i64, i64) -> i64
      // SACK the last three segments.
      %b0 = func.call @iss1(%seglen) : (i64) -> i64
      %b1 = func.call @iss1(%len) : (i64) -> i64
      %a1 = func.call @iss1(%c0) : (i64) -> i64
      %ob = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
      %ol = func.call @o_ts(%ob, %true, %b0, %b1) : (!llvm.ptr, i1, i64, i64) -> i64
      %isn1 = arith.constant 1001 : i64
      func.call @feed(%local, %lport, %rport, %isn1, %a1, %ackf, %w, %ob, %ol, %null, %c0) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      // The first segment is retransmitted (a tail-loss probe may have
      // resent the last one before the SACK arrived on a loaded host).
      %ms = arith.constant 100 : i64
      %k = func.call @wait_seq(%c4, %a1, %ms) : (i64, i64, i64) -> i64
      %ok = arith.cmpi sge, %k, %c0 : i64
      %r4 = func.call @expect_true(%r3, %c4, %ok) : (i64, i64, i1) -> i64
      %x = scf.if %ok -> (i64) {
        %rec = func.call @info(%s, %c18) : (!llvm.ptr, i64) -> i64
        %r6 = func.call @t_expect_eq(%r4, %rec, %c1, %c6) : (i64, i64, i64, i64) -> i64
        scf.yield %r6 : i64
      } else {
        scf.yield %r4 : i64
      }
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      func.call @teardown(%s, %lport, %rport, %isn1) : (!llvm.ptr, i64, i64, i64) -> ()
      scf.yield %x : i64
    } else {
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // Without SACK: three duplicate ACKs trigger fast retransmit (RFC 5681
  // §3.2, RFC 6582).
  func.func @test_tcp_newreno() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c24 = arith.constant 24 : i64
    %c63 = arith.constant 63 : i64
    %lport = arith.constant 7006 : i64
    %rport = arith.constant 41006 : i64
    %w = arith.constant 60000 : i64
    %len = arith.constant 2144 : i64
    %false = arith.constant false
    %ackf = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @hook_on() : () -> ()
    %ci = func.call @open(%lport, %rport, %false, %w) : (i64, i64, i1, i64) -> i64
    %acc = arith.cmpi sgt, %ci, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %acc) : (i64, i64, i1) -> i64
    %r = scf.if %acc -> (i64) {
      %s = llvm.inttoptr %ci : i64 to !llvm.ptr
      %nd = llvm.call @tcp_setopt(%s, %c1, %c1) : (!llvm.ptr, i64, i64) -> i64
      %buf = llvm.call @alloc_zeroed(%len) : (i64) -> !llvm.ptr
      %n = llvm.call @tcp_send(%s, %buf, %len, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %cnt = func.call @cap_n() : () -> i64
      %r2 = func.call @t_expect_eq(%r1, %cnt, %c4, %c2) : (i64, i64, i64, i64) -> i64
      %a1 = func.call @iss1(%c0) : (i64) -> i64
      %isn1 = arith.constant 1001 : i64
      scf.for %i = %c0 to %c3 step %c1 : i64 {
        func.call @seg(%lport, %rport, %false, %isn1, %a1, %ackf, %w, %null, %c0) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      }
      %k = func.call @find(%c4, %c63, %c24) : (i64, i64, i64) -> i64
      %ok = arith.cmpi sge, %k, %c0 : i64
      %r3 = func.call @expect_true(%r2, %c3, %ok) : (i64, i64, i1) -> i64
      %x = scf.if %ok -> (i64) {
        %sq = func.call @seq_at(%k) : (i64) -> i64
        %r4 = func.call @t_expect_eq(%r3, %sq, %a1, %c4) : (i64, i64, i64, i64) -> i64
        scf.yield %r4 : i64
      } else {
        scf.yield %r3 : i64
      }
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      func.call @teardown(%s, %lport, %rport, %isn1) : (!llvm.ptr, i64, i64, i64) -> ()
      scf.yield %x : i64
    } else {
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // Proportional Rate Reduction (RFC 9937 §6.2): ten segments in flight,
  // the peer SACKs the second (RACK declares the first lost, at once or on
  // its timer: recovery starts, CUBIC's ssthresh is 0.7 of the window, the
  // first is retransmitted), then the third and the fourth.  With PRR the
  // new segment after the window has left by the fourth's ACK (SndCnt
  // turns positive after one or two delivered segments while the pipe is
  // still above ssthresh); a window held at ssthresh (RFC 6675) sends no
  // new data until the pipe is a segment below ssthresh, two or three
  // SACKed segments later.
  func.func @test_tcp_prr() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c32 = arith.constant 32 : i64
    %lport = arith.constant 7016 : i64
    %rport = arith.constant 41016 : i64
    %w = arith.constant 1000 : i64
    %seglen = arith.constant 524 : i64
    %len = arith.constant 10480 : i64
    %true = arith.constant true
    %ackf = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %local = arith.constant 3221225985 : i64
    %isn1 = arith.constant 1001 : i64
    func.call @hook_on() : () -> ()
    %ci = func.call @open(%lport, %rport, %true, %w) : (i64, i64, i1, i64) -> i64
    %acc = arith.cmpi sgt, %ci, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %acc) : (i64, i64, i1) -> i64
    %r = scf.if %acc -> (i64) {
      %s = llvm.inttoptr %ci : i64 to !llvm.ptr
      %nd = llvm.call @tcp_setopt(%s, %c1, %c1) : (!llvm.ptr, i64, i64) -> i64
      %buf = llvm.call @alloc_zeroed(%len) : (i64) -> !llvm.ptr
      %n = llvm.call @tcp_send(%s, %buf, %len, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %r2 = func.call @t_expect_eq(%r1, %n, %len, %c2) : (i64, i64, i64, i64) -> i64
      // The initial window: ten segments.
      %cnt = func.call @cap_n() : () -> i64
      %r3 = func.call @t_expect_eq(%r2, %cnt, %c10, %c3) : (i64, i64, i64, i64) -> i64
      %a1 = func.call @iss1(%c0) : (i64) -> i64
      %ob = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
      // SACK segment 1; segment 0 comes back once RACK's timer fires.
      %s1 = func.call @iss1(%seglen) : (i64) -> i64
      %o2 = arith.constant 1048 : i64
      %e1 = func.call @iss1(%o2) : (i64) -> i64
      %ol1 = func.call @o_ts(%ob, %true, %s1, %e1) : (!llvm.ptr, i1, i64, i64) -> i64
      func.call @feed(%local, %lport, %rport, %isn1, %a1, %ackf, %w, %ob, %ol1, %null, %c0) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %ms = arith.constant 100 : i64
      %k = func.call @wait_seq(%c10, %a1, %ms) : (i64, i64, i64) -> i64
      %rx = arith.cmpi sge, %k, %c0 : i64
      %r4 = func.call @expect_true(%r3, %c4, %rx) : (i64, i64, i1) -> i64
      // SACK segments 1-2, then 1-3.
      %o3 = arith.constant 1572 : i64
      %e2 = func.call @iss1(%o3) : (i64) -> i64
      %ol2 = func.call @o_ts(%ob, %true, %s1, %e2) : (!llvm.ptr, i1, i64, i64) -> i64
      func.call @feed(%local, %lport, %rport, %isn1, %a1, %ackf, %w, %ob, %ol2, %null, %c0) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %o4 = arith.constant 2096 : i64
      %e3 = func.call @iss1(%o4) : (i64) -> i64
      %ol3 = func.call @o_ts(%ob, %true, %s1, %e3) : (!llvm.ptr, i1, i64, i64) -> i64
      func.call @feed(%local, %lport, %rport, %isn1, %a1, %ackf, %w, %ob, %ol3, %null, %c0) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      // The new segment at offset 5240.
      %o10 = arith.constant 5240 : i64
      %q10 = func.call @iss1(%o10) : (i64) -> i64
      %ms2 = arith.constant 20 : i64
      %k2 = func.call @wait_seq(%c10, %q10, %ms2) : (i64, i64, i64) -> i64
      %sent = arith.cmpi sge, %k2, %c0 : i64
      %r5 = func.call @expect_true(%r4, %c5, %sent) : (i64, i64, i1) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      func.call @teardown(%s, %lport, %rport, %isn1) : (!llvm.ptr, i64, i64, i64) -> ()
      scf.yield %r5 : i64
    } else {
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // Zero window (RFC 9293 §3.8.6.1): nothing is sent, the persist timer
  // probes with a zero-length segment at snd.una - 1, an opened window
  // releases the data.
  func.func @test_tcp_zero_window() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c63 = arith.constant 63 : i64
    %lport = arith.constant 7007 : i64
    %rport = arith.constant 41007 : i64
    %false = arith.constant false
    %ackf = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @hook_on() : () -> ()
    %ci = func.call @open(%lport, %rport, %false, %c0) : (i64, i64, i1, i64) -> i64
    %acc = arith.cmpi sgt, %ci, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %acc) : (i64, i64, i1) -> i64
    %r = scf.if %acc -> (i64) {
      %s = llvm.inttoptr %ci : i64 to !llvm.ptr
      %hello = llvm.mlir.addressof @hello : !llvm.ptr
      %n = llvm.call @tcp_send(%s, %hello, %c5, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %r2 = func.call @t_expect_eq(%r1, %n, %c5, %c2) : (i64, i64, i64, i64) -> i64
      %d = func.call @find(%c0, %c63, %c24) : (i64, i64, i64) -> i64
      %none = arith.constant -1 : i64
      %r3 = func.call @t_expect_eq(%r2, %d, %none, %c3) : (i64, i64, i64, i64) -> i64
      %ms = arith.constant 1500 : i64
      %p = func.call @wait_find(%c0, %c63, %c16, %ms) : (i64, i64, i64, i64) -> i64
      %okp = arith.cmpi sge, %p, %c0 : i64
      %r4 = func.call @expect_true(%r3, %c4, %okp) : (i64, i64, i1) -> i64
      %x = scf.if %okp -> (i64) {
        %sq = func.call @seq_at(%p) : (i64) -> i64
        %m1 = arith.constant -1 : i64
        %want = func.call @iss1(%m1) : (i64) -> i64
        %r5 = func.call @t_expect_eq(%r4, %sq, %want, %c5) : (i64, i64, i64, i64) -> i64
        %dl = func.call @dlen_at(%p) : (i64) -> i64
        %r6 = func.call @t_expect_eq(%r5, %dl, %c0, %c6) : (i64, i64, i64, i64) -> i64
        scf.yield %r6 : i64
      } else {
        scf.yield %r4 : i64
      }
      func.call @cap_reset() : () -> ()
      %a1 = func.call @iss1(%c0) : (i64) -> i64
      %isn1 = arith.constant 1001 : i64
      %w = arith.constant 1000 : i64
      func.call @seg(%lport, %rport, %false, %isn1, %a1, %ackf, %w, %null, %c0) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      %dd = func.call @find(%c0, %c63, %c24) : (i64, i64, i64) -> i64
      %okd = arith.cmpi sge, %dd, %c0 : i64
      %r7 = func.call @expect_true(%x, %c7, %okd) : (i64, i64, i1) -> i64
      func.call @teardown(%s, %lport, %rport, %isn1) : (!llvm.ptr, i64, i64, i64) -> ()
      scf.yield %r7 : i64
    } else {
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // PAWS (RFC 7323 §5): a segment with an older TSval is dropped and
  // acknowledged; its data is not delivered.
  func.func @test_tcp_paws() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c63 = arith.constant 63 : i64
    %lport = arith.constant 7008 : i64
    %rport = arith.constant 41008 : i64
    %w = arith.constant 1000 : i64
    %true = arith.constant true
    %pshack = arith.constant 24 : i64
    %local = arith.constant 3221225985 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @hook_on() : () -> ()
    %ci = func.call @open(%lport, %rport, %true, %w) : (i64, i64, i1, i64) -> i64
    %acc = arith.cmpi sgt, %ci, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %acc) : (i64, i64, i1) -> i64
    %r = scf.if %acc -> (i64) {
      %s = llvm.inttoptr %ci : i64 to !llvm.ptr
      %a1 = func.call @iss1(%c0) : (i64) -> i64
      %ob = llvm.alloca %c12 x i8 : (i64) -> !llvm.ptr
      %w0 = arith.constant 16844810 : i64
      llvm.call @be32_st(%ob, %w0) : (!llvm.ptr, i64) -> ()
      %b4 = llvm.getelementptr %ob[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %old = arith.constant 5 : i64
      llvm.call @be32_st(%b4, %old) : (!llvm.ptr, i64) -> ()
      %b8 = llvm.getelementptr %ob[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be32_st(%b8, %c0) : (!llvm.ptr, i64) -> ()
      %hello = llvm.mlir.addressof @hello : !llvm.ptr
      %isn1 = arith.constant 1001 : i64
      func.call @feed(%local, %lport, %rport, %isn1, %a1, %pshack, %w, %ob, %c12, %hello, %c5) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %k = func.call @find(%c0, %c63, %c16) : (i64, i64, i64) -> i64
      %ok = arith.cmpi sge, %k, %c0 : i64
      %r2 = func.call @expect_true(%r1, %c2, %ok) : (i64, i64, i1) -> i64
      %av = func.call @ack_at(%k) : (i64) -> i64
      %r3 = func.call @t_expect_eq(%r2, %av, %isn1, %c3) : (i64, i64, i64, i64) -> i64
      %buf = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
      %n = llvm.call @tcp_recv(%s, %buf, %c16, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %eagain = arith.constant -11 : i64
      %r4 = func.call @t_expect_eq(%r3, %n, %eagain, %c4) : (i64, i64, i64, i64) -> i64
      func.call @teardown(%s, %lport, %rport, %isn1) : (!llvm.ptr, i64, i64, i64) -> ()
      scf.yield %r4 : i64
    } else {
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // Nagle (RFC 9293 §3.7.4): a second small write waits for the ACK of the
  // first; with TCP_NODELAY it goes out at once.
  func.func @test_tcp_nagle() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c24 = arith.constant 24 : i64
    %c63 = arith.constant 63 : i64
    %lport = arith.constant 7009 : i64
    %rport = arith.constant 41009 : i64
    %w = arith.constant 60000 : i64
    %false = arith.constant false
    %ackf = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @hook_on() : () -> ()
    %ci = func.call @open(%lport, %rport, %false, %w) : (i64, i64, i1, i64) -> i64
    %acc = arith.cmpi sgt, %ci, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %acc) : (i64, i64, i1) -> i64
    %r = scf.if %acc -> (i64) {
      %s = llvm.inttoptr %ci : i64 to !llvm.ptr
      %hello = llvm.mlir.addressof @hello : !llvm.ptr
      %n1 = llvm.call @tcp_send(%s, %hello, %c5, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %n2 = llvm.call @tcp_send(%s, %hello, %c5, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %cnt = func.call @cap_n() : () -> i64
      %r2 = func.call @t_expect_eq(%r1, %cnt, %c1, %c2) : (i64, i64, i64, i64) -> i64
      %a6 = func.call @iss1(%c5) : (i64) -> i64
      %isn1 = arith.constant 1001 : i64
      func.call @seg(%lport, %rport, %false, %isn1, %a6, %ackf, %w, %null, %c0) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      %k = func.call @find(%c1, %c63, %c24) : (i64, i64, i64) -> i64
      %ok = arith.cmpi sge, %k, %c0 : i64
      %r3 = func.call @expect_true(%r2, %c3, %ok) : (i64, i64, i1) -> i64
      %sq = func.call @seq_at(%k) : (i64) -> i64
      %r4 = func.call @t_expect_eq(%r3, %sq, %a6, %c4) : (i64, i64, i64, i64) -> i64
      // NODELAY: sent while the previous write is unacknowledged.
      %nd = llvm.call @tcp_setopt(%s, %c1, %c1) : (!llvm.ptr, i64, i64) -> i64
      func.call @cap_reset() : () -> ()
      %n3 = llvm.call @tcp_send(%s, %hello, %c5, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %cnt2 = func.call @cap_n() : () -> i64
      %r5 = func.call @t_expect_eq(%r4, %cnt2, %c1, %c5) : (i64, i64, i64, i64) -> i64
      func.call @teardown(%s, %lport, %rport, %isn1) : (!llvm.ptr, i64, i64, i64) -> ()
      scf.yield %r5 : i64
    } else {
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // Keepalive (RFC 9293 §3.8.4): after the idle time a zero-length probe
  // at snd.nxt - 1.
  func.func @test_tcp_keepalive() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c63 = arith.constant 63 : i64
    %lport = arith.constant 7010 : i64
    %rport = arith.constant 41010 : i64
    %w = arith.constant 60000 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @hook_on() : () -> ()
    %ci = func.call @open(%lport, %rport, %false, %w) : (i64, i64, i1, i64) -> i64
    %acc = arith.cmpi sgt, %ci, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %acc) : (i64, i64, i1) -> i64
    %r = scf.if %acc -> (i64) {
      %s = llvm.inttoptr %ci : i64 to !llvm.ptr
      %idle = arith.constant 100 : i64
      %e = llvm.call @tcp_setopt(%s, %c2, %idle) : (!llvm.ptr, i64, i64) -> i64
      %r2 = func.call @t_expect_eq(%r1, %e, %c0, %c2) : (i64, i64, i64, i64) -> i64
      %ms = arith.constant 600 : i64
      %k = func.call @wait_find(%c0, %c63, %c16, %ms) : (i64, i64, i64, i64) -> i64
      %ok = arith.cmpi sge, %k, %c0 : i64
      %r3 = func.call @expect_true(%r2, %c3, %ok) : (i64, i64, i1) -> i64
      %x = scf.if %ok -> (i64) {
        %sq = func.call @seq_at(%k) : (i64) -> i64
        %m1 = arith.constant -1 : i64
        %want = func.call @iss1(%m1) : (i64) -> i64
        %r4 = func.call @t_expect_eq(%r3, %sq, %want, %c4) : (i64, i64, i64, i64) -> i64
        scf.yield %r4 : i64
      } else {
        scf.yield %r3 : i64
      }
      %isn1 = arith.constant 1001 : i64
      func.call @teardown(%s, %lport, %rport, %isn1) : (!llvm.ptr, i64, i64, i64) -> ()
      scf.yield %x : i64
    } else {
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // Active close: FIN-WAIT-1 -> FIN-WAIT-2 -> TIME-WAIT.
  func.func @test_tcp_active_close() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c63 = arith.constant 63 : i64
    %lport = arith.constant 7011 : i64
    %rport = arith.constant 41011 : i64
    %w = arith.constant 60000 : i64
    %false = arith.constant false
    %ackf = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @hook_on() : () -> ()
    %ci = func.call @open(%lport, %rport, %false, %w) : (i64, i64, i1, i64) -> i64
    %acc = arith.cmpi sgt, %ci, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %acc) : (i64, i64, i1) -> i64
    %r = scf.if %acc -> (i64) {
      %s = llvm.inttoptr %ci : i64 to !llvm.ptr
      %e = llvm.call @tcp_shutdown(%s, %c1) : (!llvm.ptr, i64) -> i64
      %k = func.call @find(%c0, %c63, %c17) : (i64, i64, i64) -> i64
      %ok = arith.cmpi sge, %k, %c0 : i64
      %r2 = func.call @expect_true(%r1, %c2, %ok) : (i64, i64, i1) -> i64
      %st1 = func.call @info(%s, %c0) : (!llvm.ptr, i64) -> i64
      %r3 = func.call @t_expect_eq(%r2, %st1, %c5, %c3) : (i64, i64, i64, i64) -> i64
      %a2 = func.call @iss1(%c1) : (i64) -> i64
      %isn1 = arith.constant 1001 : i64
      func.call @seg(%lport, %rport, %false, %isn1, %a2, %ackf, %w, %null, %c0) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      %st2 = func.call @info(%s, %c0) : (!llvm.ptr, i64) -> i64
      %r4 = func.call @t_expect_eq(%r3, %st2, %c6, %c4) : (i64, i64, i64, i64) -> i64
      func.call @cap_reset() : () -> ()
      func.call @seg(%lport, %rport, %false, %isn1, %a2, %c17, %w, %null, %c0) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      %st3 = func.call @info(%s, %c0) : (!llvm.ptr, i64) -> i64
      %r5 = func.call @t_expect_eq(%r4, %st3, %c10, %c5) : (i64, i64, i64, i64) -> i64
      %ka = func.call @find(%c0, %c63, %c16) : (i64, i64, i64) -> i64
      %av = func.call @ack_at(%ka) : (i64) -> i64
      %isn2 = arith.constant 1002 : i64
      %r6 = func.call @t_expect_eq(%r5, %av, %isn2, %c6) : (i64, i64, i64, i64) -> i64
      // The user's end of the stream: EOF.
      %buf = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
      %eof = llvm.call @tcp_recv(%s, %buf, %c16, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %r7 = func.call @t_expect_eq(%r6, %eof, %c0, %c7) : (i64, i64, i64, i64) -> i64
      func.call @teardown(%s, %lport, %rport, %isn2) : (!llvm.ptr, i64, i64, i64) -> ()
      scf.yield %r7 : i64
    } else {
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // A listener with backlog 1 keeps one half-open child: a second SYN is
  // answered with a SYN cookie (RFC 4987) instead of a second child.
  func.func @test_tcp_backlog() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    %c18 = arith.constant 18 : i64
    %c63 = arith.constant 63 : i64
    %lport = arith.constant 7012 : i64
    %ra = arith.constant 41012 : i64
    %rb = arith.constant 41013 : i64
    %isn = arith.constant 9000 : i64
    %w = arith.constant 1000 : i64
    %synf = arith.constant 2 : i64
    %local = arith.constant 3221225985 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @hook_on() : () -> ()
    %li = llvm.call @tcp_listen(%null, %lport, %c1) : (!llvm.ptr, i64, i64) -> i64
    %l = llvm.inttoptr %li : i64 to !llvm.ptr
    %c15 = arith.constant 15 : i64
    %d0 = llvm.call @tcp_stat(%c9) : (i64) -> i64
    %k0 = llvm.call @tcp_stat(%c15) : (i64) -> i64
    func.call @feed(%local, %lport, %ra, %isn, %c0, %synf, %w, %null, %c0, %null, %c0) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @feed(%local, %lport, %rb, %isn, %c0, %synf, %w, %null, %c0, %null, %c0) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    // Two SYN-ACKs (a child's and a cookie), no drop.
    %n = func.call @cap_n() : () -> i64
    %r1 = func.call @t_expect_eq(%c0, %n, %c2, %c1) : (i64, i64, i64, i64) -> i64
    %d1 = llvm.call @tcp_stat(%c9) : (i64) -> i64
    %dd = arith.subi %d1, %d0 : i64
    %r2a = func.call @t_expect_eq(%r1, %dd, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %k1 = llvm.call @tcp_stat(%c15) : (i64) -> i64
    %kd = arith.subi %k1, %k0 : i64
    %r2 = func.call @t_expect_eq(%r2a, %kd, %c1, %c3) : (i64, i64, i64, i64) -> i64
    // Closing the listener with a half-open child; the child's RST ends it.
    %isn1 = arith.constant 9001 : i64
    %rst = arith.constant 4 : i64
    llvm.call @tcp_close(%l) : (!llvm.ptr) -> ()
    func.call @feed(%local, %lport, %ra, %isn1, %c0, %rst, %c0, %null, %c0, %null, %c0) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    llvm.call @tcp_set_output_hook(%null) : (!llvm.ptr) -> ()
    func.call @cap_reset() : () -> ()
    return %r2 : i64
  }

  // Active open (RFC 9293 §3.10.7.3) in a helper task while this task
  // plays the peer: our SYN offers MSS, SACK, timestamps and window scale;
  // the SYN-ACK completes the connection; a RST+ACK refuses the next one.
  func.func private @connector(%arg: !llvm.ptr) -> i64 {
    %port = llvm.ptrtoint %arg : !llvm.ptr to i64
    %c16 = arith.constant 16 : i64
    %a = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
    %peer = arith.constant 3325256711 : i64
    llvm.call @ipa_set4(%a, %peer) : (!llvm.ptr, i64) -> ()
    %to = arith.constant 3000000000 : i64
    %r = llvm.call @tcp_connect(%a, %port, %to) : (!llvm.ptr, i64, i64) -> i64
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_tcp_active_open() -> i64 {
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
    %c32 = arith.constant 32 : i64
    %c63 = arith.constant 63 : i64
    %c120 = arith.constant 120 : i64
    %port = arith.constant 80 : i64
    %port2 = arith.constant 81 : i64
    %isn = arith.constant 777 : i64
    %w = arith.constant 2000 : i64
    %synack = arith.constant 18 : i64
    %rstack = arith.constant 20 : i64
    %mask = arith.constant 4294967295 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @hook_on() : () -> ()
    // An IPv4 source address is needed; borrow 192.0.2.1/24 if none.
    %have = llvm.call @net_addr4() : () -> i64
    %none = arith.cmpi eq, %have, %c0 : i64
    %me = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
    %local0 = arith.constant 3221225985 : i64
    llvm.call @ipa_set4(%me, %local0) : (!llvm.ptr, i64) -> ()
    scf.if %none {
      %e = llvm.call @net_addr_add(%me, %c120) : (!llvm.ptr, i64) -> i64
    }
    %arg = llvm.inttoptr %port : i64 to !llvm.ptr
    %task = work.spawn @connector(%arg) io
    %ms = arith.constant 1000 : i64
    %k = func.call @wait_find(%c0, %c63, %c2, %ms) : (i64, i64, i64, i64) -> i64
    %ok = arith.cmpi sge, %k, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %ok) : (i64, i64, i1) -> i64
    %r = scf.if %ok -> (i64) {
      %mss = func.call @opt_at(%k, %c2) : (i64, i64) -> !llvm.ptr
      %ws = func.call @opt_at(%k, %c3) : (i64, i64) -> !llvm.ptr
      %sp = func.call @opt_at(%k, %c4) : (i64, i64) -> !llvm.ptr
      %ts = func.call @opt_at(%k, %c8) : (i64, i64) -> !llvm.ptr
      %h1 = llvm.icmp "ne" %mss, %null : !llvm.ptr
      %h2 = llvm.icmp "ne" %ws, %null : !llvm.ptr
      %h3 = llvm.icmp "ne" %sp, %null : !llvm.ptr
      %h4 = llvm.icmp "ne" %ts, %null : !llvm.ptr
      %h12 = arith.andi %h1, %h2 : i1
      %h34 = arith.andi %h3, %h4 : i1
      %hall = arith.andi %h12, %h34 : i1
      %r2 = func.call @expect_true(%r1, %c2, %hall) : (i64, i64, i1) -> i64
      %iss = func.call @seq_at(%k) : (i64) -> i64
      %h = func.call @hdr(%k) : (i64) -> !llvm.ptr
      %lport = llvm.call @be16_ld(%h) : (!llvm.ptr) -> i64
      %lsg = llvm.mlir.addressof @lastsrc : !llvm.ptr
      %src = llvm.load %lsg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %ob = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
      %tv = func.call @next_ts() : () -> i64
      %ol = func.call @o_syn(%ob, %true, %tv) : (!llvm.ptr, i1, i64) -> i64
      %a0 = arith.addi %iss, %c1 : i64
      %a1 = arith.andi %a0, %mask : i64
      func.call @cap_reset() : () -> ()
      func.call @feed(%src, %lport, %port, %isn, %a1, %synack, %w, %ob, %ol, %null, %c0) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %res = work.join %task
      %conn = arith.cmpi sgt, %res, %c0 : i64
      %r3 = func.call @expect_true(%r2, %c3, %conn) : (i64, i64, i1) -> i64
      %ka = func.call @find(%c0, %c63, %c16) : (i64, i64, i64) -> i64
      %av = func.call @ack_at(%ka) : (i64) -> i64
      %isn1 = arith.constant 778 : i64
      %r4 = func.call @t_expect_eq(%r3, %av, %isn1, %c4) : (i64, i64, i64, i64) -> i64
      %x = scf.if %conn -> (i64) {
        %s = llvm.inttoptr %res : i64 to !llvm.ptr
        %st = func.call @info(%s, %c0) : (!llvm.ptr, i64) -> i64
        %r5 = func.call @t_expect_eq(%r4, %st, %c4, %c5) : (i64, i64, i64, i64) -> i64
        // Our window scale 3 is in effect: the peer's raw window x 128.
        %sw = func.call @info(%s, %c7) : (!llvm.ptr, i64) -> i64
        %r6 = func.call @t_expect_eq(%r5, %sw, %w, %c6) : (i64, i64, i64, i64) -> i64
        %rst = arith.constant 4 : i64
        func.call @feed(%src, %lport, %port, %isn1, %c0, %rst, %c0, %null, %c0, %null, %c0) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
        llvm.call @tcp_close(%s) : (!llvm.ptr) -> ()
        scf.yield %r6 : i64
      } else {
        scf.yield %r4 : i64
      }
      // Refused.
      func.call @cap_reset() : () -> ()
      %arg2 = llvm.inttoptr %port2 : i64 to !llvm.ptr
      %task2 = work.spawn @connector(%arg2) io
      %k2 = func.call @wait_find(%c0, %c63, %c2, %ms) : (i64, i64, i64, i64) -> i64
      %ok2 = arith.cmpi sge, %k2, %c0 : i64
      %r7 = func.call @expect_true(%x, %c7, %ok2) : (i64, i64, i1) -> i64
      %y = scf.if %ok2 -> (i64) {
        %iss2 = func.call @seq_at(%k2) : (i64) -> i64
        %h2b = func.call @hdr(%k2) : (i64) -> !llvm.ptr
        %lport2 = llvm.call @be16_ld(%h2b) : (!llvm.ptr) -> i64
        %b0 = arith.addi %iss2, %c1 : i64
        %b1 = arith.andi %b0, %mask : i64
        func.call @feed(%src, %lport2, %port2, %c0, %b1, %rstack, %c0, %null, %c0, %null, %c0) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
        %res2 = work.join %task2
        %refused = arith.constant -111 : i64
        %r8 = func.call @t_expect_eq(%r7, %res2, %refused, %c8) : (i64, i64, i64, i64) -> i64
        scf.yield %r8 : i64
      } else {
        %res2 = work.join %task2
        scf.yield %r7 : i64
      }
      scf.yield %y : i64
    } else {
      %res = work.join %task
      scf.yield %r1 : i64
    }
    scf.if %none {
      %e = llvm.call @net_addr_del(%me) : (!llvm.ptr) -> i64
    }
    llvm.call @free(%me) : (!llvm.ptr) -> ()
    llvm.call @tcp_set_output_hook(%null) : (!llvm.ptr) -> ()
    func.call @cap_reset() : () -> ()
    return %r : i64
  }
  // Feeds an IPv6 segment 2001:db8::7 port rport -> 2001:db8::1 port lport.
  func.func private @feed6(%lport: i64, %rport: i64, %seq: i64, %ack: i64, %fl: i64, %wnd: i64, %data: !llvm.ptr, %dlen: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c20 = arith.constant 20 : i64
    %c23 = arith.constant 23 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c39 = arith.constant 39 : i64
    %c40 = arith.constant 40 : i64
    %c56 = arith.constant 56 : i64
    %c64 = arith.constant 64 : i64
    %c96 = arith.constant 96 : i64
    %tl = arith.addi %c20, %dlen : i64
    %total = arith.addi %tl, %c40 : i64
    %pkt = llvm.call @pkt_alloc_cap(%total) : (i64) -> !llvm.ptr
    %f = llvm.call @pkt_put(%pkt, %total) : (!llvm.ptr, i64) -> !llvm.ptr
    %z = arith.constant 0 : i8
    %zz = llvm.call @memset(%f, %z, %total) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %v6 = arith.constant 1610612736 : i64
    llvm.call @be32_st(%f, %v6) : (!llvm.ptr, i64) -> ()
    %p4 = llvm.getelementptr %f[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be16_st(%p4, %tl) : (!llvm.ptr, i64) -> ()
    %p6 = llvm.getelementptr %f[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %six = arith.constant 6 : i8
    llvm.store %six, %p6 : i8, !llvm.ptr
    %p7 = llvm.getelementptr %f[%c7] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %hop = arith.constant 64 : i8
    llvm.store %hop, %p7 : i8, !llvm.ptr
    %pfx = arith.constant 536939960 : i64
    %ps = llvm.getelementptr %f[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be32_st(%ps, %pfx) : (!llvm.ptr, i64) -> ()
    %ps15 = llvm.getelementptr %f[%c23] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %seven = arith.constant 7 : i8
    llvm.store %seven, %ps15 : i8, !llvm.ptr
    %pd = llvm.getelementptr %f[%c24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be32_st(%pd, %pfx) : (!llvm.ptr, i64) -> ()
    %pd15 = llvm.getelementptr %f[%c39] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %one = arith.constant 1 : i8
    llvm.store %one, %pd15 : i8, !llvm.ptr
    %h = llvm.getelementptr %f[%c40] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be16_st(%h, %rport) : (!llvm.ptr, i64) -> ()
    %h2 = llvm.getelementptr %h[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be16_st(%h2, %lport) : (!llvm.ptr, i64) -> ()
    %h4 = llvm.getelementptr %h[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be32_st(%h4, %seq) : (!llvm.ptr, i64) -> ()
    %h8 = llvm.getelementptr %h[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be32_st(%h8, %ack) : (!llvm.ptr, i64) -> ()
    %h12 = llvm.getelementptr %h[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %doff = arith.constant 80 : i8
    llvm.store %doff, %h12 : i8, !llvm.ptr
    %fl8 = arith.trunci %fl : i64 to i8
    %h13 = llvm.getelementptr %h[%c13] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %fl8, %h13 : i8, !llvm.ptr
    %h14 = llvm.getelementptr %h[%c14] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be16_st(%h14, %wnd) : (!llvm.ptr, i64) -> ()
    %hasdata = arith.cmpi sgt, %dlen, %c0 : i64
    scf.if %hasdata {
      %dp = llvm.getelementptr %h[%c20] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      "llvm.intr.memcpy"(%dp, %data, %dlen) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    // Parsed view: l3 0, l4 40, proto 6, checksum valid + IPv6.
    %pk32 = llvm.getelementptr %pkt[%c32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %c0, %pk32 : i64, !llvm.ptr
    %pk40 = llvm.getelementptr %pkt[%c40] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %c40, %pk40 : i64, !llvm.ptr
    %pk56 = llvm.getelementptr %pkt[%c56] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %c6, %pk56 : i64, !llvm.ptr
    %fl6 = arith.constant 9 : i64
    %pk64 = llvm.getelementptr %pkt[%c64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %fl6, %pk64 : i64, !llvm.ptr
    %pk96 = llvm.getelementptr %pkt[%c96] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %tl, %pk96 : i64, !llvm.ptr
    llvm.call @tcp_input(%pkt) : (!llvm.ptr) -> ()
    return
  }

  // IPv6 (RFC 8200 §8.1): handshake, the IPv6 minimum MSS, data delivery.
  func.func @test_tcp_ipv6() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c63 = arith.constant 63 : i64
    %lport = arith.constant 7013 : i64
    %rport = arith.constant 41014 : i64
    %isn = arith.constant 3000 : i64
    %isn1 = arith.constant 3001 : i64
    %w = arith.constant 8000 : i64
    %synf = arith.constant 2 : i64
    %ackf = arith.constant 16 : i64
    %pshack = arith.constant 24 : i64
    %rst = arith.constant 4 : i64
    %mask = arith.constant 4294967295 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @hook_on() : () -> ()
    %li = llvm.call @tcp_listen(%null, %lport, %c4) : (!llvm.ptr, i64, i64) -> i64
    func.call @feed6(%lport, %rport, %isn, %c0, %synf, %w, %null, %c0) : (i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
    %k = func.call @find(%c0, %c63, %c18) : (i64, i64, i64) -> i64
    %ok = arith.cmpi sge, %k, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %ok) : (i64, i64, i1) -> i64
    %r = scf.if %ok -> (i64) {
      %a = func.call @ack_at(%k) : (i64) -> i64
      %r2 = func.call @t_expect_eq(%r1, %a, %isn1, %c2) : (i64, i64, i64, i64) -> i64
      %mo = func.call @opt_at(%k, %c2) : (i64, i64) -> !llvm.ptr
      %mp = llvm.getelementptr %mo[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %mss = llvm.call @be16_ld(%mp) : (!llvm.ptr) -> i64
      %lo = arith.constant 1220 : i64
      %hi = arith.constant 1440 : i64
      %m1 = arith.cmpi uge, %mss, %lo : i64
      %m2 = arith.cmpi ule, %mss, %hi : i64
      %mok = arith.andi %m1, %m2 : i1
      %r3 = func.call @expect_true(%r2, %c3, %mok) : (i64, i64, i1) -> i64
      %iss = func.call @seq_at(%k) : (i64) -> i64
      %a10 = arith.addi %iss, %c1 : i64
      %a1 = arith.andi %a10, %mask : i64
      func.call @feed6(%lport, %rport, %isn1, %a1, %ackf, %w, %null, %c0) : (i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      %l = llvm.inttoptr %li : i64 to !llvm.ptr
      %m1acc2 = arith.constant -1 : i64
      %ci = llvm.call @tcp_accept(%l, %m1acc2, %c0) : (!llvm.ptr, i64, i64) -> i64
      %acc = arith.cmpi sgt, %ci, %c0 : i64
      %r4 = func.call @expect_true(%r3, %c4, %acc) : (i64, i64, i1) -> i64
      %x = scf.if %acc -> (i64) {
        %s = llvm.inttoptr %ci : i64 to !llvm.ptr
        %hello = llvm.mlir.addressof @hello : !llvm.ptr
        func.call @feed6(%lport, %rport, %isn1, %a1, %pshack, %w, %hello, %c5) : (i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
        %buf = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
        %n = llvm.call @tcp_recv(%s, %buf, %c16, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %r5 = func.call @t_expect_eq(%r4, %n, %c5, %c5) : (i64, i64, i64, i64) -> i64
        %isn6 = arith.constant 3006 : i64
        func.call @feed6(%lport, %rport, %isn6, %c0, %rst, %c0, %null, %c0) : (i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
        %st = func.call @info(%s, %c0) : (!llvm.ptr, i64) -> i64
        %r6 = func.call @t_expect_eq(%r5, %st, %c0, %c6) : (i64, i64, i64, i64) -> i64
        llvm.call @tcp_close(%s) : (!llvm.ptr) -> ()
        scf.yield %r6 : i64
      } else {
        scf.yield %r4 : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %r1 : i64
    }
    %l2 = llvm.inttoptr %li : i64 to !llvm.ptr
    llvm.call @tcp_close(%l2) : (!llvm.ptr) -> ()
    llvm.call @tcp_set_output_hook(%null) : (!llvm.ptr) -> ()
    func.call @cap_reset() : () -> ()
    return %r : i64
  }

  //===-- D-SACK and urgent data ---------------------------------------===//

  // First captured index >= from carrying TCP option `kind`, or -1.
  func.func private @find_opt(%from: i64, %kind: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = func.call @cap_n() : () -> i64
    %r = scf.for %i = %from to %n step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %none = arith.cmpi slt, %f, %c0 : i64
      %p = func.call @opt_at(%i, %kind) : (i64, i64) -> !llvm.ptr
      %has = llvm.icmp "ne" %p, %null : !llvm.ptr
      %take = arith.andi %none, %has : i1
      %x = arith.select %take, %i, %f : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // SACK block j of captured segment i (which carries the option):
  // (left edge, right edge, number of blocks).
  func.func private @sack_at(%i: i64, %j: i64) -> (i64, i64, i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %p = func.call @opt_at(%i, %c5) : (i64, i64) -> !llvm.ptr
    %lp = llvm.getelementptr %p[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %l8 = llvm.load %lp : !llvm.ptr -> i8
    %l = arith.extui %l8 : i8 to i64
    %b = arith.subi %l, %c2 : i64
    %nb = arith.shrui %b, %c3 : i64
    %o0 = arith.shli %j, %c3 : i64
    %o = arith.addi %o0, %c2 : i64
    %sp = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %s = llvm.call @be32_ld(%sp) : (!llvm.ptr) -> i64
    %ep = llvm.getelementptr %sp[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %e = llvm.call @be32_ld(%ep) : (!llvm.ptr) -> i64
    return %s, %e, %nb : i64, i64, i64
  }

  // Checks captured segment k: ACK number, first SACK block, block count.
  func.func private @expect_sack(%acc: i64, %step: i64, %k: i64, %ack: i64, %s: i64, %e: i64, %nb: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %found = arith.cmpi sge, %k, %c0 : i64
    %r0 = func.call @expect_true(%acc, %step, %found) : (i64, i64, i1) -> i64
    %r = scf.if %found -> (i64) {
      %a = func.call @ack_at(%k) : (i64) -> i64
      %s1 = arith.addi %step, %c1 : i64
      %r1 = func.call @t_expect_eq(%r0, %a, %ack, %s1) : (i64, i64, i64, i64) -> i64
      %b:3 = func.call @sack_at(%k, %c0) : (i64, i64) -> (i64, i64, i64)
      %s2 = arith.addi %step, %c2 : i64
      %r2 = func.call @t_expect_eq(%r1, %b#0, %s, %s2) : (i64, i64, i64, i64) -> i64
      %s3 = arith.addi %step, %c3 : i64
      %r3 = func.call @t_expect_eq(%r2, %b#1, %e, %s3) : (i64, i64, i64, i64) -> i64
      %c4 = arith.constant 4 : i64
      %s4 = arith.addi %step, %c4 : i64
      %r4 = func.call @t_expect_eq(%r3, %b#2, %nb, %s4) : (i64, i64, i64, i64) -> i64
      scf.yield %r4 : i64
    } else {
      scf.yield %r0 : i64
    }
    return %r : i64
  }

  // RFC 2883 §4: duplicate text draws an immediate ACK whose first SACK
  // block reports it: a wholly duplicate segment, the duplicate part of a
  // partly new one (§4.2), and a duplicate of out-of-order data followed
  // by the block holding it (rule 4); each D-SACK is reported once (rule
  // 2), so the next ACK carries plain SACK blocks again.
  func.func @test_tcp_dsack_generate() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c22 = arith.constant 22 : i64
    %lport = arith.constant 7020 : i64
    %rport = arith.constant 41020 : i64
    %w = arith.constant 1000 : i64
    %ackf = arith.constant 16 : i64
    %true = arith.constant true
    func.call @hook_on() : () -> ()
    %ci = func.call @open(%lport, %rport, %true, %w) : (i64, i64, i1, i64) -> i64
    %acc = arith.cmpi sgt, %ci, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %acc) : (i64, i64, i1) -> i64
    %r = scf.if %acc -> (i64) {
      %s = llvm.inttoptr %ci : i64 to !llvm.ptr
      %hello = llvm.mlir.addressof @hello : !llvm.ptr
      %al = llvm.mlir.addressof @alpha : !llvm.ptr
      %a1 = func.call @iss1(%c0) : (i64) -> i64
      %s1001 = arith.constant 1001 : i64
      %s1003 = arith.constant 1003 : i64
      %s1006 = arith.constant 1006 : i64
      %s1011 = arith.constant 1011 : i64
      %s1016 = arith.constant 1016 : i64
      %s1021 = arith.constant 1021 : i64
      %s1026 = arith.constant 1026 : i64
      // A wholly duplicate segment.
      func.call @seg(%lport, %rport, %true, %s1001, %a1, %ackf, %w, %hello, %c5) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      func.call @cap_reset() : () -> ()
      func.call @seg(%lport, %rport, %true, %s1001, %a1, %ackf, %w, %hello, %c5) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      %k1 = func.call @find_opt(%c0, %c5) : (i64, i64) -> i64
      %st2 = arith.constant 2 : i64
      %x = func.call @expect_sack(%r1, %st2, %k1, %s1006, %s1001, %s1006, %c1) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      // 1003-1011: 1003-1006 duplicate, the rest new.
      func.call @cap_reset() : () -> ()
      func.call @seg(%lport, %rport, %true, %s1003, %a1, %ackf, %w, %al, %c8) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      %k2 = func.call @find_opt(%c0, %c5) : (i64, i64) -> i64
      %st7 = arith.constant 7 : i64
      %y = func.call @expect_sack(%x, %st7, %k2, %s1011, %s1003, %s1006, %c1) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      // 1021-1026 out of order, then again: D-SACK, then its block.
      func.call @cap_reset() : () -> ()
      func.call @seg(%lport, %rport, %true, %s1021, %a1, %ackf, %w, %hello, %c5) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      func.call @cap_reset() : () -> ()
      func.call @seg(%lport, %rport, %true, %s1021, %a1, %ackf, %w, %hello, %c5) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      %k3 = func.call @find_opt(%c0, %c5) : (i64, i64) -> i64
      %st12 = arith.constant 12 : i64
      %z0 = func.call @expect_sack(%y, %st12, %k3, %s1011, %s1021, %s1026, %c2) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %ok3 = arith.cmpi sge, %k3, %c0 : i64
      %z = scf.if %ok3 -> (i64) {
        %b:3 = func.call @sack_at(%k3, %c1) : (i64, i64) -> (i64, i64, i64)
        %st17 = arith.constant 17 : i64
        %q1 = func.call @t_expect_eq(%z0, %b#0, %s1021, %st17) : (i64, i64, i64, i64) -> i64
        %st18 = arith.constant 18 : i64
        %q2 = func.call @t_expect_eq(%q1, %b#1, %s1026, %st18) : (i64, i64, i64, i64) -> i64
        scf.yield %q2 : i64
      } else {
        scf.yield %z0 : i64
      }
      // 1011-1016 fills part of the hole: plain SACK, no D-SACK repeated.
      func.call @cap_reset() : () -> ()
      func.call @seg(%lport, %rport, %true, %s1011, %a1, %ackf, %w, %hello, %c5) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      %k4 = func.call @find_opt(%c0, %c5) : (i64, i64) -> i64
      %st19 = arith.constant 19 : i64
      %v = func.call @expect_sack(%z, %st19, %k4, %s1016, %s1021, %s1026, %c1) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %sent = func.call @info(%s, %c22) : (!llvm.ptr, i64) -> i64
      %st24 = arith.constant 24 : i64
      %r24 = func.call @t_expect_eq(%v, %sent, %c3, %st24) : (i64, i64, i64, i64) -> i64
      func.call @teardown(%s, %lport, %rport, %s1016) : (!llvm.ptr, i64, i64, i64) -> ()
      scf.yield %r24 : i64
    } else {
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // RFC 3708 §3, RFC 4015 §3.1, RFC 8985 §6.2 step 4: segments 2-4 are
  // SACKed, RACK retransmits segment 1 and recovery reduces cwnd; the
  // peer's D-SACK for segment 1 proves the retransmission spurious: the
  // reduction is undone (ssthresh back to its value before, no threshold
  // yet; cwnd = FlightSize + min(bytes_acked, IW)), recovery ends and
  // RACK's reordering window multiplier grows to 2.
  func.func @test_tcp_dsack_undo() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c18 = arith.constant 18 : i64
    %c20 = arith.constant 20 : i64
    %c21 = arith.constant 21 : i64
    %c23 = arith.constant 23 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %lport = arith.constant 7022 : i64
    %rport = arith.constant 41022 : i64
    %w = arith.constant 1000 : i64
    %len = arith.constant 2096 : i64
    %seglen = arith.constant 524 : i64
    %inf = arith.constant 4611686018427387904 : i64
    %true = arith.constant true
    %ackf = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %local = arith.constant 3221225985 : i64
    func.call @hook_on() : () -> ()
    %ci = func.call @open(%lport, %rport, %true, %w) : (i64, i64, i1, i64) -> i64
    %acc = arith.cmpi sgt, %ci, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %acc) : (i64, i64, i1) -> i64
    %r = scf.if %acc -> (i64) {
      %s = llvm.inttoptr %ci : i64 to !llvm.ptr
      %nd = llvm.call @tcp_setopt(%s, %c1, %c1) : (!llvm.ptr, i64, i64) -> i64
      %cw0 = func.call @info(%s, %c2) : (!llvm.ptr, i64) -> i64
      %buf = llvm.call @alloc_zeroed(%len) : (i64) -> !llvm.ptr
      %n = llvm.call @tcp_send(%s, %buf, %len, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %r2 = func.call @t_expect_eq(%r1, %n, %len, %c2) : (i64, i64, i64, i64) -> i64
      %b0 = func.call @iss1(%seglen) : (i64) -> i64
      %b1 = func.call @iss1(%len) : (i64) -> i64
      %a1 = func.call @iss1(%c0) : (i64) -> i64
      %ob = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
      %ol = func.call @o_ts(%ob, %true, %b0, %b1) : (!llvm.ptr, i1, i64, i64) -> i64
      %isn1 = arith.constant 1001 : i64
      func.call @feed(%local, %lport, %rport, %isn1, %a1, %ackf, %w, %ob, %ol, %null, %c0) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %ms = arith.constant 100 : i64
      %k = func.call @wait_seq(%c4, %a1, %ms) : (i64, i64, i64) -> i64
      %ok = arith.cmpi sge, %k, %c0 : i64
      %r3 = func.call @expect_true(%r2, %c3, %ok) : (i64, i64, i1) -> i64
      %x = scf.if %ok -> (i64) {
        %rec = func.call @info(%s, %c18) : (!llvm.ptr, i64) -> i64
        %r4 = func.call @t_expect_eq(%r3, %rec, %c1, %c4) : (i64, i64, i64, i64) -> i64
        %cw1 = func.call @info(%s, %c2) : (!llvm.ptr, i64) -> i64
        %red = arith.cmpi slt, %cw1, %cw0 : i64
        %c5 = arith.constant 5 : i64
        %r5 = func.call @expect_true(%r4, %c5, %red) : (i64, i64, i1) -> i64
        %ss1 = func.call @info(%s, %c3) : (!llvm.ptr, i64) -> i64
        %set = arith.cmpi slt, %ss1, %inf : i64
        %c6 = arith.constant 6 : i64
        %r6 = func.call @expect_true(%r5, %c6, %set) : (i64, i64, i1) -> i64
        // Everything acknowledged, with a D-SACK for segment 1.
        %ob2 = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
        %ol2 = func.call @o_ts(%ob2, %true, %a1, %b0) : (!llvm.ptr, i1, i64, i64) -> i64
        func.call @feed(%local, %lport, %rport, %isn1, %b1, %ackf, %w, %ob2, %ol2, %null, %c0) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
        %ds = func.call @info(%s, %c21) : (!llvm.ptr, i64) -> i64
        %c7 = arith.constant 7 : i64
        %r7 = func.call @t_expect_eq(%r6, %ds, %c1, %c7) : (i64, i64, i64, i64) -> i64
        %un = func.call @info(%s, %c23) : (!llvm.ptr, i64) -> i64
        %c8 = arith.constant 8 : i64
        %r8 = func.call @t_expect_eq(%r7, %un, %c1, %c8) : (i64, i64, i64, i64) -> i64
        %ss2 = func.call @info(%s, %c3) : (!llvm.ptr, i64) -> i64
        %c9 = arith.constant 9 : i64
        %r9 = func.call @t_expect_eq(%r8, %ss2, %inf, %c9) : (i64, i64, i64, i64) -> i64
        %cw2 = func.call @info(%s, %c2) : (!llvm.ptr, i64) -> i64
        %c10 = arith.constant 10 : i64
        %r10 = func.call @t_expect_eq(%r9, %cw2, %len, %c10) : (i64, i64, i64, i64) -> i64
        %mult = func.call @info(%s, %c20) : (!llvm.ptr, i64) -> i64
        %c11 = arith.constant 11 : i64
        %r11 = func.call @t_expect_eq(%r10, %mult, %c2, %c11) : (i64, i64, i64, i64) -> i64
        %rounds = func.call @info(%s, %c24) : (!llvm.ptr, i64) -> i64
        %c12 = arith.constant 12 : i64
        %r12 = func.call @t_expect_eq(%r11, %rounds, %c1, %c12) : (i64, i64, i64, i64) -> i64
        scf.yield %r12 : i64
      } else {
        scf.yield %r3 : i64
      }
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      func.call @teardown(%s, %lport, %rport, %isn1) : (!llvm.ptr, i64, i64, i64) -> ()
      scf.yield %x : i64
    } else {
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // Sets the urgent pointer field of the next fed segments.
  func.func private @set_urp(%v: i64) {
    %g = llvm.mlir.addressof @urp : !llvm.ptr
    llvm.store %v, %g : i64, !llvm.ptr
    return
  }

  // Receives what is readable now (poll) into buf and compares it with the
  // n bytes at want; returns the accumulated failure.
  func.func private @recv_is(%acc: i64, %step: i64, %s: !llvm.ptr, %want: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %buf = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %got = llvm.call @tcp_recv(%s, %buf, %c32, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %r1 = func.call @t_expect_eq(%acc, %got, %n, %step) : (i64, i64, i64, i64) -> i64
    %same = arith.cmpi eq, %got, %n : i64
    %r = scf.if %same -> (i64) {
      %cmp = llvm.call @memcmp(%buf, %want, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %cmp64 = arith.extsi %cmp : i32 to i64
      %s1 = arith.addi %step, %c1 : i64
      %x = func.call @t_expect_eq(%r1, %cmp64, %c0, %s1) : (i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // The out-of-band byte: tcp_recv_oob's result and, for 1, the byte.
  func.func private @oob_is(%acc: i64, %step: i64, %s: !llvm.ptr, %want: i64, %byte: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %b = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %got = llvm.call @tcp_recv_oob(%s, %b) : (!llvm.ptr, !llvm.ptr) -> i64
    %r1 = func.call @t_expect_eq(%acc, %got, %want, %step) : (i64, i64, i64, i64) -> i64
    %one = arith.cmpi eq, %got, %c1 : i64
    %r = scf.if %one -> (i64) {
      %v8 = llvm.load %b : !llvm.ptr -> i8
      %v = arith.extui %v8 : i8 to i64
      %s1 = arith.addi %step, %c1 : i64
      %x = func.call @t_expect_eq(%r1, %v, %byte, %s1) : (i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  func.func private @mark_is(%acc: i64, %step: i64, %s: !llvm.ptr, %want: i64) -> i64 {
    %m = llvm.call @tcp_urgent_mark(%s) : (!llvm.ptr) -> i64
    %r = func.call @t_expect_eq(%acc, %m, %want, %step) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // Urgent data received (RFC 9293 §3.8.5 / §3.10.7.4 sixth check, RFC
  // 6093, BSD semantics): the mark is the byte before SEG.SEQ + urgent
  // pointer; reads stop at it; out of band the byte comes from
  // tcp_recv_oob once and is skipped in the stream; with OOBINLINE it is
  // read in line; a pointer ahead of the data is known before its byte
  // arrives (-EAGAIN until then).
  func.func @test_tcp_urgent_recv() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c25 = arith.constant 25 : i64
    %enodata = arith.constant -61 : i64
    %einval = arith.constant -22 : i64
    %eagain = arith.constant -11 : i64
    %lport = arith.constant 7023 : i64
    %rport = arith.constant 41023 : i64
    %w = arith.constant 1000 : i64
    %ackf = arith.constant 16 : i64
    %urgf = arith.constant 48 : i64
    %false = arith.constant false
    func.call @hook_on() : () -> ()
    %ci = func.call @open(%lport, %rport, %false, %w) : (i64, i64, i1, i64) -> i64
    %acc = arith.cmpi sgt, %ci, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %acc) : (i64, i64, i1) -> i64
    %r = scf.if %acc -> (i64) {
      %s = llvm.inttoptr %ci : i64 to !llvm.ptr
      %a1 = func.call @iss1(%c0) : (i64) -> i64
      %al = llvm.mlir.addressof @alpha : !llvm.ptr
      %al2 = llvm.getelementptr %al[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %al3 = llvm.getelementptr %al[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %al6 = llvm.getelementptr %al[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %s1001 = arith.constant 1001 : i64
      %s1004 = arith.constant 1004 : i64
      %s1007 = arith.constant 1007 : i64
      %s1010 = arith.constant 1010 : i64
      %s1014 = arith.constant 1014 : i64
      %s1016 = arith.constant 1016 : i64
      %s1019 = arith.constant 1019 : i64
      %chE = arith.constant 69 : i64
      %chF = arith.constant 70 : i64
      // "ABC", no mark.
      func.call @seg(%lport, %rport, %false, %s1001, %a1, %ackf, %w, %al, %c3) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      %q2 = func.call @mark_is(%r1, %c2, %s, %enodata) : (i64, i64, !llvm.ptr, i64) -> i64
      // "DEF" with URG, pointer 3: the mark is 'F' (stream offset 5).
      func.call @set_urp(%c3) : (i64) -> ()
      func.call @seg(%lport, %rport, %false, %s1004, %a1, %urgf, %w, %al3, %c3) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      func.call @set_urp(%c0) : (i64) -> ()
      %q3 = func.call @mark_is(%q2, %c3, %s, %c5) : (i64, i64, !llvm.ptr, i64) -> i64
      %st4 = arith.constant 4 : i64
      %q4 = func.call @recv_is(%q3, %st4, %s, %al, %c5) : (i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %st6 = arith.constant 6 : i64
      %q6 = func.call @mark_is(%q4, %st6, %s, %c0) : (i64, i64, !llvm.ptr, i64) -> i64
      %st7 = arith.constant 7 : i64
      %q7 = func.call @oob_is(%q6, %st7, %s, %c1, %chF) : (i64, i64, !llvm.ptr, i64, i64) -> i64
      %st9 = arith.constant 9 : i64
      %q9 = func.call @oob_is(%q7, %st9, %s, %einval, %c0) : (i64, i64, !llvm.ptr, i64, i64) -> i64
      %st10 = arith.constant 10 : i64
      %q10 = func.call @mark_is(%q9, %st10, %s, %c0) : (i64, i64, !llvm.ptr, i64) -> i64
      // "GHI": the out-of-band 'F' is skipped.
      func.call @seg(%lport, %rport, %false, %s1007, %a1, %ackf, %w, %al6, %c3) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      %st11 = arith.constant 11 : i64
      %q11 = func.call @recv_is(%q10, %st11, %s, %al6, %c3) : (i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %st13 = arith.constant 13 : i64
      %q13 = func.call @mark_is(%q11, %st13, %s, %enodata) : (i64, i64, !llvm.ptr, i64) -> i64
      // OOBINLINE: "ABCD" with pointer 3, the mark 'C' is read in line.
      %o1 = llvm.call @tcp_setopt(%s, %c4, %c1) : (!llvm.ptr, i64, i64) -> i64
      %st14 = arith.constant 14 : i64
      %q14 = func.call @t_expect_eq(%q13, %o1, %c0, %st14) : (i64, i64, i64, i64) -> i64
      func.call @set_urp(%c3) : (i64) -> ()
      func.call @seg(%lport, %rport, %false, %s1010, %a1, %urgf, %w, %al, %c4) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      func.call @set_urp(%c0) : (i64) -> ()
      %st15 = arith.constant 15 : i64
      %q15 = func.call @recv_is(%q14, %st15, %s, %al, %c2) : (i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %st17 = arith.constant 17 : i64
      %q17 = func.call @mark_is(%q15, %st17, %s, %c0) : (i64, i64, !llvm.ptr, i64) -> i64
      %st18 = arith.constant 18 : i64
      %q18 = func.call @oob_is(%q17, %st18, %s, %einval, %c0) : (i64, i64, !llvm.ptr, i64, i64) -> i64
      %st20 = arith.constant 20 : i64
      %q20 = func.call @recv_is(%q18, %st20, %s, %al2, %c2) : (i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %st22 = arith.constant 22 : i64
      %q22 = func.call @mark_is(%q20, %st22, %s, %enodata) : (i64, i64, !llvm.ptr, i64) -> i64
      // Out of band again: "AB" with pointer 5 marks stream offset 17,
      // two bytes beyond this segment.
      %o2 = llvm.call @tcp_setopt(%s, %c4, %c0) : (!llvm.ptr, i64, i64) -> i64
      func.call @set_urp(%c5) : (i64) -> ()
      func.call @seg(%lport, %rport, %false, %s1014, %a1, %urgf, %w, %al, %c2) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      func.call @set_urp(%c0) : (i64) -> ()
      %st23 = arith.constant 23 : i64
      %q23 = func.call @mark_is(%q22, %st23, %s, %c4) : (i64, i64, !llvm.ptr, i64) -> i64
      %st24 = arith.constant 24 : i64
      %q24 = func.call @oob_is(%q23, %st24, %s, %eagain, %c0) : (i64, i64, !llvm.ptr, i64, i64) -> i64
      %st25 = arith.constant 25 : i64
      %q25 = func.call @recv_is(%q24, %st25, %s, %al, %c2) : (i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %st27 = arith.constant 27 : i64
      %q27 = func.call @mark_is(%q25, %st27, %s, %c2) : (i64, i64, !llvm.ptr, i64) -> i64
      // "CDE" brings the urgent byte 'E'.
      func.call @seg(%lport, %rport, %false, %s1016, %a1, %ackf, %w, %al2, %c3) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      %st28 = arith.constant 28 : i64
      %q28 = func.call @recv_is(%q27, %st28, %s, %al2, %c2) : (i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %st30 = arith.constant 30 : i64
      %q30 = func.call @oob_is(%q28, %st30, %s, %c1, %chE) : (i64, i64, !llvm.ptr, i64, i64) -> i64
      %st32 = arith.constant 32 : i64
      %q32 = func.call @mark_is(%q30, %st32, %s, %c0) : (i64, i64, !llvm.ptr, i64) -> i64
      %nu = func.call @info(%s, %c25) : (!llvm.ptr, i64) -> i64
      %st33 = arith.constant 33 : i64
      %q33 = func.call @t_expect_eq(%q32, %nu, %c3, %st33) : (i64, i64, i64, i64) -> i64
      func.call @teardown(%s, %lport, %rport, %s1019) : (!llvm.ptr, i64, i64, i64) -> ()
      scf.yield %q33 : i64
    } else {
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // Urgent data sent: tcp_send_urgent marks the end of its data, so the
  // segment carries URG with the pointer to the octet after it (RFC 9293
  // §3.8.5 MUST-62); once acknowledged, later data carries no URG.  An
  // urgent send needs at least one byte.
  func.func @test_tcp_urgent_send() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c18 = arith.constant 18 : i64
    %c24 = arith.constant 24 : i64
    %c56 = arith.constant 56 : i64
    %c63 = arith.constant 63 : i64
    %lport = arith.constant 7024 : i64
    %rport = arith.constant 41024 : i64
    %w = arith.constant 1000 : i64
    %ackf = arith.constant 16 : i64
    %einval = arith.constant -22 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @hook_on() : () -> ()
    %ci = func.call @open(%lport, %rport, %true, %w) : (i64, i64, i1, i64) -> i64
    %acc = arith.cmpi sgt, %ci, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %acc) : (i64, i64, i1) -> i64
    %r = scf.if %acc -> (i64) {
      %s = llvm.inttoptr %ci : i64 to !llvm.ptr
      %nd = llvm.call @tcp_setopt(%s, %c1, %c1) : (!llvm.ptr, i64, i64) -> i64
      %hello = llvm.mlir.addressof @hello : !llvm.ptr
      %world = llvm.mlir.addressof @world : !llvm.ptr
      %n = llvm.call @tcp_send_urgent(%s, %hello, %c5, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %r2 = func.call @t_expect_eq(%r1, %n, %c5, %c2) : (i64, i64, i64, i64) -> i64
      %k = func.call @find(%c0, %c63, %c56) : (i64, i64, i64) -> i64
      %ok = arith.cmpi sge, %k, %c0 : i64
      %r3 = func.call @expect_true(%r2, %c3, %ok) : (i64, i64, i1) -> i64
      %x = scf.if %ok -> (i64) {
        %h = func.call @hdr(%k) : (i64) -> !llvm.ptr
        %p = llvm.getelementptr %h[%c18] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %up = llvm.call @be16_ld(%p) : (!llvm.ptr) -> i64
        %r4 = func.call @t_expect_eq(%r3, %up, %c5, %c4) : (i64, i64, i64, i64) -> i64
        %sq = func.call @seq_at(%k) : (i64) -> i64
        %a1 = func.call @iss1(%c0) : (i64) -> i64
        %r5 = func.call @t_expect_eq(%r4, %sq, %a1, %c5) : (i64, i64, i64, i64) -> i64
        scf.yield %r5 : i64
      } else {
        scf.yield %r3 : i64
      }
      %e = llvm.call @tcp_send_urgent(%s, %hello, %c0, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %r6 = func.call @t_expect_eq(%x, %e, %einval, %c6) : (i64, i64, i64, i64) -> i64
      // Acknowledged: urgent mode ends.
      %a6 = func.call @iss1(%c5) : (i64) -> i64
      %isn1 = arith.constant 1001 : i64
      func.call @seg(%lport, %rport, %true, %isn1, %a6, %ackf, %w, %null, %c0) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      func.call @cap_reset() : () -> ()
      %n2 = llvm.call @tcp_send(%s, %world, %c5, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %k2 = func.call @find(%c0, %c63, %c24) : (i64, i64, i64) -> i64
      %ok2 = arith.cmpi sge, %k2, %c0 : i64
      %r7 = func.call @expect_true(%r6, %c7, %ok2) : (i64, i64, i1) -> i64
      %y = scf.if %ok2 -> (i64) {
        %h = func.call @hdr(%k2) : (i64) -> !llvm.ptr
        %p = llvm.getelementptr %h[%c18] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %up = llvm.call @be16_ld(%p) : (!llvm.ptr) -> i64
        %r8 = func.call @t_expect_eq(%r7, %up, %c0, %c8) : (i64, i64, i64, i64) -> i64
        scf.yield %r8 : i64
      } else {
        scf.yield %r7 : i64
      }
      func.call @teardown(%s, %lport, %rport, %isn1) : (!llvm.ptr, i64, i64, i64) -> ()
      scf.yield %y : i64
    } else {
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  //===-- SYN cookies, ECN, challenge-ACK limit, receive-buffer sizing ---===//

  // NOP NOP TS (tsval, tsecr) into b: 12 bytes.
  func.func private @o_ts2(%b: !llvm.ptr, %tsval: i64, %tsecr: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %w = arith.constant 16844810 : i64
    llvm.call @be32_st(%b, %w) : (!llvm.ptr, i64) -> ()
    %b4 = llvm.getelementptr %b[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be32_st(%b4, %tsval) : (!llvm.ptr, i64) -> ()
    %b8 = llvm.getelementptr %b[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be32_st(%b8, %tsecr) : (!llvm.ptr, i64) -> ()
    return %c12 : i64
  }

  // RFC 4987: a backlog-1 listener whose SYN queue holds a half-open
  // child answers a SYN offering SACK, timestamps, window scale 7 and ECN
  // with a cookie SYN-ACK (ECE, timestamps, window scale 7) and no TCB.
  // An ACK from another port with that cookie draws a RST; the ACK that
  // echoes the cookie and our TSval opens the connection with every
  // option recovered (shifts 7 both ways, SACK, timestamps, ECN, MSS 536)
  // and data flows both ways.
  func.func @test_tcp_syncookie() -> i64 {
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
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %c192 = arith.constant 192 : i64
    %c536 = arith.constant 536 : i64
    %lport = arith.constant 7020 : i64
    %ra = arith.constant 41020 : i64
    %rb = arith.constant 41021 : i64
    %rc = arith.constant 41022 : i64
    %isna = arith.constant 9000 : i64
    %isnb = arith.constant 5000 : i64
    %isnb1 = arith.constant 5001 : i64
    %isnb6 = arith.constant 5006 : i64
    %w = arith.constant 65535 : i64
    %w1000 = arith.constant 1000 : i64
    %synf = arith.constant 2 : i64
    %synecn = arith.constant 194 : i64
    %ackf = arith.constant 16 : i64
    %pshack = arith.constant 24 : i64
    %rstf = arith.constant 4 : i64
    %local = arith.constant 3221225985 : i64
    %mask = arith.constant 4294967295 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @hook_on() : () -> ()
    %li = llvm.call @tcp_listen(%null, %lport, %c1) : (!llvm.ptr, i64, i64) -> i64
    %g = llvm.mlir.addressof @lst : !llvm.ptr
    llvm.store %li, %g : i64, !llvm.ptr
    %l = llvm.inttoptr %li : i64 to !llvm.ptr
    func.call @feed(%local, %lport, %ra, %isna, %c0, %synf, %w, %null, %c0, %null, %c0) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @cap_reset() : () -> ()
    %k15a = llvm.call @tcp_stat(%c15) : (i64) -> i64
    %k16a = llvm.call @tcp_stat(%c16) : (i64) -> i64
    %ob = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %tv = func.call @next_ts() : () -> i64
    %ol = func.call @o_syn(%ob, %true, %tv) : (!llvm.ptr, i1, i64) -> i64
    func.call @feed(%local, %lport, %rb, %isnb, %c0, %synecn, %w, %ob, %ol, %null, %c0) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %k = func.call @find(%c0, %c63, %c18) : (i64, i64, i64) -> i64
    %ok = arith.cmpi sge, %k, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %ok) : (i64, i64, i1) -> i64
    %k15b = llvm.call @tcp_stat(%c15) : (i64) -> i64
    %kd15 = arith.subi %k15b, %k15a : i64
    %r2 = func.call @t_expect_eq(%r1, %kd15, %c1, %c2) : (i64, i64, i64, i64) -> i64
    %r = scf.if %ok -> (i64) {
      %ck = func.call @seq_at(%k) : (i64) -> i64
      %av = func.call @ack_at(%k) : (i64) -> i64
      %r3 = func.call @t_expect_eq(%r2, %av, %isnb1, %c3) : (i64, i64, i64, i64) -> i64
      %fl = func.call @flags_at(%k) : (i64) -> i64
      %eb = arith.andi %fl, %c192 : i64
      %r4 = func.call @t_expect_eq(%r3, %eb, %c64, %c4) : (i64, i64, i64, i64) -> i64
      %tso = func.call @opt_at(%k, %c8) : (i64, i64) -> !llvm.ptr
      %wso = func.call @opt_at(%k, %c3) : (i64, i64) -> !llvm.ptr
      %h1 = llvm.icmp "ne" %tso, %null : !llvm.ptr
      %h2 = llvm.icmp "ne" %wso, %null : !llvm.ptr
      %hall = arith.andi %h1, %h2 : i1
      %r5 = func.call @expect_true(%r4, %c5, %hall) : (i64, i64, i1) -> i64
      %x = scf.if %hall -> (i64) {
        %wsp = llvm.getelementptr %wso[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %wsv8 = llvm.load %wsp : !llvm.ptr -> i8
        %wsv = arith.extui %wsv8 : i8 to i64
        %r6 = func.call @t_expect_eq(%r5, %wsv, %c7, %c6) : (i64, i64, i64, i64) -> i64
        %tvp = llvm.getelementptr %tso[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ourts = llvm.call @be32_ld(%tvp) : (!llvm.ptr) -> i64
        %a0 = arith.addi %ck, %c1 : i64
        %a1 = arith.andi %a0, %mask : i64
        // The cookie is bound to the 4-tuple: from another port it fails.
        func.call @cap_reset() : () -> ()
        %ob2 = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
        %tv2 = func.call @next_ts() : () -> i64
        %ol2 = func.call @o_ts2(%ob2, %tv2, %ourts) : (!llvm.ptr, i64, i64) -> i64
        func.call @feed(%local, %lport, %rc, %isnb1, %a1, %ackf, %w1000, %ob2, %ol2, %null, %c0) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
        %kr = func.call @find(%c0, %rstf, %rstf) : (i64, i64, i64) -> i64
        %rsent = arith.cmpi sge, %kr, %c0 : i64
        %r7 = func.call @expect_true(%r6, %c7, %rsent) : (i64, i64, i1) -> i64
        func.call @cap_reset() : () -> ()
        %tv3 = func.call @next_ts() : () -> i64
        %ol3 = func.call @o_ts2(%ob2, %tv3, %ourts) : (!llvm.ptr, i64, i64) -> i64
        func.call @feed(%local, %lport, %rb, %isnb1, %a1, %ackf, %w1000, %ob2, %ol3, %null, %c0) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
        %k16b = llvm.call @tcp_stat(%c16) : (i64) -> i64
        %kd16 = arith.subi %k16b, %k16a : i64
        %r8 = func.call @t_expect_eq(%r7, %kd16, %c1, %c8) : (i64, i64, i64, i64) -> i64
        %m1acc3 = arith.constant -1 : i64
        %ci = llvm.call @tcp_accept(%l, %m1acc3, %c0) : (!llvm.ptr, i64, i64) -> i64
        %acc = arith.cmpi sgt, %ci, %c0 : i64
        %r9 = func.call @expect_true(%r8, %c9, %acc) : (i64, i64, i1) -> i64
        %y = scf.if %acc -> (i64) {
          %s = llvm.inttoptr %ci : i64 to !llvm.ptr
          %opts = func.call @info(%s, %c14) : (!llvm.ptr, i64) -> i64
          %r10 = func.call @t_expect_eq(%r9, %opts, %c15, %c10) : (i64, i64, i64, i64) -> i64
          %rsh = func.call @info(%s, %c16) : (!llvm.ptr, i64) -> i64
          %r11 = func.call @t_expect_eq(%r10, %rsh, %c7, %c11) : (i64, i64, i64, i64) -> i64
          %ssh = func.call @info(%s, %c15) : (!llvm.ptr, i64) -> i64
          %r12 = func.call @t_expect_eq(%r11, %ssh, %c7, %c12) : (i64, i64, i64, i64) -> i64
          %smss = func.call @info(%s, %c1) : (!llvm.ptr, i64) -> i64
          %r13 = func.call @t_expect_eq(%r12, %smss, %c536, %c13) : (i64, i64, i64, i64) -> i64
          %hello = llvm.mlir.addressof @hello : !llvm.ptr
          %tv4 = func.call @next_ts() : () -> i64
          %ol4 = func.call @o_ts2(%ob2, %tv4, %ourts) : (!llvm.ptr, i64, i64) -> i64
          func.call @feed(%local, %lport, %rb, %isnb1, %a1, %pshack, %w1000, %ob2, %ol4, %hello, %c5) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
          %buf = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
          %n = llvm.call @tcp_recv(%s, %buf, %c16, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
          %r14 = func.call @t_expect_eq(%r13, %n, %c5, %c14) : (i64, i64, i64, i64) -> i64
          func.call @cap_reset() : () -> ()
          %world = llvm.mlir.addressof @world : !llvm.ptr
          %sent = llvm.call @tcp_send(%s, %world, %c5, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
          %kd = func.call @find(%c0, %c63, %pshack) : (i64, i64, i64) -> i64
          %kdok = arith.cmpi sge, %kd, %c0 : i64
          %r15 = func.call @expect_true(%r14, %c15, %kdok) : (i64, i64, i1) -> i64
          %z = scf.if %kdok -> (i64) {
            %sq = func.call @seq_at(%kd) : (i64) -> i64
            %r16 = func.call @t_expect_eq(%r15, %sq, %a1, %c16) : (i64, i64, i64, i64) -> i64
            scf.yield %r16 : i64
          } else {
            scf.yield %r15 : i64
          }
          // The half-open child's RST, then the connection's.
          %isna1 = arith.constant 9001 : i64
          func.call @feed(%local, %lport, %ra, %isna1, %c0, %rstf, %c0, %null, %c0, %null, %c0) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
          func.call @teardown(%s, %lport, %rb, %isnb6) : (!llvm.ptr, i64, i64, i64) -> ()
          scf.yield %z : i64
        } else {
          scf.yield %r9 : i64
        }
        scf.yield %y : i64
      } else {
        scf.yield %r5 : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %r2 : i64
    }
    llvm.call @tcp_close(%l) : (!llvm.ptr) -> ()
    llvm.call @tcp_set_output_hook(%null) : (!llvm.ptr) -> ()
    func.call @cap_reset() : () -> ()
    return %r : i64
  }

  func.func private @set_tos(%v: i64) {
    %g = llvm.mlir.addressof @tos : !llvm.ptr
    llvm.store %v, %g : i64, !llvm.ptr
    return
  }

  // RFC 3168 on a passive connection: an ECN-setup SYN (ECE|CWR) draws an
  // ECN-setup SYN-ACK (ECE); a CE-marked data segment is acknowledged at
  // once with ECE, and ECE stays on the ACKs until a segment with CWR;
  // our new data leaves as ECT(0); the peer's ECE cuts cwnd once per
  // window (a duplicate ECE for the same window does not) and the next
  // new data segment carries CWR.
  func.func @test_tcp_ecn() -> i64 {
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
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c26 = arith.constant 26 : i64
    %c27 = arith.constant 27 : i64
    %c32 = arith.constant 32 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %c80 = arith.constant 80 : i64
    %c128 = arith.constant 128 : i64
    %c192 = arith.constant 192 : i64
    %ms100 = arith.constant 100 : i64
    %lport = arith.constant 7021 : i64
    %rport = arith.constant 41030 : i64
    %isn = arith.constant 1000 : i64
    %isn1 = arith.constant 1001 : i64
    %isn6 = arith.constant 1006 : i64
    %isn11 = arith.constant 1011 : i64
    %isn16 = arith.constant 1016 : i64
    %w = arith.constant 65535 : i64
    %w1000 = arith.constant 1000 : i64
    %synecn = arith.constant 194 : i64
    %ackf = arith.constant 16 : i64
    %pshack = arith.constant 24 : i64
    %pshackcwr = arith.constant 152 : i64
    %local = arith.constant 3221225985 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @hook_on() : () -> ()
    %li = llvm.call @tcp_listen(%null, %lport, %c4) : (!llvm.ptr, i64, i64) -> i64
    %g = llvm.mlir.addressof @lst : !llvm.ptr
    llvm.store %li, %g : i64, !llvm.ptr
    %l = llvm.inttoptr %li : i64 to !llvm.ptr
    %ob = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %tv = func.call @next_ts() : () -> i64
    %ol = func.call @o_syn(%ob, %true, %tv) : (!llvm.ptr, i1, i64) -> i64
    func.call @feed(%local, %lport, %rport, %isn, %c0, %synecn, %w, %ob, %ol, %null, %c0) : (i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %k = func.call @find(%c0, %c63, %c18) : (i64, i64, i64) -> i64
    %ok = arith.cmpi sge, %k, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %ok) : (i64, i64, i1) -> i64
    %r = scf.if %ok -> (i64) {
      %fl = func.call @flags_at(%k) : (i64) -> i64
      %eb = arith.andi %fl, %c192 : i64
      %r2 = func.call @t_expect_eq(%r1, %eb, %c64, %c2) : (i64, i64, i64, i64) -> i64
      %iss = func.call @seq_at(%k) : (i64) -> i64
      %gi = llvm.mlir.addressof @iss : !llvm.ptr
      llvm.store %iss, %gi : i64, !llvm.ptr
      %a1 = func.call @iss1(%c0) : (i64) -> i64
      func.call @cap_reset() : () -> ()
      func.call @seg(%lport, %rport, %true, %isn1, %a1, %ackf, %w1000, %null, %c0) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      %m1acc4 = arith.constant -1 : i64
      %ci = llvm.call @tcp_accept(%l, %m1acc4, %c0) : (!llvm.ptr, i64, i64) -> i64
      // The asserted reductions are CUBIC's: pin it whatever the boot
      // default (net.cc=) is.
      %cpos = arith.cmpi sgt, %ci, %c0 : i64
      scf.if %cpos {
        %cs = llvm.inttoptr %ci : i64 to !llvm.ptr
        %c5o = arith.constant 5 : i64
        %cub = layout.constant @CC_CUBIC
        %so = llvm.call @tcp_setopt(%cs, %c5o, %cub) : (!llvm.ptr, i64, i64) -> i64
      }
      %acc = arith.cmpi sgt, %ci, %c0 : i64
      %r3 = func.call @expect_true(%r2, %c3, %acc) : (i64, i64, i1) -> i64
      %x = scf.if %acc -> (i64) {
        %s = llvm.inttoptr %ci : i64 to !llvm.ptr
        %opts = func.call @info(%s, %c14) : (!llvm.ptr, i64) -> i64
        %o8 = arith.andi %opts, %c8 : i64
        %r4 = func.call @t_expect_eq(%r3, %o8, %c8, %c4) : (i64, i64, i64, i64) -> i64
        %buf = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
        %hello = llvm.mlir.addressof @hello : !llvm.ptr
        %world = llvm.mlir.addressof @world : !llvm.ptr
        // CE-marked data: an immediate ACK with ECE.
        func.call @cap_reset() : () -> ()
        func.call @set_tos(%c3) : (i64) -> ()
        func.call @seg(%lport, %rport, %true, %isn1, %a1, %pshack, %w1000, %hello, %c5) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
        func.call @set_tos(%c0) : (i64) -> ()
        %ke = func.call @find(%c0, %c80, %c80) : (i64, i64, i64) -> i64
        %keok = arith.cmpi sge, %ke, %c0 : i64
        %r5 = func.call @expect_true(%r4, %c5, %keok) : (i64, i64, i1) -> i64
        %ce = func.call @info(%s, %c26) : (!llvm.ptr, i64) -> i64
        %r6 = func.call @t_expect_eq(%r5, %ce, %c1, %c6) : (i64, i64, i64, i64) -> i64
        %n1 = llvm.call @tcp_recv(%s, %buf, %c16, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        // Unmarked data without CWR: the (delayed) ACK still has ECE.
        func.call @cap_reset() : () -> ()
        func.call @seg(%lport, %rport, %true, %isn6, %a1, %pshack, %w1000, %world, %c5) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
        %ke2 = func.call @wait_find(%c0, %c80, %c80, %ms100) : (i64, i64, i64, i64) -> i64
        %ke2ok = arith.cmpi sge, %ke2, %c0 : i64
        %r7 = func.call @expect_true(%r6, %c7, %ke2ok) : (i64, i64, i1) -> i64
        %n2 = llvm.call @tcp_recv(%s, %buf, %c16, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        // CWR ends the echo.
        func.call @cap_reset() : () -> ()
        func.call @seg(%lport, %rport, %true, %isn11, %a1, %pshackcwr, %w1000, %hello, %c5) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
        %ka = func.call @wait_find(%c0, %ackf, %ackf, %ms100) : (i64, i64, i64, i64) -> i64
        %kaok = arith.cmpi sge, %ka, %c0 : i64
        %r8a = func.call @expect_true(%r7, %c8, %kaok) : (i64, i64, i1) -> i64
        %r8 = scf.if %kaok -> (i64) {
          %fa = func.call @flags_at(%ka) : (i64) -> i64
          %fe = arith.andi %fa, %c64 : i64
          %y = func.call @t_expect_eq(%r8a, %fe, %c0, %c8) : (i64, i64, i64, i64) -> i64
          scf.yield %y : i64
        } else {
          scf.yield %r8a : i64
        }
        %n3 = llvm.call @tcp_recv(%s, %buf, %c16, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        // Our data is ECT(0) (pkt flags bits 8-9 = 2).
        func.call @cap_reset() : () -> ()
        %sent = llvm.call @tcp_send(%s, %hello, %c5, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %kd = func.call @find(%c0, %c63, %pshack) : (i64, i64, i64) -> i64
        %kdok = arith.cmpi sge, %kd, %c0 : i64
        %r9a = func.call @expect_true(%r8, %c9, %kdok) : (i64, i64, i1) -> i64
        %r9 = scf.if %kdok -> (i64) {
          %pk = func.call @cap_pkt(%kd) : (i64) -> !llvm.ptr
          %pf = layout.load %pk, @pkt::@flags : !llvm.ptr -> i64
          %pe0 = arith.shrui %pf, %c8 : i64
          %pe = arith.andi %pe0, %c3 : i64
          %y = func.call @t_expect_eq(%r9a, %pe, %c2, %c9) : (i64, i64, i64, i64) -> i64
          scf.yield %y : i64
        } else {
          scf.yield %r9a : i64
        }
        // The peer's ECE acknowledging it: one cut.
        %cw0 = func.call @info(%s, %c2) : (!llvm.ptr, i64) -> i64
        %a6 = func.call @iss1(%c5) : (i64) -> i64
        %ackece = arith.constant 80 : i64
        func.call @seg(%lport, %rport, %true, %isn16, %a6, %ackece, %w1000, %null, %c0) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
        %cw1 = func.call @info(%s, %c2) : (!llvm.ptr, i64) -> i64
        %lower = arith.cmpi slt, %cw1, %cw0 : i64
        %r10 = func.call @expect_true(%r9, %c10, %lower) : (i64, i64, i1) -> i64
        %cuts = func.call @info(%s, %c27) : (!llvm.ptr, i64) -> i64
        %r11 = func.call @t_expect_eq(%r10, %cuts, %c1, %c11) : (i64, i64, i64, i64) -> i64
        // Another ECE for the same window: no second cut.
        func.call @seg(%lport, %rport, %true, %isn16, %a6, %ackece, %w1000, %null, %c0) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
        %cuts2 = func.call @info(%s, %c27) : (!llvm.ptr, i64) -> i64
        %r12 = func.call @t_expect_eq(%r11, %cuts2, %c1, %c12) : (i64, i64, i64, i64) -> i64
        // The next new data carries CWR.
        func.call @cap_reset() : () -> ()
        %sent2 = llvm.call @tcp_send(%s, %world, %c5, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %kc = func.call @find(%c0, %c128, %c128) : (i64, i64, i64) -> i64
        %kcok = arith.cmpi sge, %kc, %c0 : i64
        %r13 = func.call @expect_true(%r12, %c13, %kcok) : (i64, i64, i1) -> i64
        func.call @teardown(%s, %lport, %rport, %isn16) : (!llvm.ptr, i64, i64, i64) -> ()
        scf.yield %r13 : i64
      } else {
        llvm.call @tcp_close(%l) : (!llvm.ptr) -> ()
        llvm.call @tcp_set_output_hook(%null) : (!llvm.ptr) -> ()
        scf.yield %r3 : i64
      }
      scf.yield %x : i64
    } else {
      llvm.call @tcp_close(%l) : (!llvm.ptr) -> ()
      llvm.call @tcp_set_output_hook(%null) : (!llvm.ptr) -> ()
      scf.yield %r1 : i64
    }
    func.call @cap_reset() : () -> ()
    return %r : i64
  }

  // RFC 5961 §7: 4000 in-window RSTs that do not match rcv.nxt each call
  // for a challenge ACK; at most 1499 go out per second (the budget is
  // drawn from 500..1499 per one-second window), the rest are counted as
  // suppressed.
  func.func @test_tcp_challenge_limit() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c14 = arith.constant 14 : i64
    %n = arith.constant 4000 : i64
    %per = arith.constant 1499 : i64
    %sec = arith.constant 1000000000 : i64
    %lport = arith.constant 7022 : i64
    %rport = arith.constant 41040 : i64
    %isn1 = arith.constant 1001 : i64
    %inwin = arith.constant 1002 : i64
    %w = arith.constant 1000 : i64
    %rstf = arith.constant 4 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @hook_on() : () -> ()
    %si = func.call @open(%lport, %rport, %false, %w) : (i64, i64, i1, i64) -> i64
    %ok = arith.cmpi sgt, %si, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %ok) : (i64, i64, i1) -> i64
    %r = scf.if %ok -> (i64) {
      %s = llvm.inttoptr %si : i64 to !llvm.ptr
      %a8 = llvm.call @tcp_stat(%c8) : (i64) -> i64
      %a14 = llvm.call @tcp_stat(%c14) : (i64) -> i64
      %t0 = llvm.call @monotonic_ns() : () -> i64
      scf.for %i = %c0 to %n step %c1 : i64 {
        func.call @seg(%lport, %rport, %false, %inwin, %c0, %rstf, %c0, %null, %c0) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
        func.call @cap_reset() : () -> ()
      }
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %b8 = llvm.call @tcp_stat(%c8) : (i64) -> i64
      %b14 = llvm.call @tcp_stat(%c14) : (i64) -> i64
      %sent = arith.subi %b8, %a8 : i64
      %supp = arith.subi %b14, %a14 : i64
      %all = arith.addi %sent, %supp : i64
      %r2 = func.call @t_expect_eq(%r1, %all, %n, %c2) : (i64, i64, i64, i64) -> i64
      // The loop spans at most el / 1 s + 2 budget windows.
      %el = arith.subi %t1, %t0 : i64
      %wins0 = arith.divui %el, %sec : i64
      %wins = arith.addi %wins0, %c2 : i64
      %cap = arith.muli %wins, %per : i64
      %within = arith.cmpi sle, %sent, %cap : i64
      %r3 = func.call @expect_true(%r2, %c3, %within) : (i64, i64, i1) -> i64
      func.call @teardown(%s, %lport, %rport, %isn1) : (!llvm.ptr, i64, i64, i64) -> ()
      // The system-wide budget is spent: later tests expecting challenge
      // ACKs start in a fresh one-second window.
      %rest = llvm.call @sleep_ns(%sec) : (i64) -> i1
      scf.yield %r3 : i64
    } else {
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // Dynamic right-sizing: 256 KiB arriving in one window gives a receiver
  // RTT sample; reading it all within that RTT doubles the buffer to
  // 512 KiB, and the window update advertises 512 KiB >> 7 = 4096.
  func.func @test_tcp_drs() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c16 = arith.constant 16 : i64
    %c28 = arith.constant 28 : i64
    %c29 = arith.constant 29 : i64
    %c63 = arith.constant 63 : i64
    %seglen = arith.constant 16384 : i64
    %init = arith.constant 262144 : i64
    %grown = arith.constant 524288 : i64
    %w4096 = arith.constant 4096 : i64
    %lport = arith.constant 7023 : i64
    %rport = arith.constant 41050 : i64
    %isn1 = arith.constant 1001 : i64
    %w = arith.constant 1000 : i64
    %pshack = arith.constant 24 : i64
    %ackf = arith.constant 16 : i64
    %mask = arith.constant 4294967295 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @hook_on() : () -> ()
    %si = func.call @open(%lport, %rport, %true, %w) : (i64, i64, i1, i64) -> i64
    %ok = arith.cmpi sgt, %si, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %ok) : (i64, i64, i1) -> i64
    %r = scf.if %ok -> (i64) {
      %s = llvm.inttoptr %si : i64 to !llvm.ptr
      %sz0 = func.call @info(%s, %c28) : (!llvm.ptr, i64) -> i64
      %r2 = func.call @t_expect_eq(%r1, %sz0, %init, %c2) : (i64, i64, i64, i64) -> i64
      %a1 = func.call @iss1(%c0) : (i64) -> i64
      %data = llvm.call @alloc_zeroed(%seglen) : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %c16 step %c1 : i64 {
        %o = arith.muli %i, %seglen : i64
        %sq0 = arith.addi %isn1, %o : i64
        %sq = arith.andi %sq0, %mask : i64
        func.call @seg(%lport, %rport, %true, %sq, %a1, %pshack, %w, %data, %seglen) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      }
      %rtt = func.call @info(%s, %c29) : (!llvm.ptr, i64) -> i64
      %hasrtt = arith.cmpi sgt, %rtt, %c0 : i64
      %r3 = func.call @expect_true(%r2, %c3, %hasrtt) : (i64, i64, i1) -> i64
      func.call @cap_reset() : () -> ()
      %big = llvm.call @alloc_zeroed(%init) : (i64) -> !llvm.ptr
      %got = llvm.call @tcp_recv(%s, %big, %init, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %r4a = func.call @t_expect_eq(%r3, %got, %init, %c4) : (i64, i64, i64, i64) -> i64
      %sz1 = func.call @info(%s, %c28) : (!llvm.ptr, i64) -> i64
      %r4 = func.call @t_expect_eq(%r4a, %sz1, %grown, %c4) : (i64, i64, i64, i64) -> i64
      %ka = func.call @find(%c0, %c63, %ackf) : (i64, i64, i64) -> i64
      %kaok = arith.cmpi sge, %ka, %c0 : i64
      %r5a = func.call @expect_true(%r4, %c5, %kaok) : (i64, i64, i1) -> i64
      %r5 = scf.if %kaok -> (i64) {
        %wv = func.call @win_at(%ka) : (i64) -> i64
        %y = func.call @t_expect_eq(%r5a, %wv, %w4096, %c5) : (i64, i64, i64, i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %r5a : i64
      }
      llvm.call @free(%big) : (!llvm.ptr) -> ()
      llvm.call @free(%data) : (!llvm.ptr) -> ()
      %end0 = arith.addi %isn1, %init : i64
      %end = arith.andi %end0, %mask : i64
      func.call @teardown(%s, %lport, %rport, %end) : (!llvm.ptr, i64, i64, i64) -> ()
      scf.yield %r5 : i64
    } else {
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // Zero-copy receive (tcp_recv_view / tcp_recv_consume): the view of
  // delivered data points into the connection's own receive ring and
  // holds the bytes; it does not move until consumed; a partial consume
  // advances it; once all is consumed the next view would block.
  func.func @test_tcp_recv_view() -> i64 {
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
    %c32 = arith.constant 32 : i64
    %lport = arith.constant 7041 : i64
    %rport = arith.constant 41061 : i64
    %w = arith.constant 60000 : i64
    %pshack = arith.constant 24 : i64
    %eagain = arith.constant -11 : i64
    %false = arith.constant false
    func.call @hook_on() : () -> ()
    %ci = func.call @open(%lport, %rport, %false, %w) : (i64, i64, i1, i64) -> i64
    %acc = arith.cmpi sgt, %ci, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %acc) : (i64, i64, i1) -> i64
    %r = scf.if %acc -> (i64) {
      %s = llvm.inttoptr %ci : i64 to !llvm.ptr
      %hello = llvm.mlir.addressof @hello : !llvm.ptr
      %isn1 = arith.constant 1001 : i64
      %a1 = func.call @iss1(%c0) : (i64) -> i64
      func.call @seg(%lport, %rport, %false, %isn1, %a1, %pshack, %w, %hello, %c5) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      %sg = llvm.alloca %c32 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %n = llvm.call @tcp_recv_view(%s, %sg, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %r2 = func.call @t_expect_eq(%r1, %n, %c5, %c2) : (i64, i64, i64, i64) -> i64
      %a = layout.load %sg, @sg::@addr : !llvm.ptr -> i64
      %l = layout.load %sg, @sg::@len : !llvm.ptr -> i64
      %r3 = func.call @t_expect_eq(%r2, %l, %c5, %c3) : (i64, i64, i64, i64) -> i64
      // Inside the receive ring [data, data + cap).
      %rb = layout.load %s, @tcp_conn::@rbuf : !llvm.ptr -> !llvm.ptr
      %data = layout.load %rb, @tcp_rbuf::@data : !llvm.ptr -> !llvm.ptr
      %cap = layout.load %rb, @tcp_rbuf::@cap : !llvm.ptr -> i64
      %d = llvm.ptrtoint %data : !llvm.ptr to i64
      %de = arith.addi %d, %cap : i64
      %ae = arith.addi %a, %l : i64
      %lo = arith.cmpi uge, %a, %d : i64
      %hi = arith.cmpi ule, %ae, %de : i64
      %in = arith.andi %lo, %hi : i1
      %r4 = func.call @expect_true(%r3, %c4, %in) : (i64, i64, i1) -> i64
      %p = llvm.inttoptr %a : i64 to !llvm.ptr
      %cmp = llvm.call @memcmp(%p, %hello, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %cmp64 = arith.extsi %cmp : i32 to i64
      %r5 = func.call @t_expect_eq(%r4, %cmp64, %c0, %c5) : (i64, i64, i64, i64) -> i64
      // Unconsumed: the same view again.
      %n2 = llvm.call @tcp_recv_view(%s, %sg, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %a2 = layout.load %sg, @sg::@addr : !llvm.ptr -> i64
      %same = arith.cmpi eq, %a2, %a : i64
      %five = arith.cmpi eq, %n2, %c5 : i64
      %ok6 = arith.andi %same, %five : i1
      %r6 = func.call @expect_true(%r5, %c6, %ok6) : (i64, i64, i1) -> i64
      // Consuming 2 leaves "llo" in place.
      llvm.call @tcp_recv_consume(%s, %c2) : (!llvm.ptr, i64) -> ()
      %n3 = llvm.call @tcp_recv_view(%s, %sg, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %a3 = layout.load %sg, @sg::@addr : !llvm.ptr -> i64
      %a3w = arith.addi %a, %c2 : i64
      %at = arith.cmpi eq, %a3, %a3w : i64
      %three = arith.cmpi eq, %n3, %c3 : i64
      %ok7 = arith.andi %at, %three : i1
      %r7 = func.call @expect_true(%r6, %c7, %ok7) : (i64, i64, i1) -> i64
      llvm.call @tcp_recv_consume(%s, %c3) : (!llvm.ptr, i64) -> ()
      %n4 = llvm.call @tcp_recv_view(%s, %sg, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %r8 = func.call @t_expect_eq(%r7, %n4, %eagain, %c8) : (i64, i64, i64, i64) -> i64
      %isn6 = arith.constant 1006 : i64
      func.call @teardown(%s, %lport, %rport, %isn6) : (!llvm.ptr, i64, i64, i64) -> ()
      scf.yield %r8 : i64
    } else {
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // Transmit by reference (net/pktring.mlir): with the output hook off
  // (the device path) a segment carrying 100 bytes in flight is built as
  // a header-only packet whose payload is the send ring's own bytes
  // (@pkt::@ext, pkt_sg's second descriptor at the ring's base); once
  // the peer acknowledges the data, its ring space stays unavailable
  // until the packet is released (transmit completion), then comes back.
  func.func @test_tcp_zc_tx() -> i64 {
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
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c20 = arith.constant 20 : i64
    %c48 = arith.constant 48 : i64
    %c100 = arith.constant 100 : i64
    %c120 = arith.constant 120 : i64
    %lport = arith.constant 7042 : i64
    %rport = arith.constant 41062 : i64
    %w = arith.constant 60000 : i64
    %ackf = arith.constant 16 : i64
    %pshack = arith.constant 24 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @hook_on() : () -> ()
    %ci = func.call @open(%lport, %rport, %false, %w) : (i64, i64, i1, i64) -> i64
    %acc = arith.cmpi sgt, %ci, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %acc) : (i64, i64, i1) -> i64
    %r = scf.if %acc -> (i64) {
      %s = llvm.inttoptr %ci : i64 to !llvm.ptr
      %data = llvm.alloca %c120 x i8 : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %c100 step %c1 : i64 {
        %b = arith.trunci %i : i64 to i8
        %q = llvm.getelementptr %data[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %b, %q : i8, !llvm.ptr
      }
      %n = llvm.call @tcp_send(%s, %data, %c100, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %r2 = func.call @t_expect_eq(%r1, %n, %c100, %c2) : (i64, i64, i64, i64) -> i64
      // Device path: rebuild the in-flight segment and keep it.
      llvm.call @tcp_set_output_hook(%null) : (!llvm.ptr) -> ()
      %seq = func.call @iss1(%c0) : (i64) -> i64
      llvm.call @tcp_lock(%s) : (!llvm.ptr) -> ()
      llvm.call @tcpo_build(%s, %pshack, %seq, %c0, %c100) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %pkt = layout.load %s, @tcp_conn::@out_head : !llvm.ptr -> !llvm.ptr
      layout.store %null, %s, @tcp_conn::@out_head : !llvm.ptr, !llvm.ptr
      layout.store %null, %s, @tcp_conn::@out_tail : !llvm.ptr, !llvm.ptr
      llvm.call @tcp_unlock_tx(%s) : (!llvm.ptr) -> ()
      %built = llvm.icmp "ne" %pkt, %null : !llvm.ptr
      %r3 = func.call @expect_true(%r2, %c3, %built) : (i64, i64, i1) -> i64
      %x = scf.if %built -> (i64) {
        %rg = layout.load %s, @tcp_conn::@sbuf : !llvm.ptr -> !llvm.ptr
        %ext = layout.load %pkt, @pkt::@ext : !llvm.ptr -> !llvm.ptr
        %same = llvm.icmp "eq" %ext, %rg : !llvm.ptr
        %r4 = func.call @expect_true(%r3, %c4, %same) : (i64, i64, i1) -> i64
        %el = layout.load %pkt, @pkt::@ext_len : !llvm.ptr -> i64
        %r5 = func.call @t_expect_eq(%r4, %el, %c100, %c5) : (i64, i64, i64, i64) -> i64
        // Descriptors: the 20-byte header, then the ring's bytes 0..99.
        %sg = llvm.alloca %c48 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %nd = llvm.call @pkt_sg(%pkt, %sg) : (!llvm.ptr, !llvm.ptr) -> i64
        %r6 = func.call @t_expect_eq(%r5, %nd, %c2, %c6) : (i64, i64, i64, i64) -> i64
        %l0 = layout.load %sg, @sg::@len : !llvm.ptr -> i64
        %r7 = func.call @t_expect_eq(%r6, %l0, %c20, %c7) : (i64, i64, i64, i64) -> i64
        %e1 = llvm.getelementptr %sg[16] : (!llvm.ptr) -> !llvm.ptr, i8
        %a1 = layout.load %e1, @sg::@addr : !llvm.ptr -> i64
        %base = layout.load %rg, @pkt_ring::@base : !llvm.ptr -> !llvm.ptr
        %bi = llvm.ptrtoint %base : !llvm.ptr to i64
        %r8 = func.call @t_expect_eq(%r7, %a1, %bi, %c8) : (i64, i64, i64, i64) -> i64
        %cmp = llvm.call @memcmp(%base, %data, %c100) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %cmp64 = arith.extsi %cmp : i32 to i64
        %r9 = func.call @t_expect_eq(%r8, %cmp64, %c0, %c9) : (i64, i64, i64, i64) -> i64
        // The peer acknowledges all 100 bytes: still pinned.
        func.call @hook_on() : () -> ()
        %isn1 = arith.constant 1001 : i64
        %a100 = func.call @iss1(%c100) : (i64) -> i64
        func.call @seg(%lport, %rport, %false, %isn1, %a100, %ackf, %w, %null, %c0) : (i64, i64, i1, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
        %cap = layout.load %s, @tcp_conn::@sbuf_cap : !llvm.ptr -> i64
        %sp1 = llvm.call @tcpo_space(%s) : (!llvm.ptr) -> i64
        %want1 = arith.subi %cap, %c100 : i64
        %r10 = func.call @t_expect_eq(%r9, %sp1, %want1, %c10) : (i64, i64, i64, i64) -> i64
        // Transmit completion releases it.
        llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
        %sp2 = llvm.call @tcpo_space(%s) : (!llvm.ptr) -> i64
        %r11 = func.call @t_expect_eq(%r10, %sp2, %cap, %c11) : (i64, i64, i64, i64) -> i64
        scf.yield %r11 : i64
      } else {
        func.call @hook_on() : () -> ()
        scf.yield %r3 : i64
      }
      %isn1t = arith.constant 1001 : i64
      func.call @teardown(%s, %lport, %rport, %isn1t) : (!llvm.ptr, i64, i64, i64) -> ()
      scf.yield %x : i64
    } else {
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  //===-- ICMP errors -----------------------------------------------------===//

  // Makes 192.0.2.1 local (/32) unless it is; true when added.
  func.func private @own_local() -> i1 {
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %local = arith.constant 3221225985 : i64
    %me = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    llvm.call @ipa_set4(%me, %local) : (!llvm.ptr, i64) -> ()
    %have = llvm.call @net_addr_is_local(%me) : (!llvm.ptr) -> i1
    %true = arith.constant true
    %need = arith.xori %have, %true : i1
    scf.if %need {
      %e = llvm.call @net_addr_add(%me, %c128) : (!llvm.ptr, i64) -> i64
    }
    return %need : i1
  }

  func.func private @drop_local(%added: i1) {
    %c1 = arith.constant 1 : i64
    %local = arith.constant 3221225985 : i64
    scf.if %added {
      %me = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
      llvm.call @ipa_set4(%me, %local) : (!llvm.ptr, i64) -> ()
      %e = llvm.call @net_addr_del(%me) : (!llvm.ptr) -> i64
    }
    return
  }

  func.func @test_tcp_icmp_synsent() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c63 = arith.constant 63 : i64
    %port = arith.constant 82 : i64
    %peer = arith.constant 3325256711 : i64
    %mask = arith.constant 4294967295 : i64
    %erefused = arith.constant -111 : i64
    %sec = arith.constant 1000000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @hook_on() : () -> ()
    %added = func.call @own_local() : () -> i1
    %arg = llvm.inttoptr %port : i64 to !llvm.ptr
    %task = work.spawn @connector(%arg) io
    %ms = arith.constant 1000 : i64
    %k = func.call @wait_find(%c0, %c63, %c2, %ms) : (i64, i64, i64, i64) -> i64
    %ok = arith.cmpi sge, %k, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %ok) : (i64, i64, i1) -> i64
    %r = scf.if %ok -> (i64) {
      %iss = func.call @seq_at(%k) : (i64) -> i64
      %h = func.call @hdr(%k) : (i64) -> !llvm.ptr
      %lport = llvm.call @be16_ld(%h) : (!llvm.ptr) -> i64
      %lsg = llvm.mlir.addressof @lastsrc : !llvm.ptr
      %src = llvm.load %lsg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      // Outside [SND.UNA, SND.NXT) = [ISS, ISS + 1): ignored.
      %ig0 = llvm.call @icmp4_stat(%c7) : (i64) -> i64
      %b0 = arith.addi %iss, %c7 : i64
      %bad = arith.andi %b0, %mask : i64
      func.call @t_icmp4_err(%c3, %c3, %c0, %src, %peer, %c6, %lport, %port, %bad) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
      %ig1 = llvm.call @icmp4_stat(%c7) : (i64) -> i64
      %igd = arith.subi %ig1, %ig0 : i64
      %r2 = func.call @t_expect_eq(%r1, %igd, %c1, %c2) : (i64, i64, i64, i64) -> i64
      %t0 = llvm.call @monotonic_ns() : () -> i64
      func.call @t_icmp4_err(%c3, %c3, %c0, %src, %peer, %c6, %lport, %port, %iss) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
      %res = work.join %task
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %r3 = func.call @t_expect_eq(%r2, %res, %erefused, %c3) : (i64, i64, i64, i64) -> i64
      %el = arith.subi %t1, %t0 : i64
      %fast = arith.cmpi slt, %el, %sec : i64
      %r4 = func.call @expect_true(%r3, %c4, %fast) : (i64, i64, i1) -> i64
      scf.yield %r4 : i64
    } else {
      %res = work.join %task
      scf.yield %r1 : i64
    }
    func.call @drop_local(%added) : (i1) -> ()
    llvm.call @tcp_set_output_hook(%null) : (!llvm.ptr) -> ()
    func.call @cap_reset() : () -> ()
    return %r : i64
  }

  func.func @test_tcp_icmp_soft() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %lport = arith.constant 7120 : i64
    %rport = arith.constant 41120 : i64
    %w = arith.constant 60000 : i64
    %local = arith.constant 3221225985 : i64
    %peer = arith.constant 3325256711 : i64
    %ehost = arith.constant -113 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %added = func.call @own_local() : () -> i1
    func.call @hook_on() : () -> ()
    %ci = func.call @open(%lport, %rport, %false, %w) : (i64, i64, i1, i64) -> i64
    %acc = arith.cmpi sgt, %ci, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %acc) : (i64, i64, i1) -> i64
    %r = scf.if %acc -> (i64) {
      %s = llvm.inttoptr %ci : i64 to !llvm.ptr
      %idle = arith.constant 100 : i64
      %e = llvm.call @tcp_setopt(%s, %c2, %idle) : (!llvm.ptr, i64, i64) -> i64
      %hello = llvm.mlir.addressof @hello : !llvm.ptr
      %n = llvm.call @tcp_send(%s, %hello, %c5, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %seq = func.call @iss1(%c0) : (i64) -> i64
      %c1u = arith.constant 1 : i64
      func.call @t_icmp4_err(%c3, %c1u, %c0, %local, %peer, %c6, %lport, %rport, %seq) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
      %st = func.call @info(%s, %c0) : (!llvm.ptr, i64) -> i64
      %r2 = func.call @t_expect_eq(%r1, %st, %c4, %c2) : (i64, i64, i64, i64) -> i64
      %buf = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
      %to = arith.constant 4000000000 : i64
      %got = llvm.call @tcp_recv(%s, %buf, %c16, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %r3 = func.call @t_expect_eq(%r2, %got, %ehost, %c3) : (i64, i64, i64, i64) -> i64
      llvm.call @tcp_close(%s) : (!llvm.ptr) -> ()
      scf.yield %r3 : i64
    } else {
      scf.yield %r1 : i64
    }
    %g = llvm.mlir.addressof @lst : !llvm.ptr
    %li = llvm.load %g : !llvm.ptr -> i64
    %l = llvm.inttoptr %li : i64 to !llvm.ptr
    llvm.call @tcp_close(%l) : (!llvm.ptr) -> ()
    llvm.call @tcp_set_output_hook(%null) : (!llvm.ptr) -> ()
    func.call @cap_reset() : () -> ()
    func.call @drop_local(%added) : (i1) -> ()
    return %r : i64
  }

  func.func @test_tcp_icmp_pmtu() -> i64 {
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
    %lport = arith.constant 7121 : i64
    %rport = arith.constant 41121 : i64
    %w = arith.constant 60000 : i64
    %local = arith.constant 3221225985 : i64
    %peer = arith.constant 3325256713 : i64
    %mtu = arith.constant 1000 : i64
    %newmss = arith.constant 960 : i64
    %maxd = arith.constant 948 : i64
    %total = arith.constant 4000 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %pg = llvm.mlir.addressof @peer4 : !llvm.ptr
    %oldpeer = llvm.load %pg : !llvm.ptr -> i64
    llvm.store %peer, %pg : i64, !llvm.ptr
    %pa = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    llvm.call @ipa_set4(%pa, %peer) : (!llvm.ptr, i64) -> ()
    %added = func.call @own_local() : () -> i1
    func.call @hook_on() : () -> ()
    %ci = func.call @open(%lport, %rport, %true, %w) : (i64, i64, i1, i64) -> i64
    %acc = arith.cmpi sgt, %ci, %c0 : i64
    %r1 = func.call @expect_true(%c0, %c1, %acc) : (i64, i64, i1) -> i64
    %r = scf.if %acc -> (i64) {
      %s = llvm.inttoptr %ci : i64 to !llvm.ptr
      %data = llvm.call @alloc_zeroed(%total) : (i64) -> !llvm.ptr
      %n = llvm.call @tcp_send(%s, %data, %total, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      llvm.call @free(%data) : (!llvm.ptr) -> ()
      %seq = func.call @iss1(%c0) : (i64) -> i64
      %ms = arith.constant 200 : i64
      %k0 = func.call @wait_seq(%c0, %seq, %ms) : (i64, i64, i64) -> i64
      %ok0 = arith.cmpi sge, %k0, %c0 : i64
      %r2 = func.call @expect_true(%r1, %c2, %ok0) : (i64, i64, i1) -> i64
      %x = scf.if %ok0 -> (i64) {
        %d0 = func.call @dlen_at(%k0) : (i64) -> i64
        %big = arith.cmpi sgt, %d0, %maxd : i64
        %r3 = func.call @expect_true(%r2, %c3, %big) : (i64, i64, i1) -> i64
        // Don't fragment (pkt flags bit 10).
        %pk = func.call @cap_pkt(%k0) : (i64) -> !llvm.ptr
        %pf = layout.load %pk, @pkt::@flags : !llvm.ptr -> i64
        %dfb = arith.constant 1024 : i64
        %df = arith.andi %pf, %dfb : i64
        %r4 = func.call @t_expect_eq(%r3, %df, %dfb, %c4) : (i64, i64, i64, i64) -> i64
        // A bogus sequence number changes nothing.
        %pm0 = llvm.call @pmtu_get(%pa) : (!llvm.ptr) -> i64
        %far = arith.constant 100000 : i64
        %bad = func.call @iss1(%far) : (i64) -> i64
        func.call @t_icmp4_err(%c3, %c4, %mtu, %local, %peer, %c6, %lport, %rport, %bad) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
        %pm1 = llvm.call @pmtu_get(%pa) : (!llvm.ptr) -> i64
        %r5 = func.call @t_expect_eq(%r4, %pm1, %pm0, %c5) : (i64, i64, i64, i64) -> i64
        // The real one: path MTU, MSS and an immediate resend in pieces.
        %n0 = func.call @cap_n() : () -> i64
        func.call @t_icmp4_err(%c3, %c4, %mtu, %local, %peer, %c6, %lport, %rport, %seq) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
        %pm2 = llvm.call @pmtu_get(%pa) : (!llvm.ptr) -> i64
        %r6 = func.call @t_expect_eq(%r5, %pm2, %mtu, %c6) : (i64, i64, i64, i64) -> i64
        %mss = func.call @info(%s, %c1) : (!llvm.ptr, i64) -> i64
        %r7 = func.call @t_expect_eq(%r6, %mss, %newmss, %c7) : (i64, i64, i64, i64) -> i64
        %n1 = func.call @cap_n() : () -> i64
        %k1 = func.call @wait_seq(%n0, %seq, %c0) : (i64, i64, i64) -> i64
        %ok1 = arith.cmpi sge, %k1, %c0 : i64
        %r8 = func.call @expect_true(%r7, %c8, %ok1) : (i64, i64, i1) -> i64
        %fits = scf.for %i = %n0 to %n1 step %c1 iter_args(%f = %true) -> (i1) : i64 {
          %d = func.call @dlen_at(%i) : (i64) -> i64
          %small = arith.cmpi sle, %d, %maxd : i64
          %g = arith.andi %f, %small : i1
          scf.yield %g : i1
        }
        %r9 = func.call @expect_true(%r8, %c9, %fits) : (i64, i64, i1) -> i64
        scf.yield %r9 : i64
      } else {
        scf.yield %r2 : i64
      }
      %isn1 = arith.constant 1001 : i64
      func.call @teardown(%s, %lport, %rport, %isn1) : (!llvm.ptr, i64, i64, i64) -> ()
      scf.yield %x : i64
    } else {
      scf.yield %r1 : i64
    }
    llvm.store %oldpeer, %pg : i64, !llvm.ptr
    func.call @drop_local(%added) : (i1) -> ()
    return %r : i64
  }
}
