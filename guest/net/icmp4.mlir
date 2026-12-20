// ICMP for IPv4 (RFC 792; RFC 1122 §3.2.2; RFC 1812 §4.3.2) and the
// delivery of ICMP / ICMPv6 errors to the transports.
//
// Input (registered for protocol 1): the checksum covers the whole ICMP
// message (l4_len bytes from l4_off, which honours the IPv4 header length
// IHL); bad messages are dropped.  Echo requests to a unicast address of
// ours are answered with the same identifier, sequence and data (RFC 792
// "Echo or Echo Reply Message"; requests to broadcast/multicast addresses
// are ignored, RFC 1122 §3.2.2.6 permits it).  Echo replies complete a
// matching icmp4_ping.  Source Quench is ignored (RFC 6633); other
// non-error messages are counted.
//
// Errors to transports (RFC 1122 §3.2.2.1, §4.1.3.3, §4.2.3.9; RFC 5927
// §4).  Destination Unreachable (type 3, codes 0-15), Time Exceeded (11)
// and Parameter Problem (12) quote the invoking datagram: its IPv4 header
// (version 4, IHL >= 5) plus at least 8 bytes of transport header, from
// offset 0 of the datagram (a later fragment names no ports), sent from
// one of our addresses; anything else is dropped (stat 7).  The type and
// code map to an errno and a kind (Linux icmp_err_convert):
//   code  0 net unreachable ENETUNREACH soft    1 host  EHOSTUNREACH soft
//         2 protocol  ENOPROTOOPT hard          3 port ECONNREFUSED hard
//         4 fragmentation needed EMSGSIZE, path MTU report
//         5 source route failed EOPNOTSUPP soft 6, 9, 11 ENETUNREACH
//         7 EHOSTDOWN, 8 ENONET, 10, 12, 14, 15 EHOSTUNREACH; 9, 10, 13
//         (administratively prohibited, RFC 1812 §5.2.7.1) hard, the rest
//         soft;  Time Exceeded EHOSTUNREACH soft, Parameter Problem
//         EPROTO soft (RFC 1122 §4.2.3.9).
// A path MTU report carries the next-hop MTU (RFC 1191 §4); an old router
// leaving it 0, or a value not below the quoted datagram's length, is
// replaced by the largest RFC 1191 §7 plateau below that length (32000,
// 17914, 8166, 4352, 2002, 1492, 1006, 508, 296, 68).
// icmp_err_deliver hands the error to TCP (tcp_icmp_error, which checks
// the quoted sequence number before it touches the path MTU, RFC 5927
// §7.2) or UDP (udp_icmp_error); for every other transport a path MTU
// report updates the route's path MTU cache (route.mlir pmtu_update)
// directly.  ICMPv6 (net/ip6.mlir) and the IP layers' local "too big"
// reports for TCP (net/ip4.mlir, net/ip6.mlir) use the same entry.  O(1)
// besides the transport lookup.
//
// Errors (icmp4_send_error): never about an ICMP error message, a datagram
// sent to a broadcast/multicast address or as a link-layer broadcast, a
// non-first fragment, or a datagram whose source is not a unicast address
// (RFC 1122 §3.2.2).  The message carries the invoking datagram's header and
// as much of its data as fits a 576-byte error datagram (RFC 1812
// §4.3.2.3); at most 100 errors per second are sent.
//
// API:
//   icmp4_input(pkt)                  consumes pkt
//   icmp4_send_error(pkt, type, code, info)   pkt (a received datagram with
//       its parsed view) is not consumed; info is the 32-bit word after the
//       checksum (e.g. next-hop MTU for type 3 code 4)
//   icmp4_ping(dst4, id, seq, data, len, timeout_ns) -> rtt ns | err
//       -ETIMEDOUT, -EIO (reply data differs), -EBUSY (8 pings pending),
//       -EMSGSIZE (len > 1400)
//   icmp_err_deliver(proto, la16, ra16, l4, l4len, err, kind, mtu) -> 0 |
//       -ENOENT | -EINVAL   an error about our datagram la16 -> ra16 whose
//       transport header (l4len >= 8 bytes) is at l4; err -errno, kind 0
//       soft, 1 hard, 2 path MTU report (mtu)
//   icmp4_stat(k): 0 received, 1 bad checksum/length, 2 echo replies sent,
//       3 errors sent, 4 path MTU reports received, 5 errors suppressed by
//       rate limit, 6 errors delivered to a transport (ICMP and ICMPv6),
//       7 errors ignored (malformed quote, no socket or connection, failed
//       sequence check)
module {
  // Per-CPU counter block (core/pcpuctr.mlir), created on first use.
  llvm.mlir.global internal @stats() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  func.func private @pcpu_ctr_once(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @pcpu_ctr_add(!llvm.ptr, i64, i64)
  func.func private @pcpu_ctr_sum(!llvm.ptr, i64) -> i64
  func.func private @stats_ctr() -> !llvm.ptr {
    %s = llvm.mlir.addressof @stats : !llvm.ptr
    %n = arith.constant 8 : i64
    %c = func.call @pcpu_ctr_once(%s, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    return %c : !llvm.ptr
  }
  // Destination Unreachable codes 0-15: errno (positive) and the hard
  // codes 2, 3, 9, 10, 13 as a bit mask.
  llvm.mlir.global internal constant @unreach_err(dense<[101, 113, 92, 111, 90, 95, 101, 112, 64, 101, 113, 101, 113, 113, 113, 113]> : tensor<16xi64>) {alignment = 8 : i64} : !llvm.array<16 x i64>
  // RFC 1191 §7 MTU plateaus, descending.
  llvm.mlir.global internal constant @plateaus(dense<[32000, 17914, 8166, 4352, 2002, 1492, 1006, 508, 296, 68]> : tensor<10xi64>) {alignment = 8 : i64} : !llvm.array<10 x i64>
  // ICMP4_PINGS waiters (@icmp4_ping_table, guest/layout/icmp4.mlir).
  llvm.mlir.global internal @pings(dense<0> : tensor<64xi64>) {alignment = 8 : i64} : !llvm.array<64 x i64>
  llvm.mlir.global internal @rl_sec(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @rl_count(0 : i64) {alignment = 8 : i64} : i64
  llvm.func @pkt_alloc_cap(i64) -> !llvm.ptr
  llvm.func @pkt_free(!llvm.ptr)
  llvm.func @icmp_quote_len(!llvm.ptr, i64) -> i64
  llvm.func @pkt_frame(!llvm.ptr) -> !llvm.ptr
  llvm.func @pkt_put(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @ip4_output(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @inet_csum_add(i64, !llvm.ptr, i64) -> i64
  llvm.func @inet_csum_fold(i64) -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @net_addr_is_local(!llvm.ptr) -> i1
  llvm.func @pmtu_update(!llvm.ptr, i64)
  llvm.func @tcp_icmp_error(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @udp_icmp_error(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @be16_ld(!llvm.ptr) -> i64
  llvm.func @be32_ld(!llvm.ptr) -> i64
  llvm.func @be16_st(!llvm.ptr, i64)
  llvm.func @be32_st(!llvm.ptr, i64)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @net_timed_wait(!llvm.ptr, i64) -> i1

  func.func private @count(%k: i64) {
    %c1 = arith.constant 1 : i64
    %g = func.call @stats_ctr() : () -> !llvm.ptr
    func.call @pcpu_ctr_add(%g, %k, %c1) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  func.func @icmp4_stat(%k: i64) -> i64 {
    %c7 = arith.constant 7 : i64
    %kk = arith.minui %k, %c7 : i64
    %g = func.call @stats_ctr() : () -> !llvm.ptr
    %v = func.call @pcpu_ctr_sum(%g, %kk) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }

  func.func private @ping_slot(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @pings : !llvm.ptr
    %p = layout.addr %g, @icmp4_ping_table::@slot[%i] : !llvm.ptr
    return %p : !llvm.ptr
  }

  // A waiter slot's lock (IRQ-safe): the saved flags.  The slot's other
  // fields are written and read under it; @used is claimed by CAS.
  func.func private @plock(%sl: !llvm.ptr) -> i64 {
    %lk = layout.addr %sl, @icmp4_ping::@lock : !llvm.ptr
    %fl = native.irq_save
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    return %fl : i64
  }
  func.func private @punlock(%sl: !llvm.ptr, %fl: i64) {
    %lk = layout.addr %sl, @icmp4_ping::@lock : !llvm.ptr
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return
  }

  // Sends an ICMP message: 8-byte header {type, code, 0, word} + body.
  func.func private @send(%src: !llvm.ptr, %dst: !llvm.ptr, %type: i64, %code: i64, %word: i64, %body: !llvm.ptr, %blen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = arith.addi %blen, %c8 : i64
    %q = llvm.call @pkt_alloc_cap(%n) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %q, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enomem : i64
    } else {
      %m = llvm.call @pkt_put(%q, %n) : (!llvm.ptr, i64) -> !llvm.ptr
      %t8 = arith.trunci %type : i64 to i8
      llvm.store %t8, %m : i8, !llvm.ptr
      %m1 = llvm.getelementptr %m[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %k8 = arith.trunci %code : i64 to i8
      llvm.store %k8, %m1 : i8, !llvm.ptr
      %m2 = llvm.getelementptr %m[2] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be16_st(%m2, %c0) : (!llvm.ptr, i64) -> ()
      %m4 = llvm.getelementptr %m[4] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be32_st(%m4, %word) : (!llvm.ptr, i64) -> ()
      %m8 = llvm.getelementptr %m[8] : (!llvm.ptr) -> !llvm.ptr, i8
      %u = llvm.call @memcpy(%m8, %body, %blen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %s = llvm.call @inet_csum_add(%c0, %m, %n) : (i64, !llvm.ptr, i64) -> i64
      %ck = llvm.call @inet_csum_fold(%s) : (i64) -> i64
      llvm.call @be16_st(%m2, %ck) : (!llvm.ptr, i64) -> ()
      %proto = arith.constant 1 : i64
      %m1n = arith.constant -1 : i64
      %x = llvm.call @ip4_output(%q, %src, %dst, %proto, %m1n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @icmp4_input(%pkt: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c64 = arith.constant 64 : i64
    func.call @count(%c0) : (i64) -> ()
    %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
    %l3 = layout.load %pkt, @pkt::@l3_off : !llvm.ptr -> i64
    %l4 = layout.load %pkt, @pkt::@l4_off : !llvm.ptr -> i64
    %len = layout.load %pkt, @pkt::@l4_len : !llvm.ptr -> i64
    %m = llvm.getelementptr %f[%l4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %h = llvm.getelementptr %f[%l3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %big = arith.cmpi uge, %len, %c8 : i64
    %ok = scf.if %big -> (i1) {
      %s = llvm.call @inet_csum_add(%c0, %m, %len) : (i64, !llvm.ptr, i64) -> i64
      %ck = llvm.call @inet_csum_fold(%s) : (i64) -> i64
      %g = arith.cmpi eq, %ck, %c0 : i64
      scf.yield %g : i1
    } else {
      %false = arith.constant false
      scf.yield %false : i1
    }
    scf.if %ok {
      %tb = llvm.load %m : !llvm.ptr -> i8
      %type = arith.extui %tb : i8 to i64
      %m1 = llvm.getelementptr %m[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %cb = llvm.load %m1 : !llvm.ptr -> i8
      %code = arith.extui %cb : i8 to i64
      %flags = layout.load %pkt, @pkt::@flags : !llvm.ptr -> i64
      %grp = arith.andi %flags, %c64 : i64
      %unicast = arith.cmpi eq, %grp, %c0 : i64
      %isreq = arith.cmpi eq, %type, %c8 : i64
      %answer = arith.andi %isreq, %unicast : i1
      scf.if %answer {
        %s16 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
        %d16 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
        %hs = llvm.getelementptr %h[12] : (!llvm.ptr) -> !llvm.ptr, i8
        %hd = llvm.getelementptr %h[16] : (!llvm.ptr) -> !llvm.ptr, i8
        %sa = llvm.call @be32_ld(%hs) : (!llvm.ptr) -> i64
        %da = llvm.call @be32_ld(%hd) : (!llvm.ptr) -> i64
        // Reply from the address the request was sent to.
        llvm.call @ipa_set4(%s16, %da) : (!llvm.ptr, i64) -> ()
        llvm.call @ipa_set4(%d16, %sa) : (!llvm.ptr, i64) -> ()
        %m4 = llvm.getelementptr %m[4] : (!llvm.ptr) -> !llvm.ptr, i8
        %word = llvm.call @be32_ld(%m4) : (!llvm.ptr) -> i64
        %body = llvm.getelementptr %m[8] : (!llvm.ptr) -> !llvm.ptr, i8
        %blen = arith.subi %len, %c8 : i64
        %x = func.call @send(%s16, %d16, %c0, %c0, %word, %body, %blen) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
        %sent = arith.cmpi eq, %x, %c0 : i64
        scf.if %sent {
          func.call @count(%c2) : (i64) -> ()
        }
      }
      %isrep = arith.cmpi eq, %type, %c0 : i64
      scf.if %isrep {
        %m4 = llvm.getelementptr %m[4] : (!llvm.ptr) -> !llvm.ptr, i8
        %id = llvm.call @be16_ld(%m4) : (!llvm.ptr) -> i64
        %m6 = llvm.getelementptr %m[6] : (!llvm.ptr) -> !llvm.ptr, i8
        %seq = llvm.call @be16_ld(%m6) : (!llvm.ptr) -> i64
        %body = llvm.getelementptr %m[8] : (!llvm.ptr) -> !llvm.ptr, i8
        %blen = arith.subi %len, %c8 : i64
        func.call @ping_reply(%id, %seq, %body, %blen) : (i64, i64, !llvm.ptr, i64) -> ()
      }
      %isun = arith.cmpi eq, %type, %c3 : i64
      %c11 = arith.constant 11 : i64
      %isex = arith.cmpi eq, %type, %c11 : i64
      %ispp = arith.cmpi eq, %type, %c12 : i64
      %e1 = arith.ori %isun, %isex : i1
      %iserr = arith.ori %e1, %ispp : i1
      scf.if %iserr {
        func.call @err_input(%m, %len, %type, %code) : (!llvm.ptr, i64, i64, i64) -> ()
      }
    } else {
      func.call @count(%c1) : (i64) -> ()
    }
    llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
    return
  }

  //===-- errors to transports ------------------------------------------===//

  // Largest RFC 1191 §7 plateau below len (68 at the bottom).
  func.func private @plateau_below(%len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c68 = arith.constant 68 : i64
    %g = llvm.mlir.addressof @plateaus : !llvm.ptr
    %r = scf.for %i = %c0 to %c10 step %c1 iter_args(%best = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %g[0, %i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<10 x i64>
      %v = llvm.load %p : !llvm.ptr -> i64
      %below = arith.cmpi ult, %v, %len : i64
      %none = arith.cmpi eq, %best, %c0 : i64
      %take = arith.andi %below, %none : i1
      %b = arith.select %take, %v, %best : i64
      scf.yield %b : i64
    }
    %z = arith.cmpi eq, %r, %c0 : i64
    %res = arith.select %z, %c68, %r : i64
    return %res : i64
  }

  // Destination Unreachable / Time Exceeded / Parameter Problem message m
  // (len bytes): checks the quote and hands the error to its transport.
  func.func private @err_input(%m: !llvm.ptr, %len: i64, %type: i64, %code: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c36 = arith.constant 36 : i64
    %false = arith.constant false
    // The quoted IPv4 header follows the 8-byte ICMP header.
    %q = llvm.getelementptr %m[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %room = arith.cmpi uge, %len, %c36 : i64
    %hl = scf.if %room -> (i64) {
      %b0 = llvm.load %q : !llvm.ptr -> i8
      %v = arith.extui %b0 : i8 to i64
      %ver = arith.shrui %v, %c4 : i64
      %ihl0 = arith.andi %v, %c15 : i64
      %ihl = arith.muli %ihl0, %c4 : i64
      %v4 = arith.cmpi eq, %ver, %c4 : i64
      %hmin = arith.cmpi uge, %ihl, %c20 : i64
      %need0 = arith.addi %ihl, %c16 : i64
      %fits = arith.cmpi ule, %need0, %len : i64
      %q6 = llvm.getelementptr %q[6] : (!llvm.ptr) -> !llvm.ptr, i8
      %fr = llvm.call @be16_ld(%q6) : (!llvm.ptr) -> i64
      %offm = arith.constant 8191 : i64
      %fo = arith.andi %fr, %offm : i64
      %first = arith.cmpi eq, %fo, %c0 : i64
      %a1 = arith.andi %v4, %hmin : i1
      %a2 = arith.andi %fits, %first : i1
      %ok = arith.andi %a1, %a2 : i1
      %x = arith.select %ok, %ihl, %c0 : i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %shape = arith.cmpi ne, %hl, %c0 : i64
    %la = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %ra = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %ours = scf.if %shape -> (i1) {
      %q12 = llvm.getelementptr %q[12] : (!llvm.ptr) -> !llvm.ptr, i8
      %qs = llvm.call @be32_ld(%q12) : (!llvm.ptr) -> i64
      %q16 = llvm.getelementptr %q[16] : (!llvm.ptr) -> !llvm.ptr, i8
      %qd = llvm.call @be32_ld(%q16) : (!llvm.ptr) -> i64
      llvm.call @ipa_set4(%la, %qs) : (!llvm.ptr, i64) -> ()
      llvm.call @ipa_set4(%ra, %qd) : (!llvm.ptr, i64) -> ()
      %loc = llvm.call @net_addr_is_local(%la) : (!llvm.ptr) -> i1
      scf.yield %loc : i1
    } else {
      scf.yield %false : i1
    }
    // errno and kind: Destination Unreachable codes 0-15 by table, Time
    // Exceeded EHOSTUNREACH, Parameter Problem EPROTO (both soft).
    %isun = arith.cmpi eq, %type, %c3 : i64
    %known = arith.cmpi ule, %code, %c15 : i64
    %unk = arith.andi %isun, %known : i1
    %notun = arith.cmpi ne, %type, %c3 : i64
    %classed = arith.ori %unk, %notun : i1
    %go = arith.andi %ours, %classed : i1
    scf.if %go {
      %cc = arith.minui %code, %c15 : i64
      %tg = llvm.mlir.addressof @unreach_err : !llvm.ptr
      %tp = llvm.getelementptr %tg[0, %cc] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<16 x i64>
      %ue = llvm.load %tp : !llvm.ptr -> i64
      %isex = arith.cmpi eq, %type, %c11 : i64
      %ehost = arith.constant 113 : i64
      %eproto = arith.constant 71 : i64
      %oe = arith.select %isex, %ehost, %eproto : i64
      %pe = arith.select %isun, %ue, %oe : i64
      %err = arith.subi %c0, %pe : i64
      %hard = arith.constant 9740 : i64
      %bit = arith.shli %c1, %cc : i64
      %hb = arith.andi %hard, %bit : i64
      %ishard0 = arith.cmpi ne, %hb, %c0 : i64
      %ishard = arith.andi %isun, %ishard0 : i1
      %fragn = arith.cmpi eq, %code, %c4 : i64
      %ismtu = arith.andi %isun, %fragn : i1
      %k1 = arith.select %ishard, %c1, %c0 : i64
      %kind = arith.select %ismtu, %c2, %k1 : i64
      // Next-hop MTU (RFC 1191 §4), or the plateau below the quoted
      // datagram's total length.
      %q2 = llvm.getelementptr %q[2] : (!llvm.ptr) -> !llvm.ptr, i8
      %qtot = llvm.call @be16_ld(%q2) : (!llvm.ptr) -> i64
      %m6 = llvm.getelementptr %m[6] : (!llvm.ptr) -> !llvm.ptr, i8
      %nh = llvm.call @be16_ld(%m6) : (!llvm.ptr) -> i64
      %nz = arith.cmpi ne, %nh, %c0 : i64
      %lt = arith.cmpi ult, %nh, %qtot : i64
      %sane = arith.andi %nz, %lt : i1
      %pl = func.call @plateau_below(%qtot) : (i64) -> i64
      %mtu0 = arith.select %sane, %nh, %pl : i64
      %mtu = arith.select %ismtu, %mtu0, %c0 : i64
      scf.if %ismtu {
        func.call @count(%c4) : (i64) -> ()
      }
      %proto = llvm.getelementptr %q[9] : (!llvm.ptr) -> !llvm.ptr, i8
      %pb = llvm.load %proto : !llvm.ptr -> i8
      %pv = arith.extui %pb : i8 to i64
      %l4o = arith.addi %c8, %hl : i64
      %l4 = llvm.getelementptr %m[%l4o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %l4len = arith.subi %len, %l4o : i64
      %r = func.call @icmp_err_deliver(%pv, %la, %ra, %l4, %l4len, %err, %kind, %mtu) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    } else {
      func.call @count(%c7) : (i64) -> ()
    }
    return
  }

  func.func @icmp_err_deliver(%proto: i64, %la: !llvm.ptr, %ra: !llvm.ptr, %l4: !llvm.ptr, %l4len: i64, %err: i64, %kind: i64, %mtu: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %enoent = arith.constant -2 : i64
    %istcp = arith.cmpi eq, %proto, %c6 : i64
    %isudp = arith.cmpi eq, %proto, %c17 : i64
    %ismtu = arith.cmpi eq, %kind, %c2 : i64
    %true = arith.constant true
    %nottcp = arith.xori %istcp, %true : i1
    %direct = arith.andi %ismtu, %nottcp : i1
    scf.if %direct {
      llvm.call @pmtu_update(%ra, %mtu) : (!llvm.ptr, i64) -> ()
    }
    %r = scf.if %istcp -> (i64) {
      %x = llvm.call @tcp_icmp_error(%la, %ra, %l4, %l4len, %err, %kind, %mtu) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      %y = scf.if %isudp -> (i64) {
        %x = llvm.call @udp_icmp_error(%la, %ra, %l4, %l4len, %err, %kind, %mtu) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %enoent : i64
      }
      scf.yield %y : i64
    }
    %ok = arith.cmpi eq, %r, %c0 : i64
    %k = arith.select %ok, %c6, %c7 : i64
    func.call @count(%k) : (i64) -> ()
    return %r : i64
  }

  // One token per error; 100 per second.
  func.func private @rate_ok() -> i1 {
    %c1 = arith.constant 1 : i64
    %sec = arith.constant 1000000000 : i64
    %max = arith.constant 100 : i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %s = arith.divui %now, %sec : i64
    %gs = llvm.mlir.addressof @rl_sec : !llvm.ptr
    %gc = llvm.mlir.addressof @rl_count : !llvm.ptr
    %cur = llvm.load %gs atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %new = arith.cmpi ne, %cur, %s : i64
    scf.if %new {
      %z = arith.constant 0 : i64
      llvm.store %z, %gc atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.store %s, %gs atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    }
    %n = llvm.atomicrmw add %gc, %c1 acq_rel : !llvm.ptr, i64
    %ok = arith.cmpi ult, %n, %max : i64
    return %ok : i1
  }

  func.func @icmp4_send_error(%pkt: !llvm.ptr, %type: i64, %code: i64, %info: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c28 = arith.constant 28 : i64
    %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
    %l3 = layout.load %pkt, @pkt::@l3_off : !llvm.ptr -> i64
    %l4 = layout.load %pkt, @pkt::@l4_off : !llvm.ptr -> i64
    %l4len = layout.load %pkt, @pkt::@l4_len : !llvm.ptr -> i64
    %proto = layout.load %pkt, @pkt::@proto : !llvm.ptr -> i64
    %flags = layout.load %pkt, @pkt::@flags : !llvm.ptr -> i64
    %h = llvm.getelementptr %f[%l3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    // Group destinations: L2 broadcast/multicast (bits 1, 2), L3 (bit 6).
    %gm = arith.constant 70 : i64
    %g = arith.andi %flags, %gm : i64
    %group = arith.cmpi ne, %g, %c0 : i64
    %h6 = llvm.getelementptr %h[6] : (!llvm.ptr) -> !llvm.ptr, i8
    %fr = llvm.call @be16_ld(%h6) : (!llvm.ptr) -> i64
    %offm = arith.constant 8191 : i64
    %fo = arith.andi %fr, %offm : i64
    %later = arith.cmpi ne, %fo, %c0 : i64
    %hs = llvm.getelementptr %h[12] : (!llvm.ptr) -> !llvm.ptr, i8
    %sa = llvm.call @be32_ld(%hs) : (!llvm.ptr) -> i64
    %s16 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    llvm.call @ipa_set4(%s16, %sa) : (!llvm.ptr, i64) -> ()
    %c28b = arith.constant 28 : i64
    %top = arith.shrui %sa, %c28b : i64
    %c14 = arith.constant 14 : i64
    %smc = arith.cmpi uge, %top, %c14 : i64
    %szero = arith.cmpi eq, %sa, %c0 : i64
    %slocal = llvm.call @net_addr_is_local(%s16) : (!llvm.ptr) -> i1
    // An ICMP error message itself (not echo / timestamp / info queries).
    %isicmp = arith.cmpi eq, %proto, %c1 : i64
    %hasl4 = arith.cmpi uge, %l4len, %c1 : i64
    %ic = arith.andi %isicmp, %hasl4 : i1
    %icmperr = scf.if %ic -> (i1) {
      %ip = llvm.getelementptr %f[%l4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %tb = llvm.load %ip : !llvm.ptr -> i8
      %t = arith.extui %tb : i8 to i64
      %e3 = arith.cmpi eq, %t, %c3 : i64
      %e4 = arith.constant 4 : i64
      %e4b = arith.cmpi eq, %t, %e4 : i64
      %e5 = arith.cmpi eq, %t, %c5 : i64
      %e11 = arith.constant 11 : i64
      %e11b = arith.cmpi eq, %t, %e11 : i64
      %e12 = arith.constant 12 : i64
      %e12b = arith.cmpi eq, %t, %e12 : i64
      %a1 = arith.ori %e3, %e4b : i1
      %a2 = arith.ori %e5, %e11b : i1
      %a3 = arith.ori %a1, %a2 : i1
      %a4 = arith.ori %a3, %e12b : i1
      scf.yield %a4 : i1
    } else {
      %false = arith.constant false
      scf.yield %false : i1
    }
    %n1 = arith.ori %group, %later : i1
    %n2 = arith.ori %smc, %szero : i1
    %n3 = arith.ori %n1, %n2 : i1
    %n4 = arith.ori %n3, %icmperr : i1
    %n5 = arith.ori %n4, %slocal : i1
    %true = arith.constant true
    %allowed = arith.xori %n5, %true : i1
    scf.if %allowed {
      %rok = func.call @rate_ok() : () -> i1
      scf.if %rok {
        // 576 - 20 (our header) - 8 (ICMP header).
        %room = arith.constant 548 : i64
        %blen = llvm.call @icmp_quote_len(%pkt, %room) : (!llvm.ptr, i64) -> i64
        %hd = llvm.getelementptr %h[16] : (!llvm.ptr) -> !llvm.ptr, i8
        %da = llvm.call @be32_ld(%hd) : (!llvm.ptr) -> i64
        %d16 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
        llvm.call @ipa_set4(%d16, %da) : (!llvm.ptr, i64) -> ()
        %x = func.call @send(%d16, %s16, %type, %code, %info, %h, %blen) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
        %sent = arith.cmpi eq, %x, %c0 : i64
        scf.if %sent {
          func.call @count(%c3) : (i64) -> ()
        }
      } else {
        func.call @count(%c5) : (i64) -> ()
      }
    }
    return
  }

  //===-- ping ----------------------------------------------------------===//

  // Completes the waiter for (id, seq): result = reply data length when it
  // equals the request data, else -EIO.  Slots not in use are skipped
  // without their lock; a used one is checked again under its own lock,
  // so replies to different pings never share a lock.
  func.func private @ping_reply(%id: i64, %seq: i64, %body: !llvm.ptr, %blen: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %np = layout.constant @ICMP4_PINGS
    %m1 = arith.constant -1 : i64
    %eio = arith.constant -5 : i64
    scf.for %i = %c0 to %np step %c1 : i64 {
      %sl = func.call @ping_slot(%i) : (i64) -> !llvm.ptr
      %up = layout.addr %sl, @icmp4_ping::@used : !llvm.ptr
      %u0 = llvm.load %up atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %busy = arith.cmpi ne, %u0, %c0 : i64
      scf.if %busy {
        %fl = func.call @plock(%sl) : (!llvm.ptr) -> i64
        %u = llvm.load %up atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %pid = layout.load %sl, @icmp4_ping::@id : !llvm.ptr -> i64
        %ps = layout.load %sl, @icmp4_ping::@seq : !llvm.ptr -> i64
        %res = layout.load %sl, @icmp4_ping::@result : !llvm.ptr -> i64
        %used = arith.cmpi ne, %u, %c0 : i64
        %e1 = arith.cmpi eq, %pid, %id : i64
        %e2 = arith.cmpi eq, %ps, %seq : i64
        %open = arith.cmpi eq, %res, %m1 : i64
        %a = arith.andi %used, %e1 : i1
        %b = arith.andi %e2, %open : i1
        %hit = arith.andi %a, %b : i1
        scf.if %hit {
          %d = layout.load %sl, @icmp4_ping::@data : !llvm.ptr -> !llvm.ptr
          %dl = layout.load %sl, @icmp4_ping::@len : !llvm.ptr -> i64
          %samelen = arith.cmpi eq, %dl, %blen : i64
          %same = scf.if %samelen -> (i1) {
            %cmp = llvm.call @memcmp(%d, %body, %blen) : (!llvm.ptr, !llvm.ptr, i64) -> i32
            %z = arith.constant 0 : i32
            %e = arith.cmpi eq, %cmp, %z : i32
            scf.yield %e : i1
          } else {
            %false = arith.constant false
            scf.yield %false : i1
          }
          %v = arith.select %same, %blen, %eio : i64
          layout.store %v, %sl, @icmp4_ping::@result : i64, !llvm.ptr
          // Woken under the slot's lock: the waiter releases its slot (and
          // its wait object) only under it.
          %wp = layout.load %sl, @icmp4_ping::@wait : !llvm.ptr -> !llvm.ptr
          work.wake %wp, %c1
        }
        func.call @punlock(%sl, %fl) : (!llvm.ptr, i64) -> ()
      }
    }
    return
  }

  func.func @icmp4_ping(%dst4: i64, %id: i64, %seq: i64, %data: !llvm.ptr, %len: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %np = layout.constant @ICMP4_PINGS
    %c16 = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %max = arith.constant 1400 : i64
    %ebusy = arith.constant -16 : i64
    %emsg = arith.constant -90 : i64
    %etime = arith.constant -110 : i64
    %toolong = arith.cmpi ugt, %len, %max : i64
    %r = scf.if %toolong -> (i64) {
      scf.yield %emsg : i64
    } else {
      %w = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
      llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
      // Claim the first free slot (CAS on @used), then fill it under its
      // lock.
      %slot = scf.while (%i = %c0) : (i64) -> i64 {
        %in = arith.cmpi slt, %i, %np : i64
        %taken = scf.if %in -> (i1) {
          %sl = func.call @ping_slot(%i) : (i64) -> !llvm.ptr
          %up = layout.addr %sl, @icmp4_ping::@used : !llvm.ptr
          %x = llvm.cmpxchg %up, %c0, %c1 acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
          %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
          %t = arith.constant true
          %lost = arith.xori %won, %t : i1
          scf.yield %lost : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%taken) %i : i64
      } do {
      ^bb0(%i1: i64):
        %i2 = arith.addi %i1, %c1 : i64
        scf.yield %i2 : i64
      }
      %got = arith.cmpi slt, %slot, %np : i64
      scf.if %got {
        %sl = func.call @ping_slot(%slot) : (i64) -> !llvm.ptr
        %fl = func.call @plock(%sl) : (!llvm.ptr) -> i64
        layout.store %id, %sl, @icmp4_ping::@id : i64, !llvm.ptr
        layout.store %seq, %sl, @icmp4_ping::@seq : i64, !llvm.ptr
        layout.store %data, %sl, @icmp4_ping::@data : !llvm.ptr, !llvm.ptr
        layout.store %len, %sl, @icmp4_ping::@len : i64, !llvm.ptr
        layout.store %m1, %sl, @icmp4_ping::@result : i64, !llvm.ptr
        layout.store %w, %sl, @icmp4_ping::@wait : !llvm.ptr, !llvm.ptr
        func.call @punlock(%sl, %fl) : (!llvm.ptr, i64) -> ()
      }
      %rr = scf.if %got -> (i64) {
        %sl = func.call @ping_slot(%slot) : (i64) -> !llvm.ptr
        %body = llvm.call @alloc(%len) : (i64) -> !llvm.ptr
        %u = llvm.call @memcpy(%body, %data, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %d16 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
        llvm.call @ipa_set4(%d16, %dst4) : (!llvm.ptr, i64) -> ()
        %idw = arith.shli %id, %c16 : i64
        %word = arith.ori %idw, %seq : i64
        %null = llvm.mlir.zero : !llvm.ptr
        %t0 = llvm.call @monotonic_ns() : () -> i64
        %e8 = arith.constant 8 : i64
        %s = func.call @send(%null, %d16, %e8, %c0, %word, %body, %len) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
        llvm.call @free(%body) : (!llvm.ptr) -> ()
        %sent = arith.cmpi eq, %s, %c0 : i64
        %deadline = arith.addi %t0, %timeout : i64
        %res = scf.if %sent -> (i64) {
          %v = scf.while : () -> i64 {
            %woke = llvm.call @net_timed_wait(%w, %deadline) : (!llvm.ptr, i64) -> i1
            %fl2 = func.call @plock(%sl) : (!llvm.ptr) -> i64
            %cur = layout.load %sl, @icmp4_ping::@result : !llvm.ptr -> i64
            func.call @punlock(%sl, %fl2) : (!llvm.ptr, i64) -> ()
            %open = arith.cmpi eq, %cur, %m1 : i64
            %now = llvm.call @monotonic_ns() : () -> i64
            %before = arith.cmpi slt, %now, %deadline : i64
            %again = arith.andi %open, %before : i1
            scf.if %again {
              llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
            }
            scf.condition(%again) %cur : i64
          } do {
          ^bb0(%x: i64):
            scf.yield
          }
          %timed = arith.cmpi eq, %v, %m1 : i64
          %t1 = llvm.call @monotonic_ns() : () -> i64
          %rtt = arith.subi %t1, %t0 : i64
          %okv = arith.cmpi sge, %v, %c0 : i64
          %r1 = arith.select %okv, %rtt, %v : i64
          %r2 = arith.select %timed, %etime, %r1 : i64
          scf.yield %r2 : i64
        } else {
          scf.yield %s : i64
        }
        // Closed (a late reply no longer matches), then free for a claim.
        %fl3 = func.call @plock(%sl) : (!llvm.ptr) -> i64
        %closed = arith.constant -2 : i64
        layout.store %closed, %sl, @icmp4_ping::@result : i64, !llvm.ptr
        %up = layout.addr %sl, @icmp4_ping::@used : !llvm.ptr
        llvm.store %c0, %up atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        func.call @punlock(%sl, %fl3) : (!llvm.ptr, i64) -> ()
        scf.yield %res : i64
      } else {
        scf.yield %ebusy : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }
}
