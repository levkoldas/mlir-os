// ARP for IPv4 over Ethernet (RFC 826; RFC 1122 §2.3.2.1-2.3.2.2).
//
// Cache: a seqtab (net/seqtab.mlir) of 512 slots (256 entries expected)
// keyed by the IPv4 address (host order), value = {MAC in the low 6 bytes
// of a u64, expiry}; entries expire 60 s after they were last confirmed
// and the one expiring first in a full probe window is replaced.
// arp_lookup runs for every transmitted IPv4 packet on every CPU: a
// seqtab read takes no lock and writes no shared line.  Following RFC 826's
// merge rule a received ARP packet updates the sender's entry when one
// exists or when the packet targets our address (then it is created);
// only a unicast sender is learned or answered: an IPv4 address that is
// not 0, class D/E or broadcast, and a MAC without the group bit (RFC
// 1812 §3.3.2).
//
// Resolution: arp_output sends a packet for a next hop with a cached MAC
// at once; otherwise the packet joins the next hop's pending entry (at
// most 3 packets, the oldest is dropped, RFC 1122 §2.3.2.2) and a
// broadcast request is sent when the entry is created.  The ARP task
// (batch class) re-sends the request every second; after 3 unanswered
// requests the entry and its packets are dropped.  16 pending entries at
// most (-ENOBUFS beyond).  When a reply (or any ARP packet whose sender is
// pending) arrives the queued packets are sent.  Requests for our address
// are answered.  Cache operations are O(1); pending lookups O(16).
//
// API:
//   arp_init()                       net_init
//   arp_input(pkt)                   ethertype 0x0806; consumes pkt
//   arp_output(pkt, nexthop4) -> 0|err   pkt frame starts at the IPv4
//                                     header; consumes pkt; next hop
//                                     0.0.0.0: -EHOSTUNREACH
//   arp_lookup(ip4, mac_out) -> 1 cached | 0
//   arp_request(ip4) -> 0|err        broadcast a request
//   arp_flush()                      the link went away (net_detach,
//                                     net/stack.mlir): the cache and the
//                                     pending entries are emptied, O(cache
//                                     entries + 16)
//   arp_stat(k): 0 requests sent, 1 replies sent, 2 packets queued,
//       3 packets dropped unresolved, 4 malformed
module {
  llvm.mlir.global internal @cache() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  llvm.mlir.global internal @pend_lock(0 : i32) {alignment = 8 : i64} : i32
  // 16 pending entries x 8 words: ip (0 = free), tries, last request ns,
  // count, pkt[3], spare.
  llvm.mlir.global internal @pend(dense<0> : tensor<128xi64>) {alignment = 8 : i64} : !llvm.array<128 x i64>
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
    %n = arith.constant 5 : i64
    %c = func.call @pcpu_ctr_once(%s, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    return %c : !llvm.ptr
  }
  llvm.mlir.global internal constant @bcast_mac(dense<-1> : tensor<6xi8>) : !llvm.array<6 x i8>
  llvm.func @seqtab_create(i64, i64) -> !llvm.ptr
  llvm.func @seqtab_get(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @seqtab_put(!llvm.ptr, i64, !llvm.ptr, i64, i1) -> i64
  llvm.func @seqtab_clear(!llvm.ptr)
  llvm.func @pkt_alloc() -> !llvm.ptr
  llvm.func @pkt_free(!llvm.ptr)
  llvm.func @pkt_frame(!llvm.ptr) -> !llvm.ptr
  llvm.func @pkt_len(!llvm.ptr) -> i64
  llvm.func @pkt_put(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @eth_output(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @net_mac(!llvm.ptr)
  llvm.func @net_addr4() -> i64
  llvm.func @be16_ld(!llvm.ptr) -> i64
  llvm.func @be32_ld(!llvm.ptr) -> i64
  llvm.func @be16_st(!llvm.ptr, i64)
  llvm.func @be32_st(!llvm.ptr, i64)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @monotonic_ns() -> i64
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1

  func.func private @count(%k: i64, %n: i64) {
    %g = func.call @stats_ctr() : () -> !llvm.ptr
    func.call @pcpu_ctr_add(%g, %k, %n) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func @arp_stat(%k: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %kk = arith.minui %k, %c4 : i64
    %g = func.call @stats_ctr() : () -> !llvm.ptr
    %v = func.call @pcpu_ctr_sum(%g, %kk) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }

  func.func private @cache_ptr() -> !llvm.ptr {
    %g = llvm.mlir.addressof @cache : !llvm.ptr
    %p = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @slot(%i: i64, %w: i64) -> !llvm.ptr {
    %c8 = arith.constant 8 : i64
    %g = llvm.mlir.addressof @pend : !llvm.ptr
    %b = arith.muli %i, %c8 : i64
    %o = arith.addi %b, %w : i64
    %p = llvm.getelementptr %g[0, %o] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<128 x i64>
    return %p : !llvm.ptr
  }
  func.func private @sget(%i: i64, %w: i64) -> i64 {
    %p = func.call @slot(%i, %w) : (i64, i64) -> !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @sset(%i: i64, %w: i64, %v: i64) {
    %p = func.call @slot(%i, %w) : (i64, i64) -> !llvm.ptr
    llvm.store %v, %p : i64, !llvm.ptr
    return
  }

  func.func private @plock() -> i64 {
    %lk = llvm.mlir.addressof @pend_lock : !llvm.ptr
    %fl = native.irq_save
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    return %fl : i64
  }
  func.func private @punlock(%fl: i64) {
    %lk = llvm.mlir.addressof @pend_lock : !llvm.ptr
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return
  }

  func.func @arp_lookup(%ip: i64, %mac: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c = func.call @cache_ptr() : () -> !llvm.ptr
    %v = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %ready = llvm.icmp "ne" %c, %null : !llvm.ptr
    %f = scf.if %ready -> (i1) {
      %x = llvm.call @seqtab_get(%c, %ip, %v) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      scf.yield %x : i1
    } else {
      scf.yield %ready : i1
    }
    %hit = scf.if %f -> (i1) {
      %ep = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %exp = llvm.load %ep {alignment = 8 : i64} : !llvm.ptr -> i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %live = arith.cmpi sgt, %exp, %now : i64
      scf.yield %live : i1
    } else {
      scf.yield %f : i1
    }
    scf.if %hit {
      %u = llvm.call @memcpy(%mac, %v, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    %r = arith.extui %hit : i1 to i64
    return %r : i64
  }

  func.func private @cache_put(%ip: i64, %mac: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %ttl = arith.constant 60000000000 : i64
    %c0 = arith.constant 0 : i64
    %c = func.call @cache_ptr() : () -> !llvm.ptr
    %v = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    llvm.store %c0, %v : i64, !llvm.ptr
    %u = llvm.call @memcpy(%v, %mac, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    %exp = arith.addi %now, %ttl : i64
    %ep = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %exp, %ep {alignment = 8 : i64} : i64, !llvm.ptr
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %ready = llvm.icmp "ne" %c, %null : !llvm.ptr
    scf.if %ready {
      %r = llvm.call @seqtab_put(%c, %ip, %v, %exp, %true) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> i64
    }
    return
  }

  // Builds and sends an ARP packet: op, target MAC (also the Ethernet
  // destination unless broadcast), target IP.
  func.func private @send(%op: i64, %tmac: !llvm.ptr, %tip: i64, %edst: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c14 = arith.constant 14 : i64
    %c18 = arith.constant 18 : i64
    %c24 = arith.constant 24 : i64
    %c46 = arith.constant 46 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %p = llvm.call @pkt_alloc() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %p, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enomem : i64
    } else {
      // 28-byte ARP body padded to the 46-byte Ethernet minimum.
      %a = llvm.call @pkt_put(%p, %c46) : (!llvm.ptr, i64) -> !llvm.ptr
      %z = arith.constant 0 : i8
      %u = llvm.call @memset(%a, %z, %c46) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      llvm.call @be16_st(%a, %c1) : (!llvm.ptr, i64) -> ()
      %a2 = llvm.getelementptr %a[2] : (!llvm.ptr) -> !llvm.ptr, i8
      %ipv4 = arith.constant 2048 : i64
      llvm.call @be16_st(%a2, %ipv4) : (!llvm.ptr, i64) -> ()
      %a4 = llvm.getelementptr %a[4] : (!llvm.ptr) -> !llvm.ptr, i8
      %six = arith.constant 6 : i8
      llvm.store %six, %a4 : i8, !llvm.ptr
      %a5 = llvm.getelementptr %a[5] : (!llvm.ptr) -> !llvm.ptr, i8
      %four = arith.constant 4 : i8
      llvm.store %four, %a5 : i8, !llvm.ptr
      %a6 = llvm.getelementptr %a[6] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be16_st(%a6, %op) : (!llvm.ptr, i64) -> ()
      %sha = llvm.getelementptr %a[8] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @net_mac(%sha) : (!llvm.ptr) -> ()
      %spa = llvm.getelementptr %a[14] : (!llvm.ptr) -> !llvm.ptr, i8
      %me = llvm.call @net_addr4() : () -> i64
      llvm.call @be32_st(%spa, %me) : (!llvm.ptr, i64) -> ()
      %tha = llvm.getelementptr %a[18] : (!llvm.ptr) -> !llvm.ptr, i8
      %u2 = llvm.call @memcpy(%tha, %tmac, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %tpa = llvm.getelementptr %a[24] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be32_st(%tpa, %tip) : (!llvm.ptr, i64) -> ()
      %et = arith.constant 2054 : i64
      %x = llvm.call @eth_output(%p, %edst, %et) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @arp_request(%ip: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zero = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %zero : i64, !llvm.ptr
    %b = llvm.mlir.addressof @bcast_mac : !llvm.ptr
    %r = func.call @send(%c1, %zero, %ip, %b) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    func.call @count(%c0, %c1) : (i64, i64) -> ()
    return %r : i64
  }

  // Index of the pending entry for ip, or -1 (lock held).
  func.func private @pend_find(%ip: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %r = scf.for %i = %c0 to %c16 step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %v = func.call @sget(%i, %c0) : (i64, i64) -> i64
      %eq = arith.cmpi eq, %v, %ip : i64
      %n = arith.select %eq, %i, %f : i64
      scf.yield %n : i64
    }
    return %r : i64
  }

  // Sends every packet queued for ip to mac.
  func.func private @flush(%ip: i64, %mac: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %held = llvm.alloca %c3 x !llvm.ptr : (i64) -> !llvm.ptr
    %fl = func.call @plock() : () -> i64
    %i = func.call @pend_find(%ip) : (i64) -> i64
    %found = arith.cmpi sge, %i, %c0 : i64
    %n = scf.if %found -> (i64) {
      %cnt = func.call @sget(%i, %c3) : (i64, i64) -> i64
      scf.for %k = %c0 to %cnt step %c1 : i64 {
        %w = arith.addi %k, %c4 : i64
        %pv = func.call @sget(%i, %w) : (i64, i64) -> i64
        %p = llvm.inttoptr %pv : i64 to !llvm.ptr
        %hp = llvm.getelementptr %held[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %p, %hp : !llvm.ptr, !llvm.ptr
      }
      func.call @sset(%i, %c0, %c0) : (i64, i64, i64) -> ()
      func.call @sset(%i, %c3, %c0) : (i64, i64, i64) -> ()
      scf.yield %cnt : i64
    } else {
      scf.yield %c0 : i64
    }
    func.call @punlock(%fl) : (i64) -> ()
    %et = arith.constant 2048 : i64
    scf.for %k = %c0 to %n step %c1 : i64 {
      %hp = llvm.getelementptr %held[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %p = llvm.load %hp : !llvm.ptr -> !llvm.ptr
      %x = llvm.call @eth_output(%p, %mac, %et) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    }
    return
  }

  func.func @arp_input(%pkt: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c14 = arith.constant 14 : i64
    %c42 = arith.constant 42 : i64
    %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
    %len = llvm.call @pkt_len(%pkt) : (!llvm.ptr) -> i64
    %a = llvm.getelementptr %f[%c14] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %long = arith.cmpi uge, %len, %c42 : i64
    %ok = scf.if %long -> (i1) {
      %ht = llvm.call @be16_ld(%a) : (!llvm.ptr) -> i64
      %a2 = llvm.getelementptr %a[2] : (!llvm.ptr) -> !llvm.ptr, i8
      %pt = llvm.call @be16_ld(%a2) : (!llvm.ptr) -> i64
      %a4 = llvm.getelementptr %a[4] : (!llvm.ptr) -> !llvm.ptr, i8
      %hl = llvm.call @be16_ld(%a4) : (!llvm.ptr) -> i64
      %e1 = arith.cmpi eq, %ht, %c1 : i64
      %ipv4 = arith.constant 2048 : i64
      %e2 = arith.cmpi eq, %pt, %ipv4 : i64
      // hlen 6, plen 4.
      %hlp = arith.constant 1540 : i64
      %e3 = arith.cmpi eq, %hl, %hlp : i64
      %e12 = arith.andi %e1, %e2 : i1
      %e = arith.andi %e12, %e3 : i1
      scf.yield %e : i1
    } else {
      %false = arith.constant false
      scf.yield %false : i1
    }
    scf.if %ok {
      %a6 = llvm.getelementptr %a[6] : (!llvm.ptr) -> !llvm.ptr, i8
      %op = llvm.call @be16_ld(%a6) : (!llvm.ptr) -> i64
      %sha = llvm.getelementptr %a[8] : (!llvm.ptr) -> !llvm.ptr, i8
      %spap = llvm.getelementptr %a[14] : (!llvm.ptr) -> !llvm.ptr, i8
      %spa = llvm.call @be32_ld(%spap) : (!llvm.ptr) -> i64
      %tpap = llvm.getelementptr %a[24] : (!llvm.ptr) -> !llvm.ptr, i8
      %tpa = llvm.call @be32_ld(%tpap) : (!llvm.ptr) -> i64
      %me = llvm.call @net_addr4() : () -> i64
      %configured = arith.cmpi ne, %me, %c0 : i64
      %forme0 = arith.cmpi eq, %tpa, %me : i64
      %forme = arith.andi %forme0, %configured : i1
      // A sender to learn: a unicast IPv4 address (not 0, class D/E or
      // broadcast) with a unicast MAC (group bit clear; RFC 1812 §3.3.2).
      %c24 = arith.constant 24 : i64
      %c224 = arith.constant 224 : i64
      %stop = arith.shrui %spa, %c24 : i64
      %suni = arith.cmpi ult, %stop, %c224 : i64
      %snz = arith.cmpi ne, %spa, %c0 : i64
      %sh0 = llvm.load %sha : !llvm.ptr -> i8
      %g1 = arith.constant 1 : i8
      %z8 = arith.constant 0 : i8
      %grp = arith.andi %sh0, %g1 : i8
      %muni = arith.cmpi eq, %grp, %z8 : i8
      %hs0 = arith.andi %suni, %snz : i1
      %hassender = arith.andi %hs0, %muni : i1
      %tmp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %known0 = func.call @arp_lookup(%spa, %tmp) : (i64, !llvm.ptr) -> i64
      %known = arith.cmpi eq, %known0, %c1 : i64
      %fl = func.call @plock() : () -> i64
      %pi = func.call @pend_find(%spa) : (i64) -> i64
      func.call @punlock(%fl) : (i64) -> ()
      %pending = arith.cmpi sge, %pi, %c0 : i64
      %merge0 = arith.ori %known, %forme : i1
      %merge1 = arith.ori %merge0, %pending : i1
      %merge = arith.andi %merge1, %hassender : i1
      scf.if %merge {
        func.call @cache_put(%spa, %sha) : (i64, !llvm.ptr) -> ()
        func.call @flush(%spa, %sha) : (i64, !llvm.ptr) -> ()
      }
      %req = arith.cmpi eq, %op, %c1 : i64
      %answer0 = arith.andi %req, %forme : i1
      %answer = arith.andi %answer0, %muni : i1
      scf.if %answer {
        %r = func.call @send(%c2, %sha, %spa, %sha) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        func.call @count(%c1, %c1) : (i64, i64) -> ()
      }
    } else {
      func.call @count(%c4, %c1) : (i64, i64) -> ()
    }
    llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
    return
  }

  func.func @arp_output(%pkt: !llvm.ptr, %nh: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %enobufs = arith.constant -105 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %mac = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    // 0.0.0.0 cannot be resolved (and is the free pending entries' key).
    %nonh = arith.cmpi eq, %nh, %c0 : i64
    %r = scf.if %nonh -> (i64) {
      llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
      func.call @count(%c3, %c1) : (i64, i64) -> ()
      %ehost = arith.constant -113 : i64
      scf.yield %ehost : i64
    } else {
    %hit = func.call @arp_lookup(%nh, %mac) : (i64, !llvm.ptr) -> i64
    %cached = arith.cmpi eq, %hit, %c1 : i64
    %r1 = scf.if %cached -> (i64) {
      %et = arith.constant 2048 : i64
      %x = llvm.call @eth_output(%pkt, %mac, %et) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      %now = llvm.call @monotonic_ns() : () -> i64
      %fl = func.call @plock() : () -> i64
      %i0 = func.call @pend_find(%nh) : (i64) -> i64
      %have = arith.cmpi sge, %i0, %c0 : i64
      // -> (entry, created, packet dropped to make room)
      %i, %created = scf.if %have -> (i64, i1) {
        %false = arith.constant false
        scf.yield %i0, %false : i64, i1
      } else {
        %free = func.call @pend_find(%c0) : (i64) -> i64
        %ok = arith.cmpi sge, %free, %c0 : i64
        scf.if %ok {
          func.call @sset(%free, %c0, %nh) : (i64, i64, i64) -> ()
          func.call @sset(%free, %c1, %c1) : (i64, i64, i64) -> ()
          func.call @sset(%free, %c2, %now) : (i64, i64, i64) -> ()
          func.call @sset(%free, %c3, %c0) : (i64, i64, i64) -> ()
        }
        scf.yield %free, %ok : i64, i1
      }
      %room = arith.cmpi sge, %i, %c0 : i64
      %old = scf.if %room -> (!llvm.ptr) {
        %cnt = func.call @sget(%i, %c3) : (i64, i64) -> i64
        %full = arith.cmpi eq, %cnt, %c3 : i64
        %drop = scf.if %full -> (!llvm.ptr) {
          // Drop the oldest: shift the queue down by one.
          %p0 = func.call @sget(%i, %c4) : (i64, i64) -> i64
          %p1 = func.call @sget(%i, %c5) : (i64, i64) -> i64
          %c6w = arith.constant 6 : i64
          %p2 = func.call @sget(%i, %c6w) : (i64, i64) -> i64
          func.call @sset(%i, %c4, %p1) : (i64, i64, i64) -> ()
          func.call @sset(%i, %c5, %p2) : (i64, i64, i64) -> ()
          %pv = llvm.ptrtoint %pkt : !llvm.ptr to i64
          func.call @sset(%i, %c6w, %pv) : (i64, i64, i64) -> ()
          %o = llvm.inttoptr %p0 : i64 to !llvm.ptr
          scf.yield %o : !llvm.ptr
        } else {
          %w = arith.addi %cnt, %c4 : i64
          %pv = llvm.ptrtoint %pkt : !llvm.ptr to i64
          func.call @sset(%i, %w, %pv) : (i64, i64, i64) -> ()
          %n1 = arith.addi %cnt, %c1 : i64
          func.call @sset(%i, %c3, %n1) : (i64, i64, i64) -> ()
          scf.yield %null : !llvm.ptr
        }
        scf.yield %drop : !llvm.ptr
      } else {
        scf.yield %pkt : !llvm.ptr
      }
      func.call @punlock(%fl) : (i64) -> ()
      %dropped = llvm.icmp "ne" %old, %null : !llvm.ptr
      scf.if %dropped {
        llvm.call @pkt_free(%old) : (!llvm.ptr) -> ()
        func.call @count(%c3, %c1) : (i64, i64) -> ()
      }
      scf.if %room {
        func.call @count(%c2, %c1) : (i64, i64) -> ()
      }
      scf.if %created {
        %q = func.call @arp_request(%nh) : (i64) -> i64
      }
      %rr = arith.select %room, %c0, %enobufs : i64
      scf.yield %rr : i64
    }
    scf.yield %r1 : i64
    }
    return %r : i64
  }

  // Re-sends requests for pending entries once a second; drops an entry
  // after 3 requests.
  func.func private @arp_task(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %second = arith.constant 1000000000 : i64
    %true = arith.constant true
    %ips = llvm.alloca %c16 x i64 : (i64) -> !llvm.ptr
    %dead = llvm.alloca %c16 x !llvm.array<3 x i64> : (i64) -> !llvm.ptr
    scf.while : () -> () {
      scf.condition(%true)
    } do {
      %s = llvm.call @sleep_ns(%second) : (i64) -> i1
      %now = llvm.call @monotonic_ns() : () -> i64
      %fl = func.call @plock() : () -> i64
      // Collect the addresses to re-request and the packets to drop.
      %nreq, %ndead = scf.for %i = %c0 to %c16 step %c1 iter_args(%nr = %c0, %nd = %c0) -> (i64, i64) : i64 {
        %ip = func.call @sget(%i, %c0) : (i64, i64) -> i64
        %used = arith.cmpi ne, %ip, %c0 : i64
        %last = func.call @sget(%i, %c2) : (i64, i64) -> i64
        %age = arith.subi %now, %last : i64
        %due = arith.cmpi sge, %age, %second : i64
        %act = arith.andi %used, %due : i1
        %res:2 = scf.if %act -> (i64, i64) {
          %tries = func.call @sget(%i, %c1) : (i64, i64) -> i64
          %give = arith.cmpi uge, %tries, %c3 : i64
          %r2:2 = scf.if %give -> (i64, i64) {
            %cnt = func.call @sget(%i, %c3) : (i64, i64) -> i64
            scf.for %k = %c0 to %c3 step %c1 : i64 {
              %w = arith.addi %k, %c4 : i64
              %pv = func.call @sget(%i, %w) : (i64, i64) -> i64
              %live = arith.cmpi slt, %k, %cnt : i64
              %v = arith.select %live, %pv, %c0 : i64
              %slot = llvm.getelementptr %dead[%nd, %k] : (!llvm.ptr, i64, i64) -> !llvm.ptr, !llvm.array<3 x i64>
              llvm.store %v, %slot : i64, !llvm.ptr
            }
            func.call @sset(%i, %c0, %c0) : (i64, i64, i64) -> ()
            func.call @sset(%i, %c3, %c0) : (i64, i64, i64) -> ()
            %nd1 = arith.addi %nd, %c1 : i64
            scf.yield %nr, %nd1 : i64, i64
          } else {
            %t1 = arith.addi %tries, %c1 : i64
            func.call @sset(%i, %c1, %t1) : (i64, i64, i64) -> ()
            func.call @sset(%i, %c2, %now) : (i64, i64, i64) -> ()
            %slot = llvm.getelementptr %ips[%nr] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %ip, %slot : i64, !llvm.ptr
            %nr1 = arith.addi %nr, %c1 : i64
            scf.yield %nr1, %nd : i64, i64
          }
          scf.yield %r2#0, %r2#1 : i64, i64
        } else {
          scf.yield %nr, %nd : i64, i64
        }
        scf.yield %res#0, %res#1 : i64, i64
      }
      func.call @punlock(%fl) : (i64) -> ()
      scf.for %k = %c0 to %nreq step %c1 : i64 {
        %slot = llvm.getelementptr %ips[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %ip = llvm.load %slot : !llvm.ptr -> i64
        %x = func.call @arp_request(%ip) : (i64) -> i64
      }
      scf.for %d = %c0 to %ndead step %c1 : i64 {
        scf.for %k = %c0 to %c3 step %c1 : i64 {
          %slot = llvm.getelementptr %dead[%d, %k] : (!llvm.ptr, i64, i64) -> !llvm.ptr, !llvm.array<3 x i64>
          %pv = llvm.load %slot : !llvm.ptr -> i64
          %live = arith.cmpi ne, %pv, %c0 : i64
          scf.if %live {
            %p = llvm.inttoptr %pv : i64 to !llvm.ptr
            llvm.call @pkt_free(%p) : (!llvm.ptr) -> ()
            func.call @count(%c3, %c1) : (i64, i64) -> ()
          }
        }
      }
      scf.yield
    }
    return %c0 : i64
  }

  func.func @arp_init() {
    %c2 = arith.constant 2 : i64
    %c512 = arith.constant 512 : i64
    %c = llvm.call @seqtab_create(%c512, %c2) : (i64, i64) -> !llvm.ptr
    %g = llvm.mlir.addressof @cache : !llvm.ptr
    llvm.store %c, %g atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %t = work.spawn @arp_task(%null) batch
    return
  }

  // The link went away: every cached mapping and pending resolution is
  // dropped (their queued packets freed and counted as unresolved).
  func.func @arp_flush() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %dead = llvm.alloca %c16 x !llvm.array<3 x i64> : (i64) -> !llvm.ptr
    %fl = func.call @plock() : () -> i64
    scf.for %i = %c0 to %c16 step %c1 : i64 {
      %ip = func.call @sget(%i, %c0) : (i64, i64) -> i64
      %used = arith.cmpi ne, %ip, %c0 : i64
      %cnt = func.call @sget(%i, %c3) : (i64, i64) -> i64
      scf.for %k = %c0 to %c3 step %c1 : i64 {
        %w = arith.addi %k, %c4 : i64
        %pv = func.call @sget(%i, %w) : (i64, i64) -> i64
        %held = arith.cmpi slt, %k, %cnt : i64
        %live = arith.andi %used, %held : i1
        %v = arith.select %live, %pv, %c0 : i64
        %slot = llvm.getelementptr %dead[%i, %k] : (!llvm.ptr, i64, i64) -> !llvm.ptr, !llvm.array<3 x i64>
        llvm.store %v, %slot : i64, !llvm.ptr
      }
      func.call @sset(%i, %c0, %c0) : (i64, i64, i64) -> ()
      func.call @sset(%i, %c3, %c0) : (i64, i64, i64) -> ()
    }
    func.call @punlock(%fl) : (i64) -> ()
    scf.for %d = %c0 to %c16 step %c1 : i64 {
      scf.for %k = %c0 to %c3 step %c1 : i64 {
        %slot = llvm.getelementptr %dead[%d, %k] : (!llvm.ptr, i64, i64) -> !llvm.ptr, !llvm.array<3 x i64>
        %pv = llvm.load %slot : !llvm.ptr -> i64
        %live = arith.cmpi ne, %pv, %c0 : i64
        scf.if %live {
          %p = llvm.inttoptr %pv : i64 to !llvm.ptr
          llvm.call @pkt_free(%p) : (!llvm.ptr) -> ()
          func.call @count(%c3, %c1) : (i64, i64) -> ()
        }
      }
    }
    %c = func.call @cache_ptr() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %c, %null : !llvm.ptr
    scf.if %has {
      llvm.call @seqtab_clear(%c) : (!llvm.ptr) -> ()
    }
    return
  }
}
