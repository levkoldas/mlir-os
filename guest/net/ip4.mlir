// IPv4 (RFC 791, RFC 1122 §3.2-3.3) and the fragment reassembly engine
// shared with IPv6.
//
// Input: version 4, IHL >= 5 and within the frame, total length within the
// frame (the frame is trimmed to it), header checksum (RFC 1071) correct,
// source not broadcast/multicast.  Accepted destinations: our addresses,
// 255.255.255.255, our subnet broadcast, multicast groups we joined
// (224.0.0.0/4 with net/igmp.mlir mc_joined: 224.0.0.1 and the groups
// applications joined; others are dropped as not for us), and any other
// destination while no address is configured (DHCP, RFC 2131 §4.1).
// Broadcast/multicast destinations set pkt flag bit 6.  Options are carried
// (the L4 header starts after IHL * 4 bytes) but not interpreted.
//
// Output: ip4_output(pkt, src, dst, proto, csum_off) with the frame at the
// L4 header: the route (net/route.mlir) gives next hop and source (an
// explicit non-unspecified src wins); 255.255.255.255 and multicast
// destinations are on-link.  The L4 checksum is filled (offloaded when the
// datagram is not fragmented), a 20-byte header (TTL 64, 1 to a multicast
// group as RFC 1112 §6.1 defaults; Identification per RFC 6864: an
// atomic datagram (DF set: never fragmented, which covers every TCP
// segment) carries 0 and touches no shared state (RFC 6864 §4.1: its ID
// has no meaning; a GSO packet's segments get 0, 1, ...), any other
// datagram reserves ids from ip_ident; TOS = the ECN
// codepoint from pkt flags bits 8-9 with DSCP 0, RFC 3168 §5; DF set when
// pkt flag bit 10 asks for it, and such a datagram longer than the path MTU
// fails with -EMSGSIZE; a TCP segment is also reported to TCP as a local
// Fragmentation Needed, net/icmp4.mlir icmp_err_deliver) is prepended, and other datagrams longer than the
// path MTU that are not GSO packets (TCP segmentation offload, pkt +120)
// are fragmented into payload pieces of floor((mtu - 20) / 8) * 8 bytes
// (RFC 791 §2.3).  Headers start from the templates `r0-gen tables`
// emits (@IP4_HDR_T, and @IP4_RA_HDR_T for ip4_output_ctl); the header
// checksum is the template's precomputed one's-complement sum plus the
// variable fields' 16-bit words, folded, so no pass over the header is
// made.  Link layer: broadcast MAC for broadcasts, 01:00:5e +
// low 23 bits for multicast (RFC 1112 §6.4), our own address loops back
// into net_input, everything else goes through ARP.
//
// Reassembly (ipfrag_input, RFC 791 §3.2 / RFC 815 / RFC 8200 §4.5): the
// datagrams in progress are split over IPFRAG_SHARDS = 8 shards by a hash
// of their key, each shard with its own lock (on its own cache line) and
// IPFRAG_WAYS = 2 entries, so fragments of different datagrams arriving on
// different receive CPUs do not serialise on one lock (as Linux's
// per-bucket inet_frag hash locks); at most 16 datagrams in progress
// (2 per shard), each keeping its fragments' own buffers in
// offset order (at most 64 fragments) and a bitmap of received 8-byte
// blocks.  Keyed by (family, id, source, destination[, protocol]).  Any
// overlap between fragments discards the datagram, for both families (RFC
// 5722 for IPv6, applied to IPv4 as well).  A datagram is complete when
// its length is known (last fragment), the first fragment arrived and
// every block is present; it is then delivered as a fragment chain
// (net/netdrv.mlir): the first fragment's buffer with the headers, the
// others as pieces, no payload copied (spec §10.3); a protocol that does
// not take chains gets one linear copy at delivery (ip_deliver).
// Incomplete datagrams are discarded 30 s (IPv4) / 60 s (IPv6) after their
// first fragment by a per-shard expiry timer (at the latest twice that
// late), whether or not more fragments arrive.  Cost per fragment: O(fragments held) to insert it in
// order plus O(fragment / 8) bitmap bits; O(fragments) to assemble.
//
// API:
//   ip4_input(pkt)                   ethertype 0x0800; consumes pkt
//   ipfrag_init()                    net_init: the reassembly expiry timers
//   ip4_output(pkt, src16|null, dst16, proto, csum_off) -> 0|err
//   ip4_mcast_mac(group4, out6)      Ethernet MAC of an IPv4 group
//   ip4_output_ctl(pkt, dst16, proto) -> 0|err   link-local control
//       datagram (IGMP, RFC 3376 §4 / RFC 2236 §2): the frame (the whole
//       message, its checksum filled) gets a 24-byte header with TOS 0xc0,
//       TTL 1 and the Router Alert option (RFC 2113), from the primary
//       address or 0.0.0.0 before one is configured; consumes pkt
//   ipfrag_input(pkt, v6, id, off, more, hdr_len, unfrag_len, nh_off,
//       nexthdr) -> reassembled pkt|null   consumes pkt; hdr_len = bytes
//       from the IP header start to the fragment payload, unfrag_len = the
//       unfragmentable part (IPv4: the header; IPv6: hdr_len - 8), nh_off
//       = offset from the IP header of the byte that becomes `nexthdr`
//       (IPv6: the Next Header byte that held 44); the result is
//       Ethernet + unfragmentable part + payload with lengths fixed (IPv4:
//       total length, fragment field and checksum), flag bit 4 set, as a
//       fragment chain
//   ip4_stat(k): 0 received, 1 bad header, 2 not for us, 3 reassembled,
//       4 fragments discarded, 5 sent, 6 fragments sent, 7 no route,
//       8 dropped for carrying IP options other than Router Alert
//
// Options (RFC 791 §3.1): a header longer than 20 bytes is accepted only
// when its options are End of List, No Operation and Router Alert (type
// 148, length 4, RFC 2113 / RFC 6398); anything else is dropped and counted
// in stat 8.  Cost: O(header length).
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
    %n = arith.constant 9 : i64
    %c = func.call @pcpu_ctr_once(%s, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    return %c : !llvm.ptr
  }
  // Identification counters (ip_ident): IP_IDENTS counters, each on its
  // own word, and the SipHash key choosing one per destination.
  llvm.mlir.global internal @idents() {alignment = 64 : i64} : !llvm.array<2048 x i64> {
    %z = llvm.mlir.zero : !llvm.array<2048 x i64>
    llvm.return %z : !llvm.array<2048 x i64>
  }
  llvm.mlir.global internal @ident_key(dense<0> : tensor<2xi64>) {alignment = 8 : i64} : !llvm.array<2 x i64>
  llvm.func @rng_bytes(!llvm.ptr, i64)
  llvm.func @siphash(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @mix64(i64) -> i64
  // IPFRAG_SHARDS reassembly locks, one per 64-byte line.
  llvm.mlir.global internal @fr_locks() {alignment = 64 : i64} : !llvm.array<512 x i8> {
    %z = llvm.mlir.zero : !llvm.array<512 x i8>
    llvm.return %z : !llvm.array<512 x i8>
  }
  // 8 reassembly entries x 20 words (see `ent`).
  llvm.mlir.global internal @frags(dense<0> : tensor<320xi64>) {alignment = 8 : i64} : !llvm.array<320 x i64>
  // IPFRAG_SHARDS expiry timers (@timer, 48 bytes each) and the deadline
  // each is armed for (0: not armed), under the shard locks.
  llvm.mlir.global internal @fr_timers(dense<0> : tensor<48xi64>) {alignment = 8 : i64} : !llvm.array<48 x i64>
  llvm.mlir.global internal @fr_due(dense<0> : tensor<8xi64>) {alignment = 8 : i64} : !llvm.array<8 x i64>
  llvm.mlir.global internal constant @bcast_mac(dense<-1> : tensor<6xi8>) : !llvm.array<6 x i8>
  // Header templates and their precomputed RFC 1071 sums (`r0-gen tables`).
  llvm.mlir.global external constant @IP4_HDR_T() : !llvm.array<20 x i8>
  llvm.mlir.global external constant @IP4_HDR_SUM() : i64
  llvm.mlir.global external constant @IP4_RA_HDR_T() : !llvm.array<24 x i8>
  llvm.mlir.global external constant @IP4_RA_HDR_SUM() : i64
  llvm.func @pkt_linearize(!llvm.ptr) -> i64
  llvm.func @pkt_alloc_cap(i64) -> !llvm.ptr
  llvm.func @pkt_free(!llvm.ptr)
  llvm.func @pkt_pullup(!llvm.ptr) -> !llvm.ptr
  llvm.func @pkt_trim(!llvm.ptr, i64)
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @pkt_frame(!llvm.ptr) -> !llvm.ptr
  llvm.func @pkt_len(!llvm.ptr) -> i64
  llvm.func @pkt_push(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @pkt_put(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @net_input(!llvm.ptr)
  llvm.func @net_mac(!llvm.ptr)
  llvm.func @eth_output(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @arp_output(!llvm.ptr, i64) -> i64
  llvm.func @ip_deliver(!llvm.ptr)
  llvm.func @l4_csum_fill(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i1)
  llvm.func @inet_csum_add(i64, !llvm.ptr, i64) -> i64
  llvm.func @inet_csum_fold(i64) -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @ipa_get4(!llvm.ptr) -> i64
  llvm.func @ipa_copy(!llvm.ptr, !llvm.ptr)
  llvm.func @ipa_eq(!llvm.ptr, !llvm.ptr) -> i1
  llvm.func @ipa_is_unspec(!llvm.ptr) -> i1
  llvm.func @net_addr_class(!llvm.ptr) -> i64
  llvm.func @net_src_for(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @route_lookup(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @pmtu_get(!llvm.ptr) -> i64
  llvm.func @mc_joined(!llvm.ptr) -> i1
  llvm.func @icmp_err_deliver(i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @be16_ld(!llvm.ptr) -> i64
  llvm.func @be32_ld(!llvm.ptr) -> i64
  llvm.func @be16_st(!llvm.ptr, i64)
  llvm.func @be32_st(!llvm.ptr, i64)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)

  func.func private @count(%k: i64) {
    %c1 = arith.constant 1 : i64
    %g = func.call @stats_ctr() : () -> !llvm.ptr
    func.call @pcpu_ctr_add(%g, %k, %c1) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func @ip4_stat(%k: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %kk = arith.minui %k, %c8 : i64
    %g = func.call @stats_ctr() : () -> !llvm.ptr
    %v = func.call @pcpu_ctr_sum(%g, %kk) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }

  // True when the options in h[20, hl) are only EOL, NOP and Router Alert.
  func.func private @opts_ok(%h: !llvm.ptr, %hl: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c20 = arith.constant 20 : i64
    %c148 = arith.constant 148 : i64
    // state: 0 scanning, 1 accepted, 2 rejected.
    %r:2 = scf.while (%i = %c20, %st = %c0) : (i64, i64) -> (i64, i64) {
      %scan = arith.cmpi eq, %st, %c0 : i64
      scf.condition(%scan) %i, %st : i64, i64
    } do {
    ^bb0(%i: i64, %st: i64):
      %endr = arith.cmpi uge, %i, %hl : i64
      %n:2 = scf.if %endr -> (i64, i64) {
        scf.yield %i, %c1 : i64, i64
      } else {
        %tp = llvm.getelementptr %h[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %tb = llvm.load %tp : !llvm.ptr -> i8
        %t = arith.extui %tb : i8 to i64
        %eol = arith.cmpi eq, %t, %c0 : i64
        %nop = arith.cmpi eq, %t, %c1 : i64
        %m:2 = scf.if %eol -> (i64, i64) {
          scf.yield %i, %c1 : i64, i64
        } else {
          %k:2 = scf.if %nop -> (i64, i64) {
            %i1 = arith.addi %i, %c1 : i64
            scf.yield %i1, %c0 : i64, i64
          } else {
            %i1 = arith.addi %i, %c1 : i64
            %hasl = arith.cmpi ult, %i1, %hl : i64
            %ra = arith.cmpi eq, %t, %c148 : i64
            %chk = arith.andi %hasl, %ra : i1
            %j:2 = scf.if %chk -> (i64, i64) {
              %lp = llvm.getelementptr %h[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %lb = llvm.load %lp : !llvm.ptr -> i8
              %l = arith.extui %lb : i8 to i64
              %nx = arith.addi %i, %l : i64
              %l4 = arith.cmpi eq, %l, %c4 : i64
              %fits = arith.cmpi ule, %nx, %hl : i64
              %good = arith.andi %l4, %fits : i1
              %s = arith.select %good, %c0, %c2 : i64
              scf.yield %nx, %s : i64, i64
            } else {
              scf.yield %i, %c2 : i64, i64
            }
            scf.yield %j#0, %j#1 : i64, i64
          }
          scf.yield %k#0, %k#1 : i64, i64
        }
        scf.yield %m#0, %m#1 : i64, i64
      }
      scf.yield %n#0, %n#1 : i64, i64
    }
    %ok = arith.cmpi eq, %r#1, %c1 : i64
    return %ok : i1
  }

  //===-- input ---------------------------------------------------------===//

  func.func @ip4_input(%pkt: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c28 = arith.constant 28 : i64
    %c40 = arith.constant 40 : i64
    %c56 = arith.constant 56 : i64
    %c64 = arith.constant 64 : i64
    %c96 = arith.constant 96 : i64
    %c120 = arith.constant 120 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @count(%c0) : (i64) -> ()
    %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
    %len = llvm.call @pkt_len(%pkt) : (!llvm.ptr) -> i64
    %h = llvm.getelementptr %f[%c14] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %avail = arith.subi %len, %c14 : i64
    %big = arith.cmpi sge, %avail, %c20 : i64
    // -> header length when the header is valid, else 0.
    %ihl = scf.if %big -> (i64) {
      %b0 = llvm.load %h : !llvm.ptr -> i8
      %v = arith.extui %b0 : i8 to i64
      %ver = arith.shrui %v, %c4 : i64
      %hl0 = arith.andi %v, %c15 : i64
      %hl = arith.muli %hl0, %c4 : i64
      %h2 = llvm.getelementptr %h[2] : (!llvm.ptr) -> !llvm.ptr, i8
      %tot = llvm.call @be16_ld(%h2) : (!llvm.ptr) -> i64
      %v4 = arith.cmpi eq, %ver, %c4 : i64
      %hmin = arith.cmpi uge, %hl, %c20 : i64
      %tmin = arith.cmpi uge, %tot, %hl : i64
      %tmax = arith.cmpi ule, %tot, %avail : i64
      %a1 = arith.andi %v4, %hmin : i1
      %a2 = arith.andi %tmin, %tmax : i1
      %shape = arith.andi %a1, %a2 : i1
      %res = scf.if %shape -> (i64) {
        %s = llvm.call @inet_csum_add(%c0, %h, %hl) : (i64, !llvm.ptr, i64) -> i64
        %ck = llvm.call @inet_csum_fold(%s) : (i64) -> i64
        %good = arith.cmpi eq, %ck, %c0 : i64
        %r = arith.select %good, %hl, %c0 : i64
        scf.yield %r : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %res : i64
    } else {
      scf.yield %c0 : i64
    }
    %valid = arith.cmpi ne, %ihl, %c0 : i64
    %optok = scf.if %valid -> (i1) {
      %o = func.call @opts_ok(%h, %ihl) : (!llvm.ptr, i64) -> i1
      scf.yield %o : i1
    } else {
      %t = arith.constant true
      scf.yield %t : i1
    }
    %pass = arith.andi %valid, %optok : i1
    scf.if %pass {
      %h2 = llvm.getelementptr %h[2] : (!llvm.ptr) -> !llvm.ptr, i8
      %tot = llvm.call @be16_ld(%h2) : (!llvm.ptr) -> i64
      %flen = arith.addi %tot, %c14 : i64
      llvm.call @pkt_trim(%pkt, %flen) : (!llvm.ptr, i64) -> ()
      %sp = llvm.getelementptr %h[12] : (!llvm.ptr) -> !llvm.ptr, i8
      %src = llvm.call @be32_ld(%sp) : (!llvm.ptr) -> i64
      %dp = llvm.getelementptr %h[16] : (!llvm.ptr) -> !llvm.ptr, i8
      %dst = llvm.call @be32_ld(%dp) : (!llvm.ptr) -> i64
      %d16 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
      llvm.call @ipa_set4(%d16, %dst) : (!llvm.ptr, i64) -> ()
      // One address scan: ours (1), broadcast (2), IPv4 configured (4).
      %cls = llvm.call @net_addr_class(%d16) : (!llvm.ptr) -> i64
      %lm = arith.andi %cls, %c3 : i64
      %local = arith.cmpi ne, %lm, %c0 : i64
      %top = arith.shrui %dst, %c28 : i64
      %c14m = arith.constant 14 : i64
      %mcast = arith.cmpi eq, %top, %c14m : i64
      %cb = arith.andi %cls, %c4 : i64
      %unconf = arith.cmpi eq, %cb, %c0 : i64
      %joined = scf.if %mcast -> (i1) {
        %j = llvm.call @mc_joined(%d16) : (!llvm.ptr) -> i1
        scf.yield %j : i1
      } else {
        %false = arith.constant false
        scf.yield %false : i1
      }
      %a0 = arith.ori %local, %joined : i1
      // Unconfigured (DHCP) takes any unicast or broadcast, not groups.
      %truem = arith.constant true
      %notmc = arith.xori %mcast, %truem : i1
      %anyu = arith.andi %unconf, %notmc : i1
      %accept0 = arith.ori %a0, %anyu : i1
      %stop = arith.shrui %src, %c28 : i64
      %smc = arith.cmpi uge, %stop, %c14m : i64
      %true = arith.constant true
      %sok = arith.xori %smc, %true : i1
      %accept = arith.andi %accept0, %sok : i1
      scf.if %accept {
        %bb = arith.andi %cls, %c2 : i64
        %bcl = arith.cmpi ne, %bb, %c0 : i64
        %group = arith.ori %bcl, %mcast : i1
        %fl0 = layout.load %pkt, @pkt::@flags : !llvm.ptr -> i64
        %gb = arith.select %group, %c64, %c0 : i64
        %fl1 = arith.ori %fl0, %gb : i64
        layout.store %fl1, %pkt, @pkt::@flags : i64, !llvm.ptr
        %h6 = llvm.getelementptr %h[6] : (!llvm.ptr) -> !llvm.ptr, i8
        %fr = llvm.call @be16_ld(%h6) : (!llvm.ptr) -> i64
        %mfb = arith.constant 8192 : i64
        %offm = arith.constant 8191 : i64
        %mf = arith.andi %fr, %mfb : i64
        %more = arith.cmpi ne, %mf, %c0 : i64
        %o8 = arith.andi %fr, %offm : i64
        %off = arith.muli %o8, %c8 : i64
        %nz = arith.cmpi ne, %off, %c0 : i64
        %isfrag = arith.ori %more, %nz : i1
        %pp = llvm.getelementptr %h[9] : (!llvm.ptr) -> !llvm.ptr, i8
        %pb = llvm.load %pp : !llvm.ptr -> i8
        %proto = arith.extui %pb : i8 to i64
        scf.if %isfrag {
          %h4 = llvm.getelementptr %h[4] : (!llvm.ptr) -> !llvm.ptr, i8
          %id = llvm.call @be16_ld(%h4) : (!llvm.ptr) -> i64
          %false = arith.constant false
          %q = func.call @ipfrag_input(%pkt, %false, %id, %off, %more, %ihl, %ihl, %c9, %proto) : (!llvm.ptr, i1, i64, i64, i1, i64, i64, i64, i64) -> !llvm.ptr
          %done = llvm.icmp "ne" %q, %null : !llvm.ptr
          scf.if %done {
            func.call @count(%c3) : (i64) -> ()
            func.call @ip4_input(%q) : (!llvm.ptr) -> ()
          }
        } else {
          %l4 = arith.addi %c14, %ihl : i64
          %c32 = arith.constant 32 : i64
          layout.store %c14, %pkt, @pkt::@l3_off : i64, !llvm.ptr
          layout.store %l4, %pkt, @pkt::@l4_off : i64, !llvm.ptr
          layout.store %proto, %pkt, @pkt::@proto : i64, !llvm.ptr
          %l4len = arith.subi %tot, %ihl : i64
          layout.store %l4len, %pkt, @pkt::@l4_len : i64, !llvm.ptr
          %c23 = arith.constant 23 : i64
          layout.store %c23, %pkt, @pkt::@gso : i64, !llvm.ptr
          llvm.call @ip_deliver(%pkt) : (!llvm.ptr) -> ()
        }
      } else {
        func.call @count(%c2) : (i64) -> ()
        llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
      }
    } else {
      %oc = arith.select %valid, %c8, %c1 : i64
      func.call @count(%oc) : (i64) -> ()
      llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
    }
    return
  }

  //===-- output --------------------------------------------------------===//

  // s plus the 16-bit words of the variable header fields as stored (low
  // 16 bits): total length, id, flags/fragment offset, TTL << 8 | protocol
  // and both addresses.
  func.func private @hdr_words(%s: i64, %tot: i64, %id: i64, %frag: i64, %tp: i64, %src: i64, %dst: i64) -> i64 {
    %c16 = arith.constant 16 : i64
    %lo = arith.constant 65535 : i64
    %tot16 = arith.andi %tot, %lo : i64
    %id16 = arith.andi %id, %lo : i64
    %frag16 = arith.andi %frag, %lo : i64
    %a0 = arith.addi %s, %tot16 : i64
    %a1 = arith.addi %a0, %id16 : i64
    %a2 = arith.addi %a1, %frag16 : i64
    %a3 = arith.addi %a2, %tp : i64
    %sh = arith.shrui %src, %c16 : i64
    %sl = arith.andi %src, %lo : i64
    %dh = arith.shrui %dst, %c16 : i64
    %dl = arith.andi %dst, %lo : i64
    %a4 = arith.addi %a3, %sh : i64
    %a5 = arith.addi %a4, %sl : i64
    %a6 = arith.addi %a5, %dh : i64
    %a7 = arith.addi %a6, %dl : i64
    return %a7 : i64
  }

  // Prepends the 20-byte header to a frame holding `plen` payload bytes.
  // tos: the TOS byte (DSCP 0, the ECN field from the pkt, RFC 3168 §5).
  func.func private @push_header(%pkt: !llvm.ptr, %src: !llvm.ptr, %dst: !llvm.ptr, %proto: i64, %id: i64, %frag: i64, %tos: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c20 = arith.constant 20 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %plen = llvm.call @pkt_len(%pkt) : (!llvm.ptr) -> i64
    %h = llvm.call @pkt_push(%pkt, %c20) : (!llvm.ptr, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %h, %null : !llvm.ptr
    scf.if %ok {
      // The template (version 4, IHL 5, the rest zero), then the variable
      // fields; the checksum is the template's precomputed sum plus their
      // 16-bit words, folded (no pass over the header).
      %tp = llvm.mlir.addressof @IP4_HDR_T : !llvm.ptr
      %cp = llvm.call @memcpy(%h, %tp, %c20) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %h1 = llvm.getelementptr %h[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %tos8 = arith.trunci %tos : i64 to i8
      llvm.store %tos8, %h1 : i8, !llvm.ptr
      %tot = arith.addi %plen, %c20 : i64
      %h2 = llvm.getelementptr %h[2] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be16_st(%h2, %tot) : (!llvm.ptr, i64) -> ()
      %h4 = llvm.getelementptr %h[4] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be16_st(%h4, %id) : (!llvm.ptr, i64) -> ()
      %h6 = llvm.getelementptr %h[6] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be16_st(%h6, %frag) : (!llvm.ptr, i64) -> ()
      %d4 = llvm.call @ipa_get4(%dst) : (!llvm.ptr) -> i64
      %c28t = arith.constant 28 : i64
      %topt = arith.shrui %d4, %c28t : i64
      %c14t = arith.constant 14 : i64
      %mct = arith.cmpi eq, %topt, %c14t : i64
      %ttl64 = arith.constant 64 : i64
      %ttl1 = arith.constant 1 : i64
      %ttl = arith.select %mct, %ttl1, %ttl64 : i64
      %c8 = arith.constant 8 : i64
      %ttlw = arith.shli %ttl, %c8 : i64
      %tp_w = arith.ori %ttlw, %proto : i64
      %h8 = llvm.getelementptr %h[8] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be16_st(%h8, %tp_w) : (!llvm.ptr, i64) -> ()
      %h12 = llvm.getelementptr %h[12] : (!llvm.ptr) -> !llvm.ptr, i8
      %s4 = llvm.call @ipa_get4(%src) : (!llvm.ptr) -> i64
      llvm.call @be32_st(%h12, %s4) : (!llvm.ptr, i64) -> ()
      %h16 = llvm.getelementptr %h[16] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be32_st(%h16, %d4) : (!llvm.ptr, i64) -> ()
      %sp = llvm.mlir.addressof @IP4_HDR_SUM : !llvm.ptr
      %s0 = llvm.load %sp : !llvm.ptr -> i64
      %s1 = arith.addi %s0, %tos : i64
      %s2 = func.call @hdr_words(%s1, %tot, %id, %frag, %tp_w, %s4, %d4) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %ck = llvm.call @inet_csum_fold(%s2) : (i64) -> i64
      %h10 = llvm.getelementptr %h[10] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be16_st(%h10, %ck) : (!llvm.ptr, i64) -> ()
    }
    return %ok : i1
  }

  // Ethernet address of IPv4 group g (host order): 01:00:5e and the low
  // 23 bits (RFC 1112 §6.4).
  func.func @ip4_mcast_mac(%g: i64, %out: !llvm.ptr) {
    %c16 = arith.constant 16 : i64
    %low = arith.constant 8388607 : i64
    %pre = arith.constant 16801280 : i64
    %gl = arith.andi %g, %low : i64
    %hi = arith.shrui %gl, %c16 : i64
    %w = arith.ori %pre, %hi : i64
    llvm.call @be32_st(%out, %w) : (!llvm.ptr, i64) -> ()
    %o4 = llvm.getelementptr %out[4] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%o4, %gl) : (!llvm.ptr, i64) -> ()
    return
  }

  // Link-layer delivery of a finished datagram (frame at the IP header).
  func.func private @l2_send(%pkt: !llvm.ptr, %nh: i64, %dst: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c14 = arith.constant 14 : i64
    %c28 = arith.constant 28 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %et = arith.constant 2048 : i64
    %d16 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    llvm.call @ipa_set4(%d16, %dst) : (!llvm.ptr, i64) -> ()
    // Any of our addresses loops back; 255.255.255.255 and our subnet
    // broadcasts go to the broadcast MAC.
    %cls = llvm.call @net_addr_class(%d16) : (!llvm.ptr) -> i64
    %c2 = arith.constant 2 : i64
    %mb = arith.andi %cls, %c1 : i64
    %isme = arith.cmpi ne, %mb, %c0 : i64
    %bb = arith.andi %cls, %c2 : i64
    %bcast = arith.cmpi ne, %bb, %c0 : i64
    %top = arith.shrui %dst, %c28 : i64
    %c14m = arith.constant 14 : i64
    %mcast = arith.cmpi eq, %top, %c14m : i64
    %r = scf.if %isme -> (i64) {
      // Loopback: our own MAC as destination, back through net_input.
      %mac = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      llvm.call @net_mac(%mac) : (!llvm.ptr) -> ()
      %null = llvm.mlir.zero : !llvm.ptr
      %h = llvm.call @pkt_push(%pkt, %c14) : (!llvm.ptr, i64) -> !llvm.ptr
      %ok = llvm.icmp "ne" %h, %null : !llvm.ptr
      %rr = scf.if %ok -> (i64) {
        %c6 = arith.constant 6 : i64
        %u = llvm.call @memcpy(%h, %mac, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %h6 = llvm.getelementptr %h[6] : (!llvm.ptr) -> !llvm.ptr, i8
        %u2 = llvm.call @memcpy(%h6, %mac, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %h12 = llvm.getelementptr %h[12] : (!llvm.ptr) -> !llvm.ptr, i8
        llvm.call @be16_st(%h12, %et) : (!llvm.ptr, i64) -> ()
        // An offloaded checksum was never computed: mark it valid.
        %fl = layout.load %pkt, @pkt::@flags : !llvm.ptr -> i64
        %ob = arith.andi %fl, %c32 : i64
        %off = arith.cmpi ne, %ob, %c0 : i64
        %nfl = arith.select %off, %c1, %c0 : i64
        layout.store %nfl, %pkt, @pkt::@flags : i64, !llvm.ptr
        llvm.call @net_input(%pkt) : (!llvm.ptr) -> ()
        scf.yield %c0 : i64
      } else {
        llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
        %enobufs = arith.constant -105 : i64
        scf.yield %enobufs : i64
      }
      scf.yield %rr : i64
    } else {
      %r2 = scf.if %bcast -> (i64) {
        %b = llvm.mlir.addressof @bcast_mac : !llvm.ptr
        %x = llvm.call @eth_output(%pkt, %b, %et) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        %r3 = scf.if %mcast -> (i64) {
          %mac = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
          func.call @ip4_mcast_mac(%dst, %mac) : (i64, !llvm.ptr) -> ()
          %x = llvm.call @eth_output(%pkt, %mac, %et) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %x : i64
        } else {
          %x = llvm.call @arp_output(%pkt, %nh) : (!llvm.ptr, i64) -> i64
          scf.yield %x : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  func.func @ip4_output(%pkt: !llvm.ptr, %src: !llvm.ptr, %dst: !llvm.ptr, %proto: i64, %coff: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c10 = arith.constant 10 : i64
    %c64o = arith.constant 64 : i64
    %true0 = arith.constant true
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c20 = arith.constant 20 : i64
    %c28 = arith.constant 28 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nh16 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %s16 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %d4 = llvm.call @ipa_get4(%dst) : (!llvm.ptr) -> i64
    %bc = arith.constant 4294967295 : i64
    %lim = arith.cmpi eq, %d4, %bc : i64
    %top = arith.shrui %d4, %c28 : i64
    %c14m = arith.constant 14 : i64
    %mcast = arith.cmpi eq, %top, %c14m : i64
    %onlink = arith.ori %lim, %mcast : i1
    %rt = scf.if %onlink -> (i64) {
      llvm.call @ipa_copy(%nh16, %dst) : (!llvm.ptr, !llvm.ptr) -> ()
      %x = llvm.call @net_src_for(%dst, %s16) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %c0 : i64
    } else {
      %x = llvm.call @route_lookup(%dst, %nh16, %s16) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    %routed = arith.cmpi eq, %rt, %c0 : i64
    %r = scf.if %routed -> (i64) {
      %hs = llvm.icmp "ne" %src, %null : !llvm.ptr
      %given = scf.if %hs -> (i1) {
        %u = llvm.call @ipa_is_unspec(%src) : (!llvm.ptr) -> i1
        %true = arith.constant true
        %g = arith.xori %u, %true : i1
        scf.yield %g : i1
      } else {
        %false = arith.constant false
        scf.yield %false : i1
      }
      scf.if %given {
        llvm.call @ipa_copy(%s16, %src) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %nh = llvm.call @ipa_get4(%nh16) : (!llvm.ptr) -> i64
      %plen = llvm.call @pkt_len(%pkt) : (!llvm.ptr) -> i64
      %mtu = llvm.call @pmtu_get(%dst) : (!llvm.ptr) -> i64
      %tot = arith.addi %plen, %c20 : i64
      // A GSO packet (pkt +120: mss | gso_type << 32, set by TCP when the
      // device does TSO) is segmented by the device, never fragmented; it
      // takes one identification per segment (the device numbers the
      // segments id, id + 1, ...).
      %c120g = arith.constant 120 : i64
      %gso = layout.load %pkt, @pkt::@gso : !llvm.ptr -> i64
      %isgso = arith.cmpi ne, %gso, %c0 : i64
      %under = arith.cmpi ule, %tot, %mtu : i64
      %fits = arith.ori %under, %isgso : i1
      %m16g = arith.constant 65535 : i64
      %mss = arith.andi %gso, %m16g : i64
      %mss1 = arith.maxui %mss, %c1 : i64
      %pm1 = arith.subi %plen, %c1 : i64
      %segs0 = arith.divui %pm1, %mss1 : i64
      %segs1 = arith.addi %segs0, %c1 : i64
      %ids = arith.select %isgso, %segs1, %c1 : i64
      // pkt flags bit 10: don't fragment (an atomic datagram, ID 0).
      %pfl0 = layout.load %pkt, @pkt::@flags : !llvm.ptr -> i64
      %dfa0 = arith.shrui %pfl0, %c10 : i64
      %dfa1 = arith.andi %dfa0, %c1 : i64
      %atomic = arith.cmpi ne, %dfa1, %c0 : i64
      %id0 = scf.if %atomic -> (i64) {
        scf.yield %c0 : i64
      } else {
        %x = func.call @ip_ident(%dst, %proto, %ids) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %x : i64
      }
      %m16 = arith.constant 65535 : i64
      %id = arith.andi %id0, %m16 : i64
      %wantcs = arith.cmpi sge, %coff, %c0 : i64
      scf.if %wantcs {
        llvm.call @l4_csum_fill(%pkt, %s16, %dst, %proto, %coff, %fits) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i1) -> ()
      }
      // pkt flags bits 8-9: ECN codepoint, bit 10: don't fragment.
      %pfl = layout.load %pkt, @pkt::@flags : !llvm.ptr -> i64
      %ecn0 = arith.shrui %pfl, %c8 : i64
      %c3e = arith.constant 3 : i64
      %ecn = arith.andi %ecn0, %c3e : i64
      %df0 = arith.shrui %pfl, %c10 : i64
      %df1 = arith.andi %df0, %c1 : i64
      %df = arith.cmpi ne, %df1, %c0 : i64
      %dfbit = arith.constant 16384 : i64
      %fragf = arith.select %df, %dfbit, %c0 : i64
      %nofit = arith.xori %fits, %true0 : i1
      %toobig = arith.andi %nofit, %df : i1
      %rr = scf.if %toobig -> (i64) {
        %emsgsize = arith.constant -90 : i64
        // TCP queues its segments and never sees this return value: it
        // learns the lowered path MTU through a local Fragmentation
        // Needed (as Linux's ip_fragment does).
        %c6t = arith.constant 6 : i64
        %istcp = arith.cmpi eq, %proto, %c6t : i64
        scf.if %istcp {
          %th = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
          %c2k = arith.constant 2 : i64
          %x = llvm.call @icmp_err_deliver(%proto, %s16, %dst, %th, %plen, %emsgsize, %c2k, %mtu) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
        }
        llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
        scf.yield %emsgsize : i64
      } else {
      %rr1 = scf.if %fits -> (i64) {
        %ok = func.call @push_header(%pkt, %s16, %dst, %proto, %id, %fragf, %ecn) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i1
        %x = scf.if %ok -> (i64) {
          func.call @count(%c5) : (i64) -> ()
          %y = func.call @l2_send(%pkt, %nh, %d4) : (!llvm.ptr, i64, i64) -> i64
          scf.yield %y : i64
        } else {
          llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
          %enobufs = arith.constant -105 : i64
          scf.yield %enobufs : i64
        }
        scf.yield %x : i64
      } else {
        %x = func.call @fragment(%pkt, %s16, %dst, %proto, %id, %mtu, %nh, %d4, %ecn) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
        scf.yield %x : i64
      }
      scf.yield %rr1 : i64
      }
      scf.yield %rr : i64
    } else {
      func.call @count(%c7) : (i64) -> ()
      llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
      scf.yield %rt : i64
    }
    return %r : i64
  }

  // Identification of datagrams that may be fragmented (IPv4 without DF,
  // IPv6 Fragment headers): the hashed per-destination counters of
  // RFC 7739 §5.3.2 (the algorithm of Linux's ip_idents_reserve):
  // counter SipHash-2-4_key(dst16, proto) mod IP_IDENTS, each started at a
  // random value, so ids are unpredictable to off-path observers, each
  // destination sees a sequence, and CPUs sending to different
  // destinations update different words instead of one global counter.
  func.func @ip_ident_init() {
    %kb = arith.constant 16 : i64
    %k = llvm.mlir.addressof @ident_key : !llvm.ptr
    llvm.call @rng_bytes(%k, %kb) : (!llvm.ptr, i64) -> ()
    %n = layout.constant @IP_IDENTS
    %c8 = arith.constant 8 : i64
    %b = arith.muli %n, %c8 : i64
    %t = llvm.mlir.addressof @idents : !llvm.ptr
    llvm.call @rng_bytes(%t, %b) : (!llvm.ptr, i64) -> ()
    return
  }

  // Reserves n consecutive ids for (dst16, proto); returns the first.
  func.func @ip_ident(%dst: !llvm.ptr, %proto: i64, %n: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %buf = llvm.alloca %c1 x !llvm.array<3 x i64> : (i64) -> !llvm.ptr
    %x = llvm.call @memcpy(%buf, %dst, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %b16 = llvm.getelementptr %buf[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %proto, %b16 {alignment = 8 : i64} : i64, !llvm.ptr
    %k = llvm.mlir.addressof @ident_key : !llvm.ptr
    %k0 = llvm.load %k {alignment = 8 : i64} : !llvm.ptr -> i64
    %k1p = llvm.getelementptr %k[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %k1 = llvm.load %k1p {alignment = 8 : i64} : !llvm.ptr -> i64
    %h = llvm.call @siphash(%buf, %c24, %k0, %k1, %c2, %c4) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %nb = layout.constant @IP_IDENTS
    %m = arith.subi %nb, %c1 : i64
    %i = arith.andi %h, %m : i64
    %t = llvm.mlir.addressof @idents : !llvm.ptr
    %p = llvm.getelementptr %t[0, %i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<2048 x i64>
    %id = llvm.atomicrmw add %p, %n monotonic : !llvm.ptr, i64
    return %id : i64
  }

  func.func @ip4_output_ctl(%pkt: !llvm.ptr, %dst: !llvm.ptr, %proto: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c24 = arith.constant 24 : i64
    %enobufs = arith.constant -105 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s16 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %x = llvm.call @net_src_for(%dst, %s16) : (!llvm.ptr, !llvm.ptr) -> i64
    %plen = llvm.call @pkt_len(%pkt) : (!llvm.ptr) -> i64
    %h = llvm.call @pkt_push(%pkt, %c24) : (!llvm.ptr, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %h, %null : !llvm.ptr
    %r = scf.if %ok -> (i64) {
      // The template: version 4, IHL 6, TOS 0xc0 (internetwork control,
      // as Linux), TTL 1 and Router Alert (type 148, length 4, value 0);
      // then the variable fields and the checksum from the template's sum.
      %tp = llvm.mlir.addressof @IP4_RA_HDR_T : !llvm.ptr
      %cp = llvm.call @memcpy(%h, %tp, %c24) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %tot = arith.addi %plen, %c24 : i64
      %h2 = llvm.getelementptr %h[2] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be16_st(%h2, %tot) : (!llvm.ptr, i64) -> ()
      %id0 = func.call @ip_ident(%dst, %proto, %c1) : (!llvm.ptr, i64, i64) -> i64
      %mask = arith.constant 65535 : i64
      %id = arith.andi %id0, %mask : i64
      %h4 = llvm.getelementptr %h[4] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be16_st(%h4, %id) : (!llvm.ptr, i64) -> ()
      %h9 = llvm.getelementptr %h[9] : (!llvm.ptr) -> !llvm.ptr, i8
      %p8 = arith.trunci %proto : i64 to i8
      llvm.store %p8, %h9 : i8, !llvm.ptr
      %h12 = llvm.getelementptr %h[12] : (!llvm.ptr) -> !llvm.ptr, i8
      %s4 = llvm.call @ipa_get4(%s16) : (!llvm.ptr) -> i64
      llvm.call @be32_st(%h12, %s4) : (!llvm.ptr, i64) -> ()
      %h16 = llvm.getelementptr %h[16] : (!llvm.ptr) -> !llvm.ptr, i8
      %d4 = llvm.call @ipa_get4(%dst) : (!llvm.ptr) -> i64
      llvm.call @be32_st(%h16, %d4) : (!llvm.ptr, i64) -> ()
      %sp = llvm.mlir.addressof @IP4_RA_HDR_SUM : !llvm.ptr
      %s0 = llvm.load %sp : !llvm.ptr -> i64
      %s2 = func.call @hdr_words(%s0, %tot, %id, %c0, %proto, %s4, %d4) : (i64, i64, i64, i64, i64, i64, i64) -> i64
      %ck = llvm.call @inet_csum_fold(%s2) : (i64) -> i64
      %h10 = llvm.getelementptr %h[10] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be16_st(%h10, %ck) : (!llvm.ptr, i64) -> ()
      func.call @count(%c5) : (i64) -> ()
      %y = func.call @l2_send(%pkt, %d4, %d4) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %y : i64
    } else {
      llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
      scf.yield %enobufs : i64
    }
    return %r : i64
  }

  // Splits the L4 payload of pkt into fragments of floor((mtu - 20) / 8) * 8
  // bytes; consumes pkt.
  func.func private @fragment(%pkt: !llvm.ptr, %src: !llvm.ptr, %dst: !llvm.ptr, %proto: i64, %id: i64, %mtu: i64, %nh: i64, %d4: i64, %tos: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c20 = arith.constant 20 : i64
    %mf = arith.constant 8192 : i64
    %enomem = arith.constant -12 : i64
    %emsg = arith.constant -90 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
    %plen = llvm.call @pkt_len(%pkt) : (!llvm.ptr) -> i64
    %room0 = arith.subi %mtu, %c20 : i64
    %blocks = arith.divui %room0, %c8 : i64
    %chunk = arith.muli %blocks, %c8 : i64
    %max = arith.constant 65515 : i64
    %ok = arith.cmpi ule, %plen, %max : i64
    %pos = arith.cmpi sgt, %chunk, %c0 : i64
    %can0 = arith.andi %ok, %pos : i1
    // Fragments copy from one linear frame (net/pktring.mlir).
    %lz = llvm.call @pkt_linearize(%pkt) : (!llvm.ptr) -> i64
    %lin = arith.cmpi eq, %lz, %c0 : i64
    %can = arith.andi %can0, %lin : i1
    %r = scf.if %can -> (i64) {
      %res:2 = scf.while (%off = %c0, %err = %c0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi ult, %off, %plen : i64
        %clean = arith.cmpi eq, %err, %c0 : i64
        %go = arith.andi %more, %clean : i1
        scf.condition(%go) %off, %err : i64, i64
      } do {
      ^bb0(%off: i64, %err: i64):
        %left = arith.subi %plen, %off : i64
        %n = arith.minui %left, %chunk : i64
        // A device MTU above the pool frame size takes a heap buffer.
        %q = llvm.call @pkt_alloc_cap(%n) : (i64) -> !llvm.ptr
        %none = llvm.icmp "eq" %q, %null : !llvm.ptr
        %e = scf.if %none -> (i64) {
          scf.yield %enomem : i64
        } else {
          %d = llvm.call @pkt_put(%q, %n) : (!llvm.ptr, i64) -> !llvm.ptr
          %sp = llvm.getelementptr %f[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %u = llvm.call @memcpy(%d, %sp, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %end = arith.addi %off, %n : i64
          %last = arith.cmpi uge, %end, %plen : i64
          %fo = arith.divui %off, %c8 : i64
          %mfb = arith.select %last, %c0, %mf : i64
          %frag = arith.ori %fo, %mfb : i64
          %pushed = func.call @push_header(%q, %src, %dst, %proto, %id, %frag, %tos) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i1
          %x = scf.if %pushed -> (i64) {
            func.call @count(%c6) : (i64) -> ()
            %y = func.call @l2_send(%q, %nh, %d4) : (!llvm.ptr, i64, i64) -> i64
            scf.yield %y : i64
          } else {
            llvm.call @pkt_free(%q) : (!llvm.ptr) -> ()
            %enobufs = arith.constant -105 : i64
            scf.yield %enobufs : i64
          }
          scf.yield %x : i64
        }
        %next = arith.addi %off, %n : i64
        scf.yield %next, %e : i64, i64
      }
      scf.yield %res#1 : i64
    } else {
      scf.yield %emsg : i64
    }
    llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
    return %r : i64
  }

  //===-- reassembly ----------------------------------------------------===//

  // Entry words: 0 used, 1 v6, 2 id, 3 proto, 4-5 src, 6-7 dst, 8 first
  // fragment ns, 9 total length (-1 unknown), 10 the fragments in offset
  // order (pkts linked through @pkt::@frag, each with @data at its payload
  // and @len its payload bytes, the payload offset in @pkt::@csum_start),
  // 11 bitmap of received 8-byte blocks, 12 bytes from the first
  // fragment's frame start to its payload, 13 Ethernet + unfragmentable
  // part (0 = first fragment not seen), 14 nh_off, 15 nexthdr, 16 flags,
  // 17 fragments held.
  func.func private @ent(%i: i64) -> !llvm.ptr {
    %c20 = arith.constant 20 : i64
    %g = llvm.mlir.addressof @frags : !llvm.ptr
    %w = arith.muli %i, %c20 : i64
    %p = llvm.getelementptr %g[0, %w] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<320 x i64>
    return %p : !llvm.ptr
  }
  func.func private @eg(%e: !llvm.ptr, %w: i64) -> i64 {
    %p = llvm.getelementptr %e[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @es(%e: !llvm.ptr, %w: i64, %v: i64) {
    %p = llvm.getelementptr %e[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %p : i64, !llvm.ptr
    return
  }
  func.func private @ep(%e: !llvm.ptr, %w: i64) -> !llvm.ptr {
    %v = func.call @eg(%e, %w) : (!llvm.ptr, i64) -> i64
    %p = llvm.inttoptr %v : i64 to !llvm.ptr
    return %p : !llvm.ptr
  }

  // Frees the entry's bitmap and the fragments it still holds.
  func.func private @release(%e: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %l = func.call @ep(%e, %c10) : (!llvm.ptr, i64) -> !llvm.ptr
    %m = func.call @ep(%e, %c11) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @pkt_free(%l) : (!llvm.ptr) -> ()
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    func.call @es(%e, %c10, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @es(%e, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Bit range [lo, hi) of the bitmap (1024 bytes, 128 64-bit words), a
  // word at a time: any set, all set, set.  An empty range is "none set"
  // and "all set".

  // Ones in bits [0, n) for 0 <= n <= 64.
  func.func private @ones(%n: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %m1 = arith.constant -1 : i64
    %c63 = arith.constant 63 : i64
    %full = arith.cmpi uge, %n, %c64 : i64
    %s63 = arith.andi %n, %c63 : i64
    %b = arith.shli %c1, %s63 : i64
    %m = arith.subi %b, %c1 : i64
    %r = arith.select %full, %m1, %m : i64
    return %r : i64
  }
  // Mask of [lo, hi) within word k (bits 64 k .. 64 k + 63).
  func.func private @wmask(%k: i64, %lo: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c6 = arith.constant 6 : i64
    %c64 = arith.constant 64 : i64
    %base = arith.shli %k, %c6 : i64
    %a0 = arith.subi %lo, %base : i64
    %b0 = arith.subi %hi, %base : i64
    %a1 = arith.maxsi %a0, %c0 : i64
    %b1 = arith.maxsi %b0, %c0 : i64
    %a = arith.minsi %a1, %c64 : i64
    %b = arith.minsi %b1, %c64 : i64
    %ob = func.call @ones(%b) : (i64) -> i64
    %oa = func.call @ones(%a) : (i64) -> i64
    %na = arith.xori %oa, %ob : i64
    %r = arith.andi %na, %ob : i64
    return %r : i64
  }
  // Words [lo / 64, ceil(hi / 64)).
  func.func private @wspan(%lo: i64, %hi: i64) -> (i64, i64) {
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %k0 = arith.shrui %lo, %c6 : i64
    %h63 = arith.addi %hi, %c63 : i64
    %k1 = arith.shrui %h63, %c6 : i64
    return %k0, %k1 : i64, i64
  }
  func.func private @bits_any(%m: !llvm.ptr, %lo: i64, %hi: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %k0, %k1 = func.call @wspan(%lo, %hi) : (i64, i64) -> (i64, i64)
    %r = scf.for %k = %k0 to %k1 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %wp = llvm.getelementptr %m[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %w = llvm.load %wp : !llvm.ptr -> i64
      %mk = func.call @wmask(%k, %lo, %hi) : (i64, i64, i64) -> i64
      %x = arith.andi %w, %mk : i64
      %n = arith.ori %a, %x : i64
      scf.yield %n : i64
    }
    %any = arith.cmpi ne, %r, %c0 : i64
    return %any : i1
  }
  func.func private @bits_all(%m: !llvm.ptr, %lo: i64, %hi: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %k0, %k1 = func.call @wspan(%lo, %hi) : (i64, i64) -> (i64, i64)
    // Accumulates the masked bits that are clear.
    %r = scf.for %k = %k0 to %k1 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %wp = llvm.getelementptr %m[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %w = llvm.load %wp : !llvm.ptr -> i64
      %mk = func.call @wmask(%k, %lo, %hi) : (i64, i64, i64) -> i64
      %x = arith.andi %w, %mk : i64
      %miss = arith.xori %x, %mk : i64
      %n = arith.ori %a, %miss : i64
      scf.yield %n : i64
    }
    %all = arith.cmpi eq, %r, %c0 : i64
    return %all : i1
  }
  func.func private @bits_set(%m: !llvm.ptr, %lo: i64, %hi: i64) {
    %c1 = arith.constant 1 : i64
    %k0, %k1 = func.call @wspan(%lo, %hi) : (i64, i64) -> (i64, i64)
    scf.for %k = %k0 to %k1 step %c1 : i64 {
      %wp = llvm.getelementptr %m[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %w = llvm.load %wp : !llvm.ptr -> i64
      %mk = func.call @wmask(%k, %lo, %hi) : (i64, i64, i64) -> i64
      %n = arith.ori %w, %mk : i64
      llvm.store %n, %wp : i64, !llvm.ptr
    }
    return
  }

  // Entry index matching the key, a fresh entry, or -1 (lock held).
  func.func private @lookup(%base: i64, %v6: i64, %id: i64, %proto: i64, %src: !llvm.ptr, %dst: !llvm.ptr, %now: i64) -> i64 {
    %ways = layout.constant @IPFRAG_WAYS
    %lim = arith.addi %base, %ways : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c13 = arith.constant 13 : i64
    %c17 = arith.constant 17 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %hit = scf.for %i = %base to %lim step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %e = func.call @ent(%i) : (i64) -> !llvm.ptr
      %u = func.call @eg(%e, %c0) : (!llvm.ptr, i64) -> i64
      %used = arith.cmpi ne, %u, %c0 : i64
      %ev6 = func.call @eg(%e, %c1) : (!llvm.ptr, i64) -> i64
      %eid = func.call @eg(%e, %c2) : (!llvm.ptr, i64) -> i64
      %ep = func.call @eg(%e, %c3) : (!llvm.ptr, i64) -> i64
      %es4 = llvm.getelementptr %e[4] : (!llvm.ptr) -> !llvm.ptr, i64
      %ed6 = llvm.getelementptr %e[6] : (!llvm.ptr) -> !llvm.ptr, i64
      %ss = llvm.call @ipa_eq(%es4, %src) : (!llvm.ptr, !llvm.ptr) -> i1
      %dd = llvm.call @ipa_eq(%ed6, %dst) : (!llvm.ptr, !llvm.ptr) -> i1
      %a = arith.cmpi eq, %ev6, %v6 : i64
      %b = arith.cmpi eq, %eid, %id : i64
      %c = arith.cmpi eq, %ep, %proto : i64
      %k1 = arith.andi %a, %b : i1
      %k2 = arith.andi %c, %ss : i1
      %k3 = arith.andi %k1, %k2 : i1
      %k4 = arith.andi %k3, %dd : i1
      %m = arith.andi %k4, %used : i1
      %n = arith.select %m, %i, %f : i64
      scf.yield %n : i64
    }
    %found = arith.cmpi sge, %hit, %c0 : i64
    %r = scf.if %found -> (i64) {
      scf.yield %hit : i64
    } else {
      %free = scf.for %i = %base to %lim step %c1 iter_args(%f = %m1) -> (i64) : i64 {
        %e = func.call @ent(%i) : (i64) -> !llvm.ptr
        %u = func.call @eg(%e, %c0) : (!llvm.ptr, i64) -> i64
        %fr = arith.cmpi eq, %u, %c0 : i64
        %none = arith.cmpi slt, %f, %c0 : i64
        %take = arith.andi %fr, %none : i1
        %n = arith.select %take, %i, %f : i64
        scf.yield %n : i64
      }
      %hasfree = arith.cmpi sge, %free, %c0 : i64
      %rr = scf.if %hasfree -> (i64) {
        %msz = arith.constant 1024 : i64
        %m = llvm.call @alloc_zeroed(%msz) : (i64) -> !llvm.ptr
        %mo = llvm.icmp "ne" %m, %null : !llvm.ptr
        %res = scf.if %mo -> (i64) {
          %e = func.call @ent(%free) : (i64) -> !llvm.ptr
          func.call @es(%e, %c0, %c1) : (!llvm.ptr, i64, i64) -> ()
          func.call @es(%e, %c1, %v6) : (!llvm.ptr, i64, i64) -> ()
          func.call @es(%e, %c2, %id) : (!llvm.ptr, i64, i64) -> ()
          func.call @es(%e, %c3, %proto) : (!llvm.ptr, i64, i64) -> ()
          %es4 = llvm.getelementptr %e[4] : (!llvm.ptr) -> !llvm.ptr, i64
          %ed6 = llvm.getelementptr %e[6] : (!llvm.ptr) -> !llvm.ptr, i64
          llvm.call @ipa_copy(%es4, %src) : (!llvm.ptr, !llvm.ptr) -> ()
          llvm.call @ipa_copy(%ed6, %dst) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @es(%e, %c8, %now) : (!llvm.ptr, i64, i64) -> ()
          func.call @es(%e, %c9, %m1) : (!llvm.ptr, i64, i64) -> ()
          func.call @es(%e, %c10, %c0) : (!llvm.ptr, i64, i64) -> ()
          %mi = llvm.ptrtoint %m : !llvm.ptr to i64
          func.call @es(%e, %c11, %mi) : (!llvm.ptr, i64, i64) -> ()
          func.call @es(%e, %c13, %c0) : (!llvm.ptr, i64, i64) -> ()
          func.call @es(%e, %c17, %c0) : (!llvm.ptr, i64, i64) -> ()
          scf.yield %free : i64
        } else {
          scf.yield %m1 : i64
        }
        scf.yield %res : i64
      } else {
        scf.yield %m1 : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // Inserts fragment p (payload offset in @pkt::@csum_start) into the
  // entry's offset-ordered list.  O(fragments held).
  func.func private @insert(%e: !llvm.ptr, %p: !llvm.ptr, %off: i64) {
    %c10 = arith.constant 10 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %slot0 = llvm.getelementptr %e[%c10] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    // slot: the word that links to the first fragment past off.
    %slot = scf.while (%s = %slot0) : (!llvm.ptr) -> !llvm.ptr {
      %c = llvm.load %s : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %c, %null : !llvm.ptr
      %before = scf.if %has -> (i1) {
        %co = layout.load %c, @pkt::@csum_start : !llvm.ptr -> i64
        %lt = arith.cmpi slt, %co, %off : i64
        scf.yield %lt : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%before) %s : !llvm.ptr
    } do {
    ^bb0(%s: !llvm.ptr):
      %c = llvm.load %s : !llvm.ptr -> !llvm.ptr
      %nx = layout.addr %c, @pkt::@frag : !llvm.ptr
      scf.yield %nx : !llvm.ptr
    }
    %next = llvm.load %slot : !llvm.ptr -> !llvm.ptr
    layout.store %next, %p, @pkt::@frag : !llvm.ptr, !llvm.ptr
    llvm.store %p, %slot : !llvm.ptr, !llvm.ptr
    return
  }

  // Turns a complete entry's fragments into the reassembled packet, a
  // fragment chain (no payload copy): the first fragment's buffer keeps
  // Ethernet and the unfragmentable part (IPv6: moved over the 8-byte
  // fragment header), with lengths fixed (IPv4: total length, fragment
  // field and checksum; IPv6: payload length and the Next Header byte);
  // the other fragments follow as its pieces.  Releases the entry.
  func.func private @assemble(%e: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c40 = arith.constant 40 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %total = func.call @eg(%e, %c9) : (!llvm.ptr, i64) -> i64
    %hb = func.call @eg(%e, %c12) : (!llvm.ptr, i64) -> i64
    %hlen = func.call @eg(%e, %c13) : (!llvm.ptr, i64) -> i64
    %v6 = func.call @eg(%e, %c1) : (!llvm.ptr, i64) -> i64
    %q = func.call @ep(%e, %c10) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @es(%e, %c10, %c0) : (!llvm.ptr, i64, i64) -> ()
    %pd = layout.load %q, @pkt::@data : !llvm.ptr -> i64
    %plen0 = layout.load %q, @pkt::@len : !llvm.ptr -> i64
    %start = arith.subi %pd, %hlen : i64
    %from = arith.subi %pd, %hb : i64
    %dstp = llvm.getelementptr %q[%start] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %srcp = llvm.getelementptr %q[%from] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u = llvm.call @memmove(%dstp, %srcp, %hlen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %start, %q, @pkt::@data : i64, !llvm.ptr
    %all = arith.addi %hlen, %total : i64
    layout.store %all, %q, @pkt::@len : i64, !llvm.ptr
    %fl = arith.subi %total, %plen0 : i64
    layout.store %fl, %q, @pkt::@frag_len : i64, !llvm.ptr
    layout.store %c0, %q, @pkt::@csum_start : i64, !llvm.ptr
    %d = llvm.call @pkt_frame(%q) : (!llvm.ptr) -> !llvm.ptr
    %h = llvm.getelementptr %d[%c14] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %unfrag = arith.subi %hlen, %c14 : i64
    %is6 = arith.cmpi ne, %v6, %c0 : i64
    scf.if %is6 {
      %nho = func.call @eg(%e, %c14) : (!llvm.ptr, i64) -> i64
      %nhv = func.call @eg(%e, %c15) : (!llvm.ptr, i64) -> i64
      %np = llvm.getelementptr %h[%nho] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %n8 = arith.trunci %nhv : i64 to i8
      llvm.store %n8, %np : i8, !llvm.ptr
      %pl0 = arith.subi %unfrag, %c40 : i64
      %pl = arith.addi %pl0, %total : i64
      %h4 = llvm.getelementptr %h[4] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be16_st(%h4, %pl) : (!llvm.ptr, i64) -> ()
    } else {
      %tot = arith.addi %unfrag, %total : i64
      %h2 = llvm.getelementptr %h[2] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be16_st(%h2, %tot) : (!llvm.ptr, i64) -> ()
      %h6 = llvm.getelementptr %h[6] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be16_st(%h6, %c0) : (!llvm.ptr, i64) -> ()
      %h10 = llvm.getelementptr %h[10] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be16_st(%h10, %c0) : (!llvm.ptr, i64) -> ()
      %s = llvm.call @inet_csum_add(%c0, %h, %unfrag) : (i64, !llvm.ptr, i64) -> i64
      %ck = llvm.call @inet_csum_fold(%s) : (i64) -> i64
      llvm.call @be16_st(%h10, %ck) : (!llvm.ptr, i64) -> ()
    }
    // The pieces no longer need their offsets.
    %first = layout.load %q, @pkt::@frag : !llvm.ptr -> !llvm.ptr
    %e2 = scf.while (%c = %first) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %c, %null : !llvm.ptr
      scf.condition(%more) %c : !llvm.ptr
    } do {
    ^bb0(%c: !llvm.ptr):
      layout.store %c0, %c, @pkt::@csum_start : i64, !llvm.ptr
      %nx = layout.load %c, @pkt::@frag : !llvm.ptr -> !llvm.ptr
      scf.yield %nx : !llvm.ptr
    }
    %ofl = func.call @eg(%e, %c16) : (!llvm.ptr, i64) -> i64
    %six = arith.constant 6 : i64
    %l2 = arith.andi %ofl, %six : i64
    %nfl = arith.ori %l2, %c16 : i64
    layout.store %nfl, %q, @pkt::@flags : i64, !llvm.ptr
    layout.store %c14, %q, @pkt::@l3_off : i64, !llvm.ptr
    func.call @release(%e) : (!llvm.ptr) -> ()
    return %q : !llvm.ptr
  }

  // Expiry of shard k's datagrams (its lock held).  @fr_timers[k] (an
  // @timer each) is armed while @fr_due[k] != 0, for the earliest expiry
  // of a datagram in the shard when it was armed; its callback expires the
  // shard and re-arms for the next one, so a stale datagram's buffers go
  // back within one timeout even when no further fragment arrives (at the
  // latest twice the timeout after its first fragment).

  // Releases the shard's datagrams older than their timeout.
  func.func private @expire_shard(%shard: i64, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %t4 = arith.constant 30000000000 : i64
    %t6 = arith.constant 60000000000 : i64
    %ways = layout.constant @IPFRAG_WAYS
    %base = arith.muli %shard, %ways : i64
    %lim = arith.addi %base, %ways : i64
    scf.for %i = %base to %lim step %c1 : i64 {
      %e = func.call @ent(%i) : (i64) -> !llvm.ptr
      %u = func.call @eg(%e, %c0) : (!llvm.ptr, i64) -> i64
      %used = arith.cmpi ne, %u, %c0 : i64
      %ev6 = func.call @eg(%e, %c1) : (!llvm.ptr, i64) -> i64
      %is6 = arith.cmpi ne, %ev6, %c0 : i64
      %tmo = arith.select %is6, %t6, %t4 : i64
      %born = func.call @eg(%e, %c8) : (!llvm.ptr, i64) -> i64
      %age = arith.subi %now, %born : i64
      %old = arith.cmpi sgt, %age, %tmo : i64
      %kill = arith.andi %used, %old : i1
      scf.if %kill {
        func.call @release(%e) : (!llvm.ptr) -> ()
        func.call @count(%c4) : (i64) -> ()
      }
    }
    return
  }

  // Arms the shard's timer for its earliest expiry unless it is armed or
  // the shard is empty.
  func.func private @shard_arm(%shard: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c48 = layout.size @timer
    %one_ns = arith.constant 1 : i64
    %t4 = arith.constant 30000000000 : i64
    %t6 = arith.constant 60000000000 : i64
    %max = arith.constant 9223372036854775807 : i64
    %gd = llvm.mlir.addressof @fr_due : !llvm.ptr
    %dp = llvm.getelementptr %gd[0, %shard] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x i64>
    %due = llvm.load %dp : !llvm.ptr -> i64
    %idle = arith.cmpi eq, %due, %c0 : i64
    scf.if %idle {
      %ways = layout.constant @IPFRAG_WAYS
      %base = arith.muli %shard, %ways : i64
      %lim = arith.addi %base, %ways : i64
      %nx = scf.for %i = %base to %lim step %c1 iter_args(%m = %max) -> (i64) : i64 {
        %e = func.call @ent(%i) : (i64) -> !llvm.ptr
        %u = func.call @eg(%e, %c0) : (!llvm.ptr, i64) -> i64
        %used = arith.cmpi ne, %u, %c0 : i64
        %ev6 = func.call @eg(%e, %c1) : (!llvm.ptr, i64) -> i64
        %is6 = arith.cmpi ne, %ev6, %c0 : i64
        %tmo = arith.select %is6, %t6, %t4 : i64
        %born = func.call @eg(%e, %c8) : (!llvm.ptr, i64) -> i64
        %at0 = arith.addi %born, %tmo : i64
        %at = arith.addi %at0, %one_ns : i64
        %m1 = arith.minsi %m, %at : i64
        %n = arith.select %used, %m1, %m : i64
        scf.yield %n : i64
      }
      %some = arith.cmpi ne, %nx, %max : i64
      scf.if %some {
        %gt = llvm.mlir.addressof @fr_timers : !llvm.ptr
        %o = arith.muli %shard, %c48 : i64
        %t = llvm.getelementptr %gt[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ok = llvm.call @timer_add(%t, %nx) : (!llvm.ptr, i64) -> i1
        %d = arith.select %ok, %nx, %c0 : i64
        llvm.store %d, %dp : i64, !llvm.ptr
      }
    }
    return
  }

  // Timer callback of shard k (interrupt context).
  func.func private @fr_timer(%arg: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %shard = llvm.ptrtoint %arg : !llvm.ptr to i64
    %o = arith.muli %shard, %c64 : i64
    %lks = llvm.mlir.addressof @fr_locks : !llvm.ptr
    %lk = llvm.getelementptr %lks[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %fl = native.irq_save
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %gd = llvm.mlir.addressof @fr_due : !llvm.ptr
    %dp = llvm.getelementptr %gd[0, %shard] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x i64>
    llvm.store %c0, %dp : i64, !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    func.call @expire_shard(%shard, %now) : (i64, i64) -> ()
    func.call @shard_arm(%shard) : (i64) -> ()
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return
  }

  func.func @ipfrag_init() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c48 = layout.size @timer
    %n = layout.constant @IPFRAG_SHARDS
    %gt = llvm.mlir.addressof @fr_timers : !llvm.ptr
    %fp = work.fn_addr @fr_timer
    scf.for %k = %c0 to %n step %c1 : i64 {
      %o = arith.muli %k, %c48 : i64
      %t = llvm.getelementptr %gt[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %a = llvm.inttoptr %k : i64 to !llvm.ptr
      llvm.call @timer_init(%t, %fp, %a) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  func.func @ipfrag_input(%pkt0: !llvm.ptr, %v6: i1, %id: i64, %off: i64, %more: i1, %hdrlen: i64, %unfrag: i64, %nhoff: i64, %nexthdr: i64) -> !llvm.ptr {
    %c4 = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    // A fragment that itself arrived as a chain (a jumbo MTU) is made
    // linear first: its buffer then holds the whole fragment.
    %pkt = llvm.call @pkt_pullup(%pkt0) : (!llvm.ptr) -> !llvm.ptr
    %got = llvm.icmp "ne" %pkt, %null : !llvm.ptr
    %r = scf.if %got -> (!llvm.ptr) {
      %q = func.call @frag_in(%pkt, %v6, %id, %off, %more, %hdrlen, %unfrag, %nhoff, %nexthdr) : (!llvm.ptr, i1, i64, i64, i1, i64, i64, i64, i64) -> !llvm.ptr
      scf.yield %q : !llvm.ptr
    } else {
      func.call @count(%c4) : (i64) -> ()
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func private @frag_in(%pkt: !llvm.ptr, %v6: i1, %id: i64, %off: i64, %more: i1, %hdrlen: i64, %unfrag: i64, %nhoff: i64, %nexthdr: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c64 = arith.constant 64 : i64
    %maxhdr = arith.constant 242 : i64
    %limit = arith.constant 65535 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %true = arith.constant true
    %false = arith.constant false
    %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
    %len = llvm.call @pkt_len(%pkt) : (!llvm.ptr) -> i64
    %h = llvm.getelementptr %f[%c14] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %src = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %dst = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    scf.if %v6 {
      %s = llvm.getelementptr %h[8] : (!llvm.ptr) -> !llvm.ptr, i8
      %d = llvm.getelementptr %h[24] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @ipa_copy(%src, %s) : (!llvm.ptr, !llvm.ptr) -> ()
      llvm.call @ipa_copy(%dst, %d) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      %s = llvm.getelementptr %h[12] : (!llvm.ptr) -> !llvm.ptr, i8
      %d = llvm.getelementptr %h[16] : (!llvm.ptr) -> !llvm.ptr, i8
      %s4 = llvm.call @be32_ld(%s) : (!llvm.ptr) -> i64
      %d4 = llvm.call @be32_ld(%d) : (!llvm.ptr) -> i64
      llvm.call @ipa_set4(%src, %s4) : (!llvm.ptr, i64) -> ()
      llvm.call @ipa_set4(%dst, %d4) : (!llvm.ptr, i64) -> ()
    }
    %v6i = arith.extui %v6 : i1 to i64
    // IPv6 keys ignore the upper-layer protocol (it may differ per
    // fragment only in malformed datagrams).
    %pkey = arith.select %v6, %c0, %nexthdr : i64
    %pay = arith.addi %c14, %hdrlen : i64
    %plen = arith.subi %len, %pay : i64
    %end = arith.addi %off, %plen : i64
    %rem = arith.andi %plen, %c7 : i64
    %aligned = arith.cmpi eq, %rem, %c0 : i64
    %last = arith.xori %more, %true : i1
    // Only the last fragment may be unaligned or empty (RFC 8200 §4.5;
    // an empty IPv4 fragment carries nothing either).
    %some = arith.cmpi ne, %plen, %c0 : i64
    %midok = arith.andi %aligned, %some : i1
    %shape0 = arith.ori %midok, %last : i1
    %inlim = arith.cmpi ule, %end, %limit : i64
    %pos = arith.cmpi sge, %plen, %c0 : i64
    %hfit = arith.cmpi ule, %unfrag, %maxhdr : i64
    %s1 = arith.andi %shape0, %inlim : i1
    %s2 = arith.andi %pos, %hfit : i1
    %shape = arith.andi %s1, %s2 : i1
    %now = llvm.call @monotonic_ns() : () -> i64
    // The datagram's shard: its lock and its IPFRAG_WAYS entries.
    %s8 = llvm.getelementptr %src[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %d8 = llvm.getelementptr %dst[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %sw = llvm.load %s8 {alignment = 1 : i64} : !llvm.ptr -> i64
    %dw = llvm.load %d8 {alignment = 1 : i64} : !llvm.ptr -> i64
    %kx0 = arith.xori %sw, %dw : i64
    %c32s = arith.constant 32 : i64
    %idh = arith.shli %id, %c32s : i64
    %kx1 = arith.xori %kx0, %idh : i64
    %kx2 = arith.xori %kx1, %pkey : i64
    %kh = llvm.call @mix64(%kx2) : (i64) -> i64
    %nsh = layout.constant @IPFRAG_SHARDS
    %nsh1 = arith.subi %nsh, %c1 : i64
    %shard = arith.andi %kh, %nsh1 : i64
    %ways = layout.constant @IPFRAG_WAYS
    %base = arith.muli %shard, %ways : i64
    %lim = arith.addi %base, %ways : i64
    %c64l = arith.constant 64 : i64
    %lo64 = arith.muli %shard, %c64l : i64
    %lks = llvm.mlir.addressof @fr_locks : !llvm.ptr
    %lk = llvm.getelementptr %lks[%lo64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %fl = native.irq_save
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    func.call @expire_shard(%shard, %now) : (i64, i64) -> ()
    // (reassembled packet or null, fragment kept by the entry)
    %out:2 = scf.if %shape -> (!llvm.ptr, i1) {
      %i = func.call @lookup(%base, %v6i, %id, %pkey, %src, %dst, %now) : (i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %found = arith.cmpi sge, %i, %c0 : i64
      %res:2 = scf.if %found -> (!llvm.ptr, i1) {
        %e = func.call @ent(%i) : (i64) -> !llvm.ptr
        %map = func.call @ep(%e, %c11) : (!llvm.ptr, i64) -> !llvm.ptr
        %lo = arith.shrui %off, %c3 : i64
        %end7 = arith.addi %end, %c7 : i64
        %hi = arith.shrui %end7, %c3 : i64
        %overlap = func.call @bits_any(%map, %lo, %hi) : (!llvm.ptr, i64, i64) -> i1
        %total0 = func.call @eg(%e, %c9) : (!llvm.ptr, i64) -> i64
        // A fragment past a known end, a last fragment ending before data
        // already held (any bit from its end block on), or a second
        // different end is bad; so is a datagram in more than
        // IPFRAG_PIECES = 64 fragments (each holds a buffer).  Without the
        // held-data check the pieces could add up to more than the end
        // and overflow the buffer pkt_pullup sizes from it.
        %known = arith.cmpi sge, %total0, %c0 : i64
        %past = arith.cmpi sgt, %end, %total0 : i64
        %bad1a = arith.andi %known, %past : i1
        %nbits = arith.constant 8192 : i64
        %short = scf.if %last -> (i1) {
          %x = func.call @bits_any(%map, %hi, %nbits) : (!llvm.ptr, i64, i64) -> i1
          scf.yield %x : i1
        } else {
          scf.yield %false : i1
        }
        %bad1 = arith.ori %bad1a, %short : i1
        %endne = arith.cmpi ne, %end, %total0 : i64
        %bad2a = arith.andi %known, %last : i1
        %bad2 = arith.andi %bad2a, %endne : i1
        %held = func.call @eg(%e, %c17) : (!llvm.ptr, i64) -> i64
        %full = arith.cmpi uge, %held, %c64 : i64
        %b12 = arith.ori %bad1, %bad2 : i1
        %b3 = arith.ori %b12, %full : i1
        %bad = arith.ori %b3, %overlap : i1
        %r2:2 = scf.if %bad -> (!llvm.ptr, i1) {
          func.call @release(%e) : (!llvm.ptr) -> ()
          func.call @count(%c4) : (i64) -> ()
          scf.yield %null, %false : !llvm.ptr, i1
        } else {
          %pf = layout.load %pkt, @pkt::@flags : !llvm.ptr -> i64
          // The fragment's buffer is kept: its frame now starts at the
          // payload.
          %d0 = layout.load %pkt, @pkt::@data : !llvm.ptr -> i64
          %d1 = arith.addi %d0, %pay : i64
          layout.store %d1, %pkt, @pkt::@data : i64, !llvm.ptr
          layout.store %plen, %pkt, @pkt::@len : i64, !llvm.ptr
          layout.store %off, %pkt, @pkt::@csum_start : i64, !llvm.ptr
          func.call @insert(%e, %pkt, %off) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          %held1 = arith.addi %held, %c1 : i64
          func.call @es(%e, %c17, %held1) : (!llvm.ptr, i64, i64) -> ()
          func.call @bits_set(%map, %lo, %hi) : (!llvm.ptr, i64, i64) -> ()
          scf.if %last {
            func.call @es(%e, %c9, %end) : (!llvm.ptr, i64, i64) -> ()
          }
          %first = arith.cmpi eq, %off, %c0 : i64
          scf.if %first {
            %hl = arith.addi %c14, %unfrag : i64
            func.call @es(%e, %c12, %pay) : (!llvm.ptr, i64, i64) -> ()
            func.call @es(%e, %c13, %hl) : (!llvm.ptr, i64, i64) -> ()
            func.call @es(%e, %c14, %nhoff) : (!llvm.ptr, i64, i64) -> ()
            func.call @es(%e, %c15, %nexthdr) : (!llvm.ptr, i64, i64) -> ()
            func.call @es(%e, %c16, %pf) : (!llvm.ptr, i64, i64) -> ()
          }
          %total = func.call @eg(%e, %c9) : (!llvm.ptr, i64) -> i64
          %hseen = func.call @eg(%e, %c13) : (!llvm.ptr, i64) -> i64
          %tk = arith.cmpi sge, %total, %c0 : i64
          %hk = arith.cmpi ne, %hseen, %c0 : i64
          %ready0 = arith.andi %tk, %hk : i1
          %complete = scf.if %ready0 -> (i1) {
            %t7 = arith.addi %total, %c7 : i64
            %nb = arith.shrui %t7, %c3 : i64
            %a = func.call @bits_all(%map, %c0, %nb) : (!llvm.ptr, i64, i64) -> i1
            scf.yield %a : i1
          } else {
            scf.yield %false : i1
          }
          %q = scf.if %complete -> (!llvm.ptr) {
            %p = func.call @assemble(%e) : (!llvm.ptr) -> !llvm.ptr
            scf.yield %p : !llvm.ptr
          } else {
            scf.yield %null : !llvm.ptr
          }
          scf.yield %q, %true : !llvm.ptr, i1
        }
        scf.yield %r2#0, %r2#1 : !llvm.ptr, i1
      } else {
        func.call @count(%c4) : (i64) -> ()
        scf.yield %null, %false : !llvm.ptr, i1
      }
      scf.yield %res#0, %res#1 : !llvm.ptr, i1
    } else {
      func.call @count(%c4) : (i64) -> ()
      scf.yield %null, %false : !llvm.ptr, i1
    }
    func.call @shard_arm(%shard) : (i64) -> ()
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    %kept = arith.xori %out#1, %true : i1
    scf.if %kept {
      llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
    }
    return %out#0 : !llvm.ptr
  }
}
