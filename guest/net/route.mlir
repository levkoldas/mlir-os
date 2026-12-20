// Link configuration and routing (spec §10.4): interface addresses, MTU,
// DNS and NTP servers, the route table and the path-MTU cache.
//
// Addresses and route destinations are 16-byte network-order buffers
// (IPv4-mapped for IPv4, see net/stack.mlir); prefix lengths count bits
// of that 128-bit form, so IPv4 /n is 96 + n.
//
// Routes.  Each route is a heap @route_entry.  An IPv4 route (IPv4-mapped
// destination, prefix >= 96) matches only IPv4 destinations and is keyed
// by its 32-bit address with prefix plen - 96; any other route matches
// only IPv6 destinations.  Longest-prefix match uses one Poptrie per
// family (H. Asai, Y. Ohara, "Poptrie: A Compressed Trie with Population
// Count for Fast and Scalable Software IP Routing Table Lookup", SIGCOMM
// 2015): a direct-pointing root of 2^PT_ROOT_BITS = 4096 slots (the
// paper's "Poptrie_s" with s = 12) holding, per slot, the longest route of
// at most 12 bits covering it and a sub-trie of the longer routes below
// it.  Sub-trie nodes have a 6-bit stride: a 64-bit `vector` marks chunks
// that continue in a child, a 64-bit `leafvec` marks where runs of equal
// leaves start (leaf compression), and children and leaves are contiguous
// arrays addressed by base + popcount (Algorithm 1); leaves are route
// pointers (null: fall back to the slot's default).  Lookup is O(W / 6)
// node visits (IPv4 <= 4, IPv6 <= 20) independent of the route count.
// Readers run under rcu_read_lock (sync/rcu.mlir); writers serialise on a
// lock and update copy-on-write: route_add / route_del build the new
// sorted route list (route_at's enumeration: longest prefix first, then
// lowest metric) and, for a route longer than 12 bits, rebuild only the
// sub-trie of its root slot from the list's routes in that slot (O(n)
// selection plus O(64 * routes) per sub-trie node built), publish it with
// a release store and free the replaced sub-trie, list and route after a
// grace period (call_rcu); a route of at most 12 bits rewrites the
// default pointers of the 2^(12 - plen) slots it covers (O(n + slots *
// short routes)).  The construction is controlled prefix expansion
// (Srinivasan & Varghese, TOCS 1999) per 6-bit level.  There is no fixed
// route limit: the list, sub-tries and roots grow on the heap (2 x 64 KiB
// of roots once a family has a route), bounded by memory and by 2^32
// nodes / leaves per sub-trie.  route_add replaces an entry with the same
// destination and prefix; when that entry already has the same gateway and
// metric nothing changes (no rebuild, nothing retired), so re-applying an
// unchanged configuration (a DHCP renewal) costs no memory churn.  An
// entry without gateway is on-link (next hop = destination).
//
// Addresses (at most 8) live in an immutable snapshot published through
// RCU (the copy-on-write the routes use; McKenney & Slingwine, "Read-Copy
// Update", 1998): readers -- net_addr_class on every received packet,
// source selection on every connect -- take only rcu_read_lock, with no
// lock, no interrupt masking and no shared write, so receive tasks on all
// CPUs never serialise on it; writers (DHCP, SLAAC, the shell) take
// @addr_lock, copy the 512-byte table, change and publish it (O(slots))
// and free the old copy after a grace period.  The IPv4 subnet broadcast
// address of each slot is precomputed at write time.  Adding an address
// also installs its on-link prefix route, deleting it removes that route.  The
// primary IPv4 address is the first IPv4 entry.  Source selection for a
// destination (a simplified RFC 6724): IPv4 uses the primary IPv4
// address, an IPv6 link-local or multicast destination the link-local
// address, any other IPv6 destination the first non-link-local IPv6
// address that is not deprecated (rule 3), else a deprecated one, else
// the link-local address.  Without a candidate the source is unspecified (0.0.0.0 or ::),
// which DHCP and duplicate-address detection rely on.
//
// Path MTU (RFC 1191 §6.3, RFC 8201 §4): pmtu_update lowers the MTU for one
// destination (clamped to at least 576 for IPv4 and 1280 for IPv6; raises
// are ignored); estimates expire after 10 minutes, after which pmtu_get
// returns the link MTU again.  pmtu_get runs for every transmitted IPv4 /
// IPv6 datagram on every CPU while updates are rare (ICMP reports), so the
// estimates live in a seqtab (net/seqtab.mlir: per-slot sequence locks,
// readers take no lock and write nothing shared; 128 slots, replacement
// by earliest expiry).
//
// API:
//   route_init()                     net_init: link MTU from the device,
//                                     the Poptrie roots
//   net_mtu() -> i64, net_set_mtu(m) -> 0|-EINVAL (68..device MTU)
//   net_addr_add(a16, plen) -> 0|-ENOSPC|-EINVAL|-ENOMEM
//   net_addr_del(a16) -> 0|-ENOENT|-ENOMEM
//   net_addr_set_deprecated(a16, dep) -> 0|-ENOENT|-ENOMEM   (RFC 4862 §5.5.4)
//   net_addr4() -> primary IPv4 (host order, 0 none)
//   net_addr_class(a16) -> bits      in one scan: 1 a16 is one of our
//       addresses, 2 a broadcast address (255.255.255.255 or the subnet
//       broadcast of one of our IPv4 prefixes), 4 some IPv4 address is
//       configured
//   net_addr_is_local(a16) -> i1     net_addr_class(a16) & 3 != 0
//   net_addr_at(i, out16) -> plen|-ENOENT   enumerate addresses
//   net_src_for(dst16, out16) -> 0|-EADDRNOTAVAIL (out set to unspecified)
//   route_add(dst16, plen, gw16|null, metric) -> 0|-EINVAL|-ENOMEM
//       (-EINVAL: plen > 128 or metric outside [0, 2^32))
//   route_del(dst16, plen) -> 0|-ENOENT|-ENOMEM
//   route_lookup(dst16, nexthop16, src16) -> 0|-ENETUNREACH
//   route_at(i, out56) -> 0|-ENOENT   enumerate routes, longest prefix
//       first: out = {dst 16, gw 16, plen 8, metric 8, has gateway 8}
//   route_stat(k) -> 0 routes, 1 Poptrie nodes, 2 Poptrie leaves, 3
//       sub-tries (-1 other k)
//   net_set_dns(i, a16|null, port), net_dns(i, out16) -> port|-ENOENT
//       (i < 4): DNS server i and its UDP port (53 unless a test points
//       the resolver at a host helper)
//   net_set_ntp(a16|null, port)    the configured SNTP server (net_config)
//   net_set_ntp_dhcp(a16|null)     the DHCP-provided one (option 42, port
//       123), used while none is configured
//   net_ntp(out16) -> port|-ENOENT  the SNTP server in effect
//   pmtu_get(dst16) -> mtu, pmtu_update(dst16, mtu)
module {
  llvm.mlir.global internal @rt_lock(0 : i32) {alignment = 8 : i64} : i32
  llvm.mlir.global internal @rt_table(0 : i64) {alignment = 8 : i64} : i64
  // Per-family Poptrie roots (@pt_root; 0 IPv4, 1 IPv6) and the lookup
  // structure's size: nodes, leaves, sub-tries.
  llvm.mlir.global internal @rt_roots(dense<0> : tensor<2xi64>) {alignment = 8 : i64} : !llvm.array<2 x i64>
  llvm.mlir.global internal @rt_stats(dense<0> : tensor<3xi64>) {alignment = 8 : i64} : !llvm.array<3 x i64>
  // Address writers' lock; readers use the RCU-published snapshot
  // @addr_snap (a heap @route_addr_table, guest/layout/route.mlir).
  llvm.mlir.global internal @addr_lock(0 : i32) {alignment = 8 : i64} : i32
  llvm.mlir.global internal @addr_snap() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  // ROUTE_DNS DNS server slots (@route_dns_table) and the NTP servers
  // (@route_ntp_table), all under @dns_lock.
  llvm.mlir.global internal @dns_lock(0 : i32) {alignment = 8 : i64} : i32
  llvm.mlir.global internal @dns(dense<0> : tensor<16xi64>) {alignment = 8 : i64} : !llvm.array<16 x i64>
  llvm.mlir.global internal @ntp(dense<0> : tensor<8xi64>) {alignment = 8 : i64} : !llvm.array<8 x i64>
  llvm.mlir.global internal @link_mtu(1500 : i64) {alignment = 8 : i64} : i64
  // Path-MTU estimates: a seqtab (net/seqtab.mlir) of {mtu, expiry ns}
  // keyed by FNV-1a of the address, created by route_init.
  llvm.mlir.global internal @pmtu() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @rcu_read_lock()
  llvm.func @rcu_read_unlock()
  llvm.func @call_rcu(!llvm.ptr, !llvm.ptr)
  llvm.func @be64_ld(!llvm.ptr) -> i64
  llvm.func @be64_st(!llvm.ptr, i64)
  llvm.func @ipa_is4(!llvm.ptr) -> i1
  llvm.func @ipa_eq(!llvm.ptr, !llvm.ptr) -> i1
  llvm.func @ipa_copy(!llvm.ptr, !llvm.ptr)
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @ipa_get4(!llvm.ptr) -> i64
  llvm.func @net_dev_mtu() -> i64
  llvm.func @fnv1a64(!llvm.ptr, i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @seqtab_create(i64, i64) -> !llvm.ptr
  llvm.func @seqtab_get(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @seqtab_put(!llvm.ptr, i64, !llvm.ptr, i64, i1) -> i64


  // Mask of the top `bits` (0..64) bits of a 64-bit half.
  func.func private @half_mask(%bits: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %all = arith.constant -1 : i64
    %b = arith.minsi %bits, %c64 : i64
    %b0 = arith.maxsi %b, %c0 : i64
    %none = arith.cmpi eq, %b0, %c0 : i64
    %full = arith.cmpi eq, %b0, %c64 : i64
    %sh = arith.subi %c64, %b0 : i64
    %shs = arith.select %none, %c0, %sh : i64
    %m = arith.shli %all, %shs : i64
    %m1 = arith.select %full, %all, %m : i64
    %r = arith.select %none, %c0, %m1 : i64
    return %r : i64
  }

  // out = a with every bit after plen cleared (set = false) or set.
  func.func private @prefix_apply(%out: !llvm.ptr, %a: !llvm.ptr, %plen: i64, %set: i1) {
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %all = arith.constant -1 : i64
    %ah = llvm.call @be64_ld(%a) : (!llvm.ptr) -> i64
    %a8 = llvm.getelementptr %a[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %al = llvm.call @be64_ld(%a8) : (!llvm.ptr) -> i64
    %mh = func.call @half_mask(%plen) : (i64) -> i64
    %lb = arith.subi %plen, %c64 : i64
    %ml = func.call @half_mask(%lb) : (i64) -> i64
    %nh = arith.xori %mh, %all : i64
    %nl = arith.xori %ml, %all : i64
    %ch = arith.andi %ah, %mh : i64
    %cl = arith.andi %al, %ml : i64
    %sh = arith.ori %ah, %nh : i64
    %sl = arith.ori %al, %nl : i64
    %h = arith.select %set, %sh, %ch : i64
    %l = arith.select %set, %sl, %cl : i64
    llvm.call @be64_st(%out, %h) : (!llvm.ptr, i64) -> ()
    %o8 = llvm.getelementptr %out[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be64_st(%o8, %l) : (!llvm.ptr, i64) -> ()
    return
  }

  //===-- link MTU and path MTU -----------------------------------------===//

  func.func @route_init() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m = llvm.call @net_dev_mtu() : () -> i64
    %g = llvm.mlir.addressof @link_mtu : !llvm.ptr
    llvm.store %m, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    // 128 slots of {mtu, expiry} (64 destinations expected at most).
    %pg = llvm.mlir.addressof @pmtu : !llvm.ptr
    %pt0 = func.call @pmtu_tab() : () -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %pt0, %null : !llvm.ptr
    scf.if %none {
      %c128 = arith.constant 128 : i64
      %c2 = arith.constant 2 : i64
      %pt = llvm.call @seqtab_create(%c128, %c2) : (i64, i64) -> !llvm.ptr
      llvm.store %pt, %pg atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    }
    // Both Poptrie roots now, so later route changes allocate only their
    // list and sub-tries.
    %lk = llvm.mlir.addressof @rt_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %r4 = func.call @root_make(%c0) : (i64) -> !llvm.ptr
    %r6 = func.call @root_make(%c1) : (i64) -> !llvm.ptr
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @net_mtu() -> i64 {
    %g = llvm.mlir.addressof @link_mtu : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @net_set_mtu(%m: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c68 = arith.constant 68 : i64
    %einval = arith.constant -22 : i64
    %dev = llvm.call @net_dev_mtu() : () -> i64
    %lo = arith.cmpi sge, %m, %c68 : i64
    %hi = arith.cmpi sle, %m, %dev : i64
    %ok = arith.andi %lo, %hi : i1
    scf.if %ok {
      %g = llvm.mlir.addressof @link_mtu : !llvm.ptr
      llvm.store %m, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    }
    %r = arith.select %ok, %c0, %einval : i64
    return %r : i64
  }

  func.func private @pmtu_key(%dst: !llvm.ptr) -> i64 {
    %c16 = arith.constant 16 : i64
    %k = llvm.call @fnv1a64(%dst, %c16) : (!llvm.ptr, i64) -> i64
    return %k : i64
  }

  func.func private @pmtu_tab() -> !llvm.ptr {
    %g = llvm.mlir.addressof @pmtu : !llvm.ptr
    %t = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %t : !llvm.ptr
  }

  // Per transmitted packet: a lock-free seqtab read (net/seqtab.mlir),
  // one load when no estimate was ever recorded.
  func.func @pmtu_get(%dst: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %link = func.call @net_mtu() : () -> i64
    %t = func.call @pmtu_tab() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %t, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
      %v = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
      %k = func.call @pmtu_key(%dst) : (!llvm.ptr) -> i64
      %f = llvm.call @seqtab_get(%t, %k, %v) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %rr = scf.if %f -> (i64) {
        %m = llvm.load %v {alignment = 8 : i64} : !llvm.ptr -> i64
        %ep = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %e = llvm.load %ep {alignment = 8 : i64} : !llvm.ptr -> i64
        %now = llvm.call @monotonic_ns() : () -> i64
        %live = arith.cmpi sgt, %e, %now : i64
        %lo = arith.minsi %m, %link : i64
        %x = arith.select %live, %lo, %link : i64
        scf.yield %x : i64
      } else {
        scf.yield %link : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %link : i64
    }
    return %r : i64
  }

  func.func @pmtu_update(%dst: !llvm.ptr, %mtu: i64) {
    %c1 = arith.constant 1 : i64
    %c576 = arith.constant 576 : i64
    %c1280 = arith.constant 1280 : i64
    %ten_min = arith.constant 600000000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %v4 = llvm.call @ipa_is4(%dst) : (!llvm.ptr) -> i1
    %floor = arith.select %v4, %c576, %c1280 : i64
    %m = arith.maxsi %mtu, %floor : i64
    %cur = func.call @pmtu_get(%dst) : (!llvm.ptr) -> i64
    %lower = arith.cmpi slt, %m, %cur : i64
    %t = func.call @pmtu_tab() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %t, %null : !llvm.ptr
    %go = arith.andi %lower, %has : i1
    scf.if %go {
      %v = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
      %now = llvm.call @monotonic_ns() : () -> i64
      %exp = arith.addi %now, %ten_min : i64
      llvm.store %m, %v {alignment = 8 : i64} : i64, !llvm.ptr
      %ep = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %exp, %ep {alignment = 8 : i64} : i64, !llvm.ptr
      %k = func.call @pmtu_key(%dst) : (!llvm.ptr) -> i64
      %true = arith.constant true
      %x = llvm.call @seqtab_put(%t, %k, %v, %exp, %true) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> i64
    }
    return
  }

  //===-- addresses -----------------------------------------------------===//

  // Readers (every received packet: net_addr_is_local; source selection)
  // see an immutable @route_addr_table snapshot published through RCU:
  // they take no lock and write no shared line.  Writers serialise on
  // @addr_lock, copy the snapshot, change the copy, publish it with a
  // release exchange and free the old one after a grace period.

  // The published snapshot (null: no address yet).  Under rcu_read_lock
  // or @addr_lock.
  func.func private @snap() -> !llvm.ptr {
    %g = llvm.mlir.addressof @addr_snap : !llvm.ptr
    %t = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %t : !llvm.ptr
  }

  // A private copy of the snapshot (zeroed when there is none); null when
  // memory runs out.  Under @addr_lock.
  func.func private @snap_copy() -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @route_addr_table
    %n = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %got = llvm.icmp "ne" %n, %null : !llvm.ptr
    %cur = func.call @snap() : () -> !llvm.ptr
    %had = llvm.icmp "ne" %cur, %null : !llvm.ptr
    %cp = arith.andi %got, %had : i1
    scf.if %cp {
      %x = llvm.call @memcpy(%n, %cur, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return %n : !llvm.ptr
  }

  // Publishes t; the replaced snapshot is freed after a grace period.
  // Under @addr_lock.
  func.func private @snap_publish(%t: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @addr_snap : !llvm.ptr
    %old = llvm.atomicrmw xchg %g, %t acq_rel : !llvm.ptr, !llvm.ptr
    %had = llvm.icmp "ne" %old, %null : !llvm.ptr
    scf.if %had {
      %f = llvm.mlir.addressof @free : !llvm.ptr
      llvm.call @call_rcu(%f, %old) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  func.func private @slot(%t: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = layout.addr %t, @route_addr_table::@slot[%i] : !llvm.ptr
    return %p : !llvm.ptr
  }

  // Index of the used slot of t holding a, else -1.
  func.func private @slot_of(%t: !llvm.ptr, %a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %na = layout.constant @ROUTE_ADDRS
    %r = scf.for %i = %c0 to %na step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %s = func.call @slot(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %used = layout.load %s, @route_addr::@used : !llvm.ptr -> i64
      %u = arith.cmpi ne, %used, %c0 : i64
      %sa = layout.addr %s, @route_addr::@addr : !llvm.ptr
      %same0 = llvm.call @ipa_eq(%sa, %a) : (!llvm.ptr, !llvm.ptr) -> i1
      %same = arith.andi %u, %same0 : i1
      %n = arith.select %same, %i, %f : i64
      scf.yield %n : i64
    }
    return %r : i64
  }

  func.func @net_addr_add(%a: !llvm.ptr, %plen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %na = layout.constant @ROUTE_ADDRS
    %c128 = arith.constant 128 : i64
    %c126 = arith.constant 126 : i64
    %m1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %okp = arith.cmpi ule, %plen, %c128 : i64
    %r = scf.if %okp -> (i64) {
      %lk = llvm.mlir.addressof @addr_lock : !llvm.ptr
      %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %t = func.call @snap_copy() : () -> !llvm.ptr
      %got = llvm.icmp "ne" %t, %null : !llvm.ptr
      %e = scf.if %got -> (i64) {
        // Same address: update its prefix; else the first free slot.
        %same = func.call @slot_of(%t, %a) : (!llvm.ptr, !llvm.ptr) -> i64
        %free = scf.for %i = %c0 to %na step %c1 iter_args(%f = %m1) -> (i64) : i64 {
          %s = func.call @slot(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %used = layout.load %s, @route_addr::@used : !llvm.ptr -> i64
          %fr = arith.cmpi eq, %used, %c0 : i64
          %none = arith.cmpi slt, %f, %c0 : i64
          %take = arith.andi %fr, %none : i1
          %n = arith.select %take, %i, %f : i64
          scf.yield %n : i64
        }
        %hs = arith.cmpi sge, %same, %c0 : i64
        %pick = arith.select %hs, %same, %free : i64
        %found = arith.cmpi sge, %pick, %c0 : i64
        %x = scf.if %found -> (i64) {
          %s = func.call @slot(%t, %pick) : (!llvm.ptr, i64) -> !llvm.ptr
          %sa = layout.addr %s, @route_addr::@addr : !llvm.ptr
          llvm.call @ipa_copy(%sa, %a) : (!llvm.ptr, !llvm.ptr) -> ()
          layout.store %plen, %s, @route_addr::@plen : i64, !llvm.ptr
          layout.store %c1, %s, @route_addr::@used : i64, !llvm.ptr
          layout.store %c0, %s, @route_addr::@deprecated : i64, !llvm.ptr
          // IPv4 subnet broadcast (host bits all ones) of a prefix
          // shorter than /31, precomputed for net_addr_is_local.
          %sb = layout.addr %s, @route_addr::@bcast : !llvm.ptr
          %true = arith.constant true
          func.call @prefix_apply(%sb, %a, %plen, %true) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
          %v4 = llvm.call @ipa_is4(%a) : (!llvm.ptr) -> i1
          %short = arith.cmpi ule, %plen, %c126 : i64
          %hb = arith.andi %v4, %short : i1
          %hbv = arith.extui %hb : i1 to i64
          layout.store %hbv, %s, @route_addr::@has_bcast : i64, !llvm.ptr
          func.call @snap_publish(%t) : (!llvm.ptr) -> ()
          scf.yield %c0 : i64
        } else {
          llvm.call @free(%t) : (!llvm.ptr) -> ()
          scf.yield %enospc : i64
        }
        scf.yield %x : i64
      } else {
        scf.yield %enomem : i64
      }
      llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
      %ok = arith.cmpi eq, %e, %c0 : i64
      %rr = scf.if %ok -> (i64) {
        %pre = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
        %false = arith.constant false
        func.call @prefix_apply(%pre, %a, %plen, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
        %x = func.call @route_add(%pre, %plen, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %e : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @net_addr_del(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %lk = llvm.mlir.addressof @addr_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %cur = func.call @snap() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %cur, %null : !llvm.ptr
    // Prefix length of the deleted address; -1 not present, -2 no memory.
    %plen = scf.if %has -> (i64) {
      %i = func.call @slot_of(%cur, %a) : (!llvm.ptr, !llvm.ptr) -> i64
      %found = arith.cmpi sge, %i, %c0 : i64
      %pl = scf.if %found -> (i64) {
        %t = func.call @snap_copy() : () -> !llvm.ptr
        %got = llvm.icmp "ne" %t, %null : !llvm.ptr
        %x = scf.if %got -> (i64) {
          %s = func.call @slot(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %p = layout.load %s, @route_addr::@plen : !llvm.ptr -> i64
          layout.store %c0, %s, @route_addr::@used : i64, !llvm.ptr
          func.call @snap_publish(%t) : (!llvm.ptr) -> ()
          scf.yield %p : i64
        } else {
          %m2 = arith.constant -2 : i64
          scf.yield %m2 : i64
        }
        scf.yield %x : i64
      } else {
        scf.yield %m1 : i64
      }
      scf.yield %pl : i64
    } else {
      scf.yield %m1 : i64
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    %found = arith.cmpi sge, %plen, %c0 : i64
    %r = scf.if %found -> (i64) {
      %pre = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
      %false = arith.constant false
      func.call @prefix_apply(%pre, %a, %plen, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
      %x = func.call @route_del(%pre, %plen) : (!llvm.ptr, i64) -> i64
      // The prefix route may have been removed already.
      %gone = arith.cmpi eq, %x, %enoent : i64
      %rr = arith.select %gone, %c0, %x : i64
      scf.yield %rr : i64
    } else {
      %oom = arith.cmpi eq, %plen, %enoent : i64
      %e = arith.select %oom, %enomem, %enoent : i64
      scf.yield %e : i64
    }
    return %r : i64
  }

  // RFC 4862 §5.5.4: a deprecated address stays valid but is used as the
  // source of new communication only when no preferred one exists.
  func.func @net_addr_set_deprecated(%a: !llvm.ptr, %dep: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %enoent = arith.constant -2 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %v = arith.extui %dep : i1 to i64
    %lk = llvm.mlir.addressof @addr_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %cur = func.call @snap() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %cur, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
      %i = func.call @slot_of(%cur, %a) : (!llvm.ptr, !llvm.ptr) -> i64
      %found = arith.cmpi sge, %i, %c0 : i64
      %x = scf.if %found -> (i64) {
        %s0 = func.call @slot(%cur, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %old = layout.load %s0, @route_addr::@deprecated : !llvm.ptr -> i64
        %same = arith.cmpi eq, %old, %v : i64
        %y = scf.if %same -> (i64) {
          scf.yield %c0 : i64
        } else {
          %t = func.call @snap_copy() : () -> !llvm.ptr
          %got = llvm.icmp "ne" %t, %null : !llvm.ptr
          %z = scf.if %got -> (i64) {
            %s = func.call @slot(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
            layout.store %v, %s, @route_addr::@deprecated : i64, !llvm.ptr
            func.call @snap_publish(%t) : (!llvm.ptr) -> ()
            scf.yield %c0 : i64
          } else {
            scf.yield %enomem : i64
          }
          scf.yield %z : i64
        }
        scf.yield %y : i64
      } else {
        scf.yield %enoent : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %enoent : i64
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  func.func @net_addr_at(%i: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %na = layout.constant @ROUTE_ADDRS
    %enoent = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %inr = arith.cmpi ult, %i, %na : i64
    %r = scf.if %inr -> (i64) {
      llvm.call @rcu_read_lock() : () -> ()
      %t = func.call @snap() : () -> !llvm.ptr
      %has = llvm.icmp "ne" %t, %null : !llvm.ptr
      %p = scf.if %has -> (i64) {
        %s = func.call @slot(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %used = layout.load %s, @route_addr::@used : !llvm.ptr -> i64
        %u = arith.cmpi ne, %used, %c0 : i64
        %q = scf.if %u -> (i64) {
          %sa = layout.addr %s, @route_addr::@addr : !llvm.ptr
          llvm.call @ipa_copy(%out, %sa) : (!llvm.ptr, !llvm.ptr) -> ()
          %pl = layout.load %s, @route_addr::@plen : !llvm.ptr -> i64
          scf.yield %pl : i64
        } else {
          scf.yield %enoent : i64
        }
        scf.yield %q : i64
      } else {
        scf.yield %enoent : i64
      }
      llvm.call @rcu_read_unlock() : () -> ()
      scf.yield %p : i64
    } else {
      scf.yield %enoent : i64
    }
    return %r : i64
  }

  // Scans the addresses: mode 0 primary IPv4, 1 link-local IPv6, 2 other
  // IPv6, 3 other IPv6 that is not deprecated.  Copies the first match to
  // out (with its prefix length); returns the prefix length or -1.
  func.func private @find_addr(%mode: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %na = layout.constant @ROUTE_ADDRS
    %m1 = arith.constant -1 : i64
    %ll = arith.constant 65152 : i64
    %llmask = arith.constant 65472 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    llvm.call @rcu_read_lock() : () -> ()
    %t = func.call @snap() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %t, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
     %rs = scf.for %i = %c0 to %na step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %s = func.call @slot(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %used = layout.load %s, @route_addr::@used : !llvm.ptr -> i64
      %u = arith.cmpi ne, %used, %c0 : i64
      %none = arith.cmpi slt, %f, %c0 : i64
      %live = arith.andi %u, %none : i1
      %sa = layout.addr %s, @route_addr::@addr : !llvm.ptr
      %v4 = llvm.call @ipa_is4(%sa) : (!llvm.ptr) -> i1
      %b0 = layout.load %s, @route_addr::@addr[%c0] : !llvm.ptr -> i8
      %b1 = layout.load %s, @route_addr::@addr[%c1] : !llvm.ptr -> i8
      %w0 = arith.extui %b0 : i8 to i64
      %w1 = arith.extui %b1 : i8 to i64
      %w0s = arith.shli %w0, %c8 : i64
      %w = arith.ori %w0s, %w1 : i64
      %wm = arith.andi %w, %llmask : i64
      %islink = arith.cmpi eq, %wm, %ll : i64
      %true = arith.constant true
      %v6 = arith.xori %v4, %true : i1
      %notlink = arith.xori %islink, %true : i1
      %m0 = arith.cmpi eq, %mode, %c0 : i64
      %m1b = arith.cmpi eq, %mode, %c1 : i64
      %m2 = arith.cmpi eq, %mode, %c2 : i64
      %k0 = arith.andi %m0, %v4 : i1
      %k1a = arith.andi %m1b, %v6 : i1
      %k1 = arith.andi %k1a, %islink : i1
      %c3m = arith.constant 3 : i64
      %m3 = arith.cmpi eq, %mode, %c3m : i64
      %dep = layout.load %s, @route_addr::@deprecated : !llvm.ptr -> i64
      %fresh = arith.cmpi eq, %dep, %c0 : i64
      %m3f = arith.andi %m3, %fresh : i1
      %m23 = arith.ori %m2, %m3f : i1
      %k2a = arith.andi %m23, %v6 : i1
      %k2 = arith.andi %k2a, %notlink : i1
      %k01 = arith.ori %k0, %k1 : i1
      %kind = arith.ori %k01, %k2 : i1
      %take = arith.andi %live, %kind : i1
      %res = scf.if %take -> (i64) {
        llvm.call @ipa_copy(%out, %sa) : (!llvm.ptr, !llvm.ptr) -> ()
        %pl = layout.load %s, @route_addr::@plen : !llvm.ptr -> i64
        scf.yield %pl : i64
      } else {
        scf.yield %f : i64
      }
      scf.yield %res : i64
     }
     scf.yield %rs : i64
    } else {
      scf.yield %m1 : i64
    }
    llvm.call @rcu_read_unlock() : () -> ()
    return %r : i64
  }

  func.func @net_addr4() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %a = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %p = func.call @find_addr(%c0, %a) : (i64, !llvm.ptr) -> i64
    %has = arith.cmpi sge, %p, %c0 : i64
    %r = scf.if %has -> (i64) {
      %v = llvm.call @ipa_get4(%a) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Per received packet: RCU read side only, O(ROUTE_ADDRS) compares.
  func.func @net_addr_class(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %na = layout.constant @ROUTE_ADDRS
    %bc = arith.constant 4294967295 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %v4 = llvm.call @ipa_is4(%a) : (!llvm.ptr) -> i1
    %x = llvm.call @ipa_get4(%a) : (!llvm.ptr) -> i64
    %isbc = arith.cmpi eq, %x, %bc : i64
    %lim = arith.andi %v4, %isbc : i1
    %k0 = arith.select %lim, %c2, %c0 : i64
    llvm.call @rcu_read_lock() : () -> ()
    %t = func.call @snap() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %t, %null : !llvm.ptr
    %k = scf.if %has -> (i64) {
      %h = scf.for %i = %c0 to %na step %c1 iter_args(%f = %k0) -> (i64) : i64 {
        %s = func.call @slot(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %used = layout.load %s, @route_addr::@used : !llvm.ptr -> i64
        %u = arith.cmpi ne, %used, %c0 : i64
        %sa = layout.addr %s, @route_addr::@addr : !llvm.ptr
        %eq0 = llvm.call @ipa_eq(%sa, %a) : (!llvm.ptr, !llvm.ptr) -> i1
        %hb = layout.load %s, @route_addr::@has_bcast : !llvm.ptr -> i64
        %hbt = arith.cmpi ne, %hb, %c0 : i64
        %sb = layout.addr %s, @route_addr::@bcast : !llvm.ptr
        %bcm = llvm.call @ipa_eq(%sb, %a) : (!llvm.ptr, !llvm.ptr) -> i1
        %b2 = arith.andi %hbt, %bcm : i1
        %s4 = llvm.call @ipa_is4(%sa) : (!llvm.ptr) -> i1
        %e1 = arith.select %eq0, %c1, %c0 : i64
        %e2 = arith.select %b2, %c2, %c0 : i64
        %e4 = arith.select %s4, %c4, %c0 : i64
        %e12 = arith.ori %e1, %e2 : i64
        %e = arith.ori %e12, %e4 : i64
        %eu = arith.select %u, %e, %c0 : i64
        %n = arith.ori %f, %eu : i64
        scf.yield %n : i64
      }
      scf.yield %h : i64
    } else {
      scf.yield %k0 : i64
    }
    llvm.call @rcu_read_unlock() : () -> ()
    return %k : i64
  }

  func.func @net_addr_is_local(%a: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %k = func.call @net_addr_class(%a) : (!llvm.ptr) -> i64
    %m = arith.andi %k, %c3 : i64
    %r = arith.cmpi ne, %m, %c0 : i64
    return %r : i1
  }

  func.func @net_src_for(%dst: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %ll = arith.constant 65152 : i64
    %llmask = arith.constant 65472 : i64
    %eaddr = arith.constant -99 : i64
    %v4 = llvm.call @ipa_is4(%dst) : (!llvm.ptr) -> i1
    %b0 = llvm.load %dst : !llvm.ptr -> i8
    %d1 = llvm.getelementptr %dst[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %b1 = llvm.load %d1 : !llvm.ptr -> i8
    %w0 = arith.extui %b0 : i8 to i64
    %w1 = arith.extui %b1 : i8 to i64
    %w0s = arith.shli %w0, %c8 : i64
    %w = arith.ori %w0s, %w1 : i64
    %wm = arith.andi %w, %llmask : i64
    %islink = arith.cmpi eq, %wm, %ll : i64
    %ff = arith.constant 255 : i64
    %ismc = arith.cmpi eq, %w0, %ff : i64
    %linkish = arith.ori %islink, %ismc : i1
    %m6 = arith.select %linkish, %c1, %c2 : i64
    %mode = arith.select %v4, %c0, %m6 : i64
    // Global destinations prefer a preferred address over a deprecated
    // one (RFC 4862 §5.5.4).
    %glob = arith.cmpi eq, %mode, %c2 : i64
    %c3 = arith.constant 3 : i64
    %mode1 = arith.select %glob, %c3, %mode : i64
    %p = func.call @find_addr(%mode1, %out) : (i64, !llvm.ptr) -> i64
    %found = arith.cmpi sge, %p, %c0 : i64
    %r = scf.if %found -> (i64) {
      scf.yield %c0 : i64
    } else {
      // Then a deprecated one, then link-local for global IPv6
      // destinations.
      %true = arith.constant true
      %v6 = arith.xori %v4, %true : i1
      %try = arith.andi %v6, %glob : i1
      %p2 = scf.if %try -> (i64) {
        %qd = func.call @find_addr(%c2, %out) : (i64, !llvm.ptr) -> i64
        %hd = arith.cmpi sge, %qd, %c0 : i64
        %q = scf.if %hd -> (i64) {
          scf.yield %qd : i64
        } else {
          %ql = func.call @find_addr(%c1, %out) : (i64, !llvm.ptr) -> i64
          scf.yield %ql : i64
        }
        scf.yield %q : i64
      } else {
        %m1 = arith.constant -1 : i64
        scf.yield %m1 : i64
      }
      %f2 = arith.cmpi sge, %p2, %c0 : i64
      %rr = scf.if %f2 -> (i64) {
        scf.yield %c0 : i64
      } else {
        %z = arith.constant 0 : i8
        %u = llvm.call @memset(%out, %z, %c16) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        scf.if %v4 {
          llvm.call @ipa_set4(%out, %c0) : (!llvm.ptr, i64) -> ()
        }
        scf.yield %eaddr : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  //===-- routes --------------------------------------------------------===//

  // Family of a new route: 0 IPv4 (IPv4-mapped destination, prefix
  // length >= 96), 1 IPv6.
  func.func private @route_fam(%e: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c96 = arith.constant 96 : i64
    %d = layout.addr %e, @route_entry::@dst : !llvm.ptr
    %v4 = llvm.call @ipa_is4(%d) : (!llvm.ptr) -> i1
    %pl = layout.load %e, @route_entry::@plen : !llvm.ptr -> i64
    %long = arith.cmpi uge, %pl, %c96 : i64
    %is4 = arith.andi %v4, %long : i1
    %f = arith.select %is4, %c0, %c1 : i64
    return %f : i64
  }

  // Left-aligned key bits of address a in family fam: IPv4 the 32-bit
  // address in the top of hi, IPv6 the 128 bits.
  func.func private @addr_key(%a: !llvm.ptr, %fam: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %v6 = arith.cmpi ne, %fam, %c0 : i64
    %r:2 = scf.if %v6 -> (i64, i64) {
      %hi = llvm.call @be64_ld(%a) : (!llvm.ptr) -> i64
      %a8 = llvm.getelementptr %a[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %lo = llvm.call @be64_ld(%a8) : (!llvm.ptr) -> i64
      scf.yield %hi, %lo : i64, i64
    } else {
      %v = llvm.call @ipa_get4(%a) : (!llvm.ptr) -> i64
      %hi = arith.shli %v, %c32 : i64
      scf.yield %hi, %c0 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // Caches route e's family, family prefix length and key (route_add).
  func.func private @route_key_fill(%e: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c96 = arith.constant 96 : i64
    %fam = func.call @route_fam(%e) : (!llvm.ptr) -> i64
    %pl = layout.load %e, @route_entry::@plen : !llvm.ptr -> i64
    %v4 = arith.cmpi eq, %fam, %c0 : i64
    %p4 = arith.subi %pl, %c96 : i64
    %kp = arith.select %v4, %p4, %pl : i64
    %ed = layout.addr %e, @route_entry::@dst : !llvm.ptr
    %key:2 = func.call @addr_key(%ed, %fam) : (!llvm.ptr, i64) -> (i64, i64)
    layout.store %fam, %e, @route_entry::@fam : i64, !llvm.ptr
    layout.store %kp, %e, @route_entry::@kplen : i64, !llvm.ptr
    layout.store %key#0, %e, @route_entry::@khi : i64, !llvm.ptr
    layout.store %key#1, %e, @route_entry::@klo : i64, !llvm.ptr
    return
  }

  func.func private @ent_fam(%e: !llvm.ptr) -> i64 {
    %f = layout.load %e, @route_entry::@fam : !llvm.ptr -> i64
    return %f : i64
  }

  // Prefix length of route e within its family's key.
  func.func private @ent_plen(%e: !llvm.ptr) -> i64 {
    %pl = layout.load %e, @route_entry::@kplen : !llvm.ptr -> i64
    return %pl : i64
  }

  func.func private @ent_key(%e: !llvm.ptr) -> (i64, i64) {
    %hi = layout.load %e, @route_entry::@khi : !llvm.ptr -> i64
    %lo = layout.load %e, @route_entry::@klo : !llvm.ptr -> i64
    return %hi, %lo : i64, i64
  }

  // Bits [d, d + 6) of the 128-bit key (hi, lo), zero beyond bit 128.
  func.func private @chunk(%hi: i64, %lo: i64, %d: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c58 = arith.constant 58 : i64
    %c64 = arith.constant 64 : i64
    %first = arith.cmpi slt, %d, %c64 : i64
    %w = scf.if %first -> (i64) {
      %zero = arith.cmpi eq, %d, %c0 : i64
      %v = scf.if %zero -> (i64) {
        scf.yield %hi : i64
      } else {
        %a = arith.shli %hi, %d : i64
        %s = arith.subi %c64, %d : i64
        %b = arith.shrui %lo, %s : i64
        %ab = arith.ori %a, %b : i64
        scf.yield %ab : i64
      }
      scf.yield %v : i64
    } else {
      %s = arith.subi %d, %c64 : i64
      %v = arith.shli %lo, %s : i64
      scf.yield %v : i64
    }
    %r = arith.shrui %w, %c58 : i64
    return %r : i64
  }

  // Root slot of a key: its top PT_ROOT_BITS bits.
  func.func private @root_slot(%hi: i64) -> i64 {
    %c64 = arith.constant 64 : i64
    %rb = layout.constant @PT_ROOT_BITS
    %s = arith.subi %c64, %rb : i64
    %r = arith.shrui %hi, %s : i64
    return %r : i64
  }

  // The family's root (null before its first route).
  func.func private @root_of(%fam: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @rt_roots : !llvm.ptr
    %p = llvm.getelementptr %g[0, %fam] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<2 x i64>
    %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %r = llvm.inttoptr %v : i64 to !llvm.ptr
    return %r : !llvm.ptr
  }

  // Writer: the family's root, created by route_init or, without a
  // device, by the first route of the family (null: no memory).
  func.func private @root_make(%fam: i64) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %r0 = func.call @root_of(%fam) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %r0, %null : !llvm.ptr
    %r = scf.if %none -> (!llvm.ptr) {
      %sz = layout.size @pt_root
      %n = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
      %g = llvm.mlir.addressof @rt_roots : !llvm.ptr
      %p = llvm.getelementptr %g[0, %fam] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<2 x i64>
      %v = llvm.ptrtoint %n : !llvm.ptr to i64
      llvm.store %v, %p atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      scf.yield %n : !llvm.ptr
    } else {
      scf.yield %r0 : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func private @stat_add(%k: i64, %d: i64) {
    %g = llvm.mlir.addressof @rt_stats : !llvm.ptr
    %p = llvm.getelementptr %g[0, %k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<3 x i64>
    %o = llvm.atomicrmw add %p, %d monotonic : !llvm.ptr, i64
    return
  }

  //===-- route list ------------------------------------------------------===//

  func.func private @vec_cur() -> !llvm.ptr {
    %g = llvm.mlir.addressof @rt_table : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %p = llvm.inttoptr %v : i64 to !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @vec_count(%v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %v, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
      %n = layout.load %v, @route_vec::@count : !llvm.ptr -> i64
      scf.yield %n : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Address of route pointer i of list v.
  func.func private @vec_slot(%v: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %h = layout.size @route_vec
    %b = llvm.getelementptr %v[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @vec_at(%v: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = func.call @vec_slot(%v, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %e = llvm.load %p : !llvm.ptr -> !llvm.ptr
    return %e : !llvm.ptr
  }

  // Enumeration order key: longest prefix first, then lowest metric.
  func.func private @ent_order(%e: !llvm.ptr) -> i64 {
    %c33 = arith.constant 33 : i64
    %c128 = arith.constant 128 : i64
    %pl = layout.load %e, @route_entry::@plen : !llvm.ptr -> i64
    %m = layout.load %e, @route_entry::@metric : !llvm.ptr -> i64
    %d = arith.subi %c128, %pl : i64
    %k = arith.shli %d, %c33 : i64
    %r = arith.ori %k, %m : i64
    return %r : i64
  }

  // Position of the route for (dst, plen) in v, or -1.
  func.func private @vec_find(%v: !llvm.ptr, %dst: !llvm.ptr, %plen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %n = func.call @vec_count(%v) : (!llvm.ptr) -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %e = func.call @vec_at(%v, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %pl = layout.load %e, @route_entry::@plen : !llvm.ptr -> i64
      %sp = arith.cmpi eq, %pl, %plen : i64
      %hit = scf.if %sp -> (i1) {
        %ed = layout.addr %e, @route_entry::@dst : !llvm.ptr
        %same = llvm.call @ipa_eq(%ed, %dst) : (!llvm.ptr, !llvm.ptr) -> i1
        scf.yield %same : i1
      } else {
        %no = arith.constant false
        scf.yield %no : i1
      }
      %res = arith.select %hit, %i, %f : i64
      scf.yield %res : i64
    }
    return %r : i64
  }

  // A copy of v without position `skip` (-1 none) and with `add` (null
  // none) at its order position; null when out of memory.
  func.func private @vec_edit(%v: !llvm.ptr, %skip: i64, %add: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = func.call @vec_count(%v) : (!llvm.ptr) -> i64
    %hasadd = llvm.icmp "ne" %add, %null : !llvm.ptr
    %hasskip = arith.cmpi sge, %skip, %c0 : i64
    %ai = arith.extui %hasadd : i1 to i64
    %si = arith.extui %hasskip : i1 to i64
    %n1 = arith.addi %n, %ai : i64
    %n2 = arith.subi %n1, %si : i64
    %h = layout.size @route_vec
    %b = arith.muli %n2, %c8 : i64
    %sz = arith.addi %h, %b : i64
    %nv = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %nv, %null : !llvm.ptr
    %false0 = arith.constant false
    scf.if %ok {
      layout.store %n2, %nv, @route_vec::@count : i64, !llvm.ptr
      layout.store %c0, %nv, @route_vec::@pad0 : i64, !llvm.ptr
      %max = arith.constant 9223372036854775807 : i64
      %ak = scf.if %hasadd -> (i64) {
        %k = func.call @ent_order(%add) : (!llvm.ptr) -> i64
        scf.yield %k : i64
      } else {
        scf.yield %max : i64
      }
      // Copy in order, inserting `add` before the first larger key.
      %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%o = %c0, %done = %false0) -> (i64, i1) : i64 {
        %e = func.call @vec_at(%v, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %k = func.call @ent_order(%e) : (!llvm.ptr) -> i64
        %later = arith.cmpi sgt, %k, %ak : i64
        %t = arith.constant true
        %nd = arith.xori %done, %t : i1
        %ins0 = arith.andi %later, %nd : i1
        %ins = arith.andi %ins0, %hasadd : i1
        %o1 = scf.if %ins -> (i64) {
          %q = func.call @vec_slot(%nv, %o) : (!llvm.ptr, i64) -> !llvm.ptr
          llvm.store %add, %q : !llvm.ptr, !llvm.ptr
          %oo = arith.addi %o, %c1 : i64
          scf.yield %oo : i64
        } else {
          scf.yield %o : i64
        }
        %d1 = arith.ori %done, %ins : i1
        %drop = arith.cmpi eq, %i, %skip : i64
        %o2 = scf.if %drop -> (i64) {
          scf.yield %o1 : i64
        } else {
          %q = func.call @vec_slot(%nv, %o1) : (!llvm.ptr, i64) -> !llvm.ptr
          llvm.store %e, %q : !llvm.ptr, !llvm.ptr
          %oo = arith.addi %o1, %c1 : i64
          scf.yield %oo : i64
        }
        scf.yield %o2, %d1 : i64, i1
      }
      %t2 = arith.constant true
      %notyet = arith.xori %res#1, %t2 : i1
      %tail = arith.andi %notyet, %hasadd : i1
      scf.if %tail {
        %q = func.call @vec_slot(%nv, %res#0) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.store %add, %q : !llvm.ptr, !llvm.ptr
      }
    }
    return %nv : !llvm.ptr
  }

  // Routes of v in family fam whose family prefix length satisfies
  // (long ? > PT_ROOT_BITS and in root slot `slot` : <= PT_ROOT_BITS),
  // copied into a new heap array; returns (array, count), array null when
  // out of memory.
  func.func private @vec_select(%v: !llvm.ptr, %fam: i64, %long: i1, %slot: i64) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %rb = layout.constant @PT_ROOT_BITS
    %n = func.call @vec_count(%v) : (!llvm.ptr) -> i64
    %n1 = arith.maxsi %n, %c1 : i64
    %sz = arith.muli %n1, %c8 : i64
    %a = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %a, %null : !llvm.ptr
    %cnt = scf.if %ok -> (i64) {
      %m = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0) -> (i64) : i64 {
        %e = func.call @vec_at(%v, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %f = func.call @ent_fam(%e) : (!llvm.ptr) -> i64
        %same = arith.cmpi eq, %f, %fam : i64
        %pl = func.call @ent_plen(%e) : (!llvm.ptr) -> i64
        %isl = arith.cmpi sgt, %pl, %rb : i64
        %kind = arith.cmpi eq, %isl, %long : i1
        %key:2 = func.call @ent_key(%e) : (!llvm.ptr) -> (i64, i64)
        %s = func.call @root_slot(%key#0) : (i64) -> i64
        %ss = arith.cmpi eq, %s, %slot : i64
        %t = arith.constant true
        %nl = arith.xori %long, %t : i1
        %slotok = arith.ori %ss, %nl : i1
        %p0 = arith.andi %same, %kind : i1
        %pick = arith.andi %p0, %slotok : i1
        %k1 = scf.if %pick -> (i64) {
          %q = llvm.getelementptr %a[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          llvm.store %e, %q : !llvm.ptr, !llvm.ptr
          %kk = arith.addi %k, %c1 : i64
          scf.yield %kk : i64
        } else {
          scf.yield %k : i64
        }
        scf.yield %k1 : i64
      }
      scf.yield %m : i64
    } else {
      scf.yield %c0 : i64
    }
    return %a, %cnt : !llvm.ptr, i64
  }

  //===-- Poptrie construction --------------------------------------------===//

  // Reserves n records of `esz` bytes in a growable array (doubling);
  // returns the first index or -1 when out of memory.
  func.func private @pb_grow(%pb: !llvm.ptr, %which: i64, %n: i64, %esz: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %isn = arith.cmpi eq, %which, %c0 : i64
    %buf = scf.if %isn -> (!llvm.ptr) {
      %b = layout.load %pb, @pt_build::@nodes : !llvm.ptr -> !llvm.ptr
      scf.yield %b : !llvm.ptr
    } else {
      %b = layout.load %pb, @pt_build::@leaves : !llvm.ptr -> !llvm.ptr
      scf.yield %b : !llvm.ptr
    }
    %cap = scf.if %isn -> (i64) {
      %v = layout.load %pb, @pt_build::@ncap : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      %v = layout.load %pb, @pt_build::@lcap : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    %used = scf.if %isn -> (i64) {
      %v = layout.load %pb, @pt_build::@nnodes : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      %v = layout.load %pb, @pt_build::@nleaves : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    %need = arith.addi %used, %n : i64
    %fits = arith.cmpi sle, %need, %cap : i64
    %nb = scf.if %fits -> (!llvm.ptr) {
      scf.yield %buf : !llvm.ptr
    } else {
      %d = arith.muli %cap, %c2 : i64
      %d1 = arith.maxsi %d, %need : i64
      %ncap = arith.maxsi %d1, %c16 : i64
      %bytes = arith.muli %ncap, %esz : i64
      %fresh = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %ok = llvm.icmp "ne" %fresh, %null : !llvm.ptr
      scf.if %ok {
        %ob = arith.muli %used, %esz : i64
        %u = llvm.call @memcpy(%fresh, %buf, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %had = llvm.icmp "ne" %buf, %null : !llvm.ptr
        scf.if %had {
          llvm.call @free(%buf) : (!llvm.ptr) -> ()
        }
        scf.if %isn {
          layout.store %fresh, %pb, @pt_build::@nodes : !llvm.ptr, !llvm.ptr
          layout.store %ncap, %pb, @pt_build::@ncap : i64, !llvm.ptr
        } else {
          layout.store %fresh, %pb, @pt_build::@leaves : !llvm.ptr, !llvm.ptr
          layout.store %ncap, %pb, @pt_build::@lcap : i64, !llvm.ptr
        }
      }
      scf.yield %fresh : !llvm.ptr
    }
    %got = llvm.icmp "ne" %nb, %null : !llvm.ptr
    %r = scf.if %got -> (i64) {
      scf.if %isn {
        layout.store %need, %pb, @pt_build::@nnodes : i64, !llvm.ptr
      } else {
        layout.store %need, %pb, @pt_build::@nleaves : i64, !llvm.ptr
      }
      scf.yield %used : i64
    } else {
      scf.yield %m1 : i64
    }
    return %r : i64
  }

  func.func private @pb_node(%pb: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %b = layout.load %pb, @pt_build::@nodes : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @pt_node
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %b[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Fills node idx for depth d (key bits [d, d + 6)) from the routes
  // r[0, n) (all longer than d, all matching the node's prefix), whose
  // chunks without a longer route inherit `inh`; recurses into children.
  // False when out of memory.  O(64 * n) per node.
  func.func private @pt_build_node(%pb: !llvm.ptr, %idx: i64, %d: i64, %r: !llvm.ptr, %n: i64, %inh: !llvm.ptr, %fam: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %v4 = arith.cmpi eq, %fam, %c0 : i64
    %width = arith.select %v4, %c32, %c128 : i64
    %d6 = arith.addi %d, %c6 : i64
    %leaf = llvm.alloca %c64 x !llvm.ptr : (i64) -> !llvm.ptr
    %tmp = llvm.alloca %c64 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %j = %c0 to %c64 step %c1 : i64 {
      %q = llvm.getelementptr %leaf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %inh, %q : !llvm.ptr, !llvm.ptr
    }
    // Controlled prefix expansion: shorter prefixes first, so longer ones
    // overwrite them.
    %d1 = arith.addi %d, %c1 : i64
    %pend0 = arith.addi %d6, %c1 : i64
    %wl = arith.addi %width, %c1 : i64
    %pend = arith.minsi %pend0, %wl : i64
    scf.for %p = %d1 to %pend step %c1 : i64 {
      scf.for %i = %c0 to %n step %c1 : i64 {
        %rp = llvm.getelementptr %r[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %e = llvm.load %rp : !llvm.ptr -> !llvm.ptr
        %pl = func.call @ent_plen(%e) : (!llvm.ptr) -> i64
        %eq = arith.cmpi eq, %pl, %p : i64
        scf.if %eq {
          %key:2 = func.call @ent_key(%e) : (!llvm.ptr) -> (i64, i64)
          %c = func.call @chunk(%key#0, %key#1, %d) : (i64, i64, i64) -> i64
          %sh = arith.subi %d6, %p : i64
          %span = arith.shli %c1, %sh : i64
          %end = arith.addi %c, %span : i64
          scf.for %j = %c to %end step %c1 : i64 {
            %q = llvm.getelementptr %leaf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            llvm.store %e, %q : !llvm.ptr, !llvm.ptr
          }
        }
      }
    }
    // Chunks continued by a longer route become child nodes.
    %vec = scf.for %i = %c0 to %n step %c1 iter_args(%vv = %c0) -> (i64) : i64 {
      %rp = llvm.getelementptr %r[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %e = llvm.load %rp : !llvm.ptr -> !llvm.ptr
      %pl = func.call @ent_plen(%e) : (!llvm.ptr) -> i64
      %long = arith.cmpi sgt, %pl, %d6 : i64
      %nv = scf.if %long -> (i64) {
        %key:2 = func.call @ent_key(%e) : (!llvm.ptr) -> (i64, i64)
        %c = func.call @chunk(%key#0, %key#1, %d) : (i64, i64, i64) -> i64
        %bit = arith.shli %c1, %c : i64
        %o = arith.ori %vv, %bit : i64
        scf.yield %o : i64
      } else {
        scf.yield %vv : i64
      }
      scf.yield %nv : i64
    }
    // Leaf compression: one leaf per run of equal leaves.
    %lv:3 = scf.for %j = %c0 to %c64 step %c1 iter_args(%lvec = %c0, %nl = %c0, %prev = %null) -> (i64, i64, !llvm.ptr) : i64 {
      %b = arith.shrui %vec, %j : i64
      %b1 = arith.andi %b, %c1 : i64
      %isleaf = arith.cmpi eq, %b1, %c0 : i64
      %q = llvm.getelementptr %leaf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %e = llvm.load %q : !llvm.ptr -> !llvm.ptr
      %first = arith.cmpi eq, %nl, %c0 : i64
      %diff = llvm.icmp "ne" %e, %prev : !llvm.ptr
      %new0 = arith.ori %first, %diff : i1
      %new = arith.andi %isleaf, %new0 : i1
      %res:3 = scf.if %new -> (i64, i64, !llvm.ptr) {
        %t = llvm.getelementptr %tmp[%nl] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %e, %t : !llvm.ptr, !llvm.ptr
        %bit = arith.shli %c1, %j : i64
        %l2 = arith.ori %lvec, %bit : i64
        %n2 = arith.addi %nl, %c1 : i64
        scf.yield %l2, %n2, %e : i64, i64, !llvm.ptr
      } else {
        scf.yield %lvec, %nl, %prev : i64, i64, !llvm.ptr
      }
      scf.yield %res#0, %res#1, %res#2 : i64, i64, !llvm.ptr
    }
    %ptrsz = arith.constant 8 : i64
    %b0 = func.call @pb_grow(%pb, %c1, %lv#1, %ptrsz) : (!llvm.ptr, i64, i64, i64) -> i64
    %nch = llvm.intr.ctpop(%vec) : (i64) -> i64
    %nsz = layout.size @pt_node
    %b1 = func.call @pb_grow(%pb, %c0, %nch, %nsz) : (!llvm.ptr, i64, i64, i64) -> i64
    %ok0 = arith.cmpi sge, %b0, %c0 : i64
    %ok1 = arith.cmpi sge, %b1, %c0 : i64
    %ok = arith.andi %ok0, %ok1 : i1
    %res = scf.if %ok -> (i1) {
      %lb = layout.load %pb, @pt_build::@leaves : !llvm.ptr -> !llvm.ptr
      %ld = llvm.getelementptr %lb[%b0] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %lbytes = arith.muli %lv#1, %ptrsz : i64
      %u = llvm.call @memcpy(%ld, %tmp, %lbytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %node = func.call @pb_node(%pb, %idx) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %vec, %node, @pt_node::@vector : i64, !llvm.ptr
      layout.store %lv#0, %node, @pt_node::@leafvec : i64, !llvm.ptr
      %b0w = arith.trunci %b0 : i64 to i32
      %b1w = arith.trunci %b1 : i64 to i32
      layout.store %b0w, %node, @pt_node::@base0 : i32, !llvm.ptr
      layout.store %b1w, %node, @pt_node::@base1 : i32, !llvm.ptr
      // Children in chunk order, each with the routes continuing there.
      %n1 = arith.maxsi %n, %c1 : i64
      %csz = arith.muli %n1, %c8 : i64
      %sub = llvm.call @alloc(%csz) : (i64) -> !llvm.ptr
      %sok = llvm.icmp "ne" %sub, %null : !llvm.ptr
      %all = scf.if %sok -> (i1) {
        %fin:2 = scf.for %j = %c0 to %c64 step %c1 iter_args(%k = %c0, %good = %true) -> (i64, i1) : i64 {
          %b = arith.shrui %vec, %j : i64
          %bb = arith.andi %b, %c1 : i64
          %child = arith.cmpi ne, %bb, %c0 : i64
          %go = arith.andi %child, %good : i1
          %r2:2 = scf.if %go -> (i64, i1) {
            %m = scf.for %i = %c0 to %n step %c1 iter_args(%cnt = %c0) -> (i64) : i64 {
              %rp = llvm.getelementptr %r[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
              %e = llvm.load %rp : !llvm.ptr -> !llvm.ptr
              %pl = func.call @ent_plen(%e) : (!llvm.ptr) -> i64
              %long = arith.cmpi sgt, %pl, %d6 : i64
              %nc = scf.if %long -> (i64) {
                %key:2 = func.call @ent_key(%e) : (!llvm.ptr) -> (i64, i64)
                %c = func.call @chunk(%key#0, %key#1, %d) : (i64, i64, i64) -> i64
                %here = arith.cmpi eq, %c, %j : i64
                %x = scf.if %here -> (i64) {
                  %sp = llvm.getelementptr %sub[%cnt] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
                  llvm.store %e, %sp : !llvm.ptr, !llvm.ptr
                  %c2 = arith.addi %cnt, %c1 : i64
                  scf.yield %c2 : i64
                } else {
                  scf.yield %cnt : i64
                }
                scf.yield %x : i64
              } else {
                scf.yield %cnt : i64
              }
              scf.yield %nc : i64
            }
            %q = llvm.getelementptr %leaf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            %ci = llvm.load %q : !llvm.ptr -> !llvm.ptr
            %cidx = arith.addi %b1, %k : i64
            %cok = func.call @pt_build_node(%pb, %cidx, %d6, %sub, %m, %ci, %fam) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i1
            %k1 = arith.addi %k, %c1 : i64
            scf.yield %k1, %cok : i64, i1
          } else {
            scf.yield %k, %good : i64, i1
          }
          scf.yield %r2#0, %r2#1 : i64, i1
        }
        llvm.call @free(%sub) : (!llvm.ptr) -> ()
        scf.yield %fin#1 : i1
      } else {
        scf.yield %false : i1
      }
      scf.yield %all : i1
    } else {
      scf.yield %false : i1
    }
    return %res : i1
  }

  // The sub-trie of routes r[0, n) (all longer than PT_ROOT_BITS, all in
  // one root slot): (trie, ok); trie null when n is 0, ok false when out
  // of memory.
  func.func private @pt_build_sub(%r: !llvm.ptr, %n: i64, %fam: i64) -> (!llvm.ptr, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %empty = arith.cmpi eq, %n, %c0 : i64
    %res:2 = scf.if %empty -> (!llvm.ptr, i1) {
      scf.yield %null, %true : !llvm.ptr, i1
    } else {
      %pbsz = layout.size @pt_build
      %pb = llvm.alloca %pbsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %z = arith.constant 0 : i8
      %u0 = llvm.call @memset(%pb, %z, %pbsz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %nsz = layout.size @pt_node
      %root = func.call @pb_grow(%pb, %c0, %c1, %nsz) : (!llvm.ptr, i64, i64, i64) -> i64
      %rok = arith.cmpi sge, %root, %c0 : i64
      %rb = layout.constant @PT_ROOT_BITS
      %built = scf.if %rok -> (i1) {
        %b = func.call @pt_build_node(%pb, %c0, %rb, %r, %n, %null, %fam) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i1
        scf.yield %b : i1
      } else {
        scf.yield %false : i1
      }
      %nn = layout.load %pb, @pt_build::@nnodes : !llvm.ptr -> i64
      %nl = layout.load %pb, @pt_build::@nleaves : !llvm.ptr -> i64
      %nodes = layout.load %pb, @pt_build::@nodes : !llvm.ptr -> !llvm.ptr
      %leaves = layout.load %pb, @pt_build::@leaves : !llvm.ptr -> !llvm.ptr
      %r2:2 = scf.if %built -> (!llvm.ptr, i1) {
        %hsz = layout.size @pt_trie
        %nb = arith.muli %nn, %nsz : i64
        %lb = arith.muli %nl, %c8 : i64
        %s1 = arith.addi %hsz, %nb : i64
        %sz = arith.addi %s1, %lb : i64
        %t = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
        %tok = llvm.icmp "ne" %t, %null : !llvm.ptr
        scf.if %tok {
          layout.store %nn, %t, @pt_trie::@nnodes : i64, !llvm.ptr
          layout.store %nl, %t, @pt_trie::@nleaves : i64, !llvm.ptr
          %np = llvm.getelementptr %t[%hsz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %u1 = llvm.call @memcpy(%np, %nodes, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %lp = llvm.getelementptr %t[%s1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %u2 = llvm.call @memcpy(%lp, %leaves, %lb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        }
        scf.yield %t, %tok : !llvm.ptr, i1
      } else {
        scf.yield %null, %false : !llvm.ptr, i1
      }
      %hn = llvm.icmp "ne" %nodes, %null : !llvm.ptr
      scf.if %hn {
        llvm.call @free(%nodes) : (!llvm.ptr) -> ()
      }
      %hl = llvm.icmp "ne" %leaves, %null : !llvm.ptr
      scf.if %hl {
        llvm.call @free(%leaves) : (!llvm.ptr) -> ()
      }
      scf.yield %r2#0, %r2#1 : !llvm.ptr, i1
    }
    return %res#0, %res#1 : !llvm.ptr, i1
  }

  // Longest route of `short`[0, n) (family prefixes <= PT_ROOT_BITS)
  // covering root slot s, or null.
  func.func private @slot_best(%short: !llvm.ptr, %n: i64, %fam: i64, %s: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rb = layout.constant @PT_ROOT_BITS
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%best = %null, %bl = %m1) -> (!llvm.ptr, i64) : i64 {
      %rp = llvm.getelementptr %short[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %e = llvm.load %rp : !llvm.ptr -> !llvm.ptr
      %pl = func.call @ent_plen(%e) : (!llvm.ptr) -> i64
      %key:2 = func.call @ent_key(%e) : (!llvm.ptr) -> (i64, i64)
      %top = func.call @root_slot(%key#0) : (i64) -> i64
      %sh = arith.subi %rb, %pl : i64
      %x = arith.xori %top, %s : i64
      %xs = arith.shrui %x, %sh : i64
      %cov = arith.cmpi eq, %xs, %c0 : i64
      %longer = arith.cmpi sgt, %pl, %bl : i64
      %take = arith.andi %cov, %longer : i1
      %nb = arith.select %take, %e, %best : !llvm.ptr
      %nl = arith.select %take, %pl, %bl : i64
      scf.yield %nb, %nl : !llvm.ptr, i64
    }
    return %res#0 : !llvm.ptr
  }

  // Brings family fam's lookup structure in line with route list v after
  // a change of route e (e is in v unless it was deleted): a route of at
  // most PT_ROOT_BITS rewrites the default pointers of the root slots it
  // covers, a longer one rebuilds the sub-trie of its slot (copy-on-write,
  // published with a release store; the old one is freed after an RCU
  // grace period).  0 or -ENOMEM (nothing changed).
  func.func private @pt_update(%v: !llvm.ptr, %e: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rb = layout.constant @PT_ROOT_BITS
    %fam = func.call @ent_fam(%e) : (!llvm.ptr) -> i64
    %root = func.call @root_make(%fam) : (i64) -> !llvm.ptr
    %hasroot = llvm.icmp "ne" %root, %null : !llvm.ptr
    %r = scf.if %hasroot -> (i64) {
      %pl = func.call @ent_plen(%e) : (!llvm.ptr) -> i64
      %key:2 = func.call @ent_key(%e) : (!llvm.ptr) -> (i64, i64)
      %slot = func.call @root_slot(%key#0) : (i64) -> i64
      %long = arith.cmpi sgt, %pl, %rb : i64
      %sel:2 = func.call @vec_select(%v, %fam, %long, %slot) : (!llvm.ptr, i64, i1, i64) -> (!llvm.ptr, i64)
      %selok = llvm.icmp "ne" %sel#0, %null : !llvm.ptr
      %rr = scf.if %selok -> (i64) {
        %x = scf.if %long -> (i64) {
          %t:2 = func.call @pt_build_sub(%sel#0, %sel#1, %fam) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i1)
          %y = scf.if %t#1 -> (i64) {
            %sp = layout.addr %root, @pt_root::@sub[%slot] : !llvm.ptr
            %ti = llvm.ptrtoint %t#0 : !llvm.ptr to i64
            %old = llvm.atomicrmw xchg %sp, %ti acq_rel : !llvm.ptr, i64
            %hasnew = llvm.icmp "ne" %t#0, %null : !llvm.ptr
            scf.if %hasnew {
              %nn = layout.load %t#0, @pt_trie::@nnodes : !llvm.ptr -> i64
              %nl = layout.load %t#0, @pt_trie::@nleaves : !llvm.ptr -> i64
              func.call @stat_add(%c0, %nn) : (i64, i64) -> ()
              func.call @stat_add(%c1, %nl) : (i64, i64) -> ()
              func.call @stat_add(%c2, %c1) : (i64, i64) -> ()
            }
            %had = arith.cmpi ne, %old, %c0 : i64
            scf.if %had {
              %op = llvm.inttoptr %old : i64 to !llvm.ptr
              %nn = layout.load %op, @pt_trie::@nnodes : !llvm.ptr -> i64
              %nl = layout.load %op, @pt_trie::@nleaves : !llvm.ptr -> i64
              %mn = arith.subi %c0, %nn : i64
              %ml = arith.subi %c0, %nl : i64
              %m1 = arith.constant -1 : i64
              func.call @stat_add(%c0, %mn) : (i64, i64) -> ()
              func.call @stat_add(%c1, %ml) : (i64, i64) -> ()
              func.call @stat_add(%c2, %m1) : (i64, i64) -> ()
              %f = llvm.mlir.addressof @free : !llvm.ptr
              llvm.call @call_rcu(%f, %op) : (!llvm.ptr, !llvm.ptr) -> ()
            }
            scf.yield %c0 : i64
          } else {
            scf.yield %enomem : i64
          }
          scf.yield %y : i64
        } else {
          %span0 = arith.subi %rb, %pl : i64
          %span = arith.shli %c1, %span0 : i64
          %fs = arith.shrui %slot, %span0 : i64
          %base = arith.shli %fs, %span0 : i64
          %end = arith.addi %base, %span : i64
          scf.for %s = %base to %end step %c1 : i64 {
            %b = func.call @slot_best(%sel#0, %sel#1, %fam, %s) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
            %dp = layout.addr %root, @pt_root::@def[%s] : !llvm.ptr
            %bi = llvm.ptrtoint %b : !llvm.ptr to i64
            llvm.store %bi, %dp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
          }
          scf.yield %c0 : i64
        }
        llvm.call @free(%sel#0) : (!llvm.ptr) -> ()
        scf.yield %x : i64
      } else {
        scf.yield %enomem : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %enomem : i64
    }
    return %r : i64
  }

  // Publishes route list nv and retires the previous one.
  func.func private @vec_publish(%nv: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %g = llvm.mlir.addressof @rt_table : !llvm.ptr
    %ni = llvm.ptrtoint %nv : !llvm.ptr to i64
    %old = llvm.atomicrmw xchg %g, %ni acq_rel : !llvm.ptr, i64
    %had = arith.cmpi ne, %old, %c0 : i64
    scf.if %had {
      %op = llvm.inttoptr %old : i64 to !llvm.ptr
      %f = llvm.mlir.addressof @free : !llvm.ptr
      llvm.call @call_rcu(%f, %op) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  func.func @route_add(%dst: !llvm.ptr, %plen: i64, %gw: !llvm.ptr, %metric: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %mlim = arith.constant 4294967296 : i64
    %okpl = arith.cmpi ule, %plen, %c128 : i64
    %okm = arith.cmpi ult, %metric, %mlim : i64
    %okp = arith.andi %okpl, %okm : i1
    %r = scf.if %okp -> (i64) {
      %esz = layout.size @route_entry
      %e = llvm.call @alloc_zeroed(%esz) : (i64) -> !llvm.ptr
      %eok = llvm.icmp "ne" %e, %null : !llvm.ptr
      %rr = scf.if %eok -> (i64) {
        %ed = layout.addr %e, @route_entry::@dst : !llvm.ptr
        %false = arith.constant false
        func.call @prefix_apply(%ed, %dst, %plen, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
        %hasgw = llvm.icmp "ne" %gw, %null : !llvm.ptr
        scf.if %hasgw {
          %g16 = layout.addr %e, @route_entry::@gw : !llvm.ptr
          llvm.call @ipa_copy(%g16, %gw) : (!llvm.ptr, !llvm.ptr) -> ()
          layout.store %c1, %e, @route_entry::@has_gw : i64, !llvm.ptr
        }
        layout.store %plen, %e, @route_entry::@plen : i64, !llvm.ptr
        layout.store %metric, %e, @route_entry::@metric : i64, !llvm.ptr
        func.call @route_key_fill(%e) : (!llvm.ptr) -> ()
        %lk = llvm.mlir.addressof @rt_lock : !llvm.ptr
        %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
        %v = func.call @vec_cur() : () -> !llvm.ptr
        %old = func.call @vec_find(%v, %ed, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        // An identical route (destination, prefix, gateway, metric: the
        // bytes before @pad0) is already in place: nothing to rebuild.
        %had0 = arith.cmpi sge, %old, %c0 : i64
        %same = scf.if %had0 -> (i1) {
          %oe = func.call @vec_at(%v, %old) : (!llvm.ptr, i64) -> !llvm.ptr
          %n = layout.offset @route_entry::@pad0
          %d = llvm.call @memcmp(%oe, %e, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
          %z32 = arith.constant 0 : i32
          %eq = arith.cmpi eq, %d, %z32 : i32
          scf.yield %eq : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %res = scf.if %same -> (i64) {
          llvm.call @free(%e) : (!llvm.ptr) -> ()
          scf.yield %c0 : i64
        } else {
          %nv = func.call @vec_edit(%v, %old, %e) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
          %nvok = llvm.icmp "ne" %nv, %null : !llvm.ptr
          %res1 = scf.if %nvok -> (i64) {
            %u = func.call @pt_update(%nv, %e) : (!llvm.ptr, !llvm.ptr) -> i64
            %uok = arith.cmpi eq, %u, %c0 : i64
            scf.if %uok {
              func.call @vec_publish(%nv) : (!llvm.ptr) -> ()
              scf.if %had0 {
                %oe = func.call @vec_at(%v, %old) : (!llvm.ptr, i64) -> !llvm.ptr
                %f = llvm.mlir.addressof @free : !llvm.ptr
                llvm.call @call_rcu(%f, %oe) : (!llvm.ptr, !llvm.ptr) -> ()
              }
            } else {
              llvm.call @free(%nv) : (!llvm.ptr) -> ()
              llvm.call @free(%e) : (!llvm.ptr) -> ()
            }
            scf.yield %u : i64
          } else {
            llvm.call @free(%e) : (!llvm.ptr) -> ()
            scf.yield %enomem : i64
          }
          scf.yield %res1 : i64
        }
        llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
        scf.yield %res : i64
      } else {
        scf.yield %enomem : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @route_del(%dst: !llvm.ptr, %plen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pre = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %false = arith.constant false
    func.call @prefix_apply(%pre, %dst, %plen, %false) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    %lk = llvm.mlir.addressof @rt_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %v = func.call @vec_cur() : () -> !llvm.ptr
    %i = func.call @vec_find(%v, %pre, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %found = arith.cmpi sge, %i, %c0 : i64
    %r = scf.if %found -> (i64) {
      %e = func.call @vec_at(%v, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %nv = func.call @vec_edit(%v, %i, %null) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      %nvok = llvm.icmp "ne" %nv, %null : !llvm.ptr
      %rr = scf.if %nvok -> (i64) {
        %u = func.call @pt_update(%nv, %e) : (!llvm.ptr, !llvm.ptr) -> i64
        %uok = arith.cmpi eq, %u, %c0 : i64
        scf.if %uok {
          func.call @vec_publish(%nv) : (!llvm.ptr) -> ()
          %f = llvm.mlir.addressof @free : !llvm.ptr
          llvm.call @call_rcu(%f, %e) : (!llvm.ptr, !llvm.ptr) -> ()
        } else {
          llvm.call @free(%nv) : (!llvm.ptr) -> ()
        }
        scf.yield %u : i64
      } else {
        scf.yield %enomem : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %enoent : i64
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  // Poptrie lookup in sub-trie t (Asai & Ohara Algorithm 1): per 6-bit
  // chunk v, a set bit v of the node's vector descends to child base1 +
  // popcnt(vector & mask(v)) - 1, else the leaf base0 + popcnt(leafvec &
  // mask(v)) - 1 is the answer (mask(v) = bits 0..v).
  func.func private @pt_lookup(%t: !llvm.ptr, %hi: i64, %lo: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %m1 = arith.constant -1 : i64
    %hsz = layout.size @pt_trie
    %nsz = layout.size @pt_node
    %nn = layout.load %t, @pt_trie::@nnodes : !llvm.ptr -> i64
    %nodes = llvm.getelementptr %t[%hsz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %nb = arith.muli %nn, %nsz : i64
    %leaves = llvm.getelementptr %nodes[%nb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %rb = layout.constant @PT_ROOT_BITS
    %res:3 = scf.while (%n = %c0, %d = %rb, %leaf = %m1) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi slt, %leaf, %c0 : i64
      scf.condition(%more) %n, %d, %leaf : i64, i64, i64
    } do {
    ^bb0(%n: i64, %d: i64, %leaf: i64):
      %o = arith.muli %n, %nsz : i64
      %node = llvm.getelementptr %nodes[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = func.call @chunk(%hi, %lo, %d) : (i64, i64, i64) -> i64
      %vec = layout.load %node, @pt_node::@vector : !llvm.ptr -> i64
      %s = arith.shli %c2, %v : i64
      %mask = arith.subi %s, %c1 : i64
      %b = arith.shrui %vec, %v : i64
      %b1 = arith.andi %b, %c1 : i64
      %inner = arith.cmpi ne, %b1, %c0 : i64
      %r:3 = scf.if %inner -> (i64, i64, i64) {
        %base1 = layout.load %node, @pt_node::@base1 : !llvm.ptr -> i32
        %b1x = arith.extui %base1 : i32 to i64
        %vm = arith.andi %vec, %mask : i64
        %k = llvm.intr.ctpop(%vm) : (i64) -> i64
        %i0 = arith.addi %b1x, %k : i64
        %i = arith.subi %i0, %c1 : i64
        %d6 = arith.addi %d, %c6 : i64
        scf.yield %i, %d6, %m1 : i64, i64, i64
      } else {
        %base0 = layout.load %node, @pt_node::@base0 : !llvm.ptr -> i32
        %b0x = arith.extui %base0 : i32 to i64
        %lv = layout.load %node, @pt_node::@leafvec : !llvm.ptr -> i64
        %lm = arith.andi %lv, %mask : i64
        %k = llvm.intr.ctpop(%lm) : (i64) -> i64
        %i0 = arith.addi %b0x, %k : i64
        %i = arith.subi %i0, %c1 : i64
        scf.yield %n, %d, %i : i64, i64, i64
      }
      scf.yield %r#0, %r#1, %r#2 : i64, i64, i64
    }
    %lp = llvm.getelementptr %leaves[%res#2] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %e = llvm.load %lp : !llvm.ptr -> !llvm.ptr
    return %e : !llvm.ptr
  }

  func.func @route_lookup(%dst: !llvm.ptr, %nh: !llvm.ptr, %src: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enet = arith.constant -101 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d4 = llvm.call @ipa_is4(%dst) : (!llvm.ptr) -> i1
    %fam = arith.select %d4, %c0, %c1 : i64
    %key:2 = func.call @addr_key(%dst, %fam) : (!llvm.ptr, i64) -> (i64, i64)
    %slot = func.call @root_slot(%key#0) : (i64) -> i64
    llvm.call @rcu_read_lock() : () -> ()
    %root = func.call @root_of(%fam) : (i64) -> !llvm.ptr
    %hasroot = llvm.icmp "ne" %root, %null : !llvm.ptr
    %e = scf.if %hasroot -> (!llvm.ptr) {
      %sp = layout.addr %root, @pt_root::@sub[%slot] : !llvm.ptr
      %si = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %hassub = arith.cmpi ne, %si, %c0 : i64
      %e1 = scf.if %hassub -> (!llvm.ptr) {
        %t = llvm.inttoptr %si : i64 to !llvm.ptr
        %x = func.call @pt_lookup(%t, %key#0, %key#1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        scf.yield %x : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      %miss = llvm.icmp "eq" %e1, %null : !llvm.ptr
      %e2 = scf.if %miss -> (!llvm.ptr) {
        %dp = layout.addr %root, @pt_root::@def[%slot] : !llvm.ptr
        %di = llvm.load %dp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %dptr = llvm.inttoptr %di : i64 to !llvm.ptr
        scf.yield %dptr : !llvm.ptr
      } else {
        scf.yield %e1 : !llvm.ptr
      }
      scf.yield %e2 : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    %found = llvm.icmp "ne" %e, %null : !llvm.ptr
    %r = scf.if %found -> (i64) {
      %hg = layout.load %e, @route_entry::@has_gw : !llvm.ptr -> i64
      %hasgw = arith.cmpi ne, %hg, %c0 : i64
      %g16 = layout.addr %e, @route_entry::@gw : !llvm.ptr
      %via = arith.select %hasgw, %g16, %dst : !llvm.ptr
      llvm.call @ipa_copy(%nh, %via) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %enet : i64
    }
    llvm.call @rcu_read_unlock() : () -> ()
    %ok = arith.cmpi eq, %r, %c0 : i64
    %hs = llvm.icmp "ne" %src, %null : !llvm.ptr
    %fill = arith.andi %ok, %hs : i1
    scf.if %fill {
      %x = func.call @net_src_for(%dst, %src) : (!llvm.ptr, !llvm.ptr) -> i64
    }
    return %r : i64
  }

  func.func @route_at(%i: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    // route_at's record: every field before the entry's padding.
    %rlen = layout.offset @route_entry::@pad0
    %enoent = arith.constant -2 : i64
    llvm.call @rcu_read_lock() : () -> ()
    %v = func.call @vec_cur() : () -> !llvm.ptr
    %n = func.call @vec_count(%v) : (!llvm.ptr) -> i64
    %in = arith.cmpi ult, %i, %n : i64
    %r = scf.if %in -> (i64) {
      %e = func.call @vec_at(%v, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %u = llvm.call @memcpy(%out, %e, %rlen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %c0 : i64
    } else {
      scf.yield %enoent : i64
    }
    llvm.call @rcu_read_unlock() : () -> ()
    return %r : i64
  }

  func.func @route_stat(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %m1 = arith.constant -1 : i64
    %ok = arith.cmpi ult, %k, %c4 : i64
    %isn = arith.cmpi eq, %k, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %v = scf.if %isn -> (i64) {
        llvm.call @rcu_read_lock() : () -> ()
        %vv = func.call @vec_cur() : () -> !llvm.ptr
        %n = func.call @vec_count(%vv) : (!llvm.ptr) -> i64
        llvm.call @rcu_read_unlock() : () -> ()
        scf.yield %n : i64
      } else {
        %j = arith.subi %k, %c1 : i64
        %g = llvm.mlir.addressof @rt_stats : !llvm.ptr
        %p = llvm.getelementptr %g[0, %j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<3 x i64>
        %x = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        scf.yield %x : i64
      }
      scf.yield %v : i64
    } else {
      scf.yield %m1 : i64
    }
    return %r : i64
  }

  //===-- DNS and NTP servers -----------------------------------------===//

  // Server slot s (under @dns_lock): set (a16 non-null) or clear.
  func.func private @srv_set(%s: !llvm.ptr, %a: !llvm.ptr, %port: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lk = llvm.mlir.addressof @dns_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %null = llvm.mlir.zero : !llvm.ptr
    %set = llvm.icmp "ne" %a, %null : !llvm.ptr
    scf.if %set {
      %sa = layout.addr %s, @route_server::@addr : !llvm.ptr
      llvm.call @ipa_copy(%sa, %a) : (!llvm.ptr, !llvm.ptr) -> ()
      layout.store %c1, %s, @route_server::@used : i64, !llvm.ptr
      layout.store %port, %s, @route_server::@port : i64, !llvm.ptr
    } else {
      layout.store %c0, %s, @route_server::@used : i64, !llvm.ptr
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  // Server slot s: address to out16, port | -ENOENT.
  func.func private @srv_get(%s: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enoent = arith.constant -2 : i64
    %lk = llvm.mlir.addressof @dns_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %used = layout.load %s, @route_server::@used : !llvm.ptr -> i64
    %u = arith.cmpi ne, %used, %c0 : i64
    scf.if %u {
      %sa = layout.addr %s, @route_server::@addr : !llvm.ptr
      llvm.call @ipa_copy(%out, %sa) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    %port = layout.load %s, @route_server::@port : !llvm.ptr -> i64
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    %r = arith.select %u, %port, %enoent : i64
    return %r : i64
  }

  func.func @net_set_dns(%i: i64, %a: !llvm.ptr, %port: i64) {
    %nd = layout.constant @ROUTE_DNS
    %inr = arith.cmpi ult, %i, %nd : i64
    scf.if %inr {
      %g = llvm.mlir.addressof @dns : !llvm.ptr
      %s = layout.addr %g, @route_dns_table::@slot[%i] : !llvm.ptr
      func.call @srv_set(%s, %a, %port) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }

  func.func @net_dns(%i: i64, %out: !llvm.ptr) -> i64 {
    %nd = layout.constant @ROUTE_DNS
    %enoent = arith.constant -2 : i64
    %inr = arith.cmpi ult, %i, %nd : i64
    %r = scf.if %inr -> (i64) {
      %g = llvm.mlir.addressof @dns : !llvm.ptr
      %s = layout.addr %g, @route_dns_table::@slot[%i] : !llvm.ptr
      %p = func.call @srv_get(%s, %out) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %p : i64
    } else {
      scf.yield %enoent : i64
    }
    return %r : i64
  }

  func.func @net_set_ntp(%a: !llvm.ptr, %port: i64) {
    %g = llvm.mlir.addressof @ntp : !llvm.ptr
    %s = layout.addr %g, @route_ntp_table::@configured : !llvm.ptr
    func.call @srv_set(%s, %a, %port) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  func.func @net_set_ntp_dhcp(%a: !llvm.ptr) {
    %c123 = arith.constant 123 : i64
    %g = llvm.mlir.addressof @ntp : !llvm.ptr
    %s = layout.addr %g, @route_ntp_table::@dhcp : !llvm.ptr
    func.call @srv_set(%s, %a, %c123) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  func.func @net_ntp(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %g = llvm.mlir.addressof @ntp : !llvm.ptr
    %s = layout.addr %g, @route_ntp_table::@configured : !llvm.ptr
    %p = func.call @srv_get(%s, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %none = arith.cmpi slt, %p, %c0 : i64
    %r = scf.if %none -> (i64) {
      %d = layout.addr %g, @route_ntp_table::@dhcp : !llvm.ptr
      %q = func.call @srv_get(%d, %out) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %q : i64
    } else {
      scf.yield %p : i64
    }
    return %r : i64
  }
}
