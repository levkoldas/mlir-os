// IPv6 (RFC 8200), ICMPv6 (RFC 4443), Neighbor Discovery (RFC 4861),
// stateless address autoconfiguration (RFC 4862) with stable opaque
// interface identifiers (RFC 7217) and multicast listener messages (MLDv2,
// RFC 3810, and MLDv1, RFC 2710; the membership state machine shared with
// IGMP is net/igmp.mlir) for the Ethernet interface (spec §10.4).
//
// Input (ip6_input, ethertype 0x86DD, view l3_off = 14).  Version 6, the
// Payload Length fits the frame (the frame is trimmed to it, RFC 8200 §3),
// the source is not multicast, loopback (RFC 4291 §2.5.3) or IPv4-mapped,
// and the destination is one of our addresses (net_addr_is_local) or a
// multicast group we joined (flag bit 6; net/igmp.mlir mc_joined:
// all-nodes ff02::1, the solicited-node groups ff02::1:ffXX:XXXX of our
// addresses and the groups applications joined; other groups are dropped
// and counted).
// The extension header chain is walked in order (RFC 8200 §4):
//   Hop-by-Hop only directly after the IPv6 header (§4.3), otherwise
//     Parameter Problem code 1 at the Next Header byte that named it;
//   Hop-by-Hop / Destination Options TLVs (§4.2): Pad1, PadN, and unknown
//     options by the two high bits of their type: 00 skip, 01 discard,
//     10 discard + Parameter Problem code 2 at the option, 11 the same
//     unless the destination was multicast; a TLV overrunning its header
//     discards;
//   Routing (§4.4): segments left 0 is skipped, otherwise Parameter
//     Problem code 0 at the Routing Type (no routing type is implemented;
//     type 0 is deprecated by RFC 5095);
//   Fragment (§4.5): atomic fragments (offset 0, M 0) are processed in
//     place (RFC 6946); others are checked (a non-last fragment's length is
//     a multiple of 8, else Parameter Problem code 0 at Payload Length;
//     offset + length <= 65535, else code 0 at the Fragment Offset; the
//     first fragment carries the whole extension header chain, else code 3
//     with pointer 0, RFC 7112 §5) and handed to ipfrag_input
//     (net/ip4.mlir, RFC 5722 overlap discard); a completed datagram
//     re-enters input;
//   No Next Header (59, §4.7) discards; a chain running past the payload
//     discards.
// Then l4_off / proto / l4_len, flag bit 3 and nh_off at pkt +120
// (@pkt::@gso: frame offset of the Next Header byte naming proto) are set
// and ip_deliver dispatches.  O(header bytes) per packet.
//
// Output (ip6_output, frame at the L4 header).  Link-local and multicast
// destinations are on-link; others use route_lookup.  Source selection
// (RFC 6724 simplified, net_src_for): link-local for link-local and
// multicast destinations, else a global/ULA address; an explicit source
// wins, an unspecified selected source fails with -EADDRNOTAVAIL.  The L4
// checksum is filled (offloaded unless fragmenting), the 40-byte header is
// prepended (hop limit 255 for ND messages, else the RA's Cur Hop Limit,
// default 64; traffic class = the ECN codepoint from pkt flags bits 8-9,
// RFC 3168 §5).  Datagrams longer than pmtu_get(dst) (and not GSO) fail
// with -EMSGSIZE when pkt flag bit 10 (don't fragment) is set (a TCP
// segment is also reported to TCP as a local Packet Too Big), else are
// fragmented (§4.5) into pieces of floor((mtu - 48) / 8) * 8 payload bytes
// with a 32-bit Identification from the hashed per-destination counters
// of net/ip4.mlir ip_ident (RFC 7739 §5.3.2).  Link layer:
// multicast to 33:33 + the low 32 bits (RFC 2464 §7); our own address
// loops back into net_input; everything else via the neighbor cache.
// Multicast is not looped back.
//
// Neighbor Discovery (RFC 4861).  Cache: a seqtab (net/seqtab.mlir) of
// 128 slots (64 neighbors expected) keyed by FNV-1a of the address (the
// value holds the full address, a mismatch is a miss) holding {address,
// MAC, router, REACHABLE-until}; it is read on every transmitted packet
// with no lock and no shared write, and a full probe window replaces the
// least recently confirmed entry; full NUD (§7.3):
// REACHABLE for ReachableTime (drawn in [0.5, 1.5) x BaseReachableTime: 30 s or the RA's value) after a solicited
// NA or an upper-layer confirmation (ip6_nd_confirm, TCP forward
// progress), then STALE; sending to a STALE neighbor starts DELAY (5 s),
// then PROBE (unicast NS every RetransTimer, MAX_UNICAST_SOLICIT = 3)
// after which the entry is deleted.  Unsolicited link-layer information
// (NS SLLA, RA SLLA, Redirect TLLA) creates or changes entries as STALE.
// Resolution (§7.2.2, INCOMPLETE): at most 16 unresolved
// neighbors, each queueing up to 3 packets (a 4th replaces the oldest);
// the first Neighbor Solicitation goes out from the sending task, the ND
// task retransmits every RetransTimer (1 s or the RA's value) up to
// MAX_MULTICAST_SOLICIT = 3 and then drops the queue (the packets are
// locally originated, so no ICMPv6 error is generated).  Solicitations
// carry the Source Link-Layer Address option.  Received NS (§7.2.3,
// §7.2.4): validated (hop limit 255, code 0, length >= 24, options of
// non-zero length, target not multicast, unspecified source only to a
// solicited-node group and without SLLA), frames we sent ourselves
// (Ethernet source = our MAC) are ignored; for our address we update the
// cache from SLLA and answer a solicited, override NA with TLLA (to
// all-nodes without S for a DAD probe).  NA (§7.2.5): validated (S clear
// for multicast destinations); an INCOMPLETE entry takes the MAC
// (REACHABLE when solicited, else STALE) and sends the queued packets; an
// existing one follows the Override / Solicited rules.  Redirect (§8.1,
// §8.3): from the current first hop (link-local source, hop limit 255)
// installs a /128 route via the target (on-link when target =
// destination) and learns its TLLA.
//
// Router discovery and SLAAC.  ip6_init loads the RFC 7217 secret (the
// store's system object "ip6.secret", net/sysobj.mlir; a per-boot random
// key without a store) and starts the ND task (I/O class).  When the stack
// attaches a NIC (ip6_link, net/stack.mlir) the task forms the link-local
// address fe80::/64 + the stable interface identifier of the NIC's MAC
// (ip6_stable_addr, RFC 8064 recommends it for every SLAAC address),
// installs the on-link fe80::/64 route and runs duplicate address detection
// (RFC 4862 §5.4: the solicited-node group is joined first, after a
// random delay below 1 s one NS from :: to that group, the address is
// assigned with net_addr_add when no conflict appeared within
// RetransTimer; a conflicting NS from :: or NA for the target abandons it,
// logs, and regenerates it with the next DAD_Counter up to IDGEN_RETRIES =
// 3, RFC 7217 §6) and then sends up to 3 Router Solicitations 4 s apart
// (RFC 4861 §6.3.7) until an RA arrives.  A detach of the NIC (hot-plug)
// resets what was learned on the link (RFC 4862 §5.3 restarts
// autoconfiguration on a new link), like DHCP's configuration on the IPv4
// side: the ND task drops the neighbor cache, pending resolutions (their
// packets freed), tentative addresses, prefix list, NUD entries and
// default router, deletes the addresses autoconfiguration assigned (the
// link-local one and the SLAAC ones, leaving their solicited-node groups)
// and the routes it installed (fe80::/64, on-link prefixes, the default
// route, the last IP6_REDIRS redirect routes), clears the RDNSS servers
// and the RA parameters; statically configured addresses and routes stay
// (each remaining address gets its on-link route back, in case a removed
// route covered it).  The next attach starts over from the link-local
// address.  O(IP6 tables + addresses) per change.  RAs (§6.1.2 validation,
// §6.3.4): Cur Hop Limit, Reachable Time and Retrans Timer when non-zero
// (a new Reachable Time, capped at MAX_REACHABLE_TIME 3,600,000 ms,
// redraws ReachableTime uniformly in [0.5, 1.5) times it, §6.3.2);
// router lifetime > 0 installs the default route ::/0 via the router
// (metric 1024) until it expires, 0 removes it; SLLA updates the cache;
// MTU option >= 1280 -> net_set_mtu; Prefix Information maintains the
// prefix list (on-link routes, autoconfigured addresses and their
// lifetimes, the router's global address from R; see that section);
// RDNSS (RFC 8106 §5.1) sets DNS servers 2 and 3 (lifetime 0 clears
// them).
//
// ICMPv6 (RFC 4443).  Checksummed messages only (l4_csum_ok).  MLD
// queries (type 130, parsed here) and other listeners' MLDv1 Reports (131)
// go to net/igmp.mlir (mc_query, mc_report_heard).  Echo
// Request -> Echo Reply with the same body (§4.2; also for multicast
// requests, from a selected unicast source); Echo Reply completes a
// matching icmp6_ping; errors (Destination Unreachable, Packet Too Big,
// Time Exceeded, Parameter Problem) go to the quoted transport (err6_input,
// net/icmp4.mlir icmp_err_deliver; a Packet Too Big lowers the path MTU,
// at least 1280, RFC 8201 §4); Router Solicitations are ignored (we are a
// host); unknown informational messages are counted and dropped.
// icmp6_send_error follows §2.4 (e): never for an ICMPv6 error, for an
// unspecified or multicast source, or for a multicast / link-layer
// multicast destination except Packet Too Big and Parameter Problem code
// 2; (f) at most 10 per second (token bucket, burst 10); the message
// carries as much of the invoking packet as fits 1280 bytes; its source is
// the invoking destination when that is our unicast address.
//
// Concurrency: the pending-resolution, tentative, prefix and NUD
// tables and the router record share one irq-safe lock, the error bucket
// has its own, and each ping waiter slot has its own (claimed by a CAS on
// its @used, so pings and their replies never share a lock); nothing is
// sent while a lock is held.  Timer callbacks are not
// used: the ND task blocks with net_timed_wait.
//
// API:
//   ip6_input(pkt)                       consumes pkt
//   ip6_rx(pkt) -> pkt|null              input up to delivery: the packet
//       with its parsed view set, or null when consumed (dropped, answered
//       with an error, or held for reassembly)
//   ip6_output(pkt, src16|null, dst16, proto, csum_off) -> 0|err
//       consumes pkt; a null or unspecified src16 selects the source (ND
//       and MLD messages may leave from ::); -ENODEV before ip6_init, -EMSGSIZE above 65535 L4
//       bytes, -ENETUNREACH, -EADDRNOTAVAIL, -ENOBUFS
//   icmp6_input(pkt)                     consumes pkt
//   icmp6_send_error(pkt, type, code, info)   pkt not consumed
//   icmp6_ping(dst16, id, seq, data, len, timeout_ns) -> rtt ns|err
//       -ETIMEDOUT, -EIO (reply data differs), -EBUSY (8 pings pending),
//       -EMSGSIZE (len > 65527), output errors
//       (-EADDRNOTAVAIL for a link-local destination before the
//       link-local address passed DAD: a tentative address is never a
//       source, RFC 4862 §5.4)
//   ip6_wait_ll(timeout_ns) -> 0 | -ETIMEDOUT | -ENOMEM   blocks until the
//       link-local address is assigned (EV_IP6_ADDR on the event bus,
//       posted for every address that passes DAD: a 1 for link-local, b
//       the prefix length)
//   ip6_init()                           net_init
//   ip6_link(up)                         the stack attached (1) or detached
//       (0) the NIC: the ND task drops what was learned on the link after
//       a detach and starts from the link-local address on an attach; O(1)
//       for the caller
//   ip6_stat(k) -> count|-EINVAL:  0 received (a reassembled datagram
//       counts again), 1 header errors, 2 not for us, 3 delivered,
//       4 extension header discards, 5 fragments received, 6 datagrams
//       reassembled, 7 frames sent, 8 fragments sent, 9 output errors, 10 NS sent, 11 packets dropped after failed
//       resolution, 12 resolution queue overflows, 13 ICMPv6 received,
//       14 ICMPv6 bad checksum/length, 15 ICMPv6 errors sent, 16 errors
//       suppressed (rules, rate limit), 17 invalid ND messages, 18 RAs
//       accepted, 19 duplicate addresses, 20 configuration failures,
//       21 echo replies sent, 22 MLD reports sent, 23 multicast for groups
//       not joined, 24 NUD probes sent, 25 neighbors found unreachable,
//       26 prefixes / addresses expired, 27 default routers expired
//   ip6_nd_confirm(dst16)                upper-layer reachability
//       confirmation for dst's next hop (RFC 4861 §7.3.1)
//   ip6_router_global(out16) -> 0|-ENOENT   the default router's global
//       address (PIO R flag, RFC 6275 §7.2)
// Pure helpers (exported for tests and other layers):
//   ip6_walk(ip, len, out) -> 0 upper layer | 1 fragment | 2 discard |
//       3 Parameter Problem | 4 Parameter Problem unless multicast |
//       5 chain past the end;  out[5] = {next header at the stop, its
//       offset, offset of the Next Header byte naming it, pointer, code}
//   ip6_hdr_build(h, src16, dst16, nh, plen, hlim, tc)   tc: traffic class
//   ip6_l4_csum(src16, dst16, proto, p, len) -> checksum (0 verifies)
//   ip6_stable_addr(prefix16, plen, mac6, dad_counter, secret32, out16)
//       -> 0|-EINVAL (plen must be 64)   ip6_snm(a16, out16)
//   ip6_mld_output(pkt, dst16) -> 0|err   an MLD message (checksum 0)
//       with Hop-by-Hop Router Alert, hop limit 1 (net/igmp.mlir)
//   ip6_mcast_mac(a16, out6)
//   icmp6_echo_build(buf, id, seq, data, len) -> len + 8 (checksum 0)
//   nd_build_ns(buf, target16, mac6|null) -> 24|32
//   nd_build_na(buf, target16, flags, mac6|null) -> 24|32
//   nd_build_rs(buf, mac6|null) -> 8|16      (checksums 0)
//   nd_opt_find(opts, len, type) -> offset|-1|-EINVAL (an option of
//       length 0 or overrunning len)
// Complexity: input O(header bytes) + O(datagram) reassembly copy + O(MC_GROUPS)
// group check for multicast; output O(bytes) (checksum, fragment copies) +
// O(16) pending scan; cache O(1); ND task steps O(table sizes).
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
    %n = arith.constant 28 : i64
    %c = func.call @pcpu_ctr_once(%s, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    return %c : !llvm.ptr
  }
  llvm.mlir.global internal @ready(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @ncache(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @nd_lock(0 : i32) {alignment = 8 : i64} : i32
  // 16 pending resolutions (@ip6_pend, guest/layout/ip6.mlir).
  llvm.mlir.global internal @pends(dense<0> : tensor<192xi64>) {alignment = 8 : i64} : !llvm.array<192 x i64>
  // 4 tentative addresses (@ip6_tent).
  llvm.mlir.global internal @tents(dense<0> : tensor<24xi64>) {alignment = 8 : i64} : !llvm.array<24 x i64>
  llvm.mlir.global internal @nd_wait(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  // Default router (@ip6_router).
  llvm.mlir.global internal @router(dense<0> : tensor<7xi64>) {alignment = 8 : i64} : !llvm.array<7 x i64>
  // Prefix list (IP6_PREFIXES @ip6_prefix), neighbors in DELAY / PROBE
  // (IP6_NUDS @ip6_nud).
  llvm.mlir.global internal @prefixes(dense<0> : tensor<96xi64>) {alignment = 8 : i64} : !llvm.array<96 x i64>
  llvm.mlir.global internal @nuds(dense<0> : tensor<96xi64>) {alignment = 8 : i64} : !llvm.array<96 x i64>
  // RFC 7217 secret key and the link-local address's DAD_Counter.
  llvm.mlir.global internal @secret(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  // Signalled once ip6_secret_load has set @secret.
  llvm.mlir.global internal @secret_wait(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  llvm.mlir.global internal @ll_dad(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @rs_next(0 : i64) {alignment = 8 : i64} : i64
  // Link state (ip6_link: change count << 1 | up), read by the ND task.
  llvm.mlir.global internal @link(0 : i64) {alignment = 8 : i64} : i64
  // Learned on the link, for link_reset (under nd_lock): the link-local
  // address autoconfiguration assigned (valid while ll_set), and the
  // destinations of the last IP6_REDIRS redirect routes (redir_n recorded
  // so far, slot n mod IP6_REDIRS next).
  llvm.mlir.global internal @ll_addr(dense<0> : tensor<2xi64>) {alignment = 8 : i64} : !llvm.array<2 x i64>
  llvm.mlir.global internal @ll_set(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @redirs(dense<0> : tensor<32xi64>) {alignment = 8 : i64} : !llvm.array<32 x i64>
  llvm.mlir.global internal @redir_n(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @rs_sent(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @ra_seen(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @cur_hlim(64 : i64) {alignment = 8 : i64} : i64
  // ReachableTime (drawn by set_reach) and BaseReachableTime.
  llvm.mlir.global internal @reach_ns(30000000000 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @base_reach_ns(30000000000 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @retrans_ns(1000000000 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @err_lock(0 : i32) {alignment = 8 : i64} : i32
  llvm.mlir.global internal @err_credit(1000000000 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @err_last(0 : i64) {alignment = 8 : i64} : i64
  // 8 ping waiters (@ip6_ping).
  llvm.mlir.global internal @pings(dense<0> : tensor<112xi64>) {alignment = 8 : i64} : !llvm.array<112 x i64>
  // ICMPv6 Destination Unreachable codes 0-7: errno (positive).
  llvm.mlir.global internal constant @unreach6_err(dense<[101, 13, 113, 113, 111, 13, 13, 113]> : tensor<8xi64>) {alignment = 8 : i64} : !llvm.array<8 x i64>
  llvm.mlir.global internal constant @a_unspec("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @a_loop("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @a_allnodes("\FF\02\00\00\00\00\00\00\00\00\00\00\00\00\00\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @a_allrouters("\FF\02\00\00\00\00\00\00\00\00\00\00\00\00\00\02") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @a_snm("\FF\02\00\00\00\00\00\00\00\00\00\01\FF\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @a_llpfx("\FE\80\00\00\00\00\00\00\00\00\00\00\00\00\00\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @k_secret("ip6.secret") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_dup("ip6: duplicate address detected\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_giveup("ip6: no address after IDGEN_RETRIES duplicates\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_volatile("ip6: no store for the stable-address secret; addresses last this boot, error \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_init("ip6: initialisation failed\0A\00") {addr_space = 0 : i32}

  llvm.func @pkt_linearize(!llvm.ptr) -> i64
  llvm.func @pkt_trim(!llvm.ptr, i64)
  llvm.func @pkt_alloc() -> !llvm.ptr
  llvm.func @pkt_alloc_cap(i64) -> !llvm.ptr
  llvm.func @pkt_free(!llvm.ptr)
  llvm.func @pkt_frame(!llvm.ptr) -> !llvm.ptr
  llvm.func @pkt_len(!llvm.ptr) -> i64
  llvm.func @pkt_linear_len(!llvm.ptr) -> i64
  llvm.func @icmp_quote_len(!llvm.ptr, i64) -> i64
  llvm.func @pkt_push(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @pkt_put(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @net_mac(!llvm.ptr)
  llvm.func @net_input(!llvm.ptr)
  llvm.func @eth_output(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @ip_deliver(!llvm.ptr)
  llvm.func @l4_csum_fill(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i1)
  llvm.func @l4_csum_ok(!llvm.ptr) -> i1
  llvm.func @inet_csum_add(i64, !llvm.ptr, i64) -> i64
  llvm.func @inet_csum_fold(i64) -> i64
  llvm.func @inet_pseudo_sum(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @net_timed_wait(!llvm.ptr, i64) -> i1
  llvm.func @ipa_eq(!llvm.ptr, !llvm.ptr) -> i1
  llvm.func @ipa_copy(!llvm.ptr, !llvm.ptr)
  llvm.func @ipa_is4(!llvm.ptr) -> i1
  llvm.func @ipa_is_unspec(!llvm.ptr) -> i1
  llvm.func @ipfrag_input(!llvm.ptr, i1, i64, i64, i1, i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @evbus_post(i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @evbus_subscribe() -> !llvm.ptr
  llvm.func @evbus_next(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @evbus_unsubscribe(!llvm.ptr)
  llvm.func @net_addr_add(!llvm.ptr, i64) -> i64
  llvm.func @net_addr_del(!llvm.ptr) -> i64
  llvm.func @net_addr_set_deprecated(!llvm.ptr, i1) -> i64
  llvm.func @net_addr_at(i64, !llvm.ptr) -> i64
  llvm.func @route_at(i64, !llvm.ptr) -> i64
  llvm.func @seqtab_clear(!llvm.ptr)
  llvm.func @seqtab_del(!llvm.ptr, i64) -> i1
  llvm.func @sha256_digest(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @be64_ld(!llvm.ptr) -> i64
  llvm.func @sysobj_get(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @sysobj_put(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @rng_bytes(!llvm.ptr, i64)
  llvm.func @putu64(i64)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @putc(i8)
  llvm.func @net_addr_is_local(!llvm.ptr) -> i1
  llvm.func @net_src_for(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @net_set_mtu(i64) -> i64
  llvm.func @net_set_dns(i64, !llvm.ptr, i64)
  llvm.func @route_add(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @route_del(!llvm.ptr, i64) -> i64
  llvm.func @route_lookup(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @pmtu_get(!llvm.ptr) -> i64
  llvm.func @pmtu_update(!llvm.ptr, i64)
  llvm.func @mc_join(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @mc_leave(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @mc_joined(!llvm.ptr) -> i1
  llvm.func @mc_query(i1, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64)
  llvm.func @mc_report_heard(i1, !llvm.ptr)
  llvm.func @icmp_err_deliver(i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @seqtab_create(i64, i64) -> !llvm.ptr
  llvm.func @seqtab_put(!llvm.ptr, i64, !llvm.ptr, i64, i1) -> i64
  llvm.func @seqtab_get(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @fnv1a64(!llvm.ptr, i64) -> i64
  llvm.func @be16_ld(!llvm.ptr) -> i64
  llvm.func @be32_ld(!llvm.ptr) -> i64
  llvm.func @be16_st(!llvm.ptr, i64)
  llvm.func @be32_st(!llvm.ptr, i64)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @rng_u64() -> i64
  llvm.func @ip_ident(!llvm.ptr, i64, i64) -> i64
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)

  //===-- small helpers -------------------------------------------------===//

  func.func private @b8(%p: !llvm.ptr, %off: i64) -> i64 {
    %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extui %b : i8 to i64
    return %r : i64
  }
  func.func private @sb(%p: !llvm.ptr, %off: i64, %v: i64) {
    %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i8
    llvm.store %t, %q : i8, !llvm.ptr
    return
  }
  func.func private @be16_at(%p: !llvm.ptr, %off: i64) -> i64 {
    %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.call @be16_ld(%q) : (!llvm.ptr) -> i64
    return %v : i64
  }
  func.func private @be32_at(%p: !llvm.ptr, %off: i64) -> i64 {
    %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.call @be32_ld(%q) : (!llvm.ptr) -> i64
    return %v : i64
  }
  func.func private @cntn(%k: i64, %n: i64) {
    %g = func.call @stats_ctr() : () -> !llvm.ptr
    func.call @pcpu_ctr_add(%g, %k, %n) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  func.func private @cnt(%k: i64) {
    %c1 = arith.constant 1 : i64
    func.call @cntn(%k, %c1) : (i64, i64) -> ()
    return
  }
  // Counts k when r is an error.
  func.func private @cnt_err(%k: i64, %r: i64) {
    %c0 = arith.constant 0 : i64
    %bad = arith.cmpi slt, %r, %c0 : i64
    scf.if %bad {
      func.call @cnt(%k) : (i64) -> ()
    }
    return
  }
  func.func private @gload(%g: !llvm.ptr) -> i64 {
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @gstore(%g: !llvm.ptr, %v: i64) {
    llvm.store %v, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }
  func.func private @wake_nd() {
    %c1 = arith.constant 1 : i64
    %w = llvm.mlir.addressof @nd_wait : !llvm.ptr
    work.wake %w, %c1
    return
  }

  func.func private @is_mc(%a: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %ff = arith.constant 255 : i64
    %b = func.call @b8(%a, %c0) : (!llvm.ptr, i64) -> i64
    %r = arith.cmpi eq, %b, %ff : i64
    return %r : i1
  }
  // fe80::/10
  func.func private @is_ll(%a: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fe = arith.constant 254 : i64
    %c0xc0 = arith.constant 192 : i64
    %c0x80 = arith.constant 128 : i64
    %b0 = func.call @b8(%a, %c0) : (!llvm.ptr, i64) -> i64
    %b1 = func.call @b8(%a, %c1) : (!llvm.ptr, i64) -> i64
    %m = arith.andi %b1, %c0xc0 : i64
    %e0 = arith.cmpi eq, %b0, %fe : i64
    %e1 = arith.cmpi eq, %m, %c0x80 : i64
    %r = arith.andi %e0, %e1 : i1
    return %r : i1
  }
  // ff02::1:ff00:0/104 (RFC 4291 §2.7.1)
  func.func private @is_snm(%a: !llvm.ptr) -> i1 {
    %c13 = arith.constant 13 : i64
    %z = arith.constant 0 : i32
    %g = llvm.mlir.addressof @a_snm : !llvm.ptr
    %d = llvm.call @memcmp(%a, %g, %c13) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %r = arith.cmpi eq, %d, %z : i32
    return %r : i1
  }
  func.func private @is_loop(%a: !llvm.ptr) -> i1 {
    %g = llvm.mlir.addressof @a_loop : !llvm.ptr
    %r = llvm.call @ipa_eq(%a, %g) : (!llvm.ptr, !llvm.ptr) -> i1
    return %r : i1
  }
  func.func private @mac_eq(%a: !llvm.ptr, %b: !llvm.ptr) -> i1 {
    %c4 = arith.constant 4 : i64
    %a0 = llvm.load %a {alignment = 1 : i64} : !llvm.ptr -> i32
    %b0 = llvm.load %b {alignment = 1 : i64} : !llvm.ptr -> i32
    %a4 = llvm.getelementptr %a[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b4 = llvm.getelementptr %b[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a1 = llvm.load %a4 {alignment = 1 : i64} : !llvm.ptr -> i16
    %b1 = llvm.load %b4 {alignment = 1 : i64} : !llvm.ptr -> i16
    %e0 = arith.cmpi eq, %a0, %b0 : i32
    %e1 = arith.cmpi eq, %a1, %b1 : i16
    %r = arith.andi %e0, %e1 : i1
    return %r : i1
  }
  func.func private @mac_is_ours(%p: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %mac = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.call @net_mac(%mac) : (!llvm.ptr) -> ()
    %r = func.call @mac_eq(%p, %mac) : (!llvm.ptr, !llvm.ptr) -> i1
    return %r : i1
  }

  func.func @ip6_stat(%k: i64) -> i64 {
    %n = arith.constant 28 : i64
    %einval = arith.constant -22 : i64
    %inr = arith.cmpi ult, %k, %n : i64
    %r = scf.if %inr -> (i64) {
      %g = func.call @stats_ctr() : () -> !llvm.ptr
      %v = func.call @pcpu_ctr_sum(%g, %k) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  //===-- pure helpers --------------------------------------------------===//

  // Stable, semantically opaque interface identifier (RFC 7217 §5):
  //   RID = F(Prefix, Net_Iface, Network_ID, DAD_Counter, secret_key)
  // with F = SHA-256 over prefix (8 bytes) || MAC (6) || DAD_Counter (1
  // byte) || secret (32 bytes) (Network_ID is optional and omitted); the
  // IID is the first 8 digest bytes.  A reserved IID (RFC 5453: zero, the
  // subnet-router anycast, fdff:ffff:ffff:ff80-ffff) takes the next
  // counter value.  plen must be 64 (RFC 4862 §5.5.3 d).  O(1).
  func.func @ip6_stable_addr(%prefix: !llvm.ptr, %plen: i64, %mac: !llvm.ptr, %dad: i64, %secret: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c32 = arith.constant 32 : i64
    %c47 = arith.constant 47 : i64
    %c64 = arith.constant 64 : i64
    %einval = arith.constant -22 : i64
    %true = arith.constant true
    %ok = arith.cmpi eq, %plen, %c64 : i64
    %r = scf.if %ok -> (i64) {
      %msg = llvm.alloca %c1 x !llvm.array<48 x i8> : (i64) -> !llvm.ptr
      %dig = llvm.alloca %c1 x !llvm.array<32 x i8> : (i64) -> !llvm.ptr
      %u0 = llvm.call @memcpy(%msg, %prefix, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %m8 = llvm.getelementptr %msg[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %u1 = llvm.call @memcpy(%m8, %mac, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %m15 = llvm.getelementptr %msg[%c15] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %u2 = llvm.call @memcpy(%m15, %secret, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      // Counter values until the IID is not reserved.
      %last = scf.while (%k = %dad) : (i64) -> i64 {
        func.call @sb(%msg, %c14, %k) : (!llvm.ptr, i64, i64) -> ()
        llvm.call @sha256_digest(%dig, %msg, %c47) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %res = func.call @iid_reserved(%dig) : (!llvm.ptr) -> i1
        scf.condition(%res) %k : i64
      } do {
      ^bb0(%k: i64):
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %k1 : i64
      }
      %u3 = llvm.call @memcpy(%out, %prefix, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %o8 = llvm.getelementptr %out[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %u4 = llvm.call @memcpy(%o8, %dig, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %c0 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // RFC 5453 reserved interface identifiers.
  func.func private @iid_reserved(%iid: !llvm.ptr) -> i1 {
    %v = llvm.call @be64_ld(%iid) : (!llvm.ptr) -> i64
    %c0 = arith.constant 0 : i64
    %z = arith.cmpi eq, %v, %c0 : i64
    // fdff:ffff:ffff:ff80 .. fdff:ffff:ffff:ffff (reserved anycast).
    %c7 = arith.constant 7 : i64
    %hi = arith.shrui %v, %c7 : i64
    %top = arith.constant 142989288169013247 : i64
    %any = arith.cmpi eq, %hi, %top : i64
    %r = arith.ori %z, %any : i1
    return %r : i1
  }

  // Solicited-node multicast address ff02::1:ffXX:XXXX (RFC 4291 §2.7.1).
  func.func @ip6_snm(%a: !llvm.ptr, %out: !llvm.ptr) {
    %c3 = arith.constant 3 : i64
    %c13 = arith.constant 13 : i64
    %g = llvm.mlir.addressof @a_snm : !llvm.ptr
    %u = llvm.call @memcpy(%out, %g, %c13) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %d = llvm.getelementptr %out[%c13] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %s = llvm.getelementptr %a[%c13] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u2 = llvm.call @memcpy(%d, %s, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return
  }

  // 33:33 + the low 32 bits of the group (RFC 2464 §7).
  func.func @ip6_mcast_mac(%a: !llvm.ptr, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c12 = arith.constant 12 : i64
    %x33 = arith.constant 51 : i64
    func.call @sb(%out, %c0, %x33) : (!llvm.ptr, i64, i64) -> ()
    func.call @sb(%out, %c1, %x33) : (!llvm.ptr, i64, i64) -> ()
    %d = llvm.getelementptr %out[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %s = llvm.getelementptr %a[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u = llvm.call @memcpy(%d, %s, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return
  }

  // Fixed header (RFC 8200 §3): version 6, traffic class tc (DSCP 0 and
  // the ECN field, RFC 3168 §5), flow label 0.
  func.func @ip6_hdr_build(%h: !llvm.ptr, %src: !llvm.ptr, %dst: !llvm.ptr, %nh: i64, %plen: i64, %hlim: i64, %tc: i64) {
    %c4 = arith.constant 4 : i64
    %c20 = arith.constant 20 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %v6b = arith.constant 1610612736 : i64
    %tcs = arith.shli %tc, %c20 : i64
    %v6 = arith.ori %v6b, %tcs : i64
    llvm.call @be32_st(%h, %v6) : (!llvm.ptr, i64) -> ()
    %p4 = llvm.getelementptr %h[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be16_st(%p4, %plen) : (!llvm.ptr, i64) -> ()
    func.call @sb(%h, %c6, %nh) : (!llvm.ptr, i64, i64) -> ()
    func.call @sb(%h, %c7, %hlim) : (!llvm.ptr, i64, i64) -> ()
    %s = llvm.getelementptr %h[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @ipa_copy(%s, %src) : (!llvm.ptr, !llvm.ptr) -> ()
    %d = llvm.getelementptr %h[%c24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @ipa_copy(%d, %dst) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // Upper-layer checksum with the RFC 8200 §8.1 pseudo-header.
  func.func @ip6_l4_csum(%src: !llvm.ptr, %dst: !llvm.ptr, %proto: i64, %p: !llvm.ptr, %len: i64) -> i64 {
    %s0 = llvm.call @inet_pseudo_sum(%src, %dst, %proto, %len) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %s1 = llvm.call @inet_csum_add(%s0, %p, %len) : (i64, !llvm.ptr, i64) -> i64
    %r = llvm.call @inet_csum_fold(%s1) : (i64) -> i64
    return %r : i64
  }

  // Echo Request (RFC 4443 §4.1), checksum left 0.
  func.func @icmp6_echo_build(%buf: !llvm.ptr, %id: i64, %seq: i64, %data: !llvm.ptr, %len: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %t128 = arith.constant 2147483648 : i64
    llvm.call @be32_st(%buf, %t128) : (!llvm.ptr, i64) -> ()
    %p4 = llvm.getelementptr %buf[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be16_st(%p4, %id) : (!llvm.ptr, i64) -> ()
    %p6 = llvm.getelementptr %buf[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be16_st(%p6, %seq) : (!llvm.ptr, i64) -> ()
    %p8 = llvm.getelementptr %buf[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u = llvm.call @memcpy(%p8, %data, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %n = arith.addi %len, %c8 : i64
    return %n : i64
  }

  // NS / NA body (RFC 4861 §4.3, §4.4) with an optional link-layer address
  // option of type `opt` (§4.6.1), checksum left 0.
  func.func private @nd_msg(%buf: !llvm.ptr, %type: i64, %flags: i64, %target: !llvm.ptr, %opt: i64, %mac: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %c25 = arith.constant 25 : i64
    %c26 = arith.constant 26 : i64
    %c32 = arith.constant 32 : i64
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %u = llvm.call @memset(%buf, %z8, %c24) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    func.call @sb(%buf, %c0, %type) : (!llvm.ptr, i64, i64) -> ()
    func.call @sb(%buf, %c4, %flags) : (!llvm.ptr, i64, i64) -> ()
    %t = llvm.getelementptr %buf[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @ipa_copy(%t, %target) : (!llvm.ptr, !llvm.ptr) -> ()
    %has = llvm.icmp "ne" %mac, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
      func.call @sb(%buf, %c24, %opt) : (!llvm.ptr, i64, i64) -> ()
      func.call @sb(%buf, %c25, %c1) : (!llvm.ptr, i64, i64) -> ()
      %m = llvm.getelementptr %buf[%c26] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %u2 = llvm.call @memcpy(%m, %mac, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %c32 : i64
    } else {
      scf.yield %c24 : i64
    }
    return %r : i64
  }

  func.func @nd_build_ns(%buf: !llvm.ptr, %target: !llvm.ptr, %mac: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t = arith.constant 135 : i64
    %r = func.call @nd_msg(%buf, %t, %c0, %target, %c1, %mac) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  // flags: R 0x80, S 0x40, O 0x20 (RFC 4861 §4.4).
  func.func @nd_build_na(%buf: !llvm.ptr, %target: !llvm.ptr, %flags: i64, %mac: !llvm.ptr) -> i64 {
    %c2 = arith.constant 2 : i64
    %t = arith.constant 136 : i64
    %r = func.call @nd_msg(%buf, %t, %flags, %target, %c2, %mac) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  // Router Solicitation (RFC 4861 §4.1).
  func.func @nd_build_rs(%buf: !llvm.ptr, %mac: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %t = arith.constant 133 : i64
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %u = llvm.call @memset(%buf, %z8, %c8) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    func.call @sb(%buf, %c0, %t) : (!llvm.ptr, i64, i64) -> ()
    %has = llvm.icmp "ne" %mac, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
      func.call @sb(%buf, %c8, %c1) : (!llvm.ptr, i64, i64) -> ()
      func.call @sb(%buf, %c9, %c1) : (!llvm.ptr, i64, i64) -> ()
      %m = llvm.getelementptr %buf[%c10] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %u2 = llvm.call @memcpy(%m, %mac, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %c16 : i64
    } else {
      scf.yield %c8 : i64
    }
    return %r : i64
  }

  // Walks every ND option (RFC 4861 §4.6): -EINVAL when one has length 0
  // or overruns `len`, else the offset of the first option of `type` or -1.
  func.func @nd_opt_find(%o: !llvm.ptr, %len: i64, %type: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %m1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %fin:3 = scf.while (%off = %c0, %found = %m1, %bad = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ult, %off, %len : i64
      %ok = arith.cmpi eq, %bad, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %off, %found, %bad : i64, i64, i64
    } do {
    ^bb0(%o1: i64, %f1: i64, %b1: i64):
      %e2 = arith.addi %o1, %c2 : i64
      %hdr = arith.cmpi ule, %e2, %len : i64
      %nx:3 = scf.if %hdr -> (i64, i64, i64) {
        %t = func.call @b8(%o, %o1) : (!llvm.ptr, i64) -> i64
        %lo = arith.addi %o1, %c1 : i64
        %l8 = func.call @b8(%o, %lo) : (!llvm.ptr, i64) -> i64
        %ol = arith.muli %l8, %c8 : i64
        %end = arith.addi %o1, %ol : i64
        %z = arith.cmpi eq, %ol, %c0 : i64
        %over = arith.cmpi ugt, %end, %len : i64
        %badopt = arith.ori %z, %over : i1
        %first = arith.cmpi slt, %f1, %c0 : i64
        %match = arith.cmpi eq, %t, %type : i64
        %take = arith.andi %first, %match : i1
        %f2 = arith.select %take, %o1, %f1 : i64
        %b2 = arith.select %badopt, %c1, %c0 : i64
        scf.yield %end, %f2, %b2 : i64, i64, i64
      } else {
        scf.yield %len, %f1, %c1 : i64, i64, i64
      }
      scf.yield %nx#0, %nx#1, %nx#2 : i64, i64, i64
    }
    %isbad = arith.cmpi ne, %fin#2, %c0 : i64
    %r = arith.select %isbad, %einval, %fin#1 : i64
    return %r : i64
  }

  // Clears the bits of a beyond the first plen.
  func.func private @ip6_mask(%a: !llvm.ptr, %plen: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %ff = arith.constant 255 : i64
    scf.for %i = %c0 to %c16 step %c1 : i64 {
      %bit = arith.muli %i, %c8 : i64
      %rem = arith.subi %plen, %bit : i64
      %k0 = arith.maxsi %rem, %c0 : i64
      %k = arith.minsi %k0, %c8 : i64
      %sh = arith.subi %c8, %k : i64
      %m0 = arith.shli %ff, %sh : i64
      %m = arith.andi %m0, %ff : i64
      %b = func.call @b8(%a, %i) : (!llvm.ptr, i64) -> i64
      %v = arith.andi %b, %m : i64
      func.call @sb(%a, %i, %v) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  //===-- extension header walk (RFC 8200 §4) ---------------------------===//

  // Length of the extension header nh at off (Fragment: 8, others
  // (Hdr Ext Len + 1) * 8).
  func.func private @ext_len(%ip: !llvm.ptr, %off: i64, %nh: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c44 = arith.constant 44 : i64
    %o1 = arith.addi %off, %c1 : i64
    %l = func.call @b8(%ip, %o1) : (!llvm.ptr, i64) -> i64
    %l1 = arith.addi %l, %c1 : i64
    %hl = arith.muli %l1, %c8 : i64
    %is44 = arith.cmpi eq, %nh, %c44 : i64
    %r = arith.select %is44, %c8, %hl : i64
    return %r : i64
  }

  // TLV options in [s, e) (RFC 8200 §4.2): (action, pointer); action 0
  // continue, 2 discard, 3 / 4 Parameter Problem code 2 at the option.
  func.func private @opts_walk(%ip: !llvm.ptr, %s: i64, %e: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %fin:3 = scf.while (%i = %s, %act = %c0, %ptr = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ult, %i, %e : i64
      %ok = arith.cmpi eq, %act, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %i, %act, %ptr : i64, i64, i64
    } do {
    ^bb0(%i1: i64, %a1: i64, %p1: i64):
      %t = func.call @b8(%ip, %i1) : (!llvm.ptr, i64) -> i64
      %pad1 = arith.cmpi eq, %t, %c0 : i64
      %nx:3 = scf.if %pad1 -> (i64, i64, i64) {
        %i2 = arith.addi %i1, %c1 : i64
        scf.yield %i2, %c0, %c0 : i64, i64, i64
      } else {
        %h2 = arith.addi %i1, %c2 : i64
        %hasl = arith.cmpi ule, %h2, %e : i64
        %r:3 = scf.if %hasl -> (i64, i64, i64) {
          %lo = arith.addi %i1, %c1 : i64
          %ol = func.call @b8(%ip, %lo) : (!llvm.ptr, i64) -> i64
          %nxt = arith.addi %h2, %ol : i64
          %fits = arith.cmpi ule, %nxt, %e : i64
          // PadN (1) and other 00xxxxxx types are skipped; 01 / 10 / 11
          // map to actions 2 / 3 / 4.
          %hi = arith.shrui %t, %c6 : i64
          %skip = arith.cmpi eq, %hi, %c0 : i64
          %hi1 = arith.addi %hi, %c1 : i64
          %a3 = arith.select %skip, %c0, %hi1 : i64
          %a4 = arith.select %fits, %a3, %c2 : i64
          %p4 = arith.select %fits, %i1, %c0 : i64
          scf.yield %nxt, %a4, %p4 : i64, i64, i64
        } else {
          scf.yield %e, %c2, %c0 : i64, i64, i64
        }
        scf.yield %r#0, %r#1, %r#2 : i64, i64, i64
      }
      scf.yield %nx#0, %nx#1, %nx#2 : i64, i64, i64
    }
    return %fin#1, %fin#2 : i64, i64
  }

  // Classifies header nh at off: (-1, 0, 0) for an extension header to
  // skip, else (result, pointer, code) of ip6_walk.
  func.func private @walk_step(%ip: !llvm.ptr, %len: i64, %off: i64, %nh: i64, %nhoff: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c43 = arith.constant 43 : i64
    %c44 = arith.constant 44 : i64
    %c59 = arith.constant 59 : i64
    %c60 = arith.constant 60 : i64
    %m1 = arith.constant -1 : i64
    %fragmask = arith.constant 65529 : i64
    %true = arith.constant true
    %is0 = arith.cmpi eq, %nh, %c0 : i64
    %is60 = arith.cmpi eq, %nh, %c60 : i64
    %is43 = arith.cmpi eq, %nh, %c43 : i64
    %is44 = arith.cmpi eq, %nh, %c44 : i64
    %opt = arith.ori %is0, %is60 : i1
    %rf = arith.ori %is43, %is44 : i1
    %ext = arith.ori %opt, %rf : i1
    %none = arith.cmpi eq, %nh, %c59 : i64
    %r:3 = scf.if %ext -> (i64, i64, i64) {
      %e8 = arith.addi %off, %c8 : i64
      %fit8 = arith.cmpi ule, %e8, %len : i64
      %r2:3 = scf.if %fit8 -> (i64, i64, i64) {
        %hl = func.call @ext_len(%ip, %off, %nh) : (!llvm.ptr, i64, i64) -> i64
        %end = arith.addi %off, %hl : i64
        %fit = arith.cmpi ule, %end, %len : i64
        %r3:3 = scf.if %fit -> (i64, i64, i64) {
          %first = arith.cmpi eq, %nhoff, %c6 : i64
          %notfirst = arith.xori %first, %true : i1
          %hbhbad = arith.andi %is0, %notfirst : i1
          %r4:3 = scf.if %hbhbad -> (i64, i64, i64) {
            scf.yield %c3, %nhoff, %c1 : i64, i64, i64
          } else {
            %r5:3 = scf.if %opt -> (i64, i64, i64) {
              %s = arith.addi %off, %c2 : i64
              %ow:2 = func.call @opts_walk(%ip, %s, %end) : (!llvm.ptr, i64, i64) -> (i64, i64)
              %okw = arith.cmpi eq, %ow#0, %c0 : i64
              %res = arith.select %okw, %m1, %ow#0 : i64
              scf.yield %res, %ow#1, %c2 : i64, i64, i64
            } else {
              %r6:3 = scf.if %is43 -> (i64, i64, i64) {
                %o3 = arith.addi %off, %c3 : i64
                %sl = func.call @b8(%ip, %o3) : (!llvm.ptr, i64) -> i64
                %z = arith.cmpi eq, %sl, %c0 : i64
                %o2 = arith.addi %off, %c2 : i64
                %rres = arith.select %z, %m1, %c3 : i64
                scf.yield %rres, %o2, %c0 : i64, i64, i64
              } else {
                %o2b = arith.addi %off, %c2 : i64
                %fw = func.call @be16_at(%ip, %o2b) : (!llvm.ptr, i64) -> i64
                %fm = arith.andi %fw, %fragmask : i64
                %atomic = arith.cmpi eq, %fm, %c0 : i64
                %fres = arith.select %atomic, %m1, %c1 : i64
                scf.yield %fres, %c0, %c0 : i64, i64, i64
              }
              scf.yield %r6#0, %r6#1, %r6#2 : i64, i64, i64
            }
            scf.yield %r5#0, %r5#1, %r5#2 : i64, i64, i64
          }
          scf.yield %r4#0, %r4#1, %r4#2 : i64, i64, i64
        } else {
          scf.yield %c5, %c0, %c0 : i64, i64, i64
        }
        scf.yield %r3#0, %r3#1, %r3#2 : i64, i64, i64
      } else {
        scf.yield %c5, %c0, %c0 : i64, i64, i64
      }
      scf.yield %r2#0, %r2#1, %r2#2 : i64, i64, i64
    } else {
      %upper = arith.select %none, %c2, %c0 : i64
      scf.yield %upper, %c0, %c0 : i64, i64, i64
    }
    return %r#0, %r#1, %r#2 : i64, i64, i64
  }

  // Walks from header nh0 at `start` whose Next Header byte is at nhoff0.
  func.func private @walk_from(%ip: !llvm.ptr, %len: i64, %start: i64, %nh0: i64, %nhoff0: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %fin:6 = scf.while (%off = %start, %nh = %nh0, %nhoff = %nhoff0, %res = %m1, %ptr = %c0, %code = %c0) : (i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64) {
      %go = arith.cmpi eq, %res, %m1 : i64
      scf.condition(%go) %off, %nh, %nhoff, %res, %ptr, %code : i64, i64, i64, i64, i64, i64
    } do {
    ^bb0(%o: i64, %n: i64, %no: i64, %r: i64, %p: i64, %cd: i64):
      %s:3 = func.call @walk_step(%ip, %len, %o, %n, %no) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i64)
      %adv = arith.cmpi eq, %s#0, %m1 : i64
      %nx:3 = scf.if %adv -> (i64, i64, i64) {
        %hl = func.call @ext_len(%ip, %o, %n) : (!llvm.ptr, i64, i64) -> i64
        %nn = func.call @b8(%ip, %o) : (!llvm.ptr, i64) -> i64
        %o2 = arith.addi %o, %hl : i64
        scf.yield %o2, %nn, %o : i64, i64, i64
      } else {
        scf.yield %o, %n, %no : i64, i64, i64
      }
      scf.yield %nx#0, %nx#1, %nx#2, %s#0, %s#1, %s#2 : i64, i64, i64, i64, i64, i64
    }
    %fp5 = llvm.getelementptr %out[0] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %fin#1, %fp5 {alignment = 1 : i64} : i64, !llvm.ptr
    %fp6 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %fin#0, %fp6 {alignment = 1 : i64} : i64, !llvm.ptr
    %fp7 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %fin#2, %fp7 {alignment = 1 : i64} : i64, !llvm.ptr
    %fp8 = llvm.getelementptr %out[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %fin#4, %fp8 {alignment = 1 : i64} : i64, !llvm.ptr
    %fp9 = llvm.getelementptr %out[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %fin#5, %fp9 {alignment = 1 : i64} : i64, !llvm.ptr
    return %fin#3 : i64
  }

  // ip = IPv6 header, len = 40 + Payload Length.
  func.func @ip6_walk(%ip: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c6 = arith.constant 6 : i64
    %c40 = arith.constant 40 : i64
    %nh = func.call @b8(%ip, %c6) : (!llvm.ptr, i64) -> i64
    %r = func.call @walk_from(%ip, %len, %c40, %nh, %c6, %out) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  //===-- input ---------------------------------------------------------===//

  func.func @ip6_rx(%pkt: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %c40 = arith.constant 40 : i64
    %c64 = arith.constant 64 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %out = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
    func.call @cnt(%c0) : (i64) -> ()
    %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
    %l3 = layout.load %pkt, @pkt::@l3_off : !llvm.ptr -> i64
    %len = llvm.call @pkt_len(%pkt) : (!llvm.ptr) -> i64
    %need = arith.addi %l3, %c40 : i64
    %long = arith.cmpi ule, %need, %len : i64
    %r = scf.if %long -> (!llvm.ptr) {
      %ip = llvm.getelementptr %f[%l3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b0 = func.call @b8(%ip, %c0) : (!llvm.ptr, i64) -> i64
      %ver = arith.shrui %b0, %c4 : i64
      %v6 = arith.cmpi eq, %ver, %c6 : i64
      %plen = func.call @be16_at(%ip, %c4) : (!llvm.ptr, i64) -> i64
      %tot = arith.addi %plen, %c40 : i64
      %end = arith.addi %l3, %tot : i64
      %fits = arith.cmpi ule, %end, %len : i64
      %src = llvm.getelementptr %ip[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dst = llvm.getelementptr %ip[%c24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %smc = func.call @is_mc(%src) : (!llvm.ptr) -> i1
      %s4 = llvm.call @ipa_is4(%src) : (!llvm.ptr) -> i1
      %d4 = llvm.call @ipa_is4(%dst) : (!llvm.ptr) -> i1
      %slo = func.call @is_loop(%src) : (!llvm.ptr) -> i1
      %dlo = func.call @is_loop(%dst) : (!llvm.ptr) -> i1
      %good0 = arith.andi %v6, %fits : i1
      %b1 = arith.ori %smc, %s4 : i1
      %b2 = arith.ori %d4, %slo : i1
      %b3 = arith.ori %b1, %b2 : i1
      %b4 = arith.ori %b3, %dlo : i1
      %nb = arith.xori %b4, %true : i1
      %good = arith.andi %good0, %nb : i1
      %rr = scf.if %good -> (!llvm.ptr) {
        llvm.call @pkt_trim(%pkt, %end) : (!llvm.ptr, i64) -> ()
        %dmc = func.call @is_mc(%dst) : (!llvm.ptr) -> i1
        %mine = scf.if %dmc -> (i1) {
          %j = llvm.call @mc_joined(%dst) : (!llvm.ptr) -> i1
          %nj = arith.xori %j, %true : i1
          scf.if %nj {
            %c23 = arith.constant 23 : i64
            func.call @cnt(%c23) : (i64) -> ()
          }
          scf.yield %j : i1
        } else {
          %loc = llvm.call @net_addr_is_local(%dst) : (!llvm.ptr) -> i1
          scf.yield %loc : i1
        }
        %r2 = scf.if %mine -> (!llvm.ptr) {
          %fl0 = layout.load %pkt, @pkt::@flags : !llvm.ptr -> i64
          %mcb = arith.select %dmc, %c64, %c0 : i64
          %fl1 = arith.ori %fl0, %c8 : i64
          %fl2 = arith.ori %fl1, %mcb : i64
          layout.store %fl2, %pkt, @pkt::@flags : i64, !llvm.ptr
          %w = func.call @ip6_walk(%ip, %tot, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          %r3 = func.call @rx_classify(%pkt, %ip, %l3, %tot, %w, %out, %dmc) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i1) -> !llvm.ptr
          scf.yield %r3 : !llvm.ptr
        } else {
          func.call @cnt(%c2) : (i64) -> ()
          llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
          scf.yield %null : !llvm.ptr
        }
        scf.yield %r2 : !llvm.ptr
      } else {
        func.call @cnt(%c1) : (i64) -> ()
        llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
        scf.yield %null : !llvm.ptr
      }
      scf.yield %rr : !llvm.ptr
    } else {
      func.call @cnt(%c1) : (i64) -> ()
      llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Acts on the walk result w (see ip6_walk).
  func.func private @rx_classify(%pkt: !llvm.ptr, %ip: !llvm.ptr, %l3: i64, %tot: i64, %w: i64, %out: !llvm.ptr, %dmc: i1) -> !llvm.ptr {
    %c4 = arith.constant 4 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %fp10 = llvm.getelementptr %out[0] : (!llvm.ptr) -> !llvm.ptr, i64
    %nh = llvm.load %fp10 {alignment = 1 : i64} : !llvm.ptr -> i64
    %fp11 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %hoff = llvm.load %fp11 {alignment = 1 : i64} : !llvm.ptr -> i64
    %fp12 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %nhoff = llvm.load %fp12 {alignment = 1 : i64} : !llvm.ptr -> i64
    %fp13 = llvm.getelementptr %out[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %ptr = llvm.load %fp13 {alignment = 1 : i64} : !llvm.ptr -> i64
    %fp14 = llvm.getelementptr %out[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %code = llvm.load %fp14 {alignment = 1 : i64} : !llvm.ptr -> i64
    %wi = arith.index_cast %w : i64 to index
    %r = scf.index_switch %wi -> !llvm.ptr
    case 0 {
      %l4 = arith.addi %l3, %hoff : i64
      %l4len = arith.subi %tot, %hoff : i64
      %nha = arith.addi %l3, %nhoff : i64
      layout.store %l4, %pkt, @pkt::@l4_off : i64, !llvm.ptr
      layout.store %nh, %pkt, @pkt::@proto : i64, !llvm.ptr
      layout.store %l4len, %pkt, @pkt::@l4_len : i64, !llvm.ptr
      layout.store %nha, %pkt, @pkt::@gso : i64, !llvm.ptr
      scf.yield %pkt : !llvm.ptr
    }
    case 1 {
      %q = func.call @frag_rx(%pkt, %ip, %tot, %hoff, %nhoff) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> !llvm.ptr
      scf.yield %q : !llvm.ptr
    }
    case 3 {
      func.call @icmp6_send_error(%pkt, %c4, %code, %ptr) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @cnt(%c4) : (i64) -> ()
      llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
      scf.yield %null : !llvm.ptr
    }
    case 4 {
      %uni = arith.xori %dmc, %true : i1
      scf.if %uni {
        func.call @icmp6_send_error(%pkt, %c4, %code, %ptr) : (!llvm.ptr, i64, i64, i64) -> ()
      }
      func.call @cnt(%c4) : (i64) -> ()
      llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
      scf.yield %null : !llvm.ptr
    }
    default {
      func.call @cnt(%c4) : (i64) -> ()
      llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Fragment header at fo, its Next Header byte (that held 44) at nhrel.
  func.func private @frag_rx(%pkt: !llvm.ptr, %ip: !llvm.ptr, %tot: i64, %fo: i64, %nhrel: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %offmask = arith.constant 65528 : i64
    %limit = arith.constant 65535 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %out2 = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
    %fh = llvm.getelementptr %ip[%fo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %nxt = func.call @b8(%fh, %c0) : (!llvm.ptr, i64) -> i64
    %w = func.call @be16_at(%fh, %c2) : (!llvm.ptr, i64) -> i64
    %offb = arith.andi %w, %offmask : i64
    %mb = arith.andi %w, %c1 : i64
    %more = arith.cmpi ne, %mb, %c0 : i64
    %id = func.call @be32_at(%fh, %c4) : (!llvm.ptr, i64) -> i64
    %hdr = arith.addi %fo, %c8 : i64
    %fl = arith.subi %tot, %hdr : i64
    %rem = arith.andi %fl, %c7 : i64
    %nz = arith.cmpi ne, %rem, %c0 : i64
    %bad8 = arith.andi %more, %nz : i1
    %ext = arith.addi %offb, %fl : i64
    %big = arith.cmpi ugt, %ext, %limit : i64
    %first = arith.cmpi eq, %offb, %c0 : i64
    %short = scf.if %first -> (i1) {
      %w2 = func.call @walk_from(%ip, %tot, %hdr, %nxt, %fo, %out2) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
      %s5 = arith.cmpi eq, %w2, %c5 : i64
      scf.yield %s5 : i1
    } else {
      scf.yield %false : i1
    }
    %fo2 = arith.addi %fo, %c2 : i64
    %code1 = arith.select %big, %c0, %c3 : i64
    %code = arith.select %bad8, %c0, %code1 : i64
    %ptr1 = arith.select %big, %fo2, %c0 : i64
    %ptr = arith.select %bad8, %c4, %ptr1 : i64
    %e1 = arith.ori %bad8, %big : i1
    %err = arith.ori %e1, %short : i1
    %r = scf.if %err -> (!llvm.ptr) {
      func.call @icmp6_send_error(%pkt, %c4, %code, %ptr) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @cnt(%c4) : (i64) -> ()
      llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
      scf.yield %null : !llvm.ptr
    } else {
      func.call @cnt(%c5) : (i64) -> ()
      %q = llvm.call @ipfrag_input(%pkt, %true, %id, %offb, %more, %hdr, %fo, %nhrel, %nxt) : (!llvm.ptr, i1, i64, i64, i1, i64, i64, i64, i64) -> !llvm.ptr
      %done = llvm.icmp "ne" %q, %null : !llvm.ptr
      %r2 = scf.if %done -> (!llvm.ptr) {
        func.call @cnt(%c6) : (i64) -> ()
        %q2 = func.call @ip6_rx(%q) : (!llvm.ptr) -> !llvm.ptr
        scf.yield %q2 : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      scf.yield %r2 : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @ip6_input(%pkt: !llvm.ptr) {
    %c3 = arith.constant 3 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %r = func.call @ip6_rx(%pkt) : (!llvm.ptr) -> !llvm.ptr
    %some = llvm.icmp "ne" %r, %null : !llvm.ptr
    scf.if %some {
      func.call @cnt(%c3) : (i64) -> ()
      llvm.call @ip_deliver(%r) : (!llvm.ptr) -> ()
    }
    return
  }

  //===-- neighbor cache and pending resolutions ------------------------===//

  // Cache value: @ip6_nc_val (address, MAC, router, reach_until).  Entries
  // never expire in the seqtab (capacity eviction only); NUD state is
  // REACHABLE while now < reach_until, STALE after, DELAY / PROBE while
  // the address is in @nuds (RFC 4861 §7.3.2).
  func.func private @nc_get(%a: !llvm.ptr, %val: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %false = arith.constant false
    %g = llvm.mlir.addressof @ncache : !llvm.ptr
    %mi = func.call @gload(%g) : (!llvm.ptr) -> i64
    %has = arith.cmpi ne, %mi, %c0 : i64
    %r = scf.if %has -> (i1) {
      %m = llvm.inttoptr %mi : i64 to !llvm.ptr
      %key = llvm.call @fnv1a64(%a, %c16) : (!llvm.ptr, i64) -> i64
      %hit = llvm.call @seqtab_get(%m, %key, %val) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %r2 = scf.if %hit -> (i1) {
        %same = llvm.call @ipa_eq(%val, %a) : (!llvm.ptr, !llvm.ptr) -> i1
        scf.yield %same : i1
      } else {
        scf.yield %false : i1
      }
      scf.yield %r2 : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

  // 0 miss, 1 REACHABLE, 2 STALE (or DELAY / PROBE); the MAC goes to mac.
  func.func private @nc_lookup(%a: !llvm.ptr, %mac: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %val = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
    %hit = func.call @nc_get(%a, %val) : (!llvm.ptr, !llvm.ptr) -> i1
    %r = scf.if %hit -> (i64) {
      %p = layout.addr %val, @ip6_nc_val::@mac : !llvm.ptr
      %u = llvm.call @memcpy(%mac, %p, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %ru = layout.load %val, @ip6_nc_val::@reach_until : !llvm.ptr -> i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %reach = arith.cmpi slt, %now, %ru : i64
      %st = arith.select %reach, %c1, %c2 : i64
      scf.yield %st : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Stores the entry for a: MAC, IsRouter, REACHABLE until `until` (0:
  // STALE).
  func.func private @nc_update(%a: !llvm.ptr, %mac: !llvm.ptr, %router: i64, %until: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %val = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
    %g = llvm.mlir.addressof @ncache : !llvm.ptr
    %mi = func.call @gload(%g) : (!llvm.ptr) -> i64
    %has = arith.cmpi ne, %mi, %c0 : i64
    scf.if %has {
      %m = llvm.inttoptr %mi : i64 to !llvm.ptr
      llvm.call @ipa_copy(%val, %a) : (!llvm.ptr, !llvm.ptr) -> ()
      layout.store %c0, %val, @ip6_nc_val::@mac : i64, !llvm.ptr
      %p = layout.addr %val, @ip6_nc_val::@mac : !llvm.ptr
      %u = llvm.call @memcpy(%p, %mac, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      layout.store %router, %val, @ip6_nc_val::@router : i64, !llvm.ptr
      layout.store %until, %val, @ip6_nc_val::@reach_until : i64, !llvm.ptr
      %key = llvm.call @fnv1a64(%a, %c16) : (!llvm.ptr, i64) -> i64
      // Replacement stamp: the time of this update (last confirmation).
      %now = llvm.call @monotonic_ns() : () -> i64
      %true = arith.constant true
      %r = llvm.call @seqtab_put(%m, %key, %val, %now, %true) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> i64
    }
    return
  }

  // BaseReachableTime := base and ReachableTime := a uniform draw in
  // [0.5, 1.5) x base (MIN_RANDOM_FACTOR, MAX_RANDOM_FACTOR, RFC 4861
  // §6.3.2), so neighbours' entries do not all expire together.
  func.func private @set_reach(%base: i64) {
    %c1 = arith.constant 1 : i64
    %v = llvm.call @rng_u64() : () -> i64
    %b1 = arith.maxui %base, %c1 : i64
    %j = arith.remui %v, %b1 : i64
    %half = arith.shrui %base, %c1 : i64
    %r = arith.addi %half, %j : i64
    %bg = llvm.mlir.addressof @base_reach_ns : !llvm.ptr
    func.call @gstore(%bg, %base) : (!llvm.ptr, i64) -> ()
    %rg = llvm.mlir.addressof @reach_ns : !llvm.ptr
    func.call @gstore(%rg, %r) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func private @reach_deadline() -> i64 {
    %now = llvm.call @monotonic_ns() : () -> i64
    %rg = llvm.mlir.addressof @reach_ns : !llvm.ptr
    %reach = func.call @gload(%rg) : (!llvm.ptr) -> i64
    %d = arith.addi %now, %reach : i64
    return %d : i64
  }

  // Unsolicited link-layer information (an NS's SLLA §7.2.3, an RA's
  // §6.3.4, a Redirect's TLLA §8.3): a new entry or a changed MAC becomes
  // STALE, an unchanged one keeps its state.  router -1 keeps IsRouter.
  func.func private @nc_learn(%a: !llvm.ptr, %mac: !llvm.ptr, %router: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %val = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
    %have = func.call @nc_get(%a, %val) : (!llvm.ptr, !llvm.ptr) -> i1
    %old = layout.addr %val, @ip6_nc_val::@mac : !llvm.ptr
    %same0 = func.call @mac_eq(%old, %mac) : (!llvm.ptr, !llvm.ptr) -> i1
    %same = arith.andi %have, %same0 : i1
    %oldr = layout.load %val, @ip6_nc_val::@router : !llvm.ptr -> i64
    %keep = arith.cmpi slt, %router, %c0 : i64
    %r0 = arith.select %have, %oldr, %c0 : i64
    %r = arith.select %keep, %r0, %router : i64
    %rchg = arith.cmpi ne, %r, %oldr : i64
    %chg = arith.xori %same, %true : i1
    %upd = arith.ori %chg, %rchg : i1
    scf.if %upd {
      %ru = layout.load %val, @ip6_nc_val::@reach_until : !llvm.ptr -> i64
      %until = arith.select %same, %ru, %c0 : i64
      func.call @nc_update(%a, %mac, %r, %until) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    }
    return
  }

  //===-- neighbor unreachability detection (RFC 4861 §7.3) -------------===//
  //
  // Sending to a STALE neighbor moves it to DELAY (an @nuds slot,
  // DELAY_FIRST_PROBE_TIME 5 s); without a confirmation by then it enters
  // PROBE: unicast NS every RetransTimer, at most MAX_UNICAST_SOLICIT = 3,
  // after which the entry is deleted (the next packet resolves afresh).
  // A solicited NA or an upper-layer confirmation (ip6_nd_confirm, from
  // TCP's forward progress) makes it REACHABLE for ReachableTime.  The ND
  // task runs the deadlines.  O(IP6_NUDS) per scan.

  func.func private @nud(%i: i64) -> !llvm.ptr {
    %sz = layout.size @ip6_nud
    %g = llvm.mlir.addressof @nuds : !llvm.ptr
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Index of a's live slot (want_free false) or of the first free one; -1
  // if none.  Caller holds nd_lock.
  func.func private @nud_scan(%a: !llvm.ptr, %want_free: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %true = arith.constant true
    %n = layout.constant @IP6_NUDS
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %p = func.call @nud(%i) : (i64) -> !llvm.ptr
      %st = layout.load %p, @ip6_nud::@state : !llvm.ptr -> i64
      %live = arith.cmpi ne, %st, %c0 : i64
      %eq = llvm.call @ipa_eq(%p, %a) : (!llvm.ptr, !llvm.ptr) -> i1
      %match = arith.andi %live, %eq : i1
      %free = arith.xori %live, %true : i1
      %hit0 = arith.select %want_free, %free, %match : i1
      %none = arith.cmpi slt, %f, %c0 : i64
      %hit = arith.andi %hit0, %none : i1
      %f2 = arith.select %hit, %i, %f : i64
      scf.yield %f2 : i64
    }
    return %r : i64
  }

  // STALE -> DELAY on use.
  func.func private @nud_start(%a: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %delay = arith.constant 5000000000 : i64
    %false = arith.constant false
    %true = arith.constant true
    %lk = llvm.mlir.addressof @nd_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %ex = func.call @nud_scan(%a, %false) : (!llvm.ptr, i1) -> i64
    %new = arith.cmpi slt, %ex, %c0 : i64
    %fr = func.call @nud_scan(%a, %true) : (!llvm.ptr, i1) -> i64
    %room = arith.cmpi sge, %fr, %c0 : i64
    %go = arith.andi %new, %room : i1
    scf.if %go {
      %p = func.call @nud(%fr) : (i64) -> !llvm.ptr
      llvm.call @ipa_copy(%p, %a) : (!llvm.ptr, !llvm.ptr) -> ()
      %now = llvm.call @monotonic_ns() : () -> i64
      %d = arith.addi %now, %delay : i64
      layout.store %c3, %p, @ip6_nud::@state : i64, !llvm.ptr
      layout.store %d, %p, @ip6_nud::@deadline : i64, !llvm.ptr
      layout.store %c0, %p, @ip6_nud::@probes : i64, !llvm.ptr
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    scf.if %go {
      func.call @wake_nd() : () -> ()
    }
    return
  }

  func.func private @nud_cancel(%a: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %false = arith.constant false
    %lk = llvm.mlir.addressof @nd_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %i = func.call @nud_scan(%a, %false) : (!llvm.ptr, i1) -> i64
    %has = arith.cmpi sge, %i, %c0 : i64
    scf.if %has {
      %p = func.call @nud(%i) : (i64) -> !llvm.ptr
      layout.store %c0, %p, @ip6_nud::@state : i64, !llvm.ptr
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  // Reachability confirmed for the neighbor of a (next hop of a global
  // destination, a itself when on-link): REACHABLE again.
  func.func @ip6_nd_confirm(%dst: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nh = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %val = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
    %ll = func.call @is_ll(%dst) : (!llvm.ptr) -> i1
    %rr = scf.if %ll -> (i64) {
      llvm.call @ipa_copy(%nh, %dst) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %x = llvm.call @route_lookup(%dst, %nh, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    %routed = arith.cmpi eq, %rr, %c0 : i64
    %have = scf.if %routed -> (i1) {
      %h = func.call @nc_get(%nh, %val) : (!llvm.ptr, !llvm.ptr) -> i1
      scf.yield %h : i1
    } else {
      %false = arith.constant false
      scf.yield %false : i1
    }
    scf.if %have {
      %mac = layout.addr %val, @ip6_nc_val::@mac : !llvm.ptr
      %rt = layout.load %val, @ip6_nc_val::@router : !llvm.ptr -> i64
      %d = func.call @reach_deadline() : () -> i64
      func.call @nc_update(%nh, %mac, %rt, %d) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      func.call @nud_cancel(%nh) : (!llvm.ptr) -> ()
    }
    return
  }

  // DELAY and PROBE deadlines due at now; returns the next deadline.
  func.func private @nud_step(%now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c25 = arith.constant 25 : i64
    %inf = arith.constant 9223372036854775807 : i64
    %ta = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %lk = llvm.mlir.addressof @nd_lock : !llvm.ptr
    %rg = llvm.mlir.addressof @retrans_ns : !llvm.ptr
    %n = layout.constant @IP6_NUDS
    %best = scf.for %i = %c0 to %n step %c1 iter_args(%b = %inf) -> (i64) : i64 {
      %rt = func.call @gload(%rg) : (!llvm.ptr) -> i64
      %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %p = func.call @nud(%i) : (i64) -> !llvm.ptr
      %st = layout.load %p, @ip6_nud::@state : !llvm.ptr -> i64
      %dl = layout.load %p, @ip6_nud::@deadline : !llvm.ptr -> i64
      %pr = layout.load %p, @ip6_nud::@probes : !llvm.ptr -> i64
      %live = arith.cmpi ne, %st, %c0 : i64
      %due0 = arith.cmpi sle, %dl, %now : i64
      %due = arith.andi %live, %due0 : i1
      %more = arith.cmpi ult, %pr, %c3 : i64
      %probe = arith.andi %due, %more : i1
      %true = arith.constant true
      %nmore = arith.xori %more, %true : i1
      %drop = arith.andi %due, %nmore : i1
      %nd = arith.addi %now, %rt : i64
      %pr1 = arith.addi %pr, %c1 : i64
      scf.if %probe {
        layout.store %c4, %p, @ip6_nud::@state : i64, !llvm.ptr
        layout.store %pr1, %p, @ip6_nud::@probes : i64, !llvm.ptr
        layout.store %nd, %p, @ip6_nud::@deadline : i64, !llvm.ptr
      }
      scf.if %drop {
        layout.store %c0, %p, @ip6_nud::@state : i64, !llvm.ptr
      }
      scf.if %due {
        llvm.call @ipa_copy(%ta, %p) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
      scf.if %probe {
        %x = func.call @nd_send_ns_to(%ta) : (!llvm.ptr) -> i64
        func.call @cnt(%c24) : (i64) -> ()
      }
      scf.if %drop {
        %g = llvm.mlir.addressof @ncache : !llvm.ptr
        %mi = func.call @gload(%g) : (!llvm.ptr) -> i64
        %m = llvm.inttoptr %mi : i64 to !llvm.ptr
        %key = llvm.call @fnv1a64(%ta, %c16) : (!llvm.ptr, i64) -> i64
        %y = llvm.call @seqtab_del(%m, %key) : (!llvm.ptr, i64) -> i1
        func.call @cnt(%c25) : (i64) -> ()
      }
      %stays = arith.xori %drop, %true : i1
      %alive = arith.andi %live, %stays : i1
      %nx0 = arith.select %probe, %nd, %dl : i64
      %nx = arith.select %alive, %nx0, %inf : i64
      %b2 = arith.minsi %b, %nx : i64
      scf.yield %b2 : i64
    }
    return %best : i64
  }

  func.func private @pend(%i: i64) -> !llvm.ptr {
    %sz = layout.size @ip6_pend
    %g = llvm.mlir.addressof @pends : !llvm.ptr
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Index of the pending entry for a (want_free false) or of the first free
  // entry (want_free true), -1 if none; the caller holds nd_lock.
  func.func private @pend_scan(%a: !llvm.ptr, %want_free: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %true = arith.constant true
    %r:2 = scf.while (%i = %c0, %f = %m1) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %i, %c16 : i64
      %nf = arith.cmpi slt, %f, %c0 : i64
      %go = arith.andi %more, %nf : i1
      scf.condition(%go) %i, %f : i64, i64
    } do {
    ^bb0(%i1: i64, %f1: i64):
      %p = func.call @pend(%i1) : (i64) -> !llvm.ptr
      %u = layout.load %p, @ip6_pend::@used : !llvm.ptr -> i64
      %used = arith.cmpi ne, %u, %c0 : i64
      %eq = llvm.call @ipa_eq(%p, %a) : (!llvm.ptr, !llvm.ptr) -> i1
      %match = arith.andi %used, %eq : i1
      %free = arith.xori %used, %true : i1
      %hit = arith.select %want_free, %free, %match : i1
      %f2 = arith.select %hit, %i1, %f1 : i64
      %i2 = arith.addi %i1, %c1 : i64
      scf.yield %i2, %f2 : i64, i64
    }
    return %r#1 : i64
  }

  func.func private @pend_has(%a: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %false = arith.constant false
    %lk = llvm.mlir.addressof @nd_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %i = func.call @pend_scan(%a, %false) : (!llvm.ptr, i1) -> i64
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    %r = arith.cmpi sge, %i, %c0 : i64
    return %r : i1
  }

  // Frame at the IPv6 header -> Ethernet.
  func.func private @eth6(%pkt: !llvm.ptr, %mac: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %et = arith.constant 34525 : i64
    %r = llvm.call @eth_output(%pkt, %mac, %et) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %k = arith.select %ok, %c7, %c9 : i64
    func.call @cnt(%k) : (i64) -> ()
    return %r : i64
  }

  // Sends pkt to the unicast next hop nh: cached MAC, or queued behind a
  // Neighbor Solicitation (RFC 4861 §7.2.2).
  func.func private @nd_queue(%pkt: !llvm.ptr, %nh: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c12 = arith.constant 12 : i64
    %enobufs = arith.constant -105 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %mac = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %tsrc = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %lk = llvm.mlir.addressof @nd_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %ncs = func.call @nc_lookup(%nh, %mac) : (!llvm.ptr, !llvm.ptr) -> i64
    %hit = arith.cmpi ne, %ncs, %c0 : i64
    %res:2 = scf.if %hit -> (i64, !llvm.ptr) {
      scf.yield %c0, %null : i64, !llvm.ptr
    } else {
      %idx = func.call @pend_scan(%nh, %false) : (!llvm.ptr, i1) -> i64
      %has = arith.cmpi sge, %idx, %c0 : i64
      %r2:2 = scf.if %has -> (i64, !llvm.ptr) {
        %p = func.call @pend(%idx) : (i64) -> !llvm.ptr
        %n = layout.load %p, @ip6_pend::@queued : !llvm.ptr -> i64
        %room = arith.cmpi ult, %n, %c3 : i64
        %d = scf.if %room -> (!llvm.ptr) {
          layout.store %pkt, %p, @ip6_pend::@queue[%n] : !llvm.ptr, !llvm.ptr
          %n1 = arith.addi %n, %c1 : i64
          layout.store %n1, %p, @ip6_pend::@queued : i64, !llvm.ptr
          scf.yield %null : !llvm.ptr
        } else {
          %q0 = layout.load %p, @ip6_pend::@queue[%c0] : !llvm.ptr -> !llvm.ptr
          %q1 = layout.load %p, @ip6_pend::@queue[%c1] : !llvm.ptr -> !llvm.ptr
          %q2 = layout.load %p, @ip6_pend::@queue[%c2] : !llvm.ptr -> !llvm.ptr
          layout.store %q1, %p, @ip6_pend::@queue[%c0] : !llvm.ptr, !llvm.ptr
          layout.store %q2, %p, @ip6_pend::@queue[%c1] : !llvm.ptr, !llvm.ptr
          layout.store %pkt, %p, @ip6_pend::@queue[%c2] : !llvm.ptr, !llvm.ptr
          scf.yield %q0 : !llvm.ptr
        }
        scf.yield %c1, %d : i64, !llvm.ptr
      } else {
        %fr = func.call @pend_scan(%nh, %true) : (!llvm.ptr, i1) -> i64
        %hasf = arith.cmpi sge, %fr, %c0 : i64
        %r3 = scf.if %hasf -> (i64) {
          %pf = func.call @pend(%fr) : (i64) -> !llvm.ptr
          llvm.call @ipa_copy(%pf, %nh) : (!llvm.ptr, !llvm.ptr) -> ()
          %fr0 = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
          %s = llvm.getelementptr %fr0[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %p16 = layout.addr %pf, @ip6_pend::@source : !llvm.ptr
          llvm.call @ipa_copy(%p16, %s) : (!llvm.ptr, !llvm.ptr) -> ()
          llvm.call @ipa_copy(%tsrc, %s) : (!llvm.ptr, !llvm.ptr) -> ()
          layout.store %c1, %pf, @ip6_pend::@used : i64, !llvm.ptr
          layout.store %c1, %pf, @ip6_pend::@tries : i64, !llvm.ptr
          %now = llvm.call @monotonic_ns() : () -> i64
          %rg = llvm.mlir.addressof @retrans_ns : !llvm.ptr
          %rt = func.call @gload(%rg) : (!llvm.ptr) -> i64
          %nx = arith.addi %now, %rt : i64
          layout.store %nx, %pf, @ip6_pend::@next_tx : i64, !llvm.ptr
          layout.store %c1, %pf, @ip6_pend::@queued : i64, !llvm.ptr
          layout.store %pkt, %pf, @ip6_pend::@queue[%c0] : !llvm.ptr, !llvm.ptr
          scf.yield %c2 : i64
        } else {
          scf.yield %c3 : i64
        }
        scf.yield %r3, %null : i64, !llvm.ptr
      }
      scf.yield %r2#0, %r2#1 : i64, !llvm.ptr
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    %ai = arith.index_cast %res#0 : i64 to index
    %r = scf.index_switch %ai -> i64
    case 0 {
      %stale = arith.cmpi eq, %ncs, %c2 : i64
      scf.if %stale {
        func.call @nud_start(%nh) : (!llvm.ptr) -> ()
      }
      %x = func.call @eth6(%pkt, %mac) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    case 1 {
      %dn = llvm.icmp "ne" %res#1, %null : !llvm.ptr
      scf.if %dn {
        llvm.call @pkt_free(%res#1) : (!llvm.ptr) -> ()
        func.call @cnt(%c12) : (i64) -> ()
      }
      scf.yield %c0 : i64
    }
    case 2 {
      %x2 = func.call @nd_send_ns(%nh, %tsrc, %true) : (!llvm.ptr, !llvm.ptr, i1) -> i64
      func.call @wake_nd() : () -> ()
      scf.yield %c0 : i64
    }
    default {
      llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
      func.call @cnt(%c9) : (i64) -> ()
      scf.yield %enobufs : i64
    }
    return %r : i64
  }

  // a resolved to mac: sends its queued packets; true when it was pending.
  func.func private @nd_resolved(%a: !llvm.ptr, %mac: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %lk = llvm.mlir.addressof @nd_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %idx = func.call @pend_scan(%a, %false) : (!llvm.ptr, i1) -> i64
    %has = arith.cmpi sge, %idx, %c0 : i64
    %q:4 = scf.if %has -> (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) {
      %p = func.call @pend(%idx) : (i64) -> !llvm.ptr
      %n = layout.load %p, @ip6_pend::@queued : !llvm.ptr -> i64
      %q0 = layout.load %p, @ip6_pend::@queue[%c0] : !llvm.ptr -> !llvm.ptr
      %q1 = layout.load %p, @ip6_pend::@queue[%c1] : !llvm.ptr -> !llvm.ptr
      %q2 = layout.load %p, @ip6_pend::@queue[%c2] : !llvm.ptr -> !llvm.ptr
      layout.store %c0, %p, @ip6_pend::@used : i64, !llvm.ptr
      layout.store %c0, %p, @ip6_pend::@queued : i64, !llvm.ptr
      scf.yield %n, %q0, %q1, %q2 : i64, !llvm.ptr, !llvm.ptr, !llvm.ptr
    } else {
      scf.yield %c0, %null, %null, %null : i64, !llvm.ptr, !llvm.ptr, !llvm.ptr
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    %s0 = arith.cmpi ugt, %q#0, %c0 : i64
    scf.if %s0 {
      %x0 = func.call @eth6(%q#1, %mac) : (!llvm.ptr, !llvm.ptr) -> i64
    }
    %s1 = arith.cmpi ugt, %q#0, %c1 : i64
    scf.if %s1 {
      %x1 = func.call @eth6(%q#2, %mac) : (!llvm.ptr, !llvm.ptr) -> i64
    }
    %s2 = arith.cmpi ugt, %q#0, %c2 : i64
    scf.if %s2 {
      %x2 = func.call @eth6(%q#3, %mac) : (!llvm.ptr, !llvm.ptr) -> i64
    }
    return %has : i1
  }

  //===-- multicast listener (MLDv2, RFC 3810) ---------------------------===//
  //
  // Group membership, reports and query timers live in net/igmp.mlir (one
  // state machine for IGMPv3 and MLDv2); this part parses queries and
  // frames the messages.  The solicited-node group of every tentative or
  // assigned address is joined there from any source (RFC 4862 §5.4.2);
  // all-nodes ff02::1 is always joined and never reported (§6).  ip6_rx
  // drops multicast for groups not joined (mc_joined).

  // Uniform delay in [0, max) ns (max > 0).
  func.func private @rand_below(%max: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %m = arith.maxui %max, %c1 : i64
    %v = llvm.call @rng_u64() : () -> i64
    %r = arith.remui %v, %m : i64
    return %r : i64
  }

  // Sends the MLD message held in pkt (checksum 0) to dst16 (ff02::16 for
  // MLDv2 Reports; the group or ff02::2 for MLDv1): a Hop-by-Hop header
  // with a Router Alert (MLD, RFC 2711) is prepended, hop limit 1, from
  // the link-local address or :: before one is assigned (RFC 3810
  // §5.2.13-§5.2.15).  Consumes pkt.
  func.func @ip6_mld_output(%pkt: !llvm.ptr, %dst: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c22 = arith.constant 22 : i64
    %c58 = arith.constant 58 : i64
    %m1 = arith.constant -1 : i64
    %enobufs = arith.constant -105 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %src = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %len = llvm.call @pkt_len(%pkt) : (!llvm.ptr) -> i64
    %m = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
    %x = llvm.call @net_src_for(%dst, %src) : (!llvm.ptr, !llvm.ptr) -> i64
    %ck = func.call @ip6_l4_csum(%src, %dst, %c58, %m, %len) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %m2 = llvm.getelementptr %m[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @be16_st(%m2, %ck) : (!llvm.ptr, i64) -> ()
    %f = llvm.call @pkt_push(%pkt, %c8) : (!llvm.ptr, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %f, %null : !llvm.ptr
    %r = scf.if %ok -> (i64) {
      // Hop-by-Hop: next header 58, length 0, Router Alert (MLD), PadN.
      func.call @sb(%f, %c0, %c58) : (!llvm.ptr, i64, i64) -> ()
      func.call @sb(%f, %c1, %c0) : (!llvm.ptr, i64, i64) -> ()
      %ra = arith.constant 84017152 : i64
      %f2 = llvm.getelementptr %f[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be32_st(%f2, %ra) : (!llvm.ptr, i64) -> ()
      %padn = arith.constant 256 : i64
      %f6 = llvm.getelementptr %f[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be16_st(%f6, %padn) : (!llvm.ptr, i64) -> ()
      func.call @cnt(%c22) : (i64) -> ()
      %y = func.call @ip6_output(%pkt, %src, %dst, %c0, %m1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %y : i64
    } else {
      llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
      func.call @cnt(%c9) : (i64) -> ()
      scf.yield %enobufs : i64
    }
    return %r : i64
  }

  // Multicast Listener Query (RFC 3810 §5.1, §8.1): from a link-local
  // source; 24 bytes is an MLDv1 query (RFC 2710), 28 + 16 * sources an
  // MLDv2 one, other lengths are ignored.  Maximum Response Delay from the
  // Maximum Response Code (§5.1.3: exponential form from 32768), QRV and
  // QQIC (§5.1.8-§5.1.9, QQIC like IGMP's Max Resp Code), the sources (at
  // most MC_QSRC, more answer group-wide); net/igmp.mlir mc_query decides.
  func.func private @mld_query(%ip: !llvm.ptr, %m: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c24 = arith.constant 24 : i64
    %c25 = arith.constant 25 : i64
    %c26 = arith.constant 26 : i64
    %c28 = arith.constant 28 : i64
    %c128 = arith.constant 128 : i64
    %c4095 = arith.constant 4095 : i64
    %c4096 = arith.constant 4096 : i64
    %c32768 = arith.constant 32768 : i64
    %ms = arith.constant 1000000 : i64
    %sec = arith.constant 1000000000 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %src = llvm.getelementptr %ip[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ll = func.call @is_ll(%src) : (!llvm.ptr) -> i1
    %v1 = arith.cmpi eq, %len, %c24 : i64
    %v2 = arith.cmpi uge, %len, %c28 : i64
    %nsrc = scf.if %v2 -> (i64) {
      %n = func.call @be16_at(%m, %c26) : (!llvm.ptr, i64) -> i64
      scf.yield %n : i64
    } else {
      scf.yield %c0 : i64
    }
    %sl = arith.muli %nsrc, %c16 : i64
    %need = arith.addi %sl, %c28 : i64
    %fits = arith.cmpi ule, %need, %len : i64
    %v2ok = arith.andi %v2, %fits : i1
    %known = arith.ori %v1, %v2ok : i1
    %ok = arith.andi %ll, %known : i1
    scf.if %ok {
      %mrc = func.call @be16_at(%m, %c4) : (!llvm.ptr, i64) -> i64
      %expf = arith.cmpi uge, %mrc, %c32768 : i64
      %big = arith.andi %v2, %expf : i1
      %mant0 = arith.andi %mrc, %c4095 : i64
      %mant = arith.ori %mant0, %c4096 : i64
      %e0 = arith.shrui %mrc, %c12 : i64
      %e1 = arith.andi %e0, %c7 : i64
      %e = arith.addi %e1, %c3 : i64
      %bigv = arith.shli %mant, %e : i64
      %mrd = arith.select %big, %bigv, %mrc : i64
      %mrdns = arith.muli %mrd, %ms : i64
      %qrv = scf.if %v2 -> (i64) {
        %b = func.call @b8(%m, %c24) : (!llvm.ptr, i64) -> i64
        %q = arith.andi %b, %c7 : i64
        scf.yield %q : i64
      } else {
        scf.yield %c0 : i64
      }
      %qi = scf.if %v2 -> (i64) {
        %b = func.call @b8(%m, %c25) : (!llvm.ptr, i64) -> i64
        %small = arith.cmpi ult, %b, %c128 : i64
        %qm0 = arith.andi %b, %c15 : i64
        %qm = arith.ori %qm0, %c16 : i64
        %qe0 = arith.shrui %b, %c4 : i64
        %qe1 = arith.andi %qe0, %c7 : i64
        %qe = arith.addi %qe1, %c3 : i64
        %qb = arith.shli %qm, %qe : i64
        %q = arith.select %small, %b, %qb : i64
        %qn = arith.muli %q, %sec : i64
        scf.yield %qn : i64
      } else {
        scf.yield %c0 : i64
      }
      %cap = layout.constant @MC_QSRC
      %fitq = arith.cmpi ule, %nsrc, %cap : i64
      %n = arith.select %fitq, %nsrc, %c0 : i64
      %srcs = llvm.getelementptr %m[%c28] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %grp = llvm.getelementptr %m[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %general = llvm.call @ipa_is_unspec(%grp) : (!llvm.ptr) -> i1
      %gp = arith.select %general, %null, %grp : !llvm.ptr
      %ver = arith.select %v1, %c2, %c3 : i64
      llvm.call @mc_query(%true, %gp, %srcs, %n, %mrdns, %qrv, %qi, %ver) : (i1, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
    } else {
      func.call @cnt(%c17) : (i64) -> ()
    }
    return
  }

  //===-- tentative addresses (RFC 4862 §5.4) ---------------------------===//

  func.func private @tent(%i: i64) -> !llvm.ptr {
    %sz = layout.size @ip6_tent
    %g = llvm.mlir.addressof @tents : !llvm.ptr
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Index of the live tentative entry for a (want_free false) or the first
  // free entry, -1 if none; the caller holds nd_lock.
  func.func private @tent_scan(%a: !llvm.ptr, %want_free: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %m1 = arith.constant -1 : i64
    %true = arith.constant true
    %r:2 = scf.while (%i = %c0, %f = %m1) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %i, %c4 : i64
      %nf = arith.cmpi slt, %f, %c0 : i64
      %go = arith.andi %more, %nf : i1
      scf.condition(%go) %i, %f : i64, i64
    } do {
    ^bb0(%i1: i64, %f1: i64):
      %p = func.call @tent(%i1) : (i64) -> !llvm.ptr
      %s = layout.load %p, @ip6_tent::@state : !llvm.ptr -> i64
      %live = arith.cmpi ne, %s, %c0 : i64
      %eq = llvm.call @ipa_eq(%p, %a) : (!llvm.ptr, !llvm.ptr) -> i1
      %match = arith.andi %live, %eq : i1
      %free = arith.xori %live, %true : i1
      %hit = arith.select %want_free, %free, %match : i1
      %f2 = arith.select %hit, %i1, %f1 : i64
      %i2 = arith.addi %i1, %c1 : i64
      scf.yield %i2, %f2 : i64, i64
    }
    return %r#1 : i64
  }

  // Starts DAD for a (probe at deadline dl); false when a is already
  // tentative or the table is full.
  func.func private @tent_add(%a: !llvm.ptr, %plen: i64, %dl: i64, %pfx: i64) -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c20 = arith.constant 20 : i64
    %true = arith.constant true
    %false = arith.constant false
    %lk = llvm.mlir.addressof @nd_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %ex = func.call @tent_scan(%a, %false) : (!llvm.ptr, i1) -> i64
    %fr = func.call @tent_scan(%a, %true) : (!llvm.ptr, i1) -> i64
    %new = arith.cmpi slt, %ex, %c0 : i64
    %room = arith.cmpi sge, %fr, %c0 : i64
    %can = arith.andi %new, %room : i1
    scf.if %can {
      %p = func.call @tent(%fr) : (i64) -> !llvm.ptr
      llvm.call @ipa_copy(%p, %a) : (!llvm.ptr, !llvm.ptr) -> ()
      layout.store %c1, %p, @ip6_tent::@state : i64, !llvm.ptr
      layout.store %dl, %p, @ip6_tent::@deadline : i64, !llvm.ptr
      layout.store %plen, %p, @ip6_tent::@plen : i64, !llvm.ptr
      layout.store %pfx, %p, @ip6_tent::@prefix : i64, !llvm.ptr
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    scf.if %can {
      // Join the solicited-node group before probing (RFC 4862 §5.4.2).
      %snm = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
      func.call @ip6_snm(%a, %snm) : (!llvm.ptr, !llvm.ptr) -> ()
      %jn = llvm.call @mc_join(%snm, %null) : (!llvm.ptr, !llvm.ptr) -> i64
      %jfail = arith.cmpi slt, %jn, %c0 : i64
      scf.if %jfail {
        func.call @cnt(%c20) : (i64) -> ()
      }
      func.call @wake_nd() : () -> ()
    }
    %noroom = arith.xori %room, %true : i1
    %full = arith.andi %new, %noroom : i1
    scf.if %full {
      func.call @cnt(%c20) : (i64) -> ()
    }
    return %can : i1
  }

  func.func private @is_tentative(%a: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %false = arith.constant false
    %lk = llvm.mlir.addressof @nd_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %i = func.call @tent_scan(%a, %false) : (!llvm.ptr, i1) -> i64
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    %r = arith.cmpi sge, %i, %c0 : i64
    return %r : i1
  }

  // Someone else uses tentative address a (RFC 4862 §5.4.3, §5.4.4): the
  // address is abandoned, its group left and the conflict logged; an
  // RFC 7217 address is regenerated with the next DAD_Counter, at most
  // IDGEN_RETRIES = 3 times (RFC 7217 §6).  True when a was tentative.
  func.func private @dad_conflict(%a: !llvm.ptr) -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c19 = arith.constant 19 : i64
    %m1 = arith.constant -1 : i64
    %false = arith.constant false
    %lk = llvm.mlir.addressof @nd_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %i = func.call @tent_scan(%a, %false) : (!llvm.ptr, i1) -> i64
    %has = arith.cmpi sge, %i, %c0 : i64
    %pfx = scf.if %has -> (i64) {
      %p = func.call @tent(%i) : (i64) -> !llvm.ptr
      layout.store %c0, %p, @ip6_tent::@state : i64, !llvm.ptr
      %x = layout.load %p, @ip6_tent::@prefix : !llvm.ptr -> i64
      scf.yield %x : i64
    } else {
      scf.yield %m1 : i64
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    scf.if %has {
      func.call @cnt(%c19) : (i64) -> ()
      %m = llvm.mlir.addressof @msg_dup : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      %snm = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
      func.call @ip6_snm(%a, %snm) : (!llvm.ptr, !llvm.ptr) -> ()
      %lv = llvm.call @mc_leave(%snm, %null) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @regen(%pfx) : (i64) -> ()
    }
    return %has : i1
  }

  // The address of prefix entry pfx (-1: fe80::/64) with DAD_Counter dad
  // into out.
  func.func private @form_addr(%prefix: !llvm.ptr, %dad: i64, %out: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %mac = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.call @net_mac(%mac) : (!llvm.ptr) -> ()
    %sec = llvm.mlir.addressof @secret : !llvm.ptr
    %r = func.call @ip6_stable_addr(%prefix, %c64, %mac, %dad, %sec, %out) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  // A new address after a DAD conflict (RFC 7217 §6), probed after a
  // random delay below 1 s.
  func.func private @regen(%pfx: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c64 = arith.constant 64 : i64
    %m1 = arith.constant -1 : i64
    %sec = arith.constant 1000000000 : i64
    %a = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %pb = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %lk = llvm.mlir.addressof @nd_lock : !llvm.ptr
    %ll = arith.cmpi slt, %pfx, %c0 : i64
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %dad = scf.if %ll -> (i64) {
      %g = llvm.mlir.addressof @ll_dad : !llvm.ptr
      %d0 = llvm.load %g : !llvm.ptr -> i64
      %d1 = arith.addi %d0, %c1 : i64
      llvm.store %d1, %g : i64, !llvm.ptr
      %lp = llvm.mlir.addressof @a_llpfx : !llvm.ptr
      llvm.call @ipa_copy(%pb, %lp) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %d1 : i64
    } else {
      %e = func.call @pfx(%pfx) : (i64) -> !llvm.ptr
      %d0 = layout.load %e, @ip6_prefix::@dad_count : !llvm.ptr -> i64
      %d1 = arith.addi %d0, %c1 : i64
      layout.store %d1, %e, @ip6_prefix::@dad_count : i64, !llvm.ptr
      llvm.call @ipa_copy(%pb, %e) : (!llvm.ptr, !llvm.ptr) -> ()
      %over = arith.cmpi sgt, %d1, %c3 : i64
      scf.if %over {
        layout.store %c0, %e, @ip6_prefix::@has_addr : i64, !llvm.ptr
      }
      scf.yield %d1 : i64
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    %retry = arith.cmpi sle, %dad, %c3 : i64
    scf.if %retry {
      %x = func.call @form_addr(%pb, %dad, %a) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %truer = arith.constant true
      %nl = arith.xori %ll, %truer : i1
      scf.if %nl {
        %fl2 = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
        %e = func.call @pfx(%pfx) : (i64) -> !llvm.ptr
        %ea = layout.addr %e, @ip6_prefix::@addr : !llvm.ptr
        llvm.call @ipa_copy(%ea, %a) : (!llvm.ptr, !llvm.ptr) -> ()
        llvm.call @spin_unlock_irqrestore(%lk, %fl2) : (!llvm.ptr, i64) -> ()
      }
      %rnd = func.call @rand_below(%sec) : (i64) -> i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %dl = arith.addi %now, %rnd : i64
      %t = func.call @tent_add(%a, %c64, %dl, %pfx) : (!llvm.ptr, i64, i64, i64) -> i1
    } else {
      %m = llvm.mlir.addressof @msg_giveup : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
    }
    return
  }

  //===-- prefix list and default router (RFC 4861 §6.3.4, RFC 4862) ----===//
  //
  // Prefix Information options fill @prefixes: the on-link lifetime of a
  // prefix with L installs its route until it expires (valid lifetime 0
  // removes it at once); a /64 with A gets one RFC 7217 address whose
  // preferred and valid lifetimes follow RFC 4862 §5.5.3 e (a valid
  // lifetime is only shortened to two hours, never below what remains when
  // that is under two hours).  The ND task expires them: on-link routes
  // are removed (route_del), an address past its preferred lifetime is
  // deprecated (net_addr_set_deprecated), past its valid lifetime deleted
  // (net_addr_del) and its group left; the default router goes when its
  // lifetime ends.  A PIO with R (RFC 6275 §7.2) carries the router's
  // global address (ip6_router_global).  O(IP6_PREFIXES) per step.

  func.func private @pfx(%i: i64) -> !llvm.ptr {
    %sz = layout.size @ip6_prefix
    %g = llvm.mlir.addressof @prefixes : !llvm.ptr
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Entry for (prefix, plen), created when absent; -1 when the list is
  // full.  Caller holds nd_lock.
  func.func private @pfx_get(%prefix: !llvm.ptr, %plen: i64, %create: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %n = layout.constant @IP6_PREFIXES
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%f = %m1, %fr = %m1) -> (i64, i64) : i64 {
      %p = func.call @pfx(%i) : (i64) -> !llvm.ptr
      %u = layout.load %p, @ip6_prefix::@used : !llvm.ptr -> i64
      %used = arith.cmpi ne, %u, %c0 : i64
      %pl = layout.load %p, @ip6_prefix::@plen : !llvm.ptr -> i64
      %eq = llvm.call @ipa_eq(%p, %prefix) : (!llvm.ptr, !llvm.ptr) -> i1
      %samel = arith.cmpi eq, %pl, %plen : i64
      %m0 = arith.andi %used, %eq : i1
      %m = arith.andi %m0, %samel : i1
      %nf = arith.cmpi slt, %f, %c0 : i64
      %take = arith.andi %m, %nf : i1
      %f2 = arith.select %take, %i, %f : i64
      %free = arith.cmpi eq, %u, %c0 : i64
      %nfr = arith.cmpi slt, %fr, %c0 : i64
      %tf = arith.andi %free, %nfr : i1
      %fr2 = arith.select %tf, %i, %fr : i64
      scf.yield %f2, %fr2 : i64, i64
    }
    %found = arith.cmpi sge, %r#0, %c0 : i64
    %room = arith.cmpi sge, %r#1, %c0 : i64
    %mk = arith.andi %create, %room : i1
    %res = scf.if %found -> (i64) {
      scf.yield %r#0 : i64
    } else {
      %x = scf.if %mk -> (i64) {
        %p = func.call @pfx(%r#1) : (i64) -> !llvm.ptr
        %sz = layout.size @ip6_prefix
        %z = arith.constant 0 : i8
        %u = llvm.call @memset(%p, %z, %sz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        llvm.call @ipa_copy(%p, %prefix) : (!llvm.ptr, !llvm.ptr) -> ()
        layout.store %plen, %p, @ip6_prefix::@plen : i64, !llvm.ptr
        layout.store %c1, %p, @ip6_prefix::@used : i64, !llvm.ptr
        scf.yield %r#1 : i64
      } else {
        scf.yield %m1 : i64
      }
      scf.yield %x : i64
    }
    return %res : i64
  }

  // Absolute end of a lifetime of `secs` seconds (0xffffffff: infinite).
  func.func private @life_until(%now: i64, %secs: i64) -> i64 {
    %infs = arith.constant 4294967295 : i64
    %inf = arith.constant 9223372036854775807 : i64
    %sec = arith.constant 1000000000 : i64
    %forever = arith.cmpi eq, %secs, %infs : i64
    %ns = arith.muli %secs, %sec : i64
    %t = arith.addi %now, %ns : i64
    %r = arith.select %forever, %inf, %t : i64
    return %r : i64
  }

  // Expiries due at now; returns the next deadline.
  func.func private @prefix_step(%now: i64) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c26 = arith.constant 26 : i64
    %c27 = arith.constant 27 : i64
    %inf = arith.constant 9223372036854775807 : i64
    %true = arith.constant true
    %tp = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %ta = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %snm = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %lk = llvm.mlir.addressof @nd_lock : !llvm.ptr
    %n = layout.constant @IP6_PREFIXES
    %best = scf.for %i = %c0 to %n step %c1 iter_args(%b = %inf) -> (i64) : i64 {
      %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %p = func.call @pfx(%i) : (i64) -> !llvm.ptr
      %u = layout.load %p, @ip6_prefix::@used : !llvm.ptr -> i64
      %used = arith.cmpi ne, %u, %c0 : i64
      %on = layout.load %p, @ip6_prefix::@onlink_until : !llvm.ptr -> i64
      %ha = layout.load %p, @ip6_prefix::@has_addr : !llvm.ptr -> i64
      %vu = layout.load %p, @ip6_prefix::@valid_until : !llvm.ptr -> i64
      %pu = layout.load %p, @ip6_prefix::@pref_until : !llvm.ptr -> i64
      %dep = layout.load %p, @ip6_prefix::@deprecated : !llvm.ptr -> i64
      %pl = layout.load %p, @ip6_prefix::@plen : !llvm.ptr -> i64
      %onset = arith.cmpi ne, %on, %c0 : i64
      %ondue0 = arith.cmpi sle, %on, %now : i64
      %on1 = arith.andi %used, %onset : i1
      %e_on = arith.andi %on1, %ondue0 : i1
      %assigned0 = arith.cmpi eq, %ha, %c2 : i64
      %assigned = arith.andi %used, %assigned0 : i1
      %vdue = arith.cmpi sle, %vu, %now : i64
      %e_addr = arith.andi %assigned, %vdue : i1
      %pdue = arith.cmpi sle, %pu, %now : i64
      %fresh = arith.cmpi eq, %dep, %c0 : i64
      %nea = arith.xori %e_addr, %true : i1
      %d0 = arith.andi %assigned, %nea : i1
      %d1 = arith.andi %d0, %pdue : i1
      %e_dep = arith.andi %d1, %fresh : i1
      scf.if %e_on {
        layout.store %c0, %p, @ip6_prefix::@onlink_until : i64, !llvm.ptr
      }
      scf.if %e_addr {
        layout.store %c0, %p, @ip6_prefix::@has_addr : i64, !llvm.ptr
      }
      scf.if %e_dep {
        layout.store %c1, %p, @ip6_prefix::@deprecated : i64, !llvm.ptr
      }
      %any = arith.ori %e_on, %e_addr : i1
      %any2 = arith.ori %any, %e_dep : i1
      scf.if %any2 {
        llvm.call @ipa_copy(%tp, %p) : (!llvm.ptr, !llvm.ptr) -> ()
        %pa = layout.addr %p, @ip6_prefix::@addr : !llvm.ptr
        llvm.call @ipa_copy(%ta, %pa) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      // An entry with neither a route nor an address (nor one under DAD)
      // is dropped.
      %on2 = layout.load %p, @ip6_prefix::@onlink_until : !llvm.ptr -> i64
      %ha2 = layout.load %p, @ip6_prefix::@has_addr : !llvm.ptr -> i64
      %noon = arith.cmpi eq, %on2, %c0 : i64
      %noad = arith.cmpi eq, %ha2, %c0 : i64
      %empty0 = arith.andi %noon, %noad : i1
      %empty = arith.andi %empty0, %used : i1
      scf.if %empty {
        layout.store %c0, %p, @ip6_prefix::@used : i64, !llvm.ptr
      }
      llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
      scf.if %e_on {
        %x = llvm.call @route_del(%tp, %pl) : (!llvm.ptr, i64) -> i64
        func.call @cnt(%c26) : (i64) -> ()
      }
      scf.if %e_addr {
        %x = llvm.call @net_addr_del(%ta) : (!llvm.ptr) -> i64
        func.call @ip6_snm(%ta, %snm) : (!llvm.ptr, !llvm.ptr) -> ()
        %lv = llvm.call @mc_leave(%snm, %null) : (!llvm.ptr, !llvm.ptr) -> i64
        func.call @cnt(%c26) : (i64) -> ()
      }
      scf.if %e_dep {
        %x = llvm.call @net_addr_set_deprecated(%ta, %true) : (!llvm.ptr, i1) -> i64
      }
      // Next deadlines of what remains.
      %non = arith.xori %e_on, %true : i1
      %k1 = arith.andi %on1, %non : i1
      %t1 = arith.select %k1, %on, %inf : i64
      %t2 = arith.select %d0, %vu, %inf : i64
      %ndep = arith.xori %e_dep, %true : i1
      %k3a = arith.andi %d0, %fresh : i1
      %k3 = arith.andi %k3a, %ndep : i1
      %t3 = arith.select %k3, %pu, %inf : i64
      %m12 = arith.minsi %t1, %t2 : i64
      %m = arith.minsi %m12, %t3 : i64
      %b2 = arith.minsi %b, %m : i64
      scf.yield %b2 : i64
    }
    // The default router's lifetime.
    %g = llvm.mlir.addressof @router : !llvm.ptr
    %fl3 = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %v = layout.load %g, @ip6_router::@valid : !llvm.ptr -> i64
    %ex = layout.load %g, @ip6_router::@expire : !llvm.ptr -> i64
    %valid = arith.cmpi ne, %v, %c0 : i64
    %rdue0 = arith.cmpi sle, %ex, %now : i64
    %rdue = arith.andi %valid, %rdue0 : i1
    scf.if %rdue {
      layout.store %c0, %g, @ip6_router::@valid : i64, !llvm.ptr
      layout.store %c0, %g, @ip6_router::@has_gaddr : i64, !llvm.ptr
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl3) : (!llvm.ptr, i64) -> ()
    scf.if %rdue {
      %zero = llvm.mlir.addressof @a_unspec : !llvm.ptr
      %x = llvm.call @route_del(%zero, %c0) : (!llvm.ptr, i64) -> i64
      func.call @cnt(%c27) : (i64) -> ()
    }
    %nrd = arith.xori %rdue, %true : i1
    %rk = arith.andi %valid, %nrd : i1
    %rt = arith.select %rk, %ex, %inf : i64
    %all = arith.minsi %best, %rt : i64
    return %all : i64
  }

  // The default router's global address (from a PIO with R): 0, or
  // -ENOENT while none is known.
  func.func @ip6_router_global(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enoent = arith.constant -2 : i64
    %g = llvm.mlir.addressof @router : !llvm.ptr
    %lk = llvm.mlir.addressof @nd_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %v = layout.load %g, @ip6_router::@valid : !llvm.ptr -> i64
    %h = layout.load %g, @ip6_router::@has_gaddr : !llvm.ptr -> i64
    %v1 = arith.cmpi ne, %v, %c0 : i64
    %h1 = arith.cmpi ne, %h, %c0 : i64
    %ok = arith.andi %v1, %h1 : i1
    scf.if %ok {
      %ga = layout.addr %g, @ip6_router::@gaddr : !llvm.ptr
      llvm.call @ipa_copy(%out, %ga) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    %r = arith.select %ok, %c0, %enoent : i64
    return %r : i64
  }

  //===-- output --------------------------------------------------------===//

  func.func @ip6_output(%pkt: !llvm.ptr, %src: !llvm.ptr, %dst: !llvm.ptr, %proto: i64, %coff: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %max = arith.constant 65535 : i64
    %enodev = arith.constant -19 : i64
    %emsgsize = arith.constant -90 : i64
    %eaddr = arith.constant -99 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %nh = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %sel = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %un = llvm.mlir.addressof @a_unspec : !llvm.ptr
    llvm.call @ipa_copy(%sel, %un) : (!llvm.ptr, !llvm.ptr) -> ()
    %rg = llvm.mlir.addressof @ready : !llvm.ptr
    %rdy = func.call @gload(%rg) : (!llvm.ptr) -> i64
    %up = arith.cmpi ne, %rdy, %c0 : i64
    %len = llvm.call @pkt_len(%pkt) : (!llvm.ptr) -> i64
    %fits = arith.cmpi ule, %len, %max : i64
    %ok0 = arith.andi %up, %fits : i1
    %r = scf.if %ok0 -> (i64) {
      %mc = func.call @is_mc(%dst) : (!llvm.ptr) -> i1
      %ll = func.call @is_ll(%dst) : (!llvm.ptr) -> i1
      %onlink = arith.ori %mc, %ll : i1
      %rr = scf.if %onlink -> (i64) {
        llvm.call @ipa_copy(%nh, %dst) : (!llvm.ptr, !llvm.ptr) -> ()
        %x = llvm.call @net_src_for(%dst, %sel) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %c0 : i64
      } else {
        %x2 = llvm.call @route_lookup(%dst, %nh, %sel) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %x2 : i64
      }
      %routed = arith.cmpi eq, %rr, %c0 : i64
      // An explicit source wins unless it is unspecified (a socket bound
      // to ::), which selects one; only ND and MLD messages keep an
      // explicit :: or may go without a selected source (RFC 4861 §7.2.2
      // DAD, §6.3.7 RS; RFC 3810 §5.2.13).
      %f0 = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
      %t0 = func.call @b8(%f0, %c0) : (!llvm.ptr, i64) -> i64
      %c58o = arith.constant 58 : i64
      %c133o = arith.constant 133 : i64
      %c137o = arith.constant 137 : i64
      %icmp = arith.cmpi eq, %proto, %c58o : i64
      %tge = arith.cmpi uge, %t0, %c133o : i64
      %tle = arith.cmpi ule, %t0, %c137o : i64
      %tnd = arith.andi %tge, %tle : i1
      %ndm = arith.andi %icmp, %tnd : i1
      %mld = arith.cmpi eq, %proto, %c0 : i64
      %anyok = arith.ori %ndm, %mld : i1
      %hassrc = llvm.icmp "ne" %src, %null : !llvm.ptr
      %given = scf.if %hassrc -> (i1) {
        %u0 = llvm.call @ipa_is_unspec(%src) : (!llvm.ptr) -> i1
        %g0 = arith.xori %u0, %true : i1
        %g = arith.ori %g0, %anyok : i1
        scf.yield %g : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.if %given {
        llvm.call @ipa_copy(%sel, %src) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %unspec = llvm.call @ipa_is_unspec(%sel) : (!llvm.ptr) -> i1
      %spec = arith.xori %unspec, %true : i1
      %srcok = arith.ori %spec, %anyok : i1
      %e0 = arith.select %srcok, %c0, %eaddr : i64
      %e1 = arith.select %routed, %e0, %rr : i64
      %go = arith.cmpi eq, %e1, %c0 : i64
      %res = scf.if %go -> (i64) {
        %x3 = func.call @ip6_send(%pkt, %sel, %dst, %nh, %proto, %coff, %len, %mc) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i1) -> i64
        scf.yield %x3 : i64
      } else {
        llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
        func.call @cnt(%c9) : (i64) -> ()
        scf.yield %e1 : i64
      }
      scf.yield %res : i64
    } else {
      llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
      func.call @cnt(%c9) : (i64) -> ()
      %e = arith.select %up, %emsgsize, %enodev : i64
      scf.yield %e : i64
    }
    return %r : i64
  }

  func.func private @ip6_send(%pkt: !llvm.ptr, %s: !llvm.ptr, %dst: !llvm.ptr, %nh: !llvm.ptr, %proto: i64, %coff: i64, %len: i64, %mc: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c40 = arith.constant 40 : i64
    %c58 = arith.constant 58 : i64
    %c133 = arith.constant 133 : i64
    %c137 = arith.constant 137 : i64
    %c255 = arith.constant 255 : i64
    %true = arith.constant true
    %gso = layout.load %pkt, @pkt::@gso : !llvm.ptr -> i64
    %mtu = llvm.call @pmtu_get(%dst) : (!llvm.ptr) -> i64
    %tot = arith.addi %len, %c40 : i64
    %big = arith.cmpi ugt, %tot, %mtu : i64
    %nogso = arith.cmpi eq, %gso, %c0 : i64
    %frag = arith.andi %big, %nogso : i1
    // pkt flags bits 8-9: ECN codepoint, bit 10: don't fragment.
    %pfl = layout.load %pkt, @pkt::@flags : !llvm.ptr -> i64
    %c8s = arith.constant 8 : i64
    %c3e = arith.constant 3 : i64
    %ecn0 = arith.shrui %pfl, %c8s : i64
    %ecn = arith.andi %ecn0, %c3e : i64
    %c10s = arith.constant 10 : i64
    %c1d = arith.constant 1 : i64
    %df0 = arith.shrui %pfl, %c10s : i64
    %df1 = arith.andi %df0, %c1d : i64
    %df = arith.cmpi ne, %df1, %c0 : i64
    %toobig = arith.andi %frag, %df : i1
    cf.cond_br %toobig, ^toobig, ^send
  ^toobig:
    %emsgsize = arith.constant -90 : i64
    // TCP learns a lowered path MTU through a local Packet Too Big (its
    // segments are queued, nobody sees this return value).
    %c6t = arith.constant 6 : i64
    %istcp = arith.cmpi eq, %proto, %c6t : i64
    scf.if %istcp {
      %th = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
      %c2k = arith.constant 2 : i64
      %x = llvm.call @icmp_err_deliver(%proto, %s, %dst, %th, %len, %emsgsize, %c2k, %mtu) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    }
    llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
    return %emsgsize : i64
  ^send:
    %wantcs = arith.cmpi sge, %coff, %c0 : i64
    scf.if %wantcs {
      %offload = arith.xori %frag, %true : i1
      llvm.call @l4_csum_fill(%pkt, %s, %dst, %proto, %coff, %offload) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i1) -> ()
    }
    %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
    %t = func.call @b8(%f, %c0) : (!llvm.ptr, i64) -> i64
    %icmp = arith.cmpi eq, %proto, %c58 : i64
    %ge = arith.cmpi uge, %t, %c133 : i64
    %le = arith.cmpi ule, %t, %c137 : i64
    %ndr = arith.andi %ge, %le : i1
    %nd = arith.andi %icmp, %ndr : i1
    %hg = llvm.mlir.addressof @cur_hlim : !llvm.ptr
    %ch = func.call @gload(%hg) : (!llvm.ptr) -> i64
    %hl0 = arith.select %nd, %c255, %ch : i64
    // Packets we send with a Hop-by-Hop header are MLD reports: hop
    // limit 1 (RFC 3810 §5.2.13).
    %hbh = arith.cmpi eq, %proto, %c0 : i64
    %c1h = arith.constant 1 : i64
    %hl = arith.select %hbh, %c1h, %hl0 : i64
    %r = scf.if %frag -> (i64) {
      %x = func.call @ip6_fragment(%pkt, %s, %dst, %nh, %proto, %hl, %mtu, %len, %mc, %ecn) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i1, i64) -> i64
      scf.yield %x : i64
    } else {
      %x2 = func.call @ip6_single(%pkt, %s, %dst, %nh, %proto, %hl, %len, %mc, %ecn) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i1, i64) -> i64
      scf.yield %x2 : i64
    }
    return %r : i64
  }

  // Parsed view of an outgoing packet whose frame starts at its header.
  func.func private @tx_view(%pkt: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c40 = arith.constant 40 : i64
    %et = arith.constant 34525 : i64
    layout.store %c0, %pkt, @pkt::@l3_off : i64, !llvm.ptr
    layout.store %c40, %pkt, @pkt::@l4_off : i64, !llvm.ptr
    layout.store %et, %pkt, @pkt::@ethertype : i64, !llvm.ptr
    %fl = layout.load %pkt, @pkt::@flags : !llvm.ptr -> i64
    %fl1 = arith.ori %fl, %c8 : i64
    layout.store %fl1, %pkt, @pkt::@flags : i64, !llvm.ptr
    return
  }

  func.func private @ip6_single(%pkt: !llvm.ptr, %s: !llvm.ptr, %dst: !llvm.ptr, %nh: !llvm.ptr, %proto: i64, %hl: i64, %len: i64, %mc: i1, %tc: i64) -> i64 {
    %c9 = arith.constant 9 : i64
    %c40 = arith.constant 40 : i64
    %enobufs = arith.constant -105 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %h = llvm.call @pkt_push(%pkt, %c40) : (!llvm.ptr, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %h, %null : !llvm.ptr
    %r = scf.if %ok -> (i64) {
      func.call @ip6_hdr_build(%h, %s, %dst, %proto, %len, %hl, %tc) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
      func.call @tx_view(%pkt) : (!llvm.ptr) -> ()
      %x = func.call @ip6_xmit(%pkt, %nh, %mc) : (!llvm.ptr, !llvm.ptr, i1) -> i64
      scf.yield %x : i64
    } else {
      llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
      func.call @cnt(%c9) : (i64) -> ()
      scf.yield %enobufs : i64
    }
    return %r : i64
  }

  // RFC 8200 §4.5: the unfragmentable part is the 40-byte header; each
  // fragment carries floor((mtu - 48) / 8) * 8 payload bytes (the last one
  // the rest).  Consumes pkt; the first error stops the datagram.
  func.func private @ip6_fragment(%pkt: !llvm.ptr, %s: !llvm.ptr, %dst: !llvm.ptr, %nh: !llvm.ptr, %proto: i64, %hl: i64, %mtu: i64, %len: i64, %mc: i1, %tc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c40 = arith.constant 40 : i64
    %c41 = arith.constant 41 : i64
    %c42 = arith.constant 42 : i64
    %c44 = arith.constant 44 : i64
    %c48 = arith.constant 48 : i64
    %m32 = arith.constant 4294967295 : i64
    %enobufs = arith.constant -105 : i64
    %emsgsize = arith.constant -90 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %room = arith.subi %mtu, %c48 : i64
    %fl0 = arith.divsi %room, %c8 : i64
    %fl = arith.muli %fl0, %c8 : i64
    %usable0 = arith.cmpi sge, %fl, %c8 : i64
    // Fragments copy from one linear frame (net/pktring.mlir).
    %lz = llvm.call @pkt_linearize(%pkt) : (!llvm.ptr) -> i64
    %lin = arith.cmpi eq, %lz, %c0 : i64
    %usable = arith.andi %usable0, %lin : i1
    %r = scf.if %usable -> (i64) {
      %fp44 = arith.constant 44 : i64
      %id0 = llvm.call @ip_ident(%dst, %fp44, %c1) : (!llvm.ptr, i64, i64) -> i64
      %id = arith.andi %id0, %m32 : i64
      %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
      %fin:2 = scf.while (%off = %c0, %err = %c0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi ult, %off, %len : i64
        %ok = arith.cmpi eq, %err, %c0 : i64
        %go = arith.andi %more, %ok : i1
        scf.condition(%go) %off, %err : i64, i64
      } do {
      ^bb0(%o: i64, %e: i64):
        %left = arith.subi %len, %o : i64
        %n = arith.minui %fl, %left : i64
        %next = arith.addi %o, %n : i64
        %mf = arith.cmpi ult, %next, %len : i64
        %mbit = arith.select %mf, %c1, %c0 : i64
        %qlen = arith.addi %n, %c48 : i64
        %q = llvm.call @pkt_alloc_cap(%qlen) : (i64) -> !llvm.ptr
        %has = llvm.icmp "ne" %q, %null : !llvm.ptr
        %e2 = scf.if %has -> (i64) {
          %d = llvm.call @pkt_frame(%q) : (!llvm.ptr) -> !llvm.ptr
          %pl = arith.addi %n, %c8 : i64
          func.call @ip6_hdr_build(%d, %s, %dst, %c44, %pl, %hl, %tc) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
          func.call @sb(%d, %c40, %proto) : (!llvm.ptr, i64, i64) -> ()
          func.call @sb(%d, %c41, %c0) : (!llvm.ptr, i64, i64) -> ()
          %ow = arith.ori %o, %mbit : i64
          %p42 = llvm.getelementptr %d[%c42] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.call @be16_st(%p42, %ow) : (!llvm.ptr, i64) -> ()
          %p44 = llvm.getelementptr %d[%c44] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.call @be32_st(%p44, %id) : (!llvm.ptr, i64) -> ()
          %p48 = llvm.getelementptr %d[%c48] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %src = llvm.getelementptr %f[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %u = llvm.call @memcpy(%p48, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %u2 = llvm.call @pkt_put(%q, %qlen) : (!llvm.ptr, i64) -> !llvm.ptr
          func.call @tx_view(%q) : (!llvm.ptr) -> ()
          %c8k = arith.constant 8 : i64
          func.call @cnt(%c8k) : (i64) -> ()
          %x = func.call @ip6_xmit(%q, %nh, %mc) : (!llvm.ptr, !llvm.ptr, i1) -> i64
          %bad = arith.cmpi slt, %x, %c0 : i64
          %ex = arith.select %bad, %x, %c0 : i64
          scf.yield %ex : i64
        } else {
          func.call @cnt(%c9) : (i64) -> ()
          scf.yield %enobufs : i64
        }
        scf.yield %next, %e2 : i64, i64
      }
      scf.yield %fin#1 : i64
    } else {
      func.call @cnt(%c9) : (i64) -> ()
      scf.yield %emsgsize : i64
    }
    llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Our own address: back through net_input with our MAC as destination.
  func.func private @loopback(%pkt: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %c32 = arith.constant 32 : i64
    %et = arith.constant 34525 : i64
    %enobufs = arith.constant -105 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %h = llvm.call @pkt_push(%pkt, %c14) : (!llvm.ptr, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %h, %null : !llvm.ptr
    %r = scf.if %ok -> (i64) {
      llvm.call @net_mac(%h) : (!llvm.ptr) -> ()
      %h6 = llvm.getelementptr %h[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @net_mac(%h6) : (!llvm.ptr) -> ()
      %h12 = llvm.getelementptr %h[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @be16_st(%h12, %et) : (!llvm.ptr, i64) -> ()
      // An offloaded checksum was never computed: mark it valid.
      %fl = layout.load %pkt, @pkt::@flags : !llvm.ptr -> i64
      %ob = arith.andi %fl, %c32 : i64
      %off = arith.cmpi ne, %ob, %c0 : i64
      %nfl = arith.select %off, %c1, %c0 : i64
      layout.store %nfl, %pkt, @pkt::@flags : i64, !llvm.ptr
      func.call @cnt(%c7) : (i64) -> ()
      llvm.call @net_input(%pkt) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
      func.call @cnt(%c9) : (i64) -> ()
      scf.yield %enobufs : i64
    }
    return %r : i64
  }

  // Frame at the IPv6 header, next hop nh.
  func.func private @ip6_xmit(%pkt: !llvm.ptr, %nh: !llvm.ptr, %mc: i1) -> i64 {
    %c1 = arith.constant 1 : i64
    %mac = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r = scf.if %mc -> (i64) {
      func.call @ip6_mcast_mac(%nh, %mac) : (!llvm.ptr, !llvm.ptr) -> ()
      %x = func.call @eth6(%pkt, %mac) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      %local = llvm.call @net_addr_is_local(%nh) : (!llvm.ptr) -> i1
      %r2 = scf.if %local -> (i64) {
        %x2 = func.call @loopback(%pkt) : (!llvm.ptr) -> i64
        scf.yield %x2 : i64
      } else {
        %x3 = func.call @nd_queue(%pkt, %nh) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %x3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  //===-- Neighbor Discovery messages -----------------------------------===//

  // NS for target to its solicited-node group from src (with SLLA when
  // with_mac; DAD probes come from :: without it).
  func.func private @nd_send_ns(%target: !llvm.ptr, %src: !llvm.ptr, %with_mac: i1) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c58 = arith.constant 58 : i64
    %enobufs = arith.constant -105 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %mac = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %snm = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %q = llvm.call @pkt_alloc() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %q, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
      llvm.call @net_mac(%mac) : (!llvm.ptr) -> ()
      %m = arith.select %with_mac, %mac, %null : !llvm.ptr
      %d = llvm.call @pkt_frame(%q) : (!llvm.ptr) -> !llvm.ptr
      %n = func.call @nd_build_ns(%d, %target, %m) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %u = llvm.call @pkt_put(%q, %n) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @ip6_snm(%target, %snm) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @cnt(%c10) : (i64) -> ()
      %x = func.call @ip6_output(%q, %src, %snm, %c58, %c2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      func.call @cnt(%c9) : (i64) -> ()
      scf.yield %enobufs : i64
    }
    return %r : i64
  }

  // Unicast NUD probe to target (RFC 4861 §7.3.3) with SLLA, from the
  // source address route selection picks.
  func.func private @nd_send_ns_to(%target: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c58 = arith.constant 58 : i64
    %enobufs = arith.constant -105 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %mac = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %q = llvm.call @pkt_alloc() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %q, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
      llvm.call @net_mac(%mac) : (!llvm.ptr) -> ()
      %d = llvm.call @pkt_frame(%q) : (!llvm.ptr) -> !llvm.ptr
      %n = func.call @nd_build_ns(%d, %target, %mac) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %u = llvm.call @pkt_put(%q, %n) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @cnt(%c10) : (i64) -> ()
      %x = func.call @ip6_output(%q, %null, %target, %c58, %c2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      func.call @cnt(%c9) : (i64) -> ()
      scf.yield %enobufs : i64
    }
    return %r : i64
  }

  // NA for our address target to dst (RFC 4861 §7.2.4), always with TLLA.
  func.func private @nd_send_na(%target: !llvm.ptr, %dst: !llvm.ptr, %flags: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c9 = arith.constant 9 : i64
    %c58 = arith.constant 58 : i64
    %enobufs = arith.constant -105 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %mac = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %q = llvm.call @pkt_alloc() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %q, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
      llvm.call @net_mac(%mac) : (!llvm.ptr) -> ()
      %d = llvm.call @pkt_frame(%q) : (!llvm.ptr) -> !llvm.ptr
      %n = func.call @nd_build_na(%d, %target, %flags, %mac) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %u = llvm.call @pkt_put(%q, %n) : (!llvm.ptr, i64) -> !llvm.ptr
      %x = func.call @ip6_output(%q, %target, %dst, %c58, %c2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      func.call @cnt(%c9) : (i64) -> ()
      scf.yield %enobufs : i64
    }
    return %r : i64
  }

  // RS to all-routers (RFC 4861 §6.3.7): from the link-local address with
  // SLLA, or from :: without it while none is assigned.
  func.func private @nd_send_rs() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c9 = arith.constant 9 : i64
    %c58 = arith.constant 58 : i64
    %enobufs = arith.constant -105 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %mac = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %s = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %ar = llvm.mlir.addressof @a_allrouters : !llvm.ptr
    %q = llvm.call @pkt_alloc() : () -> !llvm.ptr
    %has = llvm.icmp "ne" %q, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
      %sr = llvm.call @net_src_for(%ar, %s) : (!llvm.ptr, !llvm.ptr) -> i64
      %found = arith.cmpi eq, %sr, %c0 : i64
      %un = llvm.call @ipa_is_unspec(%s) : (!llvm.ptr) -> i1
      %spec = arith.xori %un, %true : i1
      %use = arith.andi %found, %spec : i1
      llvm.call @net_mac(%mac) : (!llvm.ptr) -> ()
      %m = arith.select %use, %mac, %null : !llvm.ptr
      %d = llvm.call @pkt_frame(%q) : (!llvm.ptr) -> !llvm.ptr
      %n = func.call @nd_build_rs(%d, %m) : (!llvm.ptr, !llvm.ptr) -> i64
      %u = llvm.call @pkt_put(%q, %n) : (!llvm.ptr, i64) -> !llvm.ptr
      %ug = llvm.mlir.addressof @a_unspec : !llvm.ptr
      %sp = arith.select %use, %s, %ug : !llvm.ptr
      %x = func.call @ip6_output(%q, %sp, %ar, %c58, %c2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      func.call @cnt(%c9) : (i64) -> ()
      scf.yield %enobufs : i64
    }
    return %r : i64
  }

  //===-- ND task -------------------------------------------------------===//

  // DAD probes and completions due at now; returns the next deadline.
  func.func private @dad_step(%now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c20 = arith.constant 20 : i64
    %inf = arith.constant 9223372036854775807 : i64
    %true = arith.constant true
    %false = arith.constant false
    %ta = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %lk = llvm.mlir.addressof @nd_lock : !llvm.ptr
    %un = llvm.mlir.addressof @a_unspec : !llvm.ptr
    %rg = llvm.mlir.addressof @retrans_ns : !llvm.ptr
    %rsg = llvm.mlir.addressof @rs_next : !llvm.ptr
    %best = scf.for %i = %c0 to %c4 step %c1 iter_args(%b = %inf) -> (i64) : i64 {
      %rt = func.call @gload(%rg) : (!llvm.ptr) -> i64
      %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %p = func.call @tent(%i) : (i64) -> !llvm.ptr
      %stt = layout.load %p, @ip6_tent::@state : !llvm.ptr -> i64
      %dl = layout.load %p, @ip6_tent::@deadline : !llvm.ptr -> i64
      %pl = layout.load %p, @ip6_tent::@plen : !llvm.ptr -> i64
      %tpx = layout.load %p, @ip6_tent::@prefix : !llvm.ptr -> i64
      %is1 = arith.cmpi eq, %stt, %c1 : i64
      %is2 = arith.cmpi eq, %stt, %c2 : i64
      %live = arith.ori %is1, %is2 : i1
      %due = arith.cmpi sle, %dl, %now : i64
      %s1 = arith.andi %is1, %due : i1
      %s2 = arith.andi %is2, %due : i1
      %act = arith.ori %s1, %s2 : i1
      %pd = arith.addi %now, %rt : i64
      scf.if %s1 {
        layout.store %c2, %p, @ip6_tent::@state : i64, !llvm.ptr
        layout.store %pd, %p, @ip6_tent::@deadline : i64, !llvm.ptr
      }
      scf.if %act {
        llvm.call @ipa_copy(%ta, %p) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      scf.if %s2 {
        layout.store %c0, %p, @ip6_tent::@state : i64, !llvm.ptr
      }
      llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
      %ns2 = arith.xori %s2, %true : i1
      %stays = arith.andi %live, %ns2 : i1
      %nd0 = arith.select %stays, %dl, %inf : i64
      %nd = arith.select %s1, %pd, %nd0 : i64
      scf.if %s1 {
        %x = func.call @nd_send_ns(%ta, %un, %false) : (!llvm.ptr, !llvm.ptr, i1) -> i64
      }
      scf.if %s2 {
        %x2 = llvm.call @net_addr_add(%ta, %pl) : (!llvm.ptr, i64) -> i64
        func.call @cnt_err(%c20, %x2) : (i64, i64) -> ()
        // An autoconfigured address is assigned (unless its prefix
        // entry has moved on meanwhile).
        %slaac = arith.cmpi sge, %tpx, %c0 : i64
        scf.if %slaac {
          %fl2 = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
          %e = func.call @pfx(%tpx) : (i64) -> !llvm.ptr
          %ea = layout.addr %e, @ip6_prefix::@addr : !llvm.ptr
          %same = llvm.call @ipa_eq(%ea, %ta) : (!llvm.ptr, !llvm.ptr) -> i1
          %ha = layout.load %e, @ip6_prefix::@has_addr : !llvm.ptr -> i64
          %tent1 = arith.cmpi eq, %ha, %c1 : i64
          %mine = arith.andi %same, %tent1 : i1
          scf.if %mine {
            layout.store %c2, %e, @ip6_prefix::@has_addr : i64, !llvm.ptr
          }
          llvm.call @spin_unlock_irqrestore(%lk, %fl2) : (!llvm.ptr, i64) -> ()
        }
        // The link-local address autoconfiguration assigned (link_reset
        // removes it).
        %ownll = arith.cmpi slt, %tpx, %c0 : i64
        scf.if %ownll {
          %fl3 = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
          %gla = llvm.mlir.addressof @ll_addr : !llvm.ptr
          llvm.call @ipa_copy(%gla, %ta) : (!llvm.ptr, !llvm.ptr) -> ()
          %gls = llvm.mlir.addressof @ll_set : !llvm.ptr
          llvm.store %c1, %gls : i64, !llvm.ptr
          llvm.call @spin_unlock_irqrestore(%lk, %fl3) : (!llvm.ptr, i64) -> ()
        }
        // Waiters (ip6_wait_ll) and other subscribers learn of it.
        %llp = func.call @is_ll(%ta) : (!llvm.ptr) -> i1
        %added = arith.cmpi eq, %x2, %c0 : i64
        scf.if %added {
          %kind = layout.constant @EV_IP6_ADDR
          %lla = arith.extui %llp : i1 to i64
          %nul = llvm.mlir.zero : !llvm.ptr
          %ev = llvm.call @evbus_post(%kind, %lla, %pl, %nul, %c0) : (i64, i64, i64, !llvm.ptr, i64) -> i64
        }
        // Router discovery starts once the link-local address is assigned.
        %ll = func.call @is_ll(%ta) : (!llvm.ptr) -> i1
        %rsn = func.call @gload(%rsg) : (!llvm.ptr) -> i64
        %notyet = arith.cmpi eq, %rsn, %c0 : i64
        %start = arith.andi %ll, %notyet : i1
        scf.if %start {
          func.call @gstore(%rsg, %now) : (!llvm.ptr, i64) -> ()
        }
      }
      %b2 = arith.minsi %b, %nd : i64
      scf.yield %b2 : i64
    }
    return %best : i64
  }

  // NS retransmissions and resolution failures due at now (RFC 4861
  // §7.2.2: MAX_MULTICAST_SOLICIT 3, RetransTimer apart).
  func.func private @ns_step(%now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %inf = arith.constant 9223372036854775807 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %ta = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %ts = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %lk = llvm.mlir.addressof @nd_lock : !llvm.ptr
    %rg = llvm.mlir.addressof @retrans_ns : !llvm.ptr
    %best = scf.for %i = %c0 to %c16 step %c1 iter_args(%b = %inf) -> (i64) : i64 {
      %rt = func.call @gload(%rg) : (!llvm.ptr) -> i64
      %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %p = func.call @pend(%i) : (i64) -> !llvm.ptr
      %u = layout.load %p, @ip6_pend::@used : !llvm.ptr -> i64
      %used = arith.cmpi ne, %u, %c0 : i64
      %nx = layout.load %p, @ip6_pend::@next_tx : !llvm.ptr -> i64
      %tries = layout.load %p, @ip6_pend::@tries : !llvm.ptr -> i64
      %due0 = arith.cmpi sle, %nx, %now : i64
      %due = arith.andi %used, %due0 : i1
      %retry = arith.cmpi ult, %tries, %c3 : i64
      %s1 = arith.andi %due, %retry : i1
      %nretry = arith.xori %retry, %true : i1
      %s2 = arith.andi %due, %nretry : i1
      %pd = arith.addi %now, %rt : i64
      scf.if %s1 {
        %t1 = arith.addi %tries, %c1 : i64
        layout.store %t1, %p, @ip6_pend::@tries : i64, !llvm.ptr
        layout.store %pd, %p, @ip6_pend::@next_tx : i64, !llvm.ptr
        llvm.call @ipa_copy(%ta, %p) : (!llvm.ptr, !llvm.ptr) -> ()
        %p16 = layout.addr %p, @ip6_pend::@source : !llvm.ptr
        llvm.call @ipa_copy(%ts, %p16) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %q:4 = scf.if %s2 -> (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) {
        %n = layout.load %p, @ip6_pend::@queued : !llvm.ptr -> i64
        %q0 = layout.load %p, @ip6_pend::@queue[%c0] : !llvm.ptr -> !llvm.ptr
        %q1 = layout.load %p, @ip6_pend::@queue[%c1] : !llvm.ptr -> !llvm.ptr
        %q2 = layout.load %p, @ip6_pend::@queue[%c2] : !llvm.ptr -> !llvm.ptr
        layout.store %c0, %p, @ip6_pend::@used : i64, !llvm.ptr
        layout.store %c0, %p, @ip6_pend::@queued : i64, !llvm.ptr
        scf.yield %n, %q0, %q1, %q2 : i64, !llvm.ptr, !llvm.ptr, !llvm.ptr
      } else {
        scf.yield %c0, %null, %null, %null : i64, !llvm.ptr, !llvm.ptr, !llvm.ptr
      }
      llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
      %ns2 = arith.xori %s2, %true : i1
      %stays = arith.andi %used, %ns2 : i1
      %nd0 = arith.select %stays, %nx, %inf : i64
      %nd = arith.select %s1, %pd, %nd0 : i64
      scf.if %s1 {
        %x = func.call @nd_send_ns(%ta, %ts, %true) : (!llvm.ptr, !llvm.ptr, i1) -> i64
      }
      %f0 = arith.cmpi ugt, %q#0, %c0 : i64
      scf.if %f0 {
        llvm.call @pkt_free(%q#1) : (!llvm.ptr) -> ()
      }
      %f1 = arith.cmpi ugt, %q#0, %c1 : i64
      scf.if %f1 {
        llvm.call @pkt_free(%q#2) : (!llvm.ptr) -> ()
      }
      %f2 = arith.cmpi ugt, %q#0, %c2 : i64
      scf.if %f2 {
        llvm.call @pkt_free(%q#3) : (!llvm.ptr) -> ()
      }
      func.call @cntn(%c11, %q#0) : (i64, i64) -> ()
      %b2 = arith.minsi %b, %nd : i64
      scf.yield %b2 : i64
    }
    return %best : i64
  }

  // Router Solicitations (RFC 4861 §6.3.7: MAX_RTR_SOLICITATIONS 3,
  // RTR_SOLICITATION_INTERVAL 4 s) until an RA arrives.
  func.func private @rs_step(%now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %ival = arith.constant 4000000000 : i64
    %inf = arith.constant 9223372036854775807 : i64
    %true = arith.constant true
    %sg = llvm.mlir.addressof @ra_seen : !llvm.ptr
    %ng = llvm.mlir.addressof @rs_next : !llvm.ptr
    %cg = llvm.mlir.addressof @rs_sent : !llvm.ptr
    %seen = func.call @gload(%sg) : (!llvm.ptr) -> i64
    %nx = func.call @gload(%ng) : (!llvm.ptr) -> i64
    %sent = func.call @gload(%cg) : (!llvm.ptr) -> i64
    %unseen = arith.cmpi eq, %seen, %c0 : i64
    %sched = arith.cmpi ne, %nx, %c0 : i64
    %left = arith.cmpi ult, %sent, %c3 : i64
    %a0 = arith.andi %unseen, %sched : i1
    %active = arith.andi %a0, %left : i1
    %due0 = arith.cmpi sle, %nx, %now : i64
    %due = arith.andi %active, %due0 : i1
    %later = arith.addi %now, %ival : i64
    scf.if %due {
      %x = func.call @nd_send_rs() : () -> i64
      %s1 = arith.addi %sent, %c1 : i64
      func.call @gstore(%cg, %s1) : (!llvm.ptr, i64) -> ()
      func.call @gstore(%ng, %later) : (!llvm.ptr, i64) -> ()
    }
    %one = arith.select %due, %c1, %c0 : i64
    %sent2 = arith.addi %sent, %one : i64
    %left2 = arith.cmpi ult, %sent2, %c3 : i64
    %more = arith.andi %active, %left2 : i1
    %nn = arith.select %due, %later, %nx : i64
    %r = arith.select %more, %nn, %inf : i64
    return %r : i64
  }

  // The ND task: every address it forms needs the RFC 7217 secret, which
  // it waits for first (ip6_secret_load, called once the store is mounted),
  // so IPv4, DHCP and the receive tasks are not held up by the store.
  func.func private @nd_task(%unused: !llvm.ptr) -> i64 {
    %swt = llvm.mlir.addressof @secret_wait : !llvm.ptr
    %swv = work.wait %swt
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %idle = arith.constant 60000000000 : i64
    %true = arith.constant true
    %w = llvm.mlir.addressof @nd_wait : !llvm.ptr
    %gl = llvm.mlir.addressof @link : !llvm.ptr
    %never = scf.while (%seen = %c0) : (i64) -> i64 {
      scf.condition(%true) %seen : i64
    } do {
    ^bb0(%seen: i64):
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      // A NIC attached or detached since the last round: the interface is
      // reset when a link was up or none is now (the first attach finds
      // nothing to reset), then starts with the link-local address when
      // up.
      %lk = llvm.load %gl atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
      %moved = arith.cmpi ne, %lk, %seen : i64
      scf.if %moved {
        %wasb = arith.andi %seen, %c1 : i64
        %upb = arith.andi %lk, %c1 : i64
        %was = arith.cmpi ne, %wasb, %c0 : i64
        %up = arith.cmpi ne, %upb, %c0 : i64
        %true2 = arith.constant true
        %down = arith.xori %up, %true2 : i1
        %reset = arith.ori %was, %down : i1
        scf.if %reset {
          func.call @link_reset() : () -> ()
        }
        scf.if %up {
          func.call @link_start() : () -> ()
        }
      }
      %now = llvm.call @monotonic_ns() : () -> i64
      %a = func.call @dad_step(%now) : (i64) -> i64
      %b = func.call @ns_step(%now) : (i64) -> i64
      %c = func.call @rs_step(%now) : (i64) -> i64
      %d = func.call @nud_step(%now) : (i64) -> i64
      %f = func.call @prefix_step(%now) : (i64) -> i64
      %cap = arith.addi %now, %idle : i64
      %m0 = arith.minsi %a, %b : i64
      %m1 = arith.minsi %m0, %c : i64
      %m2 = arith.minsi %m1, %d : i64
      %m4 = arith.minsi %m2, %f : i64
      %dl = arith.minsi %m4, %cap : i64
      %woke = llvm.call @net_timed_wait(%w, %dl) : (!llvm.ptr, i64) -> i1
      scf.yield %lk : i64
    }
    return %c0 : i64
  }

  //===-- link changes ----------------------------------------------------===//

  // Every piece of state learned on the link goes (ND task; see the
  // header); statically configured addresses and routes stay.
  func.func private @link_reset() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %z8 = arith.constant 0 : i8
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %kpx = layout.constant @IP6_PREFIXES
    %knd = layout.constant @IP6_NUDS
    %krd = layout.constant @IP6_REDIRS
    %lk = llvm.mlir.addressof @nd_lock : !llvm.ptr
    %dead = llvm.alloca %c16 x !llvm.array<3 x i64> : (i64) -> !llvm.ptr
    %tad = llvm.alloca %c4 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    // Per prefix entry: its SLAAC address, its prefix and length, and what
    // of them is installed (bit 0 address, bit 1 on-link route).
    %paddr = llvm.alloca %kpx x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %ppfx = llvm.alloca %kpx x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %pplen = llvm.alloca %kpx x i64 : (i64) -> !llvm.ptr
    %pkind = llvm.alloca %kpx x i64 : (i64) -> !llvm.ptr
    %rdst = llvm.alloca %krd x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %ll = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %a = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %snm = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    // Queued packets of pending resolutions, live tentative addresses,
    // the SLAAC addresses and on-link prefixes, the default router, the
    // redirects and the link-local address are taken out; then every
    // table is emptied.
    scf.for %i = %c0 to %c16 step %c1 : i64 {
      %p = func.call @pend(%i) : (i64) -> !llvm.ptr
      %u = layout.load %p, @ip6_pend::@used : !llvm.ptr -> i64
      %used = arith.cmpi ne, %u, %c0 : i64
      %n = layout.load %p, @ip6_pend::@queued : !llvm.ptr -> i64
      scf.for %k = %c0 to %c3 step %c1 : i64 {
        %q = layout.load %p, @ip6_pend::@queue[%k] : !llvm.ptr -> !llvm.ptr
        %held0 = arith.cmpi ult, %k, %n : i64
        %held = arith.andi %used, %held0 : i1
        %qv = llvm.select %held, %q, %null : i1, !llvm.ptr
        %slot = llvm.getelementptr %dead[%i, %k] : (!llvm.ptr, i64, i64) -> !llvm.ptr, !llvm.array<3 x i64>
        llvm.store %qv, %slot : !llvm.ptr, !llvm.ptr
      }
    }
    %live = scf.for %i = %c0 to %c4 step %c1 iter_args(%m = %c0) -> (i64) : i64 {
      %p = func.call @tent(%i) : (i64) -> !llvm.ptr
      %st = layout.load %p, @ip6_tent::@state : !llvm.ptr -> i64
      %on = arith.cmpi ne, %st, %c0 : i64
      %m1 = scf.if %on -> (i64) {
        %d = llvm.getelementptr %tad[%m] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<2 x i64>
        llvm.call @ipa_copy(%d, %p) : (!llvm.ptr, !llvm.ptr) -> ()
        %mm = arith.addi %m, %c1 : i64
        scf.yield %mm : i64
      } else {
        scf.yield %m : i64
      }
      scf.yield %m1 : i64
    }
    scf.for %i = %c0 to %kpx step %c1 : i64 {
      %e = func.call @pfx(%i) : (i64) -> !llvm.ptr
      %u = layout.load %e, @ip6_prefix::@used : !llvm.ptr -> i64
      %used = arith.cmpi ne, %u, %c0 : i64
      %ha = layout.load %e, @ip6_prefix::@has_addr : !llvm.ptr -> i64
      %on = layout.load %e, @ip6_prefix::@onlink_until : !llvm.ptr -> i64
      %pl = layout.load %e, @ip6_prefix::@plen : !llvm.ptr -> i64
      %assigned = arith.cmpi eq, %ha, %c2 : i64
      %onlink = arith.cmpi ne, %on, %c0 : i64
      %b0 = arith.andi %used, %assigned : i1
      %b1 = arith.andi %used, %onlink : i1
      %k0 = arith.extui %b0 : i1 to i64
      %k1 = arith.select %b1, %c2, %c0 : i64
      %kind = arith.ori %k0, %k1 : i64
      %kp = llvm.getelementptr %pkind[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %kind, %kp : i64, !llvm.ptr
      %lp = llvm.getelementptr %pplen[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %pl, %lp : i64, !llvm.ptr
      %ad = llvm.getelementptr %paddr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<2 x i64>
      %ea = layout.addr %e, @ip6_prefix::@addr : !llvm.ptr
      llvm.call @ipa_copy(%ad, %ea) : (!llvm.ptr, !llvm.ptr) -> ()
      %pd = llvm.getelementptr %ppfx[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<2 x i64>
      llvm.call @ipa_copy(%pd, %e) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    %gr = llvm.mlir.addressof @router : !llvm.ptr
    %rv = layout.load %gr, @ip6_router::@valid : !llvm.ptr -> i64
    %hadrtr = arith.cmpi ne, %rv, %c0 : i64
    %grn = llvm.mlir.addressof @redir_n : !llvm.ptr
    %rn0 = llvm.load %grn : !llvm.ptr -> i64
    %rn = arith.minui %rn0, %krd : i64
    %grd = llvm.mlir.addressof @redirs : !llvm.ptr
    %rbytes = arith.muli %rn, %c16 : i64
    %ur = llvm.call @memcpy(%rdst, %grd, %rbytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.store %c0, %grn : i64, !llvm.ptr
    %gls = llvm.mlir.addressof @ll_set : !llvm.ptr
    %lls = llvm.load %gls : !llvm.ptr -> i64
    %hadll = arith.cmpi ne, %lls, %c0 : i64
    %gla = llvm.mlir.addressof @ll_addr : !llvm.ptr
    llvm.call @ipa_copy(%ll, %gla) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.store %c0, %gls : i64, !llvm.ptr
    %gp = llvm.mlir.addressof @pends : !llvm.ptr
    %gt = llvm.mlir.addressof @tents : !llvm.ptr
    %gx = llvm.mlir.addressof @prefixes : !llvm.ptr
    %gn = llvm.mlir.addressof @nuds : !llvm.ptr
    %spd = layout.size @ip6_pend
    %std = layout.size @ip6_tent
    %nr = layout.size @ip6_router
    %spx = layout.size @ip6_prefix
    %snd = layout.size @ip6_nud
    %np = arith.muli %spd, %c16 : i64
    %nt = arith.muli %std, %c4 : i64
    %nx = arith.muli %spx, %kpx : i64
    %nn = arith.muli %snd, %knd : i64
    %u0 = llvm.call @memset(%gp, %z8, %np) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %u1 = llvm.call @memset(%gt, %z8, %nt) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %u2 = llvm.call @memset(%gr, %z8, %nr) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %u3 = llvm.call @memset(%gx, %z8, %nx) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %u4 = llvm.call @memset(%gn, %z8, %nn) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    // RA parameters and router discovery back to their initial values.
    %hl = arith.constant 64 : i64
    %reach = arith.constant 30000000000 : i64
    %retrans = arith.constant 1000000000 : i64
    %g1 = llvm.mlir.addressof @ll_dad : !llvm.ptr
    %g2 = llvm.mlir.addressof @rs_next : !llvm.ptr
    %g3 = llvm.mlir.addressof @rs_sent : !llvm.ptr
    %g4 = llvm.mlir.addressof @ra_seen : !llvm.ptr
    %g5 = llvm.mlir.addressof @cur_hlim : !llvm.ptr
    %g7 = llvm.mlir.addressof @retrans_ns : !llvm.ptr
    func.call @gstore(%g1, %c0) : (!llvm.ptr, i64) -> ()
    func.call @gstore(%g2, %c0) : (!llvm.ptr, i64) -> ()
    func.call @gstore(%g3, %c0) : (!llvm.ptr, i64) -> ()
    func.call @gstore(%g4, %c0) : (!llvm.ptr, i64) -> ()
    func.call @gstore(%g5, %hl) : (!llvm.ptr, i64) -> ()
    func.call @set_reach(%reach) : (i64) -> ()
    func.call @gstore(%g7, %retrans) : (!llvm.ptr, i64) -> ()
    scf.for %i = %c0 to %c16 step %c1 : i64 {
      scf.for %k = %c0 to %c3 step %c1 : i64 {
        %slot = llvm.getelementptr %dead[%i, %k] : (!llvm.ptr, i64, i64) -> !llvm.ptr, !llvm.array<3 x i64>
        %q = llvm.load %slot : !llvm.ptr -> !llvm.ptr
        %has = llvm.icmp "ne" %q, %null : !llvm.ptr
        scf.if %has {
          llvm.call @pkt_free(%q) : (!llvm.ptr) -> ()
        }
      }
    }
    scf.for %i = %c0 to %live step %c1 : i64 {
      %d = llvm.getelementptr %tad[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<2 x i64>
      func.call @ip6_snm(%d, %snm) : (!llvm.ptr, !llvm.ptr) -> ()
      %lv = llvm.call @mc_leave(%snm, %null) : (!llvm.ptr, !llvm.ptr) -> i64
    }
    // The addresses autoconfiguration assigned, with their groups.
    scf.if %hadll {
      func.call @drop_addr(%ll, %snm) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    scf.for %i = %c0 to %kpx step %c1 : i64 {
      %kp = llvm.getelementptr %pkind[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %kind = llvm.load %kp : !llvm.ptr -> i64
      %ab = arith.andi %kind, %c1 : i64
      %rb = arith.andi %kind, %c2 : i64
      %hasa = arith.cmpi ne, %ab, %c0 : i64
      %hasr = arith.cmpi ne, %rb, %c0 : i64
      scf.if %hasa {
        %ad = llvm.getelementptr %paddr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<2 x i64>
        func.call @drop_addr(%ad, %snm) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      scf.if %hasr {
        %pd = llvm.getelementptr %ppfx[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<2 x i64>
        %lp = llvm.getelementptr %pplen[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pl = llvm.load %lp : !llvm.ptr -> i64
        %x = llvm.call @route_del(%pd, %pl) : (!llvm.ptr, i64) -> i64
      }
    }
    // The routes RAs, redirects and link_start installed.
    scf.if %hadrtr {
      %zero = llvm.mlir.addressof @a_unspec : !llvm.ptr
      %x = llvm.call @route_del(%zero, %c0) : (!llvm.ptr, i64) -> i64
    }
    scf.for %i = %c0 to %rn step %c1 : i64 {
      %d = llvm.getelementptr %rdst[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<2 x i64>
      %x = llvm.call @route_del(%d, %c128) : (!llvm.ptr, i64) -> i64
    }
    %llp = llvm.mlir.addressof @a_llpfx : !llvm.ptr
    %xl = llvm.call @route_del(%llp, %c64) : (!llvm.ptr, i64) -> i64
    // A removed learned route may have covered a static address's prefix:
    // every remaining IPv6 address gets its on-link route back.
    %na = layout.constant @ROUTE_ADDRS
    scf.for %i = %c0 to %na step %c1 : i64 {
      %pl = llvm.call @net_addr_at(%i, %a) : (i64, !llvm.ptr) -> i64
      %have = arith.cmpi sge, %pl, %c0 : i64
      %v4 = llvm.call @ipa_is4(%a) : (!llvm.ptr) -> i1
      %v6 = arith.xori %v4, %true : i1
      %keep = arith.andi %have, %v6 : i1
      scf.if %keep {
        func.call @ip6_mask(%a, %pl) : (!llvm.ptr, i64) -> ()
        %x = llvm.call @route_add(%a, %pl, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      }
    }
    llvm.call @net_set_dns(%c2, %null, %c0) : (i64, !llvm.ptr, i64) -> ()
    llvm.call @net_set_dns(%c3, %null, %c0) : (i64, !llvm.ptr, i64) -> ()
    %ng = llvm.mlir.addressof @ncache : !llvm.ptr
    %nc = func.call @gload(%ng) : (!llvm.ptr) -> i64
    %ncp = llvm.inttoptr %nc : i64 to !llvm.ptr
    %hasnc = arith.cmpi ne, %nc, %c0 : i64
    scf.if %hasnc {
      llvm.call @seqtab_clear(%ncp) : (!llvm.ptr) -> ()
    }
    return
  }

  // Deletes address a and leaves its solicited-node group (snm scratch).
  func.func private @drop_addr(%a: !llvm.ptr, %snm: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %x = llvm.call @net_addr_del(%a) : (!llvm.ptr) -> i64
    func.call @ip6_snm(%a, %snm) : (!llvm.ptr, !llvm.ptr) -> ()
    %lv = llvm.call @mc_leave(%snm, %null) : (!llvm.ptr, !llvm.ptr) -> i64
    return
  }

  // A redirect installed the /128 route to dest: it is recorded (once) so
  // link_reset removes it; the oldest of IP6_REDIRS recorded redirects
  // gives its route up for a new one.
  func.func private @redir_note(%dest: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %false = arith.constant false
    %krd = layout.constant @IP6_REDIRS
    %old = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %lk = llvm.mlir.addressof @nd_lock : !llvm.ptr
    %grn = llvm.mlir.addressof @redir_n : !llvm.ptr
    %grd = llvm.mlir.addressof @redirs : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %n = llvm.load %grn : !llvm.ptr -> i64
    %held = arith.minui %n, %krd : i64
    %known = scf.for %i = %c0 to %held step %c1 iter_args(%f = %false) -> (i1) : i64 {
      %d = llvm.getelementptr %grd[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<2 x i64>
      %eq = llvm.call @ipa_eq(%d, %dest) : (!llvm.ptr, !llvm.ptr) -> i1
      %f1 = arith.ori %f, %eq : i1
      scf.yield %f1 : i1
    }
    %true = arith.constant true
    %fresh = arith.xori %known, %true : i1
    %full = arith.cmpi uge, %n, %krd : i64
    %evict = arith.andi %fresh, %full : i1
    scf.if %fresh {
      %k = arith.remui %n, %krd : i64
      %d = llvm.getelementptr %grd[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<2 x i64>
      scf.if %full {
        llvm.call @ipa_copy(%old, %d) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      llvm.call @ipa_copy(%d, %dest) : (!llvm.ptr, !llvm.ptr) -> ()
      %n1 = arith.addi %n, %c1 : i64
      llvm.store %n1, %grn : i64, !llvm.ptr
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    scf.if %evict {
      %x = llvm.call @route_del(%old, %c128) : (!llvm.ptr, i64) -> i64
    }
    return
  }

  // A NIC is attached: the link-local address from its MAC goes through
  // DAD after a random 0..1 s (RFC 4862 §5.4.2), with its on-link route.
  func.func private @link_start() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c20 = arith.constant 20 : i64
    %c64 = arith.constant 64 : i64
    %m1 = arith.constant -1 : i64
    %sec = arith.constant 1000000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ll = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %pfx = llvm.mlir.addressof @a_llpfx : !llvm.ptr
    %x = func.call @form_addr(%pfx, %c0, %ll) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r = llvm.call @route_add(%pfx, %c64, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    func.call @cnt_err(%c20, %r) : (i64, i64) -> ()
    %rnd = llvm.call @rng_u64() : () -> i64
    %delay = arith.remui %rnd, %sec : i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %dl = arith.addi %now, %delay : i64
    %t = func.call @tent_add(%ll, %c64, %dl, %m1) : (!llvm.ptr, i64, i64, i64) -> i1
    return
  }

  func.func @ip6_link(%up: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm2 = arith.constant -2 : i64
    %g = llvm.mlir.addressof @link : !llvm.ptr
    %v = llvm.load %g atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
    %gen = arith.andi %v, %cm2 : i64
    %next = arith.addi %gen, %c2 : i64
    %bit = arith.andi %up, %c1 : i64
    %nv = arith.ori %next, %bit : i64
    llvm.store %nv, %g atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
    func.call @wake_nd() : () -> ()
    return
  }

  //===-- ICMPv6 input --------------------------------------------------===//

  func.func @icmp6_input(%pkt: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %false = arith.constant false
    %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
    %l3 = layout.load %pkt, @pkt::@l3_off : !llvm.ptr -> i64
    %l4 = layout.load %pkt, @pkt::@l4_off : !llvm.ptr -> i64
    %len = layout.load %pkt, @pkt::@l4_len : !llvm.ptr -> i64
    %long = arith.cmpi uge, %len, %c4 : i64
    %ok = scf.if %long -> (i1) {
      %x = llvm.call @l4_csum_ok(%pkt) : (!llvm.ptr) -> i1
      scf.yield %x : i1
    } else {
      scf.yield %false : i1
    }
    scf.if %ok {
      func.call @cnt(%c13) : (i64) -> ()
      %ip = llvm.getelementptr %f[%l3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.getelementptr %f[%l4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t = func.call @b8(%m, %c0) : (!llvm.ptr, i64) -> i64
      %ti = arith.index_cast %t : i64 to index
      scf.index_switch %ti
      case 1 {
        func.call @err6_input(%m, %len, %t) : (!llvm.ptr, i64, i64) -> ()
        scf.yield
      }
      case 2 {
        func.call @err6_input(%m, %len, %t) : (!llvm.ptr, i64, i64) -> ()
        scf.yield
      }
      case 3 {
        func.call @err6_input(%m, %len, %t) : (!llvm.ptr, i64, i64) -> ()
        scf.yield
      }
      case 4 {
        func.call @err6_input(%m, %len, %t) : (!llvm.ptr, i64, i64) -> ()
        scf.yield
      }
      case 128 {
        func.call @echo_req(%ip, %m, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        scf.yield
      }
      case 129 {
        func.call @ping_match(%ip, %m, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        scf.yield
      }
      case 130 {
        func.call @mld_query(%ip, %m, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        scf.yield
      }
      case 131 {
        // Another listener's MLDv1 Report (RFC 2710 §4 suppression).
        %c24r = arith.constant 24 : i64
        %rl = arith.cmpi uge, %len, %c24r : i64
        scf.if %rl {
          %c8r = arith.constant 8 : i64
          %rg = llvm.getelementptr %m[%c8r] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %true6 = arith.constant true
          llvm.call @mc_report_heard(%true6, %rg) : (i1, !llvm.ptr) -> ()
        }
        scf.yield
      }
      case 134 {
        func.call @nd_ra(%ip, %m, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        scf.yield
      }
      case 135 {
        func.call @nd_ns(%f, %ip, %m, %len) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
        scf.yield
      }
      case 136 {
        func.call @nd_na(%ip, %m, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        scf.yield
      }
      case 137 {
        func.call @nd_redirect(%ip, %m, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        scf.yield
      }
      default {
        scf.yield
      }
    } else {
      func.call @cnt(%c14) : (i64) -> ()
    }
    llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
    return
  }

  // Echo Request -> Echo Reply (RFC 4443 §4.2).
  func.func private @echo_req(%ip: !llvm.ptr, %m: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c21 = arith.constant 21 : i64
    %c24 = arith.constant 24 : i64
    %c58 = arith.constant 58 : i64
    %c129 = arith.constant 129 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %src = llvm.getelementptr %ip[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %dst = llvm.getelementptr %ip[%c24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %long = arith.cmpi uge, %len, %c8 : i64
    %sun = llvm.call @ipa_is_unspec(%src) : (!llvm.ptr) -> i1
    %spec = arith.xori %sun, %true : i1
    %go = arith.andi %long, %spec : i1
    scf.if %go {
      %q = llvm.call @pkt_alloc_cap(%len) : (i64) -> !llvm.ptr
      %has = llvm.icmp "ne" %q, %null : !llvm.ptr
      scf.if %has {
        %d = llvm.call @pkt_frame(%q) : (!llvm.ptr) -> !llvm.ptr
        %u = llvm.call @memcpy(%d, %m, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %u2 = llvm.call @pkt_put(%q, %len) : (!llvm.ptr, i64) -> !llvm.ptr
        func.call @sb(%d, %c0, %c129) : (!llvm.ptr, i64, i64) -> ()
        %dmc = func.call @is_mc(%dst) : (!llvm.ptr) -> i1
        %s = arith.select %dmc, %null, %dst : !llvm.ptr
        %r = func.call @ip6_output(%q, %s, %src, %c58, %c2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %sent = arith.cmpi eq, %r, %c0 : i64
        scf.if %sent {
          func.call @cnt(%c21) : (i64) -> ()
        }
      } else {
        func.call @cnt(%c9) : (i64) -> ()
      }
    }
    return
  }

  // ICMPv6 error (RFC 4443 §3, types 1-4) m of len bytes: the invoking
  // packet (from one of our addresses, its extension headers walked to
  // the upper-layer header with at least 8 bytes of it quoted) names the
  // transport (net/icmp4.mlir icmp_err_deliver).  Destination Unreachable
  // codes 0 no route ENETUNREACH, 1 administratively prohibited EACCES
  // hard, 2 beyond scope and 3 address unreachable EHOSTUNREACH, 4 port
  // unreachable ECONNREFUSED hard, 5 source policy and 6 reject route
  // EACCES hard, 7 source routing header EHOSTUNREACH; Packet Too Big
  // EMSGSIZE with its MTU (RFC 8201 §4; the route clamps it to 1280);
  // Time Exceeded EHOSTUNREACH; Parameter Problem code 1 (unrecognized
  // Next Header, the protocol unreachable of IPv6) ENOPROTOOPT hard, other
  // codes EPROTO.  The rest are soft.
  func.func private @err6_input(%m: !llvm.ptr, %len: i64, %type: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %c56 = arith.constant 56 : i64
    %false = arith.constant false
    %code = func.call @b8(%m, %c1) : (!llvm.ptr, i64) -> i64
    %q = llvm.getelementptr %m[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %qlen = arith.subi %len, %c8 : i64
    %out = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
    %room = arith.cmpi uge, %len, %c56 : i64
    %l4off = scf.if %room -> (i64) {
      %b0 = func.call @b8(%q, %c0) : (!llvm.ptr, i64) -> i64
      %ver = arith.shrui %b0, %c4 : i64
      %v6 = arith.cmpi eq, %ver, %c6 : i64
      %qs = llvm.getelementptr %q[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %loc = llvm.call @net_addr_is_local(%qs) : (!llvm.ptr) -> i1
      %ok0 = arith.andi %v6, %loc : i1
      %o = scf.if %ok0 -> (i64) {
        %w = func.call @ip6_walk(%q, %qlen, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %up = arith.cmpi eq, %w, %c0 : i64
        %hp = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %hoff = llvm.load %hp {alignment = 1 : i64} : !llvm.ptr -> i64
        %end = arith.addi %hoff, %c8 : i64
        %fits = arith.cmpi ule, %end, %qlen : i64
        %good = arith.andi %up, %fits : i1
        %x = arith.select %good, %hoff, %c0 : i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %o : i64
    } else {
      scf.yield %c0 : i64
    }
    // Destination Unreachable codes above 7 are unassigned.
    %isun = arith.cmpi eq, %type, %c1 : i64
    %known = arith.cmpi ule, %code, %c7 : i64
    %true = arith.constant true
    %other = arith.xori %isun, %true : i1
    %cls = arith.ori %other, %known : i1
    %shape = arith.cmpi ne, %l4off, %c0 : i64
    %go = arith.andi %shape, %cls : i1
    scf.if %go {
      %pp = llvm.getelementptr %out[0] : (!llvm.ptr) -> !llvm.ptr, i64
      %proto = llvm.load %pp {alignment = 1 : i64} : !llvm.ptr -> i64
      %ti = arith.index_cast %type : i64 to index
      // (errno, kind, mtu)
      %ek:3 = scf.index_switch %ti -> i64, i64, i64
      case 1 {
        %cc = arith.minui %code, %c7 : i64
        %tg = llvm.mlir.addressof @unreach6_err : !llvm.ptr
        %tp = llvm.getelementptr %tg[0, %cc] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x i64>
        %e = llvm.load %tp : !llvm.ptr -> i64
        // Hard: codes 1, 4, 5, 6.
        %hard = arith.constant 114 : i64
        %bit = arith.shli %c1, %cc : i64
        %hb = arith.andi %hard, %bit : i64
        %ish = arith.cmpi ne, %hb, %c0 : i64
        %k = arith.select %ish, %c1, %c0 : i64
        scf.yield %e, %k, %c0 : i64, i64, i64
      }
      case 2 {
        %e = arith.constant 90 : i64
        %c4m = arith.constant 4 : i64
        %mtu = func.call @be32_at(%m, %c4m) : (!llvm.ptr, i64) -> i64
        scf.yield %e, %c2, %mtu : i64, i64, i64
      }
      case 3 {
        %e = arith.constant 113 : i64
        scf.yield %e, %c0, %c0 : i64, i64, i64
      }
      default {
        %nh = arith.cmpi eq, %code, %c1 : i64
        %enoproto = arith.constant 92 : i64
        %eproto = arith.constant 71 : i64
        %e = arith.select %nh, %enoproto, %eproto : i64
        %k = arith.select %nh, %c1, %c0 : i64
        scf.yield %e, %k, %c0 : i64, i64, i64
      }
      %err = arith.subi %c0, %ek#0 : i64
      %la = llvm.getelementptr %q[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ra = llvm.getelementptr %q[%c24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %l4 = llvm.getelementptr %q[%l4off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %l4len = arith.subi %qlen, %l4off : i64
      %r = llvm.call @icmp_err_deliver(%proto, %la, %ra, %l4, %l4len, %err, %ek#1, %ek#2) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
    }
    return
  }

  // Common ND validation (RFC 4861 §6.1.2, §7.1.1, §7.1.2, §8.1): hop limit
  // 255, code 0, at least minlen bytes, options of non-zero length.
  func.func private @nd_valid(%ip: !llvm.ptr, %m: !llvm.ptr, %len: i64, %minlen: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c0 = arith.constant 0 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %einval = arith.constant -22 : i64
    %false = arith.constant false
    %hl = func.call @b8(%ip, %c7) : (!llvm.ptr, i64) -> i64
    %code = func.call @b8(%m, %c1) : (!llvm.ptr, i64) -> i64
    %h255 = arith.cmpi eq, %hl, %c255 : i64
    %c0ok = arith.cmpi eq, %code, %c0 : i64
    %long = arith.cmpi uge, %len, %minlen : i64
    %opts = scf.if %long -> (i1) {
      %o = llvm.getelementptr %m[%minlen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ol = arith.subi %len, %minlen : i64
      %v = func.call @nd_opt_find(%o, %ol, %c256) : (!llvm.ptr, i64, i64) -> i64
      %okv = arith.cmpi ne, %v, %einval : i64
      scf.yield %okv : i1
    } else {
      scf.yield %false : i1
    }
    %a = arith.andi %h255, %c0ok : i1
    %r = arith.andi %a, %opts : i1
    return %r : i1
  }

  // Link-layer address option at offset `off` of opts when it has the
  // Ethernet length (1 unit), else null.
  func.func private @lladdr_opt(%opts: !llvm.ptr, %off: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %has = arith.cmpi sge, %off, %c0 : i64
    %r = scf.if %has -> (!llvm.ptr) {
      %o = llvm.getelementptr %opts[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %l = func.call @b8(%o, %c1) : (!llvm.ptr, i64) -> i64
      %one = arith.cmpi eq, %l, %c1 : i64
      %mac = llvm.getelementptr %o[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = arith.select %one, %mac, %null : !llvm.ptr
      scf.yield %m : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Neighbor Solicitation (RFC 4861 §7.1.1, §7.2.3; RFC 4862 §5.4.3).
  func.func private @nd_ns(%f: !llvm.ptr, %ip: !llvm.ptr, %m: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c17 = arith.constant 17 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c96 = arith.constant 96 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %valid = func.call @nd_valid(%ip, %m, %len, %c24) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    scf.if %valid {
      %target = llvm.getelementptr %m[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %src = llvm.getelementptr %ip[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dst = llvm.getelementptr %ip[%c24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %opts = llvm.getelementptr %m[%c24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %olen = arith.subi %len, %c24 : i64
      %sl = func.call @nd_opt_find(%opts, %olen, %c1) : (!llvm.ptr, i64, i64) -> i64
      %hasl = arith.cmpi sge, %sl, %c0 : i64
      %tmc = func.call @is_mc(%target) : (!llvm.ptr) -> i1
      %t4 = llvm.call @ipa_is4(%target) : (!llvm.ptr) -> i1
      %sun = llvm.call @ipa_is_unspec(%src) : (!llvm.ptr) -> i1
      %dsnm = func.call @is_snm(%dst) : (!llvm.ptr) -> i1
      %e6 = llvm.getelementptr %f[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %looped = func.call @mac_is_ours(%e6) : (!llvm.ptr) -> i1
      %nol = arith.xori %hasl, %true : i1
      %unspec_ok = arith.andi %dsnm, %nol : i1
      %ssp = arith.xori %sun, %true : i1
      %srcok = arith.ori %ssp, %unspec_ok : i1
      %b0 = arith.ori %tmc, %t4 : i1
      %b1 = arith.ori %b0, %looped : i1
      %nb = arith.xori %b1, %true : i1
      %good = arith.andi %nb, %srcok : i1
      scf.if %good {
        %tent = func.call @is_tentative(%target) : (!llvm.ptr) -> i1
        scf.if %tent {
          scf.if %sun {
            %x = func.call @dad_conflict(%target) : (!llvm.ptr) -> i1
          }
        } else {
          %local = llvm.call @net_addr_is_local(%target) : (!llvm.ptr) -> i1
          scf.if %local {
            scf.if %sun {
              %an = llvm.mlir.addressof @a_allnodes : !llvm.ptr
              %x2 = func.call @nd_send_na(%target, %an, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            } else {
              %mac = func.call @lladdr_opt(%opts, %sl) : (!llvm.ptr, i64) -> !llvm.ptr
              %hm = llvm.icmp "ne" %mac, %null : !llvm.ptr
              scf.if %hm {
                %keep = arith.constant -1 : i64
                func.call @nc_learn(%src, %mac, %keep) : (!llvm.ptr, !llvm.ptr, i64) -> ()
                %x3 = func.call @nd_resolved(%src, %mac) : (!llvm.ptr, !llvm.ptr) -> i1
              }
              %x4 = func.call @nd_send_na(%target, %src, %c96) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            }
          }
        }
      } else {
        func.call @cnt(%c17) : (i64) -> ()
      }
    } else {
      func.call @cnt(%c17) : (i64) -> ()
    }
    return
  }

  // Neighbor Advertisement (RFC 4861 §7.1.2, §7.2.5; RFC 4862 §5.4.4).
  func.func private @nd_na(%ip: !llvm.ptr, %m: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c17 = arith.constant 17 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %valid = func.call @nd_valid(%ip, %m, %len, %c24) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    scf.if %valid {
      %target = llvm.getelementptr %m[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dst = llvm.getelementptr %ip[%c24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %flags = func.call @b8(%m, %c4) : (!llvm.ptr, i64) -> i64
      %sb = arith.andi %flags, %c64 : i64
      %sflag = arith.cmpi ne, %sb, %c0 : i64
      %ob = arith.andi %flags, %c32 : i64
      %oflag = arith.cmpi ne, %ob, %c0 : i64
      %rb = arith.andi %flags, %c128 : i64
      %rflag = arith.cmpi ne, %rb, %c0 : i64
      %tmc = func.call @is_mc(%target) : (!llvm.ptr) -> i1
      %dmc = func.call @is_mc(%dst) : (!llvm.ptr) -> i1
      %ms = arith.andi %dmc, %sflag : i1
      %bad = arith.ori %tmc, %ms : i1
      scf.if %bad {
        func.call @cnt(%c17) : (i64) -> ()
      } else {
        %conflict = func.call @dad_conflict(%target) : (!llvm.ptr) -> i1
        %learn = arith.xori %conflict, %true : i1
        scf.if %learn {
          %opts = llvm.getelementptr %m[%c24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %olen = arith.subi %len, %c24 : i64
          %tl = func.call @nd_opt_find(%opts, %olen, %c2) : (!llvm.ptr, i64, i64) -> i64
          %mac = func.call @lladdr_opt(%opts, %tl) : (!llvm.ptr, i64) -> !llvm.ptr
          %hm = llvm.icmp "ne" %mac, %null : !llvm.ptr
          // RFC 4861 §7.2.5: an INCOMPLETE entry takes the MAC (REACHABLE
          // when solicited, else STALE); an existing one without Override
          // and a different MAC only drops from REACHABLE to STALE;
          // otherwise the MAC is taken, Solicited makes it REACHABLE and a
          // changed MAC without it STALE.
          %val = llvm.alloca %c1 x !llvm.array<5 x i64> : (i64) -> !llvm.ptr
          %pe = func.call @pend_has(%target) : (!llvm.ptr) -> i1
          %existing = func.call @nc_get(%target, %val) : (!llvm.ptr, !llvm.ptr) -> i1
          %oldm = layout.addr %val, @ip6_nc_val::@mac : !llvm.ptr
          %ru = layout.load %val, @ip6_nc_val::@reach_until : !llvm.ptr -> i64
          %rf = arith.select %rflag, %c1, %c0 : i64
          %reachd = func.call @reach_deadline() : () -> i64
          %now = llvm.call @monotonic_ns() : () -> i64
          %isreach = arith.cmpi slt, %now, %ru : i64
          %newm = arith.select %hm, %mac, %oldm : !llvm.ptr
          %same0 = func.call @mac_eq(%oldm, %newm) : (!llvm.ptr, !llvm.ptr) -> i1
          %nohm = arith.xori %hm, %true : i1
          %same = arith.ori %same0, %nohm : i1
          scf.if %pe {
            scf.if %hm {
              %u = arith.select %sflag, %reachd, %c0 : i64
              func.call @nc_update(%target, %mac, %rf, %u) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
              %x = func.call @nd_resolved(%target, %mac) : (!llvm.ptr, !llvm.ptr) -> i1
            }
          } else {
            scf.if %existing {
              %ovr = arith.ori %oflag, %same : i1
              scf.if %ovr {
                %keepu = arith.select %same, %ru, %c0 : i64
                %u = arith.select %sflag, %reachd, %keepu : i64
                func.call @nc_update(%target, %newm, %rf, %u) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
                scf.if %sflag {
                  func.call @nud_cancel(%target) : (!llvm.ptr) -> ()
                }
              } else {
                scf.if %isreach {
                  func.call @nc_update(%target, %oldm, %rf, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
                }
              }
            }
          }
        }
      }
    } else {
      func.call @cnt(%c17) : (i64) -> ()
    }
    return
  }

  // Router Advertisement (RFC 4861 §6.1.2, §6.3.4).
  func.func private @nd_ra(%ip: !llvm.ptr, %m: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %ms = arith.constant 1000000 : i64
    %valid = func.call @nd_valid(%ip, %m, %len, %c16) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %src = llvm.getelementptr %ip[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ll = func.call @is_ll(%src) : (!llvm.ptr) -> i1
    %ok = arith.andi %valid, %ll : i1
    scf.if %ok {
      func.call @cnt(%c18) : (i64) -> ()
      %sg = llvm.mlir.addressof @ra_seen : !llvm.ptr
      func.call @gstore(%sg, %c1) : (!llvm.ptr, i64) -> ()
      %hl = func.call @b8(%m, %c4) : (!llvm.ptr, i64) -> i64
      %hz = arith.cmpi ne, %hl, %c0 : i64
      scf.if %hz {
        %hg = llvm.mlir.addressof @cur_hlim : !llvm.ptr
        func.call @gstore(%hg, %hl) : (!llvm.ptr, i64) -> ()
      }
      %life = func.call @be16_at(%m, %c6) : (!llvm.ptr, i64) -> i64
      %reach = func.call @be32_at(%m, %c8) : (!llvm.ptr, i64) -> i64
      %retr = func.call @be32_at(%m, %c12) : (!llvm.ptr, i64) -> i64
      %rz = arith.cmpi ne, %reach, %c0 : i64
      scf.if %rz {
        // BaseReachableTime, at most MAX_REACHABLE_TIME (3,600,000 ms,
        // RFC 4861 §10); a new value draws a new ReachableTime.
        %rmax = arith.constant 3600000 : i64
        %rc = arith.minui %reach, %rmax : i64
        %rn = arith.muli %rc, %ms : i64
        %bg = llvm.mlir.addressof @base_reach_ns : !llvm.ptr
        %old = func.call @gload(%bg) : (!llvm.ptr) -> i64
        %new = arith.cmpi ne, %old, %rn : i64
        scf.if %new {
          func.call @set_reach(%rn) : (i64) -> ()
        }
      }
      %tz = arith.cmpi ne, %retr, %c0 : i64
      scf.if %tz {
        %tn = arith.muli %retr, %ms : i64
        %tg = llvm.mlir.addressof @retrans_ns : !llvm.ptr
        func.call @gstore(%tg, %tn) : (!llvm.ptr, i64) -> ()
      }
      func.call @ra_router(%src, %life) : (!llvm.ptr, i64) -> ()
      // Options were validated (non-zero lengths) by nd_valid.
      %end = scf.while (%off = %c16) : (i64) -> i64 {
        %more = arith.cmpi ult, %off, %len : i64
        scf.condition(%more) %off : i64
      } do {
      ^bb0(%o1: i64):
        %o = llvm.getelementptr %m[%o1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %t = func.call @b8(%o, %c0) : (!llvm.ptr, i64) -> i64
        %l1 = func.call @b8(%o, %c1) : (!llvm.ptr, i64) -> i64
        %l = arith.muli %l1, %c8 : i64
        func.call @ra_opt(%src, %o, %t, %l) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
        %o2 = arith.addi %o1, %l : i64
        scf.yield %o2 : i64
      }
    } else {
      func.call @cnt(%c17) : (i64) -> ()
    }
    return
  }

  // Default router (RFC 4861 §6.3.4): lifetime > 0 installs ::/0 via src
  // until the lifetime ends (prefix_step), 0 removes it when src is the
  // current router.
  func.func private @ra_router(%src: !llvm.ptr, %life: i64) {
    %sec = arith.constant 1000000000 : i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %lns = arith.muli %life, %sec : i64
    %expire = arith.addi %now, %lns : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c20 = arith.constant 20 : i64
    %metric = arith.constant 1024 : i64
    %zero = llvm.mlir.addressof @a_unspec : !llvm.ptr
    %g = llvm.mlir.addressof @router : !llvm.ptr
    %lk = llvm.mlir.addressof @nd_lock : !llvm.ptr
    %pos = arith.cmpi ne, %life, %c0 : i64
    scf.if %pos {
      %r = llvm.call @route_add(%zero, %c0, %src, %metric) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      func.call @cnt_err(%c20, %r) : (i64, i64) -> ()
      %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %same = llvm.call @ipa_eq(%g, %src) : (!llvm.ptr, !llvm.ptr) -> i1
      %true = arith.constant true
      %other = arith.xori %same, %true : i1
      scf.if %other {
        layout.store %c0, %g, @ip6_router::@has_gaddr : i64, !llvm.ptr
      }
      llvm.call @ipa_copy(%g, %src) : (!llvm.ptr, !llvm.ptr) -> ()
      layout.store %c1, %g, @ip6_router::@valid : i64, !llvm.ptr
      layout.store %expire, %g, @ip6_router::@expire : i64, !llvm.ptr
      func.call @wake_nd() : () -> ()
      llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    } else {
      %fl2 = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %v = layout.load %g, @ip6_router::@valid : !llvm.ptr -> i64
      %valid = arith.cmpi ne, %v, %c0 : i64
      %same = llvm.call @ipa_eq(%g, %src) : (!llvm.ptr, !llvm.ptr) -> i1
      %was = arith.andi %valid, %same : i1
      scf.if %was {
        layout.store %c0, %g, @ip6_router::@valid : i64, !llvm.ptr
      }
      llvm.call @spin_unlock_irqrestore(%lk, %fl2) : (!llvm.ptr, i64) -> ()
      scf.if %was {
        %r2 = llvm.call @route_del(%zero, %c0) : (!llvm.ptr, i64) -> i64
        func.call @cnt_err(%c20, %r2) : (i64, i64) -> ()
      }
    }
    return
  }

  // One RA option of type t and l bytes at o.
  func.func private @ra_opt(%src: !llvm.ptr, %o: !llvm.ptr, %t: i64, %l: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %min = arith.constant 1280 : i64
    %ti = arith.index_cast %t : i64 to index
    scf.index_switch %ti
    case 1 {
      %is8 = arith.cmpi eq, %l, %c8 : i64
      scf.if %is8 {
        %mac = llvm.getelementptr %o[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @nc_learn(%src, %mac, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %x = func.call @nd_resolved(%src, %mac) : (!llvm.ptr, !llvm.ptr) -> i1
      }
      scf.yield
    }
    case 3 {
      %is32 = arith.cmpi eq, %l, %c32 : i64
      scf.if %is32 {
        func.call @ra_pio(%o) : (!llvm.ptr) -> ()
      }
      scf.yield
    }
    case 5 {
      %is8b = arith.cmpi eq, %l, %c8 : i64
      scf.if %is8b {
        %mtu = func.call @be32_at(%o, %c4) : (!llvm.ptr, i64) -> i64
        %big = arith.cmpi uge, %mtu, %min : i64
        scf.if %big {
          %r = llvm.call @net_set_mtu(%mtu) : (i64) -> i64
          func.call @cnt_err(%c20, %r) : (i64, i64) -> ()
        }
      }
      scf.yield
    }
    case 25 {
      %long = arith.cmpi uge, %l, %c24 : i64
      scf.if %long {
        func.call @ra_rdnss(%o, %l) : (!llvm.ptr, i64) -> ()
      }
      scf.yield
    }
    default {
      scf.yield
    }
    return
  }

  // Prefix Information (RFC 4861 §6.3.4, RFC 4862 §5.5.3; RFC 6275 §7.2
  // R flag): see the prefix-list section.
  func.func private @ra_pio(%o: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %m1 = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %two_h = arith.constant 7200000000000 : i64
    %sec = arith.constant 1000000000 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %mp = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %a = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %lk = llvm.mlir.addressof @nd_lock : !llvm.ptr
    %plen = func.call @b8(%o, %c2) : (!llvm.ptr, i64) -> i64
    %fl = func.call @b8(%o, %c3) : (!llvm.ptr, i64) -> i64
    %valid = func.call @be32_at(%o, %c4) : (!llvm.ptr, i64) -> i64
    %pref = func.call @be32_at(%o, %c8) : (!llvm.ptr, i64) -> i64
    %pfx = llvm.getelementptr %o[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ll = func.call @is_ll(%pfx) : (!llvm.ptr) -> i1
    %nll = arith.xori %ll, %true : i1
    %plok = arith.cmpi ule, %plen, %c128 : i64
    %go = arith.andi %nll, %plok : i1
    %now = llvm.call @monotonic_ns() : () -> i64
    %vu_new = func.call @life_until(%now, %valid) : (i64, i64) -> i64
    %pu_new = func.call @life_until(%now, %pref) : (i64, i64) -> i64
    scf.if %go {
      llvm.call @ipa_copy(%mp, %pfx) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @ip6_mask(%mp, %plen) : (!llvm.ptr, i64) -> ()
      %vz = arith.cmpi eq, %valid, %c0 : i64
      %lb = arith.andi %fl, %c128 : i64
      %lbit = arith.cmpi ne, %lb, %c0 : i64
      scf.if %lbit {
        scf.if %vz {
          %fl1 = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
          %i = func.call @pfx_get(%mp, %plen, %false) : (!llvm.ptr, i64, i1) -> i64
          %has = arith.cmpi sge, %i, %c0 : i64
          scf.if %has {
            %e = func.call @pfx(%i) : (i64) -> !llvm.ptr
            layout.store %c0, %e, @ip6_prefix::@onlink_until : i64, !llvm.ptr
          }
          llvm.call @spin_unlock_irqrestore(%lk, %fl1) : (!llvm.ptr, i64) -> ()
          %r = llvm.call @route_del(%mp, %plen) : (!llvm.ptr, i64) -> i64
          %absent = arith.cmpi eq, %r, %enoent : i64
          %e2 = arith.select %absent, %c0, %r : i64
          func.call @cnt_err(%c20, %e2) : (i64, i64) -> ()
        } else {
          %fl1 = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
          %i = func.call @pfx_get(%mp, %plen, %true) : (!llvm.ptr, i64, i1) -> i64
          %has = arith.cmpi sge, %i, %c0 : i64
          scf.if %has {
            %e = func.call @pfx(%i) : (i64) -> !llvm.ptr
            layout.store %vu_new, %e, @ip6_prefix::@onlink_until : i64, !llvm.ptr
          }
          llvm.call @spin_unlock_irqrestore(%lk, %fl1) : (!llvm.ptr, i64) -> ()
          scf.if %has {
            %r2 = llvm.call @route_add(%mp, %plen, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
            func.call @cnt_err(%c20, %r2) : (i64, i64) -> ()
            func.call @wake_nd() : () -> ()
          } else {
            func.call @cnt(%c20) : (i64) -> ()
          }
        }
      }
      // R: the prefix field holds the router's global address.
      %rb = arith.andi %fl, %c32 : i64
      %rbit = arith.cmpi ne, %rb, %c0 : i64
      %vnz0 = arith.xori %vz, %true : i1
      %rec = arith.andi %rbit, %vnz0 : i1
      scf.if %rec {
        %g = llvm.mlir.addressof @router : !llvm.ptr
        %fl2 = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
        %ga = layout.addr %g, @ip6_router::@gaddr : !llvm.ptr
        llvm.call @ipa_copy(%ga, %pfx) : (!llvm.ptr, !llvm.ptr) -> ()
        layout.store %c1, %g, @ip6_router::@has_gaddr : i64, !llvm.ptr
        llvm.call @spin_unlock_irqrestore(%lk, %fl2) : (!llvm.ptr, i64) -> ()
      }
      %ab = arith.andi %fl, %c64 : i64
      %abit = arith.cmpi ne, %ab, %c0 : i64
      %pv = arith.cmpi ule, %pref, %valid : i64
      %vnz = arith.cmpi ne, %valid, %c0 : i64
      %is64 = arith.cmpi eq, %plen, %c64 : i64
      %a0 = arith.andi %abit, %pv : i1
      %a1 = arith.andi %a0, %vnz : i1
      %aok = arith.andi %a1, %is64 : i1
      scf.if %aok {
        // (action: 0 none, 1 form an address, 2 undeprecate it), index,
        // DAD_Counter.
        %fl3 = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
        %i = func.call @pfx_get(%mp, %c64, %true) : (!llvm.ptr, i64, i1) -> i64
        %has = arith.cmpi sge, %i, %c0 : i64
        %act:2 = scf.if %has -> (i64, i64) {
          %e = func.call @pfx(%i) : (i64) -> !llvm.ptr
          %ha = layout.load %e, @ip6_prefix::@has_addr : !llvm.ptr -> i64
          %dad = layout.load %e, @ip6_prefix::@dad_count : !llvm.ptr -> i64
          %none = arith.cmpi eq, %ha, %c0 : i64
          %x:2 = scf.if %none -> (i64, i64) {
            layout.store %c1, %e, @ip6_prefix::@has_addr : i64, !llvm.ptr
            layout.store %vu_new, %e, @ip6_prefix::@valid_until : i64, !llvm.ptr
            layout.store %pu_new, %e, @ip6_prefix::@pref_until : i64, !llvm.ptr
            layout.store %c0, %e, @ip6_prefix::@deprecated : i64, !llvm.ptr
            scf.yield %c1, %dad : i64, i64
          } else {
            // RFC 4862 §5.5.3 e.
            layout.store %pu_new, %e, @ip6_prefix::@pref_until : i64, !llvm.ptr
            %vu = layout.load %e, @ip6_prefix::@valid_until : !llvm.ptr -> i64
            %rem = arith.subi %vu, %now : i64
            %vns = arith.muli %valid, %sec : i64
            %long = arith.cmpi sgt, %vns, %two_h : i64
            %later = arith.cmpi sgt, %vu_new, %vu : i64
            %take = arith.ori %long, %later : i1
            %short = arith.cmpi sle, %rem, %two_h : i64
            %cap = arith.addi %now, %two_h : i64
            %keep = arith.select %short, %vu, %cap : i64
            %nv = arith.select %take, %vu_new, %keep : i64
            layout.store %nv, %e, @ip6_prefix::@valid_until : i64, !llvm.ptr
            %dep = layout.load %e, @ip6_prefix::@deprecated : !llvm.ptr -> i64
            %wasdep = arith.cmpi ne, %dep, %c0 : i64
            %pnz = arith.cmpi ne, %pref, %c0 : i64
            %undep = arith.andi %wasdep, %pnz : i1
            scf.if %undep {
              layout.store %c0, %e, @ip6_prefix::@deprecated : i64, !llvm.ptr
              %ea = layout.addr %e, @ip6_prefix::@addr : !llvm.ptr
              llvm.call @ipa_copy(%a, %ea) : (!llvm.ptr, !llvm.ptr) -> ()
            }
            %k = arith.select %undep, %c2, %c0 : i64
            scf.yield %k, %dad : i64, i64
          }
          scf.yield %x#0, %x#1 : i64, i64
        } else {
          scf.yield %c0, %c0 : i64, i64
        }
        llvm.call @spin_unlock_irqrestore(%lk, %fl3) : (!llvm.ptr, i64) -> ()
        %form = arith.cmpi eq, %act#0, %c1 : i64
        scf.if %form {
          %x = func.call @form_addr(%mp, %act#1, %a) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          %fl4 = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
          %e = func.call @pfx(%i) : (i64) -> !llvm.ptr
          %ea = layout.addr %e, @ip6_prefix::@addr : !llvm.ptr
          llvm.call @ipa_copy(%ea, %a) : (!llvm.ptr, !llvm.ptr) -> ()
          llvm.call @spin_unlock_irqrestore(%lk, %fl4) : (!llvm.ptr, i64) -> ()
          %t = func.call @tent_add(%a, %c64, %now, %i) : (!llvm.ptr, i64, i64, i64) -> i1
        }
        %und = arith.cmpi eq, %act#0, %c2 : i64
        scf.if %und {
          %x = llvm.call @net_addr_set_deprecated(%a, %false) : (!llvm.ptr, i1) -> i64
        }
        scf.if %has {
          func.call @wake_nd() : () -> ()
        } else {
          func.call @cnt(%c20) : (i64) -> ()
        }
      }
    }
    return
  }

  // Recursive DNS Server option (RFC 8106 §5.1): servers 2 and 3.
  func.func private @ra_rdnss(%o: !llvm.ptr, %l: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %life = func.call @be32_at(%o, %c4) : (!llvm.ptr, i64) -> i64
    %body = arith.subi %l, %c8 : i64
    %n = arith.divui %body, %c16 : i64
    %k = arith.minui %n, %c2 : i64
    %lz = arith.cmpi eq, %life, %c0 : i64
    scf.for %j = %c0 to %k step %c1 : i64 {
      %jo = arith.muli %j, %c16 : i64
      %ao = arith.addi %jo, %c8 : i64
      %a = llvm.getelementptr %o[%ao] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %i = arith.addi %j, %c2 : i64
      %s = arith.select %lz, %null, %a : !llvm.ptr
      %c53 = arith.constant 53 : i64
      llvm.call @net_set_dns(%i, %s, %c53) : (i64, !llvm.ptr, i64) -> ()
    }
    return
  }

  // Redirect (RFC 4861 §8.1, §8.3).
  func.func private @nd_redirect(%ip: !llvm.ptr, %m: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c17 = arith.constant 17 : i64
    %c20 = arith.constant 20 : i64
    %c24 = arith.constant 24 : i64
    %c40 = arith.constant 40 : i64
    %c128 = arith.constant 128 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %nh = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %un = llvm.mlir.addressof @a_unspec : !llvm.ptr
    llvm.call @ipa_copy(%nh, %un) : (!llvm.ptr, !llvm.ptr) -> ()
    %valid = func.call @nd_valid(%ip, %m, %len, %c40) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %src = llvm.getelementptr %ip[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ll = func.call @is_ll(%src) : (!llvm.ptr) -> i1
    %ok0 = arith.andi %valid, %ll : i1
    scf.if %ok0 {
      %target = llvm.getelementptr %m[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dest = llvm.getelementptr %m[%c24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dmc = func.call @is_mc(%dest) : (!llvm.ptr) -> i1
      %tll = func.call @is_ll(%target) : (!llvm.ptr) -> i1
      %same = llvm.call @ipa_eq(%target, %dest) : (!llvm.ptr, !llvm.ptr) -> i1
      %tok = arith.ori %tll, %same : i1
      %rl = llvm.call @route_lookup(%dest, %nh, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %routed = arith.cmpi eq, %rl, %c0 : i64
      %fromhop = llvm.call @ipa_eq(%nh, %src) : (!llvm.ptr, !llvm.ptr) -> i1
      %fr = arith.andi %routed, %fromhop : i1
      %ndmc = arith.xori %dmc, %true : i1
      %g0 = arith.andi %ndmc, %tok : i1
      %good = arith.andi %g0, %fr : i1
      scf.if %good {
        %gw = arith.select %same, %null, %target : !llvm.ptr
        %r = llvm.call @route_add(%dest, %c128, %gw, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        func.call @cnt_err(%c20, %r) : (i64, i64) -> ()
        %added = arith.cmpi eq, %r, %c0 : i64
        scf.if %added {
          func.call @redir_note(%dest) : (!llvm.ptr) -> ()
        }
        %opts = llvm.getelementptr %m[%c40] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %olen = arith.subi %len, %c40 : i64
        %tl = func.call @nd_opt_find(%opts, %olen, %c2) : (!llvm.ptr, i64, i64) -> i64
        %mac = func.call @lladdr_opt(%opts, %tl) : (!llvm.ptr, i64) -> !llvm.ptr
        %hm = llvm.icmp "ne" %mac, %null : !llvm.ptr
        scf.if %hm {
          %keep = arith.constant -1 : i64
          func.call @nc_learn(%target, %mac, %keep) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          %x = func.call @nd_resolved(%target, %mac) : (!llvm.ptr, !llvm.ptr) -> i1
        }
      } else {
        func.call @cnt(%c17) : (i64) -> ()
      }
    } else {
      func.call @cnt(%c17) : (i64) -> ()
    }
    return
  }

  //===-- ICMPv6 errors (RFC 4443 §2.4) ---------------------------------===//

  // Token bucket: 100 ms of credit per message, at most 1 s (burst 10).
  func.func private @rate_ok() -> i1 {
    %cap = arith.constant 1000000000 : i64
    %cost = arith.constant 100000000 : i64
    %lk = llvm.mlir.addressof @err_lock : !llvm.ptr
    %cg = llvm.mlir.addressof @err_credit : !llvm.ptr
    %lg = llvm.mlir.addressof @err_last : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %last = llvm.load %lg : !llvm.ptr -> i64
    %cr = llvm.load %cg : !llvm.ptr -> i64
    %el = arith.subi %now, %last : i64
    %c1 = arith.addi %cr, %el : i64
    %c2 = arith.minui %c1, %cap : i64
    %ok = arith.cmpi uge, %c2, %cost : i64
    %c3a = arith.subi %c2, %cost : i64
    %c3 = arith.select %ok, %c3a, %c2 : i64
    llvm.store %c3, %cg : i64, !llvm.ptr
    llvm.store %now, %lg : i64, !llvm.ptr
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return %ok : i1
  }

  func.func @icmp6_send_error(%pkt: !llvm.ptr, %type: i64, %code: i64, %info: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c40 = arith.constant 40 : i64
    %c41 = arith.constant 41 : i64
    %c58 = arith.constant 58 : i64
    %c128 = arith.constant 128 : i64
    %room = arith.constant 1232 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
    %l3 = layout.load %pkt, @pkt::@l3_off : !llvm.ptr -> i64
    %l4 = layout.load %pkt, @pkt::@l4_off : !llvm.ptr -> i64
    %proto = layout.load %pkt, @pkt::@proto : !llvm.ptr -> i64
    %flags = layout.load %pkt, @pkt::@flags : !llvm.ptr -> i64
    // Only the head buffer is read and quoted: a reassembled datagram's
    // payload continues in its fragment chain.
    %len = llvm.call @pkt_linear_len(%pkt) : (!llvm.ptr) -> i64
    %ip = llvm.getelementptr %f[%l3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %src = llvm.getelementptr %ip[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %dst = llvm.getelementptr %ip[%c24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    // (e.1) the invoking packet is an ICMPv6 error (type < 128): from the
    // parsed view when set, else a directly following ICMPv6 header.
    %viewed = arith.cmpi ne, %l4, %c0 : i64
    %isicmp = arith.cmpi eq, %proto, %c58 : i64
    %v58 = arith.andi %viewed, %isicmp : i1
    %iserr = scf.if %v58 -> (i1) {
      %t = func.call @b8(%f, %l4) : (!llvm.ptr, i64) -> i64
      %e = arith.cmpi ult, %t, %c128 : i64
      scf.yield %e : i1
    } else {
      %nh = func.call @b8(%ip, %c6) : (!llvm.ptr, i64) -> i64
      %d58 = arith.cmpi eq, %nh, %c58 : i64
      %need = arith.addi %l3, %c41 : i64
      %has = arith.cmpi uge, %len, %need : i64
      %chk = arith.andi %d58, %has : i1
      %r2 = scf.if %chk -> (i1) {
        %t2 = func.call @b8(%ip, %c40) : (!llvm.ptr, i64) -> i64
        %e2 = arith.cmpi ult, %t2, %c128 : i64
        scf.yield %e2 : i1
      } else {
        scf.yield %false : i1
      }
      scf.yield %r2 : i1
    }
    %l2b = arith.andi %flags, %c6 : i64
    %l2mc = arith.cmpi ne, %l2b, %c0 : i64
    %dmc = func.call @is_mc(%dst) : (!llvm.ptr) -> i1
    %smc = func.call @is_mc(%src) : (!llvm.ptr) -> i1
    %sun = llvm.call @ipa_is_unspec(%src) : (!llvm.ptr) -> i1
    %ptb = arith.cmpi eq, %type, %c2 : i64
    %pp = arith.cmpi eq, %type, %c4 : i64
    %code2 = arith.cmpi eq, %code, %c2 : i64
    %pp2 = arith.andi %pp, %code2 : i1
    %exempt = arith.ori %ptb, %pp2 : i1
    %grp = arith.ori %l2mc, %dmc : i1
    %ngrp = arith.xori %grp, %true : i1
    %dstok = arith.ori %exempt, %ngrp : i1
    %b0 = arith.ori %iserr, %sun : i1
    %b1 = arith.ori %b0, %smc : i1
    %nb = arith.xori %b1, %true : i1
    %allowed0 = arith.andi %nb, %dstok : i1
    %allowed = scf.if %allowed0 -> (i1) {
      %rk = func.call @rate_ok() : () -> i1
      scf.yield %rk : i1
    } else {
      scf.yield %false : i1
    }
    scf.if %allowed {
      %take = llvm.call @icmp_quote_len(%pkt, %room) : (!llvm.ptr, i64) -> i64
      %ql = arith.addi %take, %c8 : i64
      %q = llvm.call @pkt_alloc_cap(%ql) : (i64) -> !llvm.ptr
      %hq = llvm.icmp "ne" %q, %null : !llvm.ptr
      scf.if %hq {
        %d = llvm.call @pkt_frame(%q) : (!llvm.ptr) -> !llvm.ptr
        func.call @sb(%d, %c0, %type) : (!llvm.ptr, i64, i64) -> ()
        func.call @sb(%d, %c1, %code) : (!llvm.ptr, i64, i64) -> ()
        %d2 = llvm.getelementptr %d[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be16_st(%d2, %c0) : (!llvm.ptr, i64) -> ()
        %d4 = llvm.getelementptr %d[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @be32_st(%d4, %info) : (!llvm.ptr, i64) -> ()
        %d8 = llvm.getelementptr %d[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %u = llvm.call @memcpy(%d8, %ip, %take) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %u2 = llvm.call @pkt_put(%q, %ql) : (!llvm.ptr, i64) -> !llvm.ptr
        %local = scf.if %dmc -> (i1) {
          scf.yield %false : i1
        } else {
          %lo = llvm.call @net_addr_is_local(%dst) : (!llvm.ptr) -> i1
          scf.yield %lo : i1
        }
        %s = arith.select %local, %dst, %null : !llvm.ptr
        %r = func.call @ip6_output(%q, %s, %src, %c58, %c2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %sent = arith.cmpi eq, %r, %c0 : i64
        scf.if %sent {
          func.call @cnt(%c15) : (i64) -> ()
        }
      } else {
        func.call @cnt(%c9) : (i64) -> ()
      }
    } else {
      func.call @cnt(%c16) : (i64) -> ()
    }
    return
  }

  //===-- ping ----------------------------------------------------------===//

  func.func private @pslot(%i: i64) -> !llvm.ptr {
    %sz = layout.size @ip6_ping
    %g = llvm.mlir.addressof @pings : !llvm.ptr
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // A ping slot's lock (IRQ-safe): the saved flags.
  func.func private @pslock(%p: !llvm.ptr) -> i64 {
    %lk = layout.addr %p, @ip6_ping::@lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    return %fl : i64
  }
  func.func private @psunlock(%p: !llvm.ptr, %fl: i64) {
    %lk = layout.addr %p, @ip6_ping::@lock : !llvm.ptr
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  // Echo Reply: completes the pending ping with the same identifier and
  // sequence from its destination (any source for a multicast ping).
  // Slots not in use are skipped without their lock; a used one is checked
  // again under its own lock.
  func.func private @ping_match(%ip: !llvm.ptr, %m: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %eio = arith.constant -5 : i64
    %z32 = arith.constant 0 : i32
    %false = arith.constant false
    %long = arith.cmpi uge, %len, %c8 : i64
    scf.if %long {
      %src = llvm.getelementptr %ip[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %id = func.call @be16_at(%m, %c4) : (!llvm.ptr, i64) -> i64
      %seq = func.call @be16_at(%m, %c6) : (!llvm.ptr, i64) -> i64
      %dl = arith.subi %len, %c8 : i64
      %data = llvm.getelementptr %m[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.for %i = %c0 to %c8 step %c1 : i64 {
        %p = func.call @pslot(%i) : (i64) -> !llvm.ptr
        %up = layout.addr %p, @ip6_ping::@used : !llvm.ptr
        %u0 = llvm.load %up atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %busy = arith.cmpi ne, %u0, %c0 : i64
        scf.if %busy {
          %fl = func.call @pslock(%p) : (!llvm.ptr) -> i64
          %u = llvm.load %up atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
          %st = layout.load %p, @ip6_ping::@status : !llvm.ptr -> i64
          %sid = layout.load %p, @ip6_ping::@id : !llvm.ptr -> i64
          %sseq = layout.load %p, @ip6_ping::@seq : !llvm.ptr -> i64
          %pd = layout.addr %p, @ip6_ping::@dst : !llvm.ptr
          %used = arith.cmpi ne, %u, %c0 : i64
          %pend = arith.cmpi eq, %st, %c1 : i64
          %eid = arith.cmpi eq, %sid, %id : i64
          %eseq = arith.cmpi eq, %sseq, %seq : i64
          %pmc = func.call @is_mc(%pd) : (!llvm.ptr) -> i1
          %from = llvm.call @ipa_eq(%pd, %src) : (!llvm.ptr, !llvm.ptr) -> i1
          %srcok = arith.ori %pmc, %from : i1
          %a0 = arith.andi %used, %pend : i1
          %a1 = arith.andi %eid, %eseq : i1
          %a2 = arith.andi %a0, %a1 : i1
          %match = arith.andi %a2, %srcok : i1
          scf.if %match {
            %sl = layout.load %p, @ip6_ping::@len : !llvm.ptr -> i64
            %sd = layout.load %p, @ip6_ping::@data : !llvm.ptr -> !llvm.ptr
            %samelen = arith.cmpi eq, %sl, %dl : i64
            %eq = scf.if %samelen -> (i1) {
              %d = llvm.call @memcmp(%data, %sd, %sl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
              %z = arith.cmpi eq, %d, %z32 : i32
              scf.yield %z : i1
            } else {
              scf.yield %false : i1
            }
            %status = arith.select %eq, %c0, %eio : i64
            layout.store %status, %p, @ip6_ping::@status : i64, !llvm.ptr
            %now = llvm.call @monotonic_ns() : () -> i64
            layout.store %now, %p, @ip6_ping::@rtime : i64, !llvm.ptr
            %w = layout.addr %p, @ip6_ping::@wait : !llvm.ptr
            work.wake %w, %c1
          }
          func.call @psunlock(%p, %fl) : (!llvm.ptr, i64) -> ()
        }
      }
    }
    return
  }

  // Blocks until autoconfiguration assigned the link-local address (DAD
  // passed): subscribed to the event bus before the first look, woken by
  // EV_IP6_ADDR (or any event, then it looks again).
  func.func @ip6_wait_ll(%timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %etime = arith.constant -110 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %dl = arith.addi %t0, %timeout : i64
    %lk = llvm.mlir.addressof @nd_lock : !llvm.ptr
    %gls = llvm.mlir.addressof @ll_set : !llvm.ptr
    %sub = llvm.call @evbus_subscribe() : () -> !llvm.ptr
    %nosub = llvm.icmp "eq" %sub, %null : !llvm.ptr
    %r = scf.if %nosub -> (i64) {
      scf.yield %enomem : i64
    } else {
      %esz = layout.size @evbus_event
      %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %res = scf.while (%st = %m1) : (i64) -> i64 {
        %go = arith.cmpi eq, %st, %m1 : i64
        scf.condition(%go) %st : i64
      } do {
      ^bb0(%st0: i64):
        %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
        %set = llvm.load %gls : !llvm.ptr -> i64
        llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
        %is = arith.cmpi ne, %set, %c0 : i64
        %now = llvm.call @monotonic_ns() : () -> i64
        %left = arith.subi %dl, %now : i64
        %late = arith.cmpi sle, %left, %c0 : i64
        %n = scf.if %is -> (i64) {
          scf.yield %c0 : i64
        } else {
          %t = scf.if %late -> (i64) {
            scf.yield %etime : i64
          } else {
            %x = llvm.call @evbus_next(%sub, %ev, %left) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            %nomem = arith.cmpi eq, %x, %enomem : i64
            %y = arith.select %nomem, %enomem, %m1 : i64
            scf.yield %y : i64
          }
          scf.yield %t : i64
        }
        scf.yield %n : i64
      }
      llvm.call @evbus_unsubscribe(%sub) : (!llvm.ptr) -> ()
      scf.yield %res : i64
    }
    return %r : i64
  }

  func.func @icmp6_ping(%dst: !llvm.ptr, %id: i64, %seq: i64, %data: !llvm.ptr, %len: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c58 = arith.constant 58 : i64
    %ffff = arith.constant 65535 : i64
    %maxlen = arith.constant 65527 : i64
    %ebusy = arith.constant -16 : i64
    %emsgsize = arith.constant -90 : i64
    %enobufs = arith.constant -105 : i64
    %etimedout = arith.constant -110 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %id16 = arith.andi %id, %ffff : i64
    %seq16 = arith.andi %seq, %ffff : i64
    %fits = arith.cmpi ule, %len, %maxlen : i64
    %r = scf.if %fits -> (i64) {
      // Claim the first free slot (CAS on @used), then fill it under its
      // lock.
      %idx = scf.while (%i = %c0) : (i64) -> i64 {
        %more = arith.cmpi ult, %i, %c8 : i64
        %busy = scf.if %more -> (i1) {
          %p = func.call @pslot(%i) : (i64) -> !llvm.ptr
          %up = layout.addr %p, @ip6_ping::@used : !llvm.ptr
          %x = llvm.cmpxchg %up, %c0, %c1 acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
          %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
          %t1 = arith.constant true
          %lost = arith.xori %won, %t1 : i1
          scf.yield %lost : i1
        } else {
          %f0 = arith.constant false
          scf.yield %f0 : i1
        }
        scf.condition(%busy) %i : i64
      } do {
      ^bb0(%i1: i64):
        %i2 = arith.addi %i1, %c1 : i64
        scf.yield %i2 : i64
      }
      %has = arith.cmpi ult, %idx, %c8 : i64
      scf.if %has {
        %ps = func.call @pslot(%idx) : (i64) -> !llvm.ptr
        %fl = func.call @pslock(%ps) : (!llvm.ptr) -> i64
        layout.store %id16, %ps, @ip6_ping::@id : i64, !llvm.ptr
        layout.store %seq16, %ps, @ip6_ping::@seq : i64, !llvm.ptr
        layout.store %data, %ps, @ip6_ping::@data : !llvm.ptr, !llvm.ptr
        layout.store %len, %ps, @ip6_ping::@len : i64, !llvm.ptr
        layout.store %c1, %ps, @ip6_ping::@status : i64, !llvm.ptr
        layout.store %c0, %ps, @ip6_ping::@rtime : i64, !llvm.ptr
        %pd = layout.addr %ps, @ip6_ping::@dst : !llvm.ptr
        llvm.call @ipa_copy(%pd, %dst) : (!llvm.ptr, !llvm.ptr) -> ()
        %pw = layout.addr %ps, @ip6_ping::@wait : !llvm.ptr
        llvm.call @wait_init(%pw) : (!llvm.ptr) -> ()
        func.call @psunlock(%ps, %fl) : (!llvm.ptr, i64) -> ()
      }
      %r2 = scf.if %has -> (i64) {
        %p = func.call @pslot(%idx) : (i64) -> !llvm.ptr
        %w = layout.addr %p, @ip6_ping::@wait : !llvm.ptr
        %ql = arith.addi %len, %c8 : i64
        %q = llvm.call @pkt_alloc_cap(%ql) : (i64) -> !llvm.ptr
        %hq = llvm.icmp "ne" %q, %null : !llvm.ptr
        %r3 = scf.if %hq -> (i64) {
          %d = llvm.call @pkt_frame(%q) : (!llvm.ptr) -> !llvm.ptr
          %n = func.call @icmp6_echo_build(%d, %id16, %seq16, %data, %len) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
          %u = llvm.call @pkt_put(%q, %n) : (!llvm.ptr, i64) -> !llvm.ptr
          %t0 = llvm.call @monotonic_ns() : () -> i64
          %e = func.call @ip6_output(%q, %null, %dst, %c58, %c2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
          %sent = arith.cmpi eq, %e, %c0 : i64
          %r4 = scf.if %sent -> (i64) {
            %dl = arith.addi %t0, %timeout : i64
            %woke = llvm.call @net_timed_wait(%w, %dl) : (!llvm.ptr, i64) -> i1
            %fl2 = func.call @pslock(%p) : (!llvm.ptr) -> i64
            %st = layout.load %p, @ip6_ping::@status : !llvm.ptr -> i64
            %dn = layout.load %p, @ip6_ping::@rtime : !llvm.ptr -> i64
            func.call @psunlock(%p, %fl2) : (!llvm.ptr, i64) -> ()
            %pending = arith.cmpi eq, %st, %c1 : i64
            %okr = arith.cmpi eq, %st, %c0 : i64
            %rtt = arith.subi %dn, %t0 : i64
            %res0 = arith.select %okr, %rtt, %st : i64
            %res = arith.select %pending, %etimedout, %res0 : i64
            scf.yield %res : i64
          } else {
            scf.yield %e : i64
          }
          scf.yield %r4 : i64
        } else {
          scf.yield %enobufs : i64
        }
        // Closed (a late reply no longer matches), then free for a claim.
        %fl3 = func.call @pslock(%p) : (!llvm.ptr) -> i64
        layout.store %c2, %p, @ip6_ping::@status : i64, !llvm.ptr
        %up = layout.addr %p, @ip6_ping::@used : !llvm.ptr
        llvm.store %c0, %up atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        func.call @psunlock(%p, %fl3) : (!llvm.ptr, i64) -> ()
        scf.yield %r3 : i64
      } else {
        scf.yield %ebusy : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %emsgsize : i64
    }
    return %r : i64
  }

  //===-- configuration -------------------------------------------------===//

  // The RFC 7217 secret key: the store's system object "ip6.secret"
  // (net/sysobj.mlir), created from rng on first boot; without a store (or
  // when it cannot be written) a random key for this boot, logged, so the
  // addresses are stable within the boot only.  The network starts next
  // to the store's mount (core/kernel.mlir system_start), which calls
  // this once both are done; @secret_wait then releases the ND task.
  func.func @ip6_secret_load() {
    %c0 = arith.constant 0 : i64
    %c10 = arith.constant 10 : i64
    %c32 = arith.constant 32 : i64
    %eagain = arith.constant -11 : i64
    %ms = arith.constant 1000000 : i64
    %tries = arith.constant 100 : i64
    %c1 = arith.constant 1 : i64
    %k = llvm.mlir.addressof @k_secret : !llvm.ptr
    %buf = llvm.mlir.addressof @secret : !llvm.ptr
    %r = llvm.call @sysobj_get(%k, %c10, %buf, %c32) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %r, %c32 : i64
    %true = arith.constant true
    %fresh = arith.xori %ok, %true : i1
    scf.if %fresh {
      llvm.call @rng_bytes(%buf, %c32) : (!llvm.ptr, i64) -> ()
      %nostore = arith.cmpi eq, %r, %eagain : i64
      // Absent or malformed: store a new key (a concurrent put answers
      // -EAGAIN; retried for 100 ms).
      %err = scf.if %nostore -> (i64) {
        scf.yield %r : i64
      } else {
        %res:2 = scf.while (%i = %c0, %e = %eagain) : (i64, i64) -> (i64, i64) {
          %busy = arith.cmpi eq, %e, %eagain : i64
          %more = arith.cmpi slt, %i, %tries : i64
          %go = arith.andi %busy, %more : i1
          scf.condition(%go) %i, %e : i64, i64
        } do {
        ^bb0(%i: i64, %e: i64):
          %pi = llvm.call @sysobj_put(%k, %c10, %buf, %c32) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          %again = arith.cmpi eq, %pi, %eagain : i64
          scf.if %again {
            %s = llvm.call @sleep_ns(%ms) : (i64) -> i1
          }
          %i1 = arith.addi %i, %c1 : i64
          scf.yield %i1, %pi : i64, i64
        }
        scf.yield %res#1 : i64
      }
      %bad = arith.cmpi slt, %err, %c0 : i64
      scf.if %bad {
        %m = llvm.mlir.addressof @msg_volatile : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %ne = arith.subi %c0, %err : i64
        llvm.call @putu64(%ne) : (i64) -> ()
        %nl = arith.constant 10 : i8
        llvm.call @putc(%nl) : (i8) -> ()
      }
    }
    %sw = llvm.mlir.addressof @secret_wait : !llvm.ptr
    work.wake %sw, %c1
    return
  }

  func.func @ip6_init() {
    %c1 = arith.constant 1 : i64
    %c20 = arith.constant 20 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %mac = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %c40 = arith.constant 40 : i64
    %c128 = arith.constant 128 : i64
    %c5 = arith.constant 5 : i64
    %m = llvm.call @seqtab_create(%c128, %c5) : (i64, i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %m, %null : !llvm.ptr
    scf.if %none {
      func.call @cnt(%c20) : (i64) -> ()
      %msg = llvm.mlir.addressof @msg_init : !llvm.ptr
      llvm.call @puts(%msg) : (!llvm.ptr) -> ()
    } else {
      %mi = llvm.ptrtoint %m : !llvm.ptr to i64
      %ng = llvm.mlir.addressof @ncache : !llvm.ptr
      func.call @gstore(%ng, %mi) : (!llvm.ptr, i64) -> ()
      %w = llvm.mlir.addressof @nd_wait : !llvm.ptr
      llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
      %rg = llvm.mlir.addressof @ready : !llvm.ptr
      func.call @gstore(%rg, %c1) : (!llvm.ptr, i64) -> ()
      %task = work.spawn @nd_task(%null) io
      %nt = llvm.icmp "eq" %task, %null : !llvm.ptr
      scf.if %nt {
        func.call @cnt(%c20) : (i64) -> ()
        %msg2 = llvm.mlir.addressof @msg_init : !llvm.ptr
        llvm.call @puts(%msg2) : (!llvm.ptr) -> ()
      }
    }
    return
  }
}
