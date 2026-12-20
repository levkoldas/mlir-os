// `net stat`: the network stack's counters, one line per layer, as
// "<layer>: <name>=<value> ...": Ethernet input (net_eth_stat), the packet
// pool (pkt_pool_stat), the virtio-net queue pairs (net_pairs,
// net_max_pairs, net_rss_entries and per pair net_pair_stat: frames
// received, transmitted and bytes waiting in the TX scheduler), ARP, the
// route table (route_stat: routes and Poptrie nodes / leaves / sub-tries),
// receive steering (steer_stat: handoffs, packets taken from handoff rings,
// flow-group moves, ring drops, mode 0 none / 1 RSS / 2 software, software
// steering on), DHCP,
// IPv6 (incl. ND / MLD), multicast membership (IGMP / MLD, mc_stat), TCP (tcp_stat and live connections from
// tcp_conn_count), the HTTP/3 server's QUIC endpoint (quic_ep_port,
// quic_ep_stat, and per shard quic_ep_shard_stat: connections, placed,
// datagrams processed and handed over, pinned CPU, polls, mailbox drops,
// CPU of the last poll), HTTP/3 server (h3_stat) and HTTP/3 client pool
// (h3_pool_stat).  IPv4, ICMPv4 and UDP are in `stats`.
// Each row walks a NUL-separated name table with one counter call per
// name (an indirect call through work.fn_addr): O(counters).
module {
  llvm.mlir.global internal constant @t_eth("eth: \00")
  llvm.mlir.global internal constant @n_eth("in=\00dropped=\00")
  llvm.mlir.global internal constant @t_pkt("pkt: \00")
  llvm.mlir.global internal constant @n_pkt("carved=\00free=\00")
  llvm.mlir.global internal constant @t_arp("arp: \00")
  llvm.mlir.global internal constant @t_route("route: \00")
  llvm.mlir.global internal constant @t_steer("steer: \00")
  llvm.mlir.global internal constant @n_steer("handoffs=\00handed_in=\00moves=\00drops=\00mode=\00rps_on=\00")
  llvm.mlir.global internal constant @n_route("routes=\00nodes=\00leaves=\00subtries=\00")
  llvm.mlir.global internal constant @n_arp("requests=\00replies=\00queued=\00unresolved_drops=\00malformed=\00")
  llvm.mlir.global internal constant @t_dhcp("dhcp: \00")
  llvm.mlir.global internal constant @n_dhcp("discovers=\00requests=\00acks=\00naks=\00renewals=\00expiries=\00state=\00")
  llvm.mlir.global internal constant @t_ip6("ip6: \00")
  llvm.mlir.global internal constant @n_ip6("rx=\00hdr_errors=\00not_ours=\00delivered=\00ext_discards=\00frags_rx=\00reassembled=\00tx=\00frags_tx=\00tx_errors=\00ns_sent=\00unresolved_drops=\00resolve_overflows=\00icmp_rx=\00icmp_bad=\00icmp_errors_sent=\00errors_suppressed=\00nd_invalid=\00ra_accepted=\00dad_duplicates=\00config_failures=\00echo_replies=\00mld_reports=\00mcast_not_joined=\00nud_probes=\00nud_unreachable=\00prefixes_expired=\00routers_expired=\00")
  llvm.mlir.global internal constant @t_mc("mcast: \00")
  llvm.mlir.global internal constant @n_mc("igmp_rx=\00igmp_bad=\00igmp_queries=\00mld_queries=\00igmpv3_reports=\00mldv2_reports=\00igmp_v1v2_reports=\00igmp_leaves=\00mldv1_reports=\00mldv1_dones=\00joins_refused=\00is_in=\00is_ex=\00to_in=\00to_ex=\00allow=\00block=\00suppressed=\00mac_filter_updates=\00mac_filter_failures=\00")
  llvm.mlir.global internal constant @t_tcp("tcp: \00")
  llvm.mlir.global internal constant @n_tcp("in=\00out=\00bad=\00rst_no_conn=\00retransmits=\00active_opens=\00passive_opens=\00resets_sent=\00challenge_acks=\00syn_drops=\00alloc_failures=\00tx_errors=\00established=\00timeouts=\00challenge_limited=\00syncookies_sent=\00syncookie_opens=\00")
  llvm.mlir.global internal constant @t_h3("h3: \00")
  llvm.mlir.global internal constant @n_h3("established=\00requests=\00errors=\00response_bytes=\00qpack_inserts_rx=\00qpack_refs_decoded=\00qpack_blocked=\00qpack_inserts_tx=\00qpack_refs_encoded=\00qpack_acks=\00too_early=\00goaway_sent=\00refused_after_goaway=\00")
  llvm.mlir.global internal constant @t_h3_pool("h3_pool: \00")
  llvm.mlir.global internal constant @n_h3_pool("opened=\00reused=\00pooled=\00retried=\00")
  llvm.mlir.global internal constant @t_quic("quic: port=\00")
  llvm.mlir.global internal constant @n_quic("rx=\00tx=\00dropped=\00conns=\00version_neg=\00retry_sent=\00retry_tokens_ok=\00new_tokens_ok=\00tokens_bad=\00resets_sent=\00resets_rx=\00zrtt_accepted=\00zrtt_rejected=\00peer_addr_changes=\00paths_validated=\00zrtt_rx=\00shards=\00")
  llvm.mlir.global internal constant @t_qshard("quic shard \00")
  llvm.mlir.global internal constant @n_qshard("conns=\00placed=\00dgrams=\00handed=\00cpu=\00polls=\00mbox_drops=\00last_cpu=\00")
  llvm.mlir.global internal constant @t_pair("pair \00")
  llvm.mlir.global internal constant @n_pair("rx=\00tx=\00backlog=\00")
  llvm.mlir.global internal constant @t_pairs("pairs: active=\00")
  llvm.mlir.global internal constant @s_max(" max=\00")
  llvm.mlir.global internal constant @s_rss(" rss_entries=\00")
  llvm.mlir.global internal constant @s_conns(" conns=\00")
  llvm.mlir.global internal constant @s_colon(":\00")

  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @net_eth_stat(i64) -> i64
  llvm.func @pkt_pool_stat(i64) -> i64
  llvm.func @arp_stat(i64) -> i64
  llvm.func @route_stat(i64) -> i64
  llvm.func @steer_stat(i64) -> i64
  llvm.func @dhcp_stat(i64) -> i64
  llvm.func @ip6_stat(i64) -> i64
  llvm.func @mc_stat(i64) -> i64
  llvm.func @tcp_stat(i64) -> i64
  llvm.func @h3_stat(i64) -> i64
  llvm.func @h3_pool_stat(i64) -> i64

  llvm.func @net_pairs() -> i64
  llvm.func @net_max_pairs() -> i64
  llvm.func @net_rss_entries() -> i64
  llvm.func @net_pair_stat(i64, i64) -> i64
  llvm.func @tcp_conn_count() -> i64
  llvm.func @h3_endpoint() -> !llvm.ptr
  llvm.func @quic_ep_port(!llvm.ptr) -> i64
  llvm.func @quic_ep_stat(!llvm.ptr, i64) -> i64
  llvm.func @quic_ep_shard_stat(!llvm.ptr, i64, i64) -> i64
  llvm.func @sh_puti(!llvm.ptr, i64) -> i64

  // "quic shard <i>: conns=... last_cpu=...\n" for every shard of ep.
  func.func private @shard_rows(%ctx: !llvm.ptr, %ep: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c8 = arith.constant 8 : i64
    %sp = arith.constant 32 : i8
    %n = llvm.call @quic_ep_stat(%ep, %c16) : (!llvm.ptr, i64) -> i64
    %title = llvm.mlir.addressof @t_qshard : !llvm.ptr
    %names = llvm.mlir.addressof @n_qshard : !llvm.ptr
    %colon = llvm.mlir.addressof @s_colon : !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %a = llvm.call @sh_puts(%ctx, %title) : (!llvm.ptr, !llvm.ptr) -> i64
      %b = llvm.call @sh_putu(%ctx, %i) : (!llvm.ptr, i64) -> i64
      %d = llvm.call @sh_puts(%ctx, %colon) : (!llvm.ptr, !llvm.ptr) -> i64
      %end = scf.for %k = %c0 to %c8 step %c1 iter_args(%p = %names) -> (!llvm.ptr) : i64 {
        %s = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
        %w = llvm.call @sh_puts(%ctx, %p) : (!llvm.ptr, !llvm.ptr) -> i64
        %v = llvm.call @quic_ep_shard_stat(%ep, %i, %k) : (!llvm.ptr, i64, i64) -> i64
        %u = llvm.call @sh_puti(%ctx, %v) : (!llvm.ptr, i64) -> i64
        %l = llvm.call @strlen(%p) : (!llvm.ptr) -> i64
        %l1 = arith.addi %l, %c1 : i64
        %q = llvm.getelementptr %p[%l1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        scf.yield %q : !llvm.ptr
      }
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func private @nl(%ctx: !llvm.ptr) {
    %c = arith.constant 10 : i8
    %r = llvm.call @sh_putc(%ctx, %c) : (!llvm.ptr, i8) -> i64
    return
  }

  // " name=value" for the n names of the NUL-separated table, the value of
  // entry i from val(ctx2, i) below; returns nothing, prints no newline.
  func.func private @fields(%ctx: !llvm.ptr, %names: !llvm.ptr, %n: i64, %fn: !llvm.ptr, %ep: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sp = arith.constant 32 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %byep = llvm.icmp "ne" %ep, %null : !llvm.ptr
    %end = scf.for %i = %c0 to %n step %c1 iter_args(%p = %names) -> (!llvm.ptr) : i64 {
      %first = arith.cmpi eq, %i, %c0 : i64
      scf.if %first {
      } else {
        %s = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
      }
      %w = llvm.call @sh_puts(%ctx, %p) : (!llvm.ptr, !llvm.ptr) -> i64
      %v = scf.if %byep -> (i64) {
        %x = llvm.call %fn(%ep, %i) : !llvm.ptr, (!llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        %x = llvm.call %fn(%i) : !llvm.ptr, (i64) -> i64
        scf.yield %x : i64
      }
      %u = llvm.call @sh_putu(%ctx, %v) : (!llvm.ptr, i64) -> i64
      %l = llvm.call @strlen(%p) : (!llvm.ptr) -> i64
      %l1 = arith.addi %l, %c1 : i64
      %q = llvm.getelementptr %p[%l1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.yield %q : !llvm.ptr
    }
    return
  }

  // "<title><name>=<fn(0)> <name>=<fn(1)> ...\n" for fn(k) -> i64.
  func.func private @row(%ctx: !llvm.ptr, %title: !llvm.ptr, %names: !llvm.ptr, %n: i64, %fn: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %w = llvm.call @sh_puts(%ctx, %title) : (!llvm.ptr, !llvm.ptr) -> i64
    func.call @fields(%ctx, %names, %n, %fn, %null) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return
  }

  func.func @net_cmd_stat(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %f_eth = work.fn_addr @net_eth_stat
    %t_eth = llvm.mlir.addressof @t_eth : !llvm.ptr
    %n_eth = llvm.mlir.addressof @n_eth : !llvm.ptr
    %k_eth = arith.constant 2 : i64
    func.call @row(%ctx, %t_eth, %n_eth, %k_eth, %f_eth) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    %f_pkt = work.fn_addr @pkt_pool_stat
    %t_pkt = llvm.mlir.addressof @t_pkt : !llvm.ptr
    %n_pkt = llvm.mlir.addressof @n_pkt : !llvm.ptr
    %k_pkt = arith.constant 2 : i64
    func.call @row(%ctx, %t_pkt, %n_pkt, %k_pkt, %f_pkt) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    // Queue pairs.
    %np = llvm.call @net_pairs() : () -> i64
    %mp = llvm.call @net_max_pairs() : () -> i64
    %re = llvm.call @net_rss_entries() : () -> i64
    %tp = llvm.mlir.addressof @t_pairs : !llvm.ptr
    %w0 = llvm.call @sh_puts(%ctx, %tp) : (!llvm.ptr, !llvm.ptr) -> i64
    %u0 = llvm.call @sh_putu(%ctx, %np) : (!llvm.ptr, i64) -> i64
    %smax = llvm.mlir.addressof @s_max : !llvm.ptr
    %w1 = llvm.call @sh_puts(%ctx, %smax) : (!llvm.ptr, !llvm.ptr) -> i64
    %u1 = llvm.call @sh_putu(%ctx, %mp) : (!llvm.ptr, i64) -> i64
    %srss = llvm.mlir.addressof @s_rss : !llvm.ptr
    %w2 = llvm.call @sh_puts(%ctx, %srss) : (!llvm.ptr, !llvm.ptr) -> i64
    %u2 = llvm.call @sh_putu(%ctx, %re) : (!llvm.ptr, i64) -> i64
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    %tpair = llvm.mlir.addressof @t_pair : !llvm.ptr
    %npair = llvm.mlir.addressof @n_pair : !llvm.ptr
    %scolon = llvm.mlir.addressof @s_colon : !llvm.ptr
    %sp = arith.constant 32 : i8
    %c3 = arith.constant 3 : i64
    scf.for %k = %c0 to %np step %c1 : i64 {
      %a = llvm.call @sh_puts(%ctx, %tpair) : (!llvm.ptr, !llvm.ptr) -> i64
      %b = llvm.call @sh_putu(%ctx, %k) : (!llvm.ptr, i64) -> i64
      %c = llvm.call @sh_puts(%ctx, %scolon) : (!llvm.ptr, !llvm.ptr) -> i64
      %end = scf.for %kind = %c0 to %c3 step %c1 iter_args(%p = %npair) -> (!llvm.ptr) : i64 {
        %s = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
        %w = llvm.call @sh_puts(%ctx, %p) : (!llvm.ptr, !llvm.ptr) -> i64
        %v = llvm.call @net_pair_stat(%k, %kind) : (i64, i64) -> i64
        %u = llvm.call @sh_putu(%ctx, %v) : (!llvm.ptr, i64) -> i64
        %l = llvm.call @strlen(%p) : (!llvm.ptr) -> i64
        %l1 = arith.addi %l, %c1 : i64
        %q = llvm.getelementptr %p[%l1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        scf.yield %q : !llvm.ptr
      }
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    %f_arp = work.fn_addr @arp_stat
    %t_arp = llvm.mlir.addressof @t_arp : !llvm.ptr
    %n_arp = llvm.mlir.addressof @n_arp : !llvm.ptr
    %k_arp = arith.constant 5 : i64
    func.call @row(%ctx, %t_arp, %n_arp, %k_arp, %f_arp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    %f_route = work.fn_addr @route_stat
    %t_route = llvm.mlir.addressof @t_route : !llvm.ptr
    %n_route = llvm.mlir.addressof @n_route : !llvm.ptr
    %k_route = arith.constant 4 : i64
    func.call @row(%ctx, %t_route, %n_route, %k_route, %f_route) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    %f_steer = work.fn_addr @steer_stat
    %t_steer = llvm.mlir.addressof @t_steer : !llvm.ptr
    %n_steer = llvm.mlir.addressof @n_steer : !llvm.ptr
    %k_steer = arith.constant 6 : i64
    func.call @row(%ctx, %t_steer, %n_steer, %k_steer, %f_steer) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    %f_dhcp = work.fn_addr @dhcp_stat
    %t_dhcp = llvm.mlir.addressof @t_dhcp : !llvm.ptr
    %n_dhcp = llvm.mlir.addressof @n_dhcp : !llvm.ptr
    %k_dhcp = arith.constant 7 : i64
    func.call @row(%ctx, %t_dhcp, %n_dhcp, %k_dhcp, %f_dhcp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    %f_ip6 = work.fn_addr @ip6_stat
    %t_ip6 = llvm.mlir.addressof @t_ip6 : !llvm.ptr
    %n_ip6 = llvm.mlir.addressof @n_ip6 : !llvm.ptr
    %k_ip6 = arith.constant 28 : i64
    func.call @row(%ctx, %t_ip6, %n_ip6, %k_ip6, %f_ip6) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    %f_mc = work.fn_addr @mc_stat
    %t_mc = llvm.mlir.addressof @t_mc : !llvm.ptr
    %n_mc = llvm.mlir.addressof @n_mc : !llvm.ptr
    %k_mc = arith.constant 20 : i64
    func.call @row(%ctx, %t_mc, %n_mc, %k_mc, %f_mc) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    // TCP, with the live connection count.
    %f_tcp = work.fn_addr @tcp_stat
    %t_tcp = llvm.mlir.addressof @t_tcp : !llvm.ptr
    %n_tcp = llvm.mlir.addressof @n_tcp : !llvm.ptr
    %k_tcp = arith.constant 17 : i64
    %ttcp = llvm.mlir.addressof @t_tcp : !llvm.ptr
    %wt = llvm.call @sh_puts(%ctx, %ttcp) : (!llvm.ptr, !llvm.ptr) -> i64
    func.call @fields(%ctx, %n_tcp, %k_tcp, %f_tcp, %null) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
    %sconns = llvm.mlir.addressof @s_conns : !llvm.ptr
    %wc = llvm.call @sh_puts(%ctx, %sconns) : (!llvm.ptr, !llvm.ptr) -> i64
    %cc = llvm.call @tcp_conn_count() : () -> i64
    %uc = llvm.call @sh_putu(%ctx, %cc) : (!llvm.ptr, i64) -> i64
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    // The HTTP/3 server's QUIC endpoint (none before h3_start).
    %ep = llvm.call @h3_endpoint() : () -> !llvm.ptr
    %have = llvm.icmp "ne" %ep, %null : !llvm.ptr
    scf.if %have {
      %tq = llvm.mlir.addressof @t_quic : !llvm.ptr
      %nq = llvm.mlir.addressof @n_quic : !llvm.ptr
      %kq = arith.constant 17 : i64
      %fq = work.fn_addr @quic_ep_stat
      %a = llvm.call @sh_puts(%ctx, %tq) : (!llvm.ptr, !llvm.ptr) -> i64
      %port = llvm.call @quic_ep_port(%ep) : (!llvm.ptr) -> i64
      %b = llvm.call @sh_putu(%ctx, %port) : (!llvm.ptr, i64) -> i64
      %s = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
      func.call @fields(%ctx, %nq, %kq, %fq, %ep) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      func.call @shard_rows(%ctx, %ep) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    %f_h3 = work.fn_addr @h3_stat
    %t_h3 = llvm.mlir.addressof @t_h3 : !llvm.ptr
    %n_h3 = llvm.mlir.addressof @n_h3 : !llvm.ptr
    %k_h3 = arith.constant 13 : i64
    func.call @row(%ctx, %t_h3, %n_h3, %k_h3, %f_h3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    %f_h3_pool = work.fn_addr @h3_pool_stat
    %t_h3_pool = llvm.mlir.addressof @t_h3_pool : !llvm.ptr
    %n_h3_pool = llvm.mlir.addressof @n_h3_pool : !llvm.ptr
    %k_h3_pool = arith.constant 4 : i64
    func.call @row(%ctx, %t_h3_pool, %n_h3_pool, %k_h3_pool, %f_h3_pool) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()

    return %c0 : i64
  }
}
