// `net`: interface state, configuration and probes from the shell.
//   net ip                       addresses, routes (lookup order), DNS
//                                servers, the DHCP lease, the IPv6 default
//                                router, DNS over TLS, the SNTP server and
//                                the multicast groups joined (mc_group_at:
//                                group, include / exclude, sources)
//   net ping <host|ip> [count]   ICMP echo (56 data bytes, 1 s apart, 1 s
//                                timeout); a name resolves through DNS (A,
//                                then AAAA); count 1..100, default 4
//   net dns <name>               AAAA and A lookups at once
//                                (dns_resolve_all, 3 s), every address
//   net dns --tls <ip> [port] [auth-name]
//                                DNS over TLS from now on (dns_set_tls, RFC
//                                7858; port 853 by default; with auth-name
//                                the strict profile, else opportunistic)
//   net dns --tls off            back to DNS over UDP / TCP
//   net dns --top                the most queried names and domains since
//                                boot (net/dnstop.mlir: Count-Min
//                                estimates over every suffix of each
//                                question): "dns top: <q> queries, <u>
//                                untracked", then "<estimate> <suffix>"
//                                by descending estimate
//   net http <host|ip> [path] [port]
//   net https [-v] [--ca <obj-id>] [--suite <hex>] [--group <hex>]
//             [--attime <unix-s>] <host|ip> [path] [port]
//                                GET (net/httpd.mlir http_get, a name
//                                connects with Happy Eyeballs; default path
//                                / and port 80 / 443); HTTPS verifies the
//                                server against the compiled-in trust store
//                                (or the --ca certificate alone) and the
//                                host as the certificate's name or IP
//                                address (a DNS name also as SNI); prints
//                                the body (at most 64 KiB); -v adds the
//                                negotiated suite, group, resumption and
//                                the server certificate's SHA-256
//   net cert                     the TLS server identity: SHA-256 of its
//                                ECDSA certificate in hex and base32, and
//                                the ECDSA and ML-DSA-65 certificates in
//                                PEM
//   net stat                     stack counters (apps/cmd_netstat.mlir)
//   net ntp | host | qos | trace | loss | wait
//                                configuration (apps/cmd_netcfg.mlir)
//   net nc ...                   TCP client (apps/cmd_nc.mlir)
//   net h3 ...                   HTTP/3 client pool and server
//                                (apps/cmd_h3.mlir)
//   net msg ...                  private messages (apps/cmd_msg.mlir)
//   net cc [name]                default congestion controller
//                                (apps/cmd_netcfg.mlir)
//   net join <group> <port> [seconds [source]]
//                                multicast listener (apps/cmd_netcfg.mlir)
//   net coal ...                 virtio-net notification coalescing
//                                (apps/cmd_netcoal.mlir)
// The usage line is @sh_usage_net, generated from guest/apps/commands.txt
// by `r0-gen mph`.  Subcommands are found by a linear scan of @subcmds
// (17 names).
// Addresses print in net/addrtext.mlir form; IPv4 prefixes in their /n form.
module {
  llvm.mlir.global external constant @sh_usage_net() : !llvm.array<0 x i8>
  // Subcommand names, in sh_cmd_net's case order.
  llvm.mlir.global internal constant @subcmds("ip\00ping\00dns\00http\00https\00cert\00stat\00ntp\00host\00qos\00trace\00loss\00nc\00h3\00msg\00wait\00cc\00join\00coal\00")
  llvm.mlir.global internal constant @s_tls("--tls\00")
  llvm.mlir.global internal constant @s_top("--top\00")
  llvm.mlir.global internal constant @m_top("dns top: \00")
  llvm.mlir.global internal constant @m_topq(" queries, \00")
  llvm.mlir.global internal constant @m_topu(" untracked\0A\00")
  llvm.mlir.global internal constant @s_v("-v\00")
  llvm.mlir.global internal constant @s_ca("--ca\00")
  llvm.mlir.global internal constant @s_suite("--suite\00")
  llvm.mlir.global internal constant @s_group("--group\00")
  llvm.mlir.global internal constant @s_attime("--attime\00")
  llvm.mlir.global internal constant @m_tls("tls: suite \00")
  llvm.mlir.global internal constant @m_group(" group \00")
  llvm.mlir.global internal constant @m_resumed(" resumed \00")
  llvm.mlir.global internal constant @m_certsha(" cert sha256 \00")
  llvm.mlir.global internal constant @m_b32("base32 \00")
  llvm.mlir.global internal constant @m_lease("dhcp lease: \00")
  llvm.mlir.global internal constant @m_lfrom(" from \00")
  llvm.mlir.global internal constant @m_for(" for \00")
  llvm.mlir.global internal constant @m_renew(" s, renew after \00")
  llvm.mlir.global internal constant @m_s(" s\0A\00")
  llvm.mlir.global internal constant @m_rtr6("ipv6 router: \00")
  llvm.mlir.global internal constant @m_ntpsrv("ntp: \00")
  llvm.mlir.global internal constant @m_port(" port \00")
  llvm.mlir.global internal constant @m_none("none\0A\00")
  llvm.mlir.global internal constant @s_off("off\00")
  llvm.mlir.global internal constant @e_https("net https\00")
  llvm.mlir.global internal constant @e_dns("net dns\00")
  llvm.mlir.global internal constant @e_dnstls("net dns --tls\00")
  llvm.mlir.global internal constant @e_cert("net cert\00")
  llvm.mlir.global internal constant @m_dot("dns over tls: \00")
  llvm.mlir.global internal constant @m_dotoff("dns over tls: off\0A\00")
  llvm.mlir.global internal constant @m_strict(" strict \00")
  llvm.mlir.global internal constant @m_opport(" opportunistic\00")
  llvm.mlir.global internal constant @m_sha("sha256 \00")
  llvm.mlir.global internal constant @hexdig("0123456789abcdef")
  llvm.mlir.global internal constant @s_slash("/\00")
  llvm.mlir.global internal constant @e_http("net http\00")
  llvm.mlir.global internal constant @e_ping("net ping\00")
  llvm.mlir.global internal constant @e_count("net ping: count\00")
  llvm.mlir.global internal constant @m_addrs("addresses:\0A\00")
  llvm.mlir.global internal constant @m_routes("routes:\0A\00")
  llvm.mlir.global internal constant @m_groups("multicast groups:\0A\00")
  llvm.mlir.global internal constant @m_exclude(" exclude\00")
  llvm.mlir.global internal constant @m_include(" include\00")
  llvm.mlir.global internal constant @m_dns("dns servers:\0A\00")
  llvm.mlir.global internal constant @m_indent("  \00")
  llvm.mlir.global internal constant @m_via(" via \00")
  llvm.mlir.global internal constant @m_onlink(" on-link\00")
  llvm.mlir.global internal constant @m_metric(" metric \00")
  llvm.mlir.global internal constant @m_a(" A \00")
  llvm.mlir.global internal constant @m_aaaa(" AAAA \00")
  llvm.mlir.global internal constant @m_ping("PING \00")
  llvm.mlir.global internal constant @m_pingdata("): 56 data bytes\0A\00")
  llvm.mlir.global internal constant @m_from("64 bytes from \00")
  llvm.mlir.global internal constant @m_seq(": seq=\00")
  llvm.mlir.global internal constant @m_time(" time=\00")
  llvm.mlir.global internal constant @m_ms(" ms\0A\00")
  llvm.mlir.global internal constant @m_seqonly("seq=\00")
  llvm.mlir.global internal constant @m_sent(" packets transmitted, \00")
  llvm.mlir.global internal constant @m_recv(" received\0A\00")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_arglen(!llvm.ptr, i64) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.func @sh_putfrac(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @sh_parse_u64(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_usage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_errname(i64) -> !llvm.ptr
  llvm.func @ipa_format(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @ipa_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @ipa_is4(!llvm.ptr) -> i1
  llvm.func @ipa_get4(!llvm.ptr) -> i64
  llvm.func @net_addr_at(i64, !llvm.ptr) -> i64
  llvm.func @route_at(i64, !llvm.ptr) -> i64
  llvm.func @net_dns(i64, !llvm.ptr) -> i64
  llvm.func @dns_resolve(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @dns_resolve_all(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @dns_set_tls(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @tls_config_new(i64) -> !llvm.ptr
  llvm.func @tls_config_free(!llvm.ptr)
  llvm.func @tls_config_set_server_name(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @tls_identity_pem(!llvm.ptr, i64) -> i64
  llvm.func @tls_identity_fingerprint(!llvm.ptr) -> i64
  llvm.func @icmp4_ping(i64, i64, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @icmp6_ping(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @rng_u64() -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @http_get(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @sh_puthex(!llvm.ptr, i64) -> i64
  llvm.func @b32_encode(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @b64_decode(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @x509_anchor_from_der(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @tls_config_set_trust(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @tls_config_set_suites(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @tls_config_set_groups(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @tls_config_set_time(!llvm.ptr, i64)
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @dhcp_lease(!llvm.ptr) -> i64
  llvm.func @ip6_router_global(!llvm.ptr) -> i64
  llvm.func @dns_get_tls(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @dnstop_snapshot(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @net_ntp(!llvm.ptr) -> i64
  llvm.func @net_cmd_stat(!llvm.ptr) -> i64
  llvm.func @net_cmd_ntp(!llvm.ptr) -> i64
  llvm.func @net_cmd_host(!llvm.ptr) -> i64
  llvm.func @net_cmd_qos(!llvm.ptr) -> i64
  llvm.func @net_cmd_coal(!llvm.ptr) -> i64
  llvm.func @net_cmd_trace(!llvm.ptr) -> i64
  llvm.func @net_cmd_loss(!llvm.ptr) -> i64
  llvm.func @net_cmd_nc(!llvm.ptr) -> i64
  llvm.func @net_cmd_h3(!llvm.ptr) -> i64
  llvm.func @net_cmd_msg(!llvm.ptr) -> i64
  llvm.func @net_cmd_wait(!llvm.ptr) -> i64
  llvm.func @net_cmd_cc(!llvm.ptr) -> i64
  llvm.func @net_cmd_join(!llvm.ptr) -> i64
  llvm.func @mc_group_at(i64, !llvm.ptr) -> i64

  func.func private @sh_arg_u64(!llvm.ptr, i64) -> (i64, i64)
  func.func private @str(%ctx: !llvm.ptr, %s: !llvm.ptr) {
    %r = llvm.call @sh_puts(%ctx, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    return
  }
  func.func private @nl(%ctx: !llvm.ptr) {
    %c = arith.constant 10 : i8
    %r = llvm.call @sh_putc(%ctx, %c) : (!llvm.ptr, i8) -> i64
    return
  }
  func.func private @addr(%ctx: !llvm.ptr, %a: !llvm.ptr) {
    %c64 = arith.constant 64 : i64
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %n = llvm.call @ipa_format(%a, %buf, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %w = llvm.call @sh_write(%ctx, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return
  }
  // a/plen with an IPv4 prefix shown without the 96 mapped bits.
  func.func private @prefix(%ctx: !llvm.ptr, %a: !llvm.ptr, %plen: i64) {
    %c96 = arith.constant 96 : i64
    %slash = arith.constant 47 : i8
    func.call @addr(%ctx, %a) : (!llvm.ptr, !llvm.ptr) -> ()
    %v4 = llvm.call @ipa_is4(%a) : (!llvm.ptr) -> i1
    %p4 = arith.subi %plen, %c96 : i64
    %p = arith.select %v4, %p4, %plen : i64
    %s = llvm.call @sh_putc(%ctx, %slash) : (!llvm.ptr, i8) -> i64
    %u = llvm.call @sh_putu(%ctx, %p) : (!llvm.ptr, i64) -> i64
    return
  }
  func.func private @usage(%ctx: !llvm.ptr) -> i64 {
    %u = llvm.mlir.addressof @sh_usage_net : !llvm.ptr
    %r = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  //===-- net ip ------------------------------------------------------------===//

  func.func private @do_ip(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    // One @route_entry (route_at); also holds an address.  An i64 array
    // keeps its fields aligned.
    %esz = layout.size @route_entry
    %nw = arith.divui %esz, %c8 : i64
    %a = llvm.alloca %nw x i64 : (i64) -> !llvm.ptr
    %ind = llvm.mlir.addressof @m_indent : !llvm.ptr
    %h1 = llvm.mlir.addressof @m_addrs : !llvm.ptr
    func.call @str(%ctx, %h1) : (!llvm.ptr, !llvm.ptr) -> ()
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %pl = llvm.call @net_addr_at(%i, %a) : (i64, !llvm.ptr) -> i64
      %used = arith.cmpi sge, %pl, %c0 : i64
      scf.if %used {
        func.call @str(%ctx, %ind) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @prefix(%ctx, %a, %pl) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
      }
    }
    %h2 = llvm.mlir.addressof @m_routes : !llvm.ptr
    func.call @str(%ctx, %h2) : (!llvm.ptr, !llvm.ptr) -> ()
    // route_at fills the @route_entry fields before its padding.
    %n = scf.while (%i = %c0) : (i64) -> i64 {
      %r = llvm.call @route_at(%i, %a) : (i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %r, %c0 : i64
      scf.condition(%ok) %i : i64
    } do {
    ^bb0(%i2: i64):
      %pl = layout.load %a, @route_entry::@plen : !llvm.ptr -> i64
      %metric = layout.load %a, @route_entry::@metric : !llvm.ptr -> i64
      %hasgw = layout.load %a, @route_entry::@has_gw : !llvm.ptr -> i64
      func.call @str(%ctx, %ind) : (!llvm.ptr, !llvm.ptr) -> ()
      %dst = layout.addr %a, @route_entry::@dst : !llvm.ptr
      func.call @prefix(%ctx, %dst, %pl) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %gw = arith.cmpi ne, %hasgw, %c0 : i64
      scf.if %gw {
        %v = llvm.mlir.addressof @m_via : !llvm.ptr
        func.call @str(%ctx, %v) : (!llvm.ptr, !llvm.ptr) -> ()
        %g16 = layout.addr %a, @route_entry::@gw : !llvm.ptr
        func.call @addr(%ctx, %g16) : (!llvm.ptr, !llvm.ptr) -> ()
      } else {
        %o = llvm.mlir.addressof @m_onlink : !llvm.ptr
        func.call @str(%ctx, %o) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %m = llvm.mlir.addressof @m_metric : !llvm.ptr
      func.call @str(%ctx, %m) : (!llvm.ptr, !llvm.ptr) -> ()
      %u = llvm.call @sh_putu(%ctx, %metric) : (!llvm.ptr, i64) -> i64
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      %i3 = arith.addi %i2, %c1 : i64
      scf.yield %i3 : i64
    }
    %h3 = llvm.mlir.addressof @m_dns : !llvm.ptr
    func.call @str(%ctx, %h3) : (!llvm.ptr, !llvm.ptr) -> ()
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      %r = llvm.call @net_dns(%i, %a) : (i64, !llvm.ptr) -> i64
      %used = arith.cmpi sgt, %r, %c0 : i64
      scf.if %used {
        func.call @str(%ctx, %ind) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @addr(%ctx, %a) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
      }
    }
    // DHCP lease (dhcp_lease: host-order IPv4 fields, seconds).
    %lsz = layout.size @dhcp_lease
    %lease = llvm.alloca %lsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %le = llvm.call @dhcp_lease(%lease) : (!llvm.ptr) -> i64
    %hasl = arith.cmpi eq, %le, %c0 : i64
    scf.if %hasl {
      %ml = llvm.mlir.addressof @m_lease : !llvm.ptr
      func.call @str(%ctx, %ml) : (!llvm.ptr, !llvm.ptr) -> ()
      %ya = layout.load %lease, @dhcp_lease::@addr : !llvm.ptr -> i64
      llvm.call @ipa_set4(%a, %ya) : (!llvm.ptr, i64) -> ()
      func.call @addr(%ctx, %a) : (!llvm.ptr, !llvm.ptr) -> ()
      %mf = llvm.mlir.addressof @m_lfrom : !llvm.ptr
      func.call @str(%ctx, %mf) : (!llvm.ptr, !llvm.ptr) -> ()
      %sv = layout.load %lease, @dhcp_lease::@server : !llvm.ptr -> i64
      llvm.call @ipa_set4(%a, %sv) : (!llvm.ptr, i64) -> ()
      func.call @addr(%ctx, %a) : (!llvm.ptr, !llvm.ptr) -> ()
      %mfor = llvm.mlir.addressof @m_for : !llvm.ptr
      func.call @str(%ctx, %mfor) : (!llvm.ptr, !llvm.ptr) -> ()
      %lt = layout.load %lease, @dhcp_lease::@lease : !llvm.ptr -> i64
      %u1 = llvm.call @sh_putu(%ctx, %lt) : (!llvm.ptr, i64) -> i64
      %mrn = llvm.mlir.addressof @m_renew : !llvm.ptr
      func.call @str(%ctx, %mrn) : (!llvm.ptr, !llvm.ptr) -> ()
      %t1 = layout.load %lease, @dhcp_lease::@t1 : !llvm.ptr -> i64
      %u2 = llvm.call @sh_putu(%ctx, %t1) : (!llvm.ptr, i64) -> i64
      %ms = llvm.mlir.addressof @m_s : !llvm.ptr
      func.call @str(%ctx, %ms) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    // IPv6 default router's global address (ip6_router_global).
    %r6 = llvm.call @ip6_router_global(%a) : (!llvm.ptr) -> i64
    %has6 = arith.cmpi eq, %r6, %c0 : i64
    scf.if %has6 {
      %m6 = llvm.mlir.addressof @m_rtr6 : !llvm.ptr
      func.call @str(%ctx, %m6) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @addr(%ctx, %a) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    // DNS over TLS (dns_get_tls).
    %dport = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %mode = llvm.call @dns_get_tls(%a, %dport) : (!llvm.ptr, !llvm.ptr) -> i64
    %dot = arith.cmpi sgt, %mode, %c0 : i64
    scf.if %dot {
      %md = llvm.mlir.addressof @m_dot : !llvm.ptr
      func.call @str(%ctx, %md) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @addr(%ctx, %a) : (!llvm.ptr, !llvm.ptr) -> ()
      %mp = llvm.mlir.addressof @m_port : !llvm.ptr
      func.call @str(%ctx, %mp) : (!llvm.ptr, !llvm.ptr) -> ()
      %dp = llvm.load %dport : !llvm.ptr -> i64
      %u = llvm.call @sh_putu(%ctx, %dp) : (!llvm.ptr, i64) -> i64
      %c2m = arith.constant 2 : i64
      %strict = arith.cmpi eq, %mode, %c2m : i64
      %mst = llvm.mlir.addressof @m_strict : !llvm.ptr
      %mop = llvm.mlir.addressof @m_opport : !llvm.ptr
      %lab = arith.select %strict, %mst, %mop : !llvm.ptr
      func.call @str(%ctx, %lab) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    // The SNTP server in effect (net_ntp: configured, else DHCP's).
    %mn = llvm.mlir.addressof @m_ntpsrv : !llvm.ptr
    func.call @str(%ctx, %mn) : (!llvm.ptr, !llvm.ptr) -> ()
    %np = llvm.call @net_ntp(%a) : (!llvm.ptr) -> i64
    %hasn = arith.cmpi sgt, %np, %c0 : i64
    scf.if %hasn {
      func.call @addr(%ctx, %a) : (!llvm.ptr, !llvm.ptr) -> ()
      %mp = llvm.mlir.addressof @m_port : !llvm.ptr
      func.call @str(%ctx, %mp) : (!llvm.ptr, !llvm.ptr) -> ()
      %u = llvm.call @sh_putu(%ctx, %np) : (!llvm.ptr, i64) -> i64
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    } else {
      %mnone = llvm.mlir.addressof @m_none : !llvm.ptr
      func.call @str(%ctx, %mnone) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    func.call @groups(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  // Multicast groups joined (mc_group_at over the MC_GROUPS slots):
  // "  <group> exclude" or "  <group> include <source> ...".
  func.func private @groups(%ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %c8 = arith.constant 8 : i64
    %sp = arith.constant 32 : i8
    %isz = layout.size @mc_info
    %nw = arith.divui %isz, %c8 : i64
    %info = llvm.alloca %nw x i64 : (i64) -> !llvm.ptr
    %ind = llvm.mlir.addressof @m_indent : !llvm.ptr
    %h = llvm.mlir.addressof @m_groups : !llvm.ptr
    func.call @str(%ctx, %h) : (!llvm.ptr, !llvm.ptr) -> ()
    %ng = layout.constant @MC_GROUPS
    scf.for %i2 = %c0 to %ng step %c1 : i64 {
      %r = llvm.call @mc_group_at(%i2, %info) : (i64, !llvm.ptr) -> i64
      %live = arith.cmpi sgt, %r, %c0 : i64
      scf.if %live {
        func.call @str(%ctx, %ind) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @addr(%ctx, %info) : (!llvm.ptr, !llvm.ptr) -> ()
        %ex = arith.cmpi eq, %r, %c2 : i64
        %mx = llvm.mlir.addressof @m_exclude : !llvm.ptr
        %mi = llvm.mlir.addressof @m_include : !llvm.ptr
        %lab = arith.select %ex, %mx, %mi : !llvm.ptr
        func.call @str(%ctx, %lab) : (!llvm.ptr, !llvm.ptr) -> ()
        %ns = layout.load %info, @mc_info::@nsrc : !llvm.ptr -> i64
        %srcs = layout.addr %info, @mc_info::@src : !llvm.ptr
        scf.for %k = %c0 to %ns step %c1 : i64 {
          %o = arith.muli %k, %c16 : i64
          %a = llvm.getelementptr %srcs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %w = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
          func.call @addr(%ctx, %a) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  //===-- net dns -------------------------------------------------------------===//


  // net dns <name>: AAAA and A at once (dns_resolve_all, 3 s), one line
  // per address, IPv6 first.
  func.func private @do_dns(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %max = arith.constant 16 : i64
    %timeout = arith.constant 3000000000 : i64
    %name = llvm.call @sh_arg(%ctx, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %len = llvm.call @sh_arglen(%ctx, %c2) : (!llvm.ptr, i64) -> i64
    %bytes = arith.muli %max, %c16 : i64
    %out = llvm.alloca %bytes x i8 : (i64) -> !llvm.ptr
    %n = llvm.call @dns_resolve_all(%name, %len, %c3, %out, %max, %timeout) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %ok = arith.cmpi sgt, %n, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %la = llvm.mlir.addressof @m_a : !llvm.ptr
      %l6 = llvm.mlir.addressof @m_aaaa : !llvm.ptr
      scf.for %i = %c0 to %n step %c1 : i64 {
        %o = arith.muli %i, %c16 : i64
        %a = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %w = llvm.call @sh_write(%ctx, %name, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %v4 = llvm.call @ipa_is4(%a) : (!llvm.ptr) -> i1
        %lab = arith.select %v4, %la, %l6 : !llvm.ptr
        func.call @str(%ctx, %lab) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @addr(%ctx, %a) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
      }
      scf.yield %c0 : i64
    } else {
      %m = llvm.mlir.addressof @e_dns : !llvm.ptr
      %f = llvm.call @sh_fail(%ctx, %m, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    }
    return %r : i64
  }

  // net dns --top: dnstop_snapshot, one line per candidate.  O(DNSTOP_K).
  func.func private @do_dns_top(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %sp = arith.constant 32 : i8
    %k = layout.constant @DNSTOP_K
    %csz = layout.size @dnstop_cand
    %bytes = arith.muli %k, %csz : i64
    %out = llvm.alloca %bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tot = llvm.alloca %c2 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %n = llvm.call @dnstop_snapshot(%out, %tot) : (!llvm.ptr, !llvm.ptr) -> i64
    %q = llvm.load %tot : !llvm.ptr -> i64
    %up = llvm.getelementptr %tot[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %u = llvm.load %up : !llvm.ptr -> i64
    %h0 = llvm.mlir.addressof @m_top : !llvm.ptr
    func.call @str(%ctx, %h0) : (!llvm.ptr, !llvm.ptr) -> ()
    %x0 = llvm.call @sh_putu(%ctx, %q) : (!llvm.ptr, i64) -> i64
    %h1 = llvm.mlir.addressof @m_topq : !llvm.ptr
    func.call @str(%ctx, %h1) : (!llvm.ptr, !llvm.ptr) -> ()
    %x1 = llvm.call @sh_putu(%ctx, %u) : (!llvm.ptr, i64) -> i64
    %h2 = llvm.mlir.addressof @m_topu : !llvm.ptr
    func.call @str(%ctx, %h2) : (!llvm.ptr, !llvm.ptr) -> ()
    scf.for %i = %c0 to %n step %c1 : i64 {
      %o = arith.muli %i, %csz : i64
      %c = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %e = layout.load %c, @dnstop_cand::@est : !llvm.ptr -> i64
      %len = layout.load %c, @dnstop_cand::@len : !llvm.ptr -> i64
      %nm = layout.addr %c, @dnstop_cand::@name : !llvm.ptr
      %x2 = llvm.call @sh_putu(%ctx, %e) : (!llvm.ptr, i64) -> i64
      %x3 = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
      %x4 = llvm.call @sh_write(%ctx, %nm, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    return %c0 : i64
  }

  // net dns --tls <ip> [port] [auth-name] | --tls off: DNS over TLS
  // (dns_set_tls; port 853 by default, strict profile with auth-name).
  func.func private @do_dns_tls(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c16 = arith.constant 16 : i64
    %c853 = arith.constant 853 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %soff = llvm.mlir.addressof @s_off : !llvm.ptr
    %isoff = llvm.call @sh_arg_is(%ctx, %c3, %soff) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %m = llvm.mlir.addressof @e_dnstls : !llvm.ptr
    %r = scf.if %isoff -> (i64) {
      %x = llvm.call @dns_set_tls(%z, %c0, %z, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %mo = llvm.mlir.addressof @m_dotoff : !llvm.ptr
      func.call @str(%ctx, %mo) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %a = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
      %ip = llvm.call @sh_arg(%ctx, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
      %ipl = llvm.call @sh_arglen(%ctx, %c3) : (!llvm.ptr, i64) -> i64
      %pe = llvm.call @ipa_parse(%ip, %ipl, %a) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %portp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      llvm.store %c853, %portp : i64, !llvm.ptr
      // Argument 4 is the port when it parses as a number, else the name.
      %has4 = arith.cmpi uge, %argc, %c5 : i64
      %pnum = scf.if %has4 -> (i1) {
        %pa = llvm.call @sh_arg(%ctx, %c4) : (!llvm.ptr, i64) -> !llvm.ptr
        %pl = llvm.call @sh_arglen(%ctx, %c4) : (!llvm.ptr, i64) -> i64
        %e = llvm.call @sh_parse_u64(%pa, %pl, %portp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %isnum = arith.cmpi eq, %e, %c0 : i64
        scf.if %isnum {
        } else {
          llvm.store %c853, %portp : i64, !llvm.ptr
        }
        scf.yield %isnum : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %ni0 = arith.constant 4 : i64
      %ni1 = arith.constant 5 : i64
      %nidx = arith.select %pnum, %ni1, %ni0 : i64
      %hasname = arith.cmpi ugt, %argc, %nidx : i64
      %nm = scf.if %hasname -> (!llvm.ptr) {
        %x = llvm.call @sh_arg(%ctx, %nidx) : (!llvm.ptr, i64) -> !llvm.ptr
        scf.yield %x : !llvm.ptr
      } else {
        scf.yield %z : !llvm.ptr
      }
      %nl0 = scf.if %hasname -> (i64) {
        %x = llvm.call @sh_arglen(%ctx, %nidx) : (!llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      %port = llvm.load %portp : !llvm.ptr -> i64
      %ipbad = arith.cmpi ne, %pe, %c0 : i64
      %r2 = scf.if %ipbad -> (i64) {
        %f = llvm.call @sh_fail(%ctx, %m, %einval) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %s = llvm.call @dns_set_tls(%a, %port, %nm, %nl0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %sbad = arith.cmpi slt, %s, %c0 : i64
        %r3 = scf.if %sbad -> (i64) {
          %f = llvm.call @sh_fail(%ctx, %m, %s) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %f : i64
        } else {
          %ms = llvm.mlir.addressof @m_dot : !llvm.ptr
          func.call @str(%ctx, %ms) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @addr(%ctx, %a) : (!llvm.ptr, !llvm.ptr) -> ()
          %colon = arith.constant 32 : i8
          %x0 = llvm.call @sh_putc(%ctx, %colon) : (!llvm.ptr, i8) -> i64
          %u = llvm.call @sh_putu(%ctx, %port) : (!llvm.ptr, i64) -> i64
          scf.if %hasname {
            %mst = llvm.mlir.addressof @m_strict : !llvm.ptr
            func.call @str(%ctx, %mst) : (!llvm.ptr, !llvm.ptr) -> ()
            %w = llvm.call @sh_write(%ctx, %nm, %nl0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          } else {
            %mop = llvm.mlir.addressof @m_opport : !llvm.ptr
            func.call @str(%ctx, %mop) : (!llvm.ptr, !llvm.ptr) -> ()
          }
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
          scf.yield %c0 : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  //===-- net ping -------------------------------------------------------------===//

  // Target address: a literal, else DNS A then AAAA.  0 or an error.
  func.func private @target(%name: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c28 = arith.constant 28 : i64
    %timeout = arith.constant 3000000000 : i64
    %p = llvm.call @ipa_parse(%name, %len, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %lit = arith.cmpi eq, %p, %c0 : i64
    %r = scf.if %lit -> (i64) {
      scf.yield %c0 : i64
    } else {
      %a = llvm.call @dns_resolve(%name, %len, %c1, %out, %timeout) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %a, %c0 : i64
      %r2 = scf.if %ok -> (i64) {
        scf.yield %c0 : i64
      } else {
        %b = llvm.call @dns_resolve(%name, %len, %c28, %out, %timeout) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %ok6 = arith.cmpi eq, %b, %c0 : i64
        // Report the A failure unless AAAA got further than "no such name".
        %r3 = arith.select %ok6, %c0, %a : i64
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  func.func private @do_ping(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c56 = arith.constant 56 : i64
    %c64 = arith.constant 64 : i64
    %c100 = arith.constant 100 : i64
    %c1000 = arith.constant 1000 : i64
    %c65535 = arith.constant 65535 : i64
    %sec = arith.constant 1000000000 : i64
    %einval = arith.constant -22 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %cntp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c4, %cntp : i64, !llvm.ptr
    %hascount = arith.cmpi eq, %argc, %c4 : i64
    %ce = scf.if %hascount -> (i64) {
      %a = llvm.call @sh_arg(%ctx, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
      %al = llvm.call @sh_arglen(%ctx, %c3) : (!llvm.ptr, i64) -> i64
      %e = llvm.call @sh_parse_u64(%a, %al, %cntp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %c0 : i64
    }
    %count = llvm.load %cntp : !llvm.ptr -> i64
    %lo = arith.cmpi ult, %count, %c1 : i64
    %hi = arith.cmpi ugt, %count, %c100 : i64
    %badp = arith.cmpi ne, %ce, %c0 : i64
    %b0 = arith.ori %lo, %hi : i1
    %badcount = arith.ori %b0, %badp : i1
    %r = scf.if %badcount -> (i64) {
      %m = llvm.mlir.addressof @e_count : !llvm.ptr
      %f = llvm.call @sh_fail(%ctx, %m, %einval) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %name = llvm.call @sh_arg(%ctx, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
      %len = llvm.call @sh_arglen(%ctx, %c2) : (!llvm.ptr, i64) -> i64
      %dst = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
      %t = func.call @target(%name, %len, %dst) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %nores = arith.cmpi ne, %t, %c0 : i64
      %r2 = scf.if %nores -> (i64) {
        %m = llvm.mlir.addressof @e_ping : !llvm.ptr
        %f = llvm.call @sh_fail(%ctx, %m, %t) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %m0 = llvm.mlir.addressof @m_ping : !llvm.ptr
        func.call @str(%ctx, %m0) : (!llvm.ptr, !llvm.ptr) -> ()
        %w0 = llvm.call @sh_write(%ctx, %name, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %open = arith.constant 40 : i8
        %sp = arith.constant 32 : i8
        %x0 = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
        %x1 = llvm.call @sh_putc(%ctx, %open) : (!llvm.ptr, i8) -> i64
        func.call @addr(%ctx, %dst) : (!llvm.ptr, !llvm.ptr) -> ()
        %m1 = llvm.mlir.addressof @m_pingdata : !llvm.ptr
        func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
        %data = llvm.alloca %c56 x i8 : (i64) -> !llvm.ptr
        scf.for %i = %c0 to %c56 step %c1 : i64 {
          %b = arith.trunci %i : i64 to i8
          %p = llvm.getelementptr %data[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %b, %p : i8, !llvm.ptr
        }
        %rnd = llvm.call @rng_u64() : () -> i64
        %id = arith.andi %rnd, %c65535 : i64
        %v4 = llvm.call @ipa_is4(%dst) : (!llvm.ptr) -> i1
        %d4 = llvm.call @ipa_get4(%dst) : (!llvm.ptr) -> i64
        %cp1 = arith.addi %count, %c1 : i64
        %got = scf.for %seq = %c1 to %cp1 step %c1 iter_args(%rx = %c0) -> (i64) : i64 {
          %start = llvm.call @monotonic_ns() : () -> i64
          %rtt = scf.if %v4 -> (i64) {
            %x = llvm.call @icmp4_ping(%d4, %id, %seq, %data, %c56, %sec) : (i64, i64, i64, !llvm.ptr, i64, i64) -> i64
            scf.yield %x : i64
          } else {
            %x = llvm.call @icmp6_ping(%dst, %id, %seq, %data, %c56, %sec) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
            scf.yield %x : i64
          }
          %ok = arith.cmpi sge, %rtt, %c0 : i64
          scf.if %ok {
            %ma = llvm.mlir.addressof @m_from : !llvm.ptr
            func.call @str(%ctx, %ma) : (!llvm.ptr, !llvm.ptr) -> ()
            func.call @addr(%ctx, %dst) : (!llvm.ptr, !llvm.ptr) -> ()
            %mb = llvm.mlir.addressof @m_seq : !llvm.ptr
            func.call @str(%ctx, %mb) : (!llvm.ptr, !llvm.ptr) -> ()
            %u = llvm.call @sh_putu(%ctx, %seq) : (!llvm.ptr, i64) -> i64
            %mc = llvm.mlir.addressof @m_time : !llvm.ptr
            func.call @str(%ctx, %mc) : (!llvm.ptr, !llvm.ptr) -> ()
            %us = arith.divui %rtt, %c1000 : i64
            %f = llvm.call @sh_putfrac(%ctx, %us, %c1000, %c3) : (!llvm.ptr, i64, i64, i64) -> i64
            %md = llvm.mlir.addressof @m_ms : !llvm.ptr
            func.call @str(%ctx, %md) : (!llvm.ptr, !llvm.ptr) -> ()
          } else {
            %ma = llvm.mlir.addressof @m_seqonly : !llvm.ptr
            func.call @str(%ctx, %ma) : (!llvm.ptr, !llvm.ptr) -> ()
            %u = llvm.call @sh_putu(%ctx, %seq) : (!llvm.ptr, i64) -> i64
            %y = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
            %en = llvm.call @sh_errname(%rtt) : (i64) -> !llvm.ptr
            %null = llvm.mlir.zero : !llvm.ptr
            %known = llvm.icmp "ne" %en, %null : !llvm.ptr
            scf.if %known {
              func.call @str(%ctx, %en) : (!llvm.ptr, !llvm.ptr) -> ()
            } else {
              %m = arith.subi %c0, %rtt : i64
              %v = llvm.call @sh_putu(%ctx, %m) : (!llvm.ptr, i64) -> i64
            }
            func.call @nl(%ctx) : (!llvm.ptr) -> ()
          }
          %last = arith.cmpi eq, %seq, %count : i64
          scf.if %last {
          } else {
            %now = llvm.call @monotonic_ns() : () -> i64
            %spent = arith.subi %now, %start : i64
            %early = arith.cmpi slt, %spent, %sec : i64
            scf.if %early {
              %wait = arith.subi %sec, %spent : i64
              %s = llvm.call @sleep_ns(%wait) : (i64) -> i1
            }
          }
          %inc = arith.extui %ok : i1 to i64
          %rx2 = arith.addi %rx, %inc : i64
          scf.yield %rx2 : i64
        }
        %u1 = llvm.call @sh_putu(%ctx, %count) : (!llvm.ptr, i64) -> i64
        %ms = llvm.mlir.addressof @m_sent : !llvm.ptr
        func.call @str(%ctx, %ms) : (!llvm.ptr, !llvm.ptr) -> ()
        %u2 = llvm.call @sh_putu(%ctx, %got) : (!llvm.ptr, i64) -> i64
        %mr = llvm.mlir.addressof @m_recv : !llvm.ptr
        func.call @str(%ctx, %mr) : (!llvm.ptr, !llvm.ptr) -> ()
        %any = arith.cmpi ugt, %got, %c0 : i64
        %st = arith.select %any, %c0, %c1 : i64
        scf.yield %st : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  //===-- net http -------------------------------------------------------------===//



  // Trust anchor from object `id` (a PEM certificate or its base64 body:
  // lines starting with '-' and every byte outside the base64 alphabet are
  // skipped), decoded and checked by x509_anchor_from_der into entry[7].
  // Returns the DER buffer the entry points into (the caller frees it
  // after the request) and 0, or null and an error.  O(object size).
  func.func private @load_ca(%id: i64, %entry: !llvm.ptr) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = arith.constant 16384 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %emsgsize = arith.constant -90 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %nost, ^ret(%null, %enodev : !llvm.ptr, i64), ^size
  ^size:
    %size = llvm.call @obj_size(%st, %id) : (!llvm.ptr, i64) -> i64
    %serr = arith.cmpi slt, %size, %c0 : i64
    %big = arith.cmpi ugt, %size, %max : i64
    cf.cond_br %serr, ^ret(%null, %size : !llvm.ptr, i64), ^check
  ^check:
    cf.cond_br %big, ^ret(%null, %emsgsize : !llvm.ptr, i64), ^read
  ^read:
    %txt = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %der = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    %notxt = llvm.icmp "eq" %txt, %null : !llvm.ptr
    %noder = llvm.icmp "eq" %der, %null : !llvm.ptr
    %oom = arith.ori %notxt, %noder : i1
    %enomem = arith.constant -12 : i64
    cf.cond_br %oom, ^fail(%txt, %der, %enomem : !llvm.ptr, !llvm.ptr, i64), ^fill
  ^fill:
    %n = llvm.call @obj_read(%st, %id, %c0, %txt, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %rerr = arith.cmpi slt, %n, %c0 : i64
    cf.cond_br %rerr, ^fail(%txt, %der, %n : !llvm.ptr, !llvm.ptr, i64), ^compact
  ^compact:
    // Keep base64 characters outside "-----..." lines, in place.
    %dash = arith.constant 45 : i8
    %lf = arith.constant 10 : i8
    %k:3 = scf.for %i = %c0 to %n step %c1 iter_args(%w = %c0, %bol = %c1, %skip = %c0) -> (i64, i64, i64) : i64 {
      %p = llvm.getelementptr %txt[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %p : !llvm.ptr -> i8
      %isnl = arith.cmpi eq, %b, %lf : i8
      %atbol = arith.cmpi ne, %bol, %c0 : i64
      %isdash = arith.cmpi eq, %b, %dash : i8
      %startskip = arith.andi %atbol, %isdash : i1
      %skipping0 = arith.cmpi ne, %skip, %c0 : i64
      %skipping = arith.ori %skipping0, %startskip : i1
      %b64 = func.call @is_b64(%b) : (i8) -> i1
      %true = arith.constant true
      %notskip = arith.xori %skipping, %true : i1
      %keep = arith.andi %b64, %notskip : i1
      scf.if %keep {
        %d = llvm.getelementptr %txt[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %b, %d : i8, !llvm.ptr
      }
      %w1 = arith.addi %w, %c1 : i64
      %w2 = arith.select %keep, %w1, %w : i64
      %nbol = arith.extui %isnl : i1 to i64
      %sk = arith.extui %skipping : i1 to i64
      %nskip = arith.select %isnl, %c0, %sk : i64
      scf.yield %w2, %nbol, %nskip : i64, i64, i64
    }
    %m = llvm.call @b64_decode(%txt, %k#0, %der) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %derr = arith.cmpi slt, %m, %c0 : i64
    cf.cond_br %derr, ^fail(%txt, %der, %einval : !llvm.ptr, !llvm.ptr, i64), ^anchor
  ^anchor:
    %e = llvm.call @x509_anchor_from_der(%entry, %der, %m) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %aerr = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %aerr, ^fail(%txt, %der, %e : !llvm.ptr, !llvm.ptr, i64), ^ok
  ^ok:
    llvm.call @free(%txt) : (!llvm.ptr) -> ()
    cf.br ^ret(%der, %c0 : !llvm.ptr, i64)
  ^fail(%t: !llvm.ptr, %d: !llvm.ptr, %err: i64):
    llvm.call @free(%t) : (!llvm.ptr) -> ()
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    cf.br ^ret(%null, %err : !llvm.ptr, i64)
  ^ret(%rp: !llvm.ptr, %re: i64):
    return %rp, %re : !llvm.ptr, i64
  }

  // A-Z a-z 0-9 + / =.
  func.func private @is_b64(%b: i8) -> i1 {
    %cA = arith.constant 65 : i8
    %cZ = arith.constant 90 : i8
    %ca = arith.constant 97 : i8
    %cz = arith.constant 122 : i8
    %c0c = arith.constant 48 : i8
    %c9c = arith.constant 57 : i8
    %plus = arith.constant 43 : i8
    %slash = arith.constant 47 : i8
    %eq = arith.constant 61 : i8
    %u0 = arith.cmpi uge, %b, %cA : i8
    %u1 = arith.cmpi ule, %b, %cZ : i8
    %l0 = arith.cmpi uge, %b, %ca : i8
    %l1 = arith.cmpi ule, %b, %cz : i8
    %d0 = arith.cmpi uge, %b, %c0c : i8
    %d1 = arith.cmpi ule, %b, %c9c : i8
    %up = arith.andi %u0, %u1 : i1
    %lo = arith.andi %l0, %l1 : i1
    %dg = arith.andi %d0, %d1 : i1
    %ip = arith.cmpi eq, %b, %plus : i8
    %is = arith.cmpi eq, %b, %slash : i8
    %ie = arith.cmpi eq, %b, %eq : i8
    %x0 = arith.ori %up, %lo : i1
    %x1 = arith.ori %x0, %dg : i1
    %x2 = arith.ori %ip, %is : i1
    %x3 = arith.ori %x2, %ie : i1
    %r = arith.ori %x1, %x3 : i1
    return %r : i1
  }

  // 32 bytes as lowercase hex.
  func.func private @hex32(%ctx: !llvm.ptr, %h: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c32 = arith.constant 32 : i64
    %hex = llvm.mlir.addressof @hexdig : !llvm.ptr
    scf.for %i = %c0 to %c32 step %c1 : i64 {
      %bp = llvm.getelementptr %h[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b8 = llvm.load %bp : !llvm.ptr -> i8
      %b = arith.extui %b8 : i8 to i64
      %hi = arith.shrui %b, %c4 : i64
      %lo = arith.andi %b, %c15 : i64
      %hp = llvm.getelementptr %hex[%hi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %lp = llvm.getelementptr %hex[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %hc = llvm.load %hp : !llvm.ptr -> i8
      %lc = llvm.load %lp : !llvm.ptr -> i8
      %w1 = llvm.call @sh_putc(%ctx, %hc) : (!llvm.ptr, i8) -> i64
      %w2 = llvm.call @sh_putc(%ctx, %lc) : (!llvm.ptr, i8) -> i64
    }
    return
  }

  // net http|https [options] <host|ip> [path] [port]: GET (http_get; port
  // 80, or 443 for HTTPS, by default), print the body (at most 64 KiB).
  // HTTPS verifies the server with the host as reference identity (a DNS
  // name also sent as SNI) against the compiled-in trust store, or against
  // --ca <obj-id> alone; --suite <hex> / --group <hex> offer only that
  // cipher suite / key-exchange group; --attime <unix-s> verifies the
  // certificates at that time instead of the clock (openssl -attime); -v
  // prints "tls: suite 0x.. group 0x.. resumed N cert sha256 <hex>" after
  // the body.
  func.func private @do_http(%ctx: !llvm.ptr, %tls: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c80 = arith.constant 80 : i64
    %c443 = arith.constant 443 : i64
    %c65535 = arith.constant 65535 : i64
    %cap = arith.constant 65536 : i64
    %timeout = arith.constant 5000000000 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %m1 = arith.constant -1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %z = llvm.mlir.zero : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %eh = llvm.mlir.addressof @e_http : !llvm.ptr
    %ehs = llvm.mlir.addressof @e_https : !llvm.ptr
    %em = arith.select %tls, %ehs, %eh : !llvm.ptr
    // Options (HTTPS only; a '-' argument of plain HTTP is a usage error):
    // -v, --ca, --suite, --group, --attime; opts = {verbose, ca id, suite,
    // group, attime} (-1 unset).
    %opts = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %p = llvm.getelementptr %opts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %m1, %p : i64, !llvm.ptr
    }
    %sv = llvm.mlir.addressof @s_v : !llvm.ptr
    %sca = llvm.mlir.addressof @s_ca : !llvm.ptr
    %ssu = llvm.mlir.addressof @s_suite : !llvm.ptr
    %sgr = llvm.mlir.addressof @s_group : !llvm.ptr
    %sat = llvm.mlir.addressof @s_attime : !llvm.ptr
    %parsed:2 = scf.while (%i = %c2, %ok = %true) : (i64, i1) -> (i64, i1) {
      %inr = arith.cmpi ult, %i, %argc : i64
      %more = scf.if %inr -> (i1) {
        %a = llvm.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %b = llvm.load %a : !llvm.ptr -> i8
        %dash = arith.constant 45 : i8
        %isopt = arith.cmpi eq, %b, %dash : i8
        scf.yield %isopt : i1
      } else {
        scf.yield %false : i1
      }
      %cont = arith.andi %more, %ok : i1
      scf.condition(%cont) %i, %ok : i64, i1
    } do {
    ^bb0(%i: i64, %ok: i1):
      %isv = llvm.call @sh_arg_is(%ctx, %i, %sv) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %isca = llvm.call @sh_arg_is(%ctx, %i, %sca) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %issu = llvm.call @sh_arg_is(%ctx, %i, %ssu) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %isgr = llvm.call @sh_arg_is(%ctx, %i, %sgr) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %isat = llvm.call @sh_arg_is(%ctx, %i, %sat) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %i1 = arith.addi %i, %c1 : i64
      %hasval = arith.cmpi ult, %i1, %argc : i64
      %v:2 = scf.if %hasval -> (i64, i1) {
        %x:2 = func.call @sh_arg_u64(%ctx, %i1) : (!llvm.ptr, i64) -> (i64, i64)
        %x_z = arith.constant 0 : i64
        %x_ok = arith.cmpi eq, %x#1, %x_z : i64
        scf.yield %x#0, %x_ok : i64, i1
      } else {
        scf.yield %c0, %false : i64, i1
      }
      // Slot of a valued option (1 ca, 2 suite, 3 group, 4 attime), 0 -v.
      %c4s = arith.constant 4 : i64
      %s4b = arith.select %isat, %c4s, %m1 : i64
      %s3 = arith.select %isgr, %c3, %s4b : i64
      %s2 = arith.select %issu, %c2, %s3 : i64
      %slot = arith.select %isca, %c1, %s2 : i64
      %valued = arith.cmpi sge, %slot, %c0 : i64
      %vok = arith.andi %valued, %v#1 : i1
      scf.if %vok {
        %p = llvm.getelementptr %opts[%slot] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %v#0, %p : i64, !llvm.ptr
      }
      scf.if %isv {
        llvm.store %c1, %opts : i64, !llvm.ptr
      }
      %okv = arith.andi %isv, %tls : i1
      %okval = arith.andi %vok, %tls : i1
      %good = arith.ori %okv, %okval : i1
      %step = arith.select %valued, %c2, %c1 : i64
      %ni = arith.addi %i, %step : i64
      scf.yield %ni, %good : i64, i1
    }
    %npos = arith.subi %argc, %parsed#0 : i64
    %posok0 = arith.cmpi uge, %npos, %c1 : i64
    %posok1 = arith.cmpi ule, %npos, %c3 : i64
    %posok = arith.andi %posok0, %posok1 : i1
    %argsok = arith.andi %posok, %parsed#1 : i1
    %portp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %dport = arith.select %tls, %c443, %c80 : i64
    llvm.store %dport, %portp : i64, !llvm.ptr
    %hasport = arith.cmpi eq, %npos, %c3 : i64
    %pi = arith.addi %parsed#0, %c2 : i64
    %pe = scf.if %hasport -> (i64) {
      %a = llvm.call @sh_arg(%ctx, %pi) : (!llvm.ptr, i64) -> !llvm.ptr
      %al = llvm.call @sh_arglen(%ctx, %pi) : (!llvm.ptr, i64) -> i64
      %e = llvm.call @sh_parse_u64(%a, %al, %portp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %c0 : i64
    }
    %port = llvm.load %portp : !llvm.ptr -> i64
    %p0 = arith.cmpi eq, %port, %c0 : i64
    %pbig = arith.cmpi ugt, %port, %c65535 : i64
    %perr = arith.cmpi ne, %pe, %c0 : i64
    %b0 = arith.ori %p0, %pbig : i1
    %badport = arith.ori %b0, %perr : i1
    %notargs = arith.xori %argsok, %true : i1
    %bad = arith.ori %badport, %notargs : i1
    %r = scf.if %bad -> (i64) {
      %u = func.call @usage(%ctx) : (!llvm.ptr) -> i64
      scf.yield %u : i64
    } else {
      %name = llvm.call @sh_arg(%ctx, %parsed#0) : (!llvm.ptr, i64) -> !llvm.ptr
      %len = llvm.call @sh_arglen(%ctx, %parsed#0) : (!llvm.ptr, i64) -> i64
      // TLS configuration: {cfg, error}, the CA DER kept for the request.
      %entry = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
      %derp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      llvm.store %z, %derp : !llvm.ptr, !llvm.ptr
      %cfgr:2 = scf.if %tls -> (!llvm.ptr, i64) {
        %tc = llvm.call @tls_config_new(%c0) : (i64) -> !llvm.ptr
        %have = llvm.icmp "ne" %tc, %z : !llvm.ptr
        %e = scf.if %have -> (i64) {
          %sn = llvm.call @tls_config_set_server_name(%tc, %name, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          %pca = llvm.getelementptr %opts[1] : (!llvm.ptr) -> !llvm.ptr, i64
          %ca = llvm.load %pca : !llvm.ptr -> i64
          %useca = arith.cmpi ne, %ca, %m1 : i64
          %e1 = scf.if %useca -> (i64) {
            %l:2 = func.call @load_ca(%ca, %entry) : (i64, !llvm.ptr) -> (!llvm.ptr, i64)
            llvm.store %l#0, %derp : !llvm.ptr, !llvm.ptr
            %okca = arith.cmpi eq, %l#1, %c0 : i64
            scf.if %okca {
              llvm.call @tls_config_set_trust(%tc, %entry, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            }
            scf.yield %l#1 : i64
          } else {
            scf.yield %c0 : i64
          }
          %one16 = llvm.alloca %c1 x i16 : (i64) -> !llvm.ptr
          %psu = llvm.getelementptr %opts[2] : (!llvm.ptr) -> !llvm.ptr, i64
          %su = llvm.load %psu : !llvm.ptr -> i64
          %usesu = arith.cmpi ne, %su, %m1 : i64
          %e2 = scf.if %usesu -> (i64) {
            %s16 = arith.trunci %su : i64 to i16
            llvm.store %s16, %one16 : i16, !llvm.ptr
            %x = llvm.call @tls_config_set_suites(%tc, %one16, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            scf.yield %x : i64
          } else {
            scf.yield %c0 : i64
          }
          %pgr = llvm.getelementptr %opts[3] : (!llvm.ptr) -> !llvm.ptr, i64
          %gr = llvm.load %pgr : !llvm.ptr -> i64
          %usegr = arith.cmpi ne, %gr, %m1 : i64
          %e3 = scf.if %usegr -> (i64) {
            %g16 = arith.trunci %gr : i64 to i16
            llvm.store %g16, %one16 : i16, !llvm.ptr
            %x = llvm.call @tls_config_set_groups(%tc, %one16, %c1, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
            scf.yield %x : i64
          } else {
            scf.yield %c0 : i64
          }
          %pat = llvm.getelementptr %opts[4] : (!llvm.ptr) -> !llvm.ptr, i64
          %at = llvm.load %pat : !llvm.ptr -> i64
          %useat = arith.cmpi ne, %at, %m1 : i64
          scf.if %useat {
            llvm.call @tls_config_set_time(%tc, %at) : (!llvm.ptr, i64) -> ()
          }
          // The first error of the CA, suite and group settings.
          %e12b = arith.cmpi ne, %e1, %c0 : i64
          %ea = arith.select %e12b, %e1, %e2 : i64
          %eab = arith.cmpi ne, %ea, %c0 : i64
          %eall = arith.select %eab, %ea, %e3 : i64
          scf.yield %eall : i64
        } else {
          scf.yield %enomem : i64
        }
        scf.yield %tc, %e : !llvm.ptr, i64
      } else {
        scf.yield %z, %c0 : !llvm.ptr, i64
      }
      %cfgbad = arith.cmpi ne, %cfgr#1, %c0 : i64
      %r2 = scf.if %cfgbad -> (i64) {
        %f = llvm.call @sh_fail(%ctx, %em, %cfgr#1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        // Words are NUL-terminated and live as long as the stage.
        %host = llvm.call @sh_arg(%ctx, %parsed#0) : (!llvm.ptr, i64) -> !llvm.ptr
        %haspath = arith.cmpi uge, %npos, %c2 : i64
        %pathi = arith.addi %parsed#0, %c1 : i64
        %path = scf.if %haspath -> (!llvm.ptr) {
          %pz = llvm.call @sh_arg(%ctx, %pathi) : (!llvm.ptr, i64) -> !llvm.ptr
          scf.yield %pz : !llvm.ptr
        } else {
          %sl = llvm.mlir.addressof @s_slash : !llvm.ptr
          scf.yield %sl : !llvm.ptr
        }
        %info = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
        %verbose0 = llvm.load %opts : !llvm.ptr -> i64
        %verbose = arith.cmpi eq, %verbose0, %c1 : i64
        %wantinfo = arith.andi %verbose, %tls : i1
        %infop = arith.select %wantinfo, %info, %z : !llvm.ptr
        %body = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
        %n_z = llvm.mlir.zero : !llvm.ptr
        %n_oom = llvm.icmp "eq" %body, %n_z : !llvm.ptr
        %n = scf.if %n_oom -> (i64) {
          %n_e = arith.constant -12 : i64
          scf.yield %n_e : i64
        } else {
          %n_v = llvm.call @http_get(%host, %port, %path, %body, %cap, %timeout, %cfgr#0, %infop) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
          scf.yield %n_v : i64
        }
        %ok = arith.cmpi sge, %n, %c0 : i64
        %res = scf.if %ok -> (i64) {
          %w = llvm.call @sh_write(%ctx, %body, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
          scf.if %wantinfo {
            %mt = llvm.mlir.addressof @m_tls : !llvm.ptr
            func.call @str(%ctx, %mt) : (!llvm.ptr, !llvm.ptr) -> ()
            %su = llvm.load %info : !llvm.ptr -> i64
            %x1 = llvm.call @sh_puthex(%ctx, %su) : (!llvm.ptr, i64) -> i64
            %mg = llvm.mlir.addressof @m_group : !llvm.ptr
            func.call @str(%ctx, %mg) : (!llvm.ptr, !llvm.ptr) -> ()
            %pg = llvm.getelementptr %info[1] : (!llvm.ptr) -> !llvm.ptr, i64
            %gr = llvm.load %pg : !llvm.ptr -> i64
            %x2 = llvm.call @sh_puthex(%ctx, %gr) : (!llvm.ptr, i64) -> i64
            %mr = llvm.mlir.addressof @m_resumed : !llvm.ptr
            func.call @str(%ctx, %mr) : (!llvm.ptr, !llvm.ptr) -> ()
            %pr = llvm.getelementptr %info[2] : (!llvm.ptr) -> !llvm.ptr, i64
            %re = llvm.load %pr : !llvm.ptr -> i64
            %x3 = llvm.call @sh_putu(%ctx, %re) : (!llvm.ptr, i64) -> i64
            %mc = llvm.mlir.addressof @m_certsha : !llvm.ptr
            func.call @str(%ctx, %mc) : (!llvm.ptr, !llvm.ptr) -> ()
            %ph = llvm.getelementptr %info[4] : (!llvm.ptr) -> !llvm.ptr, i64
            func.call @hex32(%ctx, %ph) : (!llvm.ptr, !llvm.ptr) -> ()
            func.call @nl(%ctx) : (!llvm.ptr) -> ()
          }
          scf.yield %c0 : i64
        } else {
          %f = llvm.call @sh_fail(%ctx, %em, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %f : i64
        }
        llvm.call @free(%body) : (!llvm.ptr) -> ()
        scf.yield %res : i64
      }
      scf.if %tls {
        %have = llvm.icmp "ne" %cfgr#0, %z : !llvm.ptr
        scf.if %have {
          llvm.call @tls_config_free(%cfgr#0) : (!llvm.ptr) -> ()
        }
      }
      %der = llvm.load %derp : !llvm.ptr -> !llvm.ptr
      %hasder = llvm.icmp "ne" %der, %z : !llvm.ptr
      scf.if %hasder {
        llvm.call @free(%der) : (!llvm.ptr) -> ()
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  //===-- net cert ------------------------------------------------------------===//

  // net cert: the TLS server identity's (ECDSA) SHA-256 fingerprint in hex
  // and in base32 (RFC 4648 §6, lib/text/base32.mlir) and its ECDSA and
  // ML-DSA-65 certificates in PEM (net/tls/identity.mlir).
  func.func private @do_cert(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %cap = arith.constant 16384 : i64
    %h = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %f = llvm.call @tls_identity_fingerprint(%h) : (!llvm.ptr) -> i64
    %m = llvm.mlir.addressof @e_cert : !llvm.ptr
    %fbad = arith.cmpi ne, %f, %c0 : i64
    %r = scf.if %fbad -> (i64) {
      %x = llvm.call @sh_fail(%ctx, %m, %f) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      %ms = llvm.mlir.addressof @m_sha : !llvm.ptr
      func.call @str(%ctx, %ms) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @hex32(%ctx, %h) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      %mb = llvm.mlir.addressof @m_b32 : !llvm.ptr
      func.call @str(%ctx, %mb) : (!llvm.ptr, !llvm.ptr) -> ()
      %t = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
      %tn = llvm.call @b32_encode(%h, %c32, %t) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %tw = llvm.call @sh_write(%ctx, %t, %tn) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
      %n_z = llvm.mlir.zero : !llvm.ptr
      %n_oom = llvm.icmp "eq" %buf, %n_z : !llvm.ptr
      %n = scf.if %n_oom -> (i64) {
        %n_e = arith.constant -12 : i64
        scf.yield %n_e : i64
      } else {
        %n_v = llvm.call @tls_identity_pem(%buf, %cap) : (!llvm.ptr, i64) -> i64
        scf.yield %n_v : i64
      }
      %ok = arith.cmpi sgt, %n, %c0 : i64
      %r2 = scf.if %ok -> (i64) {
        %w = llvm.call @sh_write(%ctx, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %c0 : i64
      } else {
        %x = llvm.call @sh_fail(%ctx, %m, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      }
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // Subcommands: argument 1 names it; each validates its own arguments.
  func.func @sh_cmd_net(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %false = arith.constant false
    %true = arith.constant true
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %ge2 = arith.cmpi uge, %argc, %c2 : i64
    %ge3 = arith.cmpi uge, %argc, %c3 : i64
    %two = arith.cmpi eq, %argc, %c2 : i64
    %three = arith.cmpi eq, %argc, %c3 : i64
    %four = arith.cmpi eq, %argc, %c4 : i64
    %stls = llvm.mlir.addressof @s_tls : !llvm.ptr
    %istls = scf.if %ge3 -> (i1) {
      %x = llvm.call @sh_arg_is(%ctx, %c2, %stls) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      scf.yield %x : i1
    } else {
      scf.yield %false : i1
    }
    %stop = llvm.mlir.addressof @s_top : !llvm.ptr
    %istop = scf.if %three -> (i1) {
      %x = llvm.call @sh_arg_is(%ctx, %c2, %stop) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      scf.yield %x : i1
    } else {
      scf.yield %false : i1
    }
    %names = llvm.mlir.addressof @subcmds : !llvm.ptr
    // Index of argument 1 in the NUL-separated @subcmds table (count at
    // the end when none matches).
    %nsub = arith.constant 19 : i64
    %idx:2 = scf.for %i = %c0 to %nsub step %c1 iter_args(%found = %nsub, %p = %names) -> (i64, !llvm.ptr) : i64 {
      %is = llvm.call @sh_arg_is(%ctx, %c1, %p) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %none = arith.cmpi eq, %found, %nsub : i64
      %take = arith.andi %is, %none : i1
      %nf = arith.select %take, %i, %found : i64
      %l = llvm.call @strlen(%p) : (!llvm.ptr) -> i64
      %l1 = arith.addi %l, %c1 : i64
      %q = llvm.getelementptr %p[%l1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.yield %nf, %q : i64, !llvm.ptr
    }
    %k = arith.select %ge2, %idx#0, %nsub : i64
    // Argument-count gates of the fixed-form subcommands; the dispatched
    // ones check their own.
    %le6 = arith.cmpi ule, %argc, %c6 : i64
    %ge4 = arith.cmpi uge, %argc, %c4 : i64
    %tlsargs = arith.andi %ge4, %le6 : i1
    %notls = arith.xori %istls, %true : i1
    %nottop = arith.xori %istop, %true : i1
    %dnsname = arith.andi %three, %notls : i1
    %dnsok = arith.andi %dnsname, %nottop : i1
    %dnstlsok = arith.andi %istls, %tlsargs : i1
    %pingok = arith.ori %three, %four : i1
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %v = scf.if %two -> (i64) {
        %x = func.call @do_ip(%ctx) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        %x = func.call @usage(%ctx) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      }
      scf.yield %v : i64
    }
    case 1 {
      %v = scf.if %pingok -> (i64) {
        %x = func.call @do_ping(%ctx) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        %x = func.call @usage(%ctx) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      }
      scf.yield %v : i64
    }
    case 2 {
      %v = scf.if %dnsok -> (i64) {
        %x = func.call @do_dns(%ctx) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        %v2 = scf.if %dnstlsok -> (i64) {
          %x = func.call @do_dns_tls(%ctx) : (!llvm.ptr) -> i64
          scf.yield %x : i64
        } else {
          %v3 = scf.if %istop -> (i64) {
            %x = func.call @do_dns_top(%ctx) : (!llvm.ptr) -> i64
            scf.yield %x : i64
          } else {
            %x = func.call @usage(%ctx) : (!llvm.ptr) -> i64
            scf.yield %x : i64
          }
          scf.yield %v3 : i64
        }
        scf.yield %v2 : i64
      }
      scf.yield %v : i64
    }
    case 3 {
      %v = func.call @do_http(%ctx, %false) : (!llvm.ptr, i1) -> i64
      scf.yield %v : i64
    }
    case 4 {
      %v = func.call @do_http(%ctx, %true) : (!llvm.ptr, i1) -> i64
      scf.yield %v : i64
    }
    case 5 {
      %v = scf.if %two -> (i64) {
        %x = func.call @do_cert(%ctx) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        %x = func.call @usage(%ctx) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      }
      scf.yield %v : i64
    }
    case 6 {
      %v = scf.if %two -> (i64) {
        %x = llvm.call @net_cmd_stat(%ctx) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        %x = func.call @usage(%ctx) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      }
      scf.yield %v : i64
    }
    case 7 {
      %v = scf.if %ge3 -> (i64) {
        %x = llvm.call @net_cmd_ntp(%ctx) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        %x = func.call @usage(%ctx) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      }
      scf.yield %v : i64
    }
    case 8 {
      %hok = arith.ori %three, %four : i1
      %v = scf.if %hok -> (i64) {
        %x = llvm.call @net_cmd_host(%ctx) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        %x = func.call @usage(%ctx) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      }
      scf.yield %v : i64
    }
    case 9 {
      %v = llvm.call @net_cmd_qos(%ctx) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 10 {
      %v = llvm.call @net_cmd_trace(%ctx) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 11 {
      %v = llvm.call @net_cmd_loss(%ctx) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 12 {
      %v = llvm.call @net_cmd_nc(%ctx) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 13 {
      %v = scf.if %ge3 -> (i64) {
        %x = llvm.call @net_cmd_h3(%ctx) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        %x = func.call @usage(%ctx) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      }
      scf.yield %v : i64
    }
    case 15 {
      %v = llvm.call @net_cmd_wait(%ctx) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 17 {
      %v = llvm.call @net_cmd_join(%ctx) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 18 {
      %v = llvm.call @net_cmd_coal(%ctx) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 14 {
      %v = scf.if %ge3 -> (i64) {
        %x = llvm.call @net_cmd_msg(%ctx) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        %x = func.call @usage(%ctx) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      }
      scf.yield %v : i64
    }
    case 16 {
      %le3 = arith.cmpi ule, %argc, %c3 : i64
      %v = scf.if %le3 -> (i64) {
        %x = llvm.call @net_cmd_cc(%ctx) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        %x = func.call @usage(%ctx) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      }
      scf.yield %v : i64
    }
    default {
      %v = func.call @usage(%ctx) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }
}
