// `net` configuration subcommands (dispatched from apps/cmd_net.mlir):
//   net ntp <ip> [port] | off     the configured SNTP server (net_set_ntp;
//                                 port 123 by default; off: back to the
//                                 DHCP-provided one)
//   net host <name> [<ip>]        static host entry: with an address it is
//                                 put into the resolver cache (dns_cache_put,
//                                 A or AAAA by the address family, TTL one
//                                 day, the cache's longest); without one the
//                                 cached A and AAAA answers are listed
//                                 (dns_cache_get)
//   net qos <class> <weight> <rate> <burst>
//                                 DRR weight and token-bucket shaping (bytes/s,
//                                 bytes; rate 0 unshaped) of a TX class on
//                                 every queue (net_tx_class)
//   net qos limit <bytes>         TX scheduler byte limit (net_tx_limit)
//   net qos                       CoDel state of every class of every TX
//                                 queue (net_tx_codel), one line per queue:
//                                 "qos q<k>" then " <flows dropping>/<drop
//                                 count>" per class 0..7; O(queues x flows)
//   net trace tcp on | off        print every outgoing TCP segment on the
//                                 console ("tcp: src > dst flags seq ack win
//                                 len"), installed as the TCP output hook
//                                 (tcp_set_output_hook) that passes each
//                                 segment on with tcp_emit
//   net loss <n>                  the HTTP/3 server's QUIC endpoint discards
//                                 every n-th datagram it sends (netem-style
//                                 loss for exercising recovery; 0 off;
//                                 quic_ep_set_drop)
//   net cc [name]                 the system's default congestion
//                                 controller for new TCP connections and
//                                 QUIC paths (net/cc.mlir cc_default /
//                                 cc_set_default): "cc: <name>
//                                 (cubic N newreno N bbr N vegas N ledbat
//                                 N started)", N the connections started
//                                 with each (cc_inits); with a name it
//                                 becomes the default
//   net wait [ms]                 block until DHCP has bound a lease
//                                 (dhcp_wait; 10000 ms by default):
//                                 "dhcp: bound" (for scripts that need the
//                                 network)
//   net join <group> <port> [seconds [source]]
//                                 multicast listener: a UDP socket on port
//                                 (shared with other listeners,
//                                 udp_set_reuse) joins the group (udp_join_group: IGMPv3
//                                 for IPv4, MLDv2 for IPv6; from any
//                                 source, or only from source) and prints
//                                 every datagram for seconds (10 by
//                                 default, at most 3600) as "<from>
//                                 port <p>: <n> bytes: <text>" (bytes
//                                 outside printable ASCII as '.'), then
//                                 leaves
// All O(1) except the tracer, O(header) per segment, and join, O(bytes)
// per datagram.
module {
  llvm.mlir.global external constant @sh_usage_net() : !llvm.array<0 x i8>
  llvm.mlir.global internal constant @s_off("off\00")
  llvm.mlir.global internal constant @e_cc("net cc\00")
  llvm.mlir.global internal constant @m_cc("cc: \00")
  llvm.mlir.global internal constant @m_ccopen(" (\00")
  llvm.mlir.global internal constant @m_ccclose(" started)\0A\00")
  llvm.mlir.global internal constant @s_on("on\00")
  llvm.mlir.global internal constant @s_tcp("tcp\00")
  llvm.mlir.global internal constant @s_limit("limit\00")
  llvm.mlir.global internal constant @e_ntp("net ntp\00")
  llvm.mlir.global internal constant @e_host("net host\00")
  llvm.mlir.global internal constant @e_qos("net qos\00")
  llvm.mlir.global internal constant @s_qosq("qos q\00")
  llvm.mlir.global internal constant @e_loss("net loss\00")
  llvm.mlir.global internal constant @m_ntp("ntp: \00")
  llvm.mlir.global internal constant @m_port(" port \00")
  llvm.mlir.global internal constant @m_ntpoff("ntp: off (DHCP option 42)\0A\00")
  llvm.mlir.global internal constant @m_a(" A \00")
  llvm.mlir.global internal constant @m_aaaa(" AAAA \00")
  llvm.mlir.global internal constant @m_trace("tcp trace: \00")
  llvm.mlir.global internal constant @m_loss("quic loss: every \00")
  llvm.mlir.global internal constant @m_lossoff("quic loss: off\0A\00")
  llvm.mlir.global internal constant @m_nl("\0A\00")
  llvm.mlir.global internal constant @m_bound("dhcp: bound\0A\00")
  llvm.mlir.global internal constant @e_wait("net wait\00")
  llvm.mlir.global internal constant @e_join("net join\00")
  llvm.mlir.global internal constant @m_joined("joined \00")
  llvm.mlir.global internal constant @m_jport(" port \00")
  llvm.mlir.global internal constant @m_bytes(" bytes: \00")
  llvm.mlir.global internal constant @m_colsp(": \00")
  llvm.mlir.global internal constant @m_left("left after \00")
  llvm.mlir.global internal constant @m_dgrams(" datagrams\0A\00")
  llvm.mlir.global internal constant @f_names("FSRPAU")
  llvm.mlir.global internal constant @t_tcp("tcp: ")
  llvm.mlir.global internal constant @t_gt(" > ")
  llvm.mlir.global internal constant @t_seq(" seq=")
  llvm.mlir.global internal constant @t_ack(" ack=")
  llvm.mlir.global internal constant @t_win(" win=")
  llvm.mlir.global internal constant @t_len(" len=")

  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_arglen(!llvm.ptr, i64) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_usage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @cc_default() -> i64
  llvm.func @cc_set_default(i64) -> i64
  llvm.func @cc_by_name(!llvm.ptr, i64) -> i64
  llvm.func @cc_name(i64) -> !llvm.ptr
  llvm.func @cc_inits(i64) -> i64
  llvm.func @ipa_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @ipa_format(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @ipa_is4(!llvm.ptr) -> i1
  llvm.func @net_set_ntp(!llvm.ptr, i64)
  llvm.func @dns_cache_put(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @dns_cache_get(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @net_tx_class(i64, i64, i64, i64) -> i64
  llvm.func @net_tx_limit(i64) -> i64
  llvm.func @net_tx_codel(i64, i64, !llvm.ptr) -> i64
  llvm.func @net_pairs() -> i64
  llvm.func @tcp_set_output_hook(!llvm.ptr)
  llvm.func @tcp_emit(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @pkt_frame(!llvm.ptr) -> !llvm.ptr
  llvm.func @pkt_len(!llvm.ptr) -> i64
  llvm.func @be16_ld(!llvm.ptr) -> i64
  llvm.func @be32_ld(!llvm.ptr) -> i64
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @serial_out(!llvm.ptr, i64)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @h3_endpoint() -> !llvm.ptr
  llvm.func @quic_ep_set_drop(!llvm.ptr, i64)
  llvm.func @dhcp_wait(i64) -> i64
  llvm.func @udp_open() -> !llvm.ptr
  llvm.func @udp_close(!llvm.ptr)
  llvm.func @udp_bind(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @udp_set_reuse(!llvm.ptr, i64)
  llvm.func @udp_recvfrom(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @udp_join_group(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @udp_leave_group(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64

  func.func private @sh_arg_u64(!llvm.ptr, i64) -> (i64, i64)
  func.func private @usage(%ctx: !llvm.ptr) -> i64 {
    %u = llvm.mlir.addressof @sh_usage_net : !llvm.ptr
    %r = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }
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

  //===-- net ntp -----------------------------------------------------------===//

  func.func @net_cmd_ntp(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c123 = arith.constant 123 : i64
    %c65535 = arith.constant 65535 : i64
    %einval = arith.constant -22 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %soff = llvm.mlir.addressof @s_off : !llvm.ptr
    %isoff = llvm.call @sh_arg_is(%ctx, %c2, %soff) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %three = arith.cmpi eq, %argc, %c3 : i64
    %off = arith.andi %isoff, %three : i1
    %r = scf.if %off -> (i64) {
      %z = llvm.mlir.zero : !llvm.ptr
      llvm.call @net_set_ntp(%z, %c0) : (!llvm.ptr, i64) -> ()
      %m = llvm.mlir.addressof @m_ntpoff : !llvm.ptr
      func.call @str(%ctx, %m) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %a = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
      %ip = llvm.call @sh_arg(%ctx, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
      %ipl = llvm.call @sh_arglen(%ctx, %c2) : (!llvm.ptr, i64) -> i64
      %pe = llvm.call @ipa_parse(%ip, %ipl, %a) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %four = arith.cmpi eq, %argc, %c4 : i64
      %pp:2 = scf.if %four -> (i64, i1) {
        %v:2 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
        %v_z = arith.constant 0 : i64
        %v_ok = arith.cmpi eq, %v#1, %v_z : i64
        scf.yield %v#0, %v_ok : i64, i1
      } else {
        %t = arith.constant true
        scf.yield %c123, %t : i64, i1
      }
      %pz = arith.cmpi ne, %pp#0, %c0 : i64
      %pbig = arith.cmpi ule, %pp#0, %c65535 : i64
      %pok0 = arith.andi %pp#1, %pz : i1
      %pok = arith.andi %pok0, %pbig : i1
      %aok = arith.cmpi eq, %pe, %c0 : i64
      %ok = arith.andi %pok, %aok : i1
      %r2 = scf.if %ok -> (i64) {
        llvm.call @net_set_ntp(%a, %pp#0) : (!llvm.ptr, i64) -> ()
        %m = llvm.mlir.addressof @m_ntp : !llvm.ptr
        func.call @str(%ctx, %m) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @addr(%ctx, %a) : (!llvm.ptr, !llvm.ptr) -> ()
        %mp = llvm.mlir.addressof @m_port : !llvm.ptr
        func.call @str(%ctx, %mp) : (!llvm.ptr, !llvm.ptr) -> ()
        %u = llvm.call @sh_putu(%ctx, %pp#0) : (!llvm.ptr, i64) -> i64
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
        scf.yield %c0 : i64
      } else {
        %m = llvm.mlir.addressof @e_ntp : !llvm.ptr
        %f = llvm.call @sh_fail(%ctx, %m, %einval) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  //===-- net host ----------------------------------------------------------===//

  // The cached answers for one qtype, "<name> A|AAAA <addr>" each; the
  // number printed.
  func.func private @host_list(%ctx: !llvm.ptr, %name: !llvm.ptr, %len: i64, %qt: i64, %lab: !llvm.ptr, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %max = arith.constant 8 : i64
    %bytes = arith.muli %max, %c16 : i64
    %out = llvm.alloca %bytes x i8 : (i64) -> !llvm.ptr
    %n = llvm.call @dns_cache_get(%name, %len, %qt, %out, %max, %now) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %got = arith.cmpi sgt, %n, %c0 : i64
    %k = arith.minsi %n, %max : i64
    %cnt = arith.select %got, %k, %c0 : i64
    scf.for %i = %c0 to %cnt step %c1 : i64 {
      %o = arith.muli %i, %c16 : i64
      %a = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w = llvm.call @sh_write(%ctx, %name, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      func.call @str(%ctx, %lab) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @addr(%ctx, %a) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    return %cnt : i64
  }

  func.func @net_cmd_host(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c28 = arith.constant 28 : i64
    %day = arith.constant 86400 : i64
    %einval = arith.constant -22 : i64
    %enodata = arith.constant -61 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %name = llvm.call @sh_arg(%ctx, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %len = llvm.call @sh_arglen(%ctx, %c2) : (!llvm.ptr, i64) -> i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %m = llvm.mlir.addressof @e_host : !llvm.ptr
    %put = arith.cmpi eq, %argc, %c4 : i64
    %r = scf.if %put -> (i64) {
      %a = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
      %ip = llvm.call @sh_arg(%ctx, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
      %ipl = llvm.call @sh_arglen(%ctx, %c3) : (!llvm.ptr, i64) -> i64
      %pe = llvm.call @ipa_parse(%ip, %ipl, %a) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %aok = arith.cmpi eq, %pe, %c0 : i64
      %r2 = scf.if %aok -> (i64) {
        %v4 = llvm.call @ipa_is4(%a) : (!llvm.ptr) -> i1
        %qt = arith.select %v4, %c1, %c28 : i64
        %e = llvm.call @dns_cache_put(%name, %len, %qt, %c0, %a, %c1, %day, %now) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
        %ok = arith.cmpi eq, %e, %c0 : i64
        %r3 = scf.if %ok -> (i64) {
          %la = llvm.mlir.addressof @m_a : !llvm.ptr
          %l6 = llvm.mlir.addressof @m_aaaa : !llvm.ptr
          %lab = arith.select %v4, %la, %l6 : !llvm.ptr
          %n = func.call @host_list(%ctx, %name, %len, %qt, %lab, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
          scf.yield %c0 : i64
        } else {
          %f = llvm.call @sh_fail(%ctx, %m, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %f : i64
        }
        scf.yield %r3 : i64
      } else {
        %f = llvm.call @sh_fail(%ctx, %m, %einval) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      }
      scf.yield %r2 : i64
    } else {
      %la = llvm.mlir.addressof @m_a : !llvm.ptr
      %l6 = llvm.mlir.addressof @m_aaaa : !llvm.ptr
      %n6 = func.call @host_list(%ctx, %name, %len, %c28, %l6, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %n4 = func.call @host_list(%ctx, %name, %len, %c1, %la, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %tot = arith.addi %n6, %n4 : i64
      %none = arith.cmpi eq, %tot, %c0 : i64
      %r2 = scf.if %none -> (i64) {
        %f = llvm.call @sh_fail(%ctx, %m, %enodata) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  //===-- net qos -----------------------------------------------------------===//

  // net qos: per TX queue, each class's CoDel dropping flag and count.
  func.func private @qos_show(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %sp = arith.constant 32 : i8
    %sl = arith.constant 47 : i8
    %cnt = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hdr = llvm.mlir.addressof @s_qosq : !llvm.ptr
    %np = llvm.call @net_pairs() : () -> i64
    scf.for %k = %c0 to %np step %c1 : i64 {
      func.call @str(%ctx, %hdr) : (!llvm.ptr, !llvm.ptr) -> ()
      %u = llvm.call @sh_putu(%ctx, %k) : (!llvm.ptr, i64) -> i64
      scf.for %c = %c0 to %c8 step %c1 : i64 {
        llvm.store %c0, %cnt : i64, !llvm.ptr
        %d = llvm.call @net_tx_codel(%k, %c, %cnt) : (i64, i64, !llvm.ptr) -> i64
        %n = llvm.load %cnt : !llvm.ptr -> i64
        %w0 = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
        %w1 = llvm.call @sh_putu(%ctx, %d) : (!llvm.ptr, i64) -> i64
        %w2 = llvm.call @sh_putc(%ctx, %sl) : (!llvm.ptr, i8) -> i64
        %w3 = llvm.call @sh_putu(%ctx, %n) : (!llvm.ptr, i64) -> i64
      }
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    return %c0 : i64
  }

  func.func @net_cmd_qos(%ctx: !llvm.ptr) -> i64 {
    %argc0 = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %c2s = arith.constant 2 : i64
    %show = arith.cmpi eq, %argc0, %c2s : i64
    %out = scf.if %show -> (i64) {
      %x = func.call @qos_show(%ctx) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      %x = func.call @qos_set(%ctx) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %out : i64
  }

  func.func private @qos_set(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %einval = arith.constant -22 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %sl = llvm.mlir.addressof @s_limit : !llvm.ptr
    %islim = llvm.call @sh_arg_is(%ctx, %c2, %sl) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %m = llvm.mlir.addressof @e_qos : !llvm.ptr
    %r = scf.if %islim -> (i64) {
      %v:2 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
      %v_z = arith.constant 0 : i64
      %v_ok = arith.cmpi eq, %v#1, %v_z : i64
      %four = arith.cmpi eq, %argc, %c4 : i64
      %ok = arith.andi %four, %v_ok : i1
      %e = scf.if %ok -> (i64) {
        %x = llvm.call @net_tx_limit(%v#0) : (i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %e : i64
    } else {
      %cl:2 = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
      %cl_z = arith.constant 0 : i64
      %cl_ok = arith.cmpi eq, %cl#1, %cl_z : i64
      %w:2 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
      %w_z = arith.constant 0 : i64
      %w_ok = arith.cmpi eq, %w#1, %w_z : i64
      %rt:2 = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
      %rt_z = arith.constant 0 : i64
      %rt_ok = arith.cmpi eq, %rt#1, %rt_z : i64
      %bu:2 = func.call @sh_arg_u64(%ctx, %c5) : (!llvm.ptr, i64) -> (i64, i64)
      %bu_z = arith.constant 0 : i64
      %bu_ok = arith.cmpi eq, %bu#1, %bu_z : i64
      %six = arith.cmpi eq, %argc, %c6 : i64
      %o1 = arith.andi %cl_ok, %w_ok : i1
      %o2 = arith.andi %rt_ok, %bu_ok : i1
      %o3 = arith.andi %o1, %o2 : i1
      %ok = arith.andi %o3, %six : i1
      %e = scf.if %ok -> (i64) {
        %x = llvm.call @net_tx_class(%cl#0, %w#0, %rt#0, %bu#0) : (i64, i64, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %e : i64
    }
    %bad = arith.cmpi ne, %r, %c0 : i64
    %res = scf.if %bad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %m, %r) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      scf.yield %c0 : i64
    }
    return %res : i64
  }

  //===-- net trace tcp -----------------------------------------------------===//

  // Appends n bytes of s to the line at buf[*pos] (capacity 160).
  func.func private @app(%buf: !llvm.ptr, %pos: !llvm.ptr, %s: !llvm.ptr, %n: i64) {
    %cap = arith.constant 160 : i64
    %p = llvm.load %pos : !llvm.ptr -> i64
    %room = arith.subi %cap, %p : i64
    %k = arith.minsi %n, %room : i64
    %d = llvm.getelementptr %buf[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x = llvm.call @memcpy(%d, %s, %k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %q = arith.addi %p, %k : i64
    llvm.store %q, %pos : i64, !llvm.ptr
    return
  }
  func.func private @appu(%buf: !llvm.ptr, %pos: !llvm.ptr, %v: i64) {
    %c10 = arith.constant 10 : i64
    %c24 = arith.constant 24 : i64
    %t = llvm.alloca %c24 x i8 : (i64) -> !llvm.ptr
    %n = llvm.call @fmt_u64(%t, %c24, %v, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    func.call @app(%buf, %pos, %t, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }
  // addr:port.
  func.func private @appep(%buf: !llvm.ptr, %pos: !llvm.ptr, %a: !llvm.ptr, %port: i64) {
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %t = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %n = llvm.call @ipa_format(%a, %t, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    func.call @app(%buf, %pos, %t, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %colon = arith.constant 58 : i8
    llvm.store %colon, %t : i8, !llvm.ptr
    func.call @app(%buf, %pos, %t, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @appu(%buf, %pos, %port) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // The output hook: one console line per segment, then the segment goes
  // on.  Runs wherever TCP transmits (task or timer context): the line is
  // built on the stack and written with one serial_out.
  func.func private @trace_seg(%pkt: !llvm.ptr, %src: !llvm.ptr, %dst: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c160 = arith.constant 160 : i64
    %buf = llvm.alloca %c160 x i8 : (i64) -> !llvm.ptr
    %pos = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %pos : i64, !llvm.ptr
    %h = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
    %len = llvm.call @pkt_len(%pkt) : (!llvm.ptr) -> i64
    %p2 = llvm.getelementptr %h[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %p4 = llvm.getelementptr %h[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %p8 = llvm.getelementptr %h[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %p12 = llvm.getelementptr %h[12] : (!llvm.ptr) -> !llvm.ptr, i8
    %p13 = llvm.getelementptr %h[13] : (!llvm.ptr) -> !llvm.ptr, i8
    %p14 = llvm.getelementptr %h[14] : (!llvm.ptr) -> !llvm.ptr, i8
    %sport = llvm.call @be16_ld(%h) : (!llvm.ptr) -> i64
    %dport = llvm.call @be16_ld(%p2) : (!llvm.ptr) -> i64
    %seq = llvm.call @be32_ld(%p4) : (!llvm.ptr) -> i64
    %ack = llvm.call @be32_ld(%p8) : (!llvm.ptr) -> i64
    %win = llvm.call @be16_ld(%p14) : (!llvm.ptr) -> i64
    %ob = llvm.load %p12 : !llvm.ptr -> i8
    %fb = llvm.load %p13 : !llvm.ptr -> i8
    %o = arith.extui %ob : i8 to i64
    %off4 = arith.shrui %o, %c4 : i64
    %hl = arith.muli %off4, %c4 : i64
    %pl0 = arith.subi %len, %hl : i64
    %neg = arith.cmpi slt, %pl0, %c0 : i64
    %pl = arith.select %neg, %c0, %pl0 : i64
    %fl = arith.extui %fb : i8 to i64
    %tt = llvm.mlir.addressof @t_tcp : !llvm.ptr
    func.call @app(%buf, %pos, %tt, %c5) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @appep(%buf, %pos, %src, %sport) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %tg = llvm.mlir.addressof @t_gt : !llvm.ptr
    func.call @app(%buf, %pos, %tg, %c3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @appep(%buf, %pos, %dst, %dport) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    // Flags as tcpdump letters, FIN SYN RST PSH ACK URG (bits 0-5).
    %sp = llvm.getelementptr %tg[0] : (!llvm.ptr) -> !llvm.ptr, i8
    func.call @app(%buf, %pos, %sp, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %fn = llvm.mlir.addressof @f_names : !llvm.ptr
    scf.for %i = %c0 to %c6 step %c1 : i64 {
      %b = arith.shrui %fl, %i : i64
      %bit = arith.andi %b, %c1 : i64
      %set = arith.cmpi ne, %bit, %c0 : i64
      scf.if %set {
        %cp = llvm.getelementptr %fn[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @app(%buf, %pos, %cp, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      }
    }
    %ts = llvm.mlir.addressof @t_seq : !llvm.ptr
    func.call @app(%buf, %pos, %ts, %c5) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @appu(%buf, %pos, %seq) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %ta = llvm.mlir.addressof @t_ack : !llvm.ptr
    func.call @app(%buf, %pos, %ta, %c5) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @appu(%buf, %pos, %ack) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %tw = llvm.mlir.addressof @t_win : !llvm.ptr
    func.call @app(%buf, %pos, %tw, %c5) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @appu(%buf, %pos, %win) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %tl = llvm.mlir.addressof @t_len : !llvm.ptr
    func.call @app(%buf, %pos, %tl, %c5) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @appu(%buf, %pos, %pl) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %mnl = llvm.mlir.addressof @m_nl : !llvm.ptr
    func.call @app(%buf, %pos, %mnl, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %n = llvm.load %pos : !llvm.ptr -> i64
    llvm.call @serial_out(%buf, %n) : (!llvm.ptr, i64) -> ()
    llvm.call @tcp_emit(%pkt, %src, %dst) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  func.func @net_cmd_trace(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %four = arith.cmpi eq, %argc, %c4 : i64
    %stcp = llvm.mlir.addressof @s_tcp : !llvm.ptr
    %istcp = llvm.call @sh_arg_is(%ctx, %c2, %stcp) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %son = llvm.mlir.addressof @s_on : !llvm.ptr
    %soff = llvm.mlir.addressof @s_off : !llvm.ptr
    %ison = llvm.call @sh_arg_is(%ctx, %c3, %son) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isoff = llvm.call @sh_arg_is(%ctx, %c3, %soff) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %which = arith.ori %ison, %isoff : i1
    %a0 = arith.andi %four, %istcp : i1
    %ok = arith.andi %a0, %which : i1
    %r = scf.if %ok -> (i64) {
      %fp = work.fn_addr @trace_seg
      %z = llvm.mlir.zero : !llvm.ptr
      %h = arith.select %ison, %fp, %z : !llvm.ptr
      llvm.call @tcp_set_output_hook(%h) : (!llvm.ptr) -> ()
      %m = llvm.mlir.addressof @m_trace : !llvm.ptr
      func.call @str(%ctx, %m) : (!llvm.ptr, !llvm.ptr) -> ()
      %st = arith.select %ison, %son, %soff : !llvm.ptr
      func.call @str(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %u = func.call @usage(%ctx) : (!llvm.ptr) -> i64
      scf.yield %u : i64
    }
    return %r : i64
  }

  //===-- net loss ----------------------------------------------------------===//

  func.func @net_cmd_loss(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %three = arith.cmpi eq, %argc, %c3 : i64
    %v:2 = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %v_z = arith.constant 0 : i64
    %v_ok = arith.cmpi eq, %v#1, %v_z : i64
    %ok = arith.andi %three, %v_ok : i1
    %ep = llvm.call @h3_endpoint() : () -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %noep = llvm.icmp "eq" %ep, %null : !llvm.ptr
    %m = llvm.mlir.addressof @e_loss : !llvm.ptr
    %r = scf.if %ok -> (i64) {
      %r2 = scf.if %noep -> (i64) {
        %f = llvm.call @sh_fail(%ctx, %m, %enoent) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        llvm.call @quic_ep_set_drop(%ep, %v#0) : (!llvm.ptr, i64) -> ()
        %off = arith.cmpi eq, %v#0, %c0 : i64
        scf.if %off {
          %mo = llvm.mlir.addressof @m_lossoff : !llvm.ptr
          func.call @str(%ctx, %mo) : (!llvm.ptr, !llvm.ptr) -> ()
        } else {
          %ml = llvm.mlir.addressof @m_loss : !llvm.ptr
          func.call @str(%ctx, %ml) : (!llvm.ptr, !llvm.ptr) -> ()
          %u = llvm.call @sh_putu(%ctx, %v#0) : (!llvm.ptr, i64) -> i64
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
        }
        scf.yield %c0 : i64
      }
      scf.yield %r2 : i64
    } else {
      %f = llvm.call @sh_fail(%ctx, %m, %einval) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    }
    return %r : i64
  }

  //===-- net wait ----------------------------------------------------------===//

  func.func @net_cmd_wait(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %ms = arith.constant 1000000 : i64
    %dflt = arith.constant 10000 : i64
    %einval = arith.constant -22 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %hasv = arith.cmpi eq, %argc, %c3 : i64
    %two = arith.cmpi eq, %argc, %c2 : i64
    %v:2 = scf.if %hasv -> (i64, i1) {
      %x:2 = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
      %x_z = arith.constant 0 : i64
      %x_ok = arith.cmpi eq, %x#1, %x_z : i64
      scf.yield %x#0, %x_ok : i64, i1
    } else {
      scf.yield %dflt, %two : i64, i1
    }
    %m = llvm.mlir.addressof @e_wait : !llvm.ptr
    %r = scf.if %v#1 -> (i64) {
      %t = arith.muli %v#0, %ms : i64
      %e = llvm.call @dhcp_wait(%t) : (i64) -> i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      %r2 = scf.if %ok -> (i64) {
        %mb = llvm.mlir.addressof @m_bound : !llvm.ptr
        func.call @str(%ctx, %mb) : (!llvm.ptr, !llvm.ptr) -> ()
        scf.yield %c0 : i64
      } else {
        %f = llvm.call @sh_fail(%ctx, %m, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      }
      scf.yield %r2 : i64
    } else {
      %f = llvm.call @sh_fail(%ctx, %m, %einval) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    }
    return %r : i64
  }

  //===-- net cc ------------------------------------------------------------===//

  func.func @net_cmd_cc(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %sp = arith.constant 32 : i8
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %m = llvm.mlir.addressof @e_cc : !llvm.ptr
    %set = arith.cmpi eq, %argc, %c3 : i64
    %e = scf.if %set -> (i64) {
      %a = llvm.call @sh_arg(%ctx, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
      %l = llvm.call @sh_arglen(%ctx, %c2) : (!llvm.ptr, i64) -> i64
      %id = llvm.call @cc_by_name(%a, %l) : (!llvm.ptr, i64) -> i64
      %ok = arith.cmpi sge, %id, %c0 : i64
      %x = scf.if %ok -> (i64) {
        %y = llvm.call @cc_set_default(%id) : (i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %id : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %bad = arith.cmpi slt, %e, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %m, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %mc = llvm.mlir.addressof @m_cc : !llvm.ptr
      func.call @str(%ctx, %mc) : (!llvm.ptr, !llvm.ptr) -> ()
      %d = llvm.call @cc_default() : () -> i64
      %dn = llvm.call @cc_name(%d) : (i64) -> !llvm.ptr
      func.call @str(%ctx, %dn) : (!llvm.ptr, !llvm.ptr) -> ()
      %mo = llvm.mlir.addressof @m_ccopen : !llvm.ptr
      func.call @str(%ctx, %mo) : (!llvm.ptr, !llvm.ptr) -> ()
      %n = layout.constant @CC_COUNT
      scf.for %i = %c0 to %n step %c1 : i64 {
        %later = arith.cmpi sgt, %i, %c0 : i64
        scf.if %later {
          %w = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
        }
        %nm = llvm.call @cc_name(%i) : (i64) -> !llvm.ptr
        func.call @str(%ctx, %nm) : (!llvm.ptr, !llvm.ptr) -> ()
        %w2 = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
        %k = llvm.call @cc_inits(%i) : (i64) -> i64
        %u = llvm.call @sh_putu(%ctx, %k) : (!llvm.ptr, i64) -> i64
      }
      %mcl = llvm.mlir.addressof @m_ccclose : !llvm.ptr
      func.call @str(%ctx, %mcl) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  //===-- net join ----------------------------------------------------------===//

  // Address argument i into out16: true when it parses.
  func.func private @arga(%ctx: !llvm.ptr, %i: i64, %out: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %p = llvm.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %n = llvm.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
    %e = llvm.call @ipa_parse(%p, %n, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    return %ok : i1
  }

  func.func @net_cmd_join(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c126 = arith.constant 126 : i64
    %c512 = arith.constant 512 : i64
    %c3600 = arith.constant 3600 : i64
    %c65535 = arith.constant 65535 : i64
    %sec = arith.constant 1000000000 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %etimedout = arith.constant -110 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %em = llvm.mlir.addressof @e_join : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %lo = arith.cmpi uge, %argc, %c4 : i64
    %hi = arith.cmpi ule, %argc, %c6 : i64
    %nargs = arith.andi %lo, %hi : i1
    %g = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %src = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    %gok = scf.if %nargs -> (i1) {
      %x = func.call @arga(%ctx, %c2, %g) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      scf.yield %x : i1
    } else {
      scf.yield %false : i1
    }
    %port:2 = scf.if %gok -> (i64, i1) {
      %x:2 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
      %x_z = arith.constant 0 : i64
      %x_ok = arith.cmpi eq, %x#1, %x_z : i64
      scf.yield %x#0, %x_ok : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %has5 = arith.cmpi uge, %argc, %c5 : i64
    %secs:2 = scf.if %has5 -> (i64, i1) {
      %x:2 = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
      %x_z = arith.constant 0 : i64
      %x_ok = arith.cmpi eq, %x#1, %x_z : i64
      scf.yield %x#0, %x_ok : i64, i1
    } else {
      scf.yield %c10, %true : i64, i1
    }
    %has6 = arith.cmpi eq, %argc, %c6 : i64
    %sok = scf.if %has6 -> (i1) {
      %x = func.call @arga(%ctx, %c5, %src) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      scf.yield %x : i1
    } else {
      scf.yield %true : i1
    }
    %sp = arith.select %has6, %src, %null : !llvm.ptr
    %p0 = arith.cmpi ugt, %port#0, %c0 : i64
    %p1 = arith.cmpi ule, %port#0, %c65535 : i64
    %t0 = arith.cmpi uge, %secs#0, %c1 : i64
    %t1 = arith.cmpi ule, %secs#0, %c3600 : i64
    %a1 = arith.andi %port#1, %p0 : i1
    %a2 = arith.andi %a1, %p1 : i1
    %a3 = arith.andi %secs#1, %t0 : i1
    %a4 = arith.andi %a3, %t1 : i1
    %a5 = arith.andi %a2, %a4 : i1
    %a6 = arith.andi %a5, %sok : i1
    %valid = arith.andi %a6, %gok : i1
    %r = scf.if %valid -> (i64) {
      %s = llvm.call @udp_open() : () -> !llvm.ptr
      %nos = llvm.icmp "eq" %s, %null : !llvm.ptr
      %x = scf.if %nos -> (i64) {
        %f = llvm.call @sh_fail(%ctx, %em, %enomem) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        // Other listeners of the group may share the port.
        llvm.call @udp_set_reuse(%s, %c1) : (!llvm.ptr, i64) -> ()
        %b = llvm.call @udp_bind(%s, %null, %port#0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %bok = arith.cmpi eq, %b, %c0 : i64
        %j = scf.if %bok -> (i64) {
          %y = llvm.call @udp_join_group(%s, %g, %sp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
          scf.yield %y : i64
        } else {
          scf.yield %b : i64
        }
        %jok = arith.cmpi eq, %j, %c0 : i64
        %y = scf.if %jok -> (i64) {
          %mj = llvm.mlir.addressof @m_joined : !llvm.ptr
          func.call @str(%ctx, %mj) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @addr(%ctx, %g) : (!llvm.ptr, !llvm.ptr) -> ()
          %mp = llvm.mlir.addressof @m_jport : !llvm.ptr
          func.call @str(%ctx, %mp) : (!llvm.ptr, !llvm.ptr) -> ()
          %u0 = llvm.call @sh_putu(%ctx, %port#0) : (!llvm.ptr, i64) -> i64
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
          %buf = llvm.alloca %c512 x i8 : (i64) -> !llvm.ptr
          %from = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
          %fport = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
          %t0n = llvm.call @monotonic_ns() : () -> i64
          %span = arith.muli %secs#0, %sec : i64
          %dl = arith.addi %t0n, %span : i64
          // (datagrams, done)
          %got:2 = scf.while (%k = %c0, %done = %false) : (i64, i1) -> (i64, i1) {
            %go = arith.xori %done, %true : i1
            scf.condition(%go) %k, %done : i64, i1
          } do {
          ^bb0(%k: i64, %d: i1):
            %now = llvm.call @monotonic_ns() : () -> i64
            %rem = arith.subi %dl, %now : i64
            %late = arith.cmpi sle, %rem, %c0 : i64
            %res:2 = scf.if %late -> (i64, i1) {
              scf.yield %k, %true : i64, i1
            } else {
              %n = llvm.call @udp_recvfrom(%s, %buf, %c512, %from, %fport, %rem) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
              %isdata = arith.cmpi sge, %n, %c0 : i64
              %out:2 = scf.if %isdata -> (i64, i1) {
                func.call @addr(%ctx, %from) : (!llvm.ptr, !llvm.ptr) -> ()
                func.call @str(%ctx, %mp) : (!llvm.ptr, !llvm.ptr) -> ()
                %fp = llvm.load %fport : !llvm.ptr -> i64
                %u1 = llvm.call @sh_putu(%ctx, %fp) : (!llvm.ptr, i64) -> i64
                %mc = llvm.mlir.addressof @m_colsp : !llvm.ptr
                func.call @str(%ctx, %mc) : (!llvm.ptr, !llvm.ptr) -> ()
                %u2 = llvm.call @sh_putu(%ctx, %n) : (!llvm.ptr, i64) -> i64
                %mb = llvm.mlir.addressof @m_bytes : !llvm.ptr
                func.call @str(%ctx, %mb) : (!llvm.ptr, !llvm.ptr) -> ()
                scf.for %i = %c0 to %n step %c1 : i64 {
                  %bp = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  %b8 = llvm.load %bp : !llvm.ptr -> i8
                  %bv = arith.extui %b8 : i8 to i64
                  %pr0 = arith.cmpi uge, %bv, %c32 : i64
                  %pr1 = arith.cmpi ule, %bv, %c126 : i64
                  %pr = arith.andi %pr0, %pr1 : i1
                  %dot = arith.constant 46 : i8
                  %ch = arith.select %pr, %b8, %dot : i8
                  llvm.store %ch, %bp : i8, !llvm.ptr
                }
                %w = llvm.call @sh_write(%ctx, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
                func.call @nl(%ctx) : (!llvm.ptr) -> ()
                %k1 = arith.addi %k, %c1 : i64
                scf.yield %k1, %false : i64, i1
              } else {
                %other = arith.cmpi ne, %n, %etimedout : i64
                scf.if %other {
                  %f = llvm.call @sh_fail(%ctx, %em, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
                }
                scf.yield %k, %true : i64, i1
              }
              scf.yield %out#0, %out#1 : i64, i1
            }
            scf.yield %res#0, %res#1 : i64, i1
          }
          %lv = llvm.call @udp_leave_group(%s, %g, %sp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
          %ml = llvm.mlir.addressof @m_left : !llvm.ptr
          func.call @str(%ctx, %ml) : (!llvm.ptr, !llvm.ptr) -> ()
          %u3 = llvm.call @sh_putu(%ctx, %got#0) : (!llvm.ptr, i64) -> i64
          %md = llvm.mlir.addressof @m_dgrams : !llvm.ptr
          func.call @str(%ctx, %md) : (!llvm.ptr, !llvm.ptr) -> ()
          scf.yield %c0 : i64
        } else {
          %f = llvm.call @sh_fail(%ctx, %em, %j) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %f : i64
        }
        llvm.call @udp_close(%s) : (!llvm.ptr) -> ()
        scf.yield %y : i64
      }
      scf.yield %x : i64
    } else {
      %f = llvm.call @sh_fail(%ctx, %em, %einval) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    }
    return %r : i64
  }
}
