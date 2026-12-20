// `net h3`: the HTTP/3 client pool and server from the shell.
//   net h3 [-k] <url>             GET over HTTP/3 (h3_request: the pooled
//                                 connection for the authority when one is
//                                 usable, else a new one); prints the body
//                                 (at most 64 KiB), then "h3: status <s>
//                                 reused <0|1>".  -k: do not verify the
//                                 server certificate (self-signed servers)
//   net h3 [-k] --dgram <url> <text>
//                                 opens the request (h3_request_open), sends
//                                 text as one HTTP Datagram (RFC 9297,
//                                 h3_datagram_send), prints the first one
//                                 received within 3 s as "h3: datagram
//                                 <payload>" (h3_datagram_recv) and ends the
//                                 request (h3_request_close)
//   net h3 close                  GOAWAY and close every pooled connection
//                                 (h3_pool_close_all): "h3: closed <n>"
//   net h3 migrate                move every pooled connection to a new
//                                 local port (h3_pool_migrate): "h3:
//                                 migrated <n>"
//   net h3 server shutdown        graceful shutdown of the server's current
//                                 connections (h3_shutdown, GOAWAY)
//   net h3 server retry <0|1|2>   Retry policy: never, always, under load
//                                 (quic_ep_set_retry)
//   net h3 server early <0|1|2>   0-RTT: off, on, tickets whose context
//                                 changes per connection (h3_early)
//   net h3 server idle <ms>       idle timeout of new connections
//                                 (quic_ep_set_idle)
//   net h3 server cc <name>       congestion controller of new connections
//                                 (quic_ep_set_cc; net/cc.mlir names, e.g.
//                                 ledbat for bulk background downloads)
//   net h3 server limits <conn-window> <stream-window> <bidi> <uni>
//                                 flow-control windows and stream limits of
//                                 new connections (quic_ep_set_limits)
//   net h3 server preferred <port>
//                                 offer a preferred_address on that port
//                                 (quic_ep_set_preferred, RFC 9000 §9.6)
//   net h3 server clientauth <0|1|2>
//                                 client certificates: not requested,
//                                 requested, required (TLS
//                                 CertificateRequest; tls_config_set_client_auth
//                                 on the endpoint's TLS template)
// Server settings apply to connections accepted afterwards.
module {
  llvm.mlir.global external constant @sh_usage_net() : !llvm.array<0 x i8>
  llvm.mlir.global internal constant @s_k("-k\00")
  llvm.mlir.global internal constant @s_dgram("--dgram\00")
  llvm.mlir.global internal constant @s_close("close\00")
  llvm.mlir.global internal constant @s_migrate("migrate\00")
  llvm.mlir.global internal constant @s_server("server\00")
  llvm.mlir.global internal constant @s_shutdown("shutdown\00")
  llvm.mlir.global internal constant @s_retry("retry\00")
  llvm.mlir.global internal constant @s_early("early\00")
  llvm.mlir.global internal constant @s_idle("idle\00")
  llvm.mlir.global internal constant @s_cc("cc\00")
  llvm.mlir.global internal constant @s_limits("limits\00")
  llvm.mlir.global internal constant @s_preferred("preferred\00")
  llvm.mlir.global internal constant @s_clientauth("clientauth\00")
  llvm.mlir.global internal constant @e_h3("net h3\00")
  llvm.mlir.global internal constant @e_srv("net h3 server\00")
  llvm.mlir.global internal constant @m_status("h3: status \00")
  llvm.mlir.global internal constant @m_reused(" reused \00")
  llvm.mlir.global internal constant @m_dgram("h3: datagram \00")
  llvm.mlir.global internal constant @m_closed("h3: closed \00")
  llvm.mlir.global internal constant @m_migrated("h3: migrated \00")
  llvm.mlir.global internal constant @m_ok("h3 server: ok\0A\00")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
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
  llvm.func @h3_request(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @h3_request_open(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @h3_request_close(!llvm.ptr) -> i64
  llvm.func @h3_datagram_send(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @h3_datagram_recv(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @h3_pool_close_all() -> i64
  llvm.func @h3_pool_migrate() -> i64
  llvm.func @h3_shutdown() -> i64
  llvm.func @h3_early(i64) -> i64
  llvm.func @h3_endpoint() -> !llvm.ptr
  llvm.func @quic_ep_set_retry(!llvm.ptr, i64) -> i64
  llvm.func @quic_ep_set_idle(!llvm.ptr, i64)
  llvm.func @quic_ep_set_cc(!llvm.ptr, i64) -> i64
  llvm.func @cc_by_name(!llvm.ptr, i64) -> i64
  llvm.func @quic_ep_set_limits(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @quic_ep_set_preferred(!llvm.ptr, i64) -> i64
  llvm.func @tls_config_set_client_auth(!llvm.ptr, i64) -> i64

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
  func.func private @usage(%ctx: !llvm.ptr) -> i64 {
    %u = llvm.mlir.addressof @sh_usage_net : !llvm.ptr
    %r = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }
  // 0 -> nothing; an error -> "net h3: <errno>" status 1.
  func.func private @result(%ctx: !llvm.ptr, %m: !llvm.ptr, %e: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %bad = arith.cmpi slt, %e, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %m, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // GET <url>; argument i is the URL.
  func.func private @get(%ctx: !llvm.ptr, %i: i64, %flags: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %cap = arith.constant 65536 : i64
    %url = llvm.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %ul = llvm.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
    %rsz = layout.size @h3_req
    %req = llvm.call @alloc_zeroed(%rsz) : (i64) -> !llvm.ptr
    %body = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %oz = llvm.mlir.zero : !llvm.ptr
    %o0 = llvm.icmp "eq" %body, %oz : !llvm.ptr
    %o1 = llvm.icmp "eq" %req, %oz : !llvm.ptr
    %oa1 = arith.ori %o0, %o1 : i1
    cf.cond_br %oa1, ^oom, ^go
  ^oom:
    llvm.call @free(%body) : (!llvm.ptr) -> ()
    llvm.call @free(%req) : (!llvm.ptr) -> ()
    %oe = arith.constant -12 : i64
    %om = llvm.mlir.addressof @e_h3 : !llvm.ptr
    %of = llvm.call @sh_fail(%ctx, %om, %oe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %of : i64
  ^go:
    layout.store %flags, %req, @h3_req::@flags : i64, !llvm.ptr
    %st = llvm.call @h3_request(%url, %ul, %req, %body, %cap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi sge, %st, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %n = layout.load %req, @h3_req::@body_len : !llvm.ptr -> i64
      %k = arith.minui %n, %cap : i64
      %w = llvm.call @sh_write(%ctx, %body, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      %ms = llvm.mlir.addressof @m_status : !llvm.ptr
      func.call @str(%ctx, %ms) : (!llvm.ptr, !llvm.ptr) -> ()
      %u = llvm.call @sh_putu(%ctx, %st) : (!llvm.ptr, i64) -> i64
      %mr = llvm.mlir.addressof @m_reused : !llvm.ptr
      func.call @str(%ctx, %mr) : (!llvm.ptr, !llvm.ptr) -> ()
      %ru = layout.load %req, @h3_req::@reused : !llvm.ptr -> i64
      %u2 = llvm.call @sh_putu(%ctx, %ru) : (!llvm.ptr, i64) -> i64
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %m = llvm.mlir.addressof @e_h3 : !llvm.ptr
      %f = llvm.call @sh_fail(%ctx, %m, %st) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    }
    llvm.call @free(%body) : (!llvm.ptr) -> ()
    llvm.call @free(%req) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // --dgram <url> <text>; argument i is the URL, i + 1 the text.
  func.func private @dgram(%ctx: !llvm.ptr, %i: i64, %flags: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cap = arith.constant 65536 : i64
    %dcap = arith.constant 2048 : i64
    %t3 = arith.constant 3000000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %m = llvm.mlir.addressof @e_h3 : !llvm.ptr
    %url = llvm.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %ul = llvm.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
    %ti = arith.addi %i, %c1 : i64
    %txt = llvm.call @sh_arg(%ctx, %ti) : (!llvm.ptr, i64) -> !llvm.ptr
    %tl = llvm.call @sh_arglen(%ctx, %ti) : (!llvm.ptr, i64) -> i64
    %rsz = layout.size @h3_req
    %req = llvm.call @alloc_zeroed(%rsz) : (i64) -> !llvm.ptr
    %body = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %oz = llvm.mlir.zero : !llvm.ptr
    %o0 = llvm.icmp "eq" %body, %oz : !llvm.ptr
    %o1 = llvm.icmp "eq" %req, %oz : !llvm.ptr
    %oa1 = arith.ori %o0, %o1 : i1
    cf.cond_br %oa1, ^oom, ^go
  ^oom:
    llvm.call @free(%body) : (!llvm.ptr) -> ()
    llvm.call @free(%req) : (!llvm.ptr) -> ()
    %oe = arith.constant -12 : i64
    %om = llvm.mlir.addressof @e_h3 : !llvm.ptr
    %of = llvm.call @sh_fail(%ctx, %om, %oe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %of : i64
  ^go:
    layout.store %flags, %req, @h3_req::@flags : i64, !llvm.ptr
    %hp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.store %null, %hp : !llvm.ptr, !llvm.ptr
    %st = llvm.call @h3_request_open(%url, %ul, %req, %body, %cap, %hp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
    %open = llvm.icmp "ne" %h, %null : !llvm.ptr
    %r = scf.if %open -> (i64) {
      %e = llvm.call @h3_datagram_send(%h, %txt, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %sent = arith.cmpi eq, %e, %c0 : i64
      %e2 = scf.if %sent -> (i64) {
        %buf = llvm.alloca %dcap x i8 : (i64) -> !llvm.ptr
        %n = llvm.call @h3_datagram_recv(%h, %buf, %dcap, %t3) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %got = arith.cmpi sge, %n, %c0 : i64
        scf.if %got {
          %md = llvm.mlir.addressof @m_dgram : !llvm.ptr
          func.call @str(%ctx, %md) : (!llvm.ptr, !llvm.ptr) -> ()
          %w = llvm.call @sh_write(%ctx, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
        }
        %v = arith.select %got, %c0, %n : i64
        scf.yield %v : i64
      } else {
        scf.yield %e : i64
      }
      %cl = llvm.call @h3_request_close(%h) : (!llvm.ptr) -> i64
      %f = func.call @result(%ctx, %m, %e2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %f = llvm.call @sh_fail(%ctx, %m, %st) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    }
    llvm.call @free(%body) : (!llvm.ptr) -> ()
    llvm.call @free(%req) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // net h3 server <setting> ...
  func.func private @server(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %ep = llvm.call @h3_endpoint() : () -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %noep = llvm.icmp "eq" %ep, %null : !llvm.ptr
    %s1 = llvm.mlir.addressof @s_shutdown : !llvm.ptr
    %s2 = llvm.mlir.addressof @s_retry : !llvm.ptr
    %s3 = llvm.mlir.addressof @s_early : !llvm.ptr
    %s4 = llvm.mlir.addressof @s_idle : !llvm.ptr
    %s5 = llvm.mlir.addressof @s_limits : !llvm.ptr
    %s6 = llvm.mlir.addressof @s_preferred : !llvm.ptr
    %is1 = llvm.call @sh_arg_is(%ctx, %c3, %s1) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %is2 = llvm.call @sh_arg_is(%ctx, %c3, %s2) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %is3 = llvm.call @sh_arg_is(%ctx, %c3, %s3) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %is4 = llvm.call @sh_arg_is(%ctx, %c3, %s4) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %is5 = llvm.call @sh_arg_is(%ctx, %c3, %s5) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %is6 = llvm.call @sh_arg_is(%ctx, %c3, %s6) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %s7 = llvm.mlir.addressof @s_clientauth : !llvm.ptr
    %is7 = llvm.call @sh_arg_is(%ctx, %c3, %s7) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %s8 = llvm.mlir.addressof @s_cc : !llvm.ptr
    %is8 = llvm.call @sh_arg_is(%ctx, %c3, %s8) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %a4 = arith.cmpi eq, %argc, %c4 : i64
    %a5 = arith.cmpi eq, %argc, %c5 : i64
    %a8 = arith.cmpi eq, %argc, %c8 : i64
    %v:2 = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
    %v_z = arith.constant 0 : i64
    %v_ok = arith.cmpi eq, %v#1, %v_z : i64
    %ok1 = arith.andi %is1, %a4 : i1
    %one = arith.andi %a5, %v_ok : i1
    %ok2 = arith.andi %is2, %one : i1
    %ok3 = arith.andi %is3, %one : i1
    %ok4 = arith.andi %is4, %one : i1
    %ok6 = arith.andi %is6, %one : i1
    %ok5 = arith.andi %is5, %a8 : i1
    %ok7 = arith.andi %is7, %one : i1
    %ok8 = arith.andi %is8, %a5 : i1
    // Selector: 1 shutdown, 2 retry, 3 early, 4 idle, 5 limits, 6
    // preferred, 7 clientauth, 8 cc.
    %k0 = arith.constant 0 : i64
    %k1 = arith.constant 1 : i64
    %k2 = arith.constant 2 : i64
    %t8 = arith.select %ok8, %c8, %k0 : i64
    %t7 = arith.select %ok7, %c7, %t8 : i64
    %t6 = arith.select %ok6, %c6, %t7 : i64
    %t5 = arith.select %ok5, %c5, %t6 : i64
    %t4 = arith.select %ok4, %c4, %t5 : i64
    %t3 = arith.select %ok3, %c3, %t4 : i64
    %t2 = arith.select %ok2, %k2, %t3 : i64
    %sel = arith.select %ok1, %k1, %t2 : i64
    %known = arith.cmpi ne, %sel, %k0 : i64
    %go = scf.if %noep -> (i64) {
      scf.yield %enoent : i64
    } else {
      %seli = arith.index_cast %sel : i64 to index
      %e = scf.index_switch %seli -> i64
      case 1 {
        %x = llvm.call @h3_shutdown() : () -> i64
        scf.yield %x : i64
      }
      case 2 {
        %x = llvm.call @quic_ep_set_retry(%ep, %v#0) : (!llvm.ptr, i64) -> i64
        scf.yield %x : i64
      }
      case 3 {
        %x = llvm.call @h3_early(%v#0) : (i64) -> i64
        scf.yield %x : i64
      }
      case 4 {
        llvm.call @quic_ep_set_idle(%ep, %v#0) : (!llvm.ptr, i64) -> ()
        scf.yield %c0 : i64
      }
      case 5 {
        %w:2 = func.call @sh_arg_u64(%ctx, %c5) : (!llvm.ptr, i64) -> (i64, i64)
        %w_z = arith.constant 0 : i64
        %w_ok = arith.cmpi eq, %w#1, %w_z : i64
        %b:2 = func.call @sh_arg_u64(%ctx, %c6) : (!llvm.ptr, i64) -> (i64, i64)
        %b_z = arith.constant 0 : i64
        %b_ok = arith.cmpi eq, %b#1, %b_z : i64
        %u:2 = func.call @sh_arg_u64(%ctx, %c7) : (!llvm.ptr, i64) -> (i64, i64)
        %u_z = arith.constant 0 : i64
        %u_ok = arith.cmpi eq, %u#1, %u_z : i64
        %o1 = arith.andi %v_ok, %w_ok : i1
        %o2 = arith.andi %b_ok, %u_ok : i1
        %o = arith.andi %o1, %o2 : i1
        %x = scf.if %o -> (i64) {
          %y = llvm.call @quic_ep_set_limits(%ep, %v#0, %w#0, %b#0, %u#0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          scf.yield %y : i64
        } else {
          scf.yield %einval : i64
        }
        scf.yield %x : i64
      }
      case 6 {
        %x = llvm.call @quic_ep_set_preferred(%ep, %v#0) : (!llvm.ptr, i64) -> i64
        scf.yield %x : i64
      }
      case 7 {
        %cfg = layout.load %ep, @quic_endpoint::@tls_cfg : !llvm.ptr -> !llvm.ptr
        %x = llvm.call @tls_config_set_client_auth(%cfg, %v#0) : (!llvm.ptr, i64) -> i64
        scf.yield %x : i64
      }
      case 8 {
        %na = llvm.call @sh_arg(%ctx, %c4) : (!llvm.ptr, i64) -> !llvm.ptr
        %nl = llvm.call @sh_arglen(%ctx, %c4) : (!llvm.ptr, i64) -> i64
        %id = llvm.call @cc_by_name(%na, %nl) : (!llvm.ptr, i64) -> i64
        %bad = arith.cmpi slt, %id, %c0 : i64
        %x = scf.if %bad -> (i64) {
          scf.yield %id : i64
        } else {
          %y = llvm.call @quic_ep_set_cc(%ep, %id) : (!llvm.ptr, i64) -> i64
          scf.yield %y : i64
        }
        scf.yield %x : i64
      }
      default {
        scf.yield %c0 : i64
      }
      scf.yield %e : i64
    }
    %r = scf.if %known -> (i64) {
      %bad = arith.cmpi slt, %go, %c0 : i64
      %x = scf.if %bad -> (i64) {
        %m = llvm.mlir.addressof @e_srv : !llvm.ptr
        %f = llvm.call @sh_fail(%ctx, %m, %go) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %mo = llvm.mlir.addressof @m_ok : !llvm.ptr
        func.call @str(%ctx, %mo) : (!llvm.ptr, !llvm.ptr) -> ()
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    } else {
      %u = func.call @usage(%ctx) : (!llvm.ptr) -> i64
      scf.yield %u : i64
    }
    return %r : i64
  }

  func.func @net_cmd_h3(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %sclose = llvm.mlir.addressof @s_close : !llvm.ptr
    %smig = llvm.mlir.addressof @s_migrate : !llvm.ptr
    %ssrv = llvm.mlir.addressof @s_server : !llvm.ptr
    %sk = llvm.mlir.addressof @s_k : !llvm.ptr
    %sd = llvm.mlir.addressof @s_dgram : !llvm.ptr
    %isclose = llvm.call @sh_arg_is(%ctx, %c2, %sclose) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %ismig = llvm.call @sh_arg_is(%ctx, %c2, %smig) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %issrv = llvm.call @sh_arg_is(%ctx, %c2, %ssrv) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %three = arith.cmpi eq, %argc, %c3 : i64
    %ge4 = arith.cmpi uge, %argc, %c4 : i64
    %okclose = arith.andi %isclose, %three : i1
    %okmig = arith.andi %ismig, %three : i1
    %oksrv = arith.andi %issrv, %ge4 : i1
    %r = scf.if %okclose -> (i64) {
      %n = llvm.call @h3_pool_close_all() : () -> i64
      %m = llvm.mlir.addressof @m_closed : !llvm.ptr
      func.call @str(%ctx, %m) : (!llvm.ptr, !llvm.ptr) -> ()
      %u = llvm.call @sh_putu(%ctx, %n) : (!llvm.ptr, i64) -> i64
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %r2 = scf.if %okmig -> (i64) {
        %n = llvm.call @h3_pool_migrate() : () -> i64
        %m = llvm.mlir.addressof @m_migrated : !llvm.ptr
        func.call @str(%ctx, %m) : (!llvm.ptr, !llvm.ptr) -> ()
        %u = llvm.call @sh_putu(%ctx, %n) : (!llvm.ptr, i64) -> i64
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
        scf.yield %c0 : i64
      } else {
        %r3 = scf.if %oksrv -> (i64) {
          %x = func.call @server(%ctx) : (!llvm.ptr) -> i64
          scf.yield %x : i64
        } else {
          // [-k] [--dgram] <url> [text]
          %isk = llvm.call @sh_arg_is(%ctx, %c2, %sk) : (!llvm.ptr, i64, !llvm.ptr) -> i1
          %i0 = arith.select %isk, %c3, %c2 : i64
          %flags = arith.extui %isk : i1 to i64
          %isd = llvm.call @sh_arg_is(%ctx, %i0, %sd) : (!llvm.ptr, i64, !llvm.ptr) -> i1
          %i1 = arith.addi %i0, %c1 : i64
          %i2 = arith.addi %i1, %c1 : i64
          %i3 = arith.addi %i2, %c1 : i64
          %getn = arith.cmpi eq, %argc, %i1 : i64
          %dgn = arith.cmpi eq, %argc, %i3 : i64
          %notd = arith.constant true
          %nd = arith.xori %isd, %notd : i1
          %okget = arith.andi %nd, %getn : i1
          %okd = arith.andi %isd, %dgn : i1
          %r4 = scf.if %okget -> (i64) {
            %x = func.call @get(%ctx, %i0, %flags) : (!llvm.ptr, i64, i64) -> i64
            scf.yield %x : i64
          } else {
            %r5 = scf.if %okd -> (i64) {
              %x = func.call @dgram(%ctx, %i1, %flags) : (!llvm.ptr, i64, i64) -> i64
              scf.yield %x : i64
            } else {
              %x = func.call @usage(%ctx) : (!llvm.ptr) -> i64
              scf.yield %x : i64
            }
            scf.yield %r5 : i64
          }
          scf.yield %r4 : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
}
