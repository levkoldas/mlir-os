// `net msg`: the private message transport (net/msg.mlir, Noise IK over
// UDP) from the shell, on one shell-owned endpoint.  Static public keys
// print and parse in base32 (RFC 4648 §6, 56 characters with padding;
// lib/text/base32.mlir).
//   net msg open [port]           create the endpoint (msg_init: a fresh
//                                 static key from the RNG; port 0 or none:
//                                 ephemeral) and print it as "msg: key
//                                 <base32> port <p>"
//   net msg key                   the same line for the open endpoint
//   net msg peer <key> [<ip> <port>]
//                                 accept / reach that static key
//                                 (msg_add_peer; without an address the
//                                 peer's endpoint is learnt on contact)
//   net msg send <key> <text...>  one message, the words joined by spaces
//                                 (msg_send; handshake as needed, delivery
//                                 acknowledged within 5 s)
//   net msg recv [ms]             the next message (msg_recv_view, 5000 ms
//                                 by default; written from the transport's
//                                 buffer, then msg_release): "msg: <key>:
//                                 <text>"
//   net msg stat                  the 20 msg_stat counters
//   net msg close                 msg_close
// Without an open endpoint the other subcommands fail with ENOENT.
// The endpoint pointer is a global the commands load with acquire; `open`
// and `close` publish it with a release store.  All O(1) beside the
// message bytes.
module {
  llvm.mlir.global external constant @sh_usage_net() : !llvm.array<0 x i8>
  llvm.mlir.global internal @msg_ep(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @s_open("open\00")
  llvm.mlir.global internal constant @s_key("key\00")
  llvm.mlir.global internal constant @s_peer("peer\00")
  llvm.mlir.global internal constant @s_send("send\00")
  llvm.mlir.global internal constant @s_recv("recv\00")
  llvm.mlir.global internal constant @s_stat("stat\00")
  llvm.mlir.global internal constant @s_close("close\00")
  llvm.mlir.global internal constant @e_msg("net msg\00")
  llvm.mlir.global internal constant @m_key("msg: key \00")
  llvm.mlir.global internal constant @m_port(" port \00")
  llvm.mlir.global internal constant @m_from("msg: \00")
  llvm.mlir.global internal constant @m_sep(": \00")
  llvm.mlir.global internal constant @m_ok("msg: ok\0A\00")
  llvm.mlir.global internal constant @m_stat("msg: \00")
  llvm.mlir.global internal constant @n_stat("delivered=\00rejected=\00inits_answered=\00handshakes=\00hs_rejected=\00inbox_overflow=\00hs_queue_overflow=\00sent=\00frags_sent=\00retransmits=\00rtos=\00sack_lost=\00dup_frags=\00acks_sent=\00acks_rcvd=\00budget_drops=\00grant_waits=\00cwnd_cuts=\00send_failed=\00congested_rcvd=\00")

  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @strlen(!llvm.ptr) -> i64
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
  llvm.func @ipa_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @b32_encode(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @b32_decode(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @msg_init(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @msg_close(!llvm.ptr)
  llvm.func @msg_public_key(!llvm.ptr, !llvm.ptr)
  llvm.func @msg_local_port(!llvm.ptr) -> i64
  llvm.func @msg_add_peer(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @msg_send(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @msg_recv_view(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @msg_release(!llvm.ptr)
  llvm.func @msg_stat(!llvm.ptr, i64) -> i64

  func.func private @sh_arg_join_into(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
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
  func.func private @fail(%ctx: !llvm.ptr, %e: i64) -> i64 {
    %m = llvm.mlir.addressof @e_msg : !llvm.ptr
    %f = llvm.call @sh_fail(%ctx, %m, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %f : i64
  }
  func.func private @ep() -> !llvm.ptr {
    %g = llvm.mlir.addressof @msg_ep : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %p = llvm.inttoptr %v : i64 to !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @set_ep(%p: !llvm.ptr) {
    %g = llvm.mlir.addressof @msg_ep : !llvm.ptr
    %v = llvm.ptrtoint %p : !llvm.ptr to i64
    llvm.store %v, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }
  // A 32-byte key in base32.
  func.func private @putkey(%ctx: !llvm.ptr, %key: !llvm.ptr) {
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %t = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %n = llvm.call @b32_encode(%key, %c32, %t) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %w = llvm.call @sh_write(%ctx, %t, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return
  }
  // Argument i as a base32 static key into out32: ok.
  func.func private @argkey(%ctx: !llvm.ptr, %i: i64, %out: !llvm.ptr) -> i1 {
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %c56 = arith.constant 56 : i64
    %p = llvm.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %n = llvm.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
    %is56 = arith.cmpi eq, %n, %c56 : i64
    %r = scf.if %is56 -> (i1) {
      %t = llvm.alloca %c40 x i8 : (i64) -> !llvm.ptr
      %k = llvm.call @b32_decode(%p, %n, %t) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %k, %c32 : i64
      scf.if %ok {
        %x = llvm.call @memcpy(%out, %t, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      scf.yield %ok : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }
  func.func private @show(%ctx: !llvm.ptr, %ep: !llvm.ptr) {
    %c32 = arith.constant 32 : i64
    %k = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    llvm.call @msg_public_key(%ep, %k) : (!llvm.ptr, !llvm.ptr) -> ()
    %mk = llvm.mlir.addressof @m_key : !llvm.ptr
    func.call @str(%ctx, %mk) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @putkey(%ctx, %k) : (!llvm.ptr, !llvm.ptr) -> ()
    %mp = llvm.mlir.addressof @m_port : !llvm.ptr
    func.call @str(%ctx, %mp) : (!llvm.ptr, !llvm.ptr) -> ()
    %port = llvm.call @msg_local_port(%ep) : (!llvm.ptr) -> i64
    %u = llvm.call @sh_putu(%ctx, %port) : (!llvm.ptr, i64) -> i64
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return
  }

  // Subcommands with an open endpoint; sel: 2 key, 3 peer, 4 send, 5 recv,
  // 6 stat, 7 close.
  func.func private @with_ep(%ctx: !llvm.ptr, %ep: !llvm.ptr, %sel: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c32 = arith.constant 32 : i64
    %c65535 = arith.constant 65535 : i64
    %cap = arith.constant 4096 : i64
    %t5 = arith.constant 5000000000 : i64
    %ms = arith.constant 1000000 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %key = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %seli = arith.index_cast %sel : i64 to index
    %r = scf.index_switch %seli -> i64
    case 2 {
      func.call @show(%ctx, %ep) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    case 3 {
      %kok = func.call @argkey(%ctx, %c3, %key) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %a4 = arith.cmpi eq, %argc, %c4 : i64
      %a6 = arith.cmpi eq, %argc, %c6 : i64
      %addr = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
      %e = scf.if %a6 -> (i64) {
        %ip = llvm.call @sh_arg(%ctx, %c4) : (!llvm.ptr, i64) -> !llvm.ptr
        %ipl = llvm.call @sh_arglen(%ctx, %c4) : (!llvm.ptr, i64) -> i64
        %pe = llvm.call @ipa_parse(%ip, %ipl, %addr) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %p:2 = func.call @sh_arg_u64(%ctx, %c5) : (!llvm.ptr, i64) -> (i64, i64)
        %p_z = arith.constant 0 : i64
        %p_ok = arith.cmpi eq, %p#1, %p_z : i64
        %pz = arith.cmpi ne, %p#0, %c0 : i64
        %pb = arith.cmpi ule, %p#0, %c65535 : i64
        %aok = arith.cmpi eq, %pe, %c0 : i64
        %o1 = arith.andi %p_ok, %pz : i1
        %o2 = arith.andi %pb, %aok : i1
        %o3 = arith.andi %o1, %o2 : i1
        %ok = arith.andi %o3, %kok : i1
        %x = scf.if %ok -> (i64) {
          %y = llvm.call @msg_add_peer(%ep, %key, %addr, %p#0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %y : i64
        } else {
          scf.yield %einval : i64
        }
        scf.yield %x : i64
      } else {
        %ok = arith.andi %a4, %kok : i1
        %x = scf.if %ok -> (i64) {
          %y = llvm.call @msg_add_peer(%ep, %key, %null, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %y : i64
        } else {
          scf.yield %einval : i64
        }
        scf.yield %x : i64
      }
      %bad = arith.cmpi ne, %e, %c0 : i64
      %x = scf.if %bad -> (i64) {
        %f = func.call @fail(%ctx, %e) : (!llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %mo = llvm.mlir.addressof @m_ok : !llvm.ptr
        func.call @str(%ctx, %mo) : (!llvm.ptr, !llvm.ptr) -> ()
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    }
    case 4 {
      %kok = func.call @argkey(%ctx, %c3, %key) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %has = arith.cmpi uge, %argc, %c5 : i64
      %ok = arith.andi %kok, %has : i1
      %x = scf.if %ok -> (i64) {
        // The words from argument 4 on, joined by single spaces.
        %buf = llvm.alloca %cap x i8 : (i64) -> !llvm.ptr
        %room = arith.subi %cap, %c1 : i64
        %n = func.call @sh_arg_join_into(%ctx, %c4, %buf, %room) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %e = llvm.call @msg_send(%ep, %key, %buf, %n, %t5) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %bad = arith.cmpi ne, %e, %c0 : i64
        %y = scf.if %bad -> (i64) {
          %f = func.call @fail(%ctx, %e) : (!llvm.ptr, i64) -> i64
          scf.yield %f : i64
        } else {
          %mo = llvm.mlir.addressof @m_ok : !llvm.ptr
          func.call @str(%ctx, %mo) : (!llvm.ptr, !llvm.ptr) -> ()
          scf.yield %c0 : i64
        }
        scf.yield %y : i64
      } else {
        %f = func.call @fail(%ctx, %einval) : (!llvm.ptr, i64) -> i64
        scf.yield %f : i64
      }
      scf.yield %x : i64
    }
    case 5 {
      %has = arith.cmpi eq, %argc, %c4 : i64
      %v:2 = scf.if %has -> (i64, i1) {
        %a:2 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
        %a_z = arith.constant 0 : i64
        %a_ok = arith.cmpi eq, %a#1, %a_z : i64
        scf.yield %a#0, %a_ok : i64, i1
      } else {
        %d = arith.constant 5000 : i64
        %t = arith.constant true
        scf.yield %d, %t : i64, i1
      }
      %x = scf.if %v#1 -> (i64) {
        %tmo = arith.muli %v#0, %ms : i64
        %vp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
        %n = llvm.call @msg_recv_view(%ep, %key, %vp, %tmo) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
        %got = arith.cmpi sge, %n, %c0 : i64
        %y = scf.if %got -> (i64) {
          %buf = llvm.load %vp : !llvm.ptr -> !llvm.ptr
          %mf = llvm.mlir.addressof @m_from : !llvm.ptr
          func.call @str(%ctx, %mf) : (!llvm.ptr, !llvm.ptr) -> ()
          func.call @putkey(%ctx, %key) : (!llvm.ptr, !llvm.ptr) -> ()
          %msep = llvm.mlir.addressof @m_sep : !llvm.ptr
          func.call @str(%ctx, %msep) : (!llvm.ptr, !llvm.ptr) -> ()
          %w = llvm.call @sh_write(%ctx, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
          llvm.call @msg_release(%buf) : (!llvm.ptr) -> ()
          scf.yield %c0 : i64
        } else {
          %f = func.call @fail(%ctx, %n) : (!llvm.ptr, i64) -> i64
          scf.yield %f : i64
        }
        scf.yield %y : i64
      } else {
        %f = func.call @fail(%ctx, %einval) : (!llvm.ptr, i64) -> i64
        scf.yield %f : i64
      }
      scf.yield %x : i64
    }
    case 6 {
      %mt = llvm.mlir.addressof @m_stat : !llvm.ptr
      func.call @str(%ctx, %mt) : (!llvm.ptr, !llvm.ptr) -> ()
      %names = llvm.mlir.addressof @n_stat : !llvm.ptr
      %spc = arith.constant 32 : i8
      %end = scf.for %i = %c0 to %c20 step %c1 iter_args(%p = %names) -> (!llvm.ptr) : i64 {
        %first = arith.cmpi eq, %i, %c0 : i64
        scf.if %first {
        } else {
          %s = llvm.call @sh_putc(%ctx, %spc) : (!llvm.ptr, i8) -> i64
        }
        func.call @str(%ctx, %p) : (!llvm.ptr, !llvm.ptr) -> ()
        %v = llvm.call @msg_stat(%ep, %i) : (!llvm.ptr, i64) -> i64
        %u = llvm.call @sh_putu(%ctx, %v) : (!llvm.ptr, i64) -> i64
        %l = llvm.call @strlen(%p) : (!llvm.ptr) -> i64
        %l1 = arith.addi %l, %c1 : i64
        %q = llvm.getelementptr %p[%l1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        scf.yield %q : !llvm.ptr
      }
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    case 7 {
      func.call @set_ep(%null) : (!llvm.ptr) -> ()
      llvm.call @msg_close(%ep) : (!llvm.ptr) -> ()
      %mo = llvm.mlir.addressof @m_ok : !llvm.ptr
      func.call @str(%ctx, %mo) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    default {
      %u = llvm.mlir.addressof @sh_usage_net : !llvm.ptr
      %f = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %f : i64
    }
    return %r : i64
  }

  func.func @net_cmd_msg(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %ebusy = arith.constant -16 : i64
    %enoent = arith.constant -2 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %sopen = llvm.mlir.addressof @s_open : !llvm.ptr
    %isopen = llvm.call @sh_arg_is(%ctx, %c2, %sopen) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %ep = func.call @ep() : () -> !llvm.ptr
    %have = llvm.icmp "ne" %ep, %null : !llvm.ptr
    %r = scf.if %isopen -> (i64) {
      %r2 = scf.if %have -> (i64) {
        %f = func.call @fail(%ctx, %ebusy) : (!llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %hasp = arith.cmpi eq, %argc, %c4 : i64
        %p:2 = scf.if %hasp -> (i64, i1) {
          %a:2 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
          %a_z = arith.constant 0 : i64
          %a_ok = arith.cmpi eq, %a#1, %a_z : i64
          scf.yield %a#0, %a_ok : i64, i1
        } else {
          %t = arith.constant true
          scf.yield %c0, %t : i64, i1
        }
        %r3 = scf.if %p#1 -> (i64) {
          %e = llvm.call @msg_init(%null, %p#0) : (!llvm.ptr, i64) -> !llvm.ptr
          %ok = llvm.icmp "ne" %e, %null : !llvm.ptr
          %r4 = scf.if %ok -> (i64) {
            func.call @set_ep(%e) : (!llvm.ptr) -> ()
            func.call @show(%ctx, %e) : (!llvm.ptr, !llvm.ptr) -> ()
            scf.yield %c0 : i64
          } else {
            %f = func.call @fail(%ctx, %enomem) : (!llvm.ptr, i64) -> i64
            scf.yield %f : i64
          }
          scf.yield %r4 : i64
        } else {
          %f = func.call @fail(%ctx, %einval) : (!llvm.ptr, i64) -> i64
          scf.yield %f : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    } else {
      %s2 = llvm.mlir.addressof @s_key : !llvm.ptr
      %s3 = llvm.mlir.addressof @s_peer : !llvm.ptr
      %s4 = llvm.mlir.addressof @s_send : !llvm.ptr
      %s5 = llvm.mlir.addressof @s_recv : !llvm.ptr
      %s6 = llvm.mlir.addressof @s_stat : !llvm.ptr
      %s7 = llvm.mlir.addressof @s_close : !llvm.ptr
      %i2 = llvm.call @sh_arg_is(%ctx, %c2, %s2) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %i3 = llvm.call @sh_arg_is(%ctx, %c2, %s3) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %i4 = llvm.call @sh_arg_is(%ctx, %c2, %s4) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %i5 = llvm.call @sh_arg_is(%ctx, %c2, %s5) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %i6 = llvm.call @sh_arg_is(%ctx, %c2, %s6) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %i7 = llvm.call @sh_arg_is(%ctx, %c2, %s7) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %k0 = arith.constant 0 : i64
      %k2 = arith.constant 2 : i64
      %k3 = arith.constant 3 : i64
      %k4 = arith.constant 4 : i64
      %k5 = arith.constant 5 : i64
      %k6 = arith.constant 6 : i64
      %k7 = arith.constant 7 : i64
      %t7 = arith.select %i7, %k7, %k0 : i64
      %t6 = arith.select %i6, %k6, %t7 : i64
      %t5 = arith.select %i5, %k5, %t6 : i64
      %t4 = arith.select %i4, %k4, %t5 : i64
      %t3 = arith.select %i3, %k3, %t4 : i64
      %sel = arith.select %i2, %k2, %t3 : i64
      %known = arith.cmpi ne, %sel, %k0 : i64
      %true = arith.constant true
      %closed = arith.xori %have, %true : i1
      %needep = arith.andi %known, %closed : i1
      %r2 = scf.if %needep -> (i64) {
        %f = func.call @fail(%ctx, %enoent) : (!llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %x = func.call @with_ep(%ctx, %ep, %sel) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
}
