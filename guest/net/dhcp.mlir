// DHCPv4 client (RFC 2131; options RFC 2132).
//
// A batch-class task runs the client state machine of RFC 2131 §4.4
// (figure 5) on a UDP socket bound to port 68:
//   INIT        broadcast DHCPDISCOVER (flags.BROADCAST, RFC 2131 §4.1),
//               collect the first DHCPOFFER
//   REQUESTING  broadcast DHCPREQUEST with 'requested IP' (50) and
//               'server identifier' (54) of the offer; DHCPACK binds,
//               DHCPNAK restarts
//   BOUND       address (prefix from option 1), on-link route, default
//               route via option 3, DNS servers from option 6 (DNS slots 0
//               and 1) and the NTP server from option 42 (RFC 2132 §8.3,
//               the first address; net_set_ntp_dhcp) are configured; the task
//               sleeps until T1
//   RENEWING    unicast DHCPREQUEST (ciaddr set, no 50/54) to the server
//               until T2
//   REBINDING   broadcast DHCPREQUEST (ciaddr set) until the lease expires;
//               expiry removes the configuration and restarts at INIT
// T1/T2 come from options 58/59, else 0.5 and 0.875 of the lease (option
// 51) (§4.4.5).  Retransmissions (§4.1) wait 4, 8, 16, 32, 64 s with a
// uniform -1..+1 s randomisation; INIT gives up a round after 64 s and
// starts over; REQUESTING returns to INIT after 4 attempts; in RENEWING and
// REBINDING the wait is half the time left to T2 / expiry, at least 60 s
// (§4.4.5).  The transaction id (xid) is random per exchange; replies must
// match op 2 (BOOTREPLY), the xid and our hardware address, and an OFFER
// or ACK must carry a configurable lease (dhcp_parse: yiaddr a unicast
// host address, not 0/8, 127/8 or class D/E, a contiguous mask, not the
// subnet's network or broadcast address up to /30; else -EINVAL, the
// reply is ignored).  Options may also be carried in the 'file'/'sname'
// fields (option 52 overload).
//
// Link changes (RFC 2131 §3.7 leaves a moved client to restart; Linux and
// dhcpcd drop the lease when the carrier goes away).  The stack reports
// every attach and detach of the NIC with dhcp_link (net/stack.mlir,
// hot-plug): one word holds a change count and the up bit.  The client
// waits for an up link, takes the NIC's MAC and runs the state machine
// above; every wait (replies, retransmission and T1 timers) sleeps on one
// wait object that the socket's arrivals (udp_set_notify) and dhcp_link
// signal, so a change ends the wait at once.  The run then removes its
// configuration (address, routes, DNS and NTP servers) and the client
// waits for the next up link, which starts at INIT with the new MAC.
//
// Message (§2, fixed part 236 bytes): op, htype 1, hlen 6, hops, xid,
// secs, flags, ciaddr, yiaddr, siaddr, giaddr, chaddr[16], sname[64],
// file[128], magic cookie 99.130.83.99, options; our messages are padded to
// the 300-byte BOOTP minimum.  Encoding and parsing are O(message length).
//
// API:
//   dhcp_start() -> 0|-EBUSY|-ENOMEM   spawn the client (net_init)
//   dhcp_link(up)                      the stack attached (1) or detached
//       (0) the NIC; O(1)
//   dhcp_wait(timeout_ns) -> 0 bound | -ETIMEDOUT | -ENOMEM   sleeps on
//       the event bus until EV_DHCP_LEASE (no polling)
//   dhcp_lease(out) -> 0|-ENOENT        copy of the current lease
//       (@dhcp_lease, guest/layout/dhcp.mlir)
//   dhcp_build(buf, cap, type, xid, ciaddr, reqip, server, mac) -> len|err
//       reqip/server 0 = option omitted
//   dhcp_parse(msg, len, xid, mac, lease_out) -> message type|-EINVAL
//   dhcp_stat(k): 0 DISCOVERs, 1 REQUESTs, 2 ACKs, 3 NAKs, 4 renewals,
//       5 expiries, 6 state (0 INIT .. 4 REBINDING)
// Events (core/evbus.mlir): binding a new address, or any address after
// the lease was lost, posts EV_DHCP_LEASE (a = the address in host order,
// b = the lease in seconds; a renewal of the same address posts
// nothing), removing a configuration (expiry, NAK, a new address, a link
// change) posts EV_DHCP_LOST (a = the address).
module {
  llvm.mlir.global internal @started(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @bound(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @lease_lock(0 : i32) {alignment = 8 : i64} : i32
  // @dhcp_lease.
  llvm.mlir.global internal @lease(dense<0> : tensor<12xi64>) {alignment = 8 : i64} : !llvm.array<12 x i64>
  llvm.mlir.global internal @stats(dense<0> : tensor<7xi64>) {alignment = 8 : i64} : !llvm.array<7 x i64>
  // Link state (dhcp_link: change count << 1 | up) and the client's wait
  // object (@wait).
  llvm.mlir.global internal @link(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @wake(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  llvm.func @udp_open() -> !llvm.ptr
  llvm.func @udp_close(!llvm.ptr)
  llvm.func @udp_bind(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @udp_sendto(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @udp_recvfrom(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @udp_set_notify(!llvm.ptr, !llvm.ptr)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @net_timed_wait(!llvm.ptr, i64) -> i1
  llvm.func @net_mac(!llvm.ptr)
  llvm.func @net_addr_add(!llvm.ptr, i64) -> i64
  llvm.func @net_addr_del(!llvm.ptr) -> i64
  llvm.func @route_add(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @route_del(!llvm.ptr, i64) -> i64
  llvm.func @net_set_dns(i64, !llvm.ptr, i64)
  llvm.func @net_set_ntp_dhcp(!llvm.ptr)
  llvm.func @evbus_post(i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @evbus_subscribe() -> !llvm.ptr
  llvm.func @evbus_next(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @evbus_unsubscribe(!llvm.ptr)
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @be16_ld(!llvm.ptr) -> i64
  llvm.func @be32_ld(!llvm.ptr) -> i64
  llvm.func @be16_st(!llvm.ptr, i64)
  llvm.func @be32_st(!llvm.ptr, i64)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @rng_u64() -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putc(i8)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @m_bound("dhcp: bound \00")
  llvm.mlir.global internal constant @m_lost("dhcp: lease expired\0A\00")

  func.func private @count(%k: i64, %n: i64) {
    %g = llvm.mlir.addressof @stats : !llvm.ptr
    %p = llvm.getelementptr %g[0, %k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<7 x i64>
    %o = llvm.atomicrmw add %p, %n monotonic : !llvm.ptr, i64
    return
  }
  func.func private @set_state(%s: i64) {
    %c6 = arith.constant 6 : i64
    %g = llvm.mlir.addressof @stats : !llvm.ptr
    %p = llvm.getelementptr %g[0, %c6] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<7 x i64>
    llvm.store %s, %p atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }
  func.func @dhcp_stat(%k: i64) -> i64 {
    %c6 = arith.constant 6 : i64
    %kk = arith.minui %k, %c6 : i64
    %g = llvm.mlir.addressof @stats : !llvm.ptr
    %p = llvm.getelementptr %g[0, %kk] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<7 x i64>
    %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @lget(%l: !llvm.ptr, %w: i64) -> i64 {
    %p = llvm.getelementptr %l[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @lset(%l: !llvm.ptr, %w: i64, %v: i64) {
    %p = llvm.getelementptr %l[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %p : i64, !llvm.ptr
    return
  }

  //===-- encoding ------------------------------------------------------===//

  // Appends option {code, 4-byte value} at off; returns the new offset.
  func.func private @opt32(%b: !llvm.ptr, %off: i64, %code: i64, %v: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %four = arith.constant 4 : i8
    %p = llvm.getelementptr %b[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %c8 = arith.trunci %code : i64 to i8
    llvm.store %c8, %p : i8, !llvm.ptr
    %p1 = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %four, %p1 : i8, !llvm.ptr
    %p2 = llvm.getelementptr %p[2] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be32_st(%p2, %v) : (!llvm.ptr, i64) -> ()
    %r = arith.addi %off, %c6 : i64
    return %r : i64
  }

  func.func @dhcp_build(%b: !llvm.ptr, %cap: i64, %type: i64, %xid: i64, %ciaddr: i64, %reqip: i64, %server: i64, %mac: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c300 = arith.constant 300 : i64
    %emsg = arith.constant -90 : i64
    %small = arith.cmpi ult, %cap, %c300 : i64
    %r = scf.if %small -> (i64) {
      scf.yield %emsg : i64
    } else {
      %z = arith.constant 0 : i8
      %u = llvm.call @memset(%b, %z, %c300) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %one = arith.constant 1 : i8
      %six = arith.constant 6 : i8
      llvm.store %one, %b : i8, !llvm.ptr
      %b1 = llvm.getelementptr %b[1] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %one, %b1 : i8, !llvm.ptr
      %b2 = llvm.getelementptr %b[2] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %six, %b2 : i8, !llvm.ptr
      %b4 = llvm.getelementptr %b[4] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be32_st(%b4, %xid) : (!llvm.ptr, i64) -> ()
      // flags.BROADCAST unless we own an address (ciaddr set).
      %noaddr = arith.cmpi eq, %ciaddr, %c0 : i64
      %bflag = arith.constant 32768 : i64
      %flags = arith.select %noaddr, %bflag, %c0 : i64
      %b10 = llvm.getelementptr %b[10] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be16_st(%b10, %flags) : (!llvm.ptr, i64) -> ()
      %b12 = llvm.getelementptr %b[12] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @be32_st(%b12, %ciaddr) : (!llvm.ptr, i64) -> ()
      %b28 = llvm.getelementptr %b[28] : (!llvm.ptr) -> !llvm.ptr, i8
      %u2 = llvm.call @memcpy(%b28, %mac, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %b236 = llvm.getelementptr %b[236] : (!llvm.ptr) -> !llvm.ptr, i8
      %cookie = arith.constant 1669485411 : i64
      llvm.call @be32_st(%b236, %cookie) : (!llvm.ptr, i64) -> ()
      // 53 message type
      %b240 = llvm.getelementptr %b[240] : (!llvm.ptr) -> !llvm.ptr, i8
      %o53 = arith.constant 53 : i8
      llvm.store %o53, %b240 : i8, !llvm.ptr
      %b241 = llvm.getelementptr %b[241] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %one, %b241 : i8, !llvm.ptr
      %b242 = llvm.getelementptr %b[242] : (!llvm.ptr) -> !llvm.ptr, i8
      %t8 = arith.trunci %type : i64 to i8
      llvm.store %t8, %b242 : i8, !llvm.ptr
      // 61 client identifier {1, MAC}
      %b243 = llvm.getelementptr %b[243] : (!llvm.ptr) -> !llvm.ptr, i8
      %o61 = arith.constant 61 : i8
      llvm.store %o61, %b243 : i8, !llvm.ptr
      %b244 = llvm.getelementptr %b[244] : (!llvm.ptr) -> !llvm.ptr, i8
      %seven = arith.constant 7 : i8
      llvm.store %seven, %b244 : i8, !llvm.ptr
      %b245 = llvm.getelementptr %b[245] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %one, %b245 : i8, !llvm.ptr
      %b246 = llvm.getelementptr %b[246] : (!llvm.ptr) -> !llvm.ptr, i8
      %u3 = llvm.call @memcpy(%b246, %mac, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      // 55 parameter request list: 1 3 6 15 51 54 58 59
      %b252 = llvm.getelementptr %b[252] : (!llvm.ptr) -> !llvm.ptr, i8
      %o55 = arith.constant 55 : i8
      llvm.store %o55, %b252 : i8, !llvm.ptr
      %b253 = llvm.getelementptr %b[253] : (!llvm.ptr) -> !llvm.ptr, i8
      %eight = arith.constant 8 : i8
      llvm.store %eight, %b253 : i8, !llvm.ptr
      %b254 = llvm.getelementptr %b[254] : (!llvm.ptr) -> !llvm.ptr, i8
      %list = arith.constant 4267783189810250497 : i64
      llvm.store %list, %b254 {alignment = 1 : i64} : i64, !llvm.ptr
      %off0 = arith.constant 262 : i64
      %hasreq = arith.cmpi ne, %reqip, %c0 : i64
      %c50 = arith.constant 50 : i64
      %off1 = scf.if %hasreq -> (i64) {
        %o = func.call @opt32(%b, %off0, %c50, %reqip) : (!llvm.ptr, i64, i64, i64) -> i64
        scf.yield %o : i64
      } else {
        scf.yield %off0 : i64
      }
      %hassrv = arith.cmpi ne, %server, %c0 : i64
      %c54 = arith.constant 54 : i64
      %off2 = scf.if %hassrv -> (i64) {
        %o = func.call @opt32(%b, %off1, %c54, %server) : (!llvm.ptr, i64, i64, i64) -> i64
        scf.yield %o : i64
      } else {
        scf.yield %off1 : i64
      }
      %pe = llvm.getelementptr %b[%off2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %end = arith.constant -1 : i8
      llvm.store %end, %pe : i8, !llvm.ptr
      scf.yield %c300 : i64
    }
    return %r : i64
  }

  //===-- parsing -------------------------------------------------------===//

  // Walks an option area into the lease; returns the overload value (52)
  // seen, or -1 when the area is malformed.
  func.func private @parse_opts(%p: !llvm.ptr, %n: i64, %l: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c255 = arith.constant 255 : i64
    %m1 = arith.constant -1 : i64
    // state: (offset, overload, done)
    %res:3 = scf.while (%off = %c0, %ov = %c0, %bad = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ult, %off, %n : i64
      %ok = arith.cmpi eq, %bad, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %off, %ov, %bad : i64, i64, i64
    } do {
    ^bb0(%off: i64, %ov: i64, %bad: i64):
      %cp = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cb = llvm.load %cp : !llvm.ptr -> i8
      %code = arith.extui %cb : i8 to i64
      %pad = arith.cmpi eq, %code, %c0 : i64
      %end = arith.cmpi eq, %code, %c255 : i64
      %o1 = arith.addi %off, %c1 : i64
      %r:3 = scf.if %pad -> (i64, i64, i64) {
        scf.yield %o1, %ov, %bad : i64, i64, i64
      } else {
        %r2:3 = scf.if %end -> (i64, i64, i64) {
          scf.yield %n, %ov, %bad : i64, i64, i64
        } else {
          %haslen = arith.cmpi ult, %o1, %n : i64
          %r3:3 = scf.if %haslen -> (i64, i64, i64) {
            %lp = llvm.getelementptr %p[%o1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %lb = llvm.load %lp : !llvm.ptr -> i8
            %len = arith.extui %lb : i8 to i64
            %vs = arith.addi %off, %c2 : i64
            %ve = arith.addi %vs, %len : i64
            %fits = arith.cmpi ule, %ve, %n : i64
            %r4:3 = scf.if %fits -> (i64, i64, i64) {
              %v = llvm.getelementptr %p[%vs] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %nov = func.call @one_opt(%code, %v, %len, %l, %ov) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
              scf.yield %ve, %nov, %bad : i64, i64, i64
            } else {
              scf.yield %n, %ov, %c1 : i64, i64, i64
            }
            scf.yield %r4#0, %r4#1, %r4#2 : i64, i64, i64
          } else {
            scf.yield %n, %ov, %c1 : i64, i64, i64
          }
          scf.yield %r3#0, %r3#1, %r3#2 : i64, i64, i64
        }
        scf.yield %r2#0, %r2#1, %r2#2 : i64, i64, i64
      }
      scf.yield %r#0, %r#1, %r#2 : i64, i64, i64
    }
    %isbad = arith.cmpi ne, %res#2, %c0 : i64
    %out = arith.select %isbad, %m1, %res#1 : i64
    return %out : i64
  }

  // Applies one option to the lease; returns the overload value.
  func.func private @one_opt(%code: i64, %v: !llvm.ptr, %len: i64, %l: !llvm.ptr, %ov: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %has4 = arith.cmpi uge, %len, %c4 : i64
    %x = scf.if %has4 -> (i64) {
      %w = llvm.call @be32_ld(%v) : (!llvm.ptr) -> i64
      scf.yield %w : i64
    } else {
      scf.yield %c0 : i64
    }
    %ci = arith.index_cast %code : i64 to index
    %r = scf.index_switch %ci -> i64
    case 1 {
      scf.if %has4 {
        func.call @lset(%l, %c3, %x) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.yield %ov : i64
    }
    case 3 {
      scf.if %has4 {
        func.call @lset(%l, %c2, %x) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.yield %ov : i64
    }
    case 6 {
      %n0 = arith.divui %len, %c4 : i64
      %n = arith.minui %n0, %c3 : i64
      scf.for %i = %c0 to %n step %c1 : i64 {
        %o = arith.muli %i, %c4 : i64
        %p = llvm.getelementptr %v[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %a = llvm.call @be32_ld(%p) : (!llvm.ptr) -> i64
        %w = arith.addi %c4, %i : i64
        func.call @lset(%l, %w, %a) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.yield %ov : i64
    }
    case 42 {
      scf.if %has4 {
        layout.store %x, %l, @dhcp_lease::@ntp : i64, !llvm.ptr
      }
      scf.yield %ov : i64
    }
    case 51 {
      scf.if %has4 {
        func.call @lset(%l, %c7, %x) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.yield %ov : i64
    }
    case 52 {
      %one = arith.cmpi uge, %len, %c1 : i64
      %o = scf.if %one -> (i64) {
        %b = llvm.load %v : !llvm.ptr -> i8
        %bw = arith.extui %b : i8 to i64
        scf.yield %bw : i64
      } else {
        scf.yield %ov : i64
      }
      scf.yield %o : i64
    }
    case 53 {
      %one = arith.cmpi uge, %len, %c1 : i64
      scf.if %one {
        %b = llvm.load %v : !llvm.ptr -> i8
        %bw = arith.extui %b : i8 to i64
        func.call @lset(%l, %c10, %bw) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.yield %ov : i64
    }
    case 54 {
      scf.if %has4 {
        func.call @lset(%l, %c1, %x) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.yield %ov : i64
    }
    case 58 {
      scf.if %has4 {
        func.call @lset(%l, %c8, %x) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.yield %ov : i64
    }
    case 59 {
      scf.if %has4 {
        func.call @lset(%l, %c9, %x) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.yield %ov : i64
    }
    default {
      scf.yield %ov : i64
    }
    return %r : i64
  }

  // The lease's address and mask can be configured: yiaddr is a unicast
  // host address (not 0.x.x.x, 127.x.x.x or class D/E, RFC 1122
  // §3.2.1.3, RFC 5735), the mask (option 1, /24 when absent) is
  // contiguous, and up to /30 the address is neither the subnet's network
  // nor its broadcast address (/31 and /32 have none, RFC 3021).
  func.func private @lease_ok(%l: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c24 = arith.constant 24 : i64
    %c127 = arith.constant 127 : i64
    %c224 = arith.constant 224 : i64
    %m32 = arith.constant 4294967295 : i64
    %m24 = arith.constant 4294967040 : i64
    %a = func.call @lget(%l, %c0) : (!llvm.ptr, i64) -> i64
    %m0 = func.call @lget(%l, %c3) : (!llvm.ptr, i64) -> i64
    %top = arith.shrui %a, %c24 : i64
    %t0 = arith.cmpi ne, %top, %c0 : i64
    %t1 = arith.cmpi ne, %top, %c127 : i64
    %t2 = arith.cmpi ult, %top, %c224 : i64
    %ta = arith.andi %t0, %t1 : i1
    %aok = arith.andi %ta, %t2 : i1
    %nomask = arith.cmpi eq, %m0, %c0 : i64
    %m = arith.select %nomask, %m24, %m0 : i64
    %inv0 = arith.xori %m, %m32 : i64
    %inv = arith.andi %inv0, %m32 : i64
    %inv1 = arith.addi %inv, %c1 : i64
    %gap = arith.andi %inv, %inv1 : i64
    %contig = arith.cmpi eq, %gap, %c0 : i64
    %host = arith.andi %a, %inv : i64
    %small = arith.cmpi ult, %inv, %c3 : i64
    %hz = arith.cmpi ne, %host, %c0 : i64
    %hb = arith.cmpi ne, %host, %inv : i64
    %hok0 = arith.andi %hz, %hb : i1
    %hok = arith.ori %small, %hok0 : i1
    %r0 = arith.andi %aok, %contig : i1
    %r = arith.andi %r0, %hok : i1
    return %r : i1
  }

  func.func @dhcp_parse(%m: !llvm.ptr, %len: i64, %xid: i64, %mac: !llvm.ptr, %l: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %lsz = layout.size @dhcp_lease
    %c240 = arith.constant 240 : i64
    %einval = arith.constant -22 : i64
    %long = arith.cmpi uge, %len, %c240 : i64
    %r = scf.if %long -> (i64) {
      %op = llvm.load %m : !llvm.ptr -> i8
      %opw = arith.extui %op : i8 to i64
      %m4 = llvm.getelementptr %m[4] : (!llvm.ptr) -> !llvm.ptr, i8
      %x = llvm.call @be32_ld(%m4) : (!llvm.ptr) -> i64
      %m28 = llvm.getelementptr %m[28] : (!llvm.ptr) -> !llvm.ptr, i8
      %cmp = llvm.call @memcmp(%m28, %mac, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %m236 = llvm.getelementptr %m[236] : (!llvm.ptr) -> !llvm.ptr, i8
      %ck = llvm.call @be32_ld(%m236) : (!llvm.ptr) -> i64
      %cookie = arith.constant 1669485411 : i64
      %z32 = arith.constant 0 : i32
      %e1 = arith.cmpi eq, %opw, %c2 : i64
      %e2 = arith.cmpi eq, %x, %xid : i64
      %e3 = arith.cmpi eq, %cmp, %z32 : i32
      %e4 = arith.cmpi eq, %ck, %cookie : i64
      %a = arith.andi %e1, %e2 : i1
      %b = arith.andi %e3, %e4 : i1
      %ok = arith.andi %a, %b : i1
      %rr = scf.if %ok -> (i64) {
        %z = arith.constant 0 : i8
        %u = llvm.call @memset(%l, %z, %lsz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        %m16 = llvm.getelementptr %m[16] : (!llvm.ptr) -> !llvm.ptr, i8
        %yi = llvm.call @be32_ld(%m16) : (!llvm.ptr) -> i64
        func.call @lset(%l, %c0, %yi) : (!llvm.ptr, i64, i64) -> ()
        %opts = llvm.getelementptr %m[240] : (!llvm.ptr) -> !llvm.ptr, i8
        %on = arith.subi %len, %c240 : i64
        %ov = func.call @parse_opts(%opts, %on, %l) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %f1 = arith.andi %ov, %c1 : i64
        %c3 = arith.constant 3 : i64
        %okov = arith.cmpi sge, %ov, %c0 : i64
        %dofile0 = arith.cmpi ne, %f1, %c0 : i64
        %dofile = arith.andi %dofile0, %okov : i1
        %fr = scf.if %dofile -> (i64) {
          %fp = llvm.getelementptr %m[108] : (!llvm.ptr) -> !llvm.ptr, i8
          %c128 = arith.constant 128 : i64
          %x2 = func.call @parse_opts(%fp, %c128, %l) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          scf.yield %x2 : i64
        } else {
          scf.yield %c0 : i64
        }
        %f2 = arith.andi %ov, %c2 : i64
        %dosn0 = arith.cmpi ne, %f2, %c0 : i64
        %dosn = arith.andi %dosn0, %okov : i1
        %sr = scf.if %dosn -> (i64) {
          %sp = llvm.getelementptr %m[44] : (!llvm.ptr) -> !llvm.ptr, i8
          %c64 = arith.constant 64 : i64
          %x3 = func.call @parse_opts(%sp, %c64, %l) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          scf.yield %x3 : i64
        } else {
          scf.yield %c0 : i64
        }
        %fbad = arith.cmpi slt, %fr, %c0 : i64
        %sbad = arith.cmpi slt, %sr, %c0 : i64
        %b1 = arith.ori %fbad, %sbad : i1
        %true = arith.constant true
        %nov = arith.xori %okov, %true : i1
        %bad = arith.ori %b1, %nov : i1
        %t = func.call @lget(%l, %c10) : (!llvm.ptr, i64) -> i64
        %not = arith.cmpi eq, %t, %c0 : i64
        %bad2 = arith.ori %bad, %not : i1
        // An OFFER or ACK must hand out a usable unicast address.
        %c5o = arith.constant 5 : i64
        %isoff = arith.cmpi eq, %t, %c2 : i64
        %isack = arith.cmpi eq, %t, %c5o : i64
        %binds = arith.ori %isoff, %isack : i1
        %lok = func.call @lease_ok(%l) : (!llvm.ptr) -> i1
        %true2 = arith.constant true
        %nlok = arith.xori %lok, %true2 : i1
        %bad3 = arith.andi %binds, %nlok : i1
        %bad4 = arith.ori %bad2, %bad3 : i1
        %res = arith.select %bad4, %einval, %t : i64
        scf.yield %res : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  //===-- client --------------------------------------------------------===//

  // Client context (alloc): 0 socket, 8 buffer (600 B), 16 MAC (8 B),
  // 24 scratch @dhcp_lease.

  // Sends message `type` to dst4 (255.255.255.255 or the server).
  func.func private @send(%cx: !llvm.ptr, %type: i64, %xid: i64, %ciaddr: i64, %reqip: i64, %server: i64, %dst4: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c67 = arith.constant 67 : i64
    %c600 = arith.constant 600 : i64
    %s = llvm.load %cx : !llvm.ptr -> !llvm.ptr
    %bp = llvm.getelementptr %cx[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %bp : !llvm.ptr -> !llvm.ptr
    %mac = llvm.getelementptr %cx[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n = func.call @dhcp_build(%b, %c600, %type, %xid, %ciaddr, %reqip, %server, %mac) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr) -> i64
    %d16 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    llvm.call @ipa_set4(%d16, %dst4) : (!llvm.ptr, i64) -> ()
    %r = llvm.call @udp_sendto(%s, %d16, %c67, %b, %n) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %isd = arith.constant 1 : i64
    %disc = arith.cmpi eq, %type, %isd : i64
    %k = arith.select %disc, %c0, %c1 : i64
    func.call @count(%k, %c1) : (i64, i64) -> ()
    return %r : i64
  }

  // The link state the stack last reported (dhcp_link): change count << 1
  // | up.  The client's waits end when it differs from `st`.
  func.func private @link_moved(%st: i64) -> i1 {
    %g = llvm.mlir.addressof @link : !llvm.ptr
    %v = llvm.load %g atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
    %moved = arith.cmpi ne, %v, %st : i64
    return %moved : i1
  }

  // Waits until `deadline` for a reply to xid whose type is in `mask`
  // (bit per type); the reply's lease lands in the scratch lease.  Returns
  // the type, -ETIMEDOUT, or -ECANCELED once the link state left `st`.
  // The socket wakes @wake on arrival (udp_set_notify), and so does
  // dhcp_link: the task polls the socket and sleeps on @wake.
  func.func private @await(%cx: !llvm.ptr, %xid: i64, %mask: i64, %deadline: i64, %st: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c600 = arith.constant 600 : i64
    %m1 = arith.constant -1 : i64
    %etime = arith.constant -110 : i64
    %ecanceled = arith.constant -125 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %w = llvm.mlir.addressof @wake : !llvm.ptr
    %s = llvm.load %cx : !llvm.ptr -> !llvm.ptr
    %bp = llvm.getelementptr %cx[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %bp : !llvm.ptr -> !llvm.ptr
    %mac = llvm.getelementptr %cx[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %l = llvm.getelementptr %cx[%c24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r = scf.while (%st0 = %m1) : (i64) -> i64 {
      %waiting = arith.cmpi eq, %st0, %m1 : i64
      scf.condition(%waiting) %st0 : i64
    } do {
    ^bb0(%st1: i64):
      // Re-armed before the checks: an arrival or a link change after
      // them signals it again.
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %moved = func.call @link_moved(%st) : (i64) -> i1
      %next = scf.if %moved -> (i64) {
        scf.yield %ecanceled : i64
      } else {
        %n = llvm.call @udp_recvfrom(%s, %b, %c600, %null, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
        %got = arith.cmpi sgt, %n, %c0 : i64
        %t = scf.if %got -> (i64) {
          %ty = func.call @dhcp_parse(%b, %n, %xid, %mac, %l) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
          %valid = arith.cmpi sgt, %ty, %c0 : i64
          %c63 = arith.constant 63 : i64
          %tyc = arith.andi %ty, %c63 : i64
          %bit = arith.shli %c1, %tyc : i64
          %inm = arith.andi %mask, %bit : i64
          %want = arith.cmpi ne, %inm, %c0 : i64
          %take = arith.andi %valid, %want : i1
          %v = arith.select %take, %ty, %m1 : i64
          scf.yield %v : i64
        } else {
          %now = llvm.call @monotonic_ns() : () -> i64
          %late = arith.cmpi sge, %now, %deadline : i64
          %v = scf.if %late -> (i64) {
            scf.yield %etime : i64
          } else {
            %woke = llvm.call @net_timed_wait(%w, %deadline) : (!llvm.ptr, i64) -> i1
            scf.yield %m1 : i64
          }
          scf.yield %v : i64
        }
        scf.yield %t : i64
      }
      scf.yield %next : i64
    }
    return %r : i64
  }

  // Sleeps until `deadline` or until the link state leaves `st`; true for
  // the latter.
  func.func private @sleep_until(%deadline: i64, %st: i64) -> i1 {
    %w = llvm.mlir.addressof @wake : !llvm.ptr
    %true = arith.constant true
    %moved = scf.while : () -> i1 {
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %mv = func.call @link_moved(%st) : (i64) -> i1
      %now = llvm.call @monotonic_ns() : () -> i64
      %due = arith.cmpi sge, %now, %deadline : i64
      %stop = arith.ori %mv, %due : i1
      %go = arith.xori %stop, %true : i1
      scf.condition(%go) %mv : i1
    } do {
    ^bb0(%x: i1):
      %woke = llvm.call @net_timed_wait(%w, %deadline) : (!llvm.ptr, i64) -> i1
      scf.yield
    }
    return %moved : i1
  }

  // Blocks until the stack reports a NIC (dhcp_link); the link state then.
  func.func private @wait_link() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %w = llvm.mlir.addressof @wake : !llvm.ptr
    %g = llvm.mlir.addressof @link : !llvm.ptr
    %st = scf.while : () -> i64 {
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %v = llvm.load %g atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
      %upb = arith.andi %v, %c1 : i64
      %down = arith.cmpi eq, %upb, %c0 : i64
      scf.condition(%down) %v : i64
    } do {
    ^bb0(%v: i64):
      %x = work.wait %w
      scf.yield
    }
    return %st : i64
  }

  // Retransmission delay for attempt k (4 << k s, capped at 64 s) plus a
  // uniform -1..+1 s.
  func.func private @backoff(%k: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %sec = arith.constant 1000000000 : i64
    %two = arith.constant 2000000001 : i64
    %k4 = arith.minui %k, %c4 : i64
    %b = arith.shli %c4, %k4 : i64
    %b1 = arith.minui %b, %c64 : i64
    %ns = arith.muli %b1, %sec : i64
    %rv = llvm.call @rng_u64() : () -> i64
    %j = arith.remui %rv, %two : i64
    %d0 = arith.addi %ns, %j : i64
    %d = arith.subi %d0, %sec : i64
    return %d : i64
  }

  // Applies the scratch lease: address, routes, DNS; saves it.
  func.func private @configure(%l: !llvm.ptr, %old: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c96 = arith.constant 96 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %addr = func.call @lget(%l, %c0) : (!llvm.ptr, i64) -> i64
    %mask = func.call @lget(%l, %c3) : (!llvm.ptr, i64) -> i64
    %router = func.call @lget(%l, %c2) : (!llvm.ptr, i64) -> i64
    %changed = arith.cmpi ne, %addr, %old : i64
    %hadold = arith.cmpi ne, %old, %c0 : i64
    %drop = arith.andi %changed, %hadold : i1
    scf.if %drop {
      func.call @deconfigure(%old) : (i64) -> ()
    }
    %a16 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    llvm.call @ipa_set4(%a16, %addr) : (!llvm.ptr, i64) -> ()
    // Prefix = number of leading ones of the mask (/24 without option 1).
    %nomask = arith.cmpi eq, %mask, %c0 : i64
    %c32 = arith.constant 32 : i64
    %ones = llvm.intr.ctpop(%mask) : (i64) -> i64
    %c24 = arith.constant 24 : i64
    %pl = arith.select %nomask, %c24, %ones : i64
    %plen = arith.addi %c96, %pl : i64
    %x = llvm.call @net_addr_add(%a16, %plen) : (!llvm.ptr, i64) -> i64
    %hasr = arith.cmpi ne, %router, %c0 : i64
    scf.if %hasr {
      %z16 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
      llvm.call @ipa_set4(%z16, %c0) : (!llvm.ptr, i64) -> ()
      %g16 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
      llvm.call @ipa_set4(%g16, %router) : (!llvm.ptr, i64) -> ()
      %y = llvm.call @route_add(%z16, %c96, %g16, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    }
    scf.for %i = %c0 to %c2 step %c1 : i64 {
      %w = arith.addi %c4, %i : i64
      %d = func.call @lget(%l, %w) : (!llvm.ptr, i64) -> i64
      %hasd = arith.cmpi ne, %d, %c0 : i64
      scf.if %hasd {
        %d16 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
        llvm.call @ipa_set4(%d16, %d) : (!llvm.ptr, i64) -> ()
        %c53 = arith.constant 53 : i64
        llvm.call @net_set_dns(%i, %d16, %c53) : (i64, !llvm.ptr, i64) -> ()
      }
    }
    %ntp = layout.load %l, @dhcp_lease::@ntp : !llvm.ptr -> i64
    %hasn = arith.cmpi ne, %ntp, %c0 : i64
    %n16 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    llvm.call @ipa_set4(%n16, %ntp) : (!llvm.ptr, i64) -> ()
    %nsrv = arith.select %hasn, %n16, %null : !llvm.ptr
    llvm.call @net_set_ntp_dhcp(%nsrv) : (!llvm.ptr) -> ()
    %lk = llvm.mlir.addressof @lease_lock : !llvm.ptr
    %fl = native.irq_save
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %g = llvm.mlir.addressof @lease : !llvm.ptr
    %lsz = layout.size @dhcp_lease
    %u = llvm.call @memcpy(%g, %l, %lsz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    %gb = llvm.mlir.addressof @bound : !llvm.ptr
    %was = llvm.atomicrmw xchg %gb, %c1 acq_rel : !llvm.ptr, i64
    // A new address, or the same one again after the lease was lost
    // (EV_DHCP_LOST went out): dhcp_wait sleepers wake on the post.
    %fresh = arith.cmpi eq, %was, %c0 : i64
    %news = arith.ori %changed, %fresh : i1
    scf.if %news {
      %m = llvm.mlir.addressof @m_bound : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      func.call @put_ip(%addr) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
      %c7 = arith.constant 7 : i64
      %secs = func.call @lget(%l, %c7) : (!llvm.ptr, i64) -> i64
      %k = layout.constant @EV_DHCP_LEASE
      %e = llvm.call @evbus_post(%k, %addr, %secs, %null, %c0) : (i64, i64, i64, !llvm.ptr, i64) -> i64
    }
    return
  }

  func.func private @put_ip(%a: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %m = arith.constant 255 : i64
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      %k = arith.muli %i, %c8 : i64
      %sh = arith.subi %c24, %k : i64
      %b = arith.shrui %a, %sh : i64
      %v = arith.andi %b, %m : i64
      llvm.call @putu64(%v) : (i64) -> ()
      %last = arith.cmpi eq, %i, %c4 : i64
      %c3 = arith.constant 3 : i64
      %notlast = arith.cmpi ult, %i, %c3 : i64
      scf.if %notlast {
        %dot = arith.constant 46 : i8
        llvm.call @putc(%dot) : (i8) -> ()
      }
    }
    return
  }

  // Removes the configuration of address `addr` (host order).
  func.func private @deconfigure(%addr: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c96 = arith.constant 96 : i64
    %a16 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    llvm.call @ipa_set4(%a16, %addr) : (!llvm.ptr, i64) -> ()
    %x = llvm.call @net_addr_del(%a16) : (!llvm.ptr) -> i64
    %z16 = llvm.alloca %c1 x !llvm.array<16 x i8> : (i64) -> !llvm.ptr
    llvm.call @ipa_set4(%z16, %c0) : (!llvm.ptr, i64) -> ()
    %y = llvm.call @route_del(%z16, %c96) : (!llvm.ptr, i64) -> i64
    %null = llvm.mlir.zero : !llvm.ptr
    llvm.call @net_set_dns(%c0, %null, %c0) : (i64, !llvm.ptr, i64) -> ()
    llvm.call @net_set_dns(%c1, %null, %c0) : (i64, !llvm.ptr, i64) -> ()
    llvm.call @net_set_ntp_dhcp(%null) : (!llvm.ptr) -> ()
    %gb = llvm.mlir.addressof @bound : !llvm.ptr
    llvm.store %c0, %gb atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %k = layout.constant @EV_DHCP_LOST
    %e = llvm.call @evbus_post(%k, %addr, %c0, %null, %c0) : (i64, i64, i64, !llvm.ptr, i64) -> i64
    return
  }

  // INIT + SELECTING + REQUESTING until bound; returns the bind time, or
  // -2 once the link state left `st` (nothing configured then).
  func.func private @acquire(%cx: !llvm.ptr, %old: i64, %st: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c24 = arith.constant 24 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %ecanceled = arith.constant -125 : i64
    %bcast = arith.constant 4294967295 : i64
    %offer_mask = arith.constant 4 : i64
    %ack_mask = arith.constant 96 : i64
    %l = llvm.getelementptr %cx[%c24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %bound_at = scf.while (%done = %m1) : (i64) -> i64 {
      %go = arith.cmpi eq, %done, %m1 : i64
      scf.condition(%go) %done : i64
    } do {
    ^bb0(%done: i64):
      func.call @set_state(%c0) : (i64) -> ()
      %xr = llvm.call @rng_u64() : () -> i64
      %m32 = arith.constant 4294967295 : i64
      %xid = arith.andi %xr, %m32 : i64
      // DISCOVER with backoff until an OFFER (5 attempts per round); a
      // link change ends the round.
      %offer = scf.for %k = %c0 to %c5 step %c1 iter_args(%got = %m1) -> (i64) : i64 {
        %short = arith.cmpi slt, %got, %c0 : i64
        %live = arith.cmpi ne, %got, %ecanceled : i64
        %need = arith.andi %short, %live : i1
        %r = scf.if %need -> (i64) {
          %s = func.call @send(%cx, %c1, %xid, %c0, %c0, %c0, %bcast) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
          %d = func.call @backoff(%k) : (i64) -> i64
          %now = llvm.call @monotonic_ns() : () -> i64
          %dl = arith.addi %now, %d : i64
          %t = func.call @await(%cx, %xid, %offer_mask, %dl, %st) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          scf.yield %t : i64
        } else {
          scf.yield %got : i64
        }
        scf.yield %r : i64
      }
      %have = arith.cmpi sgt, %offer, %c0 : i64
      %res = scf.if %have -> (i64) {
        func.call @set_state(%c1) : (i64) -> ()
        %yi = func.call @lget(%l, %c0) : (!llvm.ptr, i64) -> i64
        %srv = func.call @lget(%l, %c1) : (!llvm.ptr, i64) -> i64
        %ack = scf.for %k = %c0 to %c4 step %c1 iter_args(%got = %m1) -> (i64) : i64 {
          %short = arith.cmpi slt, %got, %c0 : i64
          %live = arith.cmpi ne, %got, %ecanceled : i64
          %need = arith.andi %short, %live : i1
          %r = scf.if %need -> (i64) {
            %c3t = arith.constant 3 : i64
            %s = func.call @send(%cx, %c3t, %xid, %c0, %yi, %srv, %bcast) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
            %d = func.call @backoff(%k) : (i64) -> i64
            %now = llvm.call @monotonic_ns() : () -> i64
            %dl = arith.addi %now, %d : i64
            %t = func.call @await(%cx, %xid, %ack_mask, %dl, %st) : (!llvm.ptr, i64, i64, i64, i64) -> i64
            scf.yield %t : i64
          } else {
            scf.yield %got : i64
          }
          scf.yield %r : i64
        }
        %c5t = arith.constant 5 : i64
        %isack = arith.cmpi eq, %ack, %c5t : i64
        %c6t = arith.constant 6 : i64
        %isnak = arith.cmpi eq, %ack, %c6t : i64
        scf.if %isnak {
          func.call @count(%c3, %c1) : (i64, i64) -> ()
        }
        %gone = arith.cmpi eq, %ack, %ecanceled : i64
        %r = scf.if %isack -> (i64) {
          func.call @count(%c2, %c1) : (i64, i64) -> ()
          func.call @configure(%l, %old) : (!llvm.ptr, i64) -> ()
          %t = llvm.call @monotonic_ns() : () -> i64
          scf.yield %t : i64
        } else {
          %v = arith.select %gone, %m2, %m1 : i64
          scf.yield %v : i64
        }
        scf.yield %r : i64
      } else {
        %gone = arith.cmpi eq, %offer, %ecanceled : i64
        %v = arith.select %gone, %m2, %m1 : i64
        scf.yield %v : i64
      }
      scf.yield %res : i64
    }
    return %bound_at : i64
  }

  // The client on one link (state `st`): acquires a lease, renews and
  // rebinds it, starts over when it is lost; returns once the link state
  // changed, with its configuration removed.
  func.func private @client(%cx: !llvm.ptr, %lst: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %sec = arith.constant 1000000000 : i64
    %min60 = arith.constant 60000000000 : i64
    %bcast = arith.constant 4294967295 : i64
    %ack_mask = arith.constant 96 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %ecanceled = arith.constant -125 : i64
    %c24 = arith.constant 24 : i64
    %l = llvm.getelementptr %cx[%c24] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %g = llvm.mlir.addressof @lease : !llvm.ptr
    %t0 = func.call @acquire(%cx, %c0, %lst) : (!llvm.ptr, i64, i64) -> i64
    %end = scf.while (%bt0 = %t0) : (i64) -> i64 {
      %bound = arith.cmpi sge, %bt0, %c0 : i64
      scf.condition(%bound) %bt0 : i64
    } do {
    ^bb0(%bt: i64):
      func.call @set_state(%c2) : (i64) -> ()
      %addr = func.call @lget(%g, %c0) : (!llvm.ptr, i64) -> i64
      %srv = func.call @lget(%g, %c1) : (!llvm.ptr, i64) -> i64
      %ls0 = func.call @lget(%g, %c7) : (!llvm.ptr, i64) -> i64
      %inf = arith.constant 4294967295 : i64
      %noinf = arith.cmpi ne, %ls0, %inf : i64
      // An infinite lease (0xffffffff) is renewed daily; 0 means 1 hour.
      %day = arith.constant 86400 : i64
      %ls1 = arith.select %noinf, %ls0, %day : i64
      %zero = arith.cmpi eq, %ls1, %c0 : i64
      %hour = arith.constant 3600 : i64
      %ls = arith.select %zero, %hour, %ls1 : i64
      %t1s0 = func.call @lget(%g, %c8) : (!llvm.ptr, i64) -> i64
      %t2s0 = func.call @lget(%g, %c9) : (!llvm.ptr, i64) -> i64
      %half = arith.divui %ls, %c2 : i64
      %seven = arith.muli %ls, %c7 : i64
      %t2def = arith.divui %seven, %c8 : i64
      %t1z = arith.cmpi eq, %t1s0, %c0 : i64
      %t2z = arith.cmpi eq, %t2s0, %c0 : i64
      %t1s1 = arith.select %t1z, %half, %t1s0 : i64
      %t2s1 = arith.select %t2z, %t2def, %t2s0 : i64
      %t2s = arith.minui %t2s1, %ls : i64
      %t1s = arith.minui %t1s1, %t2s : i64
      %t1n = arith.muli %t1s, %sec : i64
      %t2n = arith.muli %t2s, %sec : i64
      %lsn = arith.muli %ls, %sec : i64
      %T1 = arith.addi %bt, %t1n : i64
      %T2 = arith.addi %bt, %t2n : i64
      %EXP = arith.addi %bt, %lsn : i64
      %gone1 = func.call @sleep_until(%T1, %lst) : (i64, i64) -> i1
      %next = scf.if %gone1 -> (i64) {
        func.call @deconfigure(%addr) : (i64) -> ()
        scf.yield %m2 : i64
      } else {
        // RENEWING (unicast) until T2, then REBINDING (broadcast) until
        // expiry.
        %xr = llvm.call @rng_u64() : () -> i64
        %m32 = arith.constant 4294967295 : i64
        %xid = arith.andi %xr, %m32 : i64
        %ack = scf.while (%st = %m1) : (i64) -> i64 {
          %n = llvm.call @monotonic_ns() : () -> i64
          %alive = arith.cmpi slt, %n, %EXP : i64
          %waiting = arith.cmpi eq, %st, %m1 : i64
          %go = arith.andi %alive, %waiting : i1
          scf.condition(%go) %st : i64
        } do {
        ^bb0(%st: i64):
          %n = llvm.call @monotonic_ns() : () -> i64
          %renew = arith.cmpi slt, %n, %T2 : i64
          %state = arith.select %renew, %c3, %c4 : i64
          func.call @set_state(%state) : (i64) -> ()
          %dst = arith.select %renew, %srv, %bcast : i64
          %limit = arith.select %renew, %T2, %EXP : i64
          %left = arith.subi %limit, %n : i64
          %hl = arith.divui %left, %c2 : i64
          %wait0 = arith.maxui %hl, %min60 : i64
          %wait = arith.minui %wait0, %left : i64
          %dl = arith.addi %n, %wait : i64
          %req = arith.constant 3 : i64
          %s = func.call @send(%cx, %req, %xid, %addr, %c0, %c0, %dst) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
          %t = func.call @await(%cx, %xid, %ack_mask, %dl, %lst) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          %c6t = arith.constant 6 : i64
          %c5t = arith.constant 5 : i64
          %done = arith.cmpi eq, %t, %c5t : i64
          %nak = arith.cmpi eq, %t, %c6t : i64
          %cut = arith.cmpi eq, %t, %ecanceled : i64
          %fin0 = arith.ori %done, %nak : i1
          %fin = arith.ori %fin0, %cut : i1
          %r = arith.select %fin, %t, %m1 : i64
          scf.yield %r : i64
        }
        %c5t = arith.constant 5 : i64
        %renewed = arith.cmpi eq, %ack, %c5t : i64
        %cut = arith.cmpi eq, %ack, %ecanceled : i64
        %r = scf.if %renewed -> (i64) {
          func.call @count(%c2, %c1) : (i64, i64) -> ()
          func.call @count(%c4, %c1) : (i64, i64) -> ()
          func.call @configure(%l, %addr) : (!llvm.ptr, i64) -> ()
          %t = llvm.call @monotonic_ns() : () -> i64
          scf.yield %t : i64
        } else {
          %c6t = arith.constant 6 : i64
          %nak = arith.cmpi eq, %ack, %c6t : i64
          %true = arith.constant true
          %ncut = arith.xori %cut, %true : i1
          scf.if %nak {
            func.call @count(%c3, %c1) : (i64, i64) -> ()
          } else {
            scf.if %ncut {
              func.call @count(%c5, %c1) : (i64, i64) -> ()
              %m = llvm.mlir.addressof @m_lost : !llvm.ptr
              llvm.call @puts(%m) : (!llvm.ptr) -> ()
            }
          }
          func.call @deconfigure(%addr) : (i64) -> ()
          %t = scf.if %cut -> (i64) {
            scf.yield %m2 : i64
          } else {
            %a = func.call @acquire(%cx, %c0, %lst) : (!llvm.ptr, i64, i64) -> i64
            scf.yield %a : i64
          }
          scf.yield %t : i64
        }
        scf.yield %r : i64
      }
      scf.yield %next : i64
    }
    return
  }

  func.func private @client_main(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c68 = arith.constant 68 : i64
    %c24 = arith.constant 24 : i64
    %c600 = arith.constant 600 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %lsz = layout.size @dhcp_lease
    %cxsz = arith.addi %c24, %lsz : i64
    %cx = llvm.call @alloc(%cxsz) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc(%c600) : (i64) -> !llvm.ptr
    %s = llvm.call @udp_open() : () -> !llvm.ptr
    llvm.store %s, %cx : !llvm.ptr, !llvm.ptr
    %bp = llvm.getelementptr %cx[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %b, %bp : !llvm.ptr, !llvm.ptr
    %mac = llvm.getelementptr %cx[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r = llvm.call @udp_bind(%s, %null, %c68) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      %w = llvm.mlir.addressof @wake : !llvm.ptr
      llvm.call @udp_set_notify(%s, %w) : (!llvm.ptr, !llvm.ptr) -> ()
      // One client run per attached NIC, with that NIC's MAC.
      scf.while : () -> () {
        scf.condition(%true)
      } do {
        %st = func.call @wait_link() : () -> i64
        llvm.call @net_mac(%mac) : (!llvm.ptr) -> ()
        func.call @client(%cx, %st) : (!llvm.ptr, i64) -> ()
        scf.yield
      }
    }
    return %r : i64
  }

  func.func @dhcp_start() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %g = llvm.mlir.addressof @started : !llvm.ptr
    %old = llvm.atomicrmw xchg %g, %c1 acq_rel : !llvm.ptr, i64
    %first = arith.cmpi eq, %old, %c0 : i64
    %r = scf.if %first -> (i64) {
      %w = llvm.mlir.addressof @wake : !llvm.ptr
      llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
      %null = llvm.mlir.zero : !llvm.ptr
      %t = work.spawn @client_main(%null) batch
      %ok = llvm.icmp "ne" %t, %null : !llvm.ptr
      %rr = arith.select %ok, %c0, %enomem : i64
      scf.yield %rr : i64
    } else {
      scf.yield %ebusy : i64
    }
    return %r : i64
  }

  // The stack attached (up 1) or detached (up 0) the NIC: the change count
  // advances and the client wakes.  Callers are serialised (net/stack.mlir).
  func.func @dhcp_link(%up: i64) {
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
    %w = llvm.mlir.addressof @wake : !llvm.ptr
    work.wake %w, %c1
    return
  }

  // Sleeps on the event bus (subscribed before the first check, so a
  // binding in between is seen) instead of polling: binding posts
  // EV_DHCP_LEASE, and any event makes it look again.
  func.func @dhcp_wait(%timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %etime = arith.constant -110 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %dl = arith.addi %t0, %timeout : i64
    %gb = llvm.mlir.addressof @bound : !llvm.ptr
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
        %b = llvm.load %gb atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %is = arith.cmpi ne, %b, %c0 : i64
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

  func.func @dhcp_lease(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %lsz = layout.size @dhcp_lease
    %enoent = arith.constant -2 : i64
    %gb = llvm.mlir.addressof @bound : !llvm.ptr
    %b = llvm.load %gb atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %is = arith.cmpi ne, %b, %c0 : i64
    scf.if %is {
      %lk = llvm.mlir.addressof @lease_lock : !llvm.ptr
      %fl = native.irq_save
      llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
      %g = llvm.mlir.addressof @lease : !llvm.ptr
      %u = llvm.call @memcpy(%out, %g, %lsz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
      native.irq_restore %fl
    }
    %r = arith.select %is, %c0, %enoent : i64
    return %r : i64
  }
}
