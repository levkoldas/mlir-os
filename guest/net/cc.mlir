// Congestion control for TCP and QUIC (spec §11.2): one controller
// interface over five selectable algorithms, the delivery-rate sampler
// they share, and the system default.
//
// Controllers (id, name; guest/layout/cc.mlir CC_*):
//   0 cubic   CUBIC, RFC 9438 (net/cc_cubic.mlir); the default
//   1 newreno NewReno AIMD, RFC 5681 + RFC 6582 (net/cc_reno.mlir)
//   2 bbr     BBR, draft-ietf-ccwg-bbr-07 (net/cc_bbr.mlir): model based,
//             sets the pacing rate and cwnd
//   3 vegas   TCP Vegas, Brakmo & Peterson, IEEE JSAC 13(8), 1995
//             (net/cc_vegas.mlir): delay based
//   4 ledbat  LEDBAT++ for background flows, RFC 6817 with
//             draft-irtf-iccrg-ledbat-plus-plus-01 (net/cc_ledbat.mlir)
// A connection's controller is a small id in its @cc record (set by
// cc_init and cc_set); every entry point dispatches on it with one
// switch, and the controller's private state lives in the separately
// allocated @cc::@priv block of CC_PRIV_BYTES (the TCB's own block for
// TCP, an inline area of the QUIC connection).
//
// State: @cc (guest/layout/cc.mlir, 128 bytes): cwnd and ssthresh (bytes),
// the mss, the controller's pacing rate (bytes/s; only BBR sets one, the
// transports pace loss- and delay-based controllers from cwnd / SRTT),
// the recovery start, the slow-start limit per ACK (abc: TCP's RFC 3465
// L = 2 mss, none for QUIC, RFC 9002 §7.3.1), the transport flags and the
// sampler's connection state.  Windows never exceed 2^31 bytes, so products of a window and
// times in ns use 128-bit intermediates (cc_muldiv).
//
// Delivery-rate sampling (draft-cheng-iccrg-delivery-rate-estimation, the
// algorithm of draft-ietf-ccwg-bbr-07 §4.1): every transmission takes a
// snapshot (@cc_snap: C.delivered, C.delivered_time, C.first_send_time,
// the bytes in flight including it, C.lost) with cc_rate_sent; every
// newly delivered packet (cumulatively or selectively acknowledged) goes
// through cc_rate_delivered, the newest one defining the sample; cc_on_ack
// turns that into RS.delivered / RS.interval = max(send_elapsed,
// ack_elapsed) / RS.delivery_rate (none when the interval is shorter than
// min_rtt) before the controller runs.  cc_rate_app_limited marks the
// application-limited bubble (C.app_limited = delivered + inflight).
//
// Interface (cc = @cc, ev = @cc_ack built by the transport):
//   cc_init(cc, priv, id, mss, flags, now)  flags: CC_TCP (ABC L = 2
//       mss, TCP offload budget), CC_SACK (selective acknowledgements);
//       RFC 6928 initial window min(10 mss, max(2 mss, 14600)), ssthresh
//       2^62, then the controller's init (LEDBAT++ starts from 2 mss)
//   cc_set(cc, id, now) -> 0 | -EINVAL   switch controllers mid-flow
//       (cwnd and ssthresh kept, the new controller's state fresh)
//   cc_restart(cc, now)   a new path (QUIC, RFC 9000 §9.4): the
//       controller as after cc_init, the sampler's counters kept (packets
//       in flight hold snapshots of them)
//   cc_ack_begin(ev, now); cc_rate_delivered(cc, ev, snap, sent_ns, id,
//       bytes, app_limited); cc_on_ack(cc, ev)   one acknowledgement
//   cc_rate_sent(cc, snap, now, inflight_before, bytes) -> app_limited
//   cc_rate_app_limited(cc, inflight)
//   cc_on_congestion(cc, now, inflight)  one per loss-recovery episode
//   cc_on_ecn(cc, now, inflight)         ECN-Echo / CE increase
//   cc_on_lost(cc, snap, bytes, app_limited)  each packet marked lost
//   cc_on_rto(cc, inflight); cc_on_persistent(cc, inflight)  (QUIC §7.6)
//   cc_save(cc); cc_undo(cc, cwnd, ssthresh)  spurious-recovery undo
//   cc_cwnd, cc_ssthresh, cc_pacing_rate, cc_recovery_start_ns, cc_id
//   cc_detail(cc, k): k = 0 / 1 per controller: CUBIC W_max / K ns, BBR
//       max_bw bytes/s / min_rtt ns, Vegas BaseRTT / last diff (bytes),
//       LEDBAT base delay / queuing delay (ns), NewReno 0
//   cc_default() -> id: the system default, initially the boot argument
//       net.cc=<name> or CUBIC; cc_set_default(id) -> 0 | -EINVAL
//   cc_by_name(name, len) -> id | -EINVAL; cc_name(id) -> NUL-terminated
//   cc_inits(id) -> connections (and QUIC paths) cc_init started with it
//   cc_round(cc, ev, next_round_ptr) -> i1   packet-timed round start
//       (draft-ietf-ccwg-bbr-07 §5.5.1), for the round-based controllers
//   cc_muldiv(a, b, c) -> a * b / c in 128 bits (unsigned)
// No locking: the connection's owner serialises calls.
// Complexity: every call O(1) plus the controller's O(1) work.
module {
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @boot_arg(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  func.func private @cubic_init(!llvm.ptr, i64, i1)
  func.func private @cubic_on_ack(!llvm.ptr, !llvm.ptr)
  func.func private @cubic_on_congestion(!llvm.ptr, i64, i64)
  func.func private @cubic_on_rto(!llvm.ptr, i64)
  func.func private @cubic_on_persistent(!llvm.ptr, i64)
  func.func private @cubic_save(!llvm.ptr)
  func.func private @cubic_undo(!llvm.ptr, i64, i64)
  func.func private @cubic_detail(!llvm.ptr, i64) -> i64
  func.func private @reno_init(!llvm.ptr, i64, i1)
  func.func private @reno_on_ack(!llvm.ptr, !llvm.ptr)
  func.func private @reno_on_congestion(!llvm.ptr, i64, i64)
  func.func private @reno_on_rto(!llvm.ptr, i64)
  func.func private @reno_on_persistent(!llvm.ptr, i64)
  func.func private @bbr_init(!llvm.ptr, i64, i1)
  func.func private @bbr_on_ack(!llvm.ptr, !llvm.ptr)
  func.func private @bbr_on_congestion(!llvm.ptr, i64, i64)
  func.func private @bbr_on_ecn(!llvm.ptr, i64, i64)
  func.func private @bbr_on_lost(!llvm.ptr, !llvm.ptr, i64, i1)
  func.func private @bbr_on_rto(!llvm.ptr, i64)
  func.func private @bbr_on_restart(!llvm.ptr, i64)
  func.func private @bbr_undo(!llvm.ptr)
  func.func private @bbr_detail(!llvm.ptr, i64) -> i64
  func.func private @vegas_init(!llvm.ptr, i64, i1)
  func.func private @vegas_on_ack(!llvm.ptr, !llvm.ptr)
  func.func private @vegas_detail(!llvm.ptr, i64) -> i64
  func.func private @ledbat_init(!llvm.ptr, i64, i1)
  func.func private @ledbat_on_ack(!llvm.ptr, !llvm.ptr)
  func.func private @ledbat_on_congestion(!llvm.ptr, i64, i64)
  func.func private @ledbat_detail(!llvm.ptr, i64) -> i64

  llvm.mlir.global internal @default_id(-1 : i64) {alignment = 8 : i64} : i64
  // Connections (and QUIC paths) started per controller (cc_init).
  llvm.mlir.global internal @inits(dense<0> : tensor<5xi64>) {alignment = 8 : i64} : !llvm.array<5 x i64>
  // Names in id order, NUL-terminated.
  llvm.mlir.global internal constant @names("cubic\00newreno\00bbr\00vegas\00ledbat\00")
  llvm.mlir.global internal constant @k_cc("net.cc")

  //===-- arithmetic -------------------------------------------------------===//

  // The 128-bit product, divided by a 64-bit divisor (the quotient is
  // truncated to 64 bits; a zero divisor counts as 1): native 64-bit
  // division when the product fits, else the high word first (hi % d < d)
  // and then one 128 by 64-bit `div` (native.udiv128) for the low quotient
  // word.  O(1): two divisions at most.
  func.func @cc_muldiv(%a: i64, %b: i64, %c: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %s64 = arith.constant 64 : i128
    %a2 = arith.extui %a : i64 to i128
    %b2 = arith.extui %b : i64 to i128
    %d0 = arith.maxui %c, %c1 : i64
    %p = arith.muli %a2, %b2 : i128
    %lo = arith.trunci %p : i128 to i64
    %hi2 = arith.shrui %p, %s64 : i128
    %hi = arith.trunci %hi2 : i128 to i64
    %small = arith.cmpi eq, %hi, %c0 : i64
    %r = scf.if %small -> (i64) {
      %q = arith.divui %lo, %d0 : i64
      scf.yield %q : i64
    } else {
      %rh = arith.remui %hi, %d0 : i64
      %q, %rem = native.udiv128 %rh, %lo by %d0
      scf.yield %q : i64
    }
    return %r : i64
  }

  //===-- registry and default ---------------------------------------------===//

  // Start of name `id` in @names (ids are in range).
  func.func private @name_at(%id: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = arith.constant 0 : i8
    %base = llvm.mlir.addressof @names : !llvm.ptr
    %r = scf.for %i = %c0 to %id step %c1 iter_args(%p = %base) -> (!llvm.ptr) : i64 {
      %q = scf.while (%x = %p) : (!llvm.ptr) -> !llvm.ptr {
        %b = llvm.load %x : !llvm.ptr -> i8
        %more = arith.cmpi ne, %b, %z : i8
        scf.condition(%more) %x : !llvm.ptr
      } do {
      ^bb0(%x: !llvm.ptr):
        %n = llvm.getelementptr %x[1] : (!llvm.ptr) -> !llvm.ptr, i8
        scf.yield %n : !llvm.ptr
      }
      %nx = llvm.getelementptr %q[1] : (!llvm.ptr) -> !llvm.ptr, i8
      scf.yield %nx : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @cc_name(%id: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %n = layout.constant @CC_COUNT
    %lo = arith.maxsi %id, %c0 : i64
    %ok = arith.cmpi slt, %lo, %n : i64
    %c1 = arith.constant 1 : i64
    %last = arith.subi %n, %c1 : i64
    %k = arith.select %ok, %lo, %last : i64
    %p = func.call @name_at(%k) : (i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func @cc_by_name(%s: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %z32 = arith.constant 0 : i32
    %n = layout.constant @CC_COUNT
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%found = %einval) -> (i64) : i64 {
      %p = func.call @name_at(%i) : (i64) -> !llvm.ptr
      %nl = llvm.call @strlen(%p) : (!llvm.ptr) -> i64
      %samelen = arith.cmpi eq, %nl, %len : i64
      %hit = scf.if %samelen -> (i1) {
        %m = llvm.call @memcmp(%p, %s, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %eq = arith.cmpi eq, %m, %z32 : i32
        scf.yield %eq : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %none = arith.cmpi slt, %found, %c0 : i64
      %take = arith.andi %hit, %none : i1
      %f2 = arith.select %take, %i, %found : i64
      scf.yield %f2 : i64
    }
    %pos = arith.cmpi sgt, %len, %c0 : i64
    %res = arith.select %pos, %r, %einval : i64
    return %res : i64
  }

  func.func @cc_default() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @default_id : !llvm.ptr
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %unset = arith.cmpi slt, %v, %c0 : i64
    %r = scf.if %unset -> (i64) {
      // First use: the boot argument net.cc=<name> (core/cmdline.mlir).
      %key = llvm.mlir.addressof @k_cc : !llvm.ptr
      %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %a = llvm.call @boot_arg(%key, %c6, %lenp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      %has = llvm.icmp "ne" %a, %null : !llvm.ptr
      %id = scf.if %has -> (i64) {
        %n = llvm.load %lenp : !llvm.ptr -> i64
        %x = func.call @cc_by_name(%a, %n) : (!llvm.ptr, i64) -> i64
        %bad = arith.cmpi slt, %x, %c0 : i64
        %y = arith.select %bad, %c0, %x : i64
        scf.yield %y : i64
      } else {
        scf.yield %c0 : i64
      }
      %x = llvm.cmpxchg %g, %v, %id acq_rel acquire : !llvm.ptr, i64
      %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
      %cur = llvm.extractvalue %x[0] : !llvm.struct<(i64, i1)>
      %res = arith.select %won, %id, %cur : i64
      scf.yield %res : i64
    } else {
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @cc_set_default(%id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %n = layout.constant @CC_COUNT
    %ge = arith.cmpi sge, %id, %c0 : i64
    %lt = arith.cmpi slt, %id, %n : i64
    %ok = arith.andi %ge, %lt : i1
    %r = scf.if %ok -> (i64) {
      %g = llvm.mlir.addressof @default_id : !llvm.ptr
      llvm.store %id, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  //===-- life cycle ---------------------------------------------------------===//

  func.func private @ctl_init(%cc: !llvm.ptr, %now: i64, %fresh: i1) {
    %id = layout.load %cc, @cc::@id : !llvm.ptr -> i64
    %ki = arith.index_cast %id : i64 to index
    scf.index_switch %ki
    case 1 {
      func.call @reno_init(%cc, %now, %fresh) : (!llvm.ptr, i64, i1) -> ()
      scf.yield
    }
    case 2 {
      func.call @bbr_init(%cc, %now, %fresh) : (!llvm.ptr, i64, i1) -> ()
      scf.yield
    }
    case 3 {
      func.call @vegas_init(%cc, %now, %fresh) : (!llvm.ptr, i64, i1) -> ()
      scf.yield
    }
    case 4 {
      func.call @ledbat_init(%cc, %now, %fresh) : (!llvm.ptr, i64, i1) -> ()
      scf.yield
    }
    default {
      func.call @cubic_init(%cc, %now, %fresh) : (!llvm.ptr, i64, i1) -> ()
      scf.yield
    }
    return
  }

  func.func @cc_init(%cc: !llvm.ptr, %priv: !llvm.ptr, %id: i64, %mss: i64, %flags: i64, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %iwb = arith.constant 14600 : i64
    %z = arith.constant 0 : i8
    %sz = layout.size @cc
    %x = llvm.call @memset(%cc, %z, %sz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %m = arith.maxsi %mss, %c1 : i64
    %ten = arith.muli %m, %c10 : i64
    %two = arith.muli %m, %c2 : i64
    %lo = arith.maxsi %two, %iwb : i64
    %iw = arith.minsi %ten, %lo : i64
    %n = layout.constant @CC_COUNT
    %ge = arith.cmpi sge, %id, %c0 : i64
    %lt = arith.cmpi slt, %id, %n : i64
    %ok = arith.andi %ge, %lt : i1
    %idv = arith.select %ok, %id, %c0 : i64
    layout.store %idv, %cc, @cc::@id : i64, !llvm.ptr
    layout.store %m, %cc, @cc::@mss : i64, !llvm.ptr
    // TCP: Appropriate Byte Counting with L = 2 mss (RFC 3465 §2.2).
    %tcpb = arith.andi %flags, %c1 : i64
    %tcp = arith.cmpi ne, %tcpb, %c0 : i64
    %abc = arith.select %tcp, %two, %c0 : i64
    layout.store %abc, %cc, @cc::@abc : i64, !llvm.ptr
    layout.store %priv, %cc, @cc::@priv : !llvm.ptr, !llvm.ptr
    layout.store %iw, %cc, @cc::@init_cwnd : i64, !llvm.ptr
    layout.store %flags, %cc, @cc::@flags : i64, !llvm.ptr
    func.call @cc_restart(%cc, %now) : (!llvm.ptr, i64) -> ()
    return
  }

  // The controller starts over (initial window, ssthresh 2^62, no pacing
  // rate or recovery, fresh private state) and the delivery-rate
  // sampler's connection state stays: packets in flight carry snapshots
  // of C.delivered / C.lost, and a counter restarted below them would turn
  // their acknowledgements into negative (as unsigned: huge) samples.
  func.func @cc_restart(%cc: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %inf = arith.constant 4611686018427387904 : i64
    %z = arith.constant 0 : i8
    %iw = layout.load %cc, @cc::@init_cwnd : !llvm.ptr -> i64
    layout.store %iw, %cc, @cc::@cwnd : i64, !llvm.ptr
    layout.store %inf, %cc, @cc::@ssthresh : i64, !llvm.ptr
    layout.store %c0, %cc, @cc::@pacing_rate : i64, !llvm.ptr
    layout.store %c0, %cc, @cc::@recovery_start : i64, !llvm.ptr
    %priv = layout.load %cc, @cc::@priv : !llvm.ptr -> !llvm.ptr
    %pb = layout.constant @CC_PRIV_BYTES
    %y = llvm.call @memset(%priv, %z, %pb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %true = arith.constant true
    func.call @ctl_init(%cc, %now, %true) : (!llvm.ptr, i64, i1) -> ()
    %id = layout.load %cc, @cc::@id : !llvm.ptr -> i64
    %g = llvm.mlir.addressof @inits : !llvm.ptr
    %slot = llvm.getelementptr %g[0, %id] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<5 x i64>
    %o = llvm.atomicrmw add %slot, %c1 monotonic : !llvm.ptr, i64
    return
  }

  func.func @cc_inits(%id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %n = layout.constant @CC_COUNT
    %ge = arith.cmpi sge, %id, %c0 : i64
    %lt = arith.cmpi slt, %id, %n : i64
    %ok = arith.andi %ge, %lt : i1
    %r = scf.if %ok -> (i64) {
      %g = llvm.mlir.addressof @inits : !llvm.ptr
      %slot = llvm.getelementptr %g[0, %id] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<5 x i64>
      %v = llvm.load %slot atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @cc_set(%cc: !llvm.ptr, %id: i64, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %z = arith.constant 0 : i8
    %n = layout.constant @CC_COUNT
    %ge = arith.cmpi sge, %id, %c0 : i64
    %lt = arith.cmpi slt, %id, %n : i64
    %ok = arith.andi %ge, %lt : i1
    %r = scf.if %ok -> (i64) {
      %cur = layout.load %cc, @cc::@id : !llvm.ptr -> i64
      %other = arith.cmpi ne, %cur, %id : i64
      scf.if %other {
        layout.store %id, %cc, @cc::@id : i64, !llvm.ptr
        layout.store %c0, %cc, @cc::@pacing_rate : i64, !llvm.ptr
        %priv = layout.load %cc, @cc::@priv : !llvm.ptr -> !llvm.ptr
        %pb = layout.constant @CC_PRIV_BYTES
        %y = llvm.call @memset(%priv, %z, %pb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        %false = arith.constant false
        func.call @ctl_init(%cc, %now, %false) : (!llvm.ptr, i64, i1) -> ()
      }
      scf.yield %c0 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  //===-- delivery-rate sampling ---------------------------------------------===//

  func.func @cc_rate_sent(%cc: !llvm.ptr, %snap: !llvm.ptr, %now: i64, %inflight: i64, %bytes: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %idle = arith.cmpi sle, %inflight, %c0 : i64
    %al = layout.load %cc, @cc::@app_limited : !llvm.ptr -> i64
    %app = arith.cmpi ne, %al, %c0 : i64
    scf.if %idle {
      // BBR's per-transmit step (§5.4.1): restarting after an idle period.
      %restart = arith.andi %idle, %app : i1
      scf.if %restart {
        %id = layout.load %cc, @cc::@id : !llvm.ptr -> i64
        %bbr = layout.constant @CC_BBR
        %isb = arith.cmpi eq, %id, %bbr : i64
        scf.if %isb {
          func.call @bbr_on_restart(%cc, %now) : (!llvm.ptr, i64) -> ()
        }
      }
      layout.store %now, %cc, @cc::@first_sent_time : i64, !llvm.ptr
      layout.store %now, %cc, @cc::@delivered_time : i64, !llvm.ptr
    }
    %d = layout.load %cc, @cc::@delivered : !llvm.ptr -> i64
    %dt = layout.load %cc, @cc::@delivered_time : !llvm.ptr -> i64
    %ft = layout.load %cc, @cc::@first_sent_time : !llvm.ptr -> i64
    %lost = layout.load %cc, @cc::@lost : !llvm.ptr -> i64
    layout.store %d, %snap, @cc_snap::@delivered : i64, !llvm.ptr
    layout.store %dt, %snap, @cc_snap::@delivered_time : i64, !llvm.ptr
    layout.store %ft, %snap, @cc_snap::@first_sent_time : i64, !llvm.ptr
    %fl0 = arith.maxsi %inflight, %c0 : i64
    %fl = arith.addi %fl0, %bytes : i64
    %fl32 = arith.trunci %fl : i64 to i32
    layout.store %fl32, %snap, @cc_snap::@tx_in_flight : i32, !llvm.ptr
    %l32 = arith.trunci %lost : i64 to i32
    layout.store %l32, %snap, @cc_snap::@lost : i32, !llvm.ptr
    return %app : i1
  }

  func.func @cc_ack_begin(%ev: !llvm.ptr, %now: i64) {
    %z = arith.constant 0 : i8
    %sz = layout.size @cc_ack
    %x = llvm.call @memset(%ev, %z, %sz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    layout.store %now, %ev, @cc_ack::@now : i64, !llvm.ptr
    return
  }

  func.func @cc_rate_delivered(%cc: !llvm.ptr, %ev: !llvm.ptr, %snap: !llvm.ptr, %sent: i64, %pid: i64, %bytes: i64, %app: i1) {
    %c0 = arith.constant 0 : i64
    %mask = arith.constant 4294967295 : i64
    %now = layout.load %ev, @cc_ack::@now : !llvm.ptr -> i64
    %d0 = layout.load %cc, @cc::@delivered : !llvm.ptr -> i64
    %d1 = arith.addi %d0, %bytes : i64
    layout.store %d1, %cc, @cc::@delivered : i64, !llvm.ptr
    layout.store %now, %cc, @cc::@delivered_time : i64, !llvm.ptr
    %nw0 = layout.load %ev, @cc_ack::@newly : !llvm.ptr -> i64
    %nw1 = arith.addi %nw0, %bytes : i64
    layout.store %nw1, %ev, @cc_ack::@newly : i64, !llvm.ptr
    %has = layout.load %ev, @cc_ack::@has : !llvm.ptr -> i64
    %none = arith.cmpi eq, %has, %c0 : i64
    %fst = layout.load %cc, @cc::@first_sent_time : !llvm.ptr -> i64
    %later = arith.cmpi sgt, %sent, %fst : i64
    %same = arith.cmpi eq, %sent, %fst : i64
    %lid = layout.load %ev, @cc_ack::@newest_id : !llvm.ptr -> i64
    %higher = arith.cmpi sgt, %pid, %lid : i64
    %tie = arith.andi %same, %higher : i1
    %n0 = arith.ori %none, %later : i1
    %newest = arith.ori %n0, %tie : i1
    scf.if %newest {
      %c1 = arith.constant 1 : i64
      layout.store %c1, %ev, @cc_ack::@has : i64, !llvm.ptr
      %pd = layout.load %snap, @cc_snap::@delivered : !llvm.ptr -> i64
      %pt = layout.load %snap, @cc_snap::@delivered_time : !llvm.ptr -> i64
      %pf = layout.load %snap, @cc_snap::@first_sent_time : !llvm.ptr -> i64
      %ptx = layout.load %snap, @cc_snap::@tx_in_flight : !llvm.ptr -> i32
      %pl = layout.load %snap, @cc_snap::@lost : !llvm.ptr -> i32
      layout.store %pd, %ev, @cc_ack::@prior_delivered : i64, !llvm.ptr
      layout.store %pt, %ev, @cc_ack::@prior_time : i64, !llvm.ptr
      %ai = arith.extui %app : i1 to i64
      layout.store %ai, %ev, @cc_ack::@app : i64, !llvm.ptr
      %se = arith.subi %sent, %pf : i64
      layout.store %se, %ev, @cc_ack::@send_elapsed : i64, !llvm.ptr
      %ae = arith.subi %now, %pt : i64
      layout.store %ae, %ev, @cc_ack::@ack_elapsed : i64, !llvm.ptr
      layout.store %pid, %ev, @cc_ack::@newest_id : i64, !llvm.ptr
      layout.store %sent, %ev, @cc_ack::@newest_sent : i64, !llvm.ptr
      layout.store %sent, %cc, @cc::@first_sent_time : i64, !llvm.ptr
      %tx = arith.extui %ptx : i32 to i64
      layout.store %tx, %ev, @cc_ack::@tx_in_flight : i64, !llvm.ptr
      %cl = layout.load %cc, @cc::@lost : !llvm.ptr -> i64
      %pl64 = arith.extui %pl : i32 to i64
      %dl0 = arith.subi %cl, %pl64 : i64
      %dl = arith.andi %dl0, %mask : i64
      layout.store %dl, %ev, @cc_ack::@rs_lost : i64, !llvm.ptr
    }
    return
  }

  func.func @cc_rate_app_limited(%cc: !llvm.ptr, %inflight: i64) {
    %c1 = arith.constant 1 : i64
    %d = layout.load %cc, @cc::@delivered : !llvm.ptr -> i64
    %s = arith.addi %d, %inflight : i64
    %v = arith.maxsi %s, %c1 : i64
    layout.store %v, %cc, @cc::@app_limited : i64, !llvm.ptr
    return
  }

  // GenerateRateSample (§4.1.2.3) into ev.
  func.func private @rate_sample(%cc: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %e9 = arith.constant 1000000000 : i64
    %d = layout.load %cc, @cc::@delivered : !llvm.ptr -> i64
    %al = layout.load %cc, @cc::@app_limited : !llvm.ptr -> i64
    %set = arith.cmpi ne, %al, %c0 : i64
    %gone = arith.cmpi sgt, %d, %al : i64
    %clr = arith.andi %set, %gone : i1
    scf.if %clr {
      layout.store %c0, %cc, @cc::@app_limited : i64, !llvm.ptr
    }
    %has = layout.load %ev, @cc_ack::@has : !llvm.ptr -> i64
    %pt = layout.load %ev, @cc_ack::@prior_time : !llvm.ptr -> i64
    %h = arith.cmpi ne, %has, %c0 : i64
    %ptok = arith.cmpi ne, %pt, %c0 : i64
    %go = arith.andi %h, %ptok : i1
    scf.if %go {
      %se = layout.load %ev, @cc_ack::@send_elapsed : !llvm.ptr -> i64
      %ae = layout.load %ev, @cc_ack::@ack_elapsed : !llvm.ptr -> i64
      %iv = arith.maxsi %se, %ae : i64
      %pd = layout.load %ev, @cc_ack::@prior_delivered : !llvm.ptr -> i64
      %dd = arith.subi %d, %pd : i64
      layout.store %iv, %ev, @cc_ack::@interval : i64, !llvm.ptr
      layout.store %dd, %ev, @cc_ack::@delivered : i64, !llvm.ptr
      %mr = layout.load %ev, @cc_ack::@min_rtt : !llvm.ptr -> i64
      %longer = arith.cmpi sge, %iv, %mr : i64
      %pos = arith.cmpi sgt, %iv, %c0 : i64
      %ok = arith.andi %longer, %pos : i1
      scf.if %ok {
        %r = func.call @cc_muldiv(%dd, %e9, %iv) : (i64, i64, i64) -> i64
        layout.store %r, %ev, @cc_ack::@rate : i64, !llvm.ptr
      }
    }
    return
  }

  func.func @cc_round(%cc: !llvm.ptr, %ev: !llvm.ptr, %next: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %has = layout.load %ev, @cc_ack::@has : !llvm.ptr -> i64
    %h = arith.cmpi ne, %has, %c0 : i64
    %pd = layout.load %ev, @cc_ack::@prior_delivered : !llvm.ptr -> i64
    %nr = llvm.load %next : !llvm.ptr -> i64
    %past = arith.cmpi sge, %pd, %nr : i64
    %r = arith.andi %h, %past : i1
    scf.if %r {
      %d = layout.load %cc, @cc::@delivered : !llvm.ptr -> i64
      llvm.store %d, %next : i64, !llvm.ptr
    }
    return %r : i1
  }

  //===-- events -------------------------------------------------------------===//

  func.func @cc_on_ack(%cc: !llvm.ptr, %ev: !llvm.ptr) {
    func.call @rate_sample(%cc, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
    %id = layout.load %cc, @cc::@id : !llvm.ptr -> i64
    %ki = arith.index_cast %id : i64 to index
    scf.index_switch %ki
    case 1 {
      func.call @reno_on_ack(%cc, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield
    }
    case 2 {
      func.call @bbr_on_ack(%cc, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield
    }
    case 3 {
      func.call @vegas_on_ack(%cc, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield
    }
    case 4 {
      func.call @ledbat_on_ack(%cc, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield
    }
    default {
      func.call @cubic_on_ack(%cc, %ev) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield
    }
    return
  }

  // Loss (ecn = false) or ECN (true) congestion event.
  func.func private @congestion(%cc: !llvm.ptr, %now: i64, %inflight: i64, %ecn: i1) {
    layout.store %now, %cc, @cc::@recovery_start : i64, !llvm.ptr
    %id = layout.load %cc, @cc::@id : !llvm.ptr -> i64
    %ki = arith.index_cast %id : i64 to index
    scf.index_switch %ki
    case 1 {
      func.call @reno_on_congestion(%cc, %now, %inflight) : (!llvm.ptr, i64, i64) -> ()
      scf.yield
    }
    case 2 {
      scf.if %ecn {
        func.call @bbr_on_ecn(%cc, %now, %inflight) : (!llvm.ptr, i64, i64) -> ()
      } else {
        func.call @bbr_on_congestion(%cc, %now, %inflight) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.yield
    }
    case 3 {
      // Vegas keeps Reno's response to loss (Brakmo & Peterson §3.3).
      func.call @reno_on_congestion(%cc, %now, %inflight) : (!llvm.ptr, i64, i64) -> ()
      scf.yield
    }
    case 4 {
      func.call @ledbat_on_congestion(%cc, %now, %inflight) : (!llvm.ptr, i64, i64) -> ()
      scf.yield
    }
    default {
      func.call @cubic_on_congestion(%cc, %now, %inflight) : (!llvm.ptr, i64, i64) -> ()
      scf.yield
    }
    return
  }

  func.func @cc_on_congestion(%cc: !llvm.ptr, %now: i64, %inflight: i64) {
    %f = arith.constant false
    func.call @congestion(%cc, %now, %inflight, %f) : (!llvm.ptr, i64, i64, i1) -> ()
    return
  }

  func.func @cc_on_ecn(%cc: !llvm.ptr, %now: i64, %inflight: i64) {
    %t = arith.constant true
    func.call @congestion(%cc, %now, %inflight, %t) : (!llvm.ptr, i64, i64, i1) -> ()
    return
  }

  func.func @cc_on_lost(%cc: !llvm.ptr, %snap: !llvm.ptr, %bytes: i64, %app: i1) {
    %l0 = layout.load %cc, @cc::@lost : !llvm.ptr -> i64
    %l1 = arith.addi %l0, %bytes : i64
    layout.store %l1, %cc, @cc::@lost : i64, !llvm.ptr
    %id = layout.load %cc, @cc::@id : !llvm.ptr -> i64
    %bbr = layout.constant @CC_BBR
    %isb = arith.cmpi eq, %id, %bbr : i64
    scf.if %isb {
      func.call @bbr_on_lost(%cc, %snap, %bytes, %app) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    }
    return
  }

  // RTO (persistent = false) or QUIC persistent congestion (true).
  func.func private @collapse(%cc: !llvm.ptr, %inflight: i64, %persistent: i1) {
    %id = layout.load %cc, @cc::@id : !llvm.ptr -> i64
    %ki = arith.index_cast %id : i64 to index
    scf.index_switch %ki
    case 0 {
      scf.if %persistent {
        func.call @cubic_on_persistent(%cc, %inflight) : (!llvm.ptr, i64) -> ()
      } else {
        func.call @cubic_on_rto(%cc, %inflight) : (!llvm.ptr, i64) -> ()
      }
      scf.yield
    }
    case 2 {
      func.call @bbr_on_rto(%cc, %inflight) : (!llvm.ptr, i64) -> ()
      scf.yield
    }
    default {
      // NewReno and the delay-based controllers: RFC 5681 §3.1 / RFC
      // 9002 §7.6.2 (LEDBAT and Vegas react to timeouts as TCP does).
      scf.if %persistent {
        func.call @reno_on_persistent(%cc, %inflight) : (!llvm.ptr, i64) -> ()
      } else {
        func.call @reno_on_rto(%cc, %inflight) : (!llvm.ptr, i64) -> ()
      }
      scf.yield
    }
    return
  }

  func.func @cc_on_rto(%cc: !llvm.ptr, %inflight: i64) {
    %f = arith.constant false
    func.call @collapse(%cc, %inflight, %f) : (!llvm.ptr, i64, i1) -> ()
    return
  }

  func.func @cc_on_persistent(%cc: !llvm.ptr, %inflight: i64) {
    %t = arith.constant true
    func.call @collapse(%cc, %inflight, %t) : (!llvm.ptr, i64, i1) -> ()
    return
  }

  func.func @cc_save(%cc: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %id = layout.load %cc, @cc::@id : !llvm.ptr -> i64
    %isc = arith.cmpi eq, %id, %c0 : i64
    scf.if %isc {
      func.call @cubic_save(%cc) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @cc_undo(%cc: !llvm.ptr, %cwnd: i64, %ssthresh: i64) {
    %cmax = arith.constant 2147483648 : i64
    %id = layout.load %cc, @cc::@id : !llvm.ptr -> i64
    %ki = arith.index_cast %id : i64 to index
    scf.index_switch %ki
    case 0 {
      func.call @cubic_undo(%cc, %cwnd, %ssthresh) : (!llvm.ptr, i64, i64) -> ()
      scf.yield
    }
    case 2 {
      func.call @bbr_undo(%cc) : (!llvm.ptr) -> ()
      scf.yield
    }
    default {
      %cw = arith.minsi %cwnd, %cmax : i64
      layout.store %cw, %cc, @cc::@cwnd : i64, !llvm.ptr
      layout.store %ssthresh, %cc, @cc::@ssthresh : i64, !llvm.ptr
      scf.yield
    }
    return
  }

  //===-- accessors ----------------------------------------------------------===//

  func.func @cc_id(%cc: !llvm.ptr) -> i64 {
    %v = layout.load %cc, @cc::@id : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @cc_cwnd(%cc: !llvm.ptr) -> i64 {
    %v = layout.load %cc, @cc::@cwnd : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @cc_ssthresh(%cc: !llvm.ptr) -> i64 {
    %v = layout.load %cc, @cc::@ssthresh : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @cc_pacing_rate(%cc: !llvm.ptr) -> i64 {
    %v = layout.load %cc, @cc::@pacing_rate : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @cc_recovery_start_ns(%cc: !llvm.ptr) -> i64 {
    %v = layout.load %cc, @cc::@recovery_start : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @cc_detail(%cc: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %id = layout.load %cc, @cc::@id : !llvm.ptr -> i64
    %ki = arith.index_cast %id : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %v = func.call @cubic_detail(%cc, %k) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 2 {
      %v = func.call @bbr_detail(%cc, %k) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 3 {
      %v = func.call @vegas_detail(%cc, %k) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 4 {
      %v = func.call @ledbat_detail(%cc, %k) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    default {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
}
