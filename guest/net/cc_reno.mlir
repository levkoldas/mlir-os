// NewReno congestion control (RFC 5681 §3.1 AIMD with the RFC 6582 fast
// recovery response) behind the interface of net/cc.mlir.  The window
// state is the @cc header; the private @cc_reno block keeps only the
// RFC 3465 §2.1 byte counter of congestion avoidance.
//
//   reno_on_ack(cc, ev): nothing when fast recovery holds the window,
//       nothing was acknowledged or the flow is not cwnd-limited (RFC 7661
//       §4.3 / RFC 9002 §7.8).  Slow start (cwnd < ssthresh): cwnd +=
//       min(acked, abc) up to ssthresh (RFC 3465 §2.2, L = 2 mss for TCP,
//       none for QUIC).  Congestion avoidance: bytes_acked += acked and
//       for every cwnd bytes counted cwnd grows by one mss (RFC 3465 §2.1,
//       RFC 5681 §3.1 "appropriate byte counting").
//   reno_on_congestion(cc, now, inflight): once per recovery episode
//       (RFC 6582 §3.2 step 2): ssthresh = max(FlightSize / 2, 2 mss)
//       (RFC 5681 eq. 4) and cwnd = ssthresh (the transport keeps the
//       pipe within it during recovery and deflates on the full ACK).
//   reno_on_rto(cc, inflight): the same ssthresh, cwnd = 1 mss (loss
//       window, RFC 5681 §3.1).
//   reno_on_persistent(cc, inflight): QUIC persistent congestion (RFC 9002
//       §7.6.2): the same ssthresh, cwnd = 2 mss (kMinimumWindow).
// The decreases touch only the header, so Vegas and LEDBAT++ reuse them
// for loss and timeouts.  Complexity: O(1) per call.
module {
  func.func @reno_init(%cc: !llvm.ptr, %now: i64, %fresh: i1) {
    %c0 = arith.constant 0 : i64
    %p = layout.load %cc, @cc::@priv : !llvm.ptr -> !llvm.ptr
    layout.store %c0, %p, @cc_reno::@ca_acked : i64, !llvm.ptr
    return
  }

  func.func @reno_on_ack(%cc: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %cmax = arith.constant 2147483648 : i64
    %acked = layout.load %ev, @cc_ack::@acked : !llvm.ptr -> i64
    %lim = layout.load %ev, @cc_ack::@cwnd_limited : !llvm.ptr -> i64
    %hold = layout.load %ev, @cc_ack::@hold : !llvm.ptr -> i64
    %g1 = arith.cmpi sgt, %acked, %c0 : i64
    %g2 = arith.cmpi ne, %lim, %c0 : i64
    %g3 = arith.cmpi eq, %hold, %c0 : i64
    %g12 = arith.andi %g1, %g2 : i1
    %grow = arith.andi %g12, %g3 : i1
    scf.if %grow {
      %cwnd = layout.load %cc, @cc::@cwnd : !llvm.ptr -> i64
      %ssth = layout.load %cc, @cc::@ssthresh : !llvm.ptr -> i64
      %ss = arith.cmpi slt, %cwnd, %ssth : i64
      scf.if %ss {
        %abc = layout.load %cc, @cc::@abc : !llvm.ptr -> i64
        %capped = arith.cmpi sgt, %abc, %c0 : i64
        %l = arith.minsi %acked, %abc : i64
        %inc = arith.select %capped, %l, %acked : i64
        %n0 = arith.addi %cwnd, %inc : i64
        %n1 = arith.minsi %n0, %ssth : i64
        %n2 = arith.minsi %n1, %cmax : i64
        layout.store %n2, %cc, @cc::@cwnd : i64, !llvm.ptr
      } else {
        %p = layout.load %cc, @cc::@priv : !llvm.ptr -> !llvm.ptr
        %mss = layout.load %cc, @cc::@mss : !llvm.ptr -> i64
        %b0 = layout.load %p, @cc_reno::@ca_acked : !llvm.ptr -> i64
        %b1 = arith.addi %b0, %acked : i64
        %cw1 = arith.maxsi %cwnd, %mss : i64
        %k = arith.divui %b1, %cw1 : i64
        %used = arith.muli %k, %cw1 : i64
        %rest = arith.subi %b1, %used : i64
        layout.store %rest, %p, @cc_reno::@ca_acked : i64, !llvm.ptr
        %inc = arith.muli %k, %mss : i64
        %n0 = arith.addi %cwnd, %inc : i64
        %n1 = arith.minsi %n0, %cmax : i64
        layout.store %n1, %cc, @cc::@cwnd : i64, !llvm.ptr
      }
    }
    return
  }

  // ssthresh = max(FlightSize / 2, 2 mss); returns it.
  func.func private @halve(%cc: !llvm.ptr, %inflight: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %mss = layout.load %cc, @cc::@mss : !llvm.ptr -> i64
    %fl = arith.maxsi %inflight, %c0 : i64
    %h = arith.shrui %fl, %c1 : i64
    %two = arith.shli %mss, %c1 : i64
    %ss = arith.maxsi %h, %two : i64
    layout.store %ss, %cc, @cc::@ssthresh : i64, !llvm.ptr
    return %ss : i64
  }

  func.func @reno_on_congestion(%cc: !llvm.ptr, %now: i64, %inflight: i64) {
    %ss = func.call @halve(%cc, %inflight) : (!llvm.ptr, i64) -> i64
    layout.store %ss, %cc, @cc::@cwnd : i64, !llvm.ptr
    return
  }

  func.func @reno_on_rto(%cc: !llvm.ptr, %inflight: i64) {
    %ss = func.call @halve(%cc, %inflight) : (!llvm.ptr, i64) -> i64
    %mss = layout.load %cc, @cc::@mss : !llvm.ptr -> i64
    layout.store %mss, %cc, @cc::@cwnd : i64, !llvm.ptr
    return
  }

  func.func @reno_on_persistent(%cc: !llvm.ptr, %inflight: i64) {
    %c1 = arith.constant 1 : i64
    %ss = func.call @halve(%cc, %inflight) : (!llvm.ptr, i64) -> i64
    %mss = layout.load %cc, @cc::@mss : !llvm.ptr -> i64
    %two = arith.shli %mss, %c1 : i64
    layout.store %two, %cc, @cc::@cwnd : i64, !llvm.ptr
    return
  }
}
