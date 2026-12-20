// TCP Vegas (L. Brakmo and L. Peterson, "TCP Vegas: End to End
// Congestion Avoidance on a Global Internet", IEEE JSAC 13(8), 1995)
// behind the interface of net/cc.mlir: a delay-based controller that
// keeps between alpha and beta segments queued at the bottleneck.
//
// BaseRTT is the minimum RTT of the connection; every packet-timed round
// (cc_round) the minimum RTT of the round gives
//   Diff = (Expected - Actual) x BaseRTT = cwnd x (RTT - BaseRTT) / RTT
// in bytes, the data the flow keeps queued.  With at least three RTT
// samples in the round (fewer: one Reno increment, as Linux tcp_vegas):
//   congestion avoidance: Diff < alpha = 1 mss: cwnd += 1 mss; Diff > beta
//     = 3 mss: cwnd -= 1 mss (ssthresh follows below it); else unchanged
//     (the paper's alpha = 1, beta = 3 buffers, §3.2);
//   slow start: Diff > gamma = 1 mss leaves it, cwnd = min(cwnd, target +
//     1 mss) with target = cwnd x BaseRTT / RTT, ssthresh just below
//     (§3.3, "modified slow start"); otherwise slow start grows cwnd by the
//     acknowledged bytes (abc-limited) only every other round, so the
//     expected and actual rates can be compared on the rounds between.
// cwnd stays >= 2 mss.  Losses, ECN and timeouts take Reno's response
// (net/cc_reno.mlir; the paper keeps Reno's fast retransmit and
// recovery).  Nothing grows while fast recovery holds the window or the
// flow is not cwnd-limited.
// Private state: @cc_vegas (guest/layout/cc.mlir).  O(1) per call.
module {
  func.func private @cc_round(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
  func.func private @cc_muldiv(i64, i64, i64) -> i64

  func.func @vegas_init(%cc: !llvm.ptr, %now: i64, %fresh: i1) {
    %c1 = arith.constant 1 : i64
    %inf = arith.constant 4611686018427387904 : i64
    %v = layout.load %cc, @cc::@priv : !llvm.ptr -> !llvm.ptr
    layout.store %inf, %v, @cc_vegas::@round_min : i64, !llvm.ptr
    layout.store %c1, %v, @cc_vegas::@ss_grow : i64, !llvm.ptr
    %d = layout.load %cc, @cc::@delivered : !llvm.ptr -> i64
    layout.store %d, %v, @cc_vegas::@next_round : i64, !llvm.ptr
    return
  }

  // The end of a round: the Vegas adjustment.
  func.func private @round_end(%cc: !llvm.ptr, %v: !llvm.ptr, %lim: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %inf = arith.constant 4611686018427387904 : i64
    %cmax = arith.constant 2147483648 : i64
    %cw = layout.load %cc, @cc::@cwnd : !llvm.ptr -> i64
    %ss = layout.load %cc, @cc::@ssthresh : !llvm.ptr -> i64
    %mss = layout.load %cc, @cc::@mss : !llvm.ptr -> i64
    %two = arith.muli %mss, %c2 : i64
    %n = layout.load %v, @cc_vegas::@samples : !llvm.ptr -> i64
    %base = layout.load %v, @cc_vegas::@base_rtt : !llvm.ptr -> i64
    %rtt = layout.load %v, @cc_vegas::@round_min : !llvm.ptr -> i64
    %enough = arith.cmpi sge, %n, %c3 : i64
    %inss = arith.cmpi slt, %cw, %ss : i64
    scf.if %enough {
      %q = arith.subi %rtt, %base : i64
      %diff = func.call @cc_muldiv(%cw, %q, %rtt) : (i64, i64, i64) -> i64
      layout.store %diff, %v, @cc_vegas::@diff : i64, !llvm.ptr
      %beta = arith.muli %mss, %c3 : i64
      scf.if %inss {
        %leave = arith.cmpi sgt, %diff, %mss : i64
        scf.if %leave {
          %tgt = func.call @cc_muldiv(%cw, %base, %rtt) : (i64, i64, i64) -> i64
          %t1 = arith.addi %tgt, %mss : i64
          %nc0 = arith.minsi %cw, %t1 : i64
          %nc = arith.maxsi %nc0, %two : i64
          layout.store %nc, %cc, @cc::@cwnd : i64, !llvm.ptr
          %ns0 = arith.subi %nc, %mss : i64
          %ns = arith.maxsi %ns0, %two : i64
          layout.store %ns, %cc, @cc::@ssthresh : i64, !llvm.ptr
        }
      } else {
        %down = arith.cmpi sgt, %diff, %beta : i64
        %up0 = arith.cmpi slt, %diff, %mss : i64
        %up = arith.andi %up0, %lim : i1
        scf.if %down {
          %nc0 = arith.subi %cw, %mss : i64
          %nc = arith.maxsi %nc0, %two : i64
          layout.store %nc, %cc, @cc::@cwnd : i64, !llvm.ptr
          %ns0 = arith.subi %nc, %mss : i64
          %ns1 = arith.maxsi %ns0, %two : i64
          %ns = arith.minsi %ss, %ns1 : i64
          layout.store %ns, %cc, @cc::@ssthresh : i64, !llvm.ptr
        }
        scf.if %up {
          %nc0 = arith.addi %cw, %mss : i64
          %nc = arith.minsi %nc0, %cmax : i64
          layout.store %nc, %cc, @cc::@cwnd : i64, !llvm.ptr
        }
      }
    } else {
      // Too few samples to judge: Reno's one segment per round.
      %true = arith.constant true
      %ca = arith.xori %inss, %true : i1
      %grow = arith.andi %ca, %lim : i1
      scf.if %grow {
        %nc0 = arith.addi %cw, %mss : i64
        %nc = arith.minsi %nc0, %cmax : i64
        layout.store %nc, %cc, @cc::@cwnd : i64, !llvm.ptr
      }
    }
    layout.store %inf, %v, @cc_vegas::@round_min : i64, !llvm.ptr
    layout.store %c0, %v, @cc_vegas::@samples : i64, !llvm.ptr
    %g = layout.load %v, @cc_vegas::@ss_grow : !llvm.ptr -> i64
    %g1 = arith.xori %g, %c1 : i64
    layout.store %g1, %v, @cc_vegas::@ss_grow : i64, !llvm.ptr
    %rc = layout.load %v, @cc_vegas::@round_count : !llvm.ptr -> i64
    %rc1 = arith.addi %rc, %c1 : i64
    layout.store %rc1, %v, @cc_vegas::@round_count : i64, !llvm.ptr
    return
  }

  func.func @vegas_on_ack(%cc: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cmax = arith.constant 2147483648 : i64
    %v = layout.load %cc, @cc::@priv : !llvm.ptr -> !llvm.ptr
    %rtt = layout.load %ev, @cc_ack::@rtt : !llvm.ptr -> i64
    %has = arith.cmpi sgt, %rtt, %c0 : i64
    scf.if %has {
      %b0 = layout.load %v, @cc_vegas::@base_rtt : !llvm.ptr -> i64
      %unset = arith.cmpi eq, %b0, %c0 : i64
      %lower = arith.minsi %b0, %rtt : i64
      %b1 = arith.select %unset, %rtt, %lower : i64
      layout.store %b1, %v, @cc_vegas::@base_rtt : i64, !llvm.ptr
      %m0 = layout.load %v, @cc_vegas::@round_min : !llvm.ptr -> i64
      %m1 = arith.minsi %m0, %rtt : i64
      layout.store %m1, %v, @cc_vegas::@round_min : i64, !llvm.ptr
      %n = layout.load %v, @cc_vegas::@samples : !llvm.ptr -> i64
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %v, @cc_vegas::@samples : i64, !llvm.ptr
    }
    %acked = layout.load %ev, @cc_ack::@acked : !llvm.ptr -> i64
    %limv = layout.load %ev, @cc_ack::@cwnd_limited : !llvm.ptr -> i64
    %hold = layout.load %ev, @cc_ack::@hold : !llvm.ptr -> i64
    %lim = arith.cmpi ne, %limv, %c0 : i64
    %free = arith.cmpi eq, %hold, %c0 : i64
    %nr = layout.addr %v, @cc_vegas::@next_round : !llvm.ptr
    %rs = func.call @cc_round(%cc, %ev, %nr) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    %adj = arith.andi %rs, %free : i1
    scf.if %adj {
      func.call @round_end(%cc, %v, %lim) : (!llvm.ptr, !llvm.ptr, i1) -> ()
    }
    // Slow start, every other round.
    %cw = layout.load %cc, @cc::@cwnd : !llvm.ptr -> i64
    %ss = layout.load %cc, @cc::@ssthresh : !llvm.ptr -> i64
    %g = layout.load %v, @cc_vegas::@ss_grow : !llvm.ptr -> i64
    %inss = arith.cmpi slt, %cw, %ss : i64
    %gr = arith.cmpi ne, %g, %c0 : i64
    %pos = arith.cmpi sgt, %acked, %c0 : i64
    %a1 = arith.andi %inss, %gr : i1
    %a2 = arith.andi %a1, %pos : i1
    %a3 = arith.andi %a2, %lim : i1
    %go = arith.andi %a3, %free : i1
    scf.if %go {
      %abc = layout.load %cc, @cc::@abc : !llvm.ptr -> i64
      %capped = arith.cmpi sgt, %abc, %c0 : i64
      %l = arith.minsi %acked, %abc : i64
      %inc = arith.select %capped, %l, %acked : i64
      %n0 = arith.addi %cw, %inc : i64
      %n1 = arith.minsi %n0, %ss : i64
      %n2 = arith.minsi %n1, %cmax : i64
      layout.store %n2, %cc, @cc::@cwnd : i64, !llvm.ptr
    }
    return
  }

  // 0: BaseRTT (ns), 1: the last Diff (bytes).
  func.func @vegas_detail(%cc: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %v = layout.load %cc, @cc::@priv : !llvm.ptr -> !llvm.ptr
    %b = layout.load %v, @cc_vegas::@base_rtt : !llvm.ptr -> i64
    %d = layout.load %v, @cc_vegas::@diff : !llvm.ptr -> i64
    %is0 = arith.cmpi eq, %k, %c0 : i64
    %r = arith.select %is0, %b, %d : i64
    return %r : i64
  }
}
