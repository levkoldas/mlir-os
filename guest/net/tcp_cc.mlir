// TCP's RTT estimator and its link to the congestion controller of
// net/cc.mlir (the controllers themselves, shared with QUIC, are
// net/cc*.mlir).  Times in ns.  No locking: the owner serialises calls.
//
// Pacing rate (spec §10.5, §11.2):
//   tcp_pacing_rate(t) -> bytes/s, 0 = do not pace: nothing before the
//       first RTT sample; the controller's own rate when it sets one (BBR);
//       else ratio * max(cwnd, SND.NXT - SND.UNA) / SRTT with ratio 2 in
//       slow start below half ssthresh and 1.2 otherwise (Linux
//       tcp_update_pacing_rate, sysctl_tcp_pacing_ss_ratio 200 and
//       sysctl_tcp_pacing_ca_ratio 120): slow start doubles cwnd per RTT,
//       so a 1.2 ratio there would pace it to 1.2x per round.  The one
//       function the pacing mechanism (net/tcp_out.mlir) asks for the
//       rate.
//
// RTT estimator (RFC 6298):
//   rtt_init(r): RTO = 1 s (§2.1), no sample.
//   rtt_sample(r, rtt_ns): first sample R: SRTT = R, RTTVAR = R/2 (§2.2);
//       later RTTVAR = 3/4 RTTVAR + 1/4 |SRTT - R| (with the old SRTT), then
//       SRTT = 7/8 SRTT + 1/8 R (§2.3); RTO = SRTT + max(G, 4*RTTVAR) with
//       clock granularity G = 1 ms, clamped to [200 ms, 60 s], which also
//       drops any backoff (§5.7).  The 200 ms floor is Linux's TCP_RTO_MIN,
//       not the 1 s of §2.4: the 1 s floor guards against coarse-clock
//       spurious timeouts that a ns clock with RACK/TLP loss detection does
//       not have, and it would cost a full second per tail loss on LAN
//       paths.  Samples must come from segments never retransmitted (Karn,
//       §3; the caller's job).  Negative samples count as 0.
//   rtt_backoff(r): RTO = min(2*RTO, 60 s) (§5.5).
//   rtt_eifel(r, srtt_prev, rttvar_prev, rtt_ns): the first sample after
//       a spurious timeout (RFC 4015 §3.1 step 11): SRTT = max(SRTT_prev,
//       R), RTTVAR = max(RTTVAR_prev, R/2), RTO = SRTT + max(G, 4*RTTVAR)
//       with the same bounds (and min / latest / count as for a sample).
//   rtt_rto_ns, rtt_srtt_ns, rtt_rttvar_ns, rtt_latest_ns (0 before the
//   first sample), rtt_min_ns: minimum RTT over the last 300 s, 0 before
//   the first sample (RFC 8985 §6.2 uses it for the RACK reordering
//   window); rtt_has_sample(r) -> i1.
// Min RTT: Kathleen Nichols' windowed min filter (lib/algo/slidmax.mlir,
// as Linux tcp_update_rtt_min with its default tcp_min_rtt_wlen of
// 300 s), fed with every sample at monotonic_ns(): a path change that
// lengthens the RTT is reflected once the shorter samples age out,
// unlike a connection-lifetime minimum.
// RTT state (@tcp_rtt, 88 B, guest/layout/tcp_conn.mlir): SRTT, RTTVAR,
// RTO (with backoff), the min-RTT filter (@winmin), latest RTT, sample
// count.
//
// Complexity: every call O(1).
module {
  llvm.func @monotonic_ns() -> i64
  llvm.func @wmin_reset(!llvm.ptr, i64, i64)
  llvm.func @wmin_update(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @wmin_get(!llvm.ptr) -> i64
  func.func private @cc_pacing_rate(!llvm.ptr) -> i64
  func.func private @cc_cwnd(!llvm.ptr) -> i64
  func.func private @cc_ssthresh(!llvm.ptr) -> i64
  func.func private @cc_muldiv(i64, i64, i64) -> i64

  //===-- pacing rate -------------------------------------------------------===//

  func.func @tcp_pacing_rate(%t: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %e9 = arith.constant 1000000000 : i64
    %r = layout.addr %t, @tcp_conn::@rtt : !llvm.ptr
    %has = func.call @rtt_has_sample(%r) : (!llvm.ptr) -> i1
    %rate = scf.if %has -> (i64) {
      %cc = layout.addr %t, @tcp_conn::@cc : !llvm.ptr
      %own = func.call @cc_pacing_rate(%cc) : (!llvm.ptr) -> i64
      %set = arith.cmpi sgt, %own, %c0 : i64
      %v = scf.if %set -> (i64) {
        scf.yield %own : i64
      } else {
        %cw = func.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
        %ss = func.call @cc_ssthresh(%cc) : (!llvm.ptr) -> i64
        %una = layout.load %t, @tcp_conn::@una : !llvm.ptr -> i64
        %nxt = layout.load %t, @tcp_conn::@nxt : !llvm.ptr -> i64
        %flight = arith.subi %nxt, %una : i64
        %w = arith.maxsi %cw, %flight : i64
        %srtt = func.call @rtt_srtt_ns(%r) : (!llvm.ptr) -> i64
        %hss = arith.shrui %ss, %c1 : i64
        %slow = arith.cmpi ult, %cw, %hss : i64
        %num = arith.select %slow, %c10, %c6 : i64
        %wn = arith.muli %w, %num : i64
        %s5 = arith.muli %srtt, %c5 : i64
        %x = func.call @cc_muldiv(%wn, %e9, %s5) : (i64, i64, i64) -> i64
        scf.yield %x : i64
      }
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %rate : i64
  }

  //===-- RTT estimator (RFC 6298) -----------------------------------------===//

  // Feeds the min-RTT filter; the first sample of a connection restarts it.
  func.func private @min_sample(%r: !llvm.ptr, %first: i1, %rv: i64) {
    %win = arith.constant 300000000000 : i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %f = layout.addr %r, @tcp_rtt::@min_rtt : !llvm.ptr
    scf.if %first {
      llvm.call @wmin_reset(%f, %now, %rv) : (!llvm.ptr, i64, i64) -> ()
    } else {
      %m = llvm.call @wmin_update(%f, %win, %now, %rv) : (!llvm.ptr, i64, i64, i64) -> i64
    }
    return
  }

  func.func @rtt_init(%r: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %s1 = arith.constant 1000000000 : i64
    layout.store %c0, %r, @tcp_rtt::@srtt : i64, !llvm.ptr
    layout.store %c0, %r, @tcp_rtt::@rttvar : i64, !llvm.ptr
    layout.store %s1, %r, @tcp_rtt::@rto : i64, !llvm.ptr
    %f = layout.addr %r, @tcp_rtt::@min_rtt : !llvm.ptr
    llvm.call @wmin_reset(%f, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
    layout.store %c0, %r, @tcp_rtt::@latest : i64, !llvm.ptr
    layout.store %c0, %r, @tcp_rtt::@samples : i64, !llvm.ptr
    return
  }

  func.func @rtt_sample(%r: !llvm.ptr, %rtt: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %g = arith.constant 1000000 : i64
    %rmin = arith.constant 200000000 : i64
    %rmax = arith.constant 60000000000 : i64
    %rv = arith.maxsi %rtt, %c0 : i64
    %n = layout.load %r, @tcp_rtt::@samples : !llvm.ptr -> i64
    %first = arith.cmpi eq, %n, %c0 : i64
    %srtt0 = layout.load %r, @tcp_rtt::@srtt : !llvm.ptr -> i64
    %var0 = layout.load %r, @tcp_rtt::@rttvar : !llvm.ptr -> i64
    %res:2 = scf.if %first -> (i64, i64) {
      %half = arith.shrui %rv, %c1 : i64
      scf.yield %rv, %half : i64, i64
    } else {
      %d = arith.subi %srtt0, %rv : i64
      %nd = arith.subi %c0, %d : i64
      %ad = arith.maxsi %d, %nd : i64
      %v3 = arith.muli %var0, %c3 : i64
      %vs = arith.addi %v3, %ad : i64
      %var = arith.shrui %vs, %c2 : i64
      %s7 = arith.muli %srtt0, %c7 : i64
      %ss = arith.addi %s7, %rv : i64
      %srtt = arith.shrui %ss, %c3 : i64
      scf.yield %srtt, %var : i64, i64
    }
    layout.store %res#0, %r, @tcp_rtt::@srtt : i64, !llvm.ptr
    layout.store %res#1, %r, @tcp_rtt::@rttvar : i64, !llvm.ptr
    func.call @min_sample(%r, %first, %rv) : (!llvm.ptr, i1, i64) -> ()
    layout.store %rv, %r, @tcp_rtt::@latest : i64, !llvm.ptr
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %r, @tcp_rtt::@samples : i64, !llvm.ptr
    %v4 = arith.shli %res#1, %c2 : i64
    %k = arith.maxsi %v4, %g : i64
    %rto0 = arith.addi %res#0, %k : i64
    %rto1 = arith.maxsi %rto0, %rmin : i64
    %rto = arith.minsi %rto1, %rmax : i64
    layout.store %rto, %r, @tcp_rtt::@rto : i64, !llvm.ptr
    return
  }

  func.func @rtt_eifel(%r: !llvm.ptr, %srtt_prev: i64, %var_prev: i64, %rtt: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %g = arith.constant 1000000 : i64
    %rmin = arith.constant 200000000 : i64
    %rmax = arith.constant 60000000000 : i64
    %rv = arith.maxsi %rtt, %c0 : i64
    %srtt = arith.maxsi %srtt_prev, %rv : i64
    %half = arith.shrui %rv, %c1 : i64
    %var = arith.maxsi %var_prev, %half : i64
    layout.store %srtt, %r, @tcp_rtt::@srtt : i64, !llvm.ptr
    layout.store %var, %r, @tcp_rtt::@rttvar : i64, !llvm.ptr
    %n = layout.load %r, @tcp_rtt::@samples : !llvm.ptr -> i64
    %first = arith.cmpi eq, %n, %c0 : i64
    func.call @min_sample(%r, %first, %rv) : (!llvm.ptr, i1, i64) -> ()
    layout.store %rv, %r, @tcp_rtt::@latest : i64, !llvm.ptr
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %r, @tcp_rtt::@samples : i64, !llvm.ptr
    %v4 = arith.shli %var, %c2 : i64
    %k = arith.maxsi %v4, %g : i64
    %rto0 = arith.addi %srtt, %k : i64
    %rto1 = arith.maxsi %rto0, %rmin : i64
    %rto = arith.minsi %rto1, %rmax : i64
    layout.store %rto, %r, @tcp_rtt::@rto : i64, !llvm.ptr
    return
  }

  func.func @rtt_backoff(%r: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %rmax = arith.constant 60000000000 : i64
    %rto = layout.load %r, @tcp_rtt::@rto : !llvm.ptr -> i64
    %d = arith.shli %rto, %c1 : i64
    %n = arith.minsi %d, %rmax : i64
    layout.store %n, %r, @tcp_rtt::@rto : i64, !llvm.ptr
    return
  }

  func.func @rtt_srtt_ns(%r: !llvm.ptr) -> i64 {
    %v = layout.load %r, @tcp_rtt::@srtt : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @rtt_rttvar_ns(%r: !llvm.ptr) -> i64 {
    %v = layout.load %r, @tcp_rtt::@rttvar : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @rtt_rto_ns(%r: !llvm.ptr) -> i64 {
    %v = layout.load %r, @tcp_rtt::@rto : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @rtt_min_ns(%r: !llvm.ptr) -> i64 {
    %f = layout.addr %r, @tcp_rtt::@min_rtt : !llvm.ptr
    %v = llvm.call @wmin_get(%f) : (!llvm.ptr) -> i64
    return %v : i64
  }
  func.func @rtt_latest_ns(%r: !llvm.ptr) -> i64 {
    %v = layout.load %r, @tcp_rtt::@latest : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @rtt_has_sample(%r: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %v = layout.load %r, @tcp_rtt::@samples : !llvm.ptr -> i64
    %h = arith.cmpi ne, %v, %c0 : i64
    return %h : i1
  }
}
