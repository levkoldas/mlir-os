// CUBIC (RFC 9438) behind the controller interface of net/cc.mlir, with
// the RFC 6928 initial window (cc_init) and RFC 3465 byte counting.
// Window state in the @cc header (cwnd, ssthresh, mss, abc), the rest in
// the private @cc_cubic block (guest/layout/cc.mlir): W_max, K, the epoch
// (start, cwnd_epoch, origin), the Reno-friendly estimate W_est and the
// carried division remainders, cwnd_prior, and the copy taken before a
// reduction that may prove spurious.
//
//   cubic_on_ack(cc, ev): nothing when the ACK grows no window (fast
//       recovery holds it, nothing acked) or when the flow is not
//       cwnd-limited (§5.8).  Slow start (cwnd < ssthresh): cwnd +=
//       min(acked, abc) (Appropriate Byte Counting; TCP uses L = 2 mss,
//       RFC 3465 §2.2, QUIC counts every byte, RFC 9002 §7.3.1), capped at
//       ssthresh (the rest of that ACK is not carried into congestion
//       avoidance).  Congestion avoidance: the first such ACK starts the
//       epoch (t_epoch = now, cwnd_epoch = cwnd, W_est = cwnd, K =
//       cbrt((W_max - cwnd_epoch) / C), K = 0 and origin = cwnd_epoch
//       when cwnd_epoch >= W_max; §4.2).  Then with t = now - t_epoch and
//       W_cubic(t) = C*(t - K)^3 + origin (C = 0.4 segments/s^3):
//         W_est += alpha * acked * mss / cwnd (§4.3; alpha = 3(1-beta)/
//             (1+beta) = 9/17 until W_est >= cwnd_prior, then 1);
//         W_cubic(t) < W_est: Reno-friendly region, cwnd = max(cwnd, W_est)
//             (the RFC sets cwnd = W_est; the max keeps congestion
//             avoidance from ever shrinking cwnd);
//         else (concave §4.4 / convex §4.5): target = W_cubic(t + SRTT)
//             clamped to [cwnd, 1.5 cwnd], cwnd += (target - cwnd) *
//             acked / cwnd (the per-segment rule in bytes).
//       Division remainders of both increments carry over between ACKs,
//       so many small ACKs grow cwnd exactly like one large one.
//   cubic_on_congestion(cc, now, inflight): one call per recovery episode
//       (fast retransmit, RACK, QUIC loss or ECN).  cwnd_prior = cwnd;
//       fast convergence (§4.7): W_max = cwnd*(1+beta)/2 when cwnd < W_max,
//       else cwnd; ssthresh = max(inflight * beta, 2*mss) with beta = 0.7
//       (§4.6, flight_size), cwnd = ssthresh; K is recomputed for
//       cwnd_epoch = ssthresh and the epoch reset.
//   cubic_on_rto(cc, inflight): the same reduction (§4.8), then cwnd = 1 mss
//       (RFC 5681 §3.1); the epoch restarts when slow start reaches
//       ssthresh.
//   cubic_on_persistent(cc, inflight): QUIC persistent congestion (RFC 9002
//       §7.6.2): the same reduction, then cwnd = kMinimumWindow = 2 mss.
//   cubic_save(cc): copies the state (before a reduction that may later
//       prove spurious).
//   cubic_undo(cc, cwnd, ssthresh): reverts a spurious reduction (RFC 4015
//       §3.1 step 9): the saved W_max, K and cwnd_prior come back, then
//       cwnd and ssthresh take the given values and the epoch restarts with
//       the next congestion-avoidance ACK (§4.2).
//   cubic_detail(cc, k): 0 W_max bytes, 1 K ns
//   cc_icbrt(x) -> floor(cbrt(x)) for unsigned 64-bit x
// Requires mss <= 2^20 (smaller than 1 counts as 1).  cwnd never exceeds
// 2^31 bytes, so every product below fits in 64 bits.
//
// Fixed point.  K = cbrt(5*d / (2*mss)) s for d = W_max - cwnd_epoch bytes:
// with s the largest multiple of 3 keeping 5*d << s below 2^63,
// K_ns = icbrt((5*d << s) / (2*mss)) * 10^9 >> (s/3); the cube root
// argument is >= 2^43, so K is within 2^-14 relative (0.3 ms at K = 4 s).
// W_cubic: t - K is clamped to +-2^39 ns (550 s; beyond it the target is
// pinned to the clamp anyway), converted to u = 2^-20 s units (|u| < 2^30),
// and C*mss*u^3 is (u^3 * mss * 419430) >> 80 in 128-bit arithmetic
// (419430 = 0.4 * 2^20 rounded; |product| < 2^126).
//
// Complexity: every call O(1); cc_icbrt is 22 fixed iterations.
module {
  // The live state of the private block.
  func.func private @st(%cc: !llvm.ptr) -> !llvm.ptr {
    %p = layout.load %cc, @cc::@priv : !llvm.ptr -> !llvm.ptr
    %s = layout.addr %p, @cc_cubic::@s : !llvm.ptr
    return %s : !llvm.ptr
  }

  //===-- integer cube root -----------------------------------------------===//

  // Bit-by-bit (Hacker's Delight 2nd ed. §11-2): three result bits per
  // step from the top; y2 tracks y^2.  The test compares x >> s against the
  // step value instead of shifting it left, so nothing overflows.
  func.func @cc_icbrt(%x: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c22 = arith.constant 22 : i64
    %c63 = arith.constant 63 : i64
    %r:3 = scf.for %i = %c0 to %c22 step %c1 iter_args(%rem = %x, %y = %c0, %y2 = %c0) -> (i64, i64, i64) : i64 {
      %i3 = arith.muli %i, %c3 : i64
      %s = arith.subi %c63, %i3 : i64
      %yd = arith.shli %y, %c1 : i64
      %y2q = arith.shli %y2, %c2 : i64
      %sum = arith.addi %y2q, %yd : i64
      %b3 = arith.muli %sum, %c3 : i64
      %b = arith.addi %b3, %c1 : i64
      %top = arith.shrui %rem, %s : i64
      %take = arith.cmpi uge, %top, %b : i64
      %bs = arith.shli %b, %s : i64
      %rem2 = arith.subi %rem, %bs : i64
      %twoy = arith.shli %yd, %c1 : i64
      %y2a = arith.addi %y2q, %twoy : i64
      %y2b = arith.addi %y2a, %c1 : i64
      %yb = arith.addi %yd, %c1 : i64
      %nrem = arith.select %take, %rem2, %rem : i64
      %ny = arith.select %take, %yb, %yd : i64
      %ny2 = arith.select %take, %y2b, %y2q : i64
      scf.yield %nrem, %ny, %ny2 : i64, i64, i64
    }
    return %r#1 : i64
  }

  //===-- CUBIC -------------------------------------------------------===//

  // K in ns for a window deficit of %diff bytes (0 when %diff <= 0).
  func.func private @k_ns(%diff: i64, %mss: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %e9 = arith.constant 1000000000 : i64
    %pos = arith.cmpi sgt, %diff, %c0 : i64
    %k = scf.if %pos -> (i64) {
      %num = arith.muli %diff, %c5 : i64
      %lz = math.ctlz %num : i64
      %bits = arith.subi %c64, %lz : i64
      %room = arith.subi %c63, %bits : i64
      %thirds = arith.divui %room, %c3 : i64
      %s = arith.muli %thirds, %c3 : i64
      %sh = arith.shli %num, %s : i64
      %den = arith.shli %mss, %c1 : i64
      %n = arith.divui %sh, %den : i64
      %kc = func.call @cc_icbrt(%n) : (i64) -> i64
      %kn = arith.muli %kc, %e9 : i64
      %kv = arith.shrui %kn, %thirds : i64
      scf.yield %kv : i64
    } else {
      scf.yield %c0 : i64
    }
    return %k : i64
  }

  // W_cubic(t) in bytes for t ns after the epoch start.
  func.func private @wcubic(%st: !llvm.ptr, %mss: i64, %t: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %lim = arith.constant 549755813888 : i64
    %nlim = arith.constant -549755813888 : i64
    %u20 = arith.constant 1048576 : i64
    %e9 = arith.constant 1000000000 : i64
    %cq = arith.constant 419430 : i128
    %s80 = arith.constant 80 : i128
    %k = layout.load %st, @cc_cubic_state::@k_ns : !llvm.ptr -> i64
    %origin = layout.load %st, @cc_cubic_state::@origin : !llvm.ptr -> i64
    %dt0 = arith.subi %t, %k : i64
    %dt1 = arith.minsi %dt0, %lim : i64
    %dt = arith.maxsi %dt1, %nlim : i64
    %dtu = arith.muli %dt, %u20 : i64
    %du = arith.divsi %dtu, %e9 : i64
    %neg = arith.cmpi slt, %du, %c0 : i64
    %ndu = arith.subi %c0, %du : i64
    %m = arith.select %neg, %ndu, %du : i64
    %m128 = arith.extui %m : i64 to i128
    %mss128 = arith.extui %mss : i64 to i128
    %sq = arith.muli %m128, %m128 : i128
    %cube = arith.muli %sq, %m128 : i128
    %pm = arith.muli %cube, %mss128 : i128
    %pc = arith.muli %pm, %cq : i128
    %ds = arith.shrui %pc, %s80 : i128
    %d = arith.trunci %ds : i128 to i64
    %up = arith.addi %origin, %d : i64
    %down = arith.subi %origin, %d : i64
    %w = arith.select %neg, %down, %up : i64
    return %w : i64
  }

  func.func @cubic_init(%cc: !llvm.ptr, %now: i64, %fresh: i1) {
    %m1 = arith.constant -1 : i64
    %st = func.call @st(%cc) : (!llvm.ptr) -> !llvm.ptr
    layout.store %m1, %st, @cc_cubic_state::@epoch : i64, !llvm.ptr
    return
  }

  // One congestion-avoidance ACK (cwnd >= ssthresh).
  func.func private @cubic_ca(%cc: !llvm.ptr, %acked: i64, %now: i64, %rtt: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %c17 = arith.constant 17 : i64
    %cmax = arith.constant 2147483648 : i64
    %st = func.call @st(%cc) : (!llvm.ptr) -> !llvm.ptr
    %cwnd = layout.load %cc, @cc::@cwnd : !llvm.ptr -> i64
    %mss = layout.load %cc, @cc::@mss : !llvm.ptr -> i64
    %ep0 = layout.load %st, @cc_cubic_state::@epoch : !llvm.ptr -> i64
    %noep = arith.cmpi slt, %ep0, %c0 : i64
    scf.if %noep {
      layout.store %now, %st, @cc_cubic_state::@epoch : i64, !llvm.ptr
      layout.store %cwnd, %st, @cc_cubic_state::@cwnd_epoch : i64, !llvm.ptr
      %wmax = layout.load %st, @cc_cubic_state::@w_max : !llvm.ptr -> i64
      %origin = arith.maxsi %wmax, %cwnd : i64
      layout.store %origin, %st, @cc_cubic_state::@origin : i64, !llvm.ptr
      %diff = arith.subi %origin, %cwnd : i64
      %k = func.call @k_ns(%diff, %mss) : (i64, i64) -> i64
      layout.store %k, %st, @cc_cubic_state::@k_ns : i64, !llvm.ptr
      layout.store %cwnd, %st, @cc_cubic_state::@w_est : i64, !llvm.ptr
      layout.store %c0, %st, @cc_cubic_state::@w_est_rem : i64, !llvm.ptr
      layout.store %c0, %st, @cc_cubic_state::@grow_rem : i64, !llvm.ptr
    }
    %a0 = arith.maxsi %acked, %c0 : i64
    %a = arith.minsi %a0, %cwnd : i64
    // Reno-friendly estimate (§4.3).
    %west = layout.load %st, @cc_cubic_state::@w_est : !llvm.ptr -> i64
    %prior = layout.load %st, @cc_cubic_state::@cwnd_prior : !llvm.ptr -> i64
    %full = arith.cmpi sge, %west, %prior : i64
    %an = arith.select %full, %c17, %c9 : i64
    %wacc0 = layout.load %st, @cc_cubic_state::@w_est_rem : !llvm.ptr -> i64
    %am = arith.muli %a, %mss : i64
    %aam = arith.muli %am, %an : i64
    %wacc = arith.addi %wacc0, %aam : i64
    %wden = arith.muli %cwnd, %c17 : i64
    %winc = arith.divui %wacc, %wden : i64
    %wused = arith.muli %winc, %wden : i64
    %wrest = arith.subi %wacc, %wused : i64
    layout.store %wrest, %st, @cc_cubic_state::@w_est_rem : i64, !llvm.ptr
    %west2 = arith.addi %west, %winc : i64
    layout.store %west2, %st, @cc_cubic_state::@w_est : i64, !llvm.ptr
    %ep = layout.load %st, @cc_cubic_state::@epoch : !llvm.ptr -> i64
    %t = arith.subi %now, %ep : i64
    %wct = func.call @wcubic(%st, %mss, %t) : (!llvm.ptr, i64, i64) -> i64
    %reno = arith.cmpi slt, %wct, %west2 : i64
    %ncw = scf.if %reno -> (i64) {
      %rw = arith.maxsi %cwnd, %west2 : i64
      scf.yield %rw : i64
    } else {
      %tr = arith.addi %t, %rtt : i64
      %tg0 = func.call @wcubic(%st, %mss, %tr) : (!llvm.ptr, i64, i64) -> i64
      %half = arith.shrui %cwnd, %c1 : i64
      %hi = arith.addi %cwnd, %half : i64
      %tg1 = arith.minsi %tg0, %hi : i64
      %tg = arith.maxsi %tg1, %cwnd : i64
      %gap = arith.subi %tg, %cwnd : i64
      %gacc0 = layout.load %st, @cc_cubic_state::@grow_rem : !llvm.ptr -> i64
      %ga = arith.muli %gap, %a : i64
      %gacc = arith.addi %gacc0, %ga : i64
      %ginc = arith.divui %gacc, %cwnd : i64
      %gused = arith.muli %ginc, %cwnd : i64
      %grest = arith.subi %gacc, %gused : i64
      layout.store %grest, %st, @cc_cubic_state::@grow_rem : i64, !llvm.ptr
      %cw2 = arith.addi %cwnd, %ginc : i64
      scf.yield %cw2 : i64
    }
    %fin = arith.minsi %ncw, %cmax : i64
    layout.store %fin, %cc, @cc::@cwnd : i64, !llvm.ptr
    return
  }

  func.func @cubic_on_ack(%cc: !llvm.ptr, %ev: !llvm.ptr) {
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
        %now = layout.load %ev, @cc_ack::@now : !llvm.ptr -> i64
        %rtt = layout.load %ev, @cc_ack::@srtt : !llvm.ptr -> i64
        func.call @cubic_ca(%cc, %acked, %now, %rtt) : (!llvm.ptr, i64, i64, i64) -> ()
      }
    }
    return
  }

  // Multiplicative decrease shared by congestion events and RTO (§4.6,
  // §4.7, §4.8); leaves cwnd = ssthresh.
  func.func private @cubic_reduce(%cc: !llvm.ptr, %inflight: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c17 = arith.constant 17 : i64
    %c20 = arith.constant 20 : i64
    %m1 = arith.constant -1 : i64
    %st = func.call @st(%cc) : (!llvm.ptr) -> !llvm.ptr
    %cwnd = layout.load %cc, @cc::@cwnd : !llvm.ptr -> i64
    %mss = layout.load %cc, @cc::@mss : !llvm.ptr -> i64
    %wmax0 = layout.load %st, @cc_cubic_state::@w_max : !llvm.ptr -> i64
    layout.store %cwnd, %st, @cc_cubic_state::@cwnd_prior : i64, !llvm.ptr
    %below = arith.cmpi slt, %cwnd, %wmax0 : i64
    %fc0 = arith.muli %cwnd, %c17 : i64
    %fc = arith.divsi %fc0, %c20 : i64
    %wmax = arith.select %below, %fc, %cwnd : i64
    layout.store %wmax, %st, @cc_cubic_state::@w_max : i64, !llvm.ptr
    %fl = arith.maxsi %inflight, %c0 : i64
    %b0 = arith.muli %fl, %c7 : i64
    %b = arith.divsi %b0, %c10 : i64
    %two = arith.shli %mss, %c1 : i64
    %ssth = arith.maxsi %b, %two : i64
    layout.store %ssth, %cc, @cc::@ssthresh : i64, !llvm.ptr
    layout.store %ssth, %cc, @cc::@cwnd : i64, !llvm.ptr
    %origin = arith.maxsi %wmax, %ssth : i64
    layout.store %origin, %st, @cc_cubic_state::@origin : i64, !llvm.ptr
    %diff = arith.subi %origin, %ssth : i64
    %k = func.call @k_ns(%diff, %mss) : (i64, i64) -> i64
    layout.store %k, %st, @cc_cubic_state::@k_ns : i64, !llvm.ptr
    layout.store %m1, %st, @cc_cubic_state::@epoch : i64, !llvm.ptr
    return
  }

  func.func @cubic_on_congestion(%cc: !llvm.ptr, %now: i64, %inflight: i64) {
    func.call @cubic_reduce(%cc, %inflight) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @cubic_on_rto(%cc: !llvm.ptr, %inflight: i64) {
    func.call @cubic_reduce(%cc, %inflight) : (!llvm.ptr, i64) -> ()
    %mss = layout.load %cc, @cc::@mss : !llvm.ptr -> i64
    layout.store %mss, %cc, @cc::@cwnd : i64, !llvm.ptr
    return
  }

  func.func @cubic_on_persistent(%cc: !llvm.ptr, %inflight: i64) {
    %c1 = arith.constant 1 : i64
    func.call @cubic_reduce(%cc, %inflight) : (!llvm.ptr, i64) -> ()
    %mss = layout.load %cc, @cc::@mss : !llvm.ptr -> i64
    %two = arith.shli %mss, %c1 : i64
    layout.store %two, %cc, @cc::@cwnd : i64, !llvm.ptr
    return
  }

  func.func @cubic_save(%cc: !llvm.ptr) {
    %p = layout.load %cc, @cc::@priv : !llvm.ptr -> !llvm.ptr
    %s = layout.addr %p, @cc_cubic::@s : !llvm.ptr
    %d = layout.addr %p, @cc_cubic::@saved : !llvm.ptr
    %n = layout.size @cc_cubic_state
    "llvm.intr.memcpy"(%d, %s, %n) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  func.func @cubic_undo(%cc: !llvm.ptr, %cwnd: i64, %ssthresh: i64) {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %cmax = arith.constant 2147483648 : i64
    %p = layout.load %cc, @cc::@priv : !llvm.ptr -> !llvm.ptr
    %s = layout.addr %p, @cc_cubic::@s : !llvm.ptr
    %d = layout.addr %p, @cc_cubic::@saved : !llvm.ptr
    %n = layout.size @cc_cubic_state
    "llvm.intr.memcpy"(%s, %d, %n) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %cw = arith.minsi %cwnd, %cmax : i64
    layout.store %cw, %cc, @cc::@cwnd : i64, !llvm.ptr
    layout.store %ssthresh, %cc, @cc::@ssthresh : i64, !llvm.ptr
    layout.store %m1, %s, @cc_cubic_state::@epoch : i64, !llvm.ptr
    layout.store %c0, %s, @cc_cubic_state::@w_est_rem : i64, !llvm.ptr
    layout.store %c0, %s, @cc_cubic_state::@grow_rem : i64, !llvm.ptr
    return
  }

  func.func @cubic_detail(%cc: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %st = func.call @st(%cc) : (!llvm.ptr) -> !llvm.ptr
    %w = layout.load %st, @cc_cubic_state::@w_max : !llvm.ptr -> i64
    %kk = layout.load %st, @cc_cubic_state::@k_ns : !llvm.ptr -> i64
    %is0 = arith.cmpi eq, %k, %c0 : i64
    %r = arith.select %is0, %w, %kk : i64
    return %r : i64
  }
}
