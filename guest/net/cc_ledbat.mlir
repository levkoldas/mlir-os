// LEDBAT++ (draft-irtf-iccrg-ledbat-plus-plus-01 on top of RFC 6817, Low
// Extra Delay Background Transport) behind the interface of net/cc.mlir:
// a less-than-best-effort controller for background flows that yields to
// other traffic once it sees queuing delay.
//
// Delay (§4.5): round-trip samples instead of one-way delay.  The current
// delay is the minimum of the last 4 samples (RFC 6817 §3.4.2
// CURRENT_FILTER = 4), the base delay the minimum over the last 10 minutes
// (BASE_HISTORY of 10 one-minute minima, kept as a windowed min filter,
// lib/algo/slidmax.mlir), queuing delay = current - base, TARGET = 60 ms.
// GAIN = 1 / min(16, ceil(2 x TARGET / base)) (§4.2).
// Window (per ACK of `acked` bytes, nothing while fast recovery holds the
// window or the flow is not cwnd-limited):
//   slow start (cwnd < ssthresh): cwnd += GAIN x min(acked, abc); the
//     initial slow start ends early once the queuing delay exceeds 3/4
//     TARGET (§4.1);
//   congestion avoidance: cwnd += GAIN x acked x mss / cwnd (W += GAIN per
//     RTT) and, above the target, the multiplicative decrease
//     W += max(GAIN - W (delay/TARGET - 1), -W/2) per RTT, i.e. per ACK
//     cwnd -= min(acked x (delay - TARGET) / TARGET, acked / 2) (§4.3);
//   never below 2 mss.
// Initial and periodic slowdown (§4.4): 2 packet-timed rounds after the
// initial slow start ends (and 9 x the previous slowdown's duration after
// each one),
// ssthresh = cwnd, cwnd = 2 mss frozen for 2 packet-timed rounds, then
// slow start back to ssthresh; its length from entry to regaining
// ssthresh times 9 schedules the next one (at most a 10% utilisation
// cost).  The initial window is 2 packets (§4.1).  Loss and ECN halve
// cwnd (RFC 6817 §2.4.2, once per recovery episode), timeouts take
// Reno's response (net/cc_reno.mlir).
// Private state: @cc_ledbat (guest/layout/cc.mlir).  O(1) per call.
module {
  llvm.func @wmin_reset(!llvm.ptr, i64, i64)
  llvm.func @wmin_update(!llvm.ptr, i64, i64, i64) -> i64
  func.func private @cc_round(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
  func.func private @cc_muldiv(i64, i64, i64) -> i64
  func.func private @reno_on_congestion(!llvm.ptr, i64, i64)

  func.func @ledbat_init(%cc: !llvm.ptr, %now: i64, %fresh: i1) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %inf = arith.constant 4611686018427387904 : i64
    %l = layout.load %cc, @cc::@priv : !llvm.ptr -> !llvm.ptr
    %f = layout.addr %l, @cc_ledbat::@base_f : !llvm.ptr
    llvm.call @wmin_reset(%f, %now, %inf) : (!llvm.ptr, i64, i64) -> ()
    layout.store %inf, %l, @cc_ledbat::@base : i64, !llvm.ptr
    %d = layout.load %cc, @cc::@delivered : !llvm.ptr -> i64
    layout.store %d, %l, @cc_ledbat::@next_round : i64, !llvm.ptr
    %cw = layout.load %cc, @cc::@cwnd : !llvm.ptr -> i64
    %ss = layout.load %cc, @cc::@ssthresh : !llvm.ptr -> i64
    %inss = arith.cmpi slt, %cw, %ss : i64
    %issi = arith.extui %inss : i1 to i64
    layout.store %issi, %l, @cc_ledbat::@initial_ss : i64, !llvm.ptr
    scf.if %fresh {
      %mss = layout.load %cc, @cc::@mss : !llvm.ptr -> i64
      %two = arith.muli %mss, %c2 : i64
      layout.store %two, %cc, @cc::@cwnd : i64, !llvm.ptr
      layout.store %c1, %l, @cc_ledbat::@initial_ss : i64, !llvm.ptr
    }
    return
  }

  // The initial slow start ended: the first slowdown comes 2 packet-timed
  // rounds later (phase 3 waits for it).
  func.func private @schedule(%l: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %ph = layout.load %l, @cc_ledbat::@phase : !llvm.ptr -> i64
    %ns = layout.load %l, @cc_ledbat::@next_slowdown : !llvm.ptr -> i64
    %a = arith.cmpi eq, %ph, %c0 : i64
    %b = arith.cmpi eq, %ns, %c0 : i64
    %first = arith.andi %a, %b : i1
    scf.if %first {
      %rc = layout.load %l, @cc_ledbat::@round_count : !llvm.ptr -> i64
      %r2 = arith.addi %rc, %c2 : i64
      layout.store %r2, %l, @cc_ledbat::@phase_round : i64, !llvm.ptr
      layout.store %c3, %l, @cc_ledbat::@phase : i64, !llvm.ptr
    }
    layout.store %c0, %l, @cc_ledbat::@initial_ss : i64, !llvm.ptr
    return
  }

  func.func @ledbat_on_ack(%cc: !llvm.ptr, %ev: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %target = arith.constant 60000000 : i64
    %hist = arith.constant 600000000000 : i64
    %inf = arith.constant 4611686018427387904 : i64
    %cmax = arith.constant 2147483648 : i64
    %l = layout.load %cc, @cc::@priv : !llvm.ptr -> !llvm.ptr
    %now = layout.load %ev, @cc_ack::@now : !llvm.ptr -> i64
    %mss = layout.load %cc, @cc::@mss : !llvm.ptr -> i64
    %two = arith.muli %mss, %c2 : i64
    // Delay filters.
    %rtt = layout.load %ev, @cc_ack::@rtt : !llvm.ptr -> i64
    %has = arith.cmpi sgt, %rtt, %c0 : i64
    scf.if %has {
      %f = layout.addr %l, @cc_ledbat::@base_f : !llvm.ptr
      %b = llvm.call @wmin_update(%f, %hist, %now, %rtt) : (!llvm.ptr, i64, i64, i64) -> i64
      layout.store %b, %l, @cc_ledbat::@base : i64, !llvm.ptr
      %n = layout.load %l, @cc_ledbat::@ncur : !llvm.ptr -> i64
      %slot = arith.remui %n, %c4 : i64
      %p = layout.addr %l, @cc_ledbat::@cur[%slot] : !llvm.ptr
      llvm.store %rtt, %p : i64, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %l, @cc_ledbat::@ncur : i64, !llvm.ptr
      %cnt = arith.minsi %n1, %c4 : i64
      %cur = scf.for %i = %c0 to %cnt step %c1 iter_args(%m = %inf) -> (i64) : i64 {
        %q = layout.addr %l, @cc_ledbat::@cur[%i] : !llvm.ptr
        %v = llvm.load %q : !llvm.ptr -> i64
        %m2 = arith.minsi %m, %v : i64
        scf.yield %m2 : i64
      }
      %qd0 = arith.subi %cur, %b : i64
      %qd = arith.maxsi %qd0, %c0 : i64
      layout.store %qd, %l, @cc_ledbat::@queue : i64, !llvm.ptr
    }
    %base = layout.load %l, @cc_ledbat::@base : !llvm.ptr -> i64
    %qdelay = layout.load %l, @cc_ledbat::@queue : !llvm.ptr -> i64
    // GAIN = 1 / gd, gd = min(16, ceil(2 TARGET / base)).
    %t2 = arith.muli %target, %c2 : i64
    %bpos = arith.maxsi %base, %c1 : i64
    %bm1 = arith.subi %bpos, %c1 : i64
    %t2b = arith.addi %t2, %bm1 : i64
    %ce = arith.divui %t2b, %bpos : i64
    %gd0 = arith.minsi %ce, %c16 : i64
    %gd = arith.maxsi %gd0, %c1 : i64
    // Rounds and slowdown phases.
    %nrp = layout.addr %l, @cc_ledbat::@next_round : !llvm.ptr
    %rs = func.call @cc_round(%cc, %ev, %nrp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    scf.if %rs {
      %rc = layout.load %l, @cc_ledbat::@round_count : !llvm.ptr -> i64
      %rc1 = arith.addi %rc, %c1 : i64
      layout.store %rc1, %l, @cc_ledbat::@round_count : i64, !llvm.ptr
    }
    %ph = layout.load %l, @cc_ledbat::@phase : !llvm.ptr -> i64
    %rcn = layout.load %l, @cc_ledbat::@round_count : !llvm.ptr -> i64
    %frozen = arith.cmpi eq, %ph, %c1 : i64
    scf.if %frozen {
      layout.store %two, %cc, @cc::@cwnd : i64, !llvm.ptr
      %pr = layout.load %l, @cc_ledbat::@phase_round : !llvm.ptr -> i64
      %done = arith.cmpi sge, %rcn, %pr : i64
      scf.if %done {
        layout.store %c2, %l, @cc_ledbat::@phase : i64, !llvm.ptr
      }
    }
    %idle = arith.cmpi eq, %ph, %c0 : i64
    %ns = layout.load %l, @cc_ledbat::@next_slowdown : !llvm.ptr -> i64
    %sched = arith.cmpi ne, %ns, %c0 : i64
    %due = arith.cmpi sge, %now, %ns : i64
    %e0 = arith.andi %idle, %sched : i1
    %periodic = arith.andi %e0, %due : i1
    %wait = arith.cmpi eq, %ph, %c3 : i64
    %pr0 = layout.load %l, @cc_ledbat::@phase_round : !llvm.ptr -> i64
    %ripe = arith.cmpi sge, %rcn, %pr0 : i64
    %initial_sd = arith.andi %wait, %ripe : i1
    %enter = arith.ori %periodic, %initial_sd : i1
    scf.if %enter {
      %cw = layout.load %cc, @cc::@cwnd : !llvm.ptr -> i64
      layout.store %cw, %cc, @cc::@ssthresh : i64, !llvm.ptr
      layout.store %two, %cc, @cc::@cwnd : i64, !llvm.ptr
      layout.store %c1, %l, @cc_ledbat::@phase : i64, !llvm.ptr
      %pr = arith.addi %rcn, %c2 : i64
      layout.store %pr, %l, @cc_ledbat::@phase_round : i64, !llvm.ptr
      layout.store %now, %l, @cc_ledbat::@slowdown_start : i64, !llvm.ptr
    }
    // Window growth.
    %acked = layout.load %ev, @cc_ack::@acked : !llvm.ptr -> i64
    %limv = layout.load %ev, @cc_ack::@cwnd_limited : !llvm.ptr -> i64
    %hold = layout.load %ev, @cc_ack::@hold : !llvm.ptr -> i64
    %ph2 = layout.load %l, @cc_ledbat::@phase : !llvm.ptr -> i64
    %g1 = arith.cmpi sgt, %acked, %c0 : i64
    %g2 = arith.cmpi ne, %limv, %c0 : i64
    %g3 = arith.cmpi eq, %hold, %c0 : i64
    %g4 = arith.cmpi ne, %ph2, %c1 : i64
    %g12 = arith.andi %g1, %g2 : i1
    %g34 = arith.andi %g3, %g4 : i1
    %grow = arith.andi %g12, %g34 : i1
    scf.if %grow {
      %cw = layout.load %cc, @cc::@cwnd : !llvm.ptr -> i64
      %ss = layout.load %cc, @cc::@ssthresh : !llvm.ptr -> i64
      %inss = arith.cmpi slt, %cw, %ss : i64
      scf.if %inss {
        %iss = layout.load %l, @cc_ledbat::@initial_ss : !llvm.ptr -> i64
        %initial = arith.cmpi ne, %iss, %c0 : i64
        %q3 = arith.muli %qdelay, %c4 : i64
        %t3 = arith.muli %target, %c3 : i64
        %over = arith.cmpi sgt, %q3, %t3 : i64
        %exit = arith.andi %initial, %over : i1
        scf.if %exit {
          layout.store %cw, %cc, @cc::@ssthresh : i64, !llvm.ptr
          func.call @schedule(%l) : (!llvm.ptr) -> ()
        } else {
          %abc = layout.load %cc, @cc::@abc : !llvm.ptr -> i64
          %capped = arith.cmpi sgt, %abc, %c0 : i64
          %la = arith.minsi %acked, %abc : i64
          %a = arith.select %capped, %la, %acked : i64
          %r0 = layout.load %l, @cc_ledbat::@grow_rem : !llvm.ptr -> i64
          %num = arith.addi %r0, %a : i64
          %inc = arith.divui %num, %gd : i64
          %used = arith.muli %inc, %gd : i64
          %rest = arith.subi %num, %used : i64
          layout.store %rest, %l, @cc_ledbat::@grow_rem : i64, !llvm.ptr
          %n0 = arith.addi %cw, %inc : i64
          %n1 = arith.minsi %n0, %ss : i64
          %n2 = arith.minsi %n1, %cmax : i64
          layout.store %n2, %cc, @cc::@cwnd : i64, !llvm.ptr
          // Slow start reached ssthresh: the initial one ends, a slowdown's
          // ramp completes and schedules the next slowdown.
          %reached = arith.cmpi sge, %n1, %ss : i64
          scf.if %reached {
            %ramp = arith.cmpi eq, %ph2, %c2 : i64
            scf.if %ramp {
              layout.store %c0, %l, @cc_ledbat::@phase : i64, !llvm.ptr
              %st = layout.load %l, @cc_ledbat::@slowdown_start : !llvm.ptr -> i64
              %dur = arith.subi %now, %st : i64
              %d9 = arith.muli %dur, %c9 : i64
              %nx0 = arith.addi %now, %d9 : i64
              %nx = arith.maxsi %nx0, %c1 : i64
              layout.store %nx, %l, @cc_ledbat::@next_slowdown : i64, !llvm.ptr
            }
            scf.if %initial {
              func.call @schedule(%l) : (!llvm.ptr) -> ()
            }
          }
        }
      } else {
        // Additive increase GAIN x mss per RTT ...
        %am = arith.muli %acked, %mss : i64
        %r0 = layout.load %l, @cc_ledbat::@grow_rem : !llvm.ptr -> i64
        %num = arith.addi %r0, %am : i64
        %den = arith.muli %gd, %cw : i64
        %inc = arith.divui %num, %den : i64
        %used = arith.muli %inc, %den : i64
        %rest = arith.subi %num, %used : i64
        layout.store %rest, %l, @cc_ledbat::@grow_rem : i64, !llvm.ptr
        // ... and the multiplicative decrease above the target.
        %above = arith.cmpi sgt, %qdelay, %target : i64
        %ex = arith.subi %qdelay, %target : i64
        %dec0 = func.call @cc_muldiv(%acked, %ex, %target) : (i64, i64, i64) -> i64
        %half = arith.shrui %acked, %c1 : i64
        %dec1 = arith.minsi %dec0, %half : i64
        %dec = arith.select %above, %dec1, %c0 : i64
        %n0 = arith.addi %cw, %inc : i64
        %n1 = arith.subi %n0, %dec : i64
        %n2 = arith.maxsi %n1, %two : i64
        %n3 = arith.minsi %n2, %cmax : i64
        layout.store %n3, %cc, @cc::@cwnd : i64, !llvm.ptr
      }
    }
    return
  }

  func.func @ledbat_on_congestion(%cc: !llvm.ptr, %now: i64, %inflight: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %l = layout.load %cc, @cc::@priv : !llvm.ptr -> !llvm.ptr
    %cw = layout.load %cc, @cc::@cwnd : !llvm.ptr -> i64
    %mss = layout.load %cc, @cc::@mss : !llvm.ptr -> i64
    %h = arith.shrui %cw, %c1 : i64
    %two = arith.muli %mss, %c2 : i64
    %n = arith.maxsi %h, %two : i64
    layout.store %n, %cc, @cc::@cwnd : i64, !llvm.ptr
    layout.store %n, %cc, @cc::@ssthresh : i64, !llvm.ptr
    // A loss ends the initial slow start and a slowdown in progress (the
    // next one is scheduled as if it had completed now).
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    %ph = layout.load %l, @cc_ledbat::@phase : !llvm.ptr -> i64
    %p1 = arith.cmpi sge, %ph, %c1 : i64
    %p2 = arith.cmpi sle, %ph, %c2 : i64
    %insd = arith.andi %p1, %p2 : i1
    scf.if %insd {
      layout.store %c0, %l, @cc_ledbat::@phase : i64, !llvm.ptr
      %st = layout.load %l, @cc_ledbat::@slowdown_start : !llvm.ptr -> i64
      %dur = arith.subi %now, %st : i64
      %d9 = arith.muli %dur, %c9 : i64
      %nx0 = arith.addi %now, %d9 : i64
      %nx = arith.maxsi %nx0, %c1 : i64
      layout.store %nx, %l, @cc_ledbat::@next_slowdown : i64, !llvm.ptr
    }
    %iss = layout.load %l, @cc_ledbat::@initial_ss : !llvm.ptr -> i64
    %initial = arith.cmpi ne, %iss, %c0 : i64
    scf.if %initial {
      func.call @schedule(%l) : (!llvm.ptr) -> ()
    }
    return
  }

  // 0: base delay (ns, 0 before a sample), 1: queuing delay (ns).
  func.func @ledbat_detail(%cc: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %inf = arith.constant 4611686018427387904 : i64
    %l = layout.load %cc, @cc::@priv : !llvm.ptr -> !llvm.ptr
    %b0 = layout.load %l, @cc_ledbat::@base : !llvm.ptr -> i64
    %none = arith.cmpi sge, %b0, %inf : i64
    %b = arith.select %none, %c0, %b0 : i64
    %q = layout.load %l, @cc_ledbat::@queue : !llvm.ptr -> i64
    %is0 = arith.cmpi eq, %k, %c0 : i64
    %r = arith.select %is0, %b, %q : i64
    return %r : i64
  }
}
