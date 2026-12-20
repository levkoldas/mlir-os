// Windowed running minimum over a stream of timed samples: Kathleen
// Nichols' windowed min/max filter as used by Linux (lib/win_minmax.c,
// the min-RTT tracker of TCP and BBR; N. Cardwell et al., "BBR:
// Congestion-Based Congestion Control", ACM Queue 14(5), 2016).  The
// filter keeps the best, second-best and third-best samples of the last
// `win` time units, each newer than the one before, so when the best one
// ages out of the window the second takes over without rescanning
// history; quarter- and half-window refreshes of the second and third
// samples keep them spread over the window.  wmin_update returns a sample
// taken within the window, no larger than the new sample and never below
// the exact window minimum; it can exceed that minimum while a dropped
// best sample is being replaced, since three samples stand for the whole
// window.
//
// State: @winmin (guest/layout/winmin.mlir), three {t, v} samples, s[0]
// the best; caller-owned, no locking.
//
// API (times and values signed i64; time non-decreasing between calls):
//   wmin_reset(f, t, v)               every sample becomes (t, v)
//   wmin_update(f, win, t, v) -> min  adds sample v taken at time t and
//                                     returns the minimum over (t - win, t]
//   wmin_get(f) -> min                the current minimum
//
// Complexity: O(1) time per call, 48 bytes of state.
module {
  func.func private @set(%f: !llvm.ptr, %i: i64, %t: i64, %v: i64) {
    %s = layout.addr %f, @winmin::@s[%i] : !llvm.ptr
    layout.store %t, %s, @winmin_sample::@t : i64, !llvm.ptr
    layout.store %v, %s, @winmin_sample::@v : i64, !llvm.ptr
    return
  }
  func.func private @t_at(%f: !llvm.ptr, %i: i64) -> i64 {
    %s = layout.addr %f, @winmin::@s[%i] : !llvm.ptr
    %t = layout.load %s, @winmin_sample::@t : !llvm.ptr -> i64
    return %t : i64
  }
  func.func private @v_at(%f: !llvm.ptr, %i: i64) -> i64 {
    %s = layout.addr %f, @winmin::@s[%i] : !llvm.ptr
    %v = layout.load %s, @winmin_sample::@v : !llvm.ptr -> i64
    return %v : i64
  }
  // s[0] = s[1], s[1] = s[2], s[2] = (t, v).
  func.func private @age(%f: !llvm.ptr, %t: i64, %v: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %t1 = func.call @t_at(%f, %c1) : (!llvm.ptr, i64) -> i64
    %v1 = func.call @v_at(%f, %c1) : (!llvm.ptr, i64) -> i64
    func.call @set(%f, %c0, %t1, %v1) : (!llvm.ptr, i64, i64, i64) -> ()
    %t2 = func.call @t_at(%f, %c2) : (!llvm.ptr, i64) -> i64
    %v2 = func.call @v_at(%f, %c2) : (!llvm.ptr, i64) -> i64
    func.call @set(%f, %c1, %t2, %v2) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @set(%f, %c2, %t, %v) : (!llvm.ptr, i64, i64, i64) -> ()
    return
  }

  func.func @wmin_reset(%f: !llvm.ptr, %t: i64, %v: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    func.call @set(%f, %c0, %t, %v) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @set(%f, %c1, %t, %v) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @set(%f, %c2, %t, %v) : (!llvm.ptr, i64, i64, i64) -> ()
    return
  }

  func.func @wmin_get(%f: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %v = func.call @v_at(%f, %c0) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }

  func.func @wmin_update(%f: !llvm.ptr, %win: i64, %t: i64, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %v0 = func.call @v_at(%f, %c0) : (!llvm.ptr, i64) -> i64
    %t2 = func.call @t_at(%f, %c2) : (!llvm.ptr, i64) -> i64
    %best = arith.cmpi sle, %v, %v0 : i64
    %age2 = arith.subi %t, %t2 : i64
    %stale = arith.cmpi sgt, %age2, %win : i64
    %fresh = arith.ori %best, %stale : i1
    // A new minimum, or nothing left in the window: start over.
    cf.cond_br %fresh, ^reset, ^keep
  ^reset:
    func.call @wmin_reset(%f, %t, %v) : (!llvm.ptr, i64, i64) -> ()
    return %v : i64
  ^keep:
    %v1 = func.call @v_at(%f, %c1) : (!llvm.ptr, i64) -> i64
    %v2 = func.call @v_at(%f, %c2) : (!llvm.ptr, i64) -> i64
    %le1 = arith.cmpi sle, %v, %v1 : i64
    %le2 = arith.cmpi sle, %v, %v2 : i64
    scf.if %le1 {
      func.call @set(%f, %c1, %t, %v) : (!llvm.ptr, i64, i64, i64) -> ()
      func.call @set(%f, %c2, %t, %v) : (!llvm.ptr, i64, i64, i64) -> ()
    } else {
      scf.if %le2 {
        func.call @set(%f, %c2, %t, %v) : (!llvm.ptr, i64, i64, i64) -> ()
      }
    }
    // Sub-window maintenance (win_minmax.c minmax_subwin_update).
    %t0 = func.call @t_at(%f, %c0) : (!llvm.ptr, i64) -> i64
    %dt = arith.subi %t, %t0 : i64
    %out = arith.cmpi sgt, %dt, %win : i64
    scf.if %out {
      // The best sample left the window: promote the others; if the new
      // best is out of the window as well, promote once more.
      func.call @age(%f, %t, %v) : (!llvm.ptr, i64, i64) -> ()
      %n0 = func.call @t_at(%f, %c0) : (!llvm.ptr, i64) -> i64
      %ndt = arith.subi %t, %n0 : i64
      %again = arith.cmpi sgt, %ndt, %win : i64
      scf.if %again {
        func.call @age(%f, %t, %v) : (!llvm.ptr, i64, i64) -> ()
      }
    } else {
      %q = arith.shrsi %win, %c2 : i64
      %h = arith.shrsi %win, %c1 : i64
      %s1t = func.call @t_at(%f, %c1) : (!llvm.ptr, i64) -> i64
      %s2t = func.call @t_at(%f, %c2) : (!llvm.ptr, i64) -> i64
      %same01 = arith.cmpi eq, %s1t, %t0 : i64
      %pastq = arith.cmpi sgt, %dt, %q : i64
      %r1 = arith.andi %same01, %pastq : i1
      scf.if %r1 {
        // A quarter window passed with no second choice: take this one.
        func.call @set(%f, %c1, %t, %v) : (!llvm.ptr, i64, i64, i64) -> ()
        func.call @set(%f, %c2, %t, %v) : (!llvm.ptr, i64, i64, i64) -> ()
      } else {
        %same12 = arith.cmpi eq, %s2t, %s1t : i64
        %pasth = arith.cmpi sgt, %dt, %h : i64
        %r2 = arith.andi %same12, %pasth : i1
        scf.if %r2 {
          // Half a window passed with no third choice: take this one.
          func.call @set(%f, %c2, %t, %v) : (!llvm.ptr, i64, i64, i64) -> ()
        }
      }
    }
    %m = func.call @v_at(%f, %c0) : (!llvm.ptr, i64) -> i64
    return %m : i64
  }
}
