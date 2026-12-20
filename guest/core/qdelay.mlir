// CoDel active queue management (K. Nichols, V. Jacobson, A. McGregor,
// J. Iyengar, "Controlled Delay Active Queue Management", RFC 8289, 2018).
// The dequeue state machine follows the pseudo-code of RFC 8289 section 5
// (5.2 state, 5.5 dequeue(), 5.6 control_law() and dodequeue()) exactly,
// including the Linux-style re-entry rule of 5.5 (count restarts from
// count - lastcount when the queue went bad again within 16 intervals).
//
// State object: @codel (guest/layout/qdelay.mlir, 64 bytes,
// caller-allocated).
//
// API:
//   codel_init(c, target_ns, interval_ns)   RFC defaults 5 ms / 100 ms
//   codel_should_drop(c, sojourn_ns, now_ns, backlog_bytes, mtu) -> i1
//       Called by the dequeuer once per head packet it removes: sojourn is
//       now - the packet's enqueue stamp, backlog_bytes the bytes still
//       queued after removing this packet (bytes() in dodequeue), mtu the
//       interface MTU (maxpacket).  true -> drop the packet and call again
//       for the next head at the same now; false -> transmit it.
//   codel_dropping(c) -> i1     codel_count(c) -> i64 (drops counted in the
//                                current dropping state, RFC count_)
//
// Mapping RFC 5.5 dequeue() onto per-packet calls: one dequeue() is the run
// of calls from a "fresh" call up to the first call returning false.
// `phase` records where inside dequeue() the next call resumes:
//   0  fresh dequeue(): the dropping / enter-drop branch decision
//   1  inside the drop loop: the previous call dropped and ++count_; this
//      call is the loop's dodequeue() (leave drop state or reschedule
//      drop_next with control_law(drop_next, count)), then the loop test
//   2  after the enter-drop drop: this call is the dodequeue() of the packet
//      that dequeue() returns, so it is always transmitted
// A drop needs backlog > mtu, so a packet follows every drop and the RFC
// dodequeue() of an empty queue only occurs after a transmitted packet that
// left backlog 0: the dequeuer then finds the queue empty, which in RFC 5.5
// clears first_above_time (already 0 as backlog <= mtu) and leaves the drop
// state.  That is applied at once when a call returns false with backlog 0.
//
// control_law(t, count) = t + floor(interval / sqrt(count)) is computed
// exactly (not with the Newton inverse-sqrt approximation of Linux
// codel.h): the largest q with q^2 * count <= interval^2, found by binary
// search between interval / (s + 1) and interval / s for s = isqrt(count)
// (lib/algo/isqrt.mlir), with 128-bit products.  On that range
// q^2 * count < 3 * interval^2 < 2^128, so nothing overflows for any
// interval < 2^63 and count >= 1.
//
// Complexity: codel_should_drop O(1) when not dropping; a control-law
// evaluation (once per drop) costs O(log(interval / s^2)) <= 64 iterations.
// O(1) space (64-byte state).
module {
  llvm.func @isqrt(i64) -> i64



  // 1 when q^2 * count <= interval^2 (unsigned 128-bit; see header bound).
  func.func private @codel_fits(%q: i64, %count: i64, %ival: i64) -> i1 {
    %q128 = arith.extui %q : i64 to i128
    %c128 = arith.extui %count : i64 to i128
    %i128 = arith.extui %ival : i64 to i128
    %qq = arith.muli %q128, %q128 : i128
    %lhs = arith.muli %qq, %c128 : i128
    %rhs = arith.muli %i128, %i128 : i128
    %r = arith.cmpi ule, %lhs, %rhs : i128
    return %r : i1
  }

  // RFC 8289 5.6 control_law(t, count) = t + interval / sqrt(count), exact.
  func.func private @codel_control_law(%c: !llvm.ptr, %t: i64, %count: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %ival = layout.load %c, @codel::@interval_ns : !llvm.ptr -> i64
    %s = llvm.call @isqrt(%count) : (i64) -> i64
    %s1 = arith.addi %s, %c1 : i64
    %lo0 = arith.divui %ival, %s1 : i64
    %hi0 = arith.divui %ival, %s : i64
    %res:2 = scf.while (%lo = %lo0, %hi = %hi0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %lo, %hi : i64
      scf.condition(%more) %lo, %hi : i64, i64
    } do {
    ^bb0(%blo: i64, %bhi: i64):
      %span = arith.subi %bhi, %blo : i64
      %span1 = arith.addi %span, %c1 : i64
      %half = arith.divui %span1, %c2 : i64
      %mid = arith.addi %blo, %half : i64
      %fit = func.call @codel_fits(%mid, %count, %ival) : (i64, i64, i64) -> i1
      %midm1 = arith.subi %mid, %c1 : i64
      %nlo = arith.select %fit, %mid, %blo : i64
      %nhi = arith.select %fit, %bhi, %midm1 : i64
      scf.yield %nlo, %nhi : i64, i64
    }
    %r = arith.addi %t, %res#0 : i64
    return %r : i64
  }

  // RFC 8289 5.6 dodequeue() for a non-empty queue: tracks first_above_time
  // and returns ok_to_drop.
  func.func private @codel_dodequeue(%c: !llvm.ptr, %soj: i64, %now: i64, %bl: i64, %mtu: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %false = arith.constant false
    %target = layout.load %c, @codel::@target_ns : !llvm.ptr -> i64
    %below = arith.cmpi slt, %soj, %target : i64
    %small = arith.cmpi sle, %bl, %mtu : i64
    %good = arith.ori %below, %small : i1
    %ok = scf.if %good -> (i1) {
      layout.store %c0, %c, @codel::@first_above_time : i64, !llvm.ptr
      scf.yield %false : i1
    } else {
      %fat = layout.load %c, @codel::@first_above_time : !llvm.ptr -> i64
      %unset = arith.cmpi eq, %fat, %c0 : i64
      %ok1 = scf.if %unset -> (i1) {
        %ival = layout.load %c, @codel::@interval_ns : !llvm.ptr -> i64
        %when = arith.addi %now, %ival : i64
        layout.store %when, %c, @codel::@first_above_time : i64, !llvm.ptr
        scf.yield %false : i1
      } else {
        %due = arith.cmpi sge, %now, %fat : i64
        scf.yield %due : i1
      }
      scf.yield %ok1 : i1
    }
    return %ok : i1
  }

  // Enter-drop branch of RFC 8289 5.5 (the bookkeeping after the first
  // drop; dodequeue() does not touch these fields, so it can run first).
  func.func private @codel_enter(%c: !llvm.ptr, %now: i64) {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    layout.store %c1, %c, @codel::@dropping : i64, !llvm.ptr
    %count = layout.load %c, @codel::@count : !llvm.ptr -> i64
    %last = layout.load %c, @codel::@lastcount : !llvm.ptr -> i64
    %delta = arith.subi %count, %last : i64
    %ival = layout.load %c, @codel::@interval_ns : !llvm.ptr -> i64
    %dn = layout.load %c, @codel::@drop_next : !llvm.ptr -> i64
    %since = arith.subi %now, %dn : i64
    %win = arith.muli %ival, %c16 : i64
    %recent = arith.cmpi slt, %since, %win : i64
    %big = arith.cmpi ugt, %delta, %c1 : i64
    %reuse = arith.andi %big, %recent : i1
    %ncount = arith.select %reuse, %delta, %c1 : i64
    layout.store %ncount, %c, @codel::@count : i64, !llvm.ptr
    %ndn = func.call @codel_control_law(%c, %now, %ncount) : (!llvm.ptr, i64, i64) -> i64
    layout.store %ndn, %c, @codel::@drop_next : i64, !llvm.ptr
    layout.store %ncount, %c, @codel::@lastcount : i64, !llvm.ptr
    return
  }

  // dropping_ && now >= drop_next_ (the drop loop condition of 5.5).
  func.func private @codel_due(%c: !llvm.ptr, %now: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %d = layout.load %c, @codel::@dropping : !llvm.ptr -> i64
    %dn = layout.load %c, @codel::@drop_next : !llvm.ptr -> i64
    %on = arith.cmpi ne, %d, %c0 : i64
    %late = arith.cmpi sge, %now, %dn : i64
    %r = arith.andi %on, %late : i1
    return %r : i1
  }

  func.func @codel_init(%c: !llvm.ptr, %target: i64, %ival: i64) {
    %c0 = arith.constant 0 : i64
    layout.store %target, %c, @codel::@target_ns : i64, !llvm.ptr
    layout.store %ival, %c, @codel::@interval_ns : i64, !llvm.ptr
    layout.store %c0, %c, @codel::@first_above_time : i64, !llvm.ptr
    layout.store %c0, %c, @codel::@drop_next : i64, !llvm.ptr
    layout.store %c0, %c, @codel::@count : i64, !llvm.ptr
    layout.store %c0, %c, @codel::@lastcount : i64, !llvm.ptr
    layout.store %c0, %c, @codel::@dropping : i64, !llvm.ptr
    layout.store %c0, %c, @codel::@phase : i64, !llvm.ptr
    return
  }

  func.func @codel_should_drop(%c: !llvm.ptr, %soj: i64, %now: i64, %bl: i64, %mtu: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %false = arith.constant false
    %true = arith.constant true
    %ok = func.call @codel_dodequeue(%c, %soj, %now, %bl, %mtu) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %phase = layout.load %c, @codel::@phase : !llvm.ptr -> i64
    %dropping = layout.load %c, @codel::@dropping : !llvm.ptr -> i64
    %was = arith.cmpi ne, %dropping, %c0 : i64
    %after_enter = arith.cmpi eq, %phase, %c2 : i64
    %in_loop = arith.cmpi eq, %phase, %c1 : i64
    %dec:2 = scf.if %after_enter -> (i1, i1) {
      scf.yield %false, %false : i1, i1
    } else {
      %d1:2 = scf.if %in_loop -> (i1, i1) {
        scf.if %ok {
          %dn = layout.load %c, @codel::@drop_next : !llvm.ptr -> i64
          %cnt = layout.load %c, @codel::@count : !llvm.ptr -> i64
          %ndn = func.call @codel_control_law(%c, %dn, %cnt) : (!llvm.ptr, i64, i64) -> i64
          layout.store %ndn, %c, @codel::@drop_next : i64, !llvm.ptr
        } else {
          layout.store %c0, %c, @codel::@dropping : i64, !llvm.ptr
        }
        %due1 = func.call @codel_due(%c, %now) : (!llvm.ptr, i64) -> i1
        scf.yield %due1, %false : i1, i1
      } else {
        %d2:2 = scf.if %was -> (i1, i1) {
          %notok = arith.xori %ok, %true : i1
          scf.if %notok {
            layout.store %c0, %c, @codel::@dropping : i64, !llvm.ptr
          }
          %due2 = func.call @codel_due(%c, %now) : (!llvm.ptr, i64) -> i1
          scf.yield %due2, %false : i1, i1
        } else {
          scf.if %ok {
            func.call @codel_enter(%c, %now) : (!llvm.ptr, i64) -> ()
          }
          scf.yield %ok, %ok : i1, i1
        }
        scf.yield %d2#0, %d2#1 : i1, i1
      }
      scf.yield %d1#0, %d1#1 : i1, i1
    }
    scf.if %dec#0 {
      scf.if %dec#1 {
        layout.store %c2, %c, @codel::@phase : i64, !llvm.ptr
      } else {
        %cnt2 = layout.load %c, @codel::@count : !llvm.ptr -> i64
        %inc = arith.addi %cnt2, %c1 : i64
        layout.store %inc, %c, @codel::@count : i64, !llvm.ptr
        layout.store %c1, %c, @codel::@phase : i64, !llvm.ptr
      }
    } else {
      layout.store %c0, %c, @codel::@phase : i64, !llvm.ptr
      %empty = arith.cmpi eq, %bl, %c0 : i64
      scf.if %empty {
        layout.store %c0, %c, @codel::@dropping : i64, !llvm.ptr
      }
    }
    return %dec#0 : i1
  }

  func.func @codel_dropping(%c: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %d = layout.load %c, @codel::@dropping : !llvm.ptr -> i64
    %r = arith.cmpi ne, %d, %c0 : i64
    return %r : i1
  }

  func.func @codel_count(%c: !llvm.ptr) -> i64 {
    %n = layout.load %c, @codel::@count : !llvm.ptr -> i64
    return %n : i64
  }
}
