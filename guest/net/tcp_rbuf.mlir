// TCP receive buffer with out-of-order reassembly (RFC 9293 §3.10.7.4,
// segment text; RFC 9293 §3.8.6 receive window), SACK block reporting
// (RFC 2018 §4) and duplicate detection for D-SACK (RFC 2883 §4).
//
// Stream positions are absolute signed 64-bit byte offsets (the TCB maps
// 32-bit sequence numbers onto them; a segment may start below 0 or below
// nxt).  The data ring holds bytes [head, head + cap) at index
// offset & (cap - 1), of which [head, head + lim) may be filled (lim <=
// cap is the buffer size the window advertises, so growing the buffer by
// rbuf_grow need not move to the next power of two at once): [head, nxt)
// is in-order data not yet read, and the
// out-of-order intervals above nxt (bytes received early) form a range set
// (lib/container/rangetree.mlir, RT_FAIL) holding at most
// max(TCP_RBUF_IV_MIN, cap >> TCP_RBUF_IV_SHIFT) intervals: interval
// metadata (16 bytes each) stays within a quarter of the ring, the way
// Linux charges out-of-order skbs to the receive buffer
// (net/ipv4/tcp_input.c:tcp_try_rmem_schedule).  A segment that duplicates
// buffered bytes overwrites them with its own copy (a retransmission
// carries the same data).
//
// SACK blocks follow Linux's selective_acks list (tcp_sack_new_ofo_skb):
// up to TCP_SACK_RECENT intervals, most recent first.  An accepted
// out-of-order segment puts the interval now holding it in front and drops
// the entries that interval absorbed; advancing nxt drops the entries it
// consumed.  Every entry is therefore a current interval, the first holds
// the most recently received segment and the others follow by decreasing
// recency (RFC 2018 §4).
//
// State: @tcp_rbuf (guest/layout/tcp_conn.mlir), caller-owned and
// zero-initialised.
//
// API (errors are negative errno values):
//   rbuf_init(rb, cap) -> 0 | -EINVAL (-22, cap not a power of two)
//       | -ENOMEM (-12)    allocates the ring and interval set; offsets
//                          start at 0
//   rbuf_free(rb)          releases them
//   rbuf_grow(rb, lim) -> 0 | -ENOMEM   raises the buffer size to lim
//       (never lowers it); when lim exceeds the ring the ring moves to the
//       next power of two >= lim, copying [head, head + cap).  O(cap).
//       The interval limit stays (it was sized for the initial ring).
//   rbuf_put(rb, off, data, len) -> bytes by which nxt advanced
//       Bytes below nxt and at or beyond head + lim are trimmed; the rest
//       is copied into the ring (two copies when it wraps) and merged with
//       every interval it overlaps or touches; when it starts at nxt, nxt
//       advances through the merged interval.  An out-of-order segment
//       needing an interval beyond the limit is dropped whole (returns 0,
//       nothing copied); in-order data is never dropped.
//   rbuf_view(rb, lim, sg) -> n      zero-copy read: the first
//       n = min(lim, nxt - head) unread bytes in place, as two @sg pieces
//       (guest/layout/sg.mlir) in sg[0..1]: [head, ring end) and, when
//       they wrap, the ring's start (sg[1].len = 0 otherwise); head does
//       not move.  The pieces stay valid until rbuf_skip or rbuf_grow:
//       rbuf_put writes only at or above nxt.  The idea of Linux's
//       TCP_ZEROCOPY_RECEIVE (Linux 4.18: the application maps received
//       payload pages instead of copying them) without page remapping:
//       the ring itself is the application's view, like the receive
//       buffers the IX dataplane lends the application until it releases
//       them (Belay et al., OSDI 2014) and Arrakis's zero-copy receive
//       (Peter et al., OSDI 2014).
//   rbuf_avail(rb) -> nxt - head     rbuf_window(rb) -> lim - (nxt - head)
//   rbuf_size(rb) -> lim
//   rbuf_nxt(rb), rbuf_head(rb)      rbuf_ooo(rb) -> interval count
//   rbuf_ooo_end(rb) -> end of the highest interval (nxt when none)
//   rbuf_sack(rb, out, max) -> n     writes n <= min(max, TCP_SACK_RECENT)
//       @tcp_sack_blk {start, end} blocks, most recent first.  Segments
//       that advance nxt leave no interval and so no block.
//   rbuf_dup(rb, off, len, out) -> i1   the first duplicate contiguous
//       sub-range of [off, off + len) (RFC 2883 §4 rules 1 and 3, §4.2:
//       "only the first such duplicate sub-segment is reported"): bytes
//       below nxt, else the overlap with the lowest buffered interval the
//       range overlaps; writes {start, end} to out.  Call before rbuf_put.
//   rbuf_byte(rb, off) -> byte at off (head <= off < nxt)
//   rbuf_skip(rb, n) -> bytes skipped   advances head by min(n, avail)
//       without copying: releases what a view was read from (the bytes
//       become window again), or drops the out-of-band urgent byte
//       (net/tcp_conn.mlir)
//
// Complexity (n intervals): rbuf_put O(log n) plus the copy and the
// interval memmove (O(1) for the usual in-sequence arrival at the top);
// rbuf_dup O(log n); rbuf_sack O(max); rbuf_grow O(cap); the rest,
// rbuf_view included, O(1) (nothing is copied out of the ring).
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  func.func private @rt_new(i64, i64) -> !llvm.ptr
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @rt_free(!llvm.ptr)
  func.func private @rt_add(!llvm.ptr, i64, i64) -> i64
  func.func private @rt_drop_below(!llvm.ptr, i64)
  func.func private @rt_count(!llvm.ptr) -> i64
  func.func private @rt_lo(!llvm.ptr, i64) -> i64
  func.func private @rt_hi(!llvm.ptr, i64) -> i64
  func.func private @rt_next(!llvm.ptr, i64) -> i64
  func.func private @rt_end_from(!llvm.ptr, i64) -> i64

  //===-- recent SACK blocks --------------------------------------------===//

  // Compacts the recent blocks in order, dropping (mode 0) the blocks
  // inside [a, b) or (mode 1) the blocks ending at or below a; returns how
  // many remain.
  func.func private @recent_filter(%rb: !llvm.ptr, %mode: i64, %a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %nr = layout.load %rb, @tcp_rbuf::@nrecent : !llvm.ptr -> i64
    %inside_mode = arith.cmpi eq, %mode, %c0 : i64
    %w = scf.for %i = %c0 to %nr step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %src = layout.addr %rb, @tcp_rbuf::@recent[%i] : !llvm.ptr
      %bs = layout.load %src, @tcp_sack_blk::@start : !llvm.ptr -> i64
      %be = layout.load %src, @tcp_sack_blk::@end : !llvm.ptr -> i64
      %ge = arith.cmpi sge, %bs, %a : i64
      %le = arith.cmpi sle, %be, %b : i64
      %inside = arith.andi %ge, %le : i1
      %consumed = arith.cmpi sle, %be, %a : i64
      %drop = arith.select %inside_mode, %inside, %consumed : i1
      %keep = arith.xori %drop, %true : i1
      scf.if %keep {
        %dst = layout.addr %rb, @tcp_rbuf::@recent[%k] : !llvm.ptr
        layout.store %bs, %dst, @tcp_sack_blk::@start : i64, !llvm.ptr
        layout.store %be, %dst, @tcp_sack_blk::@end : i64, !llvm.ptr
      }
      %inc = arith.extui %keep : i1 to i64
      %k1 = arith.addi %k, %inc : i64
      scf.yield %k1 : i64
    }
    layout.store %w, %rb, @tcp_rbuf::@nrecent : i64, !llvm.ptr
    return %w : i64
  }

  // [s, e) is the interval that absorbed the latest out-of-order segment:
  // it goes in front, replacing the blocks it absorbed.
  func.func private @recent_front(%rb: !llvm.ptr, %s: i64, %e: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %mode = arith.constant 0 : i64
    %w = func.call @recent_filter(%rb, %mode, %s, %e) : (!llvm.ptr, i64, i64, i64) -> i64
    %lim = layout.constant @TCP_SACK_RECENT
    %room = arith.subi %lim, %c1 : i64
    %k = arith.minsi %w, %room : i64
    // Move blocks [0, k) up by one, from the top down.
    scf.for %j = %c0 to %k step %c1 : i64 {
      %top = arith.subi %k, %c1 : i64
      %i = arith.subi %top, %j : i64
      %i1 = arith.addi %i, %c1 : i64
      %src = layout.addr %rb, @tcp_rbuf::@recent[%i] : !llvm.ptr
      %dst = layout.addr %rb, @tcp_rbuf::@recent[%i1] : !llvm.ptr
      %bs = layout.load %src, @tcp_sack_blk::@start : !llvm.ptr -> i64
      %be = layout.load %src, @tcp_sack_blk::@end : !llvm.ptr -> i64
      layout.store %bs, %dst, @tcp_sack_blk::@start : i64, !llvm.ptr
      layout.store %be, %dst, @tcp_sack_blk::@end : i64, !llvm.ptr
    }
    %first = layout.addr %rb, @tcp_rbuf::@recent[%c0] : !llvm.ptr
    layout.store %s, %first, @tcp_sack_blk::@start : i64, !llvm.ptr
    layout.store %e, %first, @tcp_sack_blk::@end : i64, !llvm.ptr
    %n = arith.addi %k, %c1 : i64
    layout.store %n, %rb, @tcp_rbuf::@nrecent : i64, !llvm.ptr
    return
  }

  //===-- ring ----------------------------------------------------------===//

  func.func @rbuf_init(%rb: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pos = arith.cmpi sgt, %cap, %c0 : i64
    %cm1 = arith.subi %cap, %c1 : i64
    %and = arith.andi %cap, %cm1 : i64
    %pow = arith.cmpi eq, %and, %c0 : i64
    %valid = arith.andi %pos, %pow : i1
    %r = scf.if %valid -> (i64) {
      %shift = layout.constant @TCP_RBUF_IV_SHIFT
      %floor = layout.constant @TCP_RBUF_IV_MIN
      %per = arith.shrui %cap, %shift : i64
      %limit = arith.maxsi %per, %floor : i64
      %fail = layout.constant @RT_FAIL
      %set = func.call @rt_new(%limit, %fail) : (i64, i64) -> !llvm.ptr
      %p = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
      %sok = llvm.icmp "ne" %set, %null : !llvm.ptr
      %pok = llvm.icmp "ne" %p, %null : !llvm.ptr
      %ok = arith.andi %sok, %pok : i1
      %rr = scf.if %ok -> (i64) {
        layout.store %p, %rb, @tcp_rbuf::@data : !llvm.ptr, !llvm.ptr
        layout.store %cap, %rb, @tcp_rbuf::@cap : i64, !llvm.ptr
        layout.store %cap, %rb, @tcp_rbuf::@lim : i64, !llvm.ptr
        layout.store %c0, %rb, @tcp_rbuf::@head : i64, !llvm.ptr
        layout.store %c0, %rb, @tcp_rbuf::@nxt : i64, !llvm.ptr
        layout.store %set, %rb, @tcp_rbuf::@ooo : !llvm.ptr, !llvm.ptr
        layout.store %c0, %rb, @tcp_rbuf::@nrecent : i64, !llvm.ptr
        scf.yield %c0 : i64
      } else {
        func.call @rt_free(%set) : (!llvm.ptr) -> ()
        scf.if %pok {
          llvm.call @free(%p) : (!llvm.ptr) -> ()
        }
        scf.yield %enomem : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @rbuf_free(%rb: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %p = layout.load %rb, @tcp_rbuf::@data : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%p) : (!llvm.ptr) -> ()
    %set = layout.load %rb, @tcp_rbuf::@ooo : !llvm.ptr -> !llvm.ptr
    func.call @rt_free(%set) : (!llvm.ptr) -> ()
    layout.store %null, %rb, @tcp_rbuf::@data : !llvm.ptr, !llvm.ptr
    layout.store %null, %rb, @tcp_rbuf::@ooo : !llvm.ptr, !llvm.ptr
    layout.store %c0, %rb, @tcp_rbuf::@cap : i64, !llvm.ptr
    layout.store %c0, %rb, @tcp_rbuf::@lim : i64, !llvm.ptr
    layout.store %c0, %rb, @tcp_rbuf::@nrecent : i64, !llvm.ptr
    return
  }

  func.func @rbuf_grow(%rb: !llvm.ptr, %want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %true = arith.constant true
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %lim0 = layout.load %rb, @tcp_rbuf::@lim : !llvm.ptr -> i64
    %cap0 = layout.load %rb, @tcp_rbuf::@cap : !llvm.ptr -> i64
    %lim = arith.maxsi %want, %lim0 : i64
    %fits = arith.cmpi sle, %lim, %cap0 : i64
    %r = scf.if %fits -> (i64) {
      layout.store %lim, %rb, @tcp_rbuf::@lim : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      // Next power of two >= lim.
      %lm1 = arith.subi %lim, %c1 : i64
      %lz = math.ctlz %lm1 : i64
      %sh = arith.subi %c64, %lz : i64
      %cap = arith.shli %c1, %sh : i64
      %p = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
      %ok = llvm.icmp "ne" %p, %null : !llvm.ptr
      %x = scf.if %ok -> (i64) {
        // The old ring's bytes [head, head + cap0) move to their indices
        // in the new ring: read them out of the old ring in its two
        // pieces and write each with ring_copy on the new one.
        %old = layout.load %rb, @tcp_rbuf::@data : !llvm.ptr -> !llvm.ptr
        %head = layout.load %rb, @tcp_rbuf::@head : !llvm.ptr -> i64
        %om = arith.subi %cap0, %c1 : i64
        %hi = arith.andi %head, %om : i64
        %n1 = arith.subi %cap0, %hi : i64
        %src1 = llvm.getelementptr %old[%hi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        layout.store %p, %rb, @tcp_rbuf::@data : !llvm.ptr, !llvm.ptr
        layout.store %cap, %rb, @tcp_rbuf::@cap : i64, !llvm.ptr
        func.call @ring_copy(%rb, %head, %src1, %n1, %true) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> ()
        %h2 = arith.addi %head, %n1 : i64
        func.call @ring_copy(%rb, %h2, %old, %hi, %true) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> ()
        llvm.call @free(%old) : (!llvm.ptr) -> ()
        layout.store %lim, %rb, @tcp_rbuf::@lim : i64, !llvm.ptr
        scf.yield %c0 : i64
      } else {
        scf.yield %enomem : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Copies %len bytes between %buf and the ring at stream offset %off:
  // into the ring when %in, out of it otherwise.
  func.func private @ring_copy(%rb: !llvm.ptr, %off: i64, %buf: !llvm.ptr, %len: i64, %in: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %data = layout.load %rb, @tcp_rbuf::@data : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %rb, @tcp_rbuf::@cap : !llvm.ptr -> i64
    %mask = arith.subi %cap, %c1 : i64
    %idx = arith.andi %off, %mask : i64
    %room = arith.subi %cap, %idx : i64
    %first = arith.minsi %len, %room : i64
    %rest = arith.subi %len, %first : i64
    %ring = llvm.getelementptr %data[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %tail = llvm.getelementptr %buf[%first] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %wrap = arith.cmpi sgt, %rest, %c0 : i64
    scf.if %in {
      %a = llvm.call @memcpy(%ring, %buf, %first) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.if %wrap {
        %b = llvm.call @memcpy(%data, %tail, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
    } else {
      %a = llvm.call @memcpy(%buf, %ring, %first) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.if %wrap {
        %b = llvm.call @memcpy(%tail, %data, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
    }
    return
  }

  func.func @rbuf_put(%rb: !llvm.ptr, %off: i64, %src: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %cap = layout.load %rb, @tcp_rbuf::@lim : !llvm.ptr -> i64
    %head = layout.load %rb, @tcp_rbuf::@head : !llvm.ptr -> i64
    %nxt = layout.load %rb, @tcp_rbuf::@nxt : !llvm.ptr -> i64
    %set = layout.load %rb, @tcp_rbuf::@ooo : !llvm.ptr -> !llvm.ptr
    %e0 = arith.addi %off, %len : i64
    %lim = arith.addi %head, %cap : i64
    %e = arith.minsi %e0, %lim : i64
    %s = arith.maxsi %off, %nxt : i64
    %some = arith.cmpi slt, %s, %e : i64
    %adv = scf.if %some -> (i64) {
      %infill = arith.cmpi eq, %s, %nxt : i64
      // In order: nxt runs through the interval holding e, if any, and
      // every interval below it joins the in-order data.  Out of order:
      // the segment merges into the interval set or is refused.
      %accepted = scf.if %infill -> (i1) {
        scf.yield %true : i1
      } else {
        %ar = func.call @rt_add(%set, %s, %e) : (!llvm.ptr, i64, i64) -> i64
        %aok = arith.cmpi eq, %ar, %c0 : i64
        scf.yield %aok : i1
      }
      %res = scf.if %accepted -> (i64) {
        %skip = arith.subi %s, %off : i64
        %from = llvm.getelementptr %src[%skip] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %cnt = arith.subi %e, %s : i64
        func.call @ring_copy(%rb, %s, %from, %cnt, %true) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> ()
        %nn = scf.if %infill -> (i64) {
          %me = func.call @rt_end_from(%set, %e) : (!llvm.ptr, i64) -> i64
          func.call @rt_drop_below(%set, %me) : (!llvm.ptr, i64) -> ()
          layout.store %me, %rb, @tcp_rbuf::@nxt : i64, !llvm.ptr
          %consumed = arith.constant 1 : i64
          %k = func.call @recent_filter(%rb, %consumed, %me, %me) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %me : i64
        } else {
          // The interval now holding [s, e).
          %i = func.call @rt_next(%set, %s) : (!llvm.ptr, i64) -> i64
          %ms = func.call @rt_lo(%set, %i) : (!llvm.ptr, i64) -> i64
          %me = func.call @rt_hi(%set, %i) : (!llvm.ptr, i64) -> i64
          func.call @recent_front(%rb, %ms, %me) : (!llvm.ptr, i64, i64) -> ()
          scf.yield %nxt : i64
        }
        %moved = arith.subi %nn, %nxt : i64
        scf.yield %moved : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %res : i64
    } else {
      scf.yield %c0 : i64
    }
    return %adv : i64
  }

  func.func @rbuf_view(%rb: !llvm.ptr, %lim: i64, %sg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %data = layout.load %rb, @tcp_rbuf::@data : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %rb, @tcp_rbuf::@cap : !llvm.ptr -> i64
    %head = layout.load %rb, @tcp_rbuf::@head : !llvm.ptr -> i64
    %nxt = layout.load %rb, @tcp_rbuf::@nxt : !llvm.ptr -> i64
    %avail = arith.subi %nxt, %head : i64
    %want = arith.maxsi %lim, %c0 : i64
    %n = arith.minsi %want, %avail : i64
    %mask = arith.subi %cap, %c1 : i64
    %idx = arith.andi %head, %mask : i64
    %room = arith.subi %cap, %idx : i64
    %first = arith.minsi %n, %room : i64
    %rest = arith.subi %n, %first : i64
    %p0 = llvm.getelementptr %data[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @sg_set(%sg, %c0, %p0, %first) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @sg_set(%sg, %c1, %data, %rest) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    return %n : i64
  }

  func.func @rbuf_avail(%rb: !llvm.ptr) -> i64 {
    %head = layout.load %rb, @tcp_rbuf::@head : !llvm.ptr -> i64
    %nxt = layout.load %rb, @tcp_rbuf::@nxt : !llvm.ptr -> i64
    %a = arith.subi %nxt, %head : i64
    return %a : i64
  }

  func.func @rbuf_window(%rb: !llvm.ptr) -> i64 {
    %lim = layout.load %rb, @tcp_rbuf::@lim : !llvm.ptr -> i64
    %a = func.call @rbuf_avail(%rb) : (!llvm.ptr) -> i64
    %w = arith.subi %lim, %a : i64
    return %w : i64
  }

  func.func @rbuf_size(%rb: !llvm.ptr) -> i64 {
    %lim = layout.load %rb, @tcp_rbuf::@lim : !llvm.ptr -> i64
    return %lim : i64
  }

  func.func @rbuf_nxt(%rb: !llvm.ptr) -> i64 {
    %v = layout.load %rb, @tcp_rbuf::@nxt : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @rbuf_head(%rb: !llvm.ptr) -> i64 {
    %v = layout.load %rb, @tcp_rbuf::@head : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @rbuf_ooo(%rb: !llvm.ptr) -> i64 {
    %set = layout.load %rb, @tcp_rbuf::@ooo : !llvm.ptr -> !llvm.ptr
    %n = func.call @rt_count(%set) : (!llvm.ptr) -> i64
    return %n : i64
  }

  func.func @rbuf_ooo_end(%rb: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %set = layout.load %rb, @tcp_rbuf::@ooo : !llvm.ptr -> !llvm.ptr
    %n = func.call @rt_count(%set) : (!llvm.ptr) -> i64
    %any = arith.cmpi sgt, %n, %c0 : i64
    %r = scf.if %any -> (i64) {
      %last = arith.subi %n, %c1 : i64
      %e = func.call @rt_hi(%set, %last) : (!llvm.ptr, i64) -> i64
      scf.yield %e : i64
    } else {
      %nxt = layout.load %rb, @tcp_rbuf::@nxt : !llvm.ptr -> i64
      scf.yield %nxt : i64
    }
    return %r : i64
  }

  func.func @rbuf_sack(%rb: !llvm.ptr, %out: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nr = layout.load %rb, @tcp_rbuf::@nrecent : !llvm.ptr -> i64
    %m0 = arith.maxsi %max, %c0 : i64
    %cnt = arith.minsi %nr, %m0 : i64
    %bsz = layout.size @tcp_sack_blk
    scf.for %k = %c0 to %cnt step %c1 : i64 {
      %src = layout.addr %rb, @tcp_rbuf::@recent[%k] : !llvm.ptr
      %bs = layout.load %src, @tcp_sack_blk::@start : !llvm.ptr -> i64
      %be = layout.load %src, @tcp_sack_blk::@end : !llvm.ptr -> i64
      %ob = arith.muli %k, %bsz : i64
      %dst = llvm.getelementptr %out[%ob] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %bs, %dst, @tcp_sack_blk::@start : i64, !llvm.ptr
      layout.store %be, %dst, @tcp_sack_blk::@end : i64, !llvm.ptr
    }
    return %cnt : i64
  }

  func.func @rbuf_dup(%rb: !llvm.ptr, %off: i64, %len: i64, %out: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %nxt = layout.load %rb, @tcp_rbuf::@nxt : !llvm.ptr -> i64
    %set = layout.load %rb, @tcp_rbuf::@ooo : !llvm.ptr -> !llvm.ptr
    %end = arith.addi %off, %len : i64
    %some = arith.cmpi sgt, %len, %c0 : i64
    %below = arith.cmpi slt, %off, %nxt : i64
    %low = arith.andi %some, %below : i1
    // (start, end) of the duplicate, start = end when there is none.
    %r:2 = scf.if %low -> (i64, i64) {
      %e = arith.minsi %end, %nxt : i64
      scf.yield %off, %e : i64, i64
    } else {
      // The lowest interval overlapping [s0, end): the first ending
      // above s0, if it starts below end.
      %s0 = arith.maxsi %off, %nxt : i64
      %n = func.call @rt_count(%set) : (!llvm.ptr) -> i64
      %i = func.call @rt_next(%set, %s0) : (!llvm.ptr, i64) -> i64
      %in = arith.cmpi slt, %i, %n : i64
      %hit:2 = scf.if %in -> (i64, i64) {
        %is = func.call @rt_lo(%set, %i) : (!llvm.ptr, i64) -> i64
        %ie = func.call @rt_hi(%set, %i) : (!llvm.ptr, i64) -> i64
        %ls = arith.maxsi %is, %s0 : i64
        %le = arith.minsi %ie, %end : i64
        scf.yield %ls, %le : i64, i64
      } else {
        scf.yield %c0, %c0 : i64, i64
      }
      scf.yield %hit#0, %hit#1 : i64, i64
    }
    %dup = arith.cmpi slt, %r#0, %r#1 : i64
    scf.if %dup {
      llvm.store %r#0, %out : i64, !llvm.ptr
      %endp = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %r#1, %endp : i64, !llvm.ptr
    }
    return %dup : i1
  }

  func.func @rbuf_byte(%rb: !llvm.ptr, %off: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %data = layout.load %rb, @tcp_rbuf::@data : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %rb, @tcp_rbuf::@cap : !llvm.ptr -> i64
    %mask = arith.subi %cap, %c1 : i64
    %idx = arith.andi %off, %mask : i64
    %p = llvm.getelementptr %data[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %p : !llvm.ptr -> i8
    %v = arith.extui %b : i8 to i64
    return %v : i64
  }

  func.func @rbuf_skip(%rb: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %a = func.call @rbuf_avail(%rb) : (!llvm.ptr) -> i64
    %n0 = arith.maxsi %n, %c0 : i64
    %k = arith.minsi %n0, %a : i64
    %head = layout.load %rb, @tcp_rbuf::@head : !llvm.ptr -> i64
    %h2 = arith.addi %head, %k : i64
    layout.store %h2, %rb, @tcp_rbuf::@head : i64, !llvm.ptr
    return %k : i64
  }
}
