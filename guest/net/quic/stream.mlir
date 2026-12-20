// QUIC stream state (RFC 9000 §2-4): send buffer with acknowledgement and
// retransmission tracking, receive reassembly buffer, per-stream flow
// control.  CRYPTO streams (§19.6, one per packet number space) use the
// same object without flow control or FIN.
//
// Send side.  The application's bytes live in a ring of scap bytes
// (power of two) holding offsets [s_base, s_end); s_base is the lowest
// offset not yet acknowledged, so the ring frees space exactly as
// acknowledgements arrive.  s_next is the lowest offset never sent.
// Acknowledged ranges above s_base are kept in an exact range set (fail
// policy: an overflow is reported as an error); ranges declared lost wait
// in a retransmission set (merge policy: resending bytes that were
// acknowledged meanwhile is harmless) and are sent before new data
// (§13.3).  New data is limited by the peer's MAX_STREAM_DATA (s_max,
// §4.1) and by the caller's connection-level credit.  The FIN goes with
// the frame that reaches the final size, or alone in an empty frame; a
// lost FIN is resent.
//
// Receive side.  Data at offset o is stored at o mod rcap of a ring sized
// to the receive window, which is also the most we ever advertise beyond
// the read offset, so flow control (§4.1) keeps every acceptable byte
// inside the ring.  Received ranges above the read offset are tracked in a
// range set; data before the read offset or already present is ignored.
// The final size (§4.5) is checked against every frame and reset; once we
// sent STOP_SENDING (or the peer reset the stream) data is counted but
// discarded and the receive half is over.  A
// MAX_STREAM_DATA update (r_max = r_read + window) is requested once less
// than half the window remains.
//
// Stream layout: @quic_stream (guest/layout/quic_stream.mlir).
//
//   quic_st_new(id, flags, scap, rwindow, s_max, r_max) -> s | null
//   quic_st_free(s)
//   quic_st_write(s, data, len) -> bytes accepted | -12 (no memory)
//   quic_st_write_span(s, ptr_out) -> n | -12: the free ring bytes that
//       follow the stream's end contiguously start at *ptr_out (n = 0:
//       full); a producer writes there and quic_st_commit(s, k), k <= n,
//       makes them stream data: one copy instead of buffer -> ring
//   quic_st_finish(s)
//   quic_st_take(s, maxlen, credit, off_out, len_out, fin_out) -> 0 nothing,
//       1 retransmission chunk, 2 new data (credit consumed = *len_out)
//   quic_st_copy(s, off, len, dst)       bytes of a taken chunk
//   quic_st_on_ack(s, off, len, fin) -> 0 | -1 (acked set overflow)
//   quic_st_on_lost(s, off, len, fin)
//   quic_st_recv(s, off, data, len, fin) -> growth of the highest received
//       offset (>= 0) | -1 flow control | -2 final size | -3 CRYPTO buffer
//       exceeded | -4 no memory / range overflow
//   quic_st_on_reset(s, code, final) -> growth of the highest offset | -2
//   quic_st_read(s, buf, cap, fin_out) -> bytes | -104 (reset by the peer)
//   quic_st_readable(s) -> i1   data, FIN or an unreported reset waiting
//   quic_st_send_done(s) / quic_st_recv_done(s) -> i1   that half is over
//       (receive: FIN consumed, reset reported, or STOP_SENDING requested)
//   quic_st_blocked(s) -> i1    new data waits for MAX_STREAM_DATA
//   quic_st_rewind(s, smax) -> bytes   the data sent but not acknowledged
//       becomes unsent again, under the send limit smax (0-RTT rejected:
//       RFC 9000 §7.4.1, RFC 9001 §4.6.2; it then counts against the new
//       stream and connection flow-control limits like new data); returns
//       how many sent bytes were rewound
// Range sets are lib/container/rangetree.mlir instances.
// Costs: O(bytes) copies; range-set lookups O(log ranges), updates
// O(log ranges) plus a memmove of the ranges above the change.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  func.func private @rt_new(i64, i64) -> !llvm.ptr
  func.func private @rt_free(!llvm.ptr)
  func.func private @rt_add(!llvm.ptr, i64, i64) -> i64
  func.func private @rt_remove(!llvm.ptr, i64, i64) -> i64
  func.func private @rt_drop_below(!llvm.ptr, i64)
  func.func private @rt_count(!llvm.ptr) -> i64
  func.func private @rt_lo(!llvm.ptr, i64) -> i64
  func.func private @rt_hi(!llvm.ptr, i64) -> i64
  func.func private @rt_end_from(!llvm.ptr, i64) -> i64
  func.func private @rt_covers(!llvm.ptr, i64, i64) -> i1

  func.func private @flag(%s: !llvm.ptr, %bit: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %f = layout.load %s, @quic_stream::@flags : !llvm.ptr -> i64
    %b = arith.andi %f, %bit : i64
    %r = arith.cmpi ne, %b, %c0 : i64
    return %r : i1
  }

  // Copies len bytes between linear memory and ring offset `off` (mod cap);
  // to_ring selects the direction.
  func.func private @ring_copy(%ring: !llvm.ptr, %cap: i64, %off: i64, %lin: !llvm.ptr, %len: i64, %to_ring: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %mask = arith.subi %cap, %c1 : i64
    %pos = arith.andi %off, %mask : i64
    %room = arith.subi %cap, %pos : i64
    %first = arith.minsi %len, %room : i64
    %rest = arith.subi %len, %first : i64
    %rp = llvm.getelementptr %ring[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lp = llvm.getelementptr %lin[%first] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    scf.if %to_ring {
      %a = llvm.call @memcpy(%rp, %lin, %first) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %more = arith.cmpi sgt, %rest, %c0 : i64
      scf.if %more {
        %b = llvm.call @memcpy(%ring, %lp, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
    } else {
      %a = llvm.call @memcpy(%lin, %rp, %first) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %more = arith.cmpi sgt, %rest, %c0 : i64
      scf.if %more {
        %b = llvm.call @memcpy(%lp, %ring, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
    }
    return
  }

  func.func private @free_if(%p: !llvm.ptr) {
    %n_z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %p, %n_z : !llvm.ptr
    %t = arith.constant true
    %ok = arith.xori %n, %t : i1
    scf.if %ok {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @quic_st_new(%id: i64, %flags: i64, %scap: i64, %rwin: i64, %smax: i64, %rmax: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %size = layout.size @quic_stream
    %s = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %n_z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %s, %n_z : !llvm.ptr
    %t = arith.constant true
    %ok = arith.xori %n, %t : i1
    scf.if %ok {
      layout.store %id, %s, @quic_stream::@id : i64, !llvm.ptr
      layout.store %flags, %s, @quic_stream::@flags : i64, !llvm.ptr
      layout.store %scap, %s, @quic_stream::@scap : i64, !llvm.ptr
      layout.store %smax, %s, @quic_stream::@s_max : i64, !llvm.ptr
      layout.store %m1, %s, @quic_stream::@blocked_at : i64, !llvm.ptr
      layout.store %rwin, %s, @quic_stream::@rcap : i64, !llvm.ptr
      layout.store %m1, %s, @quic_stream::@final_size : i64, !llvm.ptr
      layout.store %rmax, %s, @quic_stream::@r_max : i64, !llvm.ptr
    }
    return %s : !llvm.ptr
  }

  func.func @quic_st_free(%s: !llvm.ptr) {
    %a = layout.load %s, @quic_stream::@sring : !llvm.ptr -> !llvm.ptr
    %b = layout.load %s, @quic_stream::@s_acked : !llvm.ptr -> !llvm.ptr
    %c = layout.load %s, @quic_stream::@s_retx : !llvm.ptr -> !llvm.ptr
    %d = layout.load %s, @quic_stream::@rring : !llvm.ptr -> !llvm.ptr
    %e = layout.load %s, @quic_stream::@r_set : !llvm.ptr -> !llvm.ptr
    func.call @free_if(%a) : (!llvm.ptr) -> ()
    func.call @rt_free(%b) : (!llvm.ptr) -> ()
    func.call @rt_free(%c) : (!llvm.ptr) -> ()
    func.call @free_if(%d) : (!llvm.ptr) -> ()
    func.call @rt_free(%e) : (!llvm.ptr) -> ()
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    return
  }

  //===-- send side --------------------------------------------------------===//

  // Allocates the send ring and its range sets on first use.
  func.func private @send_ready(%s: !llvm.ptr) -> i1 {
    %buf = layout.load %s, @quic_stream::@sring : !llvm.ptr -> !llvm.ptr
    %have_z = llvm.mlir.zero : !llvm.ptr
    %have = llvm.icmp "eq" %buf, %have_z : !llvm.ptr
    %t = arith.constant true
    %ready = arith.xori %have, %t : i1
    %r = scf.if %ready -> (i1) {
      scf.yield %t : i1
    } else {
      %scap = layout.load %s, @quic_stream::@scap : !llvm.ptr -> i64
      %ring = llvm.call @alloc(%scap) : (i64) -> !llvm.ptr
      %c2048 = arith.constant 2048 : i64
      %c256 = arith.constant 256 : i64
      %fail = layout.constant @RT_FAIL
      %merge = layout.constant @RT_MERGE
      %acked = func.call @rt_new(%c2048, %fail) : (i64, i64) -> !llvm.ptr
      %retx = func.call @rt_new(%c256, %merge) : (i64, i64) -> !llvm.ptr
      %n1_z = llvm.mlir.zero : !llvm.ptr
      %n1 = llvm.icmp "eq" %ring, %n1_z : !llvm.ptr
      %n2_z = llvm.mlir.zero : !llvm.ptr
      %n2 = llvm.icmp "eq" %acked, %n2_z : !llvm.ptr
      %n3_z = llvm.mlir.zero : !llvm.ptr
      %n3 = llvm.icmp "eq" %retx, %n3_z : !llvm.ptr
      %n12 = arith.ori %n1, %n2 : i1
      %bad = arith.ori %n12, %n3 : i1
      scf.if %bad {
        func.call @free_if(%ring) : (!llvm.ptr) -> ()
        func.call @rt_free(%acked) : (!llvm.ptr) -> ()
        func.call @rt_free(%retx) : (!llvm.ptr) -> ()
      } else {
        layout.store %ring, %s, @quic_stream::@sring : !llvm.ptr, !llvm.ptr
        layout.store %acked, %s, @quic_stream::@s_acked : !llvm.ptr, !llvm.ptr
        layout.store %retx, %s, @quic_stream::@s_retx : !llvm.ptr, !llvm.ptr
      }
      %good = arith.xori %bad, %t : i1
      scf.yield %good : i1
    }
    return %r : i1
  }

  func.func @quic_st_write(%s: !llvm.ptr, %data: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %zero = arith.cmpi sle, %len, %c0 : i64
    cf.cond_br %zero, ^none, ^go
  ^none:
    return %c0 : i64
  ^go:
    %ok = func.call @send_ready(%s) : (!llvm.ptr) -> i1
    cf.cond_br %ok, ^copy, ^oom
  ^oom:
    return %enomem : i64
  ^copy:
    %ring = layout.load %s, @quic_stream::@sring : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %s, @quic_stream::@scap : !llvm.ptr -> i64
    %base = layout.load %s, @quic_stream::@s_base : !llvm.ptr -> i64
    %end = layout.load %s, @quic_stream::@s_end : !llvm.ptr -> i64
    %held = arith.subi %end, %base : i64
    %room = arith.subi %cap, %held : i64
    %n = arith.minsi %room, %len : i64
    %t = arith.constant true
    func.call @ring_copy(%ring, %cap, %end, %data, %n, %t) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i1) -> ()
    %e2 = arith.addi %end, %n : i64
    layout.store %e2, %s, @quic_stream::@s_end : i64, !llvm.ptr
    return %n : i64
  }

  func.func @quic_st_write_span(%s: !llvm.ptr, %ptrp: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %ok = func.call @send_ready(%s) : (!llvm.ptr) -> i1
    cf.cond_br %ok, ^span, ^oom
  ^oom:
    return %enomem : i64
  ^span:
    %ring = layout.load %s, @quic_stream::@sring : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %s, @quic_stream::@scap : !llvm.ptr -> i64
    %base = layout.load %s, @quic_stream::@s_base : !llvm.ptr -> i64
    %end = layout.load %s, @quic_stream::@s_end : !llvm.ptr -> i64
    %held = arith.subi %end, %base : i64
    %room = arith.subi %cap, %held : i64
    %mask = arith.subi %cap, %c1 : i64
    %pos = arith.andi %end, %mask : i64
    %tail = arith.subi %cap, %pos : i64
    %n = arith.minsi %room, %tail : i64
    %p = llvm.getelementptr %ring[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %p, %ptrp : !llvm.ptr, !llvm.ptr
    return %n : i64
  }

  func.func @quic_st_commit(%s: !llvm.ptr, %n: i64) {
    %end = layout.load %s, @quic_stream::@s_end : !llvm.ptr -> i64
    %e2 = arith.addi %end, %n : i64
    layout.store %e2, %s, @quic_stream::@s_end : i64, !llvm.ptr
    return
  }

  func.func @quic_st_finish(%s: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    layout.store %c1, %s, @quic_stream::@s_finished : i64, !llvm.ptr
    return
  }

  func.func @quic_st_take(%s: !llvm.ptr, %maxlen: i64, %credit: i64, %offp: !llvm.ptr, %lenp: !llvm.ptr, %finp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    llvm.store %c0, %finp : i64, !llvm.ptr
    llvm.store %c0, %lenp : i64, !llvm.ptr
    %ring = layout.load %s, @quic_stream::@sring : !llvm.ptr -> !llvm.ptr
    %noring_z = llvm.mlir.zero : !llvm.ptr
    %noring = llvm.icmp "eq" %ring, %noring_z : !llvm.ptr
    %fin = layout.load %s, @quic_stream::@s_finished : !llvm.ptr -> i64
    %finst = layout.load %s, @quic_stream::@fin_state : !llvm.ptr -> i64
    %end = layout.load %s, @quic_stream::@s_end : !llvm.ptr -> i64
    %next = layout.load %s, @quic_stream::@s_next : !llvm.ptr -> i64
    %fin_on = arith.cmpi ne, %fin, %c0 : i64
    %fin_unsent = arith.cmpi eq, %finst, %c0 : i64
    %fin_due = arith.andi %fin_on, %fin_unsent : i1
    %nomax = arith.cmpi sle, %maxlen, %c0 : i64
    cf.cond_br %nomax, ^nothing, ^retx_check
  ^retx_check:
    cf.cond_br %noring, ^fin_only, ^retx
  ^retx:
    %rs = layout.load %s, @quic_stream::@s_retx : !llvm.ptr -> !llvm.ptr
    %base = layout.load %s, @quic_stream::@s_base : !llvm.ptr -> i64
    func.call @rt_drop_below(%rs, %base) : (!llvm.ptr, i64) -> ()
    %nr = func.call @rt_count(%rs) : (!llvm.ptr) -> i64
    %have = arith.cmpi sgt, %nr, %c0 : i64
    cf.cond_br %have, ^resend, ^new
  ^resend:
    %lo = func.call @rt_lo(%rs, %c0) : (!llvm.ptr, i64) -> i64
    %hi = func.call @rt_hi(%rs, %c0) : (!llvm.ptr, i64) -> i64
    %span = arith.subi %hi, %lo : i64
    %n = arith.minsi %span, %maxlen : i64
    %cut = arith.addi %lo, %n : i64
    %rr = func.call @rt_remove(%rs, %lo, %cut) : (!llvm.ptr, i64, i64) -> i64
    llvm.store %lo, %offp : i64, !llvm.ptr
    llvm.store %n, %lenp : i64, !llvm.ptr
    return %c1 : i64
  ^new:
    %smax = layout.load %s, @quic_stream::@s_max : !llvm.ptr -> i64
    %lim0 = arith.minsi %end, %smax : i64
    %avail0 = arith.subi %lim0, %next : i64
    %avail1 = arith.maxsi %avail0, %c0 : i64
    %cr = arith.maxsi %credit, %c0 : i64
    %avail2 = arith.minsi %avail1, %cr : i64
    %take = arith.minsi %avail2, %maxlen : i64
    %reach = arith.addi %next, %take : i64
    %at_end = arith.cmpi eq, %reach, %end : i64
    %sendfin = arith.andi %fin_due, %at_end : i1
    %some = arith.cmpi sgt, %take, %c0 : i64
    %any = arith.ori %some, %sendfin : i1
    cf.cond_br %any, ^emit, ^nothing
  ^emit:
    llvm.store %next, %offp : i64, !llvm.ptr
    llvm.store %take, %lenp : i64, !llvm.ptr
    layout.store %reach, %s, @quic_stream::@s_next : i64, !llvm.ptr
    scf.if %sendfin {
      llvm.store %c1, %finp : i64, !llvm.ptr
      layout.store %c1, %s, @quic_stream::@fin_state : i64, !llvm.ptr
    }
    return %c2 : i64
  ^fin_only:
    // Nothing was ever written: only an empty FIN can be due.
    cf.cond_br %fin_due, ^emit_fin, ^nothing
  ^emit_fin:
    llvm.store %end, %offp : i64, !llvm.ptr
    llvm.store %c1, %finp : i64, !llvm.ptr
    layout.store %c1, %s, @quic_stream::@fin_state : i64, !llvm.ptr
    return %c2 : i64
  ^nothing:
    return %c0 : i64
  }

  func.func @quic_st_copy(%s: !llvm.ptr, %off: i64, %len: i64, %dst: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %some = arith.cmpi sgt, %len, %c0 : i64
    scf.if %some {
      %ring = layout.load %s, @quic_stream::@sring : !llvm.ptr -> !llvm.ptr
      %cap = layout.load %s, @quic_stream::@scap : !llvm.ptr -> i64
      %f = arith.constant false
      func.call @ring_copy(%ring, %cap, %off, %dst, %len, %f) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i1) -> ()
    }
    return
  }

  func.func @quic_st_on_ack(%s: !llvm.ptr, %off: i64, %len: i64, %fin: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %m1 = arith.constant -1 : i64
    %hasfin = arith.cmpi ne, %fin, %c0 : i64
    scf.if %hasfin {
      layout.store %c2, %s, @quic_stream::@fin_state : i64, !llvm.ptr
    }
    %ring = layout.load %s, @quic_stream::@sring : !llvm.ptr -> !llvm.ptr
    %noring_z = llvm.mlir.zero : !llvm.ptr
    %noring = llvm.icmp "eq" %ring, %noring_z : !llvm.ptr
    %empty = arith.cmpi sle, %len, %c0 : i64
    %skip = arith.ori %noring, %empty : i1
    cf.cond_br %skip, ^done, ^track
  ^done:
    return %c0 : i64
  ^track:
    %acked = layout.load %s, @quic_stream::@s_acked : !llvm.ptr -> !llvm.ptr
    %retx = layout.load %s, @quic_stream::@s_retx : !llvm.ptr -> !llvm.ptr
    %base = layout.load %s, @quic_stream::@s_base : !llvm.ptr -> i64
    %end = arith.addi %off, %len : i64
    %lo = arith.maxsi %off, %base : i64
    %r = func.call @rt_add(%acked, %lo, %end) : (!llvm.ptr, i64, i64) -> i64
    %bad = arith.cmpi slt, %r, %c0 : i64
    cf.cond_br %bad, ^fail, ^advance
  ^fail:
    return %m1 : i64
  ^advance:
    %r2 = func.call @rt_remove(%retx, %off, %end) : (!llvm.ptr, i64, i64) -> i64
    %nb = func.call @rt_end_from(%acked, %base) : (!llvm.ptr, i64) -> i64
    %moved = arith.cmpi sgt, %nb, %base : i64
    scf.if %moved {
      layout.store %nb, %s, @quic_stream::@s_base : i64, !llvm.ptr
      func.call @rt_drop_below(%acked, %nb) : (!llvm.ptr, i64) -> ()
      %want = layout.load %s, @quic_stream::@want_writable : !llvm.ptr -> i64
      %w = arith.cmpi ne, %want, %c0 : i64
      scf.if %w {
        %c2b = arith.constant 2 : i64
        %ly1 = layout.load %s, @quic_stream::@events : !llvm.ptr -> i64
        %ly2 = arith.ori %ly1, %c2b : i64
        layout.store %ly2, %s, @quic_stream::@events : i64, !llvm.ptr
        layout.store %c0, %s, @quic_stream::@want_writable : i64, !llvm.ptr
      }
    }
    return %c0 : i64
  }

  func.func @quic_st_on_lost(%s: !llvm.ptr, %off: i64, %len: i64, %fin: i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %hasfin = arith.cmpi ne, %fin, %c0 : i64
    %finst = layout.load %s, @quic_stream::@fin_state : !llvm.ptr -> i64
    %notacked = arith.cmpi ne, %finst, %c2 : i64
    %refin = arith.andi %hasfin, %notacked : i1
    scf.if %refin {
      layout.store %c0, %s, @quic_stream::@fin_state : i64, !llvm.ptr
    }
    %ring = layout.load %s, @quic_stream::@sring : !llvm.ptr -> !llvm.ptr
    %noring_z = llvm.mlir.zero : !llvm.ptr
    %noring = llvm.icmp "eq" %ring, %noring_z : !llvm.ptr
    %empty = arith.cmpi sle, %len, %c0 : i64
    %skip = arith.ori %noring, %empty : i1
    %t = arith.constant true
    %go = arith.xori %skip, %t : i1
    scf.if %go {
      %base = layout.load %s, @quic_stream::@s_base : !llvm.ptr -> i64
      %acked = layout.load %s, @quic_stream::@s_acked : !llvm.ptr -> !llvm.ptr
      %retx = layout.load %s, @quic_stream::@s_retx : !llvm.ptr -> !llvm.ptr
      %end = arith.addi %off, %len : i64
      %lo = arith.maxsi %off, %base : i64
      %done = func.call @rt_covers(%acked, %lo, %end) : (!llvm.ptr, i64, i64) -> i1
      %need = arith.xori %done, %t : i1
      scf.if %need {
        %r = func.call @rt_add(%retx, %lo, %end) : (!llvm.ptr, i64, i64) -> i64
      }
    }
    return
  }

  func.func @quic_st_rewind(%s: !llvm.ptr, %smax: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m1 = arith.constant -1 : i64
    %top = arith.constant 9223372036854775807 : i64
    %base = layout.load %s, @quic_stream::@s_base : !llvm.ptr -> i64
    %next = layout.load %s, @quic_stream::@s_next : !llvm.ptr -> i64
    %back = arith.subi %next, %base : i64
    layout.store %base, %s, @quic_stream::@s_next : i64, !llvm.ptr
    layout.store %smax, %s, @quic_stream::@s_max : i64, !llvm.ptr
    layout.store %m1, %s, @quic_stream::@blocked_at : i64, !llvm.ptr
    %retx = layout.load %s, @quic_stream::@s_retx : !llvm.ptr -> !llvm.ptr
    %nr_z = llvm.mlir.zero : !llvm.ptr
    %nr = llvm.icmp "eq" %retx, %nr_z : !llvm.ptr
    %t = arith.constant true
    %hr = arith.xori %nr, %t : i1
    scf.if %hr {
      func.call @rt_drop_below(%retx, %top) : (!llvm.ptr, i64) -> ()
    }
    // A FIN or RESET_STREAM in flight goes out again.
    %fs = layout.load %s, @quic_stream::@fin_state : !llvm.ptr -> i64
    %finfl = arith.cmpi eq, %fs, %c1 : i64
    scf.if %finfl {
      layout.store %c0, %s, @quic_stream::@fin_state : i64, !llvm.ptr
    }
    %rs = layout.load %s, @quic_stream::@reset_state : !llvm.ptr -> i64
    %rsfl = arith.cmpi eq, %rs, %c2 : i64
    scf.if %rsfl {
      layout.store %c1, %s, @quic_stream::@reset_state : i64, !llvm.ptr
    }
    return %back : i64
  }

  func.func @quic_st_blocked(%s: !llvm.ptr) -> i1 {
    %end = layout.load %s, @quic_stream::@s_end : !llvm.ptr -> i64
    %next = layout.load %s, @quic_stream::@s_next : !llvm.ptr -> i64
    %smax = layout.load %s, @quic_stream::@s_max : !llvm.ptr -> i64
    %more = arith.cmpi slt, %next, %end : i64
    %at = arith.cmpi sge, %next, %smax : i64
    %b = arith.andi %more, %at : i1
    return %b : i1
  }

  func.func @quic_st_send_done(%s: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %canb = func.call @flag(%s, %c1) : (!llvm.ptr, i64) -> i1
    %t = arith.constant true
    %cannot = arith.xori %canb, %t : i1
    %fin = layout.load %s, @quic_stream::@s_finished : !llvm.ptr -> i64
    %finst = layout.load %s, @quic_stream::@fin_state : !llvm.ptr -> i64
    %base = layout.load %s, @quic_stream::@s_base : !llvm.ptr -> i64
    %end = layout.load %s, @quic_stream::@s_end : !llvm.ptr -> i64
    %rst = layout.load %s, @quic_stream::@reset_state : !llvm.ptr -> i64
    %f1 = arith.cmpi ne, %fin, %c0 : i64
    %f2 = arith.cmpi eq, %finst, %c2 : i64
    %f3 = arith.cmpi eq, %base, %end : i64
    %f12 = arith.andi %f1, %f2 : i1
    %finished = arith.andi %f12, %f3 : i1
    %reset = arith.cmpi eq, %rst, %c3 : i64
    %a = arith.ori %cannot, %finished : i1
    %r = arith.ori %a, %reset : i1
    return %r : i1
  }

  //===-- receive side -----------------------------------------------------===//

  func.func private @recv_ready(%s: !llvm.ptr) -> i1 {
    %t = arith.constant true
    %buf = layout.load %s, @quic_stream::@rring : !llvm.ptr -> !llvm.ptr
    %n_z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %buf, %n_z : !llvm.ptr
    %r = scf.if %n -> (i1) {
      %cap = layout.load %s, @quic_stream::@rcap : !llvm.ptr -> i64
      %ring = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
      %c1024 = arith.constant 1024 : i64
      %fail = layout.constant @RT_FAIL
      %set = func.call @rt_new(%c1024, %fail) : (i64, i64) -> !llvm.ptr
      %n1_z = llvm.mlir.zero : !llvm.ptr
      %n1 = llvm.icmp "eq" %ring, %n1_z : !llvm.ptr
      %n2_z = llvm.mlir.zero : !llvm.ptr
      %n2 = llvm.icmp "eq" %set, %n2_z : !llvm.ptr
      %bad = arith.ori %n1, %n2 : i1
      scf.if %bad {
        func.call @free_if(%ring) : (!llvm.ptr) -> ()
        func.call @rt_free(%set) : (!llvm.ptr) -> ()
      } else {
        layout.store %ring, %s, @quic_stream::@rring : !llvm.ptr, !llvm.ptr
        layout.store %set, %s, @quic_stream::@r_set : !llvm.ptr, !llvm.ptr
      }
      %good = arith.xori %bad, %t : i1
      scf.yield %good : i1
    } else {
      scf.yield %t : i1
    }
    return %r : i1
  }

  // Final-size bookkeeping shared by STREAM frames and RESET_STREAM:
  // false on a final size error.
  func.func private @final_ok(%s: !llvm.ptr, %end: i64, %fin: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    %final = layout.load %s, @quic_stream::@final_size : !llvm.ptr -> i64
    %high = layout.load %s, @quic_stream::@r_highest : !llvm.ptr -> i64
    %known = arith.cmpi sge, %final, %c0 : i64
    %r = scf.if %known -> (i1) {
      %over = arith.cmpi sgt, %end, %final : i64
      %ne = arith.cmpi ne, %end, %final : i64
      %finbad = arith.andi %fin, %ne : i1
      %bad = arith.ori %over, %finbad : i1
      %t = arith.constant true
      %ok = arith.xori %bad, %t : i1
      scf.yield %ok : i1
    } else {
      %below = arith.cmpi slt, %end, %high : i64
      %bad = arith.andi %fin, %below : i1
      %t = arith.constant true
      %ok = arith.xori %bad, %t : i1
      scf.if %fin {
        scf.if %ok {
          layout.store %end, %s, @quic_stream::@final_size : i64, !llvm.ptr
        }
      }
      scf.yield %ok : i1
    }
    return %r : i1
  }

  // Raises r_highest to end; returns the growth.
  func.func private @raise_high(%s: !llvm.ptr, %end: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %high = layout.load %s, @quic_stream::@r_highest : !llvm.ptr -> i64
    %up = arith.cmpi sgt, %end, %high : i64
    %g = arith.subi %end, %high : i64
    %grow = arith.select %up, %g, %c0 : i64
    %nh = arith.maxsi %end, %high : i64
    layout.store %nh, %s, @quic_stream::@r_highest : i64, !llvm.ptr
    return %grow : i64
  }

  func.func @quic_st_recv(%s: !llvm.ptr, %off: i64, %data: !llvm.ptr, %len: i64, %fin: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %eflow = arith.constant -1 : i64
    %efinal = arith.constant -2 : i64
    %ecrypto = arith.constant -3 : i64
    %enomem = arith.constant -4 : i64
    %end = arith.addi %off, %len : i64
    %isfin = arith.cmpi ne, %fin, %c0 : i64
    %crypto = func.call @flag(%s, %c4) : (!llvm.ptr, i64) -> i1
    %rd = layout.load %s, @quic_stream::@r_read : !llvm.ptr -> i64
    %cap = layout.load %s, @quic_stream::@rcap : !llvm.ptr -> i64
    %rmax = layout.load %s, @quic_stream::@r_max : !llvm.ptr -> i64
    cf.cond_br %crypto, ^climit, ^slimit
  ^climit:
    %cl = arith.addi %rd, %cap : i64
    %cover = arith.cmpi sgt, %end, %cl : i64
    cf.cond_br %cover, ^ecrypto, ^store
  ^ecrypto:
    return %ecrypto : i64
  ^slimit:
    %fok = func.call @final_ok(%s, %end, %isfin) : (!llvm.ptr, i64, i1) -> i1
    cf.cond_br %fok, ^flow, ^efinal
  ^efinal:
    return %efinal : i64
  ^flow:
    %over = arith.cmpi sgt, %end, %rmax : i64
    cf.cond_br %over, ^eflow, ^store
  ^eflow:
    return %eflow : i64
  ^store:
    %grow = func.call @raise_high(%s, %end) : (!llvm.ptr, i64) -> i64
    %rst = layout.load %s, @quic_stream::@reset_rcvd : !llvm.ptr -> i64
    %stop = layout.load %s, @quic_stream::@stop_state : !llvm.ptr -> i64
    %rs0 = arith.cmpi ne, %rst, %c0 : i64
    %stopped = arith.cmpi ne, %stop, %c0 : i64
    %wasreset = arith.ori %rs0, %stopped : i1
    %lo = arith.maxsi %off, %rd : i64
    %n = arith.subi %end, %lo : i64
    %nothing = arith.cmpi sle, %n, %c0 : i64
    %skip = arith.ori %wasreset, %nothing : i1
    cf.cond_br %skip, ^events, ^alloc
  ^alloc:
    %ok = func.call @recv_ready(%s) : (!llvm.ptr) -> i1
    cf.cond_br %ok, ^copy, ^oom
  ^oom:
    return %enomem : i64
  ^copy:
    %ring = layout.load %s, @quic_stream::@rring : !llvm.ptr -> !llvm.ptr
    %set = layout.load %s, @quic_stream::@r_set : !llvm.ptr -> !llvm.ptr
    %skipb = arith.subi %lo, %off : i64
    %src = llvm.getelementptr %data[%skipb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.constant true
    func.call @ring_copy(%ring, %cap, %lo, %src, %n, %t) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i1) -> ()
    %ar = func.call @rt_add(%set, %lo, %end) : (!llvm.ptr, i64, i64) -> i64
    %abad = arith.cmpi slt, %ar, %c0 : i64
    cf.cond_br %abad, ^oom, ^events
  ^events:
    %rdbl0 = func.call @quic_st_readable(%s) : (!llvm.ptr) -> i1
    %t2 = arith.constant true
    %live = arith.xori %stopped, %t2 : i1
    %rdbl = arith.andi %rdbl0, %live : i1
    scf.if %rdbl {
      %ly3 = layout.load %s, @quic_stream::@events : !llvm.ptr -> i64
      %ly4 = arith.ori %ly3, %c1 : i64
      layout.store %ly4, %s, @quic_stream::@events : i64, !llvm.ptr
    }
    return %grow : i64
  }

  func.func @quic_st_on_reset(%s: !llvm.ptr, %code: i64, %final: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %efinal = arith.constant -2 : i64
    %t = arith.constant true
    %ok = func.call @final_ok(%s, %final, %t) : (!llvm.ptr, i64, i1) -> i1
    cf.cond_br %ok, ^reset, ^bad
  ^bad:
    return %efinal : i64
  ^reset:
    %grow = func.call @raise_high(%s, %final) : (!llvm.ptr, i64) -> i64
    %rst = layout.load %s, @quic_stream::@reset_rcvd : !llvm.ptr -> i64
    %first = arith.cmpi eq, %rst, %c0 : i64
    scf.if %first {
      layout.store %c1, %s, @quic_stream::@reset_rcvd : i64, !llvm.ptr
      layout.store %code, %s, @quic_stream::@reset_rcvd_code : i64, !llvm.ptr
      %ly5 = layout.load %s, @quic_stream::@events : !llvm.ptr -> i64
      %ly6 = arith.ori %ly5, %c1 : i64
      layout.store %ly6, %s, @quic_stream::@events : i64, !llvm.ptr
    }
    return %grow : i64
  }

  func.func @quic_st_readable(%s: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %rst = layout.load %s, @quic_stream::@reset_rcvd : !llvm.ptr -> i64
    %unrep = arith.cmpi eq, %rst, %c1 : i64
    %rd = layout.load %s, @quic_stream::@r_read : !llvm.ptr -> i64
    %final = layout.load %s, @quic_stream::@final_size : !llvm.ptr -> i64
    %finread = layout.load %s, @quic_stream::@fin_consumed : !llvm.ptr -> i64
    %set = layout.load %s, @quic_stream::@r_set : !llvm.ptr -> !llvm.ptr
    %noset_z = llvm.mlir.zero : !llvm.ptr
    %noset = llvm.icmp "eq" %set, %noset_z : !llvm.ptr
    %data = scf.if %noset -> (i1) {
      %f = arith.constant false
      scf.yield %f : i1
    } else {
      %e = func.call @rt_end_from(%set, %rd) : (!llvm.ptr, i64) -> i64
      %d = arith.cmpi sgt, %e, %rd : i64
      scf.yield %d : i1
    }
    %atfin = arith.cmpi eq, %final, %rd : i64
    %notread = arith.cmpi eq, %finread, %c0 : i64
    %fin = arith.andi %atfin, %notread : i1
    %a = arith.ori %unrep, %data : i1
    %r = arith.ori %a, %fin : i1
    return %r : i1
  }

  func.func @quic_st_read(%s: !llvm.ptr, %buf: !llvm.ptr, %cap: i64, %finp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %ereset = arith.constant -104 : i64
    llvm.store %c0, %finp : i64, !llvm.ptr
    %rst = layout.load %s, @quic_stream::@reset_rcvd : !llvm.ptr -> i64
    %isreset = arith.cmpi ne, %rst, %c0 : i64
    cf.cond_br %isreset, ^reset, ^data
  ^reset:
    layout.store %c2, %s, @quic_stream::@reset_rcvd : i64, !llvm.ptr
    return %ereset : i64
  ^data:
    %rd = layout.load %s, @quic_stream::@r_read : !llvm.ptr -> i64
    %set = layout.load %s, @quic_stream::@r_set : !llvm.ptr -> !llvm.ptr
    %noset_z = llvm.mlir.zero : !llvm.ptr
    %noset = llvm.icmp "eq" %set, %noset_z : !llvm.ptr
    %avail_end = scf.if %noset -> (i64) {
      scf.yield %rd : i64
    } else {
      %e = func.call @rt_end_from(%set, %rd) : (!llvm.ptr, i64) -> i64
      scf.yield %e : i64
    }
    %avail = arith.subi %avail_end, %rd : i64
    %n = arith.minsi %avail, %cap : i64
    %some = arith.cmpi sgt, %n, %c0 : i64
    %nrd = arith.addi %rd, %n : i64
    scf.if %some {
      %ring = layout.load %s, @quic_stream::@rring : !llvm.ptr -> !llvm.ptr
      %rcap = layout.load %s, @quic_stream::@rcap : !llvm.ptr -> i64
      %f = arith.constant false
      func.call @ring_copy(%ring, %rcap, %rd, %buf, %n, %f) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i1) -> ()
      layout.store %nrd, %s, @quic_stream::@r_read : i64, !llvm.ptr
      func.call @rt_drop_below(%set, %nrd) : (!llvm.ptr, i64) -> ()
    }
    %final = layout.load %s, @quic_stream::@final_size : !llvm.ptr -> i64
    %atfin = arith.cmpi eq, %final, %nrd : i64
    scf.if %atfin {
      layout.store %c1, %s, @quic_stream::@fin_consumed : i64, !llvm.ptr
      llvm.store %c1, %finp : i64, !llvm.ptr
    }
    // Window update (§4.2): once less than half the window is left.
    %crypto = func.call @flag(%s, %c4) : (!llvm.ptr, i64) -> i1
    %known = arith.cmpi sge, %final, %c0 : i64
    %noupd = arith.ori %crypto, %known : i1
    %t = arith.constant true
    %upd = arith.xori %noupd, %t : i1
    scf.if %upd {
      %rmax = layout.load %s, @quic_stream::@r_max : !llvm.ptr -> i64
      %win = layout.load %s, @quic_stream::@rcap : !llvm.ptr -> i64
      %left = arith.subi %rmax, %nrd : i64
      %half = arith.shrui %win, %c1 : i64
      %low = arith.cmpi slt, %left, %half : i64
      scf.if %low {
        %nm = arith.addi %nrd, %win : i64
        layout.store %nm, %s, @quic_stream::@r_max : i64, !llvm.ptr
        layout.store %c1, %s, @quic_stream::@msd_pending : i64, !llvm.ptr
      }
    }
    return %n : i64
  }

  func.func @quic_st_recv_done(%s: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %canr = func.call @flag(%s, %c2) : (!llvm.ptr, i64) -> i1
    %t = arith.constant true
    %cannot = arith.xori %canr, %t : i1
    %rst = layout.load %s, @quic_stream::@reset_rcvd : !llvm.ptr -> i64
    %fr = layout.load %s, @quic_stream::@fin_consumed : !llvm.ptr -> i64
    %reported = arith.cmpi eq, %rst, %c2 : i64
    %finread = arith.cmpi ne, %fr, %c0 : i64
    %stop = layout.load %s, @quic_stream::@stop_state : !llvm.ptr -> i64
    %stopped = arith.cmpi ne, %stop, %c0 : i64
    %a = arith.ori %cannot, %reported : i1
    %b = arith.ori %a, %stopped : i1
    %r = arith.ori %b, %finread : i1
    return %r : i1
  }
}
