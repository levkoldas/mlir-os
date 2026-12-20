// QUIC connection frames (net/quic/conn_frames.mlir): DATAGRAM queues,
// the stream table and sent frames acknowledged or lost.
//
// Streams (§2-4): up to 256 open streams (net/quic/stream.mlir) in a tiny
// map from stream id (lib/container/tinymap.mlir: the ids scanned four at
// a time while there are at most TM_SCAN streams, a Swiss index beyond;
// test_tinymap_bench).  Peer-initiated streams open implicitly up to the
// referenced one (§3.2), limited by the MAX_STREAMS we advertise; each
// stream the peer finishes raises that limit by one.  A stream is freed
// once both halves are over.  Connection flow control (§4.1): received
// data counts by the highest offset of every stream; consumed data is what
// the application read plus everything a reset or stopped stream discarded
// (qc_stream_consumed), and a MAX_DATA update is sent when less than half
// the window is left; sending is limited by the peer's MAX_DATA
// (DATA_BLOCKED once per limit).
//
// DATAGRAM (RFC 9221): with quic_ep_set_datagram the endpoint advertises
// max_datagram_frame_size and accepts DATAGRAM frames (0x30, 0x31) up to
// that size in 0-RTT and 1-RTT packets; larger frames, or any frame when
// it advertised nothing, are a PROTOCOL_VIOLATION (§3).  Received payloads
// wait in a bounded queue (8, the oldest dropped) for
// quic_conn_datagram_recv; quic_conn_datagram_send queues payloads (8 at
// most) that go out as 0x31 frames in 1-RTT packets.  Those packets are
// ack-eliciting and count in flight under congestion control and pacing;
// DATAGRAM frames are never recorded for retransmission (§5.2).
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @tm_len(!llvm.ptr) -> i64
  llvm.func @tm_val(!llvm.ptr, i64) -> i64
  llvm.func @tm_get(!llvm.ptr, i64, i64) -> i64
  llvm.func @tm_put(!llvm.ptr, i64, i64) -> i64
  func.func private @quic_st_new(i64, i64, i64, i64, i64, i64) -> !llvm.ptr
  func.func private @quic_st_on_ack(!llvm.ptr, i64, i64, i64) -> i64
  func.func private @quic_st_on_lost(!llvm.ptr, i64, i64, i64)
  func.func private @quic_st_recv_done(!llvm.ptr) -> i1
  func.func private @quic_st_free(!llvm.ptr)
  func.func private @qc_pmtu_acked(!llvm.ptr, i64)
  func.func private @quic_ep_count(!llvm.ptr, i64)
  func.func private @qc_pmtu_lost(!llvm.ptr, i64)
  func.func private @qc_free_if(!llvm.ptr)
  func.func private @qc_space(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @qc_fail(!llvm.ptr, i64, i64)
  func.func private @qc_our_slot(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @qc_queue_retire(!llvm.ptr, i64) -> i1

  //===-- DATAGRAM queues (RFC 9221 §5) ------------------------------------===//
  // Two rings of 8 heap copies (@quic_dgq): received payloads for
  // quic_conn_datagram_recv (the oldest is dropped when a ninth arrives,
  // §5.3 lets a receiver drop) and payloads quic_conn_datagram_send queued
  // for the next 1-RTT packets.  O(len) per datagram.

  // The connection's queues, allocated on first use: q | null.
  func.func @qc_dgq(%c: !llvm.ptr) -> !llvm.ptr {
    %q0 = layout.load %c, @quic_conn::@dgq : !llvm.ptr -> !llvm.ptr
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %q0, %none_z : !llvm.ptr
    %q = scf.if %none -> (!llvm.ptr) {
      %sz = layout.size @quic_dgq
      %n = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
      layout.store %n, %c, @quic_conn::@dgq : !llvm.ptr, !llvm.ptr
      scf.yield %n : !llvm.ptr
    } else {
      scf.yield %q0 : !llvm.ptr
    }
    return %q : !llvm.ptr
  }

  // A received DATAGRAM payload into the receive ring (dropped when there
  // is no memory).
  func.func @qc_dgram_rx(%c: !llvm.ptr, %data: !llvm.ptr, %len: i64) {
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n0 = layout.load %c, @quic_conn::@dgrams_rcvd : !llvm.ptr -> i64
    %n1 = arith.addi %n0, %c1 : i64
    layout.store %n1, %c, @quic_conn::@dgrams_rcvd : i64, !llvm.ptr
    %q = func.call @qc_dgq(%c) : (!llvm.ptr) -> !llvm.ptr
    %sz = arith.maxsi %len, %c1 : i64
    %copy = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
    %qn = llvm.icmp "eq" %q, %null : !llvm.ptr
    %cn = llvm.icmp "eq" %copy, %null : !llvm.ptr
    %fail = arith.ori %qn, %cn : i1
    cf.cond_br %fail, ^drop, ^room
  ^drop:
    func.call @qc_free_if(%copy) : (!llvm.ptr) -> ()
    func.call @dgram_dropped(%c) : (!llvm.ptr) -> ()
    return
  ^room:
    %m = llvm.call @memcpy(%copy, %data, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %head = layout.load %q, @quic_dgq::@rx_head : !llvm.ptr -> i64
    %cnt = layout.load %q, @quic_dgq::@rx_count : !llvm.ptr -> i64
    %full = arith.cmpi sge, %cnt, %c8 : i64
    scf.if %full {
      // Drop the oldest.
      %old = layout.load %q, @quic_dgq::@rx[%head] : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%old) : (!llvm.ptr) -> ()
      layout.store %null, %q, @quic_dgq::@rx[%head] : !llvm.ptr, !llvm.ptr
      %h1 = arith.addi %head, %c1 : i64
      %h2 = arith.andi %h1, %c7 : i64
      layout.store %h2, %q, @quic_dgq::@rx_head : i64, !llvm.ptr
      %k = arith.subi %cnt, %c1 : i64
      layout.store %k, %q, @quic_dgq::@rx_count : i64, !llvm.ptr
      func.call @dgram_dropped(%c) : (!llvm.ptr) -> ()
    }
    %head2 = layout.load %q, @quic_dgq::@rx_head : !llvm.ptr -> i64
    %cnt2 = layout.load %q, @quic_dgq::@rx_count : !llvm.ptr -> i64
    %at0 = arith.addi %head2, %cnt2 : i64
    %at = arith.andi %at0, %c7 : i64
    layout.store %copy, %q, @quic_dgq::@rx[%at] : !llvm.ptr, !llvm.ptr
    layout.store %len, %q, @quic_dgq::@rx_len[%at] : i64, !llvm.ptr
    %cnt3 = arith.addi %cnt2, %c1 : i64
    layout.store %cnt3, %q, @quic_dgq::@rx_count : i64, !llvm.ptr
    return
  }

  func.func private @dgram_dropped(%c: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %d0 = layout.load %c, @quic_conn::@dgrams_dropped : !llvm.ptr -> i64
    %d1 = arith.addi %d0, %c1 : i64
    layout.store %d1, %c, @quic_conn::@dgrams_dropped : i64, !llvm.ptr
    return
  }

  //===-- stream table -----------------------------------------------------===//

  // The stream table is a tiny map (lib/container/tinymap.mlir) from
  // stream id to stream: a vector scan of the ids for the usual few
  // streams, a Swiss index above TM_SCAN.
  func.func @qc_stream_find(%c: !llvm.ptr, %sid: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %sm = layout.addr %c, @quic_conn::@streams : !llvm.ptr
    %sv = llvm.call @tm_get(%sm, %sid, %c0) : (!llvm.ptr, i64, i64) -> i64
    %r = llvm.inttoptr %sv : i64 to !llvm.ptr
    return %r : !llvm.ptr
  }

  // Credits stream s's consumed bytes to the connection's receive window
  // (§4.1): what the application read, and once the receive half is
  // discarded (RESET_STREAM received, STOP_SENDING requested) everything up
  // to the highest received offset, which RESET_STREAM raised to the final
  // size (§4.5: the final size counts against connection flow control
  // whether or not the data was delivered).  Discarded bytes never reach
  // quic_stream_recv, so without this credit MAX_DATA would never cover
  // them and a peer resetting streams would block the connection for good
  // (quiche and ngtcp2 count them as consumed the same way).  A MAX_DATA
  // update is requested once less than half the window is left.  O(1).
  func.func @qc_stream_consumed(%c: !llvm.ptr, %s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %rst = layout.load %s, @quic_stream::@reset_rcvd : !llvm.ptr -> i64
    %stop = layout.load %s, @quic_stream::@stop_state : !llvm.ptr -> i64
    %rd = layout.load %s, @quic_stream::@r_read : !llvm.ptr -> i64
    %hi = layout.load %s, @quic_stream::@r_highest : !llvm.ptr -> i64
    %rs = arith.cmpi ne, %rst, %c0 : i64
    %st = arith.cmpi ne, %stop, %c0 : i64
    %disc = arith.ori %rs, %st : i1
    %all = arith.maxsi %hi, %rd : i64
    %upto = arith.select %disc, %all, %rd : i64
    %done = layout.load %s, @quic_stream::@r_credited : !llvm.ptr -> i64
    %d = arith.subi %upto, %done : i64
    %grow = arith.cmpi sgt, %d, %c0 : i64
    scf.if %grow {
      layout.store %upto, %s, @quic_stream::@r_credited : i64, !llvm.ptr
      %rd0 = layout.load %c, @quic_conn::@bytes_read : !llvm.ptr -> i64
      %rd1 = arith.addi %rd0, %d : i64
      layout.store %rd1, %c, @quic_conn::@bytes_read : i64, !llvm.ptr
      %mx = layout.load %c, @quic_conn::@max_data : !llvm.ptr -> i64
      %win = layout.load %c, @quic_conn::@conn_window : !llvm.ptr -> i64
      %left = arith.subi %mx, %rd1 : i64
      %half = arith.shrui %win, %c1 : i64
      %low = arith.cmpi slt, %left, %half : i64
      scf.if %low {
        %nm = arith.addi %rd1, %win : i64
        layout.store %nm, %c, @quic_conn::@max_data : i64, !llvm.ptr
        layout.store %c1, %c, @quic_conn::@max_data_pending : i64, !llvm.ptr
      }
    }
    return
  }

  // Creates stream sid with the flow-control limits of its type and adds it
  // to the table; null when out of memory or the table is full.
  func.func @qc_stream_create(%c: !llvm.ptr, %sid: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %max = layout.constant @QUIC_MAX_STREAMS
    %scap = arith.constant 262144 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sm = layout.addr %c, @quic_conn::@streams : !llvm.ptr
    %n = llvm.call @tm_len(%sm) : (!llvm.ptr) -> i64
    %full = arith.cmpi sge, %n, %max : i64
    cf.cond_br %full, ^none, ^make
  ^none:
    return %null : !llvm.ptr
  ^make:
    %srv = layout.load %c, @quic_conn::@is_server : !llvm.ptr -> i64
    %init = arith.andi %sid, %c1 : i64
    %local = arith.cmpi eq, %init, %srv : i64
    %ub = arith.andi %sid, %c2 : i64
    %uni = arith.cmpi ne, %ub, %c0 : i64
    %swin = layout.load %c, @quic_conn::@stream_window : !llvm.ptr -> i64
    %pbl = layout.load %c, @quic_conn::@peer_msd_bidi_local : !llvm.ptr -> i64
    %pbr = layout.load %c, @quic_conn::@peer_msd_bidi_remote : !llvm.ptr -> i64
    %pu = layout.load %c, @quic_conn::@peer_msd_uni : !llvm.ptr -> i64
    // flags: bidi 3, our uni 1 (send), peer's uni 2 (receive)
    %uf = arith.select %local, %c1, %c2 : i64
    %flags = arith.select %uni, %uf, %c3 : i64
    %bmax = arith.select %local, %pbr, %pbl : i64
    %umax = arith.select %local, %pu, %c0 : i64
    %smax = arith.select %uni, %umax, %bmax : i64
    %canr = arith.andi %flags, %c2 : i64
    %recv = arith.cmpi ne, %canr, %c0 : i64
    %rmax = arith.select %recv, %swin, %c0 : i64
    %s = func.call @quic_st_new(%sid, %flags, %scap, %swin, %smax, %rmax) : (i64, i64, i64, i64, i64, i64) -> !llvm.ptr
    %sn_z = llvm.mlir.zero : !llvm.ptr
    %sn = llvm.icmp "eq" %s, %sn_z : !llvm.ptr
    cf.cond_br %sn, ^none, ^add
  ^add:
    %si = llvm.ptrtoint %s : !llvm.ptr to i64
    %put = llvm.call @tm_put(%sm, %sid, %si) : (!llvm.ptr, i64, i64) -> i64
    %added = arith.cmpi eq, %put, %c0 : i64
    cf.cond_br %added, ^made, ^nomem
  ^made:
    return %s : !llvm.ptr
  ^nomem:
    func.call @quic_st_free(%s) : (!llvm.ptr) -> ()
    return %null : !llvm.ptr
  }

  // Stream named by a received frame (§3.2, §19.4-19.13).  sending = the
  // frame concerns our sending half (MAX_STREAM_DATA, STOP_SENDING).  Opens
  // peer streams implicitly; null for a stream that is already closed or
  // after a stream error was raised (STREAM_STATE_ERROR, STREAM_LIMIT_ERROR).
  func.func @qc_stream_peer(%c: !llvm.ptr, %sid: i64, %sending: i1, %ftype: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %t = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %srv = layout.load %c, @quic_conn::@is_server : !llvm.ptr -> i64
    %init = arith.andi %sid, %c1 : i64
    %local = arith.cmpi eq, %init, %srv : i64
    %ub = arith.andi %sid, %c2 : i64
    %uni = arith.cmpi ne, %ub, %c0 : i64
    %peer = arith.xori %local, %t : i1
    %receiving = arith.xori %sending, %t : i1
    // Our uni streams cannot receive, the peer's cannot be sent on.
    %b1 = arith.andi %local, %receiving : i1
    %b2 = arith.andi %peer, %sending : i1
    %wrong0 = arith.ori %b1, %b2 : i1
    %wrong = arith.andi %uni, %wrong0 : i1
    cf.cond_br %wrong, ^state_err, ^find
  ^state_err:
    func.call @qc_fail(%c, %c5, %ftype) : (!llvm.ptr, i64, i64) -> ()
    return %null : !llvm.ptr
  ^find:
    %idx = arith.shrui %sid, %c2 : i64
    %s = func.call @qc_stream_find(%c, %sid) : (!llvm.ptr, i64) -> !llvm.ptr
    cf.cond_br %local, ^loc, ^peer
  ^loc:
    %ly57 = layout.addr %c, @quic_conn::@local_uni_opened : !llvm.ptr
    %ly58 = layout.addr %c, @quic_conn::@local_bidi_opened : !llvm.ptr
    %ly59 = arith.select %uni, %ly57, %ly58 : !llvm.ptr
    %opened = llvm.load %ly59 : !llvm.ptr -> i64
    %unopened = arith.cmpi sge, %idx, %opened : i64
    cf.cond_br %unopened, ^state_err, ^found
  ^found:
    return %s : !llvm.ptr
  ^peer:
    %have_z = llvm.mlir.zero : !llvm.ptr
    %have = llvm.icmp "eq" %s, %have_z : !llvm.ptr
    cf.cond_br %have, ^open, ^found
  ^open:
    %ly60 = layout.addr %c, @quic_conn::@peer_uni_opened : !llvm.ptr
    %ly61 = layout.addr %c, @quic_conn::@peer_bidi_opened : !llvm.ptr
    %ly62 = arith.select %uni, %ly60, %ly61 : !llvm.ptr
    %popened = llvm.load %ly62 : !llvm.ptr -> i64
    %ly63 = layout.addr %c, @quic_conn::@max_uni : !llvm.ptr
    %ly64 = layout.addr %c, @quic_conn::@max_bidi : !llvm.ptr
    %ly65 = arith.select %uni, %ly63, %ly64 : !llvm.ptr
    %limit = llvm.load %ly65 : !llvm.ptr -> i64
    %closed = arith.cmpi slt, %idx, %popened : i64
    cf.cond_br %closed, ^gone, ^lim
  ^gone:
    return %null : !llvm.ptr
  ^lim:
    %over = arith.cmpi sge, %idx, %limit : i64
    cf.cond_br %over, ^limit_err, ^create
  ^limit_err:
    func.call @qc_fail(%c, %c4, %ftype) : (!llvm.ptr, i64, i64) -> ()
    return %null : !llvm.ptr
  ^create:
    %low = arith.andi %sid, %c2 : i64
    %low2 = arith.ori %low, %init : i64
    %end = arith.addi %idx, %c1 : i64
    %last = scf.for %k = %popened to %end step %c1 iter_args(%p = %null) -> (!llvm.ptr) : i64 {
      %ks = arith.shli %k, %c2 : i64
      %kid = arith.ori %ks, %low2 : i64
      %ns = func.call @qc_stream_create(%c, %kid) : (!llvm.ptr, i64) -> !llvm.ptr
      scf.yield %ns : !llvm.ptr
    }
    %ly66 = layout.addr %c, @quic_conn::@peer_uni_opened : !llvm.ptr
    %ly67 = layout.addr %c, @quic_conn::@peer_bidi_opened : !llvm.ptr
    %ly68 = arith.select %uni, %ly66, %ly67 : !llvm.ptr
    llvm.store %end, %ly68 : i64, !llvm.ptr
    %ln_z = llvm.mlir.zero : !llvm.ptr
    %ln = llvm.icmp "eq" %last, %ln_z : !llvm.ptr
    cf.cond_br %ln, ^oom, ^made
  ^oom:
    %c1i = arith.constant 1 : i64
    func.call @qc_fail(%c, %c1i, %ftype) : (!llvm.ptr, i64, i64) -> ()
    return %null : !llvm.ptr
  ^made:
    return %last : !llvm.ptr
  }

  //===-- sent frames acknowledged or lost ---------------------------------===//

  func.func @qc_frame_acked(%c: !llvm.ptr, %sp: i64, %kind: i64, %a: i64, %b: i64, %x: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    %c62 = arith.constant 62 : i64
    %mask = arith.constant 4611686018427387903 : i64
    %k1 = arith.cmpi eq, %kind, %c1 : i64
    %k2 = arith.cmpi eq, %kind, %c2 : i64
    %k9 = arith.cmpi eq, %kind, %c9 : i64
    scf.if %k1 {
      %spp = func.call @qc_space(%c, %sp) : (!llvm.ptr, i64) -> !llvm.ptr
      %cs = layout.load %spp, @quic_pn_space::@crypto : !llvm.ptr -> !llvm.ptr
      %r = func.call @quic_st_on_ack(%cs, %a, %b, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    }
    scf.if %k2 {
      %s = func.call @qc_stream_find(%c, %a) : (!llvm.ptr, i64) -> !llvm.ptr
      %sn_z = llvm.mlir.zero : !llvm.ptr
      %sn = llvm.icmp "eq" %s, %sn_z : !llvm.ptr
      %t = arith.constant true
      %have = arith.xori %sn, %t : i1
      scf.if %have {
        %len = arith.andi %x, %mask : i64
        %fin = arith.shrui %x, %c62 : i64
        %r = func.call @quic_st_on_ack(%s, %b, %len, %fin) : (!llvm.ptr, i64, i64, i64) -> i64
        %bad = arith.cmpi slt, %r, %c0 : i64
        scf.if %bad {
          %c8 = arith.constant 8 : i64
          func.call @qc_fail(%c, %c1, %c8) : (!llvm.ptr, i64, i64) -> ()
        }
      }
    }
    scf.if %k9 {
      %s = func.call @qc_stream_find(%c, %a) : (!llvm.ptr, i64) -> !llvm.ptr
      %sn_z = llvm.mlir.zero : !llvm.ptr
      %sn = llvm.icmp "eq" %s, %sn_z : !llvm.ptr
      %t = arith.constant true
      %have = arith.xori %sn, %t : i1
      scf.if %have {
        layout.store %c3, %s, @quic_stream::@reset_state : i64, !llvm.ptr
      }
    }
    %c14 = arith.constant 14 : i64
    %k14 = arith.cmpi eq, %kind, %c14 : i64
    scf.if %k14 {
      // quic_ep_stat 17: PMTU probes acknowledged (endpoint counter 16).
      %ep = layout.load %c, @quic_conn::@ep : !llvm.ptr -> !llvm.ptr
      %k16 = arith.constant 16 : i64
      func.call @quic_ep_count(%ep, %k16) : (!llvm.ptr, i64) -> ()
      func.call @qc_pmtu_acked(%c, %a) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func @qc_frame_lost(%c: !llvm.ptr, %sp: i64, %kind: i64, %a: i64, %b: i64, %x: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c62 = arith.constant 62 : i64
    %mask = arith.constant 4611686018427387903 : i64
    %t = arith.constant true
    %ck1 = arith.constant 1 : i64
    %ck2 = arith.constant 2 : i64
    %ck3 = arith.constant 3 : i64
    %ck4 = arith.constant 4 : i64
    %ck5 = arith.constant 5 : i64
    %ck6 = arith.constant 6 : i64
    %ck7 = arith.constant 7 : i64
    %ck8 = arith.constant 8 : i64
    %ck9 = arith.constant 9 : i64
    %ck10 = arith.constant 10 : i64
    %k1 = arith.cmpi eq, %kind, %ck1 : i64
    %k2 = arith.cmpi eq, %kind, %ck2 : i64
    %k3 = arith.cmpi eq, %kind, %ck3 : i64
    %k4 = arith.cmpi eq, %kind, %ck4 : i64
    %k5 = arith.cmpi eq, %kind, %ck5 : i64
    %k6 = arith.cmpi eq, %kind, %ck6 : i64
    %k7 = arith.cmpi eq, %kind, %ck7 : i64
    %k8 = arith.cmpi eq, %kind, %ck8 : i64
    %k9 = arith.cmpi eq, %kind, %ck9 : i64
    %k10 = arith.cmpi eq, %kind, %ck10 : i64
    scf.if %k1 {
      %spp = func.call @qc_space(%c, %sp) : (!llvm.ptr, i64) -> !llvm.ptr
      %cs = layout.load %spp, @quic_pn_space::@crypto : !llvm.ptr -> !llvm.ptr
      func.call @quic_st_on_lost(%cs, %a, %b, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    %needs = arith.ori %k2, %k4 : i1
    %needs2 = arith.ori %needs, %k9 : i1
    %needs3 = arith.ori %needs2, %k10 : i1
    scf.if %needs3 {
      %s = func.call @qc_stream_find(%c, %a) : (!llvm.ptr, i64) -> !llvm.ptr
      %sn_z = llvm.mlir.zero : !llvm.ptr
      %sn = llvm.icmp "eq" %s, %sn_z : !llvm.ptr
      %have = arith.xori %sn, %t : i1
      scf.if %have {
        %rst = layout.load %s, @quic_stream::@reset_state : !llvm.ptr -> i64
        scf.if %k2 {
          %norst = arith.cmpi eq, %rst, %c0 : i64
          scf.if %norst {
            %len = arith.andi %x, %mask : i64
            %fin = arith.shrui %x, %c62 : i64
            func.call @quic_st_on_lost(%s, %b, %len, %fin) : (!llvm.ptr, i64, i64, i64) -> ()
          }
        }
        scf.if %k4 {
          %rd = func.call @quic_st_recv_done(%s) : (!llvm.ptr) -> i1
          %open = arith.xori %rd, %t : i1
          scf.if %open {
            layout.store %c1, %s, @quic_stream::@msd_pending : i64, !llvm.ptr
          }
        }
        scf.if %k9 {
          %sent = arith.cmpi eq, %rst, %c2 : i64
          scf.if %sent {
            layout.store %c1, %s, @quic_stream::@reset_state : i64, !llvm.ptr
          }
        }
        scf.if %k10 {
          %stp = layout.load %s, @quic_stream::@stop_state : !llvm.ptr -> i64
          %sent = arith.cmpi eq, %stp, %c2 : i64
          scf.if %sent {
            layout.store %c1, %s, @quic_stream::@stop_state : i64, !llvm.ptr
          }
        }
      }
    }
    scf.if %k3 {
      layout.store %c1, %c, @quic_conn::@max_data_pending : i64, !llvm.ptr
    }
    scf.if %k5 {
      %bits = layout.load %c, @quic_conn::@max_streams_pending : !llvm.ptr -> i64
      %isb = arith.cmpi eq, %a, %c0 : i64
      %bit = arith.select %isb, %c1, %c2 : i64
      %nb = arith.ori %bits, %bit : i64
      layout.store %nb, %c, @quic_conn::@max_streams_pending : i64, !llvm.ptr
    }
    scf.if %k6 {
      layout.store %c1, %c, @quic_conn::@hs_done_pending : i64, !llvm.ptr
    }
    scf.if %k7 {
      %sl = func.call @qc_our_slot(%c, %a) : (!llvm.ptr, i64) -> !llvm.ptr
      %seq = layout.load %sl, @quic_our_cid::@seq : !llvm.ptr -> i64
      %live = arith.cmpi sge, %seq, %c0 : i64
      scf.if %live {
        %bits = layout.load %c, @quic_conn::@ncid_pending : !llvm.ptr -> i64
        %bit = arith.shli %c1, %a : i64
        %nb = arith.ori %bits, %bit : i64
        layout.store %nb, %c, @quic_conn::@ncid_pending : i64, !llvm.ptr
      }
    }
    scf.if %k8 {
      %q = func.call @qc_queue_retire(%c, %a) : (!llvm.ptr, i64) -> i1
    }
    %ck13 = arith.constant 13 : i64
    %k13 = arith.cmpi eq, %kind, %ck13 : i64
    scf.if %k13 {
      layout.store %c1, %c, @quic_conn::@new_token_pending : i64, !llvm.ptr
    }
    %ck14 = arith.constant 14 : i64
    %k14 = arith.cmpi eq, %kind, %ck14 : i64
    scf.if %k14 {
      func.call @qc_pmtu_lost(%c, %a) : (!llvm.ptr, i64) -> ()
    }
    return
  }
}
