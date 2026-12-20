// QUIC transport bookkeeping on bare objects (net/quic/recv.mlir,
// recovery.mlir, conn_paths.mlir, conn_frames.mlir): no network, no peer.
//
// test_quic_ack_parse_bounds  an ACK frame whose ACK Range Count (2^62 - 1)
//                     the frame cannot hold is a FRAME_ENCODING_ERROR at
//                     once (it used to drive a 2^62-iteration loop: one
//                     Initial packet hung the shard); a valid frame decodes
//                     to its ranges; a count one above what the bytes hold
//                     is rejected
// test_quic_ring_ack_only  1100 ACK-only packets leave the application
//                     ring free (they used to fill all 1024 slots, after
//                     which no ack-eliciting packet, MAX_DATA included,
//                     could be sent); an ack-eliciting packet is tracked,
//                     counted in flight and acknowledged
// test_quic_ring_grow  the application ring starts at 64 slots and
//                     doubles while 100 ack-eliciting packets are in
//                     flight (a 64-slot ring used to refuse the 65th: no
//                     record, nothing sent); every packet stays tracked
//                     and one ACK of [0, 99] empties the flight; the
//                     Initial ring stays at 64 and refuses the 65th
// test_quic_pn_floor  received packet numbers 0, 2, ..., 198 overflow the
//                     64-range set: the dropped ranges stay duplicates
//                     (they used to be accepted again), the gaps above
//                     the floor stay new
// test_quic_chal_history  a PATH_RESPONSE echoing an earlier challenge of
//                     the validation still matches after resends (only the
//                     latest used to), the newest payload is what a
//                     challenge carries, the ninth-oldest is forgotten
// test_quic_reset_credit  bytes a RESET_STREAM or our STOP_SENDING discards
//                     count as consumed for connection flow control and
//                     raise MAX_DATA (they used to stay charged forever);
//                     data read after STOP_SENDING is not counted twice
// test_quic_pmtu_search  DPLPMTUD: the ceiling (peer max_udp_payload_size
//                     1400) is probed first; three losses make it the
//                     upper bound; acknowledged probes raise the datagram
//                     size during a binary search that ends within 16
//                     bytes; the raise timer restarts it (towards a
//                     higher ceiling); three lost large
//                     packets (none acknowledged between) are a black hole
//                     (back to 1200, search below); a new path resets
// Each returns 0 or the number of the first failing check.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  func.func private @quic_ack_parse(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @quic_pn_seen(!llvm.ptr, i64) -> i1
  func.func private @quic_pn_record(!llvm.ptr, i64)
  func.func private @rt_new(i64, i64) -> !llvm.ptr
  func.func private @rt_free(!llvm.ptr)
  func.func private @qr_init(!llvm.ptr)
  func.func private @qc_pmtu_due(!llvm.ptr, i64) -> i64
  func.func private @qc_pmtu_sent(!llvm.ptr)
  func.func private @qc_pmtu_acked(!llvm.ptr, i64)
  func.func private @qc_pmtu_lost(!llvm.ptr, i64)
  func.func private @qc_pmtu_big(!llvm.ptr, i1)
  func.func private @qc_pmtu_reset(!llvm.ptr)
  func.func private @qr_record(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @qr_on_sent(!llvm.ptr, i64, i64, i64, i64, i64, i64)
  func.func private @qr_on_ack(!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  func.func private @qc_chal_new(!llvm.ptr) -> !llvm.ptr
  func.func private @qc_chal_data(!llvm.ptr) -> !llvm.ptr
  func.func private @qc_chal_match(!llvm.ptr, !llvm.ptr) -> i1
  func.func private @qc_stream_consumed(!llvm.ptr, !llvm.ptr)
  func.func private @quic_st_new(i64, i64, i64, i64, i64, i64) -> !llvm.ptr
  func.func private @quic_st_free(!llvm.ptr)
  func.func private @quic_st_recv(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  func.func private @quic_st_on_reset(!llvm.ptr, i64, i64) -> i64
  func.func private @quic_st_read(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64

  // ACK frame bodies (after the type byte).  huge: Largest 10, Delay 0,
  // Range Count 2^62 - 1 (8-byte varint), First Range 0, then nothing.
  llvm.mlir.global internal constant @ack_huge("\0A\00\FF\FF\FF\FF\FF\FF\FF\FF\00")
  // Largest 100, Delay 5, Count 2, First 3; Gap 1 Length 2; Gap 0 Length 0
  // -> [97, 100], [92, 94], [90, 90].
  llvm.mlir.global internal constant @ack_two("\40\64\05\02\03\01\02\00\00")
  // The same with Count 3: four bytes left hold two pairs only.
  llvm.mlir.global internal constant @ack_over("\40\64\05\03\03\01\02\00\00")

  // (status, delay, pos) of quic_ack_parse over n bytes at p into r.
  func.func private @parse(%p: !llvm.ptr, %n: i64, %r: !llvm.ptr) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %posp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %dp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %posp : i64, !llvm.ptr
    %k = func.call @quic_ack_parse(%p, %n, %posp, %r, %dp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %d = llvm.load %dp : !llvm.ptr -> i64
    %pos = llvm.load %posp : !llvm.ptr -> i64
    return %k, %d, %pos : i64, i64, i64
  }

  func.func @test_quic_ack_parse_bounds() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c11 = arith.constant 11 : i64
    %m2 = arith.constant -2 : i64
    %bytes = layout.size @quic_ack_ranges
    %r = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %huge = llvm.mlir.addressof @ack_huge : !llvm.ptr
    %a:3 = func.call @parse(%huge, %c11, %r) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64, i64)
    %e1 = func.call @t_expect_eq(%c0, %a#0, %m2, %c1) : (i64, i64, i64, i64) -> i64
    %two = llvm.mlir.addressof @ack_two : !llvm.ptr
    %b:3 = func.call @parse(%two, %c9, %r) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64, i64)
    %e2 = func.call @t_expect_eq(%e1, %b#0, %c3, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %b#1, %c5, %c3) : (i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %b#2, %c9, %c4) : (i64, i64, i64, i64) -> i64
    %r1 = layout.addr %r, @quic_ack_ranges::@r[%c1] : !llvm.ptr
    %r1lo = layout.load %r1, @quic_ack_range::@smallest : !llvm.ptr -> i64
    %r1hi = layout.load %r1, @quic_ack_range::@largest : !llvm.ptr -> i64
    %r2 = layout.addr %r, @quic_ack_ranges::@r[%c2] : !llvm.ptr
    %r2lo = layout.load %r2, @quic_ack_range::@smallest : !llvm.ptr -> i64
    %r2hi = layout.load %r2, @quic_ack_range::@largest : !llvm.ptr -> i64
    %w92 = arith.constant 92 : i64
    %w94 = arith.constant 94 : i64
    %w90 = arith.constant 90 : i64
    %e5 = func.call @t_expect_eq(%e4, %r1lo, %w92, %c5) : (i64, i64, i64, i64) -> i64
    %e6 = func.call @t_expect_eq(%e5, %r1hi, %w94, %c6) : (i64, i64, i64, i64) -> i64
    %lo90 = arith.cmpi eq, %r2lo, %w90 : i64
    %hi90 = arith.cmpi eq, %r2hi, %w90 : i64
    %both = arith.andi %lo90, %hi90 : i1
    %e7 = func.call @t_expect(%e6, %both, %c7) : (i64, i1, i64) -> i64
    %over = llvm.mlir.addressof @ack_over : !llvm.ptr
    %o:3 = func.call @parse(%over, %c9, %r) : (!llvm.ptr, i64, !llvm.ptr) -> (i64, i64, i64)
    %e8 = func.call @t_expect_eq(%e7, %o#0, %m2, %c8) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%r) : (!llvm.ptr) -> ()
    return %e8 : i64
  }

  func.func @test_quic_ring_ack_only() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %m1 = arith.constant -1 : i64
    %n = arith.constant 1100 : i64
    %slots = arith.constant 1024 : i64
    %size = arith.constant 1200 : i64
    %t0 = arith.constant 1000000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %csz = layout.size @quic_conn
    %c = llvm.call @alloc_zeroed(%csz) : (i64) -> !llvm.ptr
    layout.store %t0, %c, @quic_conn::@now : i64, !llvm.ptr
    scf.for %s = %c0 to %c3 step %c1 : i64 {
      %sp0 = layout.addr %c, @quic_conn::@spaces[%s] : !llvm.ptr
      layout.store %m1, %sp0, @quic_pn_space::@largest_acked : i64, !llvm.ptr
    }
    func.call @qr_init(%c) : (!llvm.ptr) -> ()
    %sp = layout.addr %c, @quic_conn::@spaces[%c2] : !llvm.ptr
    %rsz = layout.size @quic_sent
    %rb = arith.muli %slots, %rsz : i64
    %ring = llvm.call @alloc_zeroed(%rb) : (i64) -> !llvm.ptr
    layout.store %ring, %sp, @quic_pn_space::@ring : !llvm.ptr, !llvm.ptr
    layout.store %slots, %sp, @quic_pn_space::@ring_slots : i64, !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      func.call @qr_on_sent(%c, %c2, %c5, %c0, %c0, %t0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    }
    %rec = func.call @qr_record(%c, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %free = llvm.icmp "ne" %rec, %null : !llvm.ptr
    %e1 = func.call @t_expect(%c0, %free, %c1) : (i64, i1, i64) -> i64
    %next = layout.load %sp, @quic_pn_space::@next_pn : !llvm.ptr -> i64
    %e2 = func.call @t_expect_eq(%e1, %next, %n, %c2) : (i64, i64, i64, i64) -> i64
    // One ack-eliciting packet (pn 1100): tracked, in flight, then acked.
    func.call @qr_on_sent(%c, %c2, %size, %c1, %c1, %t0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    %fl = layout.load %c, @quic_conn::@in_flight : !llvm.ptr -> i64
    %e3 = func.call @t_expect_eq(%e2, %fl, %size, %c3) : (i64, i64, i64, i64) -> i64
    %eif = layout.load %sp, @quic_pn_space::@eliciting_in_flight : !llvm.ptr -> i64
    %e4 = func.call @t_expect_eq(%e3, %eif, %c1, %c4) : (i64, i64, i64, i64) -> i64
    %abytes = layout.size @quic_ack_ranges
    %ranges = llvm.call @alloc_zeroed(%abytes) : (i64) -> !llvm.ptr
    %r0 = layout.addr %ranges, @quic_ack_ranges::@r[%c0] : !llvm.ptr
    layout.store %n, %r0, @quic_ack_range::@smallest : i64, !llvm.ptr
    layout.store %n, %r0, @quic_ack_range::@largest : i64, !llvm.ptr
    %ms = arith.constant 1000000 : i64
    %t1 = arith.addi %t0, %ms : i64
    %v = func.call @qr_on_ack(%c, %c2, %ranges, %c1, %c0, %t1, %null) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %e5 = func.call @t_expect_eq(%e4, %v, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %fl2 = layout.load %c, @quic_conn::@in_flight : !llvm.ptr -> i64
    %e6 = func.call @t_expect_eq(%e5, %fl2, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %lost = layout.load %c, @quic_conn::@pkts_lost : !llvm.ptr -> i64
    %e7 = func.call @t_expect_eq(%e6, %lost, %c0, %c7) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%ranges) : (!llvm.ptr) -> ()
    llvm.call @free(%ring) : (!llvm.ptr) -> ()
    llvm.call @free(%c) : (!llvm.ptr) -> ()
    return %e7 : i64
  }

  func.func @test_quic_ring_grow() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c64 = arith.constant 64 : i64
    %c99 = arith.constant 99 : i64
    %c100 = arith.constant 100 : i64
    %c128 = arith.constant 128 : i64
    %m1 = arith.constant -1 : i64
    %size = arith.constant 1200 : i64
    %t0 = arith.constant 1000000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %csz = layout.size @quic_conn
    %c = llvm.call @alloc_zeroed(%csz) : (i64) -> !llvm.ptr
    layout.store %t0, %c, @quic_conn::@now : i64, !llvm.ptr
    %rsz = layout.size @quic_sent
    %rb = arith.muli %c64, %rsz : i64
    scf.for %s = %c0 to %c3 step %c1 : i64 {
      %sp0 = layout.addr %c, @quic_conn::@spaces[%s] : !llvm.ptr
      layout.store %m1, %sp0, @quic_pn_space::@largest_acked : i64, !llvm.ptr
      %ring = llvm.call @alloc_zeroed(%rb) : (i64) -> !llvm.ptr
      layout.store %ring, %sp0, @quic_pn_space::@ring : !llvm.ptr, !llvm.ptr
      layout.store %c64, %sp0, @quic_pn_space::@ring_slots : i64, !llvm.ptr
    }
    func.call @qr_init(%c) : (!llvm.ptr) -> ()
    // 100 ack-eliciting in-flight packets in the application space.
    %e1 = scf.for %i = %c0 to %c100 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %rec = func.call @qr_record(%c, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
      %got = llvm.icmp "ne" %rec, %null : !llvm.ptr
      %ok = func.call @t_expect(%e, %got, %c1) : (i64, i1, i64) -> i64
      func.call @qr_on_sent(%c, %c2, %size, %c1, %c1, %t0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
      scf.yield %ok : i64
    }
    %sp = layout.addr %c, @quic_conn::@spaces[%c2] : !llvm.ptr
    %slots = layout.load %sp, @quic_pn_space::@ring_slots : !llvm.ptr -> i64
    %e2 = func.call @t_expect_eq(%e1, %slots, %c128, %c2) : (i64, i64, i64, i64) -> i64
    %eif = layout.load %sp, @quic_pn_space::@eliciting_in_flight : !llvm.ptr -> i64
    %e3 = func.call @t_expect_eq(%e2, %eif, %c100, %c3) : (i64, i64, i64, i64) -> i64
    %abytes = layout.size @quic_ack_ranges
    %ranges = llvm.call @alloc_zeroed(%abytes) : (i64) -> !llvm.ptr
    %r0 = layout.addr %ranges, @quic_ack_ranges::@r[%c0] : !llvm.ptr
    layout.store %c0, %r0, @quic_ack_range::@smallest : i64, !llvm.ptr
    layout.store %c99, %r0, @quic_ack_range::@largest : i64, !llvm.ptr
    %ms = arith.constant 1000000 : i64
    %t1 = arith.addi %t0, %ms : i64
    %v = func.call @qr_on_ack(%c, %c2, %ranges, %c1, %c0, %t1, %null) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %e4 = func.call @t_expect_eq(%e3, %v, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %fl = layout.load %c, @quic_conn::@in_flight : !llvm.ptr -> i64
    %e5 = func.call @t_expect_eq(%e4, %fl, %c0, %c5) : (i64, i64, i64, i64) -> i64
    // The Initial ring does not grow: the 65th unacknowledged packet has
    // no record.
    scf.for %i = %c0 to %c64 step %c1 : i64 {
      func.call @qr_on_sent(%c, %c0, %size, %c1, %c1, %t0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
    }
    %rec0 = func.call @qr_record(%c, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %rec0, %null : !llvm.ptr
    %e6 = func.call @t_expect(%e5, %none, %c6) : (i64, i1, i64) -> i64
    %sp0 = layout.addr %c, @quic_conn::@spaces[%c0] : !llvm.ptr
    %slots0 = layout.load %sp0, @quic_pn_space::@ring_slots : !llvm.ptr -> i64
    %e7 = func.call @t_expect_eq(%e6, %slots0, %c64, %c7) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%ranges) : (!llvm.ptr) -> ()
    scf.for %s = %c0 to %c3 step %c1 : i64 {
      %spf = layout.addr %c, @quic_conn::@spaces[%s] : !llvm.ptr
      %ring = layout.load %spf, @quic_pn_space::@ring : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%ring) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%c) : (!llvm.ptr) -> ()
    return %e7 : i64
  }

  func.func @test_quic_pn_floor() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c64 = arith.constant 64 : i64
    %c100 = arith.constant 100 : i64
    %t = arith.constant true
    %ssz = layout.size @quic_pn_space
    %sp = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
    %drop = layout.constant @RT_DROP
    %rs = func.call @rt_new(%c64, %drop) : (i64, i64) -> !llvm.ptr
    layout.store %rs, %sp, @quic_pn_space::@rcvd : !llvm.ptr, !llvm.ptr
    scf.for %i = %c0 to %c100 step %c1 : i64 {
      %pn = arith.muli %i, %c2 : i64
      func.call @quic_pn_record(%sp, %pn) : (!llvm.ptr, i64) -> ()
    }
    // Ranges [0, 1) .. [70, 71) were dropped: the floor is 71.
    %p0 = func.call @quic_pn_seen(%sp, %c0) : (!llvm.ptr, i64) -> i1
    %e1 = func.call @t_expect(%c0, %p0, %c1) : (i64, i1, i64) -> i64
    %k69 = arith.constant 69 : i64
    %p69 = func.call @quic_pn_seen(%sp, %k69) : (!llvm.ptr, i64) -> i1
    %e2 = func.call @t_expect(%e1, %p69, %c2) : (i64, i1, i64) -> i64
    %k72 = arith.constant 72 : i64
    %p72 = func.call @quic_pn_seen(%sp, %k72) : (!llvm.ptr, i64) -> i1
    %e3 = func.call @t_expect(%e2, %p72, %c3) : (i64, i1, i64) -> i64
    %k73 = arith.constant 73 : i64
    %p73 = func.call @quic_pn_seen(%sp, %k73) : (!llvm.ptr, i64) -> i1
    %n73 = arith.xori %p73, %t : i1
    %e4 = func.call @t_expect(%e3, %n73, %c4) : (i64, i1, i64) -> i64
    %k198 = arith.constant 198 : i64
    %p198 = func.call @quic_pn_seen(%sp, %k198) : (!llvm.ptr, i64) -> i1
    %e5 = func.call @t_expect(%e4, %p198, %c5) : (i64, i1, i64) -> i64
    %k199 = arith.constant 199 : i64
    %p199 = func.call @quic_pn_seen(%sp, %k199) : (!llvm.ptr, i64) -> i1
    %n199 = arith.xori %p199, %t : i1
    %e6 = func.call @t_expect(%e5, %n199, %c6) : (i64, i1, i64) -> i64
    %floor = layout.load %sp, @quic_pn_space::@rcvd_floor : !llvm.ptr -> i64
    %k71 = arith.constant 71 : i64
    %e7 = func.call @t_expect_eq(%e6, %floor, %k71, %c7) : (i64, i64, i64, i64) -> i64
    func.call @rt_free(%rs) : (!llvm.ptr) -> ()
    llvm.call @free(%sp) : (!llvm.ptr) -> ()
    return %e7 : i64
  }

  func.func @test_quic_chal_history() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %z32 = arith.constant 0 : i32
    %t = arith.constant true
    %csz = layout.size @quic_conn
    %c = llvm.call @alloc_zeroed(%csz) : (i64) -> !llvm.ptr
    %first = llvm.alloca %c8 x i8 : (i64) -> !llvm.ptr
    %third = llvm.alloca %c8 x i8 : (i64) -> !llvm.ptr
    %p1 = func.call @qc_chal_new(%c) : (!llvm.ptr) -> !llvm.ptr
    %m1 = llvm.call @memcpy(%first, %p1, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %p2 = func.call @qc_chal_new(%c) : (!llvm.ptr) -> !llvm.ptr
    %p3 = func.call @qc_chal_new(%c) : (!llvm.ptr) -> !llvm.ptr
    %m3 = llvm.call @memcpy(%third, %p3, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // The first challenge still validates after two resends.
    %h1 = func.call @qc_chal_match(%c, %first) : (!llvm.ptr, !llvm.ptr) -> i1
    %e1 = func.call @t_expect(%c0, %h1, %c1) : (i64, i1, i64) -> i64
    // A challenge sent now carries the newest payload.
    %d = func.call @qc_chal_data(%c) : (!llvm.ptr) -> !llvm.ptr
    %dc = llvm.call @memcmp(%d, %third, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %same = arith.cmpi eq, %dc, %z32 : i32
    %e2 = func.call @t_expect(%e1, %same, %c2) : (i64, i1, i64) -> i64
    // Six more (nine in all): the first is no longer kept, the third is.
    scf.for %i = %c3 to %c9 step %c1 : i64 {
      %p = func.call @qc_chal_new(%c) : (!llvm.ptr) -> !llvm.ptr
    }
    %h2 = func.call @qc_chal_match(%c, %first) : (!llvm.ptr, !llvm.ptr) -> i1
    %gone = arith.xori %h2, %t : i1
    %e3 = func.call @t_expect(%e2, %gone, %c3) : (i64, i1, i64) -> i64
    %h3 = func.call @qc_chal_match(%c, %third) : (!llvm.ptr, !llvm.ptr) -> i1
    %e4 = func.call @t_expect(%e3, %h3, %c4) : (i64, i1, i64) -> i64
    llvm.call @free(%c) : (!llvm.ptr) -> ()
    return %e4 : i64
  }

  func.func @test_quic_reset_credit() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %win = arith.constant 1000 : i64
    %rwin = arith.constant 1024 : i64
    %scap = arith.constant 4096 : i64
    %smax = arith.constant 1000000 : i64
    %k200 = arith.constant 200 : i64
    %k300 = arith.constant 300 : i64
    %k600 = arith.constant 600 : i64
    %k900 = arith.constant 900 : i64
    %csz = layout.size @quic_conn
    %c = llvm.call @alloc_zeroed(%csz) : (i64) -> !llvm.ptr
    layout.store %win, %c, @quic_conn::@max_data : i64, !llvm.ptr
    layout.store %win, %c, @quic_conn::@conn_window : i64, !llvm.ptr
    %data = llvm.call @alloc_zeroed(%rwin) : (i64) -> !llvm.ptr
    %finp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    // Peer reset: 600 bytes received unread, final size 900.
    %s = func.call @quic_st_new(%c0, %c3, %scap, %rwin, %smax, %rwin) : (i64, i64, i64, i64, i64, i64) -> !llvm.ptr
    %g1 = func.call @quic_st_recv(%s, %c0, %data, %k600, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    func.call @qc_stream_consumed(%c, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    %b0 = layout.load %c, @quic_conn::@bytes_read : !llvm.ptr -> i64
    %e1 = func.call @t_expect_eq(%c0, %b0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %g2 = func.call @quic_st_on_reset(%s, %c7, %k900) : (!llvm.ptr, i64, i64) -> i64
    func.call @qc_stream_consumed(%c, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @qc_stream_consumed(%c, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    %b1 = layout.load %c, @quic_conn::@bytes_read : !llvm.ptr -> i64
    %e2 = func.call @t_expect_eq(%e1, %b1, %k900, %c2) : (i64, i64, i64, i64) -> i64
    // 100 bytes of window left < half: MAX_DATA = 900 + 1000.
    %mx = layout.load %c, @quic_conn::@max_data : !llvm.ptr -> i64
    %want = arith.constant 1900 : i64
    %e3 = func.call @t_expect_eq(%e2, %mx, %want, %c3) : (i64, i64, i64, i64) -> i64
    %pend = layout.load %c, @quic_conn::@max_data_pending : !llvm.ptr -> i64
    %e4 = func.call @t_expect_eq(%e3, %pend, %c1, %c4) : (i64, i64, i64, i64) -> i64
    // STOP_SENDING after 300 bytes, 200 more arrive: 500 consumed.
    %s2 = func.call @quic_st_new(%c4, %c3, %scap, %rwin, %smax, %rwin) : (i64, i64, i64, i64, i64, i64) -> !llvm.ptr
    %g3 = func.call @quic_st_recv(%s2, %c0, %data, %k300, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    layout.store %c1, %s2, @quic_stream::@stop_state : i64, !llvm.ptr
    func.call @qc_stream_consumed(%c, %s2) : (!llvm.ptr, !llvm.ptr) -> ()
    %g4 = func.call @quic_st_recv(%s2, %k300, %data, %k200, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    func.call @qc_stream_consumed(%c, %s2) : (!llvm.ptr, !llvm.ptr) -> ()
    %b2 = layout.load %c, @quic_conn::@bytes_read : !llvm.ptr -> i64
    %want2 = arith.constant 1400 : i64
    %e5 = func.call @t_expect_eq(%e4, %b2, %want2, %c5) : (i64, i64, i64, i64) -> i64
    // Reading what was buffered before the stop counts nothing again.
    %rd = func.call @quic_st_read(%s2, %data, %rwin, %finp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %e6 = func.call @t_expect_eq(%e5, %rd, %k300, %c6) : (i64, i64, i64, i64) -> i64
    func.call @qc_stream_consumed(%c, %s2) : (!llvm.ptr, !llvm.ptr) -> ()
    %b3 = layout.load %c, @quic_conn::@bytes_read : !llvm.ptr -> i64
    %e7 = func.call @t_expect_eq(%e6, %b3, %want2, %c7) : (i64, i64, i64, i64) -> i64
    func.call @quic_st_free(%s) : (!llvm.ptr) -> ()
    func.call @quic_st_free(%s2) : (!llvm.ptr) -> ()
    llvm.call @free(%data) : (!llvm.ptr) -> ()
    llvm.call @free(%c) : (!llvm.ptr) -> ()
    return %e7 : i64
  }
  func.func @test_quic_pmtu_search() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %k1200 = arith.constant 1200 : i64
    %k1300 = arith.constant 1300 : i64
    %k1387 = arith.constant 1387 : i64
    %k1293 = arith.constant 1293 : i64
    %k1400 = arith.constant 1400 : i64
    %t = arith.constant true
    %f = arith.constant false
    %t0 = arith.constant 1000000000 : i64
    %csz = layout.size @quic_conn
    %c = llvm.call @alloc_zeroed(%csz) : (i64) -> !llvm.ptr
    layout.store %t0, %c, @quic_conn::@now : i64, !llvm.ptr
    layout.store %c1, %c, @quic_conn::@confirmed : i64, !llvm.ptr
    layout.store %k1200, %c, @quic_conn::@max_dgram : i64, !llvm.ptr
    layout.store %k1400, %c, @quic_conn::@peer_max_udp : i64, !llvm.ptr
    // ::ffff:192.0.2.1
    %pa = layout.addr %c, @quic_conn::@peer_addr : !llvm.ptr
    %ffff = arith.constant 4294901760 : i32
    %p8 = llvm.getelementptr %pa[8] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %ffff, %p8 {alignment = 1 : i64} : i32, !llvm.ptr
    %ip = arith.constant 16908480 : i32
    %p12 = llvm.getelementptr %pa[12] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %ip, %p12 {alignment = 1 : i64} : i32, !llvm.ptr
    // The ceiling first; nothing more while it is in flight.
    %d1 = func.call @qc_pmtu_due(%c, %t0) : (!llvm.ptr, i64) -> i64
    %e1 = func.call @t_expect_eq(%c0, %d1, %k1400, %c1) : (i64, i64, i64, i64) -> i64
    func.call @qc_pmtu_sent(%c) : (!llvm.ptr) -> ()
    %d2 = func.call @qc_pmtu_due(%c, %t0) : (!llvm.ptr, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %d2, %c0, %c2) : (i64, i64, i64, i64) -> i64
    // Three losses: 1400 fails, the search goes to 1300.
    scf.for %i = %c0 to %c3 step %c1 : i64 {
      func.call @qc_pmtu_lost(%c, %k1400) : (!llvm.ptr, i64) -> ()
      %again = func.call @qc_pmtu_due(%c, %t0) : (!llvm.ptr, i64) -> i64
      func.call @qc_pmtu_sent(%c) : (!llvm.ptr) -> ()
    }
    %e3 = func.call @t_expect_eq(%e2, %c0, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %sz = layout.load %c, @quic_conn::@pmtu_size : !llvm.ptr -> i64
    %e4 = func.call @t_expect_eq(%e3, %sz, %k1300, %c4) : (i64, i64, i64, i64) -> i64
    // Acknowledged probes: 1300, 1350, 1375, 1387, then done.
    %fin = scf.for %i = %c0 to %c4 step %c1 iter_args(%x = %c0) -> (i64) : i64 {
      %s0 = layout.load %c, @quic_conn::@pmtu_size : !llvm.ptr -> i64
      func.call @qc_pmtu_acked(%c, %s0) : (!llvm.ptr, i64) -> ()
      scf.yield %s0 : i64
    }
    %e5 = func.call @t_expect_eq(%e4, %fin, %k1387, %c5) : (i64, i64, i64, i64) -> i64
    %md = layout.load %c, @quic_conn::@max_dgram : !llvm.ptr -> i64
    %e6 = func.call @t_expect_eq(%e5, %md, %k1387, %c6) : (i64, i64, i64, i64) -> i64
    %d3 = func.call @qc_pmtu_due(%c, %t0) : (!llvm.ptr, i64) -> i64
    %e7 = func.call @t_expect_eq(%e6, %d3, %c0, %c7) : (i64, i64, i64, i64) -> i64
    // PMTU_RAISE_TIMER (600 s) restarts the search at the ceiling, now
    // 1472 (the peer allows more; IPv4 over a 1500-byte link).
    %k1472 = arith.constant 1472 : i64
    layout.store %k1472, %c, @quic_conn::@peer_max_udp : i64, !llvm.ptr
    %late = arith.constant 601000000000 : i64
    %t1 = arith.addi %t0, %late : i64
    %d4 = func.call @qc_pmtu_due(%c, %t1) : (!llvm.ptr, i64) -> i64
    %e8 = func.call @t_expect_eq(%e7, %d4, %k1472, %c8) : (i64, i64, i64, i64) -> i64
    // Black hole: two large losses, an acknowledgement, three losses.
    func.call @qc_pmtu_big(%c, %t) : (!llvm.ptr, i1) -> ()
    func.call @qc_pmtu_big(%c, %t) : (!llvm.ptr, i1) -> ()
    func.call @qc_pmtu_big(%c, %f) : (!llvm.ptr, i1) -> ()
    func.call @qc_pmtu_big(%c, %t) : (!llvm.ptr, i1) -> ()
    func.call @qc_pmtu_big(%c, %t) : (!llvm.ptr, i1) -> ()
    %md2 = layout.load %c, @quic_conn::@max_dgram : !llvm.ptr -> i64
    %e9 = func.call @t_expect_eq(%e8, %md2, %k1387, %c9) : (i64, i64, i64, i64) -> i64
    func.call @qc_pmtu_big(%c, %t) : (!llvm.ptr, i1) -> ()
    %md3 = layout.load %c, @quic_conn::@max_dgram : !llvm.ptr -> i64
    %e10 = func.call @t_expect_eq(%e9, %md3, %k1200, %c10) : (i64, i64, i64, i64) -> i64
    %sz2 = layout.load %c, @quic_conn::@pmtu_size : !llvm.ptr -> i64
    %e11 = func.call @t_expect_eq(%e10, %sz2, %k1293, %c11) : (i64, i64, i64, i64) -> i64
    // A new path: 1200 bytes, no search until it is due again.
    layout.store %k1300, %c, @quic_conn::@max_dgram : i64, !llvm.ptr
    func.call @qc_pmtu_reset(%c) : (!llvm.ptr) -> ()
    %md4 = layout.load %c, @quic_conn::@max_dgram : !llvm.ptr -> i64
    %st = layout.load %c, @quic_conn::@pmtu_state : !llvm.ptr -> i64
    %ok4 = arith.cmpi eq, %md4, %k1200 : i64
    %ok5 = arith.cmpi eq, %st, %c0 : i64
    %ok45 = arith.andi %ok4, %ok5 : i1
    %e12 = func.call @t_expect(%e11, %ok45, %c12) : (i64, i1, i64) -> i64
    llvm.call @free(%c) : (!llvm.ptr) -> ()
    return %e12 : i64
  }
}
