// TX scheduler tests (net/txsched.mlir).  Each returns 0 on success or the
// code of the first failed check.  Packets come from pkt_alloc with len
// (+16) set directly; the test keeps a packet id at +104 (csum_start, not
// used by the scheduler).  Expected values come from a host Python model of
// the scheduler (DRR as in Shreedhar & Varghese / Linux sch_drr, nanobyte
// token buckets, and the RFC 8289 CoDel model of core/qdelay_test).
//
// test_txsched_drr_order    quantum 1500, equal weights, class 0 3 x 1000 B,
//                           class 1 4 x 400 B: send order 0 10 11 12 1 2 13
//                           (DRR rounds with deficit carry-over; replaces
//                           the drr byte-fair ordering test).
// test_txsched_drr_weights  weights 1:3, class 0 600 B and class 1 1500 B
//                           packets kept backlogged over 4000 dequeues:
//                           exactly 1819 / 2181 packets, 1091400 / 3271500
//                           bytes, and the byte ratio within 2% of 1:3.
// test_txsched_shaping      rate 10^6 B/s, burst 3000 B, 1000 B packets: a
//                           3-packet burst, then one packet per ms exactly at
//                           txs_next_ns (not 1 ns before), refill capped at
//                           the burst after idle periods (replaces the
//                           tokenbucket refill/burst test).
// test_txsched_mixed        shaped class with packets larger than its burst
//                           (served on a full bucket, debt repaid at rate)
//                           next to an unshaped class that is served while
//                           the shaped one waits; txs_next_ns 0 / time / -1.
// test_txsched_limits       argument validation, byte limit (push-out of the
//                           fattest flow's head, stat 3; an over-long packet
//                           is refused and not taken), destroy with a
//                           backlog.
// test_txsched_codel        one class, 1000 B packets every 5 ms (2x
//                           overload) for 400 ms, 10 ms service, then
//                           underload from 600 ms: CoDel drops 13 packets
//                           (ids 12 23 32 38 44 50 55 60 64 69 73 77 81),
//                           leaves the drop state at 710 ms and drops
//                           nothing afterwards; exact delivery sequence.
// test_txsched_fq           FQ-CoDel inside one class (perturbation 0; the
//                           flow hashes 100 and 1-6, 8, 9 fall into distinct
//                           buckets): a heavy flow of 40 x 1000 B queued
//                           first, then 8 light flows of one 200 B packet:
//                           every light packet leaves within the first 10
//                           dequeues (a FIFO class would send them 41st to
//                           48th); with the limit full a light packet pushes
//                           out the heavy flow's head instead of being
//                           refused, and leaves first (new flow).
// test_txsched_edt          departure times with slack 100 us: a flow due
//                           at 1000 / 1050 / 1200 us is throttled while a
//                           due packet of another flow leaves; txs_next_ns
//                           900 us; at 950 us the first two leave in one
//                           batch, the third waits until 1100 us; a
//                           departure beyond the 1 s horizon is refused
//                           (stat 4); bad pacing arguments -EINVAL.
// test_txsched_shares       soft shares and the reserve: limit 10000, class
//                           1 weight 7 of 14 (guarantee 3750): class 0
//                           alone borrows the whole limit; class 1 then
//                           pushes out class 0 packets while inside its
//                           guarantee, and class 0 traffic pushes out its
//                           own packets; class 1 keeps all 4.
// test_txsched_gso          quantum 1514, one class, one flow of 16 GSO
//                           packets of 65226 B, seven rounds: FIFO order,
//                           112 sent; prints TSC cycles per dequeue (best
//                           round):
//                             bench: txsched GSO 64 KB dequeue N cycles
module {
  llvm.func @pkt_alloc() -> !llvm.ptr
  llvm.func @pkt_free(!llvm.ptr)
  llvm.func @txs_create(i64, i64) -> !llvm.ptr
  llvm.func @txs_set_pacing(!llvm.ptr, i64, i64) -> i64
  llvm.func @txs_destroy(!llvm.ptr)
  llvm.func @txs_set_class(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @txs_set_limit(!llvm.ptr, i64)
  llvm.func @txs_enqueue(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @txs_dequeue(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @txs_next_ns(!llvm.ptr, i64) -> i64
  llvm.func @txs_backlog(!llvm.ptr) -> i64
  llvm.func @txs_stat(!llvm.ptr, i64) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @m_gso0("bench: txsched GSO 64 KB dequeue \00")
  llvm.mlir.global internal constant @m_gso1(" cycles\0A\00")

  llvm.mlir.global internal constant @tst_codel_seq(dense<[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 25, 26, 27, 28, 29, 30, 31, 33, 34, 35, 36, 37, 39, 40, 41, 42, 43, 45, 46, 47, 48, 49, 51, 52, 53, 54, 56, 57, 58, 59, 61, 62, 63, 65, 66, 67, 68, 70, 71, 72, 74, 75, 76, 78, 79, 80, 82, 83, 84, 85, 86, 87, -1, 88, -1, 89, -1, 90, -1, 91, -1, 92, -1, 93, -1, 94, -1, 95, -1, 96, -1, 97, -1, 98, -1, 99, -1]> : tensor<100xi64>) {addr_space = 0 : i32} : !llvm.array<100 x i64>

  // Keeps the first failure: acc if already set, else code when !ok.
  func.func private @tst_chk(%acc: i64, %ok: i1, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %t = arith.constant true
    %fresh = arith.cmpi eq, %acc, %c0 : i64
    %bad = arith.xori %ok, %t : i1
    %set = arith.andi %fresh, %bad : i1
    %r = arith.select %set, %code, %acc : i64
    return %r : i64
  }

  // Allocates a packet of `len` bytes with test id `id` and departure
  // time `dep` and enqueues it in class cls, flow `flow`.  Returns the
  // txs_enqueue result (the packet is freed when it was not taken), or
  // -1000 when no packet could be allocated.
  func.func private @tst_enq_f(%ts: !llvm.ptr, %len: i64, %id: i64, %cls: i64, %flow: i64, %dep: i64, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %nomem = arith.constant -1000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %p = llvm.call @pkt_alloc() : () -> !llvm.ptr
    %ok = llvm.icmp "ne" %p, %null : !llvm.ptr
    %r = scf.if %ok -> (i64) {
      layout.store %len, %p, @pkt::@len : i64, !llvm.ptr
      layout.store %id, %p, @pkt::@csum_start : i64, !llvm.ptr
      layout.store %dep, %p, @pkt::@tstamp : i64, !llvm.ptr
      %e = llvm.call @txs_enqueue(%ts, %p, %cls, %flow, %now) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      %nt = arith.cmpi ne, %e, %c0 : i64
      scf.if %nt {
        llvm.call @pkt_free(%p) : (!llvm.ptr) -> ()
      }
      scf.yield %e : i64
    } else {
      scf.yield %nomem : i64
    }
    return %r : i64
  }

  // One flow per class (flow hash = class), departure now.
  func.func private @tst_enq(%ts: !llvm.ptr, %len: i64, %id: i64, %cls: i64, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %e = func.call @tst_enq_f(%ts, %len, %id, %cls, %cls, %c0, %now) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    return %e : i64
  }

  func.func private @tst_enq_ok(%ts: !llvm.ptr, %len: i64, %id: i64, %cls: i64, %now: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %e = func.call @tst_enq(%ts, %len, %id, %cls, %now) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    return %ok : i1
  }

  // Dequeues at `now`; true when the packet id is `want` (-1: null).  The
  // packet is freed.
  func.func private @tst_deq_is(%ts: !llvm.ptr, %now: i64, %want: i64) -> i1 {
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %id = func.call @tst_deq(%ts, %now) : (!llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %id, %want : i64
    return %ok : i1
  }

  // Dequeues at `now`: the packet's test id (freed) or -1 for null.
  func.func private @tst_deq(%ts: !llvm.ptr, %now: i64) -> i64 {
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %p = llvm.call @txs_dequeue(%ts, %now) : (!llvm.ptr, i64) -> !llvm.ptr
    %got = llvm.icmp "ne" %p, %null : !llvm.ptr
    %id = scf.if %got -> (i64) {
      %v = layout.load %p, @pkt::@csum_start : !llvm.ptr -> i64
      llvm.call @pkt_free(%p) : (!llvm.ptr) -> ()
      scf.yield %v : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %id : i64
  }

  func.func private @tst_next_is(%ts: !llvm.ptr, %now: i64, %want: i64) -> i1 {
    %n = llvm.call @txs_next_ns(%ts, %now) : (!llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %n, %want : i64
    return %ok : i1
  }

  // txs_stat 0..3 == (a, b, c, d).
  func.func private @tst_stats_are(%ts: !llvm.ptr, %a: i64, %b: i64, %c: i64, %d: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %s0 = llvm.call @txs_stat(%ts, %c0) : (!llvm.ptr, i64) -> i64
    %s1 = llvm.call @txs_stat(%ts, %c1) : (!llvm.ptr, i64) -> i64
    %s2 = llvm.call @txs_stat(%ts, %c2) : (!llvm.ptr, i64) -> i64
    %s3 = llvm.call @txs_stat(%ts, %c3) : (!llvm.ptr, i64) -> i64
    %o0 = arith.cmpi eq, %s0, %a : i64
    %o1 = arith.cmpi eq, %s1, %b : i64
    %o2 = arith.cmpi eq, %s2, %c : i64
    %o3 = arith.cmpi eq, %s3, %d : i64
    %o01 = arith.andi %o0, %o1 : i1
    %o23 = arith.andi %o2, %o3 : i1
    %ok = arith.andi %o01, %o23 : i1
    return %ok : i1
  }

  func.func @test_txsched_drr_order() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c14 = arith.constant 14 : i64
    %cm1 = arith.constant -1 : i64
    %q = arith.constant 1500 : i64
    %l1000 = arith.constant 1000 : i64
    %l400 = arith.constant 400 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ts = llvm.call @txs_create(%q, %c0) : (i64, i64) -> !llvm.ptr
    %tok = llvm.icmp "ne" %ts, %null : !llvm.ptr
    %r = scf.if %tok -> (i64) {
      %e1 = scf.for %i = %c0 to %c3 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
        %ok = func.call @tst_enq_ok(%ts, %l1000, %i, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
        %en = func.call @tst_chk(%e, %ok, %c1) : (i64, i1, i64) -> i64
        scf.yield %en : i64
      }
      %e2 = scf.for %i = %c10 to %c14 step %c1 iter_args(%e = %e1) -> (i64) : i64 {
        %ok = func.call @tst_enq_ok(%ts, %l400, %i, %c1, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
        %en = func.call @tst_chk(%e, %ok, %c2) : (i64, i1, i64) -> i64
        scf.yield %en : i64
      }
      %bl = llvm.call @txs_backlog(%ts) : (!llvm.ptr) -> i64
      %w4600 = arith.constant 4600 : i64
      %blok = arith.cmpi eq, %bl, %w4600 : i64
      %e3 = func.call @tst_chk(%e2, %blok, %c3) : (i64, i1, i64) -> i64
      %n0 = func.call @tst_next_is(%ts, %c0, %c0) : (!llvm.ptr, i64, i64) -> i1
      %e4 = func.call @tst_chk(%e3, %n0, %c4) : (i64, i1, i64) -> i64
      %d0 = func.call @tst_deq_is(%ts, %c0, %c0) : (!llvm.ptr, i64, i64) -> i1
      %d1 = func.call @tst_deq_is(%ts, %c0, %c10) : (!llvm.ptr, i64, i64) -> i1
      %w11 = arith.constant 11 : i64
      %w12 = arith.constant 12 : i64
      %w13 = arith.constant 13 : i64
      %d2 = func.call @tst_deq_is(%ts, %c0, %w11) : (!llvm.ptr, i64, i64) -> i1
      %d3 = func.call @tst_deq_is(%ts, %c0, %w12) : (!llvm.ptr, i64, i64) -> i1
      %d4 = func.call @tst_deq_is(%ts, %c0, %c1) : (!llvm.ptr, i64, i64) -> i1
      %d5 = func.call @tst_deq_is(%ts, %c0, %c2) : (!llvm.ptr, i64, i64) -> i1
      %d6 = func.call @tst_deq_is(%ts, %c0, %w13) : (!llvm.ptr, i64, i64) -> i1
      %d7 = func.call @tst_deq_is(%ts, %c0, %cm1) : (!llvm.ptr, i64, i64) -> i1
      %a1 = arith.andi %d0, %d1 : i1
      %a2 = arith.andi %a1, %d2 : i1
      %a3 = arith.andi %a2, %d3 : i1
      %a4 = arith.andi %a3, %d4 : i1
      %a5 = arith.andi %a4, %d5 : i1
      %a6 = arith.andi %a5, %d6 : i1
      %a7 = arith.andi %a6, %d7 : i1
      %e5 = func.call @tst_chk(%e4, %a7, %c5) : (i64, i1, i64) -> i64
      %st = func.call @tst_stats_are(%ts, %c7, %c7, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %bl2 = llvm.call @txs_backlog(%ts) : (!llvm.ptr) -> i64
      %bl2ok = arith.cmpi eq, %bl2, %c0 : i64
      %nx = func.call @tst_next_is(%ts, %c0, %cm1) : (!llvm.ptr, i64, i64) -> i1
      %f1 = arith.andi %st, %bl2ok : i1
      %f2 = arith.andi %f1, %nx : i1
      %c6 = arith.constant 6 : i64
      %e6 = func.call @tst_chk(%e5, %f2, %c6) : (i64, i1, i64) -> i64
      llvm.call @txs_destroy(%ts) : (!llvm.ptr) -> ()
      scf.yield %e6 : i64
    } else {
      scf.yield %c7 : i64
    }
    return %r : i64
  }

  func.func @test_txsched_drr_weights() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c100 = arith.constant 100 : i64
    %q = arith.constant 1500 : i64
    %l600 = arith.constant 600 : i64
    %l1500 = arith.constant 1500 : i64
    %n = arith.constant 4000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ts = llvm.call @txs_create(%q, %c0) : (i64, i64) -> !llvm.ptr
    %tok = llvm.icmp "ne" %ts, %null : !llvm.ptr
    %r = scf.if %tok -> (i64) {
      %sc = llvm.call @txs_set_class(%ts, %c1, %c3, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %scok = arith.cmpi eq, %sc, %c0 : i64
      %e0 = func.call @tst_chk(%c0, %scok, %c1) : (i64, i1, i64) -> i64
      %e1 = scf.for %i = %c0 to %c4 step %c1 iter_args(%e = %e0) -> (i64) : i64 {
        %ok0 = func.call @tst_enq_ok(%ts, %l600, %i, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
        %id1 = arith.addi %i, %c10 : i64
        %ok1 = func.call @tst_enq_ok(%ts, %l1500, %id1, %c1, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
        %ok = arith.andi %ok0, %ok1 : i1
        %en = func.call @tst_chk(%e, %ok, %c2) : (i64, i1, i64) -> i64
        scf.yield %en : i64
      }
      // Each sent packet goes straight back into its class (identified by
      // its length), so both classes stay backlogged.
      %res:5 = scf.for %i = %c0 to %n step %c1 iter_args(%b0 = %c0, %b1 = %c0, %n0 = %c0, %n1 = %c0, %e = %e1) -> (i64, i64, i64, i64, i64) : i64 {
        %p = llvm.call @txs_dequeue(%ts, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
        %got = llvm.icmp "ne" %p, %null : !llvm.ptr
        %st:5 = scf.if %got -> (i64, i64, i64, i64, i64) {
          %len = layout.load %p, @pkt::@len : !llvm.ptr -> i64
          %is1 = arith.cmpi eq, %len, %l1500 : i64
          %cls = arith.select %is1, %c1, %c0 : i64
          %re = llvm.call @txs_enqueue(%ts, %p, %cls, %cls, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
          %reok = arith.cmpi eq, %re, %c0 : i64
          %ee = func.call @tst_chk(%e, %reok, %c3) : (i64, i1, i64) -> i64
          %nb1 = arith.addi %b1, %len : i64
          %nb0 = arith.addi %b0, %len : i64
          %nn1 = arith.addi %n1, %c1 : i64
          %nn0 = arith.addi %n0, %c1 : i64
          %sb0 = arith.select %is1, %b0, %nb0 : i64
          %sb1 = arith.select %is1, %nb1, %b1 : i64
          %sn0 = arith.select %is1, %n0, %nn0 : i64
          %sn1 = arith.select %is1, %nn1, %n1 : i64
          scf.yield %sb0, %sb1, %sn0, %sn1, %ee : i64, i64, i64, i64, i64
        } else {
          %ee2 = func.call @tst_chk(%e, %got, %c4) : (i64, i1, i64) -> i64
          scf.yield %b0, %b1, %n0, %n1, %ee2 : i64, i64, i64, i64, i64
        }
        scf.yield %st#0, %st#1, %st#2, %st#3, %st#4 : i64, i64, i64, i64, i64
      }
      %wb0 = arith.constant 1091400 : i64
      %wb1 = arith.constant 3271500 : i64
      %wn0 = arith.constant 1819 : i64
      %wn1 = arith.constant 2181 : i64
      %ob0 = arith.cmpi eq, %res#0, %wb0 : i64
      %ob1 = arith.cmpi eq, %res#1, %wb1 : i64
      %on0 = arith.cmpi eq, %res#2, %wn0 : i64
      %on1 = arith.cmpi eq, %res#3, %wn1 : i64
      %ob = arith.andi %ob0, %ob1 : i1
      %on = arith.andi %on0, %on1 : i1
      %e2 = func.call @tst_chk(%res#4, %ob, %c5) : (i64, i1, i64) -> i64
      %e3 = func.call @tst_chk(%e2, %on, %c6) : (i64, i1, i64) -> i64
      // |b1 - 3 b0| * 100 <= 2 * 3 b0
      %b03 = arith.muli %res#0, %c3 : i64
      %diff = arith.subi %res#1, %b03 : i64
      %ndiff = arith.subi %c0, %diff : i64
      %adiff = arith.maxsi %diff, %ndiff : i64
      %lhs = arith.muli %adiff, %c100 : i64
      %rhs = arith.muli %b03, %c2 : i64
      %fair = arith.cmpi sle, %lhs, %rhs : i64
      %e4 = func.call @tst_chk(%e3, %fair, %c7) : (i64, i1, i64) -> i64
      llvm.call @txs_destroy(%ts) : (!llvm.ptr) -> ()
      scf.yield %e4 : i64
    } else {
      scf.yield %c8 : i64
    }
    return %r : i64
  }

  func.func @test_txsched_shaping() -> i64 attributes {test.pure} {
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
    %c20 = arith.constant 20 : i64
    %c25 = arith.constant 25 : i64
    %cm1 = arith.constant -1 : i64
    %q = arith.constant 1500 : i64
    %rate = arith.constant 1000000 : i64
    %burst = arith.constant 3000 : i64
    %l1000 = arith.constant 1000 : i64
    %t1ms = arith.constant 1000000 : i64
    %t1msm = arith.constant 999999 : i64
    %t15 = arith.constant 1500000 : i64
    %t2msm = arith.constant 1999999 : i64
    %t2ms = arith.constant 2000000 : i64
    %t1s = arith.constant 1000000000 : i64
    %t10s = arith.constant 10000000000 : i64
    %t10s1 = arith.constant 10001000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ts = llvm.call @txs_create(%q, %c0) : (i64, i64) -> !llvm.ptr
    %tok = llvm.icmp "ne" %ts, %null : !llvm.ptr
    %r = scf.if %tok -> (i64) {
      %sc = llvm.call @txs_set_class(%ts, %c0, %c1, %rate, %burst) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %scok = arith.cmpi eq, %sc, %c0 : i64
      %e0 = func.call @tst_chk(%c0, %scok, %c1) : (i64, i1, i64) -> i64
      %e1 = scf.for %i = %c0 to %c6 step %c1 iter_args(%e = %e0) -> (i64) : i64 {
        %ok = func.call @tst_enq_ok(%ts, %l1000, %i, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
        %en = func.call @tst_chk(%e, %ok, %c2) : (i64, i1, i64) -> i64
        scf.yield %en : i64
      }
      // Full bucket: a 3-packet burst at t = 0, then nothing.
      %d0 = func.call @tst_deq_is(%ts, %c0, %c0) : (!llvm.ptr, i64, i64) -> i1
      %d1 = func.call @tst_deq_is(%ts, %c0, %c1) : (!llvm.ptr, i64, i64) -> i1
      %d2 = func.call @tst_deq_is(%ts, %c0, %c2) : (!llvm.ptr, i64, i64) -> i1
      %d3 = func.call @tst_deq_is(%ts, %c0, %cm1) : (!llvm.ptr, i64, i64) -> i1
      %a1 = arith.andi %d0, %d1 : i1
      %a2 = arith.andi %a1, %d2 : i1
      %a3 = arith.andi %a2, %d3 : i1
      %e2 = func.call @tst_chk(%e1, %a3, %c3) : (i64, i1, i64) -> i64
      // 1000 bytes at 10^6 B/s: eligible again at exactly 1 ms.
      %n1 = func.call @tst_next_is(%ts, %c0, %t1ms) : (!llvm.ptr, i64, i64) -> i1
      %d4 = func.call @tst_deq_is(%ts, %t1msm, %cm1) : (!llvm.ptr, i64, i64) -> i1
      %d5 = func.call @tst_deq_is(%ts, %t1ms, %c3) : (!llvm.ptr, i64, i64) -> i1
      %n2 = func.call @tst_next_is(%ts, %t1ms, %t2ms) : (!llvm.ptr, i64, i64) -> i1
      %n3 = func.call @tst_next_is(%ts, %t15, %t2ms) : (!llvm.ptr, i64, i64) -> i1
      %d6 = func.call @tst_deq_is(%ts, %t2msm, %cm1) : (!llvm.ptr, i64, i64) -> i1
      %b1 = arith.andi %n1, %d4 : i1
      %b2 = arith.andi %b1, %d5 : i1
      %b3 = arith.andi %b2, %n2 : i1
      %b4 = arith.andi %b3, %n3 : i1
      %b5 = arith.andi %b4, %d6 : i1
      %e3 = func.call @tst_chk(%e2, %b5, %c4) : (i64, i1, i64) -> i64
      // After 1 s idle the bucket holds 3000 (cap), the two left go out.
      %d7 = func.call @tst_deq_is(%ts, %t1s, %c4) : (!llvm.ptr, i64, i64) -> i1
      %d8 = func.call @tst_deq_is(%ts, %t1s, %c5) : (!llvm.ptr, i64, i64) -> i1
      %d9 = func.call @tst_deq_is(%ts, %t1s, %cm1) : (!llvm.ptr, i64, i64) -> i1
      %n4 = func.call @tst_next_is(%ts, %t1s, %cm1) : (!llvm.ptr, i64, i64) -> i1
      %g1 = arith.andi %d7, %d8 : i1
      %g2 = arith.andi %g1, %d9 : i1
      %g3 = arith.andi %g2, %n4 : i1
      %e4 = func.call @tst_chk(%e3, %g3, %c5) : (i64, i1, i64) -> i64
      // Long idle again: still only a 3000-byte burst.
      %e5 = scf.for %i = %c20 to %c25 step %c1 iter_args(%e = %e4) -> (i64) : i64 {
        %ok = func.call @tst_enq_ok(%ts, %l1000, %i, %c0, %t10s) : (!llvm.ptr, i64, i64, i64, i64) -> i1
        %en = func.call @tst_chk(%e, %ok, %c6) : (i64, i1, i64) -> i64
        scf.yield %en : i64
      }
      %w21 = arith.constant 21 : i64
      %w22 = arith.constant 22 : i64
      %h0 = func.call @tst_deq_is(%ts, %t10s, %c20) : (!llvm.ptr, i64, i64) -> i1
      %h1 = func.call @tst_deq_is(%ts, %t10s, %w21) : (!llvm.ptr, i64, i64) -> i1
      %h2 = func.call @tst_deq_is(%ts, %t10s, %w22) : (!llvm.ptr, i64, i64) -> i1
      %h3 = func.call @tst_deq_is(%ts, %t10s, %cm1) : (!llvm.ptr, i64, i64) -> i1
      %n5 = func.call @tst_next_is(%ts, %t10s, %t10s1) : (!llvm.ptr, i64, i64) -> i1
      %k1 = arith.andi %h0, %h1 : i1
      %k2 = arith.andi %k1, %h2 : i1
      %k3 = arith.andi %k2, %h3 : i1
      %k4 = arith.andi %k3, %n5 : i1
      %e6 = func.call @tst_chk(%e5, %k4, %c7) : (i64, i1, i64) -> i64
      %st = func.call @tst_stats_are(%ts, %c11, %c9, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %e7 = func.call @tst_chk(%e6, %st, %c8) : (i64, i1, i64) -> i64
      llvm.call @txs_destroy(%ts) : (!llvm.ptr) -> ()
      scf.yield %e7 : i64
    } else {
      scf.yield %c9 : i64
    }
    return %r : i64
  }

  func.func @test_txsched_mixed() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %cm1 = arith.constant -1 : i64
    %q = arith.constant 1500 : i64
    %rate = arith.constant 1000000 : i64
    %burst = arith.constant 1000 : i64
    %l1500 = arith.constant 1500 : i64
    %l500 = arith.constant 500 : i64
    %t15m = arith.constant 1499999 : i64
    %t15 = arith.constant 1500000 : i64
    %t3 = arith.constant 3000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ts = llvm.call @txs_create(%q, %c0) : (i64, i64) -> !llvm.ptr
    %tok = llvm.icmp "ne" %ts, %null : !llvm.ptr
    %r = scf.if %tok -> (i64) {
      %sc = llvm.call @txs_set_class(%ts, %c0, %c1, %rate, %burst) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %scok = arith.cmpi eq, %sc, %c0 : i64
      %e0 = func.call @tst_chk(%c0, %scok, %c1) : (i64, i1, i64) -> i64
      %e1 = scf.for %i = %c0 to %c3 step %c1 iter_args(%e = %e0) -> (i64) : i64 {
        %ok = func.call @tst_enq_ok(%ts, %l1500, %i, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
        %en = func.call @tst_chk(%e, %ok, %c2) : (i64, i1, i64) -> i64
        scf.yield %en : i64
      }
      %u0 = func.call @tst_enq_ok(%ts, %l500, %c10, %c1, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %u1 = func.call @tst_enq_ok(%ts, %l500, %c11, %c1, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %u01 = arith.andi %u0, %u1 : i1
      %e2 = func.call @tst_chk(%e1, %u01, %c3) : (i64, i1, i64) -> i64
      // A 1500-byte packet on a full 1000-byte bucket goes out (500 debt);
      // the unshaped class fills the gap; then the shaped class waits
      // (1000 + 500) bytes at 10^6 B/s = 1.5 ms per packet.
      %n0 = func.call @tst_next_is(%ts, %c0, %c0) : (!llvm.ptr, i64, i64) -> i1
      %d0 = func.call @tst_deq_is(%ts, %c0, %c0) : (!llvm.ptr, i64, i64) -> i1
      %n1 = func.call @tst_next_is(%ts, %c0, %c0) : (!llvm.ptr, i64, i64) -> i1
      %d1 = func.call @tst_deq_is(%ts, %c0, %c10) : (!llvm.ptr, i64, i64) -> i1
      %d2 = func.call @tst_deq_is(%ts, %c0, %c11) : (!llvm.ptr, i64, i64) -> i1
      %n2 = func.call @tst_next_is(%ts, %c0, %t15) : (!llvm.ptr, i64, i64) -> i1
      %d3 = func.call @tst_deq_is(%ts, %c0, %cm1) : (!llvm.ptr, i64, i64) -> i1
      %a1 = arith.andi %n0, %d0 : i1
      %a2 = arith.andi %a1, %n1 : i1
      %a3 = arith.andi %a2, %d1 : i1
      %a4 = arith.andi %a3, %d2 : i1
      %a5 = arith.andi %a4, %n2 : i1
      %a6 = arith.andi %a5, %d3 : i1
      %e3 = func.call @tst_chk(%e2, %a6, %c4) : (i64, i1, i64) -> i64
      %d4 = func.call @tst_deq_is(%ts, %t15m, %cm1) : (!llvm.ptr, i64, i64) -> i1
      %d5 = func.call @tst_deq_is(%ts, %t15, %c1) : (!llvm.ptr, i64, i64) -> i1
      %n3 = func.call @tst_next_is(%ts, %t15, %t3) : (!llvm.ptr, i64, i64) -> i1
      %d6 = func.call @tst_deq_is(%ts, %t3, %c2) : (!llvm.ptr, i64, i64) -> i1
      %n4 = func.call @tst_next_is(%ts, %t3, %cm1) : (!llvm.ptr, i64, i64) -> i1
      %st = func.call @tst_stats_are(%ts, %c5, %c5, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %b1 = arith.andi %d4, %d5 : i1
      %b2 = arith.andi %b1, %n3 : i1
      %b3 = arith.andi %b2, %d6 : i1
      %b4 = arith.andi %b3, %n4 : i1
      %b5 = arith.andi %b4, %st : i1
      %e4 = func.call @tst_chk(%e3, %b5, %c5) : (i64, i1, i64) -> i64
      llvm.call @txs_destroy(%ts) : (!llvm.ptr) -> ()
      scf.yield %e4 : i64
    } else {
      scf.yield %c6 : i64
    }
    return %r : i64
  }

  func.func @test_txsched_limits() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %enobufs = arith.constant -105 : i64
    %q = arith.constant 1500 : i64
    %rate = arith.constant 1000 : i64
    %bbig = arith.constant 8589934593 : i64
    %lim = arith.constant 2500 : i64
    %l1000 = arith.constant 1000 : i64
    %w2000 = arith.constant 2000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bad = llvm.call @txs_create(%c0, %c0) : (i64, i64) -> !llvm.ptr
    %badok = llvm.icmp "eq" %bad, %null : !llvm.ptr
    %e0 = func.call @tst_chk(%c0, %badok, %c1) : (i64, i1, i64) -> i64
    %ts = llvm.call @txs_create(%q, %c0) : (i64, i64) -> !llvm.ptr
    %tok = llvm.icmp "ne" %ts, %null : !llvm.ptr
    %r = scf.if %tok -> (i64) {
      %s0 = llvm.call @txs_set_class(%ts, %c8, %c1, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %s1 = llvm.call @txs_set_class(%ts, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %s2 = llvm.call @txs_set_class(%ts, %c0, %c1, %rate, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %s3 = llvm.call @txs_set_class(%ts, %c0, %c1, %cm1, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %s4 = llvm.call @txs_set_class(%ts, %c0, %c1, %rate, %bbig) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %s5 = llvm.call @txs_set_class(%ts, %cm1, %c1, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %o0 = arith.cmpi eq, %s0, %einval : i64
      %o1 = arith.cmpi eq, %s1, %einval : i64
      %o2 = arith.cmpi eq, %s2, %einval : i64
      %o3 = arith.cmpi eq, %s3, %einval : i64
      %o4 = arith.cmpi eq, %s4, %einval : i64
      %o5 = arith.cmpi eq, %s5, %einval : i64
      %x1 = arith.andi %o0, %o1 : i1
      %x2 = arith.andi %x1, %o2 : i1
      %x3 = arith.andi %x2, %o3 : i1
      %x4 = arith.andi %x3, %o4 : i1
      %x5 = arith.andi %x4, %o5 : i1
      %e1 = func.call @tst_chk(%e0, %x5, %c2) : (i64, i1, i64) -> i64
      %ec = func.call @tst_enq(%ts, %l1000, %c0, %c8, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %ecok = arith.cmpi eq, %ec, %einval : i64
      %e2 = func.call @tst_chk(%e1, %ecok, %c3) : (i64, i1, i64) -> i64
      // Byte limit 2500: two 1000-byte packets fit; the third is taken and
      // pushes out the head of the fattest flow (its own, packet 1).
      llvm.call @txs_set_limit(%ts, %lim) : (!llvm.ptr, i64) -> ()
      %p1 = func.call @tst_enq(%ts, %l1000, %c1, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %p2 = func.call @tst_enq(%ts, %l1000, %c2, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %p3 = func.call @tst_enq(%ts, %l1000, %c3, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %p1ok = arith.cmpi eq, %p1, %c0 : i64
      %p2ok = arith.cmpi eq, %p2, %c0 : i64
      %p3ok = arith.cmpi eq, %p3, %c0 : i64
      %bl = llvm.call @txs_backlog(%ts) : (!llvm.ptr) -> i64
      %blok = arith.cmpi eq, %bl, %w2000 : i64
      %st = func.call @tst_stats_are(%ts, %c3, %c0, %c0, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %y1 = arith.andi %p1ok, %p2ok : i1
      %y2 = arith.andi %y1, %p3ok : i1
      %y3 = arith.andi %y2, %blok : i1
      %y4 = arith.andi %y3, %st : i1
      %e3 = func.call @tst_chk(%e2, %y4, %c4) : (i64, i1, i64) -> i64
      // Packet 2 is now first; a packet longer than the limit is refused
      // (stat 3, not taken).
      %d1 = func.call @tst_deq_is(%ts, %c0, %c2) : (!llvm.ptr, i64, i64) -> i1
      %l3000 = arith.constant 3000 : i64
      %p4 = func.call @tst_enq(%ts, %l3000, %c4, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %p4ok = arith.cmpi eq, %p4, %enobufs : i64
      %bl2 = llvm.call @txs_backlog(%ts) : (!llvm.ptr) -> i64
      %bl2ok = arith.cmpi eq, %bl2, %l1000 : i64
      %s9 = llvm.call @txs_stat(%ts, %c3) : (!llvm.ptr, i64) -> i64
      %s9ok = arith.cmpi eq, %s9, %c2 : i64
      %z1 = arith.andi %d1, %p4ok : i1
      %z2 = arith.andi %z1, %bl2ok : i1
      %z3 = arith.andi %z2, %s9ok : i1
      %e4 = func.call @tst_chk(%e3, %z3, %c5) : (i64, i1, i64) -> i64
      // Destroy frees the queued packet.
      llvm.call @txs_destroy(%ts) : (!llvm.ptr) -> ()
      scf.yield %e4 : i64
    } else {
      scf.yield %c6 : i64
    }
    return %r : i64
  }

  func.func @test_txsched_codel() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c13 = arith.constant 13 : i64
    %c87 = arith.constant 87 : i64
    %c100 = arith.constant 100 : i64
    %steps = arith.constant 200 : i64
    %q = arith.constant 1500 : i64
    %l1000 = arith.constant 1000 : i64
    %ms5 = arith.constant 5000000 : i64
    %ms10 = arith.constant 10000000 : i64
    %ms20 = arith.constant 20000000 : i64
    %ms400 = arith.constant 400000000 : i64
    %ms600 = arith.constant 600000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %seq = llvm.mlir.addressof @tst_codel_seq : !llvm.ptr
    %ts = llvm.call @txs_create(%q, %c0) : (i64, i64) -> !llvm.ptr
    %tok = llvm.icmp "ne" %ts, %null : !llvm.ptr
    %r = scf.if %tok -> (i64) {
      %res:3 = scf.for %s = %c0 to %steps step %c1 iter_args(%id = %c0, %k = %c0, %e = %c0) -> (i64, i64, i64) : i64 {
        %now = arith.muli %s, %ms5 : i64
        %early = arith.cmpi slt, %now, %ms400 : i64
        %late = arith.cmpi sge, %now, %ms600 : i64
        %m20 = arith.remui %now, %ms20 : i64
        %on20 = arith.cmpi eq, %m20, %c0 : i64
        %late20 = arith.andi %late, %on20 : i1
        %arrive = arith.ori %early, %late20 : i1
        %ne = scf.if %arrive -> (i64) {
          %ok = func.call @tst_enq_ok(%ts, %l1000, %id, %c0, %now) : (!llvm.ptr, i64, i64, i64, i64) -> i1
          %ea = func.call @tst_chk(%e, %ok, %c1) : (i64, i1, i64) -> i64
          scf.yield %ea : i64
        } else {
          scf.yield %e : i64
        }
        %nid0 = arith.addi %id, %c1 : i64
        %nid = arith.select %arrive, %nid0, %id : i64
        %m10 = arith.remui %now, %ms10 : i64
        %serve = arith.cmpi eq, %m10, %c0 : i64
        %out:2 = scf.if %serve -> (i64, i64) {
          %wp = llvm.getelementptr %seq[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %want = llvm.load %wp : !llvm.ptr -> i64
          %ok2 = func.call @tst_deq_is(%ts, %now, %want) : (!llvm.ptr, i64, i64) -> i1
          %code = arith.addi %k, %c100 : i64
          %es = func.call @tst_chk(%ne, %ok2, %code) : (i64, i1, i64) -> i64
          %nk = arith.addi %k, %c1 : i64
          scf.yield %nk, %es : i64, i64
        } else {
          scf.yield %k, %ne : i64, i64
        }
        scf.yield %nid, %out#0, %out#1 : i64, i64, i64
      }
      %okn = arith.cmpi eq, %res#1, %c100 : i64
      %e1 = func.call @tst_chk(%res#2, %okn, %c2) : (i64, i1, i64) -> i64
      %st = func.call @tst_stats_are(%ts, %c100, %c87, %c13, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %bl = llvm.call @txs_backlog(%ts) : (!llvm.ptr) -> i64
      %blok = arith.cmpi eq, %bl, %c0 : i64
      %f = arith.andi %st, %blok : i1
      %e2 = func.call @tst_chk(%e1, %f, %c3) : (i64, i1, i64) -> i64
      llvm.call @txs_destroy(%ts) : (!llvm.ptr) -> ()
      scf.yield %e2 : i64
    } else {
      scf.yield %c4 : i64
    }
    return %r : i64
  }

  // Light-flow hash for i in 0..7: 1-6, 8, 9.
  func.func private @tst_light(%i: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %lo = arith.cmpi slt, %i, %c6 : i64
    %a = arith.addi %i, %c1 : i64
    %b = arith.addi %i, %c2 : i64
    %r = arith.select %lo, %a, %b : i64
    return %r : i64
  }

  func.func @test_txsched_fq() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c40 = arith.constant 40 : i64
    %c48 = arith.constant 48 : i64
    %c100 = arith.constant 100 : i64
    %q = arith.constant 1500 : i64
    %l1000 = arith.constant 1000 : i64
    %l200 = arith.constant 200 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ts = llvm.call @txs_create(%q, %c0) : (i64, i64) -> !llvm.ptr
    %tok = llvm.icmp "ne" %ts, %null : !llvm.ptr
    %r = scf.if %tok -> (i64) {
      %e1 = scf.for %i = %c0 to %c40 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
        %x = func.call @tst_enq_f(%ts, %l1000, %i, %c0, %c100, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
        %en = func.call @t_expect_eq(%e, %x, %c0, %c1) : (i64, i64, i64, i64) -> i64
        scf.yield %en : i64
      }
      %e2 = scf.for %i = %c0 to %c8 step %c1 iter_args(%e = %e1) -> (i64) : i64 {
        %f = func.call @tst_light(%i) : (i64) -> i64
        %id = arith.addi %i, %c100 : i64
        %x = func.call @tst_enq_f(%ts, %l200, %id, %c0, %f, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
        %c2 = arith.constant 2 : i64
        %en = func.call @t_expect_eq(%e, %x, %c0, %c2) : (i64, i64, i64, i64) -> i64
        scf.yield %en : i64
      }
      // Position of the last light packet and number of packets sent.
      %res:2 = scf.for %k = %c0 to %c48 step %c1 iter_args(%last = %c0, %n = %c0) -> (i64, i64) : i64 {
        %id = func.call @tst_deq(%ts, %c0) : (!llvm.ptr, i64) -> i64
        %light = arith.cmpi sge, %id, %c100 : i64
        %nl = arith.select %light, %k, %last : i64
        %got = arith.cmpi sge, %id, %c0 : i64
        %gi = arith.extui %got : i1 to i64
        %n1 = arith.addi %n, %gi : i64
        scf.yield %nl, %n1 : i64, i64
      }
      %early = arith.cmpi slt, %res#0, %c10 : i64
      %c3 = arith.constant 3 : i64
      %e3 = func.call @t_expect(%e2, %early, %c3) : (i64, i1, i64) -> i64
      %c4 = arith.constant 4 : i64
      %e4 = func.call @t_expect_eq(%e3, %res#1, %c48, %c4) : (i64, i64, i64, i64) -> i64
      // Overflow: limit 10000 full of the heavy flow; a light packet is
      // taken and the heavy flow's head (id 200) is pushed out.
      %lim = arith.constant 10000 : i64
      llvm.call @txs_set_limit(%ts, %lim) : (!llvm.ptr, i64) -> ()
      %b0 = arith.constant 200 : i64
      %b10 = arith.constant 210 : i64
      %e5 = scf.for %i = %b0 to %b10 step %c1 iter_args(%e = %e4) -> (i64) : i64 {
        %x = func.call @tst_enq_f(%ts, %l1000, %i, %c0, %c100, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
        %c5 = arith.constant 5 : i64
        %en = func.call @t_expect_eq(%e, %x, %c0, %c5) : (i64, i64, i64, i64) -> i64
        scf.yield %en : i64
      }
      %c3s = arith.constant 3 : i64
      %ov0 = llvm.call @txs_stat(%ts, %c3s) : (!llvm.ptr, i64) -> i64
      %c6 = arith.constant 6 : i64
      %e6 = func.call @t_expect_eq(%e5, %ov0, %c0, %c6) : (i64, i64, i64, i64) -> i64
      %lid = arith.constant 300 : i64
      %x7 = func.call @tst_enq_f(%ts, %l200, %lid, %c0, %c1, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %c7 = arith.constant 7 : i64
      %e7 = func.call @t_expect_eq(%e6, %x7, %c0, %c7) : (i64, i64, i64, i64) -> i64
      %ov1 = llvm.call @txs_stat(%ts, %c3s) : (!llvm.ptr, i64) -> i64
      %e8 = func.call @t_expect_eq(%e7, %ov1, %c1, %c8) : (i64, i64, i64, i64) -> i64
      %bl = llvm.call @txs_backlog(%ts) : (!llvm.ptr) -> i64
      %w9200 = arith.constant 9200 : i64
      %c9 = arith.constant 9 : i64
      %e9 = func.call @t_expect_eq(%e8, %bl, %w9200, %c9) : (i64, i64, i64, i64) -> i64
      // The light flow is new, the heavy one old: 300, then 201, 202.
      %d1 = func.call @tst_deq(%ts, %c0) : (!llvm.ptr, i64) -> i64
      %d2 = func.call @tst_deq(%ts, %c0) : (!llvm.ptr, i64) -> i64
      %d3 = func.call @tst_deq(%ts, %c0) : (!llvm.ptr, i64) -> i64
      %w201 = arith.constant 201 : i64
      %w202 = arith.constant 202 : i64
      %c11 = arith.constant 11 : i64
      %c12 = arith.constant 12 : i64
      %c13 = arith.constant 13 : i64
      %e10 = func.call @t_expect_eq(%e9, %d1, %lid, %c11) : (i64, i64, i64, i64) -> i64
      %e11 = func.call @t_expect_eq(%e10, %d2, %w201, %c12) : (i64, i64, i64, i64) -> i64
      %e12 = func.call @t_expect_eq(%e11, %d3, %w202, %c13) : (i64, i64, i64, i64) -> i64
      llvm.call @txs_destroy(%ts) : (!llvm.ptr) -> ()
      scf.yield %e12 : i64
    } else {
      %c99 = arith.constant 99 : i64
      scf.yield %c99 : i64
    }
    return %r : i64
  }

  func.func @test_txsched_edt() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %enobufs = arith.constant -105 : i64
    %q = arith.constant 1500 : i64
    %l500 = arith.constant 500 : i64
    %us100 = arith.constant 100000 : i64
    %s1 = arith.constant 1000000000 : i64
    %s2 = arith.constant 2000000000 : i64
    %t900 = arith.constant 900000 : i64
    %t950 = arith.constant 950000 : i64
    %t1000 = arith.constant 1000000 : i64
    %t1050 = arith.constant 1050000 : i64
    %t1100 = arith.constant 1100000 : i64
    %t1200 = arith.constant 1200000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ts = llvm.call @txs_create(%q, %c0) : (i64, i64) -> !llvm.ptr
    %tok = llvm.icmp "ne" %ts, %null : !llvm.ptr
    %r = scf.if %tok -> (i64) {
      %bad1 = llvm.call @txs_set_pacing(%ts, %cm1, %s1) : (!llvm.ptr, i64, i64) -> i64
      %bad2 = llvm.call @txs_set_pacing(%ts, %s1, %us100) : (!llvm.ptr, i64, i64) -> i64
      %e1 = func.call @t_expect_eq(%c0, %bad1, %einval, %c1) : (i64, i64, i64, i64) -> i64
      %e2 = func.call @t_expect_eq(%e1, %bad2, %einval, %c2) : (i64, i64, i64, i64) -> i64
      %okp = llvm.call @txs_set_pacing(%ts, %us100, %s1) : (!llvm.ptr, i64, i64) -> i64
      %e3 = func.call @t_expect_eq(%e2, %okp, %c0, %c3) : (i64, i64, i64, i64) -> i64
      %x1 = func.call @tst_enq_f(%ts, %l500, %c1, %c0, %c7, %t1000, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %x2 = func.call @tst_enq_f(%ts, %l500, %c2, %c0, %c7, %t1050, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %x3 = func.call @tst_enq_f(%ts, %l500, %c3, %c0, %c7, %t1200, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %x4 = func.call @tst_enq_f(%ts, %l500, %c4, %c0, %c8, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %xa = arith.ori %x1, %x2 : i64
      %xb = arith.ori %x3, %x4 : i64
      %xc = arith.ori %xa, %xb : i64
      %e4 = func.call @t_expect_eq(%e3, %xc, %c0, %c4) : (i64, i64, i64, i64) -> i64
      // Beyond the horizon: refused, not taken.
      %far = func.call @tst_enq_f(%ts, %l500, %c8, %c0, %c8, %s2, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %c5 = arith.constant 5 : i64
      %e5 = func.call @t_expect_eq(%e4, %far, %enobufs, %c5) : (i64, i64, i64, i64) -> i64
      %hz = llvm.call @txs_stat(%ts, %c4) : (!llvm.ptr, i64) -> i64
      %c6 = arith.constant 6 : i64
      %e6 = func.call @t_expect_eq(%e5, %hz, %c1, %c6) : (i64, i64, i64, i64) -> i64
      %n0 = llvm.call @txs_next_ns(%ts, %c0) : (!llvm.ptr, i64) -> i64
      %e7 = func.call @t_expect_eq(%e6, %n0, %c0, %c7) : (i64, i64, i64, i64) -> i64
      %d1 = func.call @tst_deq(%ts, %c0) : (!llvm.ptr, i64) -> i64
      %e8 = func.call @t_expect_eq(%e7, %d1, %c4, %c8) : (i64, i64, i64, i64) -> i64
      %d2 = func.call @tst_deq(%ts, %c0) : (!llvm.ptr, i64) -> i64
      %c9 = arith.constant 9 : i64
      %e9 = func.call @t_expect_eq(%e8, %d2, %cm1, %c9) : (i64, i64, i64, i64) -> i64
      %n1 = llvm.call @txs_next_ns(%ts, %c0) : (!llvm.ptr, i64) -> i64
      %c10 = arith.constant 10 : i64
      %e10 = func.call @t_expect_eq(%e9, %n1, %t900, %c10) : (i64, i64, i64, i64) -> i64
      %d3 = func.call @tst_deq(%ts, %t950) : (!llvm.ptr, i64) -> i64
      %d4 = func.call @tst_deq(%ts, %t950) : (!llvm.ptr, i64) -> i64
      %d5 = func.call @tst_deq(%ts, %t950) : (!llvm.ptr, i64) -> i64
      %c11 = arith.constant 11 : i64
      %c12 = arith.constant 12 : i64
      %c13 = arith.constant 13 : i64
      %e11 = func.call @t_expect_eq(%e10, %d3, %c1, %c11) : (i64, i64, i64, i64) -> i64
      %e12 = func.call @t_expect_eq(%e11, %d4, %c2, %c12) : (i64, i64, i64, i64) -> i64
      %e13 = func.call @t_expect_eq(%e12, %d5, %cm1, %c13) : (i64, i64, i64, i64) -> i64
      %n2 = llvm.call @txs_next_ns(%ts, %t950) : (!llvm.ptr, i64) -> i64
      %c14 = arith.constant 14 : i64
      %e14 = func.call @t_expect_eq(%e13, %n2, %t1100, %c14) : (i64, i64, i64, i64) -> i64
      %d6 = func.call @tst_deq(%ts, %t1100) : (!llvm.ptr, i64) -> i64
      %c15 = arith.constant 15 : i64
      %e15 = func.call @t_expect_eq(%e14, %d6, %c3, %c15) : (i64, i64, i64, i64) -> i64
      %n3 = llvm.call @txs_next_ns(%ts, %t1100) : (!llvm.ptr, i64) -> i64
      %c16 = arith.constant 16 : i64
      %e16 = func.call @t_expect_eq(%e15, %n3, %cm1, %c16) : (i64, i64, i64, i64) -> i64
      llvm.call @txs_destroy(%ts) : (!llvm.ptr) -> ()
      scf.yield %e16 : i64
    } else {
      %c99 = arith.constant 99 : i64
      scf.yield %c99 : i64
    }
    return %r : i64
  }

  func.func @test_txsched_shares() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c23 = arith.constant 23 : i64
    %q = arith.constant 1500 : i64
    %l1000 = arith.constant 1000 : i64
    %lim = arith.constant 10000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ts = llvm.call @txs_create(%q, %c0) : (i64, i64) -> !llvm.ptr
    %tok = llvm.icmp "ne" %ts, %null : !llvm.ptr
    %r = scf.if %tok -> (i64) {
      llvm.call @txs_set_limit(%ts, %lim) : (!llvm.ptr, i64) -> ()
      %sc = llvm.call @txs_set_class(%ts, %c1, %c7, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %e0 = func.call @t_expect_eq(%c0, %sc, %c0, %c1) : (i64, i64, i64, i64) -> i64
      // Class 0 alone borrows the whole limit: nothing is dropped.
      %e1 = scf.for %i = %c0 to %c10 step %c1 iter_args(%e = %e0) -> (i64) : i64 {
        %x = func.call @tst_enq(%ts, %l1000, %i, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %en = func.call @t_expect_eq(%e, %x, %c0, %c2) : (i64, i64, i64, i64) -> i64
        scf.yield %en : i64
      }
      %ov0 = llvm.call @txs_stat(%ts, %c3) : (!llvm.ptr, i64) -> i64
      %e2 = func.call @t_expect_eq(%e1, %ov0, %c0, %c3) : (i64, i64, i64, i64) -> i64
      // Class 1 within its guarantee pushes out class 0 (ids 0, 1, 2).
      %e3 = scf.for %i = %c20 to %c23 step %c1 iter_args(%e = %e2) -> (i64) : i64 {
        %x = func.call @tst_enq(%ts, %l1000, %i, %c1, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %c4 = arith.constant 4 : i64
        %en = func.call @t_expect_eq(%e, %x, %c0, %c4) : (i64, i64, i64, i64) -> i64
        scf.yield %en : i64
      }
      // Class 0 pays for its own excess (id 3), and again for class 1's
      // fourth packet (id 4).
      %x10 = func.call @tst_enq(%ts, %l1000, %c10, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %x23 = func.call @tst_enq(%ts, %l1000, %c23, %c1, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %xx = arith.ori %x10, %x23 : i64
      %c5 = arith.constant 5 : i64
      %e4 = func.call @t_expect_eq(%e3, %xx, %c0, %c5) : (i64, i64, i64, i64) -> i64
      %ov1 = llvm.call @txs_stat(%ts, %c3) : (!llvm.ptr, i64) -> i64
      %c6 = arith.constant 6 : i64
      %e5 = func.call @t_expect_eq(%e4, %ov1, %c5, %c6) : (i64, i64, i64, i64) -> i64
      %bl = llvm.call @txs_backlog(%ts) : (!llvm.ptr) -> i64
      %e6 = func.call @t_expect_eq(%e5, %bl, %lim, %c7) : (i64, i64, i64, i64) -> i64
      // Drain: 10 packets, 4 of class 1 (ids 20-23), class 0 from id 5.
      %c16 = arith.constant 16 : i64
      %res:3 = scf.for %k = %c0 to %c16 step %c1 iter_args(%n = %c0, %n1 = %c0, %lo = %c20) -> (i64, i64, i64) : i64 {
        %id = func.call @tst_deq(%ts, %c0) : (!llvm.ptr, i64) -> i64
        %got = arith.cmpi sge, %id, %c0 : i64
        %is1 = arith.cmpi sge, %id, %c20 : i64
        %gi = arith.extui %got : i1 to i64
        %i1 = arith.extui %is1 : i1 to i64
        %nn = arith.addi %n, %gi : i64
        %nn1 = arith.addi %n1, %i1 : i64
        %is0 = arith.cmpi ult, %id, %c20 : i64
        %low = arith.minsi %lo, %id : i64
        %nlo = arith.select %is0, %low, %lo : i64
        scf.yield %nn, %nn1, %nlo : i64, i64, i64
      }
      %c8 = arith.constant 8 : i64
      %c9 = arith.constant 9 : i64
      %c11 = arith.constant 11 : i64
      %e7 = func.call @t_expect_eq(%e6, %res#0, %c10, %c8) : (i64, i64, i64, i64) -> i64
      %c4b = arith.constant 4 : i64
      %e8 = func.call @t_expect_eq(%e7, %res#1, %c4b, %c9) : (i64, i64, i64, i64) -> i64
      %c5b = arith.constant 5 : i64
      %e9 = func.call @t_expect_eq(%e8, %res#2, %c5b, %c11) : (i64, i64, i64, i64) -> i64
      llvm.call @txs_destroy(%ts) : (!llvm.ptr) -> ()
      scf.yield %e9 : i64
    } else {
      %c99 = arith.constant 99 : i64
      scf.yield %c99 : i64
    }
    return %r : i64
  }

  func.func @test_txsched_gso() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %q = arith.constant 1514 : i64
    %gso = arith.constant 65226 : i64
    %max = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ts = llvm.call @txs_create(%q, %c0) : (i64, i64) -> !llvm.ptr
    %tok = llvm.icmp "ne" %ts, %null : !llvm.ptr
    %r = scf.if %tok -> (i64) {
      %res:2 = scf.for %k = %c0 to %c7 step %c1 iter_args(%e = %c0, %best = %max) -> (i64, i64) : i64 {
        %e1 = scf.for %i = %c0 to %c16 step %c1 iter_args(%ei = %e) -> (i64) : i64 {
          %x = func.call @tst_enq(%ts, %gso, %i, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          %en = func.call @t_expect_eq(%ei, %x, %c0, %c1) : (i64, i64, i64, i64) -> i64
          scf.yield %en : i64
        }
        %t0 = native.rdtsc
        %e2 = scf.for %i = %c0 to %c16 step %c1 iter_args(%ei = %e1) -> (i64) : i64 {
          %id = func.call @tst_deq(%ts, %c0) : (!llvm.ptr, i64) -> i64
          %en = func.call @t_expect_eq(%ei, %id, %i, %c2) : (i64, i64, i64, i64) -> i64
          scf.yield %en : i64
        }
        %t1 = native.rdtsc
        %d = arith.subi %t1, %t0 : i64
        %b1 = arith.minui %best, %d : i64
        scf.yield %e2, %b1 : i64, i64
      }
      %sent = llvm.call @txs_stat(%ts, %c1) : (!llvm.ptr, i64) -> i64
      %w = arith.constant 112 : i64
      %e3 = func.call @t_expect_eq(%res#0, %sent, %w, %c3) : (i64, i64, i64, i64) -> i64
      %per = arith.divui %res#1, %c16 : i64
      %m0 = llvm.mlir.addressof @m_gso0 : !llvm.ptr
      llvm.call @puts(%m0) : (!llvm.ptr) -> ()
      llvm.call @putu64(%per) : (i64) -> ()
      %m1 = llvm.mlir.addressof @m_gso1 : !llvm.ptr
      llvm.call @puts(%m1) : (!llvm.ptr) -> ()
      llvm.call @txs_destroy(%ts) : (!llvm.ptr) -> ()
      scf.yield %e3 : i64
    } else {
      %c99 = arith.constant 99 : i64
      scf.yield %c99 : i64
    }
    return %r : i64
  }
}
