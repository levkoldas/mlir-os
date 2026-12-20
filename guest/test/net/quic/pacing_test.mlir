// QUIC pacer (net/quic/recovery.mlir, RFC 9002 §7.7) on a bare
// connection object: rate = 5/4 cwnd / smoothed_rtt, burst capped at
// min(cwnd, 10 datagrams).  With the initial window (12000 bytes, RFC 9002
// §7.2: min(10 x 1200, max(14720, 2 x 1200))) and kInitialRtt 333 ms the
// rate is 15000 bytes per 333 ms, so a 1200-byte datagram after an empty
// bucket waits 1200 x 333 ms / 15000 = 26.64 ms; with a 10 ms RTT it waits
// 800 us.
//
// test_quic_pacing  release times for an empty bucket at both RTTs, the
//                   refill after the computed wait, the burst cap after a
//                   long idle period
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @qr_init(!llvm.ptr)
  func.func private @qr_pace_release(!llvm.ptr, i64, i64) -> i64
  func.func private @cc_cwnd(!llvm.ptr) -> i64
  func.func private @cc_set(!llvm.ptr, i64, i64) -> i64


  func.func @test_quic_pacing() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %size = layout.size @quic_conn
    %mds = arith.constant 1200 : i64
    %t0 = arith.constant 1000000000 : i64
    %c = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    layout.store %t0, %c, @quic_conn::@now : i64, !llvm.ptr
    func.call @qr_init(%c) : (!llvm.ptr) -> ()
    // The cwnd-based rate: CUBIC whatever the boot default (net.cc=).
    %cc = layout.addr %c, @quic_conn::@cc : !llvm.ptr
    %cub = layout.constant @CC_CUBIC
    %sw = func.call @cc_set(%cc, %cub, %t0) : (!llvm.ptr, i64, i64) -> i64
    %cwnd = func.call @cc_cwnd(%cc) : (!llvm.ptr) -> i64
    %w12 = arith.constant 12000 : i64
    %e1 = arith.cmpi eq, %cwnd, %w12 : i64
    %r1 = func.call @t_expect(%c0, %e1, %c1) : (i64, i1, i64) -> i64
    // A full bucket sends at once.
    %a = func.call @qr_pace_release(%c, %t0, %mds) : (!llvm.ptr, i64, i64) -> i64
    %e2 = arith.cmpi eq, %a, %c0 : i64
    %r2 = func.call @t_expect(%r1, %e2, %c2) : (i64, i1, i64) -> i64
    // Empty bucket: 26.64 ms at 333 ms.
    layout.store %c0, %c, @quic_conn::@pace_tokens : i64, !llvm.ptr
    %b = func.call @qr_pace_release(%c, %t0, %mds) : (!llvm.ptr, i64, i64) -> i64
    %wb = arith.subi %b, %t0 : i64
    %want1 = arith.constant 26640000 : i64
    %e3 = arith.cmpi eq, %wb, %want1 : i64
    %r3 = func.call @t_expect(%r2, %e3, %c3) : (i64, i1, i64) -> i64
    // Just after that wait the datagram may go.
    %later = arith.constant 26700000 : i64
    %t1 = arith.addi %t0, %later : i64
    %d = func.call @qr_pace_release(%c, %t1, %mds) : (!llvm.ptr, i64, i64) -> i64
    %e4 = arith.cmpi eq, %d, %c0 : i64
    %r4 = func.call @t_expect(%r3, %e4, %c4) : (i64, i1, i64) -> i64
    // A long pause refills only up to the cap (the initial window).
    %ten = arith.constant 10000000000 : i64
    %t2 = arith.addi %t1, %ten : i64
    %g = func.call @qr_pace_release(%c, %t2, %mds) : (!llvm.ptr, i64, i64) -> i64
    %tok = layout.load %c, @quic_conn::@pace_tokens : !llvm.ptr -> i64
    %e5 = arith.cmpi eq, %tok, %w12 : i64
    %r5 = func.call @t_expect(%r4, %e5, %c5) : (i64, i1, i64) -> i64
    // 10 ms RTT: an empty bucket waits 800 us.
    %rtt = arith.constant 10000000 : i64
    layout.store %rtt, %c, @quic_conn::@rtt_smoothed : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@pace_tokens : i64, !llvm.ptr
    %h = func.call @qr_pace_release(%c, %t2, %mds) : (!llvm.ptr, i64, i64) -> i64
    %wh = arith.subi %h, %t2 : i64
    %want2 = arith.constant 800000 : i64
    %e6 = arith.cmpi eq, %wh, %want2 : i64
    %r6 = func.call @t_expect(%r5, %e6, %c6) : (i64, i1, i64) -> i64
    // Half the wait refills half a datagram: still waiting.
    %half = arith.constant 400000 : i64
    %t3 = arith.addi %t2, %half : i64
    %k = func.call @qr_pace_release(%c, %t3, %mds) : (!llvm.ptr, i64, i64) -> i64
    %e7 = arith.cmpi sgt, %k, %t3 : i64
    %r7 = func.call @t_expect(%r6, %e7, %c7) : (i64, i1, i64) -> i64
    llvm.call @free(%c) : (!llvm.ptr) -> ()
    return %r7 : i64
  }
}
