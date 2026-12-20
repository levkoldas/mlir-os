// Unit tests of the QUIC stream buffers (net/quic/stream.mlir).
//
// test_quic_stream   send ring limits, new data within MAX_STREAM_DATA,
//                    retransmission before new data, acknowledgements
//                    freeing the ring (and requesting on_writable), FIN
//                    handling; receive reassembly, final size and flow
//                    control errors, window updates, CRYPTO buffer limit
// Each returns 0 or the number of the first failing check.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  func.func private @quic_st_new(i64, i64, i64, i64, i64, i64) -> !llvm.ptr
  func.func private @quic_st_free(!llvm.ptr)
  func.func private @quic_st_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @quic_st_finish(!llvm.ptr)
  func.func private @quic_st_take(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @quic_st_copy(!llvm.ptr, i64, i64, !llvm.ptr)
  func.func private @quic_st_on_ack(!llvm.ptr, i64, i64, i64) -> i64
  func.func private @quic_st_on_lost(!llvm.ptr, i64, i64, i64)
  func.func private @quic_st_recv(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  func.func private @quic_st_read(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @quic_st_readable(!llvm.ptr) -> i1
  func.func private @quic_st_blocked(!llvm.ptr) -> i1
  func.func private @quic_st_send_done(!llvm.ptr) -> i1
  func.func private @quic_st_recv_done(!llvm.ptr) -> i1
  func.func private @quic_st_on_reset(!llvm.ptr, i64, i64) -> i64

  // Byte i of the test data.
  func.func private @fill(%p: !llvm.ptr, %n: i64, %base: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %v = arith.addi %i, %base : i64
      %x = arith.muli %v, %c7 : i64
      %b = arith.trunci %x : i64 to i8
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %q : i8, !llvm.ptr
    }
    return
  }

  // Takes one chunk: (kind, off, len, fin).
  func.func private @take(%s: !llvm.ptr, %max: i64, %credit: i64) -> (i64, i64, i64, i64) {
    %c3 = arith.constant 3 : i64
    %v = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %p1 = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %v[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %k = func.call @quic_st_take(%s, %max, %credit, %v, %p1, %p2) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %o = llvm.load %v : !llvm.ptr -> i64
    %l = llvm.load %p1 : !llvm.ptr -> i64
    %f = llvm.load %p2 : !llvm.ptr -> i64
    return %k, %o, %l, %f : i64, i64, i64, i64
  }

  func.func @test_quic_stream() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c50 = arith.constant 50 : i64
    %c100 = arith.constant 100 : i64
    %c150 = arith.constant 150 : i64
    %c1000 = arith.constant 1000 : i64
    %c2000 = arith.constant 2000 : i64
    %c3000 = arith.constant 3000 : i64
    %c4096 = arith.constant 4096 : i64
    %c5000 = arith.constant 5000 : i64
    %big = arith.constant 1000000 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %m3 = arith.constant -3 : i64
    %t = arith.constant true
    %data = llvm.call @alloc_zeroed(%c5000) : (i64) -> !llvm.ptr
    %got = llvm.call @alloc_zeroed(%c5000) : (i64) -> !llvm.ptr
    %finp = llvm.call @alloc_zeroed(%c10) : (i64) -> !llvm.ptr
    func.call @fill(%data, %c5000, %c0) : (!llvm.ptr, i64, i64) -> ()
    // Bidirectional stream 4: 4 KiB ring and window, MAX_STREAM_DATA 3000.
    %s = func.call @quic_st_new(%c4, %c3, %c4096, %c4096, %c3000, %c4096) : (i64, i64, i64, i64, i64, i64) -> !llvm.ptr
    %w1 = func.call @quic_st_write(%s, %data, %c5000) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %r1 = func.call @t_expect_eq(%c0, %w1, %c4096, %c1) : (i64, i64, i64, i64) -> i64
    %k1:4 = func.call @take(%s, %c1000, %big) : (!llvm.ptr, i64, i64) -> (i64, i64, i64, i64)
    %k2:4 = func.call @take(%s, %c1000, %big) : (!llvm.ptr, i64, i64) -> (i64, i64, i64, i64)
    %k3:4 = func.call @take(%s, %c5000, %big) : (!llvm.ptr, i64, i64) -> (i64, i64, i64, i64)
    %r2 = func.call @t_expect_eq(%r1, %k1#2, %c1000, %c2) : (i64, i64, i64, i64) -> i64
    %r3 = func.call @t_expect_eq(%r2, %k2#1, %c1000, %c3) : (i64, i64, i64, i64) -> i64
    // MAX_STREAM_DATA caps the third chunk at 3000.
    %r4 = func.call @t_expect_eq(%r3, %k3#2, %c1000, %c4) : (i64, i64, i64, i64) -> i64
    %k4:4 = func.call @take(%s, %c5000, %big) : (!llvm.ptr, i64, i64) -> (i64, i64, i64, i64)
    %c5 = arith.constant 5 : i64
    %r5 = func.call @t_expect_eq(%r4, %k4#0, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %blk = func.call @quic_st_blocked(%s) : (!llvm.ptr) -> i1
    %c6 = arith.constant 6 : i64
    %r6 = func.call @t_expect(%r5, %blk, %c6) : (i64, i1, i64) -> i64
    // Lost [1000,2000) is resent first (kind 1) with the same bytes.
    func.call @quic_st_on_lost(%s, %c1000, %c1000, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    %k5:4 = func.call @take(%s, %c5000, %big) : (!llvm.ptr, i64, i64) -> (i64, i64, i64, i64)
    %r7 = func.call @t_expect_eq(%r6, %k5#0, %c1, %c7) : (i64, i64, i64, i64) -> i64
    %c8 = arith.constant 8 : i64
    %r8 = func.call @t_expect_eq(%r7, %k5#1, %c1000, %c8) : (i64, i64, i64, i64) -> i64
    func.call @quic_st_copy(%s, %c1000, %c1000, %got) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
    %d1000 = llvm.getelementptr %data[1000] : (!llvm.ptr) -> !llvm.ptr, i8
    %cmp = llvm.call @memcmp(%got, %d1000, %c1000) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z32 = arith.constant 0 : i32
    %same = arith.cmpi eq, %cmp, %z32 : i32
    %c9 = arith.constant 9 : i64
    %r9 = func.call @t_expect(%r8, %same, %c9) : (i64, i1, i64) -> i64
    // Acks out of order; the ring frees once [0,3000) is contiguous.
    %a1 = func.call @quic_st_on_ack(%s, %c0, %c1000, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %a2 = func.call @quic_st_on_ack(%s, %c2000, %c1000, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %w2 = func.call @quic_st_write(%s, %data, %c5000) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %r10 = func.call @t_expect_eq(%r9, %w2, %c1000, %c10) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @quic_st_on_ack(%s, %c1000, %c1000, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %w3 = func.call @quic_st_write(%s, %data, %c5000) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %c11 = arith.constant 11 : i64
    %r11 = func.call @t_expect_eq(%r10, %w3, %c2000, %c11) : (i64, i64, i64, i64) -> i64
    // FIN with the last chunk once MAX_STREAM_DATA allows everything.
    func.call @quic_st_finish(%s) : (!llvm.ptr) -> ()
    %smax = layout.addr %s, @quic_stream::@s_max : !llvm.ptr
    llvm.store %big, %smax : i64, !llvm.ptr
    %k6:4 = func.call @take(%s, %big, %big) : (!llvm.ptr, i64, i64) -> (i64, i64, i64, i64)
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %r12 = func.call @t_expect_eq(%r11, %k6#1, %c3000, %c12) : (i64, i64, i64, i64) -> i64
    %r13 = func.call @t_expect_eq(%r12, %k6#3, %c1, %c13) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @quic_st_on_ack(%s, %c3000, %k6#2, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
    %sd = func.call @quic_st_send_done(%s) : (!llvm.ptr) -> i1
    %c14 = arith.constant 14 : i64
    %r14 = func.call @t_expect(%r13, %sd, %c14) : (i64, i1, i64) -> i64
    // Receive: a gap, then the hole filled.
    %d100 = llvm.getelementptr %data[100] : (!llvm.ptr) -> !llvm.ptr, i8
    %g1 = func.call @quic_st_recv(%s, %c100, %d100, %c50, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %rd1 = func.call @quic_st_readable(%s) : (!llvm.ptr) -> i1
    %nrd1 = arith.xori %rd1, %t : i1
    %c15 = arith.constant 15 : i64
    %r15 = func.call @t_expect(%r14, %nrd1, %c15) : (i64, i1, i64) -> i64
    %g2 = func.call @quic_st_recv(%s, %c0, %data, %c100, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %c16 = arith.constant 16 : i64
    %r16 = func.call @t_expect_eq(%r15, %g2, %c0, %c16) : (i64, i64, i64, i64) -> i64
    %n = func.call @quic_st_read(%s, %got, %c5000, %finp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %c17 = arith.constant 17 : i64
    %r17 = func.call @t_expect_eq(%r16, %n, %c150, %c17) : (i64, i64, i64, i64) -> i64
    %cmp2 = llvm.call @memcmp(%got, %data, %c150) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %same2 = arith.cmpi eq, %cmp2, %z32 : i32
    %c18 = arith.constant 18 : i64
    %r18 = func.call @t_expect(%r17, %same2, %c18) : (i64, i1, i64) -> i64
    // FIN at 210; data beyond it, or a different final size, is an error.
    %c200 = arith.constant 200 : i64
    %c300 = arith.constant 300 : i64
    %d200 = llvm.getelementptr %data[200] : (!llvm.ptr) -> !llvm.ptr, i8
    %g3 = func.call @quic_st_recv(%s, %c200, %d200, %c10, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %g4 = func.call @quic_st_recv(%s, %c300, %d200, %c1, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %c19 = arith.constant 19 : i64
    %r19 = func.call @t_expect_eq(%r18, %g4, %m2, %c19) : (i64, i64, i64, i64) -> i64
    %g5 = func.call @quic_st_recv(%s, %c150, %d200, %c50, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %c20 = arith.constant 20 : i64
    %r20 = func.call @t_expect_eq(%r19, %g5, %m2, %c20) : (i64, i64, i64, i64) -> i64
    %d150 = llvm.getelementptr %data[150] : (!llvm.ptr) -> !llvm.ptr, i8
    %g6 = func.call @quic_st_recv(%s, %c150, %d150, %c50, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %n2 = func.call @quic_st_read(%s, %got, %c5000, %finp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %fin = llvm.load %finp : !llvm.ptr -> i64
    %c60 = arith.constant 60 : i64
    %c21 = arith.constant 21 : i64
    %c22 = arith.constant 22 : i64
    %r21 = func.call @t_expect_eq(%r20, %n2, %c60, %c21) : (i64, i64, i64, i64) -> i64
    %r22 = func.call @t_expect_eq(%r21, %fin, %c1, %c22) : (i64, i64, i64, i64) -> i64
    %rdn = func.call @quic_st_recv_done(%s) : (!llvm.ptr) -> i1
    %c23 = arith.constant 23 : i64
    %r23 = func.call @t_expect(%r22, %rdn, %c23) : (i64, i1, i64) -> i64
    func.call @quic_st_free(%s) : (!llvm.ptr) -> ()
    // Flow control: beyond MAX_STREAM_DATA (4096) is an error; reading
    // past half the window moves the limit (r_max at +176, flag at +216).
    %u = func.call @quic_st_new(%c7, %c3, %c4096, %c4096, %c3000, %c4096) : (i64, i64, i64, i64, i64, i64) -> !llvm.ptr
    %g7 = func.call @quic_st_recv(%u, %c4096, %data, %c10, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %c24 = arith.constant 24 : i64
    %r24 = func.call @t_expect_eq(%r23, %g7, %m1, %c24) : (i64, i64, i64, i64) -> i64
    %g8 = func.call @quic_st_recv(%u, %c0, %data, %c3000, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %c25 = arith.constant 25 : i64
    %r25 = func.call @t_expect_eq(%r24, %g8, %c3000, %c25) : (i64, i64, i64, i64) -> i64
    %n3 = func.call @quic_st_read(%u, %got, %c5000, %finp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %rmaxp = layout.addr %u, @quic_stream::@r_max : !llvm.ptr
    %rmax = llvm.load %rmaxp : !llvm.ptr -> i64
    %want = arith.addi %c3000, %c4096 : i64
    %c26 = arith.constant 26 : i64
    %r26 = func.call @t_expect_eq(%r25, %rmax, %want, %c26) : (i64, i64, i64, i64) -> i64
    %needp = layout.addr %u, @quic_stream::@msd_pending : !llvm.ptr
    %need = llvm.load %needp : !llvm.ptr -> i64
    %c27 = arith.constant 27 : i64
    %r27 = func.call @t_expect_eq(%r26, %need, %c1, %c27) : (i64, i64, i64, i64) -> i64
    // A reset delivers -ECONNRESET once and counts the final size.
    %g9 = func.call @quic_st_on_reset(%u, %c7, %c5000) : (!llvm.ptr, i64, i64) -> i64
    %c2000b = arith.constant 2000 : i64
    %c28 = arith.constant 28 : i64
    %r28 = func.call @t_expect_eq(%r27, %g9, %c2000b, %c28) : (i64, i64, i64, i64) -> i64
    %n4 = func.call @quic_st_read(%u, %got, %c5000, %finp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %econnreset = arith.constant -104 : i64
    %c29 = arith.constant 29 : i64
    %r29 = func.call @t_expect_eq(%r28, %n4, %econnreset, %c29) : (i64, i64, i64, i64) -> i64
    func.call @quic_st_free(%u) : (!llvm.ptr) -> ()
    // CRYPTO stream (flags 7): no flow control, but the buffer bounds it.
    %inf = arith.constant 4611686018427387903 : i64
    %cs = func.call @quic_st_new(%m1, %c7, %c4096, %c4096, %inf, %inf) : (i64, i64, i64, i64, i64, i64) -> !llvm.ptr
    %g10 = func.call @quic_st_recv(%cs, %c4096, %data, %c1, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %c30 = arith.constant 30 : i64
    %r30 = func.call @t_expect_eq(%r29, %g10, %m3, %c30) : (i64, i64, i64, i64) -> i64
    func.call @quic_st_free(%cs) : (!llvm.ptr) -> ()
    llvm.call @free(%data) : (!llvm.ptr) -> ()
    llvm.call @free(%got) : (!llvm.ptr) -> ()
    llvm.call @free(%finp) : (!llvm.ptr) -> ()
    return %r30 : i64
  }
}
