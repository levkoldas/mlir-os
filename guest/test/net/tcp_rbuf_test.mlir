// TCP receive buffer and reassembly (net/tcp_rbuf.mlir).  Segment bytes
// follow the pattern byte(o) = (7*o + 3) & 255 of their stream offset o;
// every read checks the pattern, so misplaced copies fail the read step.
//
// test_tcp_rbuf_inorder  capacity checks (-EINVAL), in-order put, partial
//                        reads, avail/window/nxt/head accounting; the old
//                        reassemble vector (EFGH at 4, then ABCD) and a
//                        segment starting at offset -2 (skip 2).
// test_tcp_rbuf_ooo      two out-of-order segments, then the fills that
//                        advance nxt through both.
// test_tcp_rbuf_overlap  partial overlap at the left and right of an
//                        interval, duplicate (re-stamped as most recent),
//                        segment spanning two intervals, adjacency merge,
//                        segments starting before nxt (skip > 0) that
//                        advance nxt through intervals, duplicate below nxt.
// test_tcp_rbuf_window   segment beyond head + cap dropped, straddling
//                        segment trimmed, zero window, window reopening
//                        after a read.
// test_tcp_rbuf_wrap     segments and reads wrapping the 16-byte ring,
//                        including one that starts before nxt.
// test_tcp_rbuf_grow     rbuf_grow of a 16-byte ring holding wrapped
//                        in-order data and an out-of-order interval to a
//                        40-byte buffer (64-byte ring): the bytes keep
//                        their offsets, the window grows, a smaller size
//                        is ignored.
// test_tcp_rbuf_limit    a 4096-byte ring holds 4096 >> 6 = 64 intervals
//                        (beyond the old fixed 16): a 65th is dropped, an
//                        adjacent or bridging segment is merged, in-order
//                        data is accepted while full.
// test_tcp_rbuf_sack     SACK blocks by recency (RFC 2018 §4), the old
//                        three-block merge vector, max limits.
// test_tcp_rbuf_dup      the first duplicate sub-range for D-SACK (RFC 2883
//                        §4): below nxt, overlap with a buffered interval,
//                        none; rbuf_byte and rbuf_skip.
// test_tcp_rbuf_view     rbuf_view across the wrap of a 16-byte ring: two
//                        pieces pointing into the ring itself (no copy),
//                        bytes in place, head unchanged until rbuf_skip
//                        releases them and reopens the window; the limit
//                        argument.
// Reads go through @rcopy: rbuf_view, a copy of its pieces, rbuf_skip.
module {
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @rbuf_init(!llvm.ptr, i64) -> i64
  llvm.func @rbuf_free(!llvm.ptr)
  llvm.func @rbuf_put(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @rbuf_view(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @rbuf_avail(!llvm.ptr) -> i64
  llvm.func @rbuf_window(!llvm.ptr) -> i64
  llvm.func @rbuf_nxt(!llvm.ptr) -> i64
  llvm.func @rbuf_head(!llvm.ptr) -> i64
  llvm.func @rbuf_ooo(!llvm.ptr) -> i64
  llvm.func @rbuf_ooo_end(!llvm.ptr) -> i64
  llvm.func @rbuf_sack(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @rbuf_dup(!llvm.ptr, i64, i64, !llvm.ptr) -> i1
  llvm.func @rbuf_byte(!llvm.ptr, i64) -> i64
  llvm.func @rbuf_skip(!llvm.ptr, i64) -> i64
  llvm.func @rbuf_grow(!llvm.ptr, i64) -> i64
  llvm.func @rbuf_size(!llvm.ptr) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @abcd("ABCDEFGH")

  func.func private @pat(%o: i64) -> i8 {
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %m = arith.muli %o, %c7 : i64
    %v = arith.addi %m, %c3 : i64
    %b = arith.trunci %v : i64 to i8
    return %b : i8
  }

  // A rbuf of %cap bytes in a fresh 512-byte state block.
  func.func private @mk(%cap: i64) -> !llvm.ptr {
    %sz = layout.size @tcp_rbuf
    %rb = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %r = llvm.call @rbuf_init(%rb, %cap) : (!llvm.ptr, i64) -> i64
    return %rb : !llvm.ptr
  }
  func.func private @rm(%rb: !llvm.ptr) {
    llvm.call @rbuf_free(%rb) : (!llvm.ptr) -> ()
    llvm.call @free(%rb) : (!llvm.ptr) -> ()
    return
  }

  // rbuf_put of the pattern bytes [off, off + len).
  func.func private @put(%rb: !llvm.ptr, %off: i64, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sz = arith.maxsi %len, %c1 : i64
    %buf = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %len step %c1 : i64 {
      %o = arith.addi %off, %i : i64
      %b = func.call @pat(%o) : (i64) -> i8
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    %r = llvm.call @rbuf_put(%rb, %off, %buf, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Piece k (0, 1) of a view: (pointer, length).
  func.func private @piece(%sg: !llvm.ptr, %k: i64) -> (!llvm.ptr, i64) {
    %sz = layout.size @sg
    %o = arith.muli %k, %sz : i64
    %e = llvm.getelementptr %sg[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a = layout.load %e, @sg::@addr : !llvm.ptr -> i64
    %l = layout.load %e, @sg::@len : !llvm.ptr -> i64
    %p = llvm.inttoptr %a : i64 to !llvm.ptr
    return %p, %l : !llvm.ptr, i64
  }

  // Copies up to %cap unread bytes to %out through rbuf_view and releases
  // them with rbuf_skip; returns the count.
  func.func private @rcopy(%rb: !llvm.ptr, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %sg = llvm.alloca %c32 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %n = llvm.call @rbuf_view(%rb, %cap, %sg) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %p0, %l0 = func.call @piece(%sg, %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %p1, %l1 = func.call @piece(%sg, %c1) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %x0 = llvm.call @memcpy(%out, %p0, %l0) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %d1 = llvm.getelementptr %out[%l0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x1 = llvm.call @memcpy(%d1, %p1, %l1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %k = llvm.call @rbuf_skip(%rb, %n) : (!llvm.ptr, i64) -> i64
    return %n : i64
  }

  // A read of up to %cap bytes (@rcopy); returns the count, or -1 when a
  // byte differs from the pattern of its offset.
  func.func private @rd(%rb: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %head = llvm.call @rbuf_head(%rb) : (!llvm.ptr) -> i64
    %sz = arith.maxsi %cap, %c1 : i64
    %buf = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
    %n = func.call @rcopy(%rb, %buf, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %o = arith.addi %head, %i : i64
      %w = func.call @pat(%o) : (i64) -> i8
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %g = llvm.load %p : !llvm.ptr -> i8
      %ne = arith.cmpi ne, %g, %w : i8
      %inc = arith.extui %ne : i1 to i64
      %acc2 = arith.addi %acc, %inc : i64
      scf.yield %acc2 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %clean = arith.cmpi eq, %bad, %c0 : i64
    %r = arith.select %clean, %n, %m1 : i64
    return %r : i64
  }

  // Field %f (0 start, 1 end) of SACK block %k in %out.
  func.func private @blk(%out: !llvm.ptr, %k: i64, %f: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %k2 = arith.muli %k, %c2 : i64
    %i = arith.addi %k2, %f : i64
    %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @test_tcp_rbuf_inorder() -> i64 attributes {test.pure} {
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
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %c20 = arith.constant 20 : i64
    %c48 = arith.constant 48 : i64
    %c54 = arith.constant 54 : i64
    %c58 = arith.constant 58 : i64
    %c64 = arith.constant 64 : i64
    %c100 = arith.constant 100 : i64
    %m2 = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %word = arith.constant 5208208757389214273 : i64
    %cd = arith.constant 17475 : i64
    %stsz = layout.size @tcp_rbuf
    %st = llvm.call @alloc_zeroed(%stsz) : (i64) -> !llvm.ptr
    %i1 = llvm.call @rbuf_init(%st, %c48) : (!llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %i1, %einval, %c1) : (i64, i64, i64, i64) -> i64
    %i2 = llvm.call @rbuf_init(%st, %c0) : (!llvm.ptr, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %i2, %einval, %c2) : (i64, i64, i64, i64) -> i64
    %i3 = llvm.call @rbuf_init(%st, %c64) : (!llvm.ptr, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %i3, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %v4 = func.call @put(%st, %c0, %c10) : (!llvm.ptr, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %v4, %c10, %c4) : (i64, i64, i64, i64) -> i64
    %v5 = llvm.call @rbuf_avail(%st) : (!llvm.ptr) -> i64
    %a5 = func.call @t_expect_eq(%a4, %v5, %c10, %c5) : (i64, i64, i64, i64) -> i64
    %v6 = llvm.call @rbuf_window(%st) : (!llvm.ptr) -> i64
    %a6 = func.call @t_expect_eq(%a5, %v6, %c54, %c6) : (i64, i64, i64, i64) -> i64
    %v7 = llvm.call @rbuf_nxt(%st) : (!llvm.ptr) -> i64
    %a7 = func.call @t_expect_eq(%a6, %v7, %c10, %c7) : (i64, i64, i64, i64) -> i64
    %v8 = llvm.call @rbuf_ooo_end(%st) : (!llvm.ptr) -> i64
    %a8 = func.call @t_expect_eq(%a7, %v8, %c10, %c8) : (i64, i64, i64, i64) -> i64
    %v9 = func.call @rd(%st, %c4) : (!llvm.ptr, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %v9, %c4, %c9) : (i64, i64, i64, i64) -> i64
    %v10 = llvm.call @rbuf_head(%st) : (!llvm.ptr) -> i64
    %a10 = func.call @t_expect_eq(%a9, %v10, %c4, %c10) : (i64, i64, i64, i64) -> i64
    %v11 = llvm.call @rbuf_window(%st) : (!llvm.ptr) -> i64
    %a11 = func.call @t_expect_eq(%a10, %v11, %c58, %c11) : (i64, i64, i64, i64) -> i64
    %v12 = func.call @rd(%st, %c100) : (!llvm.ptr, i64) -> i64
    %a12 = func.call @t_expect_eq(%a11, %v12, %c6, %c12) : (i64, i64, i64, i64) -> i64
    %v13 = func.call @rd(%st, %c100) : (!llvm.ptr, i64) -> i64
    %a13 = func.call @t_expect_eq(%a12, %v13, %c0, %c13) : (i64, i64, i64, i64) -> i64
    %v14 = llvm.call @rbuf_window(%st) : (!llvm.ptr) -> i64
    %a14 = func.call @t_expect_eq(%a13, %v14, %c64, %c14) : (i64, i64, i64, i64) -> i64
    llvm.call @rbuf_free(%st) : (!llvm.ptr) -> ()
    // Old reassemble vector: "EFGH" at 4 waits for "ABCD" at 0.
    %i15 = llvm.call @rbuf_init(%st, %c16) : (!llvm.ptr, i64) -> i64
    %a15 = func.call @t_expect_eq(%a14, %i15, %c0, %c15) : (i64, i64, i64, i64) -> i64
    %s = llvm.mlir.addressof @abcd : !llvm.ptr
    %s4 = llvm.getelementptr %s[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %v16 = llvm.call @rbuf_put(%st, %c4, %s4, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a16 = func.call @t_expect_eq(%a15, %v16, %c0, %c16) : (i64, i64, i64, i64) -> i64
    %v17 = llvm.call @rbuf_put(%st, %c0, %s, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a17 = func.call @t_expect_eq(%a16, %v17, %c8, %c17) : (i64, i64, i64, i64) -> i64
    %out = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
    %n18 = func.call @rcopy(%st, %out, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %w18 = llvm.load %out : !llvm.ptr -> i64
    %a18a = func.call @t_expect_eq(%a17, %n18, %c8, %c18) : (i64, i64, i64, i64) -> i64
    %a18 = func.call @t_expect_eq(%a18a, %w18, %word, %c18) : (i64, i64, i64, i64) -> i64
    llvm.call @rbuf_free(%st) : (!llvm.ptr) -> ()
    // "ABCD" at -2 on an empty buffer: only "CD" is new.
    %i19 = llvm.call @rbuf_init(%st, %c16) : (!llvm.ptr, i64) -> i64
    %v19 = llvm.call @rbuf_put(%st, %m2, %s, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a19 = func.call @t_expect_eq(%a18, %v19, %c2, %c19) : (i64, i64, i64, i64) -> i64
    %z = arith.constant 0 : i64
    llvm.store %z, %out : i64, !llvm.ptr
    %n20 = func.call @rcopy(%st, %out, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %w20 = llvm.load %out : !llvm.ptr -> i64
    %a20a = func.call @t_expect_eq(%a19, %n20, %c2, %c20) : (i64, i64, i64, i64) -> i64
    %a20 = func.call @t_expect_eq(%a20a, %w20, %cd, %c20) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    func.call @rm(%st) : (!llvm.ptr) -> ()
    return %a20 : i64
  }

  func.func @test_tcp_rbuf_ooo() -> i64 attributes {test.pure} {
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
    %c20 = arith.constant 20 : i64
    %c30 = arith.constant 30 : i64
    %c40 = arith.constant 40 : i64
    %c100 = arith.constant 100 : i64
    %c256 = arith.constant 256 : i64
    %rb = func.call @mk(%c256) : (i64) -> !llvm.ptr
    %v1 = func.call @put(%rb, %c10, %c10) : (!llvm.ptr, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %v1, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %v2 = llvm.call @rbuf_ooo(%rb) : (!llvm.ptr) -> i64
    %a2 = func.call @t_expect_eq(%a1, %v2, %c1, %c2) : (i64, i64, i64, i64) -> i64
    %v3 = llvm.call @rbuf_ooo_end(%rb) : (!llvm.ptr) -> i64
    %a3 = func.call @t_expect_eq(%a2, %v3, %c20, %c3) : (i64, i64, i64, i64) -> i64
    %v4 = llvm.call @rbuf_avail(%rb) : (!llvm.ptr) -> i64
    %a4 = func.call @t_expect_eq(%a3, %v4, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %v5 = llvm.call @rbuf_window(%rb) : (!llvm.ptr) -> i64
    %a5 = func.call @t_expect_eq(%a4, %v5, %c256, %c5) : (i64, i64, i64, i64) -> i64
    %v6 = func.call @put(%rb, %c30, %c10) : (!llvm.ptr, i64, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %v6, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %v7 = llvm.call @rbuf_ooo(%rb) : (!llvm.ptr) -> i64
    %a7 = func.call @t_expect_eq(%a6, %v7, %c2, %c7) : (i64, i64, i64, i64) -> i64
    %v8 = func.call @put(%rb, %c0, %c10) : (!llvm.ptr, i64, i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %v8, %c20, %c8) : (i64, i64, i64, i64) -> i64
    %v9 = llvm.call @rbuf_ooo(%rb) : (!llvm.ptr) -> i64
    %a9 = func.call @t_expect_eq(%a8, %v9, %c1, %c9) : (i64, i64, i64, i64) -> i64
    %v10 = func.call @put(%rb, %c20, %c10) : (!llvm.ptr, i64, i64) -> i64
    %a10 = func.call @t_expect_eq(%a9, %v10, %c20, %c10) : (i64, i64, i64, i64) -> i64
    %v11 = llvm.call @rbuf_ooo(%rb) : (!llvm.ptr) -> i64
    %a11 = func.call @t_expect_eq(%a10, %v11, %c0, %c11) : (i64, i64, i64, i64) -> i64
    %v12 = func.call @rd(%rb, %c100) : (!llvm.ptr, i64) -> i64
    %a12 = func.call @t_expect_eq(%a11, %v12, %c40, %c12) : (i64, i64, i64, i64) -> i64
    func.call @rm(%rb) : (!llvm.ptr) -> ()
    return %a12 : i64
  }

  func.func @test_tcp_rbuf_overlap() -> i64 attributes {test.pure} {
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
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %c20 = arith.constant 20 : i64
    %c21 = arith.constant 21 : i64
    %c22 = arith.constant 22 : i64
    %c23 = arith.constant 23 : i64
    %c24 = arith.constant 24 : i64
    %c25 = arith.constant 25 : i64
    %c26 = arith.constant 26 : i64
    %c27 = arith.constant 27 : i64
    %c28 = arith.constant 28 : i64
    %c30 = arith.constant 30 : i64
    %c32 = arith.constant 32 : i64
    %c33 = arith.constant 33 : i64
    %c36 = arith.constant 36 : i64
    %c38 = arith.constant 38 : i64
    %c40 = arith.constant 40 : i64
    %c44 = arith.constant 44 : i64
    %c100 = arith.constant 100 : i64
    %c256 = arith.constant 256 : i64
    %rb = func.call @mk(%c256) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc_zeroed(%c256) : (i64) -> !llvm.ptr
    // [10,14) [20,24) [30,34) [40,44)
    %p1 = func.call @put(%rb, %c10, %c4) : (!llvm.ptr, i64, i64) -> i64
    %p2 = func.call @put(%rb, %c20, %c4) : (!llvm.ptr, i64, i64) -> i64
    %p3 = func.call @put(%rb, %c30, %c4) : (!llvm.ptr, i64, i64) -> i64
    %p4 = func.call @put(%rb, %c40, %c4) : (!llvm.ptr, i64, i64) -> i64
    %ps = arith.addi %p1, %p2 : i64
    %ps2 = arith.addi %ps, %p3 : i64
    %ps3 = arith.addi %ps2, %p4 : i64
    %a1 = func.call @t_expect_eq(%c0, %ps3, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %v2 = llvm.call @rbuf_ooo(%rb) : (!llvm.ptr) -> i64
    %a2 = func.call @t_expect_eq(%a1, %v2, %c4, %c2) : (i64, i64, i64, i64) -> i64
    // [18,22) overlaps [20,24) on its left: [18,24).
    %v3 = func.call @put(%rb, %c18, %c4) : (!llvm.ptr, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %v3, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %n4 = llvm.call @rbuf_sack(%rb, %out, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %s4 = func.call @blk(%out, %c0, %c0) : (!llvm.ptr, i64, i64) -> i64
    %e4 = func.call @blk(%out, %c0, %c1) : (!llvm.ptr, i64, i64) -> i64
    %a4a = func.call @t_expect_eq(%a3, %n4, %c1, %c4) : (i64, i64, i64, i64) -> i64
    %a4b = func.call @t_expect_eq(%a4a, %s4, %c18, %c4) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a4b, %e4, %c24, %c4) : (i64, i64, i64, i64) -> i64
    // [32,36) overlaps [30,34) on its right: [30,36).
    %v5 = func.call @put(%rb, %c32, %c4) : (!llvm.ptr, i64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %v5, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %n6 = llvm.call @rbuf_sack(%rb, %out, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %s6 = func.call @blk(%out, %c0, %c0) : (!llvm.ptr, i64, i64) -> i64
    %e6 = func.call @blk(%out, %c0, %c1) : (!llvm.ptr, i64, i64) -> i64
    %a6a = func.call @t_expect_eq(%a5, %s6, %c30, %c6) : (i64, i64, i64, i64) -> i64
    %a6 = func.call @t_expect_eq(%a6a, %e6, %c36, %c6) : (i64, i64, i64, i64) -> i64
    // Duplicate of [10,14): no change but it becomes the latest block.
    %v7 = func.call @put(%rb, %c10, %c4) : (!llvm.ptr, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %v7, %c0, %c7) : (i64, i64, i64, i64) -> i64
    %v8 = llvm.call @rbuf_ooo(%rb) : (!llvm.ptr) -> i64
    %a8 = func.call @t_expect_eq(%a7, %v8, %c4, %c8) : (i64, i64, i64, i64) -> i64
    %n9 = llvm.call @rbuf_sack(%rb, %out, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %s9 = func.call @blk(%out, %c0, %c0) : (!llvm.ptr, i64, i64) -> i64
    %e9 = func.call @blk(%out, %c0, %c1) : (!llvm.ptr, i64, i64) -> i64
    %a9a = func.call @t_expect_eq(%a8, %s9, %c10, %c9) : (i64, i64, i64, i64) -> i64
    %a9 = func.call @t_expect_eq(%a9a, %e9, %c14, %c9) : (i64, i64, i64, i64) -> i64
    // [16,38) spans [18,24) and [30,36): [10,14) [16,38) [40,44).
    %v10 = func.call @put(%rb, %c16, %c22) : (!llvm.ptr, i64, i64) -> i64
    %a10 = func.call @t_expect_eq(%a9, %v10, %c0, %c10) : (i64, i64, i64, i64) -> i64
    %v11 = llvm.call @rbuf_ooo(%rb) : (!llvm.ptr) -> i64
    %a11 = func.call @t_expect_eq(%a10, %v11, %c3, %c11) : (i64, i64, i64, i64) -> i64
    // [14,16) touches both neighbours: [10,38) [40,44).
    %v12 = func.call @put(%rb, %c14, %c2) : (!llvm.ptr, i64, i64) -> i64
    %a12 = func.call @t_expect_eq(%a11, %v12, %c0, %c12) : (i64, i64, i64, i64) -> i64
    %v13 = llvm.call @rbuf_ooo(%rb) : (!llvm.ptr) -> i64
    %a13 = func.call @t_expect_eq(%a12, %v13, %c2, %c13) : (i64, i64, i64, i64) -> i64
    %n14 = llvm.call @rbuf_sack(%rb, %out, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %s14 = func.call @blk(%out, %c0, %c0) : (!llvm.ptr, i64, i64) -> i64
    %e14 = func.call @blk(%out, %c0, %c1) : (!llvm.ptr, i64, i64) -> i64
    %s14b = func.call @blk(%out, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
    %a14a = func.call @t_expect_eq(%a13, %n14, %c2, %c14) : (i64, i64, i64, i64) -> i64
    %a14b = func.call @t_expect_eq(%a14a, %s14, %c10, %c14) : (i64, i64, i64, i64) -> i64
    %a14c = func.call @t_expect_eq(%a14b, %e14, %c38, %c14) : (i64, i64, i64, i64) -> i64
    %a14 = func.call @t_expect_eq(%a14c, %s14b, %c40, %c14) : (i64, i64, i64, i64) -> i64
    // [0,5) in order.
    %v15 = func.call @put(%rb, %c0, %c5) : (!llvm.ptr, i64, i64) -> i64
    %a15 = func.call @t_expect_eq(%a14, %v15, %c5, %c15) : (i64, i64, i64, i64) -> i64
    // [2,12) starts 3 below nxt (skip 3) and reaches [10,38): nxt 38.
    %v16 = func.call @put(%rb, %c2, %c10) : (!llvm.ptr, i64, i64) -> i64
    %a16 = func.call @t_expect_eq(%a15, %v16, %c33, %c16) : (i64, i64, i64, i64) -> i64
    %v17 = llvm.call @rbuf_nxt(%rb) : (!llvm.ptr) -> i64
    %a17 = func.call @t_expect_eq(%a16, %v17, %c38, %c17) : (i64, i64, i64, i64) -> i64
    %v18 = llvm.call @rbuf_ooo(%rb) : (!llvm.ptr) -> i64
    %a18 = func.call @t_expect_eq(%a17, %v18, %c1, %c18) : (i64, i64, i64, i64) -> i64
    %v19 = func.call @rd(%rb, %c100) : (!llvm.ptr, i64) -> i64
    %a19 = func.call @t_expect_eq(%a18, %v19, %c38, %c19) : (i64, i64, i64, i64) -> i64
    // Entirely below nxt: nothing.
    %v20 = func.call @put(%rb, %c0, %c20) : (!llvm.ptr, i64, i64) -> i64
    %a20 = func.call @t_expect_eq(%a19, %v20, %c0, %c20) : (i64, i64, i64, i64) -> i64
    %v21 = llvm.call @rbuf_avail(%rb) : (!llvm.ptr) -> i64
    %a21 = func.call @t_expect_eq(%a20, %v21, %c0, %c21) : (i64, i64, i64, i64) -> i64
    // [36,42) skips 2 and joins [40,44): nxt 44.
    %v22 = func.call @put(%rb, %c36, %c6) : (!llvm.ptr, i64, i64) -> i64
    %a22 = func.call @t_expect_eq(%a21, %v22, %c6, %c22) : (i64, i64, i64, i64) -> i64
    %v23 = llvm.call @rbuf_ooo(%rb) : (!llvm.ptr) -> i64
    %a23 = func.call @t_expect_eq(%a22, %v23, %c0, %c23) : (i64, i64, i64, i64) -> i64
    %v24 = llvm.call @rbuf_ooo_end(%rb) : (!llvm.ptr) -> i64
    %a24 = func.call @t_expect_eq(%a23, %v24, %c44, %c24) : (i64, i64, i64, i64) -> i64
    %v25 = func.call @rd(%rb, %c100) : (!llvm.ptr, i64) -> i64
    %a25 = func.call @t_expect_eq(%a24, %v25, %c6, %c25) : (i64, i64, i64, i64) -> i64
    %v26 = llvm.call @rbuf_head(%rb) : (!llvm.ptr) -> i64
    %a26 = func.call @t_expect_eq(%a25, %v26, %c44, %c26) : (i64, i64, i64, i64) -> i64
    %n27 = llvm.call @rbuf_sack(%rb, %out, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a27 = func.call @t_expect_eq(%a26, %n27, %c0, %c27) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    func.call @rm(%rb) : (!llvm.ptr) -> ()
    return %a27 : i64
  }

  func.func @test_tcp_rbuf_window() -> i64 attributes {test.pure} {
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
    %c13 = arith.constant 13 : i64
    %c20 = arith.constant 20 : i64
    %c30 = arith.constant 30 : i64
    %c50 = arith.constant 50 : i64
    %c54 = arith.constant 54 : i64
    %c60 = arith.constant 60 : i64
    %c64 = arith.constant 64 : i64
    %c100 = arith.constant 100 : i64
    %rb = func.call @mk(%c64) : (i64) -> !llvm.ptr
    %v1 = func.call @put(%rb, %c0, %c10) : (!llvm.ptr, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %v1, %c10, %c1) : (i64, i64, i64, i64) -> i64
    // Entirely at or beyond head + cap = 64.
    %v2 = func.call @put(%rb, %c64, %c6) : (!llvm.ptr, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %v2, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %v3 = llvm.call @rbuf_ooo(%rb) : (!llvm.ptr) -> i64
    %a3 = func.call @t_expect_eq(%a2, %v3, %c0, %c3) : (i64, i64, i64, i64) -> i64
    // [60,80) keeps [60,64).
    %v4 = func.call @put(%rb, %c60, %c20) : (!llvm.ptr, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %v4, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %v5 = llvm.call @rbuf_ooo_end(%rb) : (!llvm.ptr) -> i64
    %a5 = func.call @t_expect_eq(%a4, %v5, %c64, %c5) : (i64, i64, i64, i64) -> i64
    %v6 = func.call @put(%rb, %c10, %c50) : (!llvm.ptr, i64, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %v6, %c54, %c6) : (i64, i64, i64, i64) -> i64
    %v7 = llvm.call @rbuf_window(%rb) : (!llvm.ptr) -> i64
    %a7 = func.call @t_expect_eq(%a6, %v7, %c0, %c7) : (i64, i64, i64, i64) -> i64
    %v8 = func.call @put(%rb, %c64, %c1) : (!llvm.ptr, i64, i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %v8, %c0, %c8) : (i64, i64, i64, i64) -> i64
    %v9 = func.call @rd(%rb, %c30) : (!llvm.ptr, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %v9, %c30, %c9) : (i64, i64, i64, i64) -> i64
    %v10 = llvm.call @rbuf_window(%rb) : (!llvm.ptr) -> i64
    %a10 = func.call @t_expect_eq(%a9, %v10, %c30, %c10) : (i64, i64, i64, i64) -> i64
    %v11 = func.call @put(%rb, %c64, %c30) : (!llvm.ptr, i64, i64) -> i64
    %a11 = func.call @t_expect_eq(%a10, %v11, %c30, %c11) : (i64, i64, i64, i64) -> i64
    %v12 = func.call @rd(%rb, %c100) : (!llvm.ptr, i64) -> i64
    %a12 = func.call @t_expect_eq(%a11, %v12, %c64, %c12) : (i64, i64, i64, i64) -> i64
    %v13 = llvm.call @rbuf_window(%rb) : (!llvm.ptr) -> i64
    %a13 = func.call @t_expect_eq(%a12, %v13, %c64, %c13) : (i64, i64, i64, i64) -> i64
    func.call @rm(%rb) : (!llvm.ptr) -> ()
    return %a13 : i64
  }

  func.func @test_tcp_rbuf_wrap() -> i64 attributes {test.pure} {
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
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c22 = arith.constant 22 : i64
    %c26 = arith.constant 26 : i64
    %c28 = arith.constant 28 : i64
    %c100 = arith.constant 100 : i64
    %rb = func.call @mk(%c16) : (i64) -> !llvm.ptr
    %v1 = func.call @put(%rb, %c0, %c12) : (!llvm.ptr, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %v1, %c12, %c1) : (i64, i64, i64, i64) -> i64
    %v2 = func.call @rd(%rb, %c100) : (!llvm.ptr, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %v2, %c12, %c2) : (i64, i64, i64, i64) -> i64
    // [12,20) wraps from ring index 12 to 3.
    %v3 = func.call @put(%rb, %c12, %c8) : (!llvm.ptr, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %v3, %c8, %c3) : (i64, i64, i64, i64) -> i64
    // [22,30) is trimmed to the window end 28 and waits.
    %v4 = func.call @put(%rb, %c22, %c8) : (!llvm.ptr, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %v4, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %v5 = llvm.call @rbuf_ooo_end(%rb) : (!llvm.ptr) -> i64
    %a5 = func.call @t_expect_eq(%a4, %v5, %c28, %c5) : (i64, i64, i64, i64) -> i64
    %v6 = func.call @put(%rb, %c20, %c2) : (!llvm.ptr, i64, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %v6, %c8, %c6) : (i64, i64, i64, i64) -> i64
    // The read wraps too.
    %v7 = func.call @rd(%rb, %c100) : (!llvm.ptr, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %v7, %c16, %c7) : (i64, i64, i64, i64) -> i64
    // [26,40) starts 2 below nxt = 28 and wraps: [28,40) is new.
    %v8 = func.call @put(%rb, %c26, %c14) : (!llvm.ptr, i64, i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %v8, %c12, %c8) : (i64, i64, i64, i64) -> i64
    %v9 = func.call @rd(%rb, %c100) : (!llvm.ptr, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %v9, %c12, %c9) : (i64, i64, i64, i64) -> i64
    func.call @rm(%rb) : (!llvm.ptr) -> ()
    return %a9 : i64
  }

  func.func @test_tcp_rbuf_grow() -> i64 attributes {test.pure} {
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
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c22 = arith.constant 22 : i64
    %c26 = arith.constant 26 : i64
    %c30 = arith.constant 30 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %c100 = arith.constant 100 : i64
    %rb = func.call @mk(%c16) : (i64) -> !llvm.ptr
    %v1 = func.call @put(%rb, %c0, %c12) : (!llvm.ptr, i64, i64) -> i64
    %v2 = func.call @rd(%rb, %c100) : (!llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %v2, %c12, %c1) : (i64, i64, i64, i64) -> i64
    // [12,20) wraps; [22,26) waits out of order.
    %v3 = func.call @put(%rb, %c12, %c8) : (!llvm.ptr, i64, i64) -> i64
    %v4 = func.call @put(%rb, %c22, %c4) : (!llvm.ptr, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %v4, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %g = llvm.call @rbuf_grow(%rb, %c40) : (!llvm.ptr, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %g, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %sz = llvm.call @rbuf_size(%rb) : (!llvm.ptr) -> i64
    %a4 = func.call @t_expect_eq(%a3, %sz, %c40, %c4) : (i64, i64, i64, i64) -> i64
    %w = llvm.call @rbuf_window(%rb) : (!llvm.ptr) -> i64
    %a5 = func.call @t_expect_eq(%a4, %w, %c32, %c5) : (i64, i64, i64, i64) -> i64
    // The gap fills through the moved interval; then up to head + 40.
    %v6 = func.call @put(%rb, %c20, %c2) : (!llvm.ptr, i64, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %v6, %c6, %c6) : (i64, i64, i64, i64) -> i64
    %v7 = func.call @put(%rb, %c26, %c30) : (!llvm.ptr, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %v7, %c26, %c7) : (i64, i64, i64, i64) -> i64
    %v8 = func.call @rd(%rb, %c100) : (!llvm.ptr, i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %v8, %c40, %c8) : (i64, i64, i64, i64) -> i64
    %g2 = llvm.call @rbuf_grow(%rb, %c30) : (!llvm.ptr, i64) -> i64
    %sz2 = llvm.call @rbuf_size(%rb) : (!llvm.ptr) -> i64
    %a9 = func.call @t_expect_eq(%a8, %sz2, %c40, %c9) : (i64, i64, i64, i64) -> i64
    func.call @rm(%rb) : (!llvm.ptr) -> ()
    return %a9 : i64
  }

  func.func @test_tcp_rbuf_limit() -> i64 attributes {test.pure} {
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
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %c65 = arith.constant 65 : i64
    %c100 = arith.constant 100 : i64
    %c129 = arith.constant 129 : i64
    %c130 = arith.constant 130 : i64
    %c140 = arith.constant 140 : i64
    %c141 = arith.constant 141 : i64
    %c4096 = arith.constant 4096 : i64
    %rb = func.call @mk(%c4096) : (i64) -> !llvm.ptr
    // One-byte segments at 2, 4, ..., 128: 64 intervals.
    %sum = scf.for %i = %c1 to %c65 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %o = arith.muli %i, %c2 : i64
      %r = func.call @put(%rb, %o, %c1) : (!llvm.ptr, i64, i64) -> i64
      %acc2 = arith.addi %acc, %r : i64
      scf.yield %acc2 : i64
    }
    %a1 = func.call @t_expect_eq(%c0, %sum, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %v2 = llvm.call @rbuf_ooo(%rb) : (!llvm.ptr) -> i64
    %a2 = func.call @t_expect_eq(%a1, %v2, %c64, %c2) : (i64, i64, i64, i64) -> i64
    %v3 = llvm.call @rbuf_ooo_end(%rb) : (!llvm.ptr) -> i64
    %a3 = func.call @t_expect_eq(%a2, %v3, %c129, %c3) : (i64, i64, i64, i64) -> i64
    // A 65th interval is refused.
    %v4 = func.call @put(%rb, %c140, %c1) : (!llvm.ptr, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %v4, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %v5 = llvm.call @rbuf_ooo(%rb) : (!llvm.ptr) -> i64
    %a5 = func.call @t_expect_eq(%a4, %v5, %c64, %c5) : (i64, i64, i64, i64) -> i64
    %v6 = llvm.call @rbuf_ooo_end(%rb) : (!llvm.ptr) -> i64
    %a6 = func.call @t_expect_eq(%a5, %v6, %c129, %c6) : (i64, i64, i64, i64) -> i64
    // Adjacent to [128,129): merged while full.
    %v7 = func.call @put(%rb, %c129, %c1) : (!llvm.ptr, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %v7, %c0, %c7) : (i64, i64, i64, i64) -> i64
    %v8 = llvm.call @rbuf_ooo_end(%rb) : (!llvm.ptr) -> i64
    %a8 = func.call @t_expect_eq(%a7, %v8, %c130, %c8) : (i64, i64, i64, i64) -> i64
    %v9 = llvm.call @rbuf_ooo(%rb) : (!llvm.ptr) -> i64
    %a9 = func.call @t_expect_eq(%a8, %v9, %c64, %c9) : (i64, i64, i64, i64) -> i64
    // [3,4) bridges [2,3) and [4,5): 63 intervals, room for [140,141).
    %v10 = func.call @put(%rb, %c3, %c1) : (!llvm.ptr, i64, i64) -> i64
    %a10 = func.call @t_expect_eq(%a9, %v10, %c0, %c10) : (i64, i64, i64, i64) -> i64
    %v11 = llvm.call @rbuf_ooo(%rb) : (!llvm.ptr) -> i64
    %a11 = func.call @t_expect_eq(%a10, %v11, %c63, %c11) : (i64, i64, i64, i64) -> i64
    %v12 = func.call @put(%rb, %c140, %c1) : (!llvm.ptr, i64, i64) -> i64
    %a12 = func.call @t_expect_eq(%a11, %v12, %c0, %c12) : (i64, i64, i64, i64) -> i64
    %v13 = llvm.call @rbuf_ooo_end(%rb) : (!llvm.ptr) -> i64
    %a13 = func.call @t_expect_eq(%a12, %v13, %c141, %c13) : (i64, i64, i64, i64) -> i64
    // In-order data is taken while all 64 intervals are used.
    %v14 = func.call @put(%rb, %c0, %c2) : (!llvm.ptr, i64, i64) -> i64
    %a14 = func.call @t_expect_eq(%a13, %v14, %c5, %c14) : (i64, i64, i64, i64) -> i64
    %v15 = llvm.call @rbuf_ooo(%rb) : (!llvm.ptr) -> i64
    %a15 = func.call @t_expect_eq(%a14, %v15, %c63, %c15) : (i64, i64, i64, i64) -> i64
    %v16 = func.call @rd(%rb, %c100) : (!llvm.ptr, i64) -> i64
    %a16 = func.call @t_expect_eq(%a15, %v16, %c5, %c16) : (i64, i64, i64, i64) -> i64
    func.call @rm(%rb) : (!llvm.ptr) -> ()
    return %a16 : i64
  }

  func.func @test_tcp_rbuf_sack() -> i64 attributes {test.pure} {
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
    %c20 = arith.constant 20 : i64
    %c25 = arith.constant 25 : i64
    %c30 = arith.constant 30 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %c50 = arith.constant 50 : i64
    %c60 = arith.constant 60 : i64
    %c256 = arith.constant 256 : i64
    %rb = func.call @mk(%c256) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc_zeroed(%c256) : (i64) -> !llvm.ptr
    %p1 = func.call @put(%rb, %c10, %c10) : (!llvm.ptr, i64, i64) -> i64
    %p2 = func.call @put(%rb, %c30, %c10) : (!llvm.ptr, i64, i64) -> i64
    %p3 = func.call @put(%rb, %c50, %c10) : (!llvm.ptr, i64, i64) -> i64
    %n1 = llvm.call @rbuf_sack(%rb, %out, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %n1, %c3, %c1) : (i64, i64, i64, i64) -> i64
    %b10 = func.call @blk(%out, %c0, %c0) : (!llvm.ptr, i64, i64) -> i64
    %b11 = func.call @blk(%out, %c0, %c1) : (!llvm.ptr, i64, i64) -> i64
    %b20 = func.call @blk(%out, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
    %b30 = func.call @blk(%out, %c2, %c0) : (!llvm.ptr, i64, i64) -> i64
    %b31 = func.call @blk(%out, %c2, %c1) : (!llvm.ptr, i64, i64) -> i64
    %a2a = func.call @t_expect_eq(%a1, %b10, %c50, %c2) : (i64, i64, i64, i64) -> i64
    %a2b = func.call @t_expect_eq(%a2a, %b11, %c60, %c2) : (i64, i64, i64, i64) -> i64
    %a2c = func.call @t_expect_eq(%a2b, %b20, %c30, %c2) : (i64, i64, i64, i64) -> i64
    %a2d = func.call @t_expect_eq(%a2c, %b30, %c10, %c2) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a2d, %b31, %c20, %c2) : (i64, i64, i64, i64) -> i64
    // A segment inside [30,40) makes it the first block.
    %p4 = func.call @put(%rb, %c32, %c3) : (!llvm.ptr, i64, i64) -> i64
    %n3 = llvm.call @rbuf_sack(%rb, %out, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a3a = func.call @t_expect_eq(%a2, %n3, %c3, %c3) : (i64, i64, i64, i64) -> i64
    %d10 = func.call @blk(%out, %c0, %c0) : (!llvm.ptr, i64, i64) -> i64
    %d20 = func.call @blk(%out, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
    %d30 = func.call @blk(%out, %c2, %c0) : (!llvm.ptr, i64, i64) -> i64
    %a3b = func.call @t_expect_eq(%a3a, %d10, %c30, %c3) : (i64, i64, i64, i64) -> i64
    %a3c = func.call @t_expect_eq(%a3b, %d20, %c50, %c3) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a3c, %d30, %c10, %c3) : (i64, i64, i64, i64) -> i64
    // [20,25) extends [10,20); max 2 blocks.
    %p5 = func.call @put(%rb, %c20, %c5) : (!llvm.ptr, i64, i64) -> i64
    %n4 = llvm.call @rbuf_sack(%rb, %out, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a4a = func.call @t_expect_eq(%a3, %n4, %c2, %c4) : (i64, i64, i64, i64) -> i64
    %e10 = func.call @blk(%out, %c0, %c0) : (!llvm.ptr, i64, i64) -> i64
    %e11 = func.call @blk(%out, %c0, %c1) : (!llvm.ptr, i64, i64) -> i64
    %e20 = func.call @blk(%out, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
    %a4b = func.call @t_expect_eq(%a4a, %e10, %c10, %c4) : (i64, i64, i64, i64) -> i64
    %a4c = func.call @t_expect_eq(%a4b, %e11, %c25, %c4) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a4c, %e20, %c30, %c4) : (i64, i64, i64, i64) -> i64
    %n5 = llvm.call @rbuf_sack(%rb, %out, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %n5, %c0, %c5) : (i64, i64, i64, i64) -> i64
    // [0,10) advances nxt to 25; [30,40) stays ahead of [50,60).
    %v6 = func.call @put(%rb, %c0, %c10) : (!llvm.ptr, i64, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %v6, %c25, %c6) : (i64, i64, i64, i64) -> i64
    %n7 = llvm.call @rbuf_sack(%rb, %out, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a7a = func.call @t_expect_eq(%a6, %n7, %c2, %c7) : (i64, i64, i64, i64) -> i64
    %f10 = func.call @blk(%out, %c0, %c0) : (!llvm.ptr, i64, i64) -> i64
    %f20 = func.call @blk(%out, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
    %a7b = func.call @t_expect_eq(%a7a, %f10, %c30, %c7) : (i64, i64, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a7b, %f20, %c50, %c7) : (i64, i64, i64, i64) -> i64
    %pa = arith.addi %p1, %p2 : i64
    %pb = arith.addi %pa, %p3 : i64
    %pc = arith.addi %pb, %p4 : i64
    %pd = arith.addi %pc, %p5 : i64
    %a8 = func.call @t_expect_eq(%a7, %pd, %c0, %c8) : (i64, i64, i64, i64) -> i64
    func.call @rm(%rb) : (!llvm.ptr) -> ()
    // Old SACK vector: [10,20), [25,30), then [20,25) joins them.
    %rb2 = func.call @mk(%c256) : (i64) -> !llvm.ptr
    %q1 = func.call @put(%rb2, %c10, %c10) : (!llvm.ptr, i64, i64) -> i64
    %q2 = func.call @put(%rb2, %c25, %c5) : (!llvm.ptr, i64, i64) -> i64
    %q3 = func.call @put(%rb2, %c20, %c5) : (!llvm.ptr, i64, i64) -> i64
    %n9 = llvm.call @rbuf_sack(%rb2, %out, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %n9, %c1, %c9) : (i64, i64, i64, i64) -> i64
    %g10 = func.call @blk(%out, %c0, %c0) : (!llvm.ptr, i64, i64) -> i64
    %g11 = func.call @blk(%out, %c0, %c1) : (!llvm.ptr, i64, i64) -> i64
    %a10a = func.call @t_expect_eq(%a9, %g10, %c10, %c10) : (i64, i64, i64, i64) -> i64
    %a10 = func.call @t_expect_eq(%a10a, %g11, %c30, %c10) : (i64, i64, i64, i64) -> i64
    %qa = arith.addi %q1, %q2 : i64
    %qb = arith.addi %qa, %q3 : i64
    %a11 = func.call @t_expect_eq(%a10, %qb, %c0, %c11) : (i64, i64, i64, i64) -> i64
    func.call @rm(%rb2) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %a11 : i64
  }

  // rbuf_dup of [off, off + len): 1 and the range packed as start * 1000 +
  // end, or 0.
  func.func private @dup(%rb: !llvm.ptr, %off: i64, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %k = arith.constant 1000 : i64
    %out = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %d = llvm.call @rbuf_dup(%rb, %off, %len, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %r = scf.if %d -> (i64) {
      %s = llvm.load %out : !llvm.ptr -> i64
      %ep = llvm.getelementptr %out[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %e = llvm.load %ep : !llvm.ptr -> i64
      %sk = arith.muli %s, %k : i64
      %v = arith.addi %sk, %e : i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @test_tcp_rbuf_dup() -> i64 attributes {test.pure} {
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
    %c18 = arith.constant 18 : i64
    %c20 = arith.constant 20 : i64
    %c64 = arith.constant 64 : i64
    %c100 = arith.constant 100 : i64
    %rb = func.call @mk(%c64) : (i64) -> !llvm.ptr
    %p1 = func.call @put(%rb, %c0, %c10) : (!llvm.ptr, i64, i64) -> i64
    %p2 = func.call @put(%rb, %c20, %c5) : (!llvm.ptr, i64, i64) -> i64
    // Wholly below nxt.
    %d1 = func.call @dup(%rb, %c5, %c5) : (!llvm.ptr, i64, i64) -> i64
    %w1 = arith.constant 5010 : i64
    %a1 = func.call @t_expect_eq(%c0, %d1, %w1, %c1) : (i64, i64, i64, i64) -> i64
    // New data only.
    %d2 = func.call @dup(%rb, %c10, %c5) : (!llvm.ptr, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %d2, %c0, %c2) : (i64, i64, i64, i64) -> i64
    // 18-23 overlaps the interval 20-25 at 20-23.
    %d3 = func.call @dup(%rb, %c18, %c5) : (!llvm.ptr, i64, i64) -> i64
    %w3 = arith.constant 20023 : i64
    %a3 = func.call @t_expect_eq(%a2, %d3, %w3, %c3) : (i64, i64, i64, i64) -> i64
    // 8-28: the first duplicate sub-range is 8-10.
    %d4 = func.call @dup(%rb, %c8, %c20) : (!llvm.ptr, i64, i64) -> i64
    %w4 = arith.constant 8010 : i64
    %a4 = func.call @t_expect_eq(%a3, %d4, %w4, %c4) : (i64, i64, i64, i64) -> i64
    // Nothing for an empty range or a gap.
    %d5 = func.call @dup(%rb, %c5, %c0) : (!llvm.ptr, i64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %d5, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %d6 = func.call @dup(%rb, %c11, %c7) : (!llvm.ptr, i64, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %d6, %c0, %c6) : (i64, i64, i64, i64) -> i64
    // rbuf_byte, rbuf_skip.
    %b = llvm.call @rbuf_byte(%rb, %c3) : (!llvm.ptr, i64) -> i64
    %pb8 = func.call @pat(%c3) : (i64) -> i8
    %pb = arith.extui %pb8 : i8 to i64
    %a7 = func.call @t_expect_eq(%a6, %b, %pb, %c7) : (i64, i64, i64, i64) -> i64
    %k1 = llvm.call @rbuf_skip(%rb, %c4) : (!llvm.ptr, i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %k1, %c4, %c8) : (i64, i64, i64, i64) -> i64
    %h = llvm.call @rbuf_head(%rb) : (!llvm.ptr) -> i64
    %a9 = func.call @t_expect_eq(%a8, %h, %c4, %c9) : (i64, i64, i64, i64) -> i64
    %n = func.call @rd(%rb, %c2) : (!llvm.ptr, i64) -> i64
    %a10 = func.call @t_expect_eq(%a9, %n, %c2, %c10) : (i64, i64, i64, i64) -> i64
    %k2 = llvm.call @rbuf_skip(%rb, %c100) : (!llvm.ptr, i64) -> i64
    %a11 = func.call @t_expect_eq(%a10, %k2, %c4, %c11) : (i64, i64, i64, i64) -> i64
    %av = llvm.call @rbuf_avail(%rb) : (!llvm.ptr) -> i64
    %a12 = func.call @t_expect_eq(%a11, %av, %c0, %c12) : (i64, i64, i64, i64) -> i64
    func.call @rm(%rb) : (!llvm.ptr) -> ()
    return %a12 : i64
  }

  // Zero-copy view across the ring's wrap.
  func.func @test_tcp_rbuf_view() -> i64 attributes {test.pure} {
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
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %rb = func.call @mk(%c16) : (i64) -> !llvm.ptr
    %data = layout.load %rb, @tcp_rbuf::@data : !llvm.ptr -> !llvm.ptr
    // Bytes [10, 20): indices 10..15, then 0..3.
    %v1 = func.call @put(%rb, %c0, %c12) : (!llvm.ptr, i64, i64) -> i64
    %k1 = llvm.call @rbuf_skip(%rb, %c10) : (!llvm.ptr, i64) -> i64
    %c20 = arith.constant 20 : i64
    %v2 = func.call @put(%rb, %c12, %c8) : (!llvm.ptr, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %v2, %c8, %c1) : (i64, i64, i64, i64) -> i64
    %sg = llvm.alloca %c32 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %max = arith.constant 1000 : i64
    %n = llvm.call @rbuf_view(%rb, %max, %sg) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a2 = func.call @t_expect_eq(%a1, %n, %c10, %c2) : (i64, i64, i64, i64) -> i64
    %p0, %l0 = func.call @piece(%sg, %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %p1, %l1 = func.call @piece(%sg, %c1) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    // The pieces are the ring's own bytes: index 10 and index 0.
    %at10 = llvm.getelementptr %data[%c10] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %i0 = llvm.ptrtoint %p0 : !llvm.ptr to i64
    %w0 = llvm.ptrtoint %at10 : !llvm.ptr to i64
    %i1 = llvm.ptrtoint %p1 : !llvm.ptr to i64
    %w1 = llvm.ptrtoint %data : !llvm.ptr to i64
    %a3 = func.call @t_expect_eq(%a2, %i0, %w0, %c3) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %l0, %c6, %c4) : (i64, i64, i64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %i1, %w1, %c5) : (i64, i64, i64, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %l1, %c4, %c6) : (i64, i64, i64, i64) -> i64
    // Bytes in place: offset 10 + i at piece position i.
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %in0 = arith.cmpi slt, %i, %l0 : i64
      %j = arith.subi %i, %l0 : i64
      %q0 = llvm.getelementptr %p0[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %q1 = llvm.getelementptr %p1[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %q = llvm.select %in0, %q0, %q1 : i1, !llvm.ptr
      %g = llvm.load %q : !llvm.ptr -> i8
      %o = arith.addi %i, %c10 : i64
      %w = func.call @pat(%o) : (i64) -> i8
      %ne = arith.cmpi ne, %g, %w : i8
      %inc = arith.extui %ne : i1 to i64
      %acc2 = arith.addi %acc, %inc : i64
      scf.yield %acc2 : i64
    }
    %a7 = func.call @t_expect_eq(%a6, %bad, %c0, %c7) : (i64, i64, i64, i64) -> i64
    // A view moves nothing; rbuf_skip releases and reopens the window.
    %h = llvm.call @rbuf_head(%rb) : (!llvm.ptr) -> i64
    %a8 = func.call @t_expect_eq(%a7, %h, %c10, %c8) : (i64, i64, i64, i64) -> i64
    %wn0 = llvm.call @rbuf_window(%rb) : (!llvm.ptr) -> i64
    %a9 = func.call @t_expect_eq(%a8, %wn0, %c6, %c9) : (i64, i64, i64, i64) -> i64
    %k2 = llvm.call @rbuf_skip(%rb, %c6) : (!llvm.ptr, i64) -> i64
    %wn1 = llvm.call @rbuf_window(%rb) : (!llvm.ptr) -> i64
    %a10 = func.call @t_expect_eq(%a9, %wn1, %c12, %c10) : (i64, i64, i64, i64) -> i64
    // The rest starts the ring; a limit cuts the view short.
    %n2 = llvm.call @rbuf_view(%rb, %c3, %sg) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %p2, %l2 = func.call @piece(%sg, %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %q2, %m2 = func.call @piece(%sg, %c1) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %i2 = llvm.ptrtoint %p2 : !llvm.ptr to i64
    %a11 = func.call @t_expect_eq(%a10, %n2, %c3, %c11) : (i64, i64, i64, i64) -> i64
    %a12 = func.call @t_expect_eq(%a11, %i2, %w1, %c12) : (i64, i64, i64, i64) -> i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %a13 = func.call @t_expect_eq(%a12, %l2, %c3, %c13) : (i64, i64, i64, i64) -> i64
    %a14 = func.call @t_expect_eq(%a13, %m2, %c0, %c14) : (i64, i64, i64, i64) -> i64
    func.call @rm(%rb) : (!llvm.ptr) -> ()
    return %a14 : i64
  }
}
