// LZ4 block codec tests (guest/lib/compress/lz4.mlir).
//
// Encoder: round trips at the fast level and at hash-chain levels 4 and 9
// over empty, tiny (below the 13-byte minimum: literals only, no table),
// repetitive, random and text-like inputs, the 16-bit/32-bit table
// boundary (64 KiB + 10 / + 11 bytes) and 256 KiB; ratio: the hash-chain
// levels emit fewer bytes than the fast level on text, each deeper level
// no more than the shallower.
//
// Host vector: @host is the single data block of `lz4 -9 -c --no-frame-crc
// -BD -B4` (lz4 v1.11.1) applied to @sample, extracted from the frame.
// Hand-assembled blocks (LZ4 block format spec): @overlap = literal 'a',
// match offset 1 length 5 (overlapping copy), final literal 'b' ->
// "aaaaaab"; @empty_blk is the single token 0x00 (empty input).  Rejected:
// @off0 (offset 0), @far (offset beyond the output), @trunclit (literal run
// past the input), @endmatch (block ends with a match), and @host decoded
// into one byte less than its size.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @m_ratio("lz4: text 64 KiB stored percent fast \00")
  llvm.mlir.global internal constant @m_ratio9(" level 9 \00")
  llvm.mlir.global internal constant @sample("DEFLATE test vector: the quick brown fox jumps over the lazy dog. DEFLATE test vector: the quick brown fox jumps over the lazy dog. DEFLATE test vector: the quick brown fox jumps over the lazy dog. DEFLATE test vector: the quick brown fox jumps over the lazy dog. ")
  llvm.mlir.global internal constant @host("\F1$DEFLATE test vector: the quick brown fox jumps over\1F\00\AFlazy dog. B\00\AEPdog. ")
  llvm.mlir.global internal constant @overlap("\11a\01\00\10b")
  llvm.mlir.global internal constant @overlap_out("aaaaaab")
  llvm.mlir.global internal constant @empty_blk("\00")
  llvm.mlir.global internal constant @off0("\10a\00\00\10b")
  llvm.mlir.global internal constant @far("\10a\05\00\10b")
  llvm.mlir.global internal constant @trunclit("Pab")
  llvm.mlir.global internal constant @endmatch("\10a\01\00")

  // xorshift64 step.
  func.func private @xs(%x: i64) -> i64 {
    %c13 = arith.constant 13 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %a = arith.shli %x, %c13 : i64
    %x1 = arith.xori %x, %a : i64
    %b = arith.shrui %x1, %c7 : i64
    %x2 = arith.xori %x1, %b : i64
    %c = arith.shli %x2, %c17 : i64
    %x3 = arith.xori %x2, %c : i64
    return %x3 : i64
  }

  // Pseudo-random bytes.
  func.func private @fill_random(%p: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %x = scf.for %i = %c0 to %n step %c1 iter_args(%s = %seed) -> (i64) : i64 {
      %s1 = func.call @xs(%s) : (i64) -> i64
      %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = arith.trunci %s1 : i64 to i8
      llvm.store %b, %a : i8, !llvm.ptr
      scf.yield %s1 : i64
    }
    return
  }

  // Text-like bytes: words of a 32-word synthetic vocabulary (word w has
  // 2 + w % 6 letters 'a' + (7w + 3k) % 26) separated by spaces.
  func.func private @fill_text(%p: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c26 = arith.constant 26 : i64
    %c31 = arith.constant 31 : i64
    %c32 = arith.constant 32 : i64
    %c97 = arith.constant 97 : i64
    %r:2 = scf.while (%i = %c0, %s = %seed) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %i, %n : i64
      scf.condition(%more) %i, %s : i64, i64
    } do {
    ^bb0(%i: i64, %s: i64):
      %s1 = func.call @xs(%s) : (i64) -> i64
      %h = arith.shrui %s1, %c8 : i64
      %w = arith.andi %h, %c31 : i64
      %wl0 = arith.remui %w, %c6 : i64
      %wl = arith.addi %wl0, %c2 : i64
      %wlen = arith.addi %wl, %c1 : i64
      %end0 = arith.addi %i, %wlen : i64
      %end = arith.minui %end0, %n : i64
      scf.for %j = %i to %end step %c1 : i64 {
        %k = arith.subi %j, %i : i64
        %isl = arith.cmpi ult, %k, %wl : i64
        %w7 = arith.muli %w, %c7 : i64
        %k3 = arith.muli %k, %c3 : i64
        %t = arith.addi %w7, %k3 : i64
        %t26 = arith.remui %t, %c26 : i64
        %ch = arith.addi %t26, %c97 : i64
        %v = arith.select %isl, %ch, %c32 : i64
        %a = llvm.getelementptr %p[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = arith.trunci %v : i64 to i8
        llvm.store %b, %a : i8, !llvm.ptr
      }
      scf.yield %end, %s1 : i64, i64
    }
    return
  }

  // Highly repetitive bytes: "abc" repeated, a 1 KiB zero run every 4 KiB.
  func.func private @fill_repeat(%p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c97 = arith.constant 97 : i64
    %c1024 = arith.constant 1024 : i64
    %c4095 = arith.constant 4095 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %m = arith.remui %i, %c3 : i64
      %ch = arith.addi %m, %c97 : i64
      %q = arith.andi %i, %c4095 : i64
      %z = arith.cmpi ult, %q, %c1024 : i64
      %v = arith.select %z, %c0, %ch : i64
      %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = arith.trunci %v : i64 to i8
      llvm.store %b, %a : i8, !llvm.ptr
    }
    return
  }

  llvm.func @lz4_encode(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64

  // Encodes src[0, n) with lz4_encode at level lv, decodes with lz4_decode
  // into an exact-size buffer and compares; returns 0 or code.  Output
  // capacity n + n/64 + 64.
  func.func private @rt(%src: !llvm.ptr, %n: i64, %lv: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c64 = arith.constant 64 : i64
    %d = arith.shrui %n, %c6 : i64
    %cap0 = arith.addi %n, %d : i64
    %cap = arith.addi %cap0, %c64 : i64
    %enc = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %n1 = arith.addi %n, %c1 : i64
    %dec = llvm.call @alloc(%n1) : (i64) -> !llvm.ptr
    %m = llvm.call @lz4_encode(%enc, %cap, %src, %n, %lv) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %encoded = arith.cmpi sgt, %m, %c0 : i64
    %r = scf.if %encoded -> (i64) {
      %k = data.extent_decode lz4 %dec, %n, %enc, %m
      %len = arith.cmpi eq, %k, %n : i64
      %eq = func.call @t_memeq(%dec, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %ok = arith.andi %len, %eq : i1
      %v = arith.select %ok, %c0, %code : i64
      scf.yield %v : i64
    } else {
      scf.yield %code : i64
    }
    llvm.call @free(%enc) : (!llvm.ptr) -> ()
    llvm.call @free(%dec) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Round trips at level lv: empty, 1..12 bytes (literals only: n + 1
  // encoded bytes), 13 bytes, 100000 repetitive bytes, 5000 random bytes,
  // text-like bytes of 64 KiB + 10, 64 KiB + 11 and 256 KiB.  0 or the
  // first failing case (10 lv + case).
  func.func private @rt_inputs(%lv: i64) -> i64 {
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
    %c13 = arith.constant 13 : i64
    %c32 = arith.constant 32 : i64
    %c42 = arith.constant 42 : i64
    %nrep = arith.constant 100000 : i64
    %nrand = arith.constant 5000 : i64
    %n16 = arith.constant 65546 : i64
    %n32 = arith.constant 65547 : i64
    %ntext = arith.constant 262144 : i64
    %base = arith.muli %lv, %c10 : i64
    %buf = llvm.call @alloc(%ntext) : (i64) -> !llvm.ptr
    %enc = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    func.call @fill_text(%buf, %ntext, %c42) : (!llvm.ptr, i64, i64) -> ()
    %k1 = arith.addi %base, %c1 : i64
    %r1 = func.call @rt(%buf, %c0, %lv, %k1) : (!llvm.ptr, i64, i64, i64) -> i64
    // Tiny inputs: one literal run (token + n bytes), and they decode.
    %k2 = arith.addi %base, %c2 : i64
    %r2 = scf.for %n = %c1 to %c13 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %m = llvm.call @lz4_encode(%enc, %c32, %buf, %n, %lv) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %n1 = arith.addi %n, %c1 : i64
      %lit = arith.cmpi eq, %m, %n1 : i64
      %x = func.call @rt(%buf, %n, %lv, %k2) : (!llvm.ptr, i64, i64, i64) -> i64
      %okx = arith.cmpi eq, %x, %c0 : i64
      %ok = arith.andi %lit, %okx : i1
      %a2 = arith.select %ok, %acc, %k2 : i64
      scf.yield %a2 : i64
    }
    %k3 = arith.addi %base, %c3 : i64
    %r3 = func.call @rt(%buf, %c13, %lv, %k3) : (!llvm.ptr, i64, i64, i64) -> i64
    %k6 = arith.addi %base, %c6 : i64
    %r6 = func.call @rt(%buf, %n16, %lv, %k6) : (!llvm.ptr, i64, i64, i64) -> i64
    %k7 = arith.addi %base, %c7 : i64
    %r7 = func.call @rt(%buf, %n32, %lv, %k7) : (!llvm.ptr, i64, i64, i64) -> i64
    %k8 = arith.addi %base, %c8 : i64
    %r8 = func.call @rt(%buf, %ntext, %lv, %k8) : (!llvm.ptr, i64, i64, i64) -> i64
    func.call @fill_repeat(%buf, %nrep) : (!llvm.ptr, i64) -> ()
    %k4 = arith.addi %base, %c4 : i64
    %r4 = func.call @rt(%buf, %nrep, %lv, %k4) : (!llvm.ptr, i64, i64, i64) -> i64
    func.call @fill_random(%buf, %nrand, %c42) : (!llvm.ptr, i64, i64) -> ()
    %k5 = arith.addi %base, %c5 : i64
    %r5 = func.call @rt(%buf, %nrand, %lv, %k5) : (!llvm.ptr, i64, i64, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %a = arith.maxui %r1, %r2 : i64
    %b = arith.maxui %r3, %r4 : i64
    %c = arith.maxui %r5, %r6 : i64
    %d = arith.maxui %r7, %r8 : i64
    %e = arith.maxui %a, %b : i64
    %f = arith.maxui %c, %d : i64
    %r = arith.maxui %e, %f : i64
    return %r : i64
  }

  // Decodes src[0, n) with lz4_decode into a buffer of cap bytes; 0 when the
  // result is want[0, wn), else code.
  func.func private @decode_is(%src: !llvm.ptr, %n: i64, %cap: i64, %want: !llvm.ptr, %wn: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c1a = arith.addi %cap, %c1 : i64
    %out = llvm.call @alloc(%c1a) : (i64) -> !llvm.ptr
    %k = data.extent_decode lz4 %out, %cap, %src, %n
    %len = arith.cmpi eq, %k, %wn : i64
    %r = scf.if %len -> (i64) {
      %eq = func.call @t_memeq(%out, %want, %wn) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %v = arith.select %eq, %c0, %code : i64
      scf.yield %v : i64
    } else {
      scf.yield %code : i64
    }
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Decodes src[0, n) with lz4_decode (cap bytes of output); 0 when it fails
  // with exactly err, else code.
  func.func private @decode_err(%src: !llvm.ptr, %n: i64, %cap: i64, %err: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c1a = arith.addi %cap, %c1 : i64
    %out = llvm.call @alloc(%c1a) : (i64) -> !llvm.ptr
    %k = data.extent_decode lz4 %out, %cap, %src, %n
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    %ok = arith.cmpi eq, %k, %err : i64
    %r = arith.select %ok, %c0, %code : i64
    return %r : i64
  }
  // Blocks produced by the host lz4 tool or by hand decode as specified.
  func.func @test_lz4_host_block() -> i64 attributes {test.pure} {
    %acc0 = arith.constant 0 : i64
    %s0 = llvm.mlir.addressof @host : !llvm.ptr
    %w0 = llvm.mlir.addressof @sample : !llvm.ptr
    %n0 = arith.constant 75 : i64
    %cap0 = arith.constant 264 : i64
    %wl0 = arith.constant 264 : i64
    %k0 = arith.constant 1 : i64
    %r0 = func.call @decode_is(%s0, %n0, %cap0, %w0, %wl0, %k0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %ok0 = arith.cmpi eq, %r0, %acc0 : i64
    %acc1 = func.call @t_expect(%acc0, %ok0, %r0) : (i64, i1, i64) -> i64
    %s1 = llvm.mlir.addressof @overlap : !llvm.ptr
    %w1 = llvm.mlir.addressof @overlap_out : !llvm.ptr
    %n1 = arith.constant 6 : i64
    %cap1 = arith.constant 7 : i64
    %wl1 = arith.constant 7 : i64
    %k1 = arith.constant 2 : i64
    %r1 = func.call @decode_is(%s1, %n1, %cap1, %w1, %wl1, %k1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %ok1 = arith.cmpi eq, %r1, %acc0 : i64
    %acc2 = func.call @t_expect(%acc1, %ok1, %r1) : (i64, i1, i64) -> i64
    %s2 = llvm.mlir.addressof @empty_blk : !llvm.ptr
    %w2 = llvm.mlir.addressof @sample : !llvm.ptr
    %n2 = arith.constant 1 : i64
    %cap2 = arith.constant 0 : i64
    %wl2 = arith.constant 0 : i64
    %k2 = arith.constant 3 : i64
    %r2 = func.call @decode_is(%s2, %n2, %cap2, %w2, %wl2, %k2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %ok2 = arith.cmpi eq, %r2, %acc0 : i64
    %acc3 = func.call @t_expect(%acc2, %ok2, %r2) : (i64, i1, i64) -> i64
    return %acc3 : i64
  }

  // Malformed blocks and short output buffers fail with -1.
  func.func @test_lz4_reject() -> i64 attributes {test.pure} {
    %acc0 = arith.constant 0 : i64
    %s0 = llvm.mlir.addressof @off0 : !llvm.ptr
    %n0 = arith.constant 6 : i64
    %cap0 = arith.constant 64 : i64
    %e0 = arith.constant -1 : i64
    %k0 = arith.constant 1 : i64
    %r0 = func.call @decode_err(%s0, %n0, %cap0, %e0, %k0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ok0 = arith.cmpi eq, %r0, %acc0 : i64
    %acc1 = func.call @t_expect(%acc0, %ok0, %r0) : (i64, i1, i64) -> i64
    %s1 = llvm.mlir.addressof @far : !llvm.ptr
    %n1 = arith.constant 6 : i64
    %cap1 = arith.constant 64 : i64
    %e1 = arith.constant -1 : i64
    %k1 = arith.constant 2 : i64
    %r1 = func.call @decode_err(%s1, %n1, %cap1, %e1, %k1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ok1 = arith.cmpi eq, %r1, %acc0 : i64
    %acc2 = func.call @t_expect(%acc1, %ok1, %r1) : (i64, i1, i64) -> i64
    %s2 = llvm.mlir.addressof @trunclit : !llvm.ptr
    %n2 = arith.constant 3 : i64
    %cap2 = arith.constant 64 : i64
    %e2 = arith.constant -1 : i64
    %k2 = arith.constant 3 : i64
    %r2 = func.call @decode_err(%s2, %n2, %cap2, %e2, %k2) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ok2 = arith.cmpi eq, %r2, %acc0 : i64
    %acc3 = func.call @t_expect(%acc2, %ok2, %r2) : (i64, i1, i64) -> i64
    %s3 = llvm.mlir.addressof @endmatch : !llvm.ptr
    %n3 = arith.constant 4 : i64
    %cap3 = arith.constant 64 : i64
    %e3 = arith.constant -1 : i64
    %k3 = arith.constant 4 : i64
    %r3 = func.call @decode_err(%s3, %n3, %cap3, %e3, %k3) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ok3 = arith.cmpi eq, %r3, %acc0 : i64
    %acc4 = func.call @t_expect(%acc3, %ok3, %r3) : (i64, i1, i64) -> i64
    %s4 = llvm.mlir.addressof @host : !llvm.ptr
    %n4 = arith.constant 75 : i64
    %cap4 = arith.constant 263 : i64
    %e4 = arith.constant -1 : i64
    %k4 = arith.constant 5 : i64
    %r4 = func.call @decode_err(%s4, %n4, %cap4, %e4, %k4) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ok4 = arith.cmpi eq, %r4, %acc0 : i64
    %acc5 = func.call @t_expect(%acc4, %ok4, %r4) : (i64, i1, i64) -> i64
    %s5 = llvm.mlir.addressof @host : !llvm.ptr
    %n5 = arith.constant 0 : i64
    %cap5 = arith.constant 64 : i64
    %e5 = arith.constant -1 : i64
    %k5 = arith.constant 6 : i64
    %r5 = func.call @decode_err(%s5, %n5, %cap5, %e5, %k5) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ok5 = arith.cmpi eq, %r5, %acc0 : i64
    %acc6 = func.call @t_expect(%acc5, %ok5, %r5) : (i64, i1, i64) -> i64
    return %acc6 : i64
  }

  func.func @test_lz4_roundtrip() -> i64 attributes {test.pure} {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %a = func.call @rt_inputs(%c1) : (i64) -> i64
    %b = func.call @rt_inputs(%c4) : (i64) -> i64
    %c = func.call @rt_inputs(%c9) : (i64) -> i64
    %ab = arith.maxui %a, %b : i64
    %r = arith.maxui %ab, %c : i64
    return %r : i64
  }

  // Text-like input: the fast level compresses below half of the size;
  // hash chains (level 4, then 9) emit fewer bytes than the fast level and
  // the deeper search no more than the shallower one.
  func.func @test_lz4_ratio() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %c42 = arith.constant 42 : i64
    %n = arith.constant 65536 : i64
    %half = arith.constant 32768 : i64
    %cap = arith.constant 66624 : i64
    %src = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %dst = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    func.call @fill_text(%src, %n, %c42) : (!llvm.ptr, i64, i64) -> ()
    %m1 = llvm.call @lz4_encode(%dst, %cap, %src, %n, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %m4 = llvm.call @lz4_encode(%dst, %cap, %src, %n, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %m9 = llvm.call @lz4_encode(%dst, %cap, %src, %n, %c9) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    %pos = arith.cmpi sgt, %m1, %c0 : i64
    %small = arith.cmpi slt, %m1, %half : i64
    %ok1 = arith.andi %pos, %small : i1
    %a1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %pos4 = arith.cmpi sgt, %m4, %c0 : i64
    %less4 = arith.cmpi slt, %m4, %m1 : i64
    %ok4 = arith.andi %pos4, %less4 : i1
    %c2 = arith.constant 2 : i64
    %a2 = func.call @t_expect(%a1, %ok4, %c2) : (i64, i1, i64) -> i64
    %pos9 = arith.cmpi sgt, %m9, %c0 : i64
    %less9 = arith.cmpi sle, %m9, %m4 : i64
    %ok9 = arith.andi %pos9, %less9 : i1
    %c3 = arith.constant 3 : i64
    %a3 = func.call @t_expect(%a2, %ok9, %c3) : (i64, i1, i64) -> i64
    %pct = arith.constant 100 : i64
    %r1 = arith.muli %m1, %pct : i64
    %q1 = arith.divui %r1, %n : i64
    %r9 = arith.muli %m9, %pct : i64
    %q9 = arith.divui %r9, %n : i64
    %msg = llvm.mlir.addressof @m_ratio : !llvm.ptr
    llvm.call @puts(%msg) : (!llvm.ptr) -> ()
    llvm.call @putu64(%q1) : (i64) -> ()
    %msg9 = llvm.mlir.addressof @m_ratio9 : !llvm.ptr
    llvm.call @puts(%msg9) : (!llvm.ptr) -> ()
    llvm.call @putu64(%q9) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    return %a3 : i64
  }
}
