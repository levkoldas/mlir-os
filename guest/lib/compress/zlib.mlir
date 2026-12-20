// zlib container (RFC 1950) over DEFLATE (deflate.mlir, deflate_enc.mlir),
// whole or as independent segments compressed and inflated in parallel.
//
//   zlib_header(level) -> CMF << 8 | FLG: method 8 with a 32 KiB window
//       (CMF 0x78), zlib's FLEVEL for the level (0 for 0..1, 1 for 2..5, 2
//       for 6, 3 for 7..9), no preset dictionary, FCHECK making the pair a
//       multiple of 31.
//   zlib_encode(dst, cap, src, len, level, segs, nseg) -> stream bytes, or
//       -1 does not fit in cap, -7 out of memory, -10 level not in 0..9 or
//       nseg < 1 or segment ends not ascending to len.  segs: nseg
//       @zlib_seg records whose @dend the caller sets (the data offsets
//       where the segments end, the last = len); the encoder sets each
//       @zend, where the segment ends in the stream (the first holds the
//       header, the last the trailer).  The stream: the header, every
//       segment a separate deflate_encode of its data (last = 0 but for
//       the final one: it ends on a byte boundary with an empty stored
//       block and no match reaches into an earlier segment, zlib's
//       Z_FULL_FLUSH), the big-endian Adler-32 of src.  One segment is the
//       ordinary single-call stream; the output is a pure function of
//       (src, len, level, the segment ends), whatever the CPU count.
//   zlib_decode(dst, cap, src, len, segs, nseg) -> decompressed bytes, or
//       inflate's codes (-1..-7), -8 malformed (header: method other than
//       8, window > 32 KiB, header check, preset dictionary; bytes after
//       the trailer; a segment that does not inflate to exactly its
//       size), -9 Adler-32 mismatch.  nseg = 0: a stream of unknown shape,
//       inflated whole (segs unused).  nseg >= 1: the stream is nseg
//       independent segments (as zlib_encode writes them) ending at
//       @zend in src and inflating to exactly @dend bytes of dst (both set
//       by the caller, e.g. a PNG's mARK segments, media/codec/png.mlir).
//
// Parallel design (work.parallel_for over the segments, grain 1; the one
// layer where DEFLATE runs in parallel: deflate_encode itself is serial,
// pigz's scheme of M. Adler, https://zlib.net/pigz/, without its preset
// dictionaries): every segment deflates (encode) or inflates (decode) on
// its own with its own Adler-32, and the checksums combine in segment
// order in O(1) each (adler32_combine).  Parallel encoding uses scratch
// regions sized by the stored-block bound (m + m / 2048 + 64 bytes for m
// bytes of data), then copies each segment to its offset (an exclusive
// scan of the sizes).  The encoder runs the segments in parallel from
// @DEFLATE_PAR_MIN bytes of input on when sched_parallel_ok (the caller
// may block and finds other CPUs free), else in a loop: the same stream
// either way.  Measured (test_deflate_par_bench, level 6, 128 KiB
// segments, serial = the same segments one after another, method in
// guest/layout/libpar.mlir; speedup = serial / parallel time by input
// size): 128K 0.88, 256K 0.93, 512K 0.73, 1M 1.03, 2M 1.38, 4M 3.18;
// crossover, the cutoff: 1 MiB.  Time O(len + deflate / inflate work),
// span O(the largest segment); scratch O(len) when parallel.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @adler32(i32, !llvm.ptr, i64) -> i32
  llvm.func @adler32_combine(i32, i32, i64) -> i32
  llvm.func @inflate_stream(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @deflate_encode(!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
  func.func private @sched_parallel_ok() -> i1

  func.func private @ld8(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }
  func.func private @st8(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i8
    llvm.store %t, %a : i8, !llvm.ptr
    return
  }
  func.func private @be32_at(%p: !llvm.ptr, %i: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %x0 = func.call @ld8(%p, %i) : (!llvm.ptr, i64) -> i64
    %i1 = arith.addi %i, %c1 : i64
    %x1 = func.call @ld8(%p, %i1) : (!llvm.ptr, i64) -> i64
    %i2 = arith.addi %i, %c2 : i64
    %x2 = func.call @ld8(%p, %i2) : (!llvm.ptr, i64) -> i64
    %i3 = arith.addi %i, %c3 : i64
    %x3 = func.call @ld8(%p, %i3) : (!llvm.ptr, i64) -> i64
    %s0 = arith.shli %x0, %c24 : i64
    %s1 = arith.shli %x1, %c16 : i64
    %s2 = arith.shli %x2, %c8 : i64
    %w01 = arith.ori %s0, %s1 : i64
    %w012 = arith.ori %w01, %s2 : i64
    %w = arith.ori %w012, %x3 : i64
    return %w : i64
  }
  func.func private @put_be32(%p: !llvm.ptr, %i: i64, %v: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %v0 = arith.shrui %v, %c24 : i64
    %v1 = arith.shrui %v, %c16 : i64
    %v2 = arith.shrui %v, %c8 : i64
    %i1 = arith.addi %i, %c1 : i64
    %i2 = arith.addi %i, %c2 : i64
    %i3 = arith.addi %i, %c3 : i64
    func.call @st8(%p, %i, %v0) : (!llvm.ptr, i64, i64) -> ()
    func.call @st8(%p, %i1, %v1) : (!llvm.ptr, i64, i64) -> ()
    func.call @st8(%p, %i2, %v2) : (!llvm.ptr, i64, i64) -> ()
    func.call @st8(%p, %i3, %v) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  // Adler-32 of n bytes at p (zlib's start value 1).
  func.func private @adler(%p: !llvm.ptr, %n: i64) -> i64 {
    %one = arith.constant 1 : i32
    %a = llvm.call @adler32(%one, %p, %n) : (i32, !llvm.ptr, i64) -> i32
    %r = arith.extui %a : i32 to i64
    return %r : i64
  }
  // a1 then a2 over len2 bytes.
  func.func private @combine(%a1: i64, %a2: i64, %len2: i64) -> i64 {
    %x1 = arith.trunci %a1 : i64 to i32
    %x2 = arith.trunci %a2 : i64 to i32
    %c = llvm.call @adler32_combine(%x1, %x2, %len2) : (i32, i32, i64) -> i32
    %r = arith.extui %c : i32 to i64
    return %r : i64
  }
  // Segment k's record.
  func.func private @seg(%segs: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %sz = layout.size @zlib_seg
    %o = arith.muli %k, %sz : i64
    %p = llvm.getelementptr %segs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // Where segment k starts in the data (the previous segment's @dend).
  func.func private @dstart(%segs: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %first = arith.cmpi eq, %k, %c0 : i64
    %r = scf.if %first -> (i64) {
      scf.yield %c0 : i64
    } else {
      %km1 = arith.subi %k, %c1 : i64
      %p = func.call @seg(%segs, %km1) : (!llvm.ptr, i64) -> !llvm.ptr
      %d = layout.load %p, @zlib_seg::@dend : !llvm.ptr -> i64
      scf.yield %d : i64
    }
    return %r : i64
  }
  // Scratch offset of segment k's compressed bytes when its data starts at
  // data offset a: a + a / 2048 + 64 k, so the region up to the next
  // segment's offset holds the stored-block bound of the segment.
  func.func private @scratch_at(%a: i64, %k: i64) -> i64 {
    %c64 = arith.constant 64 : i64
    %c11 = arith.constant 11 : i64
    %q = arith.shrui %a, %c11 : i64
    %pad = arith.muli %k, %c64 : i64
    %s = arith.addi %a, %q : i64
    %r = arith.addi %s, %pad : i64
    return %r : i64
  }
  // Segment k of zlib_encode: deflated into its scratch region (last = 1
  // for segment nlast only); its size or error and its Adler-32 into
  // res[2k], res[2k + 1].
  func.func private @enc_seg(%scratch: !llvm.ptr, %src: !llvm.ptr, %level: i64, %segs: !llvm.ptr, %nlast: i64,
                             %res: !llvm.ptr, %k: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %a = func.call @dstart(%segs, %k) : (!llvm.ptr, i64) -> i64
    %sp = func.call @seg(%segs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %b = layout.load %sp, @zlib_seg::@dend : !llvm.ptr -> i64
    %m = arith.subi %b, %a : i64
    %k1 = arith.addi %k, %c1 : i64
    %off = func.call @scratch_at(%a, %k) : (i64, i64) -> i64
    %offn = func.call @scratch_at(%b, %k1) : (i64, i64) -> i64
    %kcap = arith.subi %offn, %off : i64
    %out = llvm.getelementptr %scratch[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %in = llvm.getelementptr %src[%a] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %islast = arith.cmpi eq, %k, %nlast : i64
    %last = arith.extui %islast : i1 to i64
    %zn = llvm.call @deflate_encode(%out, %kcap, %in, %m, %level, %last) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    %ad = func.call @adler(%in, %m) : (!llvm.ptr, i64) -> i64
    %r0 = arith.muli %k, %c2 : i64
    %r1 = arith.addi %r0, %c1 : i64
    %rp0 = llvm.getelementptr %res[%r0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %rp1 = llvm.getelementptr %res[%r1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %zn, %rp0 : i64, !llvm.ptr
    llvm.store %ad, %rp1 : i64, !llvm.ptr
    return
  }
  // Segment k of zlib_encode copied from its scratch region to dst (its
  // @zend set).
  func.func private @place_seg(%dst: !llvm.ptr, %scratch: !llvm.ptr, %segs: !llvm.ptr, %res: !llvm.ptr, %k: i64) {
    %c2 = arith.constant 2 : i64
    %a = func.call @dstart(%segs, %k) : (!llvm.ptr, i64) -> i64
    %off = func.call @scratch_at(%a, %k) : (i64, i64) -> i64
    %r0 = arith.muli %k, %c2 : i64
    %rp0 = llvm.getelementptr %res[%r0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %zn = llvm.load %rp0 : !llvm.ptr -> i64
    %sp = func.call @seg(%segs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %zend = layout.load %sp, @zlib_seg::@zend : !llvm.ptr -> i64
    %at = arith.subi %zend, %zn : i64
    %d = llvm.getelementptr %dst[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %s = llvm.getelementptr %scratch[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u = llvm.call @memcpy(%d, %s, %zn) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return
  }

  func.func @zlib_header(%level: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c31 = arith.constant 31 : i64
    %c30720 = arith.constant 30720 : i64
    %lt2 = arith.cmpi ult, %level, %c2 : i64
    %lt6 = arith.cmpi ult, %level, %c6 : i64
    %eq6 = arith.cmpi eq, %level, %c6 : i64
    %f0 = arith.select %eq6, %c2, %c3 : i64
    %f1 = arith.select %lt6, %c1, %f0 : i64
    %flevel = arith.select %lt2, %c0, %f1 : i64
    %fl6 = arith.shli %flevel, %c6 : i64
    %h0 = arith.ori %c30720, %fl6 : i64
    %rem = arith.remui %h0, %c31 : i64
    %chk = arith.subi %c31, %rem : i64
    %h = arith.addi %h0, %chk : i64
    return %h : i64
  }

  // True for a 2-byte header this decoder takes (method 8, window up to
  // 32 KiB, header check, no preset dictionary).
  func.func private @header_ok(%src: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c31 = arith.constant 31 : i64
    %c32 = arith.constant 32 : i64
    %cmf = func.call @ld8(%src, %c0) : (!llvm.ptr, i64) -> i64
    %flg = func.call @ld8(%src, %c1) : (!llvm.ptr, i64) -> i64
    %cm = arith.andi %cmf, %c15 : i64
    %cinfo = arith.shrui %cmf, %c4 : i64
    %hi = arith.shli %cmf, %c8 : i64
    %fcheck = arith.ori %hi, %flg : i64
    %rem = arith.remui %fcheck, %c31 : i64
    %dict = arith.andi %flg, %c32 : i64
    %ok1 = arith.cmpi eq, %cm, %c8 : i64
    %ok2 = arith.cmpi ule, %cinfo, %c7 : i64
    %ok3 = arith.cmpi eq, %rem, %c0 : i64
    %ok4 = arith.cmpi eq, %dict, %c0 : i64
    %a = arith.andi %ok1, %ok2 : i1
    %b = arith.andi %ok3, %ok4 : i1
    %good = arith.andi %a, %b : i1
    return %good : i1
  }

  func.func @zlib_encode(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %len: i64, %level: i64, %segs: !llvm.ptr, %nseg: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c255 = arith.constant 255 : i64
    %cm1 = arith.constant -1 : i64
    %cm7 = arith.constant -7 : i64
    %cm10 = arith.constant -10 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    // Arguments: the level, at least one segment, ends ascending to len.
    %lbad = arith.cmpi ugt, %level, %c9 : i64
    %nbad = arith.cmpi slt, %nseg, %c1 : i64
    %abad = arith.ori %lbad, %nbad : i1
    cf.cond_br %abad, ^ret(%cm10 : i64), ^ends
  ^ends:
    %mono:2 = scf.for %k = %c0 to %nseg step %c1 iter_args(%prev = %c0, %ok = %c1) -> (i64, i64) : i64 {
      %p = func.call @seg(%segs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %d = layout.load %p, @zlib_seg::@dend : !llvm.ptr -> i64
      %up = arith.cmpi uge, %d, %prev : i64
      %upi = arith.extui %up : i1 to i64
      %ok1 = arith.andi %ok, %upi : i64
      scf.yield %d, %ok1 : i64, i64
    }
    %tolen = arith.cmpi eq, %mono#0, %len : i64
    %asc = arith.cmpi ne, %mono#1, %c0 : i64
    %shape = arith.andi %tolen, %asc : i1
    cf.cond_br %shape, ^room, ^ret(%cm10 : i64)
  ^room:
    %small = arith.cmpi ult, %cap, %c6 : i64
    cf.cond_br %small, ^ret(%cm1 : i64), ^header
  ^header:
    %h = func.call @zlib_header(%level) : (i64) -> i64
    %hh = arith.shrui %h, %c8 : i64
    %hl = arith.andi %h, %c255 : i64
    func.call @st8(%dst, %c0, %hh) : (!llvm.ptr, i64, i64) -> ()
    func.call @st8(%dst, %c1, %hl) : (!llvm.ptr, i64, i64) -> ()
    %nlast = arith.subi %nseg, %c1 : i64
    %pmin = layout.constant @DEFLATE_PAR_MIN
    %big = arith.cmpi uge, %len, %pmin : i64
    %multi = arith.cmpi ugt, %nseg, %c1 : i64
    %can = arith.andi %big, %multi : i1
    cf.cond_br %can, ^schedule, ^serial
  ^schedule:
    %par = func.call @sched_parallel_ok() : () -> i1
    cf.cond_br %par, ^multi, ^serial
  ^serial:
    %limit = arith.subi %cap, %c4 : i64
    cf.br ^encode(%c0, %c0, %c2 : i64, i64, i64)
  ^encode(%idx: i64, %begin: i64, %pos0: i64):
    %record = func.call @seg(%segs, %idx) : (!llvm.ptr, i64) -> !llvm.ptr
    %end = layout.load %record, @zlib_seg::@dend : !llvm.ptr -> i64
    %size = arith.subi %end, %begin : i64
    %in = llvm.getelementptr %src[%begin] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %body = llvm.getelementptr %dst[%pos0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %bcap = arith.subi %limit, %pos0 : i64
    %last = arith.cmpi eq, %idx, %nlast : i64
    %final = arith.extui %last : i1 to i64
    %n = llvm.call @deflate_encode(%body, %bcap, %in, %size, %level, %final) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
    %nok = arith.cmpi sge, %n, %c0 : i64
    cf.cond_br %nok, ^advance, ^ret(%n : i64)
  ^advance:
    %next = arith.addi %pos0, %n : i64
    %idx1 = arith.addi %idx, %c1 : i64
    %trailer = arith.select %last, %c4, %c0 : i64
    %zend = arith.addi %next, %trailer : i64
    layout.store %zend, %record, @zlib_seg::@zend : i64, !llvm.ptr
    cf.cond_br %last, ^tail, ^encode(%idx1, %end, %next : i64, i64, i64)
  ^tail:
    %a1 = func.call @adler(%src, %len) : (!llvm.ptr, i64) -> i64
    func.call @put_be32(%dst, %next, %a1) : (!llvm.ptr, i64, i64) -> ()
    cf.br ^ret(%zend : i64)
  ^multi:
    %sbytes = func.call @scratch_at(%len, %nseg) : (i64, i64) -> i64
    %scratch = llvm.call @alloc(%sbytes) : (i64) -> !llvm.ptr
    %rbytes = arith.muli %nseg, %c2 : i64
    %rb8 = arith.muli %rbytes, %c8 : i64
    %res = llvm.call @alloc(%rb8) : (i64) -> !llvm.ptr
    %n1 = llvm.icmp "eq" %scratch, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %res, %null : !llvm.ptr
    %oom = arith.ori %n1, %n2 : i1
    cf.cond_br %oom, ^oom, ^compress
  ^oom:
    llvm.call @free(%scratch) : (!llvm.ptr) -> ()
    llvm.call @free(%res) : (!llvm.ptr) -> ()
    cf.br ^ret(%cm7 : i64)
  ^compress:
    work.parallel_for %c0 to %nseg grain %c1 {
    ^bb0(%k: i64):
      func.call @enc_seg(%scratch, %src, %level, %segs, %nlast, %res, %k) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      work.parallel_yield
    }
    // In segment order: the first error, the stream ends, the checksum.
    %sum:3 = scf.for %k = %c0 to %nseg step %c1 iter_args(%pos = %c2, %err = %c0, %ad = %c1) -> (i64, i64, i64) : i64 {
      %r0 = arith.muli %k, %c2 : i64
      %r1 = arith.addi %r0, %c1 : i64
      %rp0 = llvm.getelementptr %res[%r0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %rp1 = llvm.getelementptr %res[%r1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %zn = llvm.load %rp0 : !llvm.ptr -> i64
      %sa = llvm.load %rp1 : !llvm.ptr -> i64
      %a = func.call @dstart(%segs, %k) : (!llvm.ptr, i64) -> i64
      %sp = func.call @seg(%segs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %b = layout.load %sp, @zlib_seg::@dend : !llvm.ptr -> i64
      %m = arith.subi %b, %a : i64
      %bad = arith.cmpi slt, %zn, %c0 : i64
      %fresh = arith.cmpi eq, %err, %c0 : i64
      %take = arith.andi %bad, %fresh : i1
      %nerr = arith.select %take, %zn, %err : i64
      %zz = arith.select %bad, %c0, %zn : i64
      %npos = arith.addi %pos, %zz : i64
      layout.store %npos, %sp, @zlib_seg::@zend : i64, !llvm.ptr
      %first = arith.cmpi eq, %k, %c0 : i64
      %comb = func.call @combine(%ad, %sa, %m) : (i64, i64, i64) -> i64
      %nad = arith.select %first, %sa, %comb : i64
      scf.yield %npos, %nerr, %nad : i64, i64, i64
    }
    %failed = arith.cmpi ne, %sum#1, %c0 : i64
    %total = arith.addi %sum#0, %c4 : i64
    %over = arith.cmpi ugt, %total, %cap : i64
    %e0 = arith.select %over, %cm1, %c0 : i64
    %e1 = arith.select %failed, %sum#1, %e0 : i64
    %good = arith.cmpi eq, %e1, %c0 : i64
    cf.cond_br %good, ^place, ^mfree(%e1 : i64)
  ^place:
    work.parallel_for %c0 to %nseg grain %c1 {
    ^bb0(%k: i64):
      func.call @place_seg(%dst, %scratch, %segs, %res, %k) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      work.parallel_yield
    }
    func.call @put_be32(%dst, %sum#0, %sum#2) : (!llvm.ptr, i64, i64) -> ()
    %lp = func.call @seg(%segs, %nlast) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %total, %lp, @zlib_seg::@zend : i64, !llvm.ptr
    cf.br ^mfree(%total : i64)
  ^mfree(%mr: i64):
    llvm.call @free(%scratch) : (!llvm.ptr) -> ()
    llvm.call @free(%res) : (!llvm.ptr) -> ()
    cf.br ^ret(%mr : i64)
  ^ret(%r: i64):
    return %r : i64
  }


  // The whole stream of unknown shape (zlib_decode with nseg = 0).
  func.func private @decode_whole(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %cm2 = arith.constant -2 : i64
    %cm8 = arith.constant -8 : i64
    %cm9 = arith.constant -9 : i64
    %c1_32 = arith.constant 1 : i32
    %used = llvm.alloca %c1_32 x i64 : (i32) -> !llvm.ptr
    %body = llvm.getelementptr %src[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %blen = arith.subi %len, %c2 : i64
    %n = llvm.call @inflate_stream(%dst, %cap, %body, %blen, %used, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %nok = arith.cmpi sge, %n, %c0 : i64
    %y = scf.if %nok -> (i64) {
      %u = llvm.load %used : !llvm.ptr -> i64
      %t = arith.addi %u, %c2 : i64
      %tend = arith.addi %t, %c4 : i64
      %fits = arith.cmpi ule, %tend, %len : i64
      %exact = arith.cmpi eq, %tend, %len : i64
      %z = scf.if %fits -> (i64) {
        %want = func.call @be32_at(%src, %t) : (!llvm.ptr, i64) -> i64
        %got = func.call @adler(%dst, %n) : (!llvm.ptr, i64) -> i64
        %same = arith.cmpi eq, %got, %want : i64
        %v0 = arith.select %same, %n, %cm9 : i64
        %v = arith.select %exact, %v0, %cm8 : i64
        scf.yield %v : i64
      } else {
        scf.yield %cm2 : i64
      }
      scf.yield %z : i64
    } else {
      scf.yield %n : i64
    }
    return %y : i64
  }

  // Segment k of nseg (zlib_decode): inflated into its exact place, its
  // Adler-32 in *adl; 0 or the error.
  func.func private @decode_seg(%dst: !llvm.ptr, %src: !llvm.ptr, %len: i64, %segs: !llvm.ptr, %nseg: i64, %k: i64, %adl: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %cm8 = arith.constant -8 : i64
    %c1_32 = arith.constant 1 : i32
    %first = arith.cmpi eq, %k, %c0 : i64
    %nlast = arith.subi %nseg, %c1 : i64
    %islast = arith.cmpi eq, %k, %nlast : i64
    %sp = func.call @seg(%segs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
    %ze = layout.load %sp, @zlib_seg::@zend : !llvm.ptr -> i64
    %d1 = layout.load %sp, @zlib_seg::@dend : !llvm.ptr -> i64
    %s = scf.if %first -> (i64) {
      scf.yield %c2 : i64
    } else {
      %km1 = arith.subi %k, %c1 : i64
      %pp = func.call @seg(%segs, %km1) : (!llvm.ptr, i64) -> !llvm.ptr
      %pz = layout.load %pp, @zlib_seg::@zend : !llvm.ptr -> i64
      scf.yield %pz : i64
    }
    %trail = arith.select %islast, %c4, %c0 : i64
    %e = arith.subi %ze, %trail : i64
    %d0 = func.call @dstart(%segs, %k) : (!llvm.ptr, i64) -> i64
    %inok = arith.cmpi sle, %s, %e : i64
    %outok = arith.cmpi sle, %d0, %d1 : i64
    %shape = arith.andi %inok, %outok : i1
    %r = scf.if %shape -> (i64) {
      %m = arith.subi %d1, %d0 : i64
      %il = arith.subi %e, %s : i64
      %out = llvm.getelementptr %dst[%d0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %in = llvm.getelementptr %src[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %used = llvm.alloca %c1_32 x i64 : (i32) -> !llvm.ptr
      %last = arith.extui %islast : i1 to i64
      %n = llvm.call @inflate_stream(%out, %m, %in, %il, %used, %last) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %nok = arith.cmpi sge, %n, %c0 : i64
      %rr = scf.if %nok -> (i64) {
        %u = llvm.load %used : !llvm.ptr -> i64
        %fulln = arith.cmpi eq, %n, %m : i64
        %fullu = arith.cmpi eq, %u, %il : i64
        %full = arith.andi %fulln, %fullu : i1
        %ad = func.call @adler(%out, %m) : (!llvm.ptr, i64) -> i64
        llvm.store %ad, %adl : i64, !llvm.ptr
        %v = arith.select %full, %c0, %cm8 : i64
        scf.yield %v : i64
      } else {
        scf.yield %n : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %cm8 : i64
    }
    return %r : i64
  }

  func.func @zlib_decode(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %len: i64, %segs: !llvm.ptr, %nseg: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %cm2 = arith.constant -2 : i64
    %cm7 = arith.constant -7 : i64
    %cm8 = arith.constant -8 : i64
    %cm9 = arith.constant -9 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %short = arith.cmpi ult, %len, %c2 : i64
    cf.cond_br %short, ^ret(%cm2 : i64), ^hdr
  ^hdr:
    %good = func.call @header_ok(%src) : (!llvm.ptr) -> i1
    cf.cond_br %good, ^shape, ^ret(%cm8 : i64)
  ^shape:
    %whole = arith.cmpi eq, %nseg, %c0 : i64
    cf.cond_br %whole, ^whole, ^ends
  ^whole:
    %w = func.call @decode_whole(%dst, %cap, %src, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^ret(%w : i64)
  ^ends:
    // The last segment ends the stream and the data fits in cap.
    %nlast = arith.subi %nseg, %c1 : i64
    %lp = func.call @seg(%segs, %nlast) : (!llvm.ptr, i64) -> !llvm.ptr
    %lz = layout.load %lp, @zlib_seg::@zend : !llvm.ptr -> i64
    %ld = layout.load %lp, @zlib_seg::@dend : !llvm.ptr -> i64
    %zfit = arith.cmpi eq, %lz, %len : i64
    %dfit = arith.cmpi ule, %ld, %cap : i64
    cf.cond_br %zfit, ^cap, ^ret(%cm8 : i64)
  ^cap:
    cf.cond_br %dfit, ^alloc, ^ret(%cm1 : i64)
  ^alloc:
    %rb = arith.muli %nseg, %c2 : i64
    %rb8 = arith.muli %rb, %c8 : i64
    %res = llvm.call @alloc(%rb8) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %res, %null : !llvm.ptr
    cf.cond_br %oom, ^ret(%cm7 : i64), ^inflate
  ^inflate:
    work.parallel_for %c0 to %nseg grain %c1 {
    ^bb0(%k: i64):
      %r0 = arith.muli %k, %c2 : i64
      %r1 = arith.addi %r0, %c1 : i64
      %rp0 = llvm.getelementptr %res[%r0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %rp1 = llvm.getelementptr %res[%r1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %e = func.call @decode_seg(%dst, %src, %len, %segs, %nseg, %k, %rp1) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      llvm.store %e, %rp0 : i64, !llvm.ptr
      work.parallel_yield
    }
    // In segment order: the first error and the combined checksum.
    %sum:2 = scf.for %k = %c0 to %nseg step %c1 iter_args(%err = %c0, %ad = %c1) -> (i64, i64) : i64 {
      %r0 = arith.muli %k, %c2 : i64
      %r1 = arith.addi %r0, %c1 : i64
      %rp0 = llvm.getelementptr %res[%r0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %rp1 = llvm.getelementptr %res[%r1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %e = llvm.load %rp0 : !llvm.ptr -> i64
      %fresh = arith.cmpi eq, %err, %c0 : i64
      %nerr = arith.select %fresh, %e, %err : i64
      %ok = arith.cmpi eq, %nerr, %c0 : i64
      %nad = scf.if %ok -> (i64) {
        %sa = llvm.load %rp1 : !llvm.ptr -> i64
        %d0 = func.call @dstart(%segs, %k) : (!llvm.ptr, i64) -> i64
        %sp = func.call @seg(%segs, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %d1 = layout.load %sp, @zlib_seg::@dend : !llvm.ptr -> i64
        %m = arith.subi %d1, %d0 : i64
        %first = arith.cmpi eq, %k, %c0 : i64
        %comb = func.call @combine(%ad, %sa, %m) : (i64, i64, i64) -> i64
        %v = arith.select %first, %sa, %comb : i64
        scf.yield %v : i64
      } else {
        scf.yield %ad : i64
      }
      scf.yield %nerr, %nad : i64, i64
    }
    llvm.call @free(%res) : (!llvm.ptr) -> ()
    %failed = arith.cmpi ne, %sum#0, %c0 : i64
    cf.cond_br %failed, ^ret(%sum#0 : i64), ^trailer
  ^trailer:
    %t = arith.subi %len, %c4 : i64
    %want = func.call @be32_at(%src, %t) : (!llvm.ptr, i64) -> i64
    %same = arith.cmpi eq, %want, %sum#1 : i64
    %r = arith.select %same, %ld, %cm9 : i64
    cf.br ^ret(%r : i64)
  ^ret(%x: i64):
    return %x : i64
  }
}
