// zlib_encode's parallel segments (pigz scheme, compress/zlib.mlir) against
// the serial reference, and their timings.
//
// test_deflate_par: 1 MiB + 77 bytes of 16-letter text (at the
//   @DEFLATE_PAR_MIN cutoff, so the segments deflate in parallel) as
//   128 KiB segments at levels 1 and 6: zlib_encode equals the reference
//   built one segment after another (zlib header, deflate_encode of each
//   segment with last = 1 for the final one only, big-endian Adler-32)
//   byte for byte, the last segment's @zend is the stream size, the stream
//   inflates back to the input whole and segment by segment (zlib_decode,
//   whose Adler-32 check covers the combined checksums), and a cap one byte
//   short of the stream gives -1.
// test_deflate_par_bench: 64 KiB .. 4 MiB at level 6 in 128 KiB segments,
//   serial = the reference, parallel = zlib_encode.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @adler32(i32, !llvm.ptr, i64) -> i32
  llvm.func @deflate_encode(!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @zlib_header(i64) -> i64
  llvm.func @zlib_encode(!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @zlib_decode(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @t_fill_bytes(!llvm.ptr, i64, i64)
  func.func private @t_best3_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_bench_line(!llvm.ptr, i64, i64, i64)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.mlir.global internal constant @n_defl("deflate6\00")

  // n bytes of 16 letters ('@' .. 'O') from the generator.
  func.func private @text(%p: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m = arith.constant 15 : i8
    %a = arith.constant 64 : i8
    func.call @t_fill_bytes(%p, %n, %seed) : (!llvm.ptr, i64, i64) -> ()
    scf.for %i = %c0 to %n step %c1 : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %q : !llvm.ptr -> i8
      %l = arith.andi %v, %m : i8
      %w = arith.ori %l, %a : i8
      llvm.store %w, %q : i8, !llvm.ptr
    }
    return
  }

  // The segment count of n bytes in 128 KiB pieces.
  func.func private @nsegs(%n: i64) -> i64 {
    %seg = arith.constant 131072 : i64
    %c1 = arith.constant 1 : i64
    %a = arith.addi %n, %seg : i64
    %b = arith.subi %a, %c1 : i64
    %r = arith.divui %b, %seg : i64
    return %r : i64
  }
  // nseg @zlib_seg records with the 128 KiB data ends set.
  func.func private @mksegs(%segs: !llvm.ptr, %n: i64, %nseg: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %seg = arith.constant 131072 : i64
    %sz = layout.size @zlib_seg
    scf.for %k = %c0 to %nseg step %c1 : i64 {
      %k1 = arith.addi %k, %c1 : i64
      %e0 = arith.muli %k1, %seg : i64
      %e = arith.minui %e0, %n : i64
      %o = arith.muli %k, %sz : i64
      %p = llvm.getelementptr %segs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %e, %p, @zlib_seg::@dend : i64, !llvm.ptr
    }
    return
  }

  // The serial reference: the zlib stream of 128 KiB segments deflated one
  // after another into dst (cap bytes); total bytes or the first error.
  func.func private @segs(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %n: i64, %level: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %cm1 = arith.constant -1 : i64
    %seg = arith.constant 131072 : i64
    %h = llvm.call @zlib_header(%level) : (i64) -> i64
    %hh = arith.shrui %h, %c8 : i64
    %hh8 = arith.trunci %hh : i64 to i8
    %hl8 = arith.trunci %h : i64 to i8
    %d1 = llvm.getelementptr %dst[1] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %hh8, %dst : i8, !llvm.ptr
    llvm.store %hl8, %d1 : i8, !llvm.ptr
    %body = scf.for %lo = %c0 to %n step %seg iter_args(%at = %c2) -> (i64) : i64 {
      %ok = arith.cmpi sge, %at, %c0 : i64
      %nx = scf.if %ok -> (i64) {
        %hi0 = arith.addi %lo, %seg : i64
        %hi = arith.minui %hi0, %n : i64
        %len = arith.subi %hi, %lo : i64
        %last = arith.cmpi eq, %hi, %n : i64
        %l64 = arith.extui %last : i1 to i64
        %d = llvm.getelementptr %dst[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %s = llvm.getelementptr %src[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %room = arith.subi %cap, %at : i64
        %w = llvm.call @deflate_encode(%d, %room, %s, %len, %level, %l64) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
        %bad = arith.cmpi slt, %w, %c0 : i64
        %at1 = arith.addi %at, %w : i64
        %v = arith.select %bad, %w, %at1 : i64
        scf.yield %v : i64
      } else {
        scf.yield %at : i64
      }
      scf.yield %nx : i64
    }
    %bok = arith.cmpi sge, %body, %c0 : i64
    %r = scf.if %bok -> (i64) {
      %tot = arith.addi %body, %c4 : i64
      %fits = arith.cmpi ule, %tot, %cap : i64
      %v = scf.if %fits -> (i64) {
        %one = arith.constant 1 : i32
        %a32 = llvm.call @adler32(%one, %src, %n) : (i32, !llvm.ptr, i64) -> i32
        %a = arith.extui %a32 : i32 to i64
        scf.for %i = %c0 to %c4 step %c1 : i64 {
          %i8 = arith.muli %i, %c8 : i64
          %sh = arith.subi %c24, %i8 : i64
          %b = arith.shrui %a, %sh : i64
          %b8 = arith.trunci %b : i64 to i8
          %at = arith.addi %body, %i : i64
          %p = llvm.getelementptr %dst[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %b8, %p : i8, !llvm.ptr
        }
        scf.yield %tot : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %v : i64
    } else {
      scf.yield %body : i64
    }
    return %r : i64
  }

  func.func @test_deflate_par() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64, test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %cm1 = arith.constant -1 : i64
    %n = arith.constant 1048653 : i64
    %cap = arith.constant 1310720 : i64
    %seed = arith.constant 1181783497276652981 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nseg = func.call @nsegs(%n) : (i64) -> i64
    %sz = layout.size @zlib_seg
    %sb = arith.muli %nseg, %sz : i64
    %sgs = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
    func.call @mksegs(%sgs, %n, %nseg) : (!llvm.ptr, i64, i64) -> ()
    %lasto = arith.subi %sb, %sz : i64
    %lastp = llvm.getelementptr %sgs[%lasto] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %src = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %a = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %back = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    func.call @text(%src, %n, %seed) : (!llvm.ptr, i64, i64) -> ()
    %r = scf.for %k = %c0 to %c2 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %first = arith.cmpi eq, %k, %c0 : i64
      %level = arith.select %first, %c1, %c6 : i64
      %base = arith.muli %k, %c10 : i64
      %e1 = arith.addi %base, %c1 : i64
      %na = llvm.call @zlib_encode(%a, %cap, %src, %n, %level, %sgs, %nseg) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %nb = func.call @segs(%b, %cap, %src, %n, %level) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %pos = arith.cmpi sgt, %na, %c0 : i64
      %x1 = func.call @t_expect(%acc, %pos, %e1) : (i64, i1, i64) -> i64
      %e2 = arith.addi %e1, %c1 : i64
      %x2 = func.call @t_expect_eq(%x1, %na, %nb, %e2) : (i64, i64, i64, i64) -> i64
      %same = func.call @t_memeq(%a, %b, %na) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %e3 = arith.addi %e2, %c1 : i64
      %x3 = func.call @t_expect(%x2, %same, %e3) : (i64, i1, i64) -> i64
      %ze = layout.load %lastp, @zlib_seg::@zend : !llvm.ptr -> i64
      %e4 = arith.addi %e3, %c1 : i64
      %x4 = func.call @t_expect_eq(%x3, %ze, %na, %e4) : (i64, i64, i64, i64) -> i64
      %zd = llvm.call @zlib_decode(%back, %cap, %a, %na, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %e5 = arith.addi %e4, %c1 : i64
      %x5 = func.call @t_expect_eq(%x4, %zd, %n, %e5) : (i64, i64, i64, i64) -> i64
      %zeq = func.call @t_memeq(%back, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %e6 = arith.addi %e5, %c1 : i64
      %x6 = func.call @t_expect(%x5, %zeq, %e6) : (i64, i1, i64) -> i64
      %sd = llvm.call @zlib_decode(%back, %cap, %a, %na, %sgs, %nseg) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %e7 = arith.addi %e6, %c1 : i64
      %x7 = func.call @t_expect_eq(%x6, %sd, %n, %e7) : (i64, i64, i64, i64) -> i64
      %short = arith.subi %na, %c1 : i64
      %ns = llvm.call @zlib_encode(%b, %short, %src, %n, %level, %sgs, %nseg) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %e8 = arith.addi %e7, %c1 : i64
      %x8 = func.call @t_expect_eq(%x7, %ns, %cm1, %e8) : (i64, i64, i64, i64) -> i64
      scf.yield %x8 : i64
    }
    llvm.call @free(%sgs) : (!llvm.ptr) -> ()
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    llvm.call @free(%back) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // ctx = {src, n, dst, cap, segs, nseg}
  func.func private @b_serial(%ctx: !llvm.ptr) {
    %c6 = arith.constant 6 : i64
    %src = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %dp = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %dst = llvm.load %dp : !llvm.ptr -> !llvm.ptr
    %cp = llvm.getelementptr %ctx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %cap = llvm.load %cp : !llvm.ptr -> i64
    %r = func.call @segs(%dst, %cap, %src, %n, %c6) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    return
  }
  func.func private @b_par(%ctx: !llvm.ptr) {
    %c6 = arith.constant 6 : i64
    %src = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %dp = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %dst = llvm.load %dp : !llvm.ptr -> !llvm.ptr
    %cp = llvm.getelementptr %ctx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %cap = llvm.load %cp : !llvm.ptr -> i64
    %sp = llvm.getelementptr %ctx[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %sgs = llvm.load %sp : !llvm.ptr -> !llvm.ptr
    %kp = llvm.getelementptr %ctx[5] : (!llvm.ptr) -> !llvm.ptr, i64
    %nseg = llvm.load %kp : !llvm.ptr -> i64
    %r = llvm.call @zlib_encode(%dst, %cap, %src, %n, %c6, %sgs, %nseg) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return
  }

  func.func @test_deflate_par_bench() -> i64 attributes {test.cases = "base", test.timeout_ms = 600000 : i64} {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %lo = arith.constant 65536 : i64
    %top = arith.constant 4194304 : i64
    %cap = arith.constant 5242880 : i64
    %seed = arith.constant 7 : i64
    %src = llvm.call @alloc(%top) : (i64) -> !llvm.ptr
    %dst = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %maxseg = func.call @nsegs(%top) : (i64) -> i64
    %sz = layout.size @zlib_seg
    %sb = arith.muli %maxseg, %sz : i64
    %sgs = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
    func.call @text(%src, %top, %seed) : (!llvm.ptr, i64, i64) -> ()
    %ctx = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    llvm.store %src, %ctx : !llvm.ptr, !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %dp = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %dst, %dp : !llvm.ptr, !llvm.ptr
    %cp = llvm.getelementptr %ctx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cap, %cp : i64, !llvm.ptr
    %sp = llvm.getelementptr %ctx[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %sgs, %sp : !llvm.ptr, !llvm.ptr
    %kp = llvm.getelementptr %ctx[5] : (!llvm.ptr) -> !llvm.ptr, i64
    %fs = work.fn_addr @b_serial
    %fp = work.fn_addr @b_par
    %name = llvm.mlir.addressof @n_defl : !llvm.ptr
    %fin = scf.while (%n = %lo) : (i64) -> i64 {
      %go = arith.cmpi ule, %n, %top : i64
      scf.condition(%go) %n : i64
    } do {
    ^bb0(%n: i64):
      llvm.store %n, %np : i64, !llvm.ptr
      %nseg = func.call @nsegs(%n) : (i64) -> i64
      func.call @mksegs(%sgs, %n, %nseg) : (!llvm.ptr, i64, i64) -> ()
      llvm.store %nseg, %kp : i64, !llvm.ptr
      %ts = func.call @t_best3_ns(%fs, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %tp = func.call @t_best3_ns(%fp, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%name, %n, %ts, %tp) : (!llvm.ptr, i64, i64, i64) -> ()
      %n2 = arith.muli %n, %c2 : i64
      scf.yield %n2 : i64
    }
    llvm.call @free(%sgs) : (!llvm.ptr) -> ()
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    return %c0 : i64
  }
}
