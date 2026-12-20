// PNG encoder (media/codec/pngenc.mlir): t_img_synth images of kinds 0..5
// at 97x61, 1x1 and 3x40 encoded at zlib levels 1 and 9 must decode with
// the guest png_decode to exactly the source words (lossless, alpha
// included); IHDR's colour type must be the smallest exact one (kind 0 -> 2
// truecolour, 1 -> 6 truecolour + alpha, 2 -> 0 greyscale, 3 -> 4 greyscale
// + alpha, 4 -> 2, 5 -> 6); the 97x61 kind 4 image (5 flat colours) must
// compress below 1000 bytes.  test_png_encode_errors: width 0 and level 10
// -> -EINVAL, every cap below the file size -> -ENOSPC.
// test_png_mark: kinds 0..5 at 517x700 (several bands; 1..5 mARK
// segments by colour type): IHDR's colour type is the scalar scan's; a
// file of rawn filtered bytes holds min(rawn / 262144, h - 1) segments
// (at least 1) in as many IDATs, with mARK (method 0, type 1, the count)
// right after IHDR when there are two or more; every later IDAT inflates
// on its own (inflate_stream) to exactly its segment's rows, the first
// filtered None or Sub; png_decode (the parallel mARK path) gives the
// source words back; with the mARK count changed (its CRC fixed) the
// decoder takes the serial path to the same words; a second encoding is
// byte-identical.  test_png_encode_bench prints
// "bench: png_encode 1024x768 level <l> <us> us" (median of 3) for levels
// 0 (filtering dominates) and 6.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @png_encode(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @png_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @t_img_synth(!llvm.ptr, i64, i64, i64)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_bench3(!llvm.ptr, i64, i64, i64)
  llvm.func @png_bpp(i64) -> i64
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @crc32(i32, !llvm.ptr, i64) -> i32
  llvm.func @be32_st(!llvm.ptr, i64)
  llvm.func @png_mark_row(i64, i64, i64) -> i64
  llvm.func @inflate_stream(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @be32_ld(!llvm.ptr) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.mlir.global internal constant @m_b0("png_encode 1024x768 level 0\00")
  llvm.mlir.global internal constant @m_b6("png_encode 1024x768 level 6\00")
  llvm.mlir.global internal constant @CT(dense<[2, 6, 0, 4, 2, 6]> : tensor<6xi8>) : !llvm.array<6 x i8>

  llvm.func @png_filter_rows(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @png_filter_cost(i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @png_unfilter(i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64

  func.func @test_png_filter_choice() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %h = arith.constant 17 : i64
    %end = arith.constant 33 : i64
    %maxpx = arith.constant 544 : i64
    %maxrow = arith.constant 128 : i64
    %maxraw = arith.constant 2193 : i64
    %inf = arith.constant 9223372036854775807 : i64
    %z8 = arith.constant 0 : i8
    %px = llvm.alloca %maxpx x i32 : (i64) -> !llvm.ptr
    %raw = llvm.alloca %maxraw x i8 : (i64) -> !llvm.ptr
    %zero = llvm.alloca %maxrow x i8 : (i64) -> !llvm.ptr
    %u = llvm.call @memset(%zero, %z8, %maxrow) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %cts = llvm.mlir.addressof @CT : !llvm.ptr
    %res = scf.for %k = %c0 to %c6 step %c1 iter_args(%outer = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %cts[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ct8 = llvm.load %p : !llvm.ptr -> i8
      %ct = arith.extui %ct8 : i8 to i64
      %bpp = llvm.call @png_bpp(%ct) : (i64) -> i64
      %acc = scf.for %w = %c1 to %end step %c1 iter_args(%a = %outer) -> (i64) : i64 {
        func.call @t_img_synth(%px, %w, %h, %k) : (!llvm.ptr, i64, i64, i64) -> ()
        %n = arith.muli %w, %bpp : i64
        %stride = arith.addi %n, %c1 : i64
        %want = arith.muli %stride, %h : i64
        %len = llvm.call @png_filter_rows(%px, %w, %c0, %h, %ct, %raw, %c0) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
        %ok = arith.cmpi eq, %len, %want : i64
        %result = scf.if %ok -> (i64) {
          %r:2 = scf.for %y = %c0 to %h step %c1 iter_args(%prev = %zero, %err = %a) -> (!llvm.ptr, i64) : i64 {
            %off = arith.muli %y, %stride : i64
            %row = llvm.getelementptr %raw[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %cur = llvm.getelementptr %row[1] : (!llvm.ptr) -> !llvm.ptr, i8
            %t8 = llvm.load %row : !llvm.ptr -> i8
            %type = arith.extui %t8 : i8 to i64
            %rc = llvm.call @png_unfilter(%type, %cur, %prev, %n, %bpp) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
            %best:2 = scf.for %t = %c0 to %c5 step %c1 iter_args(%cost = %inf, %which = %c0) -> (i64, i64) : i64 {
              %score = llvm.call @png_filter_cost(%t, %cur, %prev, %n, %bpp) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
              %lt = arith.cmpi ult, %score, %cost : i64
              %min = arith.minui %cost, %score : i64
              %winner = arith.select %lt, %t, %which : i64
              scf.yield %min, %winner : i64, i64
            }
            %next = func.call @t_expect_eq(%err, %type, %best#1, %w) : (i64, i64, i64, i64) -> i64
            scf.yield %cur, %next : !llvm.ptr, i64
          }
          scf.yield %r#1 : i64
        } else {
          scf.yield %end : i64
        }
        scf.yield %result : i64
      }
      scf.yield %acc : i64
    }
    return %res : i64
  }

  // Encodes and decodes one image; returns the file size, or -1 when the
  // round trip is not exact or the colour type is not want_ct.
  func.func private @roundtrip(%w: i64, %h: i64, %kind: i64, %level: i64, %want_ct: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c25 = arith.constant 25 : i64
    %c4096 = arith.constant 4096 : i64
    %cm1 = arith.constant -1 : i64
    %n = arith.muli %w, %h : i64
    %nb = arith.muli %n, %c4 : i64
    %px = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %dec = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %cap0 = arith.muli %nb, %c4 : i64
    %cap = arith.addi %cap0, %c4096 : i64
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    func.call @t_img_synth(%px, %w, %h, %kind) : (!llvm.ptr, i64, i64, i64) -> ()
    %len = llvm.call @png_encode(%px, %w, %h, %level, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi sgt, %len, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %ctp = llvm.getelementptr %out[%c25] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ct8 = llvm.load %ctp : !llvm.ptr -> i8
      %ct = arith.extui %ct8 : i8 to i64
      %ctok = arith.cmpi eq, %ct, %want_ct : i64
      %d = llvm.call @png_decode(%out, %len, %dec, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %dn = arith.cmpi eq, %d, %n : i64
      %same = func.call @t_memeq(%px, %dec, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %a = arith.andi %dn, %same : i1
      %b = arith.andi %a, %ctok : i1
      %v = arith.select %b, %len, %cm1 : i64
      scf.yield %v : i64
    } else {
      scf.yield %cm1 : i64
    }
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%dec) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_png_encode_roundtrip() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c40 = arith.constant 40 : i64
    %c61 = arith.constant 61 : i64
    %c97 = arith.constant 97 : i64
    %c1000 = arith.constant 1000 : i64
    %cts = llvm.mlir.addressof @CT : !llvm.ptr
    %acc = scf.for %k = %c0 to %c6 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %ctp = llvm.getelementptr %cts[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ct8 = llvm.load %ctp : !llvm.ptr -> i8
      %ct = arith.extui %ct8 : i8 to i64
      %base = arith.muli %k, %c10 : i64
      %s1 = func.call @roundtrip(%c97, %c61, %k, %c9, %ct) : (i64, i64, i64, i64, i64) -> i64
      %ok1 = arith.cmpi sgt, %s1, %c0 : i64
      %code1 = arith.addi %base, %c1 : i64
      %a1 = func.call @t_expect(%a, %ok1, %code1) : (i64, i1, i64) -> i64
      %s2 = func.call @roundtrip(%c97, %c61, %k, %c1, %ct) : (i64, i64, i64, i64, i64) -> i64
      %ok2 = arith.cmpi sgt, %s2, %c0 : i64
      %code2 = arith.addi %base, %c3 : i64
      %a2 = func.call @t_expect(%a1, %ok2, %code2) : (i64, i1, i64) -> i64
      %s3 = func.call @roundtrip(%c3, %c40, %k, %c9, %ct) : (i64, i64, i64, i64, i64) -> i64
      %ok3 = arith.cmpi sgt, %s3, %c0 : i64
      %code3 = arith.addi %base, %c4 : i64
      %a3 = func.call @t_expect(%a2, %ok3, %code3) : (i64, i1, i64) -> i64
      %is4 = arith.cmpi eq, %k, %c4 : i64
      %small = arith.cmpi ult, %s1, %c1000 : i64
      %true = arith.constant true
      %n4 = arith.xori %is4, %true : i1
      %ok4 = arith.ori %small, %n4 : i1
      %code4 = arith.addi %base, %c6 : i64
      %a4 = func.call @t_expect(%a3, %ok4, %code4) : (i64, i1, i64) -> i64
      scf.yield %a4 : i64
    }
    // 1x1 of kind 4: one opaque red pixel.
    %c2 = arith.constant 2 : i64
    %s = func.call @roundtrip(%c1, %c1, %c4, %c6, %c2) : (i64, i64, i64, i64, i64) -> i64
    %ok = arith.cmpi sgt, %s, %c0 : i64
    %c99 = arith.constant 99 : i64
    %acc2 = func.call @t_expect(%acc, %ok, %c99) : (i64, i1, i64) -> i64
    return %acc2 : i64
  }

  func.func @test_png_encode_errors() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c31 = arith.constant 31 : i64
    %c17 = arith.constant 17 : i64
    %cap = arith.constant 65536 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %n = arith.muli %c31, %c17 : i64
    %nb = arith.muli %n, %c4 : i64
    %px = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    func.call @t_img_synth(%px, %c31, %c17, %c1) : (!llvm.ptr, i64, i64, i64) -> ()
    %r1 = llvm.call @png_encode(%px, %c0, %c17, %c6, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %a1 = arith.cmpi eq, %r1, %einval : i64
    %acc1 = func.call @t_expect(%c0, %a1, %c1) : (i64, i1, i64) -> i64
    %r2 = llvm.call @png_encode(%px, %c31, %c17, %c10, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %a2 = arith.cmpi eq, %r2, %einval : i64
    %acc2 = func.call @t_expect(%acc1, %a2, %c2) : (i64, i1, i64) -> i64
    %full = llvm.call @png_encode(%px, %c31, %c17, %c6, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %fok = arith.cmpi sgt, %full, %c0 : i64
    %acc3 = func.call @t_expect(%acc2, %fok, %c3) : (i64, i1, i64) -> i64
    %acc4 = scf.for %k = %c0 to %full step %c1 iter_args(%a = %acc3) -> (i64) : i64 {
      %r = llvm.call @png_encode(%px, %c31, %c17, %c6, %out, %k) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %r, %enospc : i64
      %an = func.call @t_expect(%a, %ok, %c4) : (i64, i1, i64) -> i64
      scf.yield %an : i64
    }
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %acc4 : i64
  }

  // Serial reference colour type: one scalar pass.
  func.func private @ref_ct(%px: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %f = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %a0 = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v = llvm.load %a0 : !llvm.ptr -> i32
      %p = arith.extui %v : i32 to i64
      %a = arith.shrui %p, %c24 : i64
      %r0 = arith.shrui %p, %c16 : i64
      %r = arith.andi %r0, %c255 : i64
      %g0 = arith.shrui %p, %c8 : i64
      %g = arith.andi %g0, %c255 : i64
      %b = arith.andi %p, %c255 : i64
      %t = arith.cmpi ne, %a, %c255 : i64
      %rg = arith.cmpi ne, %r, %g : i64
      %gb = arith.cmpi ne, %g, %b : i64
      %col = arith.ori %rg, %gb : i1
      %tz = arith.extui %t : i1 to i64
      %cz = arith.extui %col : i1 to i64
      %cs = arith.shli %cz, %c1 : i64
      %bits = arith.ori %tz, %cs : i64
      %n1 = arith.ori %acc, %bits : i64
      scf.yield %n1 : i64
    }
    %g = arith.cmpi eq, %f, %c0 : i64
    %ga = arith.cmpi eq, %f, %c1 : i64
    %rgb = arith.cmpi eq, %f, %c2 : i64
    %t0 = arith.select %rgb, %c2, %c6 : i64
    %t1 = arith.select %ga, %c4, %t0 : i64
    %t2 = arith.select %g, %c0, %t1 : i64
    return %t2 : i64
  }

  // Chunk walk of a PNG: (number of IDATs, offset of the first one, the
  // mARK chunk's offset or -1).
  func.func private @chunks(%f: !llvm.ptr, %len: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %cm1 = arith.constant -1 : i64
    %t_idat = arith.constant 1229209940 : i64
    %t_mark = arith.constant 1832997451 : i64
    %r:4 = scf.while (%pos = %c8, %ni = %c0, %fi = %cm1, %mk = %cm1) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %more = arith.cmpi ult, %pos, %len : i64
      scf.condition(%more) %pos, %ni, %fi, %mk : i64, i64, i64, i64
    } do {
    ^bb0(%pos: i64, %ni: i64, %fi: i64, %mk: i64):
      %lp = llvm.getelementptr %f[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %n = func.call @be32_ld(%lp) : (!llvm.ptr) -> i64
      %p4 = arith.addi %pos, %c4 : i64
      %tp = llvm.getelementptr %f[%p4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t = func.call @be32_ld(%tp) : (!llvm.ptr) -> i64
      %isi = arith.cmpi eq, %t, %t_idat : i64
      %ism = arith.cmpi eq, %t, %t_mark : i64
      %one = arith.extui %isi : i1 to i64
      %nni = arith.addi %ni, %one : i64
      %nofirst = arith.cmpi slt, %fi, %c0 : i64
      %setf = arith.andi %isi, %nofirst : i1
      %nfi = arith.select %setf, %pos, %fi : i64
      %nmk = arith.select %ism, %pos, %mk : i64
      %step = arith.addi %n, %c12 : i64
      %npos = arith.addi %pos, %step : i64
      scf.yield %npos, %nni, %nfi, %nmk : i64, i64, i64, i64
    }
    return %r#1, %r#2, %r#3 : i64, i64, i64
  }

  // Every IDAT after the first, inflated on its own (inflate_stream; the
  // last without the 4-byte Adler-32, through its final block), gives
  // exactly its mARK segment's rows, the first of them filtered None (0)
  // or Sub (1).
  func.func private @segs_alone(%f: !llvm.ptr, %len: i64, %nseg: i64, %h: i64, %stride: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %t_idat = arith.constant 1229209940 : i64
    %rawn = arith.muli %h, %stride : i64
    %buf = llvm.call @alloc(%rawn) : (i64) -> !llvm.ptr
    %used = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r:3 = scf.while (%pos = %c8, %j = %c0, %ok = %c1) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ult, %pos, %len : i64
      scf.condition(%more) %pos, %j, %ok : i64, i64, i64
    } do {
    ^bb0(%pos: i64, %j: i64, %ok: i64):
      %lp = llvm.getelementptr %f[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %n = func.call @be32_ld(%lp) : (!llvm.ptr) -> i64
      %p4 = arith.addi %pos, %c4 : i64
      %tp = llvm.getelementptr %f[%p4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t = func.call @be32_ld(%tp) : (!llvm.ptr) -> i64
      %isi = arith.cmpi eq, %t, %t_idat : i64
      %later = arith.cmpi ugt, %j, %c0 : i64
      %check = arith.andi %isi, %later : i1
      %nok = scf.if %check -> (i64) {
        %j1 = arith.addi %j, %c1 : i64
        %y0 = llvm.call @png_mark_row(%h, %nseg, %j) : (i64, i64, i64) -> i64
        %y1 = llvm.call @png_mark_row(%h, %nseg, %j1) : (i64, i64, i64) -> i64
        %rows = arith.subi %y1, %y0 : i64
        %want = arith.muli %rows, %stride : i64
        %islast = arith.cmpi eq, %j1, %nseg : i64
        %last = arith.extui %islast : i1 to i64
        %trail = arith.select %islast, %c4, %c0 : i64
        %dlen = arith.subi %n, %trail : i64
        %d0 = arith.addi %pos, %c8 : i64
        %dp = llvm.getelementptr %f[%d0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %got = llvm.call @inflate_stream(%buf, %want, %dp, %dlen, %used, %last) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %size = arith.cmpi eq, %got, %want : i64
        %ft8 = llvm.load %buf : !llvm.ptr -> i8
        %ft = arith.extui %ft8 : i8 to i64
        %noup = arith.cmpi ule, %ft, %c1 : i64
        %good = arith.andi %size, %noup : i1
        %g = arith.extui %good : i1 to i64
        %v = arith.andi %ok, %g : i64
        scf.yield %v : i64
      } else {
        scf.yield %ok : i64
      }
      %inc = arith.extui %isi : i1 to i64
      %nj = arith.addi %j, %inc : i64
      %step = arith.addi %n, %c12 : i64
      %npos = arith.addi %pos, %step : i64
      scf.yield %npos, %nj, %nok : i64, i64, i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %res = arith.cmpi ne, %r#2, %c0 : i64
    return %res : i1
  }

  func.func @test_png_mark() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64, test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c33 = arith.constant 33 : i64
    %c57 = arith.constant 57 : i64
    %segb = arith.constant 262144 : i64
    %z32 = arith.constant 0 : i32
    %w = arith.constant 517 : i64
    %h = arith.constant 700 : i64
    %hm1 = arith.subi %h, %c1 : i64
    %n = arith.muli %w, %h : i64
    %nb = arith.muli %n, %c4 : i64
    %cap0 = arith.muli %nb, %c2 : i64
    %cap = arith.addi %cap0, %c57 : i64
    %px = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %back = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %o1 = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %o2 = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %acc = scf.for %k = %c0 to %c6 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %code = arith.muli %k, %c10 : i64
      func.call @t_img_synth(%px, %w, %h, %k) : (!llvm.ptr, i64, i64, i64) -> ()
      %len = llvm.call @png_encode(%px, %w, %h, %c6, %o1, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
      %ok1 = arith.cmpi sgt, %len, %c0 : i64
      %k1 = arith.addi %code, %c1 : i64
      %a1 = func.call @t_expect(%a, %ok1, %k1) : (i64, i1, i64) -> i64
      // Colour type and the segment count it implies.
      %ct = func.call @ref_ct(%px, %n) : (!llvm.ptr, i64) -> i64
      %ctp = llvm.getelementptr %o1[25] : (!llvm.ptr) -> !llvm.ptr, i8
      %ct8 = llvm.load %ctp : !llvm.ptr -> i8
      %ctf = arith.extui %ct8 : i8 to i64
      %k2 = arith.addi %code, %c2 : i64
      %a2 = func.call @t_expect_eq(%a1, %ctf, %ct, %k2) : (i64, i64, i64, i64) -> i64
      %bpp = llvm.call @png_bpp(%ct) : (i64) -> i64
      %rowb = arith.muli %w, %bpp : i64
      %stride = arith.addi %rowb, %c1 : i64
      %rawn = arith.muli %stride, %h : i64
      %q = arith.divui %rawn, %segb : i64
      %qm = arith.minui %q, %hm1 : i64
      %nseg = arith.maxui %qm, %c1 : i64
      %ch:3 = func.call @chunks(%o1, %len) : (!llvm.ptr, i64) -> (i64, i64, i64)
      %c3 = arith.constant 3 : i64
      %k3 = arith.addi %code, %c3 : i64
      %a3 = func.call @t_expect_eq(%a2, %ch#0, %nseg, %k3) : (i64, i64, i64, i64) -> i64
      // mARK right after IHDR naming the IDATs (several segments only).
      %several = arith.cmpi ugt, %nseg, %c1 : i64
      %mat = arith.select %several, %c33, %c0 : i64
      %cm1 = arith.constant -1 : i64
      %want_at = arith.select %several, %mat, %cm1 : i64
      %k4 = arith.addi %code, %c4 : i64
      %k4b = arith.addi %k4, %c1 : i64
      %a4 = func.call @t_expect_eq(%a3, %ch#2, %want_at, %k4b) : (i64, i64, i64, i64) -> i64
      %a5 = scf.if %several -> (i64) {
        %mc = llvm.getelementptr %o1[43] : (!llvm.ptr) -> !llvm.ptr, i8
        %cnt = func.call @be32_ld(%mc) : (!llvm.ptr) -> i64
        %m0 = llvm.getelementptr %o1[41] : (!llvm.ptr) -> !llvm.ptr, i8
        %m1 = llvm.getelementptr %o1[42] : (!llvm.ptr) -> !llvm.ptr, i8
        %v0 = llvm.load %m0 : !llvm.ptr -> i8
        %v1 = llvm.load %m1 : !llvm.ptr -> i8
        %v0x = arith.extui %v0 : i8 to i64
        %v1x = arith.extui %v1 : i8 to i64
        %mok0 = arith.cmpi eq, %v0x, %c0 : i64
        %mok1 = arith.cmpi eq, %v1x, %c1 : i64
        %mokc = arith.cmpi eq, %cnt, %nseg : i64
        %mok01 = arith.andi %mok0, %mok1 : i1
        %mok2 = arith.andi %mok01, %mokc : i1
        %indep = func.call @segs_alone(%o1, %len, %nseg, %h, %stride) : (!llvm.ptr, i64, i64, i64, i64) -> i1
        %mok = arith.andi %mok2, %indep : i1
        %k6 = arith.addi %code, %c6 : i64
        %r = func.call @t_expect(%a4, %mok, %k6) : (i64, i1, i64) -> i64
        scf.yield %r : i64
      } else {
        scf.yield %a4 : i64
      }
      // Decoded through the parallel path.
      %dn = llvm.call @png_decode(%o1, %len, %back, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %dok0 = arith.cmpi eq, %dn, %n : i64
      %deq = func.call @t_memeq(%back, %px, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %dok = arith.andi %dok0, %deq : i1
      %k7 = arith.addi %code, %c6 : i64
      %k7b = arith.addi %k7, %c1 : i64
      %a6 = func.call @t_expect(%a5, %dok, %k7b) : (i64, i1, i64) -> i64
      // Byte-identical again.
      %len2 = llvm.call @png_encode(%px, %w, %h, %c6, %o2, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
      %sl = arith.cmpi eq, %len2, %len : i64
      %sb = func.call @t_memeq(%o1, %o2, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %same = arith.andi %sl, %sb : i1
      %k8 = arith.addi %code, %c8 : i64
      %a7 = func.call @t_expect(%a6, %same, %k8) : (i64, i1, i64) -> i64
      // A mARK count that names no IDAT layout (one more segment, CRC
      // fixed): the serial path, the same words.
      %a8 = scf.if %several -> (i64) {
        %n1 = arith.addi %nseg, %c1 : i64
        %mc = llvm.getelementptr %o1[43] : (!llvm.ptr) -> !llvm.ptr, i8
        llvm.call @be32_st(%mc, %n1) : (!llvm.ptr, i64) -> ()
        %tp = llvm.getelementptr %o1[37] : (!llvm.ptr) -> !llvm.ptr, i8
        %c10m = arith.constant 10 : i64
        %crc = llvm.call @crc32(%z32, %tp, %c10m) : (i32, !llvm.ptr, i64) -> i32
        %crcx = arith.extui %crc : i32 to i64
        %cp = llvm.getelementptr %o1[47] : (!llvm.ptr) -> !llvm.ptr, i8
        llvm.call @be32_st(%cp, %crcx) : (!llvm.ptr, i64) -> ()
        %z8 = arith.constant 0 : i8
        %u = llvm.call @memset(%back, %z8, %nb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        %sn = llvm.call @png_decode(%o1, %len, %back, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %sok0 = arith.cmpi eq, %sn, %n : i64
        %seq = func.call @t_memeq(%back, %px, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        %sok = arith.andi %sok0, %seq : i1
        %k9 = arith.addi %code, %c8 : i64
        %k9b = arith.addi %k9, %c1 : i64
        %r = func.call @t_expect(%a7, %sok, %k9b) : (i64, i1, i64) -> i64
        scf.yield %r : i64
      } else {
        scf.yield %a7 : i64
      }
      scf.yield %a8 : i64
    }
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%back) : (!llvm.ptr) -> ()
    llvm.call @free(%o1) : (!llvm.ptr) -> ()
    llvm.call @free(%o2) : (!llvm.ptr) -> ()
    return %acc : i64
  }

  // One timed png_encode of px; the run time in ns.
  func.func private @time_png(%px: !llvm.ptr, %w: i64, %h: i64, %level: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %r = llvm.call @png_encode(%px, %w, %h, %level, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %d = arith.subi %t1, %t0 : i64
    return %d : i64
  }

  func.func @test_png_encode_bench() -> i64 attributes {test.cases = "base", test.timeout_ms = 600000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c57 = arith.constant 57 : i64
    %w = arith.constant 1024 : i64
    %h = arith.constant 768 : i64
    %n = arith.muli %w, %h : i64
    %nb = arith.muli %n, %c4 : i64
    %cap0 = arith.muli %nb, %c4 : i64
    %cap = arith.addi %cap0, %c57 : i64
    %px = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    func.call @t_img_synth(%px, %w, %h, %c1) : (!llvm.ptr, i64, i64, i64) -> ()
    %a0 = func.call @time_png(%px, %w, %h, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %a1 = func.call @time_png(%px, %w, %h, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %a2 = func.call @time_png(%px, %w, %h, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %m0 = llvm.mlir.addressof @m_b0 : !llvm.ptr
    func.call @t_bench3(%m0, %a0, %a1, %a2) : (!llvm.ptr, i64, i64, i64) -> ()
    %b0 = func.call @time_png(%px, %w, %h, %c6, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %b1 = func.call @time_png(%px, %w, %h, %c6, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %b2 = func.call @time_png(%px, %w, %h, %c6, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %m6 = llvm.mlir.addressof @m_b6 : !llvm.ptr
    func.call @t_bench3(%m6, %b0, %b1, %b2) : (!llvm.ptr, i64, i64, i64) -> ()
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %c0 : i64
  }
}
