// Multi-frame Zstandard (guest/lib/compress/zstdenc.mlir: one independent
// frame per @ZSTD_JOB-byte job from @ZSTD_PAR_MIN bytes on;
// guest/lib/compress/zstd.mlir: frame-parallel decoding of inputs whose
// frames all state Frame_Content_Size) and its timings.
//
// test_zstd_multiframe: 2-bit text, max(3 MiB, @ZSTD_DEC_PAR_MIN) + 777
//   bytes at level 1 and 3 MiB + 777 at level 3, encode to
//   ceil(n / @ZSTD_JOB) frames, each stating its job's size as
//   Frame_Content_Size, byte-identical with preemption disabled (the jobs
//   in a loop); they decode to the input in parallel and serially; with a
//   skippable frame between two copies the frame-parallel path still
//   decodes both.  Followed by @z_nofcs (`zstd -19 --no-content-size
//   --no-check` of the first 1000 bytes of ((i mod 251) xor (i >> 18)):
//   no Frame_Content_Size) the input falls back to the serial decoder and
//   still decodes exactly.  A flipped content checksum byte in the first
//   frame, an output one byte short, and a Frame_Content_Size one below
//   the truth (second frame) fail with the serial decoder's error.  With a
//   raw-content dictionary (the first 4000 input bytes) every frame
//   names no dictionary id but needs it: zstd_decompress_dict decodes the
//   frames in parallel and serially, zstd_decode without it fails.
// test_zstd_par_bench: 256 KiB .. 16 MiB of 2-bit text at level 3, encode
//   and decode, serial (preemption disabled: the jobs one after another,
//   below @ZSTD_PAR_MIN the single frame) against parallel.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()
  llvm.func @zstd_encode(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @zstd_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @zstd_compress_dict(!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @zstd_decompress_dict(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @t_fill_bytes(!llvm.ptr, i64, i64)
  func.func private @t_best3_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_best3_serial_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_bench_line(!llvm.ptr, i64, i64, i64)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.mlir.global internal constant @n_enc("zstd_encode\00")
  llvm.mlir.global internal constant @n_dec("zstd_decode\00")
  llvm.mlir.global internal constant @z_nofcs("(\B5/\FD\00h-\08\00\B4\0F\00\01\02\03\04\05\06\07\08\09\0A\0B\0C\0D\0E\0F\10\11\12\13\14\15\16\17\18\19\1A\1B\1C\1D\1E\1F !\22#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\5C]^_`abcdefghijklmnopqrstuvwxyz{|}~\7F\80\81\82\83\84\85\86\87\88\89\8A\8B\8C\8D\8E\8F\90\91\92\93\94\95\96\97\98\99\9A\9B\9C\9D\9E\9F\A0\A1\A2\A3\A4\A5\A6\A7\A8\A9\AA\AB\AC\AD\AE\AF\B0\B1\B2\B3\B4\B5\B6\B7\B8\B9\BA\BB\BC\BD\BE\BF\C0\C1\C2\C3\C4\C5\C6\C7\C8\C9\CA\CB\CC\CD\CE\CF\D0\D1\D2\D3\D4\D5\D6\D7\D8\D9\DA\DB\DC\DD\DE\DF\E0\E1\E2\E3\E4\E5\E6\E7\E8\E9\EA\EB\EC\ED\EE\EF\F0\F1\F2\F3\F4\F5\F6\F7\F8\F9\FA\01\00{u\FE\CAH\01")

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
  // Little-endian value of the k bytes at p[i] (k <= 8).
  func.func private @le(%p: !llvm.ptr, %i: i64, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %r = scf.for %j = %c0 to %k step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %o = arith.addi %i, %j : i64
      %b = func.call @ld8(%p, %o) : (!llvm.ptr, i64) -> i64
      %s = arith.muli %j, %c8 : i64
      %v = arith.shli %b, %s : i64
      %a1 = arith.ori %acc, %v : i64
      scf.yield %a1 : i64
    }
    return %r : i64
  }
  // Stores the k-byte little-endian v at p[i].
  func.func private @wle(%p: !llvm.ptr, %i: i64, %k: i64, %v: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    scf.for %j = %c0 to %k step %c1 : i64 {
      %o = arith.addi %i, %j : i64
      %s = arith.muli %j, %c8 : i64
      %b = arith.shrui %v, %s : i64
      func.call @st8(%p, %o, %b) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }
  func.func private @flip(%p: !llvm.ptr, %i: i64) {
    %c1 = arith.constant 1 : i64
    %v = func.call @ld8(%p, %i) : (!llvm.ptr, i64) -> i64
    %x = arith.xori %v, %c1 : i64
    func.call @st8(%p, %i, %x) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // n bytes 'a'..'d' (2 bits of entropy each: compressible text).
  func.func private @text4(%p: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c97 = arith.constant 97 : i64
    func.call @t_fill_bytes(%p, %n, %seed) : (!llvm.ptr, i64, i64) -> ()
    scf.for %i = %c0 to %n step %c1 : i64 {
      %v = func.call @ld8(%p, %i) : (!llvm.ptr, i64) -> i64
      %b = arith.andi %v, %c3 : i64
      %t = arith.addi %b, %c97 : i64
      func.call @st8(%p, %i, %t) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }
  // ((i mod 251) xor (i >> 18)) & 255.
  func.func private @pat(%p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c18 = arith.constant 18 : i64
    %c251 = arith.constant 251 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %m = arith.remui %i, %c251 : i64
      %h = arith.shrui %i, %c18 : i64
      %v = arith.xori %m, %h : i64
      func.call @st8(%p, %i, %v) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // Walks the Zstandard frames of p[0, len) (no dictionary ids): (frames,
  // offset of frame 1, offset of frame 1's Frame_Content_Size field,
  // that field's size), frames -1 when frame k does not state
  // min(@ZSTD_JOB, n - k @ZSTD_JOB) or the frames do not end at len.
  func.func private @walk(%p: !llvm.ptr, %len: i64, %n: i64) -> (i64, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c256 = arith.constant 256 : i64
    %cm1 = arith.constant -1 : i64
    %job = layout.constant @ZSTD_JOB
    %w:5 = scf.while (%ip = %c0, %k = %c0, %f1 = %c0, %fo = %c0, %fz = %c0) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64) {
      %more = arith.cmpi ult, %ip, %len : i64
      %ok = arith.cmpi sge, %k, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %ip, %k, %f1, %fo, %fz : i64, i64, i64, i64, i64
    } do {
    ^bb0(%ip: i64, %k: i64, %f1: i64, %fo: i64, %fz: i64):
      %i4 = arith.addi %ip, %c4 : i64
      %fhd = func.call @ld8(%p, %i4) : (!llvm.ptr, i64) -> i64
      %fcsf = arith.shrui %fhd, %c6 : i64
      %s5 = arith.shrui %fhd, %c5 : i64
      %ss = arith.andi %s5, %c1 : i64
      %s2 = arith.shrui %fhd, %c2 : i64
      %ck = arith.andi %s2, %c1 : i64
      %wd = arith.xori %ss, %c1 : i64
      %f0 = arith.cmpi eq, %fcsf, %c0 : i64
      %fp = arith.shli %c1, %fcsf : i64
      %fsz = arith.select %f0, %ss, %fp : i64
      %h0 = arith.addi %ip, %c5 : i64
      %hf = arith.addi %h0, %wd : i64
      %fraw = func.call @le(%p, %hf, %fsz) : (!llvm.ptr, i64, i64) -> i64
      %two = arith.cmpi eq, %fsz, %c2 : i64
      %fadd = arith.addi %fraw, %c256 : i64
      %fcs = arith.select %two, %fadd, %fraw : i64
      %q0 = arith.addi %hf, %fsz : i64
      %b:2 = scf.while (%q = %q0, %last = %c0) : (i64, i64) -> (i64, i64) {
        %go = arith.cmpi eq, %last, %c0 : i64
        scf.condition(%go) %q, %last : i64, i64
      } do {
      ^bb0(%q: i64, %last: i64):
        %bh = func.call @le(%p, %q, %c3) : (!llvm.ptr, i64, i64) -> i64
        %lb = arith.andi %bh, %c1 : i64
        %bt0 = arith.shrui %bh, %c1 : i64
        %bt = arith.andi %bt0, %c3 : i64
        %bs = arith.shrui %bh, %c3 : i64
        %rle = arith.cmpi eq, %bt, %c1 : i64
        %cl = arith.select %rle, %c1, %bs : i64
        %q3 = arith.addi %q, %c3 : i64
        %qn = arith.addi %q3, %cl : i64
        scf.yield %qn, %lb : i64, i64
      }
      %cks = arith.muli %ck, %c4 : i64
      %end = arith.addi %b#0, %cks : i64
      %lo = arith.muli %k, %job : i64
      %rest = arith.subi %n, %lo : i64
      %want = arith.minui %rest, %job : i64
      %good = arith.cmpi eq, %fcs, %want : i64
      %k1 = arith.addi %k, %c1 : i64
      %kn = arith.select %good, %k1, %cm1 : i64
      %isone = arith.cmpi eq, %k, %c1 : i64
      %nf1 = arith.select %isone, %ip, %f1 : i64
      %nfo = arith.select %isone, %hf, %fo : i64
      %nfz = arith.select %isone, %fsz, %fz : i64
      scf.yield %end, %kn, %nf1, %nfo, %nfz : i64, i64, i64, i64, i64
    }
    %exact = arith.cmpi eq, %w#0, %len : i64
    %r = arith.select %exact, %w#1, %cm1 : i64
    return %r, %w#2, %w#3, %w#4 : i64, i64, i64, i64
  }

  func.func private @dec_serial(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %n: i64) -> i64 {
    llvm.call @preempt_disable() : () -> ()
    %r = llvm.call @zstd_decode(%dst, %cap, %src, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @preempt_enable() : () -> ()
    return %r : i64
  }

  // zstd_decode of src[0, len) into back (cap) in parallel and serially:
  // 0 when both give want bytes equal to ref, else code.
  func.func private @dec_both(%back: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %len: i64, %ref: !llvm.ptr, %want: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %d1 = llvm.call @zstd_decode(%back, %cap, %src, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %x1 = func.call @t_expect_eq(%c0, %d1, %want, %code) : (i64, i64, i64, i64) -> i64
    %ok1 = func.call @t_memeq(%back, %ref, %want) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %x2 = func.call @t_expect(%x1, %ok1, %code) : (i64, i1, i64) -> i64
    %d2 = func.call @dec_serial(%back, %cap, %src, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %code1 = arith.addi %code, %c1 : i64
    %x3 = func.call @t_expect_eq(%x2, %d2, %want, %code1) : (i64, i64, i64, i64) -> i64
    %ok2 = func.call @t_memeq(%back, %ref, %want) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %x4 = func.call @t_expect(%x3, %ok2, %code1) : (i64, i1, i64) -> i64
    return %x4 : i64
  }

  // Both decoders fail on src[0, len) with the same error: 0, else code.
  func.func private @dec_fails(%back: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %len: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %d1 = llvm.call @zstd_decode(%back, %cap, %src, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %d2 = func.call @dec_serial(%back, %cap, %src, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %neg = arith.cmpi slt, %d1, %c0 : i64
    %x1 = func.call @t_expect(%c0, %neg, %code) : (i64, i1, i64) -> i64
    %x2 = func.call @t_expect_eq(%x1, %d1, %d2, %code) : (i64, i64, i64, i64) -> i64
    return %x2 : i64
  }

  // test_zstd_multiframe for one level; codes from base.
  func.func private @mf_case(%src: !llvm.ptr, %n: i64, %lv: i64, %base: i64) -> i64 {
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
    %c14 = arith.constant 14 : i64
    %c16 = arith.constant 16 : i64
    %c4000 = arith.constant 4000 : i64
    %cskip = arith.constant 407710288 : i64
    %lnofcs = arith.constant 270 : i64
    %job = layout.constant @ZSTD_JOB
    %n4 = arith.shrui %n, %c2 : i64
    %cap0 = arith.addi %n, %n4 : i64
    %cap = arith.addi %cap0, %c4000 : i64
    %dcap0 = arith.muli %n, %c2 : i64
    %dcap = arith.addi %dcap0, %c4000 : i64
    %ecap = arith.muli %cap, %c2 : i64
    %a = llvm.call @alloc(%ecap) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc(%ecap) : (i64) -> !llvm.ptr
    %ref = llvm.call @alloc(%dcap) : (i64) -> !llvm.ptr
    %back = llvm.call @alloc(%dcap) : (i64) -> !llvm.ptr
    %la = llvm.call @zstd_encode(%a, %cap, %src, %n, %lv) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    llvm.call @preempt_disable() : () -> ()
    %lb = llvm.call @zstd_encode(%b, %cap, %src, %n, %lv) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    llvm.call @preempt_enable() : () -> ()
    %pos = arith.cmpi sgt, %la, %c0 : i64
    %e1 = arith.addi %base, %c1 : i64
    %x1 = func.call @t_expect(%c0, %pos, %e1) : (i64, i1, i64) -> i64
    %e2 = arith.addi %base, %c2 : i64
    %x2 = func.call @t_expect_eq(%x1, %lb, %la, %e2) : (i64, i64, i64, i64) -> i64
    %same = func.call @t_memeq(%a, %b, %la) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %x3 = func.call @t_expect(%x2, %same, %e2) : (i64, i1, i64) -> i64
    // ceil(n / job) frames, each stating its job's size.
    %w:4 = func.call @walk(%a, %la, %n) : (!llvm.ptr, i64, i64) -> (i64, i64, i64, i64)
    %nj0 = arith.addi %n, %job : i64
    %nj1 = arith.subi %nj0, %c1 : i64
    %nj = arith.divui %nj1, %job : i64
    %e3 = arith.addi %base, %c3 : i64
    %x4 = func.call @t_expect_eq(%x3, %w#0, %nj, %e3) : (i64, i64, i64, i64) -> i64
    %e4 = arith.addi %base, %c4 : i64
    %y0 = func.call @dec_both(%back, %dcap, %a, %la, %src, %n, %e4) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %x5 = func.call @t_expect_eq(%x4, %y0, %c0, %y0) : (i64, i64, i64, i64) -> i64
    // Two copies with a skippable frame (8 payload bytes) between them.
    %u0 = llvm.call @memcpy(%b, %a, %la) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    func.call @wle(%b, %la, %c4, %cskip) : (!llvm.ptr, i64, i64, i64) -> ()
    %la4 = arith.addi %la, %c4 : i64
    func.call @wle(%b, %la4, %c4, %c8) : (!llvm.ptr, i64, i64, i64) -> ()
    %la16 = arith.addi %la, %c16 : i64
    %bm = llvm.getelementptr %b[%la16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u1 = llvm.call @memcpy(%bm, %a, %la) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %l2 = arith.addi %la16, %la : i64
    %u2 = llvm.call @memcpy(%ref, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %rn = llvm.getelementptr %ref[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u3 = llvm.call @memcpy(%rn, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %nn = arith.addi %n, %n : i64
    %e6 = arith.addi %base, %c6 : i64
    %y1 = func.call @dec_both(%back, %dcap, %b, %l2, %ref, %nn, %e6) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %x6 = func.call @t_expect_eq(%x5, %y1, %c0, %y1) : (i64, i64, i64, i64) -> i64
    // Followed by a frame without Frame_Content_Size: serial fallback.
    %u4 = llvm.call @memcpy(%b, %a, %la) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %zf = llvm.mlir.addressof @z_nofcs : !llvm.ptr
    %ba = llvm.getelementptr %b[%la] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u5 = llvm.call @memcpy(%ba, %zf, %lnofcs) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %l3 = arith.addi %la, %lnofcs : i64
    %c1000 = arith.constant 1000 : i64
    func.call @pat(%rn, %c1000) : (!llvm.ptr, i64) -> ()
    %n3 = arith.addi %n, %c1000 : i64
    %e8 = arith.addi %base, %c8 : i64
    %y2 = func.call @dec_both(%back, %dcap, %b, %l3, %ref, %n3, %e8) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %x7 = func.call @t_expect_eq(%x6, %y2, %c0, %y2) : (i64, i64, i64, i64) -> i64
    // Errors: frame 0's checksum, an output one byte short, frame 1's
    // Frame_Content_Size one below the truth.
    %u6 = llvm.call @memcpy(%b, %a, %la) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %e10 = arith.addi %base, %c10 : i64
    // Frame 0's checksum: the 4 bytes before frame 1.
    %ck = arith.subi %w#1, %c1 : i64
    func.call @flip(%b, %ck) : (!llvm.ptr, i64) -> ()
    %y3 = func.call @dec_fails(%back, %dcap, %b, %la, %e10) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %x8 = func.call @t_expect_eq(%x7, %y3, %c0, %y3) : (i64, i64, i64, i64) -> i64
    %short = arith.subi %n, %c1 : i64
    %e11 = arith.addi %base, %c11 : i64
    %y4 = func.call @dec_fails(%back, %short, %a, %la, %e11) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %x9 = func.call @t_expect_eq(%x8, %y4, %c0, %y4) : (i64, i64, i64, i64) -> i64
    %u7 = llvm.call @memcpy(%b, %a, %la) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %fv = func.call @le(%b, %w#2, %w#3) : (!llvm.ptr, i64, i64) -> i64
    %fv1 = arith.subi %fv, %c1 : i64
    func.call @wle(%b, %w#2, %w#3, %fv1) : (!llvm.ptr, i64, i64, i64) -> ()
    %e12 = arith.addi %base, %c12 : i64
    %y5 = func.call @dec_fails(%back, %dcap, %b, %la, %e12) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %x10 = func.call @t_expect_eq(%x9, %y5, %c0, %y5) : (i64, i64, i64, i64) -> i64
    // Raw-content dictionary: the first 4000 input bytes.
    %u8 = llvm.call @memcpy(%ref, %src, %c4000) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %ld = llvm.call @zstd_compress_dict(%a, %cap, %src, %n, %lv, %ref, %c4000) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %dpos = arith.cmpi sgt, %ld, %c0 : i64
    %e14 = arith.addi %base, %c14 : i64
    %x11 = func.call @t_expect(%x10, %dpos, %e14) : (i64, i1, i64) -> i64
    %dd = llvm.call @zstd_decompress_dict(%back, %dcap, %a, %ld, %ref, %c4000) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e15 = arith.addi %e14, %c1 : i64
    %x12 = func.call @t_expect_eq(%x11, %dd, %n, %e15) : (i64, i64, i64, i64) -> i64
    %deq = func.call @t_memeq(%back, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %x13 = func.call @t_expect(%x12, %deq, %e15) : (i64, i1, i64) -> i64
    llvm.call @preempt_disable() : () -> ()
    %ds = llvm.call @zstd_decompress_dict(%back, %dcap, %a, %ld, %ref, %c4000) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @preempt_enable() : () -> ()
    %e16 = arith.addi %e15, %c1 : i64
    %x14 = func.call @t_expect_eq(%x13, %ds, %n, %e16) : (i64, i64, i64, i64) -> i64
    %dseq = func.call @t_memeq(%back, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %x15 = func.call @t_expect(%x14, %dseq, %e16) : (i64, i1, i64) -> i64
    %dn = llvm.call @zstd_decode(%back, %dcap, %a, %ld) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %dneg = arith.cmpi slt, %dn, %c0 : i64
    %e17 = arith.addi %e16, %c1 : i64
    %x16 = func.call @t_expect(%x15, %dneg, %e17) : (i64, i1, i64) -> i64
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    llvm.call @free(%ref) : (!llvm.ptr) -> ()
    llvm.call @free(%back) : (!llvm.ptr) -> ()
    return %x16 : i64
  }

  func.func @test_zstd_multiframe() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c100 = arith.constant 100 : i64
    %c200 = arith.constant 200 : i64
    %n = arith.constant 3146505 : i64
    %seed = arith.constant 88172645463325252 : i64
    // Level 1 also at @ZSTD_DEC_PAR_MIN + 777 bytes (parallel decoding).
    %dmin = layout.constant @ZSTD_DEC_PAR_MIN
    %c777 = arith.constant 777 : i64
    %nb0 = arith.addi %dmin, %c777 : i64
    %nb = arith.maxui %nb0, %n : i64
    %src = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    func.call @text4(%src, %nb, %seed) : (!llvm.ptr, i64, i64) -> ()
    %r1 = func.call @mf_case(%src, %nb, %c1, %c100) : (!llvm.ptr, i64, i64, i64) -> i64
    %r2 = func.call @mf_case(%src, %n, %c3, %c200) : (!llvm.ptr, i64, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %r1, %c0, %r1) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %r2, %c0, %r2) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    return %a2 : i64
  }

  // ctx = {src, n, enc, cap, encoded length, back}
  func.func private @b_enc(%ctx: !llvm.ptr) {
    %c3 = arith.constant 3 : i64
    %src = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %ep = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %enc = llvm.load %ep : !llvm.ptr -> !llvm.ptr
    %cp = llvm.getelementptr %ctx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %cap = llvm.load %cp : !llvm.ptr -> i64
    %l = llvm.call @zstd_encode(%enc, %cap, %src, %n, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %lp = llvm.getelementptr %ctx[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %l, %lp : i64, !llvm.ptr
    return
  }
  func.func private @b_dec(%ctx: !llvm.ptr) {
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %ep = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %enc = llvm.load %ep : !llvm.ptr -> !llvm.ptr
    %lp = llvm.getelementptr %ctx[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %l = llvm.load %lp : !llvm.ptr -> i64
    %bp = llvm.getelementptr %ctx[5] : (!llvm.ptr) -> !llvm.ptr, i64
    %back = llvm.load %bp : !llvm.ptr -> !llvm.ptr
    %d = llvm.call @zstd_decode(%back, %n, %enc, %l) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return
  }

  func.func @test_zstd_par_bench() -> i64 attributes {test.cases = "base", test.timeout_ms = 900000 : i64} {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %lo = arith.constant 262144 : i64
    %top = arith.constant 16777216 : i64
    %seed = arith.constant 2463534242 : i64
    %t4 = arith.shrui %top, %c2 : i64
    %cap = arith.addi %top, %t4 : i64
    %src = llvm.call @alloc(%top) : (i64) -> !llvm.ptr
    %enc = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %back = llvm.call @alloc(%top) : (i64) -> !llvm.ptr
    func.call @text4(%src, %top, %seed) : (!llvm.ptr, i64, i64) -> ()
    %ctx = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    llvm.store %src, %ctx : !llvm.ptr, !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %ep = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %enc, %ep : !llvm.ptr, !llvm.ptr
    %cp = llvm.getelementptr %ctx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cap, %cp : i64, !llvm.ptr
    %bp = llvm.getelementptr %ctx[5] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %back, %bp : !llvm.ptr, !llvm.ptr
    %fe = work.fn_addr @b_enc
    %fd = work.fn_addr @b_dec
    %ne = llvm.mlir.addressof @n_enc : !llvm.ptr
    %nd = llvm.mlir.addressof @n_dec : !llvm.ptr
    %fin = scf.while (%n = %lo) : (i64) -> i64 {
      %go = arith.cmpi ule, %n, %top : i64
      scf.condition(%go) %n : i64
    } do {
    ^bb0(%n: i64):
      llvm.store %n, %np : i64, !llvm.ptr
      %t1 = func.call @t_best3_serial_ns(%fe, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t2 = func.call @t_best3_ns(%fe, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%ne, %n, %t1, %t2) : (!llvm.ptr, i64, i64, i64) -> ()
      %t3 = func.call @t_best3_serial_ns(%fd, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t4b = func.call @t_best3_ns(%fd, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%nd, %n, %t3, %t4b) : (!llvm.ptr, i64, i64, i64) -> ()
      %n2 = arith.muli %n, %c2 : i64
      scf.yield %n2 : i64
    }
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%enc) : (!llvm.ptr) -> ()
    llvm.call @free(%back) : (!llvm.ptr) -> ()
    return %c0 : i64
  }
}
