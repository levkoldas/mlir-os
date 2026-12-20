// Serial throughput of the byte codecs and checksums on one CPU, the
// figures the guest/lib/compress and guest/lib/crc headers quote.
//
// test_codec_seq_bench: a 4 MiB word text (256 pseudo-random words of 2 to
//   10 letters drawn with a skew towards the first ones, spaces, sentence
//   breaks and numbers; compresses about like English prose) and 8 MiB of
//   pseudo-random bytes.  Each line is "codec <name> n <bytes> us <fastest
//   of 7 rounds, preemption disabled> MBps <bytes / us> out <bytes
//   produced>"; the rounds run every job once each, interleaved, so a busy
//   host slows them alike.  lz4 levels 1 and 9 and zstd levels 1, 3 and 19
//   encode the text in 64 KiB chunks as the store's extents do (zstd 19
//   over the first 1 MiB) and decode their chunks again; deflate level 6
//   and inflate run over the first 1 MiB as one stream (PNG, gzip); crc32,
//   crc32c, adler32 and xxh64 run 32 passes over 256 KiB of the random
//   bytes (cache-resident).  Every decode must reproduce its input exactly
//   (1 otherwise), so the bench doubles as a round trip of every codec at
//   the chunk size the store uses.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @lz4_encode(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @lz4_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @zstd_encode(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @zstd_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @deflate_encode(!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @inflate_stream(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @crc32_seq(i32, !llvm.ptr, i64) -> i32
  llvm.func @crc32c_seq(i32, !llvm.ptr, i64) -> i32
  llvm.func @adler32(i32, !llvm.ptr, i64) -> i32
  llvm.func @xxh64(!llvm.ptr, i64, i64) -> i64
  func.func private @t_fill_bytes(!llvm.ptr, i64, i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()

  llvm.mlir.global internal constant @m_codec("codec \00")
  llvm.mlir.global internal constant @m_n(" n \00")
  llvm.mlir.global internal constant @m_us(" us \00")
  llvm.mlir.global internal constant @m_mb(" MBps \00")
  llvm.mlir.global internal constant @m_out(" out \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")
  llvm.mlir.global internal constant @m_bad("codec round trip failed: \00")
  llvm.mlir.global internal constant @n_lz4e1("lz4-1-enc\00")
  llvm.mlir.global internal constant @n_lz4d1("lz4-1-dec\00")
  llvm.mlir.global internal constant @n_lz4e9("lz4-9-enc\00")
  llvm.mlir.global internal constant @n_lz4d9("lz4-9-dec\00")
  llvm.mlir.global internal constant @n_zse1("zstd-1-enc\00")
  llvm.mlir.global internal constant @n_zsd1("zstd-1-dec\00")
  llvm.mlir.global internal constant @n_zse3("zstd-3-enc\00")
  llvm.mlir.global internal constant @n_zsd3("zstd-3-dec\00")
  llvm.mlir.global internal constant @n_zse19("zstd-19-enc\00")
  llvm.mlir.global internal constant @n_zsd19("zstd-19-dec\00")
  llvm.mlir.global internal constant @n_dfe("deflate-6-enc\00")
  llvm.mlir.global internal constant @n_dfd("inflate\00")
  llvm.mlir.global internal constant @n_crc32("crc32\00")
  llvm.mlir.global internal constant @n_crc32c("crc32c\00")
  llvm.mlir.global internal constant @n_adler("adler32\00")
  llvm.mlir.global internal constant @n_xxh64("xxh64\00")
  llvm.mlir.global internal @sink(0 : i64) {addr_space = 0 : i32} : i64

  // ctx slots (i64): 0 src, 1 n, 2 enc, 3 encoded chunk capacity, 4 lens
  // (i64 per chunk), 5 out, 6 codec (0 lz4, 1 zstd, 2 deflate, 3 crc32,
  // 4 crc32c, 5 adler32, 6 xxh64), 7 level, 8 bytes produced.
  func.func private @slot(%ctx: !llvm.ptr, %k: i64) -> i64 {
    %p = llvm.getelementptr %ctx[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @pslot(%ctx: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %ctx[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> !llvm.ptr
    return %v : !llvm.ptr
  }
  func.func private @set(%ctx: !llvm.ptr, %k: i64, %v: i64) {
    %p = llvm.getelementptr %ctx[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %p : i64, !llvm.ptr
    return
  }
  func.func private @pset(%ctx: !llvm.ptr, %k: i64, %v: !llvm.ptr) {
    %p = llvm.getelementptr %ctx[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %p : !llvm.ptr, !llvm.ptr
    return
  }

  // The word text: n bytes from seed.
  func.func private @words(%p: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c13 = arith.constant 13 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c24 = arith.constant 24 : i64
    %c26 = arith.constant 26 : i64
    %c32 = arith.constant 32 : i64
    %c46 = arith.constant 46 : i64
    %c48 = arith.constant 48 : i64
    %c97 = arith.constant 97 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %c4096 = arith.constant 4096 : i64
    %c100000 = arith.constant 100000 : i64
    // Word k: dict[16 k] = length, dict[16 k + 1 ..] its letters.
    %dict = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %s1 = scf.for %k = %c0 to %c256 step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %x1 = func.call @xs(%x) : (i64) -> i64
      %l0 = arith.remui %x1, %c9 : i64
      %l = arith.addi %l0, %c2 : i64
      %base = arith.muli %k, %c16 : i64
      func.call @st8(%dict, %base, %l) : (!llvm.ptr, i64, i64) -> ()
      %x2 = scf.for %j = %c0 to %l step %c1 iter_args(%y = %x1) -> (i64) : i64 {
        %y1 = func.call @xs(%y) : (i64) -> i64
        %yh = arith.shrui %y1, %c24 : i64
        %ch0 = arith.remui %yh, %c26 : i64
        %ch = arith.addi %ch0, %c97 : i64
        %at0 = arith.addi %base, %c1 : i64
        %at = arith.addi %at0, %j : i64
        func.call @st8(%dict, %at, %ch) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %y1 : i64
      }
      scf.yield %x2 : i64
    }
    %fin:2 = scf.while (%pos = %c0, %x = %s1) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %pos, %n : i64
      scf.condition(%more) %pos, %x : i64, i64
    } do {
    ^bb0(%pos: i64, %x: i64):
      %x1 = func.call @xs(%x) : (i64) -> i64
      // Skewed word index: the AND of two uniform bytes.
      %a = arith.andi %x1, %c255 : i64
      %b0 = arith.shrui %x1, %c8 : i64
      %b = arith.andi %b0, %c255 : i64
      %w = arith.andi %a, %b : i64
      %base = arith.muli %w, %c16 : i64
      %l = func.call @ld8(%dict, %base) : (!llvm.ptr, i64) -> i64
      %pos1 = scf.for %j = %c0 to %l step %c1 iter_args(%q = %pos) -> (i64) : i64 {
        %in = arith.cmpi ult, %q, %n : i64
        scf.if %in {
          %at0 = arith.addi %base, %c1 : i64
          %at = arith.addi %at0, %j : i64
          %ch = func.call @ld8(%dict, %at) : (!llvm.ptr, i64) -> i64
          func.call @st8(%p, %q, %ch) : (!llvm.ptr, i64, i64) -> ()
        }
        %q1 = arith.addi %q, %c1 : i64
        scf.yield %q1 : i64
      }
      // Numbers after one word in 16, sentence breaks after one in 16.
      %sel0 = arith.shrui %x1, %c16 : i64
      %sel = arith.andi %sel0, %c15 : i64
      %isnum = arith.cmpi eq, %sel, %c0 : i64
      %isdot = arith.cmpi eq, %sel, %c1 : i64
      %pos2 = scf.if %isnum -> (i64) {
        %v0 = arith.shrui %x1, %c32 : i64
        %v = arith.remui %v0, %c100000 : i64
        %sp = func.call @put(%p, %n, %pos1, %c32) : (!llvm.ptr, i64, i64, i64) -> i64
        %e:3 = scf.while (%r = %v, %q = %sp, %first = %c1) : (i64, i64, i64) -> (i64, i64, i64) {
          %nz = arith.cmpi ne, %r, %c0 : i64
          %f = arith.cmpi ne, %first, %c0 : i64
          %go = arith.ori %nz, %f : i1
          scf.condition(%go) %r, %q, %first : i64, i64, i64
        } do {
        ^bb0(%r: i64, %q: i64, %first: i64):
          %d = arith.remui %r, %c10 : i64
          %dc = arith.addi %d, %c48 : i64
          %q1 = func.call @put(%p, %n, %q, %dc) : (!llvm.ptr, i64, i64, i64) -> i64
          %r1 = arith.divui %r, %c10 : i64
          scf.yield %r1, %q1, %c0 : i64, i64, i64
        }
        scf.yield %e#1 : i64
      } else {
        %q = scf.if %isdot -> (i64) {
          %q1 = func.call @put(%p, %n, %pos1, %c46) : (!llvm.ptr, i64, i64, i64) -> i64
          %q2 = func.call @put(%p, %n, %q1, %c13) : (!llvm.ptr, i64, i64, i64) -> i64
          %q3 = func.call @put(%p, %n, %q2, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %q3 : i64
        } else {
          scf.yield %pos1 : i64
        }
        scf.yield %q : i64
      }
      %pos3 = func.call @put(%p, %n, %pos2, %c32) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %pos3, %x1 : i64, i64
    }
    llvm.call @free(%dict) : (!llvm.ptr) -> ()
    return
  }
  func.func private @xs(%x: i64) -> i64 {
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c13 = arith.constant 13 : i64
    %a = arith.shli %x, %c13 : i64
    %x1 = arith.xori %x, %a : i64
    %b = arith.shrui %x1, %c7 : i64
    %x2 = arith.xori %x1, %b : i64
    %c = arith.shli %x2, %c9 : i64
    %x3 = arith.xori %x2, %c : i64
    return %x3 : i64
  }
  func.func private @put(%p: !llvm.ptr, %n: i64, %q: i64, %v: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %in = arith.cmpi ult, %q, %n : i64
    scf.if %in {
      func.call @st8(%p, %q, %v) : (!llvm.ptr, i64, i64) -> ()
    }
    %q1 = arith.addi %q, %c1 : i64
    return %q1 : i64
  }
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

  // Encodes src in 64 KiB chunks (deflate: one stream); slot 8 = total.
  func.func private @b_enc(%ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %chunk = arith.constant 65536 : i64
    %src = func.call @pslot(%ctx, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %n = func.call @slot(%ctx, %c1) : (!llvm.ptr, i64) -> i64
    %enc = func.call @pslot(%ctx, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %ecap = func.call @slot(%ctx, %c3) : (!llvm.ptr, i64) -> i64
    %lens = func.call @pslot(%ctx, %c4) : (!llvm.ptr, i64) -> !llvm.ptr
    %codec = func.call @slot(%ctx, %c6) : (!llvm.ptr, i64) -> i64
    %level = func.call @slot(%ctx, %c7) : (!llvm.ptr, i64) -> i64
    %isdef = arith.cmpi eq, %codec, %c2 : i64
    %tot = scf.if %isdef -> (i64) {
      %l = llvm.call @deflate_encode(%enc, %ecap, %src, %n, %level, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
      %lp = llvm.getelementptr %lens[0] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %l, %lp : i64, !llvm.ptr
      scf.yield %l : i64
    } else {
      %nch = arith.divui %n, %chunk : i64
      %t = scf.for %k = %c0 to %nch step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %so = arith.muli %k, %chunk : i64
        %eo = arith.muli %k, %ecap : i64
        %sp = llvm.getelementptr %src[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ep = llvm.getelementptr %enc[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %islz = arith.cmpi eq, %codec, %c0 : i64
        %l = scf.if %islz -> (i64) {
          %x = llvm.call @lz4_encode(%ep, %ecap, %sp, %chunk, %level) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
          scf.yield %x : i64
        } else {
          %x = llvm.call @zstd_encode(%ep, %ecap, %sp, %chunk, %level) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
          scf.yield %x : i64
        }
        %lp = llvm.getelementptr %lens[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %l, %lp : i64, !llvm.ptr
        %acc1 = arith.addi %acc, %l : i64
        scf.yield %acc1 : i64
      }
      scf.yield %t : i64
    }
    func.call @set(%ctx, %c8, %tot) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Decodes the chunks b_enc made into out; slot 8 = total decoded.
  func.func private @b_dec(%ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %chunk = arith.constant 65536 : i64
    %n = func.call @slot(%ctx, %c1) : (!llvm.ptr, i64) -> i64
    %enc = func.call @pslot(%ctx, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %ecap = func.call @slot(%ctx, %c3) : (!llvm.ptr, i64) -> i64
    %lens = func.call @pslot(%ctx, %c4) : (!llvm.ptr, i64) -> !llvm.ptr
    %out = func.call @pslot(%ctx, %c5) : (!llvm.ptr, i64) -> !llvm.ptr
    %codec = func.call @slot(%ctx, %c6) : (!llvm.ptr, i64) -> i64
    %isdef = arith.cmpi eq, %codec, %c2 : i64
    %tot = scf.if %isdef -> (i64) {
      %lp = llvm.getelementptr %lens[0] : (!llvm.ptr) -> !llvm.ptr, i64
      %l = llvm.load %lp : !llvm.ptr -> i64
      %used = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %d = llvm.call @inflate_stream(%out, %n, %enc, %l, %used, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %d : i64
    } else {
      %nch = arith.divui %n, %chunk : i64
      %t = scf.for %k = %c0 to %nch step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %oo = arith.muli %k, %chunk : i64
        %eo = arith.muli %k, %ecap : i64
        %op = llvm.getelementptr %out[%oo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ep = llvm.getelementptr %enc[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %lp = llvm.getelementptr %lens[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %l = llvm.load %lp : !llvm.ptr -> i64
        %islz = arith.cmpi eq, %codec, %c0 : i64
        %d = scf.if %islz -> (i64) {
          %x = llvm.call @lz4_decode(%op, %chunk, %ep, %l) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          scf.yield %x : i64
        } else {
          %x = llvm.call @zstd_decode(%op, %chunk, %ep, %l) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          scf.yield %x : i64
        }
        %acc1 = arith.addi %acc, %d : i64
        scf.yield %acc1 : i64
      }
      scf.yield %t : i64
    }
    func.call @set(%ctx, %c8, %tot) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Checksums n bytes with the codec of slot 6 as n / 256 KiB passes over
  // the first 256 KiB of src (cache-resident: the kernels, not DRAM).
  func.func private @b_sum(%ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %z32 = arith.constant 0 : i32
    %one32 = arith.constant 1 : i32
    %src = func.call @pslot(%ctx, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %ntot = func.call @slot(%ctx, %c1) : (!llvm.ptr, i64) -> i64
    %codec = func.call @slot(%ctx, %c6) : (!llvm.ptr, i64) -> i64
    %n = arith.constant 262144 : i64
    %passes = arith.divui %ntot, %n : i64
    %is3 = arith.cmpi eq, %codec, %c3 : i64
    %is4 = arith.cmpi eq, %codec, %c4 : i64
    %is5 = arith.cmpi eq, %codec, %c5 : i64
    %vs = scf.for %pass = %c0 to %passes step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
    %v = scf.if %is3 -> (i64) {
      %h = llvm.call @crc32_seq(%z32, %src, %n) : (i32, !llvm.ptr, i64) -> i32
      %x = arith.extui %h : i32 to i64
      scf.yield %x : i64
    } else {
      %v1 = scf.if %is4 -> (i64) {
        %h = llvm.call @crc32c_seq(%z32, %src, %n) : (i32, !llvm.ptr, i64) -> i32
        %x = arith.extui %h : i32 to i64
        scf.yield %x : i64
      } else {
        %v2 = scf.if %is5 -> (i64) {
          %h = llvm.call @adler32(%one32, %src, %n) : (i32, !llvm.ptr, i64) -> i32
          %x = arith.extui %h : i32 to i64
          scf.yield %x : i64
        } else {
          %h = llvm.call @xxh64(%src, %n, %c0) : (!llvm.ptr, i64, i64) -> i64
          scf.yield %h : i64
        }
        scf.yield %v2 : i64
      }
      scf.yield %v1 : i64
    }
    %acc1 = arith.xori %acc, %v : i64
    scf.yield %acc1 : i64
    }
    %s = llvm.mlir.addressof @sink : !llvm.ptr
    llvm.store volatile %vs, %s : i64, !llvm.ptr
    return
  }

  func.func private @line(%name: !llvm.ptr, %n: i64, %ns: i64, %out: i64) {
    %c1 = arith.constant 1 : i64
    %c1000 = arith.constant 1000 : i64
    %a = llvm.mlir.addressof @m_codec : !llvm.ptr
    llvm.call @puts(%a) : (!llvm.ptr) -> ()
    llvm.call @puts(%name) : (!llvm.ptr) -> ()
    %b = llvm.mlir.addressof @m_n : !llvm.ptr
    llvm.call @puts(%b) : (!llvm.ptr) -> ()
    llvm.call @putu64(%n) : (i64) -> ()
    %c = llvm.mlir.addressof @m_us : !llvm.ptr
    llvm.call @puts(%c) : (!llvm.ptr) -> ()
    %us = arith.divui %ns, %c1000 : i64
    llvm.call @putu64(%us) : (i64) -> ()
    %d = llvm.mlir.addressof @m_mb : !llvm.ptr
    llvm.call @puts(%d) : (!llvm.ptr) -> ()
    %us1 = arith.maxui %us, %c1 : i64
    %mb = arith.divui %n, %us1 : i64
    llvm.call @putu64(%mb) : (i64) -> ()
    %e = llvm.mlir.addressof @m_out : !llvm.ptr
    llvm.call @puts(%e) : (!llvm.ptr) -> ()
    llvm.call @putu64(%out) : (i64) -> ()
    %f = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%f) : (!llvm.ptr) -> ()
    return
  }

  // The jobs: (op 0 encode / 1 decode / 2 checksum, codec, level, bytes)
  // in round order; a decode follows its encode.
  llvm.mlir.global internal constant @jobs(dense<[
      0, 0, 1, 4194304,   1, 0, 1, 4194304,
      0, 0, 9, 4194304,   1, 0, 9, 4194304,
      0, 1, 1, 4194304,   1, 1, 1, 4194304,
      0, 1, 3, 4194304,   1, 1, 3, 4194304,
      0, 1, 19, 1048576,  1, 1, 19, 1048576,
      0, 2, 6, 1048576,   1, 2, 6, 1048576,
      2, 3, 0, 8388608,   2, 4, 0, 8388608,   2, 5, 0, 8388608,   2, 6, 0, 8388608]> : tensor<64xi64>) {addr_space = 0 : i32} : !llvm.array<64 x i64>

  func.func private @jobname(%k: i64) -> !llvm.ptr {
    %n0 = llvm.mlir.addressof @n_lz4e1 : !llvm.ptr
    %n1 = llvm.mlir.addressof @n_lz4d1 : !llvm.ptr
    %n2 = llvm.mlir.addressof @n_lz4e9 : !llvm.ptr
    %n3 = llvm.mlir.addressof @n_lz4d9 : !llvm.ptr
    %n4 = llvm.mlir.addressof @n_zse1 : !llvm.ptr
    %n5 = llvm.mlir.addressof @n_zsd1 : !llvm.ptr
    %n6 = llvm.mlir.addressof @n_zse3 : !llvm.ptr
    %n7 = llvm.mlir.addressof @n_zsd3 : !llvm.ptr
    %n8 = llvm.mlir.addressof @n_zse19 : !llvm.ptr
    %n9 = llvm.mlir.addressof @n_zsd19 : !llvm.ptr
    %n10 = llvm.mlir.addressof @n_dfe : !llvm.ptr
    %n11 = llvm.mlir.addressof @n_dfd : !llvm.ptr
    %n12 = llvm.mlir.addressof @n_crc32 : !llvm.ptr
    %n13 = llvm.mlir.addressof @n_crc32c : !llvm.ptr
    %n14 = llvm.mlir.addressof @n_adler : !llvm.ptr
    %n15 = llvm.mlir.addressof @n_xxh64 : !llvm.ptr
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> !llvm.ptr
    case 0 { scf.yield %n0 : !llvm.ptr }
    case 1 { scf.yield %n1 : !llvm.ptr }
    case 2 { scf.yield %n2 : !llvm.ptr }
    case 3 { scf.yield %n3 : !llvm.ptr }
    case 4 { scf.yield %n4 : !llvm.ptr }
    case 5 { scf.yield %n5 : !llvm.ptr }
    case 6 { scf.yield %n6 : !llvm.ptr }
    case 7 { scf.yield %n7 : !llvm.ptr }
    case 8 { scf.yield %n8 : !llvm.ptr }
    case 9 { scf.yield %n9 : !llvm.ptr }
    case 10 { scf.yield %n10 : !llvm.ptr }
    case 11 { scf.yield %n11 : !llvm.ptr }
    case 12 { scf.yield %n12 : !llvm.ptr }
    case 13 { scf.yield %n13 : !llvm.ptr }
    case 14 { scf.yield %n14 : !llvm.ptr }
    default { scf.yield %n15 : !llvm.ptr }
    return %r : !llvm.ptr
  }

  func.func private @job(%k: i64, %f: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %g = llvm.mlir.addressof @jobs : !llvm.ptr
    %k4 = arith.muli %k, %c4 : i64
    %i = arith.addi %k4, %f : i64
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // Seven rounds over all jobs, each job timed once per round with
  // preemption disabled; a job's figure is its fastest round.  Rounds
  // interleave the jobs so a busy host slows all of them alike.  Every
  // decode is compared with the text.
  func.func @test_codec_seq_bench() -> i64 attributes {test.cases = "base", test.timeout_ms = 600000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %false = arith.constant false
    %max = arith.constant 9223372036854775807 : i64
    %n = arith.constant 4194304 : i64
    %nr = arith.constant 8388608 : i64
    %ecap = arith.constant 69632 : i64
    %seed = arith.constant 88172645463325252 : i64
    %seed2 = arith.constant 7046029254386353131 : i64
    %src = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %rnd = llvm.call @alloc(%nr) : (i64) -> !llvm.ptr
    %encb = arith.muli %c64, %ecap : i64
    %enc = llvm.call @alloc(%encb) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %lensb = arith.muli %c64, %c64 : i64
    %lens = llvm.call @alloc(%lensb) : (i64) -> !llvm.ptr
    %best = llvm.alloca %c16 x i64 : (i64) -> !llvm.ptr
    %prod = llvm.alloca %c16 x i64 : (i64) -> !llvm.ptr
    scf.for %k = %c0 to %c16 step %c1 : i64 {
      %bp = llvm.getelementptr %best[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %max, %bp : i64, !llvm.ptr
    }
    %ctx = llvm.alloca %c16 x i64 : (i64) -> !llvm.ptr
    func.call @words(%src, %n, %seed) : (!llvm.ptr, i64, i64) -> ()
    func.call @t_fill_bytes(%rnd, %nr, %seed2) : (!llvm.ptr, i64, i64) -> ()
    func.call @pset(%ctx, %c2, %enc) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @pset(%ctx, %c4, %lens) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    func.call @pset(%ctx, %c5, %out) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %fe = work.fn_addr @b_enc
    %fd = work.fn_addr @b_dec
    %fs = work.fn_addr @b_sum
    %bad = scf.for %round = %c0 to %c7 step %c1 iter_args(%bad0 = %false) -> (i1) : i64 {
      %b1 = scf.for %k = %c0 to %c16 step %c1 iter_args(%bk = %bad0) -> (i1) : i64 {
        %op = func.call @job(%k, %c0) : (i64, i64) -> i64
        %codec = func.call @job(%k, %c1) : (i64, i64) -> i64
        %level = func.call @job(%k, %c2) : (i64, i64) -> i64
        %len = func.call @job(%k, %c3) : (i64, i64) -> i64
        %issum = arith.cmpi eq, %op, %c2 : i64
        %isdef = arith.cmpi eq, %codec, %c2 : i64
        %buf = arith.select %issum, %rnd, %src : !llvm.ptr
        %cap = arith.select %isdef, %encb, %ecap : i64
        func.call @pset(%ctx, %c0, %buf) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        func.call @set(%ctx, %c1, %len) : (!llvm.ptr, i64, i64) -> ()
        func.call @set(%ctx, %c3, %cap) : (!llvm.ptr, i64, i64) -> ()
        func.call @set(%ctx, %c6, %codec) : (!llvm.ptr, i64, i64) -> ()
        func.call @set(%ctx, %c7, %level) : (!llvm.ptr, i64, i64) -> ()
        %isenc = arith.cmpi eq, %op, %c0 : i64
        %f1 = arith.select %isenc, %fe, %fd : !llvm.ptr
        %fn = arith.select %issum, %fs, %f1 : !llvm.ptr
        llvm.call @preempt_disable() : () -> ()
        %t0 = llvm.call @monotonic_ns() : () -> i64
        llvm.call %fn(%ctx) : !llvm.ptr, (!llvm.ptr) -> ()
        %t1 = llvm.call @monotonic_ns() : () -> i64
        llvm.call @preempt_enable() : () -> ()
        %d = arith.subi %t1, %t0 : i64
        %bp = llvm.getelementptr %best[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %b = llvm.load %bp : !llvm.ptr -> i64
        %bn = arith.minsi %b, %d : i64
        llvm.store %bn, %bp : i64, !llvm.ptr
        %got = func.call @slot(%ctx, %c8) : (!llvm.ptr, i64) -> i64
        %pp = llvm.getelementptr %prod[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %got, %pp : i64, !llvm.ptr
        %isdec = arith.cmpi eq, %op, %c1 : i64
        %wrong = scf.if %isdec -> (i1) {
          %cmp = llvm.call @memcmp(%out, %src, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i32
          %z = arith.constant 0 : i32
          %same = arith.cmpi eq, %cmp, %z : i32
          %full = arith.cmpi eq, %got, %len : i64
          %ok = arith.andi %same, %full : i1
          %true = arith.constant true
          %w = arith.xori %ok, %true : i1
          scf.if %w {
            %m = llvm.mlir.addressof @m_bad : !llvm.ptr
            llvm.call @puts(%m) : (!llvm.ptr) -> ()
            %nm = func.call @jobname(%k) : (i64) -> !llvm.ptr
            llvm.call @puts(%nm) : (!llvm.ptr) -> ()
            %nl = llvm.mlir.addressof @m_nl : !llvm.ptr
            llvm.call @puts(%nl) : (!llvm.ptr) -> ()
          }
          %z8 = arith.constant 0 : i8
          %u = llvm.call @memset(%out, %z8, %len) : (!llvm.ptr, i8, i64) -> !llvm.ptr
          scf.yield %w : i1
        } else {
          scf.yield %false : i1
        }
        %bk1 = arith.ori %bk, %wrong : i1
        scf.yield %bk1 : i1
      }
      scf.yield %b1 : i1
    }
    scf.for %k = %c0 to %c16 step %c1 : i64 {
      %nm = func.call @jobname(%k) : (i64) -> !llvm.ptr
      %len = func.call @job(%k, %c3) : (i64, i64) -> i64
      %bp = llvm.getelementptr %best[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %b = llvm.load %bp : !llvm.ptr -> i64
      %op = func.call @job(%k, %c0) : (i64, i64) -> i64
      %issum = arith.cmpi eq, %op, %c2 : i64
      %pp = llvm.getelementptr %prod[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pv = llvm.load %pp : !llvm.ptr -> i64
      %o = arith.select %issum, %c0, %pv : i64
      func.call @line(%nm, %len, %b, %o) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%rnd) : (!llvm.ptr) -> ()
    llvm.call @free(%enc) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%lens) : (!llvm.ptr) -> ()
    %r = arith.extui %bad : i1 to i64
    return %r : i64
  }
}
