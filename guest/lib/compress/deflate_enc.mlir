// DEFLATE (RFC 1951) compressor.
//
//   deflate_encode(dst, cap, src, len, level, last) -> compressed bytes,
//       or -1 the stream does not fit in cap, -7 out of memory, -10 level
//       not in 0..9.  The output is a pure function of (src, len, level,
//       last); with last = 1 it is a whole stream that inflates with any
//       RFC 1951 decoder (guest: inflate, deflate.mlir).  With last = 0 it
//       is one segment of a stream compressed in independent pieces: every
//       block is non-final and an empty stored block ends the segment on a
//       byte boundary (zlib's Z_FULL_FLUSH: no match reaches back into an
//       earlier segment, which is a separate call), so segments
//       concatenate into one DEFLATE stream whose final segment has
//       last = 1, and each inflates on its own (inflate_stream with
//       last = 0; lib/compress/zlib.mlir's segmented streams).
//
// Parsing follows zlib 1.3.1 deflate.c with its configuration_table
// (good / lazy / nice / chain per level): level 0 writes stored blocks only;
// levels 1..3 parse greedily (deflate_fast: the lazy field is the longest
// match whose positions are still inserted into the hash chains); levels
// 4..9 parse lazily (deflate_slow: a match is emitted only when the match
// starting at the next byte is not longer; the search is skipped once a
// match reaches max_lazy, its chain is cut to a quarter once the previous
// match reaches good, it stops at nice, and 3-byte matches further than
// 4096 bytes are dropped).  Matches are found on hash chains over the
// whole input with a 32 KiB window: head[hash of 3 bytes] and
// prev[position mod 32768], the hash multiplicative (Knuth; zlib-ng's
// hash_calc) on the 3 bytes, match lengths compared 8 bytes at a time.
// Time O(n * chain) worst case, space O(1) beyond the hash chains and the
// 64 KiB symbol buffer.
//
// Blocks: the parse is buffered as at most 16383 symbols (zlib's
// lit_bufsize - 1 at memLevel 8) and every full buffer, and the rest at the
// end, becomes one block.  For each block the exact bit cost of the three
// block types (3.2.4 stored, 3.2.6 fixed, 3.2.7 dynamic; stored blocks are
// split at 65535 bytes and pay the alignment padding from the current bit
// position) is computed and the cheapest is written.  Dynamic blocks use
// optimal length-limited codes (15 bits for literal/length and distance,
// 7 for the code-length code) from huff_lengths (package-merge,
// huffcode.mlir); the HLIT + HDIST lengths are run-length coded as one
// sequence with symbols 16 (3..6 copies), 17 (3..10 zeros) and 18 (11..138
// zeros), and trailing unused lengths are trimmed (HLIT >= 257, HDIST >= 1,
// HCLEN >= 4).  A block without matches sends a single zero distance length
// (3.2.7 permits it).  Empty input is one fixed block holding only the
// end-of-block code.
module {
  llvm.func @codec_ws_get(i64, i64) -> !llvm.ptr
  llvm.func @codec_ws_put(i64, !llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @huff_lengths(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @huff_canon(!llvm.ptr, i64, !llvm.ptr)

  // zlib configuration_table: good, lazy (max_insert for 1..3), nice, chain.
  llvm.mlir.global internal constant @cfg(dense<[0, 0, 0, 0, 4, 4, 8, 4, 4, 5, 16, 8, 4, 6, 32, 32, 4, 4, 16, 16, 8, 16, 32, 32, 8, 16, 128, 128, 8, 32, 128, 256, 32, 128, 258, 1024, 32, 258, 258, 4096]> : tensor<40xi16>) : !llvm.array<40 x i16>
  // Transmission order of the code-length code lengths (3.2.7).
  llvm.mlir.global internal constant @clorder(dense<[16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]> : tensor<19xi8>) : !llvm.array<19 x i8>

  // ---- memory helpers -----------------------------------------------------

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
  func.func private @ld16(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %v = llvm.load %a : !llvm.ptr -> i16
    %r = arith.extui %v : i16 to i64
    return %r : i64
  }
  func.func private @ld32(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %a : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }
  func.func private @st32(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %a : i32, !llvm.ptr
    return
  }
  func.func private @inc32(%p: !llvm.ptr, %i: i64) {
    %c1 = arith.constant 1 : i64
    %v = func.call @ld32(%p, %i) : (!llvm.ptr, i64) -> i64
    %v1 = arith.addi %v, %c1 : i64
    func.call @st32(%p, %i, %v1) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  func.func private @cfg_at(%level: i64, %k: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %g = llvm.mlir.addressof @cfg : !llvm.ptr
    %b = arith.muli %level, %c4 : i64
    %i = arith.addi %b, %k : i64
    %v = func.call @ld16(%g, %i) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }

  // ---- symbol codes (3.2.5) -----------------------------------------------

  // floor(log2 x) for x >= 1.
  func.func private @log2(%x: i64) -> i64 {
    %c63 = arith.constant 63 : i64
    %z = math.ctlz %x : i64
    %r = arith.subi %c63, %z : i64
    return %r : i64
  }
  // Length 3..258 -> (code 0..28 of symbol 257 + code, extra bits, extra value).
  func.func private @len_code(%len: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c28 = arith.constant 28 : i64
    %c258 = arith.constant 258 : i64
    %l = arith.subi %len, %c3 : i64
    %small = arith.cmpi ult, %l, %c8 : i64
    %max = arith.cmpi eq, %len, %c258 : i64
    %r:3 = scf.if %small -> (i64, i64, i64) {
      scf.yield %l, %c0, %c0 : i64, i64, i64
    } else {
      %r2:3 = scf.if %max -> (i64, i64, i64) {
        scf.yield %c28, %c0, %c0 : i64, i64, i64
      } else {
        %lg = func.call @log2(%l) : (i64) -> i64
        %e = arith.subi %lg, %c2 : i64
        %e4 = arith.muli %e, %c4 : i64
        %b = arith.addi %e4, %c4 : i64
        %hi = arith.shrui %l, %e : i64
        %lo2 = arith.andi %hi, %c3 : i64
        %code = arith.addi %b, %lo2 : i64
        %one = arith.shli %c1, %e : i64
        %m = arith.subi %one, %c1 : i64
        %x = arith.andi %l, %m : i64
        scf.yield %code, %e, %x : i64, i64, i64
      }
      scf.yield %r2#0, %r2#1, %r2#2 : i64, i64, i64
    }
    return %r#0, %r#1, %r#2 : i64, i64, i64
  }
  // Distance 1..32768 -> (code 0..29, extra bits, extra value).
  func.func private @dist_code(%dist: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %d = arith.subi %dist, %c1 : i64
    %small = arith.cmpi ult, %d, %c4 : i64
    %r:3 = scf.if %small -> (i64, i64, i64) {
      scf.yield %d, %c0, %c0 : i64, i64, i64
    } else {
      %lg = func.call @log2(%d) : (i64) -> i64
      %e = arith.subi %lg, %c1 : i64
      %e2 = arith.muli %e, %c2 : i64
      %b = arith.addi %e2, %c2 : i64
      %hi = arith.shrui %d, %e : i64
      %bit = arith.andi %hi, %c1 : i64
      %code = arith.addi %b, %bit : i64
      %one = arith.shli %c1, %e : i64
      %m = arith.subi %one, %c1 : i64
      %x = arith.andi %d, %m : i64
      scf.yield %code, %e, %x : i64, i64, i64
    }
    return %r#0, %r#1, %r#2 : i64, i64, i64
  }

  // ---- bit writer ---------------------------------------------------------

  func.func private @put_byte(%e: !llvm.ptr, %b: i64) {
    %c1 = arith.constant 1 : i64
    %pos = layout.load %e, @deflate_enc::@pos : !llvm.ptr -> i64
    %cap = layout.load %e, @deflate_enc::@cap : !llvm.ptr -> i64
    %room = arith.cmpi ult, %pos, %cap : i64
    scf.if %room {
      %out = layout.load %e, @deflate_enc::@out : !llvm.ptr -> !llvm.ptr
      func.call @st8(%out, %pos, %b) : (!llvm.ptr, i64, i64) -> ()
    }
    %p1 = arith.addi %pos, %c1 : i64
    layout.store %p1, %e, @deflate_enc::@pos : i64, !llvm.ptr
    return
  }
  // Appends the n (<= 48) low bits of v, LSB first.
  func.func private @put_bits(%e: !llvm.ptr, %v: i64, %n: i64) {
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %bits = layout.load %e, @deflate_enc::@bits : !llvm.ptr -> i64
    %nb = layout.load %e, @deflate_enc::@nbits : !llvm.ptr -> i64
    %sh = arith.shli %v, %nb : i64
    %b1 = arith.ori %bits, %sh : i64
    %n1 = arith.addi %nb, %n : i64
    %r:2 = scf.while (%b = %b1, %k = %n1) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi uge, %k, %c8 : i64
      scf.condition(%more) %b, %k : i64, i64
    } do {
    ^bb0(%b: i64, %k: i64):
      %lo = arith.andi %b, %c255 : i64
      func.call @put_byte(%e, %lo) : (!llvm.ptr, i64) -> ()
      %b2 = arith.shrui %b, %c8 : i64
      %k2 = arith.subi %k, %c8 : i64
      scf.yield %b2, %k2 : i64, i64
    }
    layout.store %r#0, %e, @deflate_enc::@bits : i64, !llvm.ptr
    layout.store %r#1, %e, @deflate_enc::@nbits : i64, !llvm.ptr
    return
  }
  // Pads with zero bits to a byte boundary.
  func.func private @align(%e: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %nb = layout.load %e, @deflate_enc::@nbits : !llvm.ptr -> i64
    %some = arith.cmpi ne, %nb, %c0 : i64
    scf.if %some {
      %bits = layout.load %e, @deflate_enc::@bits : !llvm.ptr -> i64
      func.call @put_byte(%e, %bits) : (!llvm.ptr, i64) -> ()
      layout.store %c0, %e, @deflate_enc::@bits : i64, !llvm.ptr
      layout.store %c0, %e, @deflate_enc::@nbits : i64, !llvm.ptr
    }
    return
  }

  // ---- Huffman codes ------------------------------------------------------

  // Canonical codes of lens[0, n), bit-reversed for LSB-first output.
  func.func private @set_codes(%lens: !llvm.ptr, %n: i64, %codes: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    llvm.call @huff_canon(%lens, %n, %codes) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    scf.for %s = %c0 to %n step %c1 : i64 {
      %l = func.call @ld8(%lens, %s) : (!llvm.ptr, i64) -> i64
      %used = arith.cmpi ne, %l, %c0 : i64
      scf.if %used {
        %c16 = arith.constant 16 : i64
        %p = llvm.getelementptr %codes[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        %c = llvm.load %p : !llvm.ptr -> i16
        %rev = llvm.intr.bitreverse(%c) : (i16) -> i16
        %sh = arith.subi %c16, %l : i64
        %amt = arith.trunci %sh : i64 to i16
        %r = arith.shrui %rev, %amt : i16
        llvm.store %r, %p : i16, !llvm.ptr
      }
    }
    return
  }
  func.func private @put_sym(%e: !llvm.ptr, %codes: !llvm.ptr, %lens: !llvm.ptr, %s: i64) {
    %c = func.call @ld16(%codes, %s) : (!llvm.ptr, i64) -> i64
    %l = func.call @ld8(%lens, %s) : (!llvm.ptr, i64) -> i64
    func.call @put_bits(%e, %c, %l) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  // huff_lengths, recording an allocation failure in the sticky error.
  func.func private @lengths(%e: !llvm.ptr, %freq: !llvm.ptr, %n: i64, %max: i64, %lens: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -7 : i64
    %r = llvm.call @huff_lengths(%freq, %n, %max, %lens) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %bad = arith.cmpi slt, %r, %c0 : i64
    scf.if %bad {
      layout.store %enomem, %e, @deflate_enc::@err : i64, !llvm.ptr
    }
    return
  }

  // ---- blocks -------------------------------------------------------------

  // Fixed code lengths (3.2.6) into llen[0, 288) and dlen[0, 30).
  func.func private @fixed_lengths(%e: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c30 = arith.constant 30 : i64
    %c288 = arith.constant 288 : i64
    %ll = layout.addr %e, @deflate_enc::@llen[%c0] : !llvm.ptr
    %dl = layout.addr %e, @deflate_enc::@dlen[%c0] : !llvm.ptr
    scf.for %s = %c0 to %c288 step %c1 : i64 {
      %l = func.call @fixed_len(%s) : (i64) -> i64
      func.call @st8(%ll, %s, %l) : (!llvm.ptr, i64, i64) -> ()
    }
    scf.for %s = %c0 to %c30 step %c1 : i64 {
      func.call @st8(%dl, %s, %c5) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }
  func.func private @fixed_len(%s: i64) -> i64 {
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c144 = arith.constant 144 : i64
    %c256 = arith.constant 256 : i64
    %c280 = arith.constant 280 : i64
    %a = arith.cmpi ult, %s, %c144 : i64
    %b = arith.cmpi ult, %s, %c256 : i64
    %c = arith.cmpi ult, %s, %c280 : i64
    %v0 = arith.select %c, %c7, %c8 : i64
    %v1 = arith.select %b, %c9, %v0 : i64
    %v2 = arith.select %a, %c8, %v1 : i64
    return %v2 : i64
  }

  // Appends one code-length symbol (with its repeat extra) and counts it.
  func.func private @rle_push(%e: !llvm.ptr, %sym: i64, %extra: i64) {
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %n = layout.load %e, @deflate_enc::@nrle : !llvm.ptr -> i64
    %x = arith.shli %extra, %c5 : i64
    %v = arith.ori %sym, %x : i64
    %rp = layout.addr %e, @deflate_enc::@rle[%n] : !llvm.ptr
    %t = arith.trunci %v : i64 to i16
    llvm.store %t, %rp : i16, !llvm.ptr
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %e, @deflate_enc::@nrle : i64, !llvm.ptr
    %cf = layout.addr %e, @deflate_enc::@cfreq[%sym] : !llvm.ptr
    %c0 = arith.constant 0 : i64
    func.call @inc32(%cf, %c0) : (!llvm.ptr, i64) -> ()
    return
  }
  // Run-length codes lens[0, total) (3.2.7) into rle / cfreq.
  func.func private @rle_lengths(%e: !llvm.ptr, %total: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c80 = arith.constant 80 : i64
    %c138 = arith.constant 138 : i64
    %z8 = arith.constant 0 : i8
    layout.store %c0, %e, @deflate_enc::@nrle : i64, !llvm.ptr
    %cf = layout.addr %e, @deflate_enc::@cfreq[%c0] : !llvm.ptr
    %u = llvm.call @memset(%cf, %z8, %c80) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %lens = layout.addr %e, @deflate_enc::@lens[%c0] : !llvm.ptr
    %end = scf.while (%i = %c0) : (i64) -> i64 {
      %more = arith.cmpi ult, %i, %total : i64
      scf.condition(%more) %i : i64
    } do {
    ^bb0(%i: i64):
      %v = func.call @ld8(%lens, %i) : (!llvm.ptr, i64) -> i64
      %i1 = arith.addi %i, %c1 : i64
      %j = scf.while (%k = %i1) : (i64) -> i64 {
        %in = arith.cmpi ult, %k, %total : i64
        %same = scf.if %in -> (i1) {
          %w = func.call @ld8(%lens, %k) : (!llvm.ptr, i64) -> i64
          %eq = arith.cmpi eq, %w, %v : i64
          scf.yield %eq : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%same) %k : i64
      } do {
      ^bb0(%k: i64):
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %k1 : i64
      }
      %run = arith.subi %j, %i : i64
      %zero = arith.cmpi eq, %v, %c0 : i64
      // Value runs send the value once, then copies (16) of it; zero runs
      // use 18 / 17.  Leftover counts below 3 are sent literally.
      %first = arith.select %zero, %c0, %c1 : i64
      %nonzero = arith.cmpi ne, %v, %c0 : i64
      scf.if %nonzero {
        func.call @rle_push(%e, %v, %c0) : (!llvm.ptr, i64, i64) -> ()
      }
      %r0 = arith.subi %run, %first : i64
      %left = scf.if %zero -> (i64) {
        %r1 = scf.while (%r = %r0) : (i64) -> i64 {
          %big = arith.cmpi uge, %r, %c11 : i64
          scf.condition(%big) %r : i64
        } do {
        ^bb0(%r: i64):
          %k = arith.minui %r, %c138 : i64
          %x = arith.subi %k, %c11 : i64
          func.call @rle_push(%e, %c18, %x) : (!llvm.ptr, i64, i64) -> ()
          %r2 = arith.subi %r, %k : i64
          scf.yield %r2 : i64
        }
        %mid = arith.cmpi uge, %r1, %c3 : i64
        %r3 = scf.if %mid -> (i64) {
          %x = arith.subi %r1, %c3 : i64
          func.call @rle_push(%e, %c17, %x) : (!llvm.ptr, i64, i64) -> ()
          scf.yield %c0 : i64
        } else {
          scf.yield %r1 : i64
        }
        scf.yield %r3 : i64
      } else {
        %r1 = scf.while (%r = %r0) : (i64) -> i64 {
          %big = arith.cmpi uge, %r, %c3 : i64
          scf.condition(%big) %r : i64
        } do {
        ^bb0(%r: i64):
          %k = arith.minui %r, %c6 : i64
          %x = arith.subi %k, %c3 : i64
          func.call @rle_push(%e, %c16, %x) : (!llvm.ptr, i64, i64) -> ()
          %r2 = arith.subi %r, %k : i64
          scf.yield %r2 : i64
        }
        scf.yield %r1 : i64
      }
      scf.for %t = %c0 to %left step %c1 : i64 {
        func.call @rle_push(%e, %v, %c0) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.yield %j : i64
    }
    return
  }

  // Number of leading entries of lens[0, n) up to the last nonzero one,
  // at least lo.
  func.func private @used_len(%lens: !llvm.ptr, %n: i64, %lo: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    cf.br ^check(%n : i64)
  ^check(%end: i64):
    %done = arith.cmpi ule, %end, %lo : i64
    cf.cond_br %done, ^ret, ^read
  ^read:
    %i = arith.subi %end, %c1 : i64
    %l = func.call @ld8(%lens, %i) : (!llvm.ptr, i64) -> i64
    %unused = arith.cmpi eq, %l, %c0 : i64
    cf.cond_br %unused, ^check(%i : i64), ^ret
  ^ret:
    return %end : i64
  }
  // sum freq[s] * lens[s] over s < n.
  func.func private @weighted(%freq: !llvm.ptr, %lens: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = scf.for %s = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %f = func.call @ld32(%freq, %s) : (!llvm.ptr, i64) -> i64
      %l = func.call @ld8(%lens, %s) : (!llvm.ptr, i64) -> i64
      %p = arith.muli %f, %l : i64
      %a1 = arith.addi %a, %p : i64
      scf.yield %a1 : i64
    }
    return %r : i64
  }

  // Writes the block's symbols with the current codes, then end-of-block.
  func.func private @emit_syms(%e: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %c257 = arith.constant 257 : i64
    %lc = layout.addr %e, @deflate_enc::@lcode[%c0] : !llvm.ptr
    %ll = layout.addr %e, @deflate_enc::@llen[%c0] : !llvm.ptr
    %dc = layout.addr %e, @deflate_enc::@dcode[%c0] : !llvm.ptr
    %dl = layout.addr %e, @deflate_enc::@dlen[%c0] : !llvm.ptr
    %sym = layout.load %e, @deflate_enc::@sym : !llvm.ptr -> !llvm.ptr
    %n = layout.load %e, @deflate_enc::@nsym : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %v = func.call @ld32(%sym, %i) : (!llvm.ptr, i64) -> i64
      %d = arith.shrui %v, %c8 : i64
      %lit = arith.cmpi eq, %d, %c0 : i64
      scf.if %lit {
        func.call @put_sym(%e, %lc, %ll, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      } else {
        %l3 = arith.andi %v, %c255 : i64
        %len = arith.addi %l3, %c3 : i64
        %lk:3 = func.call @len_code(%len) : (i64) -> (i64, i64, i64)
        %ls = arith.addi %lk#0, %c257 : i64
        %a = func.call @ld16(%lc, %ls) : (!llvm.ptr, i64) -> i64
        %al = func.call @ld8(%ll, %ls) : (!llvm.ptr, i64) -> i64
        %ax = arith.shli %lk#2, %al : i64
        %abits = arith.ori %a, %ax : i64
        %an = arith.addi %al, %lk#1 : i64
        %dk:3 = func.call @dist_code(%d) : (i64) -> (i64, i64, i64)
        %b = func.call @ld16(%dc, %dk#0) : (!llvm.ptr, i64) -> i64
        %bl = func.call @ld8(%dl, %dk#0) : (!llvm.ptr, i64) -> i64
        %bx = arith.shli %dk#2, %bl : i64
        %bbits = arith.ori %b, %bx : i64
        %bn = arith.addi %bl, %dk#1 : i64
        %high = arith.shli %bbits, %an : i64
        %bits = arith.ori %abits, %high : i64
        %width = arith.addi %an, %bn : i64
        func.call @put_bits(%e, %bits, %width) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    func.call @put_sym(%e, %lc, %ll, %c256) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  // Stored blocks (3.2.4) holding src[start, start + n), split at 65535
  // bytes; the last one carries BFINAL when last.
  func.func private @emit_stored(%e: !llvm.ptr, %start: i64, %n: i64, %last: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %c65535 = arith.constant 65535 : i64
    %src = layout.load %e, @deflate_enc::@src : !llvm.ptr -> !llvm.ptr
    %r:2 = scf.while (%off = %start, %rem = %n, %first = %c1) : (i64, i64, i64) -> (i64, i64) {
      %go = arith.cmpi ne, %first, %c0 : i64
      %left = arith.cmpi ne, %rem, %c0 : i64
      %more = arith.ori %go, %left : i1
      scf.condition(%more) %off, %rem : i64, i64
    } do {
    ^bb0(%off: i64, %rem: i64):
      %k = arith.minui %rem, %c65535 : i64
      %tail = arith.cmpi eq, %k, %rem : i64
      %lastb = arith.cmpi ne, %last, %c0 : i64
      %fin = arith.andi %tail, %lastb : i1
      %bf = arith.extui %fin : i1 to i64
      func.call @put_bits(%e, %bf, %c1) : (!llvm.ptr, i64, i64) -> ()
      func.call @put_bits(%e, %c0, %c2) : (!llvm.ptr, i64, i64) -> ()
      func.call @align(%e) : (!llvm.ptr) -> ()
      %nk = arith.xori %k, %c65535 : i64
      %k0 = arith.andi %k, %c255 : i64
      %k1 = arith.shrui %k, %c8 : i64
      %n0 = arith.andi %nk, %c255 : i64
      %n1 = arith.shrui %nk, %c8 : i64
      func.call @put_byte(%e, %k0) : (!llvm.ptr, i64) -> ()
      func.call @put_byte(%e, %k1) : (!llvm.ptr, i64) -> ()
      func.call @put_byte(%e, %n0) : (!llvm.ptr, i64) -> ()
      func.call @put_byte(%e, %n1) : (!llvm.ptr, i64) -> ()
      %pos = layout.load %e, @deflate_enc::@pos : !llvm.ptr -> i64
      %cap = layout.load %e, @deflate_enc::@cap : !llvm.ptr -> i64
      %end = arith.addi %pos, %k : i64
      %fits = arith.cmpi ule, %end, %cap : i64
      scf.if %fits {
        %out = layout.load %e, @deflate_enc::@out : !llvm.ptr -> !llvm.ptr
        %d = llvm.getelementptr %out[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %s = llvm.getelementptr %src[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %u = llvm.call @memcpy(%d, %s, %k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      layout.store %end, %e, @deflate_enc::@pos : i64, !llvm.ptr
      %off1 = arith.addi %off, %k : i64
      %rem1 = arith.subi %rem, %k : i64
      scf.yield %off1, %rem1, %c0 : i64, i64, i64
    }
    return
  }

  // Encodes the buffered symbols as one block of the cheapest type.
  func.func private @flush_block(%e: !llvm.ptr, %last: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %c30 = arith.constant 30 : i64
    %c31 = arith.constant 31 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %c257 = arith.constant 257 : i64
    %c286 = arith.constant 286 : i64
    %c288 = arith.constant 288 : i64
    %c1152 = arith.constant 1152 : i64
    %c65534 = arith.constant 65534 : i64
    %c65535 = arith.constant 65535 : i64
    %z8 = arith.constant 0 : i8
    %lf = layout.addr %e, @deflate_enc::@lfreq[%c0] : !llvm.ptr
    %df = layout.addr %e, @deflate_enc::@dfreq[%c0] : !llvm.ptr
    %cf = layout.addr %e, @deflate_enc::@cfreq[%c0] : !llvm.ptr
    %ll = layout.addr %e, @deflate_enc::@llen[%c0] : !llvm.ptr
    %dl = layout.addr %e, @deflate_enc::@dlen[%c0] : !llvm.ptr
    %cl = layout.addr %e, @deflate_enc::@clen[%c0] : !llvm.ptr
    %lc = layout.addr %e, @deflate_enc::@lcode[%c0] : !llvm.ptr
    %dc = layout.addr %e, @deflate_enc::@dcode[%c0] : !llvm.ptr
    %cc = layout.addr %e, @deflate_enc::@ccode[%c0] : !llvm.ptr
    %lens = layout.addr %e, @deflate_enc::@lens[%c0] : !llvm.ptr
    %u0 = llvm.call @memset(%lf, %z8, %c1152) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %u1 = llvm.call @memset(%df, %z8, %c128) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    func.call @st32(%lf, %c256, %c1) : (!llvm.ptr, i64, i64) -> ()
    // Frequencies, raw byte count and extra-bit total.
    %sym = layout.load %e, @deflate_enc::@sym : !llvm.ptr -> !llvm.ptr
    %n = layout.load %e, @deflate_enc::@nsym : !llvm.ptr -> i64
    %acc:2 = scf.for %i = %c0 to %n step %c1 iter_args(%bytes = %c0, %xb = %c0) -> (i64, i64) : i64 {
      %v = func.call @ld32(%sym, %i) : (!llvm.ptr, i64) -> i64
      %d = arith.shrui %v, %c8 : i64
      %lit = arith.cmpi eq, %d, %c0 : i64
      %r:2 = scf.if %lit -> (i64, i64) {
        func.call @inc32(%lf, %v) : (!llvm.ptr, i64) -> ()
        %b1 = arith.addi %bytes, %c1 : i64
        scf.yield %b1, %xb : i64, i64
      } else {
        %l3 = arith.andi %v, %c255 : i64
        %len = arith.addi %l3, %c3 : i64
        %lk:3 = func.call @len_code(%len) : (i64) -> (i64, i64, i64)
        %ls = arith.addi %lk#0, %c257 : i64
        func.call @inc32(%lf, %ls) : (!llvm.ptr, i64) -> ()
        %dk:3 = func.call @dist_code(%d) : (i64) -> (i64, i64, i64)
        func.call @inc32(%df, %dk#0) : (!llvm.ptr, i64) -> ()
        %b1 = arith.addi %bytes, %len : i64
        %x1 = arith.addi %xb, %lk#1 : i64
        %x2 = arith.addi %x1, %dk#1 : i64
        scf.yield %b1, %x2 : i64, i64
      }
      scf.yield %r#0, %r#1 : i64, i64
    }
    %nbytes = arith.addi %acc#0, %c0 : i64
    // Fixed cost.
    %c144 = arith.constant 144 : i64
    %c280 = arith.constant 280 : i64
    %symbols = arith.addi %n, %c1 : i64
    %base = arith.muli %symbols, %c8 : i64
    %longer = scf.for %s = %c144 to %c256 step %c1 iter_args(%a = %base) -> (i64) : i64 {
      %f = func.call @ld32(%lf, %s) : (!llvm.ptr, i64) -> i64
      %a1 = arith.addi %a, %f : i64
      scf.yield %a1 : i64
    }
    %ffix = scf.for %s = %c256 to %c280 step %c1 iter_args(%a = %longer) -> (i64) : i64 {
      %f = func.call @ld32(%lf, %s) : (!llvm.ptr, i64) -> i64
      %a1 = arith.subi %a, %f : i64
      scf.yield %a1 : i64
    }
    %fd = scf.for %s = %c0 to %c30 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %f = func.call @ld32(%df, %s) : (!llvm.ptr, i64) -> i64
      %a1 = arith.addi %a, %f : i64
      scf.yield %a1 : i64
    }
    %fd5 = arith.muli %fd, %c5 : i64
    %fx0 = arith.addi %ffix, %fd5 : i64
    %fx1 = arith.addi %fx0, %acc#1 : i64
    %fixed_cost = arith.addi %fx1, %c3 : i64
    // Dynamic code and cost.
    func.call @lengths(%e, %lf, %c286, %c15, %ll) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> ()
    func.call @lengths(%e, %df, %c30, %c15, %dl) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> ()
    %hlit = func.call @used_len(%ll, %c286, %c257) : (!llvm.ptr, i64, i64) -> i64
    %hdist = func.call @used_len(%dl, %c30, %c1) : (!llvm.ptr, i64, i64) -> i64
    %ld = llvm.getelementptr %lens[%hlit] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u2 = llvm.call @memcpy(%lens, %ll, %hlit) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %u3 = llvm.call @memcpy(%ld, %dl, %hdist) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %total = arith.addi %hlit, %hdist : i64
    func.call @rle_lengths(%e, %total) : (!llvm.ptr, i64) -> ()
    func.call @lengths(%e, %cf, %c19, %c7, %cl) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> ()
    %ord = llvm.mlir.addressof @clorder : !llvm.ptr
    %hclen = scf.for %i = %c0 to %c19 step %c1 iter_args(%h = %c4) -> (i64) : i64 {
      %s = func.call @ld8(%ord, %i) : (!llvm.ptr, i64) -> i64
      %l = func.call @ld8(%cl, %s) : (!llvm.ptr, i64) -> i64
      %nz = arith.cmpi ne, %l, %c0 : i64
      %i1 = arith.addi %i, %c1 : i64
      %m = arith.maxui %h, %i1 : i64
      %v = arith.select %nz, %m, %h : i64
      scf.yield %v : i64
    }
    %nr = layout.load %e, @deflate_enc::@nrle : !llvm.ptr -> i64
    %f16 = func.call @ld32(%cf, %c16) : (!llvm.ptr, i64) -> i64
    %f17 = func.call @ld32(%cf, %c17) : (!llvm.ptr, i64) -> i64
    %f18 = func.call @ld32(%cf, %c18) : (!llvm.ptr, i64) -> i64
    %x16 = arith.muli %f16, %c2 : i64
    %x17 = arith.muli %f17, %c3 : i64
    %x18 = arith.muli %f18, %c7 : i64
    %x1617 = arith.addi %x16, %x17 : i64
    %rx = arith.addi %x1617, %x18 : i64
    %wl = func.call @weighted(%lf, %ll, %hlit) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %wd = func.call @weighted(%df, %dl, %hdist) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %wc = func.call @weighted(%cf, %cl, %c19) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %h3 = arith.muli %hclen, %c3 : i64
    %dy0 = arith.addi %c17, %h3 : i64
    %dy1 = arith.addi %dy0, %wc : i64
    %dy2 = arith.addi %dy1, %rx : i64
    %dy3 = arith.addi %dy2, %wl : i64
    %dy4 = arith.addi %dy3, %wd : i64
    %dyn_cost = arith.addi %dy4, %acc#1 : i64
    // Stored cost from the current bit position.
    %nb = layout.load %e, @deflate_enc::@nbits : !llvm.ptr -> i64
    %ch0 = arith.addi %nbytes, %c65534 : i64
    %ch1 = arith.divui %ch0, %c65535 : i64
    %chunks = arith.maxui %ch1, %c1 : i64
    %nb3 = arith.addi %nb, %c3 : i64
    %nb37 = arith.andi %nb3, %c7 : i64
    %pad0 = arith.subi %c8, %nb37 : i64
    %pad = arith.andi %pad0, %c7 : i64
    %per = arith.muli %chunks, %c40 : i64
    %pre = arith.subi %per, %c5 : i64
    %by8 = arith.muli %nbytes, %c8 : i64
    %st0 = arith.addi %pre, %pad : i64
    %stored_cost = arith.addi %st0, %by8 : i64
    %s_le_f = arith.cmpi ule, %stored_cost, %fixed_cost : i64
    %s_le_d = arith.cmpi ule, %stored_cost, %dyn_cost : i64
    %use_stored = arith.andi %s_le_f, %s_le_d : i1
    %use_fixed = arith.cmpi ule, %fixed_cost, %dyn_cost : i64
    %blk = layout.load %e, @deflate_enc::@blk : !llvm.ptr -> i64
    scf.if %use_stored {
      func.call @emit_stored(%e, %blk, %nbytes, %last) : (!llvm.ptr, i64, i64, i64) -> ()
    } else {
      scf.if %use_fixed {
        func.call @fixed_lengths(%e) : (!llvm.ptr) -> ()
        func.call @set_codes(%ll, %c288, %lc) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        func.call @set_codes(%dl, %c30, %dc) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        func.call @put_bits(%e, %last, %c1) : (!llvm.ptr, i64, i64) -> ()
        func.call @put_bits(%e, %c1, %c2) : (!llvm.ptr, i64, i64) -> ()
      } else {
        func.call @set_codes(%ll, %hlit, %lc) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        func.call @set_codes(%dl, %hdist, %dc) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        func.call @set_codes(%cl, %c19, %cc) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        func.call @put_bits(%e, %last, %c1) : (!llvm.ptr, i64, i64) -> ()
        func.call @put_bits(%e, %c2, %c2) : (!llvm.ptr, i64, i64) -> ()
        %hl = arith.subi %hlit, %c257 : i64
        %hd = arith.subi %hdist, %c1 : i64
        %hc = arith.subi %hclen, %c4 : i64
        func.call @put_bits(%e, %hl, %c5) : (!llvm.ptr, i64, i64) -> ()
        func.call @put_bits(%e, %hd, %c5) : (!llvm.ptr, i64, i64) -> ()
        func.call @put_bits(%e, %hc, %c4) : (!llvm.ptr, i64, i64) -> ()
        scf.for %i = %c0 to %hclen step %c1 : i64 {
          %s = func.call @ld8(%ord, %i) : (!llvm.ptr, i64) -> i64
          %l = func.call @ld8(%cl, %s) : (!llvm.ptr, i64) -> i64
          func.call @put_bits(%e, %l, %c3) : (!llvm.ptr, i64, i64) -> ()
        }
        scf.for %i = %c0 to %nr step %c1 : i64 {
          %rp = layout.addr %e, @deflate_enc::@rle[%i] : !llvm.ptr
          %rv16 = llvm.load %rp : !llvm.ptr -> i16
          %rv = arith.extui %rv16 : i16 to i64
          %s = arith.andi %rv, %c31 : i64
          %x = arith.shrui %rv, %c5 : i64
          func.call @put_sym(%e, %cc, %cl, %s) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
          %is16 = arith.cmpi eq, %s, %c16 : i64
          %is17 = arith.cmpi eq, %s, %c17 : i64
          %is18 = arith.cmpi eq, %s, %c18 : i64
          %xb0 = arith.select %is18, %c7, %c0 : i64
          %xb1 = arith.select %is17, %c3, %xb0 : i64
          %xb2 = arith.select %is16, %c2, %xb1 : i64
          func.call @put_bits(%e, %x, %xb2) : (!llvm.ptr, i64, i64) -> ()
        }
      }
      func.call @emit_syms(%e) : (!llvm.ptr) -> ()
    }
    %blk1 = arith.addi %blk, %nbytes : i64
    layout.store %blk1, %e, @deflate_enc::@blk : i64, !llvm.ptr
    layout.store %c0, %e, @deflate_enc::@nsym : i64, !llvm.ptr
    return
  }

  // Buffers one symbol, first flushing a full buffer as a non-final block.
  func.func private @tally(%e: !llvm.ptr, %v: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = layout.constant @DEFLATE_SYMS
    %n = layout.load %e, @deflate_enc::@nsym : !llvm.ptr -> i64
    %full = arith.cmpi eq, %n, %max : i64
    scf.if %full {
      func.call @flush_block(%e, %c0) : (!llvm.ptr, i64) -> ()
    }
    %n2 = layout.load %e, @deflate_enc::@nsym : !llvm.ptr -> i64
    %sym = layout.load %e, @deflate_enc::@sym : !llvm.ptr -> !llvm.ptr
    func.call @st32(%sym, %n2, %v) : (!llvm.ptr, i64, i64) -> ()
    %n3 = arith.addi %n2, %c1 : i64
    layout.store %n3, %e, @deflate_enc::@nsym : i64, !llvm.ptr
    return
  }
  func.func private @tally_lit(%e: !llvm.ptr, %p: i64) {
    %src = layout.load %e, @deflate_enc::@src : !llvm.ptr -> !llvm.ptr
    %b = func.call @ld8(%src, %p) : (!llvm.ptr, i64) -> i64
    func.call @tally(%e, %b) : (!llvm.ptr, i64) -> ()
    return
  }
  func.func private @tally_match(%e: !llvm.ptr, %dist: i64, %len: i64) {
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %d = arith.shli %dist, %c8 : i64
    %l = arith.subi %len, %c3 : i64
    %v = arith.ori %d, %l : i64
    func.call @tally(%e, %v) : (!llvm.ptr, i64) -> ()
    return
  }

  // ---- LZ77 match finding --------------------------------------------------

  func.func private @insert(%src: !llvm.ptr, %head: !llvm.ptr, %prev: !llvm.ptr, %p: i64, %wide: i1) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %mul = arith.constant 2654435761 : i64
    %mix = arith.constant 2246822519 : i64
    %m24 = arith.constant 16777215 : i64
    %m16 = arith.constant 65535 : i64
    %mask = arith.constant 32767 : i64
    %p1 = arith.addi %p, %c1 : i64
    %ptr = llvm.getelementptr %src[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = scf.if %wide -> (i64) {
      %x = llvm.load %ptr {alignment = 1 : i64} : !llvm.ptr -> i64
      scf.yield %x : i64
    } else {
      %lo = llvm.load %ptr {alignment = 1 : i64} : !llvm.ptr -> i16
      %a = arith.extui %lo : i16 to i64
      %p2 = arith.addi %p, %c2 : i64
      %b = func.call @ld8(%src, %p2) : (!llvm.ptr, i64) -> i64
      %hi = arith.shli %b, %c16 : i64
      %x = arith.ori %a, %hi : i64
      scf.yield %x : i64
    }
    %x = arith.andi %v, %m24 : i64
    %hm = arith.muli %x, %mul : i64
    %hi = arith.shrui %hm, %c17 : i64
    %h = arith.andi %hi, %mask : i64
    %old = func.call @ld32(%head, %h) : (!llvm.ptr, i64) -> i64
    %slot = arith.andi %p, %mask : i64
    func.call @st32(%prev, %slot, %old) : (!llvm.ptr, i64, i64) -> ()
    func.call @st32(%head, %h, %p1) : (!llvm.ptr, i64, i64) -> ()
    %extra:2 = scf.if %wide -> (i64, i64) {
      %ranks = llvm.getelementptr %head[32768] : (!llvm.ptr) -> !llvm.ptr, i32
      %long_heads = llvm.getelementptr %ranks[32768] : (!llvm.ptr) -> !llvm.ptr, i32
      %long_prev = llvm.getelementptr %prev[32768] : (!llvm.ptr) -> !llvm.ptr, i32
      %tail = arith.shrui %v, %c24 : i64
      %pair = arith.andi %tail, %m16 : i64
      %mixed = arith.muli %pair, %mix : i64
      %hash = arith.xori %hm, %mixed : i64
      %top = arith.shrui %hash, %c17 : i64
      %h5 = arith.andi %top, %mask : i64
      %hp = llvm.getelementptr %long_heads[%h5] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %pp = llvm.getelementptr %long_prev[%slot] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %old5 = llvm.load %hp : !llvm.ptr -> i64
      %before = func.call @ld32(%ranks, %h) : (!llvm.ptr, i64) -> i64
      %rank = arith.addi %before, %c1 : i64
      func.call @st32(%ranks, %h, %rank) : (!llvm.ptr, i64, i64) -> ()
      %tag = arith.shli %rank, %c32 : i64
      %entry = arith.ori %tag, %p1 : i64
      llvm.store %old5, %pp : i64, !llvm.ptr
      llvm.store %entry, %hp : i64, !llvm.ptr
      scf.yield %old5, %rank : i64, i64
    } else {
      scf.yield %c0, %c0 : i64, i64
    }
    return %old, %extra#0, %extra#1 : i64, i64, i64
  }
  func.func private @insert_range(%src: !llvm.ptr, %head: !llvm.ptr, %prev: !llvm.ptr, %from: i64, %to: i64, %wide_end: i64) {
    %c1 = arith.constant 1 : i64
    scf.for %p = %from to %to step %c1 : i64 {
      %wide = arith.cmpi ult, %p, %wide_end : i64
      %u:3 = func.call @insert(%src, %head, %prev, %p, %wide) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1) -> (i64, i64, i64)
    }
    return
  }
  func.func private @match_len(%a: !llvm.ptr, %b: !llvm.ptr, %start: i64, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    cf.br ^word(%start : i64)
  ^word(%l: i64):
    %l8 = arith.addi %l, %c8 : i64
    %fits = arith.cmpi ule, %l8, %max : i64
    cf.cond_br %fits, ^compare, ^tail(%l : i64)
  ^compare:
    %pa = llvm.getelementptr %a[%l] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %pb = llvm.getelementptr %b[%l] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %va = llvm.load %pa {alignment = 1 : i64} : !llvm.ptr -> i64
    %vb = llvm.load %pb {alignment = 1 : i64} : !llvm.ptr -> i64
    %x = arith.xori %va, %vb : i64
    %same = arith.cmpi eq, %x, %c0 : i64
    cf.cond_br %same, ^word(%l8 : i64), ^diff
  ^diff:
    %tz = math.cttz %x : i64
    %tb = arith.shrui %tz, %c3 : i64
    %ld = arith.addi %l, %tb : i64
    return %ld : i64
  ^tail(%i: i64):
    %in = arith.cmpi ult, %i, %max : i64
    cf.cond_br %in, ^byte, ^done
  ^byte:
    %x1 = func.call @ld8(%a, %i) : (!llvm.ptr, i64) -> i64
    %x2 = func.call @ld8(%b, %i) : (!llvm.ptr, i64) -> i64
    %eq = arith.cmpi eq, %x1, %x2 : i64
    %i1 = arith.addi %i, %c1 : i64
    cf.cond_br %eq, ^tail(%i1 : i64), ^done
  ^done:
    return %i : i64
  }
  func.func private @longest_match(%e: !llvm.ptr, %cur: i64, %cand: i64, %prev_len: i64, %first5: i64, %rank: i64) -> (i64, i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %false = arith.constant false
    %c258 = arith.constant 258 : i64
    %wsize = arith.constant 32768 : i64
    %wmask = arith.constant 32767 : i64
    %mask32 = arith.constant 4294967295 : i64
    %mask40 = arith.constant 1099511627775 : i64
    %src = layout.load %e, @deflate_enc::@src : !llvm.ptr -> !llvm.ptr
    %len = layout.load %e, @deflate_enc::@len : !llvm.ptr -> i64
    %prev = layout.load %e, @deflate_enc::@prev : !llvm.ptr -> !llvm.ptr
    %good = layout.load %e, @deflate_enc::@good : !llvm.ptr -> i64
    %nice0 = layout.load %e, @deflate_enc::@nice : !llvm.ptr -> i64
    %chain0 = layout.load %e, @deflate_enc::@chain : !llvm.ptr -> i64
    %isgood = arith.cmpi uge, %prev_len, %good : i64
    %ch4 = arith.shrui %chain0, %c2 : i64
    %chain = arith.select %isgood, %ch4, %chain0 : i64
    %look = arith.subi %len, %cur : i64
    %nice = arith.minui %nice0, %look : i64
    %maxlen = arith.minui %c258, %look : i64
    %floor = arith.maxui %cur, %wsize : i64
    %lim = arith.subi %floor, %wsize : i64
    %scan = llvm.getelementptr %src[%cur] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %wide = arith.cmpi ne, %rank, %c0 : i64
    cf.cond_br %wide, ^wide, ^primary(%nice : i64)
  ^wide:
    %long_prev = llvm.getelementptr %prev[32768] : (!llvm.ptr) -> !llvm.ptr, i32
    %word = llvm.load %scan {alignment = 1 : i64} : !llvm.ptr -> i64
    %min5 = arith.maxui %prev_len, %c4 : i64
    cf.br ^probe(%first5, %chain, %min5, %c0 : i64, i64, i64, i64)
  ^probe(%entry: i64, %left: i64, %best: i64, %at: i64):
    %pos = arith.andi %entry, %mask32 : i64
    %within = arith.cmpi ugt, %pos, %lim : i64
    cf.cond_br %within, ^budget, ^complete
  ^budget:
    %exhausted = arith.cmpi eq, %left, %c0 : i64
    cf.cond_br %exhausted, ^primary(%nice : i64), ^candidate
  ^candidate:
    %c = arith.subi %pos, %c1 : i64
    %slot = arith.andi %c, %wmask : i64
    %link = llvm.getelementptr %long_prev[%slot] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %nx = llvm.load %link : !llvm.ptr -> i64
    %ptr = llvm.getelementptr %src[%c] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %ptr {alignment = 1 : i64} : !llvm.ptr -> i64
    %diff = arith.xori %v, %word : i64
    %prefix = arith.andi %diff, %mask40 : i64
    %same = arith.cmpi eq, %prefix, %c0 : i64
    cf.cond_br %same, ^distance, ^next(%best, %at : i64, i64)
  ^distance:
    %other = arith.shrui %entry, %c32 : i64
    %hops = arith.subi %rank, %other : i64
    %allowed = arith.cmpi ule, %hops, %chain : i64
    cf.cond_br %allowed, ^extend, ^complete
  ^extend:
    %same8 = arith.cmpi eq, %diff, %c0 : i64
    %ml = scf.if %same8 -> (i64) {
      %long = func.call @match_len(%ptr, %scan, %c8, %maxlen) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %long : i64
    } else {
      %tz = math.cttz %diff : i64
      %bytes = arith.shrui %tz, %c3 : i64
      scf.yield %bytes : i64
    }
    %improves = arith.cmpi ugt, %ml, %best : i64
    %newlen = arith.select %improves, %ml, %best : i64
    %newat = arith.select %improves, %c, %at : i64
    %enough = arith.cmpi uge, %newlen, %nice : i64
    cf.cond_br %enough, ^answer(%newlen, %newat, %false : i64, i64, i1), ^next(%newlen, %newat : i64, i64)
  ^next(%nb: i64, %na: i64):
    %last = arith.cmpi eq, %c, %lim : i64
    %older = arith.select %last, %c0, %nx : i64
    %left1 = arith.subi %left, %c1 : i64
    cf.br ^probe(%older, %left1, %nb, %na : i64, i64, i64, i64)
  ^complete:
    %found = arith.cmpi ugt, %best, %c4 : i64
    %had4 = arith.cmpi uge, %prev_len, %c4 : i64
    %done = arith.ori %found, %had4 : i1
    cf.cond_br %done, ^answer(%best, %at, %false : i64, i64, i1), ^primary(%c4 : i64)
  ^primary(%target: i64):
    cf.br ^walk(%cand, %chain, %prev_len, %c0 : i64, i64, i64, i64)
  ^walk(%start: i64, %ch: i64, %length: i64, %loc: i64):
    %ok = arith.cmpi ugt, %start, %lim : i64
    %more = arith.cmpi ne, %ch, %c0 : i64
    %short = arith.cmpi ult, %length, %target : i64
    %go1 = arith.andi %ok, %more : i1
    %go = arith.andi %go1, %short : i1
    cf.cond_br %go, ^try, ^finish
  ^finish:
    %spent = arith.subi %chain, %ch : i64
    %costly = arith.cmpi uge, %spent, %c32 : i64
    cf.br ^answer(%length, %loc, %costly : i64, i64, i1)
  ^try:
    %p = arith.subi %start, %c1 : i64
    %s = arith.andi %p, %wmask : i64
    %next = func.call @ld32(%prev, %s) : (!llvm.ptr, i64) -> i64
    %edge = arith.cmpi eq, %p, %lim : i64
    %nextp = arith.select %edge, %c0, %next : i64
    %left2 = arith.subi %ch, %c1 : i64
    %str = llvm.getelementptr %src[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %off = arith.subi %length, %c1 : i64
    %pa = llvm.getelementptr %str[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %pb = llvm.getelementptr %scan[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %va = llvm.load %pa {alignment = 1 : i64} : !llvm.ptr -> i16
    %vb = llvm.load %pb {alignment = 1 : i64} : !llvm.ptr -> i16
    %eq = arith.cmpi eq, %va, %vb : i16
    cf.cond_br %eq, ^measure, ^walk(%nextp, %left2, %length, %loc : i64, i64, i64, i64)
  ^measure:
    %l = func.call @match_len(%str, %scan, %c0, %maxlen) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %better = arith.cmpi ugt, %l, %length : i64
    %nlen = arith.select %better, %l, %length : i64
    %nloc = arith.select %better, %p, %loc : i64
    cf.br ^walk(%nextp, %left2, %nlen, %nloc : i64, i64, i64, i64)
  ^answer(%result: i64, %where: i64, %activate: i1):
    %capped = arith.minui %result, %look : i64
    return %capped, %where, %activate : i64, i64, i1
  }

  // deflate_fast (levels 1..3): greedy matches.
  func.func private @parse_fast(%e: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %wsize = arith.constant 32768 : i64
    %len = layout.load %e, @deflate_enc::@len : !llvm.ptr -> i64
    %src = layout.load %e, @deflate_enc::@src : !llvm.ptr -> !llvm.ptr
    %head = layout.load %e, @deflate_enc::@head : !llvm.ptr -> !llvm.ptr
    %prev = layout.load %e, @deflate_enc::@prev : !llvm.ptr -> !llvm.ptr
    %wide_end = arith.constant 0 : i64
    %maxins = layout.load %e, @deflate_enc::@lazy : !llvm.ptr -> i64
    %end = scf.while (%s = %c0) : (i64) -> i64 {
      %more = arith.cmpi ult, %s, %len : i64
      scf.condition(%more) %s : i64
    } do {
    ^bb0(%s: i64):
      %s2 = arith.addi %s, %c2 : i64
      %can = arith.cmpi ult, %s2, %len : i64
      %hh:3 = scf.if %can -> (i64, i64, i64) {
        %wide = arith.cmpi ult, %s, %wide_end : i64
        %h:3 = func.call @insert(%src, %head, %prev, %s, %wide) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1) -> (i64, i64, i64)
        scf.yield %h#0, %h#1, %h#2 : i64, i64, i64
      } else {
        scf.yield %c0, %c0, %c0 : i64, i64, i64
      }
      %has = arith.cmpi ne, %hh#0, %c0 : i64
      %hm1 = arith.subi %hh#0, %c1 : i64
      %dist = arith.subi %s, %hm1 : i64
      %near = arith.cmpi ule, %dist, %wsize : i64
      %look = arith.andi %has, %near : i1
      %m:2 = scf.if %look -> (i64, i64) {
        %lm:3 = func.call @longest_match(%e, %s, %hh#0, %c2, %hh#1, %hh#2) : (!llvm.ptr, i64, i64, i64, i64, i64) -> (i64, i64, i1)
        scf.yield %lm#0, %lm#1 : i64, i64
      } else {
        scf.yield %c2, %c0 : i64, i64
      }
      %ismatch = arith.cmpi uge, %m#0, %c3 : i64
      %next = scf.if %ismatch -> (i64) {
        %d = arith.subi %s, %m#1 : i64
        func.call @tally_match(%e, %d, %m#0) : (!llvm.ptr, i64, i64) -> ()
        %after = arith.addi %s, %m#0 : i64
        %rest = arith.subi %len, %after : i64
        %small = arith.cmpi ule, %m#0, %maxins : i64
        %room = arith.cmpi uge, %rest, %c3 : i64
        %ins = arith.andi %small, %room : i1
        scf.if %ins {
          %s1 = arith.addi %s, %c1 : i64
          func.call @insert_range(%src, %head, %prev, %s1, %after, %wide_end) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
        }
        scf.yield %after : i64
      } else {
        func.call @tally_lit(%e, %s) : (!llvm.ptr, i64) -> ()
        %s1 = arith.addi %s, %c1 : i64
        scf.yield %s1 : i64
      }
      scf.yield %next : i64
    }
    return
  }

  // deflate_slow (levels 4..9): lazy matching.
  func.func private @parse_lazy(%e: !llvm.ptr, %limit: i64, %hbytes: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %too_far = arith.constant 4096 : i64
    %wsize = arith.constant 32768 : i64
    %len = layout.load %e, @deflate_enc::@len : !llvm.ptr -> i64
    %src = layout.load %e, @deflate_enc::@src : !llvm.ptr -> !llvm.ptr
    %head = layout.load %e, @deflate_enc::@head : !llvm.ptr -> !llvm.ptr
    %prev = layout.load %e, @deflate_enc::@prev : !llvm.ptr -> !llvm.ptr
    %match_end = arith.subi %len, %c2 : i64
    %max_lazy = layout.load %e, @deflate_enc::@lazy : !llvm.ptr -> i64
    %z8 = arith.constant 0 : i8
    %false = arith.constant false
    %r:5 = scf.while (%s = %c0, %plen = %c2, %pm = %c0, %avail = %c0, %wide_end = %c0) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64) {
      %more = arith.cmpi ult, %s, %len : i64
      scf.condition(%more) %s, %plen, %pm, %avail, %wide_end : i64, i64, i64, i64, i64
    } do {
    ^bb0(%s: i64, %plen: i64, %pm: i64, %avail: i64, %wide_end: i64):
      %s2 = arith.addi %s, %c2 : i64
      %can = arith.cmpi ult, %s2, %len : i64
      %hh:3 = scf.if %can -> (i64, i64, i64) {
        %wide = arith.cmpi ult, %s, %wide_end : i64
        %h:3 = func.call @insert(%src, %head, %prev, %s, %wide) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1) -> (i64, i64, i64)
        scf.yield %h#0, %h#1, %h#2 : i64, i64, i64
      } else {
        scf.yield %c0, %c0, %c0 : i64, i64, i64
      }
      %has = arith.cmpi ne, %hh#0, %c0 : i64
      %lazy = arith.cmpi ult, %plen, %max_lazy : i64
      %hm1 = arith.subi %hh#0, %c1 : i64
      %dist = arith.subi %s, %hm1 : i64
      %near = arith.cmpi ule, %dist, %wsize : i64
      %a = arith.andi %has, %lazy : i1
      %look = arith.andi %a, %near : i1
      %m:3 = scf.if %look -> (i64, i64, i1) {
        %lm:3 = func.call @longest_match(%e, %s, %hh#0, %plen, %hh#1, %hh#2) : (!llvm.ptr, i64, i64, i64, i64, i64) -> (i64, i64, i1)
        %is3 = arith.cmpi eq, %lm#0, %c3 : i64
        %md = arith.subi %s, %lm#1 : i64
        %far = arith.cmpi ugt, %md, %too_far : i64
        %drop = arith.andi %is3, %far : i1
        %ml = arith.select %drop, %c2, %lm#0 : i64
        scf.yield %ml, %lm#1, %lm#2 : i64, i64, i1
      } else {
        scf.yield %c2, %c0, %false : i64, i64, i1
      }
      %inactive = arith.cmpi eq, %wide_end, %c0 : i64
      %room = arith.cmpi ult, %s, %limit : i64
      %possible = arith.andi %inactive, %room : i1
      %enable = arith.andi %possible, %m#2 : i1
      %next_end = scf.if %enable -> (i64) {
        %reset = llvm.call @memset(%head, %z8, %hbytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        %after = arith.addi %s, %c1 : i64
        %base = arith.maxui %after, %wsize : i64
        %from = arith.subi %base, %wsize : i64
        func.call @insert_range(%src, %head, %prev, %from, %after, %limit) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
        scf.yield %limit : i64
      } else {
        scf.yield %wide_end : i64
      }
      %pmatch = arith.cmpi uge, %plen, %c3 : i64
      %notlonger = arith.cmpi ule, %m#0, %plen : i64
      %take = arith.andi %pmatch, %notlonger : i1
      %nx:4 = scf.if %take -> (i64, i64, i64, i64) {
        %sm1 = arith.subi %s, %c1 : i64
        %d = arith.subi %sm1, %pm : i64
        func.call @tally_match(%e, %d, %plen) : (!llvm.ptr, i64, i64) -> ()
        %s1 = arith.addi %s, %c1 : i64
        %nexts = arith.addi %sm1, %plen : i64
        %stop = arith.minui %nexts, %match_end : i64
        func.call @insert_range(%src, %head, %prev, %s1, %stop, %next_end) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
        scf.yield %nexts, %c2, %c0, %c0 : i64, i64, i64, i64
      } else {
        %pend = arith.cmpi ne, %avail, %c0 : i64
        scf.if %pend {
          %sm1 = arith.subi %s, %c1 : i64
          func.call @tally_lit(%e, %sm1) : (!llvm.ptr, i64) -> ()
        }
        %s1 = arith.addi %s, %c1 : i64
        scf.yield %s1, %m#0, %m#1, %c1 : i64, i64, i64, i64
      }
      scf.yield %nx#0, %nx#1, %nx#2, %nx#3, %next_end : i64, i64, i64, i64, i64
    }
    %pend = arith.cmpi ne, %r#3, %c0 : i64
    scf.if %pend {
      %sm1 = arith.subi %r#0, %c1 : i64
      func.call @tally_lit(%e, %sm1) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // ---- entry point --------------------------------------------------------

  func.func @deflate_encode(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %len: i64, %level: i64, %last: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c131072 = arith.constant 131072 : i64
    %z8 = arith.constant 0 : i8
    %cm1 = arith.constant -1 : i64
    %cm7 = arith.constant -7 : i64
    %cm10 = arith.constant -10 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %lbad = arith.cmpi ugt, %level, %c9 : i64
    cf.cond_br %lbad, ^ret(%cm10 : i64), ^alloc
  ^alloc:
    %esz = layout.size @deflate_enc
    %kind = layout.constant @CWS_DEFLATE
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %deep = arith.cmpi uge, %level, %c6 : i64
    %enough = arith.cmpi uge, %len, %c8 : i64
    %wide = arith.andi %deep, %enough : i1
    %end = arith.subi %len, %c7 : i64
    %wide_end = arith.select %wide, %end, %c0 : i64
    %stored = arith.cmpi eq, %level, %c0 : i64
    %htables = arith.select %wide, %c4, %c1 : i64
    %ptables = arith.select %wide, %c3, %c1 : i64
    %hbytes = arith.muli %htables, %c131072 : i64
    %pbytes = arith.muli %ptables, %c131072 : i64
    %nsyms = layout.constant @DEFLATE_SYMS
    %ns = arith.minui %nsyms, %len : i64
    %sbytes = arith.muli %ns, %c4 : i64
    %tables = arith.addi %hbytes, %pbytes : i64
    %scratch = arith.addi %tables, %sbytes : i64
    %extra = arith.select %stored, %c0, %scratch : i64
    %total = arith.addi %esz, %extra : i64
    %e = llvm.call @codec_ws_get(%kind, %total) : (i64, i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %e, %null : !llvm.ptr
    cf.cond_br %oom, ^ret(%cm7 : i64), ^init
  ^init:
    layout.store %c0, %e, @deflate_enc::@pos : i64, !llvm.ptr
    layout.store %c0, %e, @deflate_enc::@bits : i64, !llvm.ptr
    layout.store %c0, %e, @deflate_enc::@nbits : i64, !llvm.ptr
    layout.store %c0, %e, @deflate_enc::@err : i64, !llvm.ptr
    layout.store %src, %e, @deflate_enc::@src : !llvm.ptr, !llvm.ptr
    layout.store %len, %e, @deflate_enc::@len : i64, !llvm.ptr
    layout.store %dst, %e, @deflate_enc::@out : !llvm.ptr, !llvm.ptr
    layout.store %cap, %e, @deflate_enc::@cap : i64, !llvm.ptr
    scf.if %stored {
      func.call @emit_stored(%e, %c0, %len, %last) : (!llvm.ptr, i64, i64, i64) -> ()
    } else {
      %head = llvm.getelementptr %e[%esz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %prev = llvm.getelementptr %head[%hbytes] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %sym = llvm.getelementptr %prev[%pbytes] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %u1 = llvm.call @memset(%head, %z8, %c131072) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      layout.store %c0, %e, @deflate_enc::@nsym : i64, !llvm.ptr
      layout.store %c0, %e, @deflate_enc::@blk : i64, !llvm.ptr
      layout.store %head, %e, @deflate_enc::@head : !llvm.ptr, !llvm.ptr
      layout.store %prev, %e, @deflate_enc::@prev : !llvm.ptr, !llvm.ptr
      layout.store %sym, %e, @deflate_enc::@sym : !llvm.ptr, !llvm.ptr
      %good = func.call @cfg_at(%level, %c0) : (i64, i64) -> i64
      %lazy = func.call @cfg_at(%level, %c1) : (i64, i64) -> i64
      %nice = func.call @cfg_at(%level, %c2) : (i64, i64) -> i64
      %chain = func.call @cfg_at(%level, %c3) : (i64, i64) -> i64
      layout.store %good, %e, @deflate_enc::@good : i64, !llvm.ptr
      layout.store %lazy, %e, @deflate_enc::@lazy : i64, !llvm.ptr
      layout.store %nice, %e, @deflate_enc::@nice : i64, !llvm.ptr
      layout.store %chain, %e, @deflate_enc::@chain : i64, !llvm.ptr
      %fast = arith.cmpi ule, %level, %c3 : i64
      scf.if %fast {
        func.call @parse_fast(%e) : (!llvm.ptr) -> ()
      } else {
        func.call @parse_lazy(%e, %wide_end, %hbytes) : (!llvm.ptr, i64, i64) -> ()
      }
      func.call @flush_block(%e, %last) : (!llvm.ptr, i64) -> ()
    }
    %more = arith.cmpi eq, %last, %c0 : i64
    scf.if %more {
      func.call @emit_stored(%e, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    func.call @align(%e) : (!llvm.ptr) -> ()
    %pos = layout.load %e, @deflate_enc::@pos : !llvm.ptr -> i64
    %err = layout.load %e, @deflate_enc::@err : !llvm.ptr -> i64
    %over = arith.cmpi ugt, %pos, %cap : i64
    %r0 = arith.select %over, %cm1, %pos : i64
    %failed = arith.cmpi ne, %err, %c0 : i64
    %r1 = arith.select %failed, %err, %r0 : i64
    llvm.call @codec_ws_put(%kind, %e) : (i64, !llvm.ptr) -> ()
    cf.br ^ret(%r1 : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
