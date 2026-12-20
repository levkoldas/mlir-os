// UTF-8 decoding and encoding (RFC 3629; Unicode Standard 18.0 §3.9,
// D92 and Table 3-7 "Well-Formed UTF-8 Byte Sequences").  The single
// UTF-8 decoder of the guest: text segmentation, line breaking, the
// renderer and the line editor step through text with utf8_next /
// utf8_prev, and WebSocket text frames (net/ws.mlir) are checked with
// utf8_valid.
//
// Ill-formed input decodes to U+FFFD, one per maximal subpart (Unicode
// §3.9 "U+FFFD Substitution of Maximal Subparts", the practice the W3C and
// the WHATWG Encoding Standard require): a maximal subpart is the longest
// prefix of a well-formed sequence at that position, or one byte when the
// byte cannot start one (0x80..0xC1, 0xF5..0xFF).  Lead byte classes and
// second-byte ranges are those of Table 3-7 (E0: A0..BF, ED: 80..9F,
// F0: 90..BF, F4: 80..8F), so overlong forms, surrogates and values above
// U+10FFFF are never decoded.
//
// API:
//   utf8_next(buf, len, pos, cp_out) -> next_pos
//       decodes the code point at pos < len into *cp_out (i64) and returns
//       the offset after it; ill-formed input stores U+FFFD and returns
//       the offset after the maximal subpart
//   utf8_prev(buf, len, pos) -> start
//       start of the code point (or maximal subpart) that ends at pos > 0,
//       so that utf8_next from the result returns pos; when pos lies
//       inside a sequence, the start of that sequence
//   utf8_encode(cp, out) -> bytes written (1..4); a value that is not a
//       Unicode scalar value (a surrogate, negative or above U+10FFFF) is
//       written as U+FFFD
//   utf8_valid(buf, len) -> i1   every byte belongs to a well-formed
//       sequence
//
// utf8_valid splits inputs of at least @UTF8_PAR_MIN bytes into
// @UTF8_CHUNK-byte chunks checked in parallel (work.parallel_reduce andi,
// one chunk per iteration).  A chunk resynchronises at its first byte that
// is not a continuation byte (0x80..0xBF), at most 3 bytes in (4
// continuation bytes in a row are ill-formed anyway; cf. J. Keiser,
// D. Lemire, "Validating UTF-8 In Less Than One Instruction Per Byte",
// SPE 51(5), 2021, whose block algorithm carries the same 3-byte state
// across blocks), and decodes sequences starting before the next chunk's
// resync point (the last may read past the chunk's end).  A non-
// continuation byte only ever starts a sequence of the serial decoding,
// so every chunk's decoding coincides with the serial one from its resync
// point and the conjunction equals the serial answer.  Smaller inputs, and
// callers that may not block, decode serially (each chunk's kernel).
// Measured (test_text_par_bench, method in guest/layout/libpar.mlir; speedup
// = serial / parallel time by input size): 64K 1.00, 128K 1.11, 256K 0.94,
// 512K 0.96, 1M 0.99, 2M 1.05, 4M 0.97, 8M 1.25. Crossover, the cutoff: 128
// KiB (@UTF8_PAR_MIN).  These are speedups of the parallel form; the
// serial kernel's ASCII skip itself took the 8 MiB serial time of that
// benchmark from 106 and 224 ms to 78 and 97 ms (two pairs of runs side by
// side on a loaded host).
//
// Complexity: utf8_next, utf8_prev and utf8_encode O(1) (at most four
// bytes read or written); utf8_valid O(len), span O(len / P + CHUNK).
module {
  llvm.func @sched_may_block() -> i1
  // buf[i] as an unsigned value, or 0x100 (outside every byte range) when
  // i >= len.
  func.func private @u8_byte(%buf: !llvm.ptr, %len: i64, %i: i64) -> i64 {
    %in = arith.cmpi slt, %i, %len : i64
    %r = scf.if %in -> (i64) {
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b8 = llvm.load %p : !llvm.ptr -> i8
      %b = arith.extui %b8 : i8 to i64
      scf.yield %b : i64
    } else {
      %c256 = arith.constant 256 : i64
      scf.yield %c256 : i64
    }
    return %r : i64
  }

  // lo <= v <= hi
  func.func private @u8_in(%v: i64, %lo: i64, %hi: i64) -> i1 {
    %a = arith.cmpi sge, %v, %lo : i64
    %b = arith.cmpi sle, %v, %hi : i64
    %r = arith.andi %a, %b : i1
    return %r : i1
  }

  // Decodes at pos < len: (code point or U+FFFD, length, well-formed).
  func.func private @u8_scan(%buf: !llvm.ptr, %len: i64, %pos: i64) -> (i64, i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c0x3f = arith.constant 63 : i64
    %c0x7f = arith.constant 127 : i64
    %c0x80 = arith.constant 128 : i64
    %c0x8f = arith.constant 143 : i64
    %c0x90 = arith.constant 144 : i64
    %c0x9f = arith.constant 159 : i64
    %c0xa0 = arith.constant 160 : i64
    %c0xbf = arith.constant 191 : i64
    %c0xc2 = arith.constant 194 : i64
    %c0xdf = arith.constant 223 : i64
    %c0xe0 = arith.constant 224 : i64
    %c0xed = arith.constant 237 : i64
    %c0xef = arith.constant 239 : i64
    %c0xf0 = arith.constant 240 : i64
    %c0xf4 = arith.constant 244 : i64
    %fffd = arith.constant 65533 : i64
    %true = arith.constant true
    %b0 = func.call @u8_byte(%buf, %len, %pos) : (!llvm.ptr, i64, i64) -> i64
    %ascii = arith.cmpi ult, %b0, %c0x80 : i64
    %r:3 = scf.if %ascii -> (i64, i64, i1) {
      scf.yield %b0, %c1, %true : i64, i64, i1
    } else {
      // Continuation bytes after the lead (need) and the second byte's
      // range [lo2, hi2]; need = 0 marks a byte that starts nothing.
      %is2 = func.call @u8_in(%b0, %c0xc2, %c0xdf) : (i64, i64, i64) -> i1
      %is3 = func.call @u8_in(%b0, %c0xe0, %c0xef) : (i64, i64, i64) -> i1
      %is4 = func.call @u8_in(%b0, %c0xf0, %c0xf4) : (i64, i64, i64) -> i1
      %n4 = arith.select %is4, %c3, %c0 : i64
      %n3 = arith.select %is3, %c2, %n4 : i64
      %need = arith.select %is2, %c1, %n3 : i64
      %e0 = arith.cmpi eq, %b0, %c0xe0 : i64
      %ed = arith.cmpi eq, %b0, %c0xed : i64
      %f0 = arith.cmpi eq, %b0, %c0xf0 : i64
      %f4 = arith.cmpi eq, %b0, %c0xf4 : i64
      %lo_a = arith.select %e0, %c0xa0, %c0x80 : i64
      %lo2 = arith.select %f0, %c0x90, %lo_a : i64
      %hi_a = arith.select %ed, %c0x9f, %c0xbf : i64
      %hi2 = arith.select %f4, %c0x8f, %hi_a : i64
      %p1 = arith.addi %pos, %c1 : i64
      %p2 = arith.addi %pos, %c2 : i64
      %p3 = arith.addi %pos, %c3 : i64
      %b1 = func.call @u8_byte(%buf, %len, %p1) : (!llvm.ptr, i64, i64) -> i64
      %b2 = func.call @u8_byte(%buf, %len, %p2) : (!llvm.ptr, i64, i64) -> i64
      %b3 = func.call @u8_byte(%buf, %len, %p3) : (!llvm.ptr, i64, i64) -> i64
      %lead = arith.cmpi ne, %need, %c0 : i64
      %b1in = func.call @u8_in(%b1, %lo2, %hi2) : (i64, i64, i64) -> i1
      %b2in = func.call @u8_in(%b2, %c0x80, %c0xbf) : (i64, i64, i64) -> i1
      %b3in = func.call @u8_in(%b3, %c0x80, %c0xbf) : (i64, i64, i64) -> i1
      %need_ge2 = arith.cmpi uge, %need, %c2 : i64
      %need_ge3 = arith.cmpi uge, %need, %c3 : i64
      %good1 = arith.andi %lead, %b1in : i1
      %more2 = arith.andi %good1, %need_ge2 : i1
      %has2 = arith.andi %more2, %b2in : i1
      %no2 = arith.xori %need_ge2, %true : i1
      %ok2 = arith.ori %no2, %b2in : i1
      %no3 = arith.xori %need_ge3, %true : i1
      %ok3 = arith.ori %no3, %b3in : i1
      %good2 = arith.andi %good1, %ok2 : i1
      %good = arith.andi %good2, %ok3 : i1
      // Maximal subpart: the lead plus the bytes that matched.
      %g1 = arith.extui %good1 : i1 to i64
      %g2 = arith.extui %has2 : i1 to i64
      %sub1 = arith.addi %c1, %g1 : i64
      %sub = arith.addi %sub1, %g2 : i64
      %full = arith.addi %need, %c1 : i64
      %n = arith.select %good, %full, %sub : i64
      // cp = lead payload << 6*need | b1 << 6*(need-1) | b2 << 6*(need-2) | b3
      %lmask = arith.shrui %c0x7f, %need : i64
      %lbits = arith.andi %b0, %lmask : i64
      %s0 = arith.muli %need, %c6 : i64
      %v0 = arith.shli %lbits, %s0 : i64
      %x1 = arith.andi %b1, %c0x3f : i64
      %s1r = arith.subi %s0, %c6 : i64
      %s1 = arith.select %lead, %s1r, %c0 : i64
      %v1 = arith.shli %x1, %s1 : i64
      %x2 = arith.andi %b2, %c0x3f : i64
      %s2 = arith.subi %s1, %c6 : i64
      %s2c = arith.select %need_ge2, %s2, %c0 : i64
      %v2s = arith.shli %x2, %s2c : i64
      %v2 = arith.select %need_ge2, %v2s, %c0 : i64
      %x3 = arith.andi %b3, %c0x3f : i64
      %v3 = arith.select %need_ge3, %x3, %c0 : i64
      %v01 = arith.ori %v0, %v1 : i64
      %v012 = arith.ori %v01, %v2 : i64
      %cp = arith.ori %v012, %v3 : i64
      %out = arith.select %good, %cp, %fffd : i64
      scf.yield %out, %n, %good : i64, i64, i1
    }
    return %r#0, %r#1, %r#2 : i64, i64, i1
  }

  func.func @utf8_next(%buf: !llvm.ptr, %len: i64, %pos: i64, %cp_out: !llvm.ptr) -> i64 {
    %d:3 = func.call @u8_scan(%buf, %len, %pos) : (!llvm.ptr, i64, i64) -> (i64, i64, i1)
    llvm.store %d#0, %cp_out : i64, !llvm.ptr
    %next = arith.addi %pos, %d#1 : i64
    return %next : i64
  }

  // buf[i] is not a continuation byte (10xxxxxx); false for i < 0.
  func.func private @u8_starts(%buf: !llvm.ptr, %i: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %in = arith.cmpi sge, %i, %c0 : i64
    %r = scf.if %in -> (i1) {
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b8 = llvm.load %p : !llvm.ptr -> i8
      %b = arith.extui %b8 : i8 to i64
      %c192 = arith.constant 192 : i64
      %c128 = arith.constant 128 : i64
      %hi = arith.andi %b, %c192 : i64
      %s = arith.cmpi ne, %hi, %c128 : i64
      scf.yield %s : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // Every unit starts at a byte that is not a continuation byte, or is a
  // lone continuation byte.  The nearest non-continuation byte s within
  // four bytes before pos starts a unit; when it ends at pos it is the
  // answer, when it ends before pos the bytes up to pos are lone
  // continuation bytes and pos - 1 is the answer, and so it is when no
  // such s exists (a unit is at most four bytes long).
  func.func @utf8_prev(%buf: !llvm.ptr, %len: i64, %pos: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %start = arith.cmpi sle, %pos, %c0 : i64
    %r = scf.if %start -> (i64) {
      scf.yield %c0 : i64
    } else {
      %q1 = arith.subi %pos, %c1 : i64
      %q2 = arith.subi %pos, %c2 : i64
      %q3 = arith.subi %pos, %c3 : i64
      %q4 = arith.subi %pos, %c4 : i64
      %l1 = func.call @u8_starts(%buf, %q1) : (!llvm.ptr, i64) -> i1
      %l2 = func.call @u8_starts(%buf, %q2) : (!llvm.ptr, i64) -> i1
      %l3 = func.call @u8_starts(%buf, %q3) : (!llvm.ptr, i64) -> i1
      %l4 = func.call @u8_starts(%buf, %q4) : (!llvm.ptr, i64) -> i1
      %s4 = arith.select %l4, %q4, %cm1 : i64
      %s3 = arith.select %l3, %q3, %s4 : i64
      %s2 = arith.select %l2, %q2, %s3 : i64
      %s = arith.select %l1, %q1, %s2 : i64
      %none = arith.cmpi slt, %s, %c0 : i64
      %v = scf.if %none -> (i64) {
        scf.yield %q1 : i64
      } else {
        %d:3 = func.call @u8_scan(%buf, %len, %s) : (!llvm.ptr, i64, i64) -> (i64, i64, i1)
        %e = arith.addi %s, %d#1 : i64
        %short = arith.cmpi slt, %e, %pos : i64
        %w = arith.select %short, %q1, %s : i64
        scf.yield %w : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @utf8_encode(%cp_in: i64, %out: !llvm.ptr) -> i64 {
    %c0x3f = arith.constant 63 : i64
    %c0x80 = arith.constant 128 : i64
    %c0xc0 = arith.constant 192 : i64
    %c0xe0 = arith.constant 224 : i64
    %c0xf0 = arith.constant 240 : i64
    %c0x800 = arith.constant 2048 : i64
    %c0xd800 = arith.constant 55296 : i64
    %c0xdfff = arith.constant 57343 : i64
    %c0x10000 = arith.constant 65536 : i64
    %c0x110000 = arith.constant 1114112 : i64
    %fffd = arith.constant 65533 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c12 = arith.constant 12 : i64
    %c18 = arith.constant 18 : i64
    %range = arith.cmpi ult, %cp_in, %c0x110000 : i64
    %surr = func.call @u8_in(%cp_in, %c0xd800, %c0xdfff) : (i64, i64, i64) -> i1
    %true = arith.constant true
    %nsurr = arith.xori %surr, %true : i1
    %scalar = arith.andi %range, %nsurr : i1
    %cp = arith.select %scalar, %cp_in, %fffd : i64
    %one = arith.cmpi ult, %cp, %c0x80 : i64
    %two = arith.cmpi ult, %cp, %c0x800 : i64
    %three = arith.cmpi ult, %cp, %c0x10000 : i64
    %n3 = arith.select %three, %c3, %c4 : i64
    %n2 = arith.select %two, %c2, %n3 : i64
    %n = arith.select %one, %c1, %n2 : i64
    // Lead byte: the marker of the length and the top payload bits.
    %sh_l3 = arith.select %three, %c12, %c18 : i64
    %sh_l = arith.select %two, %c6, %sh_l3 : i64
    %mk3 = arith.select %three, %c0xe0, %c0xf0 : i64
    %mk = arith.select %two, %c0xc0, %mk3 : i64
    %top = arith.shrui %cp, %sh_l : i64
    %lead_m = arith.ori %top, %mk : i64
    %lead = arith.select %one, %cp, %lead_m : i64
    %l8 = arith.trunci %lead : i64 to i8
    llvm.store %l8, %out : i8, !llvm.ptr
    // Continuation bytes k = 1 .. n-1 carry bits 6*(n-1-k) .. +5.
    scf.for %k = %c1 to %n step %c1 : i64 {
      %rest = arith.subi %n, %k : i64
      %rest1 = arith.subi %rest, %c1 : i64
      %sh = arith.muli %rest1, %c6 : i64
      %bits = arith.shrui %cp, %sh : i64
      %pay = arith.andi %bits, %c0x3f : i64
      %byte = arith.ori %pay, %c0x80 : i64
      %b8 = arith.trunci %byte : i64 to i8
      %p = llvm.getelementptr %out[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b8, %p : i8, !llvm.ptr
    }
    return %n : i64
  }

  // Every sequence starting in [i0, end) is well-formed (the last may
  // extend past end).  ASCII is skipped 32 bytes at a time: one
  // vector<32xi8> sign test (pmovmskb) gives the offset of the first
  // non-ASCII byte, everything before it is valid, and only from there is
  // one sequence decoded (the word-at-a-time ASCII skip of Rust's
  // core::str::from_utf8 and the ASCII fast path of simdutf; Keiser and
  // Lemire's shuffle-based classification needs SSSE3, which the x86-64
  // baseline image lacks).  A skip may run past end: those bytes are
  // ASCII, valid whichever chunk owns them.
  func.func private @u8_valid_run(%buf: !llvm.ptr, %len: i64, %i0: i64, %end: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %top = arith.constant 4294967296 : i64
    %zero = arith.constant dense<0> : vector<32xi8>
    %true = arith.constant true
    %r:2 = scf.while (%i = %i0, %ok = %true) : (i64, i1) -> (i64, i1) {
      %more = arith.cmpi slt, %i, %end : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %i, %ok : i64, i1
    } do {
    ^bb0(%i1: i64, %ok0: i1):
      %blk = arith.addi %i1, %c32 : i64
      %room = arith.cmpi sle, %blk, %len : i64
      %adv = scf.if %room -> (i64) {
        %p = llvm.getelementptr inbounds %buf[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> vector<32xi8>
        %hi = arith.cmpi slt, %v, %zero : vector<32xi8>
        %m32 = llvm.bitcast %hi : vector<32xi1> to i32
        %m = arith.extui %m32 : i32 to i64
        %mt = arith.ori %m, %top : i64
        %a = math.cttz %mt : i64
        scf.yield %a : i64
      } else {
        scf.yield %c0 : i64
      }
      %skip = arith.cmpi ne, %adv, %c0 : i64
      %nx:2 = scf.if %skip -> (i64, i1) {
        %n = arith.addi %i1, %adv : i64
        scf.yield %n, %true : i64, i1
      } else {
        %d:3 = func.call @u8_scan(%buf, %len, %i1) : (!llvm.ptr, i64, i64) -> (i64, i64, i1)
        %next = arith.addi %i1, %d#1 : i64
        scf.yield %next, %d#2 : i64, i1
      }
      scf.yield %nx#0, %nx#1 : i64, i1
    }
    return %r#1 : i1
  }

  // Resync point of chunk k > 0: the first non-continuation byte at or
  // after k CHUNK (len when none before len), and whether it lies within 3
  // bytes; chunk 0's is 0.
  func.func private @u8_resync(%buf: !llvm.ptr, %len: i64, %k: i64) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c192 = arith.constant 192 : i64
    %c128 = arith.constant 128 : i64
    %chunk = layout.constant @UTF8_CHUNK
    %s0 = arith.muli %k, %chunk : i64
    %s = arith.minui %s0, %len : i64
    %p = scf.while (%i = %s) : (i64) -> i64 {
      %in = arith.cmpi slt, %i, %len : i64
      %cont = scf.if %in -> (i1) {
        %q = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b8 = llvm.load %q : !llvm.ptr -> i8
        %b = arith.extui %b8 : i8 to i64
        %hi = arith.andi %b, %c192 : i64
        %isc = arith.cmpi eq, %hi, %c128 : i64
        scf.yield %isc : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%cont) %i : i64
    } do {
    ^bb0(%i: i64):
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    %skip = arith.subi %p, %s : i64
    %near = arith.cmpi ule, %skip, %c3 : i64
    // Chunk 0 starts at 0: a leading continuation byte is ill-formed there.
    %first = arith.cmpi eq, %k, %c0 : i64
    %t = arith.constant true
    %pos = arith.select %first, %c0, %p : i64
    %ok = arith.select %first, %t, %near : i1
    return %pos, %ok : i64, i1
  }

  func.func @utf8_valid(%buf: !llvm.ptr, %len: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %min = layout.constant @UTF8_PAR_MIN
    %big = arith.cmpi uge, %len, %min : i64
    %par = scf.if %big -> (i1) {
      %m = llvm.call @sched_may_block() : () -> i1
      scf.yield %m : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r = scf.if %par -> (i1) {
      %chunk = layout.constant @UTF8_CHUNK
      %n0 = arith.addi %len, %chunk : i64
      %n1 = arith.subi %n0, %c1 : i64
      %n = arith.divui %n1, %chunk : i64
      %all = work.parallel_reduce andi %c0 to %n grain %c1 {
      ^bb0(%k: i64):
        %a:2 = func.call @u8_resync(%buf, %len, %k) : (!llvm.ptr, i64, i64) -> (i64, i1)
        %k1 = arith.addi %k, %c1 : i64
        %b:2 = func.call @u8_resync(%buf, %len, %k1) : (!llvm.ptr, i64, i64) -> (i64, i1)
        %v = scf.if %a#1 -> (i1) {
          %x = func.call @u8_valid_run(%buf, %len, %a#0, %b#0) : (!llvm.ptr, i64, i64, i64) -> i1
          scf.yield %x : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %v64 = arith.extui %v : i1 to i64
        work.reduce_yield %v64
      }
      %ok = arith.cmpi ne, %all, %c0 : i64
      scf.yield %ok : i1
    } else {
      %x = func.call @u8_valid_run(%buf, %len, %c0, %len) : (!llvm.ptr, i64, i64, i64) -> i1
      scf.yield %x : i1
    }
    return %r : i1
  }
}
