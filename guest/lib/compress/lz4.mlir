// LZ4 codec: block format (https://github.com/lz4/lz4/blob/dev/doc/lz4_Block_format.md)
// and frame format (lz4_Frame_format.md v1.6.4).
//
//   lz4_encode(dst, cap, src, len, level) -> compressed bytes, or -1 when
//       the output does not fit in cap (or memory for the work tables or
//       the frame form's block slots cannot be allocated).  Below
//       @LZ4_FRAME_MIN bytes the output is one bare block (the store's
//       chunks); from it on, one frame of independent blocks (below).  The
//       tables come from this CPU's cached LZ4 workspace (codecws.mlir,
//       @CWS_LZ4); only the hash slots are cleared per block.  level 1 is
//       the fast matcher, 2..9 the hash-chain matcher searching
//       2^(level-1) candidates per position.
//   lz4_decode(dst, cap, src, len) -> decompressed bytes, or -1 on malformed
//       input or output overflow.  Input starting with the frame magic
//       0x184D2204 is a sequence of frames (skippable frames 0x184D2A5x
//       between them skipped); anything else is one bare block.  The two
//       cannot be confused: a block starting 04 22 would open with a match
//       at offset 0x4D22 before any output.  Every read is checked against
//       len and every write against cap, so arbitrary input is safe.
//
// Frame form (lz4 -T / LZ4F with blockIndependent; Y. Collet, lz4frame.c):
// header 0x184D2204, FLG 0x68 (version 01, independent blocks, content
// size), BD (block maximum @LZ4_BLOCK), Content_Size, header checksum
// (second byte of XXH32 of FLG..Content_Size); then per @LZ4_BLOCK bytes of
// input a block {u32 size, data}, compressed, or stored raw (size bit 31)
// when compression does not shrink it (or its tables cannot be had: the
// frame stays valid); EndMark 0.  The blocks are encoded
// by work.parallel_for, one task per block into a slot at the block's input
// offset, then sizes are prefix-summed and the blocks copied to their final
// places by a second parallel_for.  A caller that may not block runs both
// in loops: the frame is a pure function of (src, len, level).
// The decoder reads any frame: version 01, block maximum 64 KiB..4 MiB,
// optional Content_Size, block checksums and Content_Checksum (all
// verified), no dictionary id (rejected).  Linked blocks decode in order
// (matches reach back into the frame's earlier output).  Independent
// blocks of a frame from @LZ4_DEC_PAR_MIN bytes (blocks x block maximum,
// capped by the output room) decode in three steps: the block headers
// are walked once; work.parallel_for checks each block's checksum and
// measures its output (the block parse without stores); a prefix sum
// places them; work.parallel_for decodes each block at its offset.
// Measured (test_lz4_par_bench, level 1, RR-pinned vCPUs, method in
// guest/layout/libpar.mlir; speedup = serial / parallel time by input size,
// median of 3 boots): encode 512K 1.00 (one block), 1M 3.72, 2M 4.02, 4M
// 4.03, 8M 3.64, 16M 3.83 (the cutoff: 1 MiB, @LZ4_FRAME_MIN, the
// smallest frame); decode 512K 0.99 (no frame), 1M 1.33, 2M 2.80, 4M 2.54,
// 8M 2.53, 16M 2.48 (crossover, the cutoff: 1 MiB, @LZ4_DEC_PAR_MIN; the
// parallel decoder also needs sched_parallel_ok).  The frames of this encoder decode with the reference lz4
// v1.11.1, and its frames with this decoder (test_lz4_frame_reference).
//
// A block is a sequence of {token, literal-length ext, literals, offset u16le,
// match-length ext}; token = literal length (high nibble) and match length
// minus 4 (low nibble), each nibble 15 extended by 255-runs.  The last
// sequence carries literals only.  The encoder honours the format's end
// rules: the last 5 bytes are always literals and no match starts within the
// last 12 bytes.  Empty input encodes to the single token 0x00.
//
// Encoder, after the reference implementation (lz4 v1.10, lz4.c
// LZ4_compress_generic and lz4hc.c LZ4HC_compress_hashChain, Y. Collet):
//   * tiny inputs (below LZ4_minLength = 13 bytes) cannot hold a match and
//     are emitted as one literal run without any table;
//   * level 1 (fast): one hash table indexed by the multiplicative hash
//     (Knuth, 2654435761) of the next 4 bytes, holding the last position
//     with that hash.  Inputs below 64 KiB + 11 (LZ4_64Klimit) use 16-bit
//     positions (the reference's byU16 table) in 2^8..2^13 slots scaled to
//     the input (2^(bits(len) - 3)), so a 4 KiB input clears 2 KiB of table
//     instead of 16 KiB; larger inputs use 2^14 32-bit slots and check the
//     65535-byte window.  The search step grows by one every 64 misses
//     (LZ4_skipTrigger), so incompressible input is skimmed;
//   * levels 2..9 (hash chains, lz4hc): a head table of 2^10..2^15 slots
//     (scaled to the input) and a chain table of 16-bit backward deltas
//     indexed by position mod 64 Ki; every position is inserted, and each
//     search follows at most 2^(level-1) candidates inside the window
//     (a candidate is only measured when it agrees at the current best
//     length, the reference's quick reject), keeping the longest match.
//     Lazy evaluation: while the match at the next position is longer, the
//     current byte becomes a literal and the search moves on (Ziv-Lempel
//     lazy matching as in zlib's deflate_slow);
//   * every match is extended backwards into the pending literals while the
//     preceding bytes agree (LZ4's "catch up"), and forwards 8 bytes at a
//     time: the first differing byte is the count of trailing zero bits of
//     the two words' xor divided by 8 (LZ4_count, little-endian).
// Decoder (lz4.c LZ4_decompress_generic): a fast loop takes every
// sequence whose literals end at least 16 bytes before the input end and
// whose match ends at least 16 bytes before cap, copying literals in
// 16-byte steps and matches in 16-byte steps (offset >= 16) or, for shorter
// offsets, spreading the pattern over 8 bytes first (zstd's
// ZSTD_overlapCopy8) and then copying 8 bytes per step; writes stay below
// cap.  The rest, and every sequence the fast loop does not accept
// (including malformed ones), go through the checked loop: memcpy for
// literals and non-overlapping matches, bytewise for overlapping ones.
// Measured by test_codec_seq_bench (64 KiB chunks of word text, one CPU of
// a loaded host): level-1 data 443 -> 950 MB/s, level-9 data 582 -> 1151
// MB/s.
//
// Time: fast O(n); hash chains O(n * 2^(level-1)) worst case; decode O(n);
// frame form span O(@LZ4_BLOCK work + n / P).  Space: fast 2^8..2^13 u16 or
// 2^14 u32 slots; hash chains 2^10..2^15 u32 slots plus min(n, 64 Ki) u16
// deltas (per CPU); the frame encoder n bytes of block slots and 16 bytes
// per block; the bare-block decoder O(1), the parallel frame decoder 32
// bytes per block.
module {
  func.func private @sched_parallel_ok() -> i1
  llvm.func @codec_ws_get(i64, i64) -> !llvm.ptr
  llvm.func @codec_ws_put(i64, !llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @xxh32(!llvm.ptr, i64, i32) -> i32
  llvm.func @sched_may_block() -> i1

  // ZSTD_overlapCopy8's source adjustments for distances 0..7.
  llvm.mlir.global internal constant @OVL_INC(dense<[0, 1, 2, 1, 4, 4, 4, 4]> : tensor<8xi8>) {addr_space = 0 : i32} : !llvm.array<8 x i8>
  llvm.mlir.global internal constant @OVL_DEC(dense<[8, 8, 8, 7, 8, 9, 10, 11]> : tensor<8xi8>) {addr_space = 0 : i32} : !llvm.array<8 x i8>

  func.func private @ld8(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }

  func.func private @st8(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = arith.trunci %v : i64 to i8
    llvm.store %b, %a : i8, !llvm.ptr
    return
  }

  func.func private @ld32(%p: !llvm.ptr, %i: i64) -> i32 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a {alignment = 1 : i64} : !llvm.ptr -> i32
    return %v : i32
  }

  func.func private @ld64(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a {alignment = 1 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  // Hash of the 4 bytes at src[i] into 32 - sh bits.
  func.func private @hashn(%src: !llvm.ptr, %i: i64, %sh: i32) -> i64 {
    %v = func.call @ld32(%src, %i) : (!llvm.ptr, i64) -> i32
    %k = arith.constant -1640531535 : i32
    %m = arith.muli %v, %k : i32
    %h = arith.shrui %m, %sh : i32
    %r = arith.extui %h : i32 to i64
    return %r : i64
  }

  // Fast-matcher table slot h: 16-bit (narrow) or 32-bit (wide) positions.
  func.func private @tab_get(%t: !llvm.ptr, %h: i64, %wide: i1) -> i64 {
    %r = scf.if %wide -> (i64) {
      %p = llvm.getelementptr %t[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v = llvm.load %p : !llvm.ptr -> i32
      %x = arith.extui %v : i32 to i64
      scf.yield %x : i64
    } else {
      %p = llvm.getelementptr %t[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %v = llvm.load %p : !llvm.ptr -> i16
      %x = arith.extui %v : i16 to i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  func.func private @tab_set(%t: !llvm.ptr, %h: i64, %v: i64, %wide: i1) {
    scf.if %wide {
      %p = llvm.getelementptr %t[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %x = arith.trunci %v : i64 to i32
      llvm.store %x, %p : i32, !llvm.ptr
    } else {
      %p = llvm.getelementptr %t[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %x = arith.trunci %v : i64 to i16
      llvm.store %x, %p : i16, !llvm.ptr
    }
    return
  }

  // Number of bytes from positions a < b that agree, b + count <= limit:
  // 8 bytes per step, the first differing byte at cttz(x ^ y) / 8, then
  // bytewise for the last < 8 bytes (LZ4_count).
  func.func private @count(%src: !llvm.ptr, %a: i64, %b: i64, %limit: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %true = arith.constant true
    %w:2 = scf.while (%k = %c0, %go = %true) : (i64, i1) -> (i64, i1) {
      %bk = arith.addi %b, %k : i64
      %bk8 = arith.addi %bk, %c8 : i64
      %room = arith.cmpi ule, %bk8, %limit : i64
      %more = arith.andi %go, %room : i1
      scf.condition(%more) %k, %go : i64, i1
    } do {
    ^bb0(%k: i64, %go: i1):
      %ak = arith.addi %a, %k : i64
      %bk = arith.addi %b, %k : i64
      %x = func.call @ld64(%src, %ak) : (!llvm.ptr, i64) -> i64
      %y = func.call @ld64(%src, %bk) : (!llvm.ptr, i64) -> i64
      %d = arith.xori %x, %y : i64
      %same = arith.cmpi eq, %d, %c0 : i64
      %tz = math.cttz %d : i64
      %tb = arith.shrui %tz, %c3 : i64
      %k8 = arith.addi %k, %c8 : i64
      %kt = arith.addi %k, %tb : i64
      %k1 = arith.select %same, %k8, %kt : i64
      scf.yield %k1, %same : i64, i1
    }
    %r = scf.if %w#1 -> (i64) {
      %t = scf.while (%k = %w#0) : (i64) -> i64 {
        %bk = arith.addi %b, %k : i64
        %in = arith.cmpi ult, %bk, %limit : i64
        %eq = scf.if %in -> (i1) {
          %ak = arith.addi %a, %k : i64
          %x = func.call @ld8(%src, %ak) : (!llvm.ptr, i64) -> i64
          %y = func.call @ld8(%src, %bk) : (!llvm.ptr, i64) -> i64
          %e = arith.cmpi eq, %x, %y : i64
          scf.yield %e : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%eq) %k : i64
      } do {
      ^bb0(%k: i64):
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %k1 : i64
      }
      scf.yield %t : i64
    } else {
      scf.yield %w#0 : i64
    }
    return %r : i64
  }

  // Moves the match (p, c) backwards while p > anchor, c > 0 and the
  // preceding bytes agree; returns the new (p, c).
  func.func private @catch_up(%src: !llvm.ptr, %p0: i64, %c0in: i64, %anchor: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r:2 = scf.while (%p = %p0, %c = %c0in) : (i64, i64) -> (i64, i64) {
      %pa = arith.cmpi ugt, %p, %anchor : i64
      %cz = arith.cmpi ugt, %c, %c0 : i64
      %both = arith.andi %pa, %cz : i1
      %eq = scf.if %both -> (i1) {
        %p1 = arith.subi %p, %c1 : i64
        %q1 = arith.subi %c, %c1 : i64
        %x = func.call @ld8(%src, %p1) : (!llvm.ptr, i64) -> i64
        %y = func.call @ld8(%src, %q1) : (!llvm.ptr, i64) -> i64
        %e = arith.cmpi eq, %x, %y : i64
        scf.yield %e : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%eq) %p, %c : i64, i64
    } do {
    ^bb0(%p: i64, %c: i64):
      %p1 = arith.subi %p, %c1 : i64
      %q1 = arith.subi %c, %c1 : i64
      scf.yield %p1, %q1 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // Bytes needed to extend a nibble length v (v >= 15) : (v - 15) / 255 + 1.
  func.func private @ext_bytes(%v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c15 = arith.constant 15 : i64
    %c255 = arith.constant 255 : i64
    %big = arith.cmpi uge, %v, %c15 : i64
    %r = scf.if %big -> (i64) {
      %d = arith.subi %v, %c15 : i64
      %q = arith.divui %d, %c255 : i64
      %n = arith.addi %q, %c1 : i64
      scf.yield %n : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Writes the 255-run extension of v (v >= 15) at dst[op]; returns new op.
  func.func private @put_ext(%dst: !llvm.ptr, %op: i64, %v: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c15 = arith.constant 15 : i64
    %c255 = arith.constant 255 : i64
    %r0 = arith.subi %v, %c15 : i64
    %end:2 = scf.while (%r = %r0, %o = %op) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi uge, %r, %c255 : i64
      scf.condition(%more) %r, %o : i64, i64
    } do {
    ^bb0(%r: i64, %o: i64):
      func.call @st8(%dst, %o, %c255) : (!llvm.ptr, i64, i64) -> ()
      %r1 = arith.subi %r, %c255 : i64
      %o1 = arith.addi %o, %c1 : i64
      scf.yield %r1, %o1 : i64, i64
    }
    func.call @st8(%dst, %end#1, %end#0) : (!llvm.ptr, i64, i64) -> ()
    %o2 = arith.addi %end#1, %c1 : i64
    return %o2 : i64
  }

  // Emits one sequence: nlit literals from lit, then (when mlen != 0) a match
  // of mlen bytes at distance off.  Returns the new output position or -1
  // when the sequence does not fit in cap.
  func.func private @emit(%dst: !llvm.ptr, %cap: i64, %op: i64, %lit: !llvm.ptr,
                          %nlit: i64, %off: i64, %mlen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %cm1 = arith.constant -1 : i64
    %hasm = arith.cmpi ne, %mlen, %c0 : i64
    %mx = scf.if %hasm -> (i64) {
      %d = arith.subi %mlen, %c4 : i64
      scf.yield %d : i64
    } else {
      scf.yield %c0 : i64
    }
    %le = func.call @ext_bytes(%nlit) : (i64) -> i64
    %me0 = func.call @ext_bytes(%mx) : (i64) -> i64
    %me = arith.select %hasm, %me0, %c0 : i64
    %mo = arith.select %hasm, %c2, %c0 : i64
    %t0 = arith.addi %op, %c1 : i64
    %t1 = arith.addi %t0, %le : i64
    %t2 = arith.addi %t1, %nlit : i64
    %t3 = arith.addi %t2, %mo : i64
    %need = arith.addi %t3, %me : i64
    %fits = arith.cmpi ule, %need, %cap : i64
    %r = scf.if %fits -> (i64) {
      %ln = arith.minui %nlit, %c15 : i64
      %mn = arith.minui %mx, %c15 : i64
      %hi = arith.shli %ln, %c4 : i64
      %tok = arith.ori %hi, %mn : i64
      func.call @st8(%dst, %op, %tok) : (!llvm.ptr, i64, i64) -> ()
      %litext = arith.cmpi uge, %nlit, %c15 : i64
      %o1 = scf.if %litext -> (i64) {
        %o = func.call @put_ext(%dst, %t0, %nlit) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %o : i64
      } else {
        scf.yield %t0 : i64
      }
      %dp = llvm.getelementptr %dst[%o1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %u = llvm.call @memcpy(%dp, %lit, %nlit) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %o2 = arith.addi %o1, %nlit : i64
      %o5 = scf.if %hasm -> (i64) {
        %hb = arith.shrui %off, %c8 : i64
        func.call @st8(%dst, %o2, %off) : (!llvm.ptr, i64, i64) -> ()
        %o3 = arith.addi %o2, %c1 : i64
        func.call @st8(%dst, %o3, %hb) : (!llvm.ptr, i64, i64) -> ()
        %o4 = arith.addi %o3, %c1 : i64
        %mext = arith.cmpi uge, %mx, %c15 : i64
        %o6 = scf.if %mext -> (i64) {
          %o = func.call @put_ext(%dst, %o4, %mx) : (!llvm.ptr, i64, i64) -> i64
          scf.yield %o : i64
        } else {
          scf.yield %o4 : i64
        }
        scf.yield %o6 : i64
      } else {
        scf.yield %o2 : i64
      }
      scf.yield %o5 : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  // Final literal run src[anchor, len) after op; new op or -1.
  func.func private @last_literals(%dst: !llvm.ptr, %cap: i64, %op: i64, %src: !llvm.ptr, %anchor: i64, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %ok = arith.cmpi sge, %op, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %nlit = arith.subi %len, %anchor : i64
      %lit = llvm.getelementptr %src[%anchor] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %o = func.call @emit(%dst, %cap, %op, %lit, %nlit, %c0, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
      scf.yield %o : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  // Level 1: single-probe table t (cleared by the caller) of 32 - sh bits,
  // 16- or 32-bit positions; len >= 13.  Output bytes or -1.
  func.func private @enc_fast(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %len: i64, %t: !llvm.ptr, %sh: i32, %wide: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c12 = arith.constant 12 : i64
    %c64 = arith.constant 64 : i64
    %cmax = arith.constant 65535 : i64
    %true = arith.constant true
    %false = arith.constant false
    // Match starts at ip <= mflimit; matches end at most at mlimit.
    %mflimit = arith.subi %len, %c12 : i64
    %mlimit = arith.subi %len, %c5 : i64
    %h0 = func.call @hashn(%src, %c0, %sh) : (!llvm.ptr, i64, i32) -> i64
    func.call @tab_set(%t, %h0, %c0, %wide) : (!llvm.ptr, i64, i64, i1) -> ()
    %fin:4 = scf.while (%ip = %c1, %anchor = %c0, %op = %c0, %go = %true) : (i64, i64, i64, i1) -> (i64, i64, i64, i1) {
      %ok = arith.cmpi sge, %op, %c0 : i64
      %run = arith.andi %ok, %go : i1
      scf.condition(%run) %ip, %anchor, %op, %go : i64, i64, i64, i1
    } do {
    ^bb0(%ip: i64, %anchor: i64, %op: i64, %go: i1):
      // Search: the step grows by one every 64 misses (LZ4_skipTrigger).
      %s:4 = scf.while (%p = %ip, %nb = %c64, %cand = %c0, %found = %false) : (i64, i64, i64, i1) -> (i64, i64, i64, i1) {
        %inr = arith.cmpi ule, %p, %mflimit : i64
        %nf = arith.xori %found, %true : i1
        %more = arith.andi %inr, %nf : i1
        scf.condition(%more) %p, %nb, %cand, %found : i64, i64, i64, i1
      } do {
      ^bb0(%p: i64, %nb: i64, %cand: i64, %found: i1):
        %h = func.call @hashn(%src, %p, %sh) : (!llvm.ptr, i64, i32) -> i64
        %prev = func.call @tab_get(%t, %h, %wide) : (!llvm.ptr, i64, i1) -> i64
        func.call @tab_set(%t, %h, %p, %wide) : (!llvm.ptr, i64, i64, i1) -> ()
        %below = arith.cmpi ult, %prev, %p : i64
        %dist = arith.subi %p, %prev : i64
        %near = arith.cmpi ule, %dist, %cmax : i64
        %usable = arith.andi %below, %near : i1
        %hit = scf.if %usable -> (i1) {
          %a = func.call @ld32(%src, %p) : (!llvm.ptr, i64) -> i32
          %b = func.call @ld32(%src, %prev) : (!llvm.ptr, i64) -> i32
          %eq = arith.cmpi eq, %a, %b : i32
          scf.yield %eq : i1
        } else {
          scf.yield %false : i1
        }
        %step = arith.shrui %nb, %c6 : i64
        %p1 = arith.addi %p, %step : i64
        %nb1 = arith.addi %nb, %c1 : i64
        %pn = arith.select %hit, %p, %p1 : i64
        scf.yield %pn, %nb1, %prev, %hit : i64, i64, i64, i1
      }
      %r:4 = scf.if %s#3 -> (i64, i64, i64, i1) {
        %b:2 = func.call @catch_up(%src, %s#0, %s#2, %anchor) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
        %back = arith.subi %s#0, %b#0 : i64
        %a4 = arith.addi %s#2, %c4 : i64
        %p4 = arith.addi %s#0, %c4 : i64
        %ext = func.call @count(%src, %a4, %p4, %mlimit) : (!llvm.ptr, i64, i64, i64) -> i64
        %m0 = arith.addi %back, %c4 : i64
        %mlen = arith.addi %m0, %ext : i64
        %dist = arith.subi %b#0, %b#1 : i64
        %nlit = arith.subi %b#0, %anchor : i64
        %lit = llvm.getelementptr %src[%anchor] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %o = func.call @emit(%dst, %cap, %op, %lit, %nlit, %dist, %mlen) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
        %end = arith.addi %b#0, %mlen : i64
        // Seed the table inside the match (LZ4_putPosition(ip - 2)).
        %e2 = arith.subi %end, %c2 : i64
        %h2 = func.call @hashn(%src, %e2, %sh) : (!llvm.ptr, i64, i32) -> i64
        func.call @tab_set(%t, %h2, %e2, %wide) : (!llvm.ptr, i64, i64, i1) -> ()
        scf.yield %end, %end, %o, %true : i64, i64, i64, i1
      } else {
        scf.yield %s#0, %anchor, %op, %false : i64, i64, i64, i1
      }
      scf.yield %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i1
    }
    %out = func.call @last_literals(%dst, %cap, %fin#2, %src, %fin#1, %len) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    return %out : i64
  }

  // Inserts positions [from, to) into the hash chains: head holds
  // position + 1 (0 empty), chain[p mod 64 Ki] the distance back to the
  // previous position with the same hash (0: none inside the window).
  func.func private @hc_insert(%src: !llvm.ptr, %head: !llvm.ptr, %chain: !llvm.ptr, %sh: i32, %from: i64, %to: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cmax = arith.constant 65535 : i64
    scf.for %p = %from to %to step %c1 : i64 {
      %h = func.call @hashn(%src, %p, %sh) : (!llvm.ptr, i64, i32) -> i64
      %hp = llvm.getelementptr %head[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v = llvm.load %hp : !llvm.ptr -> i32
      %prev1 = arith.extui %v : i32 to i64
      %has = arith.cmpi ne, %prev1, %c0 : i64
      %prev = arith.subi %prev1, %c1 : i64
      %d = arith.subi %p, %prev : i64
      %near = arith.cmpi ule, %d, %cmax : i64
      %ok = arith.andi %has, %near : i1
      %dd = arith.select %ok, %d, %c0 : i64
      %slot = arith.andi %p, %cmax : i64
      %cp = llvm.getelementptr %chain[%slot] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %d16 = arith.trunci %dd : i64 to i16
      llvm.store %d16, %cp : i16, !llvm.ptr
      %p1 = arith.addi %p, %c1 : i64
      %p32 = arith.trunci %p1 : i64 to i32
      llvm.store %p32, %hp : i32, !llvm.ptr
    }
    return
  }

  // Longest match (length >= 4, start) for ip among at most depth chain
  // candidates; length 0 when none.  Positions below ip are inserted.
  func.func private @hc_find(%src: !llvm.ptr, %head: !llvm.ptr, %chain: !llvm.ptr, %sh: i32, %ip: i64, %mlimit: i64, %depth: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %cmax = arith.constant 65535 : i64
    %h = func.call @hashn(%src, %ip, %sh) : (!llvm.ptr, i64, i32) -> i64
    %hp = llvm.getelementptr %head[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %hp : !llvm.ptr -> i32
    %first1 = arith.extui %v : i32 to i64
    %has = arith.cmpi ne, %first1, %c0 : i64
    %first = arith.subi %first1, %c1 : i64
    %r:5 = scf.while (%cand = %first, %left = %depth, %best = %c0, %bc = %c0, %go = %has) : (i64, i64, i64, i64, i1) -> (i64, i64, i64, i64, i1) {
      %d = arith.subi %ip, %cand : i64
      %near = arith.cmpi ule, %d, %cmax : i64
      %some = arith.cmpi sgt, %left, %c0 : i64
      %a = arith.andi %go, %near : i1
      %more = arith.andi %a, %some : i1
      scf.condition(%more) %cand, %left, %best, %bc, %go : i64, i64, i64, i64, i1
    } do {
    ^bb0(%cand: i64, %left: i64, %best: i64, %bc: i64, %go: i1):
      // Quick reject: a longer match must agree at offset best.
      %ib = arith.addi %ip, %best : i64
      %inb = arith.cmpi ult, %ib, %mlimit : i64
      %try = scf.if %inb -> (i1) {
        %cb = arith.addi %cand, %best : i64
        %x = func.call @ld8(%src, %cb) : (!llvm.ptr, i64) -> i64
        %y = func.call @ld8(%src, %ib) : (!llvm.ptr, i64) -> i64
        %e = arith.cmpi eq, %x, %y : i64
        scf.yield %e : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %nb:2 = scf.if %try -> (i64, i64) {
        %l = func.call @count(%src, %cand, %ip, %mlimit) : (!llvm.ptr, i64, i64, i64) -> i64
        %longer = arith.cmpi ugt, %l, %best : i64
        %min = arith.cmpi ugt, %l, %c3 : i64
        %take = arith.andi %longer, %min : i1
        %b1 = arith.select %take, %l, %best : i64
        %c1b = arith.select %take, %cand, %bc : i64
        scf.yield %b1, %c1b : i64, i64
      } else {
        scf.yield %best, %bc : i64, i64
      }
      %slot = arith.andi %cand, %cmax : i64
      %cp = llvm.getelementptr %chain[%slot] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %d16 = llvm.load %cp : !llvm.ptr -> i16
      %dd = arith.extui %d16 : i16 to i64
      %go1 = arith.cmpi ne, %dd, %c0 : i64
      %next = arith.subi %cand, %dd : i64
      %left1 = arith.subi %left, %c1 : i64
      scf.yield %next, %left1, %nb#0, %nb#1, %go1 : i64, i64, i64, i64, i1
    }
    return %r#2, %r#3 : i64, i64
  }

  // Levels 2..9: hash chains (head cleared by the caller, 32 - sh bits)
  // with lazy matching, depth candidates per search; len >= 13.
  func.func private @enc_hc(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %len: i64, %head: !llvm.ptr, %chain: !llvm.ptr, %sh: i32, %depth: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c12 = arith.constant 12 : i64
    %true = arith.constant true
    %mflimit = arith.subi %len, %c12 : i64
    %mlimit = arith.subi %len, %c5 : i64
    %fin:4 = scf.while (%ip = %c0, %anchor = %c0, %op = %c0, %nx = %c0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %room = arith.cmpi ule, %ip, %mflimit : i64
      %ok = arith.cmpi sge, %op, %c0 : i64
      %go = arith.andi %room, %ok : i1
      scf.condition(%go) %ip, %anchor, %op, %nx : i64, i64, i64, i64
    } do {
    ^bb0(%ip: i64, %anchor: i64, %op: i64, %nx: i64):
      func.call @hc_insert(%src, %head, %chain, %sh, %nx, %ip) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32, i64, i64) -> ()
      %m:2 = func.call @hc_find(%src, %head, %chain, %sh, %ip, %mlimit, %depth) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32, i64, i64, i64) -> (i64, i64)
      %hit = arith.cmpi ugt, %m#0, %c3 : i64
      %r:4 = scf.if %hit -> (i64, i64, i64, i64) {
        // Lazy evaluation: move on while the next position matches longer.
        %z:5 = scf.while (%p = %ip, %l = %m#0, %c = %m#1, %n = %ip, %better = %true) : (i64, i64, i64, i64, i1) -> (i64, i64, i64, i64, i1) {
          %p1 = arith.addi %p, %c1 : i64
          %room = arith.cmpi ule, %p1, %mflimit : i64
          %more = arith.andi %better, %room : i1
          scf.condition(%more) %p, %l, %c, %n, %better : i64, i64, i64, i64, i1
        } do {
        ^bb0(%p: i64, %l: i64, %c: i64, %n: i64, %better: i1):
          %p1 = arith.addi %p, %c1 : i64
          func.call @hc_insert(%src, %head, %chain, %sh, %n, %p1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32, i64, i64) -> ()
          %q:2 = func.call @hc_find(%src, %head, %chain, %sh, %p1, %mlimit, %depth) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32, i64, i64, i64) -> (i64, i64)
          %b = arith.cmpi ugt, %q#0, %l : i64
          %pn = arith.select %b, %p1, %p : i64
          %ln = arith.select %b, %q#0, %l : i64
          %cn = arith.select %b, %q#1, %c : i64
          scf.yield %pn, %ln, %cn, %p1, %b : i64, i64, i64, i64, i1
        }
        %b:2 = func.call @catch_up(%src, %z#0, %z#2, %anchor) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
        %back = arith.subi %z#0, %b#0 : i64
        %mlen = arith.addi %z#1, %back : i64
        %dist = arith.subi %b#0, %b#1 : i64
        %nlit = arith.subi %b#0, %anchor : i64
        %lit = llvm.getelementptr %src[%anchor] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %o = func.call @emit(%dst, %cap, %op, %lit, %nlit, %dist, %mlen) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
        %end = arith.addi %b#0, %mlen : i64
        scf.yield %end, %end, %o, %z#3 : i64, i64, i64, i64
      } else {
        %ip1 = arith.addi %ip, %c1 : i64
        scf.yield %ip1, %anchor, %op, %ip : i64, i64, i64, i64
      }
      scf.yield %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i64
    }
    %out = func.call @last_literals(%dst, %cap, %fin#2, %src, %fin#1, %len) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    return %out : i64
  }

  // Table bits for an input of len bytes: bits(len) - d clamped to [lo, hi].
  func.func private @tbits(%len: i64, %d: i64, %lo: i64, %hi: i64) -> i64 {
    %c64 = arith.constant 64 : i64
    %lz = math.ctlz %len : i64
    %bits = arith.subi %c64, %lz : i64
    %b = arith.subi %bits, %d : i64
    %b1 = arith.maxsi %b, %lo : i64
    %b2 = arith.minsi %b1, %hi : i64
    return %b2 : i64
  }

  // One LZ4 block of src[0, len) into dst[0, cap) (lz4_encode's block form).
  func.func private @enc_block(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %len: i64, %level: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c32 = arith.constant 32 : i64
    %c65536 = arith.constant 65536 : i64
    %c65547 = arith.constant 65547 : i64
    %cm1 = arith.constant -1 : i64
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    // LZ4_minLength: below 13 bytes no match fits the end rules.
    %tiny = arith.cmpi ult, %len, %c13 : i64
    %res = scf.if %tiny -> (i64) {
      %o = func.call @emit(%dst, %cap, %c0, %src, %len, %c0, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
      scf.yield %o : i64
    } else {
      %chained = arith.cmpi sge, %level, %c2 : i64
      %r = scf.if %chained -> (i64) {
        %hb = func.call @tbits(%len, %c1, %c10, %c15) : (i64, i64, i64, i64) -> i64
        %hbytes0 = arith.shli %c1, %hb : i64
        %hbytes = arith.shli %hbytes0, %c2 : i64
        %nch = arith.minui %len, %c65536 : i64
        %cbytes = arith.shli %nch, %c1 : i64
        %total = arith.addi %hbytes, %cbytes : i64
        %kind = layout.constant @CWS_LZ4
        %ws = llvm.call @codec_ws_get(%kind, %total) : (i64, i64) -> !llvm.ptr
        %nomem = llvm.icmp "eq" %ws, %null : !llvm.ptr
        %x = scf.if %nomem -> (i64) {
          scf.yield %cm1 : i64
        } else {
          %u = llvm.call @memset(%ws, %z8, %hbytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
          %chain = llvm.getelementptr %ws[%hbytes] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %sh64 = arith.subi %c32, %hb : i64
          %sh = arith.trunci %sh64 : i64 to i32
          %lv = arith.minsi %level, %c9 : i64
          %e = arith.subi %lv, %c1 : i64
          %depth = arith.shli %c1, %e : i64
          %o = func.call @enc_hc(%dst, %cap, %src, %len, %ws, %chain, %sh, %depth) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i32, i64) -> i64
          llvm.call @codec_ws_put(%kind, %ws) : (i64, !llvm.ptr) -> ()
          scf.yield %o : i64
        }
        scf.yield %x : i64
      } else {
        // LZ4_64Klimit: 16-bit positions below 64 KiB + 11 bytes.
        %wide = arith.cmpi uge, %len, %c65547 : i64
        %nb = func.call @tbits(%len, %c3, %c8, %c13) : (i64, i64, i64, i64) -> i64
        %hb = arith.select %wide, %c14, %nb : i64
        %ew = arith.select %wide, %c2, %c1 : i64
        %slots = arith.shli %c1, %hb : i64
        %tbytes = arith.shli %slots, %ew : i64
        %kind = layout.constant @CWS_LZ4
        %t = llvm.call @codec_ws_get(%kind, %tbytes) : (i64, i64) -> !llvm.ptr
        %nomem = llvm.icmp "eq" %t, %null : !llvm.ptr
        %x = scf.if %nomem -> (i64) {
          scf.yield %cm1 : i64
        } else {
          %u = llvm.call @memset(%t, %z8, %tbytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
          %sh64 = arith.subi %c32, %hb : i64
          %sh = arith.trunci %sh64 : i64 to i32
          %o = func.call @enc_fast(%dst, %cap, %src, %len, %t, %sh, %wide) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i32, i1) -> i64
          llvm.call @codec_ws_put(%kind, %t) : (i64, !llvm.ptr) -> ()
          scf.yield %o : i64
        }
        scf.yield %x : i64
      }
      scf.yield %r : i64
    }
    return %res : i64
  }

  // Reads a 255-run length extension starting at src[ip] and adds it to v.
  // Returns (v', ip') or (_, -1) when the input ends inside the run.
  func.func private @read_ext(%src: !llvm.ptr, %len: i64, %ip: i64, %v: i64) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %c255 = arith.constant 255 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %r:3 = scf.while (%val = %v, %i = %ip, %more = %true) : (i64, i64, i1) -> (i64, i64, i1) {
      %inb = arith.cmpi ult, %i, %len : i64
      %go = arith.andi %more, %inb : i1
      scf.condition(%go) %val, %i, %more : i64, i64, i1
    } do {
    ^bb0(%val: i64, %i: i64, %more: i1):
      %b = func.call @ld8(%src, %i) : (!llvm.ptr, i64) -> i64
      %val1 = arith.addi %val, %b : i64
      %i1 = arith.addi %i, %c1 : i64
      %again = arith.cmpi eq, %b, %c255 : i64
      scf.yield %val1, %i1, %again : i64, i64, i1
    }
    // Still expecting a byte when the loop stopped: truncated.
    %ipo = arith.select %r#2, %cm1, %r#1 : i64
    return %r#0, %ipo : i64, i64
  }

  // 16 bytes from s to d (one unaligned SSE load and store).
  func.func private @cp16(%d: !llvm.ptr, %s: !llvm.ptr) {
    %v = llvm.load %s {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    llvm.store %v, %d {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    return
  }
  func.func private @cp8(%d: !llvm.ptr, %s: !llvm.ptr) {
    %v = llvm.load %s {alignment = 1 : i64} : !llvm.ptr -> i64
    llvm.store %v, %d {alignment = 1 : i64} : i64, !llvm.ptr
    return
  }

  // Copies n bytes from s to d in 16-byte steps: writes and reads up to 15
  // bytes past n; d - s >= 16 or s, d in different buffers.
  func.func private @wild16(%d: !llvm.ptr, %s: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    scf.for %k = %c0 to %n step %c16 : i64 {
      %dk = llvm.getelementptr %d[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %sk = llvm.getelementptr %s[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @cp16(%dk, %sk) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // The match of n >= 4 bytes at distance off >= 1 ending the output at
  // dst[o + n]: writes up to dst[o + max(n, 8) + 15].  off >= 16 copies 16
  // bytes per step; a shorter distance first spreads the pattern over 8
  // bytes so the source then trails by at least 8 (zstd's
  // ZSTD_overlapCopy8: bytes 0-3 one by one, bytes 4-7 from the source
  // advanced by {0,1,2,1,4,4,4,4}[off], the source then moved back by
  // {8,8,8,7,8,9,10,11}[off] - 8) and copies 8 bytes per step.
  func.func private @match_copy(%dst: !llvm.ptr, %o: i64, %off: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %dp = llvm.getelementptr %dst[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %from = arith.subi %o, %off : i64
    %sp = llvm.getelementptr %dst[%from] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %far = arith.cmpi uge, %off, %c16 : i64
    scf.if %far {
      func.call @wild16(%dp, %sp, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    } else {
      %near = arith.cmpi ult, %off, %c8 : i64
      %s8 = scf.if %near -> (i64) {
        scf.for %k = %c0 to %c4 step %c1 : i64 {
          %b = func.call @ld8(%sp, %k) : (!llvm.ptr, i64) -> i64
          func.call @st8(%dp, %k, %b) : (!llvm.ptr, i64, i64) -> ()
        }
        %i32t = llvm.mlir.addressof @OVL_INC : !llvm.ptr
        %i64t = llvm.mlir.addressof @OVL_DEC : !llvm.ptr
        %inc = func.call @ld8(%i32t, %off) : (!llvm.ptr, i64) -> i64
        %dec = func.call @ld8(%i64t, %off) : (!llvm.ptr, i64) -> i64
        %s1 = arith.addi %from, %inc : i64
        %sq = llvm.getelementptr %dst[%s1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v = llvm.load %sq {alignment = 1 : i64} : !llvm.ptr -> i32
        %d4 = llvm.getelementptr %dp[4] : (!llvm.ptr) -> !llvm.ptr, i8
        llvm.store %v, %d4 {alignment = 1 : i64} : i32, !llvm.ptr
        %s2 = arith.subi %s1, %dec : i64
        %s3 = arith.addi %s2, %c8 : i64
        scf.yield %s3 : i64
      } else {
        func.call @cp8(%dp, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
        %s3 = arith.addi %from, %c8 : i64
        scf.yield %s3 : i64
      }
      // The rest trails the output by at least 8 bytes.
      %o8 = arith.addi %o, %c8 : i64
      scf.for %k = %c8 to %n step %c8 : i64 {
        %k8 = arith.subi %k, %c8 : i64
        %sk = arith.addi %s8, %k8 : i64
        %dk = arith.addi %o8, %k8 : i64
        %sa = llvm.getelementptr %dst[%sk] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %da = llvm.getelementptr %dst[%dk] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @cp8(%da, %sa) : (!llvm.ptr, !llvm.ptr) -> ()
      }
    }
    return
  }

  // Fast loop of dec_block (lz4's LZ4_decompress_generic with its wild
  // copies): decodes whole sequences while each one's literals end at least
  // 16 bytes before len and its match at least 16 bytes before cap, so
  // literals and matches are copied in 16-byte (8-byte for distances below
  // 16) steps without per-byte bounds; the first sequence that does not
  // qualify (also any malformed one: zero or too long distance, truncated
  // length) is left to the checked loop.  Returns (ip, op) of that
  // sequence's token.
  func.func private @dec_fast(%dst: !llvm.ptr, %op0: i64, %cap: i64, %src: !llvm.ptr, %len: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %true = arith.constant true
    %false = arith.constant false
    %fin:3 = scf.while (%ip = %c0, %op = %op0, %go = %true) : (i64, i64, i1) -> (i64, i64, i1) {
      %more = arith.cmpi ult, %ip, %len : i64
      %run = arith.andi %go, %more : i1
      scf.condition(%run) %ip, %op, %go : i64, i64, i1
    } do {
    ^bb0(%ip: i64, %op: i64, %go: i1):
      %tok = func.call @ld8(%src, %ip) : (!llvm.ptr, i64) -> i64
      %ip1 = arith.addi %ip, %c1 : i64
      %ln0 = arith.shrui %tok, %c4 : i64
      %lext = arith.cmpi eq, %ln0, %c15 : i64
      %lr:2 = scf.if %lext -> (i64, i64) {
        %v:2 = func.call @read_ext(%src, %len, %ip1, %ln0) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
        scf.yield %v#0, %v#1 : i64, i64
      } else {
        scf.yield %ln0, %ip1 : i64, i64
      }
      // Literals [lr#1, ie) with 16 bytes of input slack after them.
      %ie = arith.addi %lr#1, %lr#0 : i64
      %ie16 = arith.addi %ie, %c16 : i64
      %oe = arith.addi %op, %lr#0 : i64
      %okext = arith.cmpi sge, %lr#1, %c0 : i64
      %inok = arith.cmpi ule, %ie16, %len : i64
      %lok = arith.andi %okext, %inok : i1
      %r:3 = scf.if %lok -> (i64, i64, i1) {
        %lo = func.call @ld8(%src, %ie) : (!llvm.ptr, i64) -> i64
        %ip3 = arith.addi %ie, %c1 : i64
        %hi = func.call @ld8(%src, %ip3) : (!llvm.ptr, i64) -> i64
        %hs = arith.shli %hi, %c8 : i64
        %off = arith.ori %hs, %lo : i64
        %oend = arith.addi %ie, %c2 : i64
        %m0 = arith.andi %tok, %c15 : i64
        %mext = arith.cmpi eq, %m0, %c15 : i64
        %mr:2 = scf.if %mext -> (i64, i64) {
          %v:2 = func.call @read_ext(%src, %len, %oend, %m0) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
          scf.yield %v#0, %v#1 : i64, i64
        } else {
          scf.yield %m0, %oend : i64, i64
        }
        %mlen = arith.addi %mr#0, %c4 : i64
        %mend = arith.addi %oe, %mlen : i64
        %mend16 = arith.addi %mend, %c16 : i64
        %nz = arith.cmpi ne, %off, %c0 : i64
        %inwin = arith.cmpi ule, %off, %oe : i64
        %okm = arith.cmpi sge, %mr#1, %c0 : i64
        %room = arith.cmpi ule, %mend16, %cap : i64
        %more = arith.cmpi ult, %mr#1, %len : i64
        %a1 = arith.andi %nz, %inwin : i1
        %a2 = arith.andi %a1, %okm : i1
        %a3 = arith.andi %a2, %room : i1
        %good = arith.andi %a3, %more : i1
        %x:3 = scf.if %good -> (i64, i64, i1) {
          %dp = llvm.getelementptr %dst[%op] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %sp = llvm.getelementptr %src[%lr#1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          func.call @wild16(%dp, %sp, %lr#0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          func.call @match_copy(%dst, %oe, %off, %mlen) : (!llvm.ptr, i64, i64, i64) -> ()
          scf.yield %mr#1, %mend, %true : i64, i64, i1
        } else {
          scf.yield %ip, %op, %false : i64, i64, i1
        }
        scf.yield %x#0, %x#1, %x#2 : i64, i64, i1
      } else {
        scf.yield %ip, %op, %false : i64, i64, i1
      }
      scf.yield %r#0, %r#1, %r#2 : i64, i64, i1
    }
    return %fin#0, %fin#1 : i64, i64
  }

  // Decodes the LZ4 block src[0, len) to dst from output position op0 up
  // to cap: matches may reach back to dst[0] (op0 > 0: a linked block's
  // history).  Returns the output position after the block, or -1 when it
  // is malformed or overflows cap.  copy = false only measures the block
  // (dst unused): the same checks, no stores.
  func.func private @dec_block(%dst: !llvm.ptr, %op0: i64, %cap: i64, %src: !llvm.ptr, %len: i64, %copy: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %cm1 = arith.constant -1 : i64
    // st: 0 running, 1 finished, 2 malformed.
    %empty = arith.cmpi eq, %len, %c0 : i64
    %st0 = arith.select %empty, %c2, %c0 : i64
    %fast:2 = scf.if %copy -> (i64, i64) {
      %f:2 = func.call @dec_fast(%dst, %op0, %cap, %src, %len) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> (i64, i64)
      scf.yield %f#0, %f#1 : i64, i64
    } else {
      scf.yield %c0, %op0 : i64, i64
    }
    %fin:3 = scf.while (%ip = %fast#0, %op = %fast#1, %st = %st0) : (i64, i64, i64) -> (i64, i64, i64) {
      %run = arith.cmpi eq, %st, %c0 : i64
      scf.condition(%run) %ip, %op, %st : i64, i64, i64
    } do {
    ^bb0(%ip: i64, %op: i64, %st: i64):
      %tok = func.call @ld8(%src, %ip) : (!llvm.ptr, i64) -> i64
      %ip1 = arith.addi %ip, %c1 : i64
      %ln0 = arith.shrui %tok, %c4 : i64
      %lext = arith.cmpi eq, %ln0, %c15 : i64
      %lr:2 = scf.if %lext -> (i64, i64) {
        %v:2 = func.call @read_ext(%src, %len, %ip1, %ln0) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
        scf.yield %v#0, %v#1 : i64, i64
      } else {
        scf.yield %ln0, %ip1 : i64, i64
      }
      %okext = arith.cmpi sge, %lr#1, %c0 : i64
      %ie = arith.addi %lr#1, %lr#0 : i64
      %oe = arith.addi %op, %lr#0 : i64
      %inok = arith.cmpi ule, %ie, %len : i64
      %outok = arith.cmpi ule, %oe, %cap : i64
      %a = arith.andi %okext, %inok : i1
      %litok = arith.andi %a, %outok : i1
      %next:3 = scf.if %litok -> (i64, i64, i64) {
        scf.if %copy {
          %dp = llvm.getelementptr %dst[%op] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %sp = llvm.getelementptr %src[%lr#1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %u = llvm.call @memcpy(%dp, %sp, %lr#0) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        }
        %last = arith.cmpi eq, %ie, %len : i64
        %r:3 = scf.if %last -> (i64, i64, i64) {
          scf.yield %ie, %oe, %c1 : i64, i64, i64
        } else {
          %oend = arith.addi %ie, %c2 : i64
          %offin = arith.cmpi ule, %oend, %len : i64
          %r2:3 = scf.if %offin -> (i64, i64, i64) {
            %lo = func.call @ld8(%src, %ie) : (!llvm.ptr, i64) -> i64
            %ip3 = arith.addi %ie, %c1 : i64
            %hi = func.call @ld8(%src, %ip3) : (!llvm.ptr, i64) -> i64
            %hs = arith.shli %hi, %c8 : i64
            %off = arith.ori %hs, %lo : i64
            %nz = arith.cmpi ne, %off, %c0 : i64
            %inwin = arith.cmpi ule, %off, %oe : i64
            %offok = arith.andi %nz, %inwin : i1
            %m0 = arith.andi %tok, %c15 : i64
            %mext = arith.cmpi eq, %m0, %c15 : i64
            %mr:2 = scf.if %mext -> (i64, i64) {
              %v:2 = func.call @read_ext(%src, %len, %oend, %m0) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
              scf.yield %v#0, %v#1 : i64, i64
            } else {
              scf.yield %m0, %oend : i64, i64
            }
            %mlen = arith.addi %mr#0, %c4 : i64
            %okm = arith.cmpi sge, %mr#1, %c0 : i64
            %mend = arith.addi %oe, %mlen : i64
            %mfit = arith.cmpi ule, %mend, %cap : i64
            %b = arith.andi %offok, %okm : i1
            %good = arith.andi %b, %mfit : i1
            %r3:3 = scf.if %good -> (i64, i64, i64) {
              // Disjoint source: one memcpy; an overlapping one (offset <
              // length) replicates its pattern bytewise.
              %from = arith.subi %oe, %off : i64
              %disjoint = arith.cmpi uge, %off, %mlen : i64
              scf.if %copy {
                scf.if %disjoint {
                  %mfrom = llvm.getelementptr %dst[%from] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  %mto = llvm.getelementptr %dst[%oe] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  %mc = llvm.call @memcpy(%mto, %mfrom, %mlen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
                } else {
                  scf.for %k = %c0 to %mlen step %c1 : i64 {
                    %si = arith.addi %from, %k : i64
                    %di = arith.addi %oe, %k : i64
                    %byte = func.call @ld8(%dst, %si) : (!llvm.ptr, i64) -> i64
                    %sa = llvm.getelementptr %dst[%di] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                    %bt = arith.trunci %byte : i64 to i8
                    llvm.store %bt, %sa : i8, !llvm.ptr
                  }
                }
              }
              // A block ends with literals: running out of input here is an error.
              %more = arith.cmpi ult, %mr#1, %len : i64
              %stn = arith.select %more, %c0, %c2 : i64
              scf.yield %mr#1, %mend, %stn : i64, i64, i64
            } else {
              scf.yield %ie, %oe, %c2 : i64, i64, i64
            }
            scf.yield %r3#0, %r3#1, %r3#2 : i64, i64, i64
          } else {
            scf.yield %ie, %oe, %c2 : i64, i64, i64
          }
          scf.yield %r2#0, %r2#1, %r2#2 : i64, i64, i64
        }
        scf.yield %r#0, %r#1, %r#2 : i64, i64, i64
      } else {
        scf.yield %lr#1, %op, %c2 : i64, i64, i64
      }
      scf.yield %next#0, %next#1, %next#2 : i64, i64, i64
    }
    %bad = arith.cmpi eq, %fin#2, %c2 : i64
    %r = arith.select %bad, %cm1, %fin#1 : i64
    return %r : i64
  }

  // ---- LZ4 frame (lz4_Frame_format.md) -------------------------------------

  func.func private @rd32(%p: !llvm.ptr, %off: i64) -> i64 {
    %v = func.call @ld32(%p, %off) : (!llvm.ptr, i64) -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }
  func.func private @wr32(%p: !llvm.ptr, %off: i64, %v: i64) {
    %a = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %a {alignment = 1 : i64} : i32, !llvm.ptr
    return
  }
  func.func private @ld64s(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %a : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @st64s(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %a : i64, !llvm.ptr
    return
  }
  // XXH32 (seed 0) of p[off, off + n) as an i64.
  func.func private @xh(%p: !llvm.ptr, %off: i64, %n: i64) -> i64 {
    %z = arith.constant 0 : i32
    %a = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %h = llvm.call @xxh32(%a, %n, %z) : (!llvm.ptr, i64, i32) -> i32
    %r = arith.extui %h : i32 to i64
    return %r : i64
  }

  // Encoder job i: block i of src (@LZ4_BLOCK bytes, the last shorter) into
  // tmp at the block's own offset, its compressed size into res[i], or -1
  // when it does not shrink (stored raw).
  func.func private @fenc_job(%tmp: !llvm.ptr, %src: !llvm.ptr, %len: i64, %level: i64, %res: !llvm.ptr, %i: i64) {
    %c1 = arith.constant 1 : i64
    %blk = layout.constant @LZ4_BLOCK
    %lo = arith.muli %i, %blk : i64
    %hi0 = arith.addi %lo, %blk : i64
    %hi = arith.minui %hi0, %len : i64
    %n = arith.subi %hi, %lo : i64
    %cap = arith.subi %n, %c1 : i64
    %d = llvm.getelementptr %tmp[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %s = llvm.getelementptr %src[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r = func.call @enc_block(%d, %cap, %s, %n, %level) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    func.call @st64s(%res, %i, %r) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Encoder job i, second phase: block i's size word and data at dst[off[i]].
  func.func private @fput_job(%dst: !llvm.ptr, %offs: !llvm.ptr, %tmp: !llvm.ptr, %src: !llvm.ptr, %len: i64,
                              %res: !llvm.ptr, %i: i64) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %craw = arith.constant 2147483648 : i64
    %blk = layout.constant @LZ4_BLOCK
    %lo = arith.muli %i, %blk : i64
    %hi0 = arith.addi %lo, %blk : i64
    %hi = arith.minui %hi0, %len : i64
    %n = arith.subi %hi, %lo : i64
    %o = func.call @ld64s(%offs, %i) : (!llvm.ptr, i64) -> i64
    %r = func.call @ld64s(%res, %i) : (!llvm.ptr, i64) -> i64
    %raw = arith.cmpi slt, %r, %c0 : i64
    %rawsz = arith.ori %n, %craw : i64
    %word = arith.select %raw, %rawsz, %r : i64
    %sz = arith.select %raw, %n, %r : i64
    func.call @wr32(%dst, %o, %word) : (!llvm.ptr, i64, i64) -> ()
    %base = llvm.select %raw, %src, %tmp : i1, !llvm.ptr
    %from = llvm.getelementptr %base[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %o4 = arith.addi %o, %c4 : i64
    %to = llvm.getelementptr %dst[%o4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u = llvm.call @memcpy(%to, %from, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return
  }

  // The frame form of lz4_encode (header): 15-byte header, the blocks, the
  // EndMark; -1 when it does not fit in cap or memory runs out.
  func.func private @enc_frame(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %len: i64, %level: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c255 = arith.constant 255 : i64
    %cflg = arith.constant 104 : i64
    %cmagic = arith.constant 407708164 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %blk = layout.constant @LZ4_BLOCK
    %nb0 = arith.addi %len, %blk : i64
    %nb1 = arith.subi %nb0, %c1 : i64
    %nb = arith.divui %nb1, %blk : i64
    %ab = arith.muli %nb, %c8 : i64
    %tmp = llvm.call @alloc(%len) : (i64) -> !llvm.ptr
    %res = llvm.call @alloc(%ab) : (i64) -> !llvm.ptr
    %offs = llvm.call @alloc(%ab) : (i64) -> !llvm.ptr
    %n0 = llvm.icmp "eq" %tmp, %null : !llvm.ptr
    %n1 = llvm.icmp "eq" %res, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %offs, %null : !llvm.ptr
    %o01 = arith.ori %n0, %n1 : i1
    %oom = arith.ori %o01, %n2 : i1
    %r = scf.if %oom -> (i64) {
      scf.yield %cm1 : i64
    } else {
      %par = llvm.call @sched_may_block() : () -> i1
      scf.if %par {
        work.parallel_for %c0 to %nb grain %c1 {
        ^bb0(%i: i64):
          func.call @fenc_job(%tmp, %src, %len, %level, %res, %i) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> ()
          work.parallel_yield
        }
      } else {
        scf.for %i = %c0 to %nb step %c1 : i64 {
          func.call @fenc_job(%tmp, %src, %len, %level, %res, %i) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> ()
        }
      }
      // Block offsets after the 15-byte header.
      %tot = scf.for %i = %c0 to %nb step %c1 iter_args(%at = %c15) -> (i64) : i64 {
        func.call @st64s(%offs, %i, %at) : (!llvm.ptr, i64, i64) -> ()
        %lo = arith.muli %i, %blk : i64
        %hi0 = arith.addi %lo, %blk : i64
        %hi = arith.minui %hi0, %len : i64
        %n = arith.subi %hi, %lo : i64
        %ri = func.call @ld64s(%res, %i) : (!llvm.ptr, i64) -> i64
        %raw = arith.cmpi slt, %ri, %c0 : i64
        %sz = arith.select %raw, %n, %ri : i64
        %a4 = arith.addi %at, %c4 : i64
        %at1 = arith.addi %a4, %sz : i64
        scf.yield %at1 : i64
      }
      %end = arith.addi %tot, %c4 : i64
      %fits = arith.cmpi ule, %end, %cap : i64
      %y = scf.if %fits -> (i64) {
        // FLG 0x68: version 01, B.Indep, C.Size; BD: the block size id
        // (64 KiB 4 .. 4 MiB 7 = (log2 size - 8) / 2).
        func.call @wr32(%dst, %c0, %cmagic) : (!llvm.ptr, i64, i64) -> ()
        func.call @st8(%dst, %c4, %cflg) : (!llvm.ptr, i64, i64) -> ()
        %lg = math.cttz %blk : i64
        %lg8 = arith.subi %lg, %c8 : i64
        %bid = arith.shrui %lg8, %c1 : i64
        %bd = arith.shli %bid, %c4 : i64
        func.call @st8(%dst, %c5, %bd) : (!llvm.ptr, i64, i64) -> ()
        %pc = llvm.getelementptr %dst[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %len, %pc {alignment = 1 : i64} : i64, !llvm.ptr
        %h = func.call @xh(%dst, %c4, %c10) : (!llvm.ptr, i64, i64) -> i64
        %h8 = arith.shrui %h, %c8 : i64
        %hc = arith.andi %h8, %c255 : i64
        func.call @st8(%dst, %c14, %hc) : (!llvm.ptr, i64, i64) -> ()
        scf.if %par {
          work.parallel_for %c0 to %nb grain %c1 {
          ^bb0(%i: i64):
            func.call @fput_job(%dst, %offs, %tmp, %src, %len, %res, %i) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
            work.parallel_yield
          }
        } else {
          scf.for %i = %c0 to %nb step %c1 : i64 {
            func.call @fput_job(%dst, %offs, %tmp, %src, %len, %res, %i) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
          }
        }
        func.call @wr32(%dst, %tot, %c0) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %end : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %y : i64
    }
    %h0 = llvm.icmp "ne" %tmp, %null : !llvm.ptr
    scf.if %h0 {
      llvm.call @free(%tmp) : (!llvm.ptr) -> ()
    }
    %h1 = llvm.icmp "ne" %res, %null : !llvm.ptr
    scf.if %h1 {
      llvm.call @free(%res) : (!llvm.ptr) -> ()
    }
    %h2 = llvm.icmp "ne" %offs, %null : !llvm.ptr
    scf.if %h2 {
      llvm.call @free(%offs) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }

  func.func @lz4_encode(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %len: i64, %level: i64) -> i64 {
    %min = layout.constant @LZ4_FRAME_MIN
    %big = arith.cmpi uge, %len, %min : i64
    %r = scf.if %big -> (i64) {
      %x = func.call @enc_frame(%dst, %cap, %src, %len, %level) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      %x = func.call @enc_block(%dst, %cap, %src, %len, %level) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Frame header at src[ip]: (block maximum size, FLG, offset after the
  // header) or bmax -1 when malformed: version 01, reserved bits clear, no
  // dictionary, BD id 4..7, enough input and a matching HC byte.
  func.func private @fhdr(%src: !llvm.ptr, %len: i64, %ip: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %c143 = arith.constant 143 : i64
    %c192 = arith.constant 192 : i64
    %c255 = arith.constant 255 : i64
    %cm1 = arith.constant -1 : i64
    %i7 = arith.addi %ip, %c7 : i64
    %room = arith.cmpi ule, %i7, %len : i64
    %r:3 = scf.if %room -> (i64, i64, i64) {
      %i4 = arith.addi %ip, %c4 : i64
      %i5 = arith.addi %ip, %c5 : i64
      %flg = func.call @ld8(%src, %i4) : (!llvm.ptr, i64) -> i64
      %bd = func.call @ld8(%src, %i5) : (!llvm.ptr, i64) -> i64
      %ver = arith.andi %flg, %c192 : i64
      %v1 = arith.cmpi eq, %ver, %c64 : i64
      %rsv = arith.andi %flg, %c3 : i64
      %r0 = arith.cmpi eq, %rsv, %c0 : i64
      %bdr = arith.andi %bd, %c143 : i64
      %b0 = arith.cmpi eq, %bdr, %c0 : i64
      %bid = arith.shrui %bd, %c4 : i64
      %b4 = arith.cmpi uge, %bid, %c4 : i64
      %a0 = arith.andi %v1, %r0 : i1
      %a1 = arith.andi %a0, %b0 : i1
      %a2 = arith.andi %a1, %b4 : i1
      %f3 = arith.shrui %flg, %c3 : i64
      %cs = arith.andi %f3, %c1 : i64
      %cs8 = arith.muli %cs, %c8 : i64
      %hl0 = arith.addi %cs8, %c7 : i64
      %hend = arith.addi %ip, %hl0 : i64
      %fit = arith.cmpi ule, %hend, %len : i64
      %a3 = arith.andi %a2, %fit : i1
      %x:3 = scf.if %a3 -> (i64, i64, i64) {
        %dl = arith.subi %hl0, %c5 : i64
        %h = func.call @xh(%src, %i4, %dl) : (!llvm.ptr, i64, i64) -> i64
        %h8 = arith.shrui %h, %c8 : i64
        %hc = arith.andi %h8, %c255 : i64
        %hp = arith.subi %hend, %c1 : i64
        %got = func.call @ld8(%src, %hp) : (!llvm.ptr, i64) -> i64
        %ok = arith.cmpi eq, %hc, %got : i64
        %e2 = arith.muli %bid, %c2 : i64
        %e = arith.addi %e2, %c8 : i64
        %bmax0 = arith.shli %c1, %e : i64
        %bmax = arith.select %ok, %bmax0, %cm1 : i64
        scf.yield %bmax, %flg, %hend : i64, i64, i64
      } else {
        scf.yield %cm1, %c0, %c0 : i64, i64, i64
      }
      scf.yield %x#0, %x#1, %x#2 : i64, i64, i64
    } else {
      scf.yield %cm1, %c0, %c0 : i64, i64, i64
    }
    return %r#0, %r#1, %r#2 : i64, i64, i64
  }

  // Block i of the parallel frame decoder, phase 1: checks its checksum
  // (bck) and measures it; size (or -1) into plan[3 i + 2].
  func.func private @fmeasure_job(%src: !llvm.ptr, %plan: !llvm.ptr, %bmax: i64, %bck: i1, %i: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %cmask = arith.constant 2147483647 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %k = arith.muli %i, %c3 : i64
    %k1 = arith.addi %k, %c1 : i64
    %k2 = arith.addi %k, %c2 : i64
    %so = func.call @ld64s(%plan, %k) : (!llvm.ptr, i64) -> i64
    %word = func.call @ld64s(%plan, %k1) : (!llvm.ptr, i64) -> i64
    %csz = arith.andi %word, %cmask : i64
    %raw = arith.cmpi ne, %word, %csz : i64
    %d = arith.addi %so, %c4 : i64
    %ckok = scf.if %bck -> (i1) {
      %ce = arith.addi %d, %csz : i64
      %want = func.call @rd32(%src, %ce) : (!llvm.ptr, i64) -> i64
      %h = func.call @xh(%src, %d, %csz) : (!llvm.ptr, i64, i64) -> i64
      %eq = arith.cmpi eq, %h, %want : i64
      scf.yield %eq : i1
    } else {
      %t = arith.constant true
      scf.yield %t : i1
    }
    %sz = scf.if %raw -> (i64) {
      scf.yield %csz : i64
    } else {
      %b = llvm.getelementptr %src[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %e = func.call @dec_block(%null, %c0, %bmax, %b, %csz, %false) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i1) -> i64
      scf.yield %e : i64
    }
    %v = arith.select %ckok, %sz, %cm1 : i64
    func.call @st64s(%plan, %k2, %v) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Phase 2: block i decoded at dst[plan[3 i + 2]] (its output offset);
  // plan[3 i + 1] becomes 0, or -1 when the block fails.
  func.func private @fdecode_job(%dst: !llvm.ptr, %src: !llvm.ptr, %plan: !llvm.ptr, %sizes: !llvm.ptr, %i: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %cmask = arith.constant 2147483647 : i64
    %true = arith.constant true
    %k = arith.muli %i, %c3 : i64
    %k1 = arith.addi %k, %c1 : i64
    %k2 = arith.addi %k, %c2 : i64
    %so = func.call @ld64s(%plan, %k) : (!llvm.ptr, i64) -> i64
    %word = func.call @ld64s(%plan, %k1) : (!llvm.ptr, i64) -> i64
    %doff = func.call @ld64s(%plan, %k2) : (!llvm.ptr, i64) -> i64
    %sz = func.call @ld64s(%sizes, %i) : (!llvm.ptr, i64) -> i64
    %csz = arith.andi %word, %cmask : i64
    %raw = arith.cmpi ne, %word, %csz : i64
    %d = arith.addi %so, %c4 : i64
    %b = llvm.getelementptr %src[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %o = llvm.getelementptr %dst[%doff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ok = scf.if %raw -> (i1) {
      %u = llvm.call @memcpy(%o, %b, %csz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %true : i1
    } else {
      %e = func.call @dec_block(%o, %c0, %sz, %b, %csz, %true) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i1) -> i64
      %eq = arith.cmpi eq, %e, %sz : i64
      scf.yield %eq : i1
    }
    %v = arith.select %ok, %c0, %cm1 : i64
    func.call @st64s(%plan, %k1, %v) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // The blocks [hend, ...) of a frame with independent blocks, nb of them,
  // decoded in parallel to dst[op, cap): plan (source offset, size word)
  // by one walk over the block headers, then every block checked and
  // measured in parallel, output offsets by a prefix sum, every block
  // decoded in parallel at its offset.  Bytes written or -1.
  func.func private @fblocks_par(%dst: !llvm.ptr, %cap: i64, %op: i64, %src: !llvm.ptr, %hend: i64, %nb: i64,
                                 %bmax: i64, %bck: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %cm1 = arith.constant -1 : i64
    %cmask = arith.constant 2147483647 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pb = arith.muli %nb, %c24 : i64
    %sb = arith.muli %nb, %c8 : i64
    %plan = llvm.call @alloc(%pb) : (i64) -> !llvm.ptr
    %sizes = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
    %n0 = llvm.icmp "eq" %plan, %null : !llvm.ptr
    %n1 = llvm.icmp "eq" %sizes, %null : !llvm.ptr
    %oom = arith.ori %n0, %n1 : i1
    %ck4 = arith.extui %bck : i1 to i64
    %cks = arith.muli %ck4, %c4 : i64
    %r = scf.if %oom -> (i64) {
      scf.yield %cm1 : i64
    } else {
      %e = scf.for %i = %c0 to %nb step %c1 iter_args(%q = %hend) -> (i64) : i64 {
        %k = arith.muli %i, %c3 : i64
        %k1 = arith.addi %k, %c1 : i64
        %w = func.call @rd32(%src, %q) : (!llvm.ptr, i64) -> i64
        func.call @st64s(%plan, %k, %q) : (!llvm.ptr, i64, i64) -> ()
        func.call @st64s(%plan, %k1, %w) : (!llvm.ptr, i64, i64) -> ()
        %csz = arith.andi %w, %cmask : i64
        %q4 = arith.addi %q, %c4 : i64
        %q5 = arith.addi %q4, %csz : i64
        %q6 = arith.addi %q5, %cks : i64
        scf.yield %q6 : i64
      }
      work.parallel_for %c0 to %nb grain %c1 {
      ^bb0(%i: i64):
        func.call @fmeasure_job(%src, %plan, %bmax, %bck, %i) : (!llvm.ptr, !llvm.ptr, i64, i1, i64) -> ()
        work.parallel_yield
      }
      // Sizes aside, output offsets into the plan; -1 on any bad block or
      // when the frame overflows cap.
      %tot = scf.for %i = %c0 to %nb step %c1 iter_args(%at = %op) -> (i64) : i64 {
        %k = arith.muli %i, %c3 : i64
        %k2 = arith.addi %k, %c2 : i64
        %sz = func.call @ld64s(%plan, %k2) : (!llvm.ptr, i64) -> i64
        func.call @st64s(%sizes, %i, %sz) : (!llvm.ptr, i64, i64) -> ()
        func.call @st64s(%plan, %k2, %at) : (!llvm.ptr, i64, i64) -> ()
        %bad = arith.cmpi slt, %sz, %c0 : i64
        %was = arith.cmpi slt, %at, %c0 : i64
        %nx = arith.addi %at, %sz : i64
        %v0 = arith.select %bad, %cm1, %nx : i64
        %v = arith.select %was, %cm1, %v0 : i64
        scf.yield %v : i64
      }
      %ok0 = arith.cmpi sge, %tot, %c0 : i64
      %fit = arith.cmpi ule, %tot, %cap : i64
      %ok = arith.andi %ok0, %fit : i1
      %y = scf.if %ok -> (i64) {
        work.parallel_for %c0 to %nb grain %c1 {
        ^bb0(%i: i64):
          func.call @fdecode_job(%dst, %src, %plan, %sizes, %i) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
          work.parallel_yield
        }
        %fail = scf.for %i = %c0 to %nb step %c1 iter_args(%f = %c0) -> (i64) : i64 {
          %k = arith.muli %i, %c3 : i64
          %k1 = arith.addi %k, %c1 : i64
          %v = func.call @ld64s(%plan, %k1) : (!llvm.ptr, i64) -> i64
          %f1 = arith.ori %f, %v : i64
          scf.yield %f1 : i64
        }
        %good = arith.cmpi eq, %fail, %c0 : i64
        %w = arith.subi %tot, %op : i64
        %z = arith.select %good, %w, %cm1 : i64
        scf.yield %z : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %y : i64
    }
    %h0 = llvm.icmp "ne" %plan, %null : !llvm.ptr
    scf.if %h0 {
      llvm.call @free(%plan) : (!llvm.ptr) -> ()
    }
    %h1 = llvm.icmp "ne" %sizes, %null : !llvm.ptr
    scf.if %h1 {
      llvm.call @free(%sizes) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }

  // The blocks of a frame decoded in order to dst[op, cap) (linked blocks
  // reach back into the frame's earlier output).  Bytes written or -1.
  func.func private @fblocks_seq(%dst: !llvm.ptr, %cap: i64, %op: i64, %src: !llvm.ptr, %hend: i64, %nb: i64,
                                 %bmax: i64, %bck: i1, %indep: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %cmask = arith.constant 2147483647 : i64
    %true = arith.constant true
    %ck4 = arith.extui %bck : i1 to i64
    %cks = arith.muli %ck4, %c4 : i64
    %r:2 = scf.for %i = %c0 to %nb step %c1 iter_args(%q = %hend, %at = %op) -> (i64, i64) : i64 {
      %live = arith.cmpi sge, %at, %c0 : i64
      %x:2 = scf.if %live -> (i64, i64) {
        %w = func.call @rd32(%src, %q) : (!llvm.ptr, i64) -> i64
        %csz = arith.andi %w, %cmask : i64
        %raw = arith.cmpi ne, %w, %csz : i64
        %d = arith.addi %q, %c4 : i64
        %ce = arith.addi %d, %csz : i64
        %qn = arith.addi %ce, %cks : i64
        %ckok = scf.if %bck -> (i1) {
          %want = func.call @rd32(%src, %ce) : (!llvm.ptr, i64) -> i64
          %h = func.call @xh(%src, %d, %csz) : (!llvm.ptr, i64, i64) -> i64
          %eq = arith.cmpi eq, %h, %want : i64
          scf.yield %eq : i1
        } else {
          scf.yield %true : i1
        }
        %room = arith.subi %cap, %at : i64
        %lim = arith.minui %room, %bmax : i64
        %b = llvm.getelementptr %src[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %y = scf.if %raw -> (i64) {
          %fit = arith.cmpi ule, %csz, %lim : i64
          %z = scf.if %fit -> (i64) {
            %o = llvm.getelementptr %dst[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %u = llvm.call @memcpy(%o, %b, %csz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            %a1 = arith.addi %at, %csz : i64
            scf.yield %a1 : i64
          } else {
            scf.yield %cm1 : i64
          }
          scf.yield %z : i64
        } else {
          // History: the block itself (independent) or the frame so far.
          %fs = arith.select %indep, %at, %op : i64
          %base = llvm.getelementptr %dst[%fs] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %op0 = arith.subi %at, %fs : i64
          %bc = arith.addi %op0, %lim : i64
          %e = func.call @dec_block(%base, %op0, %bc, %b, %csz, %true) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i1) -> i64
          %bad = arith.cmpi slt, %e, %c0 : i64
          %a1 = arith.addi %fs, %e : i64
          %z = arith.select %bad, %cm1, %a1 : i64
          scf.yield %z : i64
        }
        %v = arith.select %ckok, %y, %cm1 : i64
        scf.yield %qn, %v : i64, i64
      } else {
        scf.yield %q, %cm1 : i64, i64
      }
      scf.yield %x#0, %x#1 : i64, i64
    }
    %bad = arith.cmpi slt, %r#1, %c0 : i64
    %w = arith.subi %r#1, %op : i64
    %v = arith.select %bad, %cm1, %w : i64
    return %v : i64
  }

  // One frame at src[ip] decoded to dst[op, cap): (input offset after it,
  // output offset after it) or output -1 when malformed or too large.
  func.func private @dec_frame(%dst: !llvm.ptr, %cap: i64, %op: i64, %src: !llvm.ptr, %len: i64, %ip: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %cm1 = arith.constant -1 : i64
    %cmask = arith.constant 2147483647 : i64
    %false = arith.constant false
    %true = arith.constant true
    %h:3 = func.call @fhdr(%src, %len, %ip) : (!llvm.ptr, i64, i64) -> (i64, i64, i64)
    %hok = arith.cmpi sgt, %h#0, %c0 : i64
    %r:2 = scf.if %hok -> (i64, i64) {
      %f5 = arith.shrui %h#1, %c5 : i64
      %fi = arith.andi %f5, %c1 : i64
      %indep = arith.cmpi ne, %fi, %c0 : i64
      %f4 = arith.shrui %h#1, %c4 : i64
      %fb = arith.andi %f4, %c1 : i64
      %bck = arith.cmpi ne, %fb, %c0 : i64
      %f3 = arith.shrui %h#1, %c3 : i64
      %fs = arith.andi %f3, %c1 : i64
      %hassz = arith.cmpi ne, %fs, %c0 : i64
      %f2 = arith.shrui %h#1, %c2 : i64
      %fc = arith.andi %f2, %c1 : i64
      %hasck = arith.cmpi ne, %fc, %c0 : i64
      %cks = arith.muli %fb, %c4 : i64
      // Block headers: (position, blocks, at EndMark, malformed).
      %w:4 = scf.while (%q = %h#2, %n = %c0, %done = %false, %bad = %false) : (i64, i64, i1, i1) -> (i64, i64, i1, i1) {
        %d0 = arith.ori %done, %bad : i1
        %go = arith.xori %d0, %true : i1
        scf.condition(%go) %q, %n, %done, %bad : i64, i64, i1, i1
      } do {
      ^bb0(%q: i64, %n: i64, %done: i1, %bad: i1):
        %q4 = arith.addi %q, %c4 : i64
        %room = arith.cmpi ule, %q4, %len : i64
        %o:4 = scf.if %room -> (i64, i64, i1, i1) {
          %wd = func.call @rd32(%src, %q) : (!llvm.ptr, i64) -> i64
          %end = arith.cmpi eq, %wd, %c0 : i64
          %csz = arith.andi %wd, %cmask : i64
          %big = arith.cmpi ugt, %csz, %h#0 : i64
          %q5 = arith.addi %q4, %csz : i64
          %qn = arith.addi %q5, %cks : i64
          %past = arith.cmpi ugt, %qn, %len : i64
          %b0 = arith.ori %big, %past : i1
          %nend = arith.xori %end, %true : i1
          %b1 = arith.andi %b0, %nend : i1
          %n1 = arith.addi %n, %c1 : i64
          %nn = arith.select %end, %n, %n1 : i64
          %qq = arith.select %end, %q4, %qn : i64
          scf.yield %qq, %nn, %end, %b1 : i64, i64, i1, i1
        } else {
          scf.yield %q, %n, %false, %true : i64, i64, i1, i1
        }
        scf.yield %o#0, %o#1, %o#2, %o#3 : i64, i64, i1, i1
      }
      %fck = arith.extui %hasck : i1 to i64
      %fck4 = arith.muli %fck, %c4 : i64
      %fend = arith.addi %w#0, %fck4 : i64
      %over = arith.cmpi ugt, %fend, %len : i64
      %bad = arith.ori %w#3, %over : i1
      %x:2 = scf.if %bad -> (i64, i64) {
        scf.yield %fend, %cm1 : i64, i64
      } else {
        %room = arith.subi %cap, %op : i64
        %ub = arith.muli %w#1, %h#0 : i64
        %est = arith.minui %ub, %room : i64
        %min = layout.constant @LZ4_DEC_PAR_MIN
        %bigf = arith.cmpi uge, %est, %min : i64
        %many = arith.cmpi sge, %w#1, %c2 : i64
        %p0 = arith.andi %indep, %bigf : i1
        %p1 = arith.andi %p0, %many : i1
        %par = scf.if %p1 -> (i1) {
          %m = func.call @sched_parallel_ok() : () -> i1
          scf.yield %m : i1
        } else {
          scf.yield %false : i1
        }
        %got = scf.if %par -> (i64) {
          %y = func.call @fblocks_par(%dst, %cap, %op, %src, %h#2, %w#1, %h#0, %bck) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i1) -> i64
          scf.yield %y : i64
        } else {
          %y = func.call @fblocks_seq(%dst, %cap, %op, %src, %h#2, %w#1, %h#0, %bck, %indep) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i1, i1) -> i64
          scf.yield %y : i64
        }
        %gok = arith.cmpi sge, %got, %c0 : i64
        // Content_Size and Content_Checksum, when present.
        %szok = scf.if %hassz -> (i1) {
          %i6 = arith.addi %ip, %c6 : i64
          %csz = func.call @ld64(%src, %i6) : (!llvm.ptr, i64) -> i64
          %eq = arith.cmpi eq, %csz, %got : i64
          scf.yield %eq : i1
        } else {
          scf.yield %true : i1
        }
        %a0 = arith.andi %gok, %szok : i1
        %ckok = scf.if %a0 -> (i1) {
          %y = scf.if %hasck -> (i1) {
            %want = func.call @rd32(%src, %w#0) : (!llvm.ptr, i64) -> i64
            %hh = func.call @xh(%dst, %op, %got) : (!llvm.ptr, i64, i64) -> i64
            %eq = arith.cmpi eq, %hh, %want : i64
            scf.yield %eq : i1
          } else {
            scf.yield %true : i1
          }
          scf.yield %y : i1
        } else {
          scf.yield %false : i1
        }
        %oe = arith.addi %op, %got : i64
        %v = arith.select %ckok, %oe, %cm1 : i64
        scf.yield %fend, %v : i64, i64
      }
      scf.yield %x#0, %x#1 : i64, i64
    } else {
      scf.yield %len, %cm1 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  func.func @lz4_decode(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %cmagic = arith.constant 407708164 : i64
    %cskip = arith.constant 407710288 : i64
    %cskipm = arith.constant 4294967280 : i64
    %true = arith.constant true
    %has4 = arith.cmpi uge, %len, %c4 : i64
    %isf = scf.if %has4 -> (i1) {
      %m = func.call @rd32(%src, %c0) : (!llvm.ptr, i64) -> i64
      %e = arith.cmpi eq, %m, %cmagic : i64
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r = scf.if %isf -> (i64) {
      // Concatenated frames, skippable frames between them.
      %w:2 = scf.while (%ip = %c0, %op = %c0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi ult, %ip, %len : i64
        %ok = arith.cmpi sge, %op, %c0 : i64
        %go = arith.andi %more, %ok : i1
        scf.condition(%go) %ip, %op : i64, i64
      } do {
      ^bb0(%ip: i64, %op: i64):
        %i4 = arith.addi %ip, %c4 : i64
        %room = arith.cmpi ule, %i4, %len : i64
        %o:2 = scf.if %room -> (i64, i64) {
          %m = func.call @rd32(%src, %ip) : (!llvm.ptr, i64) -> i64
          %lz = arith.cmpi eq, %m, %cmagic : i64
          %y:2 = scf.if %lz -> (i64, i64) {
            %f:2 = func.call @dec_frame(%dst, %cap, %op, %src, %len, %ip) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> (i64, i64)
            scf.yield %f#0, %f#1 : i64, i64
          } else {
            %mh = arith.andi %m, %cskipm : i64
            %sk = arith.cmpi eq, %mh, %cskip : i64
            %i8 = arith.addi %ip, %c8 : i64
            %fit = arith.cmpi ule, %i8, %len : i64
            %skf = arith.andi %sk, %fit : i1
            %z:2 = scf.if %skf -> (i64, i64) {
              %n = func.call @rd32(%src, %i4) : (!llvm.ptr, i64) -> i64
              %e = arith.addi %i8, %n : i64
              %in = arith.cmpi ule, %e, %len : i64
              %v = arith.select %in, %op, %cm1 : i64
              scf.yield %e, %v : i64, i64
            } else {
              scf.yield %len, %cm1 : i64, i64
            }
            scf.yield %z#0, %z#1 : i64, i64
          }
          scf.yield %y#0, %y#1 : i64, i64
        } else {
          scf.yield %len, %cm1 : i64, i64
        }
        scf.yield %o#0, %o#1 : i64, i64
      }
      scf.yield %w#1 : i64
    } else {
      %x = func.call @dec_block(%dst, %c0, %cap, %src, %len, %true) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i1) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }
}
